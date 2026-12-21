# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""SM86 shortcut-MoE side-stream comm/compute overlap for NemoChonk (Lever #6c).

Gated by ``MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP=1`` (default off).

Upstream's ``routed_moe_overlap.py`` only runs on Blackwell FlashInfer CuTe-DSL
experts because Marlin MXFP4 experts share ``current_workspace_manager()`` with
the SparseMQA/indexer mixer, and FlashInfer PCIe IPC all-reduces cannot run
concurrently on two streams without deadlocking across ranks.

This module implements two workspace-free, collective-free side-stream overlap
windows for ``MistralLarge5DecoderLayer`` on sm_86:

- **Window A (Prologue Overlap):** forks ``mlp.gate`` (FP32 GEMM ``3072->512``)
  and ``mlp.routed_expert_down_proj`` (BF16 GEMM ``3072->768``) onto a side
  CUDA stream BEFORE ``self_attn`` runs, overlapping the routed MoE prologue
  with the mixer + mixer TP2 all-reduce + ``attention_wide_residual``, and
  joins BEFORE ``mlp.experts`` runs on the main stream.
- **Window B (Shared-Expert Overlap):** after ``ffn_input`` is ready and
  Window A has joined, forks ``mlp.shared_experts`` (with
  ``w2.reduce_results = False``, pure cuBLAS + ``clamped_relu2``) onto the
  side stream while ``mlp.experts`` (Marlin MXFP4) runs on the main stream as
  sole owner of ``current_workspace_manager()``. Joins BEFORE any TP2
  all-reduce (paired or unfused) runs strictly on the main stream.

Safety invariants:
1. Side stream NEVER touches ``current_workspace_manager()``.
2. Side stream NEVER runs any collective: ``shared_experts.w2.reduce_results``
   is forced off only for the duration of this controller's own
   ``shared_experts`` call and restored after it, so every other path through
   the layer keeps the flag it was built with.
3. Inside PIECEWISE / breakable captures where a fork and join would straddle
   a graph boundary, falls back cleanly to single-stream execution.
4. Only decode/verify-sized steps overlap: ``M <= max_cudagraph_capture_size``.
   Larger (prefill) steps run single-stream, so the side stream's allocator
   pool never holds prefill-sized activations.
5. Bitwise identical to single-stream execution (exact same kernels & inputs).
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    _USE_LAYERNAME,
    LayerNameType,
    _resolve_layer_name,
    current_stream,
    direct_register_custom_op,
)

logger = init_logger(__name__)

ENV_NAME = "MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP"

_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}


def sm86_shortcut_moe_overlap_enabled() -> bool:
    """Whether SM86 shortcut-MoE side-stream overlap is enabled
    (``MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP=1``, default off)."""
    import vllm.envs as envs

    return bool(envs.MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP)


def _get_side_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _SIDE_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _SIDE_STREAMS[idx] = stream
    return stream


def _is_device_tensor(t: torch.Tensor) -> bool:
    return bool(t.is_cuda)


def can_overlap_in_current_context() -> bool:
    """True when fork+join stay within a single eager step or FULL CUDA graph."""
    if not torch.cuda.is_available():
        return False
    if BreakableCUDAGraphCapture.is_capturing():
        return False
    try:
        ctx = get_forward_context()
    except AssertionError:
        # Outside a vLLM forward context (e.g. standalone unit tests): safe.
        return True
    mode = getattr(ctx, "cudagraph_runtime_mode", None)
    if mode == CUDAGraphMode.PIECEWISE:
        return False
    return True


def _encode_layer_name(name: str) -> LayerNameType:
    if _USE_LAYERNAME:
        return name
    return name


class Sm86ShortcutMoEOverlap:
    """Per-layer controller for SM86 shortcut-MoE side-stream overlap."""

    def __init__(self, mlp: Any, name: str, max_overlap_tokens: int) -> None:
        self.mlp = mlp
        self.name = name
        self.latent_size = int(mlp.latent_size)
        self.hidden_size = int(mlp.hidden_size)
        self.num_experts = int(mlp.gate.weight.shape[0])
        # Steps with more tokens than this run single-stream (invariant 4).
        self.max_overlap_tokens = max(0, int(max_overlap_tokens))
        self._prologue_state: tuple[
            torch.Tensor, torch.Tensor, torch.cuda.Event | None
        ] | None = None
        self._shared_state: tuple[torch.Tensor, torch.cuda.Event | None] | None = None

    def side_stream_eligible(self, x: torch.Tensor) -> bool:
        """Whether a step whose activations are `x` ([M, ...]) may fork."""
        if x.dim() == 0 or int(x.shape[0]) > self.max_overlap_tokens:
            return False
        return _is_device_tensor(x) and can_overlap_in_current_context()

    def shared_partial(self, ffn_input: torch.Tensor) -> torch.Tensor:
        """`shared_experts(ffn_input)` without its TP all-reduce (the caller
        reduces on the main stream). The flag is restored afterwards."""
        w2 = getattr(self.mlp.shared_experts, "w2", None)
        if w2 is None or not getattr(w2, "reduce_results", False):
            return self.mlp.shared_experts(ffn_input)
        w2.reduce_results = False
        try:
            return self.mlp.shared_experts(ffn_input)
        finally:
            w2.reduce_results = True

    @classmethod
    def register(
        cls,
        mlp: Any,
        prefix: str,
        compilation_config: CompilationConfig | None = None,
        *,
        force_enable: bool = False,
    ) -> Sm86ShortcutMoEOverlap | None:
        if not force_enable:
            if not sm86_shortcut_moe_overlap_enabled():
                return None
            if not (
                current_platform.is_cuda()
                and current_platform.is_device_capability_family(80)
            ):
                return None
        name = f"{prefix}.sm86_shortcut_overlap"
        max_tokens = (
            getattr(compilation_config, "max_cudagraph_capture_size", None) or 0
            if compilation_config is not None
            else 0
        )
        obj = cls(mlp, name, max_tokens)
        if compilation_config is not None:
            compilation_config.static_forward_context[name] = obj
        logger.info_once(
            "NemoChonk SM86 shortcut-MoE side-stream overlap enabled "
            "(prologue + shared_experts on side stream; experts + collectives "
            "strictly on main stream; %s=1)",
            ENV_NAME,
        )
        return obj

    def fork_prologue(self, shortcut: torch.Tensor) -> None:
        assert self._prologue_state is None, "overlapping prologue fork before join"
        if not self.side_stream_eligible(shortcut):
            routed_in, router_logits = self.mlp.routed_prologue(shortcut, None)
            self._prologue_state = (routed_in, router_logits, None)
            return
        main = current_stream()
        side = _get_side_stream(shortcut.device)
        fork_ev = torch.cuda.Event()
        done_ev = torch.cuda.Event()
        fork_ev.record(main)
        with torch.cuda.stream(side):
            side.wait_event(fork_ev)
            routed_in, router_logits = self.mlp.routed_prologue(shortcut, None)
            done_ev.record(side)
        self._prologue_state = (routed_in, router_logits, done_ev)

    def join_prologue(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._prologue_state is not None, "prologue join without fork"
        routed_in, router_logits, done_ev = self._prologue_state
        self._prologue_state = None
        if done_ev is not None:
            main = current_stream()
            main.wait_event(done_ev)
            routed_in.record_stream(main)
            router_logits.record_stream(main)
        return routed_in, router_logits

    def fork_shared(self, ffn_input: torch.Tensor) -> None:
        assert self._shared_state is None, "overlapping shared fork before join"
        if not self.side_stream_eligible(ffn_input):
            shared_out = self.shared_partial(ffn_input)
            self._shared_state = (shared_out, None)
            return
        main = current_stream()
        side = _get_side_stream(ffn_input.device)
        fork_ev = torch.cuda.Event()
        done_ev = torch.cuda.Event()
        fork_ev.record(main)
        with torch.cuda.stream(side):
            side.wait_event(fork_ev)
            shared_out = self.shared_partial(ffn_input)
            done_ev.record(side)
        self._shared_state = (shared_out, done_ev)

    def join_shared(self) -> torch.Tensor:
        assert self._shared_state is not None, "shared join without fork"
        shared_out, done_ev = self._shared_state
        self._shared_state = None
        if done_ev is not None:
            main = current_stream()
            main.wait_event(done_ev)
            shared_out.record_stream(main)
        return shared_out


def _resolve_controller(layer_name: LayerNameType) -> Sm86ShortcutMoEOverlap:
    name = _resolve_layer_name(layer_name)
    ctx = get_forward_context()
    obj = ctx.no_compile_layers[name]
    assert isinstance(obj, Sm86ShortcutMoEOverlap)
    return obj


def _prologue_fork(
    shortcut: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    _resolve_controller(layer_name).fork_prologue(shortcut)
    return shortcut.new_empty((0,), dtype=torch.int8)


def _prologue_fork_fake(
    shortcut: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return shortcut.new_empty((0,), dtype=torch.int8)


def _prologue_join(
    token: torch.Tensor,
    main_dep: torch.Tensor,
    layer_name: LayerNameType,
    latent_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del token, main_dep, latent_size, num_experts
    return _resolve_controller(layer_name).join_prologue()


def _prologue_join_fake(
    token: torch.Tensor,
    main_dep: torch.Tensor,
    layer_name: LayerNameType,
    latent_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del token, layer_name
    num_tokens = main_dep.shape[0]
    return (
        main_dep.new_empty((num_tokens, latent_size)),
        main_dep.new_empty((num_tokens, num_experts), dtype=torch.float32),
    )


def _shared_fork(
    ffn_input: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    _resolve_controller(layer_name).fork_shared(ffn_input)
    return ffn_input.new_empty((0,), dtype=torch.int8)


def _shared_fork_fake(
    ffn_input: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return ffn_input.new_empty((0,), dtype=torch.int8)


def _shared_join(
    token: torch.Tensor,
    routed_dep: torch.Tensor,
    layer_name: LayerNameType,
    hidden_size: int,
) -> torch.Tensor:
    del token, routed_dep, hidden_size
    return _resolve_controller(layer_name).join_shared()


def _shared_join_fake(
    token: torch.Tensor,
    routed_dep: torch.Tensor,
    layer_name: LayerNameType,
    hidden_size: int,
) -> torch.Tensor:
    del token, layer_name
    return routed_dep.new_empty((routed_dep.shape[0], hidden_size))


direct_register_custom_op(
    op_name="nemochonk_sm86_shortcut_prologue_fork",
    op_func=_prologue_fork,
    fake_impl=_prologue_fork_fake,
)
direct_register_custom_op(
    op_name="nemochonk_sm86_shortcut_prologue_join",
    op_func=_prologue_join,
    fake_impl=_prologue_join_fake,
)
direct_register_custom_op(
    op_name="nemochonk_sm86_shared_experts_fork",
    op_func=_shared_fork,
    fake_impl=_shared_fork_fake,
)
direct_register_custom_op(
    op_name="nemochonk_sm86_shared_experts_join",
    op_func=_shared_join,
    fake_impl=_shared_join_fake,
)


def encode_overlap_layer_name(name: str) -> LayerNameType:
    return _encode_layer_name(name)
