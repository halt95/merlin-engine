# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""On-the-fly RoPE cos/sin computation for Hy4 Flash target and DFly2 draft.

Replaces the ``[max_model_len, rotary_dim]`` cos/sin table (32 MiB per
distinct ``rope_theta`` at 262K, 128 MiB at 1M; 64 MiB / 256 MiB per card
for sparse + SWA) with a 128-byte FP32 ``inv_freq`` buffer and per-step
cos/sin calculation inside an opaque custom op, then calls the stock
``rotary_embedding`` kernel with step-local indices ``0..num_tokens-1``.
Off leaves stock ``get_rope`` untouched.

Hy4 Flash (``MERLIN_HY4_ROPE_ON_THE_FLY=1``): the rows equal the table's bit for bit on a
card for all 1,048,576 positions (RTX 3090, 2026-12-27), and replies were the same on four
RTX 3090.
Muse Glimmer (``MERLIN_MUSE_ROPE_ON_THE_FLY=1``): the rows and the rotation are equal too,
but the compiled model gave other replies (two RTX 3090, 2026-12-27). Starts with equal settings can differ
too, so the cause is open.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

ENV_NAME = "MERLIN_HY4_ROPE_ON_THE_FLY"
MUSE_ENV_NAME = "MERLIN_MUSE_ROPE_ON_THE_FLY"


class _RopeForwardScope:
    """Per-model-invocation cache for immutable ``positions`` and shared ``inv_freq``."""

    __slots__ = (
        "positions",
        "cos_sin",
        "step_pos",
        "inv_freqs",
        "cos_sin_hits",
        "cos_sin_misses",
        "step_pos_hits",
        "step_pos_misses",
    )

    def __init__(self, positions: torch.Tensor) -> None:
        self.positions = positions
        self.cos_sin: dict[Any, torch.Tensor] = {}
        self.step_pos: dict[Any, torch.Tensor] = {}
        self.inv_freqs: list[torch.Tensor] = []
        self.cos_sin_hits: int = 0
        self.cos_sin_misses: int = 0
        self.step_pos_hits: int = 0
        self.step_pos_misses: int = 0


_ACTIVE_ROPE_SCOPE: ContextVar[_RopeForwardScope | None] = ContextVar(
    "_merlin_hy4_rope_scope", default=None
)


def rope_on_the_fly_enabled() -> bool:
    """Strict 0/1 check for MERLIN_HY4_ROPE_ON_THE_FLY (default off)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered(ENV_NAME))


@contextmanager
def rope_forward_scope(positions: torch.Tensor):
    """Scope per-step RoPE cos/sin and step_pos reuse to one model invocation.

    Only callers that own an immutable ``positions`` tensor across their layer
    loop (``HYV4FlashModel.forward``, ``HYV4DFlyModel.forward``) enter this
    scope. Outside it, or when a caller passes a different ``positions``
    object, ``OnTheFlyRotaryEmbedding`` takes the uncached path.
    """
    if torch.compiler.is_compiling():
        yield None
        return
    scope = _RopeForwardScope(positions)
    token = _ACTIVE_ROPE_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _ACTIVE_ROPE_SCOPE.reset(token)


def share_hy4_rope_inv_freq(module: nn.Module) -> int:
    """Alias byte-identical ``inv_freq`` buffers across ``OnTheFlyRotaryEmbedding`` layers.

    Only aliases two modules when their ``inv_freq`` tensors have matching
    ``(rotary_dim, dtype, device, shape)`` AND identical raw bytes. Never
    aliases buffers that differ by even one bit (e.g. after a dtype cast or
    different initialization devices). Returns the number of layers aliased.
    """
    canonical: dict[
        tuple[int, torch.dtype, torch.device, tuple[int, ...]],
        list[torch.Tensor],
    ] = {}
    aliased = 0
    for sub in module.modules():
        if not isinstance(sub, OnTheFlyRotaryEmbedding):
            continue
        buf = sub.inv_freq
        bucket_key = (sub.rotary_dim, buf.dtype, buf.device, tuple(buf.shape))
        bucket = canonical.setdefault(bucket_key, [])
        buf_bytes = buf.detach().contiguous().view(torch.uint8)
        matched = None
        for existing in bucket:
            if existing is buf:
                matched = existing
                break
            if torch.equal(
                buf_bytes, existing.detach().contiguous().view(torch.uint8)
            ):
                matched = existing
                break
        if matched is None:
            bucket.append(buf)
        elif matched is not buf:
            sub.inv_freq = matched
            aliased += 1
    return aliased


def _is_cuda_capturing(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and torch.cuda.is_current_stream_capturing()


def _hy4_rope_cos_sin_impl(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    t = positions.flatten().to(torch.float32)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return torch.cat((cos, sin), dim=-1).to(out_dtype)


def _hy4_rope_cos_sin_fake(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return positions.new_empty(
        (positions.flatten().shape[0], inv_freq.shape[0] * 2),
        dtype=out_dtype,
    )


direct_register_custom_op(
    op_name="hy4_rope_cos_sin",
    op_func=_hy4_rope_cos_sin_impl,
    fake_impl=_hy4_rope_cos_sin_fake,
    dispatch_key="CompositeExplicitAutograd",
)


class OnTheFlyRotaryEmbedding(RotaryEmbedding):
    """Default RotaryEmbedding that computes per-step cos/sin on the fly.

    Avoids allocating the ``[max_position_embeddings, rotary_dim]`` cache
    table: same ``inv_freq``, same FP32 outer product + ``cos``/``sin`` +
    ``cat`` + cast, and same ``ops.rotary_embedding`` / ``forward_static``
    rotation kernel. What that was compared on: see the top of this file.
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
            init_cache=False,
        )
        self.inv_freq: torch.Tensor
        self.register_buffer(
            "inv_freq", self._compute_inv_freq(self.base), persistent=False
        )

    def _match_inv_freq_device(self, device: torch.device) -> torch.Tensor:
        inv_freq = self.inv_freq
        if inv_freq.device == device:
            return inv_freq
        inv_freq = inv_freq.to(device)
        if torch.compiler.is_compiling():
            return inv_freq
        self.inv_freq = inv_freq
        return inv_freq

    def compute_cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Compute ``[num_tokens, rotary_dim]`` cos/sin rows for ``positions``.

        Reuses a previously computed tensor only inside an active
        ``rope_forward_scope(positions)`` where ``positions`` is the scope's
        exact immutable tensor object and the layer's resolved ``inv_freq``
        buffer shares identical storage, layout, dtype and device. Keeps
        ``inv_freq`` alive on the scope for the duration of the invocation so
        its storage address cannot be recycled. Outside that scope (or while
        compiling), always runs the uncached op.
        """
        inv_freq = self._match_inv_freq_device(positions.device)
        scope = (
            None if torch.compiler.is_compiling() else _ACTIVE_ROPE_SCOPE.get()
        )
        if scope is not None and positions is scope.positions:
            key = (
                inv_freq.data_ptr(),
                tuple(inv_freq.shape),
                tuple(inv_freq.stride()),
                inv_freq.dtype,
                inv_freq.device,
                dtype,
                _is_cuda_capturing(positions),
            )
            cached = scope.cos_sin.get(key)
            if cached is not None:
                scope.cos_sin_hits += 1
                return cached
            cos_sin = torch.ops.vllm.hy4_rope_cos_sin(
                positions, inv_freq, dtype
            )
            scope.inv_freqs.append(inv_freq)
            scope.cos_sin[key] = cos_sin
            scope.cos_sin_misses += 1
            return cos_sin
        return torch.ops.vllm.hy4_rope_cos_sin(positions, inv_freq, dtype)

    @staticmethod
    def _step_positions(positions: torch.Tensor) -> torch.Tensor:
        scope = (
            None if torch.compiler.is_compiling() else _ACTIVE_ROPE_SCOPE.get()
        )
        if scope is not None:
            key = (
                tuple(positions.shape),
                positions.device,
                _is_cuda_capturing(positions),
            )
            step_pos = scope.step_pos.get(key)
            if step_pos is not None:
                scope.step_pos_hits += 1
                return step_pos
            step_pos = torch.arange(
                positions.numel(), device=positions.device, dtype=torch.int64
            ).reshape(positions.shape)
            scope.step_pos[key] = step_pos
            scope.step_pos_misses += 1
            return step_pos
        return torch.arange(
            positions.numel(), device=positions.device, dtype=torch.int64
        ).reshape(positions.shape)

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cos_sin = self.compute_cos_sin(positions, query.dtype)
        return self.forward_static(
            self._step_positions(positions),
            query,
            key,
            self.head_size,
            self.rotary_dim,
            cos_sin,
            self.is_neox_style,
        )

    def forward_cuda(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from vllm import _custom_ops as ops

        cos_sin = self.compute_cos_sin(positions, query.dtype)
        ops.rotary_embedding(
            self._step_positions(positions),
            query,
            key,
            self.head_size,
            cos_sin,
            self.is_neox_style,
        )
        return query, key

    def forward_hip(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.forward_cuda(positions, query, key)

    def forward_cpu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from vllm import _custom_ops as ops

        cos_sin = self.compute_cos_sin(positions, query.dtype)
        ops.rotary_embedding(
            self._step_positions(positions),
            query,
            key,
            self.head_size,
            cos_sin,
            self.is_neox_style,
        )
        return query, key

    def get_cos_sin(self, seqlen: int) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(
            seqlen, device=self.inv_freq.device, dtype=torch.int64
        )
        cos_sin = self.compute_cos_sin(positions, self.dtype)
        cos, sin = cos_sin.chunk(2, dim=-1)
        return cos, sin

    def apply_cos_sin(
        self,
        cos_sin: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        step_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Rotate ``query`` (and ``key``) with precomputed per-step ``cos_sin``
        rows using the same op dispatch as stock ``RotaryEmbedding`` so compiled
        Inductor, eager CUDA ``vllm_c`` and CPU paths all match the table
        bit-for-bit."""
        if cos_sin.dtype != query.dtype:
            cos_sin = cos_sin.to(query.dtype)
        if step_pos is None:
            step_pos = torch.arange(
                cos_sin.shape[0], device=cos_sin.device, dtype=torch.int64
            )
        if query.is_cuda:
            from vllm import ir

            compiling = torch.compiler.is_compiling()
            if key is None:
                query_out = ir.ops.rotary_embedding_query_only.maybe_inplace(
                    step_pos,
                    query,
                    self.head_size,
                    cos_sin,
                    self.is_neox_style,
                )
                if compiling:
                    return query_out, None
                if query_out is not query:
                    query.copy_(query_out)
                return query, None
            query_out, key_out = ir.ops.rotary_embedding.maybe_inplace(
                step_pos,
                query,
                key,
                self.head_size,
                cos_sin,
                self.is_neox_style,
            )
            if compiling:
                return query_out, key_out
            if query_out is not query:
                query.copy_(query_out)
                key.copy_(key_out)
            return query, key
        if (
            self._forward_method == self.forward_cpu
            and not torch.compiler.is_compiling()
            and not torch._subclasses.fake_tensor.is_fake(query)
        ):
            from vllm import _custom_ops as ops

            ops.rotary_embedding(
                step_pos,
                query,
                key,
                self.head_size,
                cos_sin,
                self.is_neox_style,
            )
            return query, key
        from vllm import ir

        if key is None:
            return (
                ir.ops.rotary_embedding_query_only(
                    step_pos,
                    query,
                    self.head_size,
                    cos_sin,
                    self.is_neox_style,
                ),
                None,
            )
        return ir.ops.rotary_embedding(
            step_pos,
            query,
            key,
            self.head_size,
            cos_sin,
            self.is_neox_style,
        )


def get_hy4_rope(
    head_size: int,
    max_position: int,
    rope_parameters: dict[str, Any] | None = None,
    is_neox_style: bool = False,
    dtype: torch.dtype | None = None,
) -> RotaryEmbedding:
    """Build Hy4 Flash RoPE: on-the-fly when MERLIN_HY4_ROPE_ON_THE_FLY=1,
    else stock ``get_rope``."""
    if not rope_on_the_fly_enabled():
        return get_rope(
            head_size,
            max_position=max_position,
            rope_parameters=rope_parameters,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
    params = rope_parameters or {}
    scaling_type = params.get("rope_type", "default")
    if (
        scaling_type != "default"
        or "mrope_section" in params
        or params.get("use_fope", False)
    ):
        stand_down(
            logger,
            ENV_NAME,
            "the model's RoPE is not the plain 1-D kind (scaled, M-RoPE or FoPE)",
            "the stock RoPE with a table for the whole context",
        )
        return get_rope(
            head_size,
            max_position=max_position,
            rope_parameters=rope_parameters,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
    if dtype is None:
        dtype = torch.get_default_dtype()
    base = params.get("rope_theta", 10000)
    if rotary_dim := params.get("rope_dim", None):
        pass
    else:
        partial_rotary_factor = params.get("partial_rotary_factor", 1.0)
        if partial_rotary_factor <= 0.0 or partial_rotary_factor > 1.0:
            raise ValueError(
                f"{partial_rotary_factor=} must be between 0.0 and 1.0"
            )
        rotary_dim = int(head_size * partial_rotary_factor)
    return OnTheFlyRotaryEmbedding(
        head_size=head_size,
        rotary_dim=rotary_dim,
        max_position_embeddings=max_position,
        base=base,
        is_neox_style=is_neox_style,
        dtype=dtype,
    )


def muse_rope_on_the_fly_enabled() -> bool:
    """Strict 0/1 check for MERLIN_MUSE_ROPE_ON_THE_FLY (default off)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered(MUSE_ENV_NAME))


def _muse_rope_rotation_path_enabled() -> bool:
    """Whether a Muse rotation path with matching arithmetic is active."""
    from vllm.merlin.envs import read_registered

    return bool(
        read_registered("MERLIN_MUSE_ROPE_ONCE")
        or read_registered("MERLIN_MUSE_QK_ROPE_FUSE")
    )


def is_muse_dflash_target(vllm_config: Any = None) -> bool:
    """True when the current VllmConfig targets Muse Glimmer.

    Callers must check ``muse_rope_on_the_fly_enabled()`` first so the
    default-off path never touches config lookup.
    """
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.qwen35_series import MUSE_GLIMMER_ARCHS

    cfg = (
        vllm_config
        if vllm_config is not None
        else get_current_vllm_config_or_none()
    )
    if cfg is None:
        return False
    spec_cfg = getattr(cfg, "speculative_config", None)
    target = getattr(spec_cfg, "target_model_config", None)
    if target is None:
        target = getattr(cfg, "model_config", None)
    return getattr(target, "architecture", None) in MUSE_GLIMMER_ARCHS


def get_muse_rope(
    head_size: int,
    max_position: int,
    rope_parameters: dict[str, Any] | None = None,
    is_neox_style: bool = True,
    dtype: torch.dtype | None = None,
    layer_rope_theta: float | None = None,
) -> RotaryEmbedding:
    """Build Muse Glimmer RoPE: on-the-fly when MERLIN_MUSE_ROPE_ON_THE_FLY=1,
    else stock ``get_rope``.

    Fails closed (logs a warning via ``stand_down`` and returns stock
    ``get_rope``) if neither ``MERLIN_MUSE_ROPE_ONCE`` nor
    ``MERLIN_MUSE_QK_ROPE_FUSE`` is on, if
    rope scaling is not plain 1-D ``default``, if M-RoPE / FoPE is configured,
    or if ``rope_theta`` / ``layer_rope_theta`` is not a positive finite number
    matching ``rope_parameters``.
    """
    if not muse_rope_on_the_fly_enabled():
        return get_rope(
            head_size,
            max_position=max_position,
            rope_parameters=rope_parameters,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
    if not _muse_rope_rotation_path_enabled():
        stand_down(
            logger,
            MUSE_ENV_NAME,
            "requires MERLIN_MUSE_ROPE_ONCE=1 or MERLIN_MUSE_QK_ROPE_FUSE=1",
            "the stock RoPE with a table for the whole context",
        )
        return get_rope(
            head_size,
            max_position=max_position,
            rope_parameters=rope_parameters,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
    params = rope_parameters or {}
    scaling_type = params.get("rope_type", "default")
    if (
        scaling_type != "default"
        or "mrope_section" in params
        or params.get("use_fope", False)
    ):
        stand_down(
            logger,
            MUSE_ENV_NAME,
            "the model's RoPE is not the plain 1-D kind (scaled, M-RoPE or FoPE)",
            "the stock RoPE with a table for the whole context",
            detail=f"rope_type={scaling_type!r}",
        )
        return get_rope(
            head_size,
            max_position=max_position,
            rope_parameters=rope_parameters,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
    base = params.get("rope_theta", 10000)
    if (
        not isinstance(base, (int, float))
        or isinstance(base, bool)
        or not math.isfinite(base)
        or base <= 0
    ):
        stand_down(
            logger,
            MUSE_ENV_NAME,
            "rope_theta is not a positive finite number",
            "the stock RoPE with a table for the whole context",
            detail=f"rope_theta={base!r}",
        )
        return get_rope(
            head_size,
            max_position=max_position,
            rope_parameters=rope_parameters,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
    if layer_rope_theta is not None and (
        not isinstance(layer_rope_theta, (int, float))
        or isinstance(layer_rope_theta, bool)
        or not math.isfinite(layer_rope_theta)
        or layer_rope_theta <= 0
        or float(layer_rope_theta) != float(base)
    ):
        stand_down(
            logger,
            MUSE_ENV_NAME,
            "layer_rope_theta is not positive or differs from rope_parameters rope_theta",
            "the stock RoPE with a table for the whole context",
            detail=f"layer_rope_theta={layer_rope_theta!r}, rope_theta={base!r}",
        )
        return get_rope(
            head_size,
            max_position=max_position,
            rope_parameters=rope_parameters,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
    if dtype is None:
        dtype = torch.get_default_dtype()
    if rotary_dim := params.get("rope_dim", None):
        pass
    else:
        partial_rotary_factor = params.get("partial_rotary_factor", 1.0)
        if partial_rotary_factor <= 0.0 or partial_rotary_factor > 1.0:
            raise ValueError(
                f"{partial_rotary_factor=} must be between 0.0 and 1.0"
            )
        rotary_dim = int(head_size * partial_rotary_factor)
    logger.info_once(
        "%s=1 active: cos/sin of each step's positions instead of a table for %d positions",
        MUSE_ENV_NAME,
        max_position,
    )
    return OnTheFlyRotaryEmbedding(
        head_size=head_size,
        rotary_dim=rotary_dim,
        max_position_embeddings=max_position,
        base=base,
        is_neox_style=is_neox_style,
        dtype=dtype,
    )
