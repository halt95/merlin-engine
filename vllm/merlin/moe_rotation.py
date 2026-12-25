# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Local TP-aligned Hadamard rotation of routed-expert activations.

A rotated pack stores its routed experts rotated:
the gate/up weights take a block rotation of the hidden input
(``pre_block``, the whole hidden size on Qwen4: 2048) and the down weights take a
block rotation of the SwiGLU output (``post_block``: 256 for TP1/TP2 packs, 128
for TP1/TP2/TP4 packs). The product is unchanged,

    (x Q)(W Q)^T = x W^T          with  Q orthogonal,

so the layer's output is the same up to fp rounding while the quantiser sees
weights and activations without outlier channels. The weights carry their half
of every rotation, so the engine applies only the activation half, a
Sylvester-Hadamard transform with the 1 / sqrt(block) scale:

* before gate/up, on the layer input, out of place (the router and the shared
  expert read the same tensor unrotated); on the FP32 Triton backend for
  official Qwen 4 (256 experts, ``M <= 64``, ``M * topk <= 512``), fused
  horizontally with align into one Triton launch
  (``fwht_fp32_and_qwen4_align``); wider batches (``M > 64``) fall back
  explicitly to standalone pre-FWHT plus stock align;
* after SwiGLU, before down, in place on the activation cache; on the FP32
  Triton backend for stock unclamped SILU, fused with ``silu_and_mul`` into one
  Triton launch (``silu_and_mul_fwht_fp32``) at every ``M``.

Both are blocks of ``pre_block`` / ``post_block`` contiguous channels of the rank's
own tensor. ``post_block`` divides the rank's intermediate slice at every TP size
the pack allows (``post_tp_max``), so no rank reads a channel of another's slice
and nothing is communicated. The random signs that make the post-SwiGLU rotation a
randomised Hadamard are folded into the up weights offline (z * s = silu(g) *
(u * s)), so no sign vector runs online.

The switch is the pack, not an environment variable: ``config.json`` carries
``quantization_config.merlin_moe_rotation`` (schema in ``SCHEMA_DOC`` below). A
pack without that key resolves to ``None`` and every hook in the engine is a
single ``is None`` test: its behaviour is byte-identical to a build without this
module.

The transform is FP32 end to end (at least as accurate as the FP32
reference). ``MERLIN_MOE_ROT_BACKEND`` picks the backend:

* ``auto`` (default): the FP32 Triton butterfly (``moe_rotation_fp32.fwht_fp32``
  and its fused ``silu_and_mul_fwht_fp32`` / ``fwht_fp32_and_qwen4_align``
  kernels) on a CUDA tensor, the torch FP32 butterfly (``fwht_torch``) elsewhere.
  Every FP32 Triton path is bit-identical to the unfused reference (same passes,
  same pairing, the same FP32 scale, same rounding points).
* ``fp32``: the Triton kernels always (an error where Triton cannot run).
* ``torch``: the torch FP32 butterfly (the reference).
* ``hadacore``: the HadaCore op, opt-in only. It rounds to BF16 after every MMA pass
  and scales by a BF16-rounded constant, so it is NOT the FP32 reference; it never
  runs unless named. A missing op is an error, never a silent fallback.

All are launch-only (no host sync, no data-dependent shapes), so they are CUDA-graph
safe; the out-of-place transform allocates one [M, K] tensor from the graph's pool.

Refusals (no silent garbage: a rotated pack served without this path gave
KLD 4.78):

* a malformed record, a pack the run cannot serve (TP above ``tp_max``, a block
  that does not tile the shard, a non-Marlin WNA16 backend, a non-WNA16 MoE scheme,
  batched/all2all Marlin experts, LoRA) is a ``MoERotationError`` at model build;
* after load, ``verify_loaded_model`` checks that every routed-expert layer the record
  names runs a Marlin expert kernel holding this record (and that a drafter holds
  none). Cold/host expert offload is refused, except on Hy4 Flash, where every split
  layer in ``cold_experts`` must be bound to a verified rotated layer (and the unproven
  ``MERLIN_HY4_CHAIN_MOE`` split align stays refused); anything else is refused before
  the first request;
* ``MERLIN_MOE_ROT_BACKEND`` set to anything but ``auto`` with a pack that carries no
  record is refused (``check_backend_forced``): the caller asked for a rotation the
  pack does not have.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass

import torch

SCHEMA_KEY = "merlin_moe_rotation"
SCHEMA_VERSION = 1
BACKENDS = ("auto", "fp32", "torch", "hadacore")
ENV = "MERLIN_MOE_ROT_BACKEND"
_MAX_BLOCK = 1 << 15  # HadaCore's largest size
PRE_ALIGN_MAX_ROWS = 64
PRE_ALIGN_MAX_IDS = 512

SCHEMA_DOC = """\
quantization_config.merlin_moe_rotation = {
  "version": 1,
  "kind": "local_hadamard",
  "layers": "all" | [layer index, ...],     # decoder layers whose routed experts are rotated
  "pre":  {"block": 2048},                  # before gate/up; 0 / absent = off
  "post": {"block": 256, "tp_max": 2,       # before down; block divides I / tp_max
           "signs": {"algo": "pcg64-bits-v1", "seed": 1, "sha256": "..."}},
  "transform": "sylvester_orthonormal"
}
"""

_DECODER_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_NON_TARGET = re.compile(r"(?:^|\.)(mtp|mtp_layers|draft|draft_model|dflash\w*|eagle\w*)(?:\.|$)")


class MoERotationError(ValueError):
    """A malformed rotation record, or a pack the running setup cannot serve."""


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


@dataclass(frozen=True)
class MoERotation:
    """The rotation record of a pack (one per pack, shared by its layers)."""

    pre_block: int  # 0 = no rotation before gate/up
    post_block: int  # 0 = no rotation before down
    post_tp_max: int  # largest TP size the post blocks stay inside a shard for
    layers: frozenset[int] | None  # None = every decoder layer
    fingerprint: str  # sha256 prefix of the canonical record, for logs
    hidden_size: int | None = None  # the record's model shapes, when it names them
    intermediate_size: int | None = None

    @classmethod
    def from_config(cls, record: dict) -> MoERotation:
        if not isinstance(record, dict):
            raise MoERotationError(f"{SCHEMA_KEY} must be an object, got {type(record).__name__}")
        if record.get("version") != SCHEMA_VERSION:
            raise MoERotationError(
                f"{SCHEMA_KEY}.version {record.get('version')!r} is not supported "
                f"(this engine reads version {SCHEMA_VERSION})"
            )
        if record.get("kind", "local_hadamard") != "local_hadamard":
            raise MoERotationError(f"{SCHEMA_KEY}.kind {record.get('kind')!r} is not supported")
        if record.get("transform", "sylvester_orthonormal") != "sylvester_orthonormal":
            raise MoERotationError(
                f"{SCHEMA_KEY}.transform {record.get('transform')!r} is not supported; "
                "only the orthonormal Sylvester Hadamard transform runs online"
            )
        pre = int((record.get("pre") or {}).get("block", 0))
        post_rec = record.get("post") or {}
        post = int(post_rec.get("block", 0))
        tp_max = int(post_rec.get("tp_max", 1))
        for name, b in (("pre", pre), ("post", post)):
            if b != 0 and (not _is_pow2(b) or b > _MAX_BLOCK):
                raise MoERotationError(
                    f"{SCHEMA_KEY}.{name}.block {b} must be a power of two <= {_MAX_BLOCK}"
                )
        if pre == 0 and post == 0:
            raise MoERotationError(f"{SCHEMA_KEY} rotates nothing (pre and post blocks are 0)")
        if tp_max < 1:
            raise MoERotationError(f"{SCHEMA_KEY}.post.tp_max must be >= 1, got {tp_max}")
        layers = record.get("layers", "all")
        if layers == "all":
            layer_set = None
        elif isinstance(layers, (list, tuple)) and all(isinstance(i, int) for i in layers):
            layer_set = frozenset(int(i) for i in layers)
        else:
            raise MoERotationError(f"{SCHEMA_KEY}.layers must be 'all' or a list of ints")
        shapes = {}
        for key in ("hidden_size", "intermediate_size"):
            v = record.get(key)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
                raise MoERotationError(f"{SCHEMA_KEY}.{key} must be a positive int, got {v!r}")
            shapes[key] = v
        canon = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return cls(
            pre_block=pre,
            post_block=post,
            post_tp_max=tp_max,
            layers=layer_set,
            fingerprint=hashlib.sha256(canon.encode()).hexdigest()[:12],
            **shapes,
        )

    def applies_to(self, layer_name: str) -> bool:
        """Whether the routed experts at ``layer_name`` carry the rotation.
        Speculative / draft-head modules never do (the tool rotates the main
        decoder only)."""
        if _NON_TARGET.search(layer_name):
            return False
        if self.layers is None:
            return True
        m = _DECODER_LAYER.search(layer_name)
        return m is not None and int(m.group(1)) in self.layers

    def validate_shard(
        self,
        hidden_size: int,
        intermediate_local: int,
        tp_size: int = 1,
        intermediate_unpadded: int | None = None,
    ) -> None:
        """Raise unless this rank's tensors hold whole rotation blocks and the
        post blocks stay inside the rank's slice at this TP size. Padded columns
        would join a block without being part of the rotated activation."""
        if intermediate_unpadded is not None and intermediate_unpadded != intermediate_local:
            raise MoERotationError(
                f"rotated pack: the intermediate slice is padded ({intermediate_unpadded} "
                f"-> {intermediate_local}); the post-SwiGLU rotation needs the real width"
            )
        if self.hidden_size is not None and hidden_size != self.hidden_size:
            raise MoERotationError(
                f"rotated pack: the record was built for hidden size {self.hidden_size}, "
                f"this model's routed experts have {hidden_size}"
            )
        if (
            self.intermediate_size is not None
            and intermediate_local * tp_size != self.intermediate_size
        ):
            raise MoERotationError(
                f"rotated pack: the record was built for expert intermediate size "
                f"{self.intermediate_size}, this run has {intermediate_local} x TP{tp_size}"
            )
        if self.pre_block and hidden_size % self.pre_block:
            raise MoERotationError(
                f"rotated pack: hidden size {hidden_size} is not a multiple of the "
                f"pre-gate block {self.pre_block}"
            )
        if self.post_block:
            if tp_size > self.post_tp_max:
                raise MoERotationError(
                    f"rotated pack: post-SwiGLU block {self.post_block} was built for "
                    f"TP <= {self.post_tp_max}; this run is TP{tp_size}. Serve it at "
                    f"TP <= {self.post_tp_max} or use a pack rotated with a smaller block."
                )
            if intermediate_local % self.post_block:
                raise MoERotationError(
                    f"rotated pack: this rank's intermediate slice {intermediate_local} "
                    f"is not a multiple of the post-SwiGLU block {self.post_block} "
                    f"(TP{tp_size}); a block would straddle two ranks"
                )


def from_quant_config_dict(config: dict | None) -> MoERotation | None:
    """The rotation record of a pack's ``quantization_config`` dict, or None.
    ``None`` is the only value a pack without the key produces."""
    if not config or SCHEMA_KEY not in config:
        return None
    return MoERotation.from_config(config[SCHEMA_KEY])


def resolve(config: dict | None, layer_name: str) -> MoERotation | None:
    """The rotation for the routed experts at ``layer_name``, or None."""
    rot = from_quant_config_dict(config)
    if rot is None or not rot.applies_to(layer_name):
        return None
    return rot


# ---------------------------------------------------------------------------
# The transform
# ---------------------------------------------------------------------------


def _backend_setting() -> str:
    import vllm.envs as envs

    return envs.MERLIN_MOE_ROT_BACKEND


def hadamard_matrix(size: int, dtype=torch.float32, device=None) -> torch.Tensor:
    """Orthonormal Sylvester matrix ``H_size / sqrt(size)`` (the reference)."""
    if not _is_pow2(size):
        raise ValueError(f"Hadamard size must be a power of two, got {size}")
    work = torch.float64 if dtype == torch.float64 else torch.float32
    h = torch.ones(1, 1, dtype=work, device=device)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(size)).to(dtype)


def fwht_torch(x: torch.Tensor, block: int) -> torch.Tensor:
    """Block FWHT of the last dim of ``x`` in fp32 (log2(block) butterfly
    passes, no matrix), returned in ``x.dtype``. Exact orthonormal Sylvester
    transform; the reference every other backend is measured against."""
    if not _is_pow2(block):
        raise ValueError(f"block must be a power of two, got {block}")
    d = x.shape[-1]
    if d % block:
        raise ValueError(f"last dim {d} is not a multiple of block {block}")
    y = x.float().reshape(-1, block)
    h = 1
    while h < block:
        y = y.view(-1, block // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    y = y.reshape(-1, block) * (1.0 / math.sqrt(block))
    return y.reshape(x.shape).to(x.dtype)


def _hadacore_available() -> bool:
    return hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "hadacore_transform")


_HADACORE_WARNED = [False]


def _pick_backend(x: torch.Tensor) -> str:
    setting = _backend_setting()
    if setting not in BACKENDS:
        raise MoERotationError(f"{ENV}={setting!r}; use one of {BACKENDS}")
    if setting == "auto":
        return "fp32" if x.is_cuda else "torch"
    if setting == "hadacore":
        if not (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and _hadacore_available()):
            raise MoERotationError(
                f"{ENV}=hadacore needs a bf16/fp16 CUDA tensor and a build with the "
                "hadacore_transform op"
            )
        if not _HADACORE_WARNED[0]:
            _HADACORE_WARNED[0] = True
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "%s=hadacore: the HadaCore op rounds to BF16 between passes; it is "
                "not the FP32 reference. Unset it for the FP32 backend.",
                ENV,
            )
    return setting


def rotate(x: torch.Tensor, block: int) -> torch.Tensor:
    """Out-of-place block rotation of the last dim of ``x``: a new tensor."""
    if x.numel() == 0:
        return x
    backend = _pick_backend(x)
    if backend == "torch":
        return fwht_torch(x, block)
    if backend == "fp32":
        from vllm.merlin import moe_rotation_fp32

        return moe_rotation_fp32.fwht_fp32(x.contiguous(), block)
    from vllm import _custom_ops as ops

    y = ops.hadacore_transform(x.reshape(-1, block), inplace=False)
    return y.reshape(x.shape)


def rotate_(x: torch.Tensor, block: int) -> None:
    """In-place block rotation of the last dim of a contiguous ``x``."""
    if x.numel() == 0:
        return
    if not x.is_contiguous():
        raise MoERotationError("rotate_ needs a contiguous activation cache")
    backend = _pick_backend(x)
    if backend == "torch":
        x.copy_(fwht_torch(x, block))
        return
    if backend == "fp32":
        from vllm.merlin import moe_rotation_fp32

        moe_rotation_fp32.fwht_fp32(x, block, out=x)
        return
    from vllm import _custom_ops as ops

    flat = x.view(-1, block)
    # HadaCore pads and copies when numel is not a multiple of 256; then the
    # caller's buffer is not written in place, so write the result back.
    y = ops.hadacore_transform(flat, inplace=x.numel() % 256 == 0)
    if y.data_ptr() != flat.data_ptr():
        flat.copy_(y.reshape(flat.shape))


# ---------------------------------------------------------------------------
# The two engine hooks (called from fused_marlin_moe)
# ---------------------------------------------------------------------------


def rotate_input(rotation: MoERotation | None, hidden_states: torch.Tensor) -> torch.Tensor:
    """Pre-gate rotation: ``hidden_states`` itself without a rotation (the
    identical object), a rotated copy with one. Never writes ``hidden_states``."""
    if rotation is None or not rotation.pre_block:
        return hidden_states
    return rotate(hidden_states, rotation.pre_block)


def pre_align_applies(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    expert_map: torch.Tensor | None,
    *,
    ignore_invalid_experts: bool = True,
    pad_sorted_ids: bool = False,
    return_scatter_idx: bool = False,
) -> bool:
    """Whether ``fwht_fp32_and_qwen4_align`` applies to this MoE call.

    Covers official Qwen 4 (256 routed experts) decode and verify batches up to
    ``M = 64`` (``M * topk <= 512``, including c1 M=1, c1 DF2 K=7 M=8, c8 MTP
    M=32, and c8 DF2 K=7 M=64). Wider batches (``M > 64``) and non-Qwen4 models
    explicitly fall back to standalone pre-FWHT plus stock align."""
    from vllm.merlin import qwen4_decode_step as _step
    from vllm.merlin import qwen4_moe_align as _q4a

    is_qwen4 = _step.qwen4_official_built() or (_step.official_qwen4_process() is True)
    if not (is_qwen4 and num_experts == _q4a.QWEN4_ROUTED_EXPERTS and _q4a.align_fused_on()):
        return False
    if pad_sorted_ids or return_scatter_idx:
        return False
    if expert_map is not None and not ignore_invalid_experts:
        return False
    if not (
        topk_ids.dim() == 2
        and 1 <= topk_ids.shape[0] <= PRE_ALIGN_MAX_ROWS
        and 1 <= topk_ids.shape[1] <= _q4a.ALIGN_MAX_TOPK
        and topk_ids.numel() <= PRE_ALIGN_MAX_IDS
        and topk_ids.dtype in (torch.int32, torch.int64)
        and block_size in _q4a.ALIGN_BLOCKS
        and topk_ids.is_cuda
        and topk_ids.is_contiguous()
        and torch.version.hip is None
    ):
        return False
    if expert_map is not None and not (
        expert_map.shape == (_q4a.QWEN4_ROUTED_EXPERTS,)
        and expert_map.dtype == torch.int32
        and expert_map.is_cuda
        and expert_map.is_contiguous()
        and expert_map.device == topk_ids.device
    ):
        return False
    return True


def rotate_input_and_align(
    rotation: MoERotation | None,
    hidden_states: torch.Tensor,
    align_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    topk_ids: torch.Tensor,
    block_size_m: int,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Pre-gate rotation fused horizontally with single-CTA 256-expert align in
    one Triton launch when eligible (official Qwen 4, ``M <= 64``,
    ``M * topk <= 512``).

    Returns ``(hidden_states_out, aligned)``, where ``aligned`` is
    ``(sorted_token_ids, expert_ids, num_tokens_post_pad)`` if the fused
    kernel ran, or ``None`` for the explicit fallback where the caller runs
    ``align_fn`` itself. Never writes ``hidden_states``."""
    if rotation is None or not rotation.pre_block:
        return hidden_states, None
    if (
        hidden_states.ndim == 2
        and hidden_states.numel() > 0
        and hidden_states.is_contiguous()
        and hidden_states.shape[-1] % rotation.pre_block == 0
        and hidden_states.device == topk_ids.device
        and _pick_backend(hidden_states) == "fp32"
    ):
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size as _stock_align,
        )

        if align_fn is _stock_align and pre_align_applies(
            topk_ids,
            global_num_experts,
            block_size_m,
            expert_map,
            ignore_invalid_experts=True,
            pad_sorted_ids=False,
            return_scatter_idx=False,
        ):
            from vllm.merlin import moe_rotation_fp32

            return moe_rotation_fp32.fwht_fp32_and_qwen4_align(
                hidden_states,
                rotation.pre_block,
                topk_ids,
                block_size_m,
                expert_map,
                num_experts=global_num_experts,
            )
    return rotate(hidden_states, rotation.pre_block), None


@dataclass(frozen=True)
class ShapeLaunchPlan:
    """Per-shape MoE rotation + align + activation kernel launch plan."""

    label: str
    m: int
    topk: int
    num_experts: int
    num_layers: int
    pre_branch: str  # "fused_fwht_align" | "standalone_fwht" | "none"
    post_branch: str  # "fused_silu_fwht" | "standalone_fwht" | "none"
    unrotated_per_layer: int  # align + silu_and_mul launches on unrotated pack
    unfused_per_layer: int  # unrotated + standalone pre/post FWHT launches
    fused_per_layer: int  # fused rotated launches per MoE layer

    @property
    def unrotated_per_step(self) -> int:
        return self.unrotated_per_layer * self.num_layers

    @property
    def unfused_per_step(self) -> int:
        return self.unfused_per_layer * self.num_layers

    @property
    def fused_per_step(self) -> int:
        return self.fused_per_layer * self.num_layers

    @property
    def saved_vs_unfused_per_step(self) -> int:
        return self.unfused_per_step - self.fused_per_step

    @property
    def delta_vs_unrotated_per_step(self) -> int:
        return self.fused_per_step - self.unrotated_per_step


def describe_launch_plan(
    m: int,
    *,
    label: str = "",
    topk: int = 8,
    num_experts: int = 256,
    block_size_m: int = 8,
    num_layers: int = 40,
    has_pre: bool = True,
    has_post: bool = True,
    backend: str = "fp32",
    align_fused: bool = True,
    is_official_qwen4: bool = True,
) -> ShapeLaunchPlan:
    """Compute exact align + rotation + activation launch counts for a shape.

    Counts the launches owned by align, pre-FWHT, activation, and post-FWHT
    (GEMM1, GEMM2, and moe_sum are identical across all three paths).
    """
    from vllm.merlin import qwen4_moe_align as _q4a

    # Unrotated pack align launches: 1 when qwen4_moe_align applies (M <= 8),
    # 2 on stock ops.moe_align_block_size for num_experts > 64.
    stock_q4_align = (
        is_official_qwen4
        and align_fused
        and num_experts == _q4a.QWEN4_ROUTED_EXPERTS
        and 1 <= m <= _q4a.ALIGN_MAX_ROWS
        and 1 <= topk <= _q4a.ALIGN_MAX_TOPK
        and block_size_m in _q4a.ALIGN_BLOCKS
    )
    unrotated_align = 1 if stock_q4_align else (1 if num_experts <= 64 and m * topk < 1024 else 2)
    unrotated_per_layer = unrotated_align + 1  # +1 for silu_and_mul

    unfused_per_layer = unrotated_per_layer + int(has_pre) + int(has_post)

    can_fuse_pre = (
        has_pre
        and backend == "fp32"
        and is_official_qwen4
        and align_fused
        and num_experts == _q4a.QWEN4_ROUTED_EXPERTS
        and 1 <= m <= PRE_ALIGN_MAX_ROWS
        and 1 <= topk <= _q4a.ALIGN_MAX_TOPK
        and m * topk <= PRE_ALIGN_MAX_IDS
        and block_size_m in _q4a.ALIGN_BLOCKS
    )
    can_fuse_post = has_post and backend == "fp32"

    if not has_pre:
        pre_branch = "none"
        pre_align_launches = unrotated_align
    elif can_fuse_pre:
        pre_branch = "fused_fwht_align"
        pre_align_launches = 1
    else:
        pre_branch = "standalone_fwht"
        pre_align_launches = unrotated_align + 1

    if not has_post:
        post_branch = "none"
        post_act_launches = 1
    elif can_fuse_post:
        post_branch = "fused_silu_fwht"
        post_act_launches = 1
    else:
        post_branch = "standalone_fwht"
        post_act_launches = 2

    return ShapeLaunchPlan(
        label=label or f"M={m}",
        m=m,
        topk=topk,
        num_experts=num_experts,
        num_layers=num_layers,
        pre_branch=pre_branch,
        post_branch=post_branch,
        unrotated_per_layer=unrotated_per_layer,
        unfused_per_layer=unfused_per_layer,
        fused_per_layer=pre_align_launches + post_act_launches,
    )


DEFAULT_QWEN4_SHAPES: tuple[tuple[str, int], ...] = (
    ("c1 no-spec decode", 1),
    ("c1 MTP K=3 verify", 4),
    ("c1 DF2 K=7 verify / c8 decode", 8),
    ("c8 MTP K=3 verify", 32),
    ("c8 DF2 K=7 verify", 64),
    ("c24 DF2 K=7 verify (fallback)", 192),
    ("prefill chunk (fallback)", 512),
)


def per_shape_launch_report(
    shapes: tuple[tuple[str, int], ...] = DEFAULT_QWEN4_SHAPES,
    *,
    topk: int = 8,
    num_experts: int = 256,
    num_layers: int = 40,
) -> list[ShapeLaunchPlan]:
    """Return the per-shape launch-count plan across Qwen4 serving shapes."""
    return [
        describe_launch_plan(
            m, label=label, topk=topk, num_experts=num_experts, num_layers=num_layers
        )
        for label, m in shapes
    ]


def _stock_activation_config(
    activation_func: Callable[..., None] | None,
    default_activation: Callable[..., None],
):
    """If the wrapped activation is vLLM's stock ``apply_moe_activation``
    (either ``activation_func is None`` with an unpatched ``default_activation``
    or ``FusedMoEExpertsModular.activation``), return ``(True, config)``;
    otherwise ``(False, None)`` so custom or patched callbacks run as-is."""
    from vllm.model_executor.layers.fused_moe.activation import (
        apply_moe_activation as stock_apply,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEExpertsModular,
    )

    if activation_func is None:
        fn = getattr(default_activation, "func", default_activation)
        if fn is not stock_apply:
            return False, None
        kw = getattr(default_activation, "keywords", None) or {}
        return True, kw.get("activation_config")
    if getattr(activation_func, "__func__", None) is FusedMoEExpertsModular.activation:
        owner = getattr(activation_func, "__self__", None)
        return True, getattr(owner, "activation_config", None)
    return False, None


@functools.cache
def _say_fused(block: int) -> None:
    """One log line per block size, so a run shows which path it took."""
    from vllm.logger import init_logger

    init_logger(__name__).info("MoE rotation: clamped SwiGLU and rotation run as one kernel (block %d)", block)


def wrap_activation(
    rotation: MoERotation | None,
    activation_func: Callable[..., None] | None,
    default_activation: Callable[..., None],
) -> Callable[..., None] | None:
    """Post-SwiGLU rotation: fused into ``silu_and_mul`` on the FP32 Triton
    backend when eligible (bf16/fp16; ``fused_marlin_moe`` only serves
    bf16/fp16, and fp32 explicitly falls back to the unfused path), otherwise
    ``activation_func`` with in-place ``rotate_``. Returns the identical
    callable (or None) without a post block. ``default_activation`` runs when
    ``activation_func`` is None."""
    if rotation is None or not rotation.post_block:
        return activation_func
    block = rotation.post_block
    base = activation_func if activation_func is not None else default_activation
    is_stock, act_cfg = _stock_activation_config(activation_func, default_activation)
    clamp_limit = None if act_cfg is None else act_cfg.clamp_limit
    can_fuse_silu = is_stock and clamp_limit is None
    can_fuse_clamped_silu = (
        is_stock
        and clamp_limit is not None
        and clamp_limit > 0.0
        and math.isfinite(clamp_limit)
        and getattr(act_cfg, "alpha", 1.0) == 1.0
        and getattr(act_cfg, "beta", 0.0) == 0.0
    )

    def rotated_activation(activation, output, input, **kw) -> None:
        if (
            (can_fuse_silu or can_fuse_clamped_silu)
            and kw.get("valid_token_counts") is None
            and output.ndim == 2
            and input.ndim == 2
            and output.shape[0] == input.shape[0]
            and output.is_contiguous()
            and input.is_contiguous()
            and output.dtype == input.dtype
            and output.dtype in (torch.bfloat16, torch.float16)
            and output.size(-1) * 2 == input.size(-1)
            and output.size(-1) % block == 0
        ):
            from vllm.model_executor.layers.fused_moe.activation import (
                MoEActivation,
            )

            if activation == MoEActivation.SILU and _pick_backend(output) == "fp32":
                from vllm.merlin import moe_rotation_fp32

                if can_fuse_silu:
                    moe_rotation_fp32.silu_and_mul_fwht_fp32(output, input, block)
                    return
                topk_ids = kw.get("topk_ids")
                expert_map = kw.get("expert_map")
                topk_ok = topk_ids is None or (
                    topk_ids.numel() == output.shape[0]
                    and topk_ids.is_contiguous()
                    and topk_ids.device == output.device
                )
                map_ok = expert_map is None or (
                    topk_ids is not None
                    and expert_map.ndim == 1
                    and expert_map.is_contiguous()
                    and expert_map.device == output.device
                )
                if topk_ok and map_ok:
                    _say_fused(block)
                    moe_rotation_fp32.silu_and_mul_clamp_fwht_fp32(
                        output,
                        input,
                        block,
                        float(clamp_limit),
                        topk_ids=topk_ids,
                        expert_map=expert_map,
                    )
                    return
        base(activation, output, input, **kw)
        rotate_(output, block)

    return rotated_activation


# ---------------------------------------------------------------------------
# Refusals: a rotated pack never serves without its rotation, and the rotation
# is never asked for on a pack that does not carry it
# ---------------------------------------------------------------------------


def record_of_hf_config(hf_config) -> dict | None:
    """The raw ``merlin_moe_rotation`` record of a model's HF config (top level or
    its text config's ``quantization_config``), or None."""
    for cfg in (hf_config, getattr(hf_config, "text_config", None)):
        qc = getattr(cfg, "quantization_config", None) if cfg is not None else None
        if qc is not None and not isinstance(qc, dict):
            qc = qc.to_dict() if hasattr(qc, "to_dict") else getattr(qc, "__dict__", None)
        if isinstance(qc, dict) and SCHEMA_KEY in qc:
            return qc[SCHEMA_KEY]
    return None


def check_backend_forced(has_record: bool, environ=None) -> None:
    """Refuse ``MERLIN_MOE_ROT_BACKEND`` set to a backend (anything but unset or
    ``auto``) when the pack carries no rotation record."""
    import os

    raw = (os.environ if environ is None else environ).get(ENV)
    if raw in (None, "", "auto") or has_record:
        return
    raise MoERotationError(
        f"{ENV}={raw!r} asks for the MoE Hadamard rotation, but this checkpoint's "
        f"quantization_config carries no {SCHEMA_KEY} record (its experts are not "
        "rotated; rotating their input would serve garbage). Unset it for this "
        "checkpoint, or serve a rotated pack."
    )


def _is_drafter(model) -> bool:
    from vllm.merlin import cold_experts

    return cold_experts._draft_skip_reason(model) is not None


def _offload_proven(model_config) -> bool:
    """rotated experts in host RAM are proven on Hy4 Flash (4.0 and 4.1) only."""
    model_type = getattr(getattr(model_config, "hf_config", None), "model_type", None)
    return str(model_type or "").startswith("hy_v4_flash")


def verify_loaded_model(model, model_config, cold_layers: int = 0) -> int:
    """After load: every routed-expert layer the record names must run a Marlin
    expert kernel that holds this record; a drafter must hold none. Cold/host
    expert offload is refused, except on Hy4 Flash, where every split of a
    rotated layer must be bound to one of those verified layers. Returns the number of rotated layers; raises
    ``MoERotationError`` otherwise."""
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.ple_offload_layer import PleOffloadLayer

    if isinstance(model, PleOffloadLayer):
        # The PLE offload child (vllm/v1/ple_offload/worker.py) post-processes
        # each CPU-owned PleOffloadLayer on its own; the routed experts live in
        # the GPU worker's model, which this check covers there.
        return 0
    raw = record_of_hf_config(getattr(model_config, "hf_config", None))
    drafter = _is_drafter(model)
    if raw is None:
        if not drafter:  # a drafter's own config never carries the target's record
            check_backend_forced(False)
        return 0
    rot = MoERotation.from_config(raw)
    splits = ()
    split_by_w1: dict = {}
    offload = _offload_proven(model_config)
    if not drafter and offload:
        from vllm.merlin import cold_experts

        splits = cold_experts.registered()
        split_by_w1 = {s.master_w1.data_ptr(): s for s in splits}
    verified_splits: set[int] = set()
    rotated: list[str] = []
    targets = 0
    for name, module in model.named_modules():
        if not isinstance(module, RoutedExperts):
            continue
        lname = getattr(module, "layer_name", None) or name
        qm = getattr(module, "quant_method", None)
        held = getattr(qm, "moe_rotation", None)
        kernel = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
        kheld = getattr(kernel, "moe_rotation", None)
        target = not drafter and not _NON_TARGET.search(lname)
        if target:
            targets += 1
            if rot.layers is not None and _DECODER_LAYER.search(lname) is None:
                raise MoERotationError(
                    f"rotated pack ({rot.fingerprint}): the record names decoder layers, "
                    f"but the routed experts at {lname} carry no layer index"
                )
        if not (target and rot.applies_to(lname)):
            if held is not None or kheld is not None:
                raise MoERotationError(
                    f"rotated pack: {lname} is not a rotated layer of the record "
                    f"({rot.fingerprint}) but its experts apply the rotation"
                )
            continue
        if not isinstance(held, MoERotation) or held.fingerprint != rot.fingerprint:
            raise MoERotationError(
                f"rotated pack ({SCHEMA_KEY} {rot.fingerprint}): the routed experts at "
                f"{lname} run {type(qm).__name__}, which does not apply the rotation. "
                "Only compressed-tensors WNA16 experts on the Marlin MoE backend serve a "
                "rotated pack."
            )
        if kheld is not held:
            raise MoERotationError(
                f"rotated pack ({rot.fingerprint}): the expert kernel at {lname} is "
                f"{type(kernel).__name__}, not a Marlin expert kernel holding the "
                "rotation (the standard MarlinExperts layout serves it)"
            )
        w13 = getattr(module, "w13_weight_packed", None) if offload else None
        if w13 is not None:
            split = split_by_w1.get(w13.data_ptr())
            if split is not None:
                for attr, expected in (
                    ("w2_weight_packed", split.master_w2),
                    ("w13_weight_scale", split.scale1),
                    ("w2_weight_scale", split.scale2),
                ):
                    t = getattr(module, attr, None)
                    if t is None or t.data_ptr() != expected.data_ptr():
                        raise MoERotationError(
                            f"rotated pack ({rot.fingerprint}): cold-expert split "
                            f"{split.name} at {lname} does not match the layer's {attr}"
                        )
                emap = getattr(module, "expert_map", None)
                emap_ptr = None if emap is None else emap.data_ptr()
                if split.expert_map_ptr != emap_ptr:
                    raise MoERotationError(
                        f"rotated pack ({rot.fingerprint}): cold-expert split "
                        f"{split.name} at {lname} does not match the layer's expert_map"
                    )
                verified_splits.add(split.master_w1.data_ptr())
            elif getattr(w13, "_merlin_cold_split", False):
                raise MoERotationError(
                    f"rotated pack ({rot.fingerprint}): {lname} is marked as cold/host "
                    "expert offload split, but has no registered ColdSplit entry"
                )
        rotated.append(lname)
    if drafter:
        return 0
    if rotated and cold_layers and not offload:
        raise MoERotationError(
            f"rotated pack ({rot.fingerprint}): cold/host expert offload split "
            f"{cold_layers} MoE layer(s); that path does not apply the rotation. "
            "Serve a rotated pack with the experts resident."
        )
    for s in splits:
        if (
            s.master_w1.data_ptr() not in verified_splits
            and not _NON_TARGET.search(s.name)
            and rot.applies_to(s.name)
        ):
            raise MoERotationError(
                f"rotated pack ({rot.fingerprint}): cold/host expert offload split "
                f"{s.name} (layer {s.layer}) is not bound to a verified rotated "
                "RoutedExperts layer"
            )
    if rotated and cold_layers > len(splits):
        raise MoERotationError(
            f"rotated pack ({rot.fingerprint}): cold/host expert offload reported "
            f"{cold_layers} split layer(s) but only {len(splits)} registered in "
            "cold_experts; cannot verify rotation on unrecorded split layers."
        )
    if rotated and (cold_layers or splits):
        from vllm.merlin import hy4_chain_fuse as _chain_fuse

        if _chain_fuse.MOE:
            raise MoERotationError(
                f"rotated pack ({rot.fingerprint}): cold/host expert offload with "
                "MERLIN_HY4_CHAIN_MOE=1 (hy4_chain_fuse.split_align) is not proven "
                "with merlin_moe_rotation; unset MERLIN_HY4_CHAIN_MOE."
            )
    if not targets:
        raise MoERotationError(
            f"rotated pack ({rot.fingerprint}): config.json carries {SCHEMA_KEY} but "
            "this model has no routed-expert layer to apply it to"
        )
    return len(rotated)
