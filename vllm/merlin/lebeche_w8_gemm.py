# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Small-M (1 <= M <= 16) W8A16 GEMM for Qwen4 GDN INT8 on sm_8x (channelwise & g128).

Re-typed port of GitHub #18 by forlayo (``vllm/merlin/lebeche_w8_gemm.py`` and
``_w8_skinny_gemm.py``), extended for R4 D3 to support both channelwise
(``group_size=-1``, ``scale_perm_single``) and symmetric g128 grouped
(``group_size=128``, ``scale_perm``) Marlin-packed ``uint8b128`` weights in
place behind the default-off ``MERLIN_QWEN4_GDN_W8_SMALLM`` switch.

Scoped strictly to the planned Qwen4-35B-A3B GDN INT8 ``in_proj_qkvz`` and
``out_proj`` shapes:

* TP1: ``(12288, 2048)`` (``in_proj_qkvz``), ``(2048, 4096)`` (``out_proj``)
* TP2 and quad PP2xTP2: ``(6144, 2048)`` (``in_proj_qkvz``), ``(2048, 2048)``
  (``out_proj``)
* TP4: ``(3072, 2048)`` (``in_proj_qkvz``), ``(2048, 1024)`` (``out_proj``)

Dispatches inside the opaque ``vllm::marlin_gemm`` custom op only when the
layer-level ``allow_w8_small_m`` eligibility flag is explicitly set by an
actual official Qwen4 GDN projection (positive Qwen4 model identification,
exact logical rank-local shape, no tile padding, symmetric W8 ``uint8b128``
with channelwise or g128 scales, BF16, no bias, no activation ordering, and
not batch-invariant) and ``use_fp32_reduce=True`` at runtime, after the dense
Marlin override table had its chance.

Warmup is registered during ``CompressedTensorsWNA16.process_weights_after_loading``
for eligible Qwen4 GDN modules after checking device capability and CuTe DSL
availability, so all planned configs for the layer's ``group_size`` are
precompiled by ``cutedsl_warmup()`` before CUDA-graph capture. A cold compile
key during capture never compiles; it falls back cleanly to stock Marlin and
logs a WARNING once.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.envs import read_registered
from vllm.scalar_type import scalar_types

logger = init_logger(__name__)

SWITCH_NAME = "MERLIN_QWEN4_GDN_W8_SMALLM"
SM8X_CAPABILITIES: frozenset[tuple[int, int]] = frozenset({(8, 0), (8, 6), (8, 9)})
MAX_W8_SMALL_M = 16
_UINT8B128_ID: int = scalar_types.uint8b128.id

GROUP_SIZE_CHANNEL = -1
GROUP_SIZE_G128 = 128
VALID_GROUP_SIZES: frozenset[int] = frozenset({GROUP_SIZE_CHANNEL, GROUP_SIZE_G128})
VALID_COLS_PER_BLOCK: frozenset[int] = frozenset({16, 32, 64})
VALID_CACHE_MODES: frozenset[str] = frozenset({"streaming", "global", "always"})
VALID_SPLIT_K: frozenset[int] = frozenset({1, 2})

# Fallback reasons that silently disable the fast path when the switch is ON.
_WARNING_FALLBACK_REASONS: frozenset[str] = frozenset(
    {"cold_during_capture", "cutedsl_unavailable", "unsupported_arch"}
)

# Qwen4-35B-A3B local (N, K) GDN projection shapes (TP1, TP2 / PP2xTP2, TP4).
TP1_QKVZ_SHAPE = (12288, 2048)
TP1_OUTPROJ_SHAPE = (2048, 4096)
TP2_QKVZ_SHAPE = (6144, 2048)
TP2_OUTPROJ_SHAPE = (2048, 2048)
TP4_QKVZ_SHAPE = (3072, 2048)
TP4_OUTPROJ_SHAPE = (2048, 1024)

QWEN4_GDN_QKVZ_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {TP1_QKVZ_SHAPE, TP2_QKVZ_SHAPE, TP4_QKVZ_SHAPE}
)
QWEN4_GDN_OUTPROJ_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {TP1_OUTPROJ_SHAPE, TP2_OUTPROJ_SHAPE, TP4_OUTPROJ_SHAPE}
)

QWEN4_GDN_W8_SHAPES: dict[tuple[int, int], str] = {
    TP1_QKVZ_SHAPE: "qwen4 GDN in_proj_qkvz (TP1)",
    TP1_OUTPROJ_SHAPE: "qwen4 GDN out_proj (TP1)",
    TP2_QKVZ_SHAPE: "qwen4 GDN in_proj_qkvz (TP2 / PP2xTP2)",
    TP2_OUTPROJ_SHAPE: "qwen4 GDN out_proj (TP2 / PP2xTP2)",
    TP4_QKVZ_SHAPE: "qwen4 GDN in_proj_qkvz (TP4)",
    TP4_OUTPROJ_SHAPE: "qwen4 GDN out_proj (TP4)",
}

QWEN4_GDN_W8_MODULE_SUFFIXES: tuple[str, ...] = (
    ".linear_attn.in_proj_qkvz",
    ".linear_attn.out_proj",
)


def qwen4_gdn_w8_projection_kind(layer_name: str | None) -> str | None:
    """Return ``'in_proj_qkvz'`` or ``'out_proj'`` for Qwen4 GDN projections."""
    if not layer_name:
        return None
    if layer_name.endswith(".linear_attn.in_proj_qkvz"):
        return "in_proj_qkvz"
    if layer_name.endswith(".linear_attn.out_proj"):
        return "out_proj"
    return None


def is_qwen4_gdn_w8_module(layer_name: str | None) -> bool:
    """True for Qwen4 GDN fused ``.linear_attn.in_proj_qkvz`` and ``.linear_attn.out_proj``."""
    return qwen4_gdn_w8_projection_kind(layer_name) is not None


def is_exact_qwen4_gdn_projection_shape(
    layer_name: str | None,
    size_n: int,
    size_k: int,
) -> bool:
    """True when ``layer_name`` matches an exact Qwen4 GDN projection and shape."""
    kind = qwen4_gdn_w8_projection_kind(layer_name)
    if kind == "in_proj_qkvz":
        return (size_n, size_k) in QWEN4_GDN_QKVZ_SHAPES
    if kind == "out_proj":
        return (size_n, size_k) in QWEN4_GDN_OUTPROJ_SHAPES
    return False


@dataclass(frozen=True)
class W8SmallMGemmConfig:
    max_m: int
    cols_per_block: int
    block_size: int
    k_unroll: int = 2
    static_k: int | None = None
    pingpong: bool = True
    maxrregcount: int = 64
    # 0 uses legacy pingpong (depth 2) or 1-stage loop; >= 2 uses an S-stage
    # compile-time register prefetch ring (e.g. 4 or 8).
    prefetch_stages: int = 0
    # Weight load cache hint: "streaming" (.cs), "global" (.cg), "always" (.ca).
    cache_mode: str = "streaming"
    # 1 = single-CTA per N tile; 2 = deterministic 2-way split-K (no atomics,
    # fixed split order FP32 reduce, single BF16 cast, graph-safe).
    split_k: int = 1
    # -1 = channelwise (scale_perm_single, [1, N] BF16);
    # 128 = symmetric g128 grouped (scale_perm, [K // 128, N] BF16).
    group_size: int = GROUP_SIZE_CHANNEL


# Channelwise plans per (N, K), ordered by ascending max_m.
# Tuned on an RTX 3090 (sm_86) with an L2-cold sweep;
# TP2 shapes keep constant (block_size, split_k) across M=1..16 for M-invariance.
# No generic config: any unlisted shape falls back to stock Marlin at load time.
QWEN4_GDN_W8_PLANS: dict[tuple[int, int], tuple[W8SmallMGemmConfig, ...]] = {
    # TP1: in_proj_qkvz (N=12288, K=2048 -> 384 CTAs x 4 warps for M<=8)
    TP1_QKVZ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=128,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=128,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=256,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
        ),
    ),
    # TP1: out_proj (N=2048, K=4096 -> 64 CTAs x 16 warps, .ca)
    TP1_OUTPROJ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=512,
            k_unroll=2,
            static_k=4096,
            pingpong=True,
            maxrregcount=64,
            cache_mode="always",
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=512,
            k_unroll=2,
            static_k=4096,
            pingpong=True,
            maxrregcount=64,
            cache_mode="always",
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=512,
            k_unroll=2,
            static_k=4096,
            pingpong=False,
            maxrregcount=64,
            cache_mode="always",
        ),
    ),
    # TP2 / quad PP2xTP2: in_proj_qkvz (N=6144, K=2048 -> 192 CTAs x 4 warps)
    TP2_QKVZ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=128,
            k_unroll=2,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=128,
            k_unroll=2,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=128,
            k_unroll=2,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
        ),
    ),
    # TP2 / quad PP2xTP2: out_proj (N=2048, K=2048 -> 64 CTAs x 16 warps, .ca)
    TP2_OUTPROJ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=512,
            k_unroll=2,
            static_k=2048,
            pingpong=True,
            maxrregcount=64,
            cache_mode="always",
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=512,
            k_unroll=2,
            static_k=2048,
            pingpong=True,
            maxrregcount=64,
            cache_mode="always",
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=512,
            k_unroll=2,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            cache_mode="always",
        ),
    ),
    # TP4: in_proj_qkvz (N=3072, K=2048 -> 96 CTAs x 8 warps, .cg)
    TP4_QKVZ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=256,
            k_unroll=2,
            static_k=2048,
            pingpong=True,
            maxrregcount=64,
            cache_mode="global",
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=256,
            k_unroll=2,
            static_k=2048,
            pingpong=True,
            maxrregcount=64,
            cache_mode="global",
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=256,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            cache_mode="global",
        ),
    ),
    # TP4: out_proj (N=2048, K=1024 -> 32 CTAs x 16 warps for M<=8)
    TP4_OUTPROJ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=64,
            block_size=512,
            k_unroll=1,
            static_k=1024,
            pingpong=True,
            maxrregcount=64,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=64,
            block_size=512,
            k_unroll=1,
            static_k=1024,
            pingpong=True,
            maxrregcount=64,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=256,
            k_unroll=1,
            static_k=1024,
            pingpong=False,
            maxrregcount=64,
        ),
    ),
}


# Symmetric g128 grouped plans per (N, K), ordered by ascending max_m.
# Tuned on an RTX 3090 (sm_86) with an L2-cold sweep;
# single-group-per-warp configs (16 warps for K=2048, 8/16 warps for K=1024)
# accumulate directly into acc with zero extra group_acc registers.
QWEN4_GDN_W8_G128_PLANS: dict[tuple[int, int], tuple[W8SmallMGemmConfig, ...]] = {
    # TP1: in_proj_qkvz (N=12288, K=2048 -> 384 CTAs x 4 warps for M<=8)
    TP1_QKVZ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=128,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=128,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=512,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            group_size=GROUP_SIZE_G128,
        ),
    ),
    # TP1: out_proj (N=2048, K=4096 -> 64 CTAs, 32 groups)
    TP1_OUTPROJ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=512,
            k_unroll=2,
            static_k=4096,
            pingpong=True,
            maxrregcount=64,
            cache_mode="always",
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=512,
            k_unroll=1,
            static_k=4096,
            pingpong=False,
            maxrregcount=96,
            prefetch_stages=8,
            cache_mode="global",
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=256,
            k_unroll=1,
            static_k=4096,
            pingpong=False,
            maxrregcount=80,
            cache_mode="global",
            group_size=GROUP_SIZE_G128,
        ),
    ),
    # TP2 / quad PP2xTP2: in_proj_qkvz (N=6144, K=2048 -> 192 CTAs x 8 warps, no spill)
    TP2_QKVZ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=256,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=256,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=512,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            group_size=GROUP_SIZE_G128,
        ),
    ),
    # TP2 / quad PP2xTP2: out_proj (N=2048, K=2048 -> 64 CTAs x 16 warps, 1 grp/warp, pf=8 .cg)
    TP2_OUTPROJ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=512,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=96,
            prefetch_stages=8,
            cache_mode="global",
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=512,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=96,
            prefetch_stages=8,
            cache_mode="global",
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=512,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            cache_mode="global",
            group_size=GROUP_SIZE_G128,
        ),
    ),
    # TP4: in_proj_qkvz (N=3072, K=2048 -> .cg L2-cached)
    TP4_QKVZ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=64,
            block_size=512,
            k_unroll=2,
            static_k=2048,
            pingpong=True,
            maxrregcount=64,
            cache_mode="global",
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=32,
            block_size=256,
            k_unroll=2,
            static_k=2048,
            pingpong=True,
            maxrregcount=96,
            cache_mode="global",
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=512,
            k_unroll=1,
            static_k=2048,
            pingpong=False,
            maxrregcount=64,
            cache_mode="global",
            group_size=GROUP_SIZE_G128,
        ),
    ),
    # TP4: out_proj (N=2048, K=1024 -> 8 groups, 1 grp/warp or sub-group)
    TP4_OUTPROJ_SHAPE: (
        W8SmallMGemmConfig(
            max_m=4,
            cols_per_block=32,
            block_size=512,
            k_unroll=1,
            static_k=1024,
            pingpong=False,
            maxrregcount=64,
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=8,
            cols_per_block=64,
            block_size=256,
            k_unroll=1,
            static_k=1024,
            pingpong=False,
            maxrregcount=96,
            prefetch_stages=8,
            group_size=GROUP_SIZE_G128,
        ),
        W8SmallMGemmConfig(
            max_m=16,
            cols_per_block=32,
            block_size=256,
            k_unroll=1,
            static_k=1024,
            pingpong=False,
            maxrregcount=64,
            group_size=GROUP_SIZE_G128,
        ),
    ),
}

# Process-local dispatch counters and once-per-reason log guards.
CALLS: dict[str, int] = {"w8": 0, "fallback": 0, "declined": 0}
CALLS_BY_SHAPE: dict[tuple[int, int], int] = {}
CALLS_BY_GROUP: dict[int, int] = {}
_LOGGED_ACTIVE: set[tuple[int, int, int]] = set()
_LOGGED_FALLBACKS: set[str] = set()
_CAP_CACHE: dict[int, tuple[int, int]] = {}


def reset_stats() -> None:
    """Reset dispatch counters, once-per-reason log guards, and capability cache."""
    CALLS["w8"] = 0
    CALLS["fallback"] = 0
    CALLS["declined"] = 0
    CALLS_BY_SHAPE.clear()
    CALLS_BY_GROUP.clear()
    _LOGGED_ACTIVE.clear()
    _LOGGED_FALLBACKS.clear()
    _CAP_CACHE.clear()


def w8_small_m_enabled() -> bool:
    """``MERLIN_QWEN4_GDN_W8_SMALLM`` (strict 0/1, default off)."""
    return bool(read_registered(SWITCH_NAME))


def _is_cuda_device(device: torch.device) -> bool:
    return device.type == "cuda"


def device_capability(device: torch.device) -> tuple[int, int] | None:
    """Return ``(major, minor)`` for a CUDA device, cached per device index."""
    if not _is_cuda_device(device):
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _CAP_CACHE.get(idx)
    if cap is None:
        raw = torch.cuda.get_device_capability(idx)
        cap = (int(raw[0]), int(raw[1]))
        if not torch.compiler.is_compiling():
            _CAP_CACHE[idx] = cap
    return cap


def is_sm8x(device: torch.device) -> bool:
    """True when ``device`` is a CUDA sm_80, sm_86 or sm_89 GPU."""
    return device_capability(device) in SM8X_CAPABILITIES


def _log_active_once(size_n: int, size_k: int, group_size: int = GROUP_SIZE_CHANNEL) -> None:
    key = (size_n, size_k, group_size)
    if key not in _LOGGED_ACTIVE:
        _LOGGED_ACTIVE.add(key)
        logger.info(
            "[merlin] %s active N=%d K=%d g=%d",
            SWITCH_NAME,
            size_n,
            size_k,
            group_size,
        )


def _log_fallback_once(reason: str, size_m: int, size_n: int, size_k: int) -> None:
    if reason not in _LOGGED_FALLBACKS:
        _LOGGED_FALLBACKS.add(reason)
        log_fn = (
            logger.warning
            if reason in _WARNING_FALLBACK_REASONS
            else logger.info
        )
        log_fn(
            "[merlin] %s fallback: %s (M=%d N=%d K=%d)",
            SWITCH_NAME,
            reason,
            size_m,
            size_n,
            size_k,
        )


def _record_fallback(
    reason: str,
    size_m: int,
    size_n: int,
    size_k: int,
    *,
    declined: bool = False,
) -> None:
    CALLS["fallback"] += 1
    if declined:
        CALLS["declined"] += 1
    _log_fallback_once(reason, size_m, size_n, size_k)


def plans_for_group_size(
    group_size: int = GROUP_SIZE_CHANNEL,
) -> dict[tuple[int, int], tuple[W8SmallMGemmConfig, ...]]:
    """Return the plan table for ``group_size`` (``-1`` or ``128``)."""
    if group_size == GROUP_SIZE_CHANNEL:
        return QWEN4_GDN_W8_PLANS
    if group_size == GROUP_SIZE_G128:
        return QWEN4_GDN_W8_G128_PLANS
    return {}


def configs_for_shape(
    size_n: int,
    size_k: int,
    *,
    group_size: int = GROUP_SIZE_CHANNEL,
) -> tuple[W8SmallMGemmConfig, ...]:
    """Return the planned configs for ``(size_n, size_k, group_size)``, or ``()``."""
    return plans_for_group_size(group_size).get((size_n, size_k), ())


def select_config(
    size_m: int,
    size_n: int,
    size_k: int,
    *,
    group_size: int = GROUP_SIZE_CHANNEL,
) -> W8SmallMGemmConfig | None:
    """Select the smallest ``max_m`` config covering ``size_m`` for a planned shape."""
    if size_m < 1 or size_m > MAX_W8_SMALL_M:
        return None
    for cfg in configs_for_shape(size_n, size_k, group_size=group_size):
        if size_m <= cfg.max_m:
            return cfg
    return None


def _infer_group_size(
    b_scales: torch.Tensor, size_n: int, size_k: int
) -> int | None:
    """Infer supported group size from Marlin scale tensor shape, or ``None``."""
    if b_scales.ndim != 2:
        return None
    s_shape = tuple(b_scales.shape)
    if s_shape == (1, size_n):
        return GROUP_SIZE_CHANNEL
    if (
        size_k > GROUP_SIZE_G128
        and (size_k % GROUP_SIZE_G128) == 0
        and s_shape == (size_k // GROUP_SIZE_G128, size_n)
    ):
        return GROUP_SIZE_G128
    return None


def _has_act_order(scheme: Any, layer: torch.nn.Module) -> bool:
    actorder = getattr(scheme, "actorder", None)
    actorder = getattr(actorder, "value", actorder)
    if isinstance(actorder, str):
        actorder = actorder.strip().lower()
    if actorder not in (None, False, "", "none"):
        return True
    for attr in ("g_idx", "weight_g_idx", "g_idx_sort_indices"):
        val = getattr(layer, attr, None)
        if val is not None and (not isinstance(val, torch.Tensor) or val.numel() != 0):
            return True
    return False


class W8SmallMGemmRunner:
    """Compiled kernel cache and CuTeDSL warmup provider."""

    def __init__(self) -> None:
        self._compiled: dict[tuple[W8SmallMGemmConfig, tuple[int, int]], Any] = {}
        self._warmup_keys: set[tuple[W8SmallMGemmConfig, tuple[int, int]]] = set()
        self._warmup_registered = False
        self._available: bool | None = None

    def available(self) -> bool:
        if self._available is None:
            try:
                import cuda.bindings.driver  # noqa: F401
                import cutlass  # noqa: F401
                import cutlass.cute  # noqa: F401
                import quack.compile_utils  # noqa: F401

                self._available = True
            except ImportError:
                self._available = False
        return self._available

    def _compile(
        self,
        cfg: W8SmallMGemmConfig,
        cap: tuple[int, int],
        device: torch.device | None = None,
    ) -> Any:
        key = (cfg, cap)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn

        from cuda.bindings.driver import CUstream

        from vllm.model_executor.kernels.linear.cute_dsl._w8_skinny_gemm import (
            compile_w8_small_m,
        )

        if device is not None and _is_cuda_device(device):
            stream = CUstream(torch.cuda.current_stream(device).cuda_stream)
        elif torch.cuda.is_available():
            stream = CUstream(torch.cuda.current_stream().cuda_stream)
        else:
            stream = CUstream(0)
        fn = compile_w8_small_m(cfg, stream=stream)
        self._compiled[key] = fn
        return fn

    def request_warmup(
        self,
        size_n: int,
        size_k: int,
        *,
        device: torch.device,
        layer_name: str | None = None,
        group_size: int = GROUP_SIZE_CHANNEL,
    ) -> bool:
        if not w8_small_m_enabled():
            return False
        if group_size not in VALID_GROUP_SIZES:
            _log_fallback_once("unsupported_group_size", 0, size_n, size_k)
            return False
        if layer_name is not None and not is_exact_qwen4_gdn_projection_shape(
            layer_name, size_n, size_k
        ):
            return False
        plans = configs_for_shape(size_n, size_k, group_size=group_size)
        if not plans:
            _log_fallback_once("unplanned_shape", 0, size_n, size_k)
            return False
        if not _is_cuda_device(device):
            _log_fallback_once("non_cuda_device", 0, size_n, size_k)
            return False
        cap = device_capability(device)
        if cap not in SM8X_CAPABILITIES:
            _log_fallback_once("unsupported_arch", 0, size_n, size_k)
            return False
        if not self.available():
            _log_fallback_once("cutedsl_unavailable", 0, size_n, size_k)
            return False
        assert cap is not None
        for cfg in plans:
            self._warmup_keys.add((cfg, cap))
        if not self._warmup_registered:
            from vllm.model_executor.warmup.cutedsl_warmup import (
                register_cutedsl_warmup_provider,
            )

            register_cutedsl_warmup_provider(self)
            self._warmup_registered = True
        return True

    def get_cutedsl_warmup_compile_units(self):
        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        # Include id(self) because compile() populates instance-local self._compiled;
        # otherwise _collect_unique_compile_units deduplicates distinct live runners.
        runner_id = id(self)
        return tuple(
            CuTeDSLCompileUnit(
                name="merlin sm_8x Qwen4 GDN W8 small-M GEMM",
                key=("qwen4-gdn-w8-smallm", cfg, cap, runner_id),
                compile=partial(self._compile, cfg, cap),
            )
            for cfg, cap in sorted(
                self._warmup_keys,
                key=lambda item: (
                    item[1],
                    item[0].group_size,
                    item[0].static_k or 0,
                    item[0].max_m,
                    item[0].cols_per_block,
                    item[0].block_size,
                    item[0].k_unroll,
                    item[0].pingpong,
                    item[0].maxrregcount,
                    item[0].prefetch_stages,
                    item[0].cache_mode,
                    item[0].split_k,
                ),
            )
        )

    def ready(
        self,
        size_m: int,
        size_n: int,
        size_k: int,
        device: torch.device,
        *,
        cfg: W8SmallMGemmConfig | None = None,
        cap: tuple[int, int] | None = None,
        group_size: int = GROUP_SIZE_CHANNEL,
    ) -> Any | None:
        if not self.available():
            _record_fallback(
                "cutedsl_unavailable", size_m, size_n, size_k, declined=True
            )
            return None
        if cap is None:
            cap = device_capability(device)
        if cap not in SM8X_CAPABILITIES:
            _record_fallback("unsupported_arch", size_m, size_n, size_k)
            return None
        if cfg is None:
            cfg = select_config(size_m, size_n, size_k, group_size=group_size)
        if cfg is None:
            _record_fallback("unplanned_m", size_m, size_n, size_k)
            return None
        key = (cfg, cap)
        fn = self._compiled.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                _record_fallback(
                    "cold_during_capture", size_m, size_n, size_k, declined=True
                )
                return None
            fn = self._compile(cfg, cap, device=device)
        return fn

    def run(
        self,
        a: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        size_m: int,
        size_n: int,
        size_k: int,
        *,
        out: torch.Tensor | None = None,
        cap: tuple[int, int] | None = None,
        group_size: int = GROUP_SIZE_CHANNEL,
    ) -> torch.Tensor | None:
        cfg = select_config(size_m, size_n, size_k, group_size=group_size)
        fn = self.ready(
            size_m, size_n, size_k, a.device, cfg=cfg, cap=cap, group_size=group_size
        )
        if fn is None or cfg is None:
            return None
        from cuda.bindings.driver import CUstream

        if out is None:
            out = torch.empty((size_m, size_n), device=a.device, dtype=torch.bfloat16)
        stream = CUstream(torch.cuda.current_stream(a.device).cuda_stream)
        s_arg = b_scales if cfg.group_size == GROUP_SIZE_G128 else b_scales.view(-1)
        if cfg.split_k > 1:
            partials = torch.empty(
                (cfg.split_k, size_m, size_n),
                device=a.device,
                dtype=torch.float32,
            )
            fn(
                a.view(torch.int32),
                b_q_weight,
                s_arg,
                out,
                partials,
                stream,
            )
        else:
            fn(a.view(torch.int32), b_q_weight, s_arg, out, stream)
        _log_active_once(size_n, size_k, cfg.group_size)
        CALLS["w8"] += 1
        shape = (size_n, size_k)
        CALLS_BY_SHAPE[shape] = CALLS_BY_SHAPE.get(shape, 0) + 1
        CALLS_BY_GROUP[cfg.group_size] = CALLS_BY_GROUP.get(cfg.group_size, 0) + 1
        return out


w8_small_m_gemm = W8SmallMGemmRunner()


def request_w8_small_m_warmup(
    size_n: int,
    size_k: int,
    *,
    device: torch.device,
    layer_name: str | None = None,
    group_size: int = GROUP_SIZE_CHANNEL,
) -> bool:
    """Register CuTeDSL warmup for an eligible Qwen4 GDN W8 projection."""
    return w8_small_m_gemm.request_warmup(
        size_n, size_k, device=device, layer_name=layer_name, group_size=group_size
    )


def configure_w8_small_m_layer(scheme: Any, layer: torch.nn.Module) -> bool:
    """Validate Qwen4 GDN W8 eligibility, register warmup, and tag the kernel.

    Sets ``scheme.kernel._allow_w8_small_m = True`` ONLY when every contract
    holds: switch ON, positive official Qwen4 identification
    (``official_qwen4_process() is True``; fails closed when unknown),
    actual Qwen4 GDN ``in_proj_qkvz`` / ``out_proj`` module with exact logical
    rank-local shape and zero Marlin tile padding, symmetric W8 ``uint8b128``
    with channelwise (``strategy='channel', group_size=-1``) or g128 grouped
    (``strategy='group', group_size=128``) scales, BF16 activations/output,
    no bias, no activation ordering, not batch-invariant, CUDA sm_8x device,
    and CuTe DSL available.
    """
    from vllm.merlin.qwen4_decode_step import official_qwen4_process
    from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
        MarlinLinearKernel,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_repacked_nk,
    )

    kernel = getattr(scheme, "kernel", None)
    if not isinstance(kernel, MarlinLinearKernel):
        return False
    kernel._allow_w8_small_m = False

    if not w8_small_m_enabled():
        return False
    if envs.VLLM_BATCH_INVARIANT or getattr(scheme, "use_batch_invariant", False):
        return False
    if official_qwen4_process() is not True:
        return False

    cfg = kernel.config
    strategy = getattr(scheme, "strategy", None)
    scheme_gs = getattr(scheme, "group_size", None)
    cfg_gs = cfg.group_size
    if strategy == "channel" and scheme_gs == GROUP_SIZE_CHANNEL and cfg_gs == GROUP_SIZE_CHANNEL:
        group_size = GROUP_SIZE_CHANNEL
    elif strategy == "group" and scheme_gs == GROUP_SIZE_G128 and cfg_gs == GROUP_SIZE_G128:
        group_size = GROUP_SIZE_G128
    else:
        return False

    if (
        getattr(scheme, "symmetric", False) is not True
        or getattr(scheme, "num_bits", None) != 8
        or getattr(scheme, "quant_type", None) != scalar_types.uint8b128
        or cfg.weight_type != scalar_types.uint8b128
        or cfg.zero_points
        or cfg.act_type != torch.bfloat16
        or cfg.out_type not in (None, torch.bfloat16)
        or getattr(layer, "bias", None) is not None
        or _has_act_order(scheme, layer)
    ):
        return False

    logical_k, logical_n = cfg.partition_weight_shape
    if not is_exact_qwen4_gdn_projection_shape(
        getattr(scheme, "layer_name", None), logical_n, logical_k
    ):
        return False

    w_q = getattr(layer, kernel.w_q_name, None)
    if w_q is None:
        return False
    padded_n, padded_k = marlin_repacked_nk(w_q, scheme.num_bits)
    if (padded_n, padded_k) != (logical_n, logical_k):
        return False

    w_s = getattr(layer, kernel.w_s_name, None)
    if w_s is None:
        return False
    expected_s_rows = (
        1 if group_size == GROUP_SIZE_CHANNEL else logical_k // GROUP_SIZE_G128
    )
    if tuple(w_s.shape) != (expected_s_rows, logical_n):
        return False

    warmed = request_w8_small_m_warmup(
        logical_n,
        logical_k,
        device=w_q.device,
        layer_name=scheme.layer_name,
        group_size=group_size,
    )
    if not warmed:
        return False
    kernel._allow_w8_small_m = True
    return True


def maybe_w8_small_m_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_bias: torch.Tensor | None,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    b_zeros: torch.Tensor | None,
    b_q_type_id: int,
    size_m: int,
    size_n: int,
    size_k: int,
    use_atomic_add: bool,
    use_fp32_reduce: bool,
    is_zp_float: bool,
    allow_w8_small_m: bool = False,
) -> torch.Tensor | None:
    """Fast path for sm_8x small-M W8 Qwen4 GDN Marlin GEMMs (channelwise & g128).

    Returns a fresh contiguous ``[size_m, size_n]`` BF16 tensor on hit, or
    ``None`` to fall back to stock ``torch.ops._C.marlin_gemm``.
    """
    if not allow_w8_small_m or not w8_small_m_enabled():
        return None
    if envs.VLLM_BATCH_INVARIANT:
        _record_fallback("batch_invariant", size_m, size_n, size_k)
        return None
    if b_q_type_id != _UINT8B128_ID:
        _record_fallback("unsupported_quant", size_m, size_n, size_k)
        return None
    if (size_n, size_k) not in QWEN4_GDN_W8_SHAPES:
        _record_fallback("unplanned_shape", size_m, size_n, size_k)
        return None
    if not (1 <= size_m <= MAX_W8_SMALL_M):
        _record_fallback("unplanned_m", size_m, size_n, size_k)
        return None
    if use_atomic_add:
        _record_fallback("atomic_add", size_m, size_n, size_k)
        return None
    if not use_fp32_reduce:
        _record_fallback("fp32_reduce_disabled", size_m, size_n, size_k)
        return None
    if (
        b_bias is not None
        or global_scale is not None
        or is_zp_float
        or (b_zeros is not None and b_zeros.numel() != 0)
    ):
        _record_fallback("unsupported_metadata", size_m, size_n, size_k)
        return None
    if (
        not _is_cuda_device(a.device)
        or b_q_weight.device != a.device
        or b_scales.device != a.device
    ):
        _record_fallback("non_cuda_device", size_m, size_n, size_k)
        return None
    if (
        a.dtype != torch.bfloat16
        or b_q_weight.dtype != torch.int32
        or b_scales.dtype != torch.bfloat16
    ):
        _record_fallback("unsupported_dtype", size_m, size_n, size_k)
        return None
    group_size = _infer_group_size(b_scales, size_n, size_k)
    if (
        group_size is None
        or (size_n & 63) != 0
        or (size_k & 127) != 0
        or a.ndim != 2
        or tuple(a.shape) != (size_m, size_k)
        or b_q_weight.ndim != 2
        or tuple(b_q_weight.shape) != (size_k >> 4, size_n << 2)
        or not a.is_contiguous()
        or not b_q_weight.is_contiguous()
        or not b_scales.is_contiguous()
        or (a.data_ptr() & 15) != 0
        or (b_q_weight.data_ptr() & 15) != 0
    ):
        _record_fallback("unsupported_layout", size_m, size_n, size_k)
        return None
    if not configs_for_shape(size_n, size_k, group_size=group_size):
        _record_fallback("unplanned_shape", size_m, size_n, size_k)
        return None
    cap = device_capability(a.device)
    if cap not in SM8X_CAPABILITIES:
        _record_fallback("unsupported_arch", size_m, size_n, size_k)
        return None
    return w8_small_m_gemm.run(
        a,
        b_q_weight,
        b_scales,
        size_m,
        size_n,
        size_k,
        cap=cap,
        group_size=group_size,
    )


__all__ = [
    "CALLS",
    "CALLS_BY_GROUP",
    "CALLS_BY_SHAPE",
    "GROUP_SIZE_CHANNEL",
    "GROUP_SIZE_G128",
    "MAX_W8_SMALL_M",
    "QWEN4_GDN_OUTPROJ_SHAPES",
    "QWEN4_GDN_QKVZ_SHAPES",
    "QWEN4_GDN_W8_G128_PLANS",
    "QWEN4_GDN_W8_MODULE_SUFFIXES",
    "QWEN4_GDN_W8_PLANS",
    "QWEN4_GDN_W8_SHAPES",
    "SM8X_CAPABILITIES",
    "SWITCH_NAME",
    "TP1_OUTPROJ_SHAPE",
    "TP1_QKVZ_SHAPE",
    "TP2_OUTPROJ_SHAPE",
    "TP2_QKVZ_SHAPE",
    "TP4_OUTPROJ_SHAPE",
    "TP4_QKVZ_SHAPE",
    "VALID_CACHE_MODES",
    "VALID_COLS_PER_BLOCK",
    "VALID_GROUP_SIZES",
    "VALID_SPLIT_K",
    "W8SmallMGemmConfig",
    "W8SmallMGemmRunner",
    "configs_for_shape",
    "configure_w8_small_m_layer",
    "device_capability",
    "is_exact_qwen4_gdn_projection_shape",
    "is_qwen4_gdn_w8_module",
    "is_sm8x",
    "maybe_w8_small_m_gemm",
    "plans_for_group_size",
    "qwen4_gdn_w8_projection_kind",
    "request_w8_small_m_warmup",
    "reset_stats",
    "select_config",
    "w8_small_m_enabled",
    "w8_small_m_gemm",
]
