# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""SM86 CuTe DSL skinny-GEMM plans for Hy4 / Hy4.1 Flash decode dense BF16 linears.

Opt-in behind ``MERLIN_HY4_SKINNY_GEMM`` (strict 0/1, default off). When off,
Hy4 / Hy4.1 Flash never imports this module, registers no custom ops, walks no
modules, and keeps the exact base AOT compile cache key.

Row limit: ``1 <= M <= 16`` (``HY4_SKINNY_MAX_M = 16``), and ONLY for ``(N, K, M)``
entries explicitly present in ``active_plans()`` (and NOT in
``HY4_SKINNY_EXCLUDED_CELLS``). ``M > 16`` and every excluded cell always stay
on today's shipped path (``hy4_bf16_gemm`` where routed, else cuBLAS
``F.linear``).

Residual skinny fusion is permanently disabled (``HY4_SKINNY_RESIDUAL_ENABLED = False``):
the residual ``routed_up`` path missed the accuracy bar at M=1 and lost to
in-place ``addmm_`` at M>=4. ``LatentUpProjection.forward`` always runs stock
in-place ``residual.addmm_(x, self.weight.t())``.

Coexistence with ``MERLIN_HY4_BF16_GEMM=1``: does NOT stand down when
``MERLIN_HY4_BF16_GEMM=1`` is set and leaves ``mla_attn._hy4_bf16_gemm`` intact
(all 42 ``BMM_ROUTES`` 3D products per step keep their shipped split-K kernels).
Dispatch per ``(shape, M)`` is:
  1. If ``(N, K, M)`` has an entry in the active qualified plans table (and is
     not statically excluded) -> CuTe skinny GEMM.
  2. Else if ``hy4_bf16_gemm`` owns this layer/shape/M -> shipped split-K path.
  3. Else -> stock cuBLAS (``F.linear``).

Compile-ahead: ``install()`` queues every ``(N, K, M)`` plan in
``active_plans()`` for CuTe DSL warmup during model load so zero skinny kernels
compile mid-step during serving.

Numerics: pure BF16 weights with FP32 accumulation in one SIMT CuTe DSL launch
(no quantization, zero extra GPU VRAM). Outputs are deterministic run to run and
under CUDA-graph replay. Every promoted entry must be at least as exact
as the shipped kernel, measured against FP64.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.merlin.envs import read_registered
from vllm.merlin.sm86_skinny_gemm import (
    SKINNY_MAX_M,
    Plan,
    _preferred_block,
    _vector_width_cap,
    derive_config,
    shape_dynamic_skinny_gemm,
)
from vllm.merlin.stand_down import _speaks_for_the_engine, stand_down
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
)

logger = init_logger(__name__)

ENV_NAME = "MERLIN_HY4_SKINNY_GEMM"
OTHER_GEMM_ENV = "MERLIN_HY4_BF16_GEMM"

# Explicit hard row limit matching shape_dynamic_skinny_gemm (1 <= M <= 16).
# Batches with M > 16 always fall through to cuBLAS / in-place addmm_.
HY4_SKINNY_MAX_M = SKINNY_MAX_M
# Real CUDA-graph ladder rows only (matches registry.py:_LADDER).
HY4_SKINNY_ROWS: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16)

# Residual skinny fusion is permanently disabled: routed_up residual missed
# the accuracy bar at M=1 and lost to addmm_ at M=4,6,8,12,16.
HY4_SKINNY_RESIDUAL_ENABLED = False

# Decode linear suffixes eligible for skinny-GEMM dispatch.
# .kv_b_proj is intentionally excluded: MLAAttention absorbs kv_b_proj.weight
# into W_UK / W_UV BMMs during decode (it is called as a 2D linear only in
# prefill context computation).
HY4_SKINNY_SUFFIXES: tuple[str, ...] = (
    ".q_a_proj",
    ".kv_a_proj_with_mqa",
    ".q_b_proj",
    ".linear_gate",
    ".o_proj",
    ".routed_expert_down_proj",
    ".routed_expert_up_proj",
    ".shared_experts.gate_up_proj",
    ".shared_experts.down_proj",
    ".mlp.gate_up_proj",
    ".mlp.down_proj",
    ".indexer.query_projection",
    ".indexer.token_key_projection",
    ".indexer.head_weight_projection",
)

# Hy4 / Hy4.1 Flash TP2 local (N, K) BF16 weight shapes (hidden=3072, 42 layers:
# 12 sparse layers {0,1,5,9,13,17,21,25,29,33,37,41}, 30 SWA layers, 1 dense MLP
# at layer 0, 41 MoE MLP layers at 1..41).
HY4_SKINNY_SHAPES: dict[tuple[int, int], str] = {
    (1024, 3072): "q_a_proj (replicated, 42 layers)",
    (576, 3072): "kv_a_proj_with_mqa (replicated, 42 layers)",
    (4096, 1024): "q_b_proj sparse TP2 16h (12 layers; 1 BF16 on FP8-attn pack)",
    (8192, 1024): "q_b_proj SWA TP2 32h (30 layers; 0 BF16 on FP8-attn pack)",
    (4096, 3072): "linear_gate sparse TP2 16h (12 layers; 1 BF16 on FP8-attn pack)",
    (8192, 3072): "linear_gate SWA TP2 32h (30 layers; 0 BF16 on FP8-attn pack)",
    (3072, 4096): "o_proj sparse TP2 16h (12 layers; 1 BF16 on FP8-attn pack)",
    (3072, 8192): "o_proj SWA TP2 32h (30 layers; 0 BF16 on FP8-attn pack)",
    (1536, 3072): "routed_expert_down_proj + shared_experts.gate_up_proj TP2 (82 calls)",
    (3072, 1536): "routed_expert_up_proj (replicated, 41 layers; residual addmm)",
    (3072, 768): "shared_experts.down_proj TP2 (41 layers)",
    (2048, 1024): "indexer.query_projection (replicated, 12 sparse layers)",
    (128, 3072): "indexer.token_key_projection (replicated, 12 sparse layers)",
    (16, 3072): "indexer.head_weight_projection (replicated, 12 sparse layers)",
    (13824, 3072): "dense mlp.gate_up_proj TP2 (layer 0)",
    (3072, 6912): "dense mlp.down_proj TP2 (layer 0)",
    # Absorbed into MLA W_UK/W_UV BMMs during decode (0 decode linear calls).
    (7168, 512): "kv_b_proj sparse TP2 16h (absorbed into MLA BMMs at decode)",
    (14336, 512): "kv_b_proj SWA TP2 32h (absorbed into MLA BMMs at decode)",
}

# (N, K) -> (calls_all_bf16_attn, calls_fp8_attn_pack, label)
# On the W4A16 + FP8-attention pack (attn_fp8_block128 targets layers 1..41
# q_b_proj, o_proj, linear_gate), layer 0 (sparse) stays BF16 while layers 1..41
# are FP8; all other listed shapes remain BF16 across all layers.
HY4_SKINNY_SHAPE_META: dict[tuple[int, int], tuple[int, int, str]] = {
    (1024, 3072): (42, 42, "q_a_proj"),
    (576, 3072): (42, 42, "kv_a_proj_with_mqa"),
    (4096, 1024): (12, 1, "q_b_proj_sparse"),
    (8192, 1024): (30, 0, "q_b_proj_swa"),
    (4096, 3072): (12, 1, "linear_gate_sparse"),
    (8192, 3072): (30, 0, "linear_gate_swa"),
    (3072, 4096): (12, 1, "o_proj_sparse"),
    (3072, 8192): (30, 0, "o_proj_swa"),
    (1536, 3072): (82, 82, "routed_down+shared_gate_up"),
    (3072, 1536): (41, 41, "routed_up"),
    (3072, 768): (41, 41, "shared_down"),
    (2048, 1024): (12, 12, "indexer_query"),
    (128, 3072): (12, 12, "indexer_key"),
    (16, 3072): (12, 12, "indexer_head_weight"),
    (13824, 3072): (1, 1, "dense_gate_up"),
    (3072, 6912): (1, 1, "dense_down"),
    (7168, 512): (0, 0, "kv_b_proj_sparse_absorbed"),
    (14336, 512): (0, 0, "kv_b_proj_swa_absorbed"),
}

# Shapes whose forward can pass residual=shared_output via LatentUpProjection.
# Residual skinny fusion is permanently disabled (HY4_SKINNY_RESIDUAL_ENABLED=False).
HY4_SKINNY_RESIDUAL_SHAPES: frozenset[tuple[int, int]] = frozenset({(3072, 1536)})

# Fixed static exclusion table (no runtime accuracy check): every (N, K, M)
# cell that was less exact than the shipped path against FP64, scattered, or was
# slower than it, on random inputs or on recorded ones. These cells always stay on
# the shipped path (hy4_bf16_gemm where routed, else cuBLAS F.linear).
HY4_SKINNY_EXCLUDED_CELLS: frozenset[tuple[int, int, int]] = frozenset(
    {
        # Less exact than the shipped path (random inputs):
        (4096, 1024, 1),   # q_b_proj_sparse@1
        (2048, 1024, 1),   # indexer_query@1
        (13824, 3072, 4),  # dense_gate_up@4 (also -51.55..+28.61 us scatter)
        # Less exact than the shipped path (recorded inputs):
        (1024, 3072, 1),   # q_a_proj@1
        (576, 3072, 1),    # kv_a_proj_with_mqa@1
        (576, 3072, 4),    # kv_a_proj_with_mqa@4
        (576, 3072, 6),    # kv_a_proj_with_mqa@6
        (1536, 3072, 1),   # routed_down+shared_gate_up@1
        (1536, 3072, 4),   # routed_down+shared_gate_up@4
        (3072, 1536, 1),   # routed_up@1
        (3072, 768, 1),    # shared_down@1
        (128, 3072, 1),    # indexer_key@1
        (128, 3072, 6),    # indexer_key@6
        # dense_gate_up M >= 4 (slower / unstable):
        (13824, 3072, 6),
        (13824, 3072, 8),
        (13824, 3072, 12),
        (13824, 3072, 16),
        # Not faster than the shipped path:
        (1024, 3072, 12),  # q_a_proj@12
        (1024, 3072, 16),  # q_a_proj@16
        (576, 3072, 12),   # kv_a_proj_with_mqa@12
        (576, 3072, 16),   # kv_a_proj_with_mqa@16
        (4096, 1024, 8),   # q_b_proj_sparse@8
        (4096, 1024, 12),  # q_b_proj_sparse@12
        (4096, 1024, 16),  # q_b_proj_sparse@16
        (4096, 3072, 8),   # linear_gate_sparse@8
        (4096, 3072, 12),  # linear_gate_sparse@12
        (4096, 3072, 16),  # linear_gate_sparse@16
        (3072, 4096, 6),   # o_proj_sparse@6
        (3072, 4096, 8),   # o_proj_sparse@8
        (3072, 4096, 12),  # o_proj_sparse@12
        (3072, 4096, 16),  # o_proj_sparse@16
        (1536, 3072, 12),  # routed_down+shared_gate_up@12
        (1536, 3072, 16),  # routed_down+shared_gate_up@16
        (3072, 1536, 8),   # routed_up@8
        (3072, 1536, 12),  # routed_up@12
        (3072, 1536, 16),  # routed_up@16
        (3072, 768, 8),    # shared_down@8
        (3072, 768, 12),   # shared_down@12
        (3072, 768, 16),   # shared_down@16
        (2048, 1024, 12),  # indexer_query@12
        (2048, 1024, 16),  # indexer_query@16
        (128, 3072, 12),   # indexer_key@12
        (128, 3072, 16),   # indexer_key@16
        (3072, 6912, 8),   # dense_down@8
        (3072, 6912, 12),  # dense_down@12
        (3072, 6912, 16),  # dense_down@16
    }
)


def hy4_skinny_enabled() -> bool:
    """MERLIN_HY4_SKINNY_GEMM (strict 0/1, default off)."""
    return bool(read_registered(ENV_NAME))


def derive_hy4_config(n: int, k: int, m: int) -> SkinnyGemmConfig | None:
    """Derive a GA102 static-K skinny GEMM config for ``(N, K)`` at ``m`` rows.

    For explicit benchmark sweeps and tests only; never used automatically in
    serving. Enforces ``1 <= m <= HY4_SKINNY_MAX_M`` (16).
    """
    if not (1 <= m <= HY4_SKINNY_MAX_M):
        return None
    if k <= 0 or n <= 0:
        return None
    cfg = derive_config(n, k, m)
    if cfg is not None:
        return cfg
    block0 = _preferred_block(n)
    v_cap = _vector_width_cap(m)
    best: tuple[float, int, int, int] | None = None
    for block in range(32, 513, 32):
        for vector_width in (2, 4, 8):
            if vector_width > v_cap:
                continue
            tile = block * vector_width
            if k % tile or k // tile < 2:
                continue
            score = abs(math.log2(block / block0)) + 0.5 * math.log2(
                v_cap / vector_width
            )
            cand = (score, -vector_width, block, vector_width)
            if best is None or cand < best:
                best = cand
    if best is None:
        return None
    _, _, block, vector_width = best
    return SkinnyGemmConfig(m, block, 1, vector_width=vector_width, static_k=k)


def derive_hy4_plans(
    rows: tuple[int, ...] = HY4_SKINNY_ROWS,
) -> dict[tuple[int, int], Plan]:
    """Derived GA102 plans for benchmark sweeps/tests only (never active in serving)."""
    plans: dict[tuple[int, int], Plan] = {}
    for shape, (calls_all, _calls_fp8, _label) in HY4_SKINNY_SHAPE_META.items():
        if calls_all == 0:
            continue
        n, k = shape
        plan: Plan = {}
        for m in rows:
            cfg = derive_hy4_config(n, k, m)
            if cfg is not None:
                plan[m] = cfg
        if plan:
            plans[shape] = plan
    return plans


# Derived helper table for benchmark sweep/testing ONLY. Never returned by
# active_plans() or installed in serving.
HY4_SKINNY_DERIVED_PLANS: dict[tuple[int, int], Plan] = derive_hy4_plans()

# The subset that won on recorded Hy4.1 inputs (one RTX 3090, L2 cold): 32
# (N, K, M) entries across 13 active BF16 decode shapes, strictly disjoint from the
# 46 cells in HY4_SKINNY_EXCLUDED_CELLS.
HY4_SKINNY_QUALIFIED_PLANS: dict[tuple[int, int], Plan] = {
    (1024, 3072): {  # q_a_proj (42 calls)
        4: SkinnyGemmConfig(4, 128, 1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 192, 1, vector_width=8, static_k=3072),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=8, static_k=3072),
    },
    (576, 3072): {  # kv_a_proj_with_mqa (42 calls)
        8: SkinnyGemmConfig(8, 64, 1, vector_width=8, static_k=3072),
    },
    (4096, 1024): {  # q_b_proj_sparse (12 all / 1 fp8)
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=1024),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=1024),
    },
    (4096, 3072): {  # linear_gate_sparse (12 all / 1 fp8)
        1: SkinnyGemmConfig(1, 64, 1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=3072),
    },
    (3072, 4096): {  # o_proj_sparse (12 all / 1 fp8)
        1: SkinnyGemmConfig(1, 256, 1, vector_width=8, static_k=4096),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=8, static_k=4096),
    },
    (1536, 3072): {  # routed_down+shared_gate_up (82 calls)
        6: SkinnyGemmConfig(6, 32, 2, vector_width=8, static_k=3072),
        8: SkinnyGemmConfig(8, 32, 2, vector_width=4, static_k=3072),
    },
    (3072, 1536): {  # routed_up (41 calls; plain only, residual disabled)
        4: SkinnyGemmConfig(4, 128, 1, vector_width=4, static_k=1536),
        6: SkinnyGemmConfig(6, 96, 1, vector_width=8, static_k=1536),
    },
    (3072, 768): {  # shared_down (41 calls)
        4: SkinnyGemmConfig(4, 64, 1, vector_width=4, static_k=768),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=768),
    },
    (2048, 1024): {  # indexer_query (12 calls)
        4: SkinnyGemmConfig(4, 64, 1, vector_width=8, static_k=1024),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=1024),
        8: SkinnyGemmConfig(8, 32, 2, vector_width=8, static_k=1024),
    },
    (128, 3072): {  # indexer_key (12 calls)
        4: SkinnyGemmConfig(4, 64, 1, vector_width=8, static_k=3072),
        8: SkinnyGemmConfig(8, 128, 2, vector_width=2, static_k=3072),
    },
    (16, 3072): {  # indexer_head_weight (12 calls)
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=3072),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=3072),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=8, static_k=3072),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=3072),
        12: SkinnyGemmConfig(12, 128, 1, vector_width=8, static_k=3072),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=2, static_k=3072),
    },
    (13824, 3072): {  # dense_gate_up (1 call; M >= 4 excluded)
        1: SkinnyGemmConfig(1, 64, 1, vector_width=8, static_k=3072),
    },
    (3072, 6912): {  # dense_down (1 call)
        1: SkinnyGemmConfig(1, 96, 2, vector_width=8, static_k=6912),
        4: SkinnyGemmConfig(4, 96, 2, vector_width=8, static_k=6912),
        6: SkinnyGemmConfig(6, 96, 1, vector_width=8, static_k=6912),
    },
}

assert {
    (n, k, m)
    for (n, k), _plan in HY4_SKINNY_QUALIFIED_PLANS.items()
    for m in _plan
}.isdisjoint(HY4_SKINNY_EXCLUDED_CELLS)

_ACTIVE_PLANS_OVERRIDE: dict[tuple[int, int], Plan] | None = None


def _filter_excluded(
    plans: dict[tuple[int, int], Plan],
) -> dict[tuple[int, int], Plan]:
    """Drop every ``(N, K, M)`` cell present in ``HY4_SKINNY_EXCLUDED_CELLS``."""
    filtered: dict[tuple[int, int], Plan] = {}
    for (n, k), plan in plans.items():
        kept = {
            m: cfg
            for m, cfg in plan.items()
            if (n, k, m) not in HY4_SKINNY_EXCLUDED_CELLS
        }
        if kept:
            filtered[(n, k)] = kept
    return filtered


def active_plans(
    *, include_excluded: bool = False
) -> tuple[dict[tuple[int, int], Plan], bool]:
    """Return ``(plans, is_qualified)`` for the current process.

    Never falls back to ``HY4_SKINNY_DERIVED_PLANS`` in serving: when no
    qualified table (or explicit override) is populated, returns ``({}, False)``
    so ``install()`` stands down onto the shipped path. Always strips cells in
    ``HY4_SKINNY_EXCLUDED_CELLS`` unless ``include_excluded=True``.
    """
    raw = (
        _ACTIVE_PLANS_OVERRIDE
        if _ACTIVE_PLANS_OVERRIDE is not None
        else HY4_SKINNY_QUALIFIED_PLANS
    )
    if not raw:
        return {}, False
    plans = raw if include_excluded else _filter_excluded(raw)
    if not plans:
        return {}, False
    return plans, True


def validate_plan_entry(n: int, k: int, m: int, cfg: SkinnyGemmConfig) -> None:
    """Validate that a plan entry is legal on GA102 and respects M <= 16."""
    if not (1 <= m <= HY4_SKINNY_MAX_M):
        raise ValueError(
            f"Hy4 skinny GEMM row count M={m} outside 1..{HY4_SKINNY_MAX_M}"
        )
    if cfg.num_rows != m:
        raise ValueError(f"config.num_rows={cfg.num_rows} != M={m}")
    if cfg.block_size <= 0 or cfg.block_size % 32 != 0 or cfg.block_size > 512:
        raise ValueError(f"invalid block_size={cfg.block_size}")
    if cfg.vector_width not in (2, 4, 8):
        raise ValueError(f"invalid vector_width={cfg.vector_width}")
    if cfg.outputs_per_block < 1 or n % cfg.outputs_per_block != 0:
        raise ValueError(
            f"outputs_per_block={cfg.outputs_per_block} does not divide N={n}"
        )
    tile = cfg.block_size * cfg.vector_width
    if k % tile != 0 or k // tile < 2:
        raise ValueError(f"K={k} must hold >= 2 tiles of {tile}")
    if cfg.static_k is not None and cfg.static_k != k:
        raise ValueError(f"static_k={cfg.static_k} != K={k}")


def format_plans_json(plans: dict[tuple[int, int], Plan]) -> dict[str, Any]:
    """Serialize a plan table to a JSON-compatible dictionary."""
    out: dict[str, dict[str, dict[str, int | None]]] = {}
    for (n, k), plan in sorted(plans.items()):
        key = f"{n},{k}"
        out[key] = {
            str(m): {
                "block_size": cfg.block_size,
                "outputs_per_block": cfg.outputs_per_block,
                "k_unroll": cfg.k_unroll,
                "vector_width": cfg.vector_width,
                "static_k": cfg.static_k,
            }
            for m, cfg in sorted(plan.items())
        }
    return {"max_m": HY4_SKINNY_MAX_M, "plans": out}


def load_plans_json(
    path: str | Path, *, filter_excluded: bool = True
) -> dict[tuple[int, int], Plan]:
    """Load and validate a winning-plan JSON of the kernel bench.

    Always strips cells in ``HY4_SKINNY_EXCLUDED_CELLS`` unless
    ``filter_excluded=False`` (for explicit benchmark sweep analysis).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_plans = data.get("plans", data)
    if not isinstance(raw_plans, dict):
        raise ValueError("plan JSON must contain a 'plans' object")
    plans: dict[tuple[int, int], Plan] = {}
    for shape_key, row_map in raw_plans.items():
        n_str, k_str = shape_key.split(",", 1)
        n, k = int(n_str), int(k_str)
        plan: Plan = {}
        for m_str, spec in row_map.items():
            m = int(m_str)
            cfg = SkinnyGemmConfig(
                num_rows=m,
                block_size=int(spec["block_size"]),
                outputs_per_block=int(spec.get("outputs_per_block", 1)),
                k_unroll=int(spec.get("k_unroll", 1)),
                vector_width=int(spec.get("vector_width", 8)),
                static_k=(
                    int(spec["static_k"])
                    if spec.get("static_k") is not None
                    else k
                ),
            )
            validate_plan_entry(n, k, m, cfg)
            plan[m] = cfg
        if plan:
            plans[(n, k)] = plan
    return _filter_excluded(plans) if filter_excluded else plans


def set_plans_override(plans: dict[tuple[int, int], Plan] | None) -> None:
    """Install or clear an explicit plan table override (for sweeps/tests)."""
    global _ACTIVE_PLANS_OVERRIDE
    if plans is not None:
        for (n, k), plan in plans.items():
            for m, cfg in plan.items():
                validate_plan_entry(n, k, m, cfg)
    _ACTIVE_PLANS_OVERRIDE = plans


def _lookup_config(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> SkinnyGemmConfig | None:
    """Return the active SkinnyGemmConfig if ``(x, weight)`` is eligible."""
    if x.ndim != 2 or weight.ndim != 2:
        return None
    m = x.shape[0]
    if not (1 <= m <= HY4_SKINNY_MAX_M):
        return None
    if x.shape[1] != weight.shape[1]:
        return None
    plans, _ = active_plans()
    plan = plans.get((weight.shape[0], weight.shape[1]))
    if plan is None:
        return None
    config = plan.get(m)
    if config is None:
        return None
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or x.device != weight.device
        or weight.data_ptr() % (config.vector_width * weight.element_size()) != 0
        or not row_stride_ok(x, config)
        or not shape_dynamic_skinny_gemm.is_available()
    ):
        return None
    return config


def _hy4_skinny_linear_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    fallback_bf16_gemm: bool = False,
) -> torch.Tensor:
    config = _lookup_config(x, weight)
    if config is not None:
        return shape_dynamic_skinny_gemm(x, weight, config)
    if fallback_bf16_gemm:
        from vllm.merlin import hy4_bf16_gemm as _bf16

        splits = _bf16.linear_split(x, weight)
        if splits is not None:
            return _bf16.linear(x, weight, splits)
    return torch.nn.functional.linear(x, weight)


def _hy4_skinny_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    fallback_bf16_gemm: bool = False,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def _hy4_skinny_addmm_impl(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    if not HY4_SKINNY_RESIDUAL_ENABLED:
        return torch.addmm(residual, x, weight.t())
    config = _lookup_config(x, weight)
    if (
        config is not None
        and residual.ndim == 2
        and residual.shape == (x.shape[0], weight.shape[0])
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.device == x.device
        and residual.is_contiguous()
    ):
        return shape_dynamic_skinny_gemm(x, weight, config, residual=residual)
    return torch.addmm(residual, x, weight.t())


def _hy4_skinny_addmm_fake(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


_OPS_REGISTERED = False


def _ensure_custom_ops_registered() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="hy4_skinny_linear",
        op_func=_hy4_skinny_linear_impl,
        fake_impl=_hy4_skinny_linear_fake,
    )
    direct_register_custom_op(
        op_name="hy4_skinny_addmm",
        op_func=_hy4_skinny_addmm_impl,
        fake_impl=_hy4_skinny_addmm_fake,
    )
    _OPS_REGISTERED = True


def hy4_skinny_addmm(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """Dispatch ``residual + x @ weight.t()`` via in-place ``addmm_`` (residual fusion disabled)."""
    if (
        not HY4_SKINNY_RESIDUAL_ENABLED
        or x.ndim != 2
        or not (1 <= x.shape[0] <= HY4_SKINNY_MAX_M)
    ):
        return residual.addmm_(x, weight.t())
    _ensure_custom_ops_registered()
    return torch.ops.vllm.hy4_skinny_addmm(x, weight, residual)


def _make_linear_method(stock_method: Any, *, fallback_bf16_gemm: bool = False) -> Any:
    """Wrap ``stock_method`` without importing layers at module load time."""
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class _Hy4SkinnyUnquantizedLinearMethod(UnquantizedLinearMethod):
        def __init__(
            self, inner: UnquantizedLinearMethod, use_bf16_gemm: bool
        ) -> None:
            # Keep inner._gemm_impl verbatim so hy4_bf16_gemm's wrapper (and its
            # _hy4_bf16_gemm_wrapped attribute) stays intact on fallback paths.
            self._gemm_impl = inner._gemm_impl
            self._bf16_gemm_fallback = use_bf16_gemm

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                bias is None
                and x.is_cuda
                and x.ndim == 2
                and x.dtype == torch.bfloat16
                and not envs.VLLM_BATCH_INVARIANT
            ):
                return torch.ops.vllm.hy4_skinny_linear(
                    x, layer.weight, self._bf16_gemm_fallback
                )
            return super().apply(layer, x, bias)

    return _Hy4SkinnyUnquantizedLinearMethod(stock_method, fallback_bf16_gemm)


def inert_reason() -> str | None:
    """Why MERLIN_HY4_SKINNY_GEMM=1 changes nothing in this process, or None."""
    from vllm import envs
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.platforms import current_platform

    if envs.VLLM_BATCH_INVARIANT:
        return "batch-invariant mode is on"
    if not current_platform.is_cuda():
        return "no NVIDIA CUDA device"
    if torch.version.hip is not None:
        return "HIP device is not supported"
    if not current_platform.is_device_capability((8, 6)):
        cap = current_platform.get_device_capability()
        return f"the device is sm_{cap[0]}{cap[1]}, not sm_86"
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size != 2:
        return f"TP is {tp_size}, not 2"
    if not shape_dynamic_skinny_gemm.is_available():
        return "CuTe DSL is not importable"
    return None


_LOGGED = False


def _log_once(
    reason: str | None,
    plans: dict[tuple[int, int], Plan] | None = None,
) -> None:
    global _LOGGED
    if _LOGGED:
        return
    _LOGGED = True
    if reason is not None:
        logger.warning(
            "[merlin] hy4_skinny_gemm INERT (%s=1 set, shipped path runs): %s",
            ENV_NAME,
            reason,
        )
        return
    if not _speaks_for_the_engine():
        return
    active = plans or {}
    num_plans = sum(len(p) for p in active.values())
    max_rows = max((max(p) for p in active.values() if p), default=0)
    logger.info(
        "MERLIN_HY4_SKINNY_GEMM active: plans=%d max_rows=%d",
        num_plans,
        max_rows,
    )


def install(owner: torch.nn.Module) -> bool:
    """Install SM86 skinny GEMM on eligible BF16 linear submodules of ``owner``.

    Returns True when installed on at least one submodule, else False.
    Checks ``MERLIN_HY4_SKINNY_GEMM`` first so switch-off performs zero module
    walks, CUDA probes, custom-op registrations, or CuTe DSL imports.

    Coexists with ``MERLIN_HY4_BF16_GEMM=1``: keeps ``hy4_bf16_gemm`` wrapped
    layers and ``mla_attn._hy4_bf16_gemm`` intact, dispatching per ``(shape, M)``.

    Compile-ahead: warms EVERY ``(N, K, M)`` plan in ``active_plans()`` (plain,
    ``has_residual=False``) so zero CuTe DSL kernels compile mid-step.
    """
    if not hy4_skinny_enabled():
        return False

    plans, _is_qualified = active_plans()
    if not plans:
        stand_down(
            logger,
            "MERLIN_HY4_SKINNY_GEMM",
            "no qualified skinny GEMM plans loaded",
            "shipped hy4_bf16_gemm / cuBLAS",
        )
        return False

    reason = inert_reason()
    _log_once(reason, plans)
    if reason is not None:
        return False

    from vllm.merlin.stock_gemm import is_stock_unquantized_gemm
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    _ensure_custom_ops_registered()

    matched: Counter[tuple[int, int]] = Counter()
    bf16_coexist = 0
    for layer in owner.modules():
        if not isinstance(layer, LinearBase):
            continue
        prefix = getattr(layer, "prefix", "")
        if not prefix.endswith(HY4_SKINNY_SUFFIXES):
            continue
        method = getattr(layer, "quant_method", None)
        if type(method) is not UnquantizedLinearMethod:
            continue
        orig_impl = method._gemm_impl
        inner_impl = getattr(orig_impl, "_hy4_bf16_gemm_wrapped", orig_impl)
        is_bf16_wrapped = inner_impl is not orig_impl
        if layer.bias is not None:
            continue
        weight = getattr(layer, "weight", None)
        if weight is None or weight.dtype != torch.bfloat16 or weight.ndim != 2:
            continue
        if not is_stock_unquantized_gemm(inner_impl, weight):
            continue
        shape = (weight.shape[0], weight.shape[1])
        plan = plans.get(shape)
        if not plan:
            continue
        layer.quant_method = _make_linear_method(
            method, fallback_bf16_gemm=is_bf16_wrapped
        )
        matched[shape] += 1
        if is_bf16_wrapped:
            bf16_coexist += 1

    if matched:
        # Compile-ahead: register every config in active_plans() during install
        # so zero CuTe DSL kernels compile mid-step on any rank.
        all_plain = {
            cfg for plan in plans.values() for cfg in plan.values()
        }
        shape_dynamic_skinny_gemm.request_warmup_configs(
            torch.bfloat16, all_plain, has_residual=False
        )
        logger.info(
            "[merlin] hy4_skinny_gemm: installed on %d linears "
            "(%d coexisting with hy4_bf16_gemm) by (N, K): %s",
            sum(matched.values()),
            bf16_coexist,
            dict(sorted(matched.items())),
        )
    return bool(matched)


__all__ = [
    "ENV_NAME",
    "HY4_SKINNY_DERIVED_PLANS",
    "HY4_SKINNY_EXCLUDED_CELLS",
    "HY4_SKINNY_MAX_M",
    "HY4_SKINNY_QUALIFIED_PLANS",
    "HY4_SKINNY_RESIDUAL_ENABLED",
    "HY4_SKINNY_RESIDUAL_SHAPES",
    "HY4_SKINNY_ROWS",
    "HY4_SKINNY_SHAPES",
    "HY4_SKINNY_SHAPE_META",
    "HY4_SKINNY_SUFFIXES",
    "OTHER_GEMM_ENV",
    "active_plans",
    "derive_hy4_config",
    "derive_hy4_plans",
    "format_plans_json",
    "hy4_skinny_addmm",
    "hy4_skinny_enabled",
    "inert_reason",
    "install",
    "load_plans_json",
    "set_plans_override",
    "validate_plan_entry",
]
