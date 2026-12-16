# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""SM86 (RTX 3090 / A6000) skinny-GEMM plans for the Qwen4Exp decode linears.

MERLIN_SM86_SKINNY_GEMM (default off). Upstream vLLM #73057 runs the CuTe DSL
skinny GEMM (``vllm/model_executor/kernels/linear/cute_dsl``) on SM80 for the
BF16 linears of Qwen4-35B-A3B (A800: c1 +5.7 %, c2 +6.9 %). This module is the
SM86 counterpart: a plan table keyed by the local ``(N, K)`` weight shape and the
token count, consumed by ``vllm/models/qwen4_exp/nvidia/low_latency_gemm.py``.
Credit: the SM80 enablement (the ``elect_one`` guard, the plan shape and the
keep-only-where-it-wins rule) is vLLM #73057; the tile choices below are ours.

Output identity. The skinny kernel is NOT bit-identical to ``F.linear``. It
accumulates each output in fp32 as (a) a per-thread sum over K tiles, (b) a
butterfly warp reduction, (c) a sum of the per-warp partials, and rounds once to
bf16; cuBLAS orders its fp32 accumulation differently (tensor-core k16 chains and
split-K). Both are fp32-accumulated, so results agree to fp32 rounding and a
bf16 output differs from cuBLAS in the last bit for a small fraction of elements
(upstream measured cosine > 0.999 on its plans). The kernel has no atomics and a
fixed reduction tree per config, so it is deterministic run to run and under
CUDA-graph replay. Because it can flip a token under greedy decoding, a reference-host
row checks tokcmp against the switch-off baseline.

Where the tiles come from (GA102, 82 SMs). The derivation below gave the first
table; the 12-11 GPU gate then measured it and a config sweep retuned it (more
than 5 % faster configs adopted, plans that still lose to F.linear removed; see
the comment on ``QWEN4_EXP_SM86_GEMM_PLANS``). The rules explain the starting
point, not every retuned entry (the sweep also tried outputs_per_block 2):

* Residency. A 64-register kernel (``-maxrregcount=64``) keeps at most 1024
  threads (32 warps) resident per SM; GA102 also allows only 16 resident blocks
  per SM (GA100/A800: 32). So the A800's one-warp blocks reach 32 warps/SM there
  but only 16 here; this table raises the block size until the grid fills the SM
  (>= ~24 active warps) and uses the widest block (256) for grids too small to.
* Latency. For tiny N the whole row should be in flight at once: the block is as
  wide as the static tile rule allows (``K >= 2 * block * vector_width``).
* Registers. The accumulators and the fp32 activation tile cost about
  ``M * (vector_width + outputs_per_block)`` registers, so the vector width falls
  from 8 (M <= 4) to 4 (M <= 12) to 2 (M = 16).
* Reuse. Every block re-reads the whole ``[M, K]`` activation (from L1), so the
  activation traffic is ``M / outputs_per_block`` times the weight traffic;
  ``outputs_per_block`` stays 1 (the GA102 FP32 pipe is far from the limit at
  M <= 16: ~38 FMA per weight element fit under the 936 GB/s weight stream).
* Token counts. Weights up to 4 MiB take M in {1, 2, 3, 4, 6, 8, 12, 16} (the
  capture sizes up to the kernel's limit of 16; a DFlash2 K=7 verify step is
  M=8 at c1 and 16 at c2); weights up to 48 MiB take M <= 8 (their time is the
  weight stream, so CUDA cores stop paying near M=8); the LM head takes M <= 2.

Shapes (local to one rank, BF16 only; a quantized layer never matches because
``enable_qwen4_exp_low_latency_gemm`` swaps only ``UnquantizedLinearMethod``):
Qwen4-35B-A3B (hidden 2048, 40 layers, 30 GDN + 10 QSA, vocab 248320) and
Flash-Next (hidden 2560, 48 layers, 36 GDN + 12 QSA, vocab 248320) at TP2 (the
2x3090 and quad rows) and, for Qwen4, TP4. The hyper-connection mixers are left
to MERLIN_QWEN4_HC_FUSED; the one-call-per-step final HC down projection is not
worth a plan. TP1 shapes are not covered (no 3090 row runs them).
"""

from __future__ import annotations

import math

from vllm.logger import init_logger
from vllm.merlin.envs import read_registered
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    shape_dynamic_skinny_gemm,
)

logger = init_logger(__name__)

# GA102 (compute capability 8.6).
GA102_NUM_SMS = 82
GA102_MAX_BLOCKS_PER_SM = 16
GA102_MAX_THREADS_PER_SM = 1536
GA102_REG_CAP = 64  # the kernel is compiled with -maxrregcount=64
GA102_RESIDENT_THREADS = min(GA102_MAX_THREADS_PER_SM, 65536 // GA102_REG_CAP)
GA102_TARGET_WARPS_PER_SM = 24
GA102_SMEM_PER_BLOCK_MAX = 48 * 1024  # static smem per block without opt-in

SKINNY_MAX_M = 16  # shape_dynamic_skinny_gemm requires 1 <= M <= 16
TINY_WEIGHT_BYTES = 4 << 20
MEDIUM_WEIGHT_BYTES = 48 << 20
M_ALL = (1, 2, 3, 4, 6, 8, 12, 16)
M_MEDIUM = (1, 2, 3, 4, 6, 8)
M_HEAD = (1, 2)

Plan = dict[int, SkinnyGemmConfig]

# Local (N, K) -> what runs there. Replicated shapes are the same at every TP.
QWEN4_SM86_SHAPES: dict[tuple[int, int], str] = {
    # Qwen4-35B-A3B (hidden 2048).
    (1, 2048): "q4 shared_expert_gate (replicated)",
    (256, 2048): "q4 router (replicated); TP4 shared_expert.gate_up",
    (32, 2048): "q4 GDN in_proj_ba TP2",
    (16, 2048): "q4 GDN in_proj_ba TP4",
    (512, 2048): "q4 TP2 shared_expert.gate_up; TP4 mtp.fc_*",
    (1024, 2048): "q4 TP2 mtp.fc_*",
    (2048, 256): "q4 TP2 shared_expert.down_proj",
    (2048, 128): "q4 TP4 shared_expert.down_proj",
    (6144, 2048): "q4 GDN in_proj_qkvz TP2",
    (3072, 2048): "q4 GDN in_proj_qkvz TP4",
    (2048, 2048): "q4 TP2 GDN out_proj and QSA o_proj",
    (2048, 1024): "q4 TP4 GDN out_proj and QSA o_proj",
    (5248, 2048): "q4 QSA qkv_proj + index_qk TP2",
    (3200, 2048): "q4 QSA qkv_proj + index_qk TP4",
    (124160, 2048): "q4 lm_head TP2",
    (62080, 2048): "q4 lm_head TP4",
    # Flash-Next (hidden 2560), TP2.
    (1, 2560): "fn shared_expert_gate (replicated)",
    (512, 2560): "fn router (replicated)",
    (48, 2560): "fn GDN in_proj_ba TP2",
    (640, 2560): "fn shared_expert.gate_up TP2",
    (1280, 2560): "fn mtp.fc_* TP2",
    (2560, 320): "fn shared_expert.down_proj TP2",
    (8192, 2560): "fn GDN in_proj_qkvz TP2",
    (2560, 3072): "fn GDN out_proj and QSA o_proj TP2",
    (7296, 2560): "fn QSA qkv_proj + index_qk TP2",
    (124160, 2560): "fn lm_head TP2",
}


def token_counts(n: int, k: int) -> tuple[int, ...]:
    """The decode token counts a plan is derived for, by weight size."""
    weight_bytes = n * k * 2
    if weight_bytes <= TINY_WEIGHT_BYTES:
        return M_ALL
    if weight_bytes <= MEDIUM_WEIGHT_BYTES:
        return M_MEDIUM
    return M_HEAD


def _vector_width_cap(m: int) -> int:
    return 8 if m <= 4 else 4 if m <= 12 else 2


def _preferred_block(n: int) -> int:
    """Smallest of 64 / 128 / 256 whose grid fills the SM (see the docstring)."""
    for block in (64, 128, 256):
        resident = min(GA102_MAX_BLOCKS_PER_SM, GA102_RESIDENT_THREADS // block)
        warps = min(n / GA102_NUM_SMS, resident) * block // 32
        if warps >= GA102_TARGET_WARPS_PER_SM:
            return block
    return 256


def derive_config(n: int, k: int, m: int) -> SkinnyGemmConfig | None:
    """The SM86 plan for an ``(N, K)`` BF16 weight at ``m`` tokens, or None.

    Static K is always used: the block and vector width are chosen so that K is
    a whole number (>= 2) of ``block * vector_width`` tiles.
    """
    if m not in token_counts(n, k) or not 1 <= m <= SKINNY_MAX_M:
        return None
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


def derive_plans() -> dict[tuple[int, int], Plan]:
    """Every plan the rules above give for ``QWEN4_SM86_SHAPES``."""
    plans: dict[tuple[int, int], Plan] = {}
    for n, k in QWEN4_SM86_SHAPES:
        plan = {}
        for m in token_counts(n, k):
            config = derive_config(n, k, m)
            if config is not None:
                plan[m] = config
        if plan:
            plans[(n, k)] = plan
    return plans


# The plan table the SM86 GPU gate keeps. Starting point: the derive_plans() output;
# retuned from the 12-11 GPU gate sweep: where the sweep found a config
# more than 5 % faster (L2-cold graph replay) it is used instead, and every (N, K, M)
# whose best config is still not faster than F.linear is absent, so that shape and
# token count run F.linear. Removed plans are listed in
# tests/merlin_cpu/test_sm86_skinny_gemm.py (REMOVED_PLANS); a shape with no plan left
# does not appear. Re-run the GPU gate after any edit.
QWEN4_EXP_SM86_GEMM_PLANS: dict[tuple[int, int], Plan] = {
    # q4 shared_expert_gate (replicated).
    (1, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
    },
    # q4 router (replicated); TP4 shared_expert.gate_up.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 2, vector_width=4, static_k=2048),
    },
    # q4 GDN in_proj_ba TP2.
    (32, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 256, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2048),
    },
    # q4 GDN in_proj_ba TP4.
    (16, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 256, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=2, static_k=2048),
    },
    # q4 TP2 shared_expert.gate_up; TP4 mtp.fc_*.
    (512, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, static_k=2048),
    },
    # q4 TP2 mtp.fc_*.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, static_k=2048),
    },
    # q4 TP2 shared_expert.down_proj.
    (2048, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=256),
        2: SkinnyGemmConfig(2, 32, 2, vector_width=4, static_k=256),
        3: SkinnyGemmConfig(3, 32, 2, vector_width=4, static_k=256),
        4: SkinnyGemmConfig(4, 32, 2, vector_width=4, static_k=256),
        6: SkinnyGemmConfig(6, 32, 2, vector_width=4, static_k=256),
    },
    # q4 TP4 shared_expert.down_proj.
    (2048, 128): {
        1: SkinnyGemmConfig(1, 32, 2, vector_width=2, static_k=128),
        2: SkinnyGemmConfig(2, 32, 2, vector_width=2, static_k=128),
        3: SkinnyGemmConfig(3, 32, 2, vector_width=2, static_k=128),
    },
    # q4 GDN in_proj_qkvz TP2.
    (6144, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2048),
    },
    # q4 GDN in_proj_qkvz TP4.
    (3072, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, static_k=2048),
    },
    # q4 TP2 GDN out_proj and QSA o_proj.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, static_k=2048),
    },
    # q4 TP4 GDN out_proj and QSA o_proj.
    (2048, 1024): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=1024),
        2: SkinnyGemmConfig(2, 64, 1, static_k=1024),
        3: SkinnyGemmConfig(3, 64, 1, static_k=1024),
        4: SkinnyGemmConfig(4, 64, 1, static_k=1024),
        6: SkinnyGemmConfig(6, 64, 1, static_k=1024),
        8: SkinnyGemmConfig(8, 32, 2, static_k=1024),
    },
    # q4 QSA qkv_proj + index_qk TP2.
    (5248, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, static_k=2048),
    },
    # q4 QSA qkv_proj + index_qk TP4.
    (3200, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, static_k=2048),
    },
    # q4 lm_head TP2.
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2048),
    },
    # q4 lm_head TP4.
    (62080, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, static_k=2048),
    },
    # fn shared_expert_gate (replicated).
    (1, 2560): {
        1: SkinnyGemmConfig(1, 160, 1, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 1, static_k=2560),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, static_k=2560),
        6: SkinnyGemmConfig(6, 320, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=2560),
    },
    # fn router (replicated).
    (512, 2560): {
        1: SkinnyGemmConfig(1, 256, 2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 1, static_k=2560),
        3: SkinnyGemmConfig(3, 160, 1, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, static_k=2560),
    },
    # fn GDN in_proj_ba TP2.
    (48, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 1, static_k=2560),
        3: SkinnyGemmConfig(3, 128, 2, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 2, vector_width=4, static_k=2560),
        6: SkinnyGemmConfig(6, 320, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 2, vector_width=2, static_k=2560),
        12: SkinnyGemmConfig(12, 320, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 256, 1, vector_width=2, static_k=2560),
    },
    # fn shared_expert.gate_up TP2.
    (640, 2560): {
        1: SkinnyGemmConfig(1, 160, 1, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 1, static_k=2560),
        3: SkinnyGemmConfig(3, 160, 1, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, static_k=2560),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2560),
    },
    # fn mtp.fc_* TP2.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2560),
        3: SkinnyGemmConfig(3, 32, 1, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2560),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2560),
    },
    # fn shared_expert.down_proj TP2.
    (2560, 320): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=320),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=320),
        3: SkinnyGemmConfig(3, 32, 2, vector_width=2, static_k=320),
        4: SkinnyGemmConfig(4, 32, 2, vector_width=2, static_k=320),
        6: SkinnyGemmConfig(6, 32, 2, vector_width=2, static_k=320),
    },
    # fn GDN in_proj_qkvz TP2.
    (8192, 2560): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2560),
        3: SkinnyGemmConfig(3, 64, 1, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2560),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2560),
    },
    # fn GDN out_proj and QSA o_proj TP2.
    (2560, 3072): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 1, static_k=3072),
        3: SkinnyGemmConfig(3, 64, 1, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=3072),
        8: SkinnyGemmConfig(8, 64, 1, static_k=3072),
    },
    # fn QSA qkv_proj + index_qk TP2.
    (7296, 2560): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, static_k=2560),
        3: SkinnyGemmConfig(3, 64, 1, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2560),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=4, static_k=2560),
    },
    # fn lm_head TP2.
    (124160, 2560): {
        1: SkinnyGemmConfig(1, 64, 1, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, static_k=2560),
    },
}


def sm86_skinny_enabled() -> bool:
    """MERLIN_SM86_SKINNY_GEMM (strict 0/1, default off)."""
    return bool(read_registered("MERLIN_SM86_SKINNY_GEMM"))


_warned_no_cutedsl = False


def qwen4_exp_sm86_plans(capability) -> dict[tuple[int, int], Plan]:
    """The SM86 table when the switch is on and the device is (8, 6), else {}."""
    global _warned_no_cutedsl
    if tuple(capability or ()) != (8, 6) or not sm86_skinny_enabled():
        return {}
    if not shape_dynamic_skinny_gemm.is_available():
        if not _warned_no_cutedsl:
            _warned_no_cutedsl = True
            logger.warning(
                "[merlin] sm86_skinny_gemm: MERLIN_SM86_SKINNY_GEMM=1 but the CuTe "
                "DSL is not importable; the stock linears run (switch has no effect)."
            )
        return {}
    return QWEN4_EXP_SM86_GEMM_PLANS


def log_active(layers_by_shape: dict[tuple[int, int], int], num_configs: int) -> None:
    """The once-per-rank proof line (prefix is what a box hook matches)."""
    logger.info(
        "[merlin] sm86_skinny_gemm: MERLIN_SM86_SKINNY_GEMM=1 active "
        "(%d shapes, %d layers, %d configs to compile)",
        len(layers_by_shape),
        sum(layers_by_shape.values()),
        num_configs,
    )


__all__ = [
    "QWEN4_EXP_SM86_GEMM_PLANS",
    "QWEN4_SM86_SHAPES",
    "derive_config",
    "derive_plans",
    "log_active",
    "qwen4_exp_sm86_plans",
    "sm86_skinny_enabled",
    "token_counts",
]
