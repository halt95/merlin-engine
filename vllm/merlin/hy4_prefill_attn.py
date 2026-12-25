# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 SM86 prefill attention: unique-KV SWA GEMM and dense-prefix / union-block DSA.

Idea from philbert440/hy4-flash-v100 (Apache-2.0); our own SM86 Triton + cuBLAS
implementation (6 Triton kernels).

Opt-in behind ``MERLIN_HY4_PREFILL_ATTN=1`` (default 0). Lossless (FP32 QK
scores via ``torch.mm(..., out_dtype=torch.float32)``, FP32 online softmax +
learnable sink + natural-log LSE, FP32-accumulated BF16/FP16 PV), not bitwise
vs ``sparse_mla`` due to cuBLAS tile reduction order.

Two prefill paths share the same unique-KV unpack + cuBLAS + Triton softmax
building blocks:

1. **SWA prefill GEMM** (replicated sliding window, ``M >= SWA_MIN_ROWS``):
   unpacks the request's unique KV span ``[max(0, prefix - W + 1), prefix + M)``
   from paged ``fp8_ds_mla`` (or BF16/FP16) into contiguous ``[num_k, 576]``
   once, then runs ``BQ=128`` blocks of FP32 QK GEMM, Triton causal-window
   sink-softmax, and PV GEMM without building a physical ``[M, 512]`` index
   table. Zero D2H sync in forward.
2. **DSA prefill** (sparse MLA, DCP1 or DCP>1):
   - Dense prefix (``pos < topk_tokens``): every token attends to all causal
     keys owned by this DCP rank in ``[0, num_local(pos + 1))``. Unpacks the
     contiguous local prefix once and runs tiled FP32 QK + Triton DCP-causal
     sink-softmax + PV (with natural-log LSE for DCP combine). Zero D2H sync
     in forward.
   - Sparse tail (``pos >= topk_tokens``): groups queries into ``BQ=64`` blocks,
     marks a per-block 64-bit (two int32) bitmask over local KV positions owned
     by this DCP rank, deterministically compacts nonzero local positions in
     ascending order into ``[u]`` + mask, reads per-block union counts on the
     host under ``gpu_sync_allowed()``, unpacks the ``u`` unique KV rows once,
     and runs sub-tiled FP32 QK + Triton bitmask sink-softmax + PV (strictly
     bounded scratch). Any block whose union exceeds ``max_u`` falls back
     cleanly to stock ``sparse_mla``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.merlin.drafter_window_kernel import (
    _u16_hi_to_fp16_scaled,
    _u16_lo_to_fp16_scaled,
)
from vllm.merlin.hy4_kernels import _decode_e4m3, _sparse_outputs, sparse_mla
from vllm.merlin.hy4_prefill_workspace import (
    prefill_u16_enabled,
    prefill_u16_launch_kwargs,
)
from vllm.merlin.stand_down import stand_down
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)

logger = init_logger(__name__)

LOG2E = tl.constexpr(1.4426950408889634)
LN2 = tl.constexpr(0.6931471805599453)
_FP8_SCALE = tl.constexpr(256.0)  # constexpr: read inside @triton.jit

_PREFILL_U16 = prefill_u16_enabled()

LATENT_DIM = 512
ROPE_DIM = 64
HEAD_DIM = LATENT_DIM + ROPE_DIM  # 576
PACKED_ROW_BYTES = 656

SWA_MIN_ROWS = 64
SWA_BQ = 128
DSA_DENSE_MIN_ROWS = 32
DSA_UNION_MIN_ROWS = 64
DSA_UNION_BQ = 64
DSA_UNION_MAX_U = 6144
DSA_MASK_BUDGET_BYTES = 16 * 1024 * 1024
DSA_SCORE_BUDGET_BYTES = 16 * 1024 * 1024


def prefill_attn_enabled() -> bool:
    """Strict 0/1 check for MERLIN_HY4_PREFILL_ATTN (default off)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered("MERLIN_HY4_PREFILL_ATTN"))


@dataclass
class PrefillAttnStats:
    """Host-side ran-proof counters (zero GPU overhead, never read in capture)."""

    swa_gemm_calls: int = 0
    swa_gemm_tokens: int = 0
    dsa_dense_calls: int = 0
    dsa_dense_tokens: int = 0
    dsa_union_calls: int = 0
    dsa_union_blocks: int = 0
    dsa_union_tokens: int = 0
    dsa_fallback_blocks: int = 0
    stock_fallback_calls: int = 0

    def reset(self) -> None:
        self.swa_gemm_calls = 0
        self.swa_gemm_tokens = 0
        self.dsa_dense_calls = 0
        self.dsa_dense_tokens = 0
        self.dsa_union_calls = 0
        self.dsa_union_blocks = 0
        self.dsa_union_tokens = 0
        self.dsa_fallback_blocks = 0
        self.stock_fallback_calls = 0


_STATS = PrefillAttnStats()


def get_stats() -> PrefillAttnStats:
    return _STATS


def reset_stats() -> None:
    _STATS.reset()


# ---------------------------------------------------------------------------
# Pure-Python planning helpers (CPU-testable)
# ---------------------------------------------------------------------------


def num_local_tokens(n: int, dcp_size: int, dcp_rank: int, interleave: int) -> int:
    """Count global tokens in ``[0, n)`` owned by ``dcp_rank``."""
    if n <= 0:
        return 0
    if dcp_size <= 1:
        return int(n)
    span = interleave * dcp_size
    rem = int(n) % span
    extra = max(0, min(rem - dcp_rank * interleave, interleave))
    return (int(n) // span) * interleave + extra


def pad8(n: int) -> int:
    """Round ``n`` up to a multiple of 8 for SM86 cuBLAS Tensor-Core alignment."""
    return (int(n) + 7) & ~7


def choose_q_step(
    bq: int,
    heads: int,
    u_pad: int,
    budget_bytes: int = DSA_SCORE_BUDGET_BYTES,
) -> int:
    """Largest query sub-tile <= ``bq`` keeping S (FP32) + P (BF16/FP16) within budget."""
    row_bytes = max(1, 6 * int(heads) * max(1, int(u_pad)))
    max_q = max(1, int(budget_bytes) // row_bytes)
    if max_q >= bq:
        return int(bq)
    if max_q >= 8:
        return (max_q // 8) * 8
    return max_q


def choose_union_batch_blocks(
    total_blks: int,
    local_seq_len: int,
    budget_bytes: int = DSA_MASK_BUDGET_BYTES,
) -> int:
    """Number of 64-query blocks whose 2 x int32 bitmask fits ``budget_bytes``."""
    if total_blks <= 0:
        return 0
    per_blk_bytes = max(1, int(local_seq_len) * 8)
    max_blks = max(1, int(budget_bytes) // per_blk_bytes)
    return min(int(total_blks), 64, max_blks)


def plan_request_spans(
    qsl_cpu: list[int],
    seq_cpu: list[int],
    num_decodes: int,
    num_reqs: int,
    max_tokens: int,
) -> list[tuple[int, int, int, int, int]] | None:
    """Extract ``(req_idx, begin, end, prefix, seq_len)`` for prefill requests.

    Returns ``None`` if the metadata is malformed or truncated so the caller
    can fall back to stock ``sparse_mla``.
    """
    if num_reqs <= num_decodes or len(qsl_cpu) < num_reqs + 1 or len(seq_cpu) < num_reqs:
        return None
    spans: list[tuple[int, int, int, int, int]] = []
    for req in range(num_decodes, num_reqs):
        begin = int(qsl_cpu[req])
        end = int(qsl_cpu[req + 1])
        seq_len = int(seq_cpu[req])
        if begin < 0 or end < begin or end > max_tokens:
            return None
        q_len = end - begin
        if q_len == 0:
            continue
        prefix = seq_len - q_len
        if prefix < 0:
            return None
        spans.append((req, begin, end, prefix, seq_len))
    return spans


def split_dsa_span(
    begin: int,
    end: int,
    prefix: int,
    topk_tokens: int,
    *,
    dense_min_rows: int = DSA_DENSE_MIN_ROWS,
    union_min_rows: int = DSA_UNION_MIN_ROWS,
) -> tuple[
    tuple[int, int] | None,
    tuple[int, int] | None,
    list[tuple[int, int]],
]:
    """Partition a DSA request span into dense-prefix, union-sparse, and fallback."""
    q_len = end - begin
    if q_len <= 0:
        return None, None, []
    dense_raw = min(q_len, max(0, topk_tokens - prefix))
    dense_range: tuple[int, int] | None = None
    sparse_begin = begin
    if dense_raw >= dense_min_rows:
        dense_range = (begin, begin + dense_raw)
        sparse_begin = begin + dense_raw

    rem = end - sparse_begin
    if rem <= 0:
        return dense_range, None, []
    if rem >= union_min_rows:
        return dense_range, (sparse_begin, end), []
    return dense_range, None, [(sparse_begin, end)]


# ---------------------------------------------------------------------------
# Triton kernels (SM80+, software E4M3 decode, FP32 softmax/sink/LSE)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "K_MIN",
        "NUM_K",
        "BLOCK_SIZE",
        "BLOCK_STRIDE_ROWS",
        "KV_STRIDE",
        "NUM_ROWS",
        "MAX_BLOCKS",
    ]
)
def _unpack_span_kv_kernel(
    KV,
    BLOCK_TABLE,
    OUT,
    K_MIN,
    NUM_K,
    BLOCK_SIZE,
    BLOCK_STRIDE_ROWS,
    KV_STRIDE,
    NUM_ROWS,
    MAX_BLOCKS,
    PACKED: tl.constexpr,
    IS_BF16: tl.constexpr,
    E4M3_U16: tl.constexpr = False,
    USE_ASM: tl.constexpr = False,
):
    idx = tl.program_id(0).to(tl.int64)
    if idx >= NUM_K:
        return
    lpos = K_MIN + idx
    blk_idx = lpos // BLOCK_SIZE
    off_in_blk = lpos % BLOCK_SIZE
    blk_valid = (blk_idx >= 0) & (blk_idx < MAX_BLOCKS)
    safe_blk = tl.where(blk_valid, blk_idx, 0)
    phys_blk = tl.load(BLOCK_TABLE + safe_blk, mask=blk_valid, other=-1).to(tl.int64)
    phys_row = phys_blk * BLOCK_STRIDE_ROWS + off_in_blk
    row_valid = blk_valid & (phys_blk >= 0) & (phys_row >= 0) & (phys_row < NUM_ROWS)
    safe_row = tl.where(row_valid, phys_row, 0)
    src = KV + safe_row * KV_STRIDE
    dst = OUT + idx * 576
    c = tl.arange(0, 128)
    r = tl.arange(0, 64)
    mask_c = row_valid & (c < 128)
    mask_r = row_valid & (r < 64)
    if PACKED:
        scale_base = (src + 512).to(tl.pointer_type(tl.float32))
        if E4M3_U16:
            c2 = tl.arange(0, 64)
            mask_c2 = row_valid & (c2 < 64)
            out_dtype: tl.constexpr = tl.bfloat16 if IS_BF16 else tl.float16
            for g in tl.static_range(4):
                u16_ptr = (src + g * 128).to(tl.pointer_type(tl.uint16)) + c2
                u16 = tl.load(u16_ptr, mask=mask_c2, other=0)
                sc = tl.load(scale_base + g, mask=row_valid, other=0.0) * _FP8_SCALE
                lo = (_u16_lo_to_fp16_scaled(u16, USE_ASM).to(tl.float32) * sc).to(
                    out_dtype
                )
                hi = (_u16_hi_to_fp16_scaled(u16, USE_ASM).to(tl.float32) * sc).to(
                    out_dtype
                )
                tl.store(dst + g * 128 + c, tl.interleave(lo, hi))
        else:
            for g in tl.static_range(4):
                raw = tl.load(src + g * 128 + c, mask=mask_c, other=0)
                sc = tl.load(scale_base + g, mask=row_valid, other=0.0)
                val = _decode_e4m3(raw) * sc
                if IS_BF16:
                    tl.store(dst + g * 128 + c, val.to(tl.bfloat16))
                else:
                    tl.store(dst + g * 128 + c, val.to(tl.float16))
        rope_src = (src + 528).to(tl.pointer_type(tl.bfloat16))
        rope = tl.load(rope_src + r, mask=mask_r, other=0.0)
        if IS_BF16:
            tl.store(dst + 512 + r, rope.to(tl.bfloat16))
        else:
            tl.store(dst + 512 + r, rope.to(tl.float16))
    else:
        for g in tl.static_range(4):
            val = tl.load(src + g * 128 + c, mask=mask_c, other=0.0)
            if IS_BF16:
                tl.store(dst + g * 128 + c, val.to(tl.bfloat16))
            else:
                tl.store(dst + g * 128 + c, val.to(tl.float16))
        rope = tl.load(src + 512 + r, mask=mask_r, other=0.0)
        if IS_BF16:
            tl.store(dst + 512 + r, rope.to(tl.bfloat16))
        else:
            tl.store(dst + 512 + r, rope.to(tl.float16))


@triton.jit(
    do_not_specialize=[
        "NUM_K",
        "BLOCK_SIZE",
        "BLOCK_STRIDE_ROWS",
        "KV_STRIDE",
        "NUM_ROWS",
        "MAX_BLOCKS",
    ]
)
def _unpack_indexed_kv_kernel(
    KV,
    BLOCK_TABLE,
    LOCAL_POS,
    OUT,
    NUM_K,
    BLOCK_SIZE,
    BLOCK_STRIDE_ROWS,
    KV_STRIDE,
    NUM_ROWS,
    MAX_BLOCKS,
    PACKED: tl.constexpr,
    IS_BF16: tl.constexpr,
    E4M3_U16: tl.constexpr = False,
    USE_ASM: tl.constexpr = False,
):
    idx = tl.program_id(0).to(tl.int64)
    if idx >= NUM_K:
        return
    lpos = tl.load(LOCAL_POS + idx).to(tl.int64)
    blk_idx = lpos // BLOCK_SIZE
    off_in_blk = lpos % BLOCK_SIZE
    blk_valid = (lpos >= 0) & (blk_idx >= 0) & (blk_idx < MAX_BLOCKS)
    safe_blk = tl.where(blk_valid, blk_idx, 0)
    phys_blk = tl.load(BLOCK_TABLE + safe_blk, mask=blk_valid, other=-1).to(tl.int64)
    phys_row = phys_blk * BLOCK_STRIDE_ROWS + off_in_blk
    row_valid = blk_valid & (phys_blk >= 0) & (phys_row >= 0) & (phys_row < NUM_ROWS)
    safe_row = tl.where(row_valid, phys_row, 0)
    src = KV + safe_row * KV_STRIDE
    dst = OUT + idx * 576
    c = tl.arange(0, 128)
    r = tl.arange(0, 64)
    mask_c = row_valid & (c < 128)
    mask_r = row_valid & (r < 64)
    if PACKED:
        scale_base = (src + 512).to(tl.pointer_type(tl.float32))
        if E4M3_U16:
            c2 = tl.arange(0, 64)
            mask_c2 = row_valid & (c2 < 64)
            out_dtype: tl.constexpr = tl.bfloat16 if IS_BF16 else tl.float16
            for g in tl.static_range(4):
                u16_ptr = (src + g * 128).to(tl.pointer_type(tl.uint16)) + c2
                u16 = tl.load(u16_ptr, mask=mask_c2, other=0)
                sc = tl.load(scale_base + g, mask=row_valid, other=0.0) * _FP8_SCALE
                lo = (_u16_lo_to_fp16_scaled(u16, USE_ASM).to(tl.float32) * sc).to(
                    out_dtype
                )
                hi = (_u16_hi_to_fp16_scaled(u16, USE_ASM).to(tl.float32) * sc).to(
                    out_dtype
                )
                tl.store(dst + g * 128 + c, tl.interleave(lo, hi))
        else:
            for g in tl.static_range(4):
                raw = tl.load(src + g * 128 + c, mask=mask_c, other=0)
                sc = tl.load(scale_base + g, mask=row_valid, other=0.0)
                val = _decode_e4m3(raw) * sc
                if IS_BF16:
                    tl.store(dst + g * 128 + c, val.to(tl.bfloat16))
                else:
                    tl.store(dst + g * 128 + c, val.to(tl.float16))
        rope_src = (src + 528).to(tl.pointer_type(tl.bfloat16))
        rope = tl.load(rope_src + r, mask=mask_r, other=0.0)
        if IS_BF16:
            tl.store(dst + 512 + r, rope.to(tl.bfloat16))
        else:
            tl.store(dst + 512 + r, rope.to(tl.float16))
    else:
        for g in tl.static_range(4):
            val = tl.load(src + g * 128 + c, mask=mask_c, other=0.0)
            if IS_BF16:
                tl.store(dst + g * 128 + c, val.to(tl.bfloat16))
            else:
                tl.store(dst + g * 128 + c, val.to(tl.float16))
        rope = tl.load(src + 512 + r, mask=mask_r, other=0.0)
        if IS_BF16:
            tl.store(dst + 512 + r, rope.to(tl.bfloat16))
        else:
            tl.store(dst + 512 + r, rope.to(tl.float16))


@triton.jit(
    do_not_specialize=[
        "H",
        "P0",
        "K_LO",
        "BK_REAL",
        "BK_PAD",
        "S_STRIDE",
        "P_STRIDE",
        "WINDOW",
        "INTERLEAVE",
        "DCP_SIZE",
        "DCP_RANK",
    ]
)
def _window_sink_softmax_kernel(
    S,
    SINK,
    P,
    LSE,
    H,
    P0,
    K_LO,
    BK_REAL,
    BK_PAD,
    S_STRIDE,
    P_STRIDE,
    WINDOW,
    INTERLEAVE,
    DCP_SIZE,
    DCP_RANK,
    SCALE: tl.constexpr,
    USE_WINDOW: tl.constexpr,
    USE_DCP: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    q_local = (row_idx // H).to(tl.int32)
    h = (row_idx % H).to(tl.int32)
    q_pos = P0 + q_local
    s_row = S + row_idx * S_STRIDE
    p_row = P + row_idx * P_STRIDE
    neg_inf = tl.full((), float("-inf"), tl.float32)
    zero_f32 = tl.zeros((), dtype=tl.float32)
    one_f32 = tl.full((), 1.0, tl.float32)
    if HAS_SINK:
        sink_log2 = tl.load(SINK + h).to(tl.float32) * LOG2E
        m = sink_log2
        denom = tl.where(sink_log2 == neg_inf, zero_f32, one_f32)
    else:
        m = neg_inf
        denom = zero_f32

    for start in range(0, BK_REAL, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_real = cols < BK_REAL
        lpos = K_LO + cols
        if USE_DCP:
            k_pos = (
                (lpos // INTERLEAVE) * (INTERLEAVE * DCP_SIZE)
                + DCP_RANK * INTERLEAVE
                + (lpos % INTERLEAVE)
            )
        else:
            k_pos = lpos
        valid = in_real & (k_pos <= q_pos)
        if USE_WINDOW:
            valid = valid & (k_pos >= q_pos - WINDOW + 1)
        raw_s = tl.load(s_row + cols, mask=valid, other=float("-inf"))
        scaled = tl.where(valid, raw_s * SCALE * LOG2E, float("-inf"))
        tile_max = tl.max(scaled, 0)
        next_m = tl.maximum(m, tile_max)
        safe_m = tl.where(next_m == neg_inf, zero_f32, next_m)
        alpha = tl.exp2(m - safe_m)
        tile_sum = tl.sum(tl.exp2(scaled - safe_m), 0)
        denom = denom * alpha + tile_sum
        m = next_m

    shift = tl.where(m == neg_inf, zero_f32, m)
    inv_denom = tl.where(denom > zero_f32, one_f32 / denom, zero_f32)

    for start in range(0, BK_PAD, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_pad = cols < BK_PAD
        in_real = cols < BK_REAL
        lpos = K_LO + cols
        if USE_DCP:
            k_pos = (
                (lpos // INTERLEAVE) * (INTERLEAVE * DCP_SIZE)
                + DCP_RANK * INTERLEAVE
                + (lpos % INTERLEAVE)
            )
        else:
            k_pos = lpos
        valid = in_real & (k_pos <= q_pos)
        if USE_WINDOW:
            valid = valid & (k_pos >= q_pos - WINDOW + 1)
        raw_s = tl.load(s_row + cols, mask=valid, other=float("-inf"))
        scaled = tl.where(valid, raw_s * SCALE * LOG2E, float("-inf"))
        prob = tl.where(valid, tl.exp2(scaled - shift) * inv_denom, 0.0)
        if IS_BF16:
            tl.store(p_row + cols, prob.to(tl.bfloat16), mask=in_pad)
        else:
            tl.store(p_row + cols, prob.to(tl.float16), mask=in_pad)

    if WRITE_LSE:
        safe_denom = tl.where(denom > zero_f32, denom, one_f32)
        lse_val = tl.where(
            denom > zero_f32,
            (shift + tl.log2(safe_denom)) * LN2,
            neg_inf,
        )
        tl.store(LSE + row_idx, lse_val)


@triton.jit(
    do_not_specialize=[
        "ROW_START",
        "SPARSE_ROWS",
        "L_STRIDE",
        "K",
        "SEQ_LEN",
        "LOCAL_SEQ_LEN",
        "INTERLEAVE",
        "DCP_SIZE",
        "DCP_RANK",
    ]
)
def _dsa_union_mark_kernel(
    LOGICAL,
    TOK_MASK,
    ROW_START,
    SPARSE_ROWS,
    L_STRIDE,
    K,
    SEQ_LEN,
    LOCAL_SEQ_LEN,
    INTERLEAVE,
    DCP_SIZE,
    DCP_RANK,
    USE_DCP: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row_in_batch = tl.program_id(0)
    blk = (row_in_batch // 64).to(tl.int64)
    qi = row_in_batch % 64
    global_row = ROW_START + row_in_batch
    if global_row >= SPARSE_ROWS:
        return
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    in_k = cols < K
    pos = tl.load(
        LOGICAL + global_row.to(tl.int64) * L_STRIDE + cols,
        mask=in_k,
        other=-1,
    )
    valid = in_k & (pos >= 0) & (pos < SEQ_LEN)
    if USE_DCP:
        owner = (pos // INTERLEAVE) % DCP_SIZE
        valid = valid & (owner == DCP_RANK)
        lpos = (pos // (INTERLEAVE * DCP_SIZE)) * INTERLEAVE + (pos % INTERLEAVE)
    else:
        lpos = pos
    valid = valid & (lpos >= 0) & (lpos < LOCAL_SEQ_LEN)
    safe_lpos = tl.where(valid, lpos, 0).to(tl.int64)
    word_idx = (qi >> 5).to(tl.int64)
    bit_pos = (qi & 31).to(tl.uint32)
    bit = (tl.full((BLOCK_K,), 1, tl.uint32) << bit_pos).to(tl.int32, bitcast=True)
    base_off = (blk * 2 + word_idx) * LOCAL_SEQ_LEN + safe_lpos
    tl.atomic_or(TOK_MASK + base_off, bit, mask=valid, sem="relaxed")


@triton.jit(do_not_specialize=["LOCAL_SEQ_LEN", "MAX_U"])
def _dsa_union_compact_kernel(
    TOK_MASK,
    UNION_POS,
    UNION_MASK,
    U_COUNTS,
    LOCAL_SEQ_LEN,
    MAX_U,
    BLOCK_S: tl.constexpr,
):
    # Single CTA per query block scans local positions in strictly ascending
    # order with a sequential register offset (zero atomics), guaranteeing
    # run-to-run deterministic union ordering and cuBLAS/softmax reductions.
    blk = tl.program_id(0).to(tl.int64)
    lo_base = (blk * 2) * LOCAL_SEQ_LEN
    hi_base = lo_base + LOCAL_SEQ_LEN
    dst_pos_base = blk * MAX_U
    dst_lo_base = (blk * 2) * MAX_U
    dst_hi_base = dst_lo_base + MAX_U
    cur = tl.zeros((), dtype=tl.int32)
    for start in range(0, LOCAL_SEQ_LEN, BLOCK_S):
        pos = start + tl.arange(0, BLOCK_S)
        in_range = pos < LOCAL_SEQ_LEN
        pos64 = pos.to(tl.int64)
        lo = tl.load(TOK_MASK + lo_base + pos64, mask=in_range, other=0)
        hi = tl.load(TOK_MASK + hi_base + pos64, mask=in_range, other=0)
        active = in_range & ((lo != 0) | (hi != 0))
        active_i32 = active.to(tl.int32)
        tile_cnt = tl.sum(active_i32, 0)
        if tile_cnt > 0:
            local_off = tl.cumsum(active_i32, 0) - 1
            dst_idx = cur + local_off
            write_mask = active & (dst_idx < MAX_U)
            safe_dst = tl.where(write_mask, dst_idx, 0).to(tl.int64)
            tl.store(
                UNION_POS + dst_pos_base + safe_dst,
                pos.to(tl.int32),
                mask=write_mask,
            )
            tl.store(UNION_MASK + dst_lo_base + safe_dst, lo, mask=write_mask)
            tl.store(UNION_MASK + dst_hi_base + safe_dst, hi, mask=write_mask)
        cur += tile_cnt
    tl.store(U_COUNTS + blk, cur)


@triton.jit(
    do_not_specialize=[
        "H",
        "Q_OFFSET",
        "U_REAL",
        "U_PAD",
        "S_STRIDE",
        "P_STRIDE",
        "MASK_WORD_STRIDE",
    ]
)
def _dsa_union_sink_softmax_kernel(
    S,
    UNION_MASK,
    SINK,
    P,
    LSE,
    H,
    Q_OFFSET,
    U_REAL,
    U_PAD,
    S_STRIDE,
    P_STRIDE,
    MASK_WORD_STRIDE,
    SCALE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    IS_BF16: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    q_sub = (row_idx // H).to(tl.int32)
    h = (row_idx % H).to(tl.int32)
    qi = Q_OFFSET + q_sub
    word_idx = (qi >> 5).to(tl.int64)
    bit_pos = (qi & 31).to(tl.uint32)
    bit = (tl.full((), 1, tl.uint32) << bit_pos).to(tl.int32, bitcast=True)
    mask_row = UNION_MASK + word_idx * MASK_WORD_STRIDE
    s_row = S + row_idx * S_STRIDE
    p_row = P + row_idx * P_STRIDE

    neg_inf = tl.full((), float("-inf"), tl.float32)
    zero_f32 = tl.zeros((), dtype=tl.float32)
    one_f32 = tl.full((), 1.0, tl.float32)
    if HAS_SINK:
        sink_log2 = tl.load(SINK + h).to(tl.float32) * LOG2E
        m = sink_log2
        denom = tl.where(sink_log2 == neg_inf, zero_f32, one_f32)
    else:
        m = neg_inf
        denom = zero_f32

    for start in range(0, U_REAL, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_real = cols < U_REAL
        word = tl.load(mask_row + cols, mask=in_real, other=0)
        valid = in_real & ((word & bit) != 0)
        raw_s = tl.load(s_row + cols, mask=valid, other=float("-inf"))
        scaled = tl.where(valid, raw_s * SCALE * LOG2E, float("-inf"))
        tile_max = tl.max(scaled, 0)
        next_m = tl.maximum(m, tile_max)
        safe_m = tl.where(next_m == neg_inf, zero_f32, next_m)
        alpha = tl.exp2(m - safe_m)
        tile_sum = tl.sum(tl.exp2(scaled - safe_m), 0)
        denom = denom * alpha + tile_sum
        m = next_m

    shift = tl.where(m == neg_inf, zero_f32, m)
    inv_denom = tl.where(denom > zero_f32, one_f32 / denom, zero_f32)

    for start in range(0, U_PAD, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_pad = cols < U_PAD
        in_real = cols < U_REAL
        word = tl.load(mask_row + cols, mask=in_real, other=0)
        valid = in_real & ((word & bit) != 0)
        raw_s = tl.load(s_row + cols, mask=valid, other=float("-inf"))
        scaled = tl.where(valid, raw_s * SCALE * LOG2E, float("-inf"))
        prob = tl.where(valid, tl.exp2(scaled - shift) * inv_denom, 0.0)
        if IS_BF16:
            tl.store(p_row + cols, prob.to(tl.bfloat16), mask=in_pad)
        else:
            tl.store(p_row + cols, prob.to(tl.float16), mask=in_pad)

    if WRITE_LSE:
        safe_denom = tl.where(denom > zero_f32, denom, one_f32)
        lse_val = tl.where(
            denom > zero_f32,
            (shift + tl.log2(safe_denom)) * LN2,
            neg_inf,
        )
        tl.store(LSE + row_idx, lse_val)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _fill_empty_rows(
    out_slice: torch.Tensor,
    lse_slice: torch.Tensor | None,
    sinks: torch.Tensor | None,
) -> None:
    if out_slice.shape[0] == 0:
        return
    out_slice.zero_()
    if lse_slice is not None:
        if sinks is not None:
            lse_slice.copy_(sinks.unsqueeze(0).expand_as(lse_slice))
        else:
            lse_slice.fill_(float("-inf"))


def _validate_kv_and_q(q: torch.Tensor, rows: torch.Tensor) -> bool:
    if q.ndim != 3 or q.shape[2] != HEAD_DIM:
        raise ValueError(f"requires q [T,H,{HEAD_DIM}]")
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("requires BF16 or FP16 queries")
    if not (q.is_cuda and rows.is_cuda and torch.version.hip is None):
        raise ValueError("requires NVIDIA CUDA tensors")
    packed = rows.dtype == torch.uint8
    if packed:
        if rows.ndim != 2 or rows.shape[1] != PACKED_ROW_BYTES:
            raise ValueError("packed KV must be uint8 [R,656]")
        if rows.stride(1) != 1 or rows.stride(0) % 4 != 0:
            raise ValueError("packed KV rows must be contiguous and FP32-aligned")
    else:
        if rows.ndim != 2 or rows.shape[1] != HEAD_DIM or rows.dtype != q.dtype:
            raise ValueError(f"unpacked KV must match q dtype and shape [R,{HEAD_DIM}]")
        if rows.stride(1) != 1:
            raise ValueError("unpacked KV columns must be contiguous")
    return packed


def _unpack_span_kv(
    rows: torch.Tensor,
    block_table_1d: torch.Tensor,
    k_min: int,
    num_k: int,
    *,
    block_size: int,
    block_stride_rows: int,
    packed: bool,
    dtype: torch.dtype,
    prefill_u16: bool | None = None,
) -> torch.Tensor:
    # Reserve 8 zero-filled guard rows past num_k so any block slice
    # k_buf[k_off : k_off + pad8(bk_real)] stays in-bounds even when k_off % 8 != 0.
    alloc_rows = num_k + 8
    k_buf = torch.empty((alloc_rows, HEAD_DIM), dtype=dtype, device=rows.device)
    k_buf[num_k:alloc_rows].zero_()
    if num_k > 0:
        use_u16 = _PREFILL_U16 if prefill_u16 is None else bool(prefill_u16)
        u16_ok = (
            use_u16
            and packed
            and (rows.data_ptr() % 2 == 0)
            and (rows.stride(0) % 2 == 0)
        )
        u16_kw = prefill_u16_launch_kwargs(
            rows,
            enabled=u16_ok,
            site="hy4_prefill_attn._unpack_span_kv",
        )
        _unpack_span_kv_kernel[(num_k,)](
            rows,
            block_table_1d,
            k_buf,
            k_min,
            num_k,
            block_size,
            block_stride_rows,
            rows.stride(0),
            rows.shape[0],
            block_table_1d.shape[0],
            PACKED=packed,
            IS_BF16=(dtype == torch.bfloat16),
            num_warps=4,
            **u16_kw,
        )
    return k_buf


def _unpack_indexed_kv(
    rows: torch.Tensor,
    block_table_1d: torch.Tensor,
    local_pos: torch.Tensor,
    num_k: int,
    *,
    block_size: int,
    block_stride_rows: int,
    packed: bool,
    dtype: torch.dtype,
    k_buf: torch.Tensor | None = None,
    prefill_u16: bool | None = None,
) -> torch.Tensor:
    num_k_pad = pad8(num_k)
    if k_buf is None or k_buf.shape[0] < num_k_pad:
        k_buf = torch.empty((num_k_pad, HEAD_DIM), dtype=dtype, device=rows.device)
    view = k_buf[:num_k_pad]
    if num_k_pad > num_k:
        view[num_k:num_k_pad].zero_()
    if num_k > 0:
        use_u16 = _PREFILL_U16 if prefill_u16 is None else bool(prefill_u16)
        u16_ok = (
            use_u16
            and packed
            and (rows.data_ptr() % 2 == 0)
            and (rows.stride(0) % 2 == 0)
        )
        u16_kw = prefill_u16_launch_kwargs(
            rows,
            enabled=u16_ok,
            site="hy4_prefill_attn._unpack_indexed_kv",
        )
        _unpack_indexed_kv_kernel[(num_k,)](
            rows,
            block_table_1d,
            local_pos,
            view,
            num_k,
            block_size,
            block_stride_rows,
            rows.stride(0),
            rows.shape[0],
            block_table_1d.shape[0],
            PACKED=packed,
            IS_BF16=(dtype == torch.bfloat16),
            num_warps=4,
            **u16_kw,
        )
    return view


# ---------------------------------------------------------------------------
# Public prefill kernels: SWA GEMM, DSA Dense-Prefix GEMM, DSA Union-Block
# ---------------------------------------------------------------------------


def swa_prefill_gemm(
    q: torch.Tensor,
    rows: torch.Tensor,
    block_table_1d: torch.Tensor,
    *,
    prefix: int,
    window: int,
    scale: float,
    block_size: int,
    block_stride_rows: int,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    bq_tile: int = SWA_BQ,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unique-KV SWA prefill GEMM for one request span ``[M, H, 576]``."""
    packed = _validate_kv_and_q(q, rows)
    m, h, _ = q.shape
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if window < 1:
        raise ValueError("window must be positive")
    q = q.contiguous()
    bt = block_table_1d.contiguous()
    sinks_c = sinks.contiguous() if sinks is not None else None
    if out is None:
        out = torch.empty((m, h, LATENT_DIM), dtype=q.dtype, device=q.device)
    if m == 0:
        return out, lse

    _STATS.swa_gemm_calls += 1
    _STATS.swa_gemm_tokens += m

    k_min = max(0, prefix - window + 1)
    k_max = prefix + m
    num_k = k_max - k_min
    k_buf = _unpack_span_kv(
        rows,
        bt,
        k_min,
        num_k,
        block_size=block_size,
        block_stride_rows=block_stride_rows,
        packed=packed,
        dtype=q.dtype,
    )

    is_bf16 = q.dtype == torch.bfloat16
    write_lse = lse is not None
    dummy_sink = q if sinks_c is None else sinks_c
    dummy_lse = q if lse is None else lse

    for b_start in range(0, m, bq_tile):
        bq = min(bq_tile, m - b_start)
        p0 = prefix + b_start
        p1 = p0 + bq - 1
        k_lo = max(0, p0 - window + 1)
        k_hi = p1 + 1
        bk_real = k_hi - k_lo
        bk_pad = pad8(bk_real)

        q_blk = q[b_start : b_start + bq].reshape(bq * h, HEAD_DIM)
        k_off = k_lo - k_min
        k_blk = k_buf[k_off : k_off + bk_pad]
        s_blk = torch.mm(q_blk, k_blk.t(), out_dtype=torch.float32)
        p_blk = torch.empty((bq * h, bk_pad), dtype=q.dtype, device=q.device)
        lse_blk = lse[b_start : b_start + bq] if write_lse else dummy_lse
        _window_sink_softmax_kernel[(bq * h,)](
            s_blk,
            dummy_sink,
            p_blk,
            lse_blk,
            h,
            p0,
            k_lo,
            bk_real,
            bk_pad,
            s_blk.stride(0),
            p_blk.stride(0),
            window,
            1,
            1,
            0,
            SCALE=float(scale),
            USE_WINDOW=True,
            USE_DCP=False,
            HAS_SINK=(sinks_c is not None),
            WRITE_LSE=write_lse,
            IS_BF16=is_bf16,
            BLOCK_N=512,
            num_warps=4,
        )
        out_blk = out[b_start : b_start + bq].reshape(bq * h, LATENT_DIM)
        torch.mm(p_blk, k_blk[:, :LATENT_DIM], out=out_blk)

    return out, lse


def dsa_dense_prefix_gemm(
    q: torch.Tensor,
    rows: torch.Tensor,
    block_table_1d: torch.Tensor,
    *,
    prefix: int,
    scale: float,
    block_size: int,
    block_stride_rows: int,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    interleave: int = 1,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    bq_tile: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dense causal prefix GEMM for a sparse-MLA request span with ``pos < topk_tokens``."""
    packed = _validate_kv_and_q(q, rows)
    m, h, _ = q.shape
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    q = q.contiguous()
    bt = block_table_1d.contiguous()
    sinks_c = sinks.contiguous() if sinks is not None else None
    if out is None:
        out = torch.empty((m, h, LATENT_DIM), dtype=q.dtype, device=q.device)
    if m == 0:
        return out, lse

    _STATS.dsa_dense_calls += 1
    _STATS.dsa_dense_tokens += m

    total_local_k = num_local_tokens(prefix + m, dcp_size, dcp_rank, interleave)
    if total_local_k == 0:
        _fill_empty_rows(out, lse, sinks_c)
        return out, lse

    k_buf = _unpack_span_kv(
        rows,
        bt,
        0,
        total_local_k,
        block_size=block_size,
        block_stride_rows=block_stride_rows,
        packed=packed,
        dtype=q.dtype,
    )

    if bq_tile is None:
        bq_tile = 64 if h >= 32 else 128
    is_bf16 = q.dtype == torch.bfloat16
    write_lse = lse is not None
    use_dcp = dcp_size > 1
    dummy_sink = q if sinks_c is None else sinks_c
    dummy_lse = q if lse is None else lse

    for b_start in range(0, m, bq_tile):
        bq = min(bq_tile, m - b_start)
        p0 = prefix + b_start
        p1 = p0 + bq - 1
        bk_real = num_local_tokens(p1 + 1, dcp_size, dcp_rank, interleave)
        if bk_real == 0:
            _fill_empty_rows(
                out[b_start : b_start + bq],
                lse[b_start : b_start + bq] if write_lse else None,
                sinks_c,
            )
            continue

        bk_pad = pad8(bk_real)
        q_blk = q[b_start : b_start + bq].reshape(bq * h, HEAD_DIM)
        k_blk = k_buf[:bk_pad]
        s_blk = torch.mm(q_blk, k_blk.t(), out_dtype=torch.float32)
        p_blk = torch.empty((bq * h, bk_pad), dtype=q.dtype, device=q.device)
        lse_blk = lse[b_start : b_start + bq] if write_lse else dummy_lse
        _window_sink_softmax_kernel[(bq * h,)](
            s_blk,
            dummy_sink,
            p_blk,
            lse_blk,
            h,
            p0,
            0,
            bk_real,
            bk_pad,
            s_blk.stride(0),
            p_blk.stride(0),
            0,
            interleave,
            dcp_size,
            dcp_rank,
            SCALE=float(scale),
            USE_WINDOW=False,
            USE_DCP=use_dcp,
            HAS_SINK=(sinks_c is not None),
            WRITE_LSE=write_lse,
            IS_BF16=is_bf16,
            BLOCK_N=512,
            num_warps=4,
        )
        out_blk = out[b_start : b_start + bq].reshape(bq * h, LATENT_DIM)
        torch.mm(p_blk, k_blk[:, :LATENT_DIM], out=out_blk)

    return out, lse


def dsa_prefill_union(
    q: torch.Tensor,
    rows: torch.Tensor,
    block_table_1d: torch.Tensor,
    logical_topk: torch.Tensor,
    *,
    seq_len: int,
    scale: float,
    block_size: int,
    block_stride_rows: int,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    interleave: int = 1,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    max_u: int = DSA_UNION_MAX_U,
    mask_budget_bytes: int = DSA_MASK_BUDGET_BYTES,
    score_budget_bytes: int = DSA_SCORE_BUDGET_BYTES,
) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[int, int]]]:
    """Union-block DSA prefill over ``BQ=64`` query blocks.

    Compacts active local KV positions deterministically in ascending order,
    reads per-block union counts on the host under ``gpu_sync_allowed()``, and
    returns ``(out, lse, fallback_ranges)`` where ``fallback_ranges`` lists
    sub-ranges ``(start, end)`` relative to ``q`` whose block union exceeded
    ``max_u`` and must be computed by the caller's stock fallback.
    """
    packed = _validate_kv_and_q(q, rows)
    m, h, _ = q.shape
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if logical_topk.ndim != 2 or logical_topk.shape[0] != m:
        raise ValueError("logical_topk must have shape [M, K]")
    q = q.contiguous()
    bt = block_table_1d.contiguous()
    logical_c = logical_topk.contiguous()
    sinks_c = sinks.contiguous() if sinks is not None else None
    if out is None:
        out = torch.empty((m, h, LATENT_DIM), dtype=q.dtype, device=q.device)
    if m == 0:
        return out, lse, []

    _STATS.dsa_union_calls += 1

    local_seq_len = num_local_tokens(seq_len, dcp_size, dcp_rank, interleave)
    if local_seq_len <= 0:
        _fill_empty_rows(out, lse, sinks_c)
        return out, lse, []

    k_width = logical_c.shape[1]
    eff_max_u = max(8, min(pad8(max_u), pad8(local_seq_len)))
    total_blks = (m + DSA_UNION_BQ - 1) // DSA_UNION_BQ
    batch_blks = choose_union_batch_blocks(total_blks, local_seq_len, mask_budget_bytes)

    use_dcp = dcp_size > 1
    is_bf16 = q.dtype == torch.bfloat16
    write_lse = lse is not None
    dummy_sink = q if sinks_c is None else sinks_c
    dummy_lse = q if lse is None else lse

    union_pos = torch.empty((batch_blks, eff_max_u), dtype=torch.int32, device=q.device)
    union_mask = torch.empty((batch_blks, 2, eff_max_u), dtype=torch.int32, device=q.device)
    u_counts = torch.empty((batch_blks,), dtype=torch.int32, device=q.device)
    k_scratch: torch.Tensor | None = None
    fallback_ranges: list[tuple[int, int]] = []

    mark_k_tiles = triton.cdiv(k_width, 256)

    for b0 in range(0, total_blks, batch_blks):
        nb = min(batch_blks, total_blks - b0)
        row_start = b0 * DSA_UNION_BQ
        # Phase 1: bitmask union + deterministic compaction; release tok_mask
        # before QK/PV buffers allocate.
        tok_mask = torch.zeros((nb, 2, local_seq_len), dtype=torch.int32, device=q.device)
        _dsa_union_mark_kernel[(nb * DSA_UNION_BQ, mark_k_tiles)](
            logical_c,
            tok_mask,
            row_start,
            m,
            logical_c.stride(0),
            k_width,
            seq_len,
            local_seq_len,
            interleave,
            dcp_size,
            dcp_rank,
            USE_DCP=use_dcp,
            BLOCK_K=256,
            num_warps=4,
        )
        _dsa_union_compact_kernel[(nb,)](
            tok_mask,
            union_pos,
            union_mask,
            u_counts,
            local_seq_len,
            eff_max_u,
            BLOCK_S=1024,
            num_warps=8,
        )
        del tok_mask

        # Deliberate per-batch count readback to size compact unpack / detect
        # max_u overflow; guarded so VLLM_GPU_SYNC_CHECK=error permits it.
        with gpu_sync_allowed():
            counts_cpu = u_counts[:nb].tolist()
        # Phase 2: per-block unpack + sub-tiled cuBLAS QK + bitmask softmax + cuBLAS PV.
        for bi in range(nb):
            u = int(counts_cpu[bi])
            blk_start = (b0 + bi) * DSA_UNION_BQ
            blk_end = min(m, blk_start + DSA_UNION_BQ)
            bq = blk_end - blk_start
            if u <= 0:
                _fill_empty_rows(
                    out[blk_start:blk_end],
                    lse[blk_start:blk_end] if write_lse else None,
                    sinks_c,
                )
                _STATS.dsa_union_blocks += 1
                _STATS.dsa_union_tokens += bq
                continue
            if u > eff_max_u:
                fallback_ranges.append((blk_start, blk_end))
                _STATS.dsa_fallback_blocks += 1
                continue

            _STATS.dsa_union_blocks += 1
            _STATS.dsa_union_tokens += bq
            u_pad = pad8(u)
            k_blk = _unpack_indexed_kv(
                rows,
                bt,
                union_pos[bi, :u],
                u,
                block_size=block_size,
                block_stride_rows=block_stride_rows,
                packed=packed,
                dtype=q.dtype,
                k_buf=k_scratch,
            )
            if k_scratch is None or k_scratch.shape[0] < u_pad:
                k_scratch = k_blk

            q_step = choose_q_step(bq, h, u_pad, score_budget_bytes)
            mask_blk = union_mask[bi]
            mask_word_stride = mask_blk.stride(0)
            for qs in range(0, bq, q_step):
                qe = min(bq, qs + q_step)
                sub_bq = qe - qs
                q_sub = q[blk_start + qs : blk_start + qe].reshape(sub_bq * h, HEAD_DIM)
                s_sub = torch.mm(q_sub, k_blk.t(), out_dtype=torch.float32)
                p_sub = torch.empty((sub_bq * h, u_pad), dtype=q.dtype, device=q.device)
                lse_sub = (
                    lse[blk_start + qs : blk_start + qe] if write_lse else dummy_lse
                )
                _dsa_union_sink_softmax_kernel[(sub_bq * h,)](
                    s_sub,
                    mask_blk,
                    dummy_sink,
                    p_sub,
                    lse_sub,
                    h,
                    qs,
                    u,
                    u_pad,
                    s_sub.stride(0),
                    p_sub.stride(0),
                    mask_word_stride,
                    SCALE=float(scale),
                    HAS_SINK=(sinks_c is not None),
                    WRITE_LSE=write_lse,
                    IS_BF16=is_bf16,
                    BLOCK_N=512,
                    num_warps=4,
                )
                out_sub = out[blk_start + qs : blk_start + qe].reshape(
                    sub_bq * h, LATENT_DIM
                )
                torch.mm(p_sub, k_blk[:, :LATENT_DIM], out=out_sub)

    return out, lse, fallback_ranges


def warm_prefill_attn_signature(
    *,
    device: torch.device,
    dtype: torch.dtype,
    packed: bool,
    is_swa: bool,
    use_dcp: bool,
    has_sink: bool,
    write_lse: bool,
    scale: float,
) -> None:
    """Compile and load every prefill-attention Triton kernel for one layer signature.

    Launches on tiny scratch CUDA tensors covering both 16-byte-aligned and
    unaligned ``block_table`` / ``logical_topk`` / ``lse`` pointer classes plus
    stock ``sparse_mla`` fallback at both ``SPLITS=8`` (``t < 32``) and
    ``SPLITS=1`` (``t >= 32``) so no serving-shaped prefill or fallback slice
    compiles after READY. Preserves ``_STATS``.
    """
    saved = PrefillAttnStats(
        swa_gemm_calls=_STATS.swa_gemm_calls,
        swa_gemm_tokens=_STATS.swa_gemm_tokens,
        dsa_dense_calls=_STATS.dsa_dense_calls,
        dsa_dense_tokens=_STATS.dsa_dense_tokens,
        dsa_union_calls=_STATS.dsa_union_calls,
        dsa_union_blocks=_STATS.dsa_union_blocks,
        dsa_union_tokens=_STATS.dsa_union_tokens,
        dsa_fallback_blocks=_STATS.dsa_fallback_blocks,
        stock_fallback_calls=_STATS.stock_fallback_calls,
    )
    try:
        h = 4
        kv_rows = torch.zeros(
            (64, PACKED_ROW_BYTES if packed else HEAD_DIM),
            dtype=torch.uint8 if packed else dtype,
            device=device,
        )
        q_tiny = torch.zeros((2, h, HEAD_DIM), dtype=dtype, device=device)
        sinks = (
            torch.zeros((h,), dtype=torch.float32, device=device) if has_sink else None
        )
        # Cover both 16-byte-aligned and misaligned int32 row slices
        # (e.g. block_table[req] when max_blocks % 4 != 0).
        bt_backing = torch.zeros((5,), dtype=torch.int32, device=device)
        bt_cases = (bt_backing[:4], bt_backing[1:5])

        lse_cases: tuple[torch.Tensor | None, ...]
        if write_lse:
            lse_backing = torch.empty((2 * h + 1,), dtype=torch.float32, device=device)
            lse_cases = (
                lse_backing[: 2 * h].view(2, h),
                lse_backing[1 : 1 + 2 * h].view(2, h),
            )
        else:
            lse_cases = (None,)

        if is_swa:
            for bt in bt_cases:
                for lse_buf in lse_cases:
                    swa_prefill_gemm(
                        q_tiny,
                        kv_rows,
                        bt,
                        prefix=0,
                        window=16,
                        scale=scale,
                        block_size=64,
                        block_stride_rows=64,
                        sinks=sinks,
                        lse=lse_buf,
                    )
        else:
            dcp_sz = 2 if use_dcp else 1
            interleave = 4 if use_dcp else 1
            for bt in bt_cases:
                for lse_buf in lse_cases:
                    dsa_dense_prefix_gemm(
                        q_tiny,
                        kv_rows,
                        bt,
                        prefix=0,
                        scale=scale,
                        block_size=64,
                        block_stride_rows=64,
                        dcp_size=dcp_sz,
                        dcp_rank=0,
                        interleave=interleave,
                        sinks=sinks,
                        lse=lse_buf,
                    )

            # logical_topk holds token 0 (always owned by dcp_rank=0), ensuring
            # u = 1 > 0 so Phase 2 (_unpack_indexed_kv_kernel +
            # _dsa_union_sink_softmax_kernel) always executes and compiles.
            logical_backing = torch.zeros((2 * 4 + 1,), dtype=torch.int32, device=device)
            logical_cases = (
                logical_backing[:8].view(2, 4),
                logical_backing[1:9].view(2, 4),
            )
            for bt, logical in zip(bt_cases, logical_cases):
                for lse_buf in lse_cases:
                    dsa_prefill_union(
                        q_tiny,
                        kv_rows,
                        bt,
                        logical,
                        seq_len=16,
                        scale=scale,
                        block_size=64,
                        block_stride_rows=64,
                        dcp_size=dcp_sz,
                        dcp_rank=0,
                        interleave=interleave,
                        sinks=sinks,
                        lse=lse_buf,
                    )

        # Warm stock sparse_mla fallback at both SPLITS=8 (t < 32, k > 256) and
        # SPLITS=1 (t >= 32 or k <= 256), matching _run_stock_slice
        # (lengths=None, use_reserved_output=False). Explicit num_splits keeps
        # both specializations warm even when MERLIN_HY4_PREFILL_ATTN=1
        # intercepts boot's _dummy_run(1024).
        q_fb = torch.zeros((32, h, HEAD_DIM), dtype=dtype, device=device)
        idx_fb = torch.zeros((32, 512), dtype=torch.int32, device=device)
        sparse_mla(
            q_fb[:1],
            kv_rows,
            idx_fb[:1],
            scale,
            sinks=sinks,
            num_splits=8,
            use_reserved_output=False,
        )
        sparse_mla(
            q_fb,
            kv_rows,
            idx_fb,
            scale,
            sinks=sinks,
            num_splits=1,
            use_reserved_output=False,
        )
    finally:
        _STATS.swa_gemm_calls = saved.swa_gemm_calls
        _STATS.swa_gemm_tokens = saved.swa_gemm_tokens
        _STATS.dsa_dense_calls = saved.dsa_dense_calls
        _STATS.dsa_dense_tokens = saved.dsa_dense_tokens
        _STATS.dsa_union_calls = saved.dsa_union_calls
        _STATS.dsa_union_blocks = saved.dsa_union_blocks
        _STATS.dsa_union_tokens = saved.dsa_union_tokens
        _STATS.dsa_fallback_blocks = saved.dsa_fallback_blocks
        _STATS.stock_fallback_calls = saved.stock_fallback_calls


# ---------------------------------------------------------------------------
# Backend entrypoint (called from Hy4TritonSparseImpl.forward_mqa)
# ---------------------------------------------------------------------------


# (GitHub PR #40 by brandon-nuttall)
def _occ_sparse_prefill() -> bool:
    """MERLIN_HY4_OCC_KERNELS=1 and MERLIN_HY4_SPARSE_PREFILL=1 (both import-time)."""
    from vllm.merlin import hy4_kernels
    from vllm.merlin.hy4_backend import sparse_prefill_enabled

    return bool(hy4_kernels._OCC_KERNELS) and sparse_prefill_enabled()


def _run_stock_slice(
    q: torch.Tensor,
    rows: torch.Tensor,
    block_table: torch.Tensor,
    req_id_per_token: torch.Tensor,
    topk_buffer: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    start: int,
    end: int,
    *,
    scale: float,
    sinks: torch.Tensor | None,
    block_size: int,
    block_stride_rows: int,
    dcp_world_size: int,
    dcp_rank: int,
    interleave: int,
    is_swa: bool = False,
) -> None:
    if end <= start:
        return
    _STATS.stock_fallback_calls += 1
    # (GitHub PR #40) - with MERLIN_HY4_OCC_KERNELS=1
    # and MERLIN_HY4_SPARSE_PREFILL=1, a fallback slice above DECODE_MAX_ROWS
    # rows goes to sparse_mla_prefill (valid_counts on non-SWA DCP slices).
    from vllm.merlin.hy4_backend import DECODE_MAX_ROWS
    from vllm.merlin.hy4_kernels import sparse_mla_prefill

    # Clone req_id slice (<= 4 KiB) so start % 4 != 0 still passes a
    # 16-byte-aligned pointer into sparse_mla_index_remap_kernel (matching
    # boot's req_id[:num_tokens]); guard topk/q alignment the same way.
    req_slice = req_id_per_token[start:end].clone()
    topk_slice = topk_buffer[start:end]
    if not topk_slice.is_contiguous():
        topk_slice = topk_slice.contiguous()
    if topk_slice.data_ptr() % 16 != 0:
        topk_slice = topk_slice.clone()
    q_slice = q[start:end]
    if q_slice.data_ptr() % 16 != 0:
        q_slice = q_slice.clone()
    num_topk_cols = int(topk_slice.shape[1])
    # Match SparseMLACommonImpl.forward_mqa (return_valid_counts=True) and
    # Hy4TritonSparseImpl._forward_mqa_kernel (lengths=None, HAS_LENGTHS=False):
    # compaction already packs valid entries to [0, valid_counts) and fills the
    # tail with -1, so lengths=None is bitwise identical to lengths=valid_counts
    # and reuses the already-warmed specializations.
    if dcp_world_size > 1:
        phys_idx, valid_counts = triton_filter_and_convert_dcp_index(
            req_slice,
            block_table,
            topk_slice,
            dcp_size=dcp_world_size,
            dcp_rank=dcp_rank,
            cp_kv_cache_interleave_size=interleave,
            BLOCK_SIZE=block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=num_topk_cols,
            return_valid_counts=True,
        )
    else:
        phys_idx, _ = triton_convert_req_index_to_global_index(
            req_slice,
            block_table,
            topk_slice,
            BLOCK_SIZE=block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=num_topk_cols,
            return_valid_counts=True,
        )
        valid_counts = None
    if _occ_sparse_prefill() and q_slice.shape[0] > DECODE_MAX_ROWS:
        sub_out, sub_lse = sparse_mla_prefill(
            q_slice,
            rows,
            phys_idx,
            scale,
            sinks=sinks,
            lengths=(valid_counts if (not is_swa and dcp_world_size > 1) else None),
            use_reserved_output=False,
            is_swa=is_swa,
        )
    else:
        sub_out, sub_lse = sparse_mla(
            q_slice,
            rows,
            phys_idx,
            scale,
            sinks=sinks,
            use_reserved_output=False,
        )
    out[start:end].copy_(sub_out)
    if lse is not None:
        lse[start:end].copy_(sub_lse)


def _stock(reason: str, part: str = "") -> None:
    """No call of this layer kind can take the fast path. ``part`` names the
    layer kind when the other layers of the model still take it."""
    word = "MERLIN_HY4_PREFILL_ATTN" + (f" ({part})" if part else "")
    stand_down(logger, word, reason, "the stock prefill attention")


def prefill_forward_mqa(
    impl,
    q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    kv_cache: torch.Tensor,
    attn_metadata,
    *,
    swa_min_rows: int = SWA_MIN_ROWS,
    dsa_dense_min_rows: int = DSA_DENSE_MIN_ROWS,
    dsa_union_min_rows: int = DSA_UNION_MIN_ROWS,
    max_u: int = DSA_UNION_MAX_U,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Fast prefill attention path for ``Hy4TritonSparseImpl`` / ``Hy4TritonSWAImpl``.

    Returns ``(output, lse_or_none)`` when handled, or ``None`` to delegate to
    ``SparseMLACommonImpl.forward_mqa``.
    """
    if isinstance(getattr(impl, "index_group", None), HiSparseMLAIndexGroup):
        return _stock("the layer uses HiSparse", "HiSparse layers")
    if isinstance(q, tuple):
        q = torch.cat(q, dim=-1)
    if q.ndim != 3 or q.shape[2] != HEAD_DIM or not q.is_cuda or not kv_cache.is_cuda:
        return _stock(f"it needs CUDA queries of head size {HEAD_DIM}")
    if torch.version.hip is not None:
        return _stock("it is not built for ROCm")

    num_tokens, heads, _ = q.shape
    num_reqs = int(attn_metadata.num_reqs)
    num_decodes = int(attn_metadata.num_decodes)
    num_decode_tokens = int(attn_metadata.num_decode_tokens)
    num_actual_tokens = min(int(attn_metadata.num_actual_tokens), num_tokens)
    if num_reqs <= num_decodes or num_actual_tokens <= num_decode_tokens:
        return None

    qsl_cpu_t = getattr(attn_metadata, "_hy4_prefill_qsl_cpu", None)
    seq_cpu_t = getattr(attn_metadata, "_hy4_prefill_seq_cpu", None)
    if (
        qsl_cpu_t is None
        or seq_cpu_t is None
        or qsl_cpu_t.is_cuda
        or seq_cpu_t.is_cuda
    ):
        return _stock("the attention metadata has no CPU copy of the request spans")

    spans = plan_request_spans(
        qsl_cpu_t.tolist(),
        seq_cpu_t.tolist(),
        num_decodes,
        num_reqs,
        num_actual_tokens,
    )
    if not spans:
        return None

    sliding_window = getattr(impl, "sliding_window", None)
    is_swa = isinstance(sliding_window, int) and sliding_window > 0
    dcp_world_size = int(getattr(impl, "dcp_world_size", 1))
    dcp_rank = int(getattr(impl, "dcp_rank", 0))
    interleave = int(getattr(attn_metadata, "cp_kv_cache_interleave_size", 1) or 1)
    topk_tokens = int(attn_metadata.topk_tokens)
    block_size = int(attn_metadata.block_size)

    if is_swa and dcp_world_size > 1:
        return _stock(
            "it does not cover sliding-window layers under DCP", "sliding-window layers"
        )

    # Union ranges go to the sparse prefill
    # fallback instead of dsa_prefill_union (switch + MERLIN_HY4_SPARSE_PREFILL).
    use_sparse_prefill = _occ_sparse_prefill()

    # Quick check: if NO prefill request meets the fast-path row floor, let stock
    # forward_mqa run without extra split/copy overhead.
    any_fast = False
    for _, begin, end, prefix, _ in spans:
        q_len = end - begin
        if is_swa:
            if q_len >= swa_min_rows:
                any_fast = True
                break
        else:
            dense_rng, union_rng, _ = split_dsa_span(
                begin,
                end,
                prefix,
                topk_tokens,
                dense_min_rows=dsa_dense_min_rows,
                union_min_rows=dsa_union_min_rows,
            )
            if dense_rng is not None or (
                not use_sparse_prefill and union_rng is not None
            ):
                any_fast = True
                break
    if not any_fast:
        return None

    q = q.contiguous()
    rows, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
    need_lse = bool(getattr(impl, "need_to_return_lse_for_decode", False))
    use_reserved = bool(getattr(impl, "_use_reserved_output", False))
    out, lse_buf = _sparse_outputs(
        q.device, num_tokens, heads, LATENT_DIM, q.dtype, use_reserved
    )
    lse = lse_buf if need_lse else None
    sinks = getattr(impl, "sinks", None)
    scale = float(impl.scale)
    block_table = attn_metadata.block_table
    req_id_per_token = attn_metadata.req_id_per_token
    topk_buffer = impl.topk_indices_buffer

    # 1. Mixed batch decode tokens [0, num_decode_tokens) keep stock sparse_mla.
    if num_decode_tokens > 0:
        _run_stock_slice(
            q,
            rows,
            block_table,
            req_id_per_token,
            topk_buffer,
            out,
            lse,
            0,
            num_decode_tokens,
            scale=scale,
            sinks=sinks,
            block_size=block_size,
            block_stride_rows=block_stride_rows,
            dcp_world_size=dcp_world_size,
            dcp_rank=dcp_rank,
            interleave=interleave,
            is_swa=is_swa,
        )

    # 2. Prefill requests.
    last_end = num_decode_tokens
    for req, begin, end, prefix, seq_len in spans:
        last_end = max(last_end, end)
        q_len = end - begin
        if is_swa:
            if q_len >= swa_min_rows:
                swa_prefill_gemm(
                    q[begin:end],
                    rows,
                    block_table[req],
                    prefix=prefix,
                    window=sliding_window,
                    scale=scale,
                    block_size=block_size,
                    block_stride_rows=block_stride_rows,
                    sinks=sinks,
                    out=out[begin:end],
                    lse=lse[begin:end] if lse is not None else None,
                )
            else:
                _run_stock_slice(
                    q,
                    rows,
                    block_table,
                    req_id_per_token,
                    topk_buffer,
                    out,
                    lse,
                    begin,
                    end,
                    scale=scale,
                    sinks=sinks,
                    block_size=block_size,
                    block_stride_rows=block_stride_rows,
                    dcp_world_size=1,
                    dcp_rank=0,
                    interleave=1,
                    is_swa=True,
                )
            continue

        dense_rng, union_rng, fb_ranges = split_dsa_span(
            begin,
            end,
            prefix,
            topk_tokens,
            dense_min_rows=dsa_dense_min_rows,
            union_min_rows=dsa_union_min_rows,
        )
        if dense_rng is not None:
            ds, de = dense_rng
            dsa_dense_prefix_gemm(
                q[ds:de],
                rows,
                block_table[req],
                prefix=prefix + (ds - begin),
                scale=scale,
                block_size=block_size,
                block_stride_rows=block_stride_rows,
                dcp_size=dcp_world_size,
                dcp_rank=dcp_rank,
                interleave=interleave,
                sinks=sinks,
                out=out[ds:de],
                lse=lse[ds:de] if lse is not None else None,
            )
        if union_rng is not None:
            if use_sparse_prefill:
                fb_ranges.append(union_rng)
            else:
                us, ue = union_rng
                _, _, union_fb = dsa_prefill_union(
                    q[us:ue],
                    rows,
                    block_table[req],
                    topk_buffer[us:ue],
                    seq_len=seq_len,
                    scale=scale,
                    block_size=block_size,
                    block_stride_rows=block_stride_rows,
                    dcp_size=dcp_world_size,
                    dcp_rank=dcp_rank,
                    interleave=interleave,
                    sinks=sinks,
                    out=out[us:ue],
                    lse=lse[us:ue] if lse is not None else None,
                    max_u=max_u,
                )
                for fs, fe in union_fb:
                    fb_ranges.append((us + fs, us + fe))
        for fs, fe in fb_ranges:
            _run_stock_slice(
                q,
                rows,
                block_table,
                req_id_per_token,
                topk_buffer,
                out,
                lse,
                fs,
                fe,
                scale=scale,
                sinks=sinks,
                block_size=block_size,
                block_stride_rows=block_stride_rows,
                dcp_world_size=dcp_world_size,
                dcp_rank=dcp_rank,
                interleave=interleave,
                is_swa=False,
            )

    # 3. Trailing padded rows (match sparse_mla on -1-padded topk rows).
    if last_end < num_tokens:
        _fill_empty_rows(
            out[last_end:num_tokens],
            lse[last_end:num_tokens] if lse is not None else None,
            sinks,
        )

    return out, lse
