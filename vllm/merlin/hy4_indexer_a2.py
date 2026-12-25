# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 Flash IndexPool A2 kernels on sm_86 (Triton, opt-in).

Idea from philbert440/hy4-flash-v100 (Apache-2.0); our own SM86 Triton design
and implementation:

1. ``MERLIN_HY4_INDEXER_TILED_SCORER=1`` (default 0, lossless FP32 accum):
   Multi-row page-aligned tiled prefill IndexPool MQA scorer (``BM=16``,
   ``BN=64`` matching ``POOL_PAGE_SIZE=64``, ``num_stages=2``). Decodes each
   FP8 E4M3 key page once across ``BM`` query rows and all ``H`` heads,
   handles mixed/multi-request chunks on-device with an active-owner loop,
   early-exits tiles past ``max(upper)``, and writes directly into ``out``
   (including ``hy4_prefill_workspace`` views).

2. ``MERLIN_HY4_INDEXER_RADIX_SELECT=1`` (default 0, exact lexicographic
   top-k: bitwise with stock on distinct scores, deterministic smallest-ID
   tie-breaking on exact cut ties):
   - ``local_candidates_radix``: reads ``logits_local`` read-only (no masked
     copy). Uses a 1-kernel register ``tl.topk`` path for ``W <= 1024``, and
     a 2-pass 11-bit coarse-radix top-k (split-CTA across 16 CTAs/row for
     decode ``T <= 32, W >= 8192``; single-CTA/row for prefill) with an exact
     streaming tie-safe fallback when a single 11-bit bucket exceeds
     ``CAP_EQ``.
   - ``merge_candidates_radix``: replaces the 5-kernel ``merge + topk + pick +
     sort + finish`` chain with one Triton kernel performing tiled exact
     bitonic top-k and ascending group-ID sort in registers.
"""

from __future__ import annotations

import torch

from vllm.merlin.drafter_window_kernel import (
    _u16_hi_to_fp16_scaled,
    _u16_lo_to_fp16_scaled,
)
from vllm.merlin.hy4_kernels import _decode_e4m3_short, e4m3_short_enabled
from vllm.merlin.hy4_prefill_workspace import (
    prefill_u16_enabled,
    prefill_u16_launch_kwargs,
)
from vllm.triton_utils import tl, triton

_FP8_SCALE2_A2 = tl.constexpr(65536.0)  # (2^8)^2, constexpr for @triton.jit
_PREFILL_U16 = prefill_u16_enabled()

TILED_SCORER_ENV = "MERLIN_HY4_INDEXER_TILED_SCORER"
RADIX_SELECT_ENV = "MERLIN_HY4_INDEXER_RADIX_SELECT"

TILED_BM = 16
TILED_BN = 64
TILED_MIN_ROWS = 16

RADIX_MAX_BUDGET = 1024
RADIX_SMALL_WIDTH = 1024
RADIX_SPLIT_MIN_WIDTH = 8192
RADIX_SPLIT_MAX_ROWS = 32
RADIX_SPLITS = 16
RADIX_BINS = 2048
RADIX_CAP_EQ = 1024
RADIX_SCAN_BLOCK = 1024
# Global group IDs travel in float32 packed[..., 1] (exact up to 2**24).
RADIX_MAX_WIDTH = 1 << 24

_ID_MASK = tl.constexpr((1 << 28) - 1)
_VALID_BIT = tl.constexpr(1 << 60)

_A2_COUNTERS: dict[str, int] = {
    "tiled_scorer": 0,
    "radix_small": 0,
    "radix_single": 0,
    "radix_split": 0,
    "radix_merge": 0,
}


def get_a2_counters() -> dict[str, int]:
    """Return a snapshot of A2 kernel launch counters (ran-proofs)."""
    return dict(_A2_COUNTERS)


def reset_a2_counters() -> None:
    """Reset A2 kernel launch counters to zero."""
    for key in _A2_COUNTERS:
        _A2_COUNTERS[key] = 0


def tiled_scorer_enabled() -> bool:
    """Strict 0/1 check for MERLIN_HY4_INDEXER_TILED_SCORER (default off)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered(TILED_SCORER_ENV))


def radix_select_enabled() -> bool:
    """Strict 0/1 check for MERLIN_HY4_INDEXER_RADIX_SELECT (default off)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered(RADIX_SELECT_ENV))


def radix_pad_k(budget: int) -> int:
    """Next power of two >= max(16, budget) for radix/bitonic lane width."""
    n = max(16, int(budget))
    return 1 << (n - 1).bit_length()


def can_use_tiled_scorer(t: int, page_size: int, max_groups: int) -> bool:
    """Check geometry preconditions for the page-aligned BM=16, BN=64 scorer."""
    return (
        t > 0
        and max_groups > 0
        and page_size >= TILED_BN
        and page_size % TILED_BN == 0
    )


def can_use_radix_local(w: int, budget: int, dcp_size: int = 1) -> bool:
    """Check whether ``local_candidates_radix`` supports ``(w, budget, dcp_size)``."""
    return (
        1 <= budget <= RADIX_MAX_BUDGET
        and 0 <= w < RADIX_MAX_WIDTH
        and w * max(1, int(dcp_size)) <= RADIX_MAX_WIDTH
    )


def can_use_radix_merge(budget: int) -> bool:
    """Check whether ``merge_candidates_radix`` supports ``budget``."""
    return 1 <= budget <= RADIX_MAX_BUDGET


def radix_local_splits(t: int, w: int) -> int:
    """Split-CTA factor per row for Pass 1/Pass 3 of 11-bit coarse-radix top-k.

    Small-batch decode at depth (``T <= 32, W >= 8192``) splits each row
    across up to 16 CTAs to saturate SM86's 82 SMs; prefill (``T > 32``) keeps
    1 CTA/row with zero inter-CTA atomics.
    """
    if t <= RADIX_SPLIT_MAX_ROWS and w >= RADIX_SPLIT_MIN_WIDTH:
        return min(
            RADIX_SPLITS, max(1, (w + RADIX_SCAN_BLOCK - 1) // RADIX_SCAN_BLOCK)
        )
    return 1


# ---------------------------------------------------------------------------
# Part 1: Multi-row page-aligned tiled prefill IndexPool MQA scorer
# ---------------------------------------------------------------------------


@triton.jit
def _decode_e4m3_a2_stock(raw):
    bits = raw.to(tl.int32)
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    normal = (((exponent + 120) << 23) | (mantissa << 20)).to(
        tl.float32, bitcast=True
    )
    value = tl.where(exponent == 0, mantissa.to(tl.float32) / 512.0, normal)
    value = tl.where((bits & 127) == 127, float("nan"), value)
    return tl.where((bits & 128) != 0, -value, value)


# Bit-identical short E4M3FN -> FP32 decode on all 254 finite codes when the
# short-decode switch is enabled (zero load-width or tl.dot sum-order change).
_decode_e4m3_a2 = (
    _decode_e4m3_short if e4m3_short_enabled() else _decode_e4m3_a2_stock
)


@triton.jit(
    do_not_specialize=[
        "T",
        "Q0",
        "Q1",
        "W0",
        "C0",
        "T0",
        "H",
        "PAGE",
        "PAGES",
        "REQUESTS",
        "COLUMNS",
        "WIDTH",
    ]
)
def _paged_mqa_tiled_kernel(
    Q,
    CACHE,
    WEIGHTS,
    OWNERS,
    UPPER,
    TABLE,
    OUT,
    T,
    Q0,
    Q1,
    W0,
    C0,
    T0,
    H,
    PAGE,
    PAGES,
    REQUESTS,
    COLUMNS,
    WIDTH,
    BM: tl.constexpr,
    BN: tl.constexpr,
    E4M3_U16: tl.constexpr = False,
    USE_ASM: tl.constexpr = False,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    first_g = pid_g * BN
    rows = pid_m * BM + tl.arange(0, BM)
    group = first_g + tl.arange(0, BN)
    row_live = rows < T
    col_live = group < WIDTH
    out_ptrs = OUT + rows[:, None] * WIDTH + group[None, :]
    out_mask = row_live[:, None] & col_live[None, :]
    page_col = first_g // PAGE
    out_scores = tl.full((BM, BN), float("-inf"), tl.float32)
    if page_col < COLUMNS:
        owners_raw = tl.load(OWNERS + rows, mask=row_live, other=-1).to(tl.int64)
        upper_m = tl.load(UPPER + rows, mask=row_live, other=0).to(tl.int64)
        owner_ok = (owners_raw >= 0) & (owners_raw < REQUESTS)
        active_m = row_live & owner_ok & (upper_m > first_g)
        if tl.sum(active_m.to(tl.int32), 0) > 0:
            owners_i32 = tl.where(owner_ok, owners_raw, 0).to(tl.int32)
            offset = (first_g % PAGE) + tl.arange(0, BN)
            d = tl.arange(0, 128)
            while tl.sum(active_m.to(tl.int32), 0) > 0:
                cur_owner = tl.min(tl.where(active_m, owners_i32, 2147483647), 0)
                in_cur = active_m & (owners_i32 == cur_owner)
                page = tl.load(
                    TABLE + cur_owner.to(tl.int64) * T0 + page_col
                ).to(tl.int64)
                if (page >= 0) & (page < PAGES):
                    scale_ptr = (
                        CACHE + page * C0 + PAGE * 128 + offset * 4
                    ).to(tl.pointer_type(tl.float32))
                    scale = tl.load(scale_ptr, mask=col_live, other=0.0)
                    acc = tl.zeros((BM, BN), dtype=tl.float32)
                    if E4M3_U16:
                        # Vectorized uint16 E4M3FN load/decode; Q and K are each
                        # scaled by 2^-8 in exact FP16, so fold 2^16 into scale.
                        d2 = tl.arange(0, 64)
                        key_u16_ptr = (
                            CACHE + page * C0 + offset[:, None] * 128
                        ).to(tl.pointer_type(tl.uint16)) + d2[None, :]
                        key_u16 = tl.load(
                            key_u16_ptr, mask=col_live[:, None], other=0
                        )
                        k_ev_t = tl.trans(
                            _u16_lo_to_fp16_scaled(key_u16, USE_ASM)
                        )
                        k_od_t = tl.trans(
                            _u16_hi_to_fp16_scaled(key_u16, USE_ASM)
                        )
                        for h in range(0, H):
                            q_u16_ptr = (
                                Q + rows[:, None] * Q0 + h * Q1
                            ).to(tl.pointer_type(tl.uint16)) + d2[None, :]
                            q_u16 = tl.load(
                                q_u16_ptr, mask=in_cur[:, None], other=0
                            )
                            w_h = tl.load(
                                WEIGHTS + rows * W0 + h,
                                mask=in_cur,
                                other=0.0,
                            )
                            dot = tl.dot(
                                _u16_lo_to_fp16_scaled(q_u16, USE_ASM),
                                k_ev_t,
                                out_dtype=tl.float32,
                            )
                            dot = tl.dot(
                                _u16_hi_to_fp16_scaled(q_u16, USE_ASM),
                                k_od_t,
                                dot,
                                out_dtype=tl.float32,
                            )
                            acc += tl.maximum(dot, 0.0) * w_h[:, None]
                        valid_cell = (
                            in_cur[:, None]
                            & col_live[None, :]
                            & (group[None, :] < upper_m[:, None])
                        )
                        out_scores = tl.where(
                            valid_cell,
                            acc * (scale[None, :] * _FP8_SCALE2_A2),
                            out_scores,
                        )
                    else:
                        key_raw = tl.load(
                            CACHE + page * C0 + offset[:, None] * 128 + d[None, :],
                            mask=col_live[:, None],
                            other=0,
                        )
                        key_bf16 = _decode_e4m3_a2(key_raw).to(tl.bfloat16)
                        key_t = tl.trans(key_bf16)
                        for h in range(0, H):
                            q_raw = tl.load(
                                Q + rows[:, None] * Q0 + h * Q1 + d[None, :],
                                mask=in_cur[:, None],
                                other=0,
                            )
                            q_bf16 = _decode_e4m3_a2(q_raw).to(tl.bfloat16)
                            w_h = tl.load(
                                WEIGHTS + rows * W0 + h,
                                mask=in_cur,
                                other=0.0,
                            )
                            dot = tl.dot(q_bf16, key_t, out_dtype=tl.float32)
                            acc += tl.maximum(dot, 0.0) * w_h[:, None]
                        valid_cell = (
                            in_cur[:, None]
                            & col_live[None, :]
                            & (group[None, :] < upper_m[:, None])
                        )
                        out_scores = tl.where(
                            valid_cell, acc * scale[None, :], out_scores
                        )
                active_m = active_m & (~in_cur)
    tl.store(out_ptrs, out_scores, mask=out_mask)


def paged_mqa_logits_tiled(
    q: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    owners: torch.Tensor,
    upper: torch.Tensor,
    table: torch.Tensor,
    max_groups: int,
    *,
    out: torch.Tensor | None = None,
    prefill_u16: bool | None = None,
) -> torch.Tensor:
    """Launch the BM=16, BN=64 page-aligned tiled IndexPool MQA scorer."""
    t, h, _ = q.shape
    output = (
        out
        if out is not None
        else torch.empty((t, max_groups), dtype=torch.float32, device=q.device)
    )
    if not t or not max_groups:
        return output
    q = q if q.stride(-1) == 1 else q.contiguous()
    weights = weights.contiguous()
    owners = owners.contiguous()
    upper = upper.contiguous()
    table = table if table.stride(-1) == 1 else table.contiguous()
    grid = (triton.cdiv(t, TILED_BM), triton.cdiv(max_groups, TILED_BN))
    use_u16 = _PREFILL_U16 if prefill_u16 is None else bool(prefill_u16)
    u16_ok = (
        use_u16
        and (q.data_ptr() % 2 == 0)
        and (cache.data_ptr() % 2 == 0)
        and (q.stride(0) % 2 == 0)
        and (q.stride(1) % 2 == 0)
        and (cache.stride(0) % 2 == 0)
    )
    u16_kw = prefill_u16_launch_kwargs(
        q,
        enabled=u16_ok,
        site="hy4_indexer_a2._paged_mqa_tiled",
    )
    _paged_mqa_tiled_kernel[grid](
        q,
        cache,
        weights,
        owners,
        upper,
        table,
        output,
        t,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        cache.stride(0),
        table.stride(0),
        h,
        cache.shape[1],
        cache.shape[0],
        table.shape[0],
        table.shape[1],
        max_groups,
        BM=TILED_BM,
        BN=TILED_BN,
        num_warps=4,
        num_stages=2,
        **u16_kw,
    )
    _A2_COUNTERS["tiled_scorer"] += 1
    return output


# ---------------------------------------------------------------------------
# Part 2: 2-pass 11-bit coarse-radix / split-CTA local top-k & bitonic merge
# ---------------------------------------------------------------------------


@triton.jit
def _f32_to_u32_ord_i64(x):
    """Order-preserving IEEE-754 float32 -> unsigned 32-bit value in int64.

    Maps -0.0 to +0.0; finite floats and +inf map strictly monotonically into
    top-11-bit buckets [4, 2044], leaving bucket 0 strictly free for masked
    and -inf entries.
    """
    bits = x.to(tl.int32, bitcast=True)
    sign_mask = (bits * 0 + 1) << 31
    bits = tl.where(bits == sign_mask, 0, bits)
    ord_i32 = tl.where(bits < 0, bits ^ (-1), bits ^ sign_mask)
    return ord_i32.to(tl.uint32, bitcast=True).to(tl.int64)


@triton.jit
def _u32_ord_i64_to_f32(ord_u64):
    """Exact inverse of ``_f32_to_u32_ord_i64``."""
    ord_i32 = ord_u64.to(tl.int32)
    sign_mask = (ord_i32 * 0 + 1) << 31
    bits = tl.where(ord_i32 < 0, ord_i32 ^ sign_mask, ord_i32 ^ (-1))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _row_limit(UPPER, row, W, UNIT, SIZE, RANK, SHARDED: tl.constexpr):
    n = tl.maximum(tl.load(UPPER + row).to(tl.int64), 0)
    if SHARDED:
        span = UNIT * SIZE
        rem = n % span - RANK * UNIT
        rem = tl.minimum(tl.maximum(rem, 0), UNIT)
        n = (n // span) * UNIT + rem
    return tl.minimum(n, W.to(tl.int64)).to(tl.int32)


@triton.jit
def _store_packed_keys(
    OUT,
    row,
    keys,
    COUNT,
    BUDGET,
    UNIT,
    SIZE,
    RANK,
    SHARDED: tl.constexpr,
    PAD_K: tl.constexpr,
):
    i = tl.arange(0, PAD_K)
    keep = (i < COUNT) & (keys >= _VALID_BIT)
    local = _ID_MASK - (keys & _ID_MASK)
    ord_u64 = tl.where(keep, (keys - _VALID_BIT) >> 28, 0)
    score = _u32_ord_i64_to_f32(ord_u64)
    gid = local
    if SHARDED:
        gid = ((local // UNIT) * SIZE + RANK) * UNIT + local % UNIT
    out_score = tl.where(keep, score, float("-inf"))
    out_gid = tl.where(keep, gid, -1).to(tl.float32)
    base = OUT + (row * BUDGET + i) * 2
    tl.store(base, out_score, mask=i < BUDGET)
    tl.store(base + 1, out_gid, mask=i < BUDGET)


@triton.jit(
    do_not_specialize=["L0", "W", "COUNT", "BUDGET", "UNIT", "SIZE", "RANK"]
)
def _local_topk_small_kernel(
    LOGITS,
    UPPER,
    OUT,
    L0,
    W,
    COUNT,
    BUDGET,
    UNIT,
    SIZE,
    RANK,
    SHARDED: tl.constexpr,
    N_LANES: tl.constexpr,
    PAD_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    limit = _row_limit(UPPER, row, W, UNIT, SIZE, RANK, SHARDED)
    col = tl.arange(0, N_LANES)
    in_r = col < limit
    val = tl.load(LOGITS + row * L0 + col, mask=in_r, other=float("-inf")).to(
        tl.float32
    )
    ok = in_r & (val != float("-inf")) & (val == val)
    ord_u64 = _f32_to_u32_ord_i64(val)
    raw_key = _VALID_BIT | (ord_u64 << 28) | (_ID_MASK - col.to(tl.int64))
    keys = tl.where(ok, raw_key, raw_key * 0)
    if N_LANES > PAD_K:
        top = tl.topk(keys, PAD_K)
    else:
        top = keys
    top = tl.sort(top, descending=True)
    _store_packed_keys(
        OUT, row, top, COUNT, BUDGET, UNIT, SIZE, RANK, SHARDED, PAD_K
    )


@triton.jit(do_not_specialize=["L0", "W", "UNIT", "SIZE", "RANK", "SPLITS"])
def _radix_hist_kernel(
    LOGITS,
    UPPER,
    HIST,
    L0,
    W,
    UNIT,
    SIZE,
    RANK,
    SPLITS,
    SHARDED: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    limit = _row_limit(UPPER, row, W, UNIT, SIZE, RANK, SHARDED)
    span = tl.cdiv(limit, SPLITS)
    begin = split * span
    end = tl.minimum(begin + span, limit)
    h = tl.zeros((2048,), dtype=tl.int32)
    col_off = tl.arange(0, BLOCK)
    for start in range(begin, end, BLOCK):
        col = start + col_off
        in_r = col < end
        val = tl.load(
            LOGITS + row * L0 + col, mask=in_r, other=float("-inf")
        ).to(tl.float32)
        ok = in_r & (val != float("-inf")) & (val == val)
        ord_u64 = _f32_to_u32_ord_i64(val)
        bucket = tl.where(ok, (ord_u64 >> 21).to(tl.int32), 0)
        h = h + tl.histogram(bucket, 2048)
    bins = tl.arange(0, 2048)
    h = tl.where(bins == 0, 0, h)
    if IS_SPLIT:
        tl.atomic_add(HIST + row * 2048 + bins, h, mask=h > 0)
    else:
        tl.store(HIST + row * 2048 + bins, h)


@triton.jit(do_not_specialize=["COUNT"])
def _radix_pivot_kernel(HIST, META, CTRS, COUNT):
    row = tl.program_id(0).to(tl.int64)
    bins = tl.arange(0, 2048)
    h = tl.load(HIST + row * 2048 + bins)
    h = tl.where(bins == 0, 0, h)
    total_valid = tl.sum(h, 0)
    pref = tl.cumsum(h, 0)
    gt = total_valid - pref
    ge = gt + h
    is_pivot = (gt < COUNT) & (ge >= COUNT) & (h > 0)
    p_bin = tl.sum(tl.where(is_pivot, bins, 0), 0)
    above_cnt = tl.sum(tl.where(is_pivot, gt, 0), 0)
    eq_cnt = tl.sum(tl.where(is_pivot, h, 0), 0)
    need_pivot = (total_valid > COUNT) & (COUNT > 0)
    p_bin = tl.where(need_pivot, p_bin, 0)
    above_cnt = tl.where(need_pivot, above_cnt, tl.minimum(total_valid, COUNT))
    eq_cnt = tl.where(need_pivot, eq_cnt, 0)
    tl.store(META + row * 4 + 0, p_bin)
    tl.store(META + row * 4 + 1, above_cnt)
    tl.store(META + row * 4 + 2, eq_cnt)
    tl.store(META + row * 4 + 3, total_valid)
    tl.store(CTRS + row * 2 + 0, 0)
    tl.store(CTRS + row * 2 + 1, 0)


@triton.jit(do_not_specialize=["L0", "W", "UNIT", "SIZE", "RANK", "SPLITS"])
def _radix_gather_kernel(
    LOGITS,
    UPPER,
    META,
    CTRS,
    ABOVE,
    EQ,
    L0,
    W,
    UNIT,
    SIZE,
    RANK,
    SPLITS,
    SHARDED: tl.constexpr,
    BLOCK: tl.constexpr,
    PAD_K: tl.constexpr,
    CAP_EQ: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    p_bin = tl.load(META + row * 4 + 0)
    above_cnt = tl.load(META + row * 4 + 1)
    eq_cnt = tl.load(META + row * 4 + 2)
    gather_eq = (eq_cnt > 0) & (eq_cnt <= CAP_EQ)
    if (above_cnt > 0) | gather_eq:
        limit = _row_limit(UPPER, row, W, UNIT, SIZE, RANK, SHARDED)
        span = tl.cdiv(limit, SPLITS)
        begin = split * span
        end = tl.minimum(begin + span, limit)
        col_off = tl.arange(0, BLOCK)
        for start in range(begin, end, BLOCK):
            col = start + col_off
            in_r = col < end
            val = tl.load(
                LOGITS + row * L0 + col, mask=in_r, other=float("-inf")
            ).to(tl.float32)
            ok = in_r & (val != float("-inf")) & (val == val)
            ord_u64 = _f32_to_u32_ord_i64(val)
            b1 = tl.where(ok, (ord_u64 >> 21).to(tl.int32), 0)
            is_above = ok & (b1 > p_bin)
            n_above = tl.sum(is_above.to(tl.int32), 0)
            if n_above > 0:
                base_a = tl.atomic_add(CTRS + row * 2 + 0, n_above)
                pos_a = base_a + tl.cumsum(is_above.to(tl.int32), 0) - 1
                key_a = (
                    _VALID_BIT | (ord_u64 << 28) | (_ID_MASK - col.to(tl.int64))
                )
                tl.store(
                    ABOVE + row * PAD_K + pos_a,
                    key_a,
                    mask=is_above & (pos_a < PAD_K),
                )
            is_eq = ok & gather_eq & (b1 == p_bin)
            n_eq = tl.sum(is_eq.to(tl.int32), 0)
            if n_eq > 0:
                base_e = tl.atomic_add(CTRS + row * 2 + 1, n_eq)
                pos_e = base_e + tl.cumsum(is_eq.to(tl.int32), 0) - 1
                key_e = (
                    _VALID_BIT | (ord_u64 << 28) | (_ID_MASK - col.to(tl.int64))
                )
                tl.store(
                    EQ + row * CAP_EQ + pos_e,
                    key_e,
                    mask=is_eq & (pos_e < CAP_EQ),
                )


@triton.jit(
    do_not_specialize=["L0", "W", "COUNT", "BUDGET", "UNIT", "SIZE", "RANK"]
)
def _radix_finalize_pack_kernel(
    LOGITS,
    UPPER,
    META,
    ABOVE,
    EQ,
    OUT,
    L0,
    W,
    COUNT,
    BUDGET,
    UNIT,
    SIZE,
    RANK,
    SHARDED: tl.constexpr,
    PAD_K: tl.constexpr,
    CAP_EQ: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    p_bin = tl.load(META + row * 4 + 0)
    above_cnt = tl.load(META + row * 4 + 1)
    eq_cnt = tl.load(META + row * 4 + 2)
    i = tl.arange(0, PAD_K)
    above_keys = tl.load(ABOVE + row * PAD_K + i, mask=i < above_cnt, other=0)
    need_eq = tl.maximum(COUNT - above_cnt, 0)
    if (need_eq > 0) & (eq_cnt > 0):
        if eq_cnt <= CAP_EQ:
            j = tl.arange(0, CAP_EQ)
            eq_keys = tl.load(EQ + row * CAP_EQ + j, mask=j < eq_cnt, other=0)
            if CAP_EQ > PAD_K:
                eq_top = tl.topk(eq_keys, PAD_K)
            else:
                eq_top = eq_keys
            eq_top = tl.sort(eq_top, descending=True)
        else:
            # Exact streaming fallback for skewed/heavily tied 11-bit buckets.
            limit = _row_limit(UPPER, row, W, UNIT, SIZE, RANK, SHARDED)
            eq_top = tl.zeros((PAD_K,), dtype=tl.int64)
            for start in range(0, limit, PAD_K):
                col = start + i
                in_r = col < limit
                val = tl.load(
                    LOGITS + row * L0 + col, mask=in_r, other=float("-inf")
                ).to(tl.float32)
                ok = in_r & (val != float("-inf")) & (val == val)
                ord_u64 = _f32_to_u32_ord_i64(val)
                b1 = tl.where(ok, (ord_u64 >> 21).to(tl.int32), 0)
                hit = ok & (b1 == p_bin)
                raw_k = (
                    _VALID_BIT | (ord_u64 << 28) | (_ID_MASK - col.to(tl.int64))
                )
                tile_k = tl.where(hit, raw_k, raw_k * 0)
                eq_top = tl.topk(
                    tl.cat(eq_top, tile_k, can_reorder=True), PAD_K
                )
            eq_top = tl.sort(eq_top, descending=True)
        eq_masked = tl.where(i < need_eq, eq_top, eq_top * 0)
        combined = tl.topk(
            tl.cat(above_keys, eq_masked, can_reorder=True), PAD_K
        )
    else:
        combined = above_keys
    combined = tl.sort(combined, descending=True)
    _store_packed_keys(
        OUT, row, combined, COUNT, BUDGET, UNIT, SIZE, RANK, SHARDED, PAD_K
    )


@triton.jit(do_not_specialize=["N", "K", "COUNT", "BUDGET", "G0", "G1", "G2"])
def _merge_bitonic_select_sort_kernel(
    G,
    OUT,
    N,
    K,
    COUNT,
    BUDGET,
    G0,
    G1,
    G2,
    PAD_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, PAD_K)
    winners = tl.zeros((PAD_K,), dtype=tl.int64)
    for r in range(0, N):
        for k0 in range(0, K, PAD_K):
            k_idx = k0 + offsets
            in_k = k_idx < K
            src = G + r * G0 + row * G1 + k_idx * G2
            score = tl.load(src, mask=in_k, other=float("-inf")).to(tl.float32)
            gid = tl.load(src + 1, mask=in_k, other=-1.0).to(tl.int64)
            ok = (
                in_k
                & (gid >= 0)
                & (gid <= _ID_MASK)
                & (score != float("-inf"))
                & (score == score)
            )
            ord_u64 = _f32_to_u32_ord_i64(score)
            raw_k = _VALID_BIT | (ord_u64 << 28) | (_ID_MASK - gid)
            tile_k = tl.where(ok, raw_k, raw_k * 0)
            winners = tl.topk(
                tl.cat(winners, tile_k, can_reorder=True), PAD_K
            )
    winners = tl.sort(winners, descending=True)
    keep = (offsets < COUNT) & (winners >= _VALID_BIT)
    gids = tl.where(
        keep, (_ID_MASK - (winners & _ID_MASK)).to(tl.int32), 2147483647
    )
    gids = tl.sort(gids, descending=False)
    out_val = tl.where(gids == 2147483647, -1, gids)
    tl.store(OUT + row * BUDGET + offsets, out_val, mask=offsets < BUDGET)


class _RadixWorkspace:
    def __init__(self, device: torch.device, rows: int, pad_k: int, cap_eq: int):
        self.rows = rows
        self.pad_k = pad_k
        self.cap_eq = cap_eq
        self.hist = torch.empty((rows, RADIX_BINS), dtype=torch.int32, device=device)
        self.meta = torch.empty((rows, 4), dtype=torch.int32, device=device)
        self.ctrs = torch.empty((rows, 2), dtype=torch.int32, device=device)
        self.above = torch.empty((rows, pad_k), dtype=torch.int64, device=device)
        self.eq = torch.empty((rows, cap_eq), dtype=torch.int64, device=device)

    def views(self, rows: int, pad_k: int, cap_eq: int):
        # Contiguous offset-0 views so row*PAD_K / row*CAP_EQ indexing never
        # aliases across rows even when a caller uses a smaller pad_k/cap_eq.
        return (
            self.hist[:rows],
            self.meta[:rows],
            self.ctrs[:rows],
            self.above.reshape(-1)[: rows * pad_k].view(rows, pad_k),
            self.eq.reshape(-1)[: rows * cap_eq].view(rows, cap_eq),
        )


_RADIX_WORKSPACES: dict[tuple[str, int | None], _RadixWorkspace] = {}
_RADIX_PERSISTENT_MAX_ROWS = 64


def reserve_radix_workspace(
    device, rows: int, pad_k: int = 512, cap_eq: int = RADIX_CAP_EQ
) -> _RadixWorkspace:
    """Pre-allocate decode scratch once per device before CUDA graph capture.

    Write-once per device: once allocated, the persistent workspace is never
    replaced or freed so any CUDA graph that captured its raw pointers remains
    valid. Callers needing a larger shape fall through to transient scratch in
    ``_get_radix_scratch``.
    """
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Hy4 radix workspace must be reserved before capture")
    key = (device.type, device.index)
    have = _RADIX_WORKSPACES.get(key)
    if have is not None:
        return have
    ws = _RadixWorkspace(
        device,
        max(1, int(rows)),
        max(16, int(pad_k)),
        max(RADIX_CAP_EQ, int(pad_k), int(cap_eq)),
    )
    _RADIX_WORKSPACES[key] = ws
    return ws


def maybe_reserve_indexer_radix_workspace(
    topk_indices_buffer: torch.Tensor,
    layout,
    group_budget: int,
    vllm_config,
) -> bool:
    """Pre-reserve write-once radix scratch at indexer init (before capture)."""
    if not (topk_indices_buffer.is_cuda and layout.sharded):
        return False
    from vllm.merlin.hy4_group_select import (
        candidate_rows_for,
        select_fused_requested,
    )

    if not select_fused_requested() or not radix_select_enabled():
        return False
    if not can_use_radix_merge(group_budget):
        return False
    sched = getattr(vllm_config, "scheduler_config", None)
    comp = getattr(vllm_config, "compilation_config", None)
    rows = max(
        _RADIX_PERSISTENT_MAX_ROWS,
        candidate_rows_for(
            getattr(sched, "max_num_seqs", 1) or 1,
            getattr(vllm_config, "num_speculative_tokens", 0) or 0,
            getattr(comp, "cudagraph_capture_sizes", ()) or (),
        ),
    )
    pad_k = radix_pad_k(group_budget)
    reserve_radix_workspace(
        topk_indices_buffer.device, rows, pad_k, max(RADIX_CAP_EQ, pad_k)
    )
    return True


def _get_radix_scratch(
    device: torch.device, rows: int, pad_k: int, cap_eq: int
):
    key = (device.type, device.index)
    have = _RADIX_WORKSPACES.get(key)
    if (
        have is not None
        and have.rows >= rows
        and have.pad_k >= pad_k
        and have.cap_eq >= cap_eq
    ):
        return have.views(rows, pad_k, cap_eq)
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if have is None and not capturing and rows <= _RADIX_PERSISTENT_MAX_ROWS:
        ws = reserve_radix_workspace(
            device, max(rows, _RADIX_PERSISTENT_MAX_ROWS), pad_k, cap_eq
        )
        return ws.views(rows, pad_k, cap_eq)
    # Larger than the write-once persistent workspace (e.g. eager prefill) or
    # unreserved capture: allocate transient tensors owned by the current
    # allocator / CUDA graph pool (never replace _RADIX_WORKSPACES[key]).
    return (
        torch.empty((rows, RADIX_BINS), dtype=torch.int32, device=device),
        torch.empty((rows, 4), dtype=torch.int32, device=device),
        torch.empty((rows, 2), dtype=torch.int32, device=device),
        torch.empty((rows, pad_k), dtype=torch.int64, device=device),
        torch.empty((rows, cap_eq), dtype=torch.int64, device=device),
    )


def local_candidates_radix(
    logits_local: torch.Tensor,
    upper: torch.Tensor,
    sharded: bool,
    unit: int,
    size: int,
    rank: int,
    budget: int,
) -> torch.Tensor:
    """Exact lexicographic local top-k and pack ``[T, budget, 2]`` fp32."""
    t, w = logits_local.shape
    upper = upper.contiguous()
    if logits_local.stride(1) != 1:
        logits_local = logits_local.contiguous()
    packed = torch.empty(
        (t, budget, 2), dtype=torch.float32, device=logits_local.device
    )
    if t == 0 or budget == 0:
        return packed
    if w == 0:
        packed[..., 0].fill_(float("-inf"))
        packed[..., 1].fill_(-1.0)
        return packed
    count = min(budget, w)
    pad_k = radix_pad_k(budget)
    if w <= RADIX_SMALL_WIDTH:
        n_lanes = max(triton.next_power_of_2(max(16, w)), pad_k)
        _local_topk_small_kernel[(t,)](
            logits_local,
            upper,
            packed,
            logits_local.stride(0),
            w,
            count,
            budget,
            unit,
            size,
            rank,
            SHARDED=sharded,
            N_LANES=n_lanes,
            PAD_K=pad_k,
            num_warps=8 if n_lanes >= 1024 else 4,
        )
        _A2_COUNTERS["radix_small"] += 1
        return packed
    cap_eq = max(RADIX_CAP_EQ, pad_k)
    splits = radix_local_splits(t, w)
    is_split = splits > 1
    hist, meta, ctrs, above, eq = _get_radix_scratch(
        logits_local.device, t, pad_k, cap_eq
    )
    if is_split:
        hist.zero_()
    _radix_hist_kernel[(t, splits)](
        logits_local,
        upper,
        hist,
        logits_local.stride(0),
        w,
        unit,
        size,
        rank,
        splits,
        SHARDED=sharded,
        BLOCK=RADIX_SCAN_BLOCK,
        IS_SPLIT=is_split,
        num_warps=4,
    )
    _radix_pivot_kernel[(t,)](
        hist,
        meta,
        ctrs,
        count,
        num_warps=4,
    )
    _radix_gather_kernel[(t, splits)](
        logits_local,
        upper,
        meta,
        ctrs,
        above,
        eq,
        logits_local.stride(0),
        w,
        unit,
        size,
        rank,
        splits,
        SHARDED=sharded,
        BLOCK=RADIX_SCAN_BLOCK,
        PAD_K=pad_k,
        CAP_EQ=cap_eq,
        num_warps=4,
    )
    _radix_finalize_pack_kernel[(t,)](
        logits_local,
        upper,
        meta,
        above,
        eq,
        packed,
        logits_local.stride(0),
        w,
        count,
        budget,
        unit,
        size,
        rank,
        SHARDED=sharded,
        PAD_K=pad_k,
        CAP_EQ=cap_eq,
        num_warps=8 if cap_eq >= 1024 else 4,
    )
    _A2_COUNTERS["radix_split" if is_split else "radix_single"] += 1
    return packed


def merge_candidates_radix(gathered: torch.Tensor, budget: int) -> torch.Tensor:
    """Single-kernel exact bitonic merge + ascending group-ID sort."""
    n, t, k, two = gathered.shape
    assert two == 2 and gathered.stride(3) == 1
    out = torch.empty((t, budget), dtype=torch.int32, device=gathered.device)
    if t == 0 or budget == 0:
        return out
    nk = n * k
    if nk == 0:
        out.fill_(-1)
        return out
    count = min(budget, nk)
    pad_k = radix_pad_k(budget)
    _merge_bitonic_select_sort_kernel[(t,)](
        gathered,
        out,
        n,
        k,
        count,
        budget,
        gathered.stride(0),
        gathered.stride(1),
        gathered.stride(2),
        PAD_K=pad_k,
        num_warps=8 if pad_k >= 1024 else 4,
    )
    _A2_COUNTERS["radix_merge"] += 1
    return out


def warm_a2_kernels(device, heads: int, budget: int, layout) -> int:
    """Compile enabled A2 Triton kernels on scratch tensors before serving."""
    warmed = 0
    if tiled_scorer_enabled():
        q = torch.zeros(
            (TILED_BM + 4, heads, 128), dtype=torch.uint8, device=device
        )
        cache = torch.zeros((1, TILED_BN, 132), dtype=torch.uint8, device=device)
        weights = torch.zeros(
            (TILED_BM + 4, heads), dtype=torch.float32, device=device
        )
        owners = torch.full((TILED_BM + 4,), -1, dtype=torch.int64, device=device)
        table = torch.zeros((1, 1), dtype=torch.int32, device=device)
        upper_i32 = torch.zeros(TILED_BM + 4, dtype=torch.int32, device=device)
        upper_i64 = torch.zeros(TILED_BM, dtype=torch.int64, device=device)
        # DCP1: owners[sl] (*i64), upper_i32[sl] (*i32), weights[sl] (*fp32)
        # across begin % 4 (covers owners:16 x upper_i32 misaligned at begin=2).
        for begin in range(4):
            sl = slice(begin, begin + TILED_BM)
            paged_mqa_logits_tiled(
                q[sl], cache, weights[sl], owners[sl], upper_i32[sl], table, TILED_BN
            )
            warmed += 1
        # DCP2: owners[sl] (*i64) & weights[sl] with fresh offset-0 int64 upper
        # (covers owners misaligned x upper_i64:16 at odd begin).
        for begin in range(4 if heads % 4 else 2):
            sl = slice(begin, begin + TILED_BM)
            paged_mqa_logits_tiled(
                q[sl], cache, weights[sl], owners[sl], upper_i64, table, TILED_BN
            )
            warmed += 1
    if radix_select_enabled() and can_use_radix_merge(budget):
        pad_k = radix_pad_k(budget)
        # Write-once per device: no-op if indexer init already reserved it
        # before graph capture (never replaces/frees an existing workspace).
        reserve_radix_workspace(
            device, _RADIX_PERSISTENT_MAX_ROWS, pad_k, max(RADIX_CAP_EQ, pad_k)
        )
        sharded = bool(layout.sharded)
        unit = int(layout.group_interleave)
        size = int(layout.dcp_size)
        rank = int(layout.dcp_rank)
        # Warm every small-path N_LANES power of two from pad_k..RADIX_SMALL_WIDTH,
        # single-CTA radix (IS_SPLIT=False), split-CTA radix (IS_SPLIT=True),
        # aligned + misaligned int32 upper, and single-kernel bitonic merge.
        small_widths: list[int] = []
        w_lane = pad_k
        while w_lane <= RADIX_SMALL_WIDTH:
            small_widths.append(w_lane)
            w_lane *= 2
        upper_buf = torch.zeros(
            RADIX_SPLIT_MAX_ROWS + 4, dtype=torch.int32, device=device
        )
        merged = False
        for w in (*small_widths, 2048, RADIX_SPLIT_MIN_WIDTH):
            logits = torch.full(
                (1, w), float("-inf"), dtype=torch.float32, device=device
            )
            for begin in (0, 1):
                packed = local_candidates_radix(
                    logits,
                    upper_buf[begin : begin + 1],
                    sharded,
                    unit,
                    size,
                    rank,
                    budget,
                )
                warmed += 1
                if not merged:
                    gathered = torch.stack([packed] * max(1, size))
                    merge_candidates_radix(gathered, budget)
                    warmed += 1
                    merged = True
        # Prefill single-CTA radix (T > RADIX_SPLIT_MAX_ROWS, W >= 8192).
        logits_pf = torch.full(
            (RADIX_SPLIT_MAX_ROWS + 1, RADIX_SPLIT_MIN_WIDTH),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        local_candidates_radix(
            logits_pf,
            upper_buf[: RADIX_SPLIT_MAX_ROWS + 1],
            sharded,
            unit,
            size,
            rank,
            budget,
        )
        warmed += 1
    return warmed
