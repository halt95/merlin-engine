# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 SM80+ kernels: layouts and provenance are given per kernel below.

The tiled attention/MQA structure adapts vllm-project/vllm#68633. Sink semantics
follow sgl-project/sglang#51159 (the semantics only, as a reference),
with sink-inclusive natural-log LSE for shard composition.
All FP8 accesses use bytes and software conversion.
"""

import math
from typing import NamedTuple

import torch

from vllm.logger import init_logger
from vllm.merlin.hy4_reference import expand_groups, select_groups
from vllm.merlin.stand_down import stand_down
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

logger = init_logger(__name__)

LOG2E = tl.constexpr(1.4426950408889634)  # constexpr: read inside @triton.jit
LN2 = tl.constexpr(0.6931471805599453)  # constexpr: read inside @triton.jit


@triton.jit
def _decode_e4m3_stock(raw):
    bits = raw.to(tl.int32)
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    normal = (((exponent + 120) << 23) | (mantissa << 20)).to(tl.float32, bitcast=True)
    value = tl.where(exponent == 0, mantissa.to(tl.float32) / 512.0, normal)
    value = tl.where((bits & 127) == 127, float("nan"), value)
    return tl.where((bits & 128) != 0, -value, value)


# (GitHub PR #21 by brandon-nuttall) - the same
# E4M3 -> FP32 decode as _decode_e4m3_stock with the sign folded into one
# bitcast and no branch on the sign; bitwise equal on all 256 codes (the GPU
# test checks every code, NaN payloads included). Opt-in
# MERLIN_HY4_E4M3_FOLD=1 (default 0; on in the hy4flash-quad-3090 profile).
@triton.jit
def _decode_e4m3_folded(raw):
    bits = raw.to(tl.int32)
    sign = (bits & 128) << 24
    mag = bits & 127
    # mag >= 8 (exponent >= 1): shift E4M3 bias 7 -> FP32 bias 127 and fold sign into one bitcast.
    normal = (sign | ((mag << 20) + (120 << 23))).to(tl.float32, bitcast=True)
    sub_f = mag.to(tl.float32) * (1.0 / 512.0)
    sub = (sub_f.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    value = tl.where(mag < 8, sub, normal)
    return tl.where(mag == 127, (sign | 0x7FC00000).to(tl.float32, bitcast=True), value)


# The same value by way of FP16: an E4M3 code moved to the FP16 bit positions is the value
# / 256 (subnormals included), and the hardware widens FP16 to FP32. Bitwise equal to _decode_e4m3_stock on all 254 finite
# codes; the two NaN codes give +-480, and the KV encoder saturates and never writes them. The load stays one byte wide:
# Triton orders the additions of a dot product by the width of the load behind it, so a wider load gives other last bits.
@triton.jit
def _decode_e4m3_short(raw):
    t = raw.to(tl.uint16) << 7
    half = (t + (t & 0x4000)).to(tl.float16, bitcast=True)
    return half.to(tl.float32) * 256.0


def e4m3_short_enabled() -> bool:
    """MERLIN_HY4_E4M3_U16 (strict 0/1, default 0), read once at import."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered("MERLIN_HY4_E4M3_U16"))


def e4m3_fold_enabled() -> bool:
    """MERLIN_HY4_E4M3_FOLD (strict 0/1, default 0), read once at import."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered("MERLIN_HY4_E4M3_FOLD"))


# Bound once at import, before any kernel that calls it compiles; every
# @triton.jit caller (here and hy4_prefill_attn) resolves this global.
_decode_e4m3 = _decode_e4m3_folded if e4m3_fold_enabled() else _decode_e4m3_stock
if e4m3_short_enabled():
    _decode_e4m3 = _decode_e4m3_short


# (GitHub PR #40 by brandon-nuttall) -
# MERLIN_HY4_OCC_KERNELS=1: high-occupancy (4 warps, BLOCK_N=16) sparse MLA /
# SWA decode partials, balanced non-power-of-two split counts, and the
# skip-OOB persistent paged MQA scorer. Unset/0 = every split count, kernel
# variant and scorer exactly as before (the new kernel paths are constexpr
# branches the stock launches never take).
def occ_kernels_enabled() -> bool:
    """MERLIN_HY4_OCC_KERNELS (strict 0/1, default 0), read once at import."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered("MERLIN_HY4_OCC_KERNELS"))


_OCC_KERNELS = occ_kernels_enabled()


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _latent_chunk(
    rows,
    valid,
    c,
    G: tl.constexpr,
    C: tl.constexpr,
    PACKED: tl.constexpr,
    dtype: tl.constexpr,
):
    """Latent columns [G*C, G*C+C) of BLOCK_N KV rows as ``dtype``.

    Packed rows hold one FP32 scale per 128 latent columns and C == 128, so a
    chunk needs one scale per row: a [BLOCK_N] vector, never a broadcast
    [BLOCK_N, D] FP32 tile (that tile is what Triton staged in shared memory).
    """
    if PACKED:
        raw = tl.load(rows[:, None] + G * C + c[None], valid[:, None], 0)
        scale = tl.load((rows + 512).to(tl.pointer_type(tl.float32)) + G, valid, 0.0)
        return (_decode_e4m3(raw) * scale[:, None]).to(dtype)
    return tl.load(rows[:, None] + G * C + c[None], valid[:, None], 0.0).to(dtype)


@triton.jit(do_not_specialize=["Q0", "Q1", "K0", "I0", "N", "K", "H"])
def _sparse_partial(
    Q,
    KV,
    IDX,
    LENGTHS,
    PART,
    LOGS,
    SINK,
    Q0,
    Q1,
    K0,
    I0,
    N,
    K,
    H,
    D: tl.constexpr,
    R: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
    PACKED: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BALANCED: tl.constexpr = False,
):
    # The latent dimension is processed in NG chunks of C <= 128 columns (the
    # split-dim layout follows sgl-project/sglang#51159): every dot operand is at most
    # [BLOCK_N, 128], which keeps D=512 inside sm_86's 99 KiB per block.
    C: tl.constexpr = D if D < 128 else 128
    NG: tl.constexpr = D // C
    row = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * 16 + tl.arange(0, 16)
    split = tl.program_id(2)
    c = tl.arange(0, C)
    live = heads[:, None] < H
    q_row = Q + row * Q0 + heads[:, None] * Q1
    q0 = tl.load(q_row + c[None], live, 0.0)
    if NG >= 2:
        q1 = tl.load(q_row + C + c[None], live, 0.0)
    if NG >= 4:
        q2 = tl.load(q_row + 2 * C + c[None], live, 0.0)
        q3 = tl.load(q_row + 3 * C + c[None], live, 0.0)
    if R:
        r = tl.arange(0, R)
        qr = tl.load(q_row + D + r[None], live, 0.0)
    maximum = tl.full((16,), float("-inf"), tl.float32)
    denominator = tl.zeros((16,), tl.float32)
    acc0 = tl.zeros((16, C), tl.float32)
    if NG >= 2:
        acc1 = tl.zeros((16, C), tl.float32)
    if NG >= 4:
        acc2 = tl.zeros((16, C), tl.float32)
        acc3 = tl.zeros((16, C), tl.float32)
    if BALANCED:
        # A non-power-of-two SPLITS takes
        # balanced whole-tile spans (GitHub PR #40).
        tiles = tl.cdiv(K, BLOCK_N)
        base_t = tiles // SPLITS
        rem_t = tiles % SPLITS
        first_t = split * base_t + tl.minimum(split, rem_t)
        n_t = base_t + tl.where(split < rem_t, 1, 0)
        begin = first_t * BLOCK_N
        end = tl.minimum((first_t + n_t) * BLOCK_N, K)
    else:
        span = tl.cdiv(K, SPLITS)
        begin = split * span
        end = tl.minimum(begin + span, K)
    if HAS_LENGTHS:
        usable = tl.minimum(tl.maximum(tl.load(LENGTHS + row), 0), K)
        end = tl.minimum(end, usable).to(begin.dtype)
    for start in range(begin, end, BLOCK_N):
        column = start + tl.arange(0, BLOCK_N)
        index = tl.load(IDX + row * I0 + column, column < end, -1).to(tl.int64)
        valid = (column < end) & (index >= 0) & (index < N)
        rows = KV + index * K0
        k0 = _latent_chunk(rows, valid, c, 0, C, PACKED, q0.dtype)
        score = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        if NG >= 2:
            k1 = _latent_chunk(rows, valid, c, 1, C, PACKED, q0.dtype)
            score = tl.dot(q1, tl.trans(k1), score, out_dtype=tl.float32)
        if NG >= 4:
            k2 = _latent_chunk(rows, valid, c, 2, C, PACKED, q0.dtype)
            score = tl.dot(q2, tl.trans(k2), score, out_dtype=tl.float32)
            k3 = _latent_chunk(rows, valid, c, 3, C, PACKED, q0.dtype)
            score = tl.dot(q3, tl.trans(k3), score, out_dtype=tl.float32)
        if R:
            if PACKED:
                rope_ptr = (rows + 528).to(tl.pointer_type(tl.bfloat16))
                kr = tl.load(rope_ptr[:, None] + r[None], valid[:, None], 0.0)
            else:
                kr = tl.load(rows[:, None] + D + r[None], valid[:, None], 0.0)
            score = tl.dot(qr, tl.trans(kr.to(qr.dtype)), score, out_dtype=tl.float32)
        score = tl.where(valid[None], score * SCALE * LOG2E, float("-inf"))
        next_max = tl.maximum(maximum, tl.max(score, 1))
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        alpha = tl.exp2(maximum - safe_max)
        probability = tl.exp2(score - safe_max[:, None])
        weights = probability.to(q0.dtype)
        acc0 = tl.dot(weights, k0, acc0 * alpha[:, None], out_dtype=tl.float32)
        if NG >= 2:
            acc1 = tl.dot(weights, k1, acc1 * alpha[:, None], out_dtype=tl.float32)
        if NG >= 4:
            acc2 = tl.dot(weights, k2, acc2 * alpha[:, None], out_dtype=tl.float32)
            acc3 = tl.dot(weights, k3, acc3 * alpha[:, None], out_dtype=tl.float32)
        denominator = denominator * alpha + tl.sum(probability, 1)
        maximum = next_max
    safe_denominator = tl.where(denominator > 0, denominator, 1.0)
    logsum = tl.where(
        denominator > 0,
        maximum + tl.log2(safe_denominator),
        float("-inf"),
    )
    if DIRECT_OUT:
        head_live = heads < H
        if HAS_SINK:
            sink = tl.load(SINK + heads, head_live, float("-inf")) * LOG2E
        else:
            sink = tl.full((16,), float("-inf"), tl.float32)
        final_max = tl.maximum(logsum, sink)
        shift = tl.where(final_max == float("-inf"), 0.0, final_max)
        w = tl.exp2(logsum - shift)
        sink_w = tl.exp2(sink - shift)
        final_denom = w + sink_w
        safe_final_denom = tl.where(final_denom > 0, final_denom, 1.0)
        state = row * H + heads.to(tl.int64)
        out = PART + state[:, None] * D + c[None]
        tl.store(
            out,
            ((acc0 / safe_denominator[:, None]) * w[:, None])
            / safe_final_denom[:, None],
            live,
        )
        if NG >= 2:
            tl.store(
                out + C,
                ((acc1 / safe_denominator[:, None]) * w[:, None])
                / safe_final_denom[:, None],
                live,
            )
        if NG >= 4:
            tl.store(
                out + 2 * C,
                ((acc2 / safe_denominator[:, None]) * w[:, None])
                / safe_final_denom[:, None],
                live,
            )
            tl.store(
                out + 3 * C,
                ((acc3 / safe_denominator[:, None]) * w[:, None])
                / safe_final_denom[:, None],
                live,
            )
        total = tl.where(
            final_denom > 0,
            (shift + tl.log2(safe_final_denom)) * LN2,
            float("-inf"),
        )
        tl.store(LOGS + state, total, head_live)
    else:
        state = (row * H + heads.to(tl.int64)) * SPLITS + split
        out = PART + state[:, None] * D + c[None]
        tl.store(out, acc0 / safe_denominator[:, None], live)
        if NG >= 2:
            tl.store(out + C, acc1 / safe_denominator[:, None], live)
        if NG >= 4:
            tl.store(out + 2 * C, acc2 / safe_denominator[:, None], live)
            tl.store(out + 3 * C, acc3 / safe_denominator[:, None], live)
        tl.store(LOGS + state, logsum, heads < H)


@triton.jit(do_not_specialize=["H"])
def _sparse_finish(
    PART,
    LOGS,
    SINK,
    OUT,
    LSE,
    H,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    PAD_SPLITS: tl.constexpr = 0,  # (0 = SPLITS is a power of two)
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    state = row * H + head
    if PAD_SPLITS == 0:
        splits = tl.arange(0, SPLITS)
        d = tl.arange(0, D)
        logs = tl.load(LOGS + state * SPLITS + splits)
        sink = float("-inf")
        if HAS_SINK:
            sink = tl.load(SINK + head) * LOG2E
        maximum = tl.maximum(tl.max(logs, 0), sink)
        shift = tl.where(maximum == float("-inf"), 0.0, maximum)
        weights = tl.exp2(logs - shift)
        sink_weight = tl.exp2(sink - shift)
        denominator = tl.sum(weights, 0) + sink_weight
        partial = tl.load(PART + (state * SPLITS + splits[:, None]) * D + d[None])
    else:
        # Non-power-of-two SPLITS, padded and masked
        splits = tl.arange(0, PAD_SPLITS)
        valid_s = splits < SPLITS
        d = tl.arange(0, D)
        logs = tl.load(LOGS + state * SPLITS + splits, mask=valid_s, other=float("-inf"))
        sink = float("-inf")
        if HAS_SINK:
            sink = tl.load(SINK + head) * LOG2E
        maximum = tl.maximum(tl.max(logs, 0), sink)
        shift = tl.where(maximum == float("-inf"), 0.0, maximum)
        weights = tl.where(valid_s, tl.exp2(logs - shift), 0.0)
        sink_weight = tl.exp2(sink - shift)
        denominator = tl.sum(weights, 0) + sink_weight
        partial = tl.load(
            PART + (state * SPLITS + splits[:, None]) * D + d[None],
            mask=valid_s[:, None],
            other=0.0,
        )
    numerator = tl.sum(partial * weights[:, None], 0)
    safe_denominator = tl.where(denominator > 0, denominator, 1.0)
    tl.store(OUT + state * D + d, numerator / safe_denominator)
    total = tl.where(
        denominator > 0,
        (shift + tl.log2(safe_denominator)) * LN2,
        float("-inf"),
    )
    tl.store(LSE + state, total)


@triton.jit(do_not_specialize=["C0", "Q0", "PAGE", "CAPACITY"])
def _write_pool(
    CACHE,
    SLOTS,
    QUANT,
    SCALES,
    C0,
    Q0,
    PAGE,
    CAPACITY,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(SLOTS + row).to(tl.int64)
    if (slot >= 0) & (slot < CAPACITY):
        page = slot // PAGE
        offset = slot % PAGE
        d = tl.arange(0, 128)
        raw = tl.load(QUANT + row * Q0 + d)
        tl.store(CACHE + page * C0 + offset * 128 + d, raw)
        scale_ptr = (CACHE + page * C0 + PAGE * 128 + offset * 4).to(
            tl.pointer_type(tl.float32)
        )
        tl.store(scale_ptr, tl.load(SCALES + row))


@triton.jit
def _paged_mqa_tile(
    Q,
    CACHE,
    WEIGHTS,
    OWNERS,
    UPPER,
    TABLE,
    OUT,
    Q0,
    Q1,
    W0,
    C0,
    T0,
    H,
    BH: tl.constexpr,
    PAGE,
    PAGES,
    REQUESTS,
    COLUMNS,
    WIDTH,
):
    # The stock _paged_mqa body, shared by the
    # stock kernel and the tile-skipping one (same math, same bits)
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1) * 32 + tl.arange(0, 32)
    owner = tl.load(OWNERS + row).to(tl.int64)
    upper = tl.load(UPPER + row)
    column = group // PAGE
    valid = (
        (group < WIDTH)
        & (group < upper)
        & (column < COLUMNS)
        & (owner >= 0)
        & (owner < REQUESTS)
    )
    page = tl.load(TABLE + owner * T0 + column, valid, -1).to(tl.int64)
    valid = valid & (page >= 0) & (page < PAGES)
    offset = group % PAGE
    d = tl.arange(0, 128)
    heads = tl.arange(0, BH)
    query = _decode_e4m3(
        tl.load(
            Q + row * Q0 + heads[:, None] * Q1 + d[None],
            heads[:, None] < H,
            0,
        )
    ).to(tl.bfloat16)
    key = _decode_e4m3(
        tl.load(
            CACHE + page[:, None] * C0 + offset[:, None] * 128 + d[None],
            valid[:, None],
            0,
        )
    ).to(tl.bfloat16)
    scale_ptr = (CACHE + page * C0 + PAGE * 128 + offset * 4).to(
        tl.pointer_type(tl.float32)
    )
    scale = tl.load(scale_ptr, valid, 0.0)
    weights = tl.load(WEIGHTS + row * W0 + heads, heads < H, 0.0)
    dot = tl.dot(query, tl.trans(key), out_dtype=tl.float32)
    score = tl.sum(tl.maximum(dot, 0.0) * weights[:, None], 0) * scale
    score = tl.where(valid, score, float("-inf"))
    tl.store(OUT + row * WIDTH + group, score, group < WIDTH)


@triton.jit(
    do_not_specialize=[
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
def _paged_mqa(
    Q,
    CACHE,
    WEIGHTS,
    OWNERS,
    UPPER,
    TABLE,
    OUT,
    Q0,
    Q1,
    W0,
    C0,
    T0,
    H,
    BH: tl.constexpr,
    PAGE,
    PAGES,
    REQUESTS,
    COLUMNS,
    WIDTH,
):
    _paged_mqa_tile(Q, CACHE, WEIGHTS, OWNERS, UPPER, TABLE, OUT, Q0, Q1, W0, C0, T0, H, BH, PAGE, PAGES, REQUESTS, COLUMNS, WIDTH)


@triton.jit(
    do_not_specialize=[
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
def _paged_mqa_skip(
    Q,
    CACHE,
    WEIGHTS,
    OWNERS,
    UPPER,
    TABLE,
    OUT,
    Q0,
    Q1,
    W0,
    C0,
    T0,
    H,
    BH: tl.constexpr,
    PAGE,
    PAGES,
    REQUESTS,
    COLUMNS,
    WIDTH,
):
    # A tile whose first group is at or past the
    # row's bound, or whose owner row is invalid, scores -inf in the stock kernel
    # too (every column fails its valid mask): write that and skip the query
    # decode, key loads and dot. FULL graphs score max_model_len columns, so at
    # short contexts almost every tile is skipped.
    row = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * 32
    owner = tl.load(OWNERS + row).to(tl.int64)
    upper = tl.load(UPPER + row)
    if (first >= upper) | (owner < 0) | (owner >= REQUESTS) | (first // PAGE >= COLUMNS):
        group = first + tl.arange(0, 32)
        tl.store(OUT + row * WIDTH + group, float("-inf"), group < WIDTH)
    else:
        _paged_mqa_tile(Q, CACHE, WEIGHTS, OWNERS, UPPER, TABLE, OUT, Q0, Q1, W0, C0, T0, H, BH, PAGE, PAGES, REQUESTS, COLUMNS, WIDTH)



@triton.jit(
    do_not_specialize=[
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
def _paged_mqa_skip_oob(  # (GitHub PR #40)
    Q,
    CACHE,
    WEIGHTS,
    OWNERS,
    UPPER,
    TABLE,
    OUT,
    Q0,
    Q1,
    W0,
    C0,
    T0,
    H,
    BH: tl.constexpr,
    PAGE,
    PAGES,
    REQUESTS,
    COLUMNS,
    WIDTH,
):
    # Persistent grid-stride scorer for callers whose downstream top-k selector
    # masks/reads only [0, max_col): exits before Q decode when pid_g * 32 >=
    # max_col, skips OOB -inf stores, and hoists query decode once per CTA.
    row = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1)
    n_blocks = tl.num_programs(1)
    owner = tl.load(OWNERS + row).to(tl.int64)
    upper = tl.load(UPPER + row).to(tl.int64)
    max_col = tl.minimum(tl.maximum(upper, 0), WIDTH.to(tl.int64)).to(tl.int32)
    first_init = pid_g * 32
    if first_init >= max_col:
        return

    invalid_owner = (owner < 0) | (owner >= REQUESTS)
    col_off = tl.arange(0, 32)
    stride = n_blocks * 32
    if invalid_owner:
        for first in range(first_init, max_col, stride):
            group = first + col_off
            tl.store(OUT + row * WIDTH + group, float("-inf"), group < max_col)
        return

    d = tl.arange(0, 128)
    heads = tl.arange(0, BH)
    query = _decode_e4m3(
        tl.load(
            Q + row * Q0 + heads[:, None] * Q1 + d[None],
            heads[:, None] < H,
            0,
        )
    ).to(tl.bfloat16)
    weights = tl.load(WEIGHTS + row * W0 + heads, heads < H, 0.0)
    for first in range(first_init, max_col, stride):
        group = first + col_off
        column = group // PAGE
        valid = (group < max_col) & (column < COLUMNS)
        page = tl.load(TABLE + owner * T0 + column, valid, -1).to(tl.int64)
        valid = valid & (page >= 0) & (page < PAGES)
        offset = group % PAGE
        key = _decode_e4m3(
            tl.load(
                CACHE + page[:, None] * C0 + offset[:, None] * 128 + d[None],
                valid[:, None],
                0,
            )
        ).to(tl.bfloat16)
        scale_ptr = (CACHE + page * C0 + PAGE * 128 + offset * 4).to(
            tl.pointer_type(tl.float32)
        )
        scale = tl.load(scale_ptr, valid, 0.0)
        dot = tl.dot(query, tl.trans(key), out_dtype=tl.float32)
        score = tl.sum(tl.maximum(dot, 0.0) * weights[:, None], 0) * scale
        score = tl.where(valid, score, float("-inf"))
        tl.store(OUT + row * WIDTH + group, score, group < max_col)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _cuda_tensors(first, *others):
    _require(first.is_cuda and torch.version.hip is None, "requires NVIDIA CUDA")
    _require(
        torch.cuda.get_device_capability(first.device) >= (8, 0),
        "requires sm_80 or newer",
    )
    _require(all(x.device == first.device for x in others), "tensor devices differ")


def _integer_vector(x, size, name):
    _require(
        x.ndim == 1 and x.shape[0] == size and x.dtype in (torch.int32, torch.int64),
        f"{name} must be int32/int64 [{size}]",
    )


def _cache_layout(cache, width):
    _require(
        cache.ndim == 3 and cache.shape[1] > 0 and cache.shape[2] == width,
        f"cache must be [pages,page_size,{width}]",
    )
    _require(
        cache.stride(2) == 1
        and cache.stride(1) == width
        and cache.stride(0) >= cache.shape[1] * width,
        "cache rows must be contiguous and pages must not overlap",
    )
    if cache.dtype == torch.uint8:
        _require(cache.stride(0) % 4 == 0, "byte pages must be FP32 aligned")


class PartialConfig(NamedTuple):
    block_n: int
    num_warps: int
    num_stages: int
    shared: int  # bytes Triton allocated for this config
    limit: int  # the device's per-block shared-memory limit


# KV rows per iteration, preferred first. On sm_86 (101,376 B per block) with
# 128-wide latent chunks the preferred 32 needs 26,624 B (fp8_ds_mla) or
# 59,392 B (BF16/FP16 rows) at D=512; 16 is the fallback for smaller limits.
PARTIAL_BLOCK_N = (32, 16)
_partial_configs: dict[tuple, PartialConfig] = {}


def shared_memory_limit(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    properties = triton.runtime.driver.active.utils.get_device_properties(index)
    return int(properties["max_shared_mem"])


def _device_cache_index(device):
    if device.index is not None:
        return device.index
    if device.type == "cuda":
        return torch.cuda.current_device()
    return None


def partial_config_key(
    device,
    d,
    r,
    packed,
    dtype,
    *,
    direct_out: bool = False,
    part_dtype: torch.dtype = torch.float32,
    has_sink: bool = False,
    has_lengths: bool = False,
    splits: int = 1,
    hi_occ: bool = False,
) -> tuple:
    """Cache key including every _sparse_partial specialization affecting resources."""
    return (
        _device_cache_index(device),
        d,
        r,
        packed,
        dtype,
        bool(direct_out),
        part_dtype,
        bool(has_sink),
        bool(has_lengths),
        int(splits),
    ) + ((True,) if hi_occ else ())  # (off: key unchanged)


def partial_config(
    args,
    grid,
    device,
    d,
    r,
    packed,
    dtype,
    *,
    direct_out: bool = False,
    part_dtype: torch.dtype = torch.float32,
    has_sink: bool = False,
    has_lengths: bool = False,
    splits: int = 1,
    hi_occ: bool = False,
):
    """Pick the first BLOCK_N whose compiled kernel fits this device's shared memory.

    Uses Triton's own allocation (``metadata.shared`` of the warmed-up binary),
    so the check is the one the launcher enforces, not an estimate. Each kernel
    variant (direct epilogue, output dtype, sink, lengths, split count) is cached
    and checked independently so a cache hit never skips a fit check.
    """
    dev_idx = _device_cache_index(device)
    key = partial_config_key(
        device,
        d,
        r,
        packed,
        dtype,
        direct_out=direct_out,
        part_dtype=part_dtype,
        has_sink=has_sink,
        has_lengths=has_lengths,
        splits=splits,
        hi_occ=hi_occ,
    )
    config = _partial_configs.get(key)
    if config is not None:
        return config
    limit = shared_memory_limit(device)
    num_warps = 8 if d == 512 else 4
    block_candidates = PARTIAL_BLOCK_N
    extra = {}
    if hi_occ:  # 4 warps, BLOCK_N=16 (GitHub PR #40)
        num_warps, block_candidates = 4, (16,)
    if not _is_pow2(splits):  # balanced spans
        extra["BALANCED"] = True
    tried = []
    for block_n in block_candidates:
        compiled = _sparse_partial.warmup(
            *args,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=1,
            grid=grid,
            **extra,
        )
        shared = int(compiled.metadata.shared)
        tried.append(f"BLOCK_N={block_n}: {shared} B")
        if shared <= limit:
            config = PartialConfig(block_n, num_warps, 1, shared, limit)
            _partial_configs[key] = config
            # Mirror into the legacy 5-tuple slot for diagnostic callers that
            # inspect _partial_configs[(dev, d, r, packed, dtype)] directly;
            # lookups above always use the full variant key.
            if not hi_occ:
                _partial_configs[(dev_idx, d, r, packed, dtype)] = config
            return config
    raise ValueError(
        f"no sparse MLA config fits {limit} B of shared memory ({', '.join(tried)})"
    )


# sparse_mla's FP32 split partials and logs live
# in one persistent buffer per device, reserved when the attention layers are built
# (inside model load, before the KV pin is allocated), instead of a fresh
# (t, h, splits, 512) FP32 tensor per layer call: 64 MiB at a 1,024-token chunk and
# 32 heads. The memory is resident and counted at boot, so a pin that leaves too
# little room fails at start, not at a later send, and the per-call churn behind
# allocator growth is gone. Same kernels, same values (every partial is written
# before it is read); calls are serialised on one stream, so the layers share it.
_SPARSE_WORKSPACE: dict = {}
_SPARSE_OUTPUT: dict = {}


def reserve_sparse_output(device, rows: int, heads: int, dtype) -> None:
    from vllm.merlin.hy4_sparse_output import SparseOutputWorkspace

    device = torch.device(device)
    key = (device.type, device.index)
    have = _SPARSE_OUTPUT.get(key)
    if have is not None and have.output.dtype != dtype:
        raise ValueError("Hy4 sparse layers must share one output dtype")
    if have is None or have.rows < rows or have.heads < heads:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Hy4 sparse outputs must be reserved before capture")
        _SPARSE_OUTPUT[key] = SparseOutputWorkspace(
            device, max(rows, have.rows if have else 0),
            max(heads, have.heads if have else 0), dtype,
        )


def _sparse_outputs(device, t, h, d, dtype, use_reserved=True):
    have = _SPARSE_OUTPUT.get((device.type, device.index)) if use_reserved else None
    if have is not None:
        return have.views(t, h, d, dtype)
    # Standalone kernel callers that did not reserve workspace keep ownership.
    return (
        torch.empty((t, h, d), dtype=dtype, device=device),
        torch.empty((t, h), dtype=torch.float32, device=device),
    )


def reserve_sparse_workspace(device, rows: int, heads: int, latent_dim: int = 512) -> None:
    """Grow the device's sparse_mla workspace to hold ``rows`` x ``heads`` split rows
    (rows already counted with their split factor) of ``latent_dim`` FP32 values."""
    device = torch.device(device)
    key = (device.type, device.index)
    need = int(rows) * int(heads)
    have = _SPARSE_WORKSPACE.get(key)
    if have is not None and have[1].numel() >= need and have[0].numel() >= need * latent_dim:
        return
    _SPARSE_WORKSPACE[key] = (
        torch.empty((need * latent_dim,), dtype=torch.float32, device=device),
        torch.empty((need,), dtype=torch.float32, device=device),
    )


def _sparse_scratch(device, t: int, h: int, splits: int, d: int):
    """(partial, logs) views of the reserved workspace, or fresh tensors when none is
    reserved or it is too small for this call."""
    have = _SPARSE_WORKSPACE.get((device.type, device.index))
    rows = t * h * splits
    if have is not None and have[1].numel() >= rows and have[0].numel() >= rows * d:
        return (have[0][: rows * d].view(t, h, splits, d), have[1][:rows].view(t, h, splits))
    return (torch.empty((t, h, splits, d), dtype=torch.float32, device=device),
            torch.empty((t, h, splits), dtype=torch.float32, device=device))


def sparse_split_32_enabled() -> bool:
    """Strict 0/1 check for MERLIN_HY4_SPARSE_SPLIT_32 (default off)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered("MERLIN_HY4_SPARSE_SPLIT_32"))


def sparse_mla_num_splits(t: int, k: int, *, split_32: bool | None = None) -> int:
    """Default split-K factor for ``sparse_mla`` (8 for small-batch decode, else 1).

    With ``MERLIN_HY4_SPARSE_SPLIT_32=1`` (or ``split_32=True``), ``t == 32``
    (c8 K=3 spec-verify) uses 8-way split-K instead of falling back to 1 split.
    Off keeps stock ``t < 32``.
    """
    if k <= 256:
        return 1
    if t < 32:
        return 8
    if t == 32:
        enabled = sparse_split_32_enabled() if split_32 is None else bool(split_32)
        return 8 if enabled else 1
    return 1


def sparse_mla(
    q,
    kv,
    indices,
    scale,
    *,
    latent_dim=512,
    sinks=None,
    sink_owner=True,
    lengths=None,
    num_splits=None,
    split_32=None,
    output_dtype=None,
    use_reserved_output=True,
):
    """Sparse MLA over physical rows; always returns sink-inclusive natural LSE."""
    _require(q.ndim == 3 and kv.ndim == 2 and indices.ndim == 2, "invalid ranks")
    t, h, width = q.shape
    d, r = latent_dim, width - latent_dim
    _require(
        q.dtype in (torch.bfloat16, torch.float16) and h > 0,
        "queries must be BF16/FP16 with nonempty heads",
    )
    _require(d in (16, 32, 64, 128, 256, 512), "unsupported latent dimension")
    _require(r in (0, 16, 32, 64, 128), "unsupported rotary dimension")
    packed = kv.dtype == torch.uint8
    _require(
        (packed and d == 512 and r == 64 and kv.shape[1] == 656)
        or (not packed and kv.dtype == q.dtype and kv.shape[1] == width),
        "incompatible KV layout or dtype",
    )
    _require(kv.stride(1) == 1, "KV columns must be contiguous")
    if packed:
        _require(kv.stride(0) % 4 == 0, "packed rows must be FP32 aligned")
    _require(
        indices.shape[0] == t and indices.dtype in (torch.int32, torch.int64),
        "indices must be int32/int64 [T,K]",
    )
    _require(math.isfinite(scale) and scale > 0, "scale must be finite and positive")
    tensors = [kv, indices]
    if sinks is not None:
        _require(sinks.shape == (h,) and sinks.dtype == torch.float32, "invalid sinks")
        tensors.append(sinks)
        sinks = sinks.contiguous()
    if lengths is not None:
        _integer_vector(lengths, t, "lengths")
        tensors.append(lengths)
        lengths = lengths.contiguous()
    _cuda_tensors(q, *tensors)
    q = q if q.stride(-1) == 1 else q.contiguous()
    indices = indices if indices.stride(-1) == 1 else indices.contiguous()
    k = indices.shape[1]
    splits = (
        num_splits
        if num_splits is not None
        else sparse_mla_num_splits(t, k, split_32=split_32)
    )
    # Non-power-of-two counts only when the switch is enabled
    allowed = SWA_ALLOWED_SPLITS if _OCC_KERNELS else (1, 2, 4, 8)
    _require(splits in allowed, f"num_splits must be one of {allowed}")
    dtype = q.dtype if output_dtype is None else output_dtype
    _require(
        dtype in (torch.float32, torch.bfloat16, torch.float16), "invalid output dtype"
    )
    output, lse = _sparse_outputs(q.device, t, h, d, dtype, use_reserved_output)
    if not t:
        return output, lse
    direct_out = splits == 1
    has_sink = sinks is not None and sink_owner
    if direct_out:
        part_out, logs_out = output, lse
        sink_arg = sinks if sinks is not None else lse
        has_sink_partial = has_sink
    else:
        part_out, logs_out = _sparse_scratch(q.device, t, h, splits, d)
        sink_arg = logs_out
        has_sink_partial = False
    grid = (t, triton.cdiv(h, 16), splits)
    args = (
        q,
        kv,
        indices,
        lengths if lengths is not None else indices,
        part_out,
        logs_out,
        sink_arg,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        indices.stride(0),
        kv.shape[0],
        k,
        h,
        d,
        r,
        splits,
        float(scale),
        packed,
        lengths is not None,
        direct_out,
        has_sink_partial,
    )
    # (GitHub PR #40) - high-occupancy partial for
    # a packed D=512 batch of >= 12 rows whose split grid overfills one wave.
    hi_occ = (
        _OCC_KERNELS
        and not direct_out
        and packed
        and d == 512
        and h <= 16
        and t >= 12
        and t * splits > _sm_count(q.device)
    )
    balanced = {} if _is_pow2(splits) else {"BALANCED": True}
    config = partial_config(
        args,
        grid,
        q.device,
        d,
        r,
        packed,
        q.dtype,
        direct_out=direct_out,
        part_dtype=part_out.dtype,
        has_sink=has_sink_partial,
        has_lengths=lengths is not None,
        splits=splits,
        **({"hi_occ": True} if hi_occ else {}),
    )
    _sparse_partial[grid](
        *args,
        BLOCK_N=config.block_n,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        **balanced,
    )
    if not direct_out:
        pad = {} if _is_pow2(splits) else {"PAD_SPLITS": triton.next_power_of_2(splits)}
        _sparse_finish[(t, h)](
            part_out,
            logs_out,
            sinks if sinks is not None else q,
            output,
            lse,
            h,
            d,
            splits,
            has_sink,
            num_warps=4,
            **pad,
        )
    return output, lse


# ---------------------------------------------------------------------------
# A decode/spec-verify path for sparse_mla.
#
# The default kernel's decode grid is (rows, cdiv(heads, 16), 8): about 96 CTAs
# on 82 SMs, each walking a fixed 1/8 of all K index columns, -1 holes and
# non-local DCP entries included, one dependent gather per BLOCK_N. At 6 rows x
# 2,048 top-k that is latency-bound, not bandwidth-bound. This path:
#   1. compacts each row's valid indices to the front and writes its count
#      (one small kernel; the -1 holes of SWA and of the DCP filter drop out);
#   2. runs the partial over each row's *valid* entries only, split into up to
#      32 per-row spans sized to fill the SMs, with HEAD_BLOCK (16 or 32) heads
#      per CTA so one KV gather serves all heads of a row;
#   3. combines unnormalized numerators, maxima and denominators, without
#      compressing split mass through a rounded log2-LSE. Sinks and the
#      sink-inclusive natural LSE returned to DCP keep their existing meaning.
# Same rows, same softmax, same LSE contract as sparse_mla. Not bitwise with it:
# the FP32 summation order differs (split boundaries move), and the default split
# P (hi + lo) keeps more of each probability than stock's input-dtype P.
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["I0", "O0", "K", "N"])
def _compact_indices(
    IDX,
    LEN_IN,
    OUT,
    LEN_OUT,
    I0,
    O0,
    K,
    N,
    HAS_LENGTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    inside = column < K
    index = tl.load(IDX + row * I0 + column, inside, -1).to(tl.int64)
    valid = inside & (index >= 0) & (index < N)
    if HAS_LENGTHS:
        usable = tl.minimum(tl.maximum(tl.load(LEN_IN + row), 0), K)
        valid = valid & (column < usable)
    flag = valid.to(tl.int32)
    position = tl.cumsum(flag, 0) - 1
    count = tl.sum(flag, 0)
    tl.store(OUT + row * O0 + position, index.to(tl.int32), valid)
    tl.store(OUT + row * O0 + column, -1, inside & (column >= count))
    tl.store(LEN_OUT + row, count)


@triton.jit(do_not_specialize=["Q0", "Q1", "K0", "I0", "H"])
def _sparse_partial_decode(
    Q,
    KV,
    IDX,
    LENGTHS,
    PART,
    MAXS,
    SUMS,
    Q0,
    Q1,
    K0,
    I0,
    H,
    D: tl.constexpr,
    R: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
    PACKED: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    P_MODE: tl.constexpr = 2,
    BALANCED: tl.constexpr = False,
):
    C: tl.constexpr = D if D < 128 else 128
    NG: tl.constexpr = D // C
    row = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    split = tl.program_id(2)
    c = tl.arange(0, C)
    live = heads[:, None] < H
    q_row = Q + row * Q0 + heads[:, None] * Q1
    q0 = tl.load(q_row + c[None], live, 0.0)
    if NG >= 2:
        q1 = tl.load(q_row + C + c[None], live, 0.0)
    if NG >= 4:
        q2 = tl.load(q_row + 2 * C + c[None], live, 0.0)
        q3 = tl.load(q_row + 3 * C + c[None], live, 0.0)
    if R:
        r = tl.arange(0, R)
        qr = tl.load(q_row + D + r[None], live, 0.0)
    maximum = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
    denominator = tl.zeros((HEAD_BLOCK,), tl.float32)
    acc0 = tl.zeros((HEAD_BLOCK, C), tl.float32)
    if NG >= 2:
        acc1 = tl.zeros((HEAD_BLOCK, C), tl.float32)
    if NG >= 4:
        acc2 = tl.zeros((HEAD_BLOCK, C), tl.float32)
        acc3 = tl.zeros((HEAD_BLOCK, C), tl.float32)
    # The row's compacted valid entries, split into SPLITS spans of whole tiles.
    if BALANCED:
        # A non-power-of-two SPLITS takes
        # balanced whole-tile spans (GitHub PR #40).
        usable = tl.maximum(tl.load(LENGTHS + row), 0)
        tiles = tl.cdiv(usable, BLOCK_N)
        base_t = tiles // SPLITS
        rem_t = tiles % SPLITS
        first_t = split * base_t + tl.minimum(split, rem_t)
        n_t = base_t + (split < rem_t).to(tl.int32)
        begin = first_t * BLOCK_N
        end = tl.minimum((first_t + n_t) * BLOCK_N, usable)
    else:
        usable = tl.load(LENGTHS + row)
        span = tl.cdiv(tl.cdiv(usable, SPLITS), BLOCK_N) * BLOCK_N
        begin = split * span
        end = tl.minimum(begin + span, usable)
    for start in range(begin, end, BLOCK_N):
        column = start + tl.arange(0, BLOCK_N)
        index = tl.load(IDX + row * I0 + column, column < end, -1).to(tl.int64)
        valid = (column < end) & (index >= 0)
        rows = KV + index * K0
        k0 = _latent_chunk(rows, valid, c, 0, C, PACKED, q0.dtype)
        score = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        if NG >= 2:
            k1 = _latent_chunk(rows, valid, c, 1, C, PACKED, q0.dtype)
            score = tl.dot(q1, tl.trans(k1), score, out_dtype=tl.float32)
        if NG >= 4:
            k2 = _latent_chunk(rows, valid, c, 2, C, PACKED, q0.dtype)
            score = tl.dot(q2, tl.trans(k2), score, out_dtype=tl.float32)
            k3 = _latent_chunk(rows, valid, c, 3, C, PACKED, q0.dtype)
            score = tl.dot(q3, tl.trans(k3), score, out_dtype=tl.float32)
        if R:
            if PACKED:
                rope_ptr = (rows + 528).to(tl.pointer_type(tl.bfloat16))
                kr = tl.load(rope_ptr[:, None] + r[None], valid[:, None], 0.0)
            else:
                kr = tl.load(rows[:, None] + D + r[None], valid[:, None], 0.0)
            score = tl.dot(qr, tl.trans(kr.to(qr.dtype)), score, out_dtype=tl.float32)
        score = tl.where(valid[None], score * SCALE * LOG2E, float("-inf"))
        next_max = tl.maximum(maximum, tl.max(score, 1))
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        alpha = tl.exp2(maximum - safe_max)
        probability = tl.exp2(score - safe_max[:, None])
        if P_MODE == 2:
            # Split P: P = hi + lo
            # with hi = P rounded to the V dtype and lo = (P - hi) rounded
            # (P - hi is exact in FP32), so P keeps about 16 mantissa bits; both
            # halves go through tensor-core dots with FP32 accumulation. V is
            # exact in its dtype (the e4m3 x 2^n latent is exact in BF16).
            hi = probability.to(q0.dtype)
            lo = (probability - hi.to(tl.float32)).to(q0.dtype)
            acc0 = tl.dot(hi, k0, acc0 * alpha[:, None], out_dtype=tl.float32)
            acc0 = tl.dot(lo, k0, acc0, out_dtype=tl.float32)
            if NG >= 2:
                acc1 = tl.dot(hi, k1, acc1 * alpha[:, None], out_dtype=tl.float32)
                acc1 = tl.dot(lo, k1, acc1, out_dtype=tl.float32)
            if NG >= 4:
                acc2 = tl.dot(hi, k2, acc2 * alpha[:, None], out_dtype=tl.float32)
                acc2 = tl.dot(lo, k2, acc2, out_dtype=tl.float32)
                acc3 = tl.dot(hi, k3, acc3 * alpha[:, None], out_dtype=tl.float32)
                acc3 = tl.dot(lo, k3, acc3, out_dtype=tl.float32)
        elif P_MODE == 1:
            # The "ieee" fallback: P x V as an
            # FP32 FMA dot (never TF32); V upcast in registers. Head block 16
            # only.
            acc0 = tl.dot(probability, k0.to(tl.float32), acc0 * alpha[:, None],
                          input_precision="ieee", out_dtype=tl.float32)
            if NG >= 2:
                acc1 = tl.dot(probability, k1.to(tl.float32), acc1 * alpha[:, None],
                              input_precision="ieee", out_dtype=tl.float32)
            if NG >= 4:
                acc2 = tl.dot(probability, k2.to(tl.float32), acc2 * alpha[:, None],
                              input_precision="ieee", out_dtype=tl.float32)
                acc3 = tl.dot(probability, k3.to(tl.float32), acc3 * alpha[:, None],
                              input_precision="ieee", out_dtype=tl.float32)
        else:  # the stock kernel's input-dtype P (the bench's comparison arm only)
            weights = probability.to(q0.dtype)
            acc0 = tl.dot(weights, k0, acc0 * alpha[:, None], out_dtype=tl.float32)
            if NG >= 2:
                acc1 = tl.dot(weights, k1, acc1 * alpha[:, None], out_dtype=tl.float32)
            if NG >= 4:
                acc2 = tl.dot(weights, k2, acc2 * alpha[:, None], out_dtype=tl.float32)
                acc3 = tl.dot(weights, k3, acc3 * alpha[:, None], out_dtype=tl.float32)
        denominator = denominator * alpha + tl.sum(probability, 1)
        maximum = next_max
    # Retain linear mass until the final merge.
    # log2(denominator) + maximum loses mass bits when maximum is large.
    state = (row * H + heads.to(tl.int64)) * SPLITS + split
    out = PART + state[:, None] * D + c[None]
    tl.store(out, acc0, live)
    if NG >= 2:
        tl.store(out + C, acc1, live)
    if NG >= 4:
        tl.store(out + 2 * C, acc2, live)
        tl.store(out + 3 * C, acc3, live)
    tl.store(MAXS + state, maximum, heads < H)
    tl.store(SUMS + state, denominator, heads < H)


@triton.jit(do_not_specialize=["H"])
def _sparse_finish_decode(
    PART,
    MAXS,
    SUMS,
    SINK,
    OUT,
    LSE,
    H,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    PAD_SPLITS: tl.constexpr = 0,  # (0 = SPLITS is a power of two)
):
    # PART is an unnormalized numerator.
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    state = row * H + head
    if PAD_SPLITS == 0:
        splits = tl.arange(0, SPLITS)
        d = tl.arange(0, D)
        maxima = tl.load(MAXS + state * SPLITS + splits)
        sums = tl.load(SUMS + state * SPLITS + splits)
        sink = float("-inf")
        if HAS_SINK:
            sink = tl.load(SINK + head) * LOG2E
        maximum = tl.maximum(tl.max(maxima, 0), sink)
        shift = tl.where(maximum == float("-inf"), 0.0, maximum)
        weights = tl.exp2(maxima - shift)
        denominator = tl.sum(sums * weights, 0) + tl.exp2(sink - shift)
        partial = tl.load(PART + (state * SPLITS + splits[:, None]) * D + d[None])
    else:
        # Non-power-of-two SPLITS, padded and masked
        splits = tl.arange(0, PAD_SPLITS)
        valid_s = splits < SPLITS
        d = tl.arange(0, D)
        maxima = tl.load(MAXS + state * SPLITS + splits, mask=valid_s, other=float("-inf"))
        sums = tl.load(SUMS + state * SPLITS + splits, mask=valid_s, other=0.0)
        sink = float("-inf")
        if HAS_SINK:
            sink = tl.load(SINK + head) * LOG2E
        maximum = tl.maximum(tl.max(maxima, 0), sink)
        shift = tl.where(maximum == float("-inf"), 0.0, maximum)
        weights = tl.where(valid_s, tl.exp2(maxima - shift), 0.0)
        denominator = tl.sum(sums * weights, 0) + tl.exp2(sink - shift)
        partial = tl.load(
            PART + (state * SPLITS + splits[:, None]) * D + d[None],
            mask=valid_s[:, None],
            other=0.0,
        )
    numerator = tl.sum(partial * weights[:, None], 0)
    safe_denominator = tl.where(denominator > 0, denominator, 1.0)
    tl.store(OUT + state * D + d, numerator / safe_denominator)
    total = tl.where(
        denominator > 0,
        (shift + tl.log2(safe_denominator)) * LN2,
        float("-inf"),
    )
    tl.store(LSE + state, total)


DECODE_SPLITS = (1, 2, 4, 8, 16, 32)
# (GitHub PR #40) - the split counts allowed with
# MERLIN_HY4_OCC_KERNELS=1 (non-powers of two take balanced whole-tile spans).
OCC_DECODE_SPLITS = (1, 2, 3, 4, 5, 6, 8, 10, 16, 20, 32)
SWA_ALLOWED_SPLITS = (1, 2, 3, 4, 5, 6, 8)
# P x V precision modes
P_MODES = {"input": 0, "ieee": 1, "split": 2}
DECODE_MAX_ROWS = 64  # the decode path serves decode and spec-verify batches
_decode_configs: dict[tuple, PartialConfig] = {}
_sm_counts: dict[int, int] = {}


def decode_splits(
    rows: int,
    head_groups: int,
    k: int,
    sms: int,
    block_n: int = 32,
    *,
    one_wave: bool = False,
    hi_occ: bool = False,
    occ: bool | None = None,
) -> int:
    """Splits per row: the smallest power of two giving at least 4 CTAs per SM,
    capped at 32 and at one tile of top-k columns per split.

    ``one_wave`` (MERLIN_HY4_SPARSE_DECODE_GRAPHS; GitHub PR #21 by
    brandon-nuttall): the largest power of two not exceeding one SM wave
    (``ctas * splits <= sms``), floored at 2 when ``tiles >= 2`` and capped at
    32 and at top-k tiles per split.

    ``occ`` (MERLIN_HY4_OCC_KERNELS, default the import-time switch;
    GitHub PR #40 by brandon-nuttall): ``hi_occ`` fills up to 2x SM with the 4-warp
    BLOCK_N=16 partial, and ``one_wave`` takes balanced non-power-of-two counts
    at ``rows >= 12``. Off: the power-of-two schedules above, unchanged."""
    ctas = max(rows * head_groups, 1)
    tiles = max(-(-k // block_n), 1)
    if _OCC_KERNELS if occ is None else occ:
        if hi_occ:
            if tiles < 2:
                return 1
            want = 2
            for sp in (2, 3, 4, 5, 6, 8, 10, 16, 20, 32):
                if sp > tiles:
                    break
                if ctas * sp <= 2 * sms:
                    want = sp
            return want
        if one_wave:
            if tiles < 2:
                return 1
            candidates = (2, 3, 4, 5, 6, 8) if rows >= 12 else (2, 4, 8, 16, 32)
            want = 2
            for sp in candidates:
                if sp > tiles:
                    break
                if ctas * sp <= sms:
                    want = sp
            return want
    if one_wave:
        want = 2 if tiles >= 2 else 1
        while want < 32 and ctas * want * 2 <= sms:
            want *= 2
    else:
        want = 1
        while want < 32 and ctas * want < 4 * sms:
            want *= 2
    while want > 1 and want > tiles:
        want //= 2
    return want


def swa_decode_splits(
    rows: int, head_groups: int, k: int, sms: int, *, occ: bool | None = None
) -> int | None:
    """Split count in ``(1, 2, 4, 8)`` for dense SWA decode on ``sparse_mla``.

    Picks the largest power of two <= 8 keeping ``rows * head_groups * splits <= sms``
    and ``rows * splits <= 248`` (the reserved sparse workspace floor), with a
    4-split fallback when ``rows * head_groups < 0.75 * sms`` to avoid underfilled
    waves (e.g. ``t=48``). Avoids both >1-wave tail latency at ``t=12/16`` and the
    ``splits=1`` cliff at ``t=32``.
    """
    if k <= 256:
        return None
    ctas = max(rows * head_groups, 1)
    # (GitHub PR #40) - one group, >= 12 rows:
    # target 2x SM with balanced counts inside the 248-row workspace floor.
    if (_OCC_KERNELS if occ is None else occ) and rows >= 12 and head_groups == 1:
        want = 1
        for sp in SWA_ALLOWED_SPLITS:
            if ctas * sp <= 2 * sms and rows * sp <= 248:
                want = sp
        return want
    want = 1
    while want < 8 and ctas * want * 2 <= sms and rows * want * 2 <= 248:
        want *= 2
    if want == 1 and ctas * 4 < 3 * sms and rows * 4 <= 248:
        want = 4
    return want


def decode_head_block(h: int, requested: int | None = None) -> int:
    """16 or 32 heads per CTA (32 = one gather serves all DCP-gathered heads)."""
    block = requested if requested is not None else (32 if h >= 32 else 16)
    if block not in (16, 32):
        raise ValueError(f"head block must be 16 or 32 (got {block})")
    return block


def _sm_count(device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _sm_counts:
        _sm_counts[index] = torch.cuda.get_device_properties(index).multi_processor_count
    return _sm_counts[index]


def _decode_config(args, grid, device, d, r, packed, dtype, head_block, p_mode=2,
                   hi_occ=False, balanced=False):
    key = (device.index, d, r, packed, dtype, head_block, p_mode)
    if hi_occ or balanced:  # (off: key unchanged)
        key += (bool(hi_occ), bool(balanced))
    config = _decode_configs.get(key)
    if config is not None:
        return config
    limit = shared_memory_limit(device)
    num_warps = 8 if d == 512 else 4
    block_candidates = PARTIAL_BLOCK_N
    extra = {"BALANCED": True} if balanced else {}
    if hi_occ:  # 4 warps, BLOCK_N=16 (GitHub PR #40)
        num_warps, block_candidates = 4, (16,)
    tried = []
    for block_n in block_candidates:
        compiled = _sparse_partial_decode.warmup(
            *args,
            HEAD_BLOCK=head_block,
            BLOCK_N=block_n,
            P_MODE=p_mode,
            num_warps=num_warps,
            num_stages=1,
            grid=grid,
            **extra,
        )
        shared = int(compiled.metadata.shared)
        tried.append(f"BLOCK_N={block_n}: {shared} B")
        if shared <= limit:
            config = PartialConfig(block_n, num_warps, 1, shared, limit)
            _decode_configs[key] = config
            return config
    raise ValueError(
        f"no sparse MLA decode config fits {limit} B of shared memory ({', '.join(tried)})"
    )


def sparse_mla_decode(
    q,
    kv,
    indices,
    scale,
    *,
    latent_dim=512,
    sinks=None,
    sink_owner=True,
    lengths=None,
    num_splits=None,
    head_block=None,
    output_dtype=None,
    fp32_p=True,
    p_mode=None,
    use_reserved_output=True,
    one_wave=False,
):
    """sparse_mla for decode/spec-verify batches (rows <= DECODE_MAX_ROWS):
    the same inputs, outputs and sink-inclusive natural LSE.

    P x V precision: ``p_mode`` "split" (the default and the
    engine's path: P = hi + lo in the V dtype, two tensor-core dots, FP32
    accumulation), "ieee" (an FP32 FMA dot; always head block 16) or "input"
    (the stock kernel's input-dtype P, the bench's comparison arm only).
    ``fp32_p=False`` is "input"."""
    _require(q.ndim == 3 and kv.ndim == 2 and indices.ndim == 2, "invalid ranks")
    t, h, width = q.shape
    d, r = latent_dim, width - latent_dim
    _require(
        q.dtype in (torch.bfloat16, torch.float16) and h > 0,
        "queries must be BF16/FP16 with nonempty heads",
    )
    _require(d in (16, 32, 64, 128, 256, 512), "unsupported latent dimension")
    _require(r in (0, 16, 32, 64, 128), "unsupported rotary dimension")
    packed = kv.dtype == torch.uint8
    _require(
        (packed and d == 512 and r == 64 and kv.shape[1] == 656)
        or (not packed and kv.dtype == q.dtype and kv.shape[1] == width),
        "incompatible KV layout or dtype",
    )
    _require(kv.stride(1) == 1, "KV columns must be contiguous")
    if packed:
        _require(kv.stride(0) % 4 == 0, "packed rows must be FP32 aligned")
    _require(
        indices.shape[0] == t and indices.dtype in (torch.int32, torch.int64),
        "indices must be int32/int64 [T,K]",
    )
    _require(math.isfinite(scale) and scale > 0, "scale must be finite and positive")
    _require(t <= DECODE_MAX_ROWS, f"the decode path takes at most {DECODE_MAX_ROWS} rows")
    tensors = [kv, indices]
    if sinks is not None:
        _require(sinks.shape == (h,) and sinks.dtype == torch.float32, "invalid sinks")
        tensors.append(sinks)
        sinks = sinks.contiguous()
    if lengths is not None:
        _integer_vector(lengths, t, "lengths")
        tensors.append(lengths)
        lengths = lengths.contiguous()
    _cuda_tensors(q, *tensors)
    q = q if q.stride(-1) == 1 else q.contiguous()
    indices = indices if indices.stride(-1) == 1 else indices.contiguous()
    k = indices.shape[1]
    dtype = q.dtype if output_dtype is None else output_dtype
    _require(
        dtype in (torch.float32, torch.bfloat16, torch.float16), "invalid output dtype"
    )
    output, lse = _sparse_outputs(q.device, t, h, d, dtype, use_reserved_output)
    if not t:
        return output, lse
    mode = p_mode if p_mode is not None else ("split" if fp32_p else "input")
    _require(mode in P_MODES, f"p_mode must be one of {sorted(P_MODES)}")
    if mode == "ieee":
        head_block = 16  # the FP32 FMA dot falls off a cliff at 32 heads (sm_86)
    head_block = decode_head_block(h, head_block)
    groups = triton.cdiv(h, head_block)
    # (GitHub PR #40) - 4-warp BLOCK_N=16 partial
    # and balanced split counts; off: the stock schedule and kernel variants.
    hi_occ = (_OCC_KERNELS and head_block == 16 and d == 512 and packed and t >= 8
              and mode in ("input", "split"))
    splits = (
        num_splits
        if num_splits is not None
        else decode_splits(t, groups, k, _sm_count(q.device),
                           block_n=16 if hi_occ else 32, one_wave=one_wave,
                           hi_occ=hi_occ)
    )
    allowed = OCC_DECODE_SPLITS if _OCC_KERNELS else DECODE_SPLITS
    _require(splits in allowed, f"num_splits must be one of {allowed}")
    balanced = not _is_pow2(splits)
    compact = torch.empty((t, max(k, 1)), dtype=torch.int32, device=q.device)
    counts = torch.empty((t,), dtype=torch.int32, device=q.device)
    _compact_indices[(t,)](
        indices,
        lengths if lengths is not None else indices,
        compact,
        counts,
        indices.stride(0),
        compact.stride(0),
        k,
        kv.shape[0],
        lengths is not None,
        BLOCK=triton.next_power_of_2(max(k, 1)),
        num_warps=4,
    )
    partial = torch.empty((t, h, splits, d), dtype=torch.float32, device=q.device)
    maxima = torch.empty((t, h, splits), dtype=torch.float32, device=q.device)
    sums = torch.empty_like(maxima)
    grid = (t, groups, splits)
    args = (
        q,
        kv,
        compact,
        counts,
        partial,
        maxima,
        sums,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        compact.stride(0),
        h,
        d,
        r,
        splits,
        float(scale),
        packed,
    )
    config = _decode_config(args, grid, q.device, d, r, packed, q.dtype, head_block,
                            P_MODES[mode], hi_occ=hi_occ, balanced=balanced)
    _sparse_partial_decode[grid](
        *args,
        HEAD_BLOCK=head_block,
        BLOCK_N=config.block_n,
        P_MODE=P_MODES[mode],
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        **({"BALANCED": True} if balanced else {}),
    )
    _sparse_finish_decode[(t, h)](
        partial,
        maxima,
        sums,
        sinks if sinks is not None else q,
        output,
        lse,
        h,
        d,
        splits,
        sinks is not None and sink_owner,
        num_warps=8 if triton.next_power_of_2(splits) >= 16 else 4,
        # Padded, masked combine for 3/5/6/10/20
        **({"PAD_SPLITS": triton.next_power_of_2(splits)} if balanced else {}),
    )
    return output, lse


# ---------------------------------------------------------------------------
# Fast SM80+ prefill paths for SWA (block-tiled KV reuse) and Sparse MLA
# (compacted valid indices + single-pass fused finish). Same mathematical
# contract and sink-inclusive natural LSE as sparse_mla.
# ---------------------------------------------------------------------------


_swa_prefill_configs: dict[tuple, tuple[int, PartialConfig, PartialConfig]] = {}
_sparse_prefill_configs: dict[tuple, tuple[int, PartialConfig]] = {}


@triton.jit
def _finalize_and_store_mla(
    SINK,
    OUT,
    LSE,
    rows,
    heads,
    live,
    c,
    H,
    D: tl.constexpr,
    C: tl.constexpr,
    M: tl.constexpr,
    HAS_SINK: tl.constexpr,
    maximum,
    denominator,
    acc0,
    acc1,
    acc2,
    acc3,
):
    if HAS_SINK:
        sink = tl.load(SINK + heads, heads < H, float("-inf")) * LOG2E
        next_max = tl.maximum(maximum, sink)
        shift = tl.where(next_max == float("-inf"), 0.0, next_max)
        w_m = tl.exp2(maximum - shift)
        denominator = denominator * w_m + tl.exp2(sink - shift)
    else:
        w_m = tl.full((M,), 1.0, tl.float32)
        shift = tl.where(maximum == float("-inf"), 0.0, maximum)
    safe_den = tl.where(denominator > 0, denominator, 1.0)
    scale_out = w_m / safe_den
    state = rows.to(tl.int64) * H + heads.to(tl.int64)
    out = OUT + state[:, None] * D + c[None]
    tl.store(out, (acc0 * scale_out[:, None]).to(OUT.dtype.element_ty), live[:, None])
    tl.store(out + C, (acc1 * scale_out[:, None]).to(OUT.dtype.element_ty), live[:, None])
    tl.store(out + 2 * C, (acc2 * scale_out[:, None]).to(OUT.dtype.element_ty), live[:, None])
    tl.store(out + 3 * C, (acc3 * scale_out[:, None]).to(OUT.dtype.element_ty), live[:, None])
    total = tl.where(denominator > 0, (shift + tl.log2(safe_den)) * LN2, float("-inf"))
    tl.store(LSE + state, total, live)


@triton.jit(
    do_not_specialize=["T", "I0", "S0", "NUM_BLOCKS", "N_ROWS"]
)
def _swa_check_shift(
    IDX,
    SLOTS,
    IS_SHIFTED,
    T,
    I0,
    S0,
    NUM_BLOCKS,
    N_ROWS,
    W: tl.constexpr,
    BQ: tl.constexpr,
):
    b = tl.program_id(0)
    if b >= NUM_BLOCKS:
        return
    r0 = b * BQ
    n = tl.minimum(BQ, T - r0)
    if n <= 0:
        tl.store(IS_SHIFTED + b, 0)
        return

    cols_w = tl.arange(0, W)
    raw0 = tl.load(IDX + r0.to(tl.int64) * I0 + cols_w).to(tl.int64)
    norm0 = tl.where((raw0 >= 0) & (raw0 < N_ROWS), raw0, -1).to(tl.int32)
    tl.store(SLOTS + b.to(tl.int64) * S0 + cols_w, norm0)

    ok = 1
    cmp_mask = cols_w < (W - 1)
    for i in range(1, BQ):
        if i < n:
            cur = tl.load(IDX + (r0 + i).to(tl.int64) * I0 + cols_w).to(tl.int64)
            prev_shift = tl.load(
                IDX + (r0 + i - 1).to(tl.int64) * I0 + (cols_w + 1),
                cmp_mask,
                0,
            ).to(tl.int64)
            eq = tl.where(cmp_mask, cur == prev_shift, True)
            ok = ok & tl.min(eq.to(tl.int32), 0)
            raw_new = tl.load(IDX + (r0 + i).to(tl.int64) * I0 + (W - 1)).to(tl.int64)
            norm_new = tl.where((raw_new >= 0) & (raw_new < N_ROWS), raw_new, -1).to(tl.int32)
            tl.store(SLOTS + b.to(tl.int64) * S0 + (W - 1 + i), norm_new)
        else:
            tl.store(SLOTS + b.to(tl.int64) * S0 + (W - 1 + i), -1)

    tl.store(IS_SHIFTED + b, ok)


@triton.jit(
    do_not_specialize=["T", "Q0", "Q1", "K0", "S0", "N", "H"]
)
def _swa_prefill_tiled(
    Q,
    KV,
    SLOTS,
    IS_SHIFTED,
    SINK,
    OUT,
    LSE,
    T,
    Q0,
    Q1,
    K0,
    S0,
    N,
    H,
    D: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    BQ: tl.constexpr,
    BN: tl.constexpr,
    HB: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """CTA computes BQ query rows x HB heads reusing shared shifted KV window tiles."""
    b = tl.program_id(0)
    if tl.load(IS_SHIFTED + b) == 0:
        return

    C: tl.constexpr = 128
    M_TILE: tl.constexpr = BQ * HB
    hb = tl.program_id(1)
    r0 = b * BQ
    i_idx = tl.arange(0, M_TILE) // HB
    h_idx = hb * HB + (tl.arange(0, M_TILE) % HB)
    row_g = r0 + i_idx
    q_live = (row_g < T) & (h_idx < H)
    c = tl.arange(0, C)

    q_ptrs = Q + row_g.to(tl.int64)[:, None] * Q0 + h_idx.to(tl.int64)[:, None] * Q1
    q0 = tl.load(q_ptrs + c[None], q_live[:, None], 0.0)
    q1 = tl.load(q_ptrs + C + c[None], q_live[:, None], 0.0)
    q2 = tl.load(q_ptrs + 2 * C + c[None], q_live[:, None], 0.0)
    q3 = tl.load(q_ptrs + 3 * C + c[None], q_live[:, None], 0.0)
    r = tl.arange(0, R)
    qr = tl.load(q_ptrs + D + r[None], q_live[:, None], 0.0)

    maximum = tl.full((M_TILE,), float("-inf"), tl.float32)
    denominator = tl.zeros((M_TILE,), tl.float32)
    acc0 = tl.zeros((M_TILE, C), tl.float32)
    acc1 = tl.zeros((M_TILE, C), tl.float32)
    acc2 = tl.zeros((M_TILE, C), tl.float32)
    acc3 = tl.zeros((M_TILE, C), tl.float32)

    U_TOT: tl.constexpr = W + BQ - 1
    for u0 in range(0, U_TOT, BN):
        u = u0 + tl.arange(0, BN)
        in_u = u < U_TOT
        index = tl.load(SLOTS + b.to(tl.int64) * S0 + u, in_u, -1).to(tl.int64)
        slot_valid = in_u & (index >= 0) & (index < N)
        kv_rows = KV + index * K0
        k0 = _latent_chunk(kv_rows, slot_valid, c, 0, C, True, q0.dtype)
        score = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        k1 = _latent_chunk(kv_rows, slot_valid, c, 1, C, True, q0.dtype)
        score = tl.dot(q1, tl.trans(k1), score, out_dtype=tl.float32)
        k2 = _latent_chunk(kv_rows, slot_valid, c, 2, C, True, q0.dtype)
        score = tl.dot(q2, tl.trans(k2), score, out_dtype=tl.float32)
        k3 = _latent_chunk(kv_rows, slot_valid, c, 3, C, True, q0.dtype)
        score = tl.dot(q3, tl.trans(k3), score, out_dtype=tl.float32)
        rope_ptr = (kv_rows + 528).to(tl.pointer_type(tl.bfloat16))
        kr = tl.load(rope_ptr[:, None] + r[None], slot_valid[:, None], 0.0)
        score = tl.dot(qr, tl.trans(kr.to(qr.dtype)), score, out_dtype=tl.float32)

        mask = (
            slot_valid[None, :]
            & (u[None, :] >= i_idx[:, None])
            & (u[None, :] < (i_idx[:, None] + W))
            & q_live[:, None]
        )
        score = tl.where(mask, score * SCALE * LOG2E, float("-inf"))
        next_max = tl.maximum(maximum, tl.max(score, 1))
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        alpha = tl.exp2(maximum - safe_max)
        probability = tl.exp2(score - safe_max[:, None])
        weights = probability.to(q0.dtype)
        acc0 = tl.dot(weights, k0, acc0 * alpha[:, None], out_dtype=tl.float32)
        acc1 = tl.dot(weights, k1, acc1 * alpha[:, None], out_dtype=tl.float32)
        acc2 = tl.dot(weights, k2, acc2 * alpha[:, None], out_dtype=tl.float32)
        acc3 = tl.dot(weights, k3, acc3 * alpha[:, None], out_dtype=tl.float32)
        denominator = denominator * alpha + tl.sum(probability, 1)
        maximum = next_max

    _finalize_and_store_mla(
        SINK, OUT, LSE, row_g, h_idx, q_live, c, H, D, C, M_TILE, HAS_SINK,
        maximum, denominator, acc0, acc1, acc2, acc3,
    )


@triton.jit(
    do_not_specialize=["T", "Q0", "Q1", "K0", "I0", "N", "H"]
)
def _swa_boundary_rows(
    Q,
    KV,
    IDX,
    IS_SHIFTED,
    SINK,
    OUT,
    LSE,
    T,
    Q0,
    Q1,
    K0,
    I0,
    N,
    H,
    D: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    BQ: tl.constexpr,
    BN: tl.constexpr,
    HB: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Per-row fallback for SWA seam blocks where IS_SHIFTED[b] == 0."""
    b = tl.program_id(0)
    if tl.load(IS_SHIFTED + b) != 0:
        return

    C: tl.constexpr = 128
    hb = tl.program_id(1)
    r0 = b * BQ
    heads = hb * HB + tl.arange(0, HB)
    hlive = heads < H
    c = tl.arange(0, C)
    r = tl.arange(0, R)

    for i in range(0, BQ):
        rq = r0 + i
        if rq < T:
            qrow = Q + rq.to(tl.int64) * Q0 + heads.to(tl.int64)[:, None] * Q1
            q0 = tl.load(qrow + c[None], hlive[:, None], 0.0)
            q1 = tl.load(qrow + C + c[None], hlive[:, None], 0.0)
            q2 = tl.load(qrow + 2 * C + c[None], hlive[:, None], 0.0)
            q3 = tl.load(qrow + 3 * C + c[None], hlive[:, None], 0.0)
            qr = tl.load(qrow + D + r[None], hlive[:, None], 0.0)
            maximum = tl.full((HB,), float("-inf"), tl.float32)
            denominator = tl.zeros((HB,), tl.float32)
            acc0 = tl.zeros((HB, C), tl.float32)
            acc1 = tl.zeros((HB, C), tl.float32)
            acc2 = tl.zeros((HB, C), tl.float32)
            acc3 = tl.zeros((HB, C), tl.float32)
            for start in range(0, W, BN):
                col = start + tl.arange(0, BN)
                idx = tl.load(IDX + rq.to(tl.int64) * I0 + col, col < W, -1).to(tl.int64)
                val = (col < W) & (idx >= 0) & (idx < N)
                kvr = KV + idx * K0
                k0 = _latent_chunk(kvr, val, c, 0, C, True, q0.dtype)
                sc = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
                k1 = _latent_chunk(kvr, val, c, 1, C, True, q0.dtype)
                sc = tl.dot(q1, tl.trans(k1), sc, out_dtype=tl.float32)
                k2 = _latent_chunk(kvr, val, c, 2, C, True, q0.dtype)
                sc = tl.dot(q2, tl.trans(k2), sc, out_dtype=tl.float32)
                k3 = _latent_chunk(kvr, val, c, 3, C, True, q0.dtype)
                sc = tl.dot(q3, tl.trans(k3), sc, out_dtype=tl.float32)
                rptr = (kvr + 528).to(tl.pointer_type(tl.bfloat16))
                kr = tl.load(rptr[:, None] + r[None], val[:, None], 0.0)
                sc = tl.dot(qr, tl.trans(kr.to(qr.dtype)), sc, out_dtype=tl.float32)
                sc = tl.where(val[None, :], sc * SCALE * LOG2E, float("-inf"))
                nmax = tl.maximum(maximum, tl.max(sc, 1))
                smax = tl.where(nmax == float("-inf"), 0.0, nmax)
                al = tl.exp2(maximum - smax)
                pr = tl.exp2(sc - smax[:, None])
                wt = pr.to(q0.dtype)
                acc0 = tl.dot(wt, k0, acc0 * al[:, None], out_dtype=tl.float32)
                acc1 = tl.dot(wt, k1, acc1 * al[:, None], out_dtype=tl.float32)
                acc2 = tl.dot(wt, k2, acc2 * al[:, None], out_dtype=tl.float32)
                acc3 = tl.dot(wt, k3, acc3 * al[:, None], out_dtype=tl.float32)
                denominator = denominator * al + tl.sum(pr, 1)
                maximum = nmax
            _finalize_and_store_mla(
                SINK, OUT, LSE, rq, heads, hlive, c, H, D, C, HB, HAS_SINK,
                maximum, denominator, acc0, acc1, acc2, acc3,
            )


@triton.jit(
    do_not_specialize=["Q0", "Q1", "K0", "I0", "H"]
)
def _sparse_prefill_fused(
    Q,
    KV,
    IDX,
    LENGTHS,
    SINK,
    OUT,
    LSE,
    Q0,
    Q1,
    K0,
    I0,
    H,
    D: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """Single-pass Sparse MLA prefill over compacted indices with fused sink/normalize."""
    C: tl.constexpr = 128
    row = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    c = tl.arange(0, C)
    live = heads < H
    q_row = Q + row * Q0 + heads.to(tl.int64)[:, None] * Q1
    q0 = tl.load(q_row + c[None], live[:, None], 0.0)
    q1 = tl.load(q_row + C + c[None], live[:, None], 0.0)
    q2 = tl.load(q_row + 2 * C + c[None], live[:, None], 0.0)
    q3 = tl.load(q_row + 3 * C + c[None], live[:, None], 0.0)
    r = tl.arange(0, R)
    qr = tl.load(q_row + D + r[None], live[:, None], 0.0)

    maximum = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
    denominator = tl.zeros((HEAD_BLOCK,), tl.float32)
    acc0 = tl.zeros((HEAD_BLOCK, C), tl.float32)
    acc1 = tl.zeros((HEAD_BLOCK, C), tl.float32)
    acc2 = tl.zeros((HEAD_BLOCK, C), tl.float32)
    acc3 = tl.zeros((HEAD_BLOCK, C), tl.float32)

    usable = tl.maximum(tl.load(LENGTHS + row), 0)
    for start in range(0, usable, BLOCK_N):
        column = start + tl.arange(0, BLOCK_N)
        index = tl.load(IDX + row * I0 + column, column < usable, -1).to(tl.int64)
        valid = (column < usable) & (index >= 0)
        rows = KV + index * K0
        k0 = _latent_chunk(rows, valid, c, 0, C, True, q0.dtype)
        score = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        k1 = _latent_chunk(rows, valid, c, 1, C, True, q0.dtype)
        score = tl.dot(q1, tl.trans(k1), score, out_dtype=tl.float32)
        k2 = _latent_chunk(rows, valid, c, 2, C, True, q0.dtype)
        score = tl.dot(q2, tl.trans(k2), score, out_dtype=tl.float32)
        k3 = _latent_chunk(rows, valid, c, 3, C, True, q0.dtype)
        score = tl.dot(q3, tl.trans(k3), score, out_dtype=tl.float32)
        rope_ptr = (rows + 528).to(tl.pointer_type(tl.bfloat16))
        kr = tl.load(rope_ptr[:, None] + r[None], valid[:, None], 0.0)
        score = tl.dot(qr, tl.trans(kr.to(qr.dtype)), score, out_dtype=tl.float32)
        score = tl.where(valid[None], score * SCALE * LOG2E, float("-inf"))
        next_max = tl.maximum(maximum, tl.max(score, 1))
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        alpha = tl.exp2(maximum - safe_max)
        probability = tl.exp2(score - safe_max[:, None])
        weights = probability.to(q0.dtype)
        acc0 = tl.dot(weights, k0, acc0 * alpha[:, None], out_dtype=tl.float32)
        acc1 = tl.dot(weights, k1, acc1 * alpha[:, None], out_dtype=tl.float32)
        acc2 = tl.dot(weights, k2, acc2 * alpha[:, None], out_dtype=tl.float32)
        acc3 = tl.dot(weights, k3, acc3 * alpha[:, None], out_dtype=tl.float32)
        denominator = denominator * alpha + tl.sum(probability, 1)
        maximum = next_max

    _finalize_and_store_mla(
        SINK, OUT, LSE, row, heads, live, c, H, D, C, HEAD_BLOCK, HAS_SINK,
        maximum, denominator, acc0, acc1, acc2, acc3,
    )


def _prefill_int32_scratch(device, need_ints: int) -> torch.Tensor:
    """Borrow int32 scratch from the reserved boot workspace (idle during fused prefill),
    or allocate cleanly when standalone callers did not reserve one."""
    have = _SPARSE_WORKSPACE.get((device.type, device.index))
    if have is not None and have[0].numel() >= need_ints:
        return have[0].view(torch.int32)[:need_ints]
    return torch.empty((need_ints,), dtype=torch.int32, device=device)


def _swa_prefill_config(device, q, kv, indices, sinks, output, lse, t, h, d, r, w, scale, has_sink):
    hb = 16
    key = (device.index, d, r, w, q.dtype, hb, has_sink)
    cached = _swa_prefill_configs.get(key)
    if cached is not None:
        return cached
    limit = shared_memory_limit(device)
    sink_arg = sinks if has_sink else q
    tried = []
    # Winning SM86 config first: BQ=4, BN=64, warps=8, stages=1; fall back for smaller shmem.
    for bq, bn, warps in ((4, 64, 8), (4, 32, 8), (2, 32, 4), (2, 16, 4)):
        nb = (t + bq - 1) // bq
        s0 = (w + bq - 1 + 15) & ~15
        slots = torch.empty((1, s0), dtype=torch.int32, device=device)
        is_sh = torch.empty((1,), dtype=torch.int32, device=device)
        grid = (nb, triton.cdiv(h, hb))
        try:
            c_main = _swa_prefill_tiled.warmup(
                q, kv, slots, is_sh, sink_arg, output, lse,
                t, q.stride(0), q.stride(1), kv.stride(0), s0, kv.shape[0], h,
                D=d, R=r, W=w, BQ=bq, BN=bn, HB=hb, SCALE=float(scale), HAS_SINK=has_sink,
                num_warps=warps, num_stages=1, grid=grid,
            )
            sh_main = int(c_main.metadata.shared)
        except Exception as exc:
            tried.append(f"BQ={bq},BN={bn}: {exc}")
            continue
        if sh_main > limit:
            tried.append(f"BQ={bq},BN={bn}: {sh_main} B")
            continue
        for b_bn in (32, 16):
            try:
                c_bnd = _swa_boundary_rows.warmup(
                    q, kv, indices, is_sh, sink_arg, output, lse,
                    t, q.stride(0), q.stride(1), kv.stride(0), indices.stride(0), kv.shape[0], h,
                    D=d, R=r, W=w, BQ=bq, BN=b_bn, HB=hb, SCALE=float(scale), HAS_SINK=has_sink,
                    num_warps=4, num_stages=1, grid=grid,
                )
                sh_bnd = int(c_bnd.metadata.shared)
            except Exception:
                continue
            if sh_bnd <= limit:
                cfg = (
                    bq,
                    PartialConfig(bn, warps, 1, sh_main, limit),
                    PartialConfig(b_bn, 4, 1, sh_bnd, limit),
                )
                _swa_prefill_configs[key] = cfg
                return cfg
    raise ValueError(
        f"no SWA prefill config fits {limit} B shared memory ({', '.join(tried)})"
    )


def _sparse_prefill_config(device, q, kv, compact, counts, sinks, output, lse, t, h, d, r, scale, has_sink):
    pref_hb = 32 if h >= 32 else 16
    key = (device.index, d, r, q.dtype, pref_hb, has_sink)
    cached = _sparse_prefill_configs.get(key)
    if cached is not None:
        return cached
    limit = shared_memory_limit(device)
    sink_arg = sinks if has_sink else q
    tried = []
    hb_candidates = (32, 16) if pref_hb == 32 else (16,)
    # Winning SM86 config first: HB=min(32,H), BN=32, warps=8, stages=1; fall back cleanly.
    for hb in hb_candidates:
        grid = (t, triton.cdiv(h, hb))
        for bn, warps in ((32, 8), (16, 8), (16, 4)):
            try:
                compiled = _sparse_prefill_fused.warmup(
                    q, kv, compact, counts, sink_arg, output, lse,
                    q.stride(0), q.stride(1), kv.stride(0), compact.stride(0), h,
                    D=d, R=r, SCALE=float(scale), HEAD_BLOCK=hb, BLOCK_N=bn,
                    HAS_SINK=has_sink, num_warps=warps, num_stages=1, grid=grid,
                )
            except Exception as exc:
                tried.append(f"HB={hb},BN={bn}: {exc}")
                continue
            shared = int(compiled.metadata.shared)
            tried.append(f"HB={hb},BN={bn}: {shared} B")
            if shared <= limit:
                cfg = (hb, PartialConfig(bn, warps, 1, shared, limit))
                _sparse_prefill_configs[key] = cfg
                return cfg
    raise ValueError(
        f"no sparse prefill config fits {limit} B shared memory ({', '.join(tried)})"
    )


def sparse_mla_prefill(
    q,
    kv,
    indices,
    scale,
    *,
    latent_dim=512,
    sinks=None,
    sink_owner=True,
    lengths=None,
    output_dtype=None,
    use_reserved_output=True,
    is_swa=False,
):
    """Fast SM80+ prefill path for Hy4 SWA and Sparse MLA with stock fallback."""
    _require(q.ndim == 3 and kv.ndim == 2 and indices.ndim == 2, "invalid ranks")
    t, h, width = q.shape
    d, r = latent_dim, width - latent_dim
    _require(
        q.dtype in (torch.bfloat16, torch.float16) and h > 0,
        "queries must be BF16/FP16 with nonempty heads",
    )
    _require(d in (16, 32, 64, 128, 256, 512), "unsupported latent dimension")
    _require(r in (0, 16, 32, 64, 128), "unsupported rotary dimension")
    packed = kv.dtype == torch.uint8
    _require(
        (packed and d == 512 and r == 64 and kv.shape[1] == 656)
        or (not packed and kv.dtype == q.dtype and kv.shape[1] == width),
        "incompatible KV layout or dtype",
    )
    _require(kv.stride(1) == 1, "KV columns must be contiguous")
    if packed:
        _require(kv.stride(0) % 4 == 0, "packed rows must be FP32 aligned")
    _require(
        indices.shape[0] == t and indices.dtype in (torch.int32, torch.int64),
        "indices must be int32/int64 [T,K]",
    )
    _require(math.isfinite(scale) and scale > 0, "scale must be finite and positive")
    tensors = [kv, indices]
    if sinks is not None:
        _require(sinks.shape == (h,) and sinks.dtype == torch.float32, "invalid sinks")
        tensors.append(sinks)
        sinks = sinks.contiguous()
    if lengths is not None:
        _integer_vector(lengths, t, "lengths")
        tensors.append(lengths)
        lengths = lengths.contiguous()
    _cuda_tensors(q, *tensors)
    q = q if q.stride(-1) == 1 else q.contiguous()
    indices = indices if indices.stride(-1) == 1 else indices.contiguous()
    k = indices.shape[1]
    dtype = q.dtype if output_dtype is None else output_dtype
    _require(
        dtype in (torch.float32, torch.bfloat16, torch.float16), "invalid output dtype"
    )
    if (
        not t
        or not packed
        or d != 512
        or r != 64
        or (is_swa and lengths is not None)
        or kv.shape[0] >= (1 << 31)
        or k == 0
        or (is_swa and (k != 512 or t < 4))
        or (not is_swa and k > 4096)
    ):
        if t and k:
            fixed = (
                "the KV cache is not packed FP8" if not packed
                else "the head size is not 512 + 64" if d != 512 or r != 64
                else "the KV cache holds 2^31 rows or more"
                if kv.shape[0] >= (1 << 31)
                else "the sliding window is not 512" if is_swa and k != 512
                else "more than 4096 selected keys" if not is_swa
                else None
            )
            # The rest depends on the step: short chunks, per-row key counts.
            stand_down(
                logger,
                "MERLIN_HY4_SPARSE_PREFILL",
                fixed or "a sliding-window step it does not serve",
                "the stock sparse MLA kernel",
                detail=f"queries {tuple(q.shape)}, {k} keys",
                was_asked=None if fixed else False,
            )
        return sparse_mla(
            q,
            kv,
            indices,
            scale,
            latent_dim=latent_dim,
            sinks=sinks,
            sink_owner=sink_owner,
            lengths=lengths,
            num_splits=1,
            output_dtype=output_dtype,
            use_reserved_output=use_reserved_output,
        )

    output, lse = _sparse_outputs(q.device, t, h, d, dtype, use_reserved_output)
    has_sink = sinks is not None and sink_owner
    sink_arg = sinks if has_sink else q

    if is_swa:
        bq, main_cfg, bnd_cfg = _swa_prefill_config(
            q.device, q, kv, indices, sinks, output, lse, t, h, d, r, k, scale, has_sink
        )
        nb = (t + bq - 1) // bq
        s0 = (k + bq - 1 + 15) & ~15
        slots_ints = nb * s0
        is_sh_off = (slots_ints + 15) & ~15
        scratch = _prefill_int32_scratch(q.device, is_sh_off + nb)
        slots = scratch[:slots_ints].view(nb, s0)
        is_shifted = scratch[is_sh_off : is_sh_off + nb]
        _swa_check_shift[(nb,)](
            indices, slots, is_shifted, t, indices.stride(0), s0, nb, kv.shape[0],
            W=k, BQ=bq, num_warps=4,
        )
        grid = (nb, triton.cdiv(h, 16))
        _swa_prefill_tiled[grid](
            q, kv, slots, is_shifted, sink_arg, output, lse,
            t, q.stride(0), q.stride(1), kv.stride(0), s0, kv.shape[0], h,
            D=d, R=r, W=k, BQ=bq, BN=main_cfg.block_n, HB=16,
            SCALE=float(scale), HAS_SINK=has_sink,
            num_warps=main_cfg.num_warps, num_stages=1,
        )
        _swa_boundary_rows[grid](
            q, kv, indices, is_shifted, sink_arg, output, lse,
            t, q.stride(0), q.stride(1), kv.stride(0), indices.stride(0), kv.shape[0], h,
            D=d, R=r, W=k, BQ=bq, BN=bnd_cfg.block_n, HB=16,
            SCALE=float(scale), HAS_SINK=has_sink,
            num_warps=bnd_cfg.num_warps, num_stages=1,
        )
        return output, lse

    o0 = (k + 15) & ~15
    compact_ints = t * o0
    counts_off = (compact_ints + 15) & ~15
    scratch = _prefill_int32_scratch(q.device, counts_off + t)
    compact = scratch[:compact_ints].view(t, o0)
    counts = scratch[counts_off : counts_off + t]
    _compact_indices[(t,)](
        indices,
        lengths if lengths is not None else indices,
        compact,
        counts,
        indices.stride(0),
        o0,
        k,
        kv.shape[0],
        lengths is not None,
        BLOCK=triton.next_power_of_2(max(k, 1)),
        num_warps=4,
    )
    hb, cfg = _sparse_prefill_config(
        q.device, q, kv, compact, counts, sinks, output, lse, t, h, d, r, scale, has_sink
    )
    _sparse_prefill_fused[(t, triton.cdiv(h, hb))](
        q,
        kv,
        compact,
        counts,
        sink_arg,
        output,
        lse,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        o0,
        h,
        D=d,
        R=r,
        SCALE=float(scale),
        HEAD_BLOCK=hb,
        BLOCK_N=cfg.block_n,
        HAS_SINK=has_sink,
        num_warps=cfg.num_warps,
        num_stages=1,
    )
    return output, lse


def write_mla_cache(kv_c, k_pe, cache, slots):
    """Compatibility helper; the engine inherits its CUDA cache writer."""
    from vllm import _custom_ops as ops

    _require(
        kv_c.ndim == 2 and kv_c.shape[1] == 512 and k_pe.shape == (kv_c.shape[0], 64),
        "requires kv_c [T,512] and k_pe [T,64]",
    )
    _require(
        kv_c.dtype in (torch.bfloat16, torch.float16) and k_pe.dtype == kv_c.dtype,
        "cache inputs must have the same BF16/FP16 dtype",
    )
    packed = cache.dtype == torch.uint8
    _require(
        not packed or kv_c.dtype == torch.bfloat16,
        "fp8_ds_mla CUDA writer requires BF16 rotary input",
    )
    _require(packed or cache.dtype == kv_c.dtype, "cache dtype mismatch")
    _cache_layout(cache, 656 if packed else 576)
    _integer_vector(slots, slots.numel(), "slots")
    _require(slots.numel() <= kv_c.shape[0], "slots exceed input rows")
    _cuda_tensors(kv_c, k_pe, cache, slots)
    if not slots.numel() or not cache.numel():
        return
    kv_c = kv_c if kv_c.stride(-1) == 1 else kv_c.contiguous()
    k_pe = k_pe if k_pe.stride(-1) == 1 else k_pe.contiguous()
    # Keep this helper's invalid-slot contract; the engine supplies valid
    # int64 slot_mapping entries or PAD_ID directly to the inherited writer.
    capacity = cache.shape[0] * cache.shape[1]
    slots = torch.where((slots >= 0) & (slots < capacity), slots, -1).long()
    ops.concat_and_cache_mla(
        kv_c,
        k_pe,
        cache,
        slots.contiguous(),
        kv_cache_dtype="fp8_ds_mla" if packed else "auto",
        scale=torch.ones((), dtype=torch.float32, device=cache.device),
    )


def write_index_pool(cache, slots, quant, scales):
    _require(cache.dtype == torch.uint8, "IndexPool cache must contain bytes")
    _cache_layout(cache, 132)
    _require(
        quant.ndim == 2 and quant.shape[1] == 128 and quant.dtype == torch.uint8,
        "pooled keys must be uint8 [G,128]",
    )
    _require(
        scales.shape == (quant.shape[0],) and scales.dtype == torch.float32,
        "scales must be FP32 [G]",
    )
    _integer_vector(slots, quant.shape[0], "slots")
    _cuda_tensors(quant, cache, slots, scales)
    if not quant.shape[0]:
        return
    quant = quant if quant.stride(-1) == 1 else quant.contiguous()
    _write_pool[(quant.shape[0],)](
        cache,
        slots.contiguous(),
        quant,
        scales.contiguous(),
        cache.stride(0),
        quant.stride(0),
        cache.shape[1],
        cache.shape[0] * cache.shape[1],
        num_warps=4,
    )


# (GitHub PR #40)
def paged_mqa_oob_blocks(t: int, max_groups: int, sms: int) -> int:
    """Persistent grid(1) block count for ``_paged_mqa_skip_oob``."""
    total_tiles = triton.cdiv(max_groups, 32)
    if t <= 0 or total_tiles <= 0:
        return 1
    per_row = 128 if t <= 8 else (64 if t <= 64 else max(16, triton.cdiv(12 * sms, t)))
    return min(total_tiles, per_row)


def paged_mqa_logits(
    q,
    cache,
    weights,
    owners,
    upper,
    table,
    max_groups,
    *,
    early_exit=False,
    out=None,
    tiled=False,
    skip_oob=False,  # (GitHub PR #40)
):
    _require(
        q.ndim == 3
        and q.dtype == torch.uint8
        and q.shape[2] == 128
        and 1 <= q.shape[1] <= 64,
        "MQA queries must be uint8 [T,H,128], 1<=H<=64",
    )
    t, h, _ = q.shape
    _require(cache.dtype == torch.uint8, "IndexPool cache must contain bytes")
    _cache_layout(cache, 132)
    _require(
        weights.shape == (t, h) and weights.dtype == torch.float32,
        "weights must be FP32 [T,H]",
    )
    _integer_vector(owners, t, "owners")
    _integer_vector(upper, t, "upper")
    _require(
        table.ndim == 2 and table.dtype in (torch.int32, torch.int64),
        "table must be an integer matrix",
    )
    _require(isinstance(max_groups, int) and max_groups >= 0, "invalid max_groups")
    _cuda_tensors(q, cache, weights, owners, upper, table)
    # Identical layout and kernel.
    if out is not None:
        _require(
            out.shape == (t, max_groups) and out.dtype == torch.float32
            and out.device == q.device and out.is_contiguous(),
            "IndexPool output must be contiguous FP32 [T,W] on the query device",
        )
    output = out if out is not None else torch.empty(
        (t, max_groups), dtype=torch.float32, device=q.device
    )
    if not t or not max_groups:
        return output
    # Opt-in multi-row page-aligned prefill scorer.
    if tiled:
        from vllm.merlin import hy4_indexer_a2 as A2

        if A2.can_use_tiled_scorer(t, cache.shape[1], max_groups):
            return A2.paged_mqa_logits_tiled(
                q, cache, weights, owners, upper, table, max_groups, out=output
            )
        stand_down(
            logger,
            "MERLIN_HY4_INDEXER_TILED_SCORER",
            f"an IndexPool page of {cache.shape[1]} groups is not a multiple of "
            f"{A2.TILED_BN}",
            "the stock IndexPool scorer",
        )
    q = q if q.stride(-1) == 1 else q.contiguous()
    weights = weights.contiguous()
    table = table if table.stride(-1) == 1 else table.contiguous()
    kernel = _paged_mqa_skip if early_exit else _paged_mqa
    grid_g = triton.cdiv(max_groups, 32)
    # Persistent skip-OOB scorer, only for a
    # caller whose top-k reads [0, max_col) alone (sharded fused select).
    if early_exit and skip_oob:
        kernel = _paged_mqa_skip_oob
        grid_g = paged_mqa_oob_blocks(t, max_groups, _sm_count(q.device))
    kernel[(t, grid_g)](
        q,
        cache,
        weights,
        owners.contiguous(),
        upper.contiguous(),
        table,
        output,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        cache.stride(0),
        table.stride(0),
        h,
        max(16, triton.next_power_of_2(h)),
        cache.shape[1],
        cache.shape[0],
        table.shape[0],
        table.shape[1],
        max_groups,
        num_warps=4,
        num_stages=1,
    )
    return output


# hy4_reference.fwht_quantize in one kernel per
# row block, bit for bit: the same butterfly order (stride 1, 2, ..., 64; low
# half = a + b, high half = a - b, in FP32), the same FP32 scalar multiply by
# 128**-0.5, amax / 448 with IEEE division, ceil(log2) through libdevice log2f
# (torch's CUDA log2), a power-of-two scale (so x / scale is exact as x * 2**-k),
# and the same saturating round-to-nearest-even E4M3 bit arithmetic.
@triton.jit
def _fwht_quantize_kernel(X, SCRATCH, OUT, SCALE, X0):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, 128)
    x = tl.load(X + row * X0 + d).to(tl.float32)
    base = SCRATCH + row * 128
    for level in tl.static_range(7):
        stride = 1 << level
        tl.store(base + d, x)
        tl.debug_barrier()
        partner = tl.load(base + (d ^ stride))
        tl.debug_barrier()
        high = (d & stride) != 0
        x = tl.where(high, partner - x, x + partner)
    x = x * 0.08838834764831845
    amax = tl.max(tl.abs(x), 0)
    ratio = tl.math.div_rn(tl.maximum(amax, 1e-4), 448.0)
    exponent = libdevice.ceil(libdevice.log2(ratio))
    scale = libdevice.exp2(exponent)
    y = x * libdevice.exp2(-exponent)
    sign = libdevice.signbit(y) != 0
    magnitude = tl.minimum(tl.abs(y), 448.0)
    bits = magnitude.to(tl.int32, bitcast=True)
    rounded = ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20) - 960
    subnormal = libdevice.rint(magnitude * 512.0).to(tl.int32)
    code = tl.where(magnitude < 0.015625, subnormal, rounded)
    code = tl.minimum(tl.maximum(code, 0), 126)
    code = tl.where(y != y, 127, code)
    code = code | tl.where(sign, 128, 0)
    tl.store(OUT + row * 128 + d, code.to(tl.uint8))
    tl.store(SCALE + row, scale)


def fwht_quantize_fused(vectors):
    """``hy4_reference.fwht_quantize`` on CUDA in one launch: ``vectors`` [N,128]
    BF16/FP16/FP32 -> (uint8 [N,128], FP32 scales [N]), bit for bit."""
    _require(vectors.ndim == 2 and vectors.shape[1] == 128, "IndexPool quantization requires [rows,128]")
    _cuda_tensors(vectors)
    n = vectors.shape[0]
    out = torch.empty((n, 128), dtype=torch.uint8, device=vectors.device)
    scale = torch.empty((n,), dtype=torch.float32, device=vectors.device)
    if not n:
        return out, scale
    x = vectors if vectors.stride(-1) == 1 else vectors.contiguous()
    scratch = torch.empty((n, 128), dtype=torch.float32, device=vectors.device)
    _fwht_quantize_kernel[(n,)](x, scratch, out, scale, x.stride(0), num_warps=1)
    return out, scale


def indexpool_select(
    q,
    cache,
    weights,
    owners,
    positions,
    table,
    *,
    max_groups,
    ratio=4,
    group_topk=512,
    logits_bytes=64 * 1024 * 1024,
    active=None,
):
    """Score past groups in bounded row chunks and append the causal tail."""
    _require(ratio >= 1 and group_topk >= 1, "invalid group geometry")
    _integer_vector(positions, q.shape[0], "positions")
    _cuda_tensors(q, positions)
    _require(isinstance(max_groups, int) and max_groups >= 0, "invalid max_groups")
    row_bytes = max(1, max_groups * 4)
    _require(logits_bytes >= row_bytes, "logits budget cannot hold one row")
    if active is not None:
        _require(
            active.shape == positions.shape and active.dtype == torch.bool,
            "active must be bool [T]",
        )
        _cuda_tensors(q, active)
    result = torch.full(
        (q.shape[0], group_topk * ratio), -1, dtype=torch.int32, device=q.device
    )
    chunk = max(1, logits_bytes // row_bytes)
    for begin in range(0, q.shape[0], chunk):
        end = min(q.shape[0], begin + chunk)
        pos = positions[begin:end]
        live = pos >= 0
        if active is not None:
            live = live & active[begin:end]
        upper = torch.where(live, pos // ratio, 0)
        logits = paged_mqa_logits(
            q[begin:end],
            cache,
            weights[begin:end],
            owners[begin:end],
            upper,
            table,
            max_groups,
        )
        groups = select_groups(logits, upper, group_topk - 1)
        result[begin:end].copy_(expand_groups(groups, pos, ratio, active=live))
    return result
