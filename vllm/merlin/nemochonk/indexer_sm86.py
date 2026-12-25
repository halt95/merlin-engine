# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk DSA indexer on sm_86: FP8 K cache, FP8 Q, MQA logits, top-k.

Upstream (Mistral5-NemoChonk-Preview @16916ca8d8 `mistral_large5/nvidia/
indexer.py`, the same in vLLM PR #75326) quantizes with `tl.float8e4nv`
(SM89+) and scores through `SparseAttnIndexer`, which on CUDA requires
DeepGEMM's `fp8_mqa_logits` / `fp8_paged_mqa_logits` (SM90+). This module is
the sm_86 replacement of those pieces, keeping upstream's data formats:

- K cache (`[blocks, block_size, 132]` uint8, DeepSeek-V3.2 layout): a block
  holds `block_size` 128-byte E4M3 keys, then `block_size` fp32 power-of-two
  scales (the non-MX scale format; MX/UE8M0 packing is a DeepGEMM-SM100 choice).
  The K LayerNorm is fused into the write as upstream does.
- Q: per (token, head) power-of-two scale folded into the head weights, so a
  score is `k_scale[n] * sum_h w'[m, h] * relu(q8[m, h] . k8[n])`.
- logits: fp32. Ragged (prefill) rows score keys `[ks[m], ke[m])` into columns
  from 0; paged (decode) rows score the first `L` keys of their request, with
  `L = context_len - next_n + j + 1` for the j-th of `next_n` rows (DeepGEMM's
  convention). Ragged rows write -inf past their length; paged rows write
  -inf only to the end of the request's last key tile (the top-k reads
  `[0, length)`), and the paged work follows the device lengths.

E4M3 is decoded to BF16 exactly with integer ops, then multiplied on BF16
tensor cores (`mma.sync`); heads (4 in NemoChonk) are padded to 16 rows.
"""

import os

import torch

from vllm.merlin.nemochonk.sparse_mqa_sm86 import MMA_TY
from vllm.merlin.nemochonk.e4m3 import (
    e4m3_to_f16_scaled_sw,
    e4m3_to_f32_sw,
    f32_to_e4m3,
)
from vllm.triton_utils import tl, triton

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"

INDEX_HEAD_DIM = 128
INDEX_ROW_BYTES = INDEX_HEAD_DIM + 4
FP8_MAX = 448.0
DEFAULT_AMAX_FLOOR = 1e-10
_BLOCK_N = 64
_RAGGED_BLOCK_N = 128


@triton.jit
def _pow2_scale(amax, amax_floor):
    """Upward power-of-two scale for `amax / 448` and its zero-safe inverse."""
    amax = tl.maximum(amax, amax_floor)
    scale = amax / 448.0
    bits = (scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = bits.to(tl.float32, bitcast=True)
    return scale, tl.where(scale == 0.0, 0.0, 1.0 / scale)


# --------------------------------------------------------------- K write


@triton.jit
def _k_norm_cache_write_kernel(
    k_ptr,
    k_stride,
    ln_w_ptr,
    ln_b_ptr,
    ln_eps,
    slot_mapping_ptr,
    num_tokens,
    cache_ptr,
    block_size,
    block_stride,
    amax_floor,
    D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + tok, mask=tok < num_tokens, other=-1).to(tl.int64)
    if slot < 0:
        return
    cols = tl.arange(0, D)
    x = tl.load(k_ptr + tok * k_stride + cols).to(tl.float32)
    w = tl.load(ln_w_ptr + cols).to(tl.float32)
    b = tl.load(ln_b_ptr + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / D
    normed = diff * tl.rsqrt(var + ln_eps) * w + b
    # Upstream rounds the normed key to the activation dtype before quant.
    normed = normed.to(k_ptr.dtype.element_ty).to(tl.float32)
    scale, inv = _pow2_scale(tl.max(tl.abs(normed), axis=0), amax_floor)
    codes = f32_to_e4m3(tl.clamp(normed * inv, -448.0, 448.0))
    block = slot // block_size
    off = slot % block_size
    base = cache_ptr + block * block_stride
    tl.store(base + off * D + cols, codes)
    tl.store((base + block_size * D + off * 4).to(tl.pointer_type(tl.float32)), scale)


def indexer_k_norm_cache_write_sm86(
    index_k: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
) -> None:
    """LayerNorm + FP8 quant + paged write of indexer keys ([T, 128] 16-bit)
    into `k_cache` ([blocks, block_size, 132] uint8, or with a size-1 head dim)."""
    assert index_k.ndim == 2 and index_k.shape[1] == INDEX_HEAD_DIM and index_k.stride(-1) == 1
    assert k_cache.dtype == torch.uint8 and k_cache.shape[-1] == INDEX_ROW_BYTES
    n = slot_mapping.shape[0]
    if n == 0 or index_k.shape[0] == 0:
        return
    _k_norm_cache_write_kernel[(index_k.shape[0],)](
        index_k, index_k.stride(0), ln_weight, ln_bias, float(ln_eps),
        slot_mapping, n, k_cache, k_cache.shape[1], k_cache.stride(0),
        float(amax_floor), D=INDEX_HEAD_DIM, num_warps=1,
    )  # fmt: skip


# --------------------------------------------------------------- Q quant


@triton.jit
def _q_quant_kernel(
    q_ptr, q_s0, q_s1, w_ptr, w_s0, qo_ptr, wo_ptr, weights_scale, amax_floor, H: tl.constexpr, D: tl.constexpr
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, D)
    x = tl.load(q_ptr + tok * q_s0 + head * q_s1 + cols).to(tl.float32)
    scale, inv = _pow2_scale(tl.max(tl.abs(x), axis=0), amax_floor)
    tl.store(qo_ptr + (tok * H + head) * D + cols, f32_to_e4m3(tl.clamp(x * inv, -448.0, 448.0)))
    w = tl.load(w_ptr + tok * w_s0 + head).to(tl.float32)
    tl.store(wo_ptr + tok * H + head, w * scale * weights_scale)


def indexer_q_quant_sm86(
    q: torch.Tensor, weights: torch.Tensor, weights_scale: float, amax_floor: float = DEFAULT_AMAX_FLOOR
) -> tuple[torch.Tensor, torch.Tensor]:
    """q [T, H, 128] 16-bit -> (E4M3 codes [T, H, 128] uint8, fp32 weights
    [T, H] = weights * q_scale * weights_scale), as upstream's fused quant."""
    t, h, d = q.shape
    assert d == INDEX_HEAD_DIM and q.stride(-1) == 1 and weights.shape == (t, h)
    q8 = torch.empty((t, h, d), dtype=torch.uint8, device=q.device)
    w = torch.empty((t, h), dtype=torch.float32, device=q.device)
    if t:
        _q_quant_kernel[(t, h)](
            q, q.stride(0), q.stride(1), weights, weights.stride(0), q8, w,
            float(weights_scale), float(amax_floor), H=h, D=d, num_warps=1,
        )  # fmt: skip
    return q8, w


# --------------------------------------------------------------- logits


@triton.jit
def _score_tile(
    q_bf, w, k_codes, k_scale, mask_n, MMA: tl.constexpr, USE_F16: tl.constexpr = False
):
    """[BLOCK_H, D] q (MMA dtype), [BLOCK_H] fp32 w, [BLOCK_N, D] codes -> [BLOCK_N]."""
    if USE_F16:
        k_bf = e4m3_to_f16_scaled_sw(k_codes)
    else:
        k_bf = e4m3_to_f32_sw(k_codes).to(MMA)
    s = tl.dot(q_bf, tl.trans(k_bf))  # [BLOCK_H, BLOCK_N] fp32
    s = tl.maximum(s, 0.0) * w[:, None]
    score = tl.sum(s, axis=0) * k_scale
    return tl.where(mask_n, score, -float("inf"))


# The BLOCK_M = 1 prefill kernel (MERLIN_NEMOCHONK_IDX_PREFILL=rows1): one
# query row per program, so every row reloads and re-decodes its key tiles.
# Kept as the A/B reference of the tiled kernel below.
@triton.jit(do_not_specialize=["max_len"])
def _ragged_logits_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    kscale_ptr,
    row_start_ptr,
    row_end_ptr,
    out_ptr,
    out_stride,
    max_len,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MMA: tl.constexpr,
    USE_F16: tl.constexpr = False,
):
    m = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    if tile * BLOCK_N >= max_len:
        return
    start = tl.load(row_start_ptr + m)
    end = tl.load(row_end_ptr + m)
    n = start + col
    mask_n = n < end
    hh = tl.arange(0, BLOCK_H)
    dd = tl.arange(0, D)
    q = e4m3_to_f32_sw(tl.load(q_ptr + (m * H + hh[:, None]) * D + dd[None, :], mask=hh[:, None] < H, other=0))
    w = tl.load(w_ptr + m * H + hh, mask=hh < H, other=0.0)
    codes = tl.load(k_ptr + n.to(tl.int64)[:, None] * D + dd[None, :], mask=mask_n[:, None], other=0)
    ksc = tl.load(kscale_ptr + n, mask=mask_n, other=0.0)
    score = _score_tile(q.to(MMA), w, codes, ksc, mask_n, MMA)
    tl.store(out_ptr + m * out_stride + col, score, mask=col < max_len)


# ----------------------------------------------- tiled prefill logits

# Head-sum orders of the stacked kernel. PAIR is the order of the BLOCK_M=1
# kernel's `tl.sum` over its padded 16 rows on the GPU (Triton's xor-16/8/4
# lane butterfly): bit-identical logits on the 3090 (box 12-18; the
# adjacent and sequential orders were not). SEQ is numpy's axis-0 sum, the
# interpreter's order. ADJ is kept for the kernel's A/B only.
_HSUM_PAIR = 0  # (h0 + h2) + (h1 + h3)
_HSUM_ADJ = 1  # (h0 + h1) + (h2 + h3)
_HSUM_SEQ = 2  # ((h0 + h1) + h2) + h3
_TILED_MODES = {"tiled": False, "stack": True}
_INTERP_BLOCK_M = 16
_STACK_BLOCK_M = 16  # box 12-18: 6.0x rows1 at 128K/1M, 8.4x at 8K; 32 no better


@triton.jit(do_not_specialize=["out_stride", "num_rows", "max_len", "rows_key", "len_key"])
def _ragged_logits_tiled_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    kscale_ptr,
    row_start_ptr,
    row_end_ptr,
    out_ptr,
    out_stride,
    num_rows,
    max_len,
    rows_key,
    len_key,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MMA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STACK: tl.constexpr,
    HSUM: tl.constexpr,
    USE_F16: tl.constexpr = False,
):
    """One program per (BLOCK_M query rows, key tile). The key tile is loaded
    and E4M3-decoded once for the rows that share the block's first start
    (all rows of one request in a prefill chunk); a row with another start
    (a request boundary inside the block) loads its own tile as the
    BLOCK_M = 1 kernel does. Rows wholly past their length in this tile
    store -inf without scoring (what the BLOCK_M = 1 kernel computes there).

    STACK = False scores row by row with `_score_decoded`: the BLOCK_M = 1
    kernel's ops on the same [BLOCK_H, D] x [D, BLOCK_N] shapes, so the same
    fp32 logits bit for bit. STACK = True (H = 4 only, rows of one start)
    stacks the 4 heads of BLOCK_M rows into one [4 * BLOCK_M, D] MMA (no
    16-row padding per row) and sums the heads per row in the explicit order
    HSUM; it is bit-identical only if HSUM is the order the BLOCK_M = 1
    kernel's `tl.sum` over the padded 16 rows takes on that backend (each
    real head plus the zero padding first, as that sum does).
    `rows_key` / `len_key` are autotune buckets only."""
    mb = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    m0 = mb * BLOCK_M
    rr = m0 + tl.arange(0, BLOCK_M)
    rmask = rr < num_rows
    starts = tl.load(row_start_ptr + rr, mask=rmask, other=0)
    ends = tl.load(row_end_ptr + rr, mask=rmask, other=0)
    s0 = tl.load(row_start_ptr + m0)
    share = rmask & (starts == s0)
    uniform = tl.sum((rmask & (starts != s0)).to(tl.int32), axis=0) == 0
    e_sh = tl.max(tl.where(share, ends, s0), axis=0)
    live = tl.max(tl.where(rmask, ends - starts, 0), axis=0) > tile * BLOCK_N
    ninf = tl.full([BLOCK_N], -float("inf"), tl.float32)
    hh = tl.arange(0, BLOCK_H)
    dd = tl.arange(0, D)
    if live:
        n_sh = s0 + col
        mask_sh = n_sh < e_sh
        codes = tl.load(k_ptr + n_sh.to(tl.int64)[:, None] * D + dd[None, :], mask=mask_sh[:, None], other=0)
        ksc_sh = tl.load(kscale_ptr + n_sh, mask=mask_sh, other=0.0)
        if USE_F16:
            k_bf = e4m3_to_f16_scaled_sw(codes)
        else:
            k_bf = e4m3_to_f32_sw(codes).to(MMA)
        if STACK and uniform:
            QR: tl.constexpr = BLOCK_M * H
            qr = tl.arange(0, QR)
            qmask = (m0 + qr // H) < num_rows
            q_codes = tl.load(q_ptr + (m0 * H + qr)[:, None] * D + dd[None, :], mask=qmask[:, None], other=0)
            w = tl.load(w_ptr + m0 * H + qr, mask=qmask, other=0.0)
            if USE_F16:
                q_op = e4m3_to_f16_scaled_sw(q_codes)
                w = w * 65536.0
            else:
                q_op = e4m3_to_f32_sw(q_codes).to(MMA)
            s = tl.dot(q_op, tl.trans(k_bf))  # [4 * BLOCK_M, BLOCK_N] fp32
            s = tl.maximum(s, 0.0) * w[:, None]
            # [BLOCK_M, 4, N] -> [BLOCK_M, N, hi, lo] with head = 2 * hi + lo.
            s = tl.permute(tl.reshape(s, [BLOCK_M, 2, 2, BLOCK_N]), (0, 3, 1, 2))
            even, odd = tl.split(s)  # lo = 0: heads 0, 2; lo = 1: heads 1, 3
            h0, h2 = tl.split(even)
            h1, h3 = tl.split(odd)
            if HSUM == 0:
                tot = ((h0 + 0.0) + (h2 + 0.0)) + ((h1 + 0.0) + (h3 + 0.0))
            elif HSUM == 1:
                tot = ((h0 + 0.0) + (h1 + 0.0)) + ((h2 + 0.0) + (h3 + 0.0))
            else:
                tot = (((h0 + h1) + h2) + h3) + 0.0
            score = tot * ksc_sh[None, :]
            score = tl.where(n_sh[None, :] < ends[:, None], score, -float("inf"))
            tl.store(
                out_ptr + rr[:, None] * out_stride + col[None, :],
                score,
                mask=rmask[:, None] & (col < max_len)[None, :],
            )
        else:
            for i in range(0, BLOCK_M):
                m = m0 + i
                if m < num_rows:
                    start = tl.load(row_start_ptr + m)
                    end = tl.load(row_end_ptr + m)
                    n = start + col
                    mask_n = n < end
                    if tile * BLOCK_N < end - start:
                        q_codes = tl.load(q_ptr + (m * H + hh[:, None]) * D + dd[None, :], mask=hh[:, None] < H, other=0)
                        w = tl.load(w_ptr + m * H + hh, mask=hh < H, other=0.0)
                        if USE_F16:
                            q_op = e4m3_to_f16_scaled_sw(q_codes)
                            w = w * 65536.0
                        else:
                            q_op = e4m3_to_f32_sw(q_codes).to(MMA)
                        if start == s0:
                            score = _score_decoded(q_op, w, k_bf, ksc_sh, mask_n)
                        else:
                            own = tl.load(k_ptr + n.to(tl.int64)[:, None] * D + dd[None, :], mask=mask_n[:, None], other=0)
                            ksc = tl.load(kscale_ptr + n, mask=mask_n, other=0.0)
                            score = _score_tile(q_op, w, own, ksc, mask_n, MMA, USE_F16)
                    else:
                        score = ninf
                    tl.store(out_ptr + m * out_stride + col, score, mask=col < max_len)
    else:
        for i in range(0, BLOCK_M):
            m = m0 + i
            if m < num_rows:
                tl.store(out_ptr + m * out_stride + col, ninf, mask=col < max_len)


def _tune_keys(rows: int, max_len: int) -> tuple[int, int]:
    """Autotune buckets: log2 of the row count (capped) and of the key span."""
    return min(int(rows), 4096).bit_length(), int(max_len).bit_length()


# Tiled (loop) mode autotunes BLOCK_M only and keeps num_warps=4: the per-row
# dot and head sum then run on the BLOCK_M = 1 kernel's layout. Stack mode
# runs BLOCK_M=16 (box 12-18) unless MERLIN_NEMOCHONK_IDX_BLOCK_M pins it.
_ragged_tiled_tuned = triton.autotune(
    configs=[triton.Config({"BLOCK_M": bm}, num_warps=4) for bm in (16, 32)],
    key=["rows_key", "len_key", "H"],
)(_ragged_logits_tiled_kernel)


def fp8_mqa_logits_sm86(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    mode: str | None = None,
    block_m: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ragged logits [M, max_seqlen_k] fp32 (DeepGEMM `fp8_mqa_logits` shape).

    q: [M, H, 128] uint8 E4M3; kv: (codes [N, 128] uint8, fp32 scales [N]);
    weights: [M, H] fp32 (Q scales folded in); row m scores keys
    `[ks[m], ke[m])` into columns from 0; the rest of the row is -inf.

    `mode` (default MERLIN_NEMOCHONK_IDX_PREFILL) picks the kernel: `stack`
    (the default: 4 heads of BLOCK_M rows in one MMA, bit-identical to
    `rows1` on the GPU), `tiled` (BLOCK_M rows scored one by one,
    bit-identical to `rows1` by construction) or `rows1` (one row per
    program). `block_m` (default MERLIN_NEMOCHONK_IDX_BLOCK_M; 0 = stack 16,
    tiled autotuned) sets the rows per program. `out` (default: a new tensor)
    is the contiguous [M, max_seqlen_k] fp32 tensor to write and return."""
    return _mqa_logits(
        q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, mode, block_m, out=out
    )


def _mqa_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, mode, block_m, hsum=_HSUM_PAIR, out=None):
    """`fp8_mqa_logits_sm86` with the stacked head-sum order selectable
    (`hsum`, for the order A/B in the benchmark script)."""
    m, h, d = q.shape
    k, ksc = kv
    assert q.dtype == torch.uint8 and d == INDEX_HEAD_DIM and k.dtype == torch.uint8
    assert k.shape[1] == d and k.is_contiguous() and ksc.dtype == torch.float32
    assert weights.shape == (m, h) and weights.dtype == torch.float32
    if out is None:
        out = torch.empty((m, max(max_seqlen_k, 1)), dtype=torch.float32, device=q.device)
    assert out.shape == (m, max(max_seqlen_k, 1)) and out.dtype == torch.float32 and out.is_contiguous()
    if m == 0 or max_seqlen_k == 0:
        return out
    if mode is None or block_m is None:
        import vllm.envs as envs

        mode = envs.MERLIN_NEMOCHONK_IDX_PREFILL if mode is None else mode
        block_m = envs.MERLIN_NEMOCHONK_IDX_BLOCK_M if block_m is None else block_m
    block_h = max(16, triton.next_power_of_2(h))
    if mode == "rows1":
        grid = (m, triton.cdiv(max_seqlen_k, _BLOCK_N))
        _ragged_logits_kernel[grid](
            q.contiguous(), weights.contiguous(), k, ksc, cu_seqlen_ks, cu_seqlen_ke,
            out, out.stride(0), max_seqlen_k,
            H=h, BLOCK_H=block_h, D=d, BLOCK_N=_BLOCK_N, MMA=MMA_TY, num_warps=4,
        )  # fmt: skip
        return out
    assert mode in _TILED_MODES, f"unknown indexer prefill mode {mode!r}"
    stack = _TILED_MODES[mode]
    if stack and h != 4:
        stack = False  # the stacked head sum is written for NemoChonk's 4 heads
    if stack and _INTERPRET:
        hsum = _HSUM_SEQ  # numpy's axis-0 sum in the interpreter is sequential
    args = (
        q.contiguous(), weights.contiguous(), k, ksc, cu_seqlen_ks, cu_seqlen_ke,
        out, out.stride(0), m, max_seqlen_k,
    )  # fmt: skip
    use_f16 = bool(stack and not _INTERPRET and q.is_cuda)
    block_n = _RAGGED_BLOCK_N if use_f16 else _BLOCK_N
    meta = dict(
        H=h,
        BLOCK_H=block_h,
        D=d,
        BLOCK_N=block_n,
        MMA=MMA_TY,
        STACK=stack,
        HSUM=hsum,
        USE_F16=use_f16,
    )
    if stack and not block_m and not _INTERPRET:
        block_m = _STACK_BLOCK_M
    if block_m or _INTERPRET or not q.is_cuda:
        bm = block_m or _INTERP_BLOCK_M
        grid = (triton.cdiv(m, bm), triton.cdiv(max_seqlen_k, block_n))
        _ragged_logits_tiled_kernel[grid](
            *args, *_tune_keys(m, max_seqlen_k), BLOCK_M=bm, num_warps=4, num_stages=1, **meta
        )
        return out

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(max_seqlen_k, block_n))

    _ragged_tiled_tuned[grid](*args, *_tune_keys(m, max_seqlen_k), **meta)
    return out


@triton.jit
def _score_decoded(q_bf, w, k_bf, k_scale, mask_n):
    """`_score_tile` with the keys already decoded to the MMA dtype: the same
    ops in the same order, so the same fp32 scores bit for bit."""
    s = tl.dot(q_bf, tl.trans(k_bf))  # [BLOCK_H, BLOCK_N] fp32
    s = tl.maximum(s, 0.0) * w[:, None]
    score = tl.sum(s, axis=0) * k_scale
    return tl.where(mask_n, score, -float("inf"))


@triton.jit(do_not_specialize=["max_len"])
def _paged_logits_kernel(
    q_ptr,
    w_ptr,
    cache_ptr,
    block_stride,
    block_size,
    lens_ptr,
    lens_per_row: tl.constexpr,
    bt_ptr,
    bt_stride,
    out_ptr,
    out_stride,
    max_len,
    NEXT_N: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MMA: tl.constexpr,
    USE_F16: tl.constexpr = False,
):
    """One program per (request, tile slot). The slot walks the request's
    key tiles `slot, slot + nprog, ...` up to its longest row (device
    lengths), so the grid and the output width may be sized for the worst
    case (a CUDA graph captured at max_model_len) while the work and the
    writes follow the real lengths. Each key tile is loaded and E4M3-decoded
    once and scored for all `NEXT_N` query rows of the request."""
    req = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1)
    nprog = tl.num_programs(1)
    # Longest row of the request: the last one (len), or the per-row max.
    if lens_per_row:
        req_len = tl.load(lens_ptr + req * NEXT_N)
        for j in tl.static_range(1, NEXT_N):
            req_len = tl.maximum(req_len, tl.load(lens_ptr + req * NEXT_N + j))
    else:
        req_len = tl.load(lens_ptr + req)
    req_len = tl.minimum(req_len, max_len)
    n_tiles = tl.cdiv(req_len, BLOCK_N)
    hh = tl.arange(0, BLOCK_H)
    dd = tl.arange(0, D)
    for tile in range(slot, n_tiles, nprog):
        col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_req = col < req_len
        blk = tl.load(bt_ptr + req * bt_stride + col // block_size, mask=mask_req, other=0).to(tl.int64)
        off = (col % block_size).to(tl.int64)
        base = cache_ptr + blk * block_stride
        codes = tl.load(base[:, None] + off[:, None] * D + dd[None, :], mask=mask_req[:, None], other=0)
        ksc = tl.load((base + block_size * D + off * 4).to(tl.pointer_type(tl.float32)), mask=mask_req, other=0.0)
        if USE_F16:
            k_bf = e4m3_to_f16_scaled_sw(codes)
        else:
            k_bf = e4m3_to_f32_sw(codes).to(MMA)
        for j in tl.static_range(NEXT_N):
            row = req * NEXT_N + j
            if lens_per_row:
                length = tl.load(lens_ptr + row)
            else:
                length = tl.load(lens_ptr + req) - NEXT_N + j + 1
            mask_n = col < length
            q_codes = tl.load(q_ptr + (row * H + hh[:, None]) * D + dd[None, :], mask=hh[:, None] < H, other=0)
            w = tl.load(w_ptr + row * H + hh, mask=hh < H, other=0.0)
            if USE_F16:
                q_op = e4m3_to_f16_scaled_sw(q_codes)
                w = w * 65536.0
            else:
                q_op = e4m3_to_f32_sw(q_codes).to(MMA)
            score = _score_decoded(q_op, w, k_bf, ksc, mask_n)
            tl.store(out_ptr + row * out_stride + col, score, mask=col < max_len)


# Tile slots per request in the decode grid. A slot loops over the tiles of
# its request, so this only bounds parallelism per request (1M keys = 16384
# tiles of 64: 32 per slot); it keeps the grid of a 1M-wide capture small.
PAGED_SLOTS_PER_REQ = 1024


def paged_logits_width(max_seq_len: int | None, max_model_len: int) -> int:
    """Columns of the decode logits: the batch's longest sequence rounded up
    to the key tile, capped at `max_model_len`. `max_seq_len=None` (or one at
    or past `max_model_len`, as a CUDA graph capture passes) gives
    `max_model_len`, DeepGEMM's fixed width."""
    if max_seq_len is None or max_seq_len >= max_model_len:
        return max(max_model_len, 1)
    return max(1, min(max_model_len, triton.cdiv(max(int(max_seq_len), 1), _BLOCK_N) * _BLOCK_N))


def paged_logits_grid(batch: int, width: int) -> tuple[int, int]:
    """Decode grid: (requests, tile slots). Depends only on the batch size
    and the width, so it is fixed per CUDA-graph capture size."""
    return (batch, max(1, min(triton.cdiv(width, _BLOCK_N), PAGED_SLOTS_PER_REQ)))


def fp8_paged_mqa_logits_sm86(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    max_seq_len: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged logits [B * next_n, W] fp32, W = `paged_logits_width(max_seq_len,
    max_model_len)` (DeepGEMM `fp8_paged_mqa_logits` shape when W is
    max_model_len, without schedule metadata).

    q: [B, next_n, H, 128] uint8; kv_cache: [blocks, block_size, (1,) 132]
    uint8; weights: [B * next_n, H] fp32; context_lens: [B] int32 (row j of a
    request sees `len - next_n + j + 1` keys) or [B, next_n] (per-row lengths);
    block_tables: [B, max_blocks] int32. `max_seq_len` must bound every
    context length.

    Row `r` holds scores in columns `[0, L_r)` and -inf from `L_r` to the end
    of the request's last key tile; columns past that tile are NOT written
    (the top-k reads only `[0, L_r)`). The work follows the device lengths,
    not W. `out` (optional, [B * next_n, W] fp32 contiguous) is written in
    place, as a CUDA graph's pool buffer is across replays.
    """
    b, next_n, h, d = q.shape
    assert q.dtype == torch.uint8 and d == INDEX_HEAD_DIM
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[-1] == INDEX_ROW_BYTES
    assert weights.shape == (b * next_n, h) and weights.dtype == torch.float32
    rows = b * next_n
    width = paged_logits_width(max_seq_len, max_model_len)
    if out is None:
        out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    assert out.shape == (rows, width) and out.dtype == torch.float32 and out.stride(1) == 1
    if rows == 0 or max_model_len == 0:
        return out
    per_row = context_lens.dim() == 2
    use_f16 = not _INTERPRET and q.is_cuda
    _paged_logits_kernel[paged_logits_grid(b, width)](
        q.contiguous(), weights.contiguous(), kv_cache, kv_cache.stride(0), kv_cache.shape[1],
        context_lens.contiguous(), per_row, block_tables, block_tables.stride(0),
        out, out.stride(0), width,
        NEXT_N=next_n, H=h, BLOCK_H=max(16, triton.next_power_of_2(h)), D=d,
        BLOCK_N=_BLOCK_N, MMA=MMA_TY, USE_F16=use_f16, num_warps=4, num_stages=3,
    )  # fmt: skip
    return out


def indexer_topk_ref(logits: torch.Tensor, lengths: torch.Tensor, topk: int) -> torch.Tensor:
    """Top-k columns per row over the first `lengths[m]` columns, -1 padded,
    ascending column order: the selection of `merlin_persistent_topk`.

    Ties at the cutoff go to the most recent column (the kernel's
    deterministic most-recent-wins policy), so 2049 equal scores select
    columns 1..2048. A row with `lengths[m] <= topk` selects all its columns,
    whatever their scores; columns at or past `lengths[m]` are never selected.
    Scores rank by the kernel's own key (`convert_to_uint32_v2`: sign-flipped
    float bits, so -0.0 ranks below +0.0), not by float comparison.
    """
    from vllm.merlin.nemochonk.dcp_topk_sm86 import ordered_topk_ref

    return ordered_topk_ref(logits, lengths, topk)


# --------------------------------------------------------- CPU references


def indexer_logits_ref(q8, wq, k8, kscale) -> torch.Tensor:
    """fp64: q8 [M,H,128] codes, wq [M,H], k8 [N,128] codes, kscale [N] -> [M,N]."""
    from vllm.merlin.inkling2_fp8kv_sw import decode_e4m3_ref

    q = decode_e4m3_ref(q8).double()
    k = decode_e4m3_ref(k8).double()
    s = torch.relu(torch.einsum("mhd,nd->mhn", q, k))
    return (s * wq.double()[:, :, None]).sum(1) * kscale.double()[None, :]
