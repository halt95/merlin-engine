# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Sliding-window attention of a drafter over paged FP8 (E4M3) KV, without a plan on the CPU.

Every request brings its newest rows; a row at position p attends to ``[p - window_left, length)``,
the rows behind it included. Two kernels: the first cuts the window into splits and gives each its own
running softmax, the second joins the splits. Grid and buffer sizes follow from shapes and
``window_left`` alone and the lengths are read on the card, so a CUDA graph can record the call.
Written for sm_86, which has no FP8 instructions. KV is read as pairs of
bytes: the even and the odd columns go through two products, joined again when they are stored.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import LOG2E, tl, triton

_FP8_SCALE = 256.0  # E4M3FN (bias 7) = raw shifted FP16 (bias 15) * 2^8


@triton.jit
def _u16_lo_to_fp16_scaled(u16, USE_ASM: tl.constexpr):
    """Exact branchless low-byte E4M3FN -> FP16 scaled by 2^-8 (even D-indices)."""
    if USE_ASM:
        return tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 p, t, s;
                prmt.b32 p, $1, 0, 0x4240;
                shl.b32  t, p, 7;
                and.b32  s, t, 0x40004000;
                add.u32  $0, t, s;
            }
            """,
            constraints="=r,r",
            args=[u16],
            dtype=tl.float16,
            is_pure=True,
            pack=2,
        )
    t = (u16 & 0x00FF) << 7
    h = t + (t & 0x4000)
    return h.to(tl.float16, bitcast=True)


@triton.jit
def _u16_hi_to_fp16_scaled(u16, USE_ASM: tl.constexpr):
    """Exact branchless high-byte E4M3FN -> FP16 scaled by 2^-8 (odd D-indices)."""
    if USE_ASM:
        return tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 p, t, s;
                prmt.b32 p, $1, 0, 0x4341;
                shl.b32  t, p, 7;
                and.b32  s, t, 0x40004000;
                add.u32  $0, t, s;
            }
            """,
            constraints="=r,r",
            args=[u16],
            dtype=tl.float16,
            is_pure=True,
            pack=2,
        )
    t = (u16 >> 8) << 7
    h = t + (t & 0x4000)
    return h.to(tl.float16, bitcast=True)


@triton.jit
def _e4m3fn_u8_to_fp16_scaled(u, USE_ASM: tl.constexpr):
    """Fallback uint8 E4M3FN -> FP16 scaled by 2^-8 for odd-stride / non-pow2 D."""
    if USE_ASM:
        return tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 p0, p1, t0, t1, s0, s1;
                prmt.b32 p0, $2, 0, 0x4140;
                shl.b32  t0, p0, 7;
                and.b32  s0, t0, 0x40004000;
                add.u32  $0, t0, s0;
                prmt.b32 p1, $2, 0, 0x4342;
                shl.b32  t1, p1, 7;
                and.b32  s1, t1, 0x40004000;
                add.u32  $1, t1, s1;
            }
            """,
            constraints="=r,=r,r",
            args=[u],
            dtype=tl.float16,
            is_pure=True,
            pack=4,
        )
    u16 = u.to(tl.uint16)
    t = u16 << 7
    h = t + (t & 0x4000)
    return h.to(tl.float16, bitcast=True)


@triton.jit
def _masked_chunk_u16(
    q_ev,
    q_od,
    qk_row_scale,
    m_i,
    l_i,
    acc_ev,
    acc_od,
    kv_head_base,
    bt_row_ptr,
    kv_stride_page,
    kv_stride_tok,
    bt_stride_c,
    tile_start,
    t_min,
    seq_len,
    row_start,
    n_offs,
    hd_offs,
    PAGE_SIZE: tl.constexpr,
    HALF_D: tl.constexpr,
    ALIGNED_PAGE: tl.constexpr,
    USE_ASM: tl.constexpr,
):
    t_offs = tile_start + n_offs
    tok_valid = (t_offs >= t_min) & (t_offs < seq_len)

    if ALIGNED_PAGE:
        page_idx = tile_start // PAGE_SIZE
        in_page_start = tile_start % PAGE_SIZE
        page_id = tl.load(bt_row_ptr + page_idx * bt_stride_c).to(tl.int64)
        tok_base = (
            kv_head_base
            + page_id * kv_stride_page
            + (in_page_start + n_offs)[:, None] * kv_stride_tok
        )
    else:
        page_idx = tl.where(tok_valid, t_offs // PAGE_SIZE, 0)
        in_page = tl.where(tok_valid, t_offs % PAGE_SIZE, 0)
        page_ids = tl.load(bt_row_ptr + page_idx * bt_stride_c, mask=tok_valid, other=0).to(tl.int64)
        tok_base = (
            kv_head_base
            + page_ids[:, None] * kv_stride_page
            + in_page[:, None] * kv_stride_tok
        )

    k_u16 = tl.load(tok_base + hd_offs[None, :], mask=tok_valid[:, None], other=0).to(tl.uint16, bitcast=True)
    v_u16 = tl.load(tok_base + HALF_D + hd_offs[None, :], mask=tok_valid[:, None], other=0).to(tl.uint16, bitcast=True)

    qk = tl.dot(q_ev, tl.trans(_u16_lo_to_fp16_scaled(k_u16, USE_ASM)), out_dtype=tl.float32)
    qk = tl.dot(q_od, tl.trans(_u16_hi_to_fp16_scaled(k_u16, USE_ASM)), acc=qk, out_dtype=tl.float32)
    qk = qk * qk_row_scale[:, None]
    qk_valid = (t_offs[None, :] >= row_start[:, None]) & (t_offs[None, :] < seq_len)
    qk = tl.where(qk_valid, qk, float("-inf"))

    tile_max = tl.max(qk, axis=1)
    m_new = tl.maximum(m_i, tile_max)
    m_new_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new_safe))
    p = tl.math.exp2(qk - m_new_safe[:, None])
    pf = p.to(tl.float16)

    acc_ev = tl.dot(pf, _u16_lo_to_fp16_scaled(v_u16, USE_ASM), acc=acc_ev * alpha[:, None], out_dtype=tl.float32)
    acc_od = tl.dot(pf, _u16_hi_to_fp16_scaled(v_u16, USE_ASM), acc=acc_od * alpha[:, None], out_dtype=tl.float32)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    return m_new, l_i, acc_ev, acc_od


@triton.jit
def _window_attn_stage1_u16_kernel(
    q_ptr,
    kv_i16_ptr,
    bt_ptr,
    seq_lens_ptr,
    out_ptr,
    pm_ptr,
    pl_ptr,
    po_ptr,
    q_stride_tok,
    q_stride_h,
    q_stride_d,
    kv_stride_page,
    kv_stride_kvh,
    kv_stride_tok,
    bt_stride_r,
    bt_stride_c,
    seq_stride,
    pm_stride_r,
    pm_stride_kvh,
    pm_stride_m,
    pm_stride_s,
    po_stride_r,
    po_stride_kvh,
    po_stride_m,
    po_stride_s,
    out_stride_tok,
    out_stride_h,
    qk_scale,
    v_scale,
    window_left,
    ROWS: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    M_TOTAL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HOT_STAGES: tl.constexpr,
    ALIGNED_PAGE: tl.constexpr,
    MULTI_PAGE: tl.constexpr,
    USE_ASM: tl.constexpr,
):
    req_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    comb_id = tl.program_id(2)
    split_id = comb_id % NUM_SPLITS
    m_tile = comb_id // NUM_SPLITS

    m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_TOTAL
    d_offs = tl.arange(0, HEAD_DIM)
    hd_offs = tl.arange(0, HALF_D)

    seq_len = tl.load(seq_lens_ptr + req_id * seq_stride).to(tl.int32)

    if seq_len <= 0:
        if NUM_SPLITS == 1:
            row_i = m_offs // GQA_RATIO
            qh_off = m_offs % GQA_RATIO
            out_ptrs = (
                out_ptr
                + (req_id * ROWS + row_i)[:, None] * out_stride_tok
                + (kv_head * GQA_RATIO + qh_off)[:, None] * out_stride_h
                + d_offs[None, :]
            )
            zeros = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
            tl.store(out_ptrs, zeros.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])
        else:
            pm_offs = (
                req_id * pm_stride_r
                + kv_head * pm_stride_kvh
                + m_offs * pm_stride_m
                + split_id * pm_stride_s
            )
            tl.store(pm_ptr + pm_offs, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=m_mask)
            tl.store(pl_ptr + pm_offs, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
        return

    t_min = tl.maximum(0, seq_len - ROWS - window_left)
    t_full = tl.maximum(0, seq_len - 1 - window_left)
    if ALIGNED_PAGE:
        t_base = (t_min // BLOCK_N) * BLOCK_N
    elif MULTI_PAGE:
        t_base = (t_min // PAGE_SIZE) * PAGE_SIZE
    else:
        t_base = t_min

    span = seq_len - t_base
    num_chunks = tl.cdiv(span, BLOCK_N) if span > 0 else 0

    base_c = num_chunks // NUM_SPLITS
    rem_c = num_chunks % NUM_SPLITS
    c_lo = split_id * base_c + tl.minimum(split_id, rem_c)
    c_hi = c_lo + base_c + (split_id < rem_c).to(tl.int32)

    if c_lo >= c_hi:
        if NUM_SPLITS == 1:
            row_i = m_offs // GQA_RATIO
            qh_off = m_offs % GQA_RATIO
            out_ptrs = (
                out_ptr
                + (req_id * ROWS + row_i)[:, None] * out_stride_tok
                + (kv_head * GQA_RATIO + qh_off)[:, None] * out_stride_h
                + d_offs[None, :]
            )
            zeros = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
            tl.store(out_ptrs, zeros.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])
        else:
            pm_offs = (
                req_id * pm_stride_r
                + kv_head * pm_stride_kvh
                + m_offs * pm_stride_m
                + split_id * pm_stride_s
            )
            tl.store(pm_ptr + pm_offs, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=m_mask)
            tl.store(pl_ptr + pm_offs, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
        return

    row_i = m_offs // GQA_RATIO
    qh_off = m_offs % GQA_RATIO
    row_start = tl.maximum(0, seq_len - ROWS + row_i - window_left)

    q_ptrs = (
        q_ptr
        + (req_id * ROWS + row_i)[:, None] * q_stride_tok
        + (kv_head * GQA_RATIO + qh_off)[:, None] * q_stride_h
        + d_offs[None, :] * q_stride_d
    )
    q_f32 = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
    q_absmax = tl.max(tl.abs(q_f32), axis=1)
    q_row_scale = tl.where(q_absmax > 65000.0, q_absmax * (1.0 / 256.0), 1.0)
    q_fp16 = (q_f32 / q_row_scale[:, None]).to(tl.float16)
    q_ev, q_od = tl.split(tl.reshape(q_fp16, (BLOCK_M, HALF_D, 2)))
    qk_row_scale = qk_scale * q_row_scale

    bt_row_ptr = bt_ptr + req_id * bt_stride_r
    kv_head_base = kv_i16_ptr + kv_head * kv_stride_kvh
    n_offs = tl.arange(0, BLOCK_N)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_ev = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)
    acc_od = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)

    if ALIGNED_PAGE or MULTI_PAGE:
        c_first_inter = tl.cdiv(tl.maximum(0, t_full - t_base), BLOCK_N)
        c_end_inter = span // BLOCK_N
        inter_lo = tl.minimum(tl.maximum(c_lo, c_first_inter), c_hi)
        inter_hi = tl.maximum(tl.minimum(c_hi, c_end_inter), inter_lo)
    else:
        inter_lo = c_hi
        inter_hi = c_hi

    # Phase 1: Prologue masked chunks (cold, num_stages=1).
    for c in tl.range(c_lo, inter_lo, num_stages=1):
        m_i, l_i, acc_ev, acc_od = _masked_chunk_u16(
            q_ev,
            q_od,
            qk_row_scale,
            m_i,
            l_i,
            acc_ev,
            acc_od,
            kv_head_base,
            bt_row_ptr,
            kv_stride_page,
            kv_stride_tok,
            bt_stride_c,
            t_base + c * BLOCK_N,
            t_min,
            seq_len,
            row_start,
            n_offs,
            hd_offs,
            PAGE_SIZE,
            HALF_D,
            ALIGNED_PAGE,
            USE_ASM,
        )

    # Phase 2: Hot branchless unmasked interior loop (100% 16B cp.async.cg + 16-bit ldmatrix).
    if ALIGNED_PAGE:
        for c in tl.range(inter_lo, inter_hi, num_stages=HOT_STAGES):
            tile_start = t_base + c * BLOCK_N
            page_idx = tile_start // PAGE_SIZE
            in_page_start = tile_start % PAGE_SIZE
            page_id = tl.load(bt_row_ptr + page_idx * bt_stride_c).to(tl.int64)
            tok_base = (
                kv_head_base
                + page_id * kv_stride_page
                + (in_page_start + n_offs)[:, None] * kv_stride_tok
            )
            k_u16 = tl.load(tok_base + hd_offs[None, :]).to(tl.uint16, bitcast=True)
            v_u16 = tl.load(tok_base + HALF_D + hd_offs[None, :]).to(tl.uint16, bitcast=True)

            qk = tl.dot(q_ev, tl.trans(_u16_lo_to_fp16_scaled(k_u16, USE_ASM)), out_dtype=tl.float32)
            qk = tl.dot(q_od, tl.trans(_u16_hi_to_fp16_scaled(k_u16, USE_ASM)), acc=qk, out_dtype=tl.float32)
            qk = qk * qk_row_scale[:, None]

            tile_max = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            pf = p.to(tl.float16)

            acc_ev = tl.dot(pf, _u16_lo_to_fp16_scaled(v_u16, USE_ASM), acc=acc_ev * alpha[:, None], out_dtype=tl.float32)
            acc_od = tl.dot(pf, _u16_hi_to_fp16_scaled(v_u16, USE_ASM), acc=acc_od * alpha[:, None], out_dtype=tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
    elif MULTI_PAGE:
        page_off = n_offs // PAGE_SIZE
        in_page_el = (n_offs % PAGE_SIZE)[:, None] * kv_stride_tok
        pages_per_chunk: tl.constexpr = BLOCK_N // PAGE_SIZE
        p_base_start = t_base // PAGE_SIZE
        for c in tl.range(inter_lo, inter_hi, num_stages=HOT_STAGES):
            p_base = p_base_start + c * pages_per_chunk
            page_ids = tl.load(bt_row_ptr + (p_base + page_off) * bt_stride_c).to(tl.int64)
            tok_base = kv_head_base + page_ids[:, None] * kv_stride_page + in_page_el
            k_u16 = tl.load(tok_base + hd_offs[None, :]).to(tl.uint16, bitcast=True)
            v_u16 = tl.load(tok_base + HALF_D + hd_offs[None, :]).to(tl.uint16, bitcast=True)

            qk = tl.dot(q_ev, tl.trans(_u16_lo_to_fp16_scaled(k_u16, USE_ASM)), out_dtype=tl.float32)
            qk = tl.dot(q_od, tl.trans(_u16_hi_to_fp16_scaled(k_u16, USE_ASM)), acc=qk, out_dtype=tl.float32)
            qk = qk * qk_row_scale[:, None]

            tile_max = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            pf = p.to(tl.float16)

            acc_ev = tl.dot(pf, _u16_lo_to_fp16_scaled(v_u16, USE_ASM), acc=acc_ev * alpha[:, None], out_dtype=tl.float32)
            acc_od = tl.dot(pf, _u16_hi_to_fp16_scaled(v_u16, USE_ASM), acc=acc_od * alpha[:, None], out_dtype=tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

    # Phase 3: Epilogue masked chunks (cold, num_stages=1).
    for c in tl.range(inter_hi, c_hi, num_stages=1):
        m_i, l_i, acc_ev, acc_od = _masked_chunk_u16(
            q_ev,
            q_od,
            qk_row_scale,
            m_i,
            l_i,
            acc_ev,
            acc_od,
            kv_head_base,
            bt_row_ptr,
            kv_stride_page,
            kv_stride_tok,
            bt_stride_c,
            t_base + c * BLOCK_N,
            t_min,
            seq_len,
            row_start,
            n_offs,
            hd_offs,
            PAGE_SIZE,
            HALF_D,
            ALIGNED_PAGE,
            USE_ASM,
        )

    acc = tl.reshape(tl.join(acc_ev, acc_od), (BLOCK_M, HEAD_DIM))

    if NUM_SPLITS == 1:
        has_val = l_i > 0.0
        inv_l = tl.where(has_val, v_scale / tl.where(has_val, l_i, 1.0), 0.0)
        out_val = acc * inv_l[:, None]
        out_ptrs = (
            out_ptr
            + (req_id * ROWS + row_i)[:, None] * out_stride_tok
            + (kv_head * GQA_RATIO + qh_off)[:, None] * out_stride_h
            + d_offs[None, :]
        )
        tl.store(out_ptrs, out_val.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])
    else:
        pm_offs = (
            req_id * pm_stride_r
            + kv_head * pm_stride_kvh
            + m_offs * pm_stride_m
            + split_id * pm_stride_s
        )
        tl.store(pm_ptr + pm_offs, m_i, mask=m_mask)
        tl.store(pl_ptr + pm_offs, l_i, mask=m_mask)
        po_ptrs = (
            po_ptr
            + req_id * po_stride_r
            + kv_head * po_stride_kvh
            + m_offs[:, None] * po_stride_m
            + split_id * po_stride_s
            + d_offs[None, :]
        )
        tl.store(po_ptrs, acc, mask=m_mask[:, None])


@triton.jit
def _window_attn_stage1_u8_fallback_kernel(
    q_ptr,
    kv_ptr,
    bt_ptr,
    seq_lens_ptr,
    out_ptr,
    pm_ptr,
    pl_ptr,
    po_ptr,
    q_stride_tok,
    q_stride_h,
    q_stride_d,
    kv_stride_page,
    kv_stride_kvh,
    kv_stride_tok,
    bt_stride_r,
    bt_stride_c,
    seq_stride,
    pm_stride_r,
    pm_stride_kvh,
    pm_stride_m,
    pm_stride_s,
    po_stride_r,
    po_stride_kvh,
    po_stride_m,
    po_stride_s,
    out_stride_tok,
    out_stride_h,
    qk_scale,
    v_scale,
    window_left,
    ROWS: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    M_TOTAL: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    USE_ASM: tl.constexpr,
):
    """General uint8 fallback for non-pow2 HEAD_DIM or odd byte strides."""
    req_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    comb_id = tl.program_id(2)
    split_id = comb_id % NUM_SPLITS
    m_tile = comb_id // NUM_SPLITS

    m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_TOTAL
    d_offs = tl.arange(0, HEAD_DIM_PAD)
    d_mask = d_offs < HEAD_DIM

    seq_len = tl.load(seq_lens_ptr + req_id * seq_stride).to(tl.int32)
    t_min = tl.maximum(0, seq_len - ROWS - window_left)
    span = tl.maximum(0, seq_len - t_min)
    num_chunks = tl.cdiv(span, BLOCK_N) if (seq_len > 0 and span > 0) else 0
    base_c = num_chunks // NUM_SPLITS
    rem_c = num_chunks % NUM_SPLITS
    c_lo = split_id * base_c + tl.minimum(split_id, rem_c)
    c_hi = c_lo + base_c + (split_id < rem_c).to(tl.int32)

    row_i = m_offs // GQA_RATIO
    qh_off = m_offs % GQA_RATIO
    if c_lo >= c_hi:
        if NUM_SPLITS == 1:
            out_ptrs = (
                out_ptr
                + (req_id * ROWS + row_i)[:, None] * out_stride_tok
                + (kv_head * GQA_RATIO + qh_off)[:, None] * out_stride_h
                + d_offs[None, :]
            )
            tl.store(out_ptrs, tl.zeros((BLOCK_M, HEAD_DIM_PAD), dtype=tl.float32).to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])
        else:
            pm_offs = req_id * pm_stride_r + kv_head * pm_stride_kvh + m_offs * pm_stride_m + split_id * pm_stride_s
            tl.store(pm_ptr + pm_offs, tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32), mask=m_mask)
            tl.store(pl_ptr + pm_offs, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
        return

    row_start = tl.maximum(0, seq_len - ROWS + row_i - window_left)
    q_ptrs = (
        q_ptr
        + (req_id * ROWS + row_i)[:, None] * q_stride_tok
        + (kv_head * GQA_RATIO + qh_off)[:, None] * q_stride_h
        + d_offs[None, :] * q_stride_d
    )
    q_f32 = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
    q_absmax = tl.max(tl.abs(q_f32), axis=1)
    q_row_scale = tl.where(q_absmax > 65000.0, q_absmax * (1.0 / 256.0), 1.0)
    q_fp16 = (q_f32 / q_row_scale[:, None]).to(tl.float16)
    qk_row_scale = qk_scale * q_row_scale

    bt_row_ptr = bt_ptr + req_id * bt_stride_r
    kv_head_base = kv_ptr + kv_head * kv_stride_kvh
    n_offs = tl.arange(0, BLOCK_N)
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM_PAD), dtype=tl.float32)

    for c in range(c_lo, c_hi):
        t_offs = t_min + c * BLOCK_N + n_offs
        tok_valid = (t_offs >= t_min) & (t_offs < seq_len)
        page_idx = tl.where(tok_valid, t_offs // PAGE_SIZE, 0)
        in_page = tl.where(tok_valid, t_offs % PAGE_SIZE, 0)
        page_ids = tl.load(bt_row_ptr + page_idx * bt_stride_c, mask=tok_valid, other=0).to(tl.int64)
        tok_base = kv_head_base + page_ids[:, None] * kv_stride_page + in_page[:, None] * kv_stride_tok
        load_mask = tok_valid[:, None] & d_mask[None, :]
        k_u8 = tl.load(tok_base + d_offs[None, :], mask=load_mask, other=0)
        v_u8 = tl.load(tok_base + HEAD_DIM + d_offs[None, :], mask=load_mask, other=0)
        qk = tl.dot(q_fp16, tl.trans(_e4m3fn_u8_to_fp16_scaled(k_u8, USE_ASM)), out_dtype=tl.float32) * qk_row_scale[:, None]
        qk = tl.where((t_offs[None, :] >= row_start[:, None]) & (t_offs[None, :] < seq_len), qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_new_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new_safe))
        p = tl.math.exp2(qk - m_new_safe[:, None])
        acc = tl.dot(p.to(tl.float16), _e4m3fn_u8_to_fp16_scaled(v_u8, USE_ASM), acc=acc * alpha[:, None], out_dtype=tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    if NUM_SPLITS == 1:
        has_val = l_i > 0.0
        inv_l = tl.where(has_val, v_scale / tl.where(has_val, l_i, 1.0), 0.0)
        out_ptrs = (
            out_ptr
            + (req_id * ROWS + row_i)[:, None] * out_stride_tok
            + (kv_head * GQA_RATIO + qh_off)[:, None] * out_stride_h
            + d_offs[None, :]
        )
        tl.store(out_ptrs, (acc * inv_l[:, None]).to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])
    else:
        pm_offs = req_id * pm_stride_r + kv_head * pm_stride_kvh + m_offs * pm_stride_m + split_id * pm_stride_s
        tl.store(pm_ptr + pm_offs, m_i, mask=m_mask)
        tl.store(pl_ptr + pm_offs, l_i, mask=m_mask)
        po_ptrs = (
            po_ptr
            + req_id * po_stride_r
            + kv_head * po_stride_kvh
            + m_offs[:, None] * po_stride_m
            + split_id * po_stride_s
            + d_offs[None, :]
        )
        tl.store(po_ptrs, acc, mask=m_mask[:, None] & d_mask[None, :])


@triton.jit
def _window_attn_stage2_kernel(
    pm_ptr,
    pl_ptr,
    po_ptr,
    out_ptr,
    pm_stride_r,
    pm_stride_kvh,
    pm_stride_m,
    pm_stride_s,
    po_stride_r,
    po_stride_kvh,
    po_stride_m,
    po_stride_s,
    out_stride_tok,
    out_stride_h,
    v_scale,
    ROWS: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    M_TOTAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    M_BLOCK: tl.constexpr,
    NEED_D_MASK: tl.constexpr,
):
    req_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    m_group = tl.program_id(2)

    s_offs = tl.arange(0, SPLITS_PAD)
    s_mask = s_offs < NUM_SPLITS
    d_offs = tl.arange(0, HEAD_DIM_PAD)
    d_mask = d_offs < HEAD_DIM

    pm_head = req_id * pm_stride_r + kv_head * pm_stride_kvh
    po_head = req_id * po_stride_r + kv_head * po_stride_kvh

    for dm in tl.static_range(M_BLOCK):
        m_idx = m_group * M_BLOCK + dm
        if m_idx < M_TOTAL:
            pm_base = pm_head + m_idx * pm_stride_m
            m_s = tl.load(pm_ptr + pm_base + s_offs * pm_stride_s, mask=s_mask, other=float("-inf"))
            l_s = tl.load(pl_ptr + pm_base + s_offs * pm_stride_s, mask=s_mask, other=0.0)

            m_global = tl.max(m_s, axis=0)
            valid_s = s_mask & (l_s > 0.0)
            m_global_safe = tl.where(m_global == float("-inf"), 0.0, m_global)
            w_s = tl.where(valid_s, tl.math.exp2(m_s - m_global_safe), 0.0)
            l_global = tl.sum(w_s * l_s, axis=0)

            po_base = po_head + m_idx * po_stride_m
            po_ptrs = po_base + s_offs[:, None] * po_stride_s + d_offs[None, :]
            load_mask = valid_s[:, None] & d_mask[None, :] if NEED_D_MASK else valid_s[:, None]
            o_s = tl.load(po_ptr + po_ptrs, mask=load_mask, other=0.0)
            o_sum = tl.sum(o_s * w_s[:, None], axis=0)

            has_val = l_global > 0.0
            inv_l = tl.where(has_val, v_scale / tl.where(has_val, l_global, 1.0), 0.0)
            out_val = o_sum * inv_l

            row_i = m_idx // GQA_RATIO
            qh_off = m_idx % GQA_RATIO
            out_ptrs = (
                out_ptr
                + (req_id * ROWS + row_i) * out_stride_tok
                + (kv_head * GQA_RATIO + qh_off) * out_stride_h
                + d_offs
            )
            if NEED_D_MASK:
                tl.store(out_ptrs, out_val.to(out_ptr.dtype.element_ty), mask=d_mask)
            else:
                tl.store(out_ptrs, out_val.to(out_ptr.dtype.element_ty))


def _select_config(
    num_reqs: int,
    rows: int,
    num_kv_heads: int,
    gqa_ratio: int,
    page_size: int,
    window_left: int,
    override: dict | None = None,
) -> tuple[int, int, int, int, int]:
    """Choose (block_m, block_n, num_splits, num_warps, num_stages) statically.

    Depends only on tensor shapes and window_left (CUDA-graph safe).
    Tuned for RTX 3090 (sm_86, 82 SMs) with even/odd uint16 D-split:
      - BLOCK_N = 32, num_warps = 4, num_stages = 3 across all tiles:
        BM=16 -> ~77-96 regs (5-6 CTAs/SM), BM=32 -> ~109-128 regs (4 CTAs/SM),
        BM=64 -> ~165 regs (3 CTAs/SM, warpsPerCTA=[4,1], bar=2!), 0/0 spills.
      - Split counts align total CTAs to 82-SM wave multiples (164 / 246 / 328)
        while capping FP32 Stage-2 workspace on BM=64.
    """
    m_total = rows * gqa_ratio
    block_m = min(64, max(16, triton.next_power_of_2(m_total)))
    num_m_tiles = triton.cdiv(m_total, block_m)
    max_window_toks = max(1, int(window_left) + rows)

    block_n = 32 if max_window_toks >= 32 else 16
    num_warps = 4
    num_stages = 3

    base_ctas = num_reqs * num_kv_heads * num_m_tiles
    min_toks_per_split = max(block_n * 2, 64)

    if max_window_toks <= min_toks_per_split:
        num_splits = 1
    else:
        max_splits = min(32, max(1, max_window_toks // min_toks_per_split))
        if block_m >= 64:
            # BM=64 (3 CTAs/SM, larger FP32 po): target 2 waves (164) for 1-5 reqs,
            # 3 waves (246) for 6-8 reqs -> splits 20/10/6/5/4/5/4/3 for 1..8 reqs.
            target = 164 if base_ctas <= 40 else 246
            num_splits = min(max_splits, max(1, target // base_ctas))
        else:
            # BM<=32 (4-6 CTAs/SM, small po): target 2 waves (164) for 1-2 reqs,
            # 3-4 waves (246-328) for 3-8 reqs -> splits 20/10/10/10/6/5/4/5.
            if base_ctas <= 16:
                target = 164
            elif base_ctas in (24, 40, 48, 56):
                target = 246
            else:
                target = 328
            num_splits = min(max_splits, max(1, target // base_ctas))

    if override:
        block_m = int(override.get("block_m", block_m))
        if "block_n" in override:
            block_n = int(override["block_n"])
        elif "sub_n" in override:
            block_n = int(override["sub_n"])
        num_splits = int(override.get("num_splits", num_splits))
        num_warps = int(override.get("num_warps", num_warps))
        num_stages = int(override.get("num_stages", num_stages))

    return block_m, block_n, num_splits, num_warps, num_stages


def _get_workspace(
    device: torch.device,
    num_reqs: int,
    num_kv_heads: int,
    m_total: int,
    num_splits: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The splits' best scores, weight sums and weighted values. Allocated per call: under graph capture
    they come from the graph's pool and keep their addresses, outside it they go back to the allocator."""
    stats = (num_reqs, num_kv_heads, m_total, num_splits)
    pm = torch.empty(stats, dtype=torch.float32, device=device)
    pl = torch.empty(stats, dtype=torch.float32, device=device)
    po = torch.empty((*stats, head_dim), dtype=torch.float32, device=device)
    return pm, pl, po


def window_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    window_left: int,
    scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    *,
    _config_override: dict | None = None,
) -> None:
    """Compute non-causal sliding-window attention over a paged FP8 E4M3FN KV cache.

    Writes the result in place into ``output``.
    """
    if not output.is_contiguous():
        raise ValueError("output must be contiguous in one block of memory")
    if output.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"output must be bfloat16 or float32, got {output.dtype}")
    if output.numel() != query.numel():
        raise ValueError(
            f"output must have the same number of elements as query ({query.numel()}), got {output.numel()}"
        )
    if query.ndim != 3:
        raise ValueError(f"query must be 3D [requests*rows, heads, D], got shape {tuple(query.shape)}")
    if query.dtype != torch.bfloat16:
        raise ValueError(f"query must be bfloat16, got {query.dtype}")
    if kv_cache.ndim != 4:
        raise ValueError(f"kv_cache must be 4D [pages, kvh, page_size, 2*D], got shape {tuple(kv_cache.shape)}")
    if kv_cache.stride(-1) != 1:
        raise ValueError("kv_cache last dimension must be contiguous")
    if kv_cache.element_size() != 1:
        raise ValueError(f"kv_cache must be 1 byte per element (FP8 E4M3FN / uint8), got {kv_cache.dtype}")
    if seq_lens.ndim != 1:
        raise ValueError(f"seq_lens must be 1D [requests], got shape {tuple(seq_lens.shape)}")

    num_reqs = seq_lens.shape[0]
    if num_reqs == 0:
        return

    total_rows, num_q_heads, head_dim = query.shape
    if total_rows % num_reqs != 0:
        raise ValueError(f"query.shape[0] ({total_rows}) must be a multiple of seq_lens.shape[0] ({num_reqs})")
    rows = total_rows // num_reqs

    _, num_kv_heads, page_size, two_d = kv_cache.shape
    if two_d != 2 * head_dim:
        raise ValueError(f"kv_cache last dim ({two_d}) must equal 2 * D ({2 * head_dim})")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"query heads ({num_q_heads}) must be a multiple of KV heads ({num_kv_heads})")
    gqa_ratio = num_q_heads // num_kv_heads
    m_total = rows * gqa_ratio

    kv_u8 = kv_cache.view(torch.uint8)
    out_3d = output.view(total_rows, num_q_heads, head_dim)

    block_m, block_n, num_splits, num_warps, num_stages = _select_config(
        num_reqs=num_reqs,
        rows=rows,
        num_kv_heads=num_kv_heads,
        gqa_ratio=gqa_ratio,
        page_size=page_size,
        window_left=int(window_left),
        override=_config_override,
    )

    num_m_tiles = triton.cdiv(m_total, block_m)
    head_dim_pad = triton.next_power_of_2(head_dim)
    need_d_mask = head_dim != head_dim_pad
    aligned_page = (page_size % block_n) == 0
    multi_page = (not aligned_page) and (block_n % page_size == 0)

    qk_scale = float(scale) * float(k_scale) * _FP8_SCALE * LOG2E
    v_scale_f = float(v_scale) * _FP8_SCALE
    win_left = int(window_left)
    use_asm = (
        query.device.type == "cuda"
        and not triton.knobs.runtime.interpret
        and torch.version.hip is None
    )

    can_u16 = (
        (not need_d_mask)
        and (head_dim >= 32)
        and (kv_u8.stride(0) % 2 == 0)
        and (kv_u8.stride(1) % 2 == 0)
        and (kv_u8.stride(2) % 2 == 0)
        and (kv_u8.data_ptr() % 2 == 0)
    )

    if num_splits == 1:
        dummy = torch.empty(0, dtype=torch.float32, device=query.device)
        pm = pl = po = dummy
        pm_strides = (0, 0, 0, 0)
        po_strides = (0, 0, 0, 0)
    else:
        pm, pl, po = _get_workspace(query.device, num_reqs, num_kv_heads, m_total, num_splits, head_dim)
        pm_strides = (pm.stride(0), pm.stride(1), pm.stride(2), pm.stride(3))
        po_strides = (po.stride(0), po.stride(1), po.stride(2), po.stride(3))

    grid1 = (num_reqs, num_kv_heads, num_m_tiles * num_splits)
    if can_u16:
        kv_i16 = kv_u8.view(torch.int16)
        _window_attn_stage1_u16_kernel[grid1](
            query,
            kv_i16,
            block_table,
            seq_lens,
            out_3d,
            pm,
            pl,
            po,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            kv_i16.stride(0),
            kv_i16.stride(1),
            kv_i16.stride(2),
            block_table.stride(0),
            block_table.stride(1),
            seq_lens.stride(0),
            pm_strides[0],
            pm_strides[1],
            pm_strides[2],
            pm_strides[3],
            po_strides[0],
            po_strides[1],
            po_strides[2],
            po_strides[3],
            out_3d.stride(0),
            out_3d.stride(1),
            qk_scale,
            v_scale_f,
            win_left,
            ROWS=rows,
            GQA_RATIO=gqa_ratio,
            M_TOTAL=m_total,
            PAGE_SIZE=page_size,
            HEAD_DIM=head_dim,
            HALF_D=head_dim // 2,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            NUM_SPLITS=num_splits,
            HOT_STAGES=num_stages,
            ALIGNED_PAGE=aligned_page,
            MULTI_PAGE=multi_page,
            USE_ASM=use_asm,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _window_attn_stage1_u8_fallback_kernel[grid1](
            query,
            kv_u8,
            block_table,
            seq_lens,
            out_3d,
            pm,
            pl,
            po,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            kv_u8.stride(0),
            kv_u8.stride(1),
            kv_u8.stride(2),
            block_table.stride(0),
            block_table.stride(1),
            seq_lens.stride(0),
            pm_strides[0],
            pm_strides[1],
            pm_strides[2],
            pm_strides[3],
            po_strides[0],
            po_strides[1],
            po_strides[2],
            po_strides[3],
            out_3d.stride(0),
            out_3d.stride(1),
            qk_scale,
            v_scale_f,
            win_left,
            ROWS=rows,
            GQA_RATIO=gqa_ratio,
            M_TOTAL=m_total,
            PAGE_SIZE=page_size,
            HEAD_DIM=head_dim,
            HEAD_DIM_PAD=head_dim_pad,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            NUM_SPLITS=num_splits,
            USE_ASM=use_asm,
            num_warps=num_warps,
            num_stages=2,
        )

    if num_splits > 1:
        splits_pad = triton.next_power_of_2(num_splits)
        total_m = num_reqs * num_kv_heads * m_total
        if total_m <= 128:
            m_block = 2
        elif total_m <= 512:
            m_block = 4
        elif total_m <= 1024:
            m_block = 8
        else:
            m_block = 16
        m_block = min(m_block, max(1, triton.next_power_of_2(m_total)))
        grid2 = (num_reqs, num_kv_heads, triton.cdiv(m_total, m_block))
        _window_attn_stage2_kernel[grid2](
            pm,
            pl,
            po,
            out_3d,
            pm_strides[0],
            pm_strides[1],
            pm_strides[2],
            pm_strides[3],
            po_strides[0],
            po_strides[1],
            po_strides[2],
            po_strides[3],
            out_3d.stride(0),
            out_3d.stride(1),
            v_scale_f,
            ROWS=rows,
            GQA_RATIO=gqa_ratio,
            M_TOTAL=m_total,
            HEAD_DIM=head_dim,
            HEAD_DIM_PAD=head_dim_pad,
            NUM_SPLITS=num_splits,
            SPLITS_PAD=splits_pad,
            M_BLOCK=m_block,
            NEED_D_MASK=need_d_mask,
            num_warps=4 if splits_pad >= 16 else 2,
            num_stages=1,
        )
