# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 / Hy4.1 Flash high-row (--swarm) causal multi-row SWA MLA decode kernel.

Opt-in behind ``MERLIN_HY4_SWA_MULTIROW=1`` (strict 0/1, default off).
Targets high-row batched decode/verify shapes (``33..64`` total rows, ``<= 16``
rows/req: ``8x6``, ``8x8``, ``--swarm``); lower row counts
(``1..32``) stay on ``sparse_mla_decode`` / ``Hy4TritonSWAImpl``.

Packs consecutive decode/verify rows of one request with a head group into a
single pass over the request's contiguous causal sliding window in the paged
656-byte ``fp8_ds_mla`` latent KV cache (512 FP8 E4M3FN latent bytes + 4 FP32
group scales + 64 BF16 RoPE elements):

- Reads each latent KV tile ONCE as ``uint16`` pairs and reuses the packed
  bytes in registers for both ``Q @ K^T`` and ``P @ V`` using the exact
  branchless even/odd PTX ``prmt.b32`` E4M3FN unpack (gated by ``USE_ASM`` for
  Triton CPU interpreter safety), with split-P (FP16 ``hi`` + BF16 ``lo``
  two-dot PV and FP32 accumulation, matching ``hy4_kernels.py``
  ``p_mode="split"`` while preserving tiny tail probabilities down to BF16
  normal range) so pre-BF16 FP32 accuracy matches ``sparse_mla_decode``.
- Splits the sliding window (not the full sequence) across fixed shares whose
  count drops as request count rises, avoiding SM oversubscription at
  multi-request while keeping grids dependent only on static shapes and
  ``window_size`` (FULL CUDA graph safe; lengths and per-request spans read
  on device from ``seq_lens`` and ``query_start_loc``).
- Reads ``query_start_loc`` on device so uniform, FULL-graph padded, ragged
  mixed-row-count batches, and variable verify-width transitions (e.g. 6 rows
  followed by 4 rows) all compute exact per-row causal positions and bounds.
- Borrows Stage-1 split scratch from the existing boot-reserved
  ``hy4_kernels._SPARSE_WORKSPACE`` (zero extra persistent VRAM).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.merlin import hy4_kernels as _hy4_kernels
from vllm.merlin.drafter_window_kernel import (
    _u16_hi_to_fp16_scaled,
    _u16_lo_to_fp16_scaled,
)
from vllm.triton_utils import LOG2E, tl, triton
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

logger = init_logger(__name__)

SWA_MULTIROW_ENV = "MERLIN_HY4_SWA_MULTIROW"

# Explicit admission bounds for Hy4TritonSWAImpl high-row (--swarm) SWA decode:
# - 1..32 total rows stay on sparse_mla_decode / Hy4TritonSWAImpl.
# - 33..64 total rows (with <= 16 rows/req; 8x6, 8x8, --swarm) enter
#   this kernel; above 64 rows prefill kernels take over.
SWA_MULTIROW_MIN_ROWS = 33
SWA_MULTIROW_MAX_ROWS = 64
SWA_MULTIROW_MAX_ROWS_PER_REQ = 16

LATENT_DIM = 512
ROPE_DIM = 64
HEAD_DIM = LATENT_DIM + ROPE_DIM  # 576
PACKED_ROW_BYTES = 656
KV_I16_STRIDE_T = PACKED_ROW_BYTES // 2  # 328 int16s (656 B = 41 * 16 B)
KV_F32_STRIDE_T = PACKED_ROW_BYTES // 4  # 164 float32s (656 B = 41 * 16 B)
KV_BF16_STRIDE_T = PACKED_ROW_BYTES // 2  # 328 bfloat16s (656 B = 41 * 16 B)
GROUP_DIM = 128
HALF_GROUP_DIM = 64

DEFAULT_HEAD_GROUP = 16
SUPPORTED_HEAD_GROUPS = (8, 16, 32)
SM86_WAVE_CTAS = 82  # 82 SMs on RTX 3090; 8 warps at >128 regs/thread = 1 CTA/SM

_FP8_SCALE = tl.constexpr(256.0)
_LN2 = tl.constexpr(0.6931471805599453)
_LOG2E = tl.constexpr(float(LOG2E))

_SWA_MULTIROW_LOGGED = False


def swa_multirow_enabled() -> bool:
    """Strict 0/1 check for MERLIN_HY4_SWA_MULTIROW (default off)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered(SWA_MULTIROW_ENV))


def reset_swa_multirow_log() -> None:
    """Reset the one-shot ran-proof log flag (for unit tests)."""
    global _SWA_MULTIROW_LOGGED
    _SWA_MULTIROW_LOGGED = False


def select_config(
    num_reqs: int,
    max_rows_per_req: int,
    num_heads: int,
    page_size: int,
    window_size: int,
    *,
    override: dict | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Choose ``(head_group, block_m, block_n, num_splits, num_warps, num_stages)``.

    Depends strictly on static tensor shapes and ``window_size`` (FULL CUDA
    graph safe). Defaults target RTX 3090 (sm_86, 82 SMs, 64K regs/SM) on
    high-row ``--swarm`` shapes (``33..64`` total rows):
      - ``head_group = 16`` when ``num_heads >= 16`` (packs 2 query rows x 16
        heads per ``block_m = 32`` CTA for 2x KV reuse across consecutive rows,
        the measured winner across all ``33..64`` shapes on RTX 3090).
      - ``block_n = 64`` when ``page_size >= 64`` (multiple of 64) and
        ``window_size >= 64`` (standard Hy4.1 Flash ``page=64, W=512``: one
        full page per tile, 9..10 tiles/window); falls back to ``32`` or ``16``
        for smaller pages/windows.
      - ``block_m <= 32`` keeps ``Q`` in registers (``16`` at 1 row/req with 4
        warps, ``32`` at >= 2 rows/req with 8 warps); ``block_m = 64``
        (sweepable) streams ``Q`` from L1 per group to avoid register spills.
      - ``num_stages = 2`` only when both ``block_m <= 32`` and
        ``block_n <= 32``; larger tiles (``block_n = 64`` or ``block_m = 64``)
        cap at ``num_stages = 1`` to stay within the GA102 101,376 B shared
        memory limit.
      - ``num_splits`` snaps down to the power-of-two ladder ``(8, 4, 2, 1)``
        within one 82-CTA wave (e.g. ``6x6`` -> 36 base CTAs, ``splits = 2``;
        ``8x6`` -> 48 base CTAs, ``splits = 1``; ``8x8`` -> 64 base CTAs,
        ``splits = 1``), capping boot compile-ahead at 3 variants for standard
        Hy4.1 Flash ``H=32, page=64, W=512``.
    """
    if num_heads >= DEFAULT_HEAD_GROUP:
        head_group = DEFAULT_HEAD_GROUP
    elif num_heads >= 8:
        head_group = 8
    else:
        head_group = max(1, triton.next_power_of_2(num_heads))

    if override and "head_group" in override:
        head_group = int(override["head_group"])
        if head_group < 1 or (head_group & (head_group - 1)) != 0:
            raise ValueError(f"head_group must be a positive power of 2, got {head_group}")

    m_per_group = max(1, int(max_rows_per_req) * head_group)
    block_m = min(32, max(16, triton.next_power_of_2(m_per_group)))
    if override and "block_m" in override:
        block_m = int(override["block_m"])
        if block_m not in (16, 32, 64):
            raise ValueError(f"block_m must be 16, 32, or 64, got {block_m}")

    max_window_toks = max(1, int(window_size) + int(max_rows_per_req) - 1)
    if (
        page_size >= 64
        and page_size % 64 == 0
        and window_size >= 64
        and max_window_toks >= 64
    ):
        block_n = 64
    elif page_size >= 32 and page_size % 32 == 0 and max_window_toks >= 32:
        block_n = 32
    elif max_window_toks >= 32:
        block_n = 32
    else:
        block_n = 16
    if override and "block_n" in override:
        block_n = int(override["block_n"])
        if block_n not in (16, 32, 64):
            raise ValueError(f"block_n must be 16, 32, or 64, got {block_n}")

    num_warps = 8 if block_m >= 32 else 4
    num_stages = 2 if (block_m <= 32 and block_n <= 32) else 1

    num_head_groups = triton.cdiv(num_heads, head_group)
    num_m_tiles = triton.cdiv(m_per_group, block_m)
    base_ctas = max(1, int(num_reqs) * num_head_groups * num_m_tiles)
    aligned_page = (int(page_size) % block_n) == 0
    max_chunks = max(
        1,
        triton.cdiv(
            max_window_toks + (block_n - 1 if aligned_page else 0),
            block_n,
        ),
    )
    max_splits = min(8, max(1, max_chunks // 2))

    if max_chunks <= 2:
        num_splits = 1
    else:
        budget_splits = max(1, min(max_splits, SM86_WAVE_CTAS // base_ctas))
        if budget_splits >= 8:
            num_splits = 8
        elif budget_splits >= 4:
            num_splits = 4
        elif budget_splits >= 2:
            num_splits = 2
        else:
            num_splits = 1

    if override:
        if "num_splits" in override:
            num_splits = int(override["num_splits"])
            if not (1 <= num_splits <= 32):
                raise ValueError(f"num_splits must be in 1..32, got {num_splits}")
        if "num_warps" in override:
            num_warps = int(override["num_warps"])
        if "num_stages" in override:
            num_stages = int(override["num_stages"])

    return head_group, block_m, block_n, num_splits, num_warps, num_stages


def _select_stage2_m_block(
    num_reqs: int,
    num_head_groups: int,
    m_per_group: int,
) -> int:
    """Choose Stage-2 ``M_BLOCK`` for a split-join launch."""
    total_m = num_reqs * num_head_groups * m_per_group
    if total_m <= 128:
        m_block = 4
    elif total_m <= 512:
        m_block = 8
    else:
        m_block = 16
    return min(m_block, max(1, triton.next_power_of_2(m_per_group)))


def _get_swa_workspace(
    device: torch.device,
    num_reqs: int,
    num_head_groups: int,
    m_per_group: int,
    num_splits: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Borrow split workspace from ``hy4_kernels._SPARSE_WORKSPACE`` (0 extra VRAM).

    Falls back to per-call allocations (which CUDA graph capture keeps in the
    graph pool) when standalone callers did not reserve ``_SPARSE_WORKSPACE``.
    """
    stats = (num_reqs, num_head_groups, m_per_group, num_splits)
    total_entries = num_reqs * num_head_groups * m_per_group * num_splits
    pl_offset = ((total_entries + 3) // 4) * 4  # keep pl 16-byte aligned
    key = (device.type, device.index)
    have = _hy4_kernels._SPARSE_WORKSPACE.get(key)
    if (
        have is not None
        and have[0].numel() >= total_entries * LATENT_DIM
        and have[1].numel() >= pl_offset + total_entries
    ):
        po = have[0][: total_entries * LATENT_DIM].view(*stats, LATENT_DIM)
        pm = have[1][:total_entries].view(*stats)
        pl = have[1][pl_offset : pl_offset + total_entries].view(*stats)
        return pm, pl, po
    pm = torch.empty(stats, dtype=torch.float32, device=device)
    pl = torch.empty(stats, dtype=torch.float32, device=device)
    po = torch.empty((*stats, LATENT_DIM), dtype=torch.float32, device=device)
    return pm, pl, po


@triton.jit
def _load_q_group_fp16(
    q_base,
    group_idx: tl.constexpr,
    g_offs,
    inv_q_scale,
    m_live,
    BLOCK_M: tl.constexpr,
):
    # inv_q_scale is an exact power of two (2^-e), so scaling BF16 queries into
    # FP16 shifts only the exponent with zero mantissa loss.
    q_f32 = tl.load(
        q_base + group_idx * 128 + g_offs[None, :],
        mask=m_live[:, None],
        other=0.0,
    ).to(tl.float32)
    q_fp16 = (q_f32 * inv_q_scale[:, None]).to(tl.float16)
    return tl.split(tl.reshape(q_fp16, (BLOCK_M, 64, 2)))


@triton.jit
def _masked_chunk_hy4_u16(
    q_base,
    inv_q_scale,
    q0_ev,
    q0_od,
    q1_ev,
    q1_od,
    q2_ev,
    q2_od,
    q3_ev,
    q3_od,
    qr,
    qk_nope_scale,
    qk_rope_scale,
    m_i,
    l_i,
    acc0_ev,
    acc0_od,
    acc1_ev,
    acc1_od,
    acc2_ev,
    acc2_od,
    acc3_ev,
    acc3_od,
    kv_i16_ptr,
    kv_f32_ptr,
    kv_bf16_ptr,
    bt_row_ptr,
    kv_i16_sp,
    kv_f32_sp,
    kv_bf16_sp,
    bt_stride_c,
    tile_start,
    t_min,
    seq_len,
    row_lo,
    row_hi,
    m_live,
    n_offs,
    hd_offs,
    g_offs,
    r_offs,
    s_offs,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CONTIGUOUS_PAGES: tl.constexpr,
    KV_I16_STRIDE_T: tl.constexpr,
    KV_F32_STRIDE_T: tl.constexpr,
    KV_BF16_STRIDE_T: tl.constexpr,
    ALIGNED_PAGE: tl.constexpr,
    KEEP_Q_IN_REGS: tl.constexpr,
    USE_ASM: tl.constexpr,
    DOT_ROPE_FP32: tl.constexpr,
    SPLIT_P: tl.constexpr = True,
):
    t_offs = tile_start + n_offs
    tok_valid = (t_offs >= t_min) & (t_offs < seq_len)

    if ALIGNED_PAGE:
        page_idx = tile_start // PAGE_SIZE
        in_page = (tile_start % PAGE_SIZE + n_offs).to(tl.int64)
        page_id = tl.load(bt_row_ptr + page_idx * bt_stride_c).to(tl.int64)
        if CONTIGUOUS_PAGES:
            tok_i16 = (
                kv_i16_ptr
                + page_id * (PAGE_SIZE * KV_I16_STRIDE_T)
                + in_page[:, None] * KV_I16_STRIDE_T
            )
            tok_f32 = (
                kv_f32_ptr
                + page_id * (PAGE_SIZE * KV_F32_STRIDE_T)
                + in_page[:, None] * KV_F32_STRIDE_T
            )
            tok_bf16 = (
                kv_bf16_ptr
                + page_id * (PAGE_SIZE * KV_BF16_STRIDE_T)
                + in_page[:, None] * KV_BF16_STRIDE_T
            )
        else:
            tok_i16 = (
                kv_i16_ptr + page_id * kv_i16_sp + in_page[:, None] * KV_I16_STRIDE_T
            )
            tok_f32 = (
                kv_f32_ptr + page_id * kv_f32_sp + in_page[:, None] * KV_F32_STRIDE_T
            )
            tok_bf16 = (
                kv_bf16_ptr
                + page_id * kv_bf16_sp
                + in_page[:, None] * KV_BF16_STRIDE_T
            )
    else:
        page_idx = tl.where(tok_valid, t_offs // PAGE_SIZE, 0)
        in_page = tl.where(tok_valid, t_offs % PAGE_SIZE, 0).to(tl.int64)
        page_ids = tl.load(
            bt_row_ptr + page_idx * bt_stride_c, mask=tok_valid, other=0
        ).to(tl.int64)
        if CONTIGUOUS_PAGES:
            tok_i16 = (
                kv_i16_ptr
                + page_ids[:, None] * (PAGE_SIZE * KV_I16_STRIDE_T)
                + in_page[:, None] * KV_I16_STRIDE_T
            )
            tok_f32 = (
                kv_f32_ptr
                + page_ids[:, None] * (PAGE_SIZE * KV_F32_STRIDE_T)
                + in_page[:, None] * KV_F32_STRIDE_T
            )
            tok_bf16 = (
                kv_bf16_ptr
                + page_ids[:, None] * (PAGE_SIZE * KV_BF16_STRIDE_T)
                + in_page[:, None] * KV_BF16_STRIDE_T
            )
        else:
            tok_i16 = (
                kv_i16_ptr
                + page_ids[:, None] * kv_i16_sp
                + in_page[:, None] * KV_I16_STRIDE_T
            )
            tok_f32 = (
                kv_f32_ptr
                + page_ids[:, None] * kv_f32_sp
                + in_page[:, None] * KV_F32_STRIDE_T
            )
            tok_bf16 = (
                kv_bf16_ptr
                + page_ids[:, None] * kv_bf16_sp
                + in_page[:, None] * KV_BF16_STRIDE_T
            )

    # Prefetch all 4 latent groups, the 4 FP32 scales (single 16-byte load),
    # and RoPE keys before the first tl.dot to hide global memory latency.
    u0 = tl.load(tok_i16 + hd_offs[None, :], mask=tok_valid[:, None], other=0).to(
        tl.uint16, bitcast=True
    )
    u1 = tl.load(tok_i16 + 64 + hd_offs[None, :], mask=tok_valid[:, None], other=0).to(
        tl.uint16, bitcast=True
    )
    u2 = tl.load(tok_i16 + 128 + hd_offs[None, :], mask=tok_valid[:, None], other=0).to(
        tl.uint16, bitcast=True
    )
    u3 = tl.load(tok_i16 + 192 + hd_offs[None, :], mask=tok_valid[:, None], other=0).to(
        tl.uint16, bitcast=True
    )
    s_all = tl.load(tok_f32 + 128 + s_offs[None, :], mask=tok_valid[:, None], other=0.0)
    kr = tl.load(tok_bf16 + 264 + r_offs[None, :], mask=tok_valid[:, None], other=0.0)

    s_ev, s_od = tl.split(tl.reshape(s_all, (BLOCK_N, 2, 2)))
    s0, s2 = tl.split(s_ev)
    s1, s3 = tl.split(s_od)

    if KEEP_Q_IN_REGS:
        qe, qo = q0_ev, q0_od
    else:
        qe, qo = _load_q_group_fp16(q_base, 0, g_offs, inv_q_scale, m_live, BLOCK_M)
    d0 = tl.dot(qe, tl.trans(_u16_lo_to_fp16_scaled(u0, USE_ASM)), out_dtype=tl.float32)
    d0 = tl.dot(qo, tl.trans(_u16_hi_to_fp16_scaled(u0, USE_ASM)), acc=d0, out_dtype=tl.float32)
    score_nope = d0 * s0[None, :]

    if KEEP_Q_IN_REGS:
        qe, qo = q1_ev, q1_od
    else:
        qe, qo = _load_q_group_fp16(q_base, 1, g_offs, inv_q_scale, m_live, BLOCK_M)
    d1 = tl.dot(qe, tl.trans(_u16_lo_to_fp16_scaled(u1, USE_ASM)), out_dtype=tl.float32)
    d1 = tl.dot(qo, tl.trans(_u16_hi_to_fp16_scaled(u1, USE_ASM)), acc=d1, out_dtype=tl.float32)
    score_nope = score_nope + d1 * s1[None, :]

    if KEEP_Q_IN_REGS:
        qe, qo = q2_ev, q2_od
    else:
        qe, qo = _load_q_group_fp16(q_base, 2, g_offs, inv_q_scale, m_live, BLOCK_M)
    d2 = tl.dot(qe, tl.trans(_u16_lo_to_fp16_scaled(u2, USE_ASM)), out_dtype=tl.float32)
    d2 = tl.dot(qo, tl.trans(_u16_hi_to_fp16_scaled(u2, USE_ASM)), acc=d2, out_dtype=tl.float32)
    score_nope = score_nope + d2 * s2[None, :]

    if KEEP_Q_IN_REGS:
        qe, qo = q3_ev, q3_od
    else:
        qe, qo = _load_q_group_fp16(q_base, 3, g_offs, inv_q_scale, m_live, BLOCK_M)
    d3 = tl.dot(qe, tl.trans(_u16_lo_to_fp16_scaled(u3, USE_ASM)), out_dtype=tl.float32)
    d3 = tl.dot(qo, tl.trans(_u16_hi_to_fp16_scaled(u3, USE_ASM)), acc=d3, out_dtype=tl.float32)
    score_nope = score_nope + d3 * s3[None, :]

    if DOT_ROPE_FP32:
        kr = kr.to(tl.float32)
    score_rope = tl.dot(qr, tl.trans(kr), out_dtype=tl.float32)

    qk = score_nope * qk_nope_scale[:, None] + score_rope * qk_rope_scale
    qk_valid = (
        tok_valid[None, :]
        & (t_offs[None, :] >= row_lo[:, None])
        & (t_offs[None, :] <= row_hi[:, None])
        & m_live[:, None]
    )
    qk = tl.where(qk_valid, qk, float("-inf"))

    tile_max = tl.max(qk, axis=1)
    m_new = tl.maximum(m_i, tile_max)
    m_new_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new_safe))
    p = tl.math.exp2(qk - m_new_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    # Fold exact pow2 _FP8_SCALE (256.0) into P before split-P so normal
    # probabilities get ~19-bit mantissa (FP16 hi + BF16 lo) and tiny tail
    # probabilities stay normal in BF16 (avoiding the FP16 subnormal cliff).
    p_s = p * _FP8_SCALE

    s0_max = tl.max(tl.abs(s0), axis=0)
    s0_safe = tl.where(s0_max > 0.0, s0_max, 1.0)
    ps0_f32 = p_s * (s0 * (1.0 / s0_safe))[None, :]
    ps0_hi = ps0_f32.to(tl.float16)
    if SPLIT_P:
        ps0_lo = (ps0_f32 - ps0_hi.to(tl.float32)).to(tl.bfloat16)
        v0_ev = _u16_lo_to_fp16_scaled(u0, USE_ASM)
        t0_ev = tl.dot(ps0_hi, v0_ev, out_dtype=tl.float32)
        if DOT_ROPE_FP32:
            t0_ev = tl.dot(
                ps0_lo.to(tl.float32),
                v0_ev.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                acc=t0_ev,
                out_dtype=tl.float32,
            )
        else:
            t0_ev = tl.dot(ps0_lo, v0_ev.to(tl.bfloat16), acc=t0_ev, out_dtype=tl.float32)
        acc0_ev = acc0_ev * alpha[:, None] + t0_ev * s0_safe
        v0_od = _u16_hi_to_fp16_scaled(u0, USE_ASM)
        t0_od = tl.dot(ps0_hi, v0_od, out_dtype=tl.float32)
        if DOT_ROPE_FP32:
            t0_od = tl.dot(
                ps0_lo.to(tl.float32),
                v0_od.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                acc=t0_od,
                out_dtype=tl.float32,
            )
        else:
            t0_od = tl.dot(ps0_lo, v0_od.to(tl.bfloat16), acc=t0_od, out_dtype=tl.float32)
        acc0_od = acc0_od * alpha[:, None] + t0_od * s0_safe
    else:
        acc0_ev = acc0_ev * alpha[:, None] + tl.dot(
            ps0_hi, _u16_lo_to_fp16_scaled(u0, USE_ASM), out_dtype=tl.float32
        ) * s0_safe
        acc0_od = acc0_od * alpha[:, None] + tl.dot(
            ps0_hi, _u16_hi_to_fp16_scaled(u0, USE_ASM), out_dtype=tl.float32
        ) * s0_safe

    s1_max = tl.max(tl.abs(s1), axis=0)
    s1_safe = tl.where(s1_max > 0.0, s1_max, 1.0)
    ps1_f32 = p_s * (s1 * (1.0 / s1_safe))[None, :]
    ps1_hi = ps1_f32.to(tl.float16)
    if SPLIT_P:
        ps1_lo = (ps1_f32 - ps1_hi.to(tl.float32)).to(tl.bfloat16)
        v1_ev = _u16_lo_to_fp16_scaled(u1, USE_ASM)
        t1_ev = tl.dot(ps1_hi, v1_ev, out_dtype=tl.float32)
        if DOT_ROPE_FP32:
            t1_ev = tl.dot(
                ps1_lo.to(tl.float32),
                v1_ev.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                acc=t1_ev,
                out_dtype=tl.float32,
            )
        else:
            t1_ev = tl.dot(ps1_lo, v1_ev.to(tl.bfloat16), acc=t1_ev, out_dtype=tl.float32)
        acc1_ev = acc1_ev * alpha[:, None] + t1_ev * s1_safe
        v1_od = _u16_hi_to_fp16_scaled(u1, USE_ASM)
        t1_od = tl.dot(ps1_hi, v1_od, out_dtype=tl.float32)
        if DOT_ROPE_FP32:
            t1_od = tl.dot(
                ps1_lo.to(tl.float32),
                v1_od.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                acc=t1_od,
                out_dtype=tl.float32,
            )
        else:
            t1_od = tl.dot(ps1_lo, v1_od.to(tl.bfloat16), acc=t1_od, out_dtype=tl.float32)
        acc1_od = acc1_od * alpha[:, None] + t1_od * s1_safe
    else:
        acc1_ev = acc1_ev * alpha[:, None] + tl.dot(
            ps1_hi, _u16_lo_to_fp16_scaled(u1, USE_ASM), out_dtype=tl.float32
        ) * s1_safe
        acc1_od = acc1_od * alpha[:, None] + tl.dot(
            ps1_hi, _u16_hi_to_fp16_scaled(u1, USE_ASM), out_dtype=tl.float32
        ) * s1_safe

    s2_max = tl.max(tl.abs(s2), axis=0)
    s2_safe = tl.where(s2_max > 0.0, s2_max, 1.0)
    ps2_f32 = p_s * (s2 * (1.0 / s2_safe))[None, :]
    ps2_hi = ps2_f32.to(tl.float16)
    if SPLIT_P:
        ps2_lo = (ps2_f32 - ps2_hi.to(tl.float32)).to(tl.bfloat16)
        v2_ev = _u16_lo_to_fp16_scaled(u2, USE_ASM)
        t2_ev = tl.dot(ps2_hi, v2_ev, out_dtype=tl.float32)
        if DOT_ROPE_FP32:
            t2_ev = tl.dot(
                ps2_lo.to(tl.float32),
                v2_ev.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                acc=t2_ev,
                out_dtype=tl.float32,
            )
        else:
            t2_ev = tl.dot(ps2_lo, v2_ev.to(tl.bfloat16), acc=t2_ev, out_dtype=tl.float32)
        acc2_ev = acc2_ev * alpha[:, None] + t2_ev * s2_safe
        v2_od = _u16_hi_to_fp16_scaled(u2, USE_ASM)
        t2_od = tl.dot(ps2_hi, v2_od, out_dtype=tl.float32)
        if DOT_ROPE_FP32:
            t2_od = tl.dot(
                ps2_lo.to(tl.float32),
                v2_od.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                acc=t2_od,
                out_dtype=tl.float32,
            )
        else:
            t2_od = tl.dot(ps2_lo, v2_od.to(tl.bfloat16), acc=t2_od, out_dtype=tl.float32)
        acc2_od = acc2_od * alpha[:, None] + t2_od * s2_safe
    else:
        acc2_ev = acc2_ev * alpha[:, None] + tl.dot(
            ps2_hi, _u16_lo_to_fp16_scaled(u2, USE_ASM), out_dtype=tl.float32
        ) * s2_safe
        acc2_od = acc2_od * alpha[:, None] + tl.dot(
            ps2_hi, _u16_hi_to_fp16_scaled(u2, USE_ASM), out_dtype=tl.float32
        ) * s2_safe

    s3_max = tl.max(tl.abs(s3), axis=0)
    s3_safe = tl.where(s3_max > 0.0, s3_max, 1.0)
    ps3_f32 = p_s * (s3 * (1.0 / s3_safe))[None, :]
    ps3_hi = ps3_f32.to(tl.float16)
    if SPLIT_P:
        ps3_lo = (ps3_f32 - ps3_hi.to(tl.float32)).to(tl.bfloat16)
        v3_ev = _u16_lo_to_fp16_scaled(u3, USE_ASM)
        t3_ev = tl.dot(ps3_hi, v3_ev, out_dtype=tl.float32)
        if DOT_ROPE_FP32:
            t3_ev = tl.dot(
                ps3_lo.to(tl.float32),
                v3_ev.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                acc=t3_ev,
                out_dtype=tl.float32,
            )
        else:
            t3_ev = tl.dot(ps3_lo, v3_ev.to(tl.bfloat16), acc=t3_ev, out_dtype=tl.float32)
        acc3_ev = acc3_ev * alpha[:, None] + t3_ev * s3_safe
        v3_od = _u16_hi_to_fp16_scaled(u3, USE_ASM)
        t3_od = tl.dot(ps3_hi, v3_od, out_dtype=tl.float32)
        if DOT_ROPE_FP32:
            t3_od = tl.dot(
                ps3_lo.to(tl.float32),
                v3_od.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                acc=t3_od,
                out_dtype=tl.float32,
            )
        else:
            t3_od = tl.dot(ps3_lo, v3_od.to(tl.bfloat16), acc=t3_od, out_dtype=tl.float32)
        acc3_od = acc3_od * alpha[:, None] + t3_od * s3_safe
    else:
        acc3_ev = acc3_ev * alpha[:, None] + tl.dot(
            ps3_hi, _u16_lo_to_fp16_scaled(u3, USE_ASM), out_dtype=tl.float32
        ) * s3_safe
        acc3_od = acc3_od * alpha[:, None] + tl.dot(
            ps3_hi, _u16_hi_to_fp16_scaled(u3, USE_ASM), out_dtype=tl.float32
        ) * s3_safe

    return (
        m_new,
        l_i,
        acc0_ev,
        acc0_od,
        acc1_ev,
        acc1_od,
        acc2_ev,
        acc2_od,
        acc3_ev,
        acc3_od,
    )


@triton.jit(
    do_not_specialize=(
        "q_stride_tok",
        "q_stride_h",
        "kv_i16_sp",
        "kv_f32_sp",
        "kv_bf16_sp",
        "bt_stride_r",
        "bt_stride_c",
        "out_stride_tok",
        "out_stride_h",
        "lse_stride_tok",
        "lse_stride_h",
        "pm_stride_r",
        "pm_stride_hg",
        "pm_stride_m",
        "pm_stride_s",
        "po_stride_r",
        "po_stride_hg",
        "po_stride_m",
        "po_stride_s",
        "num_reqs",
        "total_tokens",
        "window_left",
        "max_q_len",
        "m_per_group",
    )
)
def _hy4_swa_multirow_stage1_kernel(
    q_ptr,
    kv_i16_ptr,
    kv_f32_ptr,
    kv_bf16_ptr,
    bt_ptr,
    seq_lens_ptr,
    qsl_ptr,
    sink_ptr,
    out_ptr,
    lse_ptr,
    pm_ptr,
    pl_ptr,
    po_ptr,
    q_stride_tok,
    q_stride_h,
    kv_i16_sp,
    kv_f32_sp,
    kv_bf16_sp,
    bt_stride_r,
    bt_stride_c,
    out_stride_tok,
    out_stride_h,
    lse_stride_tok,
    lse_stride_h,
    pm_stride_r,
    pm_stride_hg,
    pm_stride_m,
    pm_stride_s,
    po_stride_r,
    po_stride_hg,
    po_stride_m,
    po_stride_s,
    num_reqs,
    total_tokens,
    qk_scale_fp8,
    qk_rope_scale,
    window_left,
    max_q_len,
    m_per_group,
    H: tl.constexpr,
    HEAD_GROUP: tl.constexpr,
    NUM_HEAD_GROUPS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HOT_STAGES: tl.constexpr,
    CONTIGUOUS_PAGES: tl.constexpr,
    KV_I16_STRIDE_T: tl.constexpr,
    KV_F32_STRIDE_T: tl.constexpr,
    KV_BF16_STRIDE_T: tl.constexpr,
    ALIGNED_PAGE: tl.constexpr,
    KEEP_Q_IN_REGS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    USE_ASM: tl.constexpr,
    DOT_ROPE_FP32: tl.constexpr,
    SPLIT_P: tl.constexpr = True,
):
    req_id = tl.program_id(0)
    hg_id = tl.program_id(1)
    comb_id = tl.program_id(2)
    split_id = comb_id % NUM_SPLITS
    m_tile = comb_id // NUM_SPLITS

    m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    row_i = m_offs // HEAD_GROUP
    head_id = hg_id * HEAD_GROUP + (m_offs % HEAD_GROUP)
    m_mask = (m_offs < m_per_group) & (head_id < H)
    g_offs = tl.arange(0, 128)
    hd_offs = tl.arange(0, 64)
    r_offs = tl.arange(0, 64)
    s_offs = tl.arange(0, 4)

    q_start = tl.load(qsl_ptr + req_id).to(tl.int32)
    q_end = tl.load(qsl_ptr + req_id + 1).to(tl.int32)
    q_len = tl.maximum(0, q_end - q_start)
    seq_len = tl.load(seq_lens_ptr + req_id).to(tl.int32)
    total_live = tl.load(qsl_ptr + num_reqs).to(tl.int32)

    q_tok = q_start + row_i
    m_live = m_mask & (row_i < q_len) & (q_tok < total_tokens) & (seq_len > 0)
    pad_tok = req_id * max_q_len + row_i
    is_pad_write = (
        (q_len == 0) & m_mask & (pad_tok >= total_live) & (pad_tok < total_tokens)
    )
    is_zero_seq_write = (q_len > 0) & (seq_len <= 0) & m_mask & (row_i < q_len) & (q_tok < total_tokens)
    dst_tok = tl.where(q_len > 0, q_tok, pad_tok)
    write_m = m_live | is_pad_write | is_zero_seq_write

    if (seq_len <= 0) | (q_len <= 0):
        if NUM_SPLITS == 1:
            zeros = tl.zeros((BLOCK_M, 128), dtype=tl.float32).to(out_ptr.dtype.element_ty)
            out_base = (
                out_ptr
                + (dst_tok.to(tl.int64)[:, None] * H + head_id.to(tl.int64)[:, None]) * 512
            )
            for g in tl.static_range(4):
                tl.store(out_base + g * 128 + g_offs[None, :], zeros, mask=write_m[:, None])
            if WRITE_LSE:
                if HAS_SINK:
                    lse_val = tl.load(sink_ptr + head_id, mask=m_mask, other=float("-inf")).to(
                        tl.float32
                    )
                else:
                    lse_val = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
                tl.store(
                    lse_ptr
                    + dst_tok.to(tl.int64) * lse_stride_tok
                    + head_id.to(tl.int64) * lse_stride_h,
                    lse_val,
                    mask=write_m,
                )
        else:
            pm_offs = (
                (req_id.to(tl.int64) * NUM_HEAD_GROUPS + hg_id) * m_per_group
                + m_offs.to(tl.int64)
            ) * NUM_SPLITS + split_id
            tl.store(
                pm_ptr + pm_offs,
                tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32),
                mask=m_mask,
            )
            tl.store(pl_ptr + pm_offs, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
        return

    t_min = tl.maximum(0, (seq_len - q_len) - window_left)
    t_inter_lo = tl.maximum(0, (seq_len - 1) - window_left)
    t_inter_hi = tl.maximum(0, seq_len - q_len + 1)
    if ALIGNED_PAGE:
        t_base = (t_min // BLOCK_N) * BLOCK_N
    else:
        t_base = t_min

    span = seq_len - t_base
    num_chunks = tl.cdiv(tl.maximum(0, span), BLOCK_N)
    base_c = num_chunks // NUM_SPLITS
    rem_c = num_chunks % NUM_SPLITS
    c_lo = split_id * base_c + tl.minimum(split_id, rem_c)
    c_hi = c_lo + base_c + (split_id < rem_c).to(tl.int32)

    if c_lo >= c_hi:
        if NUM_SPLITS == 1:
            zeros = tl.zeros((BLOCK_M, 128), dtype=tl.float32).to(out_ptr.dtype.element_ty)
            out_base = (
                out_ptr
                + (dst_tok.to(tl.int64)[:, None] * H + head_id.to(tl.int64)[:, None]) * 512
            )
            for g in tl.static_range(4):
                tl.store(out_base + g * 128 + g_offs[None, :], zeros, mask=write_m[:, None])
            if WRITE_LSE:
                if HAS_SINK:
                    lse_val = tl.load(sink_ptr + head_id, mask=m_mask, other=float("-inf")).to(
                        tl.float32
                    )
                else:
                    lse_val = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
                tl.store(
                    lse_ptr
                    + dst_tok.to(tl.int64) * lse_stride_tok
                    + head_id.to(tl.int64) * lse_stride_h,
                    lse_val,
                    mask=write_m,
                )
        else:
            pm_offs = (
                (req_id.to(tl.int64) * NUM_HEAD_GROUPS + hg_id) * m_per_group
                + m_offs.to(tl.int64)
            ) * NUM_SPLITS + split_id
            tl.store(
                pm_ptr + pm_offs,
                tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32),
                mask=m_mask,
            )
            tl.store(pl_ptr + pm_offs, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=m_mask)
        return

    p_r = seq_len - q_len + row_i
    row_lo = tl.maximum(0, p_r - window_left)
    row_hi = p_r

    safe_q_tok = tl.where(m_live, q_tok, 0).to(tl.int64)
    safe_head = tl.where(m_live, head_id, 0).to(tl.int64)
    q_base = q_ptr + safe_q_tok[:, None] * q_stride_tok + safe_head[:, None] * q_stride_h

    q0_f32 = tl.load(q_base + g_offs[None, :], mask=m_live[:, None], other=0.0).to(tl.float32)
    q1_f32 = tl.load(q_base + 128 + g_offs[None, :], mask=m_live[:, None], other=0.0).to(
        tl.float32
    )
    q2_f32 = tl.load(q_base + 256 + g_offs[None, :], mask=m_live[:, None], other=0.0).to(
        tl.float32
    )
    q3_f32 = tl.load(q_base + 384 + g_offs[None, :], mask=m_live[:, None], other=0.0).to(
        tl.float32
    )
    q_absmax = tl.maximum(
        tl.maximum(tl.max(tl.abs(q0_f32), axis=1), tl.max(tl.abs(q1_f32), axis=1)),
        tl.maximum(tl.max(tl.abs(q2_f32), axis=1), tl.max(tl.abs(q3_f32), axis=1)),
    )
    # Exact power-of-two query scaling (exponent shift only -> zero mantissa loss
    # from BF16 into FP16; clamped at 2^126 so 1/q_row_scale stays a normal FP32).
    bits = q_absmax.to(tl.int32, bitcast=True)
    exp_bits = tl.minimum(bits & 0x7F800000, 0x7E000000)
    q_row_scale = tl.where(
        q_absmax > 0.0,
        (exp_bits + 0x00800000).to(tl.float32, bitcast=True),
        1.0,
    )
    inv_q_scale = 1.0 / q_row_scale
    qk_nope_scale = q_row_scale * qk_scale_fp8

    if KEEP_Q_IN_REGS:
        q0_ev, q0_od = tl.split(
            tl.reshape((q0_f32 * inv_q_scale[:, None]).to(tl.float16), (BLOCK_M, 64, 2))
        )
        q1_ev, q1_od = tl.split(
            tl.reshape((q1_f32 * inv_q_scale[:, None]).to(tl.float16), (BLOCK_M, 64, 2))
        )
        q2_ev, q2_od = tl.split(
            tl.reshape((q2_f32 * inv_q_scale[:, None]).to(tl.float16), (BLOCK_M, 64, 2))
        )
        q3_ev, q3_od = tl.split(
            tl.reshape((q3_f32 * inv_q_scale[:, None]).to(tl.float16), (BLOCK_M, 64, 2))
        )
    else:
        q0_ev = 0
        q0_od = 0
        q1_ev = 0
        q1_od = 0
        q2_ev = 0
        q2_od = 0
        q3_ev = 0
        q3_od = 0

    qr = tl.load(q_base + 512 + r_offs[None, :], mask=m_live[:, None], other=0.0)
    if DOT_ROPE_FP32:
        qr = qr.to(tl.float32)

    bt_row_ptr = bt_ptr + req_id.to(tl.int64) * bt_stride_r
    n_offs = tl.arange(0, BLOCK_N)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0_ev = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    acc0_od = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    acc1_ev = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    acc1_od = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    acc2_ev = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    acc2_od = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    acc3_ev = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    acc3_od = tl.zeros((BLOCK_M, 64), dtype=tl.float32)

    if ALIGNED_PAGE:
        c_first_inter = tl.cdiv(tl.maximum(0, t_inter_lo - t_base), BLOCK_N)
        c_end_inter = tl.maximum(0, t_inter_hi - t_base) // BLOCK_N
        inter_lo = tl.minimum(tl.maximum(c_lo, c_first_inter), c_hi)
        inter_hi = tl.maximum(tl.minimum(c_hi, c_end_inter), inter_lo)
    else:
        inter_lo = c_hi
        inter_hi = c_hi

    # Phase 1: Prologue masked chunks (cold, num_stages=1).
    for c in tl.range(c_lo, inter_lo, num_stages=1):
        (
            m_i,
            l_i,
            acc0_ev,
            acc0_od,
            acc1_ev,
            acc1_od,
            acc2_ev,
            acc2_od,
            acc3_ev,
            acc3_od,
        ) = _masked_chunk_hy4_u16(
            q_base,
            inv_q_scale,
            q0_ev,
            q0_od,
            q1_ev,
            q1_od,
            q2_ev,
            q2_od,
            q3_ev,
            q3_od,
            qr,
            qk_nope_scale,
            qk_rope_scale,
            m_i,
            l_i,
            acc0_ev,
            acc0_od,
            acc1_ev,
            acc1_od,
            acc2_ev,
            acc2_od,
            acc3_ev,
            acc3_od,
            kv_i16_ptr,
            kv_f32_ptr,
            kv_bf16_ptr,
            bt_row_ptr,
            kv_i16_sp,
            kv_f32_sp,
            kv_bf16_sp,
            bt_stride_c,
            t_base + c * BLOCK_N,
            t_min,
            seq_len,
            row_lo,
            row_hi,
            m_live,
            n_offs,
            hd_offs,
            g_offs,
            r_offs,
            s_offs,
            PAGE_SIZE,
            BLOCK_M,
            BLOCK_N,
            CONTIGUOUS_PAGES,
            KV_I16_STRIDE_T,
            KV_F32_STRIDE_T,
            KV_BF16_STRIDE_T,
            ALIGNED_PAGE,
            KEEP_Q_IN_REGS,
            USE_ASM,
            DOT_ROPE_FP32,
            SPLIT_P,
        )

    # Phase 2: Hot branchless unmasked interior loop (single page-table lookup,
    # provably 16-byte aligned ld.global.v4.b32 loads prefetched before first dot).
    if ALIGNED_PAGE:
        for c in tl.range(inter_lo, inter_hi, num_stages=HOT_STAGES):
            tile_start = t_base + c * BLOCK_N
            page_idx = tile_start // PAGE_SIZE
            in_page = (tile_start % PAGE_SIZE + n_offs).to(tl.int64)
            page_id = tl.load(bt_row_ptr + page_idx * bt_stride_c).to(tl.int64)
            if CONTIGUOUS_PAGES:
                tok_i16 = (
                    kv_i16_ptr
                    + page_id * (PAGE_SIZE * KV_I16_STRIDE_T)
                    + in_page[:, None] * KV_I16_STRIDE_T
                )
                tok_f32 = (
                    kv_f32_ptr
                    + page_id * (PAGE_SIZE * KV_F32_STRIDE_T)
                    + in_page[:, None] * KV_F32_STRIDE_T
                )
                tok_bf16 = (
                    kv_bf16_ptr
                    + page_id * (PAGE_SIZE * KV_BF16_STRIDE_T)
                    + in_page[:, None] * KV_BF16_STRIDE_T
                )
            else:
                tok_i16 = (
                    kv_i16_ptr
                    + page_id * kv_i16_sp
                    + in_page[:, None] * KV_I16_STRIDE_T
                )
                tok_f32 = (
                    kv_f32_ptr
                    + page_id * kv_f32_sp
                    + in_page[:, None] * KV_F32_STRIDE_T
                )
                tok_bf16 = (
                    kv_bf16_ptr
                    + page_id * kv_bf16_sp
                    + in_page[:, None] * KV_BF16_STRIDE_T
                )

            u0 = tl.load(tok_i16 + hd_offs[None, :]).to(tl.uint16, bitcast=True)
            u1 = tl.load(tok_i16 + 64 + hd_offs[None, :]).to(tl.uint16, bitcast=True)
            u2 = tl.load(tok_i16 + 128 + hd_offs[None, :]).to(tl.uint16, bitcast=True)
            u3 = tl.load(tok_i16 + 192 + hd_offs[None, :]).to(tl.uint16, bitcast=True)
            s_all = tl.load(tok_f32 + 128 + s_offs[None, :])
            kr = tl.load(tok_bf16 + 264 + r_offs[None, :])

            s_ev, s_od = tl.split(tl.reshape(s_all, (BLOCK_N, 2, 2)))
            s0, s2 = tl.split(s_ev)
            s1, s3 = tl.split(s_od)

            if KEEP_Q_IN_REGS:
                qe, qo = q0_ev, q0_od
            else:
                qe, qo = _load_q_group_fp16(q_base, 0, g_offs, inv_q_scale, m_live, BLOCK_M)
            d0 = tl.dot(qe, tl.trans(_u16_lo_to_fp16_scaled(u0, USE_ASM)), out_dtype=tl.float32)
            d0 = tl.dot(
                qo, tl.trans(_u16_hi_to_fp16_scaled(u0, USE_ASM)), acc=d0, out_dtype=tl.float32
            )
            score_nope = d0 * s0[None, :]

            if KEEP_Q_IN_REGS:
                qe, qo = q1_ev, q1_od
            else:
                qe, qo = _load_q_group_fp16(q_base, 1, g_offs, inv_q_scale, m_live, BLOCK_M)
            d1 = tl.dot(qe, tl.trans(_u16_lo_to_fp16_scaled(u1, USE_ASM)), out_dtype=tl.float32)
            d1 = tl.dot(
                qo, tl.trans(_u16_hi_to_fp16_scaled(u1, USE_ASM)), acc=d1, out_dtype=tl.float32
            )
            score_nope = score_nope + d1 * s1[None, :]

            if KEEP_Q_IN_REGS:
                qe, qo = q2_ev, q2_od
            else:
                qe, qo = _load_q_group_fp16(q_base, 2, g_offs, inv_q_scale, m_live, BLOCK_M)
            d2 = tl.dot(qe, tl.trans(_u16_lo_to_fp16_scaled(u2, USE_ASM)), out_dtype=tl.float32)
            d2 = tl.dot(
                qo, tl.trans(_u16_hi_to_fp16_scaled(u2, USE_ASM)), acc=d2, out_dtype=tl.float32
            )
            score_nope = score_nope + d2 * s2[None, :]

            if KEEP_Q_IN_REGS:
                qe, qo = q3_ev, q3_od
            else:
                qe, qo = _load_q_group_fp16(q_base, 3, g_offs, inv_q_scale, m_live, BLOCK_M)
            d3 = tl.dot(qe, tl.trans(_u16_lo_to_fp16_scaled(u3, USE_ASM)), out_dtype=tl.float32)
            d3 = tl.dot(
                qo, tl.trans(_u16_hi_to_fp16_scaled(u3, USE_ASM)), acc=d3, out_dtype=tl.float32
            )
            score_nope = score_nope + d3 * s3[None, :]

            if DOT_ROPE_FP32:
                kr = kr.to(tl.float32)
            score_rope = tl.dot(qr, tl.trans(kr), out_dtype=tl.float32)

            qk = score_nope * qk_nope_scale[:, None] + score_rope * qk_rope_scale

            tile_max = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            m_i = m_new
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_s = p * _FP8_SCALE

            s0_max = tl.max(tl.abs(s0), axis=0)
            s0_safe = tl.where(s0_max > 0.0, s0_max, 1.0)
            ps0_f32 = p_s * (s0 * (1.0 / s0_safe))[None, :]
            ps0_hi = ps0_f32.to(tl.float16)
            if SPLIT_P:
                ps0_lo = (ps0_f32 - ps0_hi.to(tl.float32)).to(tl.bfloat16)
                v0_ev = _u16_lo_to_fp16_scaled(u0, USE_ASM)
                t0_ev = tl.dot(ps0_hi, v0_ev, out_dtype=tl.float32)
                if DOT_ROPE_FP32:
                    t0_ev = tl.dot(
                        ps0_lo.to(tl.float32),
                        v0_ev.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                        acc=t0_ev,
                        out_dtype=tl.float32,
                    )
                else:
                    t0_ev = tl.dot(ps0_lo, v0_ev.to(tl.bfloat16), acc=t0_ev, out_dtype=tl.float32)
                acc0_ev = acc0_ev * alpha[:, None] + t0_ev * s0_safe
                v0_od = _u16_hi_to_fp16_scaled(u0, USE_ASM)
                t0_od = tl.dot(ps0_hi, v0_od, out_dtype=tl.float32)
                if DOT_ROPE_FP32:
                    t0_od = tl.dot(
                        ps0_lo.to(tl.float32),
                        v0_od.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                        acc=t0_od,
                        out_dtype=tl.float32,
                    )
                else:
                    t0_od = tl.dot(ps0_lo, v0_od.to(tl.bfloat16), acc=t0_od, out_dtype=tl.float32)
                acc0_od = acc0_od * alpha[:, None] + t0_od * s0_safe
            else:
                acc0_ev = acc0_ev * alpha[:, None] + tl.dot(
                    ps0_hi, _u16_lo_to_fp16_scaled(u0, USE_ASM), out_dtype=tl.float32
                ) * s0_safe
                acc0_od = acc0_od * alpha[:, None] + tl.dot(
                    ps0_hi, _u16_hi_to_fp16_scaled(u0, USE_ASM), out_dtype=tl.float32
                ) * s0_safe

            s1_max = tl.max(tl.abs(s1), axis=0)
            s1_safe = tl.where(s1_max > 0.0, s1_max, 1.0)
            ps1_f32 = p_s * (s1 * (1.0 / s1_safe))[None, :]
            ps1_hi = ps1_f32.to(tl.float16)
            if SPLIT_P:
                ps1_lo = (ps1_f32 - ps1_hi.to(tl.float32)).to(tl.bfloat16)
                v1_ev = _u16_lo_to_fp16_scaled(u1, USE_ASM)
                t1_ev = tl.dot(ps1_hi, v1_ev, out_dtype=tl.float32)
                if DOT_ROPE_FP32:
                    t1_ev = tl.dot(
                        ps1_lo.to(tl.float32),
                        v1_ev.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                        acc=t1_ev,
                        out_dtype=tl.float32,
                    )
                else:
                    t1_ev = tl.dot(ps1_lo, v1_ev.to(tl.bfloat16), acc=t1_ev, out_dtype=tl.float32)
                acc1_ev = acc1_ev * alpha[:, None] + t1_ev * s1_safe
                v1_od = _u16_hi_to_fp16_scaled(u1, USE_ASM)
                t1_od = tl.dot(ps1_hi, v1_od, out_dtype=tl.float32)
                if DOT_ROPE_FP32:
                    t1_od = tl.dot(
                        ps1_lo.to(tl.float32),
                        v1_od.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                        acc=t1_od,
                        out_dtype=tl.float32,
                    )
                else:
                    t1_od = tl.dot(ps1_lo, v1_od.to(tl.bfloat16), acc=t1_od, out_dtype=tl.float32)
                acc1_od = acc1_od * alpha[:, None] + t1_od * s1_safe
            else:
                acc1_ev = acc1_ev * alpha[:, None] + tl.dot(
                    ps1_hi, _u16_lo_to_fp16_scaled(u1, USE_ASM), out_dtype=tl.float32
                ) * s1_safe
                acc1_od = acc1_od * alpha[:, None] + tl.dot(
                    ps1_hi, _u16_hi_to_fp16_scaled(u1, USE_ASM), out_dtype=tl.float32
                ) * s1_safe

            s2_max = tl.max(tl.abs(s2), axis=0)
            s2_safe = tl.where(s2_max > 0.0, s2_max, 1.0)
            ps2_f32 = p_s * (s2 * (1.0 / s2_safe))[None, :]
            ps2_hi = ps2_f32.to(tl.float16)
            if SPLIT_P:
                ps2_lo = (ps2_f32 - ps2_hi.to(tl.float32)).to(tl.bfloat16)
                v2_ev = _u16_lo_to_fp16_scaled(u2, USE_ASM)
                t2_ev = tl.dot(ps2_hi, v2_ev, out_dtype=tl.float32)
                if DOT_ROPE_FP32:
                    t2_ev = tl.dot(
                        ps2_lo.to(tl.float32),
                        v2_ev.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                        acc=t2_ev,
                        out_dtype=tl.float32,
                    )
                else:
                    t2_ev = tl.dot(ps2_lo, v2_ev.to(tl.bfloat16), acc=t2_ev, out_dtype=tl.float32)
                acc2_ev = acc2_ev * alpha[:, None] + t2_ev * s2_safe
                v2_od = _u16_hi_to_fp16_scaled(u2, USE_ASM)
                t2_od = tl.dot(ps2_hi, v2_od, out_dtype=tl.float32)
                if DOT_ROPE_FP32:
                    t2_od = tl.dot(
                        ps2_lo.to(tl.float32),
                        v2_od.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                        acc=t2_od,
                        out_dtype=tl.float32,
                    )
                else:
                    t2_od = tl.dot(ps2_lo, v2_od.to(tl.bfloat16), acc=t2_od, out_dtype=tl.float32)
                acc2_od = acc2_od * alpha[:, None] + t2_od * s2_safe
            else:
                acc2_ev = acc2_ev * alpha[:, None] + tl.dot(
                    ps2_hi, _u16_lo_to_fp16_scaled(u2, USE_ASM), out_dtype=tl.float32
                ) * s2_safe
                acc2_od = acc2_od * alpha[:, None] + tl.dot(
                    ps2_hi, _u16_hi_to_fp16_scaled(u2, USE_ASM), out_dtype=tl.float32
                ) * s2_safe

            s3_max = tl.max(tl.abs(s3), axis=0)
            s3_safe = tl.where(s3_max > 0.0, s3_max, 1.0)
            ps3_f32 = p_s * (s3 * (1.0 / s3_safe))[None, :]
            ps3_hi = ps3_f32.to(tl.float16)
            if SPLIT_P:
                ps3_lo = (ps3_f32 - ps3_hi.to(tl.float32)).to(tl.bfloat16)
                v3_ev = _u16_lo_to_fp16_scaled(u3, USE_ASM)
                t3_ev = tl.dot(ps3_hi, v3_ev, out_dtype=tl.float32)
                if DOT_ROPE_FP32:
                    t3_ev = tl.dot(
                        ps3_lo.to(tl.float32),
                        v3_ev.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                        acc=t3_ev,
                        out_dtype=tl.float32,
                    )
                else:
                    t3_ev = tl.dot(ps3_lo, v3_ev.to(tl.bfloat16), acc=t3_ev, out_dtype=tl.float32)
                acc3_ev = acc3_ev * alpha[:, None] + t3_ev * s3_safe
                v3_od = _u16_hi_to_fp16_scaled(u3, USE_ASM)
                t3_od = tl.dot(ps3_hi, v3_od, out_dtype=tl.float32)
                if DOT_ROPE_FP32:
                    t3_od = tl.dot(
                        ps3_lo.to(tl.float32),
                        v3_od.to(tl.float32).to(tl.bfloat16).to(tl.float32),
                        acc=t3_od,
                        out_dtype=tl.float32,
                    )
                else:
                    t3_od = tl.dot(ps3_lo, v3_od.to(tl.bfloat16), acc=t3_od, out_dtype=tl.float32)
                acc3_od = acc3_od * alpha[:, None] + t3_od * s3_safe
            else:
                acc3_ev = acc3_ev * alpha[:, None] + tl.dot(
                    ps3_hi, _u16_lo_to_fp16_scaled(u3, USE_ASM), out_dtype=tl.float32
                ) * s3_safe
                acc3_od = acc3_od * alpha[:, None] + tl.dot(
                    ps3_hi, _u16_hi_to_fp16_scaled(u3, USE_ASM), out_dtype=tl.float32
                ) * s3_safe

    # Phase 3: Epilogue masked chunks (cold, num_stages=1).
    for c in tl.range(inter_hi, c_hi, num_stages=1):
        (
            m_i,
            l_i,
            acc0_ev,
            acc0_od,
            acc1_ev,
            acc1_od,
            acc2_ev,
            acc2_od,
            acc3_ev,
            acc3_od,
        ) = _masked_chunk_hy4_u16(
            q_base,
            inv_q_scale,
            q0_ev,
            q0_od,
            q1_ev,
            q1_od,
            q2_ev,
            q2_od,
            q3_ev,
            q3_od,
            qr,
            qk_nope_scale,
            qk_rope_scale,
            m_i,
            l_i,
            acc0_ev,
            acc0_od,
            acc1_ev,
            acc1_od,
            acc2_ev,
            acc2_od,
            acc3_ev,
            acc3_od,
            kv_i16_ptr,
            kv_f32_ptr,
            kv_bf16_ptr,
            bt_row_ptr,
            kv_i16_sp,
            kv_f32_sp,
            kv_bf16_sp,
            bt_stride_c,
            t_base + c * BLOCK_N,
            t_min,
            seq_len,
            row_lo,
            row_hi,
            m_live,
            n_offs,
            hd_offs,
            g_offs,
            r_offs,
            s_offs,
            PAGE_SIZE,
            BLOCK_M,
            BLOCK_N,
            CONTIGUOUS_PAGES,
            KV_I16_STRIDE_T,
            KV_F32_STRIDE_T,
            KV_BF16_STRIDE_T,
            ALIGNED_PAGE,
            KEEP_Q_IN_REGS,
            USE_ASM,
            DOT_ROPE_FP32,
            SPLIT_P,
        )

    acc0 = tl.reshape(tl.join(acc0_ev, acc0_od), (BLOCK_M, 128))
    acc1 = tl.reshape(tl.join(acc1_ev, acc1_od), (BLOCK_M, 128))
    acc2 = tl.reshape(tl.join(acc2_ev, acc2_od), (BLOCK_M, 128))
    acc3 = tl.reshape(tl.join(acc3_ev, acc3_od), (BLOCK_M, 128))

    m_clean = tl.where(m_live, m_i, float("-inf"))
    l_clean = tl.where(m_live, l_i, 0.0)

    if NUM_SPLITS == 1:
        if HAS_SINK:
            sink_log2 = tl.load(sink_ptr + head_id, mask=m_mask, other=float("-inf")).to(
                tl.float32
            ) * _LOG2E
            m_final = tl.maximum(m_clean, sink_log2)
            m_final_safe = tl.where(m_final == float("-inf"), 0.0, m_final)
            w_m = tl.where(m_clean == float("-inf"), 0.0, tl.math.exp2(m_clean - m_final_safe))
            sink_w = tl.where(
                sink_log2 == float("-inf"), 0.0, tl.math.exp2(sink_log2 - m_final_safe)
            )
            denom = l_clean * w_m + sink_w
        else:
            m_final_safe = tl.where(m_clean == float("-inf"), 0.0, m_clean)
            w_m = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
            denom = l_clean

        has_val = denom > 0.0
        safe_denom = tl.where(has_val, denom, 1.0)
        scale_out = tl.where(m_live & has_val, w_m / safe_denom, 0.0)
        out_base = (
            out_ptr
            + (dst_tok.to(tl.int64)[:, None] * H + head_id.to(tl.int64)[:, None]) * 512
        )
        tl.store(
            out_base + g_offs[None, :],
            (acc0 * scale_out[:, None]).to(out_ptr.dtype.element_ty),
            mask=write_m[:, None],
        )
        tl.store(
            out_base + 128 + g_offs[None, :],
            (acc1 * scale_out[:, None]).to(out_ptr.dtype.element_ty),
            mask=write_m[:, None],
        )
        tl.store(
            out_base + 256 + g_offs[None, :],
            (acc2 * scale_out[:, None]).to(out_ptr.dtype.element_ty),
            mask=write_m[:, None],
        )
        tl.store(
            out_base + 384 + g_offs[None, :],
            (acc3 * scale_out[:, None]).to(out_ptr.dtype.element_ty),
            mask=write_m[:, None],
        )
        if WRITE_LSE:
            lse_val = tl.where(
                has_val,
                (m_final_safe + tl.log2(safe_denom)) * _LN2,
                float("-inf"),
            )
            tl.store(
                lse_ptr
                + dst_tok.to(tl.int64) * lse_stride_tok
                + head_id.to(tl.int64) * lse_stride_h,
                lse_val,
                mask=write_m,
            )
    else:
        pm_offs = (
            (req_id.to(tl.int64) * NUM_HEAD_GROUPS + hg_id) * m_per_group
            + m_offs.to(tl.int64)
        ) * NUM_SPLITS + split_id
        tl.store(pm_ptr + pm_offs, m_clean, mask=m_mask)
        tl.store(pl_ptr + pm_offs, l_clean, mask=m_mask)
        po_base = po_ptr + pm_offs[:, None] * 512
        tl.store(po_base + g_offs[None, :], acc0, mask=m_mask[:, None])
        tl.store(po_base + 128 + g_offs[None, :], acc1, mask=m_mask[:, None])
        tl.store(po_base + 256 + g_offs[None, :], acc2, mask=m_mask[:, None])
        tl.store(po_base + 384 + g_offs[None, :], acc3, mask=m_mask[:, None])


@triton.jit(
    do_not_specialize=(
        "pm_stride_r",
        "pm_stride_hg",
        "pm_stride_m",
        "pm_stride_s",
        "po_stride_r",
        "po_stride_hg",
        "po_stride_m",
        "po_stride_s",
        "out_stride_tok",
        "out_stride_h",
        "lse_stride_tok",
        "lse_stride_h",
        "num_reqs",
        "total_tokens",
        "max_q_len",
        "m_per_group",
    )
)
def _hy4_swa_multirow_stage2_kernel(
    pm_ptr,
    pl_ptr,
    po_ptr,
    sink_ptr,
    seq_lens_ptr,
    qsl_ptr,
    out_ptr,
    lse_ptr,
    pm_stride_r,
    pm_stride_hg,
    pm_stride_m,
    pm_stride_s,
    po_stride_r,
    po_stride_hg,
    po_stride_m,
    po_stride_s,
    out_stride_tok,
    out_stride_h,
    lse_stride_tok,
    lse_stride_h,
    num_reqs,
    total_tokens,
    max_q_len,
    m_per_group,
    H: tl.constexpr,
    HEAD_GROUP: tl.constexpr,
    NUM_HEAD_GROUPS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    M_BLOCK: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    req_id = tl.program_id(0)
    hg_id = tl.program_id(1)
    m_group = tl.program_id(2)

    q_start = tl.load(qsl_ptr + req_id).to(tl.int32)
    q_end = tl.load(qsl_ptr + req_id + 1).to(tl.int32)
    q_len = tl.maximum(0, q_end - q_start)
    seq_len = tl.load(seq_lens_ptr + req_id).to(tl.int32)
    total_live = tl.load(qsl_ptr + num_reqs).to(tl.int32)

    s_offs = tl.arange(0, SPLITS_PAD)
    s_mask = s_offs < NUM_SPLITS
    c_offs = tl.arange(0, 128)

    pm_head = (
        (req_id.to(tl.int64) * NUM_HEAD_GROUPS + hg_id) * m_per_group * NUM_SPLITS
    )

    for dm in tl.static_range(M_BLOCK):
        m_idx = m_group * M_BLOCK + dm
        if m_idx < m_per_group:
            row_i = m_idx // HEAD_GROUP
            head_id = hg_id * HEAD_GROUP + (m_idx % HEAD_GROUP)
            if head_id < H:
                q_tok = q_start + row_i
                is_live = (row_i < q_len) & (q_tok < total_tokens) & (seq_len > 0)
                pad_tok = req_id * max_q_len + row_i
                is_pad = (
                    (q_len == 0)
                    & (pad_tok >= total_live)
                    & (pad_tok < total_tokens)
                )
                is_zero_seq = (q_len > 0) & (seq_len <= 0) & (row_i < q_len) & (q_tok < total_tokens)

                if is_live:
                    pm_base = pm_head + m_idx.to(tl.int64) * NUM_SPLITS
                    m_s = tl.load(
                        pm_ptr + pm_base + s_offs,
                        mask=s_mask,
                        other=float("-inf"),
                    )
                    l_s = tl.load(
                        pl_ptr + pm_base + s_offs,
                        mask=s_mask,
                        other=0.0,
                    )
                    if HAS_SINK:
                        sink_log2 = (
                            tl.load(sink_ptr + head_id).to(tl.float32) * _LOG2E
                        )
                    else:
                        sink_log2 = float("-inf")

                    m_global = tl.maximum(tl.max(m_s, axis=0), sink_log2)
                    m_global_safe = tl.where(m_global == float("-inf"), 0.0, m_global)
                    valid_s = s_mask & (l_s > 0.0)
                    w_s = tl.where(valid_s, tl.math.exp2(m_s - m_global_safe), 0.0)
                    if HAS_SINK:
                        sink_w = tl.where(
                            sink_log2 == float("-inf"),
                            0.0,
                            tl.math.exp2(sink_log2 - m_global_safe),
                        )
                    else:
                        sink_w = 0.0
                    l_global = tl.sum(w_s * l_s, axis=0) + sink_w
                    has_val = l_global > 0.0
                    safe_l = tl.where(has_val, l_global, 1.0)
                    inv_l = tl.where(has_val, 1.0 / safe_l, 0.0)

                    po_rows = (pm_base + s_offs.to(tl.int64))[:, None] * 512
                    out_base = (
                        out_ptr
                        + (q_tok.to(tl.int64) * H + head_id.to(tl.int64)) * 512
                    )
                    for g in tl.static_range(4):
                        o_s = tl.load(
                            po_ptr + po_rows + g * 128 + c_offs[None, :],
                            mask=valid_s[:, None],
                            other=0.0,
                        )
                        o_sum = tl.sum(o_s * w_s[:, None], axis=0) * inv_l
                        tl.store(
                            out_base + g * 128 + c_offs,
                            o_sum.to(out_ptr.dtype.element_ty),
                        )
                    if WRITE_LSE:
                        lse_val = tl.where(
                            has_val,
                            (m_global_safe + tl.log2(safe_l)) * _LN2,
                            float("-inf"),
                        )
                        tl.store(
                            lse_ptr
                            + q_tok.to(tl.int64) * lse_stride_tok
                            + head_id.to(tl.int64) * lse_stride_h,
                            lse_val,
                        )
                elif is_pad | is_zero_seq:
                    dst_tok = tl.where(q_len > 0, q_tok, pad_tok)
                    zeros = tl.zeros((128,), dtype=tl.float32).to(out_ptr.dtype.element_ty)
                    out_base = (
                        out_ptr
                        + (dst_tok.to(tl.int64) * H + head_id.to(tl.int64)) * 512
                    )
                    for g in tl.static_range(4):
                        tl.store(out_base + g * 128 + c_offs, zeros)
                    if WRITE_LSE:
                        if HAS_SINK:
                            lse_val = tl.load(sink_ptr + head_id).to(tl.float32)
                        else:
                            lse_val = float("-inf")
                        tl.store(
                            lse_ptr
                            + dst_tok.to(tl.int64) * lse_stride_tok
                            + head_id.to(tl.int64) * lse_stride_h,
                            lse_val,
                        )


def hy4_swa_multirow_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    window_size: int,
    scale: float,
    *,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    return_lse: bool = False,
    max_rows_per_req: int | None = None,
    num_reqs: int | None = None,
    output_dtype: torch.dtype | None = None,
    use_reserved_output: bool = True,
    _config_override: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Causal multi-row sliding-window MLA attention over paged ``fp8_ds_mla`` KV.

    Args:
        q: ``[T, H, 576]`` BF16 absorbed MLA queries (latent 512 + RoPE 64).
        kv_cache: ``[num_pages, page_size, 656]`` uint8 packed ``fp8_ds_mla`` KV.
        block_table: ``[max_reqs, max_blocks]`` int32/int64 page table.
        seq_lens: ``[max_reqs]`` int32/int64 per-request sequence lengths (0 = pad).
        query_start_loc: ``[max_reqs + 1]`` int32/int64 cumulative query offsets.
        window_size: Causal sliding window size ``W`` (e.g. 512 -> attends to
            ``[max(0, p - W + 1), p]`` inclusive).
        scale: Softmax attention scale (positive finite float).
        sinks: Optional FP32 ``[H]`` learnable attention sinks (natural-log).
        out: Optional contiguous output buffer ``[T, H, 512]``.
        lse: Optional contiguous FP32 LSE buffer ``[T, H]``.
        return_lse: When True (or when ``lse`` is provided), compute and return
            sink-inclusive natural-log LSE ``[T, H]``.
        max_rows_per_req: Upper bound on rows per request (determines static
            grid; required for ragged batches, defaults to ``ceil(T / num_reqs)``).
        num_reqs: Number of request slots in the grid (defaults to
            ``seq_lens.shape[0]``).
        output_dtype: Output dtype when ``out`` is None (defaults to ``q.dtype``).
        use_reserved_output: Reuse ``hy4_kernels._SPARSE_OUTPUT`` when reserved.
        _config_override: Optional dict overriding ``head_group``, ``block_m``,
            ``block_n``, ``num_splits``, ``num_warps``, ``num_stages``, or
            ``split_p`` (default True).
    """
    if q.ndim != 3 or q.shape[2] != HEAD_DIM:
        raise ValueError(f"q must have shape [T, H, {HEAD_DIM}], got {tuple(q.shape)}")
    if q.dtype != torch.bfloat16:
        raise ValueError(f"q must be bfloat16, got {q.dtype}")
    if q.shape[1] < 1:
        raise ValueError("q must have at least 1 head")
    if kv_cache.ndim != 3 or kv_cache.shape[2] != PACKED_ROW_BYTES:
        raise ValueError(
            f"kv_cache must be [pages, page_size, {PACKED_ROW_BYTES}], "
            f"got {tuple(kv_cache.shape)}"
        )
    if kv_cache.dtype != torch.uint8:
        raise ValueError(f"kv_cache must be uint8 fp8_ds_mla, got {kv_cache.dtype}")
    if (
        kv_cache.stride(2) != 1
        or kv_cache.stride(1) != PACKED_ROW_BYTES
        or kv_cache.stride(0) % 4 != 0
        or kv_cache.data_ptr() % 4 != 0
        or kv_cache.storage_offset() % 4 != 0
    ):
        raise ValueError("kv_cache rows must be contiguous 656-byte and 4-byte aligned")
    if window_size < 1:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale}")
    if block_table.ndim != 2 or block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("block_table must be 2D int32/int64")
    if seq_lens.ndim != 1 or seq_lens.dtype not in (torch.int32, torch.int64):
        raise ValueError("seq_lens must be 1D int32/int64")
    if query_start_loc.ndim != 1 or query_start_loc.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("query_start_loc must be 1D int32/int64")

    total_tokens, num_heads, _ = q.shape
    page_size = int(kv_cache.shape[1])
    grid_reqs = int(seq_lens.shape[0] if num_reqs is None else num_reqs)
    if grid_reqs < 0 or grid_reqs > seq_lens.shape[0] or grid_reqs > block_table.shape[0]:
        raise ValueError("num_reqs exceeds seq_lens or block_table")
    if query_start_loc.shape[0] < grid_reqs + 1:
        raise ValueError("query_start_loc must have length >= num_reqs + 1")

    if sinks is not None:
        if sinks.shape != (num_heads,) or sinks.dtype != torch.float32:
            raise ValueError(f"sinks must be FP32 [{num_heads}], got {sinks.dtype} {tuple(sinks.shape)}")
        sinks_c = sinks.contiguous()
    else:
        sinks_c = None

    dtype = q.dtype if output_dtype is None else output_dtype
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"output dtype must be bfloat16 or float32, got {dtype}")

    write_lse = bool(return_lse or lse is not None)
    if out is None:
        out_buf, lse_buf = _hy4_kernels._sparse_outputs(
            q.device, total_tokens, num_heads, LATENT_DIM, dtype, use_reserved_output
        )
        out_tensor = out_buf
        lse_tensor = lse if lse is not None else (lse_buf if write_lse else None)
    else:
        if out.shape != (total_tokens, num_heads, LATENT_DIM) or not out.is_contiguous():
            raise ValueError(
                f"out must be contiguous [{total_tokens}, {num_heads}, {LATENT_DIM}]"
            )
        if out.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"out dtype must be bfloat16 or float32, got {out.dtype}")
        out_tensor = out
        if lse is not None:
            if lse.shape != (total_tokens, num_heads) or lse.dtype != torch.float32:
                raise ValueError(f"lse must be FP32 [{total_tokens}, {num_heads}]")
            lse_tensor = lse
        elif write_lse:
            lse_tensor = torch.empty(
                (total_tokens, num_heads), dtype=torch.float32, device=q.device
            )
        else:
            lse_tensor = None

    if total_tokens == 0 or grid_reqs == 0:
        if total_tokens > 0:
            out_tensor.zero_()
            if lse_tensor is not None:
                if sinks_c is not None:
                    lse_tensor.copy_(sinks_c.unsqueeze(0).expand_as(lse_tensor))
                else:
                    lse_tensor.fill_(float("-inf"))
        return out_tensor, lse_tensor

    if max_rows_per_req is None:
        max_q_len = max(1, triton.cdiv(total_tokens, grid_reqs))
    else:
        max_q_len = int(max_rows_per_req)
    if max_q_len < 1:
        raise ValueError(f"max_rows_per_req must be positive, got {max_q_len}")

    q_c = q if q.stride(-1) == 1 else q.contiguous()
    seq_lens_c = seq_lens if seq_lens.stride(0) == 1 else seq_lens.contiguous()
    qsl_c = (
        query_start_loc
        if query_start_loc.stride(0) == 1
        else query_start_loc.contiguous()
    )
    kv_i16 = kv_cache.view(torch.int16)
    kv_f32 = kv_cache.view(torch.float32)
    kv_bf16 = kv_cache.view(torch.bfloat16)

    head_group, block_m, block_n, num_splits, num_warps, num_stages = select_config(
        num_reqs=grid_reqs,
        max_rows_per_req=max_q_len,
        num_heads=num_heads,
        page_size=page_size,
        window_size=window_size,
        override=_config_override,
    )
    num_head_groups = triton.cdiv(num_heads, head_group)
    m_per_group = max_q_len * head_group
    num_m_tiles = triton.cdiv(m_per_group, block_m)
    aligned_page = (page_size % block_n) == 0
    contiguous_pages = kv_cache.stride(0) == page_size * PACKED_ROW_BYTES
    keep_q_in_regs = block_m <= 32

    use_asm = (
        q_c.device.type == "cuda"
        and not triton.knobs.runtime.interpret
        and torch.version.hip is None
    )
    dot_rope_fp32 = not use_asm
    hot_stages = num_stages if use_asm else 1
    split_p = (
        bool(_config_override["split_p"])
        if (_config_override and "split_p" in _config_override)
        else True
    )

    # Fold constant 256.0 (E4M3FN -> FP16 * 2^-8 unpack scale) outside the loop.
    qk_scale_fp8 = float(scale) * 256.0 * float(LOG2E)
    qk_rope_scale = float(scale) * float(LOG2E)
    window_left = int(window_size) - 1

    if num_splits == 1:
        dummy = torch.empty(0, dtype=torch.float32, device=q_c.device)
        pm = dummy
        pl = dummy
        po = dummy
        pm_strides = (0, 0, 0, 0)
        po_strides = (0, 0, 0, 0)
    else:
        pm, pl, po = _get_swa_workspace(
            q_c.device, grid_reqs, num_head_groups, m_per_group, num_splits
        )
        pm_strides = (pm.stride(0), pm.stride(1), pm.stride(2), pm.stride(3))
        po_strides = (po.stride(0), po.stride(1), po.stride(2), po.stride(3))

    sink_arg = sinks_c if sinks_c is not None else q_c
    lse_arg = lse_tensor if lse_tensor is not None else out_tensor
    lse_s0 = lse_tensor.stride(0) if lse_tensor is not None else 0
    lse_s1 = lse_tensor.stride(1) if lse_tensor is not None else 0

    grid1 = (grid_reqs, num_head_groups, num_m_tiles * num_splits)
    _hy4_swa_multirow_stage1_kernel[grid1](
        q_c,
        kv_i16,
        kv_f32,
        kv_bf16,
        block_table,
        seq_lens_c,
        qsl_c,
        sink_arg,
        out_tensor,
        lse_arg,
        pm,
        pl,
        po,
        q_c.stride(0),
        q_c.stride(1),
        kv_i16.stride(0),
        kv_f32.stride(0),
        kv_bf16.stride(0),
        block_table.stride(0),
        block_table.stride(1),
        out_tensor.stride(0),
        out_tensor.stride(1),
        lse_s0,
        lse_s1,
        pm_strides[0],
        pm_strides[1],
        pm_strides[2],
        pm_strides[3],
        po_strides[0],
        po_strides[1],
        po_strides[2],
        po_strides[3],
        grid_reqs,
        total_tokens,
        qk_scale_fp8,
        qk_rope_scale,
        window_left,
        max_q_len,
        m_per_group,
        H=num_heads,
        HEAD_GROUP=head_group,
        NUM_HEAD_GROUPS=num_head_groups,
        PAGE_SIZE=page_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NUM_SPLITS=num_splits,
        HOT_STAGES=hot_stages,
        CONTIGUOUS_PAGES=contiguous_pages,
        KV_I16_STRIDE_T=KV_I16_STRIDE_T,
        KV_F32_STRIDE_T=KV_F32_STRIDE_T,
        KV_BF16_STRIDE_T=KV_BF16_STRIDE_T,
        ALIGNED_PAGE=aligned_page,
        KEEP_Q_IN_REGS=keep_q_in_regs,
        HAS_SINK=(sinks_c is not None),
        WRITE_LSE=write_lse,
        USE_ASM=use_asm,
        DOT_ROPE_FP32=dot_rope_fp32,
        SPLIT_P=split_p,
        num_warps=num_warps,
        num_stages=hot_stages,
    )

    if num_splits > 1:
        splits_pad = triton.next_power_of_2(num_splits)
        m_block = _select_stage2_m_block(grid_reqs, num_head_groups, m_per_group)
        grid2 = (grid_reqs, num_head_groups, triton.cdiv(m_per_group, m_block))
        _hy4_swa_multirow_stage2_kernel[grid2](
            pm,
            pl,
            po,
            sink_arg,
            seq_lens_c,
            qsl_c,
            out_tensor,
            lse_arg,
            pm_strides[0],
            pm_strides[1],
            pm_strides[2],
            pm_strides[3],
            po_strides[0],
            po_strides[1],
            po_strides[2],
            po_strides[3],
            out_tensor.stride(0),
            out_tensor.stride(1),
            lse_s0,
            lse_s1,
            grid_reqs,
            total_tokens,
            max_q_len,
            m_per_group,
            H=num_heads,
            HEAD_GROUP=head_group,
            NUM_HEAD_GROUPS=num_head_groups,
            NUM_SPLITS=num_splits,
            SPLITS_PAD=splits_pad,
            M_BLOCK=m_block,
            HAS_SINK=(sinks_c is not None),
            WRITE_LSE=write_lse,
            num_warps=4,
            num_stages=1,
        )

    return out_tensor, lse_tensor


def specialization_key(
    grid_reqs: int,
    max_q_len: int,
    num_heads: int,
    page_size: int,
    window_size: int,
    has_sink: bool,
    write_lse: bool,
    *,
    use_asm: bool = True,
    override: dict | None = None,
) -> tuple[tuple, tuple | None]:
    """Return ``(stage1_key, stage2_key_or_none)`` for a serving launch.

    Runtime shape scalars (``max_q_len``, ``m_per_group``, ``num_reqs``,
    ``total_tokens``, ``bt_stride_r``, ``window_left``, ``pm_stride_r``,
    ``pm_stride_hg``) are unspecialized via ``do_not_specialize``, so two
    serving launches with equal keys compile to the exact same Triton binaries.
    """
    head_group, block_m, block_n, num_splits, num_warps, num_stages = select_config(
        num_reqs=grid_reqs,
        max_rows_per_req=max_q_len,
        num_heads=num_heads,
        page_size=page_size,
        window_size=window_size,
        override=override,
    )
    num_head_groups = triton.cdiv(num_heads, head_group)
    m_per_group = max_q_len * head_group
    aligned_page = (page_size % block_n) == 0
    keep_q_in_regs = block_m <= 32
    dot_rope_fp32 = not use_asm
    hot_stages = num_stages if use_asm else 1
    split_p = (
        bool(override["split_p"])
        if (override and "split_p" in override)
        else True
    )
    stage1_key = (
        int(num_heads),
        int(head_group),
        int(page_size),
        int(block_m),
        int(block_n),
        int(num_splits),
        int(hot_stages),
        bool(aligned_page),
        bool(keep_q_in_regs),
        bool(has_sink),
        bool(write_lse),
        bool(use_asm),
        bool(dot_rope_fp32),
        int(num_warps),
        bool(split_p),
    )
    if num_splits > 1:
        splits_pad = triton.next_power_of_2(num_splits)
        m_block = _select_stage2_m_block(grid_reqs, num_head_groups, m_per_group)
        stage2_key: tuple | None = (
            int(num_heads),
            int(head_group),
            int(num_splits),
            int(splits_pad),
            int(m_block),
            bool(has_sink),
            bool(write_lse),
        )
    else:
        stage2_key = None
    return stage1_key, stage2_key


def serving_warmup_variants(
    num_heads: int,
    page_size: int,
    window_size: int,
    has_sink: bool,
    write_lse: bool,
    max_rows: int = SWA_MULTIROW_MAX_ROWS,
    max_rows_per_req: int = SWA_MULTIROW_MAX_ROWS_PER_REQ,
    *,
    min_rows: int = SWA_MULTIROW_MIN_ROWS,
    use_asm: bool = True,
) -> list[dict]:
    """Enumerate every unique Stage-1 + Stage-2 specialization serving can launch.

    Walks all ``(grid_reqs, max_q_len)`` pairs reachable by
    ``can_use_swa_multirow`` (``33..64`` total rows, ``1..16`` rows/req) and
    deduplicates by the full Stage-1 + Stage-2 specialization key.
    """
    seen: dict[tuple[tuple, tuple | None], dict] = {}
    max_grid_reqs = max(int(max_rows), 9)
    for max_q_len in range(1, int(max_rows_per_req) + 1):
        for grid_reqs in range(1, max_grid_reqs + 1):
            if grid_reqs * max_q_len < int(min_rows):
                continue
            s1_key, s2_key = specialization_key(
                grid_reqs=grid_reqs,
                max_q_len=max_q_len,
                num_heads=num_heads,
                page_size=page_size,
                window_size=window_size,
                has_sink=has_sink,
                write_lse=write_lse,
                use_asm=use_asm,
            )
            full_key = (s1_key, s2_key)
            if full_key in seen:
                continue
            seen[full_key] = {
                "grid_reqs": grid_reqs,
                "max_q_len": max_q_len,
                "total_tokens": min(int(max_rows), max(int(min_rows), grid_reqs)),
                "stage1_key": s1_key,
                "stage2_key": s2_key,
            }
    return list(seen.values())


def warm_swa_multirow_signature(
    device: torch.device,
    *,
    num_heads: int,
    page_size: int,
    window_size: int,
    has_sink: bool,
    write_lse: bool,
    scale: float,
    max_rows: int = SWA_MULTIROW_MAX_ROWS,
    max_rows_per_req: int = SWA_MULTIROW_MAX_ROWS_PER_REQ,
    min_rows: int = SWA_MULTIROW_MIN_ROWS,
) -> int:
    """Compile every serving variant for one SWA multi-row signature on tiny scratch tensors."""
    dev = torch.device(device)
    use_asm = (
        dev.type == "cuda"
        and not triton.knobs.runtime.interpret
        and torch.version.hip is None
    )
    variants = serving_warmup_variants(
        num_heads=num_heads,
        page_size=page_size,
        window_size=window_size,
        has_sink=has_sink,
        write_lse=write_lse,
        max_rows=max_rows,
        max_rows_per_req=max_rows_per_req,
        min_rows=min_rows,
        use_asm=use_asm,
    )
    if not variants:
        return 0
    max_t = max(v["total_tokens"] for v in variants)
    max_reqs = max(v["grid_reqs"] for v in variants)
    with torch.no_grad():
        kv_cache = torch.zeros(
            (2, page_size, PACKED_ROW_BYTES), dtype=torch.uint8, device=dev
        )
        q_buf = torch.zeros(
            (max_t, num_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev
        )
        sinks = (
            torch.zeros((num_heads,), dtype=torch.float32, device=dev)
            if has_sink
            else None
        )
        bt_buf = torch.zeros((max_reqs, 2), dtype=torch.int32, device=dev)
        seq_buf = torch.zeros((max_reqs,), dtype=torch.int32, device=dev)
        qsl_buf = torch.zeros((max_reqs + 1,), dtype=torch.int32, device=dev)
        for v in variants:
            grid_reqs = v["grid_reqs"]
            hy4_swa_multirow_attention(
                q_buf[: v["total_tokens"]],
                kv_cache,
                bt_buf[:grid_reqs],
                seq_buf[:grid_reqs],
                qsl_buf[: grid_reqs + 1],
                window_size,
                scale,
                sinks=sinks,
                return_lse=write_lse,
                max_rows_per_req=v["max_q_len"],
                num_reqs=grid_reqs,
                use_reserved_output=False,
            )
    return len(variants)


def can_use_swa_multirow(
    impl,
    q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    kv_cache: torch.Tensor,
    attn_metadata,
    *,
    min_rows: int = SWA_MULTIROW_MIN_ROWS,
    max_rows: int = SWA_MULTIROW_MAX_ROWS,
    max_rows_per_req: int = SWA_MULTIROW_MAX_ROWS_PER_REQ,
) -> bool:
    """Return True when this SWA forward_mqa call is eligible for multi-row decode."""
    if not getattr(impl, "is_swa_attention", False):
        return False
    if int(getattr(impl, "dcp_world_size", 1)) != 1:
        return False
    if isinstance(getattr(impl, "index_group", None), HiSparseMLAIndexGroup):
        return False
    sliding_window = getattr(impl, "sliding_window", None)
    if not isinstance(sliding_window, int) or sliding_window < 1:
        return False
    if attn_metadata is None:
        return False
    if int(getattr(attn_metadata, "topk_start", 0) or 0) != 0:
        return False

    if isinstance(q, tuple):
        if len(q) != 2 or q[0].ndim != 3 or q[1].ndim != 3:
            return False
        if q[0].shape[0] != q[1].shape[0] or q[0].shape[1] != q[1].shape[1]:
            return False
        if q[0].shape[2] + q[1].shape[2] != HEAD_DIM:
            return False
        if q[0].dtype != torch.bfloat16 or q[1].dtype != torch.bfloat16:
            return False
        total_tokens = int(q[0].shape[0])
        q_dev = q[0].device
    else:
        if q.ndim != 3 or q.shape[2] != HEAD_DIM or q.dtype != torch.bfloat16:
            return False
        total_tokens = int(q.shape[0])
        q_dev = q.device

    if total_tokens < min_rows or total_tokens > max_rows:
        return False

    if q_dev.type == "cuda":
        if torch.version.hip is not None:
            return False
    elif not triton.knobs.runtime.interpret:
        return False

    if (
        kv_cache.ndim != 3
        or kv_cache.dtype != torch.uint8
        or kv_cache.shape[2] != PACKED_ROW_BYTES
        or kv_cache.stride(2) != 1
        or kv_cache.stride(1) != PACKED_ROW_BYTES
        or kv_cache.stride(0) % 4 != 0
        or kv_cache.data_ptr() % 4 != 0
        or kv_cache.storage_offset() % 4 != 0
    ):
        return False

    meta_block_size = getattr(attn_metadata, "block_size", None)
    if meta_block_size is not None and int(meta_block_size) != int(kv_cache.shape[1]):
        return False

    block_table = getattr(attn_metadata, "block_table", None)
    seq_lens = getattr(attn_metadata, "seq_lens", None)
    query_start_loc = getattr(attn_metadata, "query_start_loc", None)
    if block_table is None or seq_lens is None or query_start_loc is None:
        return False

    num_reqs = int(getattr(attn_metadata, "num_reqs", 0) or 0)
    max_q_len = int(getattr(attn_metadata, "max_query_len", 0) or 0)
    if num_reqs < 1 or max_q_len < 1 or max_q_len > max_rows_per_req:
        return False
    if (
        num_reqs > block_table.shape[0]
        or num_reqs > seq_lens.shape[0]
        or num_reqs + 1 > query_start_loc.shape[0]
    ):
        return False
    if num_reqs * max_q_len < total_tokens:
        return False
    return True


def try_swa_multirow_forward_mqa(
    impl,
    q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    kv_c_and_k_pe_cache: torch.Tensor,
    attn_metadata,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Backend dispatch entry for ``Hy4TritonSWAImpl.forward_mqa``.

    Returns ``(output, lse_or_none)`` when handled, or ``None`` to fall back to
    the stock ``SparseMLACommonImpl.forward_mqa`` path.
    """
    global _SWA_MULTIROW_LOGGED
    if not can_use_swa_multirow(impl, q, kv_c_and_k_pe_cache, attn_metadata):
        return None

    q_cat = torch.cat(q, dim=-1) if isinstance(q, tuple) else q
    need_lse = bool(getattr(impl, "need_to_return_lse_for_decode", False))
    use_reserved = bool(getattr(impl, "_use_reserved_output", False))
    num_reqs = int(attn_metadata.num_reqs)
    max_q_len = int(attn_metadata.max_query_len)
    window_size = int(impl.sliding_window)

    if not _SWA_MULTIROW_LOGGED:
        _SWA_MULTIROW_LOGGED = True
        logger.info_once(
            "%s=1 active: causal multi-row SWA decode (min_rows=%d, max_rows=%d, "
            "max_rows_per_req=%d, first_shape=(T=%d, reqs=%d, max_q=%d, H=%d, W=%d))",
            SWA_MULTIROW_ENV,
            SWA_MULTIROW_MIN_ROWS,
            SWA_MULTIROW_MAX_ROWS,
            SWA_MULTIROW_MAX_ROWS_PER_REQ,
            q_cat.shape[0],
            num_reqs,
            max_q_len,
            q_cat.shape[1],
            window_size,
            scope="process",
        )

    out, lse = hy4_swa_multirow_attention(
        q_cat,
        kv_c_and_k_pe_cache,
        attn_metadata.block_table,
        attn_metadata.seq_lens,
        attn_metadata.query_start_loc,
        window_size,
        float(impl.scale),
        sinks=getattr(impl, "sinks", None),
        return_lse=need_lse,
        max_rows_per_req=max_q_len,
        num_reqs=num_reqs,
        use_reserved_output=use_reserved,
    )
    return out, lse if need_lse else None


def hy4_swa_fp64_reference(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    window_size: int,
    scale: float,
    *,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 causal sliding-window MLA reference over paged ``fp8_ds_mla`` KV."""
    from vllm.merlin.hy4_reference import unpack_mla_reference

    q_cpu = q.detach().cpu().to(torch.float64)
    kv_cpu = kv_cache.detach().cpu()
    bt_cpu = block_table.detach().cpu()
    seq_cpu = seq_lens.detach().cpu().tolist()
    qsl_cpu = query_start_loc.detach().cpu().tolist()
    sinks_cpu = sinks.detach().cpu().to(torch.float64) if sinks is not None else None

    total_tokens, num_heads, _ = q_cpu.shape
    num_pages, page_size, _ = kv_cpu.shape
    out = torch.zeros((total_tokens, num_heads, LATENT_DIM), dtype=torch.float64)
    lse = torch.full((total_tokens, num_heads), float("-inf"), dtype=torch.float64)
    if sinks_cpu is not None:
        lse[:] = sinks_cpu.unsqueeze(0)

    num_reqs = min(len(seq_cpu), len(qsl_cpu) - 1, bt_cpu.shape[0])
    window_left = int(window_size) - 1
    unpacked_pages: dict[int, torch.Tensor] = {}

    def _get_page(pid: int) -> torch.Tensor:
        t = unpacked_pages.get(pid)
        if t is None:
            t = unpack_mla_reference(kv_cpu[pid]).to(torch.float64)
            unpacked_pages[pid] = t
        return t

    for req in range(num_reqs):
        q_start = int(qsl_cpu[req])
        q_end = int(qsl_cpu[req + 1])
        q_len = max(0, q_end - q_start)
        seq_len = int(seq_cpu[req])
        if q_len <= 0 or seq_len <= 0:
            continue
        t_min = max(0, (seq_len - q_len) - window_left)
        if t_min >= seq_len:
            continue
        toks = list(range(t_min, seq_len))
        kv_rows = torch.stack(
            [_get_page(int(bt_cpu[req, t // page_size]))[t % page_size] for t in toks],
            dim=0,
        )  # [U, 576] FP64
        tok_t = torch.tensor(toks, dtype=torch.int64)
        for r in range(q_len):
            tok_idx = q_start + r
            if tok_idx >= total_tokens:
                break
            pos = seq_len - q_len + r
            lo = max(0, pos - window_left)
            hi = pos
            valid = (tok_t >= lo) & (tok_t <= hi)
            if not valid.any():
                continue
            q_row = q_cpu[tok_idx]  # [H, 576]
            logits = (q_row @ kv_rows.T) * float(scale)  # [H, U]
            logits = logits.masked_fill(~valid.unsqueeze(0), float("-inf"))
            if sinks_cpu is not None:
                denom_logits = torch.cat([logits, sinks_cpu.unsqueeze(1)], dim=1)
            else:
                denom_logits = logits
            row_lse = torch.logsumexp(denom_logits, dim=1)
            safe_lse = torch.where(torch.isfinite(row_lse), row_lse, 0.0)
            probs = torch.exp(logits - safe_lse.unsqueeze(1))
            out[tok_idx] = probs @ kv_rows[:, :LATENT_DIM]
            lse[tok_idx] = row_lse

    return out, lse
