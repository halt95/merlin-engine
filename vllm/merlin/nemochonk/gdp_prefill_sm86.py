# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Exact no-expansion Gated DeltaProduct (GDP) chunked prefill on sm_86.

Upstream's non-Blackwell GDP prefill (`vllm/models/mistral/mistral_large5/
nvidia/gdp.py:gated_delta_net_prefill`) expands each token into `NH` (3 in
NemoChonk) consecutive FLA steps (zero `q` on steps `0..NH-2`, zero log-decay
`g` on steps `1..NH-1`), copies `k`, `v` and `beta` into 3x contiguous
transposed buffers, runs `l2norm_fwd` over 3x `q` (two thirds zero), runs the
FLA chunked delta rule over `cu_seqlens * NH` (64-step chunks), allocates a 3x
output buffer and slices `[:, -1]`.

This module keeps the exact 64-step chunking and per-step arithmetic so every
intermediate (`g_cumsum`, `A`, `w`, `u`, `h`, `v_new`), the FP32 final state
and the `[T, HV, V]` output are bit-identical to `gated_delta_net_prefill`,
while removing the wasted work:

1. Strided L2-norm of real `q` only (`[T, Hg, K]`) directly from `mixed_qkv`
   views (no 3x zero-filled `expanded_q` allocation, scatter, or zero-row norm),
   and strided L2-norm of `k` (`[T, Hg, NH, K]` -> `[1, T*NH, Hg, K]`, dropping
   the 3x `k.transpose(1, 2).contiguous()` copy). Both reproduce FLA's
   `l2norm_fwd_kernel2` arithmetic (`tl.rsqrt(sum + eps)`) bit for bit.
2. Folded `chunk_local_cumsum` reading `[T, H]` directly (`j == 0` loads `g`,
   `j > 0` uses `0.0`), dropping `expanded_g`.
3. Folded `chunk_scaled_dot_kkt` and `recompute_w_u` reading `[T, HV, NH]`
   `beta` and `[T, HV, NH, V]` `v` directly, dropping the 3x `beta` and `v`
   expansion copies.
4. Query-only `chunk_fwd_o`: each 64-step chunk has at most `ceil(64 / NH)`
   real query rows (21 or 22 for `NH = 3`, in a `BQ = 32` tile instead of
   `BT = 64`), reads `q_norm` directly from `[T, Hg, K]` and writes `o`
   directly to `[T, HV, V]` (no 3x output buffer or `[:, -1]` slice). With
   `BK = 32` unchanged and `BV = 64` for `V >= 64` (single CTA across `V = 64`,
   halving `Q @ K^T` recomputation on top of the `BQ` reduction), every `tl.dot`
   keeps FLA's exact reduction axes and accumulation order.

`solve_tril` and `chunk_gated_delta_rule_fwd_h` are called directly from the
vendored FLA ops on the bit-identical `A`, `k_norm`, `w`, `u`, `g_cumsum`
tensors, preserving the FP32 recurrent state rule.
"""

from __future__ import annotations

import contextlib
import os

import torch

from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import (
    _L2NORM_MBLOCK,
    USE_DEFAULT_FLA_NORM,
    _l2norm_block_dim,
    l2norm_fwd,
)
from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    tensor_cache,
)
from vllm.triton_utils import tl, tldevice, triton


@tensor_cache
def _householder_step_offsets(
    cu_seqlens: torch.Tensor, num_householder: int
) -> torch.Tensor:
    return cu_seqlens * num_householder


def _use_fast_exp() -> bool:
    return os.environ.get("FLA_USE_FAST_OPS", "0") == "1"


def chunk_query_positions(
    seq_len_tokens: int, nh: int, chunk_size: int = FLA_CHUNK_SIZE
) -> list[tuple[int, int, list[int], list[int]]]:
    """Per-chunk `(chunk_idx, r0, local_rows, token_indices)` for a sequence of
    `seq_len_tokens` tokens expanded into `nh` steps per token.

    Matches the index math of `_gdp_chunk_fwd_kernel_o` exactly so CPU geometry
    tests can verify bijective coverage across every 64-step phase boundary.
    """
    if seq_len_tokens <= 0:
        return []
    seq_steps = seq_len_tokens * nh
    num_chunks = (seq_steps + chunk_size - 1) // chunk_size
    out: list[tuple[int, int, list[int], list[int]]] = []
    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * chunk_size
        r0 = (nh - 1) - (chunk_start % nh)
        local_rows: list[int] = []
        tok_indices: list[int] = []
        r = r0
        while r < chunk_size and chunk_start + r < seq_steps:
            local_rows.append(r)
            tok_indices.append((chunk_start + r) // nh)
            r += nh
        out.append((chunk_idx, r0, local_rows, tok_indices))
    return out


# ----------------------------------------------------------- strided L2-norm


@triton.jit(do_not_specialize=["M", "stride_t", "stride_h"])
def _gdp_l2norm_q_kernel(
    X,
    Y,
    stride_t,
    stride_h,
    eps,
    M,
    Hg: tl.constexpr,
    N: tl.constexpr,
    BD: tl.constexpr,
    MBLOCK: tl.constexpr,
):
    xoffset = tl.program_id(0).to(tl.int64) * MBLOCK
    row_idx = (xoffset + tl.arange(0, MBLOCK).to(tl.int64))[:, None]
    xmask = row_idx < M
    rindex = tl.arange(0, BD)[None, :]
    cmask = rindex < N
    mask = xmask & cmask
    t_idx = row_idx // Hg
    h_idx = row_idx % Hg
    xs = tl.load(
        X + t_idx * stride_t + h_idx * stride_h + rindex, mask, other=0.0
    ).to(tl.float32)
    square = tl.broadcast_to(xs * xs, [MBLOCK, BD])
    square_sum = tl.sum(tl.where(xmask, square, 0.0), 1)[:, None]
    rsqrt = tl.rsqrt(square_sum + eps)
    tl.store(Y + (rindex + N * row_idx), xs * rsqrt, mask)


@triton.jit(do_not_specialize=["M", "stride_t", "stride_h", "stride_nh"])
def _gdp_l2norm_k_kernel(
    X,
    Y,
    stride_t,
    stride_h,
    stride_nh,
    eps,
    M,
    Hg: tl.constexpr,
    NH: tl.constexpr,
    N: tl.constexpr,
    BD: tl.constexpr,
    MBLOCK: tl.constexpr,
):
    xoffset = tl.program_id(0).to(tl.int64) * MBLOCK
    row_idx = (xoffset + tl.arange(0, MBLOCK).to(tl.int64))[:, None]
    xmask = row_idx < M
    rindex = tl.arange(0, BD)[None, :]
    cmask = rindex < N
    mask = xmask & cmask
    step = row_idx // Hg
    h_idx = row_idx % Hg
    t_idx = step // NH
    j_idx = step % NH
    xs = tl.load(
        X + t_idx * stride_t + h_idx * stride_h + j_idx * stride_nh + rindex,
        mask,
        other=0.0,
    ).to(tl.float32)
    square = tl.broadcast_to(xs * xs, [MBLOCK, BD])
    square_sum = tl.sum(tl.where(xmask, square, 0.0), 1)[:, None]
    rsqrt = tl.rsqrt(square_sum + eps)
    tl.store(Y + (rindex + N * row_idx), xs * rsqrt, mask)


def gdp_l2norm_q(q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalise real queries `[T, Hg, K]` directly from strided views.

    Bit-identical to `l2norm_fwd(expanded_q)[0].unflatten(0, (-1, NH))[:, -1]`
    without allocating or normalising the `NH - 1` zero rows per token.
    """
    t_tok, hg, k_dim = q.shape
    if USE_DEFAULT_FLA_NORM:
        return l2norm_fwd(q.contiguous(), eps=eps)
    if q.stride(-1) != 1:
        q = q.contiguous()
    y = torch.empty((t_tok, hg, k_dim), dtype=q.dtype, device=q.device)
    m = t_tok * hg
    if m == 0:
        return y
    bd = _l2norm_block_dim(q.element_size(), k_dim)
    if k_dim > bd:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")
    grid = (triton.cdiv(m, _L2NORM_MBLOCK),)
    _gdp_l2norm_q_kernel[grid](
        q,
        y,
        q.stride(0),
        q.stride(1),
        eps,
        m,
        Hg=hg,
        N=k_dim,
        BD=bd,
        MBLOCK=_L2NORM_MBLOCK,
    )
    return y


def gdp_l2norm_k(k: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalise `[T, Hg, NH, K]` directly into `[1, T * NH, Hg, K]`.

    Folds the `k.transpose(1, 2).flatten(0, 1).contiguous()` expansion copy
    into the L2-norm kernel; bit-identical to `l2norm_fwd` on the expanded key.
    """
    t_tok, hg, nh, k_dim = k.shape
    if USE_DEFAULT_FLA_NORM:
        k_exp = k.transpose(1, 2).flatten(0, 1).unsqueeze(0).contiguous()
        return l2norm_fwd(k_exp, eps=eps)
    if k.stride(-1) != 1:
        k = k.contiguous()
    y = torch.empty((1, t_tok * nh, hg, k_dim), dtype=k.dtype, device=k.device)
    m = t_tok * nh * hg
    if m == 0:
        return y
    bd = _l2norm_block_dim(k.element_size(), k_dim)
    if k_dim > bd:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")
    grid = (triton.cdiv(m, _L2NORM_MBLOCK),)
    _gdp_l2norm_k_kernel[grid](
        k,
        y,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        eps,
        m,
        Hg=hg,
        NH=nh,
        N=k_dim,
        BD=bd,
        MBLOCK=_L2NORM_MBLOCK,
    )
    return y


# -------------------------------------------------------- folded chunk cumsum


@triton.jit(
    do_not_specialize=["stride_g_t", "stride_g_h"],
    do_not_specialize_on_alignment=["cu_seqlens", "chunk_indices"],
)
def _gdp_chunk_local_cumsum_scalar_kernel(
    g,
    o,
    cu_seqlens,
    chunk_indices,
    stride_g_t,
    stride_g_h,
    H: tl.constexpr,
    NH: tl.constexpr,
    BT: tl.constexpr,
):
    i_tg = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos_tok = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos_tok = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    bos_step = bos_tok * NH
    seq_steps = (eos_tok - bos_tok) * NH

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    m_t = o_t < seq_steps
    tok_idx = bos_tok + (o_t // NH)
    m_g = m_t & ((o_t % NH) == 0)

    p_s = g + tok_idx * stride_g_t + i_h * stride_g_h
    b_s = tl.load(p_s, mask=m_g, other=0.0).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0)
    p_o = o + (bos_step + o_t) * H + i_h
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


def gdp_chunk_local_cumsum(
    g: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    *,
    chunk_size: int = FLA_CHUNK_SIZE,
    chunk_indices: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Chunk-local cumsum over expanded steps, reading `[T, H]` `g` directly
    (`j == 0` applies `g`, `j > 0` uses `0.0`). Returns `[1, T * NH, H]`."""
    t_tok, h = g.shape
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), (
        "chunk_size must be a power of 2"
    )
    if chunk_indices is None:
        cu_step = _householder_step_offsets(cu_seqlens, num_householder)
        chunk_indices = prepare_chunk_indices(cu_step, chunk_size)
    nt = len(chunk_indices)
    out = torch.empty(
        (1, t_tok * num_householder, h), dtype=output_dtype, device=g.device
    )
    if nt == 0 or t_tok == 0:
        return out
    _gdp_chunk_local_cumsum_scalar_kernel[(nt, h)](
        g,
        out,
        cu_seqlens,
        chunk_indices,
        g.stride(0),
        g.stride(1),
        H=h,
        NH=num_householder,
        BT=chunk_size,
        num_warps=4,
        num_stages=3,
    )
    return out


# ---------------------------------------------- folded scaled_dot_kkt + WY


@triton.jit(
    do_not_specialize=["stride_b_t", "stride_b_h", "stride_b_nh"],
    do_not_specialize_on_alignment=["cu_seqlens", "chunk_indices"],
)
def _gdp_chunk_scaled_dot_kkt_fwd_kernel(
    k,
    beta,
    g,
    A,
    cu_seqlens,
    chunk_indices,
    stride_b_t,
    stride_b_h,
    stride_b_nh,
    H: tl.constexpr,
    Hg: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_FAST_EXP: tl.constexpr,
):
    i_tg = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos_tok = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos_tok = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    bos = bos_tok * NH
    seq_steps = (eos_tok - bos_tok) * NH

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    m_t = o_t < seq_steps

    tok_idx = bos_tok + (o_t // NH)
    hh_idx = o_t % NH
    p_beta = beta + tok_idx * stride_b_t + i_h * stride_b_h + hh_idx * stride_b_nh
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    i_hg = i_h // (H // Hg)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        p_k = (
            k
            + (bos * Hg + i_hg) * K
            + o_t[:, None] * (Hg * K)
            + o_k[None, :]
        )
        b_k = tl.load(p_k, mask=m_t[:, None] & (o_k < K)[None, :], other=0.0)
        b_A = tl.dot(b_k, tl.trans(b_k), b_A)

    p_g = g + (bos + o_t) * H + i_h
    b_g = tl.load(p_g, mask=m_t, other=0.0)
    b_g_diff = b_g[:, None] - b_g[None, :]
    if USE_FAST_EXP:
        b_A = b_A * tldevice.fast_expf(b_g_diff)
    else:
        b_A = b_A * tl.exp(b_g_diff)
    b_A = b_A * b_beta[:, None]

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_A = tl.where(m_A, b_A, 0)
    p_A = (
        A
        + (bos * H + i_h) * BT
        + o_t[:, None] * (BT * H)
        + tl.arange(0, BT)[None, :]
    )
    tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_t[:, None])


def gdp_chunk_scaled_dot_kkt_fwd(
    k_norm: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    *,
    chunk_size: int = FLA_CHUNK_SIZE,
    chunk_indices: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """`chunk_scaled_dot_kkt_fwd` reading `[T, H, NH]` `beta` directly."""
    b, t_step, hg, k_dim = k_norm.shape
    assert b == 1
    h = beta.shape[1]
    bt = chunk_size
    if chunk_indices is None:
        cu_step = _householder_step_offsets(cu_seqlens, num_householder)
        chunk_indices = prepare_chunk_indices(cu_step, bt)
    nt = len(chunk_indices)
    a = torch.empty((1, t_step, h, bt), device=k_norm.device, dtype=output_dtype)
    if nt == 0 or t_step == 0:
        return a
    _gdp_chunk_scaled_dot_kkt_fwd_kernel[(nt, h)](
        k=k_norm,
        beta=beta,
        g=g_cumsum,
        A=a,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        stride_b_t=beta.stride(0),
        stride_b_h=beta.stride(1),
        stride_b_nh=beta.stride(2),
        H=h,
        Hg=hg,
        NH=num_householder,
        K=k_dim,
        BT=bt,
        BK=32,
        USE_FAST_EXP=_use_fast_exp(),
        num_warps=8,
        num_stages=3,
    )
    return a


@triton.jit(
    do_not_specialize=[
        "stride_v_t",
        "stride_v_h",
        "stride_v_nh",
        "stride_b_t",
        "stride_b_h",
        "stride_b_nh",
    ],
    do_not_specialize_on_alignment=["cu_seqlens", "chunk_indices"],
)
def _gdp_recompute_w_u_fwd_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    stride_v_t,
    stride_v_h,
    stride_v_nh,
    stride_b_t,
    stride_b_h,
    stride_b_nh,
    H: tl.constexpr,
    Hg: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_tg = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos_tok = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos_tok = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    bos = bos_tok * NH
    seq_steps = (eos_tok - bos_tok) * NH

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_A = tl.arange(0, BT)
    m_t = o_t < seq_steps
    m_A = m_t[:, None] & (o_A[None, :] < BT)

    tok_idx = bos_tok + (o_t // NH)
    hh_idx = o_t % NH
    p_beta = beta + tok_idx * stride_b_t + i_h * stride_b_h + hh_idx * stride_b_nh
    p_g = g + (bos + o_t) * H + i_h
    p_A = A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :]
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)
    b_A = tl.load(p_A, mask=m_A, other=0.0)
    b_g = tl.exp(tl.load(p_g, mask=m_t, other=0.0))

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = (
            v
            + tok_idx[:, None] * stride_v_t
            + i_h * stride_v_h
            + hh_idx[:, None] * stride_v_nh
            + o_v[None, :]
        )
        p_u = u + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

    i_hg = i_h // (H // Hg)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = (
            k
            + (bos * Hg + i_hg) * K
            + o_t[:, None] * (Hg * K)
            + o_k[None, :]
        )
        p_w = w + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
        b_w = tl.dot(b_A, b_kb)
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


def gdp_recompute_w_u_fwd(
    k_norm: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    *,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`recompute_w_u_fwd` reading `[T, H, NH, V]` `v` and `[T, H, NH]` `beta`
    directly without expanding or transposing them."""
    b, t_step, hg, k_dim = k_norm.shape
    assert b == 1
    if v.stride(-1) != 1:
        v = v.contiguous()
    h = v.shape[1]
    v_dim = v.shape[-1]
    bt = A.shape[-1]
    if chunk_indices is None:
        cu_step = _householder_step_offsets(cu_seqlens, num_householder)
        chunk_indices = prepare_chunk_indices(cu_step, bt)
    nt = len(chunk_indices)
    u = v.new_empty((1, t_step, h, v_dim))
    w = k_norm.new_empty((1, t_step, h, k_dim))
    if nt == 0 or t_step == 0:
        return w, u
    _gdp_recompute_w_u_fwd_kernel[(nt, h)](
        k=k_norm,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        stride_v_t=v.stride(0),
        stride_v_h=v.stride(1),
        stride_v_nh=v.stride(2),
        stride_b_t=beta.stride(0),
        stride_b_h=beta.stride(1),
        stride_b_nh=beta.stride(2),
        H=h,
        Hg=hg,
        NH=num_householder,
        K=k_dim,
        V=v_dim,
        BT=bt,
        BK=64,
        BV=64,
        num_warps=8,
        num_stages=4,
    )
    return w, u


# ------------------------------------------------------- query-only chunk_o


@triton.jit(
    do_not_specialize_on_alignment=["cu_seqlens", "chunk_indices"],
)
def _gdp_chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    H: tl.constexpr,
    Hg: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_FAST_EXP: tl.constexpr,
):
    """Output stage over ONLY the real query rows (`step % NH == NH - 1`) of
    each 64-step chunk, writing directly to `[T_tok, H, V]`.

    Keeps FLA's exact reduction axes (`BK = 32` for `q @ h^T` and `q @ k^T`,
    `BT = 64` for `A @ v`) and exact accumulation expressions (`b_o += tl.dot`,
    `b_A += tl.dot`, `b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale`),
    so on sm_86 BF16/FP16 MMA hardware every output bit equals `chunk_fwd_o`.
    """
    i_v = tl.program_id(0).to(tl.int64)
    i_tg = tl.program_id(1).to(tl.int64)
    i_h = tl.program_id(2).to(tl.int64)

    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
    bos_tok = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos_tok = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    bos = bos_tok * NH
    seq_steps = (eos_tok - bos_tok) * NH

    chunk_start = i_t * BT
    o_t = chunk_start + tl.arange(0, BT).to(tl.int64)
    m_t = o_t < seq_steps

    r0 = (NH - 1) - (chunk_start % NH)
    r_q = r0 + tl.arange(0, BQ).to(tl.int64) * NH
    o_q = chunk_start + r_q
    m_q = (r_q < BT) & (o_q < seq_steps)
    tok_q = bos_tok + (o_q // NH)

    i_hg = i_h // (H // Hg)
    k_base = k + (bos * Hg + i_hg) * K
    v_base = v + (bos * H + i_h) * V
    h_base = h + (i_tg * H + i_h) * V * K
    g_base = g + bos * H + i_h

    b_o = tl.zeros([BQ, BV], dtype=tl.float32)
    b_A = tl.zeros([BQ, BT], dtype=tl.float32)

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_q = q + (tok_q[:, None] * Hg + i_hg) * K + o_k[None, :]
        p_k = k_base + o_k[:, None] + o_t[None, :] * (Hg * K)
        p_h = h_base + o_v[:, None] * K + o_k[None, :]

        b_q = tl.load(p_q, mask=m_q[:, None] & m_k[None, :], other=0.0)
        b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_h = tl.load(p_h, mask=m_v[:, None] & m_k[None, :], other=0.0)

        b_o += tl.dot(b_q, tl.trans(b_h))
        b_A += tl.dot(b_q, b_k)

    b_gq = tl.load(g_base + o_q * H, mask=m_q, other=0.0)
    b_gk = tl.load(g_base + o_t * H, mask=m_t, other=0.0)
    if USE_FAST_EXP:
        b_o = b_o * tldevice.fast_expf(b_gq)[:, None]
        b_A = b_A * tldevice.fast_expf(b_gq[:, None] - b_gk[None, :])
    else:
        b_o = b_o * tl.exp(b_gq)[:, None]
        b_A = b_A * tl.exp(b_gq[:, None] - b_gk[None, :])

    m_A = (o_q[:, None] >= o_t[None, :]) & (m_q[:, None] & m_t[None, :])
    b_A = tl.where(m_A, b_A, 0)

    p_v = v_base + o_t[:, None] * (H * V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0)

    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    p_o = o + (tok_q[:, None] * H + i_h) * V + o_v[None, :]
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & m_v[None, :])


def gdp_chunk_fwd_o(
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    v_new: torch.Tensor,
    h: torch.Tensor,
    g_cumsum: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    *,
    scale: float | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    chunk_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    bv: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    bq: int | None = None,
) -> torch.Tensor:
    """Compute outputs `[T_tok, H, V]` for real query rows only."""
    t_tok, hg, k_dim = q_norm.shape
    h_heads = v_new.shape[-2]
    v_dim = v_new.shape[-1]
    bt = chunk_size
    if scale is None:
        scale = k_dim**-0.5
    if chunk_indices is None:
        cu_step = _householder_step_offsets(cu_seqlens, num_householder)
        chunk_indices = prepare_chunk_indices(cu_step, bt)
    nt = len(chunk_indices)

    if out is not None:
        assert out.shape == (t_tok, h_heads, v_dim), (
            f"out shape {tuple(out.shape)} != {(t_tok, h_heads, v_dim)}"
        )
        assert out.dtype == q_norm.dtype and out.is_contiguous()
        o = out
    else:
        o = torch.empty((t_tok, h_heads, v_dim), dtype=q_norm.dtype, device=q_norm.device)

    if nt == 0 or t_tok == 0:
        return o

    min_bq = max(16, triton.next_power_of_2(triton.cdiv(bt, num_householder)))
    block_q = min_bq if bq is None else bq
    assert block_q >= min_bq and (block_q & (block_q - 1)) == 0, (
        f"bq must be a power of 2 >= {min_bq}, got {block_q}"
    )
    block_v = (64 if v_dim >= 64 else 32) if bv is None else bv
    warps = (4 if block_v >= 64 else 2) if num_warps is None else num_warps
    stages = (3 if block_v >= 64 else 4) if num_stages is None else num_stages

    grid = (triton.cdiv(v_dim, block_v), nt, h_heads)
    _gdp_chunk_fwd_kernel_o[grid](
        q=q_norm,
        k=k_norm,
        v=v_new,
        h=h,
        g=g_cumsum,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        H=h_heads,
        Hg=hg,
        NH=num_householder,
        K=k_dim,
        V=v_dim,
        BT=bt,
        BQ=block_q,
        BK=32,
        BV=block_v,
        USE_FAST_EXP=_use_fast_exp(),
        num_warps=warps,
        num_stages=stages,
    )
    return o


# ----------------------------------------------------------- top-level entry


@torch.compiler.disable
def gdp_prefill_sm86(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    *,
    scale: float | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    out: torch.Tensor | None = None,
    o_bv: int | None = None,
    o_num_warps: int | None = None,
    o_num_stages: int | None = None,
    o_bq: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact no-expansion GDP chunked prefill over packed sequences.

    Matches `vllm/models/mistral/mistral_large5/nvidia/gdp.py:
    gated_delta_net_prefill` (arguments, return shapes, FP32 final state, and
    bit-identical outputs on sm_86).

    Args:
        q: `[tokens, heads, key_dim]` (BF16/FP16; strided views supported).
        k: `[tokens, heads, num_householder, key_dim]` (strided views ok).
        v: `[tokens, value_heads, num_householder, value_dim]` (strided ok).
        g: `[tokens, value_heads]` log decays (FP32).
        beta: `[tokens, value_heads, num_householder]` update strengths (FP32).
        initial_state: `[sequences, value_heads, value_dim, key_dim]` or None.
        cu_seqlens: `[sequences + 1]` token offsets of the sequences.

    Returns:
        `(output, final_state)`: `[tokens, value_heads, value_dim]` in `q.dtype`
        and `[sequences, value_heads, value_dim, key_dim]` in `torch.float32`.
    """
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype != torch.float32, (
        "gdp_prefill_sm86 does not support float32 q/k/v. Please use bfloat16 or float16."
    )
    t_tok, hg, k_dim = q.shape
    _, h_heads, nh, v_dim = v.shape
    assert k.shape == (t_tok, hg, nh, k_dim), (tuple(k.shape), (t_tok, hg, nh, k_dim))
    assert g.shape == (t_tok, h_heads), (tuple(g.shape), (t_tok, h_heads))
    assert beta.shape == (t_tok, h_heads, nh), (tuple(beta.shape), (t_tok, h_heads, nh))
    assert h_heads % hg == 0, f"value heads {h_heads} must be a multiple of key heads {hg}"
    assert cu_seqlens.ndim == 1 and cu_seqlens.shape[0] >= 1
    num_seqs = cu_seqlens.shape[0] - 1
    if initial_state is not None:
        assert initial_state.shape == (num_seqs, h_heads, v_dim, k_dim), (
            tuple(initial_state.shape),
            (num_seqs, h_heads, v_dim, k_dim),
        )

    if t_tok == 0 or num_seqs == 0:
        if out is not None:
            assert out.shape == (t_tok, h_heads, v_dim) and out.dtype == q.dtype
            o = out
        else:
            o = torch.empty((t_tok, h_heads, v_dim), dtype=q.dtype, device=q.device)
        if initial_state is not None:
            final_state = initial_state.to(torch.float32).clone()
        else:
            final_state = torch.zeros(
                (num_seqs, h_heads, v_dim, k_dim), dtype=torch.float32, device=q.device
            )
        return o, final_state

    if not cu_seqlens.is_contiguous():
        cu_seqlens = cu_seqlens.contiguous()
    if initial_state is not None and not initial_state.is_contiguous():
        initial_state = initial_state.contiguous()

    if scale is None:
        scale = k_dim**-0.5

    dev_idx = q.device.index
    ctx = (
        torch.accelerator.device_index(dev_idx)
        if dev_idx is not None
        else contextlib.nullcontext()
    )
    with ctx:
        cu_step = _householder_step_offsets(cu_seqlens, nh)
        chunk_indices = prepare_chunk_indices(cu_step, chunk_size)
        chunk_offsets = prepare_chunk_offsets(cu_step, chunk_size)

        q_norm = gdp_l2norm_q(q)
        k_norm = gdp_l2norm_k(k)
        g_cumsum = gdp_chunk_local_cumsum(
            g,
            cu_seqlens,
            nh,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        a_mat = gdp_chunk_scaled_dot_kkt_fwd(
            k_norm=k_norm,
            beta=beta,
            g_cumsum=g_cumsum,
            cu_seqlens=cu_seqlens,
            num_householder=nh,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
        )
        a_inv = solve_tril(
            A=a_mat,
            cu_seqlens=cu_step,
            chunk_indices=chunk_indices,
            output_dtype=k_norm.dtype,
        )
        w, u = gdp_recompute_w_u_fwd(
            k_norm=k_norm,
            v=v,
            beta=beta,
            g_cumsum=g_cumsum,
            A=a_inv,
            cu_seqlens=cu_seqlens,
            num_householder=nh,
            chunk_indices=chunk_indices,
        )
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=k_norm,
            w=w,
            u=u,
            g=g_cumsum,
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=chunk_size,
            cu_seqlens=cu_step,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        assert final_state is not None, "GDN kernel did not return its final state"
        assert v_new is not None
        o = gdp_chunk_fwd_o(
            q_norm=q_norm,
            k_norm=k_norm,
            v_new=v_new,
            h=h,
            g_cumsum=g_cumsum,
            cu_seqlens=cu_seqlens,
            num_householder=nh,
            scale=scale,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            out=out,
            bv=o_bv,
            num_warps=o_num_warps,
            num_stages=o_num_stages,
            bq=o_bq,
        )
    return o, final_state


def gdp_prefill_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 serial reference of GDP prefill (returns `(o, final_state)`)."""
    t_tok, hg, k_dim = q.shape
    _, h_heads, nh, v_dim = v.shape
    rep = h_heads // hg
    if scale is None:
        scale = k_dim**-0.5
    num_seqs = cu_seqlens.shape[0] - 1
    o = torch.zeros((t_tok, h_heads, v_dim), dtype=torch.float64)
    final_states = torch.zeros((num_seqs, h_heads, v_dim, k_dim), dtype=torch.float64)

    def _l2n(x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)

    for s in range(num_seqs):
        bos = int(cu_seqlens[s].item())
        eos = int(cu_seqlens[s + 1].item())
        state = (
            torch.zeros((h_heads, v_dim, k_dim), dtype=torch.float64)
            if initial_state is None
            else initial_state[s].detach().cpu().double().clone()
        )
        for tt in range(bos, eos):
            qn = _l2n(q[tt].detach().cpu().double()).repeat_interleave(rep, 0) * scale
            kn = _l2n(k[tt].detach().cpu().double()).repeat_interleave(rep, 0)
            state = state * torch.exp(g[tt].detach().cpu().double())[:, None, None]
            for j in range(nh):
                kj = kn[:, j]
                vj = v[tt, :, j].detach().cpu().double()
                bj = beta[tt, :, j].detach().cpu().double()
                delta = (vj - torch.einsum("hvk,hk->hv", state, kj)) * bj[:, None]
                state = state + delta[:, :, None] * kj[:, None, :]
            o[tt] = torch.einsum("hvk,hk->hv", state, qn)
        final_states[s] = state
    return o, final_states
