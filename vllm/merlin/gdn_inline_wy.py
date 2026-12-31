# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""GDN prefill scan without the W and U buffers.

``MERLIN_GDN_PREFILL_INLINE_WY`` (strict 0/1, default off, sm_8x, head size
128): today ``recompute_w_u_fwd`` writes two BF16 buffers per layer,

    U = A (beta * v)        W = A (beta * exp(g) * k)        A = (I + L)^-1

and the state scan (``chunk_gated_delta_rule_fwd_kernel_h_blockdim64``) reads
both back to form ``X = U - W S^T`` for the state ``S`` entering each 64-token
chunk. The scan here takes ``A`` and forms the same ``X`` in one step:

    X = A (beta * (v - exp(g) * (k S^T)))

``beta`` and ``exp(g)`` scale rows (tokens), so they move out of ``W`` exactly.
One kernel launch per layer and its two buffers go away (16 + 16 MiB for 4,096
tokens and 16 heads), and each program reads ``A`` (64 x 64) in place of ``W``
(64 x 128); ``k`` is loaded once and used twice. The price is one more
64 x 64 x BV product per chunk inside the scan.

Rounding: not bit-identical, and the error bound is no larger. The state is
rounded to BF16 for the product and ``A`` is BF16 in both. Beyond that, today
rounds ``beta v``, ``U``, ``beta exp(g) k`` and ``W`` to BF16 before the
subtraction. Here only ``p = beta (v - exp(g) k S^T)`` is rounded, after it, and
``|A| |p| <= |A| |beta v| + |A| |beta exp(g) k| |S^T|``, which is what the first
and third of today's roundings alone contribute. The state stays FP32 in
registers and in the final and checkpoint buffers. The per-chunk state ``h`` for
``chunk_fwd_o`` is stored exactly as before.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    is_nvidia_sm8x,
)
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

SWITCH = "MERLIN_GDN_PREFILL_INLINE_WY"
_STOCK = "the stock GDN prefill scan"

#: The kernel loads K as two 64-wide halves.
HEAD_DIM = 128

# One fixed launch, as for the stock kernels (see utils.autotune_off_sm8x). For
# one sequence on two cards (16 value heads) BV 32 is 64 programs on 82 SMs;
# the stock scan's BV 64 is 32.
LAUNCH = {"BV": 32, "num_warps": 4, "num_stages": 2}


@lru_cache(maxsize=1)
def _requested() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_GDN_PREFILL_INLINE_WY)


def inline_wy_on(k_dim: int, v_dim: int) -> bool:
    """Whether this GDN prefill call takes the scan below. Says so once."""
    if not _requested():
        return False
    if not is_nvidia_sm8x:
        reason = "the card is not an sm_8x one"
    elif k_dim != HEAD_DIM or v_dim != HEAD_DIM:
        reason = "the head size is not 128"
    else:
        logger.info_once("%s active: the GDN prefill scan writes no W/U", SWITCH)
        return True
    stand_down(logger, SWITCH, reason, _STOCK)
    return False


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "STORE_CHECKPOINT": lambda args: args["checkpoint_offsets"] is not None,
    }
)
@triton.jit(
    do_not_specialize=["T"],
    do_not_specialize_on_alignment=["cu_seqlens", "chunk_offsets", "checkpoint_offsets"],
)
def gdn_inline_wy_scan_kernel(
    k,
    v,
    beta,
    A,
    g,
    v_new,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    checkpoint_state,
    checkpoint_offsets,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_CHECKPOINT: tl.constexpr,
):
    # Offsets and the state bookkeeping are those of
    # chunk_gated_delta_rule_fwd_kernel_h_blockdim64. K == 128 and V % BV == 0,
    # so the state tiles need no masks.
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # Cast before multiplying: the products overflow int32 for long batches.
    row = (bos * H + i_h).to(tl.int64)
    h += (boh * H + i_h).to(tl.int64) * V * K
    v += row * V
    v_new += row * V
    A += row * BT
    k += (bos * Hg + i_h // (H // Hg)).to(tl.int64) * K
    g += row
    beta += row
    stride_h = H * V * K

    o_v = i_v * BV + tl.arange(0, BV)
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + o_k1
    p_s1 = o_v[:, None] * K + o_k1[None, :]
    p_s2 = o_v[:, None] * K + o_k2[None, :]
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh.to(tl.int64) * V * K
        b_h1 = tl.load(h0 + p_s1).to(tl.float32)
        b_h2 = tl.load(h0 + p_s2).to(tl.float32)
    else:
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if STORE_CHECKPOINT:
        # The state after o_c tokens is the one entering chunk o_c / BT. Only
        # offsets on a chunk boundary strictly inside the sequence are stored.
        o_c = tl.load(checkpoint_offsets + i_n).to(tl.int32)
        i_c = tl.where((o_c > 0) & (o_c % BT == 0) & (o_c < T), o_c // BT, -1)
        checkpoint_state = checkpoint_state + i_nh.to(tl.int64) * V * K

    for i_t in range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T
        p_h = h + i_t.to(tl.int64) * stride_h
        tl.store(p_h + p_s1, b_h1.to(h.dtype.element_ty))
        tl.store(p_h + p_s2, b_h2.to(h.dtype.element_ty))
        if STORE_CHECKPOINT:
            if i_t == i_c:
                # From the fp32 accumulator, unlike h.
                tl.store(
                    checkpoint_state + p_s1,
                    b_h1.to(checkpoint_state.dtype.element_ty),
                )
                tl.store(
                    checkpoint_state + p_s2,
                    b_h2.to(checkpoint_state.dtype.element_ty),
                )

        # Rows past the end of the sequence load as 0 and stay 0.
        m_v = m_t[:, None]
        b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_v, other=0.0)
        b_beta = tl.load(beta + o_t * H, mask=m_t, other=0.0).to(tl.float32)
        b_g = tl.load(g + o_t * H, mask=m_t, other=0.0)
        # [64, BT] halves of k, used for k @ S^T and for k^T @ X.
        p_k = k + o_t[None, :] * (Hg * K)
        b_k1 = tl.load(p_k + o_k1[:, None], mask=m_t[None, :], other=0.0)
        b_k2 = tl.load(p_k + o_k2[:, None], mask=m_t[None, :], other=0.0)
        # [BT, BT], (I + L)^-1
        b_A = tl.load(
            A + o_t[:, None] * (H * BT) + tl.arange(0, BT)[None, :],
            mask=m_v,
            other=0.0,
        )

        # What the state entering the chunk predicts for v: [BT, BV]
        b_x = tl.dot(tl.trans(b_k1), tl.trans(b_h1).to(b_k1.dtype))
        b_x += tl.dot(tl.trans(b_k2), tl.trans(b_h2).to(b_k2.dtype))
        b_x = (b_v.to(tl.float32) - b_x * exp(b_g)[:, None]) * b_beta[:, None]
        b_x = tl.dot(b_A, b_x.to(b_A.dtype))
        tl.store(
            v_new + o_t[:, None] * (H * V) + o_v[None, :],
            b_x.to(v_new.dtype.element_ty),
            mask=m_v,
        )

        # Decay to the end of the chunk, then the rank-64 state update.
        last_idx = min((i_t.to(tl.int64) + 1) * BT, T) - 1
        b_g_last = tl.load(g + last_idx * H)
        b_x = b_x * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
        b_g_last = exp(b_g_last)
        b_x = b_x.to(k.dtype.element_ty)
        b_h1 = b_h1 * b_g_last + tl.trans(tl.dot(b_k1, b_x))
        b_h2 = b_h2 * b_g_last + tl.trans(tl.dot(b_k2, b_x))

    if STORE_FINAL_STATE:
        ht = ht + i_nh.to(tl.int64) * V * K
        tl.store(ht + p_s1, b_h1.to(ht.dtype.element_ty))
        tl.store(ht + p_s2, b_h2.to(ht.dtype.element_ty))


def gdn_inline_wy_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    launch: dict[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``recompute_w_u_fwd`` and ``chunk_gated_delta_rule_fwd_h`` in one launch.

    Args:
        k: `[B, T, Hg, 128]`.
        v: `[B, T, H, 128]`, the values themselves (not U).
        beta: `[B, T, H]`.
        A: `[B, T, H, 64]`, the inverse from ``solve_tril``.
        g: `[B, T, H]`, the chunk-local cumulative log decay (fp32).
        launch: block and warp settings, ``LAUNCH`` by default (benchmark only).

    The other arguments and the result (the per-chunk states, the new values,
    the fp32 final state) are those of ``chunk_gated_delta_rule_fwd_h``.
    """
    launch = LAUNCH if launch is None else launch
    B, T, Hg, K, V = *k.shape, v.shape[-1]
    H = v.shape[-2]
    BT = A.shape[-1]
    assert K == HEAD_DIM and V % launch["BV"] == 0 and BT == FLA_CHUNK_SIZE
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    h = k.new_empty(B, NT, H, V, K)
    v_new = torch.empty_like(v)
    final_state = (
        k.new_empty(N, H, V, K, dtype=torch.float32) if output_final_state else None
    )
    gdn_inline_wy_scan_kernel[(V // launch["BV"], N * H)](
        k=k,
        v=v,
        beta=beta,
        A=A,
        g=g,
        v_new=v_new,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        **launch,
    )
    return h, v_new, final_state
