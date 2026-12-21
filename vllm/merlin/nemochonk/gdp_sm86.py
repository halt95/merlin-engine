# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Gated DeltaProduct (GDP) recurrent step on sm_86, FP32 state, no expansion.

A GDP token applies its decay to the state once, then `num_householder` (3 in
NemoChonk) delta-rule updates with its own keys, values and strengths, then
reads the state with its query:

    S <- exp(g) * S
    for j in 0..NH-1:  S <- S + beta_j * (v_j - S k_j) k_j^T
    o  = S q * K^-0.5                      (q, k_j L2-normalised)

with `S` [V, K] per value head (the FLA pool layout [slots, HV, V, K]).

Upstream (Mistral5-NemoChonk-Preview @16916ca8d8 `mistral_large5/nvidia/
gdp.py`) runs decode on FlashInfer's Cake GDP kernel (SM100/SM90 only) and
otherwise expands every token into `NH` consecutive FLA steps (zero q on the
first NH-1, zero log decay on the last NH-1), which triples the steps, the
q/k/v/g/beta copies and the per-step state stores. This kernel keeps the
state in registers across a token's NH updates and stores it once per token,
with the same slot semantics as FLA's `fused_recurrent_gated_delta_rule`:

- `state_indices` [seqs, width]: a sequence starts from column
  `num_accepted_tokens - 1` (0 without speculation) and writes the state after
  its t-th token to column t; negative slots are never written.
- An invalid start is FLA's null slot: an accepted count of 0 or above the
  width (column out of the row), or a negative / out-of-pool read slot, gives
  zero outputs for the whole window and no state update. The column is checked
  before the index load (FLA PR #50021's guard) and counted on FLA's
  `SITE_GDN_RECURRENT_STATE` guard counter.
- `cu_seqlens` [seqs + 1]: token offsets; a window may be shorter than width,
  and an empty window loads nothing.

The prefill path stays on FLA's chunked kernel with the expansion (as
upstream's non-Blackwell path); a chunked GDP prefill is a later card.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker import guard_telemetry

_GUARD_BIAS = tl.constexpr(guard_telemetry.GUARD_BIAS)


@triton.jit
def _l2n(x):
    return x / tl.sqrt(tl.sum(x * x) + 1e-6)


@triton.jit(do_not_specialize=["num_seqs", "num_slots", "width"])
def _gdp_recurrent_sm86_kernel(
    q_ptr,  # [T, H, K]
    k_ptr,  # [T, H, NH, K]
    v_ptr,  # [T, HV, NH, V]
    g_ptr,  # [T, HV] fp32 log decay
    beta_ptr,  # [T, HV, NH] fp32
    o_ptr,  # [T, HV, V]
    state_ptr,  # [slots, HV, V, K] fp32, slot stride `state_stride`
    state_stride,
    state_indices_ptr,  # [seqs, W] int32
    si_stride,
    cu_ptr,  # [seqs + 1]
    acc_ptr,  # [seqs] int32 or unused
    guard_ctr,  # bounds-guard instrumentation: persistent int64[3]
    num_seqs,
    num_slots,
    width,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    HAS_ACCEPTED: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    hv = tl.program_id(1).to(tl.int64)
    vb = tl.program_id(2)
    h = hv // (HV // H)
    bos = tl.load(cu_ptr + s).to(tl.int64)
    eos = tl.load(cu_ptr + s + 1).to(tl.int64)
    if eos <= bos:
        return  # empty window: nothing to read, write or output
    o_k = tl.arange(0, K)
    o_v = vb * BV + tl.arange(0, BV)
    mask_v = o_v < V
    mask_h = mask_v[:, None] & (o_k[None, :] < K)

    col0 = s * 0  # int64 column 0
    if HAS_ACCEPTED:
        col0 = tl.load(acc_ptr + s).to(tl.int64) - 1
    # FLA's guard: the start column must lie in the row before it is read.
    col_in_row = (col0 >= 0) & (col0 < width)
    if (col0 < 0) or (col0 >= width):
        if hv == 0:
            if vb == 0:  # once per sequence
                tl.atomic_add(guard_ctr, 1)
                tl.atomic_max(guard_ctr + 1, s + _GUARD_BIAS)
                tl.atomic_max(guard_ctr + 2, col0 + _GUARD_BIAS)
    read_slot = tl.load(
        state_indices_ptr + s * si_stride + col0, mask=col_in_row, other=-1
    ).to(tl.int64)
    if (read_slot < 0) or (read_slot >= num_slots):
        # FLA's null slot: zero outputs, no state update.
        zero = tl.zeros([BV], dtype=tl.float32).to(o_ptr.dtype.element_ty)
        for t in range(bos, eos):
            tl.store(o_ptr + (t * HV + hv) * V + o_v, zero, mask=mask_v)
        return
    st_off = hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(state_ptr + read_slot * state_stride + st_off, mask=mask_h, other=0.0)

    for t in range(bos, eos):
        b_q = _l2n(tl.load(q_ptr + (t * H + h) * K + o_k).to(tl.float32)) * scale
        b_h *= tl.exp(tl.load(g_ptr + t * HV + hv))
        for j in tl.static_range(NH):
            b_k = _l2n(tl.load(k_ptr + ((t * H + h) * NH + j) * K + o_k).to(tl.float32))
            b_v = tl.load(v_ptr + ((t * HV + hv) * NH + j) * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
            b_beta = tl.load(beta_ptr + (t * HV + hv) * NH + j)
            b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * b_beta
            b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o_ptr + (t * HV + hv) * V + o_v, b_o.to(o_ptr.dtype.element_ty), mask=mask_v)
        col = t - bos
        slot = tl.load(
            state_indices_ptr + s * si_stride + col, mask=col < width, other=-1
        ).to(tl.int64)
        if (slot >= 0) and (slot < num_slots):
            tl.store(state_ptr + slot * state_stride + st_off, b_h, mask=mask_h)


def gdp_recurrent_sm86(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    *,
    block_v: int = 32,
    num_warps: int = 4,
) -> torch.Tensor:
    """GDP decode / spec-verify over windows; updates `ssm_state` in place.

    Args (upstream `gated_delta_net_decode` shapes):
        q: [T, H, K]; k: [T, H, NH, K]; v: [T, HV, NH, V] (16-bit);
        g: [T, HV] fp32 log decays; beta: [T, HV, NH] fp32 (post-sigmoid);
        ssm_state: [slots, HV, V, K] fp32; state_indices: [seqs, W] int32;
        cu_seqlens: [seqs + 1] int32; num_accepted_tokens: [seqs] or None.

    Returns: o [T, HV, V] in q's dtype.
    """
    t, h, kd = q.shape
    _, hv, nh, vd = v.shape
    assert k.shape == (t, h, nh, kd) and g.shape == (t, hv) and beta.shape == (t, hv, nh)
    assert ssm_state.dtype == torch.float32 and ssm_state.shape[1:] == (hv, vd, kd)
    # Slots may be strided (a hybrid KV pool pads the per-block state); each
    # slot's [HV, V, K] must be dense.
    assert ssm_state.stride()[1:] == (vd * kd, kd, 1)
    assert hv % h == 0 and state_indices.ndim == 2 and state_indices.stride(-1) == 1
    assert kd == triton.next_power_of_2(kd), "K must be a power of two"
    for x in (q, k, v, g, beta):
        assert x.is_contiguous()
    o = torch.empty((t, hv, vd), dtype=q.dtype, device=q.device)
    n = cu_seqlens.shape[0] - 1
    if t == 0 or n == 0:
        return o
    bv = min(block_v, triton.next_power_of_2(vd))
    has_acc = num_accepted_tokens is not None
    guard_ctr = guard_telemetry.counter(
        guard_telemetry.SITE_GDN_RECURRENT_STATE, q.device
    )
    grid = (n, hv, triton.cdiv(vd, bv))
    _gdp_recurrent_sm86_kernel[grid](
        q, k, v, g, beta, o, ssm_state, ssm_state.stride(0), state_indices, state_indices.stride(0), cu_seqlens,
        num_accepted_tokens if has_acc else cu_seqlens, guard_ctr,
        n, ssm_state.shape[0], state_indices.shape[1],
        kd**-0.5,
        H=h, HV=hv, NH=nh, K=kd, V=vd, BV=bv, HAS_ACCEPTED=has_acc, num_warps=num_warps,
    )  # fmt: skip
    return o


def gdp_recurrent_ref(q, k, v, g, beta, ssm_state, state_indices, cu_seqlens, num_accepted_tokens=None):
    """fp64 serial reference of `gdp_recurrent_sm86` (returns o, new_state)."""
    state = ssm_state.double().clone()
    t, h, kd = q.shape
    hv = v.shape[1]
    rep = hv // h
    o = torch.zeros(t, hv, v.shape[-1], dtype=torch.float64)

    def l2n(x):
        return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)

    slots, width = state.shape[0], state_indices.shape[1]
    for s in range(cu_seqlens.shape[0] - 1):
        bos, eos = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        col0 = 0 if num_accepted_tokens is None else int(num_accepted_tokens[s]) - 1
        rs = int(state_indices[s, col0]) if 0 <= col0 < width else -1
        if not 0 <= rs < slots:
            continue  # FLA's null slot: zero outputs, no state update
        S = state[rs].clone()
        for tt in range(bos, eos):
            qn = l2n(q[tt].double()).repeat_interleave(rep, 0) * kd**-0.5
            kn = l2n(k[tt].double()).repeat_interleave(rep, 0)  # [HV, NH, K]
            S = S * torch.exp(g[tt].double())[:, None, None]
            for j in range(k.shape[2]):
                kj = kn[:, j]
                vj = v[tt, :, j].double()
                delta = (vj - torch.einsum("hvk,hk->hv", S, kj)) * beta[tt, :, j].double()[:, None]
                S = S + delta[:, :, None] * kj[:, None, :]
            o[tt] = torch.einsum("hvk,hk->hv", S, qn)
            ws = int(state_indices[s, tt - bos]) if tt - bos < width else -1
            if 0 <= ws < slots:
                state[ws] = S
    return o, state
