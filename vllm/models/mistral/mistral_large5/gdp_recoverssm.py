# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""RecoverSSM for Gated DeltaProduct (GDP) layers: NemoChonk / Mistral Large 5.

A GDP token decays the state once, then applies `num_householder` (NH, 3 in
NemoChonk) delta-rule updates with its own keys, values and strengths:

    S <- exp(g_t) * S
    for j in 0..NH-1:  c_tj = beta_tj * (v_tj - S k_tj);  S <- S + c_tj k_tj^T
    o_t = S q_t * K^-0.5                    (q, k_tj L2-normalised)

Port of the GDN RecoverSSM path (`vllm/model_executor/layers/mamba/gdn/
recoverssm_gdn.py`) to that update. The verify step runs the speculative
window from the request's checkpoint without writing it, and stores per
token the NH corrections c_tj (V floats each), the NH normalised keys (K
floats each) and the decay exp(g_t) (1 float) in one fp32 replay record of
width NH * (V + K) + 1. After sampling, the commit folds the accepted prefix
into the checkpoint with the verify's own floats:

    S_n = fold_{t < n} ( exp(g_t) * S + sum_j c_tj k_tj^T )

so the committed state is the state the verify computed after token n-1.
The baseline instead stores the state after every draft position in its own
slot (1 + num_spec state blocks per request); RecoverSSM keeps one state
block plus the replay record, which is what frees KV pool memory.

The commit plan (accepted lengths, align-mode boundary blocks) and the
convolution-window compaction are the GDN kernels, unchanged: GDP's
convolution state has the GDN layout (`[blocks, conv_dim, K - 1 + num_spec]`).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import (
    GDNRecoverSSMCommitContext,
)
from vllm.model_executor.layers.mamba.ops.recoverssm import (
    compact_conv_state_kernel,
    prepare_commit_plan_kernel,
)
from vllm.model_executor.layers.mamba.recoverssm_utils import recoverssm_require
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


def _require(cond: bool, msg: str) -> None:
    recoverssm_require(cond, msg, "GDP RecoverSSM")


def gdp_replay_width(num_householder: int, head_k_dim: int, head_v_dim: int) -> int:
    """Floats per token in a GDP replay record: NH corrections, NH keys, 1 decay."""
    return num_householder * (head_v_dim + head_k_dim) + 1


def gdp_replay_shape(
    num_v_heads_per_rank: int,
    num_spec: int,
    num_householder: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[int, int, int]:
    """Per-block replay record shape [HV, spec_query_len, width] (fp32)."""
    return (
        num_v_heads_per_rank,
        num_spec + 1,
        gdp_replay_width(num_householder, head_k_dim, head_v_dim),
    )


@triton.jit
def _l2n(x):
    # gdp_sm86 / FLA in-kernel L2 norm
    return x / tl.sqrt(tl.sum(x * x) + 1e-6)


@triton.jit
def _gdp_recoverssm_verify_kernel(
    q_ptr,  # [T, H, K]
    k_ptr,  # [T, H, NH, K]
    v_ptr,  # [T, HV, NH, V]
    g_ptr,  # [T, HV] fp32 log decay
    beta_ptr,  # [T, HV, NH] sigmoid output or BF16 projection logits
    a_log_ptr,
    dt_bias_ptr,
    state_ptr,  # [blocks, HV, V, K] fp32 checkpoints (block stride free)
    replay_ptr,  # [blocks, HV, SPEC_QUERY_LEN, W] fp32 (block stride free)
    out_ptr,  # [T, HV, V]
    query_start_loc_ptr,
    state_indices_ptr,
    scale,
    null_block_id,
    stride_state_block,
    stride_replay_block,
    stride_si,
    stride_q_tok: tl.constexpr,
    stride_k_tok: tl.constexpr,
    stride_v_tok: tl.constexpr,
    stride_g_tok: tl.constexpr,
    stride_beta_tok: tl.constexpr,
    stride_beta_h: tl.constexpr,
    stride_beta_nh: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    NH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    FUSED_GATES: tl.constexpr,
    DECAY_LOWER_BOUND: tl.constexpr,
):
    W: tl.constexpr = NH * (V + K) + 1
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_hv = tl.program_id(2)
    pid_h = pid_hv // (HV // H)
    bos = tl.load(query_start_loc_ptr + pid_b).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + pid_b + 1).to(tl.int64)
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_si).to(tl.int64)
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]
    if state_idx <= null_block_id:
        for t in tl.static_range(SPEC_QUERY_LEN):
            tl.store(
                out_ptr + ((bos + t) * HV + pid_hv) * V + offs_v,
                tl.zeros([BV], dtype=tl.float32).to(out_ptr.dtype.element_ty),
                mask=(t < query_len) & mask_v,
            )
        return
    sp = pid_hv * V * K + offs_v[:, None] * K + offs_k[None, :]
    h = tl.load(
        state_ptr + state_idx * stride_state_block + sp, mask=mask_state, other=0.0
    ).to(tl.float32)
    rec_base = (
        replay_ptr + state_idx * stride_replay_block + pid_hv * SPEC_QUERY_LEN * W
    )
    if FUSED_GATES:
        a = -tl.exp(tl.load(a_log_ptr + pid_hv))
        dt_bias = tl.load(dt_bias_ptr + pid_hv)
    for t in tl.static_range(SPEC_QUERY_LEN):
        valid = t < query_len
        tok = bos + t
        q = tl.load(
            q_ptr + tok * stride_q_tok + pid_h * K + offs_k,
            mask=valid & mask_k,
            other=0.0,
        ).to(tl.float32)
        q = _l2n(q) * scale
        g = tl.load(g_ptr + tok * stride_g_tok + pid_hv, mask=valid, other=0.0)
        if FUSED_GATES:
            # FP32 softplus after the BF16 projection, with PyTorch's threshold.
            x = g.to(tl.float32) + dt_bias
            softplus = tl.maximum(x, 0.0) + tldevice.log1p(tl.exp(-tl.abs(x)))
            g = a * tl.where(x > 20.0, x, softplus)
            if DECAY_LOWER_BOUND is not None:
                g = tl.maximum(g, DECAY_LOWER_BOUND)
        decay = tl.exp(g)
        hn = h * decay
        rec = rec_base + t * W
        for j in tl.static_range(NH):
            kj = tl.load(
                k_ptr + tok * stride_k_tok + (pid_h * NH + j) * K + offs_k,
                mask=valid & mask_k,
                other=0.0,
            ).to(tl.float32)
            kj = _l2n(kj)
            vj = tl.load(
                v_ptr + tok * stride_v_tok + (pid_hv * NH + j) * V + offs_v,
                mask=valid & mask_v,
                other=0.0,
            ).to(tl.float32)
            bj = tl.load(
                beta_ptr + tok * stride_beta_tok + pid_hv * stride_beta_h + j * stride_beta_nh,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            if FUSED_GATES:
                bj = tl.sigmoid(bj)
            cj = (vj - tl.sum(hn * kj[None, :], 1)) * bj
            hn = hn + cj[:, None] * kj[None, :]
            tl.store(rec + j * V + offs_v, cj, mask=valid & mask_v)
            if pid_v == 0:
                tl.store(rec + NH * V + j * K + offs_k, kj, mask=valid & mask_k)
        if pid_v == 0:
            # the decay as multiplied here, so the commit replays this exact float
            tl.store(rec + NH * (V + K), decay, mask=valid)
        h = tl.where(valid, hn, h)
        o = tl.sum(h * q[None, :], 1)
        tl.store(
            out_ptr + (tok * HV + pid_hv) * V + offs_v,
            o.to(out_ptr.dtype.element_ty),
            mask=valid & mask_v,
        )


def gdp_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    block_v: int = 32,
    num_warps: int = 4,
    decay_params: tuple[torch.Tensor, torch.Tensor, float | None] | None = None,
) -> torch.Tensor:
    """Verify GDP speculative windows against their checkpoints without writing
    them; fill the replay records the commit folds.

    q: [T, H, K]; k: [T, H, NH, K]; v: [T, HV, NH, V] (16-bit or fp32);
    g: [T, HV] fp32 log decays; beta: [T, HV, NH] fp32 (post-sigmoid);
    checkpoint_state: [blocks, HV, V, K] fp32 (a hybrid pool may pad the block
    stride; each block's [HV, V, K] must be dense); replay_cache: [blocks, HV,
    spec_query_len, NH * (V + K) + 1] fp32 (same rule); query_start_loc:
    [windows + 1]; state_indices: [windows] checkpoint blocks (<= NULL_BLOCK_ID:
    padding, zero output). Returns out [T, HV, V] in v's dtype.

    Pass decay_params=(A_log, dt_bias, lower_bound) with BF16 projection logits
    to apply the gates inside verify and accept packed QKV/gate row views.
    """
    _require(q.ndim == 3 and k.ndim == 4 and v.ndim == 4, "q/k/v ranks")
    T, H, K = q.shape
    _, HV, NH, V = v.shape
    _require(tuple(k.shape) == (T, H, NH, K), "k must be [tokens, H, NH, K]")
    _require(v.shape[0] == T, "v must be [tokens, HV, NH, V]")
    _require(H > 0 and HV % H == 0, "value heads must be a multiple of q/k heads")
    gate_dtype = torch.bfloat16 if decay_params is not None else torch.float32
    _require(tuple(g.shape) == (T, HV) and g.dtype == gate_dtype, "g: [T, HV]")
    _require(
        tuple(beta.shape) == (T, HV, NH) and beta.dtype == gate_dtype,
        "beta: [T, HV, NH]",
    )
    a_log, dt_bias, lower_bound = g, g, None
    if decay_params is None:
        for x in (q, k, v, g, beta):
            _require(x.is_contiguous(), "inputs must be contiguous")
    else:
        a_log, dt_bias, lower_bound = decay_params
        for param in (a_log, dt_bias):
            _require(
                param.shape == (HV,)
                and param.dtype == torch.float32
                and param.is_contiguous(),
                "decay parameters must be contiguous FP32 head vectors",
            )
        _require(
            q.stride()[1:] == (K, 1)
            and k.stride()[1:] == (NH * K, K, 1)
            and v.stride()[1:] == (NH * V, V, 1)
            and g.stride(1) == 1
            and beta.stride()[1:] in ((NH, 1), (1, HV)),
            "packed inputs need dense rows",
        )
    _require(
        checkpoint_state.ndim == 4
        and tuple(checkpoint_state.shape[1:]) == (HV, V, K)
        and checkpoint_state.dtype == torch.float32
        and checkpoint_state.stride()[1:] == (V * K, K, 1),
        "checkpoint must be float32 [blocks, HV, V, K] with dense blocks",
    )
    nb = checkpoint_state.shape[0]
    W = gdp_replay_width(NH, K, V)
    _rec = (nb, HV, spec_query_len, W)
    _require(tuple(replay_cache.shape) == _rec, f"replay buffer needs shape {_rec}")
    _require(
        replay_cache.dtype == torch.float32
        and replay_cache.stride()[1:] == (spec_query_len * W, W, 1),
        "replay buffer must be float32 with dense blocks",
    )
    _require(state_indices.ndim == 1, "state indices must be one-dimensional")
    _require(
        query_start_loc.ndim == 1
        and query_start_loc.shape[0] == state_indices.shape[0] + 1
        and query_start_loc.stride(0) == 1,
        "query metadata is incompatible",
    )
    _require(
        state_indices.shape[0] * spec_query_len >= T,
        "speculative decode input exceeds its activation capacity",
    )
    dev = q.device
    _require(
        all(
            t_.device == dev
            for t_ in (
                k,
                v,
                g,
                beta,
                a_log,
                dt_bias,
                checkpoint_state,
                replay_cache,
                query_start_loc,
                state_indices,
            )
        ),
        "inputs must be on the same device",
    )
    if scale is None:
        scale = K**-0.5
    if out is None:
        out = torch.empty(T, HV, V, dtype=v.dtype, device=dev)
    _require(
        tuple(out.shape) == (T, HV, V) and out.is_contiguous(),
        "output must be contiguous [T, HV, V]",
    )
    batch = state_indices.shape[0]
    if T == 0 or batch == 0:
        return out
    BK = triton.next_power_of_2(K)
    BV = min(block_v, triton.next_power_of_2(V))
    grid = (triton.cdiv(V, BV), batch, HV)
    _gdp_recoverssm_verify_kernel[grid](
        q, k, v, g, beta, a_log, dt_bias, checkpoint_state, replay_cache, out,
        query_start_loc, state_indices, scale, NULL_BLOCK_ID,
        checkpoint_state.stride(0), replay_cache.stride(0), state_indices.stride(0),
        q.stride(0), k.stride(0), v.stride(0), g.stride(0), beta.stride(0),
        beta.stride(1), beta.stride(2),
        H=H, HV=HV, NH=NH, K=K, V=V, BK=BK, BV=BV, SPEC_QUERY_LEN=spec_query_len,
        FUSED_GATES=decay_params is not None, DECAY_LOWER_BOUND=lower_bound,
        num_warps=num_warps,
    )  # fmt: skip
    return out


@triton.jit
def _commit_gdp_state_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    replay_ref_ptr,
    replay_base_addrs_ptr,
    replay_block_strides_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_si,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NH: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    # The GDN commit (`_commit_gdn_state_kernel`) with GDP's record: each
    # program folds one tile of one row for one layer in a single pass, S0 once
    # into registers, the boundary state (align mode) and the final state
    # stored from registers, so either destination may alias the source block.
    W: tl.constexpr = NH * (V + K) + 1
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_lh = tl.program_id(2)
    pid_l = pid_lh // NUM_HEADS
    pid_h = pid_lh % NUM_HEADS
    src = tl.load(state_indices_ptr + pid_b * stride_si).to(tl.int64)
    if src <= null_block_id:
        return
    n = tl.load(commit_lens_ptr + pid_b)
    if n == 0:
        return
    final_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    if final_idx <= null_block_id:
        return
    boundary_len = 0
    boundary_idx = final_idx
    if ALIGN_MODE:
        boundary_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
        boundary_len = tl.load(boundary_recovery_lens_ptr + pid_b)
        if boundary_idx <= null_block_id or boundary_idx == final_idx:
            boundary_len = 0
    state_ptr = tl.load(state_base_addrs_ptr + pid_l).to(
        tl.pointer_type(state_ref_ptr.dtype.element_ty)
    )
    sbs = tl.load(state_block_strides_ptr + pid_l)
    replay_ptr = tl.load(replay_base_addrs_ptr + pid_l).to(
        tl.pointer_type(replay_ref_ptr.dtype.element_ty)
    )
    rbs = tl.load(replay_block_strides_ptr + pid_l)
    rec_base = replay_ptr + src * rbs + pid_h * SPEC_QUERY_LEN * W
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]
    sp = pid_h * V * K + offs_v[:, None] * K + offs_k[None, :]
    h = tl.load(state_ptr + src * sbs + sp, mask=mask_state, other=0.0).to(tl.float32)
    for t in range(n):
        rec = rec_base + t * W
        decay = tl.load(rec + NH * (V + K))
        h = h * decay
        for j in tl.static_range(NH):
            c = tl.load(rec + j * V + offs_v, mask=mask_v, other=0.0)
            kk = tl.load(rec + NH * V + j * K + offs_k, mask=mask_k, other=0.0)
            h = h + c[:, None] * kk[None, :]
        if ALIGN_MODE:
            tl.store(
                state_ptr + boundary_idx * sbs + sp,
                h.to(state_ref_ptr.dtype.element_ty),
                mask=mask_state & (t + 1 == boundary_len),
            )
    tl.store(
        state_ptr + final_idx * sbs + sp,
        h.to(state_ref_ptr.dtype.element_ty),
        mask=mask_state,
    )


@dataclass(frozen=True)
class GDPRecoverSSMCommitContext(GDNRecoverSSMCommitContext):
    """`GDNRecoverSSMCommitContext` for GDP layers: the same plan and conv
    compaction, GDP's replay record in the fold. The metadata, commit-graph
    and PP-deferral machinery only call `commit`, so they take it unchanged."""

    num_householder: int = 1

    @classmethod
    def from_tensors(  # type: ignore[override]
        cls,
        conv_states: Sequence[torch.Tensor],
        checkpoints: Sequence[torch.Tensor],
        replays: Sequence[torch.Tensor],
        *,
        spec_query_len: int,
        max_num_reqs: int,
        conv_dim_first: bool = True,
    ) -> "GDPRecoverSSMCommitContext":
        _require(len(checkpoints) > 0, "commit requires at least one layer")
        _require(
            len(conv_states) == len(checkpoints) == len(replays),
            "conv, state and replay lists differ",
        )
        if not conv_dim_first:
            conv_states = [s.transpose(-1, -2) for s in conv_states]
        ref = checkpoints[0]
        _require(ref.ndim == 4, "checkpoint must be four-dimensional")
        nb, HV, V, K = ref.shape
        dev = ref.device
        for s in checkpoints:
            _require(
                s.shape == ref.shape
                and s.dtype == torch.float32
                and s.stride()[1:] == (V * K, K, 1)
                and s.device == dev,
                "layers need matching float32 checkpoints with dense blocks",
            )
        width = replays[0].shape[-1] if replays[0].ndim == 4 else -1
        _require(
            width > 1 and (width - 1) % (V + K) == 0,
            "replay width must be NH * (V + K) + 1",
        )
        nh = (width - 1) // (V + K)
        _rec = (nb, HV, spec_query_len, width)
        for r in replays:
            _require(
                tuple(r.shape) == _rec
                and r.dtype == torch.float32
                and r.stride()[1:] == (spec_query_len * width, width, 1)
                and r.device == dev,
                f"layers need matching dense float32 replay buffers of shape {_rec}",
            )
        conv_ref = conv_states[0]
        _require(
            conv_ref.ndim == 3 and conv_ref.shape[0] == nb,
            "conv state must be [blocks, dim, window] with the checkpoint's "
            "block count",
        )
        for c in conv_states:
            _require(
                c.shape == conv_ref.shape
                and c.dtype == conv_ref.dtype
                and c.stride()[1:] == conv_ref.stride()[1:]
                and c.device == dev,
                "layers need matching conv states",
            )
        hist = conv_ref.shape[2] - spec_query_len + 1
        _require(hist > 0, "conv state is shorter than its window")

        def i64(values):
            return torch.tensor(list(values), dtype=torch.int64, device=dev)

        def addr(ts):
            return i64(t.data_ptr() for t in ts)

        def bstr(ts):
            return i64(t.stride(0) for t in ts)

        def z():
            return torch.empty(max_num_reqs, dtype=torch.int32, device=dev)

        return cls(
            tuple(conv_states),
            addr(conv_states),
            bstr(conv_states),
            i64(s.stride(1) for s in conv_states),
            i64(s.stride(2) for s in conv_states),
            hist,
            tuple(checkpoints),
            addr(checkpoints),
            bstr(checkpoints),
            tuple(replays),
            addr(replays),
            bstr(replays),
            z(),
            z(),
            z(),
            z(),
            spec_query_len,
            nh,
        )  # fmt: skip

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
        commit_conv: bool = True,
    ) -> None:
        """Fold the accepted GDP tokens and convolution inputs into every
        layer's checkpoint. ``num_accepted_tokens`` counts the window tokens
        to keep (accepted drafts + 1), as in the GDN commit."""
        batch = state_indices.shape[0]
        if batch == 0:
            return
        _require(state_indices.ndim == 1, "state indices must be one-dimensional")
        _require(
            batch <= self.commit_lens.shape[0], "commit batch exceeds its plan capacity"
        )
        _require(
            query_start_loc.ndim == 1 and query_start_loc.shape[0] == batch + 1,
            "commit metadata is incompatible",
        )
        _require(
            request_indices is None or request_indices.shape[0] >= batch,
            "request mapping is too short",
        )
        _require(
            num_accepted_tokens.ndim == 1
            and (request_indices is not None or num_accepted_tokens.shape[0] >= batch),
            "accepted-token counts are too short",
        )
        _align = (block_table, num_computed_tokens, mamba_block_size)
        _require(
            all(x is None for x in _align) or all(x is not None for x in _align),
            "align metadata is incomplete",
        )
        _require(
            mamba_block_size is None or mamba_block_size >= self.spec_query_len,
            "align block size must cover one speculative window",
        )
        _require(
            block_table is None or block_table.ndim == 2,
            "block table must be two-dimensional",
        )
        dev = self.checkpoints[0].device
        _require(
            all(
                t_ is None or t_.device == dev
                for t_ in (
                    num_accepted_tokens,
                    state_indices,
                    query_start_loc,
                    request_indices,
                    block_table,
                    num_computed_tokens,
                )
            ),
            "commit inputs must be on the same device",
        )
        bt_stride = (0, 0) if block_table is None else block_table.stride()
        prepare_commit_plan_kernel[(batch,)](
            num_accepted_tokens,
            request_indices,
            state_indices,
            query_start_loc,
            block_table,
            num_computed_tokens,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            mamba_block_size or 1,
            block_table.shape[1] if block_table is not None else 1,
            num_accepted_tokens.stride(0),
            request_indices.stride(0) if request_indices is not None else 0,
            state_indices.stride(0),
            query_start_loc.stride(0),
            bt_stride[0],
            bt_stride[1],
            0 if num_computed_tokens is None else num_computed_tokens.stride(0),
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=1,
        )
        num_layers = len(self.checkpoints)
        if commit_conv:
            conv_ref = self.conv_states[0]
            conv_dim = conv_ref.shape[1]
            compact_conv_state_kernel[(triton.cdiv(conv_dim, 256), batch, num_layers)](
                conv_ref,
                self.conv_state_base_addrs,
                self.conv_state_block_strides,
                self.conv_state_dim_strides,
                self.conv_state_token_strides,
                state_indices,
                self.commit_lens,
                self.final_state_indices,
                self.boundary_state_indices,
                self.boundary_recovery_lens,
                NULL_BLOCK_ID,
                conv_dim,
                self.conv_history_len,
                state_indices.stride(0),
                BLOCK_D=256,
                BLOCK_HISTORY=triton.next_power_of_2(self.conv_history_len),
                ALIGN_MODE=block_table is not None,
                num_warps=4,
            )
        ref = self.checkpoints[0]
        _, HV, V, K = ref.shape
        BV = min(triton.next_power_of_2(V), 16)
        grid = (triton.cdiv(V, BV), batch, num_layers * HV)
        _commit_gdp_state_kernel[grid](
            ref,
            self.state_base_addrs,
            self.state_block_strides,
            self.replays[0],
            self.replay_base_addrs,
            self.replay_block_strides,
            state_indices,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            state_indices.stride(0),
            K=K,
            V=V,
            BK=triton.next_power_of_2(K),
            BV=BV,
            NUM_HEADS=HV,
            NH=self.num_householder,
            SPEC_QUERY_LEN=self.spec_query_len,
            ALIGN_MODE=block_table is not None,
            num_warps=4,
            num_stages=2,
        )

    @classmethod
    def create(  # type: ignore[override]
        cls, layers: Sequence[Any], *, spec_query_len: int, max_num_reqs: int
    ) -> "GDPRecoverSSMCommitContext":
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        if any(len(layer.kv_cache) != 3 for layer in layers):
            raise ValueError("GDP RecoverSSM pages must contain conv, state and replay")
        return cls.from_tensors(
            [layer.kv_cache[0] for layer in layers],
            [layer.kv_cache[1] for layer in layers],
            [layer.kv_cache[2] for layer in layers],
            spec_query_len=spec_query_len,
            max_num_reqs=max_num_reqs,
            conv_dim_first=is_conv_state_dim_first(),
        )


def recoverssm_bytes_per_request(
    *,
    num_gdp_layers: int,
    num_v_heads_per_rank: int,
    conv_dim_per_rank: int,
    head_k_dim: int,
    head_v_dim: int,
    num_householder: int,
    conv_kernel: int,
    num_spec: int,
    conv_itemsize: int = 2,
    prefix_caching: bool = False,
) -> dict[str, int]:
    """Per-rank GDP state bytes per request, without and with RecoverSSM (raw
    page bytes, before the hybrid pool pads pages to its block size).

    Baseline: 1 + num_spec state blocks per request (2 + num_spec with prefix
    caching), each [conv | FP32 state]. RecoverSSM: no speculative blocks
    (`get_mamba_num_speculative_blocks` returns 0 under --use-replayssm), each
    block [conv | FP32 state | replay record]."""
    conv = conv_dim_per_rank * (conv_kernel - 1 + num_spec) * conv_itemsize
    ssm = num_v_heads_per_rank * head_v_dim * head_k_dim * 4
    replay = (
        num_v_heads_per_rank
        * (num_spec + 1)
        * gdp_replay_width(num_householder, head_k_dim, head_v_dim)
        * 4
    )
    base_blocks = (2 if prefix_caching else 1) + num_spec
    rec_blocks = 2 if prefix_caching else 1
    baseline = num_gdp_layers * base_blocks * (conv + ssm)
    recover = num_gdp_layers * rec_blocks * (conv + ssm + replay)
    return {
        "conv_page": conv,
        "ssm_page": ssm,
        "replay_page": replay,
        "baseline": baseline,
        "recoverssm": recover,
        "saved": baseline - recover,
    }


__all__ = [
    "GDPRecoverSSMCommitContext",
    "gdp_recoverssm_verify",
    "gdp_replay_shape",
    "gdp_replay_width",
    "recoverssm_bytes_per_request",
]
