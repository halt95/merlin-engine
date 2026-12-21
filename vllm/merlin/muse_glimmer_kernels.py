# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Merlin project
"""Fused Triton kernels for Muse Glimmer 1.5 decoding on sm_86.

1. ``fused_mul_tanh_softcap_``: Single-pass in-place logit scaling + tanh softcap:
   ``x = cap * tanh(x * (multiplier / cap))`` (replaces 3-4 full-vocab elementwise kernels).
2. ``muse_glimmer_qknorm_rope``: Fused weightless fp32 QK-norm + optional NEOX RoPE
   reading directly from the packed ``qkv`` projection output into contiguous ``q, k``.
   Query pre-scale (``qk_scale_factor``) is folded into attention ``softmax_scale`` by
   the caller when this path is active.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _fused_mul_tanh_softcap_kernel(
    x_ptr,
    n_elements,
    scale_in,
    cap,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = x * scale_in
    # Overflow-free fp32 tanh via sigmoid identity: tanh(z) = 2 * sigmoid(2z) - 1.
    y = cap * (2.0 * tl.sigmoid(2.0 * z) - 1.0)
    tl.store(x_ptr + offs, y.to(x_ptr.dtype.element_ty), mask=mask)


def fused_mul_tanh_softcap_(
    logits: torch.Tensor,
    multiplier: float,
    cap: float,
) -> torch.Tensor:
    """Apply ``cap * tanh(logits * (multiplier / cap))`` in-place in fp32 compute."""
    if not logits.is_cuda or not logits.is_contiguous() or logits.numel() == 0:
        out = logits * multiplier
        return cap * torch.tanh(out / cap)
    n = logits.numel()
    block = 1024
    grid = (triton.cdiv(n, block),)
    _fused_mul_tanh_softcap_kernel[grid](
        logits,
        n,
        float(multiplier) / float(cap),
        float(cap),
        BLOCK=block,
        num_warps=4,
    )
    return logits


@triton.jit
def _muse_glimmer_qknorm_rope_kernel(
    qkv_ptr,
    positions_ptr,
    cos_sin_ptr,
    q_out_ptr,
    k_out_ptr,
    qkv_stride_row,
    cos_sin_stride_row,
    q_out_stride_row,
    k_out_stride_row,
    q_size,
    num_q_heads,
    eps,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    USE_ROPE: tl.constexpr,
) -> None:
    tok = tl.program_id(0)
    head_idx = tl.program_id(1)
    is_q = head_idx < num_q_heads
    local_head = tl.where(is_q, head_idx, head_idx - num_q_heads)
    src_off = tl.where(is_q, local_head * HEAD_DIM, q_size + local_head * HEAD_DIM)

    half = tl.arange(0, HALF_DIM)
    row_ptr = qkv_ptr + tok * qkv_stride_row + src_off
    x1 = tl.load(row_ptr + half).to(tl.float32)
    x2 = tl.load(row_ptr + HALF_DIM + half).to(tl.float32)

    mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HEAD_DIM
    rrms = tl.rsqrt(mean_sq + eps)
    x1 = x1 * rrms
    x2 = x2 * rrms

    if USE_ROPE:
        pos = tl.load(positions_ptr + tok).to(tl.int64)
        cs_row = cos_sin_ptr + pos * cos_sin_stride_row
        cos = tl.load(cs_row + half).to(tl.float32)
        sin = tl.load(cs_row + HALF_DIM + half).to(tl.float32)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
    else:
        o1 = x1
        o2 = x2

    dst_ptr = tl.where(
        is_q,
        q_out_ptr + tok * q_out_stride_row + local_head * HEAD_DIM,
        k_out_ptr + tok * k_out_stride_row + local_head * HEAD_DIM,
    )
    out_dtype = q_out_ptr.dtype.element_ty
    tl.store(dst_ptr + half, o1.to(out_dtype))
    tl.store(dst_ptr + HALF_DIM + half, o2.to(out_dtype))


def muse_glimmer_qknorm_rope_impl(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    q_out = torch.empty((num_tokens, q_size), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((num_tokens, kv_size), dtype=qkv.dtype, device=qkv.device)
    if num_tokens == 0:
        return q_out, k_out
    num_q_heads = q_size // head_dim
    num_kv_heads = kv_size // head_dim
    grid = (num_tokens, num_q_heads + num_kv_heads)
    cs_stride = cos_sin_cache.stride(0) if use_rope else 0
    _muse_glimmer_qknorm_rope_kernel[grid](
        qkv,
        positions,
        cos_sin_cache,
        q_out,
        k_out,
        qkv.stride(0),
        cs_stride,
        q_out.stride(0),
        k_out.stride(0),
        q_size,
        num_q_heads,
        float(eps),
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        USE_ROPE=use_rope,
        num_warps=2,
    )
    return q_out, k_out


def muse_glimmer_qknorm_rope_fake(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    return (
        torch.empty((num_tokens, q_size), dtype=qkv.dtype, device=qkv.device),
        torch.empty((num_tokens, kv_size), dtype=qkv.dtype, device=qkv.device),
    )


direct_register_custom_op(
    op_name="muse_glimmer_qknorm_rope",
    op_func=muse_glimmer_qknorm_rope_impl,
    fake_impl=muse_glimmer_qknorm_rope_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def muse_glimmer_qknorm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused weightless fp32 QK-norm + optional NEOX RoPE from packed ``qkv``."""
    return torch.ops.vllm.muse_glimmer_qknorm_rope(
        qkv, positions, cos_sin_cache, q_size, kv_size, head_dim, eps, use_rope
    )


# ---------------------------------------------------------------------------
# Fused Gemma sandwich norm: post_norm(x) + residual -> new_res, pre_norm(new_res) -> out
# ---------------------------------------------------------------------------
@triton.jit
def _muse_glimmer_sandwich_norm_kernel(
    x_ptr,
    res_ptr,
    post_w_ptr,
    pre_w_ptr,
    new_res_ptr,
    out_ptr,
    x_stride,
    res_stride,
    new_res_stride,
    out_stride,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    POST_EPS,
    PRE_EPS,
) -> None:
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * res_stride + offs, mask=mask, other=0.0)
    post_w = tl.load(post_w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
    pre_w = tl.load(pre_w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0

    ms1 = tl.sum(x * x, axis=0) / N
    rrms1 = tl.rsqrt(ms1 + POST_EPS)
    out_dtype = out_ptr.dtype.element_ty
    y1 = (x * rrms1 * post_w).to(out_dtype)

    new_res = res + y1
    tl.store(new_res_ptr + row * new_res_stride + offs, new_res, mask=mask)

    nr_f32 = new_res.to(tl.float32)
    ms2 = tl.sum(nr_f32 * nr_f32, axis=0) / N
    rrms2 = tl.rsqrt(ms2 + PRE_EPS)
    out = (nr_f32 * rrms2 * pre_w).to(out_dtype)
    tl.store(out_ptr + row * out_stride + offs, out, mask=mask)


def muse_glimmer_sandwich_norm_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    new_res = torch.empty_like(residual)
    out = torch.empty_like(x)
    if m == 0:
        return out, new_res
    block_n = triton.next_power_of_2(n)
    _muse_glimmer_sandwich_norm_kernel[(m,)](
        x,
        residual,
        post_weight,
        pre_weight,
        new_res,
        out,
        x.stride(0),
        residual.stride(0),
        new_res.stride(0),
        out.stride(0),
        N=n,
        BLOCK_N=block_n,
        POST_EPS=float(post_eps),
        PRE_EPS=float(pre_eps),
        num_warps=8,
    )
    return out, new_res


def muse_glimmer_sandwich_norm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


direct_register_custom_op(
    op_name="muse_glimmer_sandwich_norm",
    op_func=muse_glimmer_sandwich_norm_impl,
    fake_impl=muse_glimmer_sandwich_norm_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def muse_glimmer_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``post_norm(x) + residual -> new_res`` and ``pre_norm(new_res) -> out``."""
    return torch.ops.vllm.muse_glimmer_sandwich_norm(
        x, residual, post_weight, pre_weight, post_eps, pre_eps
    )


# ---------------------------------------------------------------------------
# Fused greedy argmax pair & pair-reduce + greedy_verify_tokens (bit-exact)
# ---------------------------------------------------------------------------
@triton.jit
def _local_argmax_pair_kernel(
    logits_ptr,
    pair_ptr,
    logits_stride,
    valid_cols,
    vocab_start,
    PACK_NAN: tl.constexpr,
    FIRST_BLOCK: tl.constexpr,
    LAST_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    row_ptr = logits_ptr + row * logits_stride

    best_val = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = tl.full((), 2147483647, dtype=tl.int32)
    first_nan_block = tl.full((), 2147483647, dtype=tl.int32)

    offs_base = tl.arange(0, BLOCK_N)
    n_chunks = tl.cdiv(valid_cols, BLOCK_N)
    for c in range(0, n_chunks):
        offs = c * BLOCK_N + offs_base
        m = offs < valid_cols
        raw = tl.load(row_ptr + offs, mask=m, other=float("-inf")).to(tl.float32)
        is_nan = raw != raw
        clean = tl.where(is_nan, float("-inf"), raw)
        c_max = tl.max(clean, axis=0)
        if c_max >= best_val:
            is_best = m & (clean == c_max)
            c_idx = tl.min(tl.where(is_best, offs, 2147483647), axis=0) + vocab_start
            better = (c_max > best_val) | (c_idx < best_idx)
            best_val = tl.where(better, c_max, best_val)
            best_idx = tl.where(better, c_idx, best_idx)

    if PACK_NAN:
        for b in range(FIRST_BLOCK, LAST_BLOCK):
            g_start = b * 1024 - vocab_start
            offs = g_start + offs_base
            raw = tl.load(row_ptr + offs).to(tl.float32)
            all_nan = tl.min((raw != raw).to(tl.int32), axis=0)
            first_nan_block = tl.where(
                (all_nan == 1) & (b < first_nan_block), b, first_nan_block
            )
        has_nan = first_nan_block < 2147483647
        packed = best_idx | ((first_nan_block + 1) << 20) | (-2147483648)
        best_idx = tl.where(has_nan, packed, best_idx)

    val_bits = best_val.to(tl.int32, bitcast=True)
    tl.store(pair_ptr + row * 2 + 0, val_bits)
    tl.store(pair_ptr + row * 2 + 1, best_idx)


def local_argmax_pair_triton(
    logits: torch.Tensor, vocab_start: int, vocab_size: int
) -> torch.Tensor:
    """Bit-exact Triton replacement for ``vocab_parallel_argmax.local_argmax_pair``."""
    m, cols = logits.shape
    valid = max(0, min(cols, vocab_size - vocab_start))
    if valid == 0 or not logits.is_cuda:
        from vllm.merlin.vocab_parallel_argmax import local_argmax_pair

        return local_argmax_pair(logits, vocab_start, vocab_size)
    out = torch.empty((m, 2), dtype=torch.int32, device=logits.device)
    first = -(-vocab_start // 1024)
    last = (vocab_start + valid) // 1024
    pack_nan = (last > first) and (vocab_size <= ((1 << 20) - 1))
    _local_argmax_pair_kernel[(m,)](
        logits,
        out,
        logits.stride(0),
        valid,
        vocab_start,
        PACK_NAN=pack_nan,
        FIRST_BLOCK=first,
        LAST_BLOCK=last,
        BLOCK_N=1024,
        num_warps=4,
    )
    return out


@triton.jit
def _fused_pair_reduce_greedy_verify_kernel(
    pairs_ptr,
    draft_inputs_ptr,
    cu_num_logits_ptr,
    sampled_ptr,
    counts_ptr,
    pairs_stride,
    num_tokens,
    WORLD: tl.constexpr,
    MAX_STEPS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NAN_MODE: tl.constexpr,  # 0=legacy, 1=sampler, 2=rejection
) -> None:
    req = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + req)
    end = tl.load(cu_num_logits_ptr + req + 1)
    length = end - start

    s_offs = tl.arange(0, BLOCK_S)
    s_mask = s_offs < MAX_STEPS
    rows = start + s_offs
    safe_rows = tl.minimum(rows, num_tokens - 1)
    draft_rows = tl.minimum(rows + 1, num_tokens - 1)

    w_offs = tl.arange(0, BLOCK_W)
    w_mask = w_offs < WORLD

    p_base = safe_rows[:, None] * pairs_stride + w_offs[None, :] * 2
    val_bits = tl.load(
        pairs_ptr + p_base,
        mask=s_mask[:, None] & w_mask[None, :],
        other=-8388608,  # float32 -inf bits
    )
    idx = tl.load(
        pairs_ptr + p_base + 1,
        mask=s_mask[:, None] & w_mask[None, :],
        other=2147483647,
    )
    vals = val_bits.to(tl.float32, bitcast=True)

    packed = idx < 0
    block = tl.where(packed, (idx >> 20) & 2047, 0)
    idx = tl.where(packed, idx & 1048575, idx)
    nan_end = tl.where(block > 0, block * 1024 - 1, 2147483647)
    if NAN_MODE == 2:
        take_nan = (vals == float("-inf")) & (block > 0) & (nan_end - 1023 <= idx)
        idx = tl.where(take_nan, nan_end, idx)

    best_val = tl.max(vals, axis=1)
    cand_idx = tl.where(vals == best_val[:, None], idx, 2147483647)
    winners = tl.min(cand_idx, axis=1)
    if NAN_MODE == 1:
        first_nan = tl.min(nan_end, axis=1)
        winners = tl.where(first_nan != 2147483647, first_nan, winners)

    drafts = tl.load(draft_inputs_ptr + draft_rows, mask=s_mask, other=-1)
    matches = (s_offs < (length - 1)) & (drafts >= 0) & (winners == drafts)
    accepted_prefix = tl.cumprod(matches.to(tl.int32), axis=0)
    accepted = tl.sum(tl.where(s_mask, accepted_prefix, 0), axis=0)

    sampled = tl.where(s_offs <= accepted, winners, -1).to(tl.int64)
    tl.store(sampled_ptr + req * MAX_STEPS + s_offs, sampled, mask=s_mask)
    tl.store(counts_ptr + req, accepted + 1)


def fused_pair_reduce_greedy_verify(
    pairs: torch.Tensor,
    draft_inputs: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
    nan_mode: str = "rejection",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel replacement for ``argmax_from_pairs`` + ``greedy_verify_tokens``."""
    num_reqs = cu_num_logits.shape[0] - 1
    max_steps = num_speculative_steps + 1
    world = pairs.shape[1] // 2
    sampled = torch.empty((num_reqs, max_steps), dtype=torch.int64, device=pairs.device)
    counts = torch.empty((num_reqs,), dtype=torch.int32, device=pairs.device)
    mode_i = {"legacy": 0, "sampler": 1, "rejection": 2}[nan_mode]
    _fused_pair_reduce_greedy_verify_kernel[(num_reqs,)](
        pairs,
        draft_inputs,
        cu_num_logits,
        sampled,
        counts,
        pairs.stride(0),
        pairs.shape[0],
        WORLD=world,
        MAX_STEPS=max_steps,
        BLOCK_W=triton.next_power_of_2(world),
        BLOCK_S=triton.next_power_of_2(max_steps),
        NAN_MODE=mode_i,
        num_warps=1,
    )
    return sampled, counts


# ---------------------------------------------------------------------------
# Fused sigmoid(gate) * attn_output reading strided gate slice directly
# ---------------------------------------------------------------------------
@triton.jit
def _muse_glimmer_sigmoid_mul_kernel(
    gate_ptr,
    attn_ptr,
    out_ptr,
    gate_stride_row,
    attn_stride_row,
    out_stride_row,
    N,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = col < N
    g = tl.load(gate_ptr + row * gate_stride_row + col, mask=mask, other=0.0).to(
        tl.float32
    )
    a = tl.load(attn_ptr + row * attn_stride_row + col, mask=mask, other=0.0).to(
        tl.float32
    )
    y = tl.sigmoid(g) * a
    tl.store(
        out_ptr + row * out_stride_row + col,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def muse_glimmer_sigmoid_mul_impl(
    gate: torch.Tensor,
    attn_output: torch.Tensor,
) -> torch.Tensor:
    m, n = attn_output.shape
    out = torch.empty_like(attn_output)
    if m == 0:
        return out
    if (
        not attn_output.is_cuda
        or gate.stride(-1) != 1
        or attn_output.stride(-1) != 1
    ):
        return torch.sigmoid(gate) * attn_output
    block_n = min(triton.next_power_of_2(n), 1024)
    grid = (m, triton.cdiv(n, block_n))
    _muse_glimmer_sigmoid_mul_kernel[grid](
        gate,
        attn_output,
        out,
        gate.stride(0),
        attn_output.stride(0),
        out.stride(0),
        n,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


def muse_glimmer_sigmoid_mul_fake(
    gate: torch.Tensor,
    attn_output: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(attn_output)


direct_register_custom_op(
    op_name="muse_glimmer_sigmoid_mul",
    op_func=muse_glimmer_sigmoid_mul_impl,
    fake_impl=muse_glimmer_sigmoid_mul_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def muse_glimmer_sigmoid_mul(
    gate: torch.Tensor,
    attn_output: torch.Tensor,
) -> torch.Tensor:
    """Fused ``sigmoid(gate) * attn_output`` reading strided ``gate`` directly."""
    return torch.ops.vllm.muse_glimmer_sigmoid_mul(gate, attn_output)
