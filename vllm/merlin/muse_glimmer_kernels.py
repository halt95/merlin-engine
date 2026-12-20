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
