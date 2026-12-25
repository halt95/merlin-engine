# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""FP32 block Walsh-Hadamard transform for the moe-rotation serve path
.

Three Triton kernels share the exact same FP32 Sylvester butterfly
(``_fwht_butterfly``: pass ``h = 2^s`` pairs element ``i`` with ``i + h`` inside
each ``2h`` group, ``(a + b, a - b)``, multiplies once by the FP32-rounded
``1 / sqrt(block)``, and rounds once to the output dtype with RNE):

* ``fwht_fp32``: standalone block FWHT (out of place or in place), bit-identical
  to ``vllm.merlin.moe_rotation.fwht_torch``.
* ``silu_and_mul_fwht_fp32``: post-SwiGLU fusion of ``torch.ops._C.silu_and_mul``
  (exact ``csrc/activation_kernels.cu`` ``packed_silu_kernel`` +
  ``packed_compute`` arithmetic and BF16/FP16 RNE rounding points) and the FP32
  butterfly in one launch, removing the 40 standalone post-FWHT launches per
  step and the intermediate HBM round trip.
* ``fwht_fp32_and_qwen4_align``: horizontal fusion of the pre-gate FP32
  butterfly and single-CTA 256-expert align (up to 512 routed ids, covering
  Qwen4 decode and verify batches through ``M = 64``, ``topk = 8``) into one
  Triton launch (CTAs ``0 .. fwht_ctas - 1`` run the verbatim butterfly, CTA
  ``fwht_ctas`` runs the align).

HadaCore (``ops.hadacore_transform``) rounds to BF16 after every MMA pass and
uses a BF16-rounded scale, so it stays opt-in only.

All three kernels are launch-only (no host sync, no data-dependent shapes) and
CUDA-graph safe.
"""

from __future__ import annotations

import functools
import math
import os
import struct

import torch

from vllm.triton_utils import tl, tldevice, triton

PRE_ALIGN_MAX_IDS = 512
_SILU_SMALL_M_MAX_BLOCKS = 256


@functools.cache
def _cuda_has_bf16_cvt(device_index: int) -> bool:
    """True on NVIDIA sm80+ where Triton lowers FP32->BF16 casts to hardware
    ``cvt.rn.bf16.f32`` (exact IEEE-754 RNE, canonical NaN ``0x7fff``,
    matching ``__float2bfloat16_rn``)."""
    return (
        torch.version.hip is None
        and torch.cuda.get_device_capability(device_index)[0] >= 8
    )


def _is_triton_interpret() -> bool:
    """True when Triton executes kernels in its CPU interpreter."""
    env = os.environ.get("TRITON_INTERPRET")
    if env is not None:
        return env == "1"
    knobs = getattr(triton, "knobs", None)
    runtime_knobs = getattr(knobs, "runtime", None)
    return bool(getattr(runtime_knobs, "interpret", False))


def _use_cuda_ptx(tensor: torch.Tensor) -> bool:
    """True for NVIDIA CUDA tensors outside Triton interpreter mode
    (independent of sm80; gates inline PTX ``mul.rn.f32``)."""
    return (
        tensor.is_cuda
        and torch.version.hip is None
        and not _is_triton_interpret()
    )


def _use_hw_bf16_cvt(tensor: torch.Tensor) -> bool:
    """True on NVIDIA sm80+ outside Triton interpreter mode, where Triton
    lowers FP32->BF16 casts to hardware ``cvt.rn.bf16.f32``."""
    return (
        tensor.is_cuda
        and not _is_triton_interpret()
        and _cuda_has_bf16_cvt(tensor.device.index or 0)
    )


@functools.cache
def _qwen4_align_helpers():
    from vllm.merlin.qwen4_moe_align import QWEN4_ROUTED_EXPERTS, _align_sizes

    return QWEN4_ROUTED_EXPERTS, _align_sizes


@triton.jit
def _rne_bf16_bits(v):
    # Round FP32 to BF16 bits with IEEE-754 RNE (matching hardware
    # cvt.rn.bf16.f32 and __float2bfloat16_rn) and canonicalize every NaN to
    # 0x7FFF (CUDART_NAN_BF16). Replacing NaN bits before adding the rounding
    # bias also avoids uint32 wraparound on negative NaNs (e.g. 0xFFFFFFFF).
    bits = tl.where(
        v != v, tl.full((), 0x7FFF0000, tl.uint32), v.to(tl.uint32, bitcast=True)
    )
    rounded = (bits + (0x7FFF + ((bits >> 16) & 1))) >> 16
    return rounded.to(tl.uint16)


@triton.jit
def _rne_bf16_in_fp32(v):
    # Round FP32 to BF16 RNE and widen back to FP32, canonicalizing every NaN
    # to 0x7FFF0000 (BF16 0x7FFF, CUDART_NAN_BF16) to match hardware
    # cvt.rn.bf16.f32 + widening on CUDA sm80+.
    return (_rne_bf16_bits(v).to(tl.uint32) << 16).to(tl.float32, bitcast=True)


@triton.jit
def _cast_to_dst(
    v,
    dst_dtype,
    OUT_BF16: tl.constexpr,
    USE_HW_BF16_CVT: tl.constexpr,
):
    if OUT_BF16 and (not USE_HW_BF16_CVT):
        # Bitcast the rounded uint16 directly to bf16 so the software path
        # (including Triton's CPU interpreter, whose bf16 cast truncates and
        # alters subnormal/NaN bits) emits exact RNE and canonical 0x7FFF NaNs.
        return _rne_bf16_bits(v).to(tl.bfloat16, bitcast=True)
    return v.to(dst_dtype)


@triton.jit
def _fwht4_step(v, G: tl.constexpr):
    # Two FP32 Sylvester passes (h=1, h=2) on [G, 4] in registers.
    even, odd = tl.split(tl.reshape(v, (G, 2, 2)))
    a02 = even + odd
    a13 = even - odd
    a0, a2 = tl.split(a02)
    a1, a3 = tl.split(a13)
    b02 = tl.join(a0 + a2, a0 - a2)
    b13 = tl.join(a1 + a3, a1 - a3)
    return tl.reshape(tl.join(b02, b13), (G, 4))


@triton.jit
def _fwht8_step(v, G: tl.constexpr):
    # Three FP32 Sylvester passes (h=1, h=2, h=4) on [G, 8] in registers.
    even, odd = tl.split(tl.reshape(v, (G, 4, 2)))
    a_even = even + odd
    a_odd = even - odd
    a04, a26 = tl.split(tl.reshape(a_even, (G, 2, 2)))
    a15, a37 = tl.split(tl.reshape(a_odd, (G, 2, 2)))
    b04 = a04 + a26
    b26 = a04 - a26
    b15 = a15 + a37
    b37 = a15 - a37
    b0, b4 = tl.split(b04)
    b2, b6 = tl.split(b26)
    b1, b5 = tl.split(b15)
    b3, b7 = tl.split(b37)
    c_even = tl.reshape(
        tl.join(tl.join(b0 + b4, b0 - b4), tl.join(b2 + b6, b2 - b6)), (G, 4)
    )
    c_odd = tl.reshape(
        tl.join(tl.join(b1 + b5, b1 - b5), tl.join(b3 + b7, b3 - b7)), (G, 4)
    )
    return tl.reshape(tl.join(c_even, c_odd), (G, 8))


@triton.jit
def _fwht_butterfly(
    v,
    scale,
    dst_dtype,
    BLOCK: tl.constexpr,
    LOG2: tl.constexpr,
    ROWS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    USE_HW_BF16_CVT: tl.constexpr,
):
    if BLOCK == 128 and ROWS == 1:
        # 128 = 2 x 4 x 4 x 4: three radix-4 + one radix-2 in-register passes
        # (stages 0..1, 2..3, 4..5, 6 in exact Sylvester order; 32 groups = 1 warp).
        v = _fwht4_step(tl.reshape(v, (32, 4)), 32)
        v = tl.reshape(tl.permute(tl.reshape(v, (2, 4, 4, 4)), (0, 1, 3, 2)), (32, 4))
        v = _fwht4_step(v, 32)
        v = tl.reshape(tl.permute(tl.reshape(v, (2, 4, 4, 4)), (0, 2, 3, 1)), (32, 4))
        v = _fwht4_step(v, 32)
        v = tl.reshape(tl.permute(tl.reshape(v, (2, 4, 4, 4)), (1, 2, 3, 0)), (64, 2))
        a, b = tl.split(v)
        v = tl.join(a + b, a - b)
        v = _cast_to_dst(v * scale, dst_dtype, OUT_BF16, USE_HW_BF16_CVT)
        v = tl.reshape(tl.permute(tl.reshape(v, (4, 4, 4, 2)), (3, 2, 1, 0)), (1, 128))
    elif BLOCK == 128 and ROWS > 1:
        # 128 = 2 x 8 x 8: two radix-8 + one radix-2 in-register passes
        # (stages 0..2, 3..5, 6 in exact Sylvester order).
        v = _fwht8_step(tl.reshape(v, (ROWS * 16, 8)), ROWS * 16)
        v = tl.reshape(
            tl.permute(tl.reshape(v, (ROWS, 2, 8, 8)), (0, 1, 3, 2)), (ROWS * 16, 8)
        )
        v = _fwht8_step(v, ROWS * 16)
        v = tl.reshape(
            tl.permute(tl.reshape(v, (ROWS, 2, 8, 8)), (0, 2, 3, 1)), (ROWS * 64, 2)
        )
        a, b = tl.split(v)
        v = tl.join(a + b, a - b)
        v = _cast_to_dst(v * scale, dst_dtype, OUT_BF16, USE_HW_BF16_CVT)
        v = tl.reshape(
            tl.permute(tl.reshape(v, (ROWS, 8, 8, 2)), (0, 3, 2, 1)), (ROWS, 128)
        )
    elif BLOCK == 256 and ROWS == 1:
        # 256 = 4 x 4 x 4 x 4: four radix-4 in-register passes (64 groups).
        v = _fwht4_step(tl.reshape(v, (64, 4)), 64)
        v = tl.reshape(tl.permute(tl.reshape(v, (4, 4, 4, 4)), (0, 1, 3, 2)), (64, 4))
        v = _fwht4_step(v, 64)
        v = tl.reshape(tl.permute(tl.reshape(v, (4, 4, 4, 4)), (0, 2, 3, 1)), (64, 4))
        v = _fwht4_step(v, 64)
        v = tl.reshape(tl.permute(tl.reshape(v, (4, 4, 4, 4)), (1, 2, 3, 0)), (64, 4))
        v = _fwht4_step(v, 64)
        v = _cast_to_dst(v * scale, dst_dtype, OUT_BF16, USE_HW_BF16_CVT)
        v = tl.reshape(tl.permute(tl.reshape(v, (4, 4, 4, 4)), (3, 2, 1, 0)), (1, 256))
    elif BLOCK == 256 and ROWS > 1:
        # 256 = 4 x 8 x 8: two radix-8 + one radix-4 in-register passes.
        v = _fwht8_step(tl.reshape(v, (ROWS * 32, 8)), ROWS * 32)
        v = tl.reshape(
            tl.permute(tl.reshape(v, (ROWS, 4, 8, 8)), (0, 1, 3, 2)), (ROWS * 32, 8)
        )
        v = _fwht8_step(v, ROWS * 32)
        v = tl.reshape(
            tl.permute(tl.reshape(v, (ROWS, 4, 8, 8)), (0, 2, 3, 1)), (ROWS * 64, 4)
        )
        v = _fwht4_step(v, ROWS * 64)
        v = _cast_to_dst(v * scale, dst_dtype, OUT_BF16, USE_HW_BF16_CVT)
        v = tl.reshape(
            tl.permute(tl.reshape(v, (ROWS, 8, 8, 4)), (0, 3, 2, 1)), (ROWS, 256)
        )
    else:
        for s in tl.static_range(LOG2):
            # pass h = 2^s: element i of each 2h group pairs with i + h
            v = tl.reshape(v, (ROWS, BLOCK // (2 << s), 2, 1 << s))
            v = tl.permute(v, (0, 1, 3, 2))
            a, b = tl.split(v)
            v = tl.join(a + b, a - b)
            v = tl.permute(v, (0, 1, 3, 2))
            v = tl.reshape(v, (ROWS, BLOCK))
        v = _cast_to_dst(v * scale, dst_dtype, OUT_BF16, USE_HW_BF16_CVT)
    return v


@triton.jit
def _fwht_fp32_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    scale,
    BLOCK: tl.constexpr,
    LOG2: tl.constexpr,
    ROWS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    USE_HW_BF16_CVT: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if ROWS == 1 and BLOCK <= 512:
        offs = pid.to(tl.int64) * BLOCK + cols
        v = tl.load(x_ptr + offs).to(tl.float32)
        v = _fwht_butterfly(
            v, scale, y_ptr.dtype.element_ty, BLOCK, LOG2, 1, OUT_BF16, USE_HW_BF16_CVT
        )
        tl.store(y_ptr + offs, tl.reshape(v, (BLOCK,)))
    else:
        rows = pid * ROWS + tl.arange(0, ROWS)
        mask = (rows < n_rows)[:, None]
        offs = rows.to(tl.int64)[:, None] * BLOCK + cols[None, :]
        v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = _fwht_butterfly(
            v, scale, y_ptr.dtype.element_ty, BLOCK, LOG2, ROWS, OUT_BF16, USE_HW_BF16_CVT
        )
        tl.store(y_ptr + offs, v, mask=mask)


@triton.jit
def _silu_and_mul_fwht_fp32_kernel(
    in_ptr,
    out_ptr,
    n_blocks,
    scale,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    LOG2: tl.constexpr,
    ROWS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    OUT_FP16: tl.constexpr,
    USE_LIBDEVICE: tl.constexpr,
    USE_CUDA_PTX: tl.constexpr,
    USE_HW_BF16_CVT: tl.constexpr,
):
    BLOCKS_PER_ROW: tl.constexpr = N // BLOCK
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if ROWS == 1:
        row_idx = (pid // BLOCKS_PER_ROW).to(tl.int64)
        blk_in_row = (pid % BLOCKS_PER_ROW).to(tl.int64)
        col_off = blk_in_row * BLOCK + cols
        gate_offs = row_idx * (2 * N) + col_off
        up_offs = gate_offs + N
        out_offs = row_idx * N + col_off
        g = tl.load(in_ptr + gate_offs).to(tl.float32)
        u = tl.load(in_ptr + up_offs).to(tl.float32)
    else:
        b_ids = pid * ROWS + tl.arange(0, ROWS)
        mask = (b_ids < n_blocks)[:, None]
        row_idx = (b_ids // BLOCKS_PER_ROW).to(tl.int64)
        blk_in_row = b_ids % BLOCKS_PER_ROW
        col_off = (blk_in_row[:, None] * BLOCK + cols[None, :]).to(tl.int64)
        gate_offs = row_idx[:, None] * (2 * N) + col_off
        up_offs = gate_offs + N
        out_offs = row_idx[:, None] * N + col_off
        g = tl.load(in_ptr + gate_offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(in_ptr + up_offs, mask=mask, other=0.0).to(tl.float32)

    # Match csrc/activation_kernels.cu packed_silu_kernel + packed_compute
    # (alpha=1.0, beta=0.0):
    #   s = round_rn(g / (1.0 + expf(-g)))
    #   z = round_rn(s * (u + 0.0))
    # On CUDA, tldevice.exp lowers to libdevice __nv_expf and tl.div_rn to
    # div.rn.f32 (same instructions as act_and_mul_kernel without fast-math);
    # on the CPU Triton interpreter (USE_LIBDEVICE=False), tl.exp and / use
    # exact IEEE fp32 exp and division.
    if USE_LIBDEVICE:
        s = tl.div_rn(g, 1.0 + tldevice.exp(-g))
    else:
        s = g / (1.0 + tl.exp(-g))
    if OUT_BF16:
        if USE_HW_BF16_CVT:
            s = s.to(tl.bfloat16).to(tl.float32)
        else:
            s = _rne_bf16_in_fp32(s)
    elif OUT_FP16:
        s = s.to(tl.float16).to(tl.float32)
    # Adding runtime beta=0.0f in packed_compute turns -0.0f into +0.0f.
    u_pos0 = tl.where(u == 0.0, 0.0, u)
    if USE_CUDA_PTX and (not OUT_BF16) and (not OUT_FP16):
        # For FP32 there is no intermediate BF16/FP16 rounding barrier before
        # pass 0 of _fwht_butterfly (a + b, a - b). Plain `s * u_pos0` lowers
        # to PTX `mul.f32` (no explicit rounding modifier), which ptxas
        # (--fmad=true) contracts with the butterfly add/sub into FFMA (single
        # rounding instead of the unfused path's HBM-separated RN(s * u_pos0)
        # followed by RN(a +/- b)). Explicit PTX `mul.rn.f32` prevents FMA
        # contraction on all NVIDIA CUDA targets (independent of sm80).
        v = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[s, u_pos0],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        v = s * u_pos0
    if OUT_BF16:
        if USE_HW_BF16_CVT:
            v = v.to(tl.bfloat16).to(tl.float32)
        else:
            v = _rne_bf16_in_fp32(v)
    elif OUT_FP16:
        v = v.to(tl.float16).to(tl.float32)

    v = _fwht_butterfly(
        v, scale, out_ptr.dtype.element_ty, BLOCK, LOG2, ROWS, OUT_BF16, USE_HW_BF16_CVT
    )
    if ROWS == 1:
        tl.store(out_ptr + out_offs, tl.reshape(v, (BLOCK,)))
    else:
        tl.store(out_ptr + out_offs, v, mask=mask)


@triton.jit
def _silu_and_mul_clamp_fwht_fp32_kernel(
    in_ptr,
    out_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    scale,
    clamp_limit,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    LOG2: tl.constexpr,
    OUT_BF16: tl.constexpr,
    OUT_FP16: tl.constexpr,
    HAS_TOPK_IDS: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    ROUND_SILU: tl.constexpr,
    USE_LIBDEVICE: tl.constexpr,
    USE_CUDA_PTX: tl.constexpr,
    USE_HW_BF16_CVT: tl.constexpr,
):
    """Pad-aware fused clamped SwiGLU + FP32 block FWHT (Hy4.1 Flash EP2).

    One CTA owns one ``(row_idx, blk_in_row)`` block of width ``BLOCK``, so the
    ``topk_ids`` / ``expert_map`` local-expert check is 100% warp-uniform and
    non-local slots exit before touching HBM activation tensors.
    """
    BLOCKS_PER_ROW: tl.constexpr = N // BLOCK
    pid = tl.program_id(0)
    row_idx = (pid // BLOCKS_PER_ROW).to(tl.int64)
    if HAS_TOPK_IDS:
        expert_id = tl.load(topk_ids_ptr + row_idx)
        should_compute = expert_id != -1
        if HAS_EXPERT_MAP:
            local_expert_id = tl.load(
                expert_map_ptr + expert_id,
                mask=expert_id >= 0,
                other=-1,
            )
            should_compute = should_compute & (local_expert_id != -1)
        if not should_compute:
            return

    blk_in_row = (pid % BLOCKS_PER_ROW).to(tl.int64)
    col_off = blk_in_row * BLOCK + tl.arange(0, BLOCK)
    gate_offs = row_idx * (2 * N) + col_off
    up_offs = gate_offs + N
    out_offs = row_idx * N + col_off
    g = tl.load(in_ptr + gate_offs).to(tl.float32)
    u = tl.load(in_ptr + up_offs).to(tl.float32)

    g = tl.minimum(g, clamp_limit)
    u = tl.maximum(u, -clamp_limit)
    u = tl.minimum(u, clamp_limit)

    if USE_LIBDEVICE:
        s = tl.div_rn(g, 1.0 + tldevice.exp(-g))
    else:
        s = g / (1.0 + tl.exp(-g))
    if ROUND_SILU:
        if OUT_BF16:
            if USE_HW_BF16_CVT:
                s = s.to(tl.bfloat16).to(tl.float32)
            else:
                s = _rne_bf16_in_fp32(s)
        elif OUT_FP16:
            s = s.to(tl.float16).to(tl.float32)
        u_mul = tl.where(u == 0.0, 0.0, u)
    else:
        u_mul = u

    if USE_CUDA_PTX and (not OUT_BF16) and (not OUT_FP16):
        v = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[s, u_mul],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        v = s * u_mul
    if OUT_BF16:
        if USE_HW_BF16_CVT:
            v = v.to(tl.bfloat16).to(tl.float32)
        else:
            v = _rne_bf16_in_fp32(v)
    elif OUT_FP16:
        v = v.to(tl.float16).to(tl.float32)

    v = _fwht_butterfly(
        v, scale, out_ptr.dtype.element_ty, BLOCK, LOG2, 1, OUT_BF16, USE_HW_BF16_CVT
    )
    tl.store(out_ptr + out_offs, tl.reshape(v, (BLOCK,)))


@triton.jit
def _align_imax(a, b):
    return tl.maximum(a, b)


@triton.jit
def _align_imin(a, b):
    return tl.minimum(a, b)


@triton.jit
def _fwht_fp32_and_qwen4_align_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    fwht_ctas,
    scale,
    ids_ptr,
    map_ptr,
    sorted_out,
    experts_out,
    total_out,
    BLOCK: tl.constexpr,
    LOG2: tl.constexpr,
    ROWS: tl.constexpr,
    OUT_BF16: tl.constexpr,
    USE_HW_BF16_CVT: tl.constexpr,
    N_IDS: tl.constexpr,
    BN: tl.constexpr,
    ALIGN_BLOCK: tl.constexpr,
    CAP: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    FILL_TILE: tl.constexpr,
    MAP_ON: tl.constexpr,
    NE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < fwht_ctas:
        rows = pid * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        mask = (rows < n_rows)[:, None]
        offs = rows.to(tl.int64)[:, None] * BLOCK + cols[None, :]
        v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = _fwht_butterfly(
            v, scale, y_ptr.dtype.element_ty, BLOCK, LOG2, ROWS, OUT_BF16, USE_HW_BF16_CVT
        )
        tl.store(y_ptr + offs, v, mask=mask)
    else:
        # Single-CTA stable sort align matching hy4_chain_fuse_kernels._align,
        # extended to BN <= 512 (M <= 64, topk = 8) via tiled sentinel fill and
        # an O(1) per-block expert_ids write.
        i = tl.arange(0, BN)
        ids = tl.load(ids_ptr + i, i < N_IDS, -1).to(tl.int32)
        valid = (i < N_IDS) & (ids >= 0) & (ids < NE)
        mapped = ids
        if MAP_ON:
            mapped = tl.load(map_ptr + ids, valid, -1).to(tl.int32)
        mapped = tl.where(valid & (mapped >= 0) & (mapped < NE), mapped, NE)
        # Stable ascending (local expert, original routed row), including repeats.
        key = tl.sort(mapped * BN + i, descending=False)
        local = key // BN
        original = key % BN
        prev = tl.gather(local, tl.maximum(i - 1, 0), 0)
        nxt = tl.gather(local, tl.minimum(i + 1, BN - 1), 0)
        first = (i == 0) | (local != prev)
        last = (i == BN - 1) | (local != nxt)
        start = tl.associative_scan(tl.where(first, i, 0), 0, _align_imax)
        end = tl.associative_scan(tl.where(last, i + 1, BN), 0, _align_imin, reverse=True)
        length = end - start
        padded = tl.where(
            first & (local < NE),
            ((length + ALIGN_BLOCK - 1) // ALIGN_BLOCK) * ALIGN_BLOCK,
            0,
        )
        prefix = tl.cumsum(padded, 0)
        base = tl.associative_scan(tl.where(first, prefix - padded, 0), 0, _align_imax)
        tile = tl.arange(0, FILL_TILE)
        for off in range(0, CAP, FILL_TILE):
            d = off + tile
            tl.store(sorted_out + d, N_IDS, d < CAP)
        for off in range(0, N_BLOCKS, FILL_TILE):
            b = off + tile
            tl.store(experts_out + b, -1, b < N_BLOCKS)
        tl.debug_barrier()
        pos = i - start
        tl.store(sorted_out + base + pos, original, local < NE)
        tl.store(
            experts_out + base // ALIGN_BLOCK + pos // ALIGN_BLOCK,
            local,
            (local < NE) & ((pos % ALIGN_BLOCK) == 0),
        )
        tl.store(total_out, tl.sum(padded, 0))


@functools.cache
def fp32_scale(block: int) -> float:
    """``1 / sqrt(block)`` rounded to FP32: the factor the reference multiplies by
    (a Python float times an FP32 tensor computes in FP32)."""
    return struct.unpack("f", struct.pack("f", 1.0 / math.sqrt(block)))[0]


def _fwht_launch_config(block: int, n_rows: int) -> tuple[int, int]:
    """Choose ``(ROWS, num_warps)`` for ``_fwht_fp32_kernel``."""
    if block == 512 and n_rows <= 64:  # one block per CTA: 7 barriers instead of 13
        return 1, 4
    if block >= 512:
        return max(1, 2048 // block), 4
    if n_rows <= 64:
        return 1, (1 if block <= 128 else 2)
    return max(1, 1024 // block), 4


def _silu_launch_config(block: int, n_blocks: int) -> tuple[int, int]:
    """Choose ``(ROWS, num_warps)`` for ``_silu_and_mul_fwht_fp32_kernel``.

    At small batches (``n_blocks <= 256``, covering Qwen4 ``M = 1..8`` at
    ``N = 512, BLOCK = 128`` and ``M = 1..16`` at ``N = 256``), ``ROWS = 1``
    exposes 4x more CTAs, drops row masking, and pairs ``BLOCK = 128`` with
    ``num_warps = 1`` (32 threads, 4 elements/thread, zero cross-warp barriers).
    """
    if n_blocks <= _SILU_SMALL_M_MAX_BLOCKS and block <= 256:
        return 1, (1 if block <= 128 else 2)
    rows = min(16, max(1, 512 // block))
    if block >= 2048:
        num_warps = 8
    elif block >= 512:
        num_warps = 4
    else:
        num_warps = 2
    return rows, num_warps


def _pre_align_launch_config(block: int, n_rows: int) -> tuple[int, int]:
    """Choose ``(ROWS, num_warps)`` for ``_fwht_fp32_and_qwen4_align_kernel``.

    Matches the baseline ``bd27ff9d98`` geometry (``ROWS = 1, num_warps = 4``
    for ``BLOCK = 2048``), which outperformed ``num_warps = 8`` on the
    single-GPU small-M benchmark at ``M = 1`` and ``M = 4``.
    """
    return max(1, 2048 // block), 4


def fwht_fp32(x: torch.Tensor, block: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """Block FWHT of the last dim of a contiguous ``x`` in FP32, written to ``out``
    (a new tensor when None; ``out`` may be ``x`` itself), returned."""
    if block <= 0 or block & (block - 1):
        raise ValueError(f"block must be a power of two, got {block}")
    if x.shape[-1] % block:
        raise ValueError(f"last dim {x.shape[-1]} is not a multiple of block {block}")
    if not x.is_contiguous():
        raise ValueError("fwht_fp32 needs a contiguous tensor")
    if out is None:
        out = torch.empty_like(x)
    elif out.shape != x.shape or out.dtype != x.dtype or not out.is_contiguous():
        raise ValueError("fwht_fp32: out must be a contiguous tensor of x's shape and dtype")
    n_rows = x.numel() // block
    if n_rows == 0:
        return out
    rows, num_warps = _fwht_launch_config(block, n_rows)
    scale = fp32_scale(block)
    grid = (triton.cdiv(n_rows, rows),)
    _fwht_fp32_kernel[grid](
        x,
        out,
        n_rows,
        scale,
        BLOCK=block,
        LOG2=block.bit_length() - 1,
        ROWS=rows,
        OUT_BF16=x.dtype == torch.bfloat16,
        USE_HW_BF16_CVT=_use_hw_bf16_cvt(x),
        num_warps=num_warps,
    )
    return out


def silu_and_mul_fwht_fp32(
    output: torch.Tensor,
    input: torch.Tensor,
    block: int,
) -> torch.Tensor:
    """Fused ``silu_and_mul(output, input)`` + in-place FP32 block FWHT of
    ``output``, bit-identical to ``torch.ops._C.silu_and_mul`` followed by
    ``fwht_torch(..., block)``."""
    if block <= 0 or block & (block - 1):
        raise ValueError(f"block must be a power of two, got {block}")
    if input.ndim != 2 or output.ndim != 2:
        raise ValueError("silu_and_mul_fwht_fp32 expects 2D tensors")
    if input.shape[0] != output.shape[0] or output.shape[1] * 2 != input.shape[1]:
        raise ValueError(
            f"silu_and_mul_fwht_fp32 shape mismatch: input={tuple(input.shape)}, "
            f"output={tuple(output.shape)}"
        )
    n = output.shape[1]
    if n % block:
        raise ValueError(f"output last dim {n} is not a multiple of block {block}")
    if input.dtype != output.dtype or input.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError(
            f"silu_and_mul_fwht_fp32 needs matching bf16/fp16/fp32 dtypes, "
            f"got input={input.dtype}, output={output.dtype}"
        )
    if not input.is_contiguous() or not output.is_contiguous():
        raise ValueError("silu_and_mul_fwht_fp32 needs contiguous tensors")
    n_blocks = output.numel() // block
    if n_blocks == 0:
        return output
    rows, num_warps = _silu_launch_config(block, n_blocks)
    scale = fp32_scale(block)
    grid = (triton.cdiv(n_blocks, rows),)
    _silu_and_mul_fwht_fp32_kernel[grid](
        input,
        output,
        n_blocks,
        scale,
        N=n,
        BLOCK=block,
        LOG2=block.bit_length() - 1,
        ROWS=rows,
        OUT_BF16=output.dtype == torch.bfloat16,
        OUT_FP16=output.dtype == torch.float16,
        USE_LIBDEVICE=input.is_cuda and (not _is_triton_interpret()),
        USE_CUDA_PTX=_use_cuda_ptx(input),
        USE_HW_BF16_CVT=_use_hw_bf16_cvt(input),
        num_warps=num_warps,
    )
    return output


def silu_and_mul_clamp_fwht_fp32(
    output: torch.Tensor,
    input: torch.Tensor,
    block: int,
    clamp_limit: float,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pad-aware fused clamped ``silu_and_mul`` + FP32 block FWHT of ``output``.

    When ``topk_ids`` is given (e.g. Hy4.1 Flash EP2), skips unrouted slots
    (``topk_ids == -1``) and non-local slots (``expert_map[id] == -1``) before
    touching HBM, matching ``_swiglu_limit_pad_aware`` + ``fwht_fp32`` on every
    local slot bit-for-bit. When ``topk_ids`` is None, matches
    ``torch.ops._C.silu_and_mul_with_clamp(..., clamp_limit, 1.0, 0.0)`` +
    ``fwht_fp32`` across all rows.
    """
    if block <= 0 or block & (block - 1):
        raise ValueError(f"block must be a power of two, got {block}")
    if not (clamp_limit > 0.0 and math.isfinite(clamp_limit)):
        raise ValueError(
            f"silu_and_mul_clamp_fwht_fp32 needs positive finite clamp_limit, got {clamp_limit!r}"
        )
    if input.ndim != 2 or output.ndim != 2:
        raise ValueError("silu_and_mul_clamp_fwht_fp32 expects 2D tensors")
    if input.shape[0] != output.shape[0] or output.shape[1] * 2 != input.shape[1]:
        raise ValueError(
            f"silu_and_mul_clamp_fwht_fp32 shape mismatch: input={tuple(input.shape)}, "
            f"output={tuple(output.shape)}"
        )
    n = output.shape[1]
    if n % block:
        raise ValueError(f"output last dim {n} is not a multiple of block {block}")
    if input.dtype != output.dtype or input.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError(
            f"silu_and_mul_clamp_fwht_fp32 needs matching bf16/fp16/fp32 dtypes, "
            f"got input={input.dtype}, output={output.dtype}"
        )
    if not input.is_contiguous() or not output.is_contiguous():
        raise ValueError("silu_and_mul_clamp_fwht_fp32 needs contiguous tensors")
    has_topk = topk_ids is not None
    has_map = has_topk and (expert_map is not None)
    if has_topk:
        if topk_ids.numel() != output.shape[0] or not topk_ids.is_contiguous():
            raise ValueError(
                f"silu_and_mul_clamp_fwht_fp32: topk_ids must be contiguous with "
                f"{output.shape[0]} elements, got {tuple(topk_ids.shape)}"
            )
    if has_map:
        if expert_map.ndim != 1 or not expert_map.is_contiguous():
            raise ValueError(
                "silu_and_mul_clamp_fwht_fp32: expert_map must be 1D contiguous"
            )
    n_blocks = output.numel() // block
    if n_blocks == 0:
        return output
    num_warps = 1 if block <= 128 else (2 if block <= 256 else 4)
    scale = fp32_scale(block)
    _silu_and_mul_clamp_fwht_fp32_kernel[(n_blocks,)](
        input,
        output,
        topk_ids if has_topk else output,
        expert_map if has_map else output,
        scale,
        float(clamp_limit),
        N=n,
        BLOCK=block,
        LOG2=block.bit_length() - 1,
        OUT_BF16=output.dtype == torch.bfloat16,
        OUT_FP16=output.dtype == torch.float16,
        HAS_TOPK_IDS=has_topk,
        HAS_EXPERT_MAP=has_map,
        # With an expert map the stock path is the pad-aware Triton kernel (plain exp and division, no
        # rounding of the SiLU); without one it is the C kernel. Same operations here, so the same bits.
        ROUND_SILU=not has_map,
        USE_LIBDEVICE=input.is_cuda and (not _is_triton_interpret()) and not has_map,
        USE_CUDA_PTX=_use_cuda_ptx(input),
        USE_HW_BF16_CVT=_use_hw_bf16_cvt(input),
        num_warps=num_warps,
    )
    return output


def fwht_fp32_and_qwen4_align(
    x: torch.Tensor,
    block: int,
    topk_ids: torch.Tensor,
    align_block: int,
    expert_map: torch.Tensor | None = None,
    num_experts: int | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused out-of-place pre-gate FP32 block FWHT of ``x`` and single-CTA
    256-expert align of ``topk_ids`` in one Triton launch (up to 512 routed
    ids, covering Qwen4 decode and verify batches through ``M = 64``).

    Returns ``(rotated_x, (sorted_token_ids, expert_ids, num_tokens_post_pad))``
    bit-identical to standalone ``fwht_torch(x, block)`` and deterministic
    sorted align. Never writes ``x``."""
    default_experts, align_sizes = _qwen4_align_helpers()

    if num_experts is None:
        num_experts = default_experts
    if block <= 0 or block & (block - 1):
        raise ValueError(f"block must be a power of two, got {block}")
    if x.shape[-1] % block:
        raise ValueError(f"last dim {x.shape[-1]} is not a multiple of block {block}")
    if not x.is_contiguous():
        raise ValueError("fwht_fp32_and_qwen4_align needs a contiguous x")
    if not topk_ids.is_contiguous() or topk_ids.ndim != 2:
        raise ValueError("fwht_fp32_and_qwen4_align needs a contiguous 2D topk_ids")
    n_rows = x.numel() // block
    n_ids = topk_ids.numel()
    if n_rows == 0 or n_ids == 0:
        raise ValueError("fwht_fp32_and_qwen4_align requires non-empty x and topk_ids")
    if n_ids > PRE_ALIGN_MAX_IDS:
        raise ValueError(
            f"fwht_fp32_and_qwen4_align supports at most {PRE_ALIGN_MAX_IDS} routed ids, "
            f"got {n_ids}"
        )
    if expert_map is not None and (
        not expert_map.is_contiguous()
        or expert_map.ndim != 1
        or expert_map.shape[0] != num_experts
    ):
        raise ValueError(
            f"fwht_fp32_and_qwen4_align: expert_map must be contiguous [{num_experts}]"
        )

    cap, blocks = align_sizes(n_ids, align_block, num_experts)
    bn = max(2, triton.next_power_of_2(n_ids))
    fill_tile = min(512, max(2, triton.next_power_of_2(max(cap, blocks))))

    out = torch.empty_like(x)
    sorted_ids = topk_ids.new_empty((cap,), dtype=torch.int32)
    expert_ids = topk_ids.new_empty((blocks,), dtype=torch.int32)
    total = topk_ids.new_empty((1,), dtype=torch.int32)

    rows, num_warps = _pre_align_launch_config(block, n_rows)
    fwht_ctas = triton.cdiv(n_rows, rows)
    scale = fp32_scale(block)
    _fwht_fp32_and_qwen4_align_kernel[(fwht_ctas + 1,)](
        x,
        out,
        n_rows,
        fwht_ctas,
        scale,
        topk_ids,
        expert_map if expert_map is not None else topk_ids,
        sorted_ids,
        expert_ids,
        total,
        BLOCK=block,
        LOG2=block.bit_length() - 1,
        ROWS=rows,
        OUT_BF16=x.dtype == torch.bfloat16,
        USE_HW_BF16_CVT=_use_hw_bf16_cvt(x),
        N_IDS=n_ids,
        BN=bn,
        ALIGN_BLOCK=align_block,
        CAP=cap,
        N_BLOCKS=blocks,
        FILL_TILE=fill_tile,
        MAP_ON=expert_map is not None,
        NE=num_experts,
        num_warps=num_warps,
    )
    return out, (sorted_ids, expert_ids, total)
