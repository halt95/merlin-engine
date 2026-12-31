# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""E4M3 codec for the NemoChonk sm_86 kernels (no `fp8e4nv` below SM89).

Decode is `vllm.merlin.inkling2_fp8kv_sw.e4m3_to_f32_sw`. Encode is the same
rounding as `f32_to_e4m3_sw` (RNE, saturate to +-448, NaN -> 0x7F) but rounds
subnormals with exact integer/fp32 ops instead of `libdevice.rint`, so the
Triton CPU interpreter runs it too (libdevice calls return None there).
"""

import torch

from vllm.merlin.inkling2_fp8kv_sw import decode_e4m3_ref, e4m3_to_f32_sw, encode_e4m3_ref
from vllm.triton_utils import tl, triton

__all__ = [
    "decode_e4m3_ref",
    "e4m3_to_f16_scaled_sw",
    "e4m3_to_f32_sw",
    "encode_e4m3",
    "encode_e4m3_ref",
    "f32_to_e4m3",
]


@triton.jit
def e4m3_to_f16_scaled_sw(b):
    """Exact bit-shift decode of E4M3FN uint8 to FP16 scaled by 2^-8 (1/256).

    Credit: brandon-nuttall (GitHub #67, Apache-2.0).

    All 254 finite E4M3 codes (normal and subnormal, incl. -0.0) decode
    bit-exact into FP16 scaled by 2^-8 with zero rounding error; the 14
    smallest finite codes (E4M3 subnormals 0x01..0x07 and 0x81..0x87) land in
    FP16 subnormals (smallest magnitude 2^-17, above FP16's minimum subnormal
    2^-24). Fold 2^16 = 65536.0 into the FP32 head weight when multiplying two
    decoded E4M3 tiles on FP16 tensor cores to recover the exact value. NaN
    codes (0x7F/0xFF) map to FP16 NaN (0x7F80/0xFF80).
    """
    b = b.to(tl.int32) & 0xFF
    h = ((b & 0x7F) << 7) | ((b & 0x80) << 8)
    h = tl.where((b & 0x7F) == 0x7F, h | 0x7E00, h)
    return h.to(tl.uint16).to(tl.float16, bitcast=True)


@triton.jit
def f32_to_e4m3(x):
    """fp32 values to E4M3 codes (uint8), bit-identical to torch's
    `float8_e4m3fn` cast of values already clamped to +-448."""
    x = x.to(tl.float32)
    bits = x.to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    a = tl.minimum(tl.abs(x), 448.0)
    abits = a.to(tl.int32, bitcast=True)
    normal = ((abits - (120 << 23)) + 0x7FFFF + ((abits >> 20) & 1)) >> 20
    # Subnormal codes: a * 2^9 in [0, 8), rounded half to even. The product
    # is exact (power-of-two scale) and so is the fraction below.
    y = a * 512.0
    yi = y.to(tl.int32)
    frac = y - yi.to(tl.float32)
    up = (frac > 0.5) | ((frac == 0.5) & ((yi & 1) == 1))
    sub = yi + up.to(tl.int32)
    code = tl.where(a >= 0.015625, normal, sub)
    code = tl.minimum(code, 0x7E)
    code = tl.where(x != x, 0x7F, code)
    return (code | sign).to(tl.uint8)


@triton.jit
def _encode_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, f32_to_e4m3(tl.load(x_ptr + offs, mask=m, other=0.0)), mask=m)


def encode_e4m3(x: torch.Tensor) -> torch.Tensor:
    """`f32_to_e4m3` over a contiguous tensor (test and debug helper)."""
    x = x.contiguous().float()
    out = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    if x.numel():
        _encode_kernel[(triton.cdiv(x.numel(), 256),)](x, out, x.numel(), BLOCK=256)
    return out
