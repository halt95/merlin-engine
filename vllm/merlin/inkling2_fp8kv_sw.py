# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Software E4M3 (FP8) KV codec for Inkling2 on sm_80/86.

Triton rejects the `fp8e4nv` type below SM89 and the `cvt.*.e4m3x2` PTX
needs sm_89, so on sm_86 the Inkling2 KV cache is viewed as `uint8` bytes
and converted with integer ops on both sides:

- decode, `load_fp8_kv_sw`: a drop-in for `_load_fp8_kv` of
  `vllm/models/inkling2/nvidia/ops/attention_sm90.py`. E4M3's sign, 4-bit
  exponent and 3-bit mantissa are moved into the fp16 fields
  (`((b & 0x7F) << 7) | ((b & 0x80) << 8)`); the bias difference 15 - 7 = 8
  is undone by a factor 2^8. Subnormals map exactly. The codes 0x7F/0xFF
  decode to NaN, like `cvt.rn.f16x2.e4m3x2` and Hy4's `_decode_e4m3`, so
  every byte decodes bit-identically to the SM89+ path.
- encode, `f32_to_e4m3_sw`: fp32 to E4M3 with round-to-nearest-even and
  saturation to +-448 (Triton's SM89+ `fp32 -> fp8e4nv`, `satfinite`). NaN
  encodes to 0x7F (sign kept). Inkling2 stores unit-scale E4M3 (no per-tensor
  scale): K is L2-clipped and V RMS-normed before the store.

Reimplemented from the bit layout; the same decode trick appears in
github.com/Hiutaky/vllm ampere-port (Apache-2.0).

The torch functions below are the CPU references of the Triton helpers, op
for op, and are what `tests/merlin_cpu/test_inkling2_attn_ref.py` checks
against `torch.float8_e4m3fn`.
"""

import torch

from vllm.triton_utils import tl, tldevice, triton

E4M3_MAX = 448.0
# Smallest normal E4M3 magnitude, 2^-6.
E4M3_MIN_NORMAL = 0.015625


# ---------------------------------------------------------------- Triton side


@triton.jit
def e4m3_to_f32_sw(b):
    """E4M3 codes (any integer type, low byte used) to fp32, exactly."""
    b = b.to(tl.int32) & 0xFF
    h = ((b & 0x7F) << 7) | ((b & 0x80) << 8)
    # 0x7F/0xFF are NaN in E4M3: force an fp16 NaN exponent (sign kept).
    h = tl.where((b & 0x7F) == 0x7F, h | 0x7E00, h)
    f = h.to(tl.uint16).to(tl.float16, bitcast=True)
    return f.to(tl.float32) * 256.0


@triton.jit
def load_fp8_kv_sw(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
    """`_load_fp8_kv` for a `uint8` view of the E4M3 cache.

    Loads `D // 2` 16-bit pairs per row at `ptr + offsets` (row `i` masked by
    `mask[i]`) and returns the `[rows, D]` values as `dtype`, in the order
    `cvt.rn.f16x2.e4m3x2` gives (low byte first).
    """
    half = tl.arange(0, D // 2)
    pair = tl.load(
        ptr.to(tl.pointer_type(tl.uint16))
        + tl.multiple_of(offsets // 2, D // 2)[:, None]
        + half[None, :],
        mask=mask[:, None],
        other=0,
    ).to(tl.int32)
    lo = e4m3_to_f32_sw(pair & 0xFF).to(dtype)
    hi = e4m3_to_f32_sw(pair >> 8).to(dtype)
    return tl.interleave(lo, hi)


@triton.jit
def f32_to_e4m3_sw(x):
    """fp32 (or narrower float) values to E4M3 codes as `uint8`: RNE,
    saturating to +-448, NaN to 0x7F."""
    x = x.to(tl.float32)
    bits = x.to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    a = tl.minimum(tl.abs(x), 448.0)
    abits = a.to(tl.int32, bitcast=True)
    # Normal: re-bias the exponent (127 -> 7) and round the 20 dropped
    # mantissa bits to nearest even; a carry moves into the exponent.
    normal = ((abits - (120 << 23)) + 0x7FFFF + ((abits >> 20) & 1)) >> 20
    # Subnormal: multiples of 2^-9, rounded to nearest even (8 is 2^-6,
    # which is code 0x08).
    sub = tldevice.rint(a * 512.0).to(tl.int32)
    code = tl.where(a >= 0.015625, normal, sub)
    code = tl.minimum(code, 0x7E)
    code = tl.where(x != x, 0x7F, code)
    return (code | sign).to(tl.uint8)


# ----------------------------------------------------------------- torch side


def decode_e4m3_ref(codes: torch.Tensor) -> torch.Tensor:
    """CPU reference of `e4m3_to_f32_sw`: uint8 codes to fp32."""
    b = codes.to(torch.int32) & 0xFF
    h = ((b & 0x7F) << 7) | ((b & 0x80) << 8)
    h = torch.where((b & 0x7F) == 0x7F, h | 0x7E00, h)
    # int32 -> int16 keeps the low 16 bits (two's complement), as uint16 would.
    h16 = torch.where(h >= 0x8000, h - 0x10000, h).to(torch.int16)
    return h16.view(torch.float16).to(torch.float32) * 256.0


def encode_e4m3_ref(x: torch.Tensor) -> torch.Tensor:
    """CPU reference of `f32_to_e4m3_sw`: values to uint8 E4M3 codes."""
    x = x.to(torch.float32)
    bits = x.view(torch.int32)
    sign = (bits >> 24) & 0x80
    a = torch.clamp(x.abs(), max=E4M3_MAX)
    a = torch.where(torch.isnan(x), torch.zeros_like(a), a)
    abits = a.view(torch.int32)
    normal = ((abits - (120 << 23)) + 0x7FFFF + ((abits >> 20) & 1)) >> 20
    sub = torch.round(a * 512.0).to(torch.int32)  # round half to even
    code = torch.where(a >= E4M3_MIN_NORMAL, normal, sub)
    code = torch.clamp(code, max=0x7E)
    code = torch.where(torch.isnan(x), torch.full_like(code, 0x7F), code)
    return (code | sign).to(torch.uint8)


def sw_fp8_view(cache: torch.Tensor) -> torch.Tensor:
    """The `uint8` view the sm_86 kernels take for an E4M3 KV cache.

    Leaves 16-bit caches untouched. A `float8_e4m3fn` tensor (the SM89+ view)
    is reinterpreted, never converted.
    """
    if cache.dtype == torch.float8_e4m3fn:
        return cache.view(torch.uint8)
    assert cache.dtype != torch.float8_e5m2, "Inkling2 FP8 KV is E4M3"
    return cache


def hw_fp8_view(cache: torch.Tensor) -> torch.Tensor:
    """The `float8_e4m3fn` view the sm_89 hardware decode path takes.

    Leaves 16-bit caches untouched. A `uint8` tensor (the sm8x KV cache view)
    is reinterpreted as `float8_e4m3fn`, never converted, so `_load_fp8_kv`
    selects `cvt.rn.f16x2.e4m3x2` without altering stored bytes.
    """
    if cache.dtype == torch.uint8:
        return cache.view(torch.float8_e4m3fn)
    assert cache.dtype != torch.float8_e5m2, "Inkling2 FP8 KV is E4M3"
    return cache


def kv_cache_view_dtype(sm86: bool) -> torch.dtype:
    """The element dtype `Inkling2Attention._split_kv_cache` views FP8 KV
    bytes as: `uint8` on the sm_86 path, `float8_e4m3fn` otherwise."""
    return torch.uint8 if sm86 else torch.float8_e4m3fn
