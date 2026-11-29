# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Shared capability gate for the Inkling2 sm8x path."""

from vllm.platforms import current_platform


def _is_sm8x_capability(capability: tuple[int, int] | None) -> bool:
    return capability is not None and capability[0] == 8


def _has_hw_fp8_kv_decode_capability(capability: tuple[int, int] | None) -> bool:
    return capability == (8, 9)


def is_sm86_path() -> bool:
    """Return whether this CUDA device uses the Inkling2 sm8x path."""
    return current_platform.is_cuda() and _is_sm8x_capability(
        current_platform.get_device_capability()
    )


def has_hw_fp8_kv_decode() -> bool:
    """Return whether the sm8x path uses hardware E4M3 KV decode (sm_89 only).

    Hardware `cvt.rn.f16x2.e4m3x2` matches `e4m3_to_f32_sw` on all 256 byte
    codes. Encode/stores stay on `f32_to_e4m3_sw` via `is_sm86_path()` on all
    sm8x devices because Triton 3.8 double-rounds fp32->fp8e4nv on sm_89.
    """
    return current_platform.is_cuda() and _has_hw_fp8_kv_decode_capability(
        current_platform.get_device_capability()
    )
