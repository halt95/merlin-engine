# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Unit-scale Inkling2 KV stores with software E4M3 encoding."""

from vllm.merlin.inkling2_fp8kv_sw import f32_to_e4m3_sw
from vllm.merlin.inkling2_sm86 import is_sm86_path
from vllm.triton_utils import tl, triton

_SM86 = tl.constexpr(is_sm86_path())


@triton.jit
def store_unit_kv(pointer, value, mask):
    if _SM86 and pointer.dtype.element_ty.primitive_bitwidth == 8:
        byte_pointer = pointer.to(tl.pointer_type(tl.uint8))
        tl.store(byte_pointer, f32_to_e4m3_sw(value), mask=mask)
    else:
        tl.store(pointer, value.to(pointer.dtype.element_ty), mask=mask)
