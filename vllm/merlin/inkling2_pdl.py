# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Local PDL helpers for Inkling2 CUDA kernels."""

from vllm.merlin.inkling2_sm86 import is_sm86_path
from vllm.triton_utils import tl, triton

_PDL_ENABLED = tl.constexpr(not is_sm86_path())


def pdl_supported() -> bool:
    """Preserve upstream launch policy except on the gated sm8x path."""
    return not is_sm86_path()


@triton.jit
def pdl_wait():
    if _PDL_ENABLED:
        tl.extra.cuda.gdc_wait()


@triton.jit
def pdl_launch_dependents():
    if _PDL_ENABLED:
        tl.extra.cuda.gdc_launch_dependents()
