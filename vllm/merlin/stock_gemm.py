# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Which unquantized linear GEMM is the plain ``F.linear`` the fork's hooks assume.

3.0.2.5 (vLLM 0.32) gave every CUDA unquantized linear
``default_unquantized_gemm``, and the Hy4 / Qwen4 hooks that wrap or fuse around
a layer's GEMM (BF16 GEMM routes, router/down overlap, the fused Qwen4 iHC pre
chain) tested ``method._gemm_impl is default_unquantized_gemm``. vLLM 0.35
dispatches ``cuda_unquantized_gemm`` on CUDA instead (``F.linear``, unless the
layer was marked ``use_skinny_gemm``: a measured plan for the weight's shape on
this device capability, none on sm_86), so the identity test was false for every
layer and each hook stood down without a word (release blocker 11).
"""

from __future__ import annotations


def is_stock_unquantized_gemm(impl, weight=None) -> bool:
    """True when ``impl`` computes exactly ``F.linear(x, weight, bias)``.

    ``weight`` (the layer's weight, only its shape is read) rules out a layer
    that 0.35 would send to a skinny GEMM; without it that check is skipped.
    """
    import importlib

    utils = importlib.import_module("vllm.model_executor.layers.utils")
    if impl is None:
        return False
    if impl is getattr(utils, "default_unquantized_gemm", object()):
        return True
    cuda_gemm = getattr(utils, "cuda_unquantized_gemm", None)
    if cuda_gemm is None or impl is not cuda_gemm:
        return False
    shape = tuple(getattr(weight, "shape", ()))
    if len(shape) != 2:
        return True
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
        get_skinny_gemm_plan,
    )

    return get_skinny_gemm_plan(*shape) is None
