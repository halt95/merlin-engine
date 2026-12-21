# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Opt-in BF16 skinny GEMM for the NemoChonk TP2 draft's dense projections."""

import os

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.merlin.sm86_skinny_gemm import derive_config
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.utils import cuda_unquantized_gemm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_SWITCH = "NEMOCHONK_MTP_SKINNY_GEMM"
_ROWS = (4, 8)
# Local (N, K) on PP2xTP2. Each plan is a candidate for the qualification run.
_SHAPES = (
    (3072, 3072),  # eagle projection, a row-parallel shard
    (2560, 3072),  # QKV (including the replicated KV head)
    (3072, 2048),  # attention output
    (768, 3072),  # routed expert down projection
    (3072, 768),  # routed expert up projection
)
_PLANS = {
    (n, k, m): config
    for n, k in _SHAPES
    for m in _ROWS
    if (config := derive_config(n, k, m)) is not None
}


def mtp_skinny_enabled() -> bool:
    value = os.environ.get(_SWITCH, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{_SWITCH} must be 0 or 1, got {value!r}")
    return value == "1"


def _mtp_skinny_linear(
    x: torch.Tensor, weight: torch.Tensor, use_stock_skinny: bool
) -> torch.Tensor:
    config = _PLANS.get((weight.shape[0], weight.shape[1], x.shape[0]))
    if (
        config is not None
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and x.device == weight.device
        and weight.data_ptr() % (config.vector_width * weight.element_size()) == 0
        and row_stride_ok(x, config)
        and shape_dynamic_skinny_gemm.is_available()
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)
    if use_stock_skinny:
        return torch.ops.vllm.cuda_skinny_unquantized_gemm(x, weight)
    return torch.nn.functional.linear(x, weight)


def _mtp_skinny_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, use_stock_skinny: bool
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="nemochonk_mtp_skinny_linear",
    op_func=_mtp_skinny_linear,
    fake_impl=_mtp_skinny_linear_fake,
)


class _MTPUnquantizedLinearMethod(UnquantizedLinearMethod):
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            bias is None
            and x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        ):
            # Resolve M and alignment behind the AOT boundary.
            return torch.ops.vllm.nemochonk_mtp_skinny_linear(
                x, layer.weight, getattr(layer, "use_skinny_gemm", False)
            )
        return super().apply(layer, x, bias)


def install_mtp_skinny_gemm(*linears: LinearBase) -> None:
    """Attach the method to selected draft layers with stock CUDA BF16 GEMM."""
    if not mtp_skinny_enabled():
        return
    if (
        not current_platform.is_cuda()
        or not current_platform.is_device_capability((8, 6))
        or envs.VLLM_BATCH_INVARIANT
    ):
        return
    for layer in linears:
        method = layer.quant_method
        if (
            type(method) is not UnquantizedLinearMethod
            or method._gemm_impl is not cuda_unquantized_gemm
            or layer.bias is not None
            or layer.weight.dtype != torch.bfloat16
        ):
            continue
        n, k = layer.weight.shape
        configs = [_PLANS[n, k, m] for m in _ROWS if (n, k, m) in _PLANS]
        if not configs:
            continue
        new_method = _MTPUnquantizedLinearMethod()
        new_method._gemm_impl = method._gemm_impl
        layer.quant_method = new_method
        if shape_dynamic_skinny_gemm.is_available():
            shape_dynamic_skinny_gemm.request_warmup_configs(torch.bfloat16, configs)
            logger.info_once(
                "NemoChonk MTP sm86 skinny GEMM enabled for local weight (%d, %d)",
                n,
                k,
            )
