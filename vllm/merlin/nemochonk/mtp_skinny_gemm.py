# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Measured SM86 BF16 CuTe DSL skinny GEMM plans for the NemoChonk MTP draft."""

import os

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.merlin.sm86_skinny_gemm import sm86_skinny_enabled
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.utils import cuda_unquantized_gemm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_SWITCH = "NEMOCHONK_MTP_SKINNY_GEMM"
# Local (N, K, M) across TP1/TP2/TP4, swept cold-L2 inside CUDA graphs on sm_86.
_PLANS: dict[tuple[int, int, int], SkinnyGemmConfig] = {
    # gdp.wqkv_gate TP4 / dsa.qkv TP1
    (4608, 3072, 1): SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
    (4608, 3072, 2): SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
    (4608, 3072, 3): SkinnyGemmConfig(3, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
    # mtp.eagle TP4
    (3072, 1536, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=1536),
    (3072, 1536, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=1536),
    (3072, 1536, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=1536),
    (3072, 1536, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=4, static_k=1536),
    (3072, 1536, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=2, static_k=1536),
    (3072, 1536, 8): SkinnyGemmConfig(8, 64, 2, k_unroll=1, vector_width=2, static_k=1536),
    # gdp.o_proj TP2 / moe.up
    (3072, 768, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=768),
    (3072, 768, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=768),
    (3072, 768, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=768),
    (3072, 768, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=4, static_k=768),
    (3072, 768, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=768),
    # dsa.qkv TP2
    (2560, 3072, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (2560, 3072, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (2560, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (2560, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (2560, 3072, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (2560, 3072, 8): SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    # dsa.qkv TP4
    (1536, 3072, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (1536, 3072, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (1536, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (1536, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (1536, 3072, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (1536, 3072, 8): SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    # dsa.o_proj TP1 / shared.w2 TP1
    (3072, 4096, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=4096),
    (3072, 4096, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=4096),
    (3072, 4096, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=4096),
    (3072, 4096, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=4096),
    (3072, 4096, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=2, static_k=4096),
    # dsa.o_proj TP2 / shared.w2 TP2
    (3072, 2048, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
    (3072, 2048, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
    (3072, 2048, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
    (3072, 2048, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=2048),
    (3072, 2048, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=2, static_k=2048),
    # dsa.o_proj TP4 / shared.w2 TP4
    (3072, 1024, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=1024),
    (3072, 1024, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=1024),
    (3072, 1024, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=1024),
    (3072, 1024, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=4, static_k=1024),
    (3072, 1024, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=8, static_k=1024),
    # indexer.wq
    (512, 3072, 2): SkinnyGemmConfig(2, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    (512, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (512, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (512, 3072, 6): SkinnyGemmConfig(6, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    (512, 3072, 8): SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    # indexer.wk_weights_proj
    (132, 3072, 1): SkinnyGemmConfig(1, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
    (132, 3072, 2): SkinnyGemmConfig(2, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
    (132, 3072, 3): SkinnyGemmConfig(3, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
    (132, 3072, 4): SkinnyGemmConfig(4, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
    (132, 3072, 6): SkinnyGemmConfig(6, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
    (132, 3072, 8): SkinnyGemmConfig(8, 192, 2, k_unroll=1, vector_width=8, static_k=3072),
    (132, 3072, 12): SkinnyGemmConfig(12, 256, 2, k_unroll=1, vector_width=4, static_k=3072),
    # moe.down
    (768, 3072, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (768, 3072, 2): SkinnyGemmConfig(2, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    (768, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (768, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (768, 3072, 6): SkinnyGemmConfig(6, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    (768, 3072, 8): SkinnyGemmConfig(8, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    # shared.w1 TP1
    (4096, 3072, 1): SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
    (4096, 3072, 2): SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
    (4096, 3072, 3): SkinnyGemmConfig(3, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
    (4096, 3072, 4): SkinnyGemmConfig(4, 32, 2, k_unroll=1, vector_width=8, static_k=3072),
    # shared.w1 TP2
    (2048, 3072, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (2048, 3072, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (2048, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (2048, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (2048, 3072, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (2048, 3072, 8): SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    # shared.w1 TP4
    (1024, 3072, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (1024, 3072, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (1024, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (1024, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (1024, 3072, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (1024, 3072, 8): SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    # dense.w1/w2 TP4 / mtp.eagle TP2
    (3072, 3072, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (3072, 3072, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (3072, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (3072, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (3072, 3072, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    # dense.w2 TP2 / mtp.eagle TP1
    (3072, 6144, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=8, static_k=6144),
    (3072, 6144, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=8, static_k=6144),
    (3072, 6144, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=6144),
    (3072, 6144, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=4, static_k=6144),
    (3072, 6144, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=8, static_k=6144),
    (3072, 6144, 8): SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=4, static_k=6144),
}


def mtp_skinny_enabled() -> bool:
    """Explicit NEMOCHONK_MTP_SKINNY_GEMM=0/1 wins; unset follows MERLIN_SM86_SKINNY_GEMM."""
    value = os.environ.get(_SWITCH)
    if value is not None:
        if value not in ("0", "1"):
            raise ValueError(f"{_SWITCH} must be 0 or 1, got {value!r}")
        return value == "1"
    return sm86_skinny_enabled()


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
    """Attach measured SM86 skinny GEMM plans to draft linears and warm them."""
    if not mtp_skinny_enabled():
        return
    if (
        not current_platform.is_cuda()
        or not current_platform.is_device_capability((8, 6))
        or envs.VLLM_BATCH_INVARIANT
    ):
        return
    if not shape_dynamic_skinny_gemm.is_available():
        return
    warmup_configs: list[SkinnyGemmConfig] = []
    installed: list[tuple[int, int]] = []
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
        configs = [cfg for (pn, pk, _m), cfg in _PLANS.items() if (pn, pk) == (n, k)]
        if not configs:
            continue
        new_method = _MTPUnquantizedLinearMethod()
        new_method._gemm_impl = method._gemm_impl
        layer.quant_method = new_method
        warmup_configs.extend(configs)
        installed.append((n, k))
    if warmup_configs:
        unique = list(dict.fromkeys(warmup_configs))
        shape_dynamic_skinny_gemm.request_warmup_configs(torch.bfloat16, unique)
        logger.info(
            "NemoChonk MTP SM86 skinny GEMM installed on %d linears (%d warmup cfgs): %s",
            len(installed),
            len(unique),
            sorted(installed),
        )
