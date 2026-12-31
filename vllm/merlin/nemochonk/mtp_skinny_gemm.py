# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Measured SM86 BF16 CuTe DSL skinny GEMM plans for the NemoChonk TP2 MTP draft.

Credit: brandon-nuttall (GitHub #68, Apache-2.0). TP2-only shapes retained;
NEMOCHONK_MTP_SKINNY_GEMM stays strictly independent of MERLIN_SM86_SKINNY_GEMM.
"""

import os

import torch

from vllm import envs
from vllm.logger import init_logger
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
# Local TP2-only (N, K, M) plans swept cold-L2 inside CUDA graphs on sm_86.
# TP1 and TP4 shapes are intentionally excluded.
# Credit: brandon-nuttall (GitHub #68, Apache-2.0).
_PLANS: dict[tuple[int, int, int], SkinnyGemmConfig] = {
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
    # dsa.o_proj TP2 / shared.w2 TP2
    (3072, 2048, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
    (3072, 2048, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
    (3072, 2048, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
    (3072, 2048, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=2048),
    (3072, 2048, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=2, static_k=2048),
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
    (768, 3072, 2): SkinnyGemmConfig(2, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    (768, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (768, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (768, 3072, 6): SkinnyGemmConfig(6, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    (768, 3072, 8): SkinnyGemmConfig(8, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    # shared.w1 TP2
    (2048, 3072, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (2048, 3072, 2): SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (2048, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (2048, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (2048, 3072, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (2048, 3072, 8): SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    # mtp.eagle TP2
    (3072, 3072, 1): SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    (3072, 3072, 3): SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    (3072, 3072, 4): SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
    (3072, 3072, 6): SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
}
_SHAPES = tuple(dict.fromkeys((n, k) for n, k, _ in _PLANS))


def mtp_skinny_enabled() -> bool:
    """Strict 0/1 NEMOCHONK_MTP_SKINNY_GEMM check (independent of trunk switch)."""
    value = os.environ.get(_SWITCH, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{_SWITCH} must be 0 or 1, got {value!r}")
    return value == "1"


def _tp_size_is_2() -> bool:
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
    except Exception:
        return True
    if cfg is None:
        return True
    return cfg.parallel_config.tensor_parallel_size == 2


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
    """Attach measured SM86 TP2 skinny GEMM plans to draft linears and warm them."""
    if not mtp_skinny_enabled():
        return
    if (
        not _tp_size_is_2()
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability((8, 6))
        or envs.VLLM_BATCH_INVARIANT
        or not shape_dynamic_skinny_gemm.is_available()
    ):
        return
    warmup_configs: list[SkinnyGemmConfig] = []
    enabled: list[tuple[int, int]] = []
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
        enabled.append((n, k))
    if warmup_configs:
        unique = list(dict.fromkeys(warmup_configs))
        shape_dynamic_skinny_gemm.request_warmup_configs(torch.bfloat16, unique)
        logger.info_once(
            "NemoChonk MTP SM86 skinny GEMM enabled on %d linears (%d warmup cfgs): %s",
            len(enabled),
            len(unique),
            tuple(sorted(enabled)),
            scope="process",  # the draft runs on the last stage
        )
