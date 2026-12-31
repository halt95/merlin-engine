# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Measured SM86 BF16 CuTe DSL skinny GEMM plans for NemoChonk TP2 trunk linears.

Credit: brandon-nuttall (GitHub #68, Apache-2.0). TP2-only shapes retained.
"""

from collections import Counter

import torch

from vllm import envs
from vllm.config import VllmConfig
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

_VERIFY_ROWS = 4

# Measured TP2-only local (N, K) plans swept cold-L2 inside CUDA graphs on sm_86.
# TP1 and TP4 shapes are intentionally excluded. Each entry maps row count M ->
# SkinnyGemmConfig; a cell must be at least as exact as before (FP64).
# Credit: brandon-nuttall (GitHub #68, Apache-2.0).
TRUNK_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    (9216, 3072): {  # gdp.wqkv_gate TP2
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=1, vector_width=8, static_k=3072),
    },
    (48, 3072): {  # gdp.w_decay_beta TP2
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        6: SkinnyGemmConfig(6, 192, 2, k_unroll=1, vector_width=8, static_k=3072),
        8: SkinnyGemmConfig(8, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        12: SkinnyGemmConfig(12, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
    },
    (3072, 768): {  # gdp.o_proj TP2 / moe.up
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=768),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=768),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=768),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=4, static_k=768),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=768),
    },
    (2560, 3072): {  # dsa.qkv TP2
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    },
    (3072, 2048): {  # dsa.o_proj TP2 / shared.w2 TP2
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=2, static_k=2048),
    },
    (512, 3072): {  # indexer.wq
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    },
    (132, 3072): {  # indexer.wk_weights_proj
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        6: SkinnyGemmConfig(6, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        8: SkinnyGemmConfig(8, 192, 2, k_unroll=1, vector_width=8, static_k=3072),
        12: SkinnyGemmConfig(12, 256, 2, k_unroll=1, vector_width=4, static_k=3072),
    },
    (768, 3072): {  # moe.down
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=1, vector_width=8, static_k=3072),
    },
    (2048, 3072): {  # shared.w1 TP2
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
    },
    (6144, 3072): {  # dense.w1 TP2
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
    },
    (3072, 3072): {  # mtp.eagle TP2
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=2, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    },
    (3072, 6144): {  # dense.w2 TP2
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=8, static_k=6144),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=1, vector_width=8, static_k=6144),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=6144),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=4, static_k=6144),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=8, static_k=6144),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=1, vector_width=4, static_k=6144),
    },
}


# Self-contained on purpose: nothing here imports mtp_skinny_gemm, so the draft
# module (the fix: no graph change while NEMOCHONK_MTP_SKINNY_GEMM is off)
# is untouched and the two lanes cannot break each other. The trunk switch is
# MERLIN_SM86_SKINNY_GEMM, a registered env var that is part of the AOT compile
# key, so the enabled trunk graph never shares a cache entry with the stock one
# and needs no model subclass (unlike the draft's unregistered switch).
def _trunk_skinny_linear(
    x: torch.Tensor, weight: torch.Tensor, use_stock_skinny: bool
) -> torch.Tensor:
    # Keep the row-count predicate inside the custom op for dynamic graphs.
    plan = TRUNK_PLANS.get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if (
        config is not None
        and x.ndim == weight.ndim == 2
        and x.shape[1] == weight.shape[1]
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


def _trunk_skinny_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, use_stock_skinny: bool
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="nemochonk_trunk_skinny_linear",
    op_func=_trunk_skinny_linear,
    fake_impl=_trunk_skinny_linear_fake,
)


class _TrunkUnquantizedLinearMethod(UnquantizedLinearMethod):
    def __init__(self, stock_method: UnquantizedLinearMethod) -> None:
        self._gemm_impl = stock_method._gemm_impl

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
            return torch.ops.vllm.nemochonk_trunk_skinny_linear(
                x, layer.weight, getattr(layer, "use_skinny_gemm", False)
            )
        return super().apply(layer, x, bias)


def install_trunk_skinny_gemm(layers: torch.nn.Module, config: VllmConfig) -> None:
    """Install on PP-local BF16 trunk linears in the SM86 TP2 lane."""
    if (
        config.parallel_config.tensor_parallel_size != 2
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability((8, 6))
        or envs.VLLM_BATCH_INVARIANT
        or not sm86_skinny_enabled()
        or not shape_dynamic_skinny_gemm.is_available()
    ):
        return

    shapes: Counter[tuple[int, int]] = Counter()
    for layer in layers.modules():
        if not isinstance(layer, LinearBase):
            continue
        method = layer.quant_method
        if (
            type(method) is not UnquantizedLinearMethod
            or method._gemm_impl is not cuda_unquantized_gemm
            or layer.bias is not None
            or layer.weight.dtype != torch.bfloat16
            or layer.weight.ndim != 2
        ):
            continue
        n, k = layer.weight.shape
        if (n, k) not in TRUNK_PLANS:
            continue
        layer.quant_method = _TrunkUnquantizedLinearMethod(method)
        shapes[n, k] += 1

    if shapes:
        # Warm EVERY M config for every installed (N, K) so no post-ready
        # CuTe DSL compilation runs while serving.
        warmup_configs = list(
            dict.fromkeys(
                cfg
                for shape in shapes
                for cfg in TRUNK_PLANS[shape].values()
            )
        )
        shape_dynamic_skinny_gemm.request_warmup_configs(
            torch.bfloat16, warmup_configs
        )
        logger.info(
            "NemoChonk trunk SM86 skinny GEMM enabled on %d linears (%d warmup cfgs) by (N, K): %s",
            sum(shapes.values()),
            len(warmup_configs),
            dict(sorted(shapes.items())),
        )
