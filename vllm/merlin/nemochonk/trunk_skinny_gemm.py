# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Candidate SM86 BF16 GEMM plans for four-row NemoChonk trunk activations."""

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

# Local (N, K) on TP2, from nemochonk_params.json and the packed projections.
# Start with the GA102 static-K heuristic, including the 54 MiB GDP projection.
# Retain a plan only after it beats stock on the RTX 3090.
TRUNK_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    (9216, 3072): {4: SkinnyGemmConfig(4, 64, 1, static_k=3072)},  # GDP QKVG
    (48, 3072): {4: SkinnyGemmConfig(4, 192, 1, static_k=3072)},  # GDP decay/beta
    (3072, 768): {
        4: SkinnyGemmConfig(4, 64, 1, vector_width=4, static_k=768),
    },  # GDP output, MoE latent up
    (2560, 3072): {4: SkinnyGemmConfig(4, 64, 1, static_k=3072)},  # DSA QKV
    (3072, 2048): {4: SkinnyGemmConfig(4, 64, 1, static_k=2048)},  # DSA/shared output
    (512, 3072): {4: SkinnyGemmConfig(4, 128, 1, static_k=3072)},  # DSA indexer Q
    (132, 3072): {4: SkinnyGemmConfig(4, 192, 1, static_k=3072)},  # DSA indexer K/w
    (2048, 3072): {4: SkinnyGemmConfig(4, 64, 1, static_k=3072)},  # Shared FFN up
    (6144, 3072): {4: SkinnyGemmConfig(4, 64, 1, static_k=3072)},  # Dense FFN up
    (3072, 6144): {4: SkinnyGemmConfig(4, 64, 1, static_k=6144)},  # Dense FFN down
    (768, 3072): {4: SkinnyGemmConfig(4, 128, 1, static_k=3072)},  # MoE latent down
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
    """Install on PP-local trunk linears in the SM86 TP2 MTP K=3 lane."""
    spec = config.speculative_config
    if (
        spec is None
        or spec.method != "mtp"
        or spec.num_speculative_tokens != _VERIFY_ROWS - 1
        or config.parallel_config.tensor_parallel_size != 2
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
        shape_dynamic_skinny_gemm.request_warmup_configs(
            torch.bfloat16, [TRUNK_PLANS[shape][_VERIFY_ROWS] for shape in shapes]
        )
        logger.info(
            "NemoChonk trunk SM86 skinny GEMM at M=%d on %d linears by (N, K): %s",
            _VERIFY_ROWS,
            sum(shapes.values()),
            dict(sorted(shapes.items())),
        )
