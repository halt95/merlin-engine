# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 BF16 SM86 CuTe DSL skinny GEMM dispatch and warmup (MERLIN_HY4_SKINNY_GEMM=1)."""

from __future__ import annotations

import torch
import torch.nn as nn

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# Measured L2-cold CUDA-graph winners on RTX 3090 (sm_86) vs both cuBLAS
# (F.linear) and Triton split-K (RTX 3090 sm_86 microbenchmark sweep).
# Keyed by (N, K) -> {M: SkinnyGemmConfig}.
HY4_SM86_SKINNY_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # routed_expert_down_proj / TP2 shared_experts.gate_up_proj
    (1536, 3072): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=1, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=1, vector_width=4, static_k=3072),
    },
    # routed_expert_up_proj
    (3072, 1536): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=1536),
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=1, vector_width=4, static_k=1536),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=1, vector_width=4, static_k=1536),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=1, vector_width=8, static_k=1536),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=1536),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=1, vector_width=4, static_k=1536),
    },
    # TP4 shared_experts.gate_up_proj
    (768, 3072): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=1, vector_width=4, static_k=3072),
    },
    # TP4 shared_experts.down_proj
    (3072, 384): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=4, static_k=384),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=4, static_k=384),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=1, vector_width=4, static_k=384),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=1, vector_width=4, static_k=384),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=1, vector_width=4, static_k=384),
    },
    # TP2 shared_experts.down_proj
    (3072, 768): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=2, static_k=768),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=2, static_k=768),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=768),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=1, vector_width=8, static_k=768),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=1, vector_width=4, static_k=768),
    },
    # q_a_proj
    (1024, 3072): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=1, vector_width=4, static_k=3072),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
    },
    # kv_a_proj_with_mqa
    (576, 3072): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=4, static_k=3072),
    },
    # indexer.query_projection
    (2048, 1024): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=1, vector_width=4, static_k=1024),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=1, vector_width=4, static_k=1024),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=1024),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=1, vector_width=8, static_k=1024),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=1, vector_width=2, static_k=1024),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=1, vector_width=4, static_k=1024),
    },
    # indexer.token_key_projection
    (128, 3072): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=1, vector_width=8, static_k=3072),
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 128, 2, k_unroll=1, vector_width=2, static_k=3072),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=1, vector_width=2, static_k=3072),
    },
    # indexer.head_weight_projection
    (16, 3072): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=1, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=1, vector_width=4, static_k=3072),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=1, vector_width=4, static_k=3072),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=1, vector_width=4, static_k=3072),
    },
    # TP4 ParallelLMHead (lm_head)
    (30208, 3072): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=1, vector_width=8, static_k=3072),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=1, vector_width=4, static_k=3072),
    },
    # TP2 ParallelLMHead (lm_head)
    (60416, 3072): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=1, vector_width=8, static_k=3072),
    },
}

_WARMED_SHAPES: set[tuple[int, int]] = set()
_LOGGED_LM_HEAD = False
_USE_BF16_FALLBACK = False


def set_bf16_fallback(active: bool) -> None:
    """Record whether hy4_bf16_gemm Triton fallback is active in this worker."""
    global _USE_BF16_FALLBACK
    _USE_BF16_FALLBACK = bool(active)


def hy4_skinny_enabled() -> bool:
    """True when MERLIN_HY4_SKINNY_GEMM=1 on sm_86 with CuTe DSL available."""
    from vllm.merlin.envs import read_registered

    if envs.VLLM_BATCH_INVARIANT:
        return False
    if not read_registered("MERLIN_HY4_SKINNY_GEMM"):
        return False
    if tuple(current_platform.get_device_capability() or ()) != (8, 6):
        return False
    return shape_dynamic_skinny_gemm.is_available()


def has_plan(weight: torch.Tensor | None) -> bool:
    if weight is None or weight.dim() != 2:
        return False
    return (weight.shape[0], weight.shape[1]) in HY4_SM86_SKINNY_PLANS


def request_warmup_for_weight(weight: torch.Tensor | None) -> None:
    if weight is None or weight.dim() != 2:
        return
    shape = (weight.shape[0], weight.shape[1])
    if shape in _WARMED_SHAPES:
        return
    plan = HY4_SM86_SKINNY_PLANS.get(shape)
    if not plan:
        return
    _WARMED_SHAPES.add(shape)
    shape_dynamic_skinny_gemm.request_warmup_configs(torch.bfloat16, plan.values())


def _is_packed_row_major(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and tensor.stride() == (tensor.shape[1], 1)


def _runtime_ok(
    x: torch.Tensor, weight: torch.Tensor, config: SkinnyGemmConfig
) -> bool:
    return (
        not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and row_stride_ok(x, config)
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
    )


def _hy4_sm86_skinny_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    plan = HY4_SM86_SKINNY_PLANS.get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if (
        config is not None
        and _runtime_ok(x, weight, config)
        and shape_dynamic_skinny_gemm.is_available()
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)
    if _USE_BF16_FALLBACK:
        from vllm.merlin import hy4_bf16_gemm

        splits = hy4_bf16_gemm.linear_split(x, weight, None)
        if splits is not None:
            return hy4_bf16_gemm.linear(x, weight, splits)
    return torch.nn.functional.linear(x, weight)


def _hy4_sm86_skinny_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="hy4_sm86_skinny_gemm",
    op_func=_hy4_sm86_skinny_gemm,
    fake_impl=_hy4_sm86_skinny_gemm_fake,
)


class Hy4Sm86SkinnyEmbeddingMethod(UnquantizedEmbeddingMethod):
    """UnquantizedEmbeddingMethod dispatching matched decode shapes via CuTe DSL."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None and not envs.VLLM_BATCH_INVARIANT:
            return torch.ops.vllm.hy4_sm86_skinny_gemm(x, layer.weight)
        return super().apply(layer, x, bias)


def install_lm_head(module: nn.Module) -> None:
    """Wrap ParallelLMHead on last PP rank with CuTe DSL SM86 dispatch + warmup."""
    global _LOGGED_LM_HEAD
    if not hy4_skinny_enabled():
        return
    wrapped = 0
    for child in module.modules():
        if not isinstance(child, ParallelLMHead):
            continue
        if type(getattr(child, "quant_method", None)) not in (
            UnquantizedEmbeddingMethod,
            UnquantizedLinearMethod,
        ):
            continue
        weight = getattr(child, "weight", None)
        if not has_plan(weight):
            continue
        child.quant_method = Hy4Sm86SkinnyEmbeddingMethod()
        request_warmup_for_weight(weight)
        wrapped += 1
    if wrapped and not _LOGGED_LM_HEAD:
        _LOGGED_LM_HEAD = True
        logger.info(
            "HY4 SKINNY GEMM lm_head ACTIVE (MERLIN_HY4_SKINNY_GEMM=1): wrapped=%d",
            wrapped,
        )
