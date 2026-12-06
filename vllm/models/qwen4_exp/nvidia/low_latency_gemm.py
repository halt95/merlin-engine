# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp decode GEMM selection on Hopper, Blackwell, and Ampere (sm_86).

On Hopper/Blackwell (sm_90+), dispatch follows Kimi-K3 via CuTe-DSL
``shape_dynamic_skinny_gemm`` at measured CUDA-graph capture sizes.
On Ampere (sm_86), CuTe-DSL is unsupported, so verified BF16 linear shapes
use ``@triton.jit(do_not_specialize=["M", "N", "K", "KCHUNK"])`` Split-K
kernels keyed by SM-count tier (<=68 vs >68 SMs); other shapes, larger
batches, batch-invariant mode, and non-sm_86 GPUs keep the standard
implementation.
"""

from dataclasses import dataclass

import torch
from torch import nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

QWEN4_EXP_SM103_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=4),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=4),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2),
    },
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4 (GB300).
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=4),
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=4, vector_width=4),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=2),
        2: SkinnyGemmConfig(2, 32, 4, k_unroll=2),
    },
}

# H200 plans selected by exhaustive CUDA graph replay measurements over
# M={1, 2, 4, 8, 16}. Only points that beat the standard linear implementation
# in both hot-cache and L2-flush measurements are retained; other token counts
# keep the standard implementation and its GEMM heuristics.
QWEN4_EXP_SM90_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 4, vector_width=4, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4.
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=6, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=3, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, k_unroll=1, vector_width=8),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=2, static_k=1536),
        2: SkinnyGemmConfig(2, 128, 4, vector_width=4, static_k=1536),
        4: SkinnyGemmConfig(4, 64, 4, k_unroll=6, vector_width=4),
    },
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 3, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=5, vector_width=4),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, vector_width=2, static_k=2560),
    },
    # Final HC down projection, replicated in a TP=4 deployment.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, static_k=10240),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=10),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=10),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=10),
    },
}


# B200 plans; the winning configs differ from the B300 table.
QWEN4_EXP_SM100_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # Final HC down projection, replicated in a TP=4 deployment.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, static_k=10240),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4, static_k=10240),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 256, 1),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=1536),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=1536),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, static_k=1536),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4.
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
    },
}


# DGX Spark (GB10) plans for TP=1 and TP=2 local shapes.
QWEN4_EXP_SM121_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # Shared-expert gate.
    (1, 2560): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection, TP=2.
    (48, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 4, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 4, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 1),
    },
    # Router.
    (512, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 2, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 2, k_unroll=2, static_k=2560),
    },
    # Shared-expert fused gate/up, TP=2; retain after indexer fusion.
    (640, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 1, static_k=2560),
    },
    # Shared-expert fused gate/up projection.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, static_k=2560),
    },
    # Shared-expert down projection.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=2, static_k=640),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=640),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=2, static_k=640),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=4, vector_width=4, static_k=640),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4, static_k=640),
    },
    # GDN and QSA output projections, TP=2.
    (2560, 3072): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, static_k=3072),
    },
    # GDN and QSA output projections.
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=4, static_k=6144),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=6144),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=4, vector_width=4, static_k=6144),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=6144),
        16: SkinnyGemmConfig(16, 32, 1, static_k=6144),
    },
    # QSA fused QKV/gate projection, TP=2 (LoRA keeps the indexer projection separate).
    (6656, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection, TP=2.
    (7296, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 4, vector_width=2, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=2.
    (8192, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # HC up projection.
    (10240, 320): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=2, static_k=320),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=320),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=2, static_k=320),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=320),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection.
    (13952, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection.
    (16384, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=2, static_k=2560),
    },
    # LM head, TP=2.
    (124160, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2),
    },
    # LM head.
    (248320, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
}


QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
}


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


class _Qwen4ExpLowLatencyApply:
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None and not envs.VLLM_BATCH_INVARIANT:
            return torch.ops.vllm.qwen4_exp_low_latency_gemm(x, layer.weight)
        return super().apply(layer, x, bias)  # type: ignore[misc]


class Qwen4ExpLowLatencyLinearMethod(_Qwen4ExpLowLatencyApply, UnquantizedLinearMethod):
    pass


class Qwen4ExpLowLatencyEmbeddingMethod(
    _Qwen4ExpLowLatencyApply, UnquantizedEmbeddingMethod
):
    pass


def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability(), {}
    )
    plan = plans.get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if (
        config is not None
        and _runtime_ok(x, weight, config)
        and shape_dynamic_skinny_gemm.is_available()
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)
    return torch.nn.functional.linear(x, weight)


def _qwen4_exp_low_latency_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen4_exp_low_latency_gemm",
    op_func=_qwen4_exp_low_latency_gemm,
    fake_impl=_qwen4_exp_low_latency_gemm_fake,
)


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    capability = current_platform.get_device_capability()
    if (
        capability is not None
        and capability.to_int() == 86
        and _sm86_triton_enabled()
    ):
        _enable_sm86_low_latency_gemm(module, dtype)
        return

    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(capability, {})
    if dtype != torch.bfloat16 or not plans:
        return
    if not shape_dynamic_skinny_gemm.is_available():
        return

    warmup_configs: set[SkinnyGemmConfig] = set()
    for child in module.modules():
        is_linear = (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        )
        is_head = (
            isinstance(child, ParallelLMHead)
            and type(child.quant_method) is UnquantizedEmbeddingMethod
        )
        if not (is_linear or is_head):
            continue
        weight = getattr(child, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        plan = plans.get((weight.shape[0], weight.shape[1]))
        if plan is None:
            continue
        if is_linear:
            child.quant_method = Qwen4ExpLowLatencyLinearMethod()
        else:
            child.quant_method = Qwen4ExpLowLatencyEmbeddingMethod()
        warmup_configs.update(plan.values())

    if warmup_configs:
        shape_dynamic_skinny_gemm.request_warmup_configs(dtype, warmup_configs)


# ---------------------------------------------------------------------------
# sm_86 Triton low-latency BF16 GEMM path
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sm86TritonGemmSpec:
    min_m: int
    max_m: int
    bm: int
    bn: int
    bk: int
    splitk: int
    num_warps: int
    num_stages: int


_SM86_REDUCE_BLOCK_ELEMS = 1024

_SM86_SHARED_PLANS: dict[tuple[int, int], tuple[Sm86TritonGemmSpec, ...]] = {
    # GDN fused in_proj_ba projection, TP=2 (36 calls/step).
    (48, 2560): (Sm86TritonGemmSpec(2, 16, 16, 16, 128, 4, 4, 2),),
    # GDN fused in_proj_ba projection, TP=4 (36 calls/step).
    (24, 2560): (Sm86TritonGemmSpec(2, 16, 16, 16, 64, 8, 4, 2),),
    # QSA fused QKV/gate + replicated indexer Q/K projection, TP=2 (12 calls/step).
    (7296, 2560): (Sm86TritonGemmSpec(1, 16, 16, 64, 128, 1, 4, 3),),
    # GDN fused QKVZ projection (unquantized), TP=2 (36 calls/step).
    (8192, 2560): (Sm86TritonGemmSpec(1, 16, 16, 64, 128, 1, 4, 3),),
    # QSA output projection, TP=2 (12 calls/step).
    (2560, 3072): (Sm86TritonGemmSpec(1, 16, 16, 32, 64, 4, 2, 2),),
}

_SM86_LARGE_SM_ONLY_PLANS: dict[tuple[int, int], tuple[Sm86TritonGemmSpec, ...]] = {
    # QSA fused QKV/gate projection, TP=2 (LoRA / unfused indexer).
    (6656, 2560): (Sm86TritonGemmSpec(2, 16, 16, 64, 128, 1, 4, 3),),
}

_SM86_SMALL_SM_EXTRA_PLANS: dict[tuple[int, int], tuple[Sm86TritonGemmSpec, ...]] = {
    # QSA fused QKV/gate projection, TP=2.
    (6656, 2560): (Sm86TritonGemmSpec(1, 16, 16, 64, 128, 1, 4, 3),),
    # QSA fused QKV/gate + replicated indexer Q/K projection, TP=4.
    (4224, 2560): (Sm86TritonGemmSpec(1, 16, 16, 32, 128, 1, 4, 3),),
    # GDN fused QKVZ projection (unquantized), TP=2 M=17..32.
    (8192, 2560): (
        Sm86TritonGemmSpec(1, 16, 16, 64, 128, 1, 4, 3),
        Sm86TritonGemmSpec(17, 32, 32, 32, 128, 1, 2, 2),
    ),
    # GDN fused QKVZ projection (unquantized), TP=4.
    (4096, 2560): (Sm86TritonGemmSpec(1, 16, 16, 32, 128, 1, 4, 3),),
    # HC up projection (96 calls/step).
    (10240, 320): (Sm86TritonGemmSpec(1, 16, 16, 32, 64, 1, 2, 2),),
    # LM head, TP=2.
    (124160, 2560): (Sm86TritonGemmSpec(2, 16, 16, 32, 128, 1, 2, 3),),
    # LM head, TP=4.
    (62080, 2560): (Sm86TritonGemmSpec(1, 16, 16, 32, 64, 1, 2, 2),),
}

_SM86_ACTIVE_SHAPES: set[tuple[int, int]] = set()
_SM86_LOGGED_DISPATCH = False

if HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "N", "K", "KCHUNK"])
    def _sm86_splitk_dot_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        M,
        N,
        K,
        KCHUNK,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLITK: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        mask_m = rm < M
        mask_n = rn < N

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        k0 = pid_s * KCHUNK
        for k in range(k0, k0 + KCHUNK, BK):
            rk = k + tl.arange(0, BK)
            mask_k = rk < K
            xa = tl.load(
                x_ptr + rm[:, None].to(tl.int64) * K + rk[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            wa = tl.load(
                w_ptr + rn[:, None].to(tl.int64) * K + rk[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc += tl.dot(xa, tl.trans(wa))

        if SPLITK == 1:
            tl.store(
                out_ptr + rm[:, None].to(tl.int64) * N + rn[None, :],
                acc.to(out_ptr.dtype.element_ty),
                mask=mask_m[:, None] & mask_n[None, :],
            )
        else:
            base = (
                pid_s.to(tl.int64) * M * N
                + rm[:, None].to(tl.int64) * N
                + rn[None, :]
            )
            tl.store(
                out_ptr + base,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit(do_not_specialize=["M", "N"])
    def _sm86_splitk_reduce_kernel(
        part_ptr,
        out_ptr,
        M,
        N,
        SPLITK: tl.constexpr,
        BLOCK_ELEMS: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
        total = M * N
        mask = offs < total
        rs = tl.arange(0, SPLITK)
        vals = tl.load(
            part_ptr + rs[:, None].to(tl.int64) * total + offs[None, :],
            mask=mask[None, :],
            other=0.0,
        )
        summed = tl.sum(vals, axis=0)
        tl.store(out_ptr + offs, summed.to(out_ptr.dtype.element_ty), mask=mask)


def _get_sm_count(device_index: int | None = None) -> int:
    if not torch.cuda.is_available():
        return 0
    try:
        idx = torch.cuda.current_device() if device_index is None else device_index
        return int(torch.cuda.get_device_properties(idx).multi_processor_count)
    except Exception:
        return 0


def _sm86_triton_enabled() -> bool:
    return (
        HAS_TRITON
        and current_platform.is_cuda()
        and not envs.VLLM_BATCH_INVARIANT
        and bool(envs.VLLM_QWEN4_EXP_SM86_LOW_LATENCY_GEMM)
    )


def get_sm86_triton_plans(
    sm_count: int,
) -> dict[tuple[int, int], tuple[Sm86TritonGemmSpec, ...]]:
    """Return SM-count-tiered BF16 decode GEMM specs for sm_86."""
    if sm_count <= 0:
        return {}
    plans = dict(_SM86_SHARED_PLANS)
    if sm_count <= 68:
        plans.update(_SM86_SMALL_SM_EXTRA_PLANS)
    else:
        plans.update(_SM86_LARGE_SM_ONLY_PLANS)
    return plans


def select_sm86_triton_spec(
    n: int, k: int, m: int, sm_count: int
) -> Sm86TritonGemmSpec | None:
    """Return the verified sm_86 Triton GEMM spec for ``(n, k)`` and ``m``."""
    specs = get_sm86_triton_plans(sm_count).get((n, k))
    if not specs:
        return None
    for spec in specs:
        if spec.min_m <= m <= spec.max_m:
            return spec
    return None


def _sm86_launch(
    x: torch.Tensor, weight: torch.Tensor, spec: Sm86TritonGemmSpec
) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    kchunk = k // spec.splitk
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(m, spec.bm), triton.cdiv(n, spec.bn), spec.splitk)

    if spec.splitk == 1:
        _sm86_splitk_dot_kernel[grid](
            x,
            weight,
            out,
            m,
            n,
            k,
            kchunk,
            BM=spec.bm,
            BN=spec.bn,
            BK=spec.bk,
            SPLITK=1,
            num_warps=spec.num_warps,
            num_stages=spec.num_stages,
        )
        return out

    part = torch.empty((spec.splitk, m, n), device=x.device, dtype=torch.float32)
    _sm86_splitk_dot_kernel[grid](
        x,
        weight,
        part,
        m,
        n,
        k,
        kchunk,
        BM=spec.bm,
        BN=spec.bn,
        BK=spec.bk,
        SPLITK=spec.splitk,
        num_warps=spec.num_warps,
        num_stages=spec.num_stages,
    )
    r_grid = (triton.cdiv(m * n, _SM86_REDUCE_BLOCK_ELEMS),)
    _sm86_splitk_reduce_kernel[r_grid](
        part,
        out,
        m,
        n,
        SPLITK=spec.splitk,
        BLOCK_ELEMS=_SM86_REDUCE_BLOCK_ELEMS,
        num_warps=4,
        num_stages=1,
    )
    return out


def _qwen4_exp_sm86_low_latency_gemm(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    global _SM86_LOGGED_DISPATCH
    if (
        _sm86_triton_enabled()
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dim() == 2
        and weight.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and _is_packed_row_major(weight)
        and x.shape[1] == weight.shape[1]
    ):
        sm_count = _get_sm_count(x.device.index)
        m, k = x.shape
        n = weight.shape[0]
        spec = select_sm86_triton_spec(n, k, m, sm_count)
        if spec is not None and k % (spec.splitk * spec.bk) == 0:
            if not _SM86_LOGGED_DISPATCH:
                _SM86_LOGGED_DISPATCH = True
                logger.info(
                    "Qwen4Exp sm_86 Triton low_latency_gemm first dispatch: "
                    "M=%d N=%d K=%d splitk=%d bm=%d bn=%d bk=%d sm_count=%d",
                    m,
                    n,
                    k,
                    spec.splitk,
                    spec.bm,
                    spec.bn,
                    spec.bk,
                    sm_count,
                )
            return _sm86_launch(x, weight, spec)
    return torch.nn.functional.linear(x, weight)


def _qwen4_exp_sm86_low_latency_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen4_exp_sm86_low_latency_gemm",
    op_func=_qwen4_exp_sm86_low_latency_gemm,
    fake_impl=_qwen4_exp_sm86_low_latency_gemm_fake,
)


class _Qwen4ExpSm86LowLatencyApply:
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            bias is None
            and not envs.VLLM_BATCH_INVARIANT
            and bool(envs.VLLM_QWEN4_EXP_SM86_LOW_LATENCY_GEMM)
        ):
            return torch.ops.vllm.qwen4_exp_sm86_low_latency_gemm(x, layer.weight)
        return super().apply(layer, x, bias)  # type: ignore[misc]


class Qwen4ExpSm86LowLatencyLinearMethod(
    _Qwen4ExpSm86LowLatencyApply, UnquantizedLinearMethod
):
    pass


class Qwen4ExpSm86LowLatencyEmbeddingMethod(
    _Qwen4ExpSm86LowLatencyApply, UnquantizedEmbeddingMethod
):
    pass


def _enable_sm86_low_latency_gemm(module: nn.Module, dtype: torch.dtype) -> None:
    if dtype != torch.bfloat16 or not _sm86_triton_enabled():
        return
    sm_count = _get_sm_count()
    plans = get_sm86_triton_plans(sm_count)
    if not plans:
        return

    # MTP shares target_model.lm_head at load (eagle/utils.py), so leave
    # ParallelLMHead unwrapped whenever the plain BF16 draft-head kernel or
    # 4-card split is enabled.
    skip_lm_head = bool(envs.VLLM_MERLIN_DRAFT_HEAD_KERNEL) or bool(
        envs.VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD
    )
    wrapped = 0
    wrapped_shapes: set[tuple[int, int]] = set()
    for child in module.modules():
        is_linear = (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        )
        is_head = (
            not skip_lm_head
            and isinstance(child, ParallelLMHead)
            and type(child.quant_method) is UnquantizedEmbeddingMethod
        )
        if not (is_linear or is_head):
            continue
        weight = getattr(child, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        shape = (weight.shape[0], weight.shape[1])
        specs = plans.get(shape)
        if not specs or any(
            weight.shape[1] % (spec.splitk * spec.bk) != 0 for spec in specs
        ):
            continue
        if is_linear:
            child.quant_method = Qwen4ExpSm86LowLatencyLinearMethod()
        else:
            child.quant_method = Qwen4ExpSm86LowLatencyEmbeddingMethod()
        wrapped += 1
        wrapped_shapes.add(shape)
        _SM86_ACTIVE_SHAPES.add(shape)

    if wrapped:
        logger.info(
            "Qwen4Exp sm_86 Triton low_latency_gemm ACTIVE: wrapped=%d "
            "shapes=%s sm_count=%d",
            wrapped,
            sorted(wrapped_shapes),
            sm_count,
        )


def register_sm86_low_latency_gemm_shape(n: int, k: int) -> None:
    """Register an additional sm_86 shape for boot-time warmup & preload."""
    _SM86_ACTIVE_SHAPES.add((int(n), int(k)))


def warm_sm86_low_latency_gemm(
    device: torch.device | str | int | None = None,
) -> int:
    """Compile and preload active sm_86 Triton low-latency GEMM kernels."""
    cap = current_platform.get_device_capability()
    if (
        cap is None
        or cap.to_int() != 86
        or not _sm86_triton_enabled()
        or not _SM86_ACTIVE_SHAPES
    ):
        return 0

    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        return 0

    sm_count = _get_sm_count(dev.index)
    plans = get_sm86_triton_plans(sm_count)
    unique_specs: dict[tuple[int, int, int, int, int, int], Sm86TritonGemmSpec] = {}
    distinct_dots: set[tuple[int, int, int, int, int, int]] = set()
    distinct_reduces: set[int] = set()

    for n, k in sorted(_SM86_ACTIVE_SHAPES):
        specs = plans.get((n, k))
        if not specs:
            continue
        for spec in specs:
            if k % (spec.splitk * spec.bk) != 0:
                continue
            key = (
                spec.bm,
                spec.bn,
                spec.bk,
                spec.splitk,
                spec.num_warps,
                spec.num_stages,
            )
            unique_specs.setdefault(key, spec)
            distinct_dots.add(key)
            if spec.splitk > 1:
                distinct_reduces.add(spec.splitk)

    if not unique_specs:
        return 0

    warmed = 0
    with torch.inference_mode():
        # Both dot and reduce kernels mark M, N, K, KCHUNK non-specialized,
        # so tiny tile-sized scratch tensors compile the exact serving cubins
        # without allocating full shape buffers (e.g. a 606 MiB vocab shard).
        for spec in unique_specs.values():
            k_tiny = spec.bk * spec.splitk
            x_tiny = torch.zeros((spec.min_m, k_tiny), dtype=torch.bfloat16, device=dev)
            w_tiny = torch.zeros((spec.bn, k_tiny), dtype=torch.bfloat16, device=dev)
            _sm86_launch(x_tiny, w_tiny, spec)
            del x_tiny, w_tiny
            warmed += 1

    if warmed:
        torch.cuda.synchronize(dev)
        from vllm.merlin.triton_preload import preload_triton_kernels

        preload_triton_kernels(
            _sm86_splitk_dot_kernel,
            _sm86_splitk_reduce_kernel,
            label="Qwen4Exp sm_86 low_latency_gemm",
            expected=len(distinct_dots) + len(distinct_reduces),
        )
    return warmed
