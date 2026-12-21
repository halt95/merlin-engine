# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk routed experts on sm_8x: MXFP4 Marlin W4A16, non-gated.

`Mxfp4MoEMethod` with the backend pinned to Marlin and its weight prep
replaced by `prepare_mxfp4_experts_for_marlin_sm86`, which takes the w13 shard
count (1 here: NemoChonk's experts are non-gated, w1 [E, N, K/2]), where
Merlin's `prepare_moe_mxfp4_layer_for_marlin` assumes gated experts
(`N = w13.shape[1] // 2`). The clamped squared ReLU runs through
`apply_moe_activation` (`CLAMPED_RELU2_NO_MUL`, one Triton pass on CUDA).
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.utils import replace_parameter

logger = init_logger(__name__)


class NemoChonkMxfp4MarlinMoEMethod(Mxfp4MoEMethod):
    """Packed MXFP4 NemoChonk experts on Marlin (sm_8x)."""

    def __init__(self, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        if self.mxfp4_backend != Mxfp4MoeBackend.MARLIN:
            raise NotImplementedError(
                "NemoChonk MXFP4 experts on sm_8x need the Marlin MoE backend, "
                f"the oracle chose {self.mxfp4_backend}; leave moe_backend auto "
                "or set it to marlin"
            )
        if moe.has_bias:
            raise NotImplementedError("NemoChonk sm_8x experts carry no bias")
        logger.info_once(
            "NemoChonk routed experts on sm_8x: MXFP4 Marlin W4A16, %d w13 "
            "shard(s), activation %s (CuTe-DSL / Humming MXFP4xMXFP8 bypassed)",
            moe.w13_num_shards,
            moe.activation.value,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.merlin.nemochonk.moe_mxfp4_marlin_sm86 import (
            prepare_mxfp4_experts_for_marlin_sm86,
        )

        w13, w2, w13_scale, w2_scale = prepare_mxfp4_experts_for_marlin_sm86(
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            w13_shards=self.moe.w13_num_shards,
            params_dtype=layer.params_dtype,
        )
        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, "w13_weight_scale", w13_scale)
        replace_parameter(layer, "w2_weight_scale", w2_scale)
        self._build_moe_kernel(layer)
