# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Quantization config for Mistral Large 5 / NemoChonk.

From upstream vLLM PR #75326 (``vllm/models/mistral/mistral_large5/
quant_config.py``). Merlin changes:

* registered through ``register_quantization_config`` (no edit to the
  upstream-owned quantization registry); ``config_remap`` imports this module
  before the quantization method is resolved;
* minimum capability 80: with ``mxfp8_linears=False`` (the only value the
  Merlin config adapter writes) the trunk is BF16 and the routed experts use
  ``Mxfp4MoEMethod``, whose oracle selects Marlin W4A16 on Ampere; below SM90
  the experts take ``NemoChonkMxfp4MarlinMoEMethod`` (non-gated Marlin prep,
  ``vllm.merlin.nemochonk.moe_method_sm86``). MXFP8 linears still need SM90+
  and are refused below that.
"""

from typing import Any

import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.platforms import current_platform

ML5_QUANT_METHOD = "mistral_large5"


@register_quantization_config(ML5_QUANT_METHOD)
class MistralLarge5QuantConfig(QuantizationConfig):
    """Packed MXFP4 routed experts, with the other linears in MXFP8 or BF16.

    Linears that checkpoints never quantize are built without a quant config.
    """

    def __init__(self, mxfp8_linears: bool) -> None:
        super().__init__()
        self.mxfp8_linears = mxfp8_linears
        if mxfp8_linears and not current_platform.has_device_capability(90):
            raise NotImplementedError(
                "MistralLarge5: MXFP8 linears need SM90+; Merlin serves the "
                "trunk in BF16 on Ampere (mxfp8_linears=False)"
            )

    @classmethod
    def get_name(cls) -> str:
        return ML5_QUANT_METHOD

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MistralLarge5QuantConfig":
        return cls(bool(config["mxfp8_linears"]))

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            sm8x = current_platform.is_cuda() and not (
                current_platform.has_device_capability(90)
            )
            if sm8x:
                # sm_8x: non-gated MXFP4 Marlin prep (the stock prep is gated).
                from vllm.merlin.nemochonk.moe_method_sm86 import (
                    NemoChonkMxfp4MarlinMoEMethod,
                )

                return NemoChonkMxfp4MarlinMoEMethod(layer.moe_config)
            return Mxfp4MoEMethod(layer.moe_config)
        if not self.mxfp8_linears:
            from vllm.merlin.nemochonk.w8a16_trunk import (
                maybe_get_w8a16_quant_method,
            )

            w8a16 = maybe_get_w8a16_quant_method(layer, prefix)
            if w8a16 is not None:
                return w8a16
        if isinstance(layer, LinearBase):
            if self.mxfp8_linears:
                from vllm.model_executor.layers.quantization.modelopt import (
                    build_linear_method,
                )

                return build_linear_method(self, "MXFP8", prefix)
            return UnquantizedLinearMethod()
        return None
