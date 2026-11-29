# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.merlin.inkling2_sm86 import is_sm86_path
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


# 0.33 owns generic DSpark setup in SpeculativeConfig, without the 0.34 plugin
# base. Its upstream adaptation does nothing for a self-contained Inkling2 draft.
class Inkling2DSparkSpeculatorConfig:
    speculator_class = "vllm.models.inkling2.speculator.Inkling2DSparkSpeculator"

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:

        from vllm.merlin.inkling2_dspark import validate_dspark_config

        validate_dspark_config(spec)

        if is_sm86_path() or current_platform.is_device_capability_family(120):
            # The target's clipped, unit-scale FP8 cache does not describe the
            # draft's unnormalized values. Keep the draft cache in BF16.
            if spec.kv_cache_dtype is None:
                spec.kv_cache_dtype = "bfloat16"
            elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
                raise ValueError("Inkling2 DSpark on this path requires BF16 draft KV")
