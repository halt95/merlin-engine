# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class Inkling2DSparkSpeculatorConfig(DSparkSpeculatorConfig):
    speculator_class = "vllm.models.inkling2.speculator.Inkling2DSparkSpeculator"

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        # Not `adapt_draft_model_config`: with an explicit method="dspark",
        # that hook runs on the generic DSpark config, not this one.
        super().apply_options(spec)

        from vllm.merlin.inkling2_dspark import validate_dspark_config

        validate_dspark_config(spec)
        # Upstream's rule (every platform) covers
        # the fork's sm_86/SM12x one: "auto" is BF16 for the BF16-only draft.
        # The target's clipped, unit-scale FP8 cache does not describe the
        # draft's unnormalized values. Keep the draft cache in BF16.
        if spec.kv_cache_dtype is None:
            spec.kv_cache_dtype = "auto"
        elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("Inkling2 DSpark requires BF16 draft KV")
