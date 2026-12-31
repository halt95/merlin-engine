# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig


class DSpineSpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dspine.speculator.DSpineSpeculator"
    )
# The probe's config follows


# Acceptance probe, off by default
class DSpine2SpeculatorConfig(DSpineSpeculatorConfig):
    """Reads the target's KV and recurrent state; has no KV of its own."""

    speculator_class = "vllm.merlin.dspine2_speculator.DSpine2Speculator"
    projects_context_kv = False
    supports_watermarking = False

    @property
    def num_lookahead_tokens(self) -> int:
        return 0

    @property
    def num_prefill_lookahead_tokens(self) -> int:
        return 0

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        from vllm.merlin import dspine2_probe_config as probe
        from vllm.merlin.dspine2_spec import DSpine2Shape
        from vllm.merlin.envs import MERLIN_ENV

        if not MERLIN_ENV[probe.SWITCH]():
            raise ValueError(
                f"DSpine2 is an acceptance probe; set {probe.SWITCH}=1 to run it."
            )
        assert spec.draft_model_config is not None
        hf = spec.draft_model_config.hf_config
        probe.require(probe.checkpoint_problems(hf))
        tap = hf.dflash_config.setdefault("target_hidden_tap", "block_input")
        if tap != "block_input":
            probe.require([f"target_hidden_tap {tap!r}"])
        hf.eagle_aux_hidden_state_layer_ids = list(DSpine2Shape().aux_layers)

    def verify_engine(self, vllm_config: "VllmConfig") -> None:
        from vllm.merlin import dspine2_probe_config as probe

        probe.require(probe.engine_problems(vllm_config))
