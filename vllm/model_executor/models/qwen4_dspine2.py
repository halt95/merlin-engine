# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""DSpine2 draft model for Qwen4-35B-A3B (acceptance probe)."""

from vllm.config import VllmConfig
from vllm.merlin.dspine2_draft import DSpine2Draft
from vllm.merlin.dspine2_spec import DSpine2Shape
from vllm.v1.worker.gpu.spec_decode.dspine.config import DSpine2SpeculatorConfig


class Qwen4DSpine2DraftModel(DSpine2Draft):
    speculator_config_class = DSpine2SpeculatorConfig

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        del vllm_config, prefix  # The checkpoint's shape is fixed and checked.
        super().__init__(DSpine2Shape())
