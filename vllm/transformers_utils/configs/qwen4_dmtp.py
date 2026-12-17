# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config schema for ``qwen4_dmtp_draft`` dense DMTP drafter checkpoints."""

from transformers import Qwen3Config


class Qwen4DMTPDraftConfig(Qwen3Config):
    """Dense Qwen3-style DMTP draft config; avoids inheriting target HC/MoE defaults."""

    model_type = "qwen4_dmtp_draft"
