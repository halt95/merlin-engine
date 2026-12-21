# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Is this model NemoChonk (Mistral Large 5)? Scopes the NemoChonk changes in shared code."""

ARCHS = ("MistralLarge5ForCausalLM", "MistralLarge5ForConditionalGeneration")
MODEL_TYPE = "mistral_large5"


def is_nemochonk(model_config) -> bool:
    """By architecture or model type, on the model's config or its text config."""
    for name in ("hf_config", "hf_text_config"):
        config = getattr(model_config, name, None)
        if getattr(config, "model_type", None) == MODEL_TYPE:
            return True
        if any(a in ARCHS for a in getattr(config, "architectures", None) or ()):
            return True
    return False
