# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Which drafter may widen the common KV page of a hybrid target.

vLLM sizes the hybrid block for a drafter whose attention holds more KV per token than the target's (upstream #62800),
and every Mamba page is padded to that size. On Flash-Next with DFlash2 that doubles the page from 2 to 4 MiB. It isn't
needed there: all of that drafter's layers are sliding-window layers, and their block is fitted down to the target's page
(vllm/model_executor/layers/attention/attention.py)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig


def page_widening_drafter(vllm_config: "VllmConfig") -> "SpeculativeConfig | None":
    """The speculative config whose drafter the common page must hold; None without one, and for a sliding-window
    context-KV drafter (DFlash) on a Flash-Next family target, whose block fits the target's own page."""
    from vllm import flashnext_family

    spec = vllm_config.speculative_config
    draft = getattr(spec, "draft_model_config", None)
    if draft is None or not getattr(getattr(spec, "speculator_config", None), "projects_context_kv", False):
        return spec
    if not set(getattr(vllm_config.model_config, "architectures", None) or []) & set(flashnext_family.target_archs()):
        return spec
    kinds = getattr(draft.hf_text_config, "layer_types", None) or []
    return None if kinds and set(kinds) == {"sliding_attention"} else spec
