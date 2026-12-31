# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The key under which one startup's multimodal budget is handed on."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from vllm.merlin.envs import read_registered

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def mm_budget_once() -> bool:
    """``MERLIN_MM_BUDGET_ONCE``, off by default: every process computes the budget
    and searches the longest video, as before."""
    return bool(read_registered("MERLIN_MM_BUDGET_ONCE"))


def mm_budget_cache_key(vllm_config: "VllmConfig") -> str:
    """Fingerprint of every config field ``MultiModalBudget`` reads, so numbers that
    were computed for another configuration are never served."""
    model_config = vllm_config.model_config
    scheduler_config = vllm_config.scheduler_config
    mm_config = model_config.get_multimodal_config()

    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(model_config, "architectures", None)
    if architectures is None and hf_config is not None:
        architectures = getattr(hf_config, "architectures", None)

    limit_per_prompt: dict[str, Any] = {}
    if mm_config is not None and getattr(mm_config, "limit_per_prompt", None):
        for modality, opts in sorted(mm_config.limit_per_prompt.items()):
            limit_per_prompt[modality] = {
                "count": getattr(opts, "count", None),
                "allow_embeds": getattr(opts, "allow_embeds", None),
                "num_frames": getattr(opts, "num_frames", None),
                "width": getattr(opts, "width", None),
                "height": getattr(opts, "height", None),
                "length": getattr(opts, "length", None),
            }

    payload = {
        "model": getattr(model_config, "model", None),
        "max_model_len": getattr(model_config, "max_model_len", None),
        "runner_type": getattr(model_config, "runner_type", None),
        "architectures": list(architectures) if architectures else None,
        "max_num_seqs": getattr(scheduler_config, "max_num_seqs", None),
        "max_num_batched_tokens": getattr(
            scheduler_config, "max_num_batched_tokens", None
        ),
        "max_num_encoder_input_tokens": getattr(
            scheduler_config, "max_num_encoder_input_tokens", None
        ),
        "encoder_cache_size": getattr(scheduler_config, "encoder_cache_size", None),
        "enable_chunked_prefill": getattr(
            scheduler_config, "enable_chunked_prefill", None
        ),
        "disable_chunked_mm_input": getattr(
            scheduler_config, "disable_chunked_mm_input", None
        ),
        "mm": None
        if mm_config is None
        else {
            "language_model_only": getattr(mm_config, "language_model_only", None),
            "enable_mm_embeds": getattr(mm_config, "enable_mm_embeds", None),
            "limit_per_prompt": limit_per_prompt,
            "mm_processor_kwargs": getattr(mm_config, "mm_processor_kwargs", None),
            "media_io_kwargs": getattr(mm_config, "media_io_kwargs", None),
            "video_pruning_rate": getattr(mm_config, "video_pruning_rate", None),
            "video_pruning_method": getattr(mm_config, "video_pruning_method", None),
        },
    }
    return json.dumps(payload, sort_keys=True, default=repr)
