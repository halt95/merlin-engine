# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""What the DSpine2 acceptance probe accepts; everything else is refused by name.

The checkpoint table follows `DSpine2SpeculatorConfig` in vLLM pull request
#76908 (by lcz479)."""

from __future__ import annotations

from typing import Any

from vllm.merlin.dspine2_spec import DSpine2Shape

SWITCH = "MERLIN_QWEN4_DSPINE2_PROBE"
ARCHITECTURE = "Qwen4DSpine2DraftModel"
_SHAPE = DSpine2Shape()
_LAYERS = {
    # Numbered after the block; the tap reads the next layer's attention input.
    "target_layer_ids": tuple(i - 1 for i in _SHAPE.feature_layers),
    "qsa_target_layers": _SHAPE.qsa_layers,
    "gdn_layer_map": _SHAPE.gdn_layer_map,
    "gdn_modes": _SHAPE.gdn_modes,
}
_TOP = {
    "block_size": 8,
    "num_proposals": 7,
    "num_hidden_layers": 5,
    "hidden_size": _SHAPE.hidden_size,
    "vocab_size": _SHAPE.vocab_size,
}
_FIXED = {
    "version": 2,
    "block_size": 8,
    "num_proposals": 7,
    "qsa_head_dim": 256,
    "qsa_rotary_dim": 64,
    "qsa_num_heads": 16,
    "qsa_num_kv_heads": 2,
    "qsa_use_qo_adapter": True,
    "lexval_layers": [],
    "use_sublayer_conv": True,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "aux_fusion_rank": 512,
    "ctx_slot_rank": 512,
    "enable_clsm_gdn": True,
    "gdn_use_conv_silu": True,
    "clsm_use_sink_gate": True,
    "enable_qsp_bridge": True,
    "qsp_core_k": 8192,
    "qsp_num_clusters": 1024,
    "qsp_cluster_cap": 256,
    "qsp_top_clusters": 2,
    "qsp_translator_rank": 384,
    "qsp_spine_dim": 512,
    "qsp_num_heads": 8,
    "qsp_enable_dynamic_clusters": True,
    "qsp_enable_query_steer": True,
    "qsp_enable_tail_innovation": True,
    "tail_mode": "causal_dual",
    "tail_intermediate_size": 2048,
    "tail_num_heads": 16,
    "k_sel": _SHAPE.k_sel,
    "w_loc": _SHAPE.w_loc,
    "pass1_topk_cand": _SHAPE.pass1_topk,
}


def is_dspine2(hf: Any) -> bool:
    names = getattr(hf, "architectures", None) or ()
    return ARCHITECTURE in names or isinstance(getattr(hf, "dspine2_config", None), dict)


def checkpoint_problems(hf: Any) -> list[str]:
    """Settings of a published b8 checkpoint that the draft maths doesn't cover."""
    raw = getattr(hf, "dspine2_config", None)
    if not isinstance(raw, dict):
        return ["dspine2_config is missing"]
    out = []
    for key, want in _LAYERS.items():
        have = raw.get(key)
        if not isinstance(have, (list, tuple)) or tuple(have) != want:
            out.append(f"dspine2_config.{key} is {have!r}, not {list(want)!r}")
    for key, want in _FIXED.items():
        have = raw.get(key, want)
        if have != want or isinstance(have, bool) != isinstance(want, bool):
            out.append(f"dspine2_config.{key} is {have!r}, not {want!r}")
    for key, want in _TOP.items():
        have = getattr(hf, key, want)
        if have != want:
            out.append(f"{key} is {have!r}, not {want!r}")
    if getattr(hf, "has_embed_tokens", None) is not False:
        out.append("has_embed_tokens is not false (the target's table is used)")
    return out


def engine_problems(config: Any) -> list[str]:
    """Engine settings under which the probe would read wrong or missing state."""
    spec, parallel = config.speculative_config, config.parallel_config
    cache, target = config.cache_config, config.model_config.hf_text_config
    draft = spec.draft_model_config
    transfer = getattr(config, "kv_transfer_config", None)
    attention = getattr(config, "attention_config", None)
    layers = getattr(target, "num_hidden_layers", None)
    checks = {
        f"num_speculative_tokens {spec.num_speculative_tokens} (needs 7)": (
            spec.num_speculative_tokens != 7
        ),
        "a target other than 40-layer Qwen4": layers != 40
        or not str(getattr(target, "model_type", "")).startswith("qwen4"),
        "pipeline parallel": parallel.pipeline_parallel_size != 1,
        "data parallel": parallel.data_parallel_size != 1,
        "context parallel": parallel.decode_context_parallel_size != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1,
        f"tensor parallel {parallel.tensor_parallel_size} (needs 1 or 2)": (
            parallel.tensor_parallel_size not in (1, 2)
        ),
        "a draft tensor-parallel size other than the target's": (
            spec.draft_tensor_parallel_size != parallel.tensor_parallel_size
        ),
        "prefix caching (set enable_prefix_caching to false)": (
            cache.enable_prefix_caching
        ),
        "a RAM or disk KV tier": bool(getattr(cache, "kv_offloading_size", None)),
        "KV transfer (connector, or split prefill and decode)": transfer is not None
        and getattr(transfer, "kv_connector", True) is not None,
        "asynchronous scheduling (set async_scheduling to false)": (
            config.scheduler_config.async_scheduling is not False
        ),
        "graphs (set enforce_eager to true)": not config.model_config.enforce_eager,
        "HiSparse": getattr(attention, "hisparse_config", None) is not None,
        "LoRA": getattr(config, "lora_config", None) is not None,
        "adaptive verification": spec.enable_adaptive_verification,
        "early draft exit": bool(getattr(spec, "draft_early_exit", None)),
        "a dynamic number of drafts": spec.uses_dynamic_speculative_decoding(),
        "sampled drafts": spec.draft_sample_method != "greedy",
        "a rejection method other than standard": (
            spec.rejection_sample_method != "standard"
        ),
        "a quantised draft head": (
            getattr(spec, "draft_lm_head_quantization", None) is not None
        ),
        "a quantised drafter": bool(getattr(draft, "quantization", None)),
        "a drafter type other than BF16": str(draft.dtype) != "torch.bfloat16",
    }
    return [name for name, refused in checks.items() if refused]


def require(problems: list[str]) -> None:
    if problems:
        raise ValueError("The DSpine2 probe does not support: " + "; ".join(problems))
