# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""0.33 configuration contract for the BF16, full-vocabulary Inkling2 draft."""

import torch


def validate_dspark_config(spec) -> None:
    draft = spec.draft_model_config
    hf = draft.hf_config
    target = spec.target_model_config
    text = target.hf_text_config
    if spec.method != "dspark":
        raise ValueError("Inkling2 MTP requires method='dspark'")
    if hf.draft_block_size != 8 or spec.num_speculative_tokens != 7:
        raise ValueError("Inkling2 DSpark requires explicit num_speculative_tokens=7")
    if draft.dtype != torch.bfloat16 or target.dtype != torch.bfloat16:
        raise ValueError("Inkling2 DSpark requires BF16 target and draft activations")
    if any(getattr(spec, name, None) is not None for name in (
        "quantization", "draft_lm_head_quant", "draft_lm_head_quantization",
    )) or draft.quantization is not None:
        raise ValueError("Inkling2 DSpark draft and shared LM head must stay BF16")
    if (hf.vocab_size != target.get_vocab_size()
            or getattr(hf, "draft_vocab_size", None) not in (None, hf.vocab_size)
            or getattr(spec, "dspark_draft_topk", None) is not None
            or getattr(hf, "dspark_draft_topk", None) is not None):
        raise ValueError("Inkling2 DSpark requires the full target vocabulary")
    if spec.rejection_sample_method != "standard":
        raise ValueError("Inkling2 DSpark requires exact standard rejection sampling")
    if spec.draft_sample_method not in ("probabilistic", "greedy"):
        raise ValueError("Unsupported Inkling2 DSpark draft sampling method")
    if spec.enable_adaptive_verification or spec.use_local_argmax_reduction:
        raise ValueError("Inkling2 DSpark requires fixed K and full-vocab logits")
    tp = spec.target_parallel_config.tensor_parallel_size
    if (spec.draft_parallel_config.tensor_parallel_size != tp
            or spec.target_parallel_config.pipeline_parallel_size != 1):
        raise ValueError("Inkling2 DSpark shares target shards: equal TP and PP=1")
    if hf.hidden_size != text.hidden_size:
        raise ValueError("Inkling2 DSpark target features must retain their full width")
    taps = hf.target_layer_ids
    if (len(taps) < 2
            or any(type(i) is not int or i < 0 for i in taps)
            or taps != sorted(set(taps))
            or taps[-1] != text.num_layer_visits):
        raise ValueError("Inkling2 DSpark taps must be ordered visits plus final norm")
    # Follow the declared checkpoint, never pad layers.
    from vllm.merlin.envs import read_registered

    layers = (3, 5) if read_registered("MERLIN_INKLING2_DRAFT") != "off" else (3,)
    if text.num_layer_visits == 48 and (
        len(taps) != 4 or hf.num_hidden_layers not in layers
    ):
        raise ValueError(f"Inkling2 Mini requires four taps and draft layers in {layers}")
