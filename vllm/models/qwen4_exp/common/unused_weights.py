# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Conservative checkpoint-shard filter for Qwen4Exp target models (A4).

Covers Flash-Next, Swift 1.5, Huihui, and Qwen4 (`Qwen4ExpForCausalLM` and
`Qwen4ExpForConditionalGeneration`).

Only returns ``True`` for checkpoint tensor names that are structurally
provably unowned by this constructed model instance (other PP stages, unowned
vision tower, unowned ``lm_head`` / ``embed_tokens`` / ``hyper_connection_mixer``,
MTP weights on the target, non-PLE weights on the PLE offload process, and
PLE table shards that live in the offload process or in ``--ple-store disk``
file maps). Any unrecognized or ambiguous weight name returns ``False`` so it
is never skipped.
"""

from __future__ import annotations

from torch import nn

from vllm.merlin.skipped_shards import skip_unused_shards
from vllm.model_executor.layers.ple_offload_layer import (
    PleOffloadLayer,
    is_offload_process,
)
from vllm.model_executor.models.utils import PPMissingLayer, StageMissingLayer


def _offload_entries(model: nn.Module) -> tuple[tuple[str, bool], ...]:
    """Return ``((prefix, is_disk_store), ...)`` for every PleOffloadLayer."""
    cached = getattr(model, "_cached_ple_offload_filter_entries", None)
    if cached is not None:
        return cached
    entries = tuple(
        (f"{name}.", "_ple_file_table" in module.__dict__)
        for name, module in model.named_modules()
        if isinstance(module, PleOffloadLayer)
    )
    model._cached_ple_offload_filter_entries = entries  # type: ignore[attr-defined]
    return entries


def is_unused_qwen4_target_weight(model: nn.Module, name: str) -> bool:
    """Return True iff *name* is provably unused by this Qwen4Exp target rank."""
    if not skip_unused_shards():
        return False
    mapper = getattr(model, "hf_to_vllm_mapper", None)

    # PLE offload worker builds a meta discovery model (TP1/PP1) and reads only
    # PleOffloadLayer subtrees; everything else is ignored by offload_only_iter.
    if is_offload_process():
        entries = _offload_entries(model)
        if not entries:
            return False
        mapped = name
        if mapper is not None:
            mapped_list = mapper.apply_list([name])
            if not mapped_list:
                return True
            mapped = mapped_list[0]
        for prefix, is_disk_store in entries:
            if mapped.startswith(prefix):
                if is_disk_store:
                    rel = mapped[len(prefix) :]
                    # PleFileTable already opened and validated every shard_*
                    # file at construction; load_weights drops shard_* and
                    # loads only the small non-shard buffers and FP8 scale.
                    return rel.startswith("ngram_embedding.shard_")
                return False
        return True

    # Target models drop all MTP weights in load_weights (orig_to_new_substr).
    if "mtp." in name:
        return True

    mapped = name
    if mapper is not None:
        mapped_list = mapper.apply_list([name])
        if not mapped_list:
            return True
        mapped = mapped_list[0]

    # Multimodal wrapper (Qwen4ExpForConditionalGeneration) vs bare CausalLM.
    if hasattr(model, "language_model"):
        if mapped.startswith("visual."):
            return isinstance(
                getattr(model, "visual", None),
                (PPMissingLayer, StageMissingLayer),
            )
        if mapped.startswith("marker_embed_tokens."):
            return getattr(model, "marker_embed_tokens", None) is None
        if not mapped.startswith("language_model."):
            return False
        lm_name = mapped[len("language_model.") :]
        lm = model.language_model
    else:
        lm_name = mapped
        lm = model

    inner = lm.model

    if lm_name.startswith("lm_head."):
        return isinstance(lm.lm_head, PPMissingLayer)

    if lm_name.startswith("model.embed_tokens."):
        if getattr(lm.config, "tie_word_embeddings", False) and not isinstance(
            lm.lm_head, PPMissingLayer
        ):
            return False
        return isinstance(inner.embed_tokens, PPMissingLayer)

    if lm_name.startswith("model.hyper_connection_mixer."):
        if inner.hyper_connection_mixer is None:
            return True
        return lm_name.startswith("model.hyper_connection_mixer.block_inject_weight")

    if lm_name.startswith("model.layers."):
        rest = lm_name[len("model.layers.") :]
        idx_str, sep, sub = rest.partition(".")
        if not sep or not idx_str.isdigit():
            return False
        layer_idx = int(idx_str)
        if not (inner.start_layer <= layer_idx < inner.end_layer):
            return True
        layer = inner.layers[layer_idx]
        if isinstance(layer, PPMissingLayer):
            return True
        if sub.startswith("ple.ple_embedding."):
            ple = getattr(layer, "ple", None)
            ple_emb = getattr(ple, "ple_embedding", None)
            if isinstance(ple_emb, PleOffloadLayer):
                ple_sub = sub[len("ple.ple_embedding.") :]
                # Keep ngram_embedding.weight_scale on GPU workers for FP8 PLE;
                # skip only the table rows/shards owned by PleOffloadWorker.
                if ple_sub.startswith("ngram_embedding.shard_") or (
                    ple_sub == "ngram_embedding.weight"
                ):
                    return True
        return False

    # Unknown name: never skip.
    return False
