# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""CPU-only checks for the implemented Qwen variants; no final Qwen 4 defaults."""

def _flashnext_family():
    """The family-name table, loaded by path: this file is also run by path."""
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "_merlin_flashnext_family",
        pathlib.Path(__file__).resolve().parents[1] / "flashnext_family.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def value(config, key, default=None):
    return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def positive(config, key):
    n = value(config, key)
    if type(n) is not int or n <= 0:
        raise ValueError(f"{key} must be an explicit positive integer, got {n!r}")
    return n


def text_config(config):
    text = value(config, "text_config", config)
    if not isinstance(text, dict):
        raise ValueError("text_config must be an object")
    return text


ATTENTION_TYPES = ("full_attention", "indexed_attention", "qwen_sparse_attention")


def layer_types(config):
    text = text_config(config)
    layers = value(text, "layer_types")
    if not isinstance(layers, list) or len(layers) != positive(text, "num_hidden_layers"):
        raise ValueError("layer_types must explicitly describe every target layer")
    if any(k not in ("linear_attention", *ATTENTION_TYPES) for k in layers):
        raise ValueError(f"unimplemented layer_types: {layers!r}")
    return layers


def qsa_layer_names(config):
    text = text_config(config)
    layers = layer_types(config)
    if value(text, "indexer_n_heads") is None:
        return set()
    positive(text, "indexer_n_heads")
    archs = config.get("architectures") or []
    wrapped = "text_config" in config
    if len(archs) == 1 and archs[0].endswith("ForCausalLM"):
        wrapped = False
    prefix = "language_model.model" if wrapped else "model"
    return {f"{prefix}.layers.{i}.self_attn.attn"
            for i, kind in enumerate(layers) if kind in ATTENTION_TYPES}


def dense_mlp_kwargs(config, parallel, hc_sp=False):
    experts = value(config, "num_experts")
    if experts is None or (type(experts) is int and experts > 0):
        return None  # preserve the existing MoE constructor and all its validation
    if type(experts) is not int or experts != 0:
        raise ValueError("num_experts must be zero (dense) or a positive integer")
    if hc_sp or value(parallel, "use_sequence_parallel_moe", False) or value(parallel, "enable_expert_parallel", False):
        raise ValueError("dense Qwen4Exp requires EP and HC/MoE sequence parallelism off")
    if value(config, "hidden_act", "silu") != "silu":
        raise ValueError("the implemented dense Qwen MLP requires silu")
    return {"hidden_size": positive(config, "hidden_size"),
            "intermediate_size": positive(config, "intermediate_size"),
            "hidden_act": "silu"}


def check_prefill_lookahead(count, aligned):
    if aligned and count > 1:
        raise ValueError("multi-module MTP prefill lookahead with Mamba alignment is not supported")


def check_mtp_layer_types(config, allowed):
    nested = value(config, "mtp")
    count = value(config, "mtp_num_hidden_layers", value(config, "num_nextn_predict_layers", 1))  # qwen4-day1
    if value(nested, "num_hidden_layers", count) != count:
        raise ValueError("conflicting MTP module counts")
    for kinds in (value(config, "mtp_layer_types"), value(nested, "layer_types")):
        if kinds is None:
            continue
        if not isinstance(kinds, list) or len(kinds) != count or any(k not in allowed for k in kinds):
            raise ValueError(f"MTP layer types {kinds!r} do not match implemented types {allowed!r}")
        if any(k in ("indexed_attention", "qwen_sparse_attention") for k in kinds) and not value(config, "indexer_n_heads"):
            raise ValueError("indexed MTP attention requires a QSA indexer")


def canonical_config(raw, family):
    """Return a copy for an explicitly reviewed lineage, preserving unknown fields."""
    import copy

    cfg = copy.deepcopy(raw)
    text = text_config(cfg)
    layers = layer_types(cfg)
    if family not in ("qwen35", "qwen4exp"):
        raise ValueError("select qwen35 or qwen4exp after inspecting the release")
    for scope in (cfg, text, cfg.get("vision_config", {})):
        if scope.get("auto_map"):
            raise ValueError("remote-code configs need a reviewed model port")
    archs = cfg.get("architectures")
    if not isinstance(archs, list) or len(archs) != 1 or not archs[0].startswith(("Qwen3_5", "Qwen4")):
        raise ValueError("expected one explicitly reviewed Qwen architecture")
    for key in ("hidden_size", "vocab_size", "num_attention_heads", "num_key_value_heads",
                "head_dim", "max_position_embeddings"):
        positive(text, key)
    if text["num_attention_heads"] % text["num_key_value_heads"]:
        raise ValueError("attention heads must be divisible by KV heads")
    if "linear_attention" in layers:
        for key in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                    "linear_value_head_dim", "linear_conv_kernel_dim"):
            positive(text, key)
    counts = [
        value(scope, field)
        for scope in (cfg, text)
        for field in ("mtp_num_hidden_layers", "num_nextn_predict_layers")
    ]
    counts.append(value(text.get("mtp"), "num_hidden_layers"))
    declared = [n for n in counts if n is not None]
    if any(type(n) is not int or n < 0 for n in declared):
        raise ValueError("invalid MTP module count")
    if len(set(declared)) > 1:
        raise ValueError("conflicting MTP module counts")
    if declared:
        text["mtp_num_hidden_layers"] = declared[0]
        if declared[0] > 1:
            cfg["num_nextn_predict_layers"] = declared[0]
    if family == "qwen35":
        if any(k not in ("linear_attention", "full_attention") for k in layers) or any(
            text.get(k) for k in ("hc_count", "ple_layer_ids", "indexer_n_heads", "num_experts")
        ):
            raise ValueError("this checkpoint is not the dense Qwen3.5 lineage")
        positive(text, "intermediate_size")
        check_mtp_layer_types(text, ("full_attention",))
        root_type, text_type, cls = "qwen3_5", "qwen3_5_text", "Qwen3_5"
    else:
        positive(text, "hc_count")
        positive(text, "hc_lowrank")
        if text.get("output_gate_type", "sigmoid") != "sigmoid":
            raise ValueError("the implemented Qwen4Exp attention output gate is sigmoid")
        if text.get("num_experts") is None:
            raise ValueError("declare num_experts=0 for dense Qwen4Exp or a positive MoE count")
        dense_mlp_kwargs(text, {})
        text.setdefault("ple_layer_ids", [])
        if text["ple_layer_ids"]:
            if any(type(i) is not int or not 1 <= i <= len(layers) for i in text["ple_layer_ids"]):
                raise ValueError("PLE layer ids must be one-based target layer ids")
            for key in ("ple_conv_kernel_size", "ngram_size", "ngram_vocab_size_base",
                        "heads_per_ngram", "ple_embed_dim", "split_ngram_parts"):
                positive(text, key)
        if any(k in ("indexed_attention", "qwen_sparse_attention") for k in layers) and not text.get("indexer_n_heads"):
            raise ValueError("indexed target attention requires a QSA indexer")
        if text.get("indexer_n_heads") is not None:
            positive(text, "indexer_n_heads")
            budget = positive(text, "indexer_budget")
            ratio = positive(text, "indexer_compress_ratio")
            if budget % ratio or budget // ratio not in (512, 2048):
                raise ValueError("unimplemented QSA block top-k")
            if positive(text, "indexer_kv_heads") != 1:
                raise ValueError("unimplemented QSA indexer KV head count")
        check_mtp_layer_types(text, ATTENTION_TYPES)
        table = _flashnext_family()
        root_type, text_type = table.CANONICAL_MODEL_TYPES
        cls = table.CANONICAL_ARCH["causal_lm"].removesuffix("ForCausalLM")
    multimodal = "vision_config" in cfg
    cfg["architectures"] = [cls + ("ForConditionalGeneration" if multimodal else "ForCausalLM")]
    cfg["model_type"] = root_type if "text_config" in cfg else text_type
    if "text_config" in cfg:
        text["model_type"] = text_type
    return cfg
