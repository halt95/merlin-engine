# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""params.json -> HF config for Mistral Large 5 / NemoChonk (Merlin).

Ported from Mistral's Mistral5-NemoChonk-Preview tree (Apache-2.0, commit
16916ca8d8, ``vllm/transformers_utils/configs/mistral.py``):
``MistralLarge5Config``, ``_expand_ml5_layer_pattern``,
``_remap_mistral_large5_args`` and ``get_mistral_large_5_mtp_config`` are
verbatim. Cross-checked against upstream vLLM PR #75326 (same functions).

Kept out of the upstream-owned ``vllm/transformers_utils/configs/mistral.py``,
which only calls ``adapt_ml5_config_dict`` (one hook).

Merlin adaptations:

* Quantization: the checkpoint stores the trunk linears in BF16 next to MXFP8
  fake-quant ``qscale_weight`` tensors, and the routed experts as packed MXFP4.
  Ampere has no MXFP8, so the trunk is served in BF16 (the stored weights) and
  the experts through ``MistralLarge5QuantConfig`` -> ``Mxfp4MoEMethod``, whose
  oracle picks Marlin W4A16 (``use_mxfp4_w4a16``) on sm_86. The fork's
  ModelOpt MXFP8 / CuTe-DSL configs (Hopper/Blackwell only) are not used.
* FP8 KV on every layer, the draft included: the MTP config is forced to
  ``dsa_fp8_kv_cache=True`` (the release ships its draft KV in BF16).
* Vision: when params.json carries a Pixtral-style encoder (``vision_encoder``
  or ``multimodal.vision_encoder_args``), the config is wrapped as a ``pixtral``
  config for ``MistralLarge5ForConditionalGeneration`` (the fork's ML5 branch of
  ``_remap_mistral_vision_args``, ported as ``_remap_ml5_vision_args``). The
  tower is BF16 and stays resident (``merlin_verify``).
"""

import copy
from typing import Any

import torch
from transformers import PreTrainedConfig

from vllm.logger import init_logger
from vllm.models.mistral.common.layer_pattern import parse_hybrid_layer_pattern

logger = init_logger(__name__)

ML5_QUANT_METHOD = "mistral_large5"


class MistralLarge5Config(PreTrainedConfig):
    """PreTrainedConfig subclass for Mistral Large 5 with per-layer MoE lookup.

    ML5 interleaves dense, no-FFN, and MoE blocks across the trunk, so
    `first_k_dense_replace` alone cannot identify which layers are MoE for
    `ModelConfig.get_total_num_moe_layers` / EPLB accounting.
    """

    model_type = "mistral_large5"

    def is_moe_layer(self, layer_idx: int) -> bool:
        ffn_types = getattr(self, "ffn_layer_types", None)
        if ffn_types is not None and 0 <= layer_idx < len(ffn_types):
            return ffn_types[layer_idx] == "moe"
        return False


def _expand_ml5_layer_pattern(values: list[str], target_len: int) -> list[str]:
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand pattern of length {len(values)} to {target_len}")


def _remap_mistral_large5_args(config: dict[str, Any]) -> dict[str, Any]:
    """Map Mistral Large 5 params.json fields into vLLM-native config fields."""
    # Consolidated ML5 checkpoints store BF16 weights alongside FP32 scales and
    # router biases, causing generic safetensors dtype inference to pick FP32.
    if config.get("dtype") in (torch.float32, "float32"):
        config["dtype"] = "bfloat16"

    # ML5 params.json states its context as `max_seq_len` and has no
    # `max_position_embeddings`, which the generic remap defaults to 128000:
    # serving the checkpoint's length then needs VLLM_ALLOW_LONG_MAX_MODEL_LEN.
    config["max_position_embeddings"] = max(
        config.get("max_position_embeddings") or 0,
        config.get("max_seq_len") or 128_000,
    )

    gdp = config.pop("gdp")
    wide_residual = config.pop("residual")["wide_residual"]
    moe = config.pop("moe")

    for name, value, required in (
        ("layer_naming_convention", config.pop("layer_naming_convention"), "megatron"),
        ("ffn_type", config.pop("ffn_type"), "squared_relu"),
        ("nope", config.get("nope"), "nope"),
        ("moe.shortcut_moe_pos1", moe.pop("shortcut_moe_pos1"), True),
        ("moe.expert_latent_rms_norm", moe.pop("expert_latent_rms_norm"), True),
    ):
        if value != required:
            raise ValueError(
                f"MistralLarge5 expects {name}={required!r}, got {value!r}."
            )

    config["hidden_act"] = "clamped_relu2"
    config["activation_tanh_clamp_scale"] = float(
        config.pop("squared_relu_tanh_clamp_scale")
    )

    pattern = config["hybrid_layer_pattern"]
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    if len(pattern) != config["num_hidden_layers"]:
        raise ValueError(
            f"hybrid_layer_pattern={pattern!r} has {len(pattern)} sublayers, "
            f"but n_layers={config['num_hidden_layers']}."
        )
    config["num_hidden_layers"] = len(layer_types)
    config["layer_types"] = layer_types
    config["ffn_layer_types"] = ffn_layer_types
    config["first_k_dense_replace"] = next(
        (idx for idx, ffn in enumerate(ffn_layer_types) if ffn == "moe"),
        len(ffn_layer_types),
    )

    # GDP linear attention
    decay = gdp.get("decay") or {
        "activation": "softplus",
        "lower_bound": gdp.get("decay_lower_bound"),
    }
    if (
        gdp["n_v_heads"] != gdp["n_qk_heads"]
        or gdp["output_gate"] != "mamba2"
        or decay["activation"] != "softplus"
    ):
        raise ValueError(
            "MistralLarge5 GDP requires n_qk_heads == n_v_heads, "
            f"output_gate='mamba2', and softplus decay, got {gdp}."
        )
    config["linear_attention_type"] = "gdp"
    config["linear_num_key_heads"] = gdp["n_qk_heads"]
    config["linear_num_value_heads"] = gdp["n_v_heads"]
    config["linear_key_head_dim"] = gdp["qk_head_dim"]
    config["linear_value_head_dim"] = gdp["v_head_dim"]
    config["linear_conv_kernel_dim"] = gdp["conv_kernel_size"]
    config["linear_num_householder"] = gdp["num_householder"]
    config["linear_decay_lower_bound"] = decay["lower_bound"]

    # Wide residual
    config["num_residual_streams"] = wide_residual["num_residuals"]
    config["wide_residual_max_forget"] = float(wide_residual["retention"]["max_forget"])

    # Latent shortcut MoE
    config["n_routed_experts"] = moe["num_experts"]
    config["num_experts_per_tok"] = moe["num_experts_per_tok"]
    config["moe_intermediate_size"] = moe["expert_hidden_dim"]
    config["moe_latent_size"] = moe["expert_latent_dim"]
    config["n_shared_experts"] = moe.get("num_shared_experts", 1)
    config["routed_scaling_factor"] = float(moe.get("routed_scale", 1.0))
    config["n_group"] = moe.get("num_expert_groups", 1)
    config["topk_group"] = moe.get("num_expert_groups_per_tok", 1)
    config["use_load_balancing_bias"] = bool(moe.get("use_load_balancing_bias", True))
    config["router_bias_space"] = moe.get("router_bias_space", "score")
    renorm_strategy = moe.get("renorm_strategy", "NORMALIZED_SIGMOID")
    config["scoring_func"] = (
        "sigmoid" if renorm_strategy == "NORMALIZED_SIGMOID" else "softmax"
    )
    config["norm_topk_prob"] = renorm_strategy in (
        "NORMALIZED_SIGMOID",
        "WEIGHTS",
    )

    # DSA sparse MQA & indexer
    dsa = config.pop("dsa", None)
    if dsa and dsa.get("topk"):
        config["index_topk"] = int(dsa["topk"])
        config["index_n_heads"] = int(dsa["n_heads"])
        config["index_head_dim"] = int(dsa["head_dim"])
        config["indexer_norm_eps"] = float(dsa.get("norm_eps", 1e-6))
        config["dsa_fp8_indexer"] = bool(dsa.get("fp8_indexer", True))
        config["dsa_fp8_kv_cache"] = bool(dsa.get("fp8_kv_cache", False))
        config["dsa_fp8_kv_cache_scale_floor"] = float(
            dsa.get("fp8_kv_cache_scale_floor") or 0.0
        )
        config["dsa_fp8_indexer_k_amax_floor"] = float(
            dsa.get("fp8_indexer_k_amax_floor") or 0.0
        )
        config["dsa_fp8_indexer_q_amax_floor"] = float(
            dsa.get("fp8_indexer_q_amax_floor") or 0.0
        )
        config["indexer_ssmax_scaling"] = bool(dsa.get("ssmax_scaling", False))
        config["index_kv_dtype"] = "fp8" if config["dsa_fp8_indexer"] else "bf16"
        sharing_str = dsa.get("sharing")
        if sharing_str is not None:
            sublayer_sharing = _expand_ml5_layer_pattern(
                sharing_str.split(","), len(pattern)
            )
            block_sharing = [
                mode
                for mode, ch in zip(sublayer_sharing, pattern, strict=True)
                if ch in "M*"
            ]
            config["index_topk_pattern"] = [
                {"full": "F", "shared": "S", "off": "D"}[mode] for mode in block_sharing
            ]
        else:
            config["index_topk_pattern"] = [
                "F" if lt == "full_attention" else "D" for lt in layer_types
            ]

    if config.pop("unemb_logits_in_fp32", False):
        config["head_dtype"] = "float32"

    mtp = config.pop("mtp", None)
    if isinstance(mtp, dict) and mtp:
        if mtp.get("index_share_for_mtp_iteration", False):
            raise NotImplementedError(
                "Mistral Large 5 MTP does not support index_share_for_mtp_iteration"
            )
        config["mtp_config"] = mtp
    config["model_type"] = "mistral_large5"
    return config


def get_mistral_large_5_mtp_config(text_config: Any) -> Any:
    """Build the draft HF config for a Mistral Large 5 sequential MTP head."""
    mtp = getattr(text_config, "mtp_config", None) or {}
    if not mtp or mtp.get("dspark") is not None:
        raise ValueError(
            "Mistral Large 5 MTP requires a sequential `mtp` block in params.json"
        )
    norm_strategy = str(mtp.get("norm_strategy", "eagle"))
    if norm_strategy not in ("eagle", "megatron"):
        raise NotImplementedError(
            f"Mistral Large 5 MTP does not support norm_strategy={norm_strategy!r}"
        )
    n_layers = int(mtp["n_layers"])
    depth = int(mtp["depth"])
    is_moe = bool(mtp.get("is_moe", False))

    config = copy.deepcopy(text_config)
    del config.mtp_config

    for inherited_field in (
        "hybrid_layer_pattern",
        "residual_max_forget",
        "index_topk",
        "index_n_heads",
        "index_head_dim",
        "index_kv_dtype",
        "index_topk_pattern",
        "indexer_norm_eps",
        "dsa_fp8_indexer",
        "dsa_fp8_indexer_k_amax_floor",
        "dsa_fp8_indexer_q_amax_floor",
        "indexer_ssmax_scaling",
    ):
        if hasattr(config, inherited_field):
            delattr(config, inherited_field)

    updates: dict[str, Any] = {
        "model_type": "mistral_large5_mtp",
        "architectures": ["MistralLarge5MTP"],
        "num_hidden_layers": n_layers,
        # MistralLarge5MTP is a single shared sequential MTP module repeated
        # num_speculative_tokens times; n_predict=1 keeps vLLM on the single-
        # module sequential MTP path instead of MultiModuleMTPSpeculator.
        "n_predict": 1,
        "mtp_depth": depth,
        "layer_types": ["full_attention"] * n_layers,
        "ffn_layer_types": ["moe" if is_moe else "dense"] * n_layers,
        "num_residual_streams": 1,
        "latent_moe_shortcut": bool(mtp.get("shortcut_moe", False)),
        "mtp_norm_strategy": norm_strategy,
    }

    dsa = mtp.get("dsa")
    if isinstance(dsa, dict) and dsa.get("topk"):
        if dsa.get("sharing") is not None:
            raise ValueError(
                "Invalid mtp.dsa draft config: mtp.dsa.sharing is not supported"
            )
        fp8_indexer = bool(dsa.get("fp8_indexer", True))
        updates.update(
            {
                "index_topk": int(dsa["topk"]),
                "index_n_heads": int(dsa["n_heads"]),
                "index_head_dim": int(dsa["head_dim"]),
                "indexer_norm_eps": float(dsa.get("norm_eps", 1e-6)),
                "dsa_fp8_indexer": fp8_indexer,
                "dsa_fp8_indexer_k_amax_floor": float(
                    dsa.get("fp8_indexer_k_amax_floor") or 0.0
                ),
                "dsa_fp8_indexer_q_amax_floor": float(
                    dsa.get("fp8_indexer_q_amax_floor") or 0.0
                ),
                "indexer_ssmax_scaling": bool(dsa.get("ssmax_scaling", False)),
                "index_kv_dtype": "fp8" if fp8_indexer else "bf16",
                "index_topk_pattern": ["F"] * n_layers,
            }
        )
        if "fp8_kv_cache" in dsa:
            updates["dsa_fp8_kv_cache"] = bool(dsa["fp8_kv_cache"])
        if "fp8_kv_cache_scale_floor" in dsa:
            updates["dsa_fp8_kv_cache_scale_floor"] = float(
                dsa["fp8_kv_cache_scale_floor"] or 0.0
            )
    else:
        for dsa_kv_field in ("dsa_fp8_kv_cache", "dsa_fp8_kv_cache_scale_floor"):
            if hasattr(config, dsa_kv_field):
                delattr(config, dsa_kv_field)

    config.update(updates)
    return config


def is_ml5_params(config_dict: dict[str, Any]) -> bool:
    """Mistral Large 5 family params.json: a hybrid pattern with GDP layers."""
    return bool(config_dict.get("hybrid_layer_pattern")) and bool(
        config_dict.get("gdp")
    )


def _ml5_quantization_config(config: dict[str, Any]) -> None:
    """Replace the params.json ``quantization`` block with Merlin's sm_86 plan.

    The trunk is BF16 on disk (MXFP8 is a fake-quant scale beside it) and is
    served in BF16; packed MXFP4 routed experts go to Marlin W4A16.
    """
    quantization = config.pop("quantization", None) or {}
    packed = bool((config.get("converted") or {}).get("PackMxfp4RoutedExperts"))
    if quantization:
        fmt = (
            quantization.get("qformat_weight"),
            quantization.get("qscheme_weight"),
            quantization.get("block_size_out"),
            quantization.get("block_size_in"),
        )
        if fmt != ("fp8_e4m3", "BLOCK", 1, 32):
            raise NotImplementedError(
                f"NemoChonk: unsupported trunk quantization {quantization!r}; "
                "only the MXFP8 fake-quant trunk (BF16 weights + qscale_weight) is "
                "ported"
            )
    if not packed:
        raise NotImplementedError(
            "NemoChonk: only checkpoints with packed MXFP4 routed experts "
            "(converted.PackMxfp4RoutedExperts) are ported"
        )
    config["quantization_config"] = {
        "quant_method": ML5_QUANT_METHOD,
        "mxfp8_linears": False,
    }


def adapt_ml5_config_dict(
    config_dict: dict[str, Any], defaults: dict[str, Any]
) -> PreTrainedConfig:
    """``adapt_config_dict`` for the Mistral Large 5 family (text + vision)."""
    # Registers the "mistral_large5" quantization method and the verify hook
    # before the engine config resolves them (main process).
    import vllm.models.mistral.mistral_large5.quant_config  # noqa: F401
    from vllm.models.mistral.mistral_large5 import merlin_verify

    merlin_verify.register()
    _ml5_quantization_config(config_dict)
    if config_dict.get("qk_nope_head_dim"):
        raise NotImplementedError("NemoChonk: MLA attention is not ported")
    config_dict = _remap_mistral_large5_args(config_dict)
    config_dict["architectures"] = ["MistralLarge5ForCausalLM"]
    if config_dict.get("yarn"):
        raise NotImplementedError("NemoChonk: YaRN is not ported")
    is_vision = bool(
        (config_dict.get("multimodal") or {}).get("vision_encoder_args")
        or config_dict.get("vision_encoder")
    )
    if ((config_dict.get("multimodal") or {}).get("whisper_model_args") or {}).get(
        "encoder_args"
    ):
        raise NotImplementedError("NemoChonk: an audio encoder is not ported")
    if is_vision:
        config_dict = _remap_ml5_vision_args(config_dict)
    for k, v in defaults.items():
        config_dict.setdefault(k, v)
    config_cls: type[PreTrainedConfig] = (
        PreTrainedConfig if is_vision else MistralLarge5Config
    )
    config = config_cls.from_dict(config_dict)
    logger.debug("Initialized config %s", config)
    return config


def _remap_ml5_vision_args(config: dict[str, Any]) -> dict[str, Any]:
    """The ML5 branch of the fork's ``_remap_mistral_vision_args``.

    Ported from Mistral5-NemoChonk-Preview @16916ca8d8
    (``vllm/transformers_utils/configs/mistral.py``); the non-ML5 branches stay
    in the upstream-owned function. As in the fork, the caller applies the
    HF defaults to the returned outer (``pixtral``) dict.
    """
    if config.get("multimodal"):
        multimodal = config.pop("multimodal")
        if "vision_encoder_args" in multimodal:
            vision_config = dict(multimodal["vision_encoder_args"])
            for old_name, new_name in (
                ("use_mlp_bias", "adapter_bias"),
                ("mm_projector_id", "mm_projector_id"),
                ("projector_gelu_tanh_approximate", "projector_gelu_tanh_approximate"),
                ("spatial_merge_size", "spatial_merge_size"),
                ("add_pre_mm_projector_layer_norm", "add_pre_mm_projector_layer_norm"),
            ):
                if old_name in multimodal:
                    vision_config[new_name] = multimodal[old_name]
                elif old_name in vision_config:
                    vision_config[new_name] = vision_config.pop(old_name)
            # Pixtral's VisionEncoderArgs requires these; ML5 stores the image
            # size cap as `max_image_size` and the token id next to the encoder.
            vision_config.setdefault("image_size", vision_config["max_image_size"])
            vision_config.setdefault("image_token_id", multimodal["image_token_id"])
        else:
            vision_config = multimodal
    else:
        vision_config = config.pop("vision_encoder")

    quant_config = config.get("quantization_config")
    head_dtype = config.get("head_dtype")
    wrapped: dict[str, Any] = {
        "model_type": "pixtral",
        "architectures": ["MistralLarge5ForConditionalGeneration"],
        "text_config": MistralLarge5Config.from_dict(config),
        "vision_config": PreTrainedConfig.from_dict(vision_config),
    }
    if quant_config:
        wrapped["quantization_config"] = quant_config
    if head_dtype is not None:
        wrapped["head_dtype"] = head_dtype
    return wrapped


def get_merlin_ml5_mtp_config(text_config: Any) -> Any:
    """The fork's MTP draft config with Merlin's FP8-KV rule applied."""
    config = get_mistral_large_5_mtp_config(text_config)
    if getattr(config, "index_topk", None) and not getattr(
        config, "dsa_fp8_kv_cache", False
    ):
        logger.info(
            "NemoChonk: draft layer KV forced to FP8 (the release ships "
            "dsa.fp8_kv_cache=false for the MTP layer; Merlin keeps FP8 KV on "
            "every layer)."
        )
    config.update({"dsa_fp8_kv_cache": True})
    return config
