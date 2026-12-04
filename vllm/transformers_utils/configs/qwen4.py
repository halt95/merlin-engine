# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen 4 config classes (``qwen4``, ``qwen4_moe`` and their text/vision parts).

The pinned transformers (5.20) has ``qwen4_exp`` but not these model types:
they arrived in transformers PR 51678 ("Add qwen4", head 386593fb8c). There, as
in its ``modular_qwen4*.py``, both are thin subclasses of the Qwen4Exp configs,
and these classes mirror them:

* ``Qwen4MoeTextConfig`` is ``Qwen4ExpTextConfig`` with the QSA indexer on by
  default (4 heads, 1 KV head, dim 256, budget 2048, ratio 4); the vision part
  defaults ``out_hidden_size`` to 2048 and maps ``num_hidden_layers`` to
  ``depth``. Its modeling is Qwen4Exp unchanged, so checkpoint tensor names are
  the Qwen4Exp names.
* ``Qwen4TextConfig`` (dense) is the same text model with a dense SiLU MLP
  (``intermediate_size``) in place of the MoE block and no PLE; indexer
  defaults 16 heads, 1 KV head, dim 256, budget 2048, ratio 4. transformers
  deletes the MoE and PLE fields; here they keep inert values
  (``num_experts=0``, no PLE layers) because the Qwen4Exp model code builds its
  dense MLP when ``num_experts == 0`` (vllm/merlin/qwen4_contract.py).

``layer_types``: an unset list becomes linear/indexed every
``full_attention_interval`` (4) layers, and ``full_attention`` in a checkpoint
means ``indexed_attention`` (the real checkpoints say ``full_attention`` for
layers that use the indexer); both come from the Qwen4Exp parent, exactly as
transformers does it.

Subclassing the Qwen4Exp classes keeps every ``isinstance(..., Qwen4ExpConfig)``
check in the Qwen4Exp model code true.
"""

from dataclasses import field

from huggingface_hub.dataclasses import strict
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from transformers.configuration_utils import SubConfigSpec


def _resolve_output_gate(config) -> None:
    # transformers reads ``output_gate_type or hidden_act`` at model build; the
    # vLLM GDN layer reads the attribute alone, so settle it once here.
    if config.output_gate_type is None:
        config.output_gate_type = config.hidden_act


def _validate_qsa(config, label: str) -> None:
    qsa_fields = (
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    )
    qsa_values = {name: getattr(config, name) for name in qsa_fields}
    if not any(value is not None for value in qsa_values.values()):
        return
    missing = [name for name, value in qsa_values.items() if value is None]
    if missing:
        raise ValueError(f"QSA config is missing required fields: {missing}.")
    if any(value <= 0 for value in qsa_values.values()):
        raise ValueError(f"QSA config values must be positive: {qsa_values}.")
    if config.indexer_kv_heads != 1:
        raise ValueError(f"{label} QSA requires indexer_kv_heads=1.")
    if config.indexer_budget % config.indexer_compress_ratio != 0:
        raise ValueError("indexer_budget must be divisible by indexer_compress_ratio.")
    partial_rotary_factor = (config.rope_parameters or {}).get(
        "partial_rotary_factor", 1.0
    )
    rotary_dim = int(config.head_dim * partial_rotary_factor)
    if rotary_dim > config.indexer_head_dim:
        raise ValueError(
            f"{label} attention RoPE dimensions must fit the QSA index head: "
            f"rotary_dim={rotary_dim}, indexer_head_dim={config.indexer_head_dim}."
        )


@strict
class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"

    indexer_n_heads: int | None = 4
    indexer_kv_heads: int | None = 1
    indexer_head_dim: int | None = 256
    indexer_budget: int | None = 2048
    indexer_compress_ratio: int | None = 4

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        _resolve_output_gate(self)

    @property
    def index_group_size(self) -> int:
        return self.indexer_compress_ratio


@strict
class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_moe_vision"
    attribute_map = {"num_attention_heads": "num_heads", "num_hidden_layers": "depth"}

    out_hidden_size: int = 2048
    # The Qwen4Exp engine reads this (DeepStack: vision features added into the first language layers). The
    # transformers Qwen 4 vision configs have no such field (their modeling has no DeepStack), so a real checkpoint
    # never names it: default to none. A config.json that does name it (a Qwen4Exp-style one) still wins.
    deepstack_visual_indexes: list[int] = field(default_factory=list)


@strict
class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"
    sub_configs_defaults = {
        "vision_config": SubConfigSpec(config_class=Qwen4MoeVisionConfig),
        "text_config": SubConfigSpec(config_class=Qwen4MoeTextConfig),
    }

    def __post_init__(self, **kwargs):
        if (
            isinstance(self.vision_config, dict)
            and self.vision_config.get("model_type") == "qwen4_moe"
        ):
            # old ckpt with incorrect model type -> override manually
            self.vision_config["model_type"] = "qwen4_moe_vision"
        super().__post_init__(**kwargs)


@strict
class Qwen4TextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_text"
    base_model_ep_plan = None

    intermediate_size: int = 12288
    indexer_n_heads: int | None = 16
    indexer_kv_heads: int | None = 1
    indexer_head_dim: int | None = 256
    indexer_budget: int | None = 2048
    indexer_compress_ratio: int | None = 4
    # Dense: no routed experts and no PLE (transformers deletes these fields).
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        _resolve_output_gate(self)

    def validate_architecture(self) -> None:
        """transformers' Qwen4TextConfig.validate_architecture, plus the dense
        and no-PLE facts the Qwen4Exp model code relies on."""
        unsupported = sorted(set(self.layer_types) - {"linear_attention", "indexed_attention"})
        if unsupported:
            raise ValueError(f"Unsupported Qwen4 layer types: {unsupported}.")
        output_gate_type = self.output_gate_type or self.hidden_act
        if output_gate_type not in {"sigmoid", "silu"}:
            raise ValueError(
                f"Unsupported Qwen4 output gate activation: {output_gate_type}."
            )
        if self.hc_count <= 1:
            raise ValueError(f"Qwen4 requires hc_count > 1, got {self.hc_count}.")
        _validate_qsa(self, "Qwen4")
        if self.intermediate_size <= 0:
            raise ValueError(
                f"intermediate_size must be > 0, got {self.intermediate_size}."
            )
        if self.num_experts != 0:
            raise ValueError(
                "dense Qwen4 (qwen4_text) has no routed experts; a checkpoint "
                f"with num_experts={self.num_experts} is qwen4_moe"
            )
        if self.ple_layer_ids:
            raise ValueError("dense Qwen4 (qwen4_text) has no PLE layers")

    @property
    def index_group_size(self) -> int:
        return self.indexer_compress_ratio


@strict
class Qwen4VisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_vision"
    attribute_map = {"num_attention_heads": "num_heads", "num_hidden_layers": "depth"}

    out_hidden_size: int = 2048
    # The Qwen4Exp engine reads this (DeepStack: vision features added into the first language layers). The
    # transformers Qwen 4 vision configs have no such field (their modeling has no DeepStack), so a real checkpoint
    # never names it: default to none. A config.json that does name it (a Qwen4Exp-style one) still wins.
    deepstack_visual_indexes: list[int] = field(default_factory=list)


@strict
class Qwen4Config(Qwen4ExpConfig):
    model_type = "qwen4"
    sub_configs_defaults = {
        "vision_config": SubConfigSpec(config_class=Qwen4VisionConfig),
        "text_config": SubConfigSpec(config_class=Qwen4TextConfig),
    }

    def __post_init__(self, **kwargs):
        if (
            isinstance(self.vision_config, dict)
            and self.vision_config.get("model_type") == "qwen4"
        ):
            # old ckpt with incorrect model type -> override manually
            self.vision_config["model_type"] = "qwen4_vision"
        super().__post_init__(**kwargs)


__all__ = [
    "Qwen4Config",
    "Qwen4TextConfig",
    "Qwen4VisionConfig",
    "Qwen4MoeConfig",
    "Qwen4MoeTextConfig",
    "Qwen4MoeVisionConfig",
]
