# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Flash target policy for the existing HYV4 DFly draft and weight layout.

Upstream #68296: the selected target layers must be sparse (not SWA) and share
one RoPE, which the draft adopts; the target's own parallel checks apply.
Merlin: the draft config is a Flash config (model type
``hy_v4_dfly``, ``HYV4FlashDFlyConfig``) built from the checked ``dfly_*``
options, so the draft layers are built by the same attention factory as the
target's sparse layers (the Hy4 sm_86 backend); upstream derives a plain HYV4
config for its FlashMLA draft. RoPE is compared without the inert M-RoPE keys.
"""

from copy import deepcopy
from typing import Any

from vllm.models.hy_v4.dfly_config import (
    DFLY_ARCHITECTURE,
    DFLY_MODEL_TYPE,
    HYV4DFlySpeculatorConfig,
    _strip_mrope,
)
from vllm.models.hy_v4_flash.configs import SPARSE_ATTENTION, HYV4FlashConfig


class HYV4FlashDFlyConfig(HYV4FlashConfig):
    """Flash-shaped config of the 5-layer DFly2 draft (dense, sparse attention)."""

    model_type = DFLY_MODEL_TYPE

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any):
        values = deepcopy(config_dict)
        values.pop("text_config", None)
        values["model_type"] = cls.model_type
        # Skip HYV4FlashConfig.from_dict: the values are already flat.
        return super(HYV4FlashConfig, cls).from_dict(values, **kwargs)


class HYV4FlashDFlySpeculatorConfig(HYV4DFlySpeculatorConfig):
    target_model_type = "hy_v4_flash"

    @classmethod
    def verify_target_parallel_config(cls, spec):
        # Upstream: the Flash target's own parallel checks (which on Merlin
        # admit PP and DCP), then the DFly2 placement rules.
        verify = getattr(
            spec.target_model_config.hf_text_config, "verify_parallel_config", None
        )
        if verify is not None:
            verify(spec.target_parallel_config)
        super().verify_target_parallel_config(spec)

    @classmethod
    def derive_draft_hf_config(cls, hf_config, *, target_config, model_path=None):
        options = cls.collect_options(target_config, model_path=model_path)
        text = target_config.get_text_config()
        num_layers = options["num_hidden_layers"]
        rope = _strip_mrope(
            cls.select_rope(
                text, options["target_index_layer"], options["target_kv_layers"]
            )
        )
        values = text.to_dict()
        for name in ("architectures", "auto_map", "transformers_version"):
            values.pop(name, None)
        width = options["intermediate_size"]
        values.update(
            architectures=[DFLY_ARCHITECTURE],
            num_hidden_layers=num_layers,
            layer_types=[SPARSE_ATTENTION] * num_layers,
            mlp_layer_types=["dense"] * num_layers,
            indexer_types=["full"] * num_layers,
            enable_ihc=False,
            num_nextn_predict_layers=0,
            engram_layer_ids=None,
            engram_layer_head_vocab_sizes=None,
            rope_parameters=rope,
            # The FFN width is probed from the checkpoint when undeclared.
            intermediate_size=width if width is not None else text.intermediate_size,
            # Draft sparse layers keep their post-projection norm unless the
            # checkpoint omits it (resolved at load time); FFNs have none.
            sandwich_norm=True,
            dsa_skip_attn_post_norm=False,
            target_num_hidden_layers=text.num_hidden_layers,
            target_hidden_size=text.hidden_size,
            target_kv_layers=options["target_kv_layers"],
            target_index_layer=options["target_index_layer"],
            target_index_topk=options["target_index_topk"],
            context_local_window=options["context_local_window"],
            mask_token_id=options["mask_token_id"],
            dfly_intermediate_size=width,
            dfly_attn_post_proj_norm=options["attn_post_proj_norm"],
            hidden_correction_intermediate_size=options[
                "hidden_correction_intermediate_size"
            ],
        )
        # Keep the 4.0 derived config dict and
        # compile key byte-identical; populate DFly2.1 fields only when active.
        is_dfly21 = (
            options["enable_logit_correction"]
            or options["mtp_fusion"] != "slot0"
            or options["sample_from_anchor"]
            or options["enable_confidence_head"]
            or options["enable_lm_head_fp32"] is not None
            or options["rms_norm_eps"] is not None
        )
        if is_dfly21:
            values.update(
                mtp_fusion=options["mtp_fusion"],
                enable_hidden_correction=options["enable_hidden_correction"],
                enable_logit_correction=options["enable_logit_correction"],
                logit_correction_rank=options["logit_correction_rank"],
                logit_correction_intermediate_size=options[
                    "logit_correction_intermediate_size"
                ],
                logit_correction_num_slots=options["logit_correction_num_slots"],
                sample_from_anchor=options["sample_from_anchor"],
                has_own_lm_head=options["has_own_lm_head"],
                enable_confidence_head=options["enable_confidence_head"],
                confidence_head_with_lc=options["confidence_head_with_lc"],
                dfly_enable_lm_head_fp32=options["enable_lm_head_fp32"],
            )
            if options["rms_norm_eps"] is not None:
                values["rms_norm_eps"] = options["rms_norm_eps"]
        return HYV4FlashDFlyConfig.from_dict(values)

    @classmethod
    def select_rope(cls, text, index_layers, kv_layers) -> dict:
        selected = []
        for name, layers in (
            ("target_index_layer", index_layers),
            ("target_kv_layers", kv_layers),
        ):
            for index in layers:
                if text.layer_types[index] != SPARSE_ATTENTION:
                    raise ValueError(
                        f"DFly {name} layer {index} must be sparse, not SWA"
                    )
                selected.append(text.rope_for_layer(index))
        if any(_strip_mrope(r) != _strip_mrope(selected[0]) for r in selected[1:]):
            raise ValueError("DFly selected target layers must use identical RoPE")
        return deepcopy(selected[0])

    @classmethod
    def target_rope_parameters(cls, target_text_config, draft_config) -> dict:
        return cls.select_rope(
            target_text_config,
            draft_config.target_index_layer,
            draft_config.target_kv_layers,
        )
