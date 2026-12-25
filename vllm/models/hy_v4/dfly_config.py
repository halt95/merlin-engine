# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""DFly draft configuration and validation for HYV4-family targets.

Upstream #68296 / #68689 ``hy_v4/dfly_config.py`` on the speculator config
API (``DFlySpeculatorConfig``), with the Merlin deltas (
unless tagged otherwise):

- The draft runs on the Flash attention factory (the Hy4 sm_86 sparse-MLA
  backend), so the ``hy_v4_flash`` target (``HYV4FlashDFlySpeculatorConfig``)
  is the one Merlin builds; the in-tree ``hy_v4`` preview target's draft
  (FlashMLA, sm_90+) raises. Upstream's hy_v4 derivation stays below.
- Checkpoint quantization goes through
  ``vllm.merlin.hy4_quant.validate_checkpoint_quantization`` with the pack's
  module names, which accepts the ``dfly_w4a16`` / ``dfly_w8a16`` draft groups
  as well as upstream's FP8/MXFP4 (hy4-w4a16-loader).
- Decode context parallelism is allowed (the draft reads the TP-sharded target
  cache through the same DCP path, hy4-dcp) and pipeline parallelism is
  allowed when every target KV/index layer sits on the last stage (hy4-pp);
  upstream requires PP = DCP = 1.
- ``dfly_*`` keys are read from the outer config first, then the text config
  (the Flash config flattens a combined checkpoint's text_config).
- The draft hf_overrides transform is a module-level partial (picklable for
  the engine core process) and accepts the checkpoint path as model or
  model_weights.
"""

from collections.abc import Callable
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from transformers import PreTrainedConfig

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

logger = init_logger(__name__)

DFLY_METHOD = "dfly"
DFLY_MODEL_TYPE = "hy_v4_dfly"
DFLY_ARCHITECTURE = "HYV4DFlyModel"
DFLY_CHECKPOINT_PREFIX = "model.dfly_layers."
# KV cache dtypes the draft may share with the target.
DFLY_KV_CACHE_DTYPES = (None, "auto", "bfloat16", "fp8_ds_mla")
# The draft keys of a combined checkpoint.
# DFly2.1 (Hy4.1) options alongside 4.0's (adapted
# from vllm-project/vllm#77374).
_DFLY_OPTIONS = (
    "enable_ihc",
    "mtp_fusion",
    "target_index_topk",
    "context_local_window",
    "enable_hidden_correction",
    "mlp_type",
    "intermediate_size",
    "attn_post_proj_norm",
    "mask_token_id",
    "target_index_layer",
    "target_kv_layers",
    "hidden_correction_intermediate_size",
    "enable_logit_correction",
    "logit_correction_rank",
    "logit_correction_intermediate_size",
    "logit_correction_num_slots",
    "sample_from_anchor",
    "has_own_lm_head",
    "enable_confidence_head",
    "confidence_head_with_lc",
    "enable_lm_head_fp32",
    "use_mtp_fuse012",
    "rms_norm_eps",
)


def _dfly_tensor_shape(
    model_path: str | Path | None, suffix: str
) -> tuple[int, ...] | None:
    """read one merged DFly tensor's shape from its
    safetensors JSON header (from vllm-project/vllm#77374)."""
    if not model_path:
        return None
    root = Path(model_path)
    if not root.is_dir():
        return None
    target_name = f"model.dfly_layers.{suffix}"
    index = root / "model.safetensors.index.json"
    if index.is_file():
        wmap = json.loads(index.read_text()).get("weight_map", {})
        rel = wmap.get(target_name)
        if rel is None:
            return None
        shard = (root / rel).resolve()
        if not shard.is_relative_to(root.resolve()):
            raise ValueError("Checkpoint index references a path outside its root")
    else:
        shard = root / "model.safetensors"
    if not shard.is_file():
        return None
    with shard.open("rb") as f:
        hdr_len = int.from_bytes(f.read(8), "little")
        raw = f.read(hdr_len) if 0 < hdr_len <= 64 << 20 else b""
    hdr = json.loads(raw) if hdr_len and len(raw) == hdr_len else {}
    info = hdr.get(target_name)
    shape = info.get("shape") if isinstance(info, dict) else None
    return tuple(int(d) for d in shape) if shape is not None else None


def _validate_checkpoint_quantization(config: object) -> None:
    error = (
        "HYV4 requires native blockwise FP8 or compressed-tensors FP8 "
        "(128x128 weights, dynamic group-128 activations) and/or weight-only "
        "MXFP4 (group-32 weights, uint8 scales), without checkpoint "
        "kv_cache_scheme or transforms"
    )
    if not isinstance(config, dict) or (
        config.get("kv_cache_scheme") is not None
        or config.get("transform_config") is not None
    ):
        raise ValueError(error)
    if config.get("quant_method") == "fp8":
        if (
            config.get("activation_scheme") != "dynamic"
            or config.get("weight_block_size") != [128, 128]
            or config.get("fmt") not in (None, "e4m3")
            or config.get("store_dtype") not in (None, "fp8")
            or config.get("expert_dtype") not in (None, "fp8")
        ):
            raise ValueError(error)
        return
    quant_format = config.get("format")
    if config.get("quant_method") != "compressed-tensors" or quant_format not in (
        "float-quantized",
        "mxfp4-pack-quantized",
        "mixed-precision",
    ):
        raise ValueError(error)
    groups = config.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError(error)
    expected_weight = dict(
        num_bits=8,
        type="float",
        strategy="block",
        block_structure=[128, 128],
        symmetric=True,
        dynamic=False,
    )
    expected_activation = dict(
        num_bits=8,
        type="float",
        strategy="group",
        group_size=128,
        symmetric=True,
        dynamic=True,
    )
    expected_mxfp4_weight = dict(
        num_bits=4,
        type="float",
        strategy="group",
        group_size=32,
        symmetric=True,
        dynamic=False,
    )
    for group in groups.values():
        if not isinstance(group, dict):
            raise ValueError(error)
        weights = group.get("weights")
        activations = group.get("input_activations")
        if not isinstance(weights, dict) or group.get("output_activations") is not None:
            raise ValueError(error)
        group_format = group.get("format") or quant_format
        is_fp8 = (
            group_format == "float-quantized"
            and isinstance(activations, dict)
            and all(weights.get(k) == v for k, v in expected_weight.items())
            and all(activations.get(k) == v for k, v in expected_activation.items())
        )
        is_mxfp4 = (
            group_format == "mxfp4-pack-quantized"
            and activations is None
            and all(weights.get(k) == v for k, v in expected_mxfp4_weight.items())
            and weights.get("scale_dtype") in (None, "uint8", "torch.uint8")
        )
        if not (is_fp8 or is_mxfp4):
            raise ValueError(error)


def _validate_dfly_quantization(config: object) -> None:
    if isinstance(config, dict) and config.get("quant_method") == "compressed-tensors":
        # Any layer scheme works for the target; draft layers check their own.
        # An empty transform_config means no transforms.
        if config.get("kv_cache_scheme") is not None or config.get("transform_config"):
            raise ValueError(
                "DFly does not support compressed-tensors kv_cache_scheme or transforms"
            )
        return
    _validate_checkpoint_quantization(config)


def _derive_dfly_config(
    hf_config: PreTrainedConfig,
    *,
    target_config: PreTrainedConfig,
    target_model_type: str = "hy_v4",
) -> PreTrainedConfig:
    """Derive HYV4's text-only draft without changing the target configuration."""
    if hf_config.model_type.startswith("dummy_"):
        return hf_config
    config = deepcopy(target_config.get_text_config())
    if config.model_type != target_model_type:
        raise ValueError(f"DFly requires a {target_model_type} target model")
    num_layers = getattr(target_config, "dfly_num_hidden_layers", None)
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("DFly requires a positive dfly_num_hidden_layers")
    config.target_num_hidden_layers = config.num_hidden_layers
    config.target_hidden_size = config.hidden_size
    config.dfly_intermediate_size = getattr(
        target_config, "dfly_intermediate_size", None
    )
    if config.dfly_intermediate_size is not None and (
        type(config.dfly_intermediate_size) is not int
        or config.dfly_intermediate_size < 1
    ):
        raise ValueError("DFly intermediate size must be positive")
    for name, default in (
        ("enable_ihc", False),
        ("mtp_fusion", "slot0"),
        ("target_index_topk", config.index_topk),
        ("context_local_window", None),
        ("enable_hidden_correction", True),
        ("mlp_type", "dense"),
        ("intermediate_size", config.intermediate_size),
        ("attn_post_proj_norm", None),
        ("mask_token_id", None),
        ("target_index_layer", None),
        ("target_kv_layers", None),
        ("hidden_correction_intermediate_size", config.hidden_size),
    ):
        setattr(config, name, deepcopy(getattr(target_config, f"dfly_{name}", default)))
    if (
        config.attn_post_proj_norm is not None
        and type(config.attn_post_proj_norm) is not bool
    ):
        raise ValueError("DFly attention post-projection norm must be boolean")
    if config.mlp_type != "dense" or config.enable_ihc is not False:
        raise ValueError("DFly requires dense FFNs and dfly_enable_ihc=false")
    if getattr(target_config, "dfly_attn_causal", True) is not True:
        raise ValueError("DFly requires causal MLA attention")
    if config.mtp_fusion != "slot0" or config.enable_hidden_correction is not True:
        raise ValueError("DFly requires slot0 fusion and hidden correction")
    if type(config.mask_token_id) is not int or not (
        0 <= config.mask_token_id < config.vocab_size
    ):
        raise ValueError("DFly dfly_mask_token_id is outside the vocabulary")
    if (
        type(config.target_index_topk) is not int
        or config.target_index_topk <= 0
        or (
            config.context_local_window is not None
            and (
                type(config.context_local_window) is not int
                or config.context_local_window < 0
            )
        )
    ):
        raise ValueError("DFly needs positive target top-k and nonnegative window")
    if (
        type(config.hidden_correction_intermediate_size) is not int
        or config.hidden_correction_intermediate_size <= 0
    ):
        raise ValueError("DFly hidden correction intermediate size must be positive")
    config.model_type = "hy_v4_dfly"
    config.architectures = ["HYV4DFlyModel"]
    config.num_hidden_layers = num_layers
    config.n_routed_experts = 0
    config.n_shared_experts = 0
    config.num_experts = 0
    config.num_nextn_predict_layers = 0
    config.n_predict = 0
    config.mlp_layer_types = ["dense"] * num_layers
    config.layer_types = ["deepseek_sparse_attention"] * num_layers
    config.indexer_types = ["full"] * num_layers
    return config


def _dfly_option(target_config, text_config, name: str, default: Any) -> Any:
    """``dfly_<name>`` from the outer config first, then the text config."""
    key = f"dfly_{name}"
    if hasattr(target_config, key):
        return deepcopy(getattr(target_config, key))
    return deepcopy(getattr(text_config, key, default))


def last_stage_first_layer(num_layers: int, pp_size: int) -> int:
    """First decoder layer of the last PP stage (honours VLLM_PP_LAYER_PARTITION)."""
    if pp_size <= 1:
        return 0
    from vllm.distributed.utils import get_pp_indices

    return get_pp_indices(num_layers, pp_size - 1, pp_size)[0]


def _strip_mrope(rope: dict | None) -> dict:
    """Text positions are equal on every M-RoPE axis, so the sections are inert."""
    rope = deepcopy(rope or {})
    for value in [rope, *[v for v in rope.values() if isinstance(v, dict)]]:
        value.pop("mrope_section", None)
        value.pop("mrope_interleaved", None)
    return rope


class HYV4DFlySpeculatorConfig(DFlySpeculatorConfig):
    """HYV4's configuration and implementation of DFly speculative decoding."""

    # Resolved per platform by the `vllm.models.hy_v4` entry point.
    speculator_class = "vllm.models.hy_v4.HYV4DFlySpeculator"
    target_model_type = "hy_v4"

    @classmethod
    def derive_draft_hf_config(cls, hf_config, *, target_config):
        # The Merlin draft model is built by the Flash
        # attention factory; upstream's hy_v4 draft (_derive_dfly_config, FlashMLA
        # sm_90+) is not wired on this engine.
        raise NotImplementedError(
            "DFly is ported for the hy_v4_flash target only; the hy_v4 preview "
            "target's attention (FlashMLA) does not run on sm_86"
        )

    @classmethod
    def collect_options(
        cls,
        target_config: PreTrainedConfig,
        *,
        model_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """hy41-dfly21 - read and check the dfly_* keys
        for both DFly2 (4.0) and DFly2.1 (4.1, adapted from vllm#77374)."""
        text = target_config.get_text_config()
        if text.model_type != cls.target_model_type:
            raise ValueError(f"DFly requires a {cls.target_model_type} target model")
        num_layers = _dfly_option(target_config, text, "num_hidden_layers", None)
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError("DFly requires a positive dfly_num_hidden_layers")

        enable_lc = _dfly_option(target_config, text, "enable_logit_correction", False)
        if type(enable_lc) is not bool:
            raise ValueError("DFly dfly_enable_logit_correction must be boolean")
        enable_hc_raw = _dfly_option(
            target_config, text, "enable_hidden_correction", None
        )
        if enable_hc_raw is not None and type(enable_hc_raw) is not bool:
            raise ValueError("DFly dfly_enable_hidden_correction must be boolean")
        enable_hc = (not enable_lc) if enable_hc_raw is None else enable_hc_raw
        if enable_hc and enable_lc:
            raise ValueError(
                "DFly enable_logit_correction and enable_hidden_correction "
                "cannot both be set"
            )
        if not enable_hc and not enable_lc:
            raise ValueError(
                "DFly requires either enable_hidden_correction or "
                "enable_logit_correction"
            )

        use_fuse012 = _dfly_option(target_config, text, "use_mtp_fuse012", None)
        if use_fuse012 is not None and type(use_fuse012) is not bool:
            raise ValueError("DFly dfly_use_mtp_fuse012 must be boolean")
        default_fusion = "fuse012" if use_fuse012 is True else "slot0"

        defaults = {
            "enable_ihc": False,
            "mtp_fusion": default_fusion,
            "target_index_topk": text.index_topk,
            "context_local_window": None,
            "enable_hidden_correction": enable_hc,
            "mlp_type": "dense",
            "intermediate_size": None,
            "attn_post_proj_norm": None,
            "mask_token_id": None,
            "target_index_layer": None,
            "target_kv_layers": None,
            "hidden_correction_intermediate_size": text.hidden_size,
            "enable_logit_correction": enable_lc,
            "logit_correction_rank": None,
            "logit_correction_intermediate_size": text.hidden_size,
            "logit_correction_num_slots": None,
            "sample_from_anchor": False,
            "has_own_lm_head": False,
            "enable_confidence_head": False,
            "confidence_head_with_lc": None,
            "enable_lm_head_fp32": None,
            "use_mtp_fuse012": use_fuse012,
            "rms_norm_eps": None,
        }
        options = {
            name: _dfly_option(target_config, text, name, defaults[name])
            for name in _DFLY_OPTIONS
        }
        options["enable_hidden_correction"] = enable_hc
        options["enable_logit_correction"] = enable_lc
        if options["logit_correction_intermediate_size"] is None:
            options["logit_correction_intermediate_size"] = text.hidden_size
        if options["hidden_correction_intermediate_size"] is None and enable_hc:
            options["hidden_correction_intermediate_size"] = text.hidden_size
        options["num_hidden_layers"] = num_layers
        options["attn_causal"] = _dfly_option(target_config, text, "attn_causal", True)

        width = options["intermediate_size"]
        if width is not None and (type(width) is not int or width < 1):
            raise ValueError("DFly intermediate size must be positive")
        norm = options["attn_post_proj_norm"]
        if norm is not None and type(norm) is not bool:
            raise ValueError("DFly attention post-projection norm must be boolean")
        if (
            options["enable_lm_head_fp32"] is not None
            and type(options["enable_lm_head_fp32"]) is not bool
        ):
            raise ValueError("DFly enable_lm_head_fp32 must be boolean")
        for flag in ("sample_from_anchor", "has_own_lm_head", "enable_confidence_head"):
            if type(options[flag]) is not bool:
                raise ValueError(f"DFly {flag} must be boolean")
        if options["has_own_lm_head"]:
            raise ValueError(
                "DFly dfly_has_own_lm_head=true is unsupported: drafts must "
                "read the shared BF16 LM head"
            )
        if options["rms_norm_eps"] is not None and (
            type(options["rms_norm_eps"]) not in (int, float)
            or isinstance(options["rms_norm_eps"], bool)
            or options["rms_norm_eps"] <= 0
        ):
            raise ValueError("DFly dfly_rms_norm_eps must be positive")
        if options["mlp_type"] != "dense" or options["enable_ihc"] is not False:
            raise ValueError("DFly requires dense FFNs and dfly_enable_ihc=false")
        if options["attn_causal"] is not True:
            raise ValueError("DFly requires causal MLA attention")
        if options["mtp_fusion"] not in ("slot0", "fuse012"):
            raise ValueError("DFly requires slot0 or fuse012 fusion")
        if use_fuse012 is not None and (
            (use_fuse012 and options["mtp_fusion"] != "fuse012")
            or (not use_fuse012 and options["mtp_fusion"] == "fuse012")
        ):
            raise ValueError(
                "DFly dfly_use_mtp_fuse012 disagrees with dfly_mtp_fusion"
            )

        mask = options["mask_token_id"]
        if type(mask) is not int or not 0 <= mask < text.vocab_size:
            raise ValueError("DFly dfly_mask_token_id is outside the vocabulary")
        topk = options["target_index_topk"]
        window = options["context_local_window"]
        if (
            type(topk) is not int
            or topk <= 0
            or (window is not None and (type(window) is not int or window < 0))
        ):
            raise ValueError("DFly needs positive target top-k and nonnegative window")

        if enable_hc:
            correction = options["hidden_correction_intermediate_size"]
            if type(correction) is not int or correction <= 0:
                raise ValueError(
                    "DFly hidden correction intermediate size must be positive"
                )
        if enable_lc:
            rank = options["logit_correction_rank"]
            if type(rank) is not int or rank <= 0:
                raise ValueError("DFly logit_correction_rank must be positive")
            lc_inter = options["logit_correction_intermediate_size"]
            if type(lc_inter) is not int or lc_inter <= 0:
                raise ValueError(
                    "DFly logit_correction_intermediate_size must be positive"
                )
            lc_slots = options["logit_correction_num_slots"]
            if lc_slots is not None and (type(lc_slots) is not int or lc_slots <= 0):
                raise ValueError("DFly logit_correction_num_slots must be positive")

        conf_with_lc = options["confidence_head_with_lc"]
        if conf_with_lc is not None and type(conf_with_lc) is not bool:
            raise ValueError("DFly confidence_head_with_lc must be boolean")
        if (
            conf_with_lc is None
            and options["enable_confidence_head"]
            and enable_lc
            and type(options["logit_correction_rank"]) is int
            and options["logit_correction_rank"] > 0
        ):
            shape = _dfly_tensor_shape(model_path, "confidence_head.proj.weight")
            conf_with_lc = bool(
                shape
                and shape[-1] == text.hidden_size + options["logit_correction_rank"]
            )
            if conf_with_lc:
                logger.info_once(
                    "HYV4 DFly: inferred confidence_head_with_lc=True from %s.",
                    shape,
                )
        options["confidence_head_with_lc"] = bool(conf_with_lc)
        if options["confidence_head_with_lc"] and not enable_lc:
            raise ValueError(
                "DFly confidence_head_with_lc=True requires "
                "enable_logit_correction=True"
            )

        index = options["target_index_layer"]
        if type(index) is int:
            options["target_index_layer"] = [index] * num_layers
        for name in ("target_index_layer", "target_kv_layers"):
            layers = options[name]
            if (
                not isinstance(layers, list)
                or len(layers) != num_layers
                or any(
                    type(i) is not int or not 1 <= i < text.num_hidden_layers
                    for i in layers
                )
            ):
                raise ValueError(
                    f"DFly {name} needs one valid target layer per draft layer"
                )
        if len(set(options["target_kv_layers"])) != num_layers:
            raise ValueError("DFly requires distinct target KV layers")
        return options

    @classmethod
    def target_rope_parameters(cls, target_text_config, draft_config):
        return target_text_config.rope_parameters

    @classmethod
    def verify_target_parallel_config(cls, spec: "SpeculativeConfig") -> None:
        # hy4-pp - DCP at the target's size (the draft reads
        # the sharded target cache) and PP with every source layer on the last
        # stage; upstream requires PP = PCP = DCP = 1.
        parallel = spec.target_parallel_config
        if parallel.prefill_context_parallel_size != 1:
            raise ValueError("DFly requires prefill_context_parallel_size=1")
        if parallel.data_parallel_size != 1:
            raise ValueError("This DFly port runs one TP-local draft (DP=1)")
        draft = spec.draft_model_config.hf_config
        pp = parallel.pipeline_parallel_size
        if pp > 1:
            # The draft aliases its target layers' KV and reads their top-k
            # snapshots, so all of them must live on the stage that drafts.
            layers = spec.target_model_config.hf_text_config.num_hidden_layers
            first = last_stage_first_layer(layers, pp)
            used = set(draft.target_kv_layers) | set(draft.target_index_layer)
            if min(used) < first:
                raise ValueError(
                    f"DFly target layers {sorted(used)} must all be on the last "
                    f"pipeline stage (layers {first}-{layers - 1})"
                )

    @classmethod
    def draft_hf_overrides(
        cls, spec: "SpeculativeConfig"
    ) -> Callable[[PreTrainedConfig], PreTrainedConfig]:
        target = spec.target_model_config
        # The checkpoint path may be model or model_weights
        if spec.model not in (target.model, target.model_weights):
            raise ValueError("DFly weights must be in the target checkpoint")
        # hy41-dfly21 - a module-level partial (picklable)
        return partial(
            derive_dfly_hf_config,
            config_cls=cls,
            target_config=deepcopy(target.hf_config),
            model_path=target.model_weights or target.model,
        )

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        # hy4-w4a16-loader - upstream's checks with the
        # pack validator (module names from the checkpoint) and M-RoPE-free RoPE
        # comparison; the target layer lists were checked in collect_options.
        from vllm.merlin.hy4_quant import validate_checkpoint_quantization
        from vllm.models.hy_v4.checkpoint import checkpoint_module_names

        target = spec.target_model_config
        draft = spec.draft_model_config
        draft.model_weights = target.model_weights
        config = draft.hf_config
        if config.model_type != DFLY_MODEL_TYPE:
            raise ValueError("method='dfly' requires a HYV4 DFly checkpoint")
        text = target.hf_text_config
        if text.model_type != cls.target_model_type:
            raise ValueError(f"DFly requires a {cls.target_model_type} target model")
        if str(target.dtype) != "torch.bfloat16":
            raise ValueError("DFly requires a BF16 target dtype")
        if target.quantization in ("fp8", "compressed-tensors"):
            # A pack is resolved against the checkpoint's module names (the
            # draft reads the target checkpoint, so the same names).
            module_names = (
                checkpoint_module_names(target)
                if target.quantization == "compressed-tensors"
                else None
            )
            validate_checkpoint_quantization(
                target.model_arch_config.quantization_config,
                module_names=module_names,
            )
            if draft.quantization != target.quantization or spec.quantization not in (
                None,
                target.quantization,
            ):
                raise ValueError("DFly must use the checkpoint's quantization")
            validate_checkpoint_quantization(
                draft.model_arch_config.quantization_config,
                module_names=module_names,
            )
        elif target.quantization is not None:
            raise ValueError(
                "DFly supports BF16 targets and the checkpoint's FP8 or "
                "compressed-tensors quantization"
            )
        elif draft.quantization is not None or spec.quantization is not None:
            raise ValueError("DFly does not quantize an unquantized checkpoint's draft")
        parallel = spec.target_parallel_config
        cls.verify_target_parallel_config(spec)
        tp = parallel.tensor_parallel_size
        if spec.draft_tensor_parallel_size not in (None, tp):
            raise ValueError("DFly draft and target must use the same TP size")
        if getattr(config, "has_own_lm_head", False):
            raise ValueError(
                "DFly dfly_has_own_lm_head=true is unsupported: drafts must "
                "read the shared BF16 LM head"
            )
        divisible_sizes = [
            config.num_attention_heads,
            config.dfly_intermediate_size,
        ]
        if getattr(config, "enable_hidden_correction", True):
            divisible_sizes.append(config.hidden_correction_intermediate_size)
        if getattr(config, "enable_logit_correction", False):
            # logit_correction TP divisibility and slot bound
            divisible_sizes.extend(
                [
                    getattr(config, "logit_correction_intermediate_size", None),
                    config.vocab_size,
                ]
            )
            lc_slots = getattr(config, "logit_correction_num_slots", None)
            if (
                lc_slots is not None
                and spec.num_speculative_tokens is not None
                and lc_slots < spec.num_speculative_tokens
            ):
                raise ValueError(
                    f"DFly logit_correction_num_slots ({lc_slots}) is smaller "
                    f"than num_speculative_tokens ({spec.num_speculative_tokens})"
                )
        for size in divisible_sizes:
            if size is not None and size % tp:
                raise ValueError(
                    "DFly heads and FFN dimensions must be divisible by TP"
                )
        for field in ("vocab_size", "hidden_size", "kv_lora_rank", "qk_rope_head_dim"):
            if getattr(config, field) != getattr(text, field):
                raise ValueError(f"DFly and target must have the same {field}")
        if config.target_hidden_size != target.get_hidden_size():
            raise ValueError("DFly target_hidden_size disagrees with the target")
        if config.target_index_topk != text.index_topk:
            raise ValueError("DFly target_index_topk disagrees with the target")
        if _strip_mrope(config.rope_parameters) != _strip_mrope(
            cls.target_rope_parameters(text, config)
        ):
            raise ValueError("DFly and target must use identical RoPE parameters")
        if config.target_num_hidden_layers != text.num_hidden_layers:
            raise ValueError("DFly target_num_hidden_layers disagrees with the target")
        super().adapt_draft_model_config(spec)

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        """Upstream's rule (dfly_block_size - 1 on 4.0; dfly_block_size capped
        by dfly_logit_correction_num_slots when sample_from_anchor is set on
        4.1) with the Hy4 Flash default in the message (hy4-dfly,
        hy41-dfly21)."""
        n = spec.num_speculative_tokens
        if n is None:
            hf_config = spec.target_model_config.hf_config
            text_config = (
                hf_config.get_text_config()
                if hasattr(hf_config, "get_text_config")
                else hf_config
            )
            block_size = _dfly_option(hf_config, text_config, "block_size", None)
            sample_from_anchor = bool(
                _dfly_option(hf_config, text_config, "sample_from_anchor", False)
            )
            if sample_from_anchor:
                if type(block_size) is not int or not 1 <= block_size <= 16:
                    raise ValueError(
                        "DFly with sample_from_anchor needs num_speculative_tokens "
                        "or dfly_block_size in [1, 16]"
                    )
                n = block_size
                # Real Hy4.1 checkpoints set dfly_block_size=8 with
                # dfly_logit_correction_num_slots=7 (slots 0..6). Cap the
                # default so omitting K boots cleanly instead of tripping the
                # slot-bound check.
                lc_slots = _dfly_option(
                    hf_config, text_config, "logit_correction_num_slots", None
                )
                if type(lc_slots) is int and lc_slots > 0:
                    n = min(n, lc_slots)
            else:
                if type(block_size) is not int or not 2 <= block_size <= 17:
                    raise ValueError(
                        "DFly needs num_speculative_tokens (5 for Hy4 Flash) or "
                        "dfly_block_size in [2, 17]"
                    )
                # The checkpoint block includes the separate anchor query.
                n = block_size - 1
        if type(n) is not int or not 1 <= n <= 16:
            raise ValueError("DFly requires num_speculative_tokens in [1, 16]")
        spec.num_speculative_tokens = n

    @classmethod
    def verify_platform(cls, spec: "SpeculativeConfig") -> None:
        if not current_platform.is_rocm():
            return
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            raise NotImplementedError("HYV4 DFly on ROCm requires gfx950")

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        cls.verify_platform(spec)
        if spec.kv_cache_dtype not in DFLY_KV_CACHE_DTYPES:
            raise ValueError("DFly requires BF16 or fp8_ds_mla draft MLA KV cache")
        if spec.attention_backend is not None:
            raise ValueError("DFly does not support a draft attention backend override")
        if getattr(spec, "use_heterogeneous_vocab", False):
            raise ValueError("DFly shares the target vocabulary")
        super().apply_options(spec)


def derive_dfly_hf_config(
    hf_config: PreTrainedConfig,
    *,
    config_cls: type[HYV4DFlySpeculatorConfig],
    target_config: PreTrainedConfig,
    model_path: str | Path | None = None,
) -> PreTrainedConfig:
    """hy41-dfly21 - module-level (picklable) entry for
    the draft ModelConfig's hf_overrides."""
    if hf_config.model_type.startswith("dummy_"):
        return hf_config
    if model_path is None:
        return config_cls.derive_draft_hf_config(hf_config, target_config=target_config)
    return config_cls.derive_draft_hf_config(
        hf_config, target_config=target_config, model_path=model_path
    )


def dfly_config_class(target_model_type: str) -> type[HYV4DFlySpeculatorConfig]:
    """the DFly configuration class for a target text
    model type (the same table as upstream's speculator_config registry)."""
    if target_model_type == "hy_v4_flash":
        from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig

        return HYV4FlashDFlySpeculatorConfig
    if target_model_type == "hy_v4":
        return HYV4DFlySpeculatorConfig
    raise ValueError(
        "No DFly configuration is registered for target model type "
        f"{target_model_type!r}"
    )
