# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Inference-only Qwen4Exp model."""

import os
from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    PinnedHostVocabParallelEmbedding,
    VocabParallelEmbedding,
    should_use_host_embed_table,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsReplaySSM,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,

    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.e2_guards import (
    assert_compiled_submodule,
    assert_graph_profile_is_executable,
    assert_ple_mode,
)
from vllm.v1.kv_cache_interface import MambaSpec

from ..common.dense_ffn import dense_intermediate_size, is_moe_layer
from ..common.hyperconnection import is_hc_sequence_parallel_enabled
from ..common.unused_weights import is_unused_qwen4_target_weight
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .mega_moe import Qwen4ExpMegaMoeBlock
from .ops.cute_dsl.hc_down_silu import request_hc_down_silu_warmup
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention, load_qsa_static_kv_scales

logger = init_logger(__name__)

# Transformers v5.18 renamed `qwen_sparse_attention` to `indexed_attention`
# The qwen_sparse_attention alias can go once Transformers 5.18.0 is the minimum.
# Also accept the raw config spelling.
_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention", "full_attention")
# Which target tensor a DFlash drafter was trained on. A drafter may name it in
# dflash_config.target_hidden_tap; otherwise it follows the target's lineage:
# the official Qwen 4 checkpoints' drafters read each tapped layer's attention
# input (the hyper-connection mix after the per-stream norm, [T, hidden]), and
# the Flash-Next drafters read the mean of the completed layer's streams.
DFLASH_TAP_KEY = "target_hidden_tap"
DFLASH_TAP_MODES = ("streams_mean", "block_input")
_OFFICIAL_QWEN4_TEXT_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text"})


def resolve_dflash_tap(vllm_config: VllmConfig) -> str:
    spec = vllm_config.speculative_config
    draft = getattr(spec, "draft_model_config", None) if spec is not None else None
    dflash_config = getattr(getattr(draft, "hf_config", None), "dflash_config", None)
    mode = dflash_config.get(DFLASH_TAP_KEY) if isinstance(dflash_config, dict) else None
    if mode is None:
        text_type = getattr(vllm_config.model_config.hf_text_config, "model_type", "")
        mode = "block_input" if text_type in _OFFICIAL_QWEN4_TEXT_TYPES else "streams_mean"
    if mode not in DFLASH_TAP_MODES:
        raise ValueError(
            f"dflash_config.{DFLASH_TAP_KEY} must be one of {DFLASH_TAP_MODES}, got {mode!r}"
        )
    return mode


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return `None` for weights excluded from Qwen4Exp ModelOpt-FP4."""
    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


#: Block top-k sizes (indexer_budget // indexer_compress_ratio) the QSA
#: indexer and its persistent top-k support.
QSA_SUPPORTED_BLOCK_TOPK = (512, 2048)


def validate_qsa_block_topk(config: Qwen4ExpTextConfig) -> None:
    """Fork check at model init.

    A QSA config's block top-k (``indexer_budget // indexer_compress_ratio``)
    must be 512 or 2048. Upstream takes the config class from ``transformers``
    (vllm#57387), which does not enforce it, so the check is made here. A config
    without QSA (``indexer_n_heads`` unset) is not checked.
    """
    if getattr(config, "indexer_n_heads", None) is None:
        return
    budget = getattr(config, "indexer_budget", None)
    ratio = getattr(config, "indexer_compress_ratio", None)
    if budget is None or ratio is None:
        raise ValueError(
            "QSA config is missing required fields: indexer_budget="
            f"{budget}, indexer_compress_ratio={ratio}"
        )
    budget, ratio = int(budget), int(ratio)
    if budget <= 0 or ratio <= 0:
        raise ValueError(
            "QSA indexer_budget and indexer_compress_ratio must be positive, "
            f"got {budget} and {ratio}"
        )
    if budget % ratio != 0:
        raise ValueError(
            "indexer_budget must be divisible by indexer_compress_ratio, "
            f"got {budget} % {ratio} != 0"
        )
    block_topk = budget // ratio
    if block_topk not in QSA_SUPPORTED_BLOCK_TOPK:
        raise ValueError(
            "QSA requires indexer_budget / indexer_compress_ratio "
            f"to be 512 or 2048, got {block_topk}"
        )


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its `attn` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent `_k_scale`/`_v_scale` buffers.
    """
    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint stores these projections separately; runtime packs each group
# into adjacent logical shards of a MergedColumnParallelLinear.
_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)


_QSA_KV_SCALES_ENV = "VLLM_QSA_KV_SCALES"


def _verify_gpu_ple_fp8_scales(model: nn.Module) -> None:
    """Fail loudly if a GPU worker missed an owned FP8 PLE global scale.

    Only after the whole load: ``load_weights`` runs once per contiguous group of
    names, and in the packs the picture weights lie between the text and the table."""
    from vllm.merlin.skipped_shards import SWITCH, skip_unused_shards
    from vllm.model_executor.layers.ple_offload_layer import is_offload_process

    if is_offload_process() or not skip_unused_shards():
        return
    from .ngram_embedding import Qwen4ExpPLEFp8EmbeddingMethod
    from .ple_pull import Qwen4ExpNGramEmbeddingPull

    for mod_name, mod in model.named_modules():
        if (
            isinstance(mod, Qwen4ExpNGramEmbeddingPull)
            and isinstance(mod._offload_quant_method, Qwen4ExpPLEFp8EmbeddingMethod)
            and getattr(mod, "_offload_weight_scale", None) is None
        ):
            raise ValueError(
                f"FP8 PLE checkpoint is missing its global scale for "
                f"{mod_name}.ngram_embedding.weight_scale "
                f"({SWITCH}=0 reads every checkpoint file)"
            )


def _maybe_load_qsa_static_kv_scales(model: nn.Module) -> None:
    """Apply a static QSA K/V scale sidecar when VLLM_QSA_KV_SCALES names one.

    Placed where the loader's own docstring requires: after checkpoint weights
    are loaded, before profiling, warmup or cudagraph capture. Unset env var ->
    no-op (the attention layer logs the default 1.0 per layer so the
    uncalibrated state stays visible). Set but unusable -> the exception
    propagates: a calibration that was requested and silently not applied is
    worse than one never requested.
    """
    path = os.environ.get(_QSA_KV_SCALES_ENV, "").strip()
    if not path:
        return
    local_qsa: list[Qwen4ExpQSAAttention] = []
    inner: Qwen4ExpModel | None = None
    for module in model.modules():
        if isinstance(module, Qwen4ExpModel) and inner is None:
            inner = module
        if isinstance(module, Qwen4ExpQSAAttention):
            local_qsa.append(module)
    for layer in local_qsa:
        k_scale = getattr(layer, "_k_scale", None)
        if isinstance(k_scale, torch.Tensor) and k_scale.device.type == "meta":
            logger.info(
                "Qwen4Exp QSA: model is on meta (PLE offload worker); "
                "static K/V scales are applied by the GPU workers only"
            )
            return
    if inner is None:
        raise ValueError("Qwen4Exp QSA: no Qwen4ExpModel found for the sidecar")
    if not inner._qsa_layer_ids:
        # A requested calibration for a model without QSA layers is a
        # configuration error, never a silent no-op.
        raise ValueError(
            f"Qwen4Exp QSA: {_QSA_KV_SCALES_ENV} is set but the model has no "
            "QSA (indexer) attention layers"
        )
    if local_qsa:
        stack, sep, tail = local_qsa[0].layer_name.rpartition(".layers.")
        if not sep or not tail.split(".")[0].isdigit():
            raise ValueError(
                f"Qwen4Exp QSA: unexpected layer name {local_qsa[0].layer_name!r}"
            )
        layers_path = f"{stack}.layers"
    else:
        layers_path = next(
            (name for name, module in model.named_modules() if module is inner.layers),
            None,
        )
        if layers_path is None:
            raise ValueError("Qwen4Exp QSA: cannot locate the decoder layer stack")
    expected = {
        f"{layers_path}.{idx}.self_attn.attn" for idx in inner._qsa_layer_ids
    }
    if not local_qsa:
        # A pipeline stage without a full-attention layer (only for a very
        # uneven split): validate the complete sidecar here too, apply nothing.
        logger.warning(
            "Qwen4Exp QSA: this pipeline stage holds no QSA layer "
            "(pipeline layers %d-%d); sidecar %s validated, nothing to apply",
            inner.start_layer,
            inner.end_layer,
            path,
        )
    applied = load_qsa_static_kv_scales(
        model, path, strict=True, expected_layer_names=expected
    )
    # Official Qwen 4 + MERLIN_QWEN4_QSA_V_HEADROOM=1: per-layer power-of-two V headroom
    from vllm.merlin.qwen4_qsa_v_headroom import apply_v_headroom, describe_v_headroom, v_headroom_factors
    v_factors = v_headroom_factors(str(getattr(inner.config, "model_type", "") or ""), local_qsa, applied)
    if apply_v_headroom(local_qsa, v_factors):
        logger.info("Qwen4Exp QSA: %s", describe_v_headroom(v_factors))
    shown = ", ".join(sorted(applied)[:4])
    logger.info(
        "Qwen4Exp QSA: applied static K/V scales from %s to %d of %d layer(s) "
        "(pipeline layers %d-%d): %s%s",
        path,
        len(applied),
        len(expected),
        inner.start_layer,
        inner.end_layer,
        shown,
        " ..." if len(applied) > 4 else "",
    )


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
        )
        if self.replicate_shared_expert and not self.is_sequence_parallel:
            # Reduce routed outputs before adding replicated shared outputs.
            # SP then slices the result to avoid summing shared outputs again via RS.
            self.experts.moe_config.skip_final_all_reduce = False
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)


def get_qsa_topk_buffer_width(config: Qwen4ExpTextConfig) -> int:
    """Selected indices, including the open group's tail, plus a valid count."""
    return config.indexer_budget + config.indexer_compress_ratio


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.layer_idx = extract_layer_index(prefix)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.ple: Qwen4ExpPLELayer | None = None
        # A dense variant may have no PLE.
        ple_layer_ids = getattr(config, "ple_layer_ids", None) or []
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
                use_sequence_parallel=self.use_hc_sequence_parallel,
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=not self.use_hc_sequence_parallel,
                overlap_ba_proj=True,
            )
        elif layer_type in _QSA_LAYER_TYPES:
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
            else:
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")


        # Dense gated MLP (gate_up/down, as upstream before vllm PR 57387) where the
        # config selects it; MoE (Flash-Next) otherwise, built as upstream does.
        self.is_moe_layer = is_moe_layer(config, self.layer_idx)
        self.mlp: Qwen4ExpSparseMoeBlock | Qwen4ExpMegaMoeBlock | Qwen3NextMLP
        if not self.is_moe_layer:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=dense_intermediate_size(config),
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=not self.use_hc_sequence_parallel,
                prefix=f"{prefix}.mlp",
            )
        elif vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS:
            self.mlp = Qwen4ExpMegaMoeBlock(vllm_config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = Qwen4ExpSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
                reduce_results=not self.use_hc_sequence_parallel,
            )

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,

        tap_out: list[torch.Tensor] | None = None,
        # None = the static flag
        hc_sp: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if prev_block_output is None:
            assert prev_injection is None
        # Per-entry SP layout
        sp = self.use_hc_sequence_parallel if hc_sp is None else hc_sp
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
                sp=sp,
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if sp:
            # Positions retain the full token axis for both text and MRoPE inputs.
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]

        if tap_out is not None:
            # A copy: the mix output can sit in a workspace the next kernels reuse.
            tap_out.append(block_input.clone())
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type in _QSA_LAYER_TYPES:
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        mlp_hc = self.mlp_hyper_connection
        if sp:
            attn_out = sp_reduce_scatter(attn_out)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )

        if self.use_sequence_parallel and self.is_moe_layer:
            # MoE consumes local tokens and returns complete local outputs.
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
        else:
            if sp:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            mlp_out = self.mlp(block_input)
            # qwen4-hcsp-prefill sp
            if sp and not self.is_moe_layer:
                # Dense down_proj skips its all-reduce under HC SP: partial sums.
                mlp_out = sp_reduce_scatter(mlp_out)
            elif sp:
                assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                # Only sum partial outputs. Reduced outputs already include all ranks.
                mlp_out = (
                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
        return hidden_states, mlp_out, injection


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, (Qwen4ExpSparseMoeBlock, Qwen4ExpMegaMoeBlock)
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "deepstack_input_embeds": 0,
    }
)
class Qwen4ExpModel(nn.Module, EagleModelMixin):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER
    # DFlash2 taps completed layer outputs (aux layer L = output of layer L-1),
    # averaged over the hyper-connection streams; PP stages relay them.
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type in _QSA_LAYER_TYPES
            and getattr(config, "indexer_n_heads", None) is not None
        )
        # The host table below is resolved for
        # this family's target architecture (vllm/merlin/envs.py).
        validate_qsa_block_topk(config)

        self.dflash_tap = resolve_dflash_tap(vllm_config)
        # Port of vllm-project/vllm#72846:
        # the last PP rank keeps the input embedding for the MTP drafter, which
        # has none of its own, in host memory under the same setting as the
        # first rank. Other drafters (DFlash2) keep their own handling.
        owns_embed_tokens = get_pp_group().is_first_rank or (
            getattr(vllm_config.speculative_config, "method", None) == "mtp"
            and spec_decode_needs_target_embed(vllm_config)
        )
        self.uses_host_embed_table = owns_embed_tokens and (
            should_use_host_embed_table("Qwen4ExpForCausalLM")
        )
        if self.uses_host_embed_table and getattr(
            config, "tie_word_embeddings", False
        ):
            # On by default now: a tied checkpoint
            # keeps its table on the GPU unless VLLM_HOST_EMBED_TABLE=1 was explicit.
            from vllm import envs as _envs

            if _envs.VLLM_HOST_EMBED_TABLE is not True:
                from vllm.merlin.stand_down import stand_down

                stand_down(
                    logger, "VLLM_HOST_EMBED_TABLE",
                    "the checkpoint ties the embedding to the LM head",
                    "the embedding table stays on the GPU",
                )
                self.uses_host_embed_table = False
        if self.uses_host_embed_table and getattr(
            config, "tie_word_embeddings", False
        ):
            raise ValueError(
                "VLLM_HOST_EMBED_TABLE=1 is incompatible with "
                "tie_word_embeddings=True"
            )
        self.embed_tokens: VocabParallelEmbedding | PPMissingLayer
        if owns_embed_tokens:
            embedding_cls = (
                PinnedHostVocabParallelEmbedding
                if self.uses_host_embed_table
                else VocabParallelEmbedding
            )
            self.embed_tokens = embedding_cls(self.vocab_size, config.hidden_size)
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
            )

        # This stage's QSA layers share
        # one top-k index buffer (vllm/merlin/qsa_shared_index.py).
        from vllm.merlin.qsa_shared_index import shared_qsa_index_buffers

        with shared_qsa_index_buffers(f"{prefix}.layers"):
            self.start_layer, self.end_layer, self.layers = make_layers(
                config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
            )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen4ExpSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def process_weights_after_loading(self) -> None:
        # The target model has no model-level
        # topk_indices_buffer (each stage's QSA layers share one via
        # vllm/merlin/qsa_shared_index.py), so only the MTP hidden buffer is here.
        buffers = (self._mtp_hidden_buffer,)
        if all(buffer is None or not buffer.is_meta for buffer in buffers):
            return
        # A PP stage may have no resident weights. Pinned PLE tables live on CPU.
        device = next((p.device for p in self.parameters() if p.is_cuda), None)
        if device is None:
            return
        for buffer in buffers:
            if buffer is not None and buffer.is_meta:
                torch.utils.swap_tensors(
                    buffer, torch.empty_like(buffer, device=device)
                )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @staticmethod
    def _start_layer_ple_prefetch(
        layer: nn.Module,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> None:
        """Start a layer's PLE prefetch when the required inputs exist."""
        ple: Qwen4ExpPLELayer | None = getattr(layer, "ple", None)
        if ple is None:
            return
        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        ple.start_prefetch(input_ids, query_start_loc, ngram_context)

    # Forward's body, shared with the
    # prefill SP entry (vllm/merlin/qwen4_hcsp_prefill.py), which passes True.
    def _forward_impl(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        *,
        hc_sp: bool,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if hc_sp:
                if (
                    self.use_sequence_parallel
                    and envs.VLLM_MOE_SKIP_PADDING
                    and is_forward_context_available()
                ):
                    forward_context = get_forward_context()
                    forward_context.is_padding = sp_padding_mask(
                        forward_context.is_padding, hidden_states
                    )
                hidden_states = sp_shard(hidden_states)
            # Expand only the local token rows when SP is enabled. cat hits a
            # vectorized copy path; repeat lowers to a slow broadcast copy.
            hidden_states = torch.cat([hidden_states] * self.config.hc_count, dim=-1)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        # Taps from earlier PP stages, then this stage's (DFlash2 only).
        remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
        aux_hidden_states: list[torch.Tensor] = []

        tap_block_input = self.dflash_tap == "block_input"
        block_output = None
        injection = None
        last_layer = None
        if self.start_layer < self.end_layer:
            self._start_layer_ple_prefetch(
                self.layers[self.start_layer],
                input_ids,
                query_start_loc,
                ngram_context,
            )
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            if layer_idx + 1 < self.end_layer:
                self._start_layer_ple_prefetch(
                    self.layers[layer_idx + 1],
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                # Aux layer L is layer L's input
                tap_out=(
                    aux_hidden_states
                    if tap_block_input and layer_idx in self.aux_hidden_state_layers
                    else None
                ),
                hc_sp=hc_sp,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if hc_sp:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed
            # The stream-mean tap reads layer L - 1's output
            if not tap_block_input and (layer_idx + 1) in self.aux_hidden_state_layers:
                aux_hidden_states.append(
                    self._aux_hidden_state(
                        layer, hidden_states, block_output, injection
                    )
                )

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if hc_sp:
            if self._mtp_hidden_buffer is not None:
                # Gather LM-head and MTP states together when both are needed.
                hidden_size = self.config.hidden_size
                packed_hidden_states = torch.cat(
                    [sample_hidden_states, multi_hidden], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)[
                    :full_num_tokens
                ]
                sample_hidden_states, multi_hidden = packed_hidden_states.split(
                    [hidden_size, self.config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ]
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if self.aux_hidden_state_layers:
            # Attention inputs are already full rows
            if (
                hc_sp
                and aux_hidden_states
                and not tap_block_input
            ):
                hidden_size = self.config.hidden_size
                packed_aux = sp_all_gather(torch.cat(aux_hidden_states, dim=-1))[
                    :full_num_tokens
                ]
                aux_hidden_states = list(packed_aux.split(hidden_size, dim=-1))
            return sample_hidden_states, remote_aux + aux_hidden_states
        return sample_hidden_states

    # The replicated entry: the static flag
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self._forward_impl(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            hc_sp=self.use_hc_sequence_parallel,
        )

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # Under HC-SP the relayed taps would be row-sharded; only the last
        # stage's own taps are gathered, so refuse the combination.
        if layers and self.use_hc_sequence_parallel and get_pp_group().world_size > 1:
            raise NotImplementedError(
                "Qwen4Exp aux hidden-state capture does not support HC sequence "
                "parallel together with pipeline parallel"
            )

        # An attention-input tap reads layer L itself, so L must be a layer.
        if self.dflash_tap == "block_input" and any(
            not 0 <= layer < self.config.num_hidden_layers for layer in layers
        ):
            raise ValueError(
                f"DFlash attention-input taps {tuple(layers)} need layers in "
                f"[0, {self.config.num_hidden_layers - 1}]"
            )
        super()._set_aux_hidden_state_layers(layers)

    # block_input taps layer_idx in
    # [start_layer, end_layer), so a tap at start_layer belongs to this stage
    # (bisect_left), unlike streams_mean's (start_layer, end_layer].
    def _cache_aux_pp_layout(self) -> None:
        if self.dflash_tap != "block_input":
            super()._cache_aux_pp_layout()
            return
        from vllm.distributed.parallel_state import (
            get_pp_group as _get_pp_group,
            model_parallel_is_initialized,
        )
        from vllm.merlin.qwen4_pp_aux import aux_boundary_index

        if not model_parallel_is_initialized():
            return
        pp = _get_pp_group()
        if pp.world_size < 2 or pp.is_first_rank:
            return
        self._aux_slot_base_cached = aux_boundary_index(
            self.aux_hidden_state_layers, self.start_layer, block_input=True
        )
        self._aux_first_local_layer = self.start_layer

    def aux_hidden_state_slot_keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if self.dflash_tap != "block_input":
            return super().aux_hidden_state_slot_keys()
        from vllm.distributed.parallel_state import get_pp_group as _get_pp_group
        from vllm.merlin.qwen4_pp_aux import stage_aux_slot_keys

        pp = _get_pp_group()
        return stage_aux_slot_keys(
            self.aux_hidden_state_layers,
            self.start_layer,
            self.end_layer,
            world_size=pp.world_size,
            is_first_rank=pp.is_first_rank,
            is_last_rank=pp.is_last_rank,
            block_input=True,
            key_prefix=self.AUX_HIDDEN_STATE_KEY,
        )

    def _aux_hidden_state(
        self,
        layer: "Qwen4ExpDecoderLayer",
        hidden_states: torch.Tensor,
        block_output: torch.Tensor | None,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        """One DFlash2 tap: the completed multi-stream layer output, mean over
        the hc_count streams -> [T, hidden_size].

        The pending combine is computed as a side value; the forward keeps its
        delayed-combine tuple, so target numerics do not change.
        """
        if block_output is not None:
            hidden_states = layer.mlp_hyper_connection.combine(
                hidden_states, block_output, injection
            )
        return hidden_states.unflatten(
            -1, (self.config.hc_count, self.config.hidden_size)
        ).mean(dim=-2)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        # The final HC mixer only exists on the last PP rank; earlier ranks
        # must drop its checkpoint weights instead of failing to place them.
        ignore_prefixes = (
            None
            if self.hyper_connection_mixer is not None
            else ["hyper_connection_mixer."]
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=mapper,
        )
        return loaded


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsEagle3,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
    SupportsReplaySSM,
):
    # The QSA indexer is not listed: quant configs read this mapping before the
    # model is built, and `Qwen4ExpQSAAttention` fuses `indexer.index_qk_proj`
    # into `qkv_proj` only when it is quantized like q/k/v.
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True
    # Fail loudly if any required parameter
    # is missing after shard filtering, including on quantized checkpoints.
    _strict_weights_track = True

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return is_unused_qwen4_target_weight(self, name)

    def verify_loaded_weights(self) -> None:
        _verify_gpu_ple_fp8_scales(self)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert_graph_profile_is_executable(vllm_config, role="target")
        assert_ple_mode(vllm_config, role="target")
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # has_compiled_submodule() (vllm/v1/worker/gpu/cudagraph_utils.py) is what
        # capture actually tests; check the same property here.
        assert_compiled_submodule(self.model, vllm_config, role="target")
        # PP ownership: logits are computed on the last stage only.
        self.lm_head: ParallelLMHead | PPMissingLayer
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                # Upstream #70214 passes
                # quant_config here so an online quantization target reaches the
                # lm_head; ours stays unquantized (quality rule).
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        # Prefill-only SP entry, None when off
        from vllm.merlin import qwen4_hcsp_prefill

        self.hcsp_prefill = qwen4_hcsp_prefill.build(
            self, vllm_config, maybe_prefix(prefix, "model"), Qwen4ExpSparseMoeBlock
        )
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)
        if self.model_config.dtype == torch.bfloat16:
            # Precompile the fused HC down+SiLU kernels for every CUDA-graph
            # capture size in the fused dispatch range, so no CuTe-DSL JIT
            # happens during graph capture.
            request_hc_down_silu_warmup(
                vllm_config.compilation_config.cudagraph_capture_sizes or (),
                self.config.hc_lowrank,
                self.config.hc_count,
                self.config.hidden_size * self.config.hc_count,
            )

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen4ExpModel.
        # self.model below the threshold
        from vllm.merlin.qwen4_hcsp_prefill import forward_backbone

        return forward_backbone(
            self,
            positions.shape[-1],
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def _uses_gdn_recoverssm(cls, vllm_config: VllmConfig) -> bool:
        """One predicate for the replay record's shape AND dtype (they must
        agree for the MambaSpec)."""
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        from vllm.model_executor.layers.mamba.recoverssm_utils import uses_recoverssm

        return uses_recoverssm(vllm_config.cache_config, num_spec or 0)

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        dtypes: tuple[torch.dtype, ...] = (
            MambaStateDtypeCalculator.gated_delta_net_state_dtype(
                vllm_config.model_config.dtype,
                vllm_config.cache_config.mamba_cache_dtype,
                vllm_config.cache_config.mamba_ssm_cache_dtype,
                # No GDN ReplaySSM rings under
                # RecoverSSM (it rides on --use-replayssm with its own record).
                vllm_config.cache_config.use_replayssm
                and not vllm_config.cache_config.use_recoverssm,
            )
        )
        if cls._uses_gdn_recoverssm(vllm_config):  # replay record, fp32
            dtypes = (*dtypes, torch.float32)
        return dtypes

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        cache_config = vllm_config.cache_config
        shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
            # No GDN ReplaySSM rings under RecoverSSM
            cache_config.replayssm_buffer_len
            if cache_config.use_replayssm and not cache_config.use_recoverssm
            else None,
        )
        if cls._uses_gdn_recoverssm(
            vllm_config
        ):  # replay record [HV, spec_query_len, V + K + 1]
            shapes = (
                *shapes,
                (
                    hf_config.linear_num_value_heads // tp_size,
                    num_spec + 1,
                    hf_config.linear_value_head_dim + hf_config.linear_key_head_dim + 1,
                ),
            )
        return shapes

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        # Absent PLE needs neither its config nor its state.
        specs = (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),

        )

        if not getattr(vllm_config.model_config.hf_text_config, "ple_layer_ids", None):
            return specs
        return (*specs, MambaSpec(
            shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
            dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
            block_size=-1,
            tp_replicated=True,
        ))

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        _maybe_load_qsa_static_kv_scales(self)
        return loaded


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)

    # The checkpoint's processor needs remote code; build the stock one from its JSON
    def get_hf_processor(self, **kwargs: object):
        from vllm.models.qwen4_exp.common import processing as q4p

        model = self.ctx.model_config.model
        if not q4p.needs_local_processor(model):
            return super().get_hf_processor(**kwargs)
        tokenizer = self.ctx.tokenizer
        tokenizer = getattr(tokenizer, "transformers_tokenizer", tokenizer)
        return q4p.build_qwen4_processor(model, tokenizer)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    SupportsHCSP,
    Qwen4ExpMixtureOfExperts,
    SupportsReplaySSM,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True
    # Fail loudly if any required parameter
    # is missing after shard filtering, including on quantized checkpoints.
    _strict_weights_track = True

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return is_unused_qwen4_target_weight(self, name)

    def verify_loaded_weights(self) -> None:
        _verify_gpu_ple_fp8_scales(self)

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "qkv_proj": Qwen4ExpForCausalLM.packed_modules_mapping["qkv_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        self._owns_vision_tower = (
            not self.language_model_only and get_pp_group().is_first_rank
        )
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = ()
        elif not self._owns_vision_tower:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = ()
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        # No deepstack buffers on later PP ranks of a
        # language-only model
        if (
            not get_pp_group().is_first_rank
            and not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
        ):
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def process_weights_after_loading(self) -> None:
        if self.use_deepstack and self.deepstack_input_embeds[0].is_meta:
            self.deepstack_input_embeds = [
                torch.zeros_like(embed, device=self.visual.device)
                for embed in self.deepstack_input_embeds
            ]

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        # language_model.model below the threshold
        from vllm.merlin.qwen4_hcsp_prefill import forward_backbone

        hidden_states = forward_backbone(
            self.language_model,
            positions.shape[-1],
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        _maybe_load_qsa_static_kv_scales(self)
        return loaded

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(  # type: ignore[override]
        cls,
        vllm_config: VllmConfig,
    ) -> MambaStateShapes:
        # GDN RecoverSSM adds a third state (the replay record) to Qwen3.5's two.
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
