# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Qwen4 HyperConnection DFlash2 draft model for DMTP speculative decoding."""

from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config

from vllm import _custom_ops as ops, envs
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.merlin.dflash_sm86_linear import (
    Sm86DraftLMHeadProxy,
    install_sm86_draft_linear,
    sm86_draft_linear,
    sm86_draft_linear_enabled,
)
from vllm.merlin.envs import read_registered
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
from vllm.multimodal.inputs import NestedTensors
from vllm.platforms import current_platform
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.v1.attention.backend import AttentionType

from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTPSpeculatorConfig

from .qwen3 import Qwen3MLP
from .qwen3_dflash import DFlashQwen3ForCausalLM, _get_dflash_fc_input_size, _resolve_layer_attention
from .qwen3_dflash2 import CandidateSelector, DFlashGroupedConv
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    maybe_prefix,
    process_eagle_weight,
)

logger = init_logger(__name__)


def _resolve_dmtp_rope_parameters(config: Any) -> dict[str, Any]:
    """Merge rope_parameters / rope_scaling and dflash_config MRoPE settings."""
    raw = getattr(config, "rope_parameters", None)
    if not isinstance(raw, Mapping):
        raw = getattr(config, "rope_scaling", None)
    params: dict[str, Any] = dict(raw) if isinstance(raw, Mapping) else {}
    dflash_config = getattr(config, "dflash_config", None) or {}
    params.setdefault("rope_type", "default")
    rope_theta = getattr(config, "rope_theta", None)
    if rope_theta is not None:
        params.setdefault("rope_theta", float(rope_theta))
    partial = dflash_config.get(
        "partial_rotary_factor",
        getattr(config, "partial_rotary_factor", dflash_config.get("rotary_percent")),
    )
    if partial is not None:
        params.setdefault("partial_rotary_factor", float(partial))
    if "mrope_section" in dflash_config:
        params.setdefault("mrope_section", list(dflash_config["mrope_section"]))
    if "mrope_interleaved" in dflash_config:
        params.setdefault("mrope_interleaved", bool(dflash_config["mrope_interleaved"]))
    return params


def _resolve_dmtp_layer_attention(
    config: Any, layer_idx: int
) -> tuple[int | None, bool]:
    """Resolve ``(sliding_window, causal)`` with optional DMTP layer-4 SWA cap."""
    sliding_window, causal = _resolve_layer_attention(config, layer_idx)
    l4_swa = read_registered("MERLIN_DMTP_L4_SWA")
    if sliding_window is None and l4_swa > 0:
        sliding_window = l4_swa
    return sliding_window, causal


class FrozenT1LowRankResidualConditioner(nn.Module):
    """Add low-rank projected native-MTP hidden state onto DMTP slot 1.

    Note: ``mtp_prefix_conditioner.norm`` uses standard RMSNorm (NOT
    zero-centered GemmaRMSNorm) and ``down_proj -> proj`` has no SiLU.
    """

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        eps: float,
        params_dtype: torch.dtype,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=eps, dtype=params_dtype)
        self.down_proj = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "down_proj"),
            return_bias=False,
        )
        self.proj = ReplicatedLinear(
            rank,
            hidden_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "proj"),
            return_bias=False,
        )

    def forward(self, mtp_hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            mtp_hidden_states.is_cuda
            and mtp_hidden_states.is_contiguous()
            and mtp_hidden_states.dtype in (torch.bfloat16, torch.float16)
            and self.norm.weight.dtype == mtp_hidden_states.dtype
            and not envs.VLLM_BATCH_INVARIANT
        ):
            normed = torch.empty_like(mtp_hidden_states)
            ops.rms_norm(
                normed,
                mtp_hidden_states,
                self.norm.weight,
                self.norm.variance_epsilon,
            )
        else:
            normed = self.norm(mtp_hidden_states)
        return self.proj(self.down_proj(normed))


class DFlash2Qwen4HCAttention(nn.Module):
    """Non-causal GQA with GemmaRMSNorm Q/K, partial interleaved MRoPE, and sigmoid output gate."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict[str, Any],
        max_position: int = 262144,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        attention_bias: bool = False,
        add_swa_attention_sink_bias: bool = False,
        v_scale: float | None = None,
        sliding_window: int | None = None,
        causal: bool = False,
        is_neox_style: bool = True,
        use_attn_output_gate: bool = True,
        params_dtype: torch.dtype | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
    ) -> None:
        super().__init__()
        self.layer_name = prefix
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.v_scale = v_scale
        self.causal = causal
        self.sliding_window = sliding_window

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=attention_bias,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.output_gate_proj = (
            ColumnParallelLinear(
                hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                params_dtype=params_dtype,
                quant_config=quant_config,
                prefix=f"{prefix}.output_gate_proj",
                return_bias=False,
            )
            if use_attn_output_gate
            else None
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=attention_bias,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            is_neox_style=is_neox_style,
            rope_parameters=rope_parameters,
            dtype=params_dtype,
        )
        self.attention_sink_bias = (
            make_attention_sink(self.num_heads) if add_swa_attention_sink_bias else None
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
            sinks=self.attention_sink_bias,
        )
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx1x
            from vllm.v1.attention.backends.rocm_segmented_attn import (
                RocmSegmentedAttentionImpl,
            )

            if on_gfx1x() and isinstance(self.attn.impl, RocmSegmentedAttentionImpl):
                self.attn.segmented_causal = causal
                speculative_config = get_current_vllm_config().speculative_config
                if (
                    speculative_config is not None
                    and speculative_config.num_speculative_tokens is not None
                ):
                    self.attn.segmented_query_limit = (
                        speculative_config.num_speculative_tokens + 1
                    )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q_shape, k_shape = q.shape, k.shape
        q = self.q_norm(
            q.view(*q_shape[:-1], self.num_heads, self.head_dim)
        ).view(q_shape)
        k = self.k_norm(
            k.view(*k_shape[:-1], self.num_kv_heads, self.head_dim)
        ).view(k_shape)

        q, k = self.rotary_emb(positions, q, k)
        if self.v_scale is not None:
            v = v * self.v_scale
        attn_output = self.attn(q, k, v)
        if self.output_gate_proj is not None:
            gate = torch.sigmoid(self.output_gate_proj(hidden_states))
            attn_output = attn_output * gate
        output, _ = self.o_proj(attn_output)
        return output


class DFlash2Qwen4HCDecoderLayer(nn.Module):
    """HyperConnection + DFlashGroupedConv decoder layer with delayed combine."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config: Qwen3Config,
        hc_config: HyperConnectionConfig,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=10000000.0)
        dflash_config = getattr(config, "dflash_config", None) or {}
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None

        sliding_window, causal = _resolve_dmtp_layer_attention(config, layer_idx)
        rope_parameters = _resolve_dmtp_rope_parameters(config)
        is_neox_style = bool(
            dflash_config.get(
                "rope_is_neox_style", getattr(config, "is_neox_style", True)
            )
        )
        add_swa_sink_bias = bool(
            dflash_config.get(
                "attention_sink_bias",
                getattr(config, "add_swa_attention_sink_bias", False),
            )
        )
        params_dtype = vllm_config.model_config.dtype

        self.attn_hc = GatedResidual(
            hc_config, use_combine=True, prefix=maybe_prefix(prefix, "attn_hc")
        )
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(dflash_config["conv_kernel_size"]),
            group_size=int(dflash_config["conv_group_size"]),
            block_size=int(
                dflash_config.get(
                    "block_size", 1 + (speculative_config.num_speculative_tokens or 7)
                )
            ),
            params_dtype=params_dtype,
            quant_config=quant_config,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.self_attn = DFlash2Qwen4HCAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_parameters=rope_parameters,
            max_position=config.max_position_embeddings,
            head_dim=getattr(config, "head_dim", None),
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config, "attention_bias", False),
            add_swa_attention_sink_bias=add_swa_sink_bias,
            v_scale=dflash_config.get("attention_value_scale"),
            sliding_window=sliding_window,
            causal=causal,
            is_neox_style=is_neox_style,
            use_attn_output_gate=bool(dflash_config.get("use_attn_output_gate", True)),
            params_dtype=params_dtype,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            attn_type=AttentionType.DECODER,
        )
        self.mlp_hc = GatedResidual(
            hc_config, use_combine=True, prefix=maybe_prefix(prefix, "mlp_hc")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "mlp"),
        )
        clip = dflash_config.get("clip_mlp_output")
        self.clip_mlp_output = float(clip) if clip is not None and float(clip) > 0 else None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None = None,
        prev_injection: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if prev_block_output is None:
            hidden_states, block_in, injection = self.attn_hc.mix(hidden_states)
        else:
            hidden_states, block_in, injection = self.attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        mixed_attn, attn_c1 = self.attention_conv.prepare(block_in)
        attn_out = self.self_attn(positions=positions, hidden_states=mixed_attn)
        attn_out = self.attention_conv.finish(attn_out, attn_c1)

        hidden_states, block_in, injection = self.mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        mixed_mlp, mlp_c1 = self.mlp_conv.prepare(block_in)
        mlp_out = self.mlp(mixed_mlp)
        mlp_out = self.mlp_conv.finish(mlp_out, mlp_c1)
        if self.clip_mlp_output is not None:
            mlp_out = mlp_out.clamp(-self.clip_mlp_output, self.clip_mlp_output)
        return hidden_states, mlp_out, injection


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "input_embeds": 0,
    }
)
class DFlash2Qwen4HCModel(nn.Module):
    """5-layer HyperConnection DFlash2 draft model with MRoPE & CandidateSelector."""

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
            ".attn_hc.input_mix_weight_down": (
                ".attn_hc.input_mix_weight_down_block_inject",
                0,
            ),
            ".attn_hc.block_inject_weight": (
                ".attn_hc.input_mix_weight_down_block_inject",
                1,
            ),
            ".mlp_hc.input_mix_weight_down": (
                ".mlp_hc.input_mix_weight_down_block_inject",
                0,
            ),
            ".mlp_hc.block_inject_weight": (
                ".mlp_hc.input_mix_weight_down_block_inject",
                1,
            ),
        },
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.config = speculative_config.draft_model_config.hf_config
        self.vocab_size = self.config.vocab_size
        self.quant_config = get_draft_quant_config(vllm_config)
        params_dtype = vllm_config.model_config.dtype
        drafter_config = dict(getattr(self.config, "dflash_config", None) or {})
        self.use_aux_hidden_state = drafter_config.get(
            "use_aux_hidden_state",
            getattr(self.config, "use_aux_hidden_state", True),
        )
        self.input_embedding_scale = float(
            drafter_config.get("input_embedding_scale", 1.0)
        )
        self.block_size = int(drafter_config.get("block_size", 8))
        self.mtp_t1_input_slot = int(drafter_config.get("mtp_t1_input_slot", 1))
        self.scored_query_slots = list(
            drafter_config.get("scored_query_slots", [1, 2, 3, 4, 5, 6])
        )
        self.hc_count = int(drafter_config["hc_count"])
        self.has_separate_mask_embedding = False
        self.loaded_embed_tokens = False
        self.mask_token_id = drafter_config.get(
            "mask_token_id", getattr(self.config, "mask_token_id", None)
        )

        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.register_buffer(
            "mask_embedding",
            torch.zeros(self.config.hidden_size, dtype=params_dtype),
            persistent=False,
        )

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.config.hidden_size,
            params_dtype=params_dtype,
            hc_lowrank=int(drafter_config["hc_lowrank"]),
            rms_norm_eps=self.config.rms_norm_eps,
            hc_per_branch_norm=bool(drafter_config.get("hc_per_branch_norm", True)),
        )
        current_vllm_config = get_current_vllm_config()
        self.layers = nn.ModuleList(
            [
                DFlash2Qwen4HCDecoderLayer(
                    current_vllm_config,
                    config=self.config,
                    hc_config=hc_config,
                    layer_idx=layer_idx,
                    cache_config=current_vllm_config.cache_config,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, f"layers.{layer_idx + start_layer_id}"),
                )
                for layer_idx in range(self.config.num_hidden_layers)
            ]
        )
        if self.use_aux_hidden_state:
            self.fc = ReplicatedLinear(
                input_size=_get_dflash_fc_input_size(vllm_config),
                output_size=self.config.hidden_size,
                bias=False,
                params_dtype=params_dtype,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "fc"),
                return_bias=False,
            )
        # Checkpoint config specifies zero_centered_gamma.hidden_norm = true.
        self.hidden_norm = GemmaRMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )
        # mtp_prefix_conditioner.norm keeps standard gamma (zero_centered = false).
        self.mtp_prefix_conditioner = FrozenT1LowRankResidualConditioner(
            hidden_size=self.config.hidden_size,
            rank=int(drafter_config.get("mtp_t1_residual_rank", 256)),
            eps=float(drafter_config.get("mtp_t1_residual_eps", self.config.rms_norm_eps)),
            params_dtype=params_dtype,
            prefix=maybe_prefix(prefix, "mtp_prefix_conditioner"),
        )
        self.hc_mixer = GatedResidual(
            hc_config,
            use_combine=False,
            prefix=maybe_prefix(prefix, "hc_mixer"),
        )
        with set_model_tag("dflash2_candidate_selector"):
            self.candidate_selector = CandidateSelector(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                rank=int(drafter_config["selector_rank"]),
                top_k=int(drafter_config["selector_top_k"]),
                params_dtype=params_dtype,
                prefix=maybe_prefix(prefix, "candidate_selector"),
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embed_tokens(input_ids)
        if self.has_separate_mask_embedding and self.mask_token_id is not None:
            is_mask = (input_ids == self.mask_token_id).unsqueeze(-1)
            embeds = torch.where(is_mask, self.mask_embedding.to(embeds.dtype), embeds)
        return embeds * self.input_embedding_scale

    def apply_mtp_prefix_conditioner(
        self,
        embeds: torch.Tensor,
        mtp_hidden_states: torch.Tensor,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        bs = self.block_size
        slot = self.mtp_t1_input_slot
        if embeds.shape[0] % bs != 0:
            raise ValueError(
                f"DMTP query embeds rows ({embeds.shape[0]}) must divide block_size={bs}."
            )
        num_blocks = embeds.shape[0] // bs
        if mtp_hidden_states.shape[0] != num_blocks:
            raise ValueError(
                f"Expected {num_blocks} MTP hidden rows for {embeds.shape[0]} "
                f"query rows, got {mtp_hidden_states.shape[0]}."
            )
        delta = self.mtp_prefix_conditioner(mtp_hidden_states)
        out = embeds if inplace else embeds.clone()
        out.view(num_blocks, bs, self.config.hidden_size)[:, slot].add_(delta)
        return out

    def _build_fused_kv_buffers(self) -> None:
        layers_attn = [layer.self_attn for layer in self.layers]
        attn0 = layers_attn[0]
        has_bias = attn0.qkv_proj.bias is not None
        self._context_qkv_projs = [a.qkv_proj for a in layers_attn]
        self._context_q_sizes = [a.q_size for a in layers_attn]
        self._context_kv_sizes = [a.kv_size for a in layers_attn]
        self._context_attns = layers_attn
        if all(
            isinstance(proj.quant_method, UnquantizedLinearMethod)
            for proj in self._context_qkv_projs
        ):
            k_weights = [
                a.qkv_proj.weight[a.q_size : a.q_size + a.kv_size]
                for a in layers_attn
            ]
            v_weights = [
                a.qkv_proj.weight[a.q_size + a.kv_size :]
                for a in layers_attn
            ]
            self._fused_kv_weight: torch.Tensor | None = torch.cat(
                k_weights + v_weights, dim=0
            )
            if has_bias:
                k_biases = [
                    a.qkv_proj.bias[a.q_size : a.q_size + a.kv_size]
                    for a in layers_attn
                ]
                v_biases = [
                    a.qkv_proj.bias[a.q_size + a.kv_size :]
                    for a in layers_attn
                ]
                self._fused_kv_bias: torch.Tensor | None = torch.cat(
                    k_biases + v_biases, dim=0
                )
            else:
                self._fused_kv_bias = None
        else:
            self._fused_kv_weight = None
            self._fused_kv_bias = None

        self._fused_k_norm_weights = torch.cat(
            [a.k_norm.weight.repeat(attn0.num_kv_heads) for a in layers_attn],
            dim=0,
        ).contiguous()
        self._k_norm_eps = attn0.k_norm.variance_epsilon
        self._same_k_norm_eps = all(
            a.k_norm.variance_epsilon == self._k_norm_eps
            and a.num_kv_heads == attn0.num_kv_heads
            for a in layers_attn
        )

        self._rotary_emb = attn0.rotary_emb
        assert isinstance(self._rotary_emb, MRotaryEmbedding)
        self._num_attn_layers = len(layers_attn)
        self._kv_size = attn0.kv_size
        self._head_dim = attn0.head_dim
        self._num_kv_heads = attn0.num_kv_heads
        self._attn_layers = [layer.self_attn.attn for layer in self.layers]

    def _compute_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_num_attn_layers"):
            self._build_fused_kv_buffers()

        num_ctx = context_states.shape[0]
        num_layers = self._num_attn_layers
        nkv = self._num_kv_heads
        hd = self._head_dim
        use_cuda_hc = (
            current_platform.is_cuda()
            and context_states.is_cuda
            and not envs.VLLM_BATCH_INVARIANT
        )
        if use_cuda_hc:
            from vllm.models.qwen4_exp.nvidia.ops.hc import grouped_gemma_rmsnorm

        if use_cuda_hc and context_states.ndim == 2 and context_states.stride(1) == 1:
            normed_ctx = grouped_gemma_rmsnorm(
                context_states,
                self.hidden_norm.weight.data,
                self.hidden_norm.variance_epsilon,
                1,
            )
        else:
            normed_ctx = self.hidden_norm(context_states)

        if self._fused_kv_weight is not None:
            if self._fused_kv_bias is None and sm86_draft_linear_enabled():
                all_kv_flat = sm86_draft_linear(normed_ctx, self._fused_kv_weight)
            else:
                all_kv_flat = F.linear(
                    normed_ctx, self._fused_kv_weight, self._fused_kv_bias
                )
            total_kv = num_layers * nkv * hd
            all_k_flat = all_kv_flat[:, :total_kv]
            all_v = (
                all_kv_flat[:, total_kv:]
                .view(num_ctx, num_layers, nkv, hd)
                .permute(1, 0, 2, 3)
                .contiguous()
            )
        else:
            k_list = []
            v_list = []
            for proj, q_size, kv_size in zip(
                self._context_qkv_projs,
                self._context_q_sizes,
                self._context_kv_sizes,
                strict=True,
            ):
                qkv, _ = proj(normed_ctx)
                k_list.append(qkv[:, q_size : q_size + kv_size])
                v_list.append(qkv[:, q_size + kv_size :].view(num_ctx, nkv, hd))
            all_k_flat = torch.cat(k_list, dim=-1)
            all_v = torch.stack(v_list, dim=0).contiguous()

        # Apply per-layer zero-centered GemmaRMSNorm on K.
        if (
            use_cuda_hc
            and all_k_flat.is_cuda
            and all_k_flat.stride(1) == 1
            and self._same_k_norm_eps
        ):
            k_ctx_major = grouped_gemma_rmsnorm(
                all_k_flat,
                self._fused_k_norm_weights,
                self._k_norm_eps,
                num_layers * nkv,
            ).view(num_ctx, num_layers * nkv, hd)
        else:
            all_k = all_k_flat.view(num_ctx, num_layers, nkv, hd).permute(1, 0, 2, 3)
            all_k_normed = torch.stack(
                [
                    attn.k_norm(all_k[i])
                    for i, attn in enumerate(self._context_attns)
                ],
                dim=0,
            )
            k_ctx_major = all_k_normed.permute(1, 0, 2, 3).reshape(
                num_ctx, num_layers * nkv, hd
            )

        # Apply partial interleaved 1D or 3D MRoPE across all layers in one pass.
        rotary_emb = self._rotary_emb
        assert isinstance(rotary_emb, MRotaryEmbedding)
        cos_sin_cache = rotary_emb._match_cos_sin_cache_dtype(k_ctx_major)
        cos_sin = cos_sin_cache[context_positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        if context_positions.ndim == 2:
            assert rotary_emb.mrope_section
            if rotary_emb.mrope_interleaved:
                cos = apply_interleaved_rope(cos, rotary_emb.mrope_section)
                sin = apply_interleaved_rope(sin, rotary_emb.mrope_section)
            else:
                cos = torch.cat(
                    [
                        m[i]
                        for i, m in enumerate(
                            cos.split(rotary_emb.mrope_section, dim=-1)
                        )
                    ],
                    dim=-1,
                )
                sin = torch.cat(
                    [
                        m[i]
                        for i, m in enumerate(
                            sin.split(rotary_emb.mrope_section, dim=-1)
                        )
                    ],
                    dim=-1,
                )

        rotary_dim = rotary_emb.rotary_dim
        k_rot = rotary_emb.apply_rotary_emb(k_ctx_major[..., :rotary_dim], cos, sin)
        k_full = torch.cat((k_rot, k_ctx_major[..., rotary_dim:]), dim=-1)
        all_k_roped = (
            k_full.view(num_ctx, num_layers, nkv, hd)
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        return normed_ctx, all_k_roped, all_v

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        _, all_k_final, all_v = self._compute_context_kv(
            context_states, context_positions
        )
        if context_slot_mapping is None:
            return
        v_scale = self._context_attns[0].v_scale
        if v_scale is not None:
            all_v = all_v * v_scale

        per_layer = isinstance(context_slot_mapping, (list, tuple))
        for i, attn in enumerate(self._attn_layers):
            slot_mapping = (
                context_slot_mapping[i] if per_layer else context_slot_mapping
            )
            if slot_mapping is None:
                continue
            attn.impl.do_kv_cache_update(
                attn,
                all_k_final[i],
                all_v[i],
                attn.kv_cache,
                slot_mapping,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)

        hidden_states = input_embeds.repeat(1, self.hc_count)
        prev_out: torch.Tensor | None = None
        prev_inj: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, prev_out, prev_inj = layer(
                positions=positions,
                hidden_states=hidden_states,
                prev_block_output=prev_out,
                prev_injection=prev_inj,
            )
        _, output, _ = self.hc_mixer.combine_and_mix(
            hidden_states, prev_out, prev_inj
        )
        return output


class DFlash2Qwen4HCForCausalLM(DFlashQwen3ForCausalLM):
    """DFlash2 HyperConnection drafter paired with native MTP for Qwen4 DMTP."""

    speculator_config_class = DMTPSpeculatorConfig
    model_cls = DFlash2Qwen4HCModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.draft_model_config = speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        if getattr(self.config, "draft_vocab_size", None) is None:
            self.config.draft_vocab_size = getattr(self.config, "vocab_size", None)
        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
        # Shift DMTP DFlash2 layer indices past target layers (0..N-1) and MTP (N).
        start_layer_id = (
            target_layer_num + 1 if speculative_config.is_dmtp() else target_layer_num
        )
        self.model = DFlash2Qwen4HCModel(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=maybe_prefix(prefix, "model"),
        )
        install_sm86_draft_linear(self.model)

        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.lm_head = ParallelLMHead(
            self.config.draft_vocab_size,
            self.config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            self.config.draft_vocab_size, scale=logit_scale
        )
        target_vocab_size = vllm_config.model_config.get_vocab_size()
        if self.config.draft_vocab_size != target_vocab_size:
            self.draft_id_to_target_id = nn.Parameter(
                torch.zeros(self.config.draft_vocab_size, dtype=torch.long),
                requires_grad=False,
            )
        else:
            self.draft_id_to_target_id = None

        draft_config = getattr(self.config, "dflash_config", None) or {}
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        self.candidate_logits_processor = LogitsProcessor(
            vllm_config.model_config.get_vocab_size(),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=softcap if softcap > 0 else None,
        )

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.model.use_aux_hidden_state:
            return hidden_states
        needs_squeeze = hidden_states.dim() == 1
        if needs_squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        expected = self.model.fc.input_size
        if hidden_states.shape[-1] != expected:
            raise ValueError(
                f"DMTP DFlash2 drafter expects {expected} concatenated aux hidden "
                f"features, got {hidden_states.shape[-1]}."
            )
        result = self.model.fc(
            hidden_states.to(self.model.fc.params_dtype)
            if isinstance(self.model.fc.quant_method, UnquantizedLinearMethod)
            else hidden_states
        )
        return result.squeeze(0) if needs_squeeze else result

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lm_head = (
            Sm86DraftLMHeadProxy(self.lm_head)
            if sm86_draft_linear_enabled()
            else self.lm_head
        )
        return self.candidate_logits_processor.get_top_k_tokens(
            lm_head, hidden_states, self.model.candidate_selector.top_k
        )

    def apply_mtp_prefix_conditioner(
        self,
        embeds: torch.Tensor,
        mtp_hidden_states: torch.Tensor,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        return self.model.apply_mtp_prefix_conditioner(
            embeds, mtp_hidden_states, inplace=inplace
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        model_weights: dict[str, torch.Tensor] = {}
        includes_draft_id_mapping = False
        includes_embed_tokens = False
        for raw_name, loaded_weight in weights:
            name = raw_name[6:] if raw_name.startswith("model.") else raw_name
            if "t2d" in name:
                continue
            if "d2t" in name:
                name = name.replace("d2t", "draft_id_to_target_id")
                includes_draft_id_mapping = True
            elif "lm_head" not in name:
                name = "model." + name
            if "embed_tokens" in name:
                includes_embed_tokens = True
            model_weights[name] = loaded_weight
            process_eagle_weight(self, name)

        orig_to_new_substr: dict[str, None] = {}
        if not includes_draft_id_mapping:
            orig_to_new_substr["draft_id_to_target_id"] = None
        if not includes_embed_tokens:
            orig_to_new_substr["embed_tokens"] = None
        self.model.loaded_embed_tokens = includes_embed_tokens
        if not self.model.use_aux_hidden_state:
            orig_to_new_substr["fc."] = None
        orig_to_new_substr["mask_embedding"] = None

        mapper = self.model.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr=orig_to_new_substr
        )
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(model_weights.items(), mapper=mapper)

        expected_params = {
            k
            for k, _ in self.named_parameters()
            if not (
                (not includes_embed_tokens and k.startswith("model.embed_tokens."))
                or k.startswith("lm_head.")
            )
        }
        missing = expected_params - loaded
        if missing:
            raise RuntimeError(
                f"DMTP draft weight load incomplete; missing {len(missing)} "
                f"parameters: {sorted(missing)[:8]}"
            )

        self.model._build_fused_kv_buffers()
        selector = self.model.candidate_selector
        if selector.host_codebooks:
            selector.refresh_host_views()
        return loaded
