# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Per-layer MLA projections with Flash's SWA/IndexPool selection.

Upstream #68296 ``hy_v4_flash/nvidia/attention.py`` with the Merlin sm_86 path
. On Hopper/Blackwell the layer binds
upstream's FlashMLA backends as before. Below compute capability 9 (and on the
CPU gate, where there is no device) upstream raised; Merlin instead builds the
indexer and the ``MLAAttention`` through ``vllm.models.hy_v4_flash.backend``
(the Hy4 Triton sparse/SWA backends, the DCP-aware IndexPool indexer) with the
single-owner DCP sink (hy4-dcp-sink). That path keeps the ``.mla_attn`` KV
layer names the 3.0.2.2 KV specs, pins and tests use.
"""

from copy import deepcopy

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.hpc import hpc_gated_mla_gemm, hpc_gated_mla_supported
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.hy_v4.nvidia.attention import HYV4MLAAttention
from vllm.models.hy_v4_flash.configs import SLIDING_ATTENTION
from vllm.platforms import current_platform

_RUNTIME_QUANT = object()


def merlin_ampere_path() -> bool:
    """below sm_90 (or no device: the CPU
    gate) the layer runs the Hy4 Triton backends instead of FlashMLA."""
    capability = current_platform.get_device_capability()
    return capability is None or capability.major < 9


def build_attention_parts(**kwargs):
    """The Merlin sm_86 indexer + MLA factory (monkeypatched by the CPU gate)."""
    from vllm.models.hy_v4_flash.backend import build_attention_parts as build

    return build(**kwargs)


class HYV4FlashMLAAttention(MLAAttention):
    # FlashSWABackend indexes live pages and forces the paged FP8 kernel.
    supports_fp8_ds_mla_sliding_window = True


class HYV4FlashAttention(HYV4MLAAttention):
    q_a_layernorm: RMSNorm
    q_b_proj: ColumnParallelLinear
    kv_a_proj_with_mqa: ReplicatedLinear
    linear_gate: ColumnParallelLinear

    def __init__(
        self,
        vllm_config,
        config,
        layer_idx,
        topk_indices_buffer,
        prefix,
        *,
        quant_config=_RUNTIME_QUANT,
    ):
        nn.Module.__init__(self)
        # Frozen here (before any capture); the
        # helper module is imported and used only when the flag is on.
        from vllm.merlin.envs import read_registered

        self.fuse_attn_gate = bool(read_registered("MERLIN_HY4_ATTN_GATE"))
        # Preserve the breakable output address.
        self.mla_output_buffer = bool(read_registered("MERLIN_HY4_MLA_OUTPUT_BUFFER"))
        self._residual_fusion = None
        self._attn_gate_cap = None
        if self.fuse_attn_gate:
            from vllm.merlin import hy4_residual_fusion
            from vllm.merlin.hy4_decode_cap import attention_gate_token_cap

            self._residual_fusion = hy4_residual_fusion
            # The model build runs under the engine config; the forward does not.
            self._attn_gate_cap = attention_gate_token_cap()
        self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
        self.config = deepcopy(config)
        self.config.rope_parameters = config.rope_for_layer(layer_idx)
        self.hidden_size = config.hidden_size
        self.layer_idx = self.layer_id = layer_idx
        self.prefix = prefix
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.max_position_embeddings = vllm_config.model_config.max_model_len
        self.num_heads = (
            config.swa_num_attention_heads
            if self.is_window_layer
            else config.num_attention_heads
        )
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.qk_nope_head_dim = (
            config.swa_qk_nope_head_dim
            if self.is_window_layer
            else config.qk_nope_head_dim
        )
        self.qk_rope_head_dim = (
            config.swa_qk_rope_head_dim
            if self.is_window_layer
            else config.qk_rope_head_dim
        )
        self.v_head_dim = (
            config.swa_v_head_dim if self.is_window_layer else config.v_head_dim
        )
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.is_sparse = self.create_indexer = True
        # A DFly2 draft layer reads the top-k indices the
        # speculator writes (#68296 hy_v4/nvidia/attention.py:317-336) and builds
        # no indexer; a target index layer copies its top-k into topk_snapshot.
        self.external_topk = bool(getattr(config, "dfly_external_topk", False))
        self.skip_topk = self.external_topk
        self.topk_snapshot = None
        self.topk_snapshot_width = 0  # (K + 1)
        self.gated_mla = config.gated_mla
        self.learnable_sink = config.learnable_sink
        self.merlin_ampere = merlin_ampere_path()
        capability = current_platform.get_device_capability()
        if not self.merlin_ampere and capability.major not in (9, 10):
            raise NotImplementedError(
                "Flash MLA requires Hopper or Blackwell data-center GPUs"
            )
        if self.kv_lora_rank != 512 or self.qk_rope_head_dim != 64:
            raise ValueError("Flash sparse MLA requires latent512 + rotary64 KV")
        if (
            not config.learnable_sink
            or not config.gated_mla
            or config.gating_type != "elementwise"
        ):
            raise ValueError("Flash requires learnable sinks and elementwise gated MLA")
        if any(
            getattr(config, name, None) is not None
            for name in ("gate_lora_rank", "o_lora_rank")
        ):
            raise ValueError("Flash requires direct gate/output projections")
        if (
            getattr(config, "gate_groups", 1) != 1
            or getattr(config, "o_groups", 1) != 1
            or getattr(config, "full_nope", False)
            or not getattr(config, "qk_norm", True)
        ):
            raise ValueError("Flash requires normalized ungrouped RoPE MLA")
        quant = vllm_config.quant_config if quant_config is _RUNTIME_QUANT else quant_config
        self.fused_qkv_a_proj = None
        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        self.use_hpc_gated_mla = not self.merlin_ampere and hpc_gated_mla_supported(
            config.gating_type, self.linear_gate
        )
        has_post_proj_norm = config.sandwich_norm and (
            self.is_window_layer or not config.dsa_skip_attn_post_norm
        )
        # With a post-projection norm, the all-reduce is fused into it.
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant,
            reduce_results=not has_post_proj_norm,
            prefix=f"{prefix}.o_proj",
        )
        rope_parameters = self.config.rope_parameters
        if self.merlin_ampere:
            # Text positions are identical along
            # all M-RoPE axes, so the 1-D rotary is exact for the text lane.
            rope_parameters = deepcopy(rope_parameters)
            rope_parameters.pop("mrope_section", None)
            rope_parameters.pop("mrope_interleaved", None)
        # MERLIN_HY4_ROPE_ON_THE_FLY=1
        # computes per-step cos/sin from inv_freq instead of a max_model_len
        # table (vllm/merlin/hy4_rope.py); off calls stock get_rope. M-RoPE
        # parameters (the Hopper/Blackwell path) fall back to get_rope there too.
        from vllm.merlin.hy4_rope import get_hy4_rope, rope_on_the_fly_enabled

        if rope_on_the_fly_enabled():
            self.rotary_emb = get_hy4_rope(
                self.qk_rope_head_dim,
                max_position=self.max_position_embeddings,
                rope_parameters=rope_parameters,
                is_neox_style=False,
            )
        else:
            self.rotary_emb = get_rope(
                self.qk_rope_head_dim,
                max_position=self.max_position_embeddings,
                rope_parameters=rope_parameters,
                is_neox_style=False,
            )
        self.indexer_rope_emb = self.rotary_emb
        if self.merlin_ampere:
            self._init_merlin_ampere(vllm_config, config, topk_indices_buffer, quant)
        else:
            self._init_flashmla(vllm_config, topk_indices_buffer, quant)
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if has_post_proj_norm
            else None
        )

        from vllm.merlin.hy4_bf16_gemm import install

        install(self)
        # Env switch checked first.
        if read_registered("MERLIN_HY4_SKINNY_GEMM"):
            from vllm.merlin.hy4_skinny_gemm import install as install_hy4_skinny

            install_hy4_skinny(self)

    def _init_flashmla(self, vllm_config, topk_indices_buffer, quant) -> None:
        """Upstream's Hopper/Blackwell indexer and FlashMLA binding."""
        from .compressed_indexer import FlashCompressedIndexer
        from .swa import FlashSparseBackend, FlashSWABackend, FlashWindowIndexer

        if self.external_topk:
            raise ValueError("The DFly2 draft layer runs on the Merlin sm_86 path only")
        config = self.config
        self.indexer = (
            FlashWindowIndexer(
                config.sliding_window, topk_indices_buffer, f"{self.prefix}.attn"
            )
            if self.is_window_layer
            else FlashCompressedIndexer(
                vllm_config, self.config, topk_indices_buffer, f"{self.prefix}.indexer"
            )
        )
        self._topk_buffer = self.indexer.topk_indices_buffer
        self.learnable_sink_param = make_attention_sink(
            self.num_local_heads, torch.float32
        )
        self._force_sparse_mqa()
        self.mla_attn = HYV4FlashMLAAttention(
            num_heads=self.num_local_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=vllm_config.cache_config,
            quant_config=quant,
            prefix=f"{self.prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            use_sparse=True,
            indexer=self.indexer,
            topk_indices_buffer=self.indexer.topk_indices_buffer,
            attn_backend=FlashSWABackend
            if self.is_window_layer
            else FlashSparseBackend,
            sliding_window=config.sliding_window if self.is_window_layer else None,
            sinks=self.learnable_sink_param,
        )

    def _init_merlin_ampere(self, vllm_config, config, topk_indices_buffer, quant):
        """the Hy4 sm_86 indexer and backends."""
        # One owner rank applies the sink of a
        # DCP-sharded (sparse) layer; replicated SWA layers keep it everywhere.
        from vllm.merlin.hy4_kvshard import make_layer_sink

        self.learnable_sink_param = make_layer_sink(
            self.num_local_heads, dcp_sharded_kv=not self.is_window_layer
        )
        self._topk_buffer = topk_indices_buffer
        parts = build_attention_parts(
            vllm_config=vllm_config,
            config=config,
            layer_idx=self.layer_idx,
            topk_indices_buffer=topk_indices_buffer,
            prefix=self.prefix,
            kv_b_proj=self.kv_b_proj,
            sinks=self.learnable_sink_param,
            quant_config=quant,
        )
        if self.external_topk and parts.indexer is not None:
            raise ValueError("A DFly draft layer must not build its own indexer")
        self.indexer = parts.indexer
        self.mla_attn = parts.mla_attn

    @property
    def topk_indices_buffer(self) -> torch.Tensor | None:
        # The layer's own buffer (the indexer writes it, the impl reads it):
        # also readable before mla_attn exists and on CPU-gate stand-ins.
        return self.__dict__.get("_topk_buffer")

    @topk_indices_buffer.setter
    def topk_indices_buffer(self, buffer: torch.Tensor) -> None:
        self.__dict__["_topk_buffer"] = buffer
        impl = getattr(self.__dict__.get("_modules", {}).get("mla_attn"), "impl", None)
        if impl is not None:
            impl.topk_indices_buffer = buffer

    @property
    def layer_name(self):
        return self.mla_attn.layer_name

    def forward(
        self, positions, hidden_states, llama_4_scaling=None, skip_post_norm=False
    ):
        # skip_post_norm: the fused iHC post applies it
        q_c = self.q_a_layernorm(self.q_a_proj(hidden_states)[0])
        q = self.q_b_proj(q_c)[0].reshape(-1, self.num_local_heads, self.qk_head_dim)
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
        kv_c = self.kv_a_layernorm(kv_c)
        if positions.ndim == 2:
            if self.merlin_ampere:
                raise ValueError(
                    "The Merlin Hy4 Flash sm_86 path accepts text positions only"
                )
            q_pe, k_pe = self.rotary_emb(
                positions,
                q[..., self.qk_nope_head_dim :].reshape(q.shape[0], -1),
                k_pe,
            )
            q[..., self.qk_nope_head_dim :] = q_pe.reshape(
                -1, self.num_local_heads, self.qk_rope_head_dim
            )
            k_pe = k_pe.reshape(-1, 1, self.qk_rope_head_dim)
        else:
            k_pe = k_pe.unsqueeze(1)
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions,
                q[..., self.qk_nope_head_dim :],
                k_pe,
            )
        if llama_4_scaling is not None:
            q *= llama_4_scaling
        out = torch.empty(
            (hidden_states.shape[0], self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._indexer_and_attn(hidden_states, q_c, positions, q, kv_c, k_pe, out)
        if self.use_hpc_gated_mla:
            assert hidden_states.is_contiguous() and out.is_contiguous()
            out = hpc_gated_mla_gemm(hidden_states, self.linear_gate.weight, out)
        elif self._residual_fusion is not None:
            # Sigmoid is rounded before multiply.
            out = self._residual_fusion.attention_gate(
                out,
                self.linear_gate(hidden_states)[0],
                enabled=True,
                max_tokens=self._attn_gate_cap,
            )
        else:
            out = fused_sigmoid_gate_mul(out, self.linear_gate(hidden_states)[0])
        out = self.o_proj(out)[0]
        if skip_post_norm:
            # The fused iHC post applies the norm: finish the TP reduction that
            # o_proj deferred to the fused all-reduce + norm.
            if self.post_proj_norm is not None:
                out = tensor_model_parallel_all_reduce(out)
            return out
        if self.post_proj_norm is None:
            return out
        return fused_allreduce_rms_norm(out, None, self.post_proj_norm)[0]

    @eager_break_during_capture
    def _indexer_and_attn(self, hidden, q_c, positions, q, kv_c, k_pe, out):
        """Indexer + MLA in one eager segment (upstream's base contract)."""
        if not self.merlin_ampere:
            # The base method's own break short-circuits inside this one.
            return super()._indexer_and_attn(
                hidden, q_c, positions, q, kv_c, k_pe, out
            )
        if self.indexer is not None:
            self.indexer(hidden, q_c, positions, self.indexer_rope_emb)
            if self.topk_snapshot is not None:
                # Each request's last K + 1 rows
                from vllm.models.hy_v4.nvidia.dfly_snapshot import (
                    copy_from_forward_context,
                )

                copy_from_forward_context(
                    self.topk_snapshot,
                    self.topk_indices_buffer,
                    self.mla_attn.layer_name,
                    self.topk_snapshot_width,
                )
        impl = getattr(self.mla_attn, "impl", None)
        ready = getattr(impl, "record_logical_topk_ready", None)
        if ready is not None:
            ready()
        # Write the existing static buffer.
        if self.mla_output_buffer:
            self.mla_attn(q, kv_c, k_pe, output_shape=out.shape, output=out)
        else:
            out.copy_(self.mla_attn(q, kv_c, k_pe, output_shape=out.shape))
