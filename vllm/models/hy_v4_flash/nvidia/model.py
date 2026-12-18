# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""HYV4 Flash backbone using the public HYV4 checkpoint contract.

Upstream #68296 / #69026 ``hy_v4_flash/nvidia/model.py`` with the Merlin
deltas tagged inline: pipeline parallelism with stage-local Engram (hy4-pp),
decode context parallelism checks (hy4-dcp, hy4-checkpoint-and-dcp), the
torch Engram hash on global positions with live-batch lookback rows
(hy4-engram-lookback), the W4A16 / FP8 pack loader and its checkpoint-name
rules in ``vllm.models.hy_v4_flash.weights`` (hy4-w4a16-loader), and the
opt-in fused iHC boundaries (hy4-fuse-ihc).
"""

from collections.abc import Iterable
from contextlib import contextmanager
from typing import Any

import regex as re
import torch
from torch import nn

import vllm.envs as envs

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context

from vllm.merlin import hy4_chain_fuse as _chain_fuse
from vllm.merlin.hy4_kvshard import validate_hy4_dcp
from vllm.merlin.hy4_rope import (
    rope_forward_scope,
    share_hy4_rope_inv_freq,
)
from vllm.merlin.hy4flash_pp import (
    check_dfly_stage,
    local_engram_hash_rows,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    copy_pp_buffers,
    is_pp_missing_parameter,
)
from vllm.models.hy_v4.checkpoint import (
    validate_expert_shape,
    validate_hy4_checkpoint_quantization,
)
from vllm.models.hy_v4.nvidia.hc import HYV4HCLayer
from vllm.models.hy_v4.nvidia.model import (
    HYV4DecoderLayer,
    HYV4ForCausalLM,
    HYV4Model,
)
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig
from vllm.models.hy_v4_flash.hashing import (
    FlashNgramHashState,
    batch_lookback_rows,
)
from vllm.models.hy_v4_flash.weights import (
    EXPERT_WEIGHT,
    HF_TO_VLLM_MAPPER,
    PACKED_MODULES_MAPPING,
    expert_pieces,
    expert_target,
    module_parameter_name,
    required_parameter_names,
    target_weight_name,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .attention import merlin_ampere_path
from .engram import FlashEngram, dummy_table_dtype
from .moe import HYV4FlashFeedForward, HYV4FlashMoE
from .swa import topk_writer_scope


def validate_platform() -> None:
    """Upstream's platform gate (the VL model calls it, #69013/#69193); the full
    Merlin checks run in ``validate_runtime`` from the text model's init."""
    if not current_platform.is_cuda():
        raise NotImplementedError("HYV4 Flash requires NVIDIA CUDA")


def validate_runtime(vllm_config: VllmConfig) -> None:
    config = vllm_config.model_config.hf_text_config
    config.validate_flash_config()
    config.verify_parallel_config(vllm_config.parallel_config)
    # The quantization validator resolves a pack's
    # groups (W4A16 experts, FP8 attention, dfly_* draft groups) against the
    # checkpoint's module names (safetensors headers).
    validate_hy4_checkpoint_quantization(
        getattr(config, "quantization_config", None), vllm_config.model_config
    )
    parallel = vllm_config.parallel_config
    # The TP-sharded latent / IndexPool cache layout.
    validate_hy4_dcp(
        tp_size=parallel.tensor_parallel_size,
        dcp_size=parallel.decode_context_parallel_size,
        pcp_size=parallel.prefill_context_parallel_size,
        interleave=parallel.cp_kv_cache_interleave_size,
        block_size=vllm_config.cache_config.block_size or 64,
        ratio=config.compressed_indexer_compress_ratio,
        num_heads=config.num_attention_heads,
        swa_num_heads=config.swa_num_attention_heads,
    )
    if not current_platform.is_cuda():
        raise NotImplementedError("HYV4 Flash requires NVIDIA CUDA")
    if vllm_config.model_config.dtype != torch.bfloat16:
        raise ValueError("HYV4 Flash requires bfloat16 compute")
    if vllm_config.lora_config is not None:
        raise ValueError("HYV4 Flash does not support LoRA")
    kv_transfer = vllm_config.kv_transfer_config
    if merlin_ampere_path():
        # hy4-kvtier - HiSparse (#69026) drives
        # the FlashMLA backends; the Hy4 Triton backends have no HiSparse path.
        # The sm_86 path accepts only the host-RAM KV tier's own connector
        # (which also covers the DFly2 target-KV aliases).
        from vllm.merlin.kv_host_tier import validate_hy4_kv_transfer

        validate_hy4_kv_transfer(vllm_config)
    elif kv_transfer is not None and kv_transfer.kv_connector != "HiSparseConnector":
        raise ValueError("HYV4 Flash supports only the HiSparseConnector KV connector")
    spec = vllm_config.speculative_config
    if spec is not None and spec.method != "dfly":
        raise ValueError("HYV4 Flash supports only DFly speculative decoding")
    if spec is not None:
        # The DFly2 source layers must be on the last stage.
        check_dfly_stage(vllm_config)
    if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16", "fp8_ds_mla"):
        raise ValueError("HYV4 Flash requires BF16 or fp8_ds_mla KV storage")
    if config.index_topk % 128 or config.index_topk < config.sliding_window:
        raise ValueError("index_topk must be 128-aligned and cover sliding_window")
    if config.engram_layer_ids and not config.enable_ihc:
        raise ValueError("Flash Engram requires the iHC residual stream")
    if config.engram_layer_ids:
        # Private TP-local pinned host tables
        # (upstream checks these in FlashEngram).
        storage = vllm_config.engram_config
        if not storage.cpu_offload:
            raise ValueError(
                "Flash Engram requires --engram-config "
                '\'{"cpu_offload":true,"dp_shared_memory":false}\''
            )
        if (
            storage.disk_offload
            or storage.embedding_across_dp
            or storage.dp_shared_memory
            or storage.use_thp
        ):
            raise ValueError(
                "Flash Engram uses private TP-local pinned host tables; DP "
                "sharing, cross-DP sharding, THP and disk offload are unsupported"
            )
    quantization = vllm_config.model_config.quantization
    if quantization == "compressed-tensors":
        # Validated above against the checkpoint's module names (
        # hy4-integ): FP8 block / MXFP4 as upstream, plus the W4A16 pack.
        pass
    elif quantization == "fp8":
        fp8_quant = vllm_config.quant_config
        if list(getattr(fp8_quant, "weight_block_size", None) or []) != [128, 128]:
            raise ValueError("HYV4 Flash requires FP8 128x128 weight blocks")
    elif quantization == "online":
        from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8Static128BlockSym,
        )

        quant = vllm_config.model_config.quantization_config
        if isinstance(quant, dict):
            quant = QuantizationConfigArgs(**quant)
        if quant != QuantizationConfigArgs(moe=QuantSpec(weight=kFp8Static128BlockSym)):
            raise ValueError(
                "Flash online quantization requires MoE-only fp8_per_block"
            )
    elif quantization is not None:
        raise ValueError(
            "HYV4 Flash supports blockwise FP8, the compressed-tensors MXFP4 / "
            "W4A16 packs or online MoE FP8"
        )


class HYV4FlashDecoderLayer(HYV4DecoderLayer):
    def __init__(
        self,
        config: HYV4FlashConfig,
        vllm_config: VllmConfig,
        cache_config=None,
        quant_config=None,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        ihc_sequence_parallel: bool = False,
    ) -> None:
        from .attention import HYV4FlashAttention

        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.enable_ihc = config.enable_ihc
        assert not ihc_sequence_parallel
        self.defer_reduction = False
        self.self_attn = HYV4FlashAttention(
            vllm_config,
            config,
            self.layer_idx,
            topk_indices_buffer,
            f"{prefix}.self_attn",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        dense = (config.mlp_layer_types or ())[self.layer_idx] == "dense"
        mlp_cls = HYV4FlashFeedForward if dense else HYV4FlashMoE
        self.mlp = mlp_cls(config, quant_config, f"{prefix}.mlp")
        self.block_type = "feedforward" if dense else "moe"
        self.hc_attn_layer = HYV4HCLayer(
            config, self.layer_idx, prefix=f"{prefix}.hc_attn_layer"
        )
        self.hc_mlp_layer = HYV4HCLayer(
            config, self.layer_idx, prefix=f"{prefix}.hc_mlp_layer"
        )
        # Upstream #68770/#69780: the native SM90+ iHC boundary op (None when the
        # op is not built, as on sm_86; HYV4Model.uses_fused_ihc reads it).
        self.init_ihc_boundaries()
        # A requested fusion that cannot run warns here.
        from vllm.merlin.hy4_ihc_fuse import report_refusal

        report_refusal(self, config.hc_mult, config.hidden_size)

    # MERLIN_HY4_FUSE_IHC=1: the fused iHC boundaries
    # (vllm/merlin/hy4_ihc_fuse.py, bit-identical); anything they do not cover
    # takes the stock forward.
    def forward(self, positions, hidden_states, residual, *args, **kwargs):
        from vllm.merlin import hy4_ihc_fuse

        if _chain_fuse.IHC and hidden_states.is_cuda:
            x3 = self.hc_attn_layer.prepare_input(hidden_states)
            if (x3.dtype == torch.bfloat16 and x3.shape[1:] == (4, 3072)
                    and hy4_ihc_fuse.layer_supported(self, x3)):
                return _chain_fuse.forward_layer(self, positions, x3)
        if hy4_ihc_fuse.fuse_requested() and hidden_states.is_cuda:
            x3 = self.hc_attn_layer.prepare_input(hidden_states)
            if hy4_ihc_fuse.layer_supported(self, x3):
                return hy4_ihc_fuse.forward_layer(self, positions, x3)
        return super().forward(positions, hidden_states, residual, *args, **kwargs)


class HYV4FlashModel(HYV4Model):
    decoder_layer_cls = HYV4FlashDecoderLayer
    supports_ihc_sequence_parallel = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.loaded_parts: dict[str, set[Any]] = {}
        self.engram_hash = None
        # Stage-local Engram: (one-based layer ID,
        # checkpoint-global hash row) for this stage's Engram layers only. A
        # stage with none builds no hash state and hashes nothing.
        self.engram_rows: tuple[tuple[int, int], ...] = ()
        if self.config.engram_layer_ids:
            self.engram_rows = local_engram_hash_rows(
                self.config.engram_layer_ids,
                self.start_layer,
                self.end_layer,
                self.config.num_hidden_layers,
            )
        disk = envs.VLLM_E2_PLE_STORE == "disk"
        if disk:
            from .engram_file import validate_disk_load

            validate_disk_load(vllm_config.load_config)
        if self.engram_rows:
            dummy = vllm_config.load_config.load_format == "dummy"
            max_tokens = max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.scheduler_config.max_num_seqs * (
                    1 + (getattr(vllm_config.speculative_config,
                                 "num_speculative_tokens", 0) or 0)
                ),
                max(vllm_config.compilation_config.cudagraph_capture_sizes or [0]),
            ) if disk else 0
            self.engram_hash = FlashNgramHashState(
                self.config, dummy=dummy, rows=[row for _, row in self.engram_rows]
            )
            # Dummy tables take the config's table
            # dtype, as upstream's FlashEngram (FP8 when engram_fp8_embedding).
            for layer_id, _ in self.engram_rows:
                layer = self.layers[layer_id - 1]
                table = None
                if disk:
                    from .engram_file import FlashFileTable

                    sizes = self.engram_hash.layout.primes[
                        self.engram_hash.layout.layer_ids.index(layer_id)
                    ]
                    table = FlashFileTable(
                        vllm_config.model_config.model, layer_id - 1,
                        sum(sum(order) for order in sizes),
                        self.engram_hash.layout.head_dim,
                    )
                layer.engram_layer = FlashEngram(
                    self.config,
                    self.engram_hash.layout,
                    layer_id,
                    tp_size=get_tensor_model_parallel_world_size(),
                    rank=get_tensor_model_parallel_rank(),
                    cpu_offload=True,  # validate_runtime requires it
                    dummy_dtype=dummy_table_dtype(self.config) if dummy else None,
                    disk_table=table,
                    max_tokens=max_tokens,
                )
        self.token_lookback_depth = (
            self.config.engram_max_ngram_size - 1 if self.engram_hash is not None else 0
        )
        # MERLIN_HY4_ENGRAM_EARLY=1: a non-first
        # stage computes the token-only half of Engram while it waits for the
        # previous stage (vllm/merlin/hy4_engram_early.py). Frozen here, before
        # any capture.
        self.engram_early = None
        if self.config.engram_layer_ids:
            from vllm.merlin import hy4_engram_early

            if hy4_engram_early.requested():
                hy4_engram_early.check_supported(vllm_config, disk=disk)
                if self.engram_rows and not get_pp_group().is_first_rank:
                    self.engram_early = hy4_engram_early.EngramEarly(
                        len(self.engram_rows),
                        hy4_engram_early.staged_token_cap(vllm_config),
                    )
        # Alias byte-identical inv_freq
        # buffers across layers so per-invocation reuse keys on buffer identity.
        share_hy4_rope_inv_freq(self)

    @eager_break_during_capture
    def _prepare_hashes(self, input_ids, positions, lookback, layer_name, output):
        # Replaces upstream's
        # prepare_hashes_with_output: global 1-D positions, not the
        # metadata's seq_lens (under DCP the first local layer's metadata may
        # carry rank-local lengths), and the live batch's lookback rows.
        metadata = get_forward_context().attn_metadata
        metadata = metadata.get(layer_name) if isinstance(metadata, dict) else None
        if metadata is None or metadata.num_actual_tokens == 0:
            output.fill_(-1)
            return
        if lookback is None:
            raise ValueError("Flash Engram requires V2 lookback_token_ids")
        output.copy_(
            self.engram_hash(
                input_ids,
                # The model state hands the whole persistent (max_num_reqs,
                # depth) buffer, and a breakable graph's replay calls this with
                # the capture-time arguments but the live metadata: take the
                # rows of the live batch here, from that buffer.
                batch_lookback_rows(lookback, metadata.query_start_loc),
                metadata.query_start_loc,
                positions,
                metadata.num_actual_tokens,
            )
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        # Scope RoPE cos/sin reuse and SWA
        # last-writer copy skipping to this model invocation.
        with rope_forward_scope(positions), topk_writer_scope():
            return self._forward_impl(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids,
            )

    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if self.engram_hash is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        if input_ids is None:
            raise ValueError("Flash Engram requires original input token IDs")
        # Stage input and output as the base model's PP path
        if get_pp_group().is_first_rank:
            hidden = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
        else:
            if intermediate_tensors is None:
                raise ValueError("Missing Flash pipeline intermediate tensors")
            hidden = intermediate_tensors["hidden_states"]
            copy_pp_buffers(intermediate_tensors, self.pp_buffers)
        # A FULL graph captured for a decode
        # batch reads the hashes, key norms and value signals the stage wrote
        # before the PP receive; every other pass runs the stock code below.
        early = self.engram_early
        tokens = input_ids.numel()
        staged = early is not None and early.reads_staged(input_ids)
        if staged:
            early.note_capture(tokens)
            hashes = early.hashes[:, :tokens]
        else:
            if early is not None and early.covers(tokens):
                self._allocate_engram_early(input_ids.device)
            hashes = torch.empty(
                (
                    len(self.engram_rows),
                    input_ids.numel(),
                    self.engram_hash.offsets.shape[1],
                ),
                dtype=torch.int32,
                device=input_ids.device,
            )
            self._prepare_hashes(
                input_ids,
                positions,
                lookback_token_ids,
                self.layers[self.start_layer].self_attn.layer_name,
                hashes,
            )
        by_layer = {
            layer_id - 1: slot for slot, (layer_id, _) in enumerate(self.engram_rows)
        }
        for index in range(self.start_layer, self.end_layer):
            layer = self.layers[index]
            if index in by_layer:
                slot = by_layer[index]
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                if staged:
                    hidden = layer.engram_layer.finish(
                        hidden, hashes[slot], *early.load(slot, tokens)
                    )
                else:
                    hidden = layer.engram_layer(hidden, hashes[slot])
            hidden, _ = layer(positions, hidden, None)
        if not get_pp_group().is_last_rank:
            buffers = {k: v[: positions.shape[0]] for k, v in self.pp_buffers.items()}
            return IntermediateTensors({"hidden_states": hidden.flatten(1), **buffers})
        return self.norm(self.hc_head(hidden))


    def _allocate_engram_early(self, device):
        """The staging buffers; a no-op once they exist or while capturing."""
        early = self.engram_early
        if early.allocated or (
            torch.device(device).type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            return
        first = self.layers[self.engram_rows[0][0] - 1].engram_layer
        early.allocate(
            device,
            first.value_proj.weight.dtype,
            self.engram_hash.offsets.shape[1],
            first.hc_mult,
            first.hidden_size,
        )

    def stage_engram(self, input_ids, positions, lookback, query_start_loc, tokens):
        """Token-only Engram work of this stage for the batch about to run.

        Eager, from ``ModelState.prepare_inputs``: after the lookback window is
        gathered and before the runner waits for the previous stage. The hash
        call is the stock one (``_prepare_hashes``) with the arguments of the
        FULL graph: ``tokens`` padded rows and the padded request offsets.
        """
        early = self.engram_early
        self._allocate_engram_early(input_ids.device)
        if not early.allocated:
            raise RuntimeError("Engram staging buffers unavailable before FULL replay")
        hashes = self.engram_hash(
            input_ids,
            batch_lookback_rows(lookback, query_start_loc),
            query_start_loc,
            positions,
            tokens,
        )
        early.hashes[:, :tokens].copy_(hashes)
        for slot, (layer_id, _) in enumerate(self.engram_rows):
            engram = self.layers[layer_id - 1].engram_layer
            keys, signal = engram.prepare(hashes[slot], early.keys[slot].dtype)
            early.store(slot, tokens, keys, signal)

    def _record_part(self, name: str, part: Any) -> None:
        parts = self.loaded_parts.setdefault(name, set())
        if part in parts or (None in parts) or (part is None and parts):
            raise ValueError(f"Duplicate Flash checkpoint weight or shard: {name}")
        parts.add(part)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, value in weights:
            if is_pp_missing_parameter(name, self):
                continue
            engram = re.fullmatch(r"layers\.(\d+)\.engram_layer\.(.+)", name)
            if engram is not None:
                layer_number, leaf = engram.groups()
                layer = self.layers[int(layer_number)]
                # This stage's Engram layers only
                if not hasattr(layer, "engram_layer"):
                    raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
                if leaf == "lookup_table":
                    self._record_part(name, None)
                    self.engram_hash.load_lookup(value)
                    continue
                if leaf.startswith("multi_head_embedding.embedding."):
                    tail = leaf.removeprefix("multi_head_embedding.embedding.")
                    if tail not in ("weight", "weight_scale_inv"):
                        raise ValueError(f"Unknown Engram table weight: {name}")
                    self._record_part(name, None)
                    layer.engram_layer.multi_head_embedding.load_weight(tail, value)
                    loaded.add(name)
                    continue
            # Expert names, the pack's
            # weight_packed / weight_scale / weight_shape / zero-point leaves
            # and the wrapped (base_layer) routed experts.
            expert = EXPERT_WEIGHT.fullmatch(name)
            if expert is not None:
                prefix, expert_id, projection, suffix, target = expert_target(expert)
                leaf = "w2_weight" if projection == "down_proj" else "w13_weight"
                if suffix == "_shape":
                    packed = target.removesuffix("_shape") + "_packed"
                    wrapped = packed.replace(
                        ".routed_experts.", ".routed_experts.base_layer."
                    )
                    if packed not in parameters and wrapped not in parameters:
                        raise ValueError(
                            f"Shape metadata without packed weight: {name}"
                        )
                    validate_expert_shape(
                        self.config, projection, value, expert_id=expert_id
                    )
                    self._record_part(name, None)
                    # The fused ``w13/w2_weight_shape`` parameter is metadata
                    # (compressed-tensors registers it, nothing reads it after
                    # loading); the per-expert shapes are validated above, so
                    # the fused parameter counts as loaded.
                    for shape_param in (
                        target,
                        target.replace(
                            ".routed_experts.", ".routed_experts.base_layer."
                        ),
                    ):
                        if shape_param in parameters:
                            loaded.add(shape_param)
                    continue
                if target not in parameters:
                    alternative = f"{prefix}.routed_experts.base_layer.{leaf}{suffix}"
                    if alternative not in parameters:
                        raise ValueError(f"Unknown Flash expert weight: {name}")
                    target = alternative
                parameter = parameters[target]
                for index, shard, piece in expert_pieces(
                    name, projection, value, expert_id, self.config.num_experts
                ):
                    success = parameter.weight_loader(
                        parameter,
                        piece,
                        target,
                        shard_id=shard,
                        expert_id=index,
                        return_success=True,
                    )
                    if success:
                        self._record_part(target, (index, shard))
                        loaded.add(target)
                continue
            name = module_parameter_name(name)
            if ".engram_layer.lookup_per_head_norms." in name:
                prefix, suffix = name.split(".lookup_per_head_norms.")
                head, leaf = suffix.split(".", 1)
                embedding = self.get_submodule(prefix).multi_head_embedding
                if not head.isdigit() or not 0 <= int(head) < embedding.n_hash_cols:
                    raise ValueError(f"Invalid Engram hash head weight: {name}")
                if not embedding.head_start <= int(head) < embedding.head_end:
                    continue
                local_head = int(head) - embedding.head_start
                name = f"{prefix}.lookup_per_head_norms.{local_head}.{leaf}"
            if name not in parameters:
                raise ValueError(f"Unknown Flash checkpoint weight: {name}")
            parameter = parameters[name]
            weight_shard = getattr(value, "shard_id", None)
            self._record_part(name, weight_shard)
            loader: Any = getattr(parameter, "weight_loader", default_weight_loader)
            if weight_shard is None:
                loader(parameter, value)
            else:
                loader(parameter, value, weight_shard)
            loaded.add(name)
        return loaded

    def verify_loaded_parts(self) -> None:
        for layer_id in self.config.engram_layer_ids or ():
            layer = self.layers[layer_id - 1]
            if isinstance(layer, PPMissingLayer):
                continue
            prefix = f"layers.{layer_id - 1}.engram_layer."
            required = {
                prefix + "lookup_table",
                prefix + "multi_head_embedding.embedding.weight",
            }
            embedding = layer.engram_layer.multi_head_embedding
            if embedding.fp8:
                required.add(prefix + "multi_head_embedding.embedding.weight_scale_inv")
            missing = required - self.loaded_parts.keys()
            if missing:
                raise ValueError(
                    f"Missing Engram checkpoint weights: {sorted(missing)}"
                )
        for name, parts in self.loaded_parts.items():
            if None in parts:
                continue
            module_name, _, leaf = name.rpartition(".")
            module = self.get_submodule(module_name)
            expected: set[Any]
            if leaf.startswith(("w13_weight", "w2_weight")):
                expert_map = module.expert_map_manager.expert_map
                local_ids = (
                    range(self.config.num_experts)
                    if expert_map is None
                    else (expert_map >= 0).nonzero().flatten().tolist()
                )
                shards = ("w1", "w3") if leaf.startswith("w13_") else ("w2",)
                expected = {(i, s) for i in local_ids for s in shards}
            else:
                expected = set(range(len(module.output_sizes)))
            if parts != expected:
                raise ValueError(f"Incomplete Flash checkpoint shards: {name}")


class HYV4FlashForCausalLM(HYV4ForCausalLM):
    model_cls = HYV4FlashModel
    supports_lora = False  # type: ignore[assignment]
    supports_pp = True
    requires_raw_input_tokens = True
    vocab_parallel_argmax_env = "MERLIN_HY4_TARGET_ARGMAX"
    # The gate.wg rename and the FP8 pack's
    # VL-prefixed ignore list (vllm/models/hy_v4_flash/weights.py)
    packed_modules_mapping = PACKED_MODULES_MAPPING
    hf_to_vllm_mapper = HF_TO_VLLM_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        validate_runtime(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.token_lookback_depth = self.model.token_lookback_depth
        self._weight_loading_depth = 0
        self._seen_weights: set[str] = set()
        self._loaded_weights: set[str] = set()
        self._load_config = vllm_config.load_config

        from vllm.merlin.hy4_skinny_gemm import install_lm_head

        install_lm_head(self)

    @staticmethod
    def get_model_state_cls():
        from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

        # The same state plus the staging call.
        from vllm.merlin import hy4_engram_early

        state_cls = DeepseekV41ModelState
        if hy4_engram_early.requested():
            state_cls = hy4_engram_early.early_model_state_cls(state_cls)
        # Untimed diagnostic runs only; off = this class.
        from vllm.merlin import hy4_pp0_look

        if hy4_pp0_look.requested():
            state_cls = hy4_pp0_look.probe_model_state_cls(state_cls)
        return state_cls

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
    ):
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
        )

    @contextmanager
    def weight_loading_session(self):
        """Audit the complete stream, including interleaved VL tower weights."""
        outermost = self._weight_loading_depth == 0
        if outermost:
            self.model.loaded_parts.clear()
            self._seen_weights.clear()
            self._loaded_weights.clear()
        self._weight_loading_depth += 1
        try:
            yield
            if outermost:
                from vllm.model_executor.model_loader.default_loader import (
                    DefaultModelLoader,
                )

                # Every parameter except the
                # attention-cache defaults (scales a quant method may create
                # with no checkpoint value), as in 3.0.2.2.
                required = required_parameter_names(self.named_parameters())
                missing = required - self._loaded_weights
                if missing:
                    raise ValueError(
                        f"Missing Flash checkpoint weights: {sorted(missing)}"
                    )
                DefaultModelLoader(self._load_config).track_weights_loading(
                    self, self._loaded_weights.copy(), quantized=True
                )
                self.model.verify_loaded_parts()
        finally:
            self._weight_loading_depth -= 1
            if outermost:
                self._seen_weights.clear()
                self._loaded_weights.clear()

    # TP-sharded greedy argmax on the
    # target lm_head (opt-in behind MERLIN_HY4_TARGET_ARGMAX=1 when TP > 1).
    def compute_greedy_tokens(
        self, hidden_states: torch.Tensor, nan_mode: str = "legacy"
    ) -> torch.Tensor:
        """Greedy token IDs from local vocab shards (without full AllGather).

        ``nan_mode`` orders all-NaN logit blocks like the sampler the caller
        replaces: "sampler" (no drafts) or "rejection" (draft verification).
        """
        logits = self.logits_processor(
            self.lm_head, hidden_states, skip_gather=True
        )
        assert logits is not None
        if getattr(self.config, "soft_logits_capping", False):
            soft_cap = self.config.soft_logits_capping_logits
            logits = soft_cap * torch.nn.functional.tanh(logits / soft_cap)
        from vllm.merlin.vocab_parallel_argmax import vocab_parallel_argmax

        return vocab_parallel_argmax(logits, self.config.vocab_size, nan_mode)

    def _target_weights(self, weights):
        for name, value in weights:
            if name in self._seen_weights:
                raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
            self._seen_weights.add(name)
            # Engram renames, MTP / DFly2 /
            # vision skips and a tied LM head (vllm/models/hy_v4_flash/weights.py)
            target = target_weight_name(self.config, name)
            if target is not None:
                yield target, value

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with self.weight_loading_session():
            loaded = AutoWeightsLoader(self).load_weights(
                self._target_weights(weights), mapper=self.hf_to_vllm_mapper
            )
            self._loaded_weights.update(loaded)
            return loaded
