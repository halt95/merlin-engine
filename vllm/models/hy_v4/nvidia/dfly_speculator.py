# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""The DFly2 proposer for Hy4 Flash on the V2 GPU model runner.

Merlin replaces upstream #68296 ``hy_v4/nvidia/dfly_speculator.py`` with this
proposer for the Flash-target draft (see the converge map, DFly2 rows); it is
on the 0.35 ``DraftModelSpeculator`` API (six-argument ``set_attn``, the base
``sample_draft`` with the draft-logits row mapping).

One query block per request per step: the bonus token fused with the
target's final hidden state at slot 0, then ``num_speculative_tokens`` mask
tokens. The draft layers attend to the target's sparse-layer KV (aliased
storage) through the indices built from the target's top-k snapshots, and
each draft token comes from the hidden state of its query slot corrected
with the previous draft token's embedding.

Differences from upstream:
- Sampling goes through the base ``sample_draft`` (greedy argmax or Gumbel
  with the draft logits cache), not a local copy of it.
- Query-block slots come from ``BlockTables.compute_slot_mappings``, which is
  DCP-aware (see ``dfly_inputs``); upstream's own slot kernel assumes DCP 1.
- Eager by default. ``MERLIN_HY4_DFLY_GRAPHS=1``
  captures the whole query block (embed, fuse, the draft layers, every
  correction + sample step) as FULL graphs per uniform decode size, through
  the DFlash graph manager; the target already runs the Hy4 sparse backend in
  FULL graphs (UNIFORM_BATCH). Breakable-PIECEWISE draft graphs are not ported.
- The draft is loaded with prefix "" so its module names equal the
  checkpoint's (``model.dfly_layers.N``).
- Under pipeline parallelism (draft and target layers 25-41 on the last
  stage), the input embedding is loaded for the last stage from the target
  checkpoint (``spec_decode/dflash/utils._maybe_load_target_embed_on_pp``).
"""

from copy import copy
from typing import Any, NamedTuple

import torch
from torch import nn

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,
    maybe_share_target_embed,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config
from vllm.v1.worker.utils import AttentionGroup

from vllm.merlin import hy4_argmax_ipc
from vllm.merlin import hy4_dfly_head_batch

from ..common.dfly_inputs import (
    clear_unused_draft_idx_mapping,
    dfly_skip_unused_clear_requested,
    prepare_dfly_inputs,
)
from ..common.dfly_target_reuse import HYV4DFlyTargetReuse
from .attention import HYV4MLAAttention
from .dfly import HYV4DFlyForCausalLM, run_dfly_query

logger = init_logger(__name__)


def dfly_graphs_requested(environ=None) -> bool:
    """``MERLIN_HY4_DFLY_GRAPHS``: 1 = FULL draft graphs, unset/blank/0 = eager."""
    import os

    raw = ((os.environ if environ is None else environ).get("MERLIN_HY4_DFLY_GRAPHS", "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"MERLIN_HY4_DFLY_GRAPHS must be 0 or 1 (got {raw!r})")


def dfly_graph_mode(requested: bool, decode_mode: CUDAGraphMode, attn_support) -> CUDAGraphMode:
    """FULL_DECODE_ONLY when asked for, the target decodes in FULL graphs and
    every draft attention backend supports uniform-batch graphs; else NONE."""
    if not requested or decode_mode != CUDAGraphMode.FULL:
        return CUDAGraphMode.NONE
    if attn_support.value < AttentionCGSupport.UNIFORM_BATCH.value:
        return CUDAGraphMode.NONE
    return CUDAGraphMode.FULL_DECODE_ONLY


class _DraftSlotTables:
    """the target's BlockTables with one change for
    draft-graph capture: the dummy slot mappings are the draft's own persistent
    buffer (``_slot_mappings``, which ``_prepare_query`` fills before every
    replay: PAD for inactive and padded rows, DCP-owner slots otherwise), not
    the target's ``slot_mappings``. Captured against the target's buffer, every
    replay wrote the draft's query-block KV through the target's last-step slots
    into the aliased target cache (otherwise T=0 outputs differ and draft acceptance collapses)."""

    def __init__(self, block_tables: BlockTables, slots: torch.Tensor) -> None:
        self._block_tables, self._slots = block_tables, slots

    def get_dummy_slot_mappings(self, num_tokens: int) -> torch.Tensor:
        self._slots.fill_(PAD_SLOT_ID)
        return self._slots[:, :num_tokens]

    def __getattr__(self, name: str):
        return getattr(self._block_tables, name)


class DFlyProposeInputs(NamedTuple):
    """The target step's results a DFly query block is built from."""

    query_start_loc: torch.Tensor
    positions: torch.Tensor
    idx_mapping: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    last_sampled: torch.Tensor
    last_hidden_states: torch.Tensor
    temperature: torch.Tensor
    seeds: torch.Tensor


def validate_logit_correction_local_pick(
    head: Any,
    logit_correction: Any,
    vocab_size: int,
    tp_rank: int,
    tp_size: int,
) -> None:
    """prove head and logit_correction.out_proj
    share the exact same contiguous, unpadded TP vocab shard before enabling
    local vocab-parallel argmax (gather_output=False)."""
    out_proj = logit_correction.out_proj
    if getattr(out_proj, "gather_output", True):
        raise ValueError(
            "DFly2.1 local argmax requires logit_correction.out_proj "
            "gather_output=False"
        )
    per_part = getattr(out_proj, "output_size_per_partition", None)
    if per_part is None or per_part * tp_size != vocab_size:
        raise ValueError(
            f"DFly2.1 local argmax requires vocab_size ({vocab_size}) == "
            f"out_proj shard ({per_part}) * TP ({tp_size})"
        )
    shard = getattr(head, "shard_indices", None)
    if shard is None:
        raise ValueError("DFly2.1 local argmax requires ParallelLMHead shard_indices")
    expected_start = tp_rank * per_part
    if (
        shard.num_org_elements_padded != per_part
        or shard.num_org_vocab_padding != 0
        or shard.num_added_elements != 0
        or shard.org_vocab_start_index != expected_start
        or shard.org_vocab_end_index != expected_start + per_part
    ):
        raise ValueError(
            "DFly2.1 local argmax requires lm_head and logit_correction.out_proj "
            f"to share exact unpadded vocab shards (head [{shard.org_vocab_start_index}, "
            f"{shard.org_vocab_end_index}) padded={shard.num_org_elements_padded} "
            f"pad={shard.num_org_vocab_padding} added={shard.num_added_elements}, "
            f"out_proj [{expected_start}, {expected_start + per_part}))"
        )


def refuse_unsupported_kv_transfer(vllm_config: VllmConfig) -> None:
    """Refuse PD disaggregation, but not the host-RAM KV tier.

    MERLIN_KV_HOST_TIER_GIB configures its own
    same-engine KV connector. DFly's draft layers alias target layers
    (HYV4DFlyTargetReuse), so the tier saves and restores them with the
    target's blocks; only the exact knob-generated config is let through.
    """
    if vllm_config.kv_transfer_config is None:
        return
    from vllm.merlin.kv_host_tier import is_active

    if not is_active(vllm_config):
        raise ValueError("DFly does not support PD disaggregation")


class HYV4DFlySpeculator(DraftModelSpeculator):
    supports_step_keyed_rng = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        cache_dtype = vllm_config.cache_config.cache_dtype
        if cache_dtype not in ("auto", "bfloat16", "fp8_ds_mla"):
            raise ValueError("DFly requires BF16 or fp8_ds_mla MLA KV cache")
        spec = vllm_config.speculative_config
        assert spec is not None
        draft_cache_dtype = spec.kv_cache_dtype or cache_dtype
        normalize = lambda d: "bfloat16" if d == "auto" else d  # noqa: E731
        if normalize(draft_cache_dtype) != normalize(cache_dtype):
            raise ValueError(
                "DFly draft and target must use the same MLA KV cache dtype; "
                "omit speculative_config.kv_cache_dtype to inherit the target"
            )
        refuse_unsupported_kv_transfer(vllm_config)
        if (
            vllm_config.lora_config is not None
            or vllm_config.parallel_config.use_ubatching
        ):
            raise ValueError("DFly does not support LoRA or microbatching")
        super().__init__(vllm_config, device)
        # The draft runs at the target's DCP size: its layers read the target's
        # DCP-sharded cache.
        assert self.dcp_size == vllm_config.parallel_config.decode_context_parallel_size

        config = copy(vllm_config)
        config.model_config = copy(self.draft_model_config)
        config.parallel_config = copy(vllm_config.parallel_config)
        config.parallel_config.enable_expert_parallel = False
        config.attention_config = copy(vllm_config.attention_config)
        # Every draft row is a sparse MQA query over the target's latent cache.
        config.attention_config.sparse_mla_force_mqa = True
        config.attention_config.use_non_causal = False
        config.cache_config = vllm_config.cache_config
        config.quant_config = None
        self._draft_vllm_config = config

        # DFly2.1 uses sample_from_anchor (K query
        # rows instead of K + 1) and logit_correction instead of hidden_correction.
        draft_hf = self.draft_model_config.hf_config
        self.sample_from_anchor = bool(getattr(draft_hf, "sample_from_anchor", False))
        self.use_logit_correction = bool(
            getattr(draft_hf, "enable_logit_correction", False)
        )
        self.num_query_per_req = (
            self.num_speculative_steps
            if self.sample_from_anchor
            else self.num_speculative_steps + 1
        )
        self.target_hidden_states = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )
        self.active_requests = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )
        # MERLIN_HY4_DFLY_HEAD_BATCH=1: two
        # head reads per K=3 query on 4.0; stands down by drafter type on 4.1.
        self.head_batch = hy4_dfly_head_batch.make(self)
        # The target batch row of each request's last accepted token, and the
        # position of its bonus (anchor) query.
        self.source_rows = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.anchors = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )
        self.reuse: HYV4DFlyTargetReuse | None = None
        self._storage_validated = False
        self._slot_mappings: torch.Tensor | None = None
        self._skip_unused_idx_mapping_clear = dfly_skip_unused_clear_requested()

    @property
    def attn_vllm_config(self) -> VllmConfig:
        return self._draft_vllm_config

    # ------------------------------------------------------------------ load
    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
            _maybe_load_target_embed_on_pp,
        )

        config = self._draft_vllm_config
        load_config = get_pp_safe_draft_load_config(
            get_draft_load_config(self.vllm_config)
        )
        config.quant_config = VllmConfig.get_quantization_config(
            self.draft_model_config, load_config
        )
        draft = get_model(
            vllm_config=config,
            model_config=self.draft_model_config,
            load_config=load_config,
            prefix="",
        )
        if not isinstance(draft, HYV4DFlyForCausalLM):
            raise TypeError("DFly speculator requires HYV4DFlyForCausalLM")
        language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        target_inner = getattr(language_model, "model", language_model)
        if draft.model.embed_tokens is None and get_pp_group().world_size > 1:
            # The last stage holds no target table: give the loader one to fill.
            with set_current_vllm_config(config), torch.device(self.device):
                draft.model.embed_tokens = VocabParallelEmbedding(
                    draft.config.vocab_size,
                    draft.config.hidden_size,
                    params_dtype=self.dtype,
                )
        if not _maybe_load_target_embed_on_pp(
            draft.model, self.vllm_config, target_inner
        ):
            maybe_share_target_embed(draft, draft.model, target_inner)
        head = get_target_lm_head(target_model, language_model)
        if head is None or draft.model.embed_tokens is None:
            raise ValueError("DFly requires the target embedding and LM head")
        if (
            head.weight.dtype != self.dtype
            or draft.model.embed_tokens.weight.dtype != self.dtype
        ):
            raise ValueError("DFly requires BF16 shared embedding and LM head weights")
        draft.lm_head = head
        # Honor dfly_enable_lm_head_fp32 when declared
        # (4.1 sets false -> BF16 base logits; 4.0 omits it -> target head_dtype).
        draft_fp32 = getattr(draft.config, "dfly_enable_lm_head_fp32", None)
        if draft_fp32 is not None:
            draft.logits_processor.head_dtype = (
                torch.float32 if draft_fp32 else self.dtype
            )
        elif hasattr(draft.logits_processor, "head_dtype"):
            draft.logits_processor.head_dtype = self.vllm_config.model_config.head_dtype
        self.use_logit_correction = draft.model.dfly_layers.logit_correction is not None
        self.reuse = HYV4DFlyTargetReuse(
            target_model, draft, self.vllm_config, HYV4MLAAttention, config
        )
        logger.info(
            "HYV4 DFly: %d layers, N=%d, Q=%d, TP=%d, DCP=%d, fusion=%s, "
            "logit_correction=%s, target index/KV=%s/%s, "
            "KV cache %s (aliased, not replicated), draft quantization=%s %s, "
            "draft sampling=%s, %s",
            len(draft.model.dfly_layers),
            self.num_speculative_steps,
            self.num_query_per_req,
            config.parallel_config.tensor_parallel_size,
            self.dcp_size,
            getattr(draft.config, "mtp_fusion", "slot0"),
            self.use_logit_correction,
            draft.config.target_index_layer,
            draft.config.target_kv_layers,
            config.cache_config.cache_dtype,
            self.draft_model_config.quantization or "none",
            sorted({b for b in draft.quant_bits.values() if b is not None}) or "",
            self.speculative_config.draft_sample_method,
            # The requested mode (the capture logs when it runs)
            "draft graphs requested" if dfly_graphs_requested() else "eager",
        )
        return draft

    # Verify TP vocab shard alignment for DFly2.1
    # local argmax reduction (overrides #77374's blanket refusal).
    def _validate_local_argmax_reduction(self) -> None:
        super()._validate_local_argmax_reduction()
        if not (self.use_local_argmax_reduction and self.use_logit_correction):
            hy4_argmax_ipc.install(None, local_pick=False)
            return
        lc = self.model.model.dfly_layers.logit_correction
        assert lc is not None
        validate_logit_correction_local_pick(
            self.model.lm_head,
            lc,
            self.model.config.vocab_size,
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
        )
        logger.info(
            "HYV4 DFly2.1 local argmax reduction active: local BF16 head + "
            "sharded logit_correction.out_proj (gather_output=False, %d rows/rank) "
            "+ vocab_parallel_argmax",
            lc.out_proj.output_size_per_partition,
        )

        self.model.argmax_ipc = hy4_argmax_ipc.install(self.device, local_pick=True)

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # Match the draft logits_processor head_dtype
        model = getattr(self, "model", None)
        if model is not None and getattr(model.logits_processor, "head_dtype", None):
            return model.logits_processor.head_dtype, 0.0
        return super().draft_logits_spec(vllm_config)

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        assert self.reuse is not None
        self.reuse.validate_groups(kv_cache_config)
        self._storage_validated = False
        self._slot_mappings = torch.full(
            (len(kv_cache_config.kv_cache_groups), self.max_num_tokens),
            PAD_SLOT_ID,
            dtype=torch.int64,
            device=self.device,
        )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:

        self.cudagraph_manager = None
        mode = dfly_graph_mode(
            dfly_graphs_requested(),
            cudagraph_mode.decode_mode(),
            self.attn_cg_support.min_cg_support,
        )
        if mode == CUDAGraphMode.NONE:
            if cudagraph_mode != CUDAGraphMode.NONE:
                logger.info_once(
                    "DFly draft runs eagerly (MERLIN_HY4_DFLY_GRAPHS=1 for FULL draft graphs)"
                )
            return
        from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
            DFlashCudaGraphManager,
        )

        self.cudagraph_manager = DFlashCudaGraphManager(
            self.vllm_config,
            self.device,
            mode,
            # 0.35 keys the manager by query
            # length -> the most requests it has.
            decode_query_lens={self.num_query_per_req: self.max_num_reqs},
        )
        # Plain info: the draft lives on the last PP stage, which never holds the
        # (local) first rank that info_once and the capture progress bar need.
        logger.info("DFly draft: FULL CUDA graphs per uniform decode size (rank-local)")

    def capture(self) -> None:

        if getattr(self, "cudagraph_manager", None) is None:
            return
        # Every row inactive: the draft indices built from the dummy anchors stay
        # in range (-1 padded) for every captured size, and no row is a request.
        self._prepare_query(
            self._dummy_propose_inputs(), 0, self.max_num_reqs, with_slots=False
        )
        self.draft_tokens.fill_(-1)
        assert self._slot_mappings is not None
        self.cudagraph_manager.capture(
            self._graph_forward,
            self.input_buffers,
            _DraftSlotTables(self.block_tables, self._slot_mappings),
            self.attn_groups,
            self.kv_cache_config,
            self.max_model_len,
            causal=True,
            # Captured ahead of the forward: nothing, the eager propose stages
            # every input before a replay.
            prepare_forward=lambda num_reqs, attn_metadata: None,
            progress_bar_desc="Capturing DFly draft CUDA graphs",
        )
        logger.info("DFly draft: captured FULL graphs")

    def _graph_forward(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        """The captured query block: inputs and outputs are the persistent
        buffers ``_prepare_query`` fills (input ids, positions, target hidden,
        active rows, draft indices) and ``draft_tokens``."""
        with set_forward_context(
            attn_metadata,
            self._draft_vllm_config,
            num_tokens=num_tokens,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
            slot_mapping=slot_mappings,
            is_padding=self.input_buffers.is_padding[:num_tokens],
        ):
            # The size-1 graph holds reads A
            # and B; _propose_full decides on read C after the replay.
            if self._head_batch_for(num_reqs):
                self.head_batch.run(
                    self.model,
                    self.input_buffers.input_ids[:num_tokens],
                    self.input_buffers.positions[:num_tokens],
                    self.target_hidden_states[:num_reqs],
                    self.active_requests[:num_reqs],
                    self.draft_tokens,
                )
                return
            use_lc = getattr(self, "use_logit_correction", False)
            run_dfly_query(
                self.model,
                self.input_buffers.input_ids[:num_tokens],
                self.input_buffers.positions[:num_tokens],
                self.target_hidden_states[:num_reqs],
                self.active_requests[:num_reqs],
                self.draft_tokens,
                self._sample_from_logits if use_lc else self._sample_step,
                local_pick=self._use_local_logit_correction_pick(),
                num_steps=getattr(self, "num_speculative_steps", None),
            )


    def _head_batch_for(self, batch: int) -> bool:
        head_batch = getattr(self, "head_batch", None)
        return head_batch is not None and head_batch.eligible(self, batch)


    def _use_local_logit_correction_pick(self) -> bool:
        return bool(
            getattr(self, "use_logit_correction", False)
            and getattr(self, "use_local_argmax_reduction", False)
            and getattr(self, "draft_logits", None) is None
        )

    # --------------------------------------------------------------- propose
    def _dummy_propose_inputs(self) -> DFlyProposeInputs:
        """Placeholders for dummy runs; never read with ``num_reqs=0``."""
        return DFlyProposeInputs(
            query_start_loc=self.input_buffers.query_start_loc,
            positions=self.input_buffers.positions,
            idx_mapping=self.idx_mapping,
            num_sampled=self.source_rows,
            num_rejected=self.source_rows,
            last_sampled=self.draft_tokens[:, 0],
            last_hidden_states=self.target_hidden_states,
            temperature=self.temperature,
            seeds=self.seeds,
        )

    def _prepare_query(
        self, inputs: DFlyProposeInputs, num_reqs: int, batch: int, with_slots: bool
    ) -> None:
        assert self.reuse is not None
        buffers = self.input_buffers
        prepare_dfly_inputs(
            input_ids=buffers.input_ids,
            positions=buffers.positions,
            is_padding=buffers.is_padding,
            query_start_loc=buffers.query_start_loc,
            seq_lens=buffers.seq_lens,
            active=self.active_requests,
            source_rows=self.source_rows,
            anchors=self.anchors,
            target_hidden_out=self.target_hidden_states,
            draft_idx_mapping=self.idx_mapping,
            out_temperature=self.temperature,
            out_seeds=self.seeds,
            target_query_start_loc=inputs.query_start_loc,
            target_positions=inputs.positions,
            idx_mapping=inputs.idx_mapping,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            target_hidden=inputs.last_hidden_states,
            temperature=inputs.temperature,
            seeds=inputs.seeds,
            max_model_len=self.max_model_len,
            mask_token_id=self.model.config.mask_token_id,
            query_width=self.num_query_per_req,
            num_reqs=num_reqs,
            padded_batch=batch,
        )
        # prepare_dfly_inputs writes every row in [0, batch) for eager calls,
        # and every row in [0, padded_batch) for graph calls. The remaining
        # scratch tail is not consumed by this query or its index update.
        clear_unused_draft_idx_mapping(
            self.idx_mapping, batch, skip=self._skip_unused_idx_mapping_clear
        )
        count = batch * self.num_query_per_req
        if with_slots:
            assert self._slot_mappings is not None
            # The target's slot kernel: an inactive row (idx -1) gets PAD, and
            # under DCP only the owner rank of a position gets a local slot.
            self.block_tables.compute_slot_mappings(
                self.idx_mapping[:batch],
                buffers.query_start_loc[: batch + 1],
                buffers.positions[:count],
                count,
                out=self._slot_mappings,
            )
        self.reuse.update_indices(
            self.active_requests,
            self.source_rows,
            self.anchors,
            batch,
            inputs.query_start_loc,
        )

    def _sample_step(self, step: int, hidden: torch.Tensor) -> torch.Tensor:
        """Draft tokens at query offset ``step + 1``, keyed by the prior position."""
        batch = hidden.shape[0]
        return self.sample_draft(
            hidden,
            self.anchors[:batch] + step,
            self.idx_mapping[:batch],
            self.temperature,
            self.seeds,
            self._step_cols[step],
            self.draft_logits,
            spec_step_idx=step,
            num_steps=self.num_speculative_steps,
        )

    # Full-gather DFly2.1 sampling from corrected
    # logits (greedy or probabilistic Gumbel/watermark) without modifying
    # DraftModelSpeculator.sample_draft.
    def _sample_from_logits(self, step: int, logits: torch.Tensor) -> torch.Tensor:
        batch = logits.shape[0]
        pos = self.anchors[:batch] + step
        idx = self.idx_mapping[:batch]
        col = self._step_cols[step]
        if self.draft_logits is not None and self.draft_watermarker is not None:
            sampled = self.draft_watermarker.sample(
                logits,
                idx,
                self.temperature,
                self.seeds,
                pos,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=self.draft_logits.values,
                logits_cache_col=col,
                use_fp64=self.use_fp64_gumbel,
                num_steps=self.num_speculative_steps,
            )
        elif self.draft_logits is not None:
            sampled = gumbel_sample(
                logits,
                idx,
                self.temperature,
                self.seeds,
                pos,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=self.draft_logits.values,
                logits_cache_col=col,
                use_fp64=self.use_fp64_gumbel,
                logits_cache_row_mapping=self.draft_logits.row_mapping,
                **(
                    {"step_keyed_draft_step": col}
                    if getattr(self, "step_keyed_rng", False)
                    else {}
                ),
            )
        else:
            sampled = greedy_argmax(logits)
        self._maybe_predict_acceptance(logits, idx, col)
        return sampled

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        batch = input_batch.num_reqs
        width = self.num_query_per_req
        count = batch * width
        result = self.draft_tokens[:batch]
        if batch == 0 or num_speculative_tokens == 0:
            return result.fill_(-1)
        if count > self.max_num_tokens:
            raise ValueError("DFly query block exceeds max_num_batched_tokens")
        assert self.reuse is not None
        with_attn = not (dummy_run and skip_attn_for_dummy_run)
        if with_attn and not dummy_run and not self._storage_validated:
            self.reuse.validate_storage()
            self._storage_validated = True
        if dummy_run:
            inputs, num_reqs = self._dummy_propose_inputs(), 0
        else:
            inputs = DFlyProposeInputs(
                query_start_loc=input_batch.query_start_loc,
                positions=input_batch.positions,
                idx_mapping=input_batch.idx_mapping,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                last_hidden_states=last_hidden_states,
                temperature=temperature,
                seeds=seeds,
            )
            num_reqs = batch
        # A FULL replay when a draft graph covers the
        # batch: stage the inputs at the graph's padded size, rebuild the
        # metadata into the builders' persistent buffers, replay.
        manager = getattr(self, "cudagraph_manager", None)
        if manager is not None and with_attn and not dummy_run and not is_profile:
            desc, _ = dispatch_cg_and_sync_dp(
                manager,
                batch,
                count,
                uniform_token_count=width,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
            )
            if desc.cg_mode == CUDAGraphMode.FULL:
                return self._propose_full(input_batch, inputs, batch, desc)
        self._prepare_query(inputs, num_reqs, batch, with_slots=with_attn)

        metadata = None
        slots_by_layer = None
        descriptor = BatchExecutionDescriptor(CUDAGraphMode.NONE, count, batch)
        if with_attn:
            upper = torch.zeros(batch, dtype=torch.int32, device="cpu")
            upper.copy_(input_batch.seq_lens_cpu_upper_bound[:batch])
            self.draft_max_seq_len = min(int(upper.max()) + width, self.max_model_len)
            assert self._slot_mappings is not None
            metadata = self._build_attn_metadata(
                num_reqs=batch,
                batch_desc=descriptor,
                query_start_loc_np=self.arange_np[: batch + 1] * width,
                seq_lens_cpu_upper_bound=upper,
                step=width,
                causal=True,
                slot_mappings=self._slot_mappings[:, :count],
            )
            slots_by_layer = build_slot_mappings_by_layer(
                self._slot_mappings[:, :count], self.kv_cache_config
            )
        self._prepare_eplb_forward(count)
        with set_forward_context(
            metadata,
            self._draft_vllm_config,
            num_tokens=count,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            batch_descriptor=BatchDescriptor(num_tokens=count),
            slot_mapping=slots_by_layer,
            is_padding=self.input_buffers.is_padding[:count],
        ):

            if not dummy_run and self._head_batch_for(batch):
                self.head_batch.run(
                    self.model,
                    self.input_buffers.input_ids[:count],
                    self.input_buffers.positions[:count],
                    self.target_hidden_states[:batch],
                    self.active_requests[:batch],
                    self.draft_tokens,
                )
                self.head_batch.finish(self.model, self.draft_tokens, batch)
                return result
            use_lc = getattr(self, "use_logit_correction", False)
            run_dfly_query(
                self.model,
                self.input_buffers.input_ids[:count],
                self.input_buffers.positions[:count],
                self.target_hidden_states[:batch],
                self.active_requests[:batch],
                self.draft_tokens,
                self._sample_from_logits if use_lc else self._sample_step,
                local_pick=self._use_local_logit_correction_pick(),
                num_steps=getattr(self, "num_speculative_steps", None),
            )
        return result


    def _propose_full(
        self,
        input_batch: InputBatch,
        inputs: DFlyProposeInputs,
        batch: int,
        desc: BatchExecutionDescriptor,
    ) -> torch.Tensor:
        width = self.num_query_per_req
        graph_batch = desc.num_reqs or batch
        assert graph_batch >= batch and desc.num_tokens == graph_batch * width
        # Rows batch..graph_batch are inactive padding (-1 drafts, -1 indices).
        self._prepare_query(inputs, batch, graph_batch, with_slots=True)
        upper = torch.zeros(batch, dtype=torch.int32, device="cpu")
        upper.copy_(input_batch.seq_lens_cpu_upper_bound[:batch])
        self.draft_max_seq_len = min(int(upper.max()) + width, self.max_model_len)
        assert self._slot_mappings is not None
        # The DCP-local lengths of the padded rows too: the graph reads all
        # graph_batch rows, and the base builder fills only the live ones.
        dcp_local = None
        if self.dcp_size > 1:
            from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens

            dcp_local = prepare_dcp_local_seq_lens(
                self.input_buffers.dcp_local_seq_lens,
                self.input_buffers.seq_lens,
                batch,
                self.dcp_size,
                self.block_tables.cp_rank,
                self.block_tables.cp_interleave,
                num_reqs_padded=graph_batch,
            )
        self._build_attn_metadata(
            num_reqs=batch,
            batch_desc=desc,
            query_start_loc_np=self.arange_np[: batch + 1] * width,
            seq_lens_cpu_upper_bound=upper,
            step=width,
            causal=True,
            dcp_local_seq_lens=dcp_local,
            # the buffer the graphs were captured against (_DraftSlotTables)
            slot_mappings=self._slot_mappings[:, : desc.num_tokens],
        )
        self._prepare_eplb_forward(desc.num_tokens)
        self.cudagraph_manager.run_fullgraph(desc)
        # Read C, eagerly, only on a miss.
        if self._head_batch_for(graph_batch):
            self.head_batch.finish(self.model, self.draft_tokens, batch)
        return self.draft_tokens[:batch]
