# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Composite DMTP speculator (1-step native MTP prefix + 6-slot HC DFlash2)."""

import copy
import os
from dataclasses import replace as dc_replace
from typing import Any

import torch
import torch.nn as nn

from vllm.compilation.backends import set_model_tag
from vllm.config import (
    SpeculativeConfig,
    VllmConfig,
    get_layers_from_vllm_config,
    replace as config_replace,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import in_single_pp_stage
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.merlin.flashinfer_smallq import note_event, plan_identity
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cp_utils import cp_local_slot
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
    CandidateSampler,
    DFlash2Speculator,
)
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    prepare_prefill_inputs,
)
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config
from vllm.v1.worker.utils import AttentionGroup, get_uniform_decode_token_count

logger = init_logger(__name__)


@triton.jit(do_not_specialize=["max_num_tokens"])
def _prepare_dmtp_inputs_kernel(
    # Outputs
    out_input_ids_ptr,
    out_query_positions_ptr,
    out_is_padding_ptr,
    out_query_start_loc_ptr,
    out_seq_lens_ptr,
    out_query_slot_mapping_ptr,
    out_context_positions_ptr,
    out_context_slot_mapping_ptr,
    out_sample_indices_ptr,
    out_sample_pos_ptr,
    out_sample_idx_mapping_ptr,
    out_temperature_ptr,
    out_seeds_ptr,
    # Inputs from target batch + Stage 1 T1
    target_positions_ptr,
    target_query_start_loc_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    t1_tokens_ptr,
    # Sampling params
    temperature_ptr,
    seeds_ptr,
    # Block table for slot mapping lookup.
    block_table_ptr,
    block_table_stride,
    # Scalars
    parallel_drafting_token_id,
    block_size,
    block_stride,
    num_query_per_req,
    num_dflash_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    num_reqs = tl.num_programs(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)

    ctx_start = tl.load(target_query_start_loc_ptr + req_idx)
    ctx_end = tl.load(target_query_start_loc_ptr + req_idx + 1)
    num_ctx = ctx_end - ctx_start

    num_rejected = tl.load(num_rejected_ptr + req_idx)
    valid_ctx_end = ctx_end - num_rejected
    num_valid_ctx = valid_ctx_end - ctx_start

    num_sampled = tl.load(num_sampled_ptr + req_idx)
    if num_sampled > 0:
        bonus_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
    else:
        bonus_token = tl.load(next_prefill_tokens_ptr + req_state_idx).to(tl.int32)
    t1_token = tl.load(t1_tokens_ptr + req_idx).to(tl.int32)

    last_valid_pos = tl.load(target_positions_ptr + valid_ctx_end - 1)
    query_base = req_idx * num_query_per_req

    j = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    is_ctx = j < num_ctx
    is_valid_ctx = j < num_valid_ctx
    is_query = (j >= num_valid_ctx) & (j < num_valid_ctx + num_query_per_req)
    query_off = j - num_valid_ctx

    # --- Context positions / slots ---
    ctx_pos_idx = ctx_start + tl.where(is_ctx, j, 0)
    ctx_pos = tl.load(target_positions_ptr + ctx_pos_idx, mask=is_valid_ctx, other=0)
    ctx_block_num = ctx_pos // (block_size * CP_SIZE)
    ctx_in_bounds = (
        is_valid_ctx
        & (ctx_pos >= 0)
        & (ctx_pos < max_model_len)
        & (ctx_block_num >= 0)
        & (ctx_block_num < block_table_stride)
    )
    ctx_block_id = tl.load(
        block_table_ptr
        + req_idx.to(tl.int64) * block_table_stride
        + ctx_block_num.to(tl.int64),
        mask=ctx_in_bounds,
        other=0,
    ).to(tl.int64)
    ctx_resident = ctx_in_bounds & (ctx_block_id > 0)
    local_ctx_slot = cp_local_slot(
        ctx_pos,
        ctx_block_id,
        block_size,
        block_stride,
        cp_rank,
        CP_SIZE,
        CP_INTERLEAVE,
        PAD_SLOT_ID,
    )
    ctx_slot = tl.where(ctx_resident, local_ctx_slot, PAD_SLOT_ID)
    tl.store(out_context_positions_ptr + ctx_start + j, ctx_pos, mask=is_ctx)
    tl.store(out_context_slot_mapping_ptr + ctx_start + j, ctx_slot, mask=is_ctx)

    # --- Query block [A, T1, MASK*6] positions / input_ids / slots ---
    query_pos = last_valid_pos + 1 + query_off
    query_idx = query_base + query_off
    input_id = tl.where(
        query_off == 0,
        bonus_token,
        tl.where(query_off == 1, t1_token, parallel_drafting_token_id),
    )

    q_block_num = query_pos // (block_size * CP_SIZE)
    q_in_bounds = (
        is_query
        & (query_pos >= 0)
        & (query_pos < max_model_len)
        & (q_block_num >= 0)
        & (q_block_num < block_table_stride)
    )
    q_block_id = tl.load(
        block_table_ptr
        + req_idx.to(tl.int64) * block_table_stride
        + q_block_num.to(tl.int64),
        mask=q_in_bounds,
        other=0,
    ).to(tl.int64)
    q_resident = q_in_bounds & (q_block_id > 0)
    local_q_slot = cp_local_slot(
        query_pos,
        q_block_id,
        block_size,
        block_stride,
        cp_rank,
        CP_SIZE,
        CP_INTERLEAVE,
        PAD_SLOT_ID,
    )
    q_slot = tl.where(q_resident, local_q_slot, PAD_SLOT_ID)

    tl.store(out_input_ids_ptr + query_idx, input_id, mask=is_query)
    tl.store(out_is_padding_ptr + query_idx, False, mask=is_query)
    clamped_query_pos = tl.minimum(query_pos, max_model_len - 1)
    tl.store(out_query_positions_ptr + query_idx, clamped_query_pos, mask=is_query)
    tl.store(out_query_slot_mapping_ptr + query_idx, q_slot, mask=is_query)

    # --- Sample slots [1..6] predicting T2..T7 ---
    # Slot k (1..6) predicts token k+1 at pos (query_pos + 1); _selector_walk_kernel
    # subtracts 1 so Gumbel draws key by query_pos = pos(T_{k+1}) - 1.
    is_sample = is_query & (query_off >= 1) & (query_off <= num_dflash_steps)
    sample_idx = req_idx * num_dflash_steps + (query_off - 1)
    sample_pos = query_pos + 1
    tl.store(out_sample_indices_ptr + sample_idx, query_idx, mask=is_sample)
    tl.store(out_sample_pos_ptr + sample_idx, sample_pos, mask=is_sample)
    tl.store(out_sample_idx_mapping_ptr + sample_idx, req_state_idx, mask=is_sample)

    if block_idx == 0:
        tl.store(out_query_start_loc_ptr + req_idx, query_base)
        tl.store(
            out_seq_lens_ptr + req_idx,
            tl.minimum(last_valid_pos + 1 + num_query_per_req, max_model_len),
        )
        tl.store(
            out_temperature_ptr + req_state_idx,
            tl.load(temperature_ptr + req_state_idx),
        )
        tl.store(out_seeds_ptr + req_state_idx, tl.load(seeds_ptr + req_state_idx))
        if req_idx == num_reqs - 1:
            last_query_end = num_reqs * num_query_per_req
            for i in range(num_reqs, max_num_reqs + 1, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs + 1
                tl.store(out_query_start_loc_ptr + block, last_query_end, mask=mask)
            for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_reqs
                tl.store(out_seq_lens_ptr + block, 0, mask=mask)
            pad_start = num_reqs * num_dflash_steps
            pad_end = max_num_reqs * num_dflash_steps
            for i in range(pad_start, pad_end, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < pad_end
                tl.store(out_sample_indices_ptr + block, 0, mask=mask)
                tl.store(out_sample_pos_ptr + block, 0, mask=mask)
                tl.store(out_sample_idx_mapping_ptr + block, -1, mask=mask)
            q_pad_start = num_reqs * num_query_per_req
            for i in range(q_pad_start, max_num_tokens, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                mask = block < max_num_tokens
                tl.store(out_input_ids_ptr + block, 0, mask=mask)
                tl.store(out_query_positions_ptr + block, 0, mask=mask)
                tl.store(out_is_padding_ptr + block, True, mask=mask)
                tl.store(out_query_slot_mapping_ptr + block, PAD_SLOT_ID, mask=mask)


def prepare_dmtp_inputs(
    input_buffers: InputBuffers,
    query_slot_mapping: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor,
    sample_indices: torch.Tensor,
    sample_pos: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    input_batch: InputBatch,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    t1_tokens: torch.Tensor,
    input_temperature: torch.Tensor,
    input_seeds: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    block_stride: int,
    cp_rank: int,
    cp_size: int,
    cp_interleave: int,
    parallel_drafting_token_id: int,
    num_query_per_req: int,
    num_dflash_steps: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    num_reqs_override: int | None = None,
) -> None:
    num_reqs = input_batch.num_reqs if num_reqs_override is None else num_reqs_override
    assert 0 < num_reqs <= input_batch.num_reqs
    max_target_query_len = int(input_batch.num_scheduled_tokens[:num_reqs].max())
    max_tokens_per_req = max_target_query_len + num_query_per_req
    # Constant BLOCK_SIZE=256 (with do_not_specialize max_num_tokens) keeps a single
    # Triton specialization across prefill chunks, decode steps, and padded tails.
    block_threads = 256
    num_blocks = triton.cdiv(max_tokens_per_req, block_threads)
    _prepare_dmtp_inputs_kernel[(num_reqs, num_blocks)](
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.is_padding,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch.positions,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        t1_tokens,
        input_temperature,
        input_seeds,
        block_table,
        block_table.stride(0),
        parallel_drafting_token_id,
        block_size,
        block_stride,
        num_query_per_req,
        num_dflash_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=cp_size,
        CP_INTERLEAVE=cp_interleave,
        BLOCK_SIZE=block_threads,
    )


class _DraftLogitsSlice:
    """Lightweight step-slice view over DraftLogitsCache for CandidateSampler."""

    __slots__ = ("values", "row_mapping")

    def __init__(self, values: torch.Tensor, row_mapping: torch.Tensor | None):
        self.values = values
        self.row_mapping = row_mapping


class DMTPSpeculator(DFlash2Speculator):
    """Two-stage DMTP speculator: 1-step native MTP (T1) + 6-slot HC DFlash2 (T2..T7)."""

    _speculator_name = "DMTP"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        orig_vllm_config = vllm_config
        super().__init__(vllm_config, device)

        self._dmtp_eager = os.environ.get("VLLM_DMTP_EAGER", "0") == "1"
        if self._dmtp_eager:
            logger.warning(
                "DMTP diagnostic eager mode enabled (VLLM_DMTP_EAGER=1); "
                "draft steps run eagerly."
            )

        draft_config = self.draft_model_config.hf_config.dflash_config
        scored_slots = list(draft_config["scored_query_slots"])
        is_t1_fusion = draft_config.get("mtp_t1_fusion") is True
        expected_slots = (
            list(range(1, self.num_speculative_steps + 1))
            if is_t1_fusion
            else list(range(1, self.num_speculative_steps))
        )
        if self.num_speculative_steps != 7 or scored_slots != expected_slots:
            raise ValueError(
                f"DMTPSpeculator expects K=7 and scored_query_slots={expected_slots}, "
                f"got K={self.num_speculative_steps}, scored_query_slots={scored_slots}."
            )
        # Slots [1..6] predict T2..T7 in both 35B and t1_fusion modes.
        self.num_dflash_steps = self.num_speculative_steps - 1

        # Resize DFlash2 sampling buffers and sampler from K=7 down to 6 tail steps.
        max_dflash_sampled = self.max_num_reqs * self.num_dflash_steps
        self.sample_indices = torch.zeros(
            max_dflash_sampled, dtype=torch.int64, device=device
        )
        self.sample_pos = torch.zeros(
            max_dflash_sampled, dtype=torch.int64, device=device
        )
        self.sample_idx_mapping = torch.full(
            (max_dflash_sampled,), -1, dtype=torch.int64, device=device
        )
        self.sample_col = torch.arange(
            1, self.num_speculative_steps, dtype=torch.int32, device=device
        ).repeat(self.max_num_reqs)
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, self.num_dflash_steps, self.top_k, device
        )

        # Stage 1 (MTP T1) top-16 sampler & contiguous output scratch buffers
        # (CandidateSampler writes row-major contiguous token tensors).
        self.t1_sampler = CandidateSampler(self.max_num_reqs, 1, self.top_k, device)
        self._t1_tokens = torch.zeros(self.max_num_reqs, 1, dtype=torch.int64, device=device)
        self._dflash_tokens = torch.zeros(
            self.max_num_reqs, self.num_dflash_steps, dtype=torch.int64, device=device
        )
        self.t1_sample_pos = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.t1_idx_mapping = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int64, device=device
        )
        self._mtp_hidden = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )
        max_query_buf = max(self._query_pad_tokens, self.max_num_reqs * self.num_query_per_req)
        self._query_embeds = torch.zeros(
            max_query_buf, self.hidden_size, dtype=self.dtype, device=device
        )

        # Build embedded 1-step native MTP speculator (causal QSA, BF16, greedy/top-k logits).
        mtp_spec_cfg = SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1,
            draft_sample_method="greedy",
            rejection_sample_method=self.speculative_config.rejection_sample_method,
            target_model_config=orig_vllm_config.model_config,
            target_parallel_config=orig_vllm_config.parallel_config,
        )
        mtp_vllm_config = copy.copy(orig_vllm_config)
        mtp_vllm_config.speculative_config = mtp_spec_cfg
        mtp_vllm_config.attention_config = config_replace(
            orig_vllm_config.attention_config, use_non_causal=False
        )
        mtp_comp_cfg = getattr(orig_vllm_config, "compilation_config", None)
        if mtp_comp_cfg is not None and (
            getattr(mtp_comp_cfg, "prefill_cudagraph_capture_token_sizes", None) is not None
            or getattr(mtp_comp_cfg, "decode_cudagraph_capture_request_sizes", None) is not None
            or getattr(mtp_comp_cfg, "max_prefill_cudagraph_capture_tokens", None) is not None
            or getattr(mtp_comp_cfg, "max_decode_cudagraph_capture_requests", None) is not None
        ):
            mtp_comp_cfg = copy.copy(mtp_comp_cfg)
            mtp_comp_cfg.cudagraph_capture_sizes = None
            mtp_comp_cfg.max_cudagraph_capture_size = None
            mtp_vllm_config.compilation_config = mtp_comp_cfg
        self.mtp_speculator = MTPSpeculator(mtp_vllm_config, device)
        self.dflash_attn_layer_names: set[str] = set()

    def attach_four_card_head(self, head: Any) -> None:
        self.four_card_head = head
        self._four_card_sample_hidden = torch.zeros(
            self.max_num_reqs * self.num_dflash_steps,
            self.hidden_size,
            dtype=self.dtype,
            device=self.device,
        )

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        if not in_single_pp_stage():
            return super().load_draft_model(target_model, target_attn_layer_names)

        # Under PP > 1 (single_pp_stage() active), reuse MTPSpeculator's
        # already-loaded target embedding on the last stage instead of
        # re-reading a duplicate ~1 GiB table from disk.
        speculative_config = self.vllm_config.speculative_config
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal

        draft_vllm_config = config_replace(
            self.vllm_config,
            attention_config=config_replace(
                self.vllm_config.attention_config,
                use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
                backend=speculative_config.attention_backend,
            ),
            cache_config=(
                config_replace(
                    self.vllm_config.cache_config,
                    cache_dtype=speculative_config.kv_cache_dtype,
                )
                if speculative_config.kv_cache_dtype is not None
                else self.vllm_config.cache_config
            ),
            load_config=get_pp_safe_draft_load_config(
                get_draft_load_config(self.vllm_config)
            ),
        )
        draft_vllm_config = speculative_config.apply_draft_eplb_overrides(
            draft_vllm_config
        )
        with set_model_tag("dflash_head"):
            dflash_model = get_model(
                vllm_config=draft_vllm_config, model_config=draft_model_config
            )
        old_embed = getattr(dflash_model.model, "embed_tokens", None)
        if old_embed is not None:
            del dflash_model.model.embed_tokens
        dflash_model.model.embed_tokens = self.mtp_speculator.model.model.embed_tokens

        target_language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        target_lm_head = get_target_lm_head(target_model, target_language_model)
        if target_lm_head is not None:
            if getattr(dflash_model, "lm_head", None) is not None:
                del dflash_model.lm_head
            dflash_model.lm_head = target_lm_head
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return dflash_model

    def load_model(self, target_model: nn.Module) -> None:
        self.mtp_speculator.load_model(target_model)
        super().load_model(target_model)
        self.dflash_attn_layer_names = set(self.draft_attn_layer_names)
        self.draft_attn_layer_names = (
            self.dflash_attn_layer_names | self.mtp_speculator.draft_attn_layer_names
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Verify draft layer registration covers both MTP and DFlash2 cleanly.
        all_attn = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        for name in self.draft_attn_layer_names:
            assert all_attn[name].is_draft_layer, f"Expected is_draft_layer on {name}"

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        self.mtp_speculator.set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        union_layers = self.draft_attn_layer_names
        self.draft_attn_layer_names = self.dflash_attn_layer_names
        try:
            super().set_attn(
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
                kernel_block_sizes,
            )
        finally:
            self.draft_attn_layer_names = union_layers

    def update_max_model_len(self, max_model_len: int) -> None:
        self.mtp_speculator.update_max_model_len(max_model_len)
        super().update_max_model_len(max_model_len)

    def shutdown(self) -> None:
        self.mtp_speculator.shutdown()
        super().shutdown()

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Stage 1 (native 1-step MTP) runs at target's K+1 verify width (= 8 tokens/req),
        # not standalone MTP's decode_query_len=2, and has no multi-step AR decode.
        self.mtp_speculator.prefill_cudagraph_manager = SpeculatorCudaGraphManager(
            self.mtp_speculator.vllm_config,
            self.device,
            cudagraph_mode,
            self.mtp_speculator.vllm_config.get_decode_cudagraph_query_lens(
                self.num_speculative_steps + 1
            ),
        )
        self.mtp_speculator.decode_cudagraph_manager = None
        # Expose on DMTPSpeculator so serving_jit.warm_runner sees both managers.
        self.prefill_cudagraph_manager = self.mtp_speculator.prefill_cudagraph_manager
        super().init_cudagraph_manager(cudagraph_mode)

    def _capture_mtp_stage(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
    ) -> None:
        self._run_mtp_stage(
            num_reqs,
            num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            mm_inputs=None,
            skip_sample=False,
        )

    def capture(self) -> None:
        if self._dmtp_eager:
            logger.warning(
                "DMTP eager mode active (VLLM_DMTP_EAGER=1): "
                "skipping DMTP draft CUDA graph capture."
            )
            return

        logger.info("Capturing dual CUDA graphs for DMTP Stage 1 (native MTP)...")
        self.mtp_speculator.last_token_indices.zero_()
        self.mtp_speculator.idx_mapping.fill_(-1)
        self.t1_sample_pos.zero_()
        self.t1_idx_mapping.fill_(-1)
        self._mtp_hidden.zero_()
        self._t1_tokens.zero_()

        mtp_mgr = self.mtp_speculator.prefill_cudagraph_manager
        assert mtp_mgr is not None
        if mtp_mgr.use_breakable_cg:
            mtp_mgr.init_breakable_cg_runner(self.mtp_speculator.model)

        mtp_input_buffers, mtp_attn_groups = self.mtp_speculator._prefill_capture_inputs()
        self.mtp_speculator.on_prefill_begin(self.max_num_reqs)
        try:
            mtp_mgr.capture(
                self._capture_mtp_stage,
                self.mtp_speculator.model_state,
                mtp_input_buffers,
                self.mtp_speculator.block_tables,
                mtp_attn_groups,
                self.mtp_speculator.kv_cache_config,
                progress_bar_desc="Capturing dmtp-mtp prefill CUDA graphs",
                slot_mappings_buffer=self.mtp_speculator._prefill_capture_slot_mappings(),
            )
        finally:
            self.mtp_speculator.on_prefill_end(self.max_num_reqs)

        self._query_embeds.zero_()
        self._dflash_tokens.zero_()
        self._mtp_hidden.zero_()
        self._t1_tokens.zero_()
        super().capture()

    @torch.inference_mode()
    def _run_mtp_stage(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None,
        *,
        skip_sample: bool,
    ) -> None:
        mtp_sample_hidden, _ = self.mtp_speculator._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            mm_inputs=mm_inputs,
        )
        if skip_sample:
            return

        last_token_indices = self.mtp_speculator.last_token_indices[:num_reqs]
        self._mtp_hidden[:num_reqs].copy_(mtp_sample_hidden[last_token_indices])

        positions = self.mtp_speculator.input_buffers.positions[last_token_indices]
        # CandidateSampler subtracts 1, so positions + 2 yields key last_valid_pos + 1 = pos(T1) - 1.
        self.t1_sample_pos[:num_reqs].copy_(positions + 2)

        if (
            self.four_card_head is not None
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        ):
            return
        self._finish_t1_sampling(num_reqs)

    def _slice_draft_logits(self, step_slice: slice) -> _DraftLogitsSlice | None:
        if self.draft_logits is None:
            return None
        if isinstance(self.draft_logits, torch.Tensor):
            return _DraftLogitsSlice(self.draft_logits[:, step_slice, :], None)
        return _DraftLogitsSlice(
            self.draft_logits.values[:, step_slice, :],
            self.draft_logits.row_mapping,
        )

    def _finish_t1_sampling(self, num_reqs: int) -> None:
        # Raw BF16 lm_head top-K for T1 (no learned predecessor edge scores on step 0).
        t1_cand_ids, t1_unary = self._compute_candidates(self._mtp_hidden[:num_reqs])
        t1_cand_ids = t1_cand_ids.unsqueeze(1)
        t1_scores = t1_unary[:, None, None, :].expand(-1, 1, self.top_k, -1)
        t1_draft_logits = self._slice_draft_logits(slice(None, 1))
        self.t1_sampler.sample(
            t1_cand_ids,
            t1_scores,
            num_reqs,
            self.t1_sample_pos,
            self.t1_idx_mapping,
            self.mtp_speculator.temperature,
            self.mtp_speculator.seeds,
            self._t1_tokens,
            t1_draft_logits,
            self.use_fp64_gumbel,
        )
        self.draft_tokens[:num_reqs, :1].copy_(self._t1_tokens[:num_reqs])

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> torch.Tensor:
        num_blocks = num_tokens // self.num_query_per_req
        embeds = self.model.embed_input_ids(self.input_buffers.input_ids[:num_tokens])
        self._query_embeds[:num_tokens].copy_(embeds)
        self.model.apply_mtp_prefix_conditioner(
            self._query_embeds[:num_tokens],
            self._mtp_hidden[:num_blocks],
            inplace=True,
        )
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
            is_padding=self.input_buffers.is_padding[:num_tokens],
        ):
            return self.model(
                input_ids=self.input_buffers.input_ids[:num_tokens],
                positions=self.input_buffers.positions[:num_tokens],
                inputs_embeds=self._query_embeds[:num_tokens],
            )

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # Anchor candidate_selector on T1 (slot 1), NOT bonus token A (slot 0).
        num_reqs = candidate_ids.shape[0]
        anchor_token_ids = self.input_buffers.input_ids[
            1 : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        return self.model.model.candidate_selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_sample = num_reqs * self.num_dflash_steps
        sample_hidden = last_hidden_states[self.sample_indices[:num_sample]]
        if self.four_card_head is not None:
            assert self._four_card_sample_hidden is not None
            self._four_card_sample_hidden[:num_sample].copy_(sample_hidden)
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return
            self._finish_draft_sampling(num_reqs)
            return

        hidden_states = sample_hidden.view(num_reqs, self.num_dflash_steps, -1)
        self._sample_dflash_from_hidden(num_reqs, hidden_states)

    def _after_full_cudagraph_replay(self, num_reqs: int) -> None:
        if self.four_card_head is not None:
            self._finish_draft_sampling(num_reqs)

    def _finish_draft_sampling(self, num_reqs: int) -> None:
        assert self._four_card_sample_hidden is not None
        num_sample = num_reqs * self.num_dflash_steps
        hidden_states = self._four_card_sample_hidden[:num_sample].view(
            num_reqs, self.num_dflash_steps, -1
        )
        self._sample_dflash_from_hidden(num_reqs, hidden_states)

    def _sample_dflash_from_hidden(
        self, num_reqs: int, hidden_states: torch.Tensor
    ) -> None:
        candidate_ids, unary_logits = self._compute_candidates(
            hidden_states.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(num_reqs, self.num_dflash_steps, self.top_k)
        unary_logits = unary_logits.view_as(candidate_ids)
        scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)
        dflash_draft_logits = self._slice_draft_logits(slice(1, None))
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self._dflash_tokens,
            dflash_draft_logits,
            self.use_fp64_gumbel,
        )
        self.draft_tokens[:num_reqs, 1:].copy_(self._dflash_tokens[:num_reqs])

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
        num_reqs = input_batch.num_reqs
        if dummy_run and dp_sync_state is not None:
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)
        spec_tokens = (
            self.num_speculative_steps
            if num_speculative_tokens is None
            else int(num_speculative_tokens)
        )
        if self.four_card_head is not None:
            self.four_card_head.begin_step(
                num_reqs,
                spec_tokens,
                real_step=(not dummy_run) and (not is_profile) and (spec_tokens > 0),
            )
        try:
            return self._propose_body(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
        finally:
            if self.four_card_head is not None:
                self.four_card_head.end_step()

    def _propose_body(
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
        if self.mtp_speculator.pcp_manager is not self.pcp_manager:
            self.mtp_speculator.pcp_manager = self.pcp_manager

        num_reqs = input_batch.num_reqs
        if dummy_run and dp_sync_state is not None:
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)
        num_target_tokens = input_batch.num_tokens
        num_tokens_padded = input_batch.num_tokens_after_padding
        num_query_tokens = num_reqs * self.num_query_per_req
        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        self.draft_max_seq_len = min(
            max_seq_len + self.num_query_per_req, self.max_model_len
        )

        # Stage 1: prepare native 1-step MTP prefill inputs + HC residual [T, 4*H].
        self.mtp_speculator._copy_request_inputs(
            num_reqs,
            input_batch.idx_mapping,
            temperature,
            seeds,
            dummy_run=dummy_run,
        )
        # Keep t1_idx_mapping outside Stage 1 graph capture so replaying a
        # larger padded graph batch leaves padded rows inert (-1).
        if dummy_run:
            self.t1_idx_mapping.fill_(-1)
        else:
            self.t1_idx_mapping[:num_reqs].copy_(self.mtp_speculator.idx_mapping[:num_reqs])
            self.t1_idx_mapping[num_reqs:].fill_(-1)
        prepare_prefill_inputs(
            self.mtp_speculator.last_token_indices,
            self.mtp_speculator.current_draft_step,
            self.mtp_speculator.input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            self.max_num_reqs,
        )
        self.mtp_speculator.hidden_states[:num_tokens_padded].copy_(last_hidden_states)

        if dummy_run and skip_attn_for_dummy_run:
            self.mtp_speculator.on_prefill_begin(num_reqs)
            try:
                self._run_mtp_stage(
                    num_reqs,
                    num_tokens_padded,
                    attn_metadata=None,
                    slot_mappings=None,
                    num_tokens_across_dp=None,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    mm_inputs=mm_inputs,
                    skip_sample=False,
                )
            finally:
                self.mtp_speculator.on_prefill_end(num_reqs)
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self.model.precompute_and_store_context_kv(
                self.hidden_states[:num_target_tokens],
                self.context_positions[:num_target_tokens],
            )
            if num_speculative_tokens == 0:
                return self.draft_tokens[:num_reqs]
            self._prepare_eplb_forward(num_query_tokens)
            self._generate_draft(
                num_reqs,
                num_query_tokens,
                attn_metadata=None,
                slot_mappings=None,
                num_tokens_across_dp=None,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )
            return self.draft_tokens[:num_reqs]

        # Stage 1 forward + T1 top-16 sample (or KV sync when skip_sample=True).
        skip_sample = num_speculative_tokens == 0
        max_query_len = input_batch.num_scheduled_tokens.max()
        uniform_token_count = get_uniform_decode_token_count(
            num_reqs,
            num_target_tokens,
            max_query_len,
            input_batch.decode_graph_eligible,
        )
        mtp_batch_desc, mtp_batch_sync = dispatch_cg_and_sync_dp(
            self.mtp_speculator.prefill_cudagraph_manager,
            num_reqs,
            num_tokens_padded,
            uniform_token_count,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile or self._dmtp_eager or skip_sample,
            dp_sync_state=dp_sync_state,
            parallel_config=self.vllm_config.parallel_config,
        )
        mtp_num_tokens_across_dp = (
            mtp_batch_sync.num_tokens_across_dp
            if mtp_batch_sync is not None
            else None
        )
        self.mtp_speculator._prepare_eplb_forward(num_target_tokens)

        smallq_identity = ()
        if (
            self.mtp_speculator._workload_tile
            and mtp_batch_desc.cg_mode == CUDAGraphMode.FULL
        ):
            smallq_identity = plan_identity(attn_metadata)
            assert self.mtp_speculator.prefill_cudagraph_manager is not None
            if not self.mtp_speculator.prefill_cudagraph_manager.has_fullgraph(
                mtp_batch_desc, smallq_identity
            ):
                mtp_batch_desc = dc_replace(
                    mtp_batch_desc, cg_mode=CUDAGraphMode.NONE
                )
                note_event("dmtp-mtp-prefill FULL fallback to NONE", logger.info)

        self.mtp_speculator.on_prefill_begin(num_reqs)
        try:
            if mtp_batch_desc.cg_mode == CUDAGraphMode.FULL:
                assert self.mtp_speculator.prefill_cudagraph_manager is not None
                self.mtp_speculator.prefill_cudagraph_manager.run_fullgraph(
                    mtp_batch_desc, identity=smallq_identity
                )
                if self.four_card_head is not None and not skip_sample:
                    self._finish_t1_sampling(num_reqs)
            else:
                self._run_mtp_stage(
                    num_reqs,
                    mtp_batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp=mtp_num_tokens_across_dp,
                    cudagraph_runtime_mode=mtp_batch_desc.cg_mode,
                    mm_inputs=mm_inputs,
                    skip_sample=skip_sample,
                )
        finally:
            self.mtp_speculator.on_prefill_end(num_reqs)

        if self.pcp_manager is not None and not dummy_run:
            self.block_tables.gather_block_tables(
                input_batch.idx_mapping, num_reqs_padded=num_reqs
            )

        assert self.draft_kv_cache_group_id >= 0
        query_pad_end = self._query_pad_end()
        t1_col = self._t1_tokens[:, 0]
        for i, gid in enumerate(self.draft_kv_cache_group_ids):
            block_stride = self.block_tables.block_sizes[gid]
            group = self.attn_groups[gid][0]
            if group.kernel_block_stride:
                assert group.kernel_block_size is not None
                block_stride = group.kernel_block_stride * group.kernel_block_size
            prepare_dmtp_inputs(
                self.input_buffers,
                self.block_tables.slot_mappings[gid],
                self.context_positions,
                self._context_slot_mappings[i],
                self.sample_indices,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                input_batch,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                t1_col,
                temperature,
                seeds,
                self.block_tables.input_block_tables[gid],
                self.block_tables.block_sizes[gid],
                block_stride,
                self.block_tables.cp_rank,
                self.dcp_size,
                self.block_tables.cp_interleave,
                self.parallel_drafting_token_id,
                self.num_query_per_req,
                self.num_dflash_steps,
                self.max_num_reqs,
                query_pad_end,
                self.max_model_len,
                num_reqs,
            )

        if skip_sample:
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)
            self.draft_tokens[:num_reqs].fill_(-1)
            return self.draft_tokens[:num_reqs]

        batch_sync, num_batch_tokens = (
            self._build_uniform_batch_dp_sync(
                dp_sync_state,
                num_reqs,
                self.num_query_per_req,
            )
            if dp_sync_state is not None
            else (None, num_query_tokens)
        )
        batch_desc, batch_sync = dispatch_cg_and_sync_dp(
            self.query_cudagraph_manager,
            num_reqs,
            num_batch_tokens,
            uniform_token_count=self.num_query_per_req,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile or self._dmtp_eager,
            dp_sync_state=batch_sync,
            parallel_config=self.vllm_config.parallel_config,
        )
        num_tokens_padded_q = batch_desc.num_tokens
        num_tokens_across_dp = (
            batch_sync.num_tokens_across_dp if batch_sync is not None else None
        )

        is_full_cudagraph = batch_desc.cg_mode == CUDAGraphMode.FULL
        if is_full_cudagraph:
            assert batch_desc.num_reqs is not None
            self._prepare_graph_replay(
                input_batch,
                batch_desc.num_reqs,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
            )
        else:
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)

        if not (is_full_cudagraph and self.supports_decode_metadata_update):
            draft_attn_metadata = self._build_uniform_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                num_query_per_req=self.num_query_per_req,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                step=self.num_query_per_req,
                causal=self._group_causal,
            )
        else:
            self._map_kernel_block_tables()

        self._prepare_eplb_forward(num_query_tokens)

        if is_full_cudagraph:
            assert self.query_cudagraph_manager is not None
            self.query_cudagraph_manager.run_fullgraph(batch_desc)
            self._after_full_cudagraph_replay(num_reqs)
        else:
            draft_slot_mappings_by_layer = build_slot_mappings_by_layer(
                self.block_tables.slot_mappings[:, :num_tokens_padded_q],
                self.kv_cache_config,
            )
            self._generate_draft(
                num_reqs,
                num_tokens_padded_q,
                draft_attn_metadata,
                draft_slot_mappings_by_layer,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=batch_desc.cg_mode,
            )
        return self.draft_tokens[:num_reqs]
