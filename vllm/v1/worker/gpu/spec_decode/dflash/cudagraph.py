# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
from collections.abc import Callable, Mapping
from typing import Any

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import (
    AttentionState,
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.utils import AttentionGroup


def _prepare_dflash_inputs_to_capture(
    num_reqs: int,
    num_tokens: int,
    input_buffers: InputBuffers,
    block_tables: BlockTables,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    full_cudagraph: bool,
    causal: bool | Mapping[int, bool],
) -> AttentionState:
    input_batch = InputBatch.make_dummy(num_reqs, num_tokens, input_buffers)
    input_block_tables = block_tables.get_dummy_block_tables(num_reqs)
    slot_mappings = block_tables.get_dummy_slot_mappings(num_tokens)
    slot_mappings_by_layer = build_slot_mappings_by_layer(
        slot_mappings, kv_cache_config
    )

    query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
    if block_tables.cp_size > 1:
        input_batch.dcp_local_seq_lens = prepare_dcp_local_seq_lens(
            input_buffers.dcp_local_seq_lens,
            input_batch.seq_lens,
            input_batch.num_reqs,
            block_tables.cp_size,
            block_tables.cp_rank,
            block_tables.cp_interleave,
            num_reqs_padded=input_batch.num_reqs_after_padding,
        )
    attn_metadata = build_attn_metadata(
        attn_groups=attn_groups,
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        query_start_loc_gpu=input_batch.query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        max_query_len=(num_tokens + num_reqs - 1) // num_reqs,
        seq_lens=input_batch.seq_lens,
        dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
        max_seq_len=max_model_len,
        block_tables=input_block_tables,
        slot_mappings=slot_mappings,
        kv_cache_config=kv_cache_config,
        for_cudagraph_capture=full_cudagraph,
        causal=causal,
    )
    return AttentionState(attn_metadata, slot_mappings_by_layer)


class DFlashCudaGraphManager(CudaGraphManager):
    """DFlash CudaGraphManager for the parallel-drafting query forward,
    building its own attention metadata from scratch."""

    # (GitHub PR #73 by lucasfoo)
    def _init_candidates(self) -> None:
        if self.cudagraph_mode != CUDAGraphMode.PIECEWISE:
            super()._init_candidates()
            return
        # A DFlash query pass has a uniform query length per request. Capture
        # only reachable uniform shapes (query_len * num_reqs) instead of the
        # generic token-keyed ladder: generic sizes such as 12 tokens across
        # 8 requests make InputBatch.make_dummy produce nonuniform query
        # lengths, which uniform-batch draft attention builders reject.
        scheduler_config = self.vllm_config.scheduler_config
        compilation_config = self.compilation_config
        buffer_capacity = scheduler_config.max_num_batched_tokens
        max_active_seqs = (
            scheduler_config.max_num_active_seqs or scheduler_config.max_num_seqs
        )
        capture_limit = compilation_config.max_prefill_cudagraph_capture_tokens
        if capture_limit is None:
            prefill_sizes = compilation_config.prefill_cudagraph_capture_token_sizes
            capture_limit = (
                max(prefill_sizes, default=0)
                if prefill_sizes is not None
                else buffer_capacity
            )
        shared_limit = compilation_config.max_cudagraph_capture_size
        if shared_limit is not None:
            capture_limit = min(capture_limit, shared_limit)
        max_tokens = min(
            self.max_num_reqs * self.vllm_config.model_config.max_model_len,
            buffer_capacity,
            capture_limit,
        )
        descs: list[BatchExecutionDescriptor] = []
        seen: set[tuple[int, int]] = set()
        for query_len, max_reqs in self.decode_max_reqs.items():
            max_captured_reqs = min(
                max_reqs,
                self.max_num_reqs,
                max_active_seqs,
                max_tokens // query_len,
            )
            for num_reqs in range(1, max_captured_reqs + 1):
                num_tokens = query_len * num_reqs
                if num_tokens > max_tokens:
                    continue
                for lora in self.lora_capture_cases:
                    key = (num_tokens, lora)
                    if key in seen:
                        continue
                    seen.add(key)
                    descs.append(
                        BatchExecutionDescriptor(
                            cg_mode=CUDAGraphMode.PIECEWISE,
                            num_tokens=num_tokens,
                            num_reqs=num_reqs,
                            uniform_token_count=query_len,
                            num_active_loras=lora,
                        )
                    )
        descs.sort(key=lambda d: d.num_tokens, reverse=True)
        if descs:
            self._capture_descs[CUDAGraphMode.PIECEWISE] = descs
        for lora in self.lora_capture_cases:
            lora_descs = sorted(
                (d for d in descs if d.num_active_loras == lora),
                key=lambda d: d.num_tokens,
            )
            by_size: dict[int, list[BatchExecutionDescriptor]] = {}
            for desc in lora_descs:
                by_size.setdefault(desc.num_tokens, []).append(desc)
            previous = 0
            for size in sorted(by_size):
                for token_key in range(previous, size + 1):
                    self._candidates[(token_key, lora)] = list(by_size[size])
                previous = size + 1
        self._max_candidate_tokens = max(
            (key[0] for key in self._candidates), default=0
        )

    def capture(
        self,
        forward_fn: Callable,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        causal: bool | Mapping[int, bool],
        prepare_forward: Callable[[int, dict[str, Any] | None], None],
        progress_bar_desc: str = "Capturing CUDA graphs",
    ) -> None:
        """`prepare_forward(num_reqs, attn_metadata)` is captured ahead of the
        query forward."""

        def create_forward_fn(
            desc: BatchExecutionDescriptor,
        ) -> Callable[[CUDAGraphMode], None]:
            num_tokens = desc.num_tokens
            num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
            num_tokens_across_dp = (
                torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                if self.dp_size > 1
                else None
            )
            full_cudagraph = desc.cg_mode == CUDAGraphMode.FULL
            attn_state = _prepare_dflash_inputs_to_capture(
                num_reqs,
                num_tokens,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                max_model_len,
                full_cudagraph=full_cudagraph,
                causal=causal,
            )
            attn_metadata, slot_mappings = attn_state

            def forward(cg_mode: CUDAGraphMode) -> None:
                if full_cudagraph:
                    prepare_forward(num_reqs, attn_metadata)
                forward_fn(
                    num_reqs,
                    num_tokens,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cg_mode,
                )

            return forward

        super().capture(create_forward_fn, progress_bar_desc)
