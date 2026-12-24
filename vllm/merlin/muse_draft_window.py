# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer: the DFlash2 drafter's window attention on FP8 KV without a host plan
(``MERLIN_MUSE_DRAFT_WINDOW``, strict 0/1, default off).

Why: the drafter's attention is not causal, so on RTX 30-series cards it runs on FlashInfer's paged
prefill wrapper. That wrapper is planned on the CPU from the exact lengths. The drafter's lengths
exist only after the verify, so every step waits for the card, plans, and then launches the five
layers one by one. FlashInfer 0.7.6 could replay such a plan in a graph (``use_cuda_graph``), but
the wait and the plan would stay. Here the grid depends on the number of requests and rows alone and
the lengths are read on the card, so the whole pass is one FULL graph with nothing to plan.

``drafter_window_kernel.py`` has the kernels. Same maths as FlashInfer
(include/flashinfer/attention/prefill.cuh): a row at position p sees ``[p - window_left, length)``, FP32
softmax, KV used exactly. Not the same bits: the window is cut at other tokens, so sums are rounded in
another order, and the probabilities are multiplied in FP16 where FlashInfer uses BF16.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.merlin.drafter_window_kernel import window_attention

logger = init_logger(__name__)

SWITCH = "MERLIN_MUSE_DRAFT_WINDOW"


@dataclass
class DraftWindowMetadata:
    """Buffers with fixed addresses only: a FULL graph refreshes nothing."""

    num_actual_tokens: int
    block_table: torch.Tensor
    seq_lens: torch.Tensor


class TargetStepMetadata:
    """What the drafter's layers get in a pass of the target model. That pass builds metadata for every KV
    group, the drafter's too, but never runs the drafter's layers: nothing is computed, and use is an error."""


def per_request(
    num_tokens: int, rows: int, starts: torch.Tensor, block_table: torch.Tensor, seq_lens: torch.Tensor
) -> DraftWindowMetadata:
    """The buffers cut to the requests that own the tokens. ``seq_lens`` can be padded to more requests
    than that; the kernel would then spread the rows of one request over two."""
    reqs = num_tokens // rows
    if reqs * rows != num_tokens or not torch.equal(starts[: reqs + 1].long(), torch.arange(reqs + 1) * rows):
        raise ValueError(f"{SWITCH}: the drafter's requests need {rows} rows each, starts {starts.tolist()}")
    return DraftWindowMetadata(num_tokens, block_table[:reqs], seq_lens[:reqs])


@functools.cache
def _backend() -> type:
    """Built on first use: FlashInfer's module needs a GPU build of FlashInfer to import."""
    from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend, FlashInferImpl

    class DraftWindowMetadataBuilder(AttentionMetadataBuilder[DraftWindowMetadata]):
        _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
        supports_draft_decode_metadata_update = True
        reorder_batch_threshold = None

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            logger.info_once(
                "%s active: %d drafter layers attend to FP8 KV with Merlin's window kernel, without a plan",
                SWITCH,
                len(layer_names),
            )

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            c = common_attn_metadata
            if c.causal is not False:  # the target's pass, warm-up included; the drafter's own is never causal
                return TargetStepMetadata()
            return per_request(
                c.num_actual_tokens, c.max_query_len, c.query_start_loc_cpu, c.block_table_tensor, c.seq_lens
            )

        def update_draft_decode_metadata(self, metadata) -> None:
            pass

    class DraftWindowImpl(FlashInferImpl):
        """FlashInfer's KV layout and KV writes, the window kernel for the read."""

        def forward(
            self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None
        ):
            if attn_metadata is None:  # profiling run
                return output.fill_(0)
            assert output_scale is None and output_block_scale is None
            if isinstance(attn_metadata, TargetStepMetadata):
                raise RuntimeError(f"{SWITCH}: a drafter layer ran with the target pass's metadata")
            n = attn_metadata.num_actual_tokens
            window_attention(
                query[:n],
                kv_cache,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                output[:n],
                self.window_left,
                self.scale,
                layer._k_scale_float,
                layer._v_scale_float,
            )
            return output

    class DraftWindowBackend(FlashInferBackend):
        @staticmethod
        def get_impl_cls():
            return DraftWindowImpl

        @staticmethod
        def get_builder_cls():
            return DraftWindowMetadataBuilder

    return DraftWindowBackend


def attn_backend(cache_config: Any, sliding_window: int | None, causal: bool, sinks: bool) -> type | None:
    """The backend of one drafter layer, None for today's choice. Refuses what the kernel can't do.

    Active when ``MERLIN_MUSE_DRAFT_WINDOW=1``, or automatically when ``MERLIN_MUSE_SHORT_DRAFT=1``
    serves Muse Glimmer with FP8 drafter KV (unless ``MERLIN_MUSE_DRAFT_WINDOW=0`` is set explicitly),
    so short drafter passes get FULL CUDA graphs without ``MUSE_DRAFT_KV=bf16``."""
    import vllm.envs as envs

    explicit_window = bool(envs.MERLIN_MUSE_DRAFT_WINDOW)
    short_draft = bool(envs.MERLIN_MUSE_SHORT_DRAFT)
    if not explicit_window and (not short_draft or os.getenv(SWITCH) == "0"):
        return None
    from vllm.config import get_current_vllm_config
    from vllm.v1.qwen35_series import MUSE_GLIMMER_ARCHS

    config = get_current_vllm_config()
    target = getattr(config.speculative_config, "target_model_config", None)
    if target is None or target.architecture not in MUSE_GLIMMER_ARCHS:
        return None
    dtype = (cache_config or config.cache_config).cache_dtype
    is_fp8 = dtype in ("fp8", "fp8_e4m3")
    if not explicit_window and not is_fp8:
        # Short drafts with explicit MUSE_DRAFT_KV=bf16 keep FlashAttention.
        return None
    needs = {
        f"FP8 KV in the drafter (it has {dtype}; leave MUSE_DRAFT_KV unset)": is_fp8,
        "non-causal window attention": sliding_window is not None and not causal,
        "a drafter without attention sinks": not sinks,
        "decode_context_parallel_size 1": config.parallel_config.decode_context_parallel_size == 1,
    }
    missing = [what for what, ok in needs.items() if not ok]
    if missing:
        who = SWITCH if explicit_window else "MERLIN_MUSE_SHORT_DRAFT"
        raise ValueError(f"{who}=1 needs {', '.join(missing)}")
    if not explicit_window:
        logger.info_once(
            "MERLIN_MUSE_SHORT_DRAFT=1: linking FP8 drafter KV through %s for FULL draft CUDA graphs",
            SWITCH,
        )
    return _backend()
