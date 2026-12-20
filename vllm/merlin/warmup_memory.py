# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Dispose of sweep-only FlashInfer workspaces before normal graph capture."""

import gc
import logging
import sys
from contextlib import ExitStack, contextmanager

logger = logging.getLogger(__name__)


@contextmanager
def isolated_caches(state):
    """Temporarily own fresh caches; preserve the original objects by identity."""
    factories = {
        "_decode_wrappers_cudagraph": dict,
        "_decode_wrappers_smallq": dict,
        "_decode_mask_cache": dict,
        "_decode_wrapper": lambda: None,
        "_prefill_wrapper": lambda: None,
        "_noncausal_prefill_wrapper": lambda: None,
    }
    factories = {k: v for k, v in factories.items() if k in state}
    if "_plan_staging" in state:
        factories["_plan_staging"] = type(state["_plan_staging"])
    previous = {k: state[k] for k in factories}
    try:
        for name, factory in factories.items():
            state[name] = factory()
        yield
    finally:
        state.update(previous)


def attention_builders(runner):
    pending = []
    for owner in (runner, getattr(runner, "speculator", None)):
        for name in ("attn_groups", "target_attn_groups"):
            for groups in getattr(owner, name, ()):
                for group in groups:
                    pending.extend(group.metadata_builders)
    seen = set()
    while pending:
        builder = pending.pop()
        if id(builder) in seen:
            continue
        seen.add(id(builder))
        pending.extend(getattr(builder, "_builders", ()))
        yield builder


@contextmanager
def disposable_attention_caches(runner):
    import torch

    # Other backends must not acquire a FlashInfer dependency.
    module = sys.modules.get("vllm.v1.attention.backends.flashinfer")
    before = torch.cuda.memory_allocated(runner.device)
    kv_cache = getattr(runner, "extensible_kv_cache", None)
    if kv_cache is not None:
        kv_cache.record_transient_peak()
    try:
        with ExitStack() as stack:
            if module is not None:
                for builder in attention_builders(runner):
                    if isinstance(builder, module.FlashInferMetadataBuilder):
                        stack.enter_context(isolated_caches(vars(builder)))
            try:
                yield
            finally:
                # Planner H2D copies and kernels must finish before owners die.
                torch.cuda.synchronize(runner.device)
    finally:
        # Restoring ownership comes first: empty_cache cannot free live wrappers.
        gc.collect()
        with torch.cuda.device(runner.device):
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(runner.device)
        logger.info(
            "MERLIN_WARMUP_RELEASE allocated_before=%d allocated_after=%d "
            "reserved_after=%d free_after=%d",
            before, torch.cuda.memory_allocated(runner.device),
            torch.cuda.memory_reserved(runner.device),
            torch.cuda.mem_get_info(runner.device)[0],
        )
