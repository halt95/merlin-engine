# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Copy-only Hy4 changes; arithmetic and projection shapes stay stock."""

import torch

from vllm.logger import init_logger
from vllm.merlin.hy4_decode_cap import decode_token_cap, stand_down_once

logger = init_logger(__name__)

_PACK_COUNT = 0


def engram_queries_pack_count() -> int:
    """Host-side count of packed contiguous engram_queries calls."""
    return _PACK_COUNT


def reset_engram_queries_pack_count() -> None:
    """Clear the packed engram_queries counter (for tests)."""
    global _PACK_COUNT
    _PACK_COUNT = 0


def pool_projections(raw, value_projection, gate_projection, *, enabled=False):
    """nn.Linear inputs are read-only. BF16 -> FP32 is exact."""
    if not enabled:
        return value_projection(raw.float()), gate_projection(raw.float())
    raw_fp32 = raw.float()
    return value_projection(raw_fp32), gate_projection(raw_fp32)


def _engram_queries_reason(hidden, *, max_tokens=None):
    if hidden.ndim != 3:
        return "ndim"
    cap = decode_token_cap() if max_tokens is None else max_tokens
    if not (1 <= hidden.shape[0] <= cap):
        return "m_out_of_range"
    if hidden.shape[1:] != (4, 3072):
        return "shape"
    if hidden.dtype != torch.bfloat16:
        return "dtype"
    if not hidden.is_contiguous():
        return "noncontiguous"
    return None


def engram_queries_supported(hidden, *, max_tokens=None):
    return _engram_queries_reason(hidden, max_tokens=max_tokens) is None


def engram_queries(hidden, *, enabled=False, max_tokens=None):
    """Return [channel, token, hidden] views, packed for decode batches up to cap.

    CUDA nn.RMSNorm makes each strided [M, 3072] input contiguous. One
    transpose copy supplies those same four contiguous matrices. Each norm
    still receives its original shape, dtype, values and weight.
    """
    global _PACK_COUNT
    queries = hidden.transpose(0, 1)
    if not enabled:
        return queries
    reason = _engram_queries_reason(hidden, max_tokens=max_tokens)
    if reason is not None:
        cap = decode_token_cap() if max_tokens is None else max_tokens
        stand_down_once(
            logger,
            "engram_query_pack",
            reason,
            f"shape={tuple(hidden.shape)} dtype={hidden.dtype} cap={cap}",
        )
        return queries
    _PACK_COUNT += 1
    return queries.contiguous()
