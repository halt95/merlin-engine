# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Copy-only Hy4 changes; arithmetic and projection shapes stay stock."""

import torch


def pool_projections(raw, value_projection, gate_projection, *, enabled=False):
    """nn.Linear inputs are read-only. BF16 -> FP32 is exact."""
    if not enabled:
        return value_projection(raw.float()), gate_projection(raw.float())
    raw_fp32 = raw.float()
    return value_projection(raw_fp32), gate_projection(raw_fp32)


def engram_queries(hidden, *, enabled=False):
    """Return [channel, token, hidden] views, packed only for the c1 K=3 row.

    CUDA nn.RMSNorm makes each strided [4, 3072] input contiguous. One
    transpose copy supplies those same four contiguous matrices. Each norm
    still receives its original shape, dtype, values and weight.
    """
    queries = hidden.transpose(0, 1)
    if (
        enabled
        and hidden.shape == (4, 4, 3072)
        and hidden.dtype == torch.bfloat16
        and hidden.is_contiguous()
    ):
        queries = queries.contiguous()
    return queries
