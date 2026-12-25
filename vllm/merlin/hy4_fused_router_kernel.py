# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""One-launch BF16 gate GEMV with FP32 products and accumulation."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _gate_gemv(
    X,
    W,
    Y,
    M: tl.constexpr,
    X0: tl.constexpr,
    W0: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    expert = tl.program_id(0)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BK)
    acc = tl.full((BM, BK), 0, tl.float32)
    # One CTA owns the entire reduction (3072 = tile * BK): no atomics or workspace.
    for tile in range(3072 // BK):
        k = tile * BK + cols
        x = tl.load(
            X + rows[:, None] * X0 + k[None, :], rows[:, None] < M, 0
        ).to(tl.float32)
        w = tl.load(W + expert * W0 + k).to(tl.float32)
        acc = tl.fma(x, w[None, :], acc)
    logits = tl.sum(acc, axis=1)
    tl.store(Y + rows * 512 + expert, logits, rows < M)


def _select_gate_cfg(rows: int) -> tuple[int, int, int]:
    """Return (BM, BK, num_warps) tuned for RTX 3090 (sm_86) decode batch sizes."""
    if rows <= 1:
        return (1, 1024, 8)
    if rows == 2:
        return (2, 1024, 4)
    if rows <= 4:
        return (4, 1024, 4)
    if rows <= 8:
        return (8, 512, 4)
    if rows <= 12:
        return (16, 256, 4)
    if rows <= 16:
        return (8, 512, 8)
    if rows <= 24:
        return (8, 512, 4)
    return (16, 256, 4)


def gate_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Eligibility is checked by the opaque dispatcher before importing this file.
    rows = x.shape[0]
    out = torch.empty((rows, 512), dtype=torch.float32, device=x.device)
    block_m, block_k, warps = _select_gate_cfg(rows)
    _gate_gemv[(512, triton.cdiv(rows, block_m))](
        x, weight, out, rows, x.stride(0), weight.stride(0),
        block_m, block_k, num_warps=warps,
    )
    return out
