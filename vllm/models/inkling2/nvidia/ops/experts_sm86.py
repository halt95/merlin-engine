# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""BF16 reference GEMM using the same flat routed-row contract as Marlin."""

import torch

from vllm.triton_utils import tl, triton


# Runtime-mask pattern credit: sgl-project/sglang#50929. Arithmetic is unchanged.
@triton.jit(do_not_specialize=["ROWS"])
def _bf16_gemm(
    X, W, Y, Sorted, Experts, Padded,
    ROWS, N: tl.constexpr, K: tl.constexpr, TOPK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    block = tl.program_id(0)
    if block * BM >= tl.load(Padded):
        return
    expert = tl.load(Experts + block).to(tl.int64)
    if expert < 0:
        return
    rows = tl.load(Sorted + block * BM + tl.arange(0, BM)).to(tl.int64)
    valid = rows < ROWS
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    source_rows = rows // TOPK
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        offsets = start + ks
        a = tl.load(
            X + source_rows[:, None] * K + offsets[None, :],
            valid[:, None] & (offsets[None, :] < K), other=0,
        )
        b = tl.load(
            W + (expert * N + columns[None, :]) * K + offsets[:, None],
            (columns[None, :] < N) & (offsets[:, None] < K), other=0,
        )
        acc = tl.dot(a, b, acc)
    tl.store(
        Y + rows[:, None] * N + columns[None, :],
        acc.to(tl.bfloat16),
        valid[:, None] & (columns[None, :] < N),
    )


def bf16_gemm(x, weight, alignment, topk, rows):
    """Write flat route rows; alignment must use block size 16."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("BF16 reference operands required")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("Contiguous reference operands required")
    _, n, k = weight.shape
    if x.shape[1] != k:
        raise ValueError("GEMM K mismatch")
    out = x.new_zeros((rows, n))
    if rows:
        sorted_ids, expert_ids, padded = alignment
        _bf16_gemm[
            (triton.cdiv(sorted_ids.numel(), 16), triton.cdiv(n, 64))
        ](
            x, weight, out, sorted_ids, expert_ids, padded,
            ROWS=rows, N=n, K=k, TOPK=topk,
            BM=16, BN=64, BK=32, num_warps=4, num_stages=2,
        )
    return out
