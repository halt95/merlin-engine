# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Ampere kernels; dispatch requires eager numerical/performance gates."""

import torch

from vllm.merlin.inkling2_sm86_gemv import projection_key
from vllm.triton_utils import tl, triton


@triton.jit
def _m1(X, W, Y, N: tl.constexpr, K: tl.constexpr,
        BN: tl.constexpr, BK: tl.constexpr):
    s = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    # K-contiguous BF16 loads: adjacent elements share a vector transaction.
    acc = tl.zeros((BN, BK), tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        ks = tile * BK + k
        w = tl.load(
            W + (s * N + n[:, None]) * K + ks[None, :],
            (n[:, None] < N) & (ks[None, :] < K), other=0,
        ).to(tl.float32)
        x = tl.load(X + s * K + ks, ks < K, other=0).to(tl.float32)
        acc = acc + w * x[None, :]
    total = tl.sum(acc, axis=1)
    tl.store(Y + s * N + n, total.to(Y.dtype.element_ty), n < N)


@triton.jit
def _m8(X, W, Y, N: tl.constexpr, K: tl.constexpr,
        BN: tl.constexpr, BK: tl.constexpr):
    s = tl.program_id(1)
    rows = tl.arange(0, 16)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + ks
        x = tl.load(
            X + (s * 8 + rows[:, None]) * K + k[None, :],
            (rows[:, None] < 8) & (k[None, :] < K), other=0,
        )
        # Load row-major W, then transpose in registers/shared memory for MMA.
        # Each weight tile serves all eight input rows.
        w = tl.load(
            W + (s * N + n[:, None]) * K + k[None, :],
            (n[:, None] < N) & (k[None, :] < K), other=0,
        )
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        Y + (s * 8 + rows[:, None]) * N + n[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < 8) & (n[None, :] < N),
    )


def sm86_projection(x, weight, out_dtype=None):
    key = projection_key(x, weight, out_dtype)
    assert key is not None and x.is_cuda
    assert torch.cuda.get_device_capability(x.device) == (8, 6)
    streams, m, n, k, dtype = key
    out = torch.empty((*x.shape[:-1], n), dtype=dtype, device=x.device)
    with torch.cuda.device(x.device):
        if m == 1:
            bn = 1 if n == 64 else 8 if k == 64 else 4
            bk = min(512, triton.next_power_of_2(k))
            _m1[(triton.cdiv(n, bn), streams or 1)](
                x, weight, out, n, k, bn, bk,
                num_warps=4, enable_fp_fusion=False,
            )
        else:
            _m8[(triton.cdiv(n, 32), streams or 1)](
                x, weight, out, n, k, 32, 64 if k == 64 else 128,
                num_warps=4, num_stages=2,
            )
    return out
