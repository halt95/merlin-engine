# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""BF16 tensor-core products, FP32 partials, fixed-order FP32 reduction."""

import torch
import triton
import triton.language as tl


@triton.jit
def _product(X, W, Y, P,
             M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             XH: tl.constexpr, XM: tl.constexpr, XK: tl.constexpr,
             WH: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr,
             YH: tl.constexpr, YM: tl.constexpr, YN: tl.constexpr,
             S: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    h, tile, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = tl.arange(0, BM)
    n = tile * BN + tl.arange(0, BN)
    r = tl.arange(0, 32)
    chunk: tl.constexpr = triton.cdiv(K, S)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in range(triton.cdiv(chunk, 32)):
        k = part * chunk + j * 32 + r
        valid_k = (k < K) & (k < (part + 1) * chunk)
        a = tl.load(X + h * XH + m[:, None] * XM + k[None, :] * XK,
                    (m[:, None] < M) & valid_k[None, :], 0)
        b = tl.load(W + h * WH + k[:, None] * WK + n[None, :] * WN,
                    valid_k[:, None] & (n[None, :] < N), 0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    mask = (m[:, None] < M) & (n[None, :] < N)
    if S == 1:
        tl.store(Y + h * YH + m[:, None] * YM + n[None, :] * YN,
                 acc, mask)
    else:
        tl.store(P + ((h * S + part) * M + m[:, None]) * N + n[None, :],
                 acc, mask)


@triton.jit
def _finish(P, Y, M: tl.constexpr, N: tl.constexpr, S: tl.constexpr,
            YH: tl.constexpr, YM: tl.constexpr, YN: tl.constexpr):
    h = tl.program_id(0)
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0, tl.float32)
    # No atomics or reduced-precision workspace; ascending split order.
    for s in tl.static_range(S):
        acc += tl.load(P + (h * S + s) * M * N + i, i < M * N, 0)
    tl.store(Y + h * YH + (i // N) * YM + (i % N) * YN,
             acc, i < M * N)


@torch.library.custom_op("vllm::hy4_bf16_gemm_out", mutates_args=("out",))
def matmul_out(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor,
               splits: int) -> None:
    h, m, k = x.shape
    n = w.shape[2]
    assert m <= 32, f"hy4_bf16_gemm supports M <= 32 (got {m})"
    bm = 16 if m <= 16 else 32
    # Per-call storage belongs to the CUDA graph pool during capture.
    # No shared/global scratch, autotuning, host tensor reads, or synchronization.
    with torch.cuda.device(x.device):
        partial = (torch.empty((h, splits, m, n), device=x.device,
                               dtype=torch.float32) if splits > 1 else out)
        _product[(h, triton.cdiv(n, 32), splits)](
            x, w, out, partial, m, n, k,
            *x.stride(), *w.stride(), *out.stride(), splits, bm, 32,
            num_warps=4, num_stages=2)
        if splits > 1:
            _finish[(h, triton.cdiv(m * n, 256))](
                partial, out, m, n, splits, *out.stride(), num_warps=4)


@matmul_out.register_fake
def _fake(x, w, out, splits):
    return None
