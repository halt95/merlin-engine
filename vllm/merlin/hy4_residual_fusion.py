# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Small-row pointwise fusions with stock arithmetic fallbacks.

Reductions remain ATen operations. GPU equality and in-engine tokcmp are
required before enabling any flag. GPU imports are lazy for CPU-only tests.
"""

import torch

ENGRAM_EPILOGUE = "MERLIN_HY4_ENGRAM_EPILOGUE"
ENGRAM_LOOKUP_NORM = "MERLIN_HY4_ENGRAM_LOOKUP_NORM"
ATTN_GATE = "MERLIN_HY4_ATTN_GATE"
FLAGS = (ENGRAM_EPILOGUE, ENGRAM_LOOKUP_NORM, ATTN_GATE)
EPS = torch.finfo(torch.float32).eps


def requested(name):
    if name not in FLAGS:
        raise KeyError(name)
    from vllm.merlin.envs import read_registered

    return read_registered(name)


def _cuda(*xs):
    return (
        torch.version.hip is None
        and all(x.is_cuda and x.is_contiguous() for x in xs)
        and all(x.device == xs[0].device for x in xs)
    )


def attention_supported(out, gate):
    return (
        out.ndim == 2
        and 1 <= out.shape[0] <= 6
        and out.shape[1] in (4096, 8192)
        and gate.shape == out.shape
        and out.dtype == gate.dtype == torch.bfloat16
        and _cuda(out, gate)
    )


def scalar_supported(gate):
    return (
        gate.ndim == 1
        and 1 <= gate.numel() <= 6
        and gate.dtype in (torch.bfloat16, torch.float32)
        and _cuda(gate)
    )


def lookup_supported(rows, gamma, dtype):
    return (
        rows.ndim == 3
        and 1 <= rows.shape[0] <= 6
        and rows.shape[1] in (8, 16)
        and rows.shape[2] == 96
        and gamma.shape == rows.shape[1:]
        and rows.dtype == gamma.dtype == torch.float32
        and dtype == torch.bfloat16
        and _cuda(rows, gamma)
    )


def merge_supported(hidden, gate, value, gamma, scales, hashes):
    return (
        hidden.ndim == 3
        and 1 <= hidden.shape[0] <= 6
        and hidden.shape[1:] == (4, 3072)
        and hidden.dtype == torch.bfloat16
        and gate.shape == (hidden.shape[0], 4)
        and gate.dtype in (torch.bfloat16, torch.float32)
        and value.shape == (hidden.shape[0], 3072)
        and value.dtype == torch.float32
        and gamma.shape == (3072,)
        and gamma.dtype in (torch.bfloat16, torch.float32)
        and scales.shape == (4, 3072)
        and scales.dtype == torch.float32
        and hashes.shape == (hidden.shape[0], 16)
        and hashes.dtype in (torch.int32, torch.int64)
        and _cuda(hidden, gate, value, gamma, scales, hashes)
    )


def attention_gate(out, gate, *, enabled=False):
    if not enabled or not attention_supported(out, gate):
        return out * gate.sigmoid()
    from vllm.merlin.hy4_residual_fusion_kernels import _attention

    result = torch.empty_like(out)
    _attention[((out.numel() + 255) // 256,)](
        out, gate, result, out.numel(),
        BLOCK=256, num_warps=4, enable_fp_fusion=False,
    )
    return result


def engram_gate(gate, *, enabled=False):
    if not enabled or not scalar_supported(gate):
        return (gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid()
    from vllm.merlin.hy4_residual_fusion_kernels import _engram_gate

    result = torch.empty_like(gate)
    _engram_gate[(1,)](
        gate, result, gate.numel(),
        BLOCK=128, num_warps=4, enable_fp_fusion=False,
    )
    return result


def lookup_norm(rows, gamma, dtype, *, enabled=False):
    if not enabled or not lookup_supported(rows, gamma, dtype):
        return (
            rows * (rows.square().mean(-1, keepdim=True) + EPS).rsqrt() * gamma
        ).to(dtype)
    from vllm.merlin.hy4_residual_fusion_kernels import _lookup

    # Preserve the stock square and ATen mean, including their reduction order.
    mean = rows.square().mean(-1, keepdim=True)
    result = torch.empty(rows.shape, dtype=dtype, device=rows.device)
    _lookup[((rows.numel() + 255) // 256,)](
        rows, mean, gamma, result, rows.numel(),
        WIDTH=rows.shape[1] * rows.shape[2],
        DIM=rows.shape[2], EPS=EPS,
        BLOCK=256, num_warps=4, enable_fp_fusion=False,
    )
    return result


def engram_merge(hidden, gate, value, gamma, scales, hashes, *, enabled=False):
    if not enabled or not merge_supported(
        hidden, gate, value, gamma, scales, hashes
    ):
        signal = (
            gamma.float()
            * value
            * (value.square().mean(-1, keepdim=True) + EPS).rsqrt()
        )
        result = (
            (gate.float().unsqueeze(-1) + scales) * signal.unsqueeze(1)
        ).to(hidden.dtype)
        return hidden + result.masked_fill(
            (hashes < 0).all(-1)[:, None, None], 0
        )
    from vllm.merlin.hy4_residual_fusion_kernels import _merge

    mean = value.square().mean(-1, keepdim=True)
    result = torch.empty_like(hidden)
    _merge[(hidden.shape[0], 4, 12)](
        hidden, gate, value, gamma, scales, hashes, mean, result,
        EPS=EPS, BLOCK=256, num_warps=4, enable_fp_fusion=False,
    )
    return result
