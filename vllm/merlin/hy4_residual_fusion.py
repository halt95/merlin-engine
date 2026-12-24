# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Decode-batch and prefill-chunk pointwise fusions with stock arithmetic fallbacks.

Reductions remain ATen operations. GPU equality and in-engine tokcmp are
required before enabling any flag. GPU imports are lazy for CPU-only tests.
"""

import torch

from vllm.logger import init_logger
from vllm.merlin.hy4_decode_cap import (
    DEFAULT_MAX_ATTN_GATE_TOKENS,
    decode_token_cap,
    stand_down_once,
)

logger = init_logger(__name__)

ENGRAM_EPILOGUE = "MERLIN_HY4_ENGRAM_EPILOGUE"
ENGRAM_LOOKUP_NORM = "MERLIN_HY4_ENGRAM_LOOKUP_NORM"
ATTN_GATE = "MERLIN_HY4_ATTN_GATE"
FLAGS = (ENGRAM_EPILOGUE, ENGRAM_LOOKUP_NORM, ATTN_GATE)
EPS = torch.finfo(torch.float32).eps
# Rows the engram gate kernel served before the decode cap was lifted. Up to here the kernel keeps its
# incumbent NaN behaviour (a NaN input stores 0.5); above it the stock ATen expression ran, where a NaN
# stays a NaN, so the kernel propagates it. Either way a default path returns what base returned.
LEGACY_TRITON_ROWS = 6

_LAUNCH_COUNTS = {
    "attention_gate": 0,
    "engram_gate": 0,
    "lookup_norm": 0,
    "engram_merge": 0,
}


def launch_counts() -> dict[str, int]:
    """Host-side fused kernel launch counters (for GPU ran-proof assertions)."""
    return dict(_LAUNCH_COUNTS)


def reset_launch_counts() -> None:
    """Clear host-side fused kernel launch counters (for unit tests)."""
    for key in _LAUNCH_COUNTS:
        _LAUNCH_COUNTS[key] = 0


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


def _cap(max_tokens):
    return decode_token_cap() if max_tokens is None else max_tokens


def _attn_cap(max_tokens):
    if max_tokens is not None:
        return max_tokens
    return max(DEFAULT_MAX_ATTN_GATE_TOKENS, decode_token_cap())


def _attention_reason(out, gate, *, max_tokens=None):
    if out.ndim != 2:
        return "ndim"
    cap = _attn_cap(max_tokens)
    if not (1 <= out.shape[0] <= cap):
        return "m_out_of_range"
    if out.shape[1] not in (1024, 2048, 4096, 8192):
        return "width"
    if gate.shape != out.shape:
        return "shape_mismatch"
    if not (out.dtype == gate.dtype == torch.bfloat16):
        return "dtype"
    if not _cuda(out, gate):
        return "not_cuda_or_noncontiguous"
    return None


def _scalar_reason(gate, *, max_tokens=None):
    if gate.ndim != 1:
        return "ndim"
    cap = _cap(max_tokens)
    if not (1 <= gate.numel() <= cap):
        return "m_out_of_range"
    if gate.dtype not in (torch.bfloat16, torch.float32):
        return "dtype"
    if not _cuda(gate):
        return "not_cuda_or_noncontiguous"
    return None


def _lookup_reason(rows, gamma, dtype, *, max_tokens=None):
    if rows.ndim != 3:
        return "ndim"
    cap = _cap(max_tokens)
    if not (1 <= rows.shape[0] <= cap):
        return "m_out_of_range"
    if rows.shape[2] != 96 or gamma.shape != rows.shape[1:]:
        return "shape"
    if rows.shape[1] not in (8, 16):
        return "heads_per_rank"
    if not (rows.dtype == gamma.dtype == torch.float32 and dtype == torch.bfloat16):
        return "dtype"
    if not _cuda(rows, gamma):
        return "not_cuda_or_noncontiguous"
    return None


def _merge_reason(hidden, gate, value, gamma, scales, hashes, *, max_tokens=None):
    if hidden.ndim != 3:
        return "ndim"
    cap = _cap(max_tokens)
    if not (1 <= hidden.shape[0] <= cap):
        return "m_out_of_range"
    if (
        hidden.shape[1:] != (4, 3072)
        or gate.shape != (hidden.shape[0], 4)
        or value.shape != (hidden.shape[0], 3072)
        or gamma.shape != (3072,)
        or scales.shape != (4, 3072)
        or hashes.shape != (hidden.shape[0], 16)
    ):
        return "shape"
    if (
        hidden.dtype != torch.bfloat16
        or gate.dtype not in (torch.bfloat16, torch.float32)
        or value.dtype != torch.float32
        or gamma.dtype not in (torch.bfloat16, torch.float32)
        or scales.dtype != torch.float32
        or hashes.dtype not in (torch.int32, torch.int64)
    ):
        return "dtype"
    if not _cuda(hidden, gate, value, gamma, scales, hashes):
        return "not_cuda_or_noncontiguous"
    return None


def attention_supported(out, gate, *, max_tokens=None):
    return _attention_reason(out, gate, max_tokens=max_tokens) is None


def scalar_supported(gate, *, max_tokens=None):
    return _scalar_reason(gate, max_tokens=max_tokens) is None


def lookup_supported(rows, gamma, dtype, *, max_tokens=None):
    return _lookup_reason(rows, gamma, dtype, max_tokens=max_tokens) is None


def merge_supported(hidden, gate, value, gamma, scales, hashes, *, max_tokens=None):
    return (
        _merge_reason(hidden, gate, value, gamma, scales, hashes, max_tokens=max_tokens)
        is None
    )


def attention_gate(out, gate, *, enabled=False, max_tokens=None):
    if not enabled:
        return out * gate.sigmoid()
    reason = _attention_reason(out, gate, max_tokens=max_tokens)
    if reason is not None:
        stand_down_once(
            logger,
            "attention_gate",
            reason,
            f"shape={tuple(out.shape)} dtype={out.dtype} cap={_attn_cap(max_tokens)}",
        )
        return out * gate.sigmoid()
    from vllm.merlin.hy4_residual_fusion_kernels import _attention

    result = torch.empty_like(out)
    _attention[((out.numel() + 255) // 256,)](
        out, gate, result, out.numel(),
        BLOCK=256, num_warps=4, enable_fp_fusion=False,
    )
    _LAUNCH_COUNTS["attention_gate"] += 1
    return result


def engram_gate(gate, *, enabled=False, max_tokens=None):
    if not enabled:
        return (gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid()
    reason = _scalar_reason(gate, max_tokens=max_tokens)
    if reason is not None:
        stand_down_once(
            logger,
            "engram_gate",
            reason,
            f"shape={tuple(gate.shape)} dtype={gate.dtype} cap={_cap(max_tokens)}",
        )
        return (gate.abs().clamp_min(1e-6).sqrt() * gate.sign()).sigmoid()
    from vllm.merlin.hy4_residual_fusion_kernels import _engram_gate

    result = torch.empty_like(gate)
    _engram_gate[((gate.numel() + 127) // 128,)](
        gate, result, gate.numel(),
        BLOCK=128, PROPAGATE_NAN=gate.numel() > LEGACY_TRITON_ROWS,
        num_warps=4, enable_fp_fusion=False,
    )
    _LAUNCH_COUNTS["engram_gate"] += 1
    return result


def lookup_norm(rows, gamma, dtype, *, enabled=False, max_tokens=None):
    if not enabled:
        return (
            rows * (rows.square().mean(-1, keepdim=True) + EPS).rsqrt() * gamma
        ).to(dtype)
    reason = _lookup_reason(rows, gamma, dtype, max_tokens=max_tokens)
    if reason is not None:
        stand_down_once(
            logger,
            "lookup_norm",
            reason,
            f"shape={tuple(rows.shape)} dtype={rows.dtype}->{dtype} cap={_cap(max_tokens)}",
        )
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
    _LAUNCH_COUNTS["lookup_norm"] += 1
    return result


def engram_merge(
    hidden, gate, value, gamma, scales, hashes, *, enabled=False, max_tokens=None
):
    if not enabled:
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
    reason = _merge_reason(
        hidden, gate, value, gamma, scales, hashes, max_tokens=max_tokens
    )
    if reason is not None:
        stand_down_once(
            logger,
            "engram_merge",
            reason,
            f"shape={tuple(hidden.shape)} dtype={hidden.dtype} cap={_cap(max_tokens)}",
        )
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
    _LAUNCH_COUNTS["engram_merge"] += 1
    return result
