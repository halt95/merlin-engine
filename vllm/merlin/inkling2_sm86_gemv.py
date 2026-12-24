# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qualify each immutable weight/M before replacing stock kernels on sm_86.

No qualification, CPU copies, events, or timing occur inside capture. A weight
first seen during capture stays on stock until an eager warmup and recapture.
The cache holds weak references, and versioned weight updates invalidate it.
Inkling2 currently executes these projections eagerly or in CUDA graphs.
"""

import math
import statistics
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.logger import init_logger
from vllm.merlin.envs import read_registered
from vllm.merlin.stand_down import stand_down

logger = init_logger(__name__)

logger = init_logger(__name__)
LOG_TAG = "INKLING2-SM86-GEMV"

# (name, streams; 0 means a 2-D linear, N, K, output dtype, calls/step).
# off/k7 text tables + attention._project and LoopDecoderLayer.blend.
# The compressed traces are not needed at runtime. No heads/router/experts.
PROJECTIONS = (
    ("wo_ud", 0, 2304, 3072, torch.bfloat16, 48),
    ("kv", 0, 1024, 2304, torch.bfloat16, 56),
    ("q_side", 0, 6552, 2304, torch.bfloat16, 28),
    ("qkvr", 0, 8600, 2304, torch.bfloat16, 20),
    ("down_attn", 3, 64, 4608, torch.bfloat16, 24),
    ("down_mlp", 1, 64, 4608, torch.bfloat16, 24),
    ("gain_forget_attn", 3, 4608, 64, torch.float32, 24),
    ("gain_forget_mlp", 1, 4608, 64, torch.float32, 24),
)
# TP2 and TP4 sharded attention projections from
# vllm/models/inkling2/nvidia/attention.py:223-268 (including 8-column cuBLAS
# alignment padding on q_side and qkvr). Loop controllers are replicated
# across TP ranks and already listed in PROJECTIONS.
TP_SHARD_PROJECTIONS = (
    ("wo_ud_tp2", 0, 2304, 1536, torch.bfloat16, 48),
    ("kv_tp2", 0, 512, 2304, torch.bfloat16, 56),
    ("q_side_tp2", 0, 3280, 2304, torch.bfloat16, 28),
    ("qkvr_tp2", 0, 4304, 2304, torch.bfloat16, 20),
    ("wo_ud_tp4", 0, 2304, 768, torch.bfloat16, 48),
    ("kv_tp4", 0, 256, 2304, torch.bfloat16, 56),
    ("q_side_tp4", 0, 1640, 2304, torch.bfloat16, 28),
    ("qkvr_tp4", 0, 2152, 2304, torch.bfloat16, 20),
)
_ALLOWED = {
    (s, n, k, dtype)
    for _, s, n, k, dtype, _ in (*PROJECTIONS, *TP_SHARD_PROJECTIONS)
}


def projection_key(x, weight, out_dtype=None):
    """Metadata-only policy, also testable with real CPU/meta tensors."""
    dtype = x.dtype if out_dtype is None else out_dtype
    if (
        x.ndim not in (2, 3)
        or weight.ndim != x.ndim
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.device != weight.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.storage_offset() % 8 != 0
        or weight.storage_offset() % 8 != 0
        or x.shape[-1] != weight.shape[-1]
        or x.shape[-2] not in (1, 8)
    ):
        return None
    streams = 0 if x.ndim == 2 else x.shape[0]
    if x.ndim == 3 and streams != weight.shape[0]:
        return None
    n, k = weight.shape[-2:]
    if (streams, n, k, dtype) not in _ALLOWED:
        return None
    return (streams, x.shape[-2], n, k, dtype)


@dataclass(frozen=True)
class Accuracy:
    bitwise: bool
    max_abs: float
    candidate_error: float
    stock_error: float
    candidate_sse: float
    stock_sse: float

    @property
    def passed(self):
        values = (
            self.max_abs, self.candidate_error, self.stock_error,
            self.candidate_sse, self.stock_sse,
        )
        return all(math.isfinite(v) for v in values) and (
            self.bitwise or (
                self.candidate_error <= self.stock_error
                and self.candidate_sse <= self.stock_sse
            )
        )


def accuracy(candidate, stock, fp32_reference):
    """Strict L-inf AND L2 dominance; no tolerance or relative-error loophole."""
    a, b, ref = [
        t.detach().cpu().double() for t in (candidate, stock, fp32_reference)
    ]
    assert a.shape == b.shape == ref.shape
    assert fp32_reference.dtype == torch.float32
    ae, be = (a - ref).abs(), (b - ref).abs()
    # Byte comparison distinguishes signed zero as well.
    bitwise = (
        candidate.dtype == stock.dtype
        and torch.equal(
            candidate.detach().cpu().contiguous().view(torch.uint8),
            stock.detach().cpu().contiguous().view(torch.uint8),
        )
    )
    return Accuracy(
        bitwise, (a - b).abs().max().item(),
        ae.max().item(), be.max().item(),
        ae.square().sum().item(), be.square().sum().item(),
    )


def wins(accurate, stock_ms, candidate_ms):
    """Require a 2% margin rather than routing timing noise."""
    return (
        accurate
        and math.isfinite(stock_ms)
        and math.isfinite(candidate_ms)
        and 0 < candidate_ms < 0.98 * stock_ms
    )


@dataclass(frozen=True)
class Qualification:
    checks: tuple[Accuracy, ...]
    stock_ms: float
    candidate_ms: float

    @property
    def routed(self):
        return wins(
            bool(self.checks) and all(check.passed for check in self.checks),
            self.stock_ms, self.candidate_ms,
        )


def stock_projection(x, weight, out_dtype=None):
    if x.ndim == 2:
        assert out_dtype in (None, torch.bfloat16)
        return F.linear(x, weight)
    if out_dtype in (None, torch.bfloat16):
        return torch.bmm(x, weight.transpose(1, 2))
    return torch.bmm(x, weight.transpose(1, 2), out_dtype=out_dtype)


def graph_medians(functions, device):
    """Warm graphs; median of exactly 200 samples per callable.

    Evict using 32 MiB before each sample (3090 L2 is 6 MiB). External timing
    events are graph nodes AFTER eviction, so neither eviction nor host gaps
    enter the result. Alternate order to reduce clock/temperature bias.
    """
    assert not torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            scratch = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=device)
            graphs, starts, ends, outputs = [], [], [], []
            for fn in functions:
                for _ in range(20):
                    fn()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                start = torch.cuda.Event(enable_timing=True, external=True)
                end = torch.cuda.Event(enable_timing=True, external=True)
                with torch.cuda.graph(graph, stream=stream):
                    scratch.add_(1)
                    start.record()
                    output = fn()
                    end.record()
                graphs.append(graph)
                starts.append(start)
                ends.append(end)
                outputs.append(output)  # Keep graph allocations alive.
            for _ in range(20):
                for graph in graphs:
                    graph.replay()
            stream.synchronize()
            samples = [[] for _ in graphs]
            for sample in range(200):
                order = range(len(graphs))
                if sample % 2:
                    order = reversed(order)
                for i in order:
                    graphs[i].replay()
                    ends[i].synchronize()
                    samples[i].append(starts[i].elapsed_time(ends[i]))
            return tuple(statistics.median(s) for s in samples)


@torch.no_grad()
def qualify(x, weight, out_dtype=None):
    """Actual weights, actual input plus three seeded input scales.

    The reference is CPU FP32 BLAS, explicitly avoiding CUDA TF32 and any
    reduced-precision BF16 reduction setting. SSE is summed in FP64. Passing
    is empirical qualification, not a proof for every possible activation.
    """
    from vllm.models.inkling2.nvidia.ops.gemv_sm86 import sm86_projection

    assert x.is_cuda and torch.cuda.get_device_capability(x.device) == (8, 6)
    assert projection_key(x, weight, out_dtype) is not None
    assert not torch.cuda.is_current_stream_capturing()
    weight_cpu = weight.detach().cpu().float()
    generator = torch.Generator(device=x.device).manual_seed(11011871)
    cases = [x.detach()]
    for scale in (0.125, 1.0, 8.0):
        case = torch.randn(x.shape, generator=generator, device=x.device)
        cases.append((case * scale).bfloat16())
    checks = []
    for case in cases:
        case_cpu = case.cpu().float()
        if case.ndim == 2:
            reference = F.linear(case_cpu, weight_cpu)
        else:
            reference = torch.bmm(case_cpu, weight_cpu.transpose(1, 2))
        checks.append(accuracy(
            sm86_projection(case, weight, out_dtype),
            stock_projection(case, weight, out_dtype),
            reference,
        ))
    stock_ms, candidate_ms = graph_medians((
        lambda: stock_projection(x, weight, out_dtype),
        lambda: sm86_projection(x, weight, out_dtype),
    ), x.device)
    return Qualification(tuple(checks), stock_ms, candidate_ms)


# Storage identity also works for inference-mode views without a tensor _base.
# Weak storage references prevent pointer reuse and do not retain GPU memory.
_decisions = {}


def _identity(x, weight, key):
    storage = weight.untyped_storage()
    try:
        version = weight._version
    except RuntimeError:
        # Inference tensors have no version counter; loaded weights are immutable.
        version = None
    identity = (storage.data_ptr(), weight.storage_offset(), x.device, key)
    return identity, storage, version


def prepare(x, weight, out_dtype=None):
    """Cache a qualification outside capture; return None if not eligible."""
    if (
        not read_registered("MERLIN_INKLING2_SM86_GEMV")
        or not x.is_cuda
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        return None
    key = projection_key(x, weight, out_dtype)
    if key is None:
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.get_device_capability(x.device) != (8, 6):
            _report(key, "the card is not sm_86")
            return None
        cache_key, storage, version = _identity(x, weight, key)
        entry = _decisions.get(cache_key)
        if entry is not None and not entry[0].expired() and entry[1] == version:
            return entry[2]
        if torch.cuda.is_current_stream_capturing():
            _report(
                key,
                "weight first seen during CUDA graph capture, too late to "
                "qualify until an eager warm-up and recapture",
            )
            return None
        result = qualify(x, weight, out_dtype)
        _decisions[cache_key] = (StorageWeakRef(storage), version, result)
        _report(key, outcome(result), result)
        return result


# One line per (projection key, outcome): a few dozen at most, however many
# weights share a shape. A routed one is INFO; the rest goes through stand_down.
_reported = set()


def outcome(decision):
    """Why a qualified weight is or is not routed to the sm_86 kernel."""
    if decision.routed:
        return "routed"
    if not decision.checks or not all(c.passed for c in decision.checks):
        return "accuracy check failed"
    return "not 2% faster than stock"


def _report(key, what, decision=None):
    streams, m, n, k, dtype = key
    shape = f"streams={streams} M={m} N={n} K={k} out={str(dtype).rpartition('.')[2]}"
    detail = ""
    if decision is not None:
        bitwise = decision.checks and all(c.bitwise for c in decision.checks)
        detail = (
            f"stock {decision.stock_ms:.4f} ms, candidate "
            f"{decision.candidate_ms:.4f} ms, "
            f"{'' if bitwise else 'not '}bitwise equal to stock; first weight of "
            "this shape and outcome, decided per weight and per process"
        )
        if decision.routed:
            if (key, what) not in _reported:
                _reported.add((key, what))
                logger.info("%s %s: %s (%s)", LOG_TAG, shape, what, detail)
            return
    stand_down(
        logger, f"MERLIN_INKLING2_SM86_GEMV ({shape})", what,
        "the stock projection", detail=detail,
    )


def try_sm86_projection(x, weight, out_dtype=None):
    decision = prepare(x, weight, out_dtype)
    if decision is None or not decision.routed:
        return None
    from vllm.models.inkling2.nvidia.ops.gemv_sm86 import sm86_projection

    return sm86_projection(x, weight, out_dtype)
