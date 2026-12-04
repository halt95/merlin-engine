# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""1-CTA Triton distinct-expert bit-mark kernel for adaptive cold experts.

Imported lazily by ``vllm.merlin.cold_experts`` on CUDA tensors only. Bitwise
identical to the PyTorch ``index_put_`` + ``clamp_(max=1.0)`` + ``add_`` chain:
for every expert ``0 <= e < E`` that appears at least once in ``topk_ids``,
``counts[e]`` increments by ``1.0`` (and by ``0.0`` otherwise); out-of-range
entries (``id < 0`` or ``id >= E``) are ignored.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

MAX_TRITON_EXPERTS = 2048
_BLOCK_N = 512
_LAUNCH_COUNT = 0


@triton.jit(do_not_specialize=["N"])
def _count_decode_kernel(
    IDS,
    COUNTS,
    N,
    E: tl.constexpr,
    BINS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    hits = tl.zeros((BINS,), dtype=tl.int32)
    e = tl.arange(0, BINS)
    offs = tl.arange(0, BLOCK_N)
    for start in range(0, N, BLOCK_N):
        idx = start + offs
        in_bounds = idx < N
        raw = tl.load(IDS + idx, mask=in_bounds, other=-1).to(tl.int64)
        valid = in_bounds & (raw >= 0) & (raw < E)
        safe = tl.where(valid, raw, 0).to(tl.int32)
        chunk_hits = tl.histogram(safe, BINS)
        chunk_hits = chunk_hits - tl.where(
            e == 0, tl.sum((~valid).to(tl.int32), 0), 0
        )
        hits = hits + chunk_hits
    mask = e < E
    prev = tl.load(COUNTS + e, mask=mask, other=0.0)
    tl.store(COUNTS + e, prev + (hits > 0).to(tl.float32), mask=mask)


def try_count_decode_triton(counts: torch.Tensor, topk_ids: torch.Tensor) -> bool:
    """Increment ``counts`` in place for distinct valid expert ids via 1-CTA Triton.

    Allocation-free: checks contiguity before flattening and returns False for
    non-contiguous or unsupported layouts so the caller falls back to PyTorch.
    Returns True if the Triton kernel handled the update (or if ``topk_ids`` is
    empty).
    """
    global _LAUNCH_COUNT
    e = counts.numel()
    if not (
        torch.version.hip is None
        and counts.is_cuda
        and topk_ids.is_cuda
        and counts.device == topk_ids.device
        and counts.ndim == 1
        and counts.is_contiguous()
        and topk_ids.is_contiguous()
        and counts.dtype == torch.float32
        and topk_ids.dtype in (torch.int32, torch.int64)
        and 0 < e <= MAX_TRITON_EXPERTS
    ):
        return False
    n = topk_ids.numel()
    if n == 0:
        return True
    flat = topk_ids.view(-1)
    bins = max(16, triton.next_power_of_2(e))
    _LAUNCH_COUNT += 1
    _count_decode_kernel[(1,)](
        flat,
        counts,
        n,
        E=e,
        BINS=bins,
        BLOCK_N=_BLOCK_N,
        num_warps=4,
    )
    return True


def warm_count_decode_triton(device: torch.device | str, num_experts: int) -> int:
    """Compile all production specializations for ``(device, num_experts)``.

    Covers both ``int32`` and ``int64`` ``topk_ids`` pointers, both 16-byte
    aligned and unaligned pointer classes, and the fixed ``(E, BINS)`` pair
    (``N`` is unspecialized). Uses scratch tensors only; touches no layer state.
    """
    if torch.version.hip is not None or not (0 < num_experts <= MAX_TRITON_EXPERTS):
        return 0
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0
    launched = 0
    with torch.inference_mode():
        counts = torch.zeros((num_experts,), dtype=torch.float32, device=dev)
        for dtype in (torch.int32, torch.int64):
            buf = torch.full((5,), -1, dtype=dtype, device=dev)
            if try_count_decode_triton(counts, buf[:4]):
                launched += 1
            if try_count_decode_triton(counts, buf[1:5]):
                launched += 1
    return launched
