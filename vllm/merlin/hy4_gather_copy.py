# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Allocation-free copies into existing Hy4 buffers. GPU imports are lazy.

Callers retain the stock chain when a dispatcher returns False. Flags must
be fixed before capture. Candidate/victim IDs are unique and in range;
master and hot storage are disjoint. All publication stays on this stream.
"""

import torch

from vllm.merlin.envs import read_registered

ADAPTIVE = "MERLIN_HY4_ADAPTIVE_GATHER_COPY"
SNAPSHOT = "MERLIN_HY4_SNAPSHOT_GATHER_COPY"

# Frozen at first use (layer construction / the first eager step, before any
# graph capture); a bad value raises there. Tests call reset_flag_cache().
_adaptive_on: bool | None = None
_snapshot_on: bool | None = None


def adaptive_enabled() -> bool:
    global _adaptive_on
    if _adaptive_on is None:
        _adaptive_on = bool(read_registered(ADAPTIVE))
    return _adaptive_on


def snapshot_enabled() -> bool:
    global _snapshot_on
    if _snapshot_on is None:
        _snapshot_on = bool(read_registered(SNAPSHOT))
    return _snapshot_on


def reset_flag_cache() -> None:
    """Forget the frozen flags (tests only; never between captures)."""
    global _adaptive_on, _snapshot_on
    _adaptive_on = _snapshot_on = None


def _cuda(*xs):
    return (
        torch.version.hip is None
        and all(x.is_cuda and x.device == xs[0].device for x in xs)
    )


def _indices(x):
    return x.ndim == 1 and x.is_contiguous() and x.dtype in (
        torch.int32, torch.int64
    )


def try_adaptive_copy(hot, master, candidates, victims, swap):
    """Copy selected master rows directly to unique hot slots; no-op otherwise.

    False swap lanes neither read UVA nor write hot. Integer views preserve
    scale bits too (including signed zero and NaN payloads).
    """
    if not adaptive_enabled():
        return False
    if not (
        hot.ndim >= 2
        and master.ndim == hot.ndim
        and master.shape[1:] == hot.shape[1:]
        and hot.dtype == master.dtype
        and hot.dtype in (torch.int32, torch.bfloat16, torch.float16)
        and hot.is_contiguous() and master.is_contiguous()
        and _indices(candidates) and _indices(victims)
        and swap.ndim == 1 and swap.is_contiguous() and swap.dtype == torch.bool
        and candidates.numel() == victims.numel() == swap.numel()
        and 0 < hot.shape[0] and 0 < master.shape[0]
        and candidates.numel() <= hot.shape[0]
        and hot[0].numel() > 0
        and _cuda(hot, master, candidates, victims, swap)
    ):
        return False
    if hot.untyped_storage().data_ptr() == master.untyped_storage().data_ptr():
        return False
    if candidates.numel() == 0:
        return True
    from vllm.merlin.hy4_gather_copy_kernels import _adaptive_copy

    bits = torch.int32 if hot.element_size() == 4 else torch.int16
    size = hot[0].numel()
    _adaptive_copy[((size + 1023) // 1024, candidates.numel())](
        hot.view(bits), master.view(bits), candidates, victims, swap,
        SIZE=size, BLOCK=1024, num_warps=4,
    )
    return True


def try_snapshot_copy(snapshot, topk, query_start_loc, width):
    """Gather and mask request tails directly into the existing snapshot."""
    if not snapshot_enabled():
        return False
    if not (
        width > 0
        and snapshot.ndim == topk.ndim == 2
        and snapshot.dtype == topk.dtype == torch.int32
        and snapshot.shape[1] == topk.shape[1] and topk.shape[1] > 0
        and topk.shape[0] > 0
        and snapshot.stride(1) == topk.stride(1) == 1
        and snapshot.stride(0) >= snapshot.shape[1]
        and topk.stride(0) >= topk.shape[1]
        and _indices(query_start_loc)
        and _cuda(snapshot, topk, query_start_loc)
    ):
        return False
    if snapshot.untyped_storage().data_ptr() == topk.untyped_storage().data_ptr():
        return False
    n = min(query_start_loc.numel() - 1, snapshot.shape[0] // width)
    if n <= 0:
        return True
    from vllm.merlin.hy4_gather_copy_kernels import _snapshot_copy

    _snapshot_copy[((topk.shape[1] + 255) // 256, n * width)](
        snapshot, topk, query_start_loc,
        DST_STRIDE=snapshot.stride(0), SRC_STRIDE=topk.stride(0),
        COLS=topk.shape[1], WIDTH=width, BLOCK=256, num_warps=4,
    )
    return True
