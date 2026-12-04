# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Fused glue around the IndexPool group top-k (``MERLIN_HY4_INDEXER_SELECT=1``).

Profiled on Hy4 Flash (sm_86): on each DSA layer the group selection of
``vllm/merlin/hy4_kvshard.py`` (``local_group_candidates`` +
``merge_packed_candidates``, or ``_sorted_select`` without DCP) runs about 40
small torch kernels around its two ``topk`` calls and one ``sort`` (0.40 ms per
step per PP stage). Here the elementwise glue becomes four Triton kernels and
the ``topk`` / ``sort`` calls stay torch's own:

    mask    scores[t, w] = -inf if w >= local_count(upper[t]) else logits[t, w]
    topk    (torch)
    pack    [T, budget, 2]: (score, global group id as fp32), -inf / -1 padded
    (all-gather under DCP, unchanged)
    merge   s[t, n*K + k] = -inf if gid < 0 else score; g = long(gid)
    topk    (torch)
    pick    chosen = g[t, pick] where value != -inf else INT32_MAX (int32)
    sort    (torch)
    finish  INT32_MAX -> -1, padded to budget

Bitwise: every step is a selection, an integer map, or an exact conversion
(fp32 -> fp32, int -> fp32 below 2**24, fp32 -> int64 of an integral value),
and the top-k / sort inputs are the same values in the same contiguous [T, W]
layout as the reference, so torch returns the same results. GPU test:
tests/merlin/test_hy4_group_select_gpu.py in the development tree (torch.equal
against the reference).

``MERLIN_HY4_SELECT_TOPK_UNSORTED=1`` takes the merge ``topk``
unsorted. Its (value, pick) pairs are consumed elementwise by ``pick`` (a group
id, or the sentinel where the value is -inf) and the result is then sorted by
group id, so the order ``topk`` returns them in cannot reach the output; only the
selected set can, and that is chosen before any sort. Saves the value radix sort
of that top-k (one per sparse layer per step). The first ``topk`` stays sorted:
its order feeds the second selection, where ties at the cut could depend on it.
Default off. That the CUDA ``topk`` selects the same set either way is a GPU
test (``torch.equal`` of ``merge_candidates`` with the word off and on).

``MERLIN_HY4_INDEXER_RADIX_SELECT=1`` (default off, ``hy4_indexer_a2.py``)
replaces ``mask + topk + pack`` with a 2-pass 11-bit coarse-radix / split-CTA
Triton top-k (read-only over ``logits_local``, deterministic smallest-ID
tie-breaking) and replaces the 5-kernel ``merge_candidates`` chain with a
single-kernel exact bitonic top-k + ascending group-ID sort.
"""

from __future__ import annotations

import os

import torch

ENV = "MERLIN_HY4_INDEXER_SELECT"
SENTINEL = torch.iinfo(torch.int32).max


def topk_unsorted_requested() -> bool:
    """MERLIN_HY4_SELECT_TOPK_UNSORTED, read through vllm.envs (strict 0/1)."""
    import vllm.envs as envs

    return bool(envs.MERLIN_HY4_SELECT_TOPK_UNSORTED)


_TOPK_UNSORTED: bool | None = None  # read once, at the first merge (before capture)


def merge_topk_sorted() -> bool:
    global _TOPK_UNSORTED
    if _TOPK_UNSORTED is None:
        _TOPK_UNSORTED = topk_unsorted_requested()
    return not _TOPK_UNSORTED


# Read once before graph capture; default off.
_RADIX_SELECT: bool | None = None


def radix_select_requested() -> bool:
    """MERLIN_HY4_INDEXER_RADIX_SELECT, read through vllm.merlin.envs (strict 0/1)."""
    from vllm.merlin.hy4_indexer_a2 import radix_select_enabled

    return radix_select_enabled()


def radix_select_active() -> bool:
    global _RADIX_SELECT
    if _RADIX_SELECT is None:
        _RADIX_SELECT = radix_select_requested()
    return _RADIX_SELECT


def select_fused_requested(environ=None) -> bool:
    raw = ((os.environ if environ is None else environ).get(ENV, "") or "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1 (got {raw!r})")
    return raw == "1"


# Shared by serial indexer calls on one device/stream. The mask is dead after
# local top-k; it never aliases the packed candidates or the final indices.
_CANDIDATE_WORKSPACE = {}


def candidate_rows_for(seqs, spec_tokens, captures=()):
    """Cover every decode row, including graph padding, before KV allocation.

    Prefill uses the same row bound for scoring/selection only. Its projection
    GEMMs, quantization and model prefill chunks retain their original shapes.
    """
    return max(1, seqs * (spec_tokens + 1), max(captures or (), default=0))


def scoring_chunk_rows(logits_budget, width, candidate_rows=None):
    if width <= 0 or logits_budget < width:
        raise ValueError("IndexPool logits budget cannot hold a single scoring row")
    rows = logits_budget // width
    return rows if candidate_rows is None else min(rows, candidate_rows)


class CandidateWorkspace:
    def __init__(self, device, rows, width):
        self.scores = torch.empty(rows * width, dtype=torch.float32, device=device)

    def view(self, rows, width):
        need = rows * width
        if need > self.scores.numel():
            raise RuntimeError("Hy4 candidates exceed the startup reservation")
        return self.scores[:need].view(rows, width)


def reserve_candidate_workspace(device, rows, width):
    """Reserve once at model construction; serving only takes contiguous views."""
    device = torch.device(device)
    key = (device.type, device.index)
    need = rows * width
    have = _CANDIDATE_WORKSPACE.get(key)
    if have is None or have.scores.numel() < need:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Hy4 candidates must be reserved before capture")
        _CANDIDATE_WORKSPACE[key] = CandidateWorkspace(device, rows, width)


def _candidate_scores(device, rows, width, *, use_reserved=True):
    device = torch.device(device)
    have = _CANDIDATE_WORKSPACE.get((device.type, device.index)) if use_reserved else None
    if have is None:
        # Standalone kernel tests and callers outside the configured engine.
        return torch.empty((rows, width), dtype=torch.float32, device=device)
    return have.view(rows, width)


def _layout_args(layout):
    """(sharded, unit, dcp_size, rank) for the group-unit arithmetic."""
    return (bool(layout.sharded), int(layout.group_interleave), int(layout.dcp_size),
            int(layout.dcp_rank))


def local_candidates(
    logits_local, upper, layout, budget, *, inplace=False, use_reserved=True
):
    """``local_group_candidates`` (packed [T, budget, 2] fp32), fused."""
    from vllm.merlin import hy4_group_select_kernels as K

    t, w = logits_local.shape
    upper = upper.contiguous()
    if logits_local.stride(1) != 1:
        logits_local = logits_local.contiguous()
    sharded, unit, size, rank = _layout_args(layout)
    # Pointwise mask permits aliasing;
    # the caller owns these logits exclusively and never reads them again.
    if inplace and (logits_local.dtype != torch.float32 or not logits_local.is_contiguous()):
        raise ValueError("In-place IndexPool mask requires contiguous FP32 scratch")
    # Opt-in 2-pass coarse-radix / split-CTA top-k
    # (read-only over logits_local; skips the masked copy and torch.topk).
    if radix_select_active() and logits_local.is_cuda:
        from vllm.merlin import hy4_indexer_a2 as A2

        if A2.can_use_radix_local(w, budget, size):
            return A2.local_candidates_radix(
                logits_local, upper, sharded, unit, size, rank, budget
            )
    scores = logits_local if inplace else _candidate_scores(
        logits_local.device, t, w, use_reserved=use_reserved
    )
    if t and w:
        K.mask(logits_local, upper, scores, sharded, unit, size, rank)
    count = min(budget, w)
    values, ids = scores.topk(count, dim=-1)
    packed = torch.empty((t, budget, 2), dtype=torch.float32, device=logits_local.device)
    if t:
        K.pack(values, ids, packed, count, budget, sharded, unit, size, rank)
    return packed


def merge_candidates(gathered, budget):
    """``merge_packed_candidates`` ([N, T, K, 2] -> [T, budget] int32), fused."""
    from vllm.merlin import hy4_group_select_kernels as K

    # Opt-in single-kernel exact bitonic merge + sort.
    if radix_select_active() and gathered.is_cuda:
        from vllm.merlin import hy4_indexer_a2 as A2

        if A2.can_use_radix_merge(budget):
            return A2.merge_candidates_radix(gathered, budget)
    n, t, k, _ = gathered.shape
    s = torch.empty((t, n * k), dtype=torch.float32, device=gathered.device)
    g = torch.empty((t, n * k), dtype=torch.int64, device=gathered.device)
    if t and n * k:
        K.merge(gathered, s, g)
    count = min(budget, n * k)
    # Sorted only by default; pick + sort below erase this order.
    values, pick = s.topk(count, dim=-1, sorted=merge_topk_sorted())
    chosen = torch.empty((t, count), dtype=torch.int32, device=gathered.device)
    if t and count:
        K.pick(values, pick, g, chosen)
    chosen = chosen.sort(dim=-1).values
    out = torch.empty((t, budget), dtype=torch.int32, device=gathered.device)
    if t:
        K.finish(chosen, out, count, budget)
    return out


def sorted_select(logits, upper, layout, budget, *, use_reserved=True):
    """``_sorted_select`` (no DCP): one rank's candidates, merged."""
    packed = local_candidates(logits, upper, layout, budget, use_reserved=use_reserved)
    return merge_candidates(packed[None], budget)
