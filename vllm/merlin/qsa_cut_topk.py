# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""QSA prefill: exact top-512 in one read of the scores, from a sampled cut.

``MERLIN_QSA_PREFILL_CUT_TOPK`` (strict 0/1, default off). For Qwen4 and
Flash-Next, prefill rows that see at least ``MIN_COLUMNS`` compressed keys.

The stock ``merlin_persistent_topk`` puts every score of a row through
histograms in shared memory. It fills an SM with one program, and above 32,768
keys it spreads a row over several programs that wait for each other. Here one
small program takes one row, several fit an SM, none waits for another, and only
the few scores near the top are looked at twice:

1. Sample 1,024 scores spread over the row and set a cut that keeps somewhat
   more than 512 of them.
2. Read the row in tiles. Scores at or above the cut go to a list of 2,048.
   When a whole tile no longer fits, trim the list to its best 512 and raise
   the cut to the last of those.
3. Trim the list to 512 and write the columns. The list is in column order, so
   nothing is sorted.

The result is the stock one: the 512 largest (score, column) pairs of the row,
ascending by column, -1 last.

- Pairs are compared in the stock order: ``convert_to_uint32_v2`` of the score,
  then the larger column (most recent wins). No two pairs of a row are equal, so
  ties need no special case, even in a row of equal scores.
- A pair below the cut is never needed: a trim raises the cut only to a pair
  with 511 larger ones in the same row, and the sampled cut is checked at the
  end. With fewer than 512 pairs in the list it was too high; the row is then
  read again with no cut.
- NaN is the one exception: up to 32,768 keys the stock kernel bins through FP16,
  where the sign of a NaN can get lost. The QSA scores are sums of ``max(x, 0)``
  and hold no NaN.

The scores come from the unchanged score kernel. The lists live behind the
scores in the same buffer, so the engine asks for no more memory than before; a
launch holds a few percent fewer rows instead.

``MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK`` replaces the score kernel too and takes
the call first where both are on.
"""

from __future__ import annotations

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ENV = "MERLIN_QSA_PREFILL_CUT_TOPK"
INSTALL_PROOF = "qsa-prefill-cut-topk v1"

TOPK = 512
LIST_CAP = 2048  # pairs per row; one tile must fit next to TOPK of them
BLOCK = 1024  # scores per tile
SAMPLES = 1024
NUM_WARPS = 4
MIN_COLUMNS = 16384  # 65,536 tokens at ratio 4
MAX_COLUMNS = 1 << 25  # the sample's int32 column arithmetic
LIST_FP32 = LIST_CAP * 2  # one row's int64 list, in fp32 elements of the buffer
ROW_TILE = 64  # rows per program of the score kernel's first config

_I32_MIN = tl.constexpr(-(2**31))
_I32_MAX = tl.constexpr(2**31 - 1)

_logged: set[str] = set()


def _info_once(tag: str, msg: str, *args) -> None:
    if tag not in _logged:
        _logged.add(tag)
        logger.info(msg, *args)


def requested() -> bool:
    """Read once per QSAIndexer at model build."""
    if not getattr(envs, ENV):
        return False
    _info_once(
        "boot",
        "QSA prefill cut top-k: ON (%s=1, from %d compressed keys) [%s]",
        ENV,
        MIN_COLUMNS,
        INSTALL_PROOF,
    )
    return True


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------
@triton.jit
def _order_key(score):
    """int32 that sorts like ``convert_to_uint32_v2(score)`` does as uint32."""
    bits = score.to(tl.int32, bitcast=True)
    return tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


@triton.jit
def _at_or_above(key, column, cut_key, cut_column):
    return (key > cut_key) | ((key == cut_key) & (column >= cut_column))


@triton.jit
def _kth_largest(key, column, valid, k):
    """(key, column) of the ``k``-th largest pair; at least ``k`` are valid."""
    # Halve [low, high): count(key >= low) >= k > count(key >= high).
    low = tl.min(tl.where(valid, key, _I32_MAX), axis=0).to(tl.int64)
    high = tl.max(tl.where(valid, key, _I32_MIN), axis=0).to(tl.int64) + 1
    while high - low > 1:
        middle = (low + high) >> 1
        above = valid & (key >= middle.to(tl.int32))
        if tl.sum(above.to(tl.int32), axis=0) >= k:
            low = middle
        else:
            high = middle
    cut_key = low.to(tl.int32)

    # The same among the pairs with that key, for the last places left.
    left = k - tl.sum((valid & (key > cut_key)).to(tl.int32), axis=0)
    equal = valid & (key == cut_key)
    first = tl.min(tl.where(equal, column, _I32_MAX), axis=0)
    last = tl.max(tl.where(equal, column, -1), axis=0) + 1
    while last - first > 1:
        centre = (first + last) >> 1
        above = equal & (column >= centre)
        if tl.sum(above.to(tl.int32), axis=0) >= left:
            first = centre
        else:
            last = centre
    return cut_key, first


@triton.jit
def _sampled_cut(row_ptr, visible, TOPK: tl.constexpr, SAMPLES: tl.constexpr):
    """A pair with, almost always, at least TOPK pairs of the row at or above it."""
    lanes = tl.arange(0, SAMPLES)
    # One column per equal share of the row, at a varying place in the share: a
    # fixed step would see one phase of a text that repeats.
    share = visible // SAMPLES
    start = ((lanes.to(tl.int64) * visible) // SAMPLES).to(tl.int32)
    column = start + ((((lanes * 40503) & 0xFFFF) * share) >> 16)
    key = _order_key(tl.load(row_ptr + column))
    # `expected` samples fall into the row's top TOPK. Four standard deviations
    # further down, fewer than 1 row in 10,000 needs a second read (calculated).
    expected = (1.0 / visible.to(tl.float32)) * (TOPK * SAMPLES)
    rank = (expected + tl.sqrt(expected) * 4.0 + 4.0).to(tl.int32)
    return _kth_largest(key, column, lanes >= 0, tl.minimum(rank, SAMPLES))


@triton.jit
def _trim(row_list_ptr, count, TOPK: tl.constexpr, LIST_CAP: tl.constexpr):
    """Keep the TOPK largest of the ``count`` pairs, in place and in order.
    Returns the smallest pair kept."""
    slots = tl.arange(0, LIST_CAP)
    valid = slots < count
    tl.debug_barrier()  # appends of the other threads are visible
    pairs = tl.load(row_list_ptr + slots, mask=valid, other=0)
    key = (pairs >> 32).to(tl.int32)
    column = (pairs & 0x7FFFFFFF).to(tl.int32)
    cut_key, cut_column = _kth_largest(key, column, valid, TOPK)
    keep = valid & _at_or_above(key, column, cut_key, cut_column)
    place = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    tl.debug_barrier()  # every thread has loaded before the overwrite
    tl.store(row_list_ptr + place, pairs, mask=keep)
    tl.debug_barrier()
    return cut_key, cut_column


@triton.jit
def _qsa_cut_topk_kernel(
    logits_ptr,
    visible_ptr,
    list_ptr,
    out_ptr,
    stride_logits_row,
    stride_out_row,
    num_columns,
    TOPK: tl.constexpr,
    LIST_CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLES: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    visible = tl.minimum(tl.load(visible_ptr + row), num_columns)
    row_out_ptr = out_ptr + row * stride_out_row
    ranks = tl.arange(0, TOPK)
    if visible <= TOPK:
        tl.store(row_out_ptr + ranks, tl.where(ranks < visible, ranks, -1))
        return

    row_ptr = logits_ptr + row * stride_logits_row
    row_list_ptr = list_ptr + row * LIST_CAP
    offsets = tl.arange(0, BLOCK)

    # Pairs below (cut_key, cut_column) are dropped. This start drops none.
    cut_key = visible * 0 + _I32_MIN
    cut_column = visible * 0
    if visible > LIST_CAP:
        cut_key, cut_column = _sampled_cut(row_ptr, visible, TOPK, SAMPLES)

    count = visible * 0
    read = visible * 0 + 1
    while read > 0:
        count = visible * 0
        for tile in range(0, tl.cdiv(visible, BLOCK)):
            if count > LIST_CAP - BLOCK:
                cut_key, cut_column = _trim(row_list_ptr, count, TOPK, LIST_CAP)
                count = visible * 0 + TOPK
            first = tile * BLOCK
            column = first + offsets
            # Without a mask the loads are 16 bytes wide.
            if first + BLOCK <= visible:
                score = tl.load(row_ptr + column)
            else:
                score = tl.load(row_ptr + column, mask=column < visible, other=0.0)
            key = _order_key(score)
            take = (column < visible) & _at_or_above(key, column, cut_key, cut_column)
            taken = tl.sum(take.to(tl.int32), axis=0)
            if taken > 0:
                place = count + tl.cumsum(take.to(tl.int32), axis=0) - 1
                pairs = (key.to(tl.int64) << 32) | column.to(tl.int64)
                tl.store(row_list_ptr + place, pairs, mask=take)
                count = count + taken
        read = visible * 0
        if count < TOPK:
            # The sampled cut was too high. With no cut the list ends with at
            # least TOPK pairs, so this happens once at most.
            cut_key = visible * 0 + _I32_MIN
            cut_column = visible * 0
            read = visible * 0 + 1

    if count > TOPK:
        _trim(row_list_ptr, count, TOPK, LIST_CAP)
    tl.debug_barrier()
    pairs = tl.load(row_list_ptr + ranks)
    tl.store(row_out_ptr + ranks, (pairs & 0x7FFFFFFF).to(tl.int32))


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------
def _refused(reason: str, detail: str = "") -> bool:
    stand_down(logger, ENV, reason, "the stock indexer top-k", detail=detail)
    return False


def eligible(device: torch.device, block_topk: int, logits_width: int) -> bool:
    """Whether this selection takes the cut top-k. Short rows and captured
    graphs stay with the stock kernel by design and are not reported."""
    from vllm.merlin.qwen4_qsa_prefill import _tie_recent
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
    from vllm.platforms import current_platform

    if logits_width < MIN_COLUMNS:
        return False
    if device.type != "cuda":
        return _refused("it needs CUDA", f"the device is {device.type}")
    if torch.cuda.is_current_stream_capturing():
        return False
    if block_topk != TOPK:
        return _refused(f"it selects {TOPK} blocks", f"the block top-k is {block_topk}")
    if logits_width >= MAX_COLUMNS:
        return _refused("the rows are too long", f"{logits_width} compressed keys")
    # sm_90+ has other stock top-k kernels, chosen by row count.
    if current_platform.has_device_capability(90):
        return _refused("this GPU is sm_90 or newer")
    if not (ops._QSA_SORT or ops.kernel_sorted_emit()):
        return _refused("the stock top-k order is not ascending (MERLIN_QSA_SORT=0)")
    if not _tie_recent():
        return _refused("this build's stock top-k resolves ties oldest first")
    return True


def rows_per_launch(buffer_fp32: int, logits_width: int, rows: int) -> int:
    """Rows whose scores and list fit the buffer together, at most ``rows``.
    Whole 64-row tiles of the score kernel when that gives up little."""
    fit = buffer_fp32 // (logits_width + LIST_FP32)
    if fit >= rows:
        return rows
    if fit >= 8 * ROW_TILE:
        fit = fit // ROW_TILE * ROW_TILE
    return fit


def plan(
    device: torch.device,
    block_topk: int,
    logits_width: int,
    rows: int,
    rows_stock: int,
    buffer_fp32: int | None,
) -> tuple[int, int] | None:
    """(buffer in fp32 elements, rows per launch), or None for the stock path.

    ``buffer_fp32`` is the stock path's score buffer. Without one the stock path
    allocates ``rows_stock`` rows of scores at a time; the buffer is that size.
    """
    if rows <= 0 or not eligible(device, block_topk, logits_width):
        return None
    if buffer_fp32 is None:
        buffer_fp32 = min(rows, rows_stock) * logits_width
    fit = rows_per_launch(buffer_fp32, logits_width, rows)
    if fit < 1:
        _refused("the score buffer holds no row", f"{buffer_fp32} fp32 elements")
        return None
    return buffer_fp32, fit


def launch(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    lists: torch.Tensor,
    *,
    list_cap: int = LIST_CAP,
    block: int = BLOCK,
    samples: int = SAMPLES,
    num_warps: int = NUM_WARPS,
) -> None:
    """Select every row of ``logits`` into ``block_indices``. ``lists`` is int64
    scratch of ``list_cap`` elements per row."""
    rows, columns = logits.shape
    topk = block_indices.shape[1]
    assert visible_blocks.shape == (rows,) and block_indices.shape[0] == rows
    assert block_indices.stride(1) == 1 and logits.stride(1) == 1
    assert lists.dtype == torch.int64 and lists.numel() >= rows * list_cap
    assert topk <= list_cap - block and samples <= list_cap
    _qsa_cut_topk_kernel[(rows,)](
        logits,
        visible_blocks,
        lists,
        block_indices,
        logits.stride(0),
        block_indices.stride(0),
        columns,
        TOPK=topk,
        LIST_CAP=list_cap,
        BLOCK=block,
        SAMPLES=samples,
        num_warps=num_warps,
    )


def select(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    buffer: torch.Tensor,
) -> None:
    """The stock ``_topk`` for scores that start ``buffer``; the lists follow."""
    rows, columns = logits.shape
    used = rows * columns
    lists = buffer[used : used + rows * LIST_FP32].view(torch.int64)
    launch(logits, visible_blocks, block_indices, lists)
    _info_once(
        "first-use",
        "QSA prefill cut top-k: first use (%d rows of %d compressed keys)",
        rows,
        columns,
    )


def warmup() -> None:
    """Compile and load the kernel at start, not inside the first long prompt.
    A row range can start anywhere, so the lengths pointer may be unaligned."""
    from vllm.merlin.triton_preload import preload_triton_kernels
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
    )

    for aligned in (True, False):
        _qsa_cut_topk_kernel.warmup(
            TritonWarmupTensor(torch.float32),
            TritonWarmupTensor(torch.int32, aligned=aligned),
            TritonWarmupTensor(torch.int64),
            TritonWarmupTensor(torch.int32),
            MIN_COLUMNS,
            TOPK,
            MIN_COLUMNS,
            TOPK=TOPK,
            LIST_CAP=LIST_CAP,
            BLOCK=BLOCK,
            SAMPLES=SAMPLES,
            num_warps=NUM_WARPS,
            grid=(1,),
        )
    preload_triton_kernels(
        _qsa_cut_topk_kernel, label="QSA prefill cut top-k", expected=2
    )


__all__ = [
    "ENV",
    "INSTALL_PROOF",
    "eligible",
    "launch",
    "plan",
    "requested",
    "rows_per_launch",
    "select",
    "warmup",
]
