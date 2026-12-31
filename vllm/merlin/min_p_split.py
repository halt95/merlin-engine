# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Multi-CTA split Triton kernel for in-place min_p filtering.

Replaces the 1-CTA-per-token serial two-pass loop in
``vllm/v1/worker/gpu/sample/min_p.py`` with a 2-stage split-CTA grid
``(num_tokens, num_splits)`` so small-batch decode (num_tokens = 1..32,
vocab_size = 120K..262K) saturates GPU SMs while remaining bitwise identical
to the stock serial kernel.

Stage 1 computes per-split FP32 maxima into a small ``[num_tokens, num_splits]``
scratch buffer (<= 16 KiB at M=32, vocab=262,144). Stage 2 reduces the
per-split maxima in registers, computes ``threshold = max_val + tl.log(min_p)``,
and masks elements strictly below ``threshold`` to ``-inf`` in place.

When ``vocab_size <= _MIN_P_BLOCK_SIZE``, a single-block fast path runs in one
launch with zero scratch allocation.
"""

from __future__ import annotations

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

SWITCH = "MERLIN_MIN_P_SPLIT"

# 2048 divides both 120,832 (59 splits) and 262,144 (128 splits) evenly and
# gives high SM occupancy at small decode batch sizes (M=1..32) on 82-SM GPUs.
_MIN_P_BLOCK_SIZE = 2048
_MIN_P_MIN_SPLITS_POW2 = 32


def split_on() -> bool:
    """MERLIN_MIN_P_SPLIT (strict 0/1, default 1): 0 goes back to the kernel
    these replace. Says once which one runs, at the first request with min_p."""
    on = bool(envs.MERLIN_MIN_P_SPLIT)
    logger.info_once(
        "%s=%d: min_p runs in %s", SWITCH, on,
        "two launches over blocks of tokens" if on else "one launch per row",
        scope="process",  # sampling runs on the last stage, whose cards the default scope keeps silent
    )
    return on


def _min_p_split_config(vocab_size: int) -> tuple[int, int]:
    """Return ``(num_splits, splits_pow2)`` for ``vocab_size``."""
    num_splits = triton.cdiv(vocab_size, _MIN_P_BLOCK_SIZE)
    if num_splits <= 1:
        return 1, 1
    splits_pow2 = max(_MIN_P_MIN_SPLITS_POW2, 1 << (num_splits - 1).bit_length())
    return num_splits, splits_pow2


@triton.jit
def _min_p_single_block_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    block = tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    row_ptr = logits_ptr + token_idx * logits_stride
    logits = tl.load(row_ptr + block, mask=mask, other=float("-inf"))
    logits_f32 = logits.to(tl.float32)
    # tl.maximum against -inf matches stock NaN-ignoring max reduction.
    max_val = tl.max(tl.maximum(logits_f32, float("-inf")), axis=0)
    threshold = max_val + tl.log(min_p)
    masked = tl.where(logits_f32 < threshold, float("-inf"), logits_f32)
    tl.store(row_ptr + block, masked.to(logits.dtype), mask=mask)


@triton.jit
def _min_p_max_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    partial_max_ptr,
    partial_max_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    split_idx = tl.program_id(1).to(tl.int64)
    block = split_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(
        logits_ptr + token_idx * logits_stride + block,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)
    split_max = tl.max(tl.maximum(logits, float("-inf")), axis=0)
    tl.store(partial_max_ptr + token_idx * partial_max_stride + split_idx, split_max)


@triton.jit
def _min_p_mask_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    partial_max_ptr,
    partial_max_stride,
    vocab_size,
    num_splits,
    SPLITS_POW2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    split_offsets = tl.arange(0, SPLITS_POW2)
    split_mask = split_offsets < num_splits
    partial_maxes = tl.load(
        partial_max_ptr + token_idx * partial_max_stride + split_offsets,
        mask=split_mask,
        other=float("-inf"),
    )
    max_val = tl.max(partial_maxes, axis=0)
    threshold = max_val + tl.log(min_p)

    split_idx = tl.program_id(1).to(tl.int64)
    block = split_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    row_ptr = logits_ptr + token_idx * logits_stride
    logits = tl.load(row_ptr + block, mask=mask, other=float("-inf"))
    logits_f32 = logits.to(tl.float32)
    masked = tl.where(logits_f32 < threshold, float("-inf"), logits_f32)
    tl.store(row_ptr + block, masked.to(logits.dtype), mask=mask)


def apply_min_p_split(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    min_p: torch.Tensor,
) -> None:
    """In-place multi-CTA split min_p filtering on 2D ``[num_tokens, vocab]``."""
    num_tokens, vocab_size = logits.shape
    if num_tokens == 0 or vocab_size == 0:
        return
    if logits.stride(1) != 1:
        contiguous = logits.contiguous()
        apply_min_p_split(contiguous, expanded_idx_mapping, min_p)
        logits.copy_(contiguous)
        return
    if not expanded_idx_mapping.is_contiguous():
        expanded_idx_mapping = expanded_idx_mapping.contiguous()
    if not min_p.is_contiguous():
        min_p = min_p.contiguous()

    num_splits, splits_pow2 = _min_p_split_config(vocab_size)
    if num_splits == 1:
        _min_p_single_block_kernel[(num_tokens,)](
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            min_p,
            vocab_size,
            BLOCK_SIZE=_MIN_P_BLOCK_SIZE,
            num_warps=4,
        )
        return

    partial_max = torch.empty(
        (num_tokens, num_splits), dtype=torch.float32, device=logits.device
    )
    grid = (num_tokens, num_splits)
    _min_p_max_kernel[grid](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        min_p,
        partial_max,
        partial_max.stride(0),
        vocab_size,
        BLOCK_SIZE=_MIN_P_BLOCK_SIZE,
        num_warps=4,
    )
    _min_p_mask_kernel[grid](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        min_p,
        partial_max,
        partial_max.stride(0),
        vocab_size,
        num_splits,
        SPLITS_POW2=splits_pow2,
        BLOCK_SIZE=_MIN_P_BLOCK_SIZE,
        num_warps=4,
    )
