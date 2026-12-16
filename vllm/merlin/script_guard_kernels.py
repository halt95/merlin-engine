# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Triton fast-path kernels for per-request script guard.

Replaces the eager PyTorch lookback, full-vocab state-mask gather, support
reduction, masked fill, forced FP32 copy, and fallback draft staging with
device-predicated, CUDA-graph-safe Triton kernels:

1. ``_guard_row_state_kernel``: per-row UTF-8 prefix state lookback (up to
   128 positions across committed ``all_token_ids`` and draft ``input_ids``),
   active-row predicate (all or content scope), and ``has_support`` zeroing.
2. ``_guard_mask_copy_kernel``: fused FP32 copy + state-mask application
   (``-inf`` on blocked tokens) + per-row ``has_support`` atomic flag.
3. ``_guard_fixup_copy_kernel``: empty-support fixup (early-exits in two
   scalar loads on supported or inactive rows; restores exact FP32 source
   logits on empty-support rows).
4. ``_guard_invalidate_drafts_kernel``: spec-decode forbidden-draft
   invalidation on empty-support fallback rows.

When an earlier logits processor (logit bias, penalties, bad words) already
mutated FP32 logits in place, ``_guard_support_check_kernel`` and
``_guard_mask_inplace_kernel`` apply the same exact support-preserving mask
in place without copying the full vocabulary.
"""

from __future__ import annotations

import os

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

_LOOKBACK_DEFAULT = 128
_MASK_BLOCK_SIZE = 4096
_MASK_NUM_WARPS = 8
_FIXUP_NUM_WARPS = 4
_DRAFT_BLOCK_SIZE = 128

_WARMED_DEVICES: set[int] = set()


def use_triton_kernels(device: torch.device) -> bool:
    """Return True when the Triton fast path should run on ``device``."""
    if not HAS_TRITON:
        return False
    if device.type == "cuda":
        return True
    return os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit(
    do_not_specialize=[
        "all_token_ids_stride",
        "next_state_stride",
        "num_rows",
        "max_model_len",
        "vocab_size",
    ],
    do_not_specialize_on_alignment=[
        "expanded_idx_mapping_ptr",
        "expanded_local_pos_ptr",
        "input_ids_ptr",
        "in_content_ptr",
    ],
)
def _guard_row_state_kernel(
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    input_ids_ptr,
    mode_ptr,
    in_content_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    preserve_ptr,
    next_state_ptr,
    next_state_stride,
    row_active_out_ptr,
    has_support_ptr,
    row_states_ptr,
    num_rows,
    max_model_len,
    vocab_size,
    LOOKBACK: tl.constexpr,
    USE_CONTENT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    mode = tl.load(mode_ptr + slot).to(tl.int32)
    if USE_CONTENT:
        in_content = tl.load(in_content_ptr + row).to(tl.int32)
        active = (mode == 1) | ((mode == 2) & (in_content != 0))
    else:
        active = mode == 1

    active_i32 = active.to(tl.int32)
    tl.store(row_active_out_ptr + row, active.to(tl.uint8))
    tl.store(has_support_ptr + row, tl.full((), 0, tl.int32))

    if active_i32 == 0:
        tl.store(row_states_ptr + row, tl.full((), 0, tl.int32))
        return
    if max_model_len <= 0:
        tl.store(row_states_ptr + row, tl.full((), 0, tl.int32))
        return
    if vocab_size <= 0:
        tl.store(row_states_ptr + row, tl.full((), 0, tl.int32))
        return

    local_pos = tl.load(expanded_local_pos_ptr + row).to(tl.int64)
    row_first = row - local_pos
    total_len = tl.load(total_len_ptr + slot).to(tl.int64)
    effective_len = total_len + local_pos

    zero64 = tl.full((), 0, tl.int64)
    one64 = tl.full((), 1, tl.int64)
    one32 = tl.full((), 1, tl.int32)
    max_pos = zero64 + (max_model_len - 1)
    max_row = zero64 + (num_rows - 1)
    stop_back = tl.full((), LOOKBACK + 1, tl.int64)

    t1 = tl.full((), -1, tl.int64)
    t2 = tl.full((), -1, tl.int64)
    t3 = tl.full((), -1, tl.int64)
    found = tl.full((), 0, tl.int32)
    back = one64

    while (back <= LOOKBACK) & (found < 3):
        p = effective_len - back
        if p < 0:
            back = stop_back
        else:
            if p < total_len:
                p_clamped = tl.minimum(p, max_pos)
                tok = tl.load(
                    all_token_ids_ptr + slot * all_token_ids_stride + p_clamped
                ).to(tl.int64)
            else:
                draft_pos = row_first + (p - total_len) + 1
                draft_pos = tl.maximum(tl.minimum(draft_pos, max_row), zero64)
                tok = tl.load(input_ids_ptr + draft_pos).to(tl.int64)

            if (tok >= 0) & (tok < vocab_size):
                is_preserve = tl.load(preserve_ptr + tok).to(tl.int32)
                if is_preserve == 0:
                    if found == 0:
                        t1 = tok
                    elif found == 1:
                        t2 = tok
                    else:
                        t3 = tok
                    found = found + one32
            back = back + one64

    state = zero64
    if t3 >= 0:
        state = tl.load(next_state_ptr + state * next_state_stride + t3).to(tl.int64)
    if t2 >= 0:
        state = tl.load(next_state_ptr + state * next_state_stride + t2).to(tl.int64)
    if t1 >= 0:
        state = tl.load(next_state_ptr + state * next_state_stride + t1).to(tl.int64)

    tl.store(row_states_ptr + row, state.to(tl.int32))


@triton.jit(
    do_not_specialize=[
        "src_stride",
        "dst_stride",
        "state_masks_stride",
        "vocab_size",
    ],
)
def _guard_mask_copy_kernel(
    src_ptr,
    src_stride,
    dst_ptr,
    dst_stride,
    row_active_ptr,
    row_states_ptr,
    state_masks_ptr,
    state_masks_stride,
    has_support_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1).to(tl.int64)
    offs = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < vocab_size

    x = tl.load(
        src_ptr + row * src_stride + offs,
        mask=in_bounds,
        other=-float("inf"),
    ).to(tl.float32)

    active = tl.load(row_active_ptr + row).to(tl.int32)
    if active != 0:
        state = tl.load(row_states_ptr + row).to(tl.int64)
        m = tl.load(
            state_masks_ptr + state * state_masks_stride + offs,
            mask=in_bounds,
            other=0,
        )
        is_masked = m != 0
        supported = (x > -float("inf")) & (~is_masked)
        block_has_support = tl.max(supported.to(tl.int32), axis=0)
        if block_has_support != 0:
            tl.atomic_or(has_support_ptr + row, tl.full((), 1, tl.int32))
        out = tl.where(is_masked, -float("inf"), x)
    else:
        out = x

    tl.store(dst_ptr + row * dst_stride + offs, out, mask=in_bounds)


@triton.jit(
    do_not_specialize=[
        "src_stride",
        "dst_stride",
        "vocab_size",
    ],
)
def _guard_fixup_copy_kernel(
    src_ptr,
    src_stride,
    dst_ptr,
    dst_stride,
    row_active_ptr,
    has_support_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    active = tl.load(row_active_ptr + row).to(tl.int32)
    if active == 0:
        return
    if tl.load(has_support_ptr + row) != 0:
        return

    base_offs = tl.arange(0, BLOCK_SIZE)
    src_row_ptr = src_ptr + row * src_stride
    dst_row_ptr = dst_ptr + row * dst_stride
    for start in range(0, vocab_size, BLOCK_SIZE):
        offs = start + base_offs
        in_bounds = offs < vocab_size
        x = tl.load(
            src_row_ptr + offs,
            mask=in_bounds,
            other=-float("inf"),
        ).to(tl.float32)
        tl.store(dst_row_ptr + offs, x, mask=in_bounds)


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "state_masks_stride",
        "vocab_size",
    ],
)
def _guard_support_check_kernel(
    logits_ptr,
    logits_stride,
    row_active_ptr,
    row_states_ptr,
    state_masks_ptr,
    state_masks_stride,
    has_support_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    active = tl.load(row_active_ptr + row).to(tl.int32)
    if active == 0:
        return

    block_idx = tl.program_id(1).to(tl.int64)
    offs = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < vocab_size

    state = tl.load(row_states_ptr + row).to(tl.int64)
    m = tl.load(
        state_masks_ptr + state * state_masks_stride + offs,
        mask=in_bounds,
        other=0,
    )
    x = tl.load(
        logits_ptr + row * logits_stride + offs,
        mask=in_bounds,
        other=-float("inf"),
    ).to(tl.float32)
    supported = (x > -float("inf")) & (m == 0)
    block_has_support = tl.max(supported.to(tl.int32), axis=0)
    if block_has_support != 0:
        tl.atomic_or(has_support_ptr + row, tl.full((), 1, tl.int32))


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "state_masks_stride",
        "vocab_size",
    ],
)
def _guard_mask_inplace_kernel(
    logits_ptr,
    logits_stride,
    row_active_ptr,
    row_states_ptr,
    state_masks_ptr,
    state_masks_stride,
    has_support_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    active = tl.load(row_active_ptr + row).to(tl.int32)
    if active == 0:
        return
    if tl.load(has_support_ptr + row) == 0:
        return

    block_idx = tl.program_id(1).to(tl.int64)
    offs = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = offs < vocab_size

    state = tl.load(row_states_ptr + row).to(tl.int64)
    m = tl.load(
        state_masks_ptr + state * state_masks_stride + offs,
        mask=in_bounds,
        other=0,
    )
    neg_inf = tl.full((BLOCK_SIZE,), -float("inf"), tl.float32).to(
        logits_ptr.dtype.element_ty
    )
    tl.store(
        logits_ptr + row * logits_stride + offs,
        neg_inf,
        mask=in_bounds & (m != 0),
    )


@triton.jit(
    do_not_specialize=[
        "state_masks_stride",
        "n_out",
        "num_rows",
        "vocab_size",
    ],
    do_not_specialize_on_alignment=[
        "out_ptr",
        "verify_draft_ptr",
        "draft_ids_ptr",
        "expanded_idx_mapping_ptr",
        "expanded_local_pos_ptr",
    ],
)
def _guard_invalidate_drafts_kernel(
    out_ptr,
    verify_draft_ptr,
    draft_ids_ptr,
    row_active_ptr,
    has_support_ptr,
    row_states_ptr,
    state_masks_ptr,
    state_masks_stride,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    n_out,
    num_rows,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_out = idx < n_out
    val = tl.load(verify_draft_ptr + idx, mask=in_out, other=0)

    has_prev = in_out & (idx >= 1) & (idx < num_rows)
    prev = tl.where(has_prev, idx - 1, 0)
    prev_active = tl.load(row_active_ptr + prev, mask=has_prev, other=0).to(tl.int32)
    prev_support = tl.load(has_support_ptr + prev, mask=has_prev, other=1).to(tl.int32)
    fallback = has_prev & (prev_active != 0) & (prev_support == 0)

    cur_slot = tl.load(expanded_idx_mapping_ptr + idx, mask=fallback, other=-1).to(
        tl.int64
    )
    prev_slot = tl.load(expanded_idx_mapping_ptr + prev, mask=fallback, other=-2).to(
        tl.int64
    )
    cur_lpos = tl.load(expanded_local_pos_ptr + idx, mask=fallback, other=-1).to(
        tl.int64
    )
    prev_lpos = tl.load(expanded_local_pos_ptr + prev, mask=fallback, other=-3).to(
        tl.int64
    )
    next_is_draft = fallback & (cur_slot == prev_slot) & (cur_lpos == prev_lpos + 1)

    draft = tl.load(draft_ids_ptr + idx, mask=next_is_draft, other=-1).to(tl.int64)
    in_vocab = next_is_draft & (draft >= 0) & (draft < vocab_size)
    prev_state = tl.load(row_states_ptr + prev, mask=in_vocab, other=0).to(tl.int64)
    safe_draft = tl.where(in_vocab, draft, 0)
    is_forbidden = tl.load(
        state_masks_ptr + prev_state * state_masks_stride + safe_draft,
        mask=in_vocab,
        other=0,
    ).to(tl.int32)
    invalidate = in_vocab & (is_forbidden != 0)

    out_val = tl.where(invalidate, val * 0 - 1, val)
    tl.store(out_ptr + idx, out_val, mask=in_out)


def warmup_script_guard_kernels(
    device: torch.device,
    *,
    lookback: int = _LOOKBACK_DEFAULT,
) -> None:
    """Compile all script-guard Triton kernel variants without GPU allocation.

    Runs once per CUDA device index so a first per-request opt-in after boot
    READY triggers zero Triton compilations.
    """
    if not HAS_TRITON or device.type != "cuda":
        return
    if os.environ.get("TRITON_INTERPRET") == "1":
        return
    if torch.cuda.is_current_stream_capturing():
        return

    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    if dev_idx in _WARMED_DEVICES:
        return

    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
    )

    with torch.cuda.device(dev_idx):
        i32_a = TritonWarmupTensor(torch.int32, aligned=True)
        i32_u = TritonWarmupTensor(torch.int32, aligned=False)
        i64_u = TritonWarmupTensor(torch.int64, aligned=False)
        u8_a = TritonWarmupTensor(torch.uint8, aligned=True)
        u8_u = TritonWarmupTensor(torch.uint8, aligned=False)
        f32_a = TritonWarmupTensor(torch.float32, aligned=True)
        bf16_a = TritonWarmupTensor(torch.bfloat16, aligned=True)
        f16_a = TritonWarmupTensor(torch.float16, aligned=True)

        for idx_t in (i32_u, i64_u):
            for use_content in (False, True):
                _guard_row_state_kernel.warmup(
                    idx_t,
                    i32_u,
                    i32_u,
                    i32_a,
                    u8_u,
                    i32_a,
                    64,
                    i32_a,
                    u8_a,
                    u8_a,
                    256,
                    u8_a,
                    i32_a,
                    i32_a,
                    2,
                    64,
                    256,
                    LOOKBACK=lookback,
                    USE_CONTENT=use_content,
                    num_warps=1,
                    grid=(1,),
                )

        for src_t in (bf16_a, f32_a, f16_a):
            _guard_mask_copy_kernel.warmup(
                src_t,
                256,
                f32_a,
                256,
                u8_a,
                i32_a,
                u8_a,
                256,
                i32_a,
                256,
                BLOCK_SIZE=_MASK_BLOCK_SIZE,
                num_warps=_MASK_NUM_WARPS,
                grid=(1, 1),
            )
            _guard_fixup_copy_kernel.warmup(
                src_t,
                256,
                f32_a,
                256,
                u8_a,
                i32_a,
                256,
                BLOCK_SIZE=_MASK_BLOCK_SIZE,
                num_warps=_FIXUP_NUM_WARPS,
                grid=(1,),
            )

        for logits_t in (f32_a, bf16_a):
            _guard_support_check_kernel.warmup(
                logits_t,
                256,
                u8_a,
                i32_a,
                u8_a,
                256,
                i32_a,
                256,
                BLOCK_SIZE=_MASK_BLOCK_SIZE,
                num_warps=_MASK_NUM_WARPS,
                grid=(1, 1),
            )
            _guard_mask_inplace_kernel.warmup(
                logits_t,
                256,
                u8_a,
                i32_a,
                u8_a,
                256,
                i32_a,
                256,
                BLOCK_SIZE=_MASK_BLOCK_SIZE,
                num_warps=_MASK_NUM_WARPS,
                grid=(1, 1),
            )

        for idx_t in (i32_u, i64_u):
            for verify_t in (i32_u, i64_u):
                _guard_invalidate_drafts_kernel.warmup(
                    verify_t,
                    verify_t,
                    i32_u,
                    u8_a,
                    i32_a,
                    i32_a,
                    u8_a,
                    256,
                    idx_t,
                    i32_u,
                    2,
                    2,
                    256,
                    BLOCK_SIZE=_DRAFT_BLOCK_SIZE,
                    num_warps=1,
                    grid=(1,),
                )

    _WARMED_DEVICES.add(dev_idx)


def run_guard_row_state(
    *,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    input_ids: torch.Tensor,
    mode_device: torch.Tensor,
    in_content_u8: torch.Tensor | None,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    preserve_u8: torch.Tensor,
    next_state: torch.Tensor,
    row_active_out: torch.Tensor,
    has_support_out: torch.Tensor,
    row_states_out: torch.Tensor,
    num_rows: int,
    vocab_size: int,
    lookback: int = _LOOKBACK_DEFAULT,
) -> None:
    """Compute per-row active flags, zero has_support, and UTF-8 DFA states."""
    if num_rows <= 0:
        return
    if expanded_local_pos.dtype != torch.int32:
        expanded_local_pos = expanded_local_pos.to(torch.int32)
    if input_ids.dtype != torch.int32:
        input_ids = input_ids.to(torch.int32)
    if all_token_ids.dtype != torch.int32:
        all_token_ids = all_token_ids.to(torch.int32)
    if total_len.dtype != torch.int32:
        total_len = total_len.to(torch.int32)
    if expanded_idx_mapping.dtype not in (torch.int32, torch.int64):
        expanded_idx_mapping = expanded_idx_mapping.to(torch.int64)

    use_content = in_content_u8 is not None
    content_ptr = in_content_u8 if in_content_u8 is not None else row_active_out
    max_model_len = int(all_token_ids.shape[1])

    _guard_row_state_kernel[(num_rows,)](
        expanded_idx_mapping,
        expanded_local_pos,
        input_ids,
        mode_device,
        content_ptr,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        preserve_u8,
        next_state,
        next_state.stride(0),
        row_active_out,
        has_support_out,
        row_states_out,
        num_rows,
        max_model_len,
        vocab_size,
        LOOKBACK=lookback,
        USE_CONTENT=use_content,
        num_warps=1,
    )


def run_guard_mask_copy_and_fixup(
    *,
    src_logits: torch.Tensor,
    dst_logits: torch.Tensor,
    row_active_u8: torch.Tensor,
    row_states: torch.Tensor,
    state_masks_u8: torch.Tensor,
    has_support: torch.Tensor,
) -> None:
    """Fused FP32 copy + mask application, followed by empty-support fixup."""
    num_rows, vocab_size = src_logits.shape
    if num_rows <= 0 or vocab_size <= 0:
        return
    num_blocks = triton.cdiv(vocab_size, _MASK_BLOCK_SIZE)
    _guard_mask_copy_kernel[(num_rows, num_blocks)](
        src_logits,
        src_logits.stride(0),
        dst_logits,
        dst_logits.stride(0),
        row_active_u8,
        row_states,
        state_masks_u8,
        state_masks_u8.stride(0),
        has_support,
        vocab_size,
        BLOCK_SIZE=_MASK_BLOCK_SIZE,
        num_warps=_MASK_NUM_WARPS,
    )
    _guard_fixup_copy_kernel[(num_rows,)](
        src_logits,
        src_logits.stride(0),
        dst_logits,
        dst_logits.stride(0),
        row_active_u8,
        has_support,
        vocab_size,
        BLOCK_SIZE=_MASK_BLOCK_SIZE,
        num_warps=_FIXUP_NUM_WARPS,
    )


def run_guard_mask_inplace(
    *,
    logits: torch.Tensor,
    row_active_u8: torch.Tensor,
    row_states: torch.Tensor,
    state_masks_u8: torch.Tensor,
    has_support: torch.Tensor,
) -> None:
    """Support-preserving in-place mask application on ``logits``."""
    num_rows, vocab_size = logits.shape
    if num_rows <= 0 or vocab_size <= 0:
        return
    num_blocks = triton.cdiv(vocab_size, _MASK_BLOCK_SIZE)
    _guard_support_check_kernel[(num_rows, num_blocks)](
        logits,
        logits.stride(0),
        row_active_u8,
        row_states,
        state_masks_u8,
        state_masks_u8.stride(0),
        has_support,
        vocab_size,
        BLOCK_SIZE=_MASK_BLOCK_SIZE,
        num_warps=_MASK_NUM_WARPS,
    )
    _guard_mask_inplace_kernel[(num_rows, num_blocks)](
        logits,
        logits.stride(0),
        row_active_u8,
        row_states,
        state_masks_u8,
        state_masks_u8.stride(0),
        has_support,
        vocab_size,
        BLOCK_SIZE=_MASK_BLOCK_SIZE,
        num_warps=_MASK_NUM_WARPS,
    )


def run_guard_invalidate_drafts(
    *,
    verify_draft_sampled: torch.Tensor,
    draft_ids: torch.Tensor,
    row_active_u8: torch.Tensor,
    has_support: torch.Tensor,
    row_states: torch.Tensor,
    state_masks_u8: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    num_rows: int,
    vocab_size: int,
) -> torch.Tensor:
    """Return a copy of ``verify_draft_sampled`` with fallback forbidden drafts set to -1."""
    n_out = int(verify_draft_sampled.shape[0])
    out = torch.empty_like(verify_draft_sampled)
    if n_out <= 0:
        return out
    if draft_ids.dtype != torch.int32:
        draft_ids = draft_ids.to(torch.int32)
    if expanded_local_pos.dtype != torch.int32:
        expanded_local_pos = expanded_local_pos.to(torch.int32)
    if expanded_idx_mapping.dtype not in (torch.int32, torch.int64):
        expanded_idx_mapping = expanded_idx_mapping.to(torch.int64)
    grid = (triton.cdiv(n_out, _DRAFT_BLOCK_SIZE),)
    _guard_invalidate_drafts_kernel[grid](
        out,
        verify_draft_sampled,
        draft_ids,
        row_active_u8,
        has_support,
        row_states,
        state_masks_u8,
        state_masks_u8.stride(0),
        expanded_idx_mapping,
        expanded_local_pos,
        n_out,
        num_rows,
        vocab_size,
        BLOCK_SIZE=_DRAFT_BLOCK_SIZE,
        num_warps=1,
    )
    return out
