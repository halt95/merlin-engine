# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Ampere ViT attention and image-phase evidence collection."""

from collections.abc import Mapping

IMAGE_PIXELS_FLOOR = 8_000_000
IMAGE_FREE_FLOOR = 524 * 1024**2


def vision_attention(q, k, v, **kwargs):
    """Packed noncausal BF16 attention; selected only by is_sm86_path()."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    return flash_attn_varlen_func(q, k, v, fa_version=2, **kwargs)


def check_image_phase(trace: Mapping) -> tuple[int, ...]:
    """Validate a completed image phase at the actual engine pool pin.

    The caller's recorder supplies per-rank minimum device-free bytes over the
    complete phase, including preprocessing, tower, and decoder prefill.
    Input dimensions alone cannot prove the processed 8 MP floor. Samples
    without a phase-wide minimum are insufficient evidence.
    """
    def integer(value, name):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
        return value

    tp = trace.get("tp")
    if type(tp) is not int or tp not in (2, 4):
        raise ValueError("image phase requires TP2 or TP4")
    if trace.get("complete") is not True or trace.get("phase") != "image":
        raise ValueError("a complete image phase is required")
    width = integer(trace.get("processed_width"), "processed_width")
    height = integer(trace.get("processed_height"), "processed_height")
    if width * height < IMAGE_PIXELS_FLOOR:
        raise ValueError("processed image is below the 8 MP floor")
    ranks = trace.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != tp:
        raise ValueError("one image-phase record per TP rank is required")
    minima = {}
    for row in ranks:
        rank = integer(row.get("rank"), "rank")
        if rank >= tp or rank in minima:
            raise ValueError("rank ids must be exactly 0..tp-1")
        pin = integer(row.get("pin_bytes"), "pin_bytes")
        before = integer(row.get("pool_bytes_before"), "pool_bytes_before")
        after = integer(row.get("pool_bytes_after"), "pool_bytes_after")
        if not pin or before != pin or after != pin:
            raise ValueError("the engine pool must remain at its measured pin")
        if row.get("minimum_scope") != "whole_image_phase":
            raise ValueError("a phase-wide minimum is required")
        free = integer(row.get("min_free_bytes"), "min_free_bytes")
        if free < IMAGE_FREE_FLOOR:
            raise ValueError(f"rank {rank}: image phase fell below 524 MiB")
        minima[rank] = free
    return tuple(minima[rank] for rank in range(tp))
