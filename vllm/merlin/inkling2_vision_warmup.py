# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling 2's picture kernels, compiled before serving for every picture size and every number of pictures.

The start encodes one picture of the largest size. Triton builds a kernel anew when an integer argument is 1 or a
multiple of 16, or when a pointer stops being aligned to 16 bytes, and the linears change their blocks with the number
of rows. An 8 MP picture of 62 x 82 patches compiled one while serving (2026-12-29).

Only ``Inkling2VisionEncoder.warm_rotary_kernel`` imports this file."""

import time
from bisect import bisect_left

from vllm.logger import init_logger

logger = init_logger(__name__)

# ``k_group_partials`` changes its blocks, or how it splits the columns, above these numbers of rows.
ROW_LIMITS = (16, 128, 256, 4095)


def row_class(rows: int) -> tuple:
    """Two row counts of one class give the linears the same kernels on RTX 30 and RTX 40 cards."""
    return rows == 1, rows % 16 == 0, bisect_left(ROW_LIMITS, rows)


def row_counts(merge: int = 4) -> dict[str, list[int]]:
    """One row count per class that pictures can give, for the three kinds of linears. S patches of the decoder, in one
    picture or in several of at least one each, are ``merge * S`` rows for the patch embedding, one more per picture
    in the layers, and S rows for the projector."""

    def pictures(rows):  # is there an S with merge * S + 1 <= rows <= merge * S + S?
        return -(-rows // (merge + 1)) <= (rows - 1) // merge

    reachable = {"patches": lambda n: n % merge == 0, "tokens": pictures, "merged": lambda n: True}
    result = {}
    for kind, can_be in reachable.items():
        first: dict[tuple, int] = {}
        # Above the last limit only "multiple of 16" still changes.
        for rows in range(1, ROW_LIMITS[-1] + 16 * merge + 1):
            if can_be(rows):
                first.setdefault(row_class(rows), rows)
        result[kind] = list(first.values())
    return result


def _kind(name: str) -> str:
    if name.endswith("patch_embedding"):
        return "patches"
    return "merged" if name.startswith("proj_") else "tokens"


def warm(encoder) -> int:
    """Compile only: nothing runs on the card, and the inputs have no memory (``meta``). The launching functions of
    serving are called with the encoder's own weights, so the kernels' arguments are serving's."""
    import torch

    from vllm.merlin.inkling2_sm86 import is_sm86_path
    from vllm.merlin.serving_jit_profiles import compile_only
    from vllm.models.inkling2.nvidia import vision
    from vllm.models.inkling2.nvidia.ops import linear as linear_ops
    from vllm.models.inkling2.nvidia.ops import vision as vision_ops

    if not is_sm86_path():  # newer cards take other kernels for large pictures
        return 0
    began, count, seen = time.perf_counter(), 0, set()
    rows_of = row_counts(encoder.merge_size**2)
    with compile_only(linear_ops, "_k_group_kernel", "_k_group_sum_kernel"):
        for name, module in encoder.named_modules():
            if not isinstance(module, vision._SM120Linear):
                continue
            kind, weight = _kind(name), module.weight
            shape = (kind, tuple(weight.shape), weight.dtype, module.bias is not None)
            if shape in seen:
                continue
            seen.add(shape)
            for rows in rows_of[kind]:
                module(torch.empty((rows, weight.shape[1]), dtype=weight.dtype, device="meta"))
                count += 1
    # The table of pixel offsets starts behind five numbers per token: aligned only if the number of pictures in the
    # step is a multiple of four.
    side = encoder.patch_size * encoder.merge_size
    pixels = torch.empty((1, side, side, 3), dtype=torch.bfloat16, device="meta")
    offsets = torch.empty(8, dtype=torch.int32, device="meta")
    with compile_only(vision_ops, "_gather_patches_kernel"):
        for start in (0, 1):
            vision_ops.gather_patches(
                pixels, offsets[start : start + 4], encoder.patch_size,
                vision._CLIP_MEAN, vision._PROCESSOR_CLIP_STD, vision._CLIP_STD,
            )
            count += 1
    logger.info(
        "Inkling: kernels for every picture size compiled before READY: %d cases, %.1f s.",
        count, time.perf_counter() - began,
    )
    return count
