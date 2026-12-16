# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Pipeline-parallel aux hidden-state slot layout for Qwen4 DFlash2.

Under `dflash_tap == "block_input"` (official Qwen4 DFlash2), each decoder
layer captures its own attention input (`layer_idx`), so a pipeline stage
holding layers `[start_layer, end_layer)` contributes the requested aux layers
in `[start_layer, end_layer)` (boundary index via `bisect_left`).

Under `dflash_tap == "streams_mean"` (Flash-Next DFlash2 and stock EAGLE3),
each layer captures its output (`layer_idx + 1`), so the stage contributes
`(start_layer, end_layer]` (boundary index via `bisect_right`).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right


def aux_boundary_index(
    aux_layers: tuple[int, ...],
    boundary: int,
    *,
    block_input: bool,
) -> int:
    """Count sorted aux layers owned by stages before `boundary`."""
    if block_input:
        return bisect_left(aux_layers, boundary)
    return bisect_right(aux_layers, boundary)


def stage_aux_slot_range(
    aux_layers: tuple[int, ...],
    start_layer: int,
    end_layer: int,
    *,
    world_size: int,
    is_first_rank: bool,
    is_last_rank: bool,
    block_input: bool,
) -> tuple[int, int]:
    """Return `(base, end)` aux slot indices for one pipeline stage.

    Slots `[0, base)` arrive from earlier stages; slots `[base, end)` are
    captured by this stage and forwarded to the next stage (empty on the last
    stage, which returns its local taps directly to the runner).
    """
    if world_size < 2:
        return 0, 0
    base = (
        0
        if is_first_rank
        else aux_boundary_index(aux_layers, start_layer, block_input=block_input)
    )
    end = (
        base
        if is_last_rank
        else aux_boundary_index(aux_layers, end_layer, block_input=block_input)
    )
    return base, end


def stage_aux_slot_keys(
    aux_layers: tuple[int, ...],
    start_layer: int,
    end_layer: int,
    *,
    world_size: int,
    is_first_rank: bool,
    is_last_rank: bool,
    block_input: bool,
    key_prefix: str = "aux_hidden_states_",
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(upstream_keys, local_keys)` for one pipeline stage."""
    base, end = stage_aux_slot_range(
        aux_layers,
        start_layer,
        end_layer,
        world_size=world_size,
        is_first_rank=is_first_rank,
        is_last_rank=is_last_rank,
        block_input=block_input,
    )
    return (
        tuple(f"{key_prefix}{i}" for i in range(base)),
        tuple(f"{key_prefix}{i}" for i in range(base, end)),
    )


def stage_aux_layer_indices(
    aux_layers: tuple[int, ...],
    start_layer: int,
    end_layer: int,
    *,
    is_first_rank: bool,
    block_input: bool,
) -> tuple[int, ...]:
    """Return the global aux layer indices a stage contributes in forward."""
    ordered = tuple(sorted(set(aux_layers)))
    if block_input:
        lo = bisect_left(ordered, start_layer)
        hi = bisect_left(ordered, end_layer)
        return ordered[lo:hi]
    lo = 0 if is_first_rank else bisect_right(ordered, start_layer)
    hi = bisect_right(ordered, end_layer)
    return ordered[lo:hi]
