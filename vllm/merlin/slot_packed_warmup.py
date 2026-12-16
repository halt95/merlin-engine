# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup block ids for slot-packed (side-cache layout) ring groups.

A ring id is ``pool_block_id * slots_per_block + slot`` (``RingSlotPool``), so
the warmups' ordinary pool ids, handed to every group alike, would alias: ring
id 5 with 4 slots is slot 1 of pool block 1, a block another group holds, and
ring ids 1-3 are slots of the null pool block. A packed group's ids are instead
its pool id x slots, slot 0: the same pool id the other groups received for that
call, so each ring owns its own pool block (plainserve-1212).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def slot_packed_warmup_allocator(
    kv_cache_config: Any, alloc: Callable[[int], list[int]]
) -> Callable[[int], list[int]]:
    """`alloc` with each slot-packed group's ids mapped to slot 0 of its pool
    block. Every call site asks for one count per group, groups in order, so
    call ``k`` is group ``k % G`` (as ``split_warmup_allocator``). Returns
    `alloc` itself when no group is packed."""
    groups = kv_cache_config.kv_cache_groups
    slots = [group.slots_per_block for group in groups]
    if not groups or all(s <= 1 for s in slots):
        return alloc
    calls = [0]

    def alloc_packed(num_blocks: int) -> list[int]:
        group_slots = slots[calls[0] % len(slots)]
        calls[0] += 1
        ids = alloc(num_blocks)
        if group_slots > 1:
            return [pool_id * group_slots for pool_id in ids]
        return ids

    return alloc_packed
