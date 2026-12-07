# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Exact token comparisons over the last 4096 committed positions."""
from vllm.triton_utils import tl, triton


@triton.jit
def find_suffix(history, lengths, mapping, num_sampled, scratch,
                capacity: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    slot = tl.load(mapping).to(tl.int64)
    n = tl.load(lengths + tl.maximum(slot, 0), mask=slot >= 0, other=0)
    active = ((slot >= 0) & (tl.load(num_sampled) > 0)
              & (n >= 16 + K) & (n + K <= capacity))
    starts = tl.maximum(0, n - 4096) + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = active & (starts + 16 + K <= n)
    same = valid
    for j in tl.static_range(16):
        expected = tl.load(history + slot * capacity + n - 16 + j,
                           mask=active, other=-1)
        found = tl.load(history + slot * capacity + starts + j,
                        mask=valid, other=-2)
        same = same & (found == expected)
    best = tl.max(tl.where(same, starts, -1), 0)
    tl.store(scratch + tl.program_id(0), best)


@triton.jit
def finish_suffix(history, mapping, scratch, hit, out,
                  capacity: tl.constexpr, K: tl.constexpr):
    best = tl.max(tl.load(scratch + tl.arange(0, 16)), 0)
    slot = tl.load(mapping).to(tl.int64)
    tl.store(hit, best >= 0)
    for j in tl.static_range(K):
        token = tl.load(history + slot * capacity + best + 16 + j,
                        mask=best >= 0, other=-1)
        tl.store(out + j, token)
