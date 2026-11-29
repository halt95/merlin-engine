# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Direct Inkling Marlin launch table; no native rebuild.

MERLIN_INKLING2_MARLIN_CFG is inline JSON, e.g.
{"nvfp4":{"gate_up":{"1":[128,64,2]},"down":{"2-8":[64,128,2]}}}
Format -> projection -> original token-count bucket -> [K tile, N tile, CTAs/SM].
Missing/null leaves native auto selection intact. Read a saved table with
export MERLIN_INKLING2_MARLIN_CFG="$(cat inkling-marlin.json)" before startup.
Restart after changing it: AOT compilation and CUDA capture freeze the choice.
Only install entries that passed the byte comparison on the target card.
"""
import json
from functools import lru_cache

TILES = ((128, 128), (64, 128), (128, 64))
BLOCKS = (1, 2, 3, 4)
BUCKETS = ("1", "2-8", ">8")


def bucket(tokens):
    if tokens < 1:
        raise ValueError("Marlin requires a positive original token count")
    return "1" if tokens == 1 else "2-8" if tokens <= 8 else ">8"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate Marlin table key: {key}")
        result[key] = value
    return result


def _keys(value, allowed):
    if not isinstance(value, dict) or not value.keys() <= set(allowed):
        raise ValueError(f"Expected a JSON object with keys from {allowed}")


@lru_cache(maxsize=32)
def parse_table(raw):
    table = json.loads(raw, object_pairs_hook=_unique) if raw and raw.strip() else {}
    _keys(table, ("nvfp4", "mxfp8"))
    for projections in table.values():
        _keys(projections, ("gate_up", "down"))
        for buckets in projections.values():
            _keys(buckets, BUCKETS)
            for value in buckets.values():
                if value is None:
                    continue
                if (not isinstance(value, list) or len(value) != 3
                        or any(type(x) is not int for x in value)
                        or tuple(value[:2]) not in TILES or value[2] not in BLOCKS):
                    raise ValueError("Expected compiled [thread_k, thread_n, blocks_per_sm]")
    return table


def launch_kwargs(table, nvfp4, projection, tokens, n, k):
    if projection not in (0, 1):
        raise ValueError("Expected projection 0 (gate/up) or 1 (down)")
    value = table.get("nvfp4" if nvfp4 else "mxfp8", {}).get(
        "gate_up" if projection == 0 else "down", {}
    ).get(bucket(tokens))
    if value is None:
        return {}
    tk, tn, blocks = value
    if k % tk or n % tn:
        raise ValueError(f"Marlin tile {value} does not divide N={n}, K={k}")
    # Native ops.cu validates shared-memory fit and compiled kernel availability.
    return dict(thread_k=tk, thread_n=tn, blocks_per_sm=blocks)
