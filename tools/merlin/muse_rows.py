# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer 1.5's rows for the graphics cards of the Qwen4-35B-A3B lane.

    python tools/merlin/muse_rows.py            # check that profiles/muse-glimmer.json holds the tested rows as made here
    python tools/merlin/muse_rows.py --write    # write them; every other row is made when the file is loaded (gpu_plan.py)
    python tools/merlin/muse_rows.py --table    # the pools, one line per row

Every pool is one formula from bytes per card:

    free on a card = its size - 0.5 GiB - its weights - 3.0 GiB (text; last of several stages 3.2)
                     - the image item (cards of the first stage)
    blocks         = the smallest free / block bytes over the pipeline stages
    pin            = blocks x the largest stage's block bytes

The block bytes and the blocks a request needs follow the engine's planner (tests/merlin_cpu/test_muse_rows.py runs the
planner on every row). The weights are an input: a Pack holds the bytes of its parts, and ROWS_PACK names the one the
rows are sized for. When the pack is chosen, add it to PACKS, set ROWS_PACK and run --write.

The other terms come from starts of 12-23 on RTX 3090 (TP2, TP4, TP2 x PP2; readings by nvidia-smi):

- 0.5 GiB: the driver keeps 451 MiB that nvidia-smi doesn't count as used, so 524 MiB of "room" are 73 MiB in truth.
- text, 3.0 GiB: all a card holds besides weights, KV and images: 2.36 GiB right after the start on two cards, up to
  2.83 GiB after ten minutes of up to 8 requests at once. The last of two stages held 3.14 GiB without such a load, 0.33
  of it already in the calculated weights; the last of several stages gets 0.2 GiB more.
- images, IMAGE_MIB: calculated from the code, not read. The scheduler encodes at most 4,096 image tokens in one step (16,384
  patches), one image of the largest size or several smaller ones, so the item doesn't grow with the images of a request.

The two add up because the allocator keeps what a step has used. When a card is full it gives the unused part back and tries
again; the pins leave room enough that it needn't. With LOADED_PACK every pin is lower than the largest the box
started with (READ_PINS).

Two RTX 3090 rows don't take the formula's pin but start from one that was read under load (LOADED_PINS: 8 texts, 8-MP images
beside them, drafter, 1M context). It was read with the pack before (LOADED_PACK, attention and lm_head in BF16), so a row's
pin is that reading plus the weight bytes the rows' pack saves (start_pin). It is a start value until this pack is read. With the
pack before the formula was 14 and 6 % too low. MiB per card, first stage:

                               text   images   weights   counted   read   too much   more room left   pin higher by
    two cards                  3,072   1,012    16,101    20,185   19,046    1,139         506             633
    TP2 x PP2                  3,072   1,012     7,355    11,439    9,936    1,503         654             849

What is counted too much on two cards: 483 for the growth of the text item, which doesn't come on top of the images (they share
what the allocator keeps); 172 of rounding up to 3.0 GiB and 100 that a start takes less now; 186 of the images (826 read); 198 of
the weights, the selector tables that have left the cards. A first stage without drafter and lm_head needs 478 less text
again. The formula stays as it is for every other card: nothing was read on them under this load."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
from pathlib import Path

import muse_speed

PROFILES = Path(__file__).resolve().parent / "profiles" / "muse-glimmer.json"
GIB = 1 << 30
HIDDEN_BY_DRIVER, TEXT, TEXT_LAST_STAGE = GIB // 2, 3 * GIB, GIB // 5
# MiB per card for the largest encoding, by cards per stage: what CUDA's allocator takes for the vision path from empty, plus
# its largest tensor, because a block the image before left in use can't serve again. Simulated over the tensors of the real
# forward; for the old position table that gives 1,192, and five starts on the box took 954 to 1,066. The largest
# parts are alive together: on one card the rotary's FP32 copies of q and k (192 + 192) and qkv (144), on two and four
# the MLP's input and output of its GELU (2 x 140, 2 x 70). Alive at once: 907, 563 and 423.
IMAGE_MIB = {1: 1570 + 280, 2: 872 + 140, 4: 540 + 70}
# A second figure per row (capacity.speed_switches), applied by muse_speed.graph_mib where a row turns them on: the graphs of
# the speed switches, calculated, per card.
SPEED_SWITCHES = int(1.6 * GIB)
# The largest pin that started with LOADED_PACK: under load; (4, 1) with 8-MP images one by one only.
READ_PINS = {(2, 1): 4_731_510_784, (4, 1): 12_222_173_184, (2, 2): 14_581_432_320}
# Read with LOADED_PACK (12-23, 8 texts and 8-MP images at once). Two cards: the pin itself held with 1,018 MiB of room
# (5,398,016,000 failed). TP2 x PP2: between two that held, 12,889,051,136 with 2,004 and 14,581,432,320 with 598 MiB.
LOADED_PINS = {"muse-glimmer-2x3090": 4_731_510_784, "muse-glimmer-quad-3090": 14_128_447_488}

# config.json of Muse-Glimmer-1.5-30B and its -assistant
LAYERS, HIDDEN, FFN, VOCAB, WINDOW = 52, 6656, 19968, 202048, 2048
KV_HEADS, HEAD, DRAFT_KV_HEADS, DRAFT_LAYERS = 2, 128, 8, 5
CHUNK, SPEC_K, SEQS, BLOCK = 2048, 15, 8, 16
CHECKPOINT_BYTES, DRAFTER_BYTES = 59_553_253_376, 5_540_000_000
TABLE_BYTES = VOCAB * HIDDEN * 2  # embedding (host RAM) and lm_head, each
ATTENTION_BYTES = HIDDEN * (3 * 32 * HEAD + 2 * KV_HEADS * HEAD) * 2  # q, gate, o, k, v of one layer, BF16
MLP_PARAMS = 3 * HIDDEN * FFN
MLP_BYTES = MLP_PARAMS // 2 + MLP_PARAMS // 128 * 2  # INT4, one BF16 scale per 128 weights
VISION_BYTES = CHECKPOINT_BYTES - 2 * TABLE_BYTES - LAYERS * (ATTENTION_BYTES + 2 * MLP_PARAMS)
# The tower's 50 layers (attention and MLP) are split over the cards; its patch embedding, adapter and projection are not.
VISION_SPLIT_BYTES = 50 * (4 * 1536 * 1536 + 2 * 1536 * 8960) * 2


@dataclasses.dataclass(frozen=True)
class Pack:
    """GPU weight bytes of a checkpoint's parts, over all cards (``vision_whole``: on each card). The embedding table is
    in host RAM."""

    text: str
    layer: int
    vision: int
    vision_whole: int
    lm_head: int
    drafter: int


def _int4(params: int) -> int:
    return params // 2 + params // 128 * 2  # one BF16 scale per 128 weights


def _w4(text: str, lm_head: int) -> Pack:
    """The packs with INT4 attention. The vision tower, the norms and the drafter stay BF16."""
    return Pack(text, _int4(ATTENTION_BYTES // 2) + MLP_BYTES, VISION_SPLIT_BYTES, VISION_BYTES - VISION_SPLIT_BYTES, lm_head,
                DRAFTER_BYTES)


PACKS = {
    "w4": _w4("INT4 layers and lm_head, vision and drafter BF16", _int4(TABLE_BYTES // 2)),
    "w4-h8": _w4("INT4 layers, INT8 lm_head, vision and drafter BF16", TABLE_BYTES // 2 + TABLE_BYTES // 256 * 2),
    "w4-h16": _w4("INT4 layers, lm_head, vision and drafter BF16", TABLE_BYTES),
    "int4-mlp-bf16": Pack("INT4 MLP, the rest BF16", ATTENTION_BYTES + MLP_BYTES, VISION_SPLIT_BYTES,
                           VISION_BYTES - VISION_SPLIT_BYTES, TABLE_BYTES, DRAFTER_BYTES),
}
ROWS_PACK, LOADED_PACK = PACKS["w4"], PACKS["int4-mlp-bf16"]

# (arch, cards, GB, P2P, TP, PP, -tp4 in the name): the card classes of the Qwen4-35B-A3B rows.
RTX3090 = {
    "muse-glimmer-2x3090": ("sm_86", 2, 24, "on", 2, 1),
    "muse-glimmer-quad-3090": ("sm_86", 4, 24, "on", 2, 2),  # first of its class, so the one that is picked
    "muse-glimmer-quad-3090-tp4": ("sm_86", 4, 24, "on", 4, 1),
}
READ = tuple(RTX3090)  # the box read the memory of these cards in this layout
_ONE = [("sm_86", 48), ("sm_89", 32), ("sm_89", 48), ("sm_80", 32), ("sm_80", 40), ("sm_80", 64), ("sm_80", 80)]
_TWO = [("sm_86", 20), ("sm_86", 24), ("sm_86", 48), ("sm_89", 20), ("sm_89", 24), ("sm_89", 32), ("sm_89", 48),
        ("sm_80", 24), ("sm_80", 32), ("sm_80", 40), ("sm_80", 64), ("sm_80", 80)]
_MORE = [("sm_86", 20), ("sm_86", 24), ("sm_86", 48), ("sm_89", 20), ("sm_89", 24), ("sm_89", 32), ("sm_89", 48),
         ("sm_80", 24), ("sm_80", 32), ("sm_80", 40), ("sm_80", 64), ("sm_80", 80)]
CLASSES = (
    [(a, 1, v, "any", 1, 1, False) for a, v in _ONE]
    + [(a, 2, v, "off" if (a, v) == ("sm_86", 24) else "any", 2, 1, False) for a, v in _TWO]  # with P2P: the read row
    + [(a, 3, v, "any", 1, 3, False) for a, v in _MORE]
    + [(a, 4, v, "off" if (a, v) == ("sm_86", 24) else "any", 2, 2, False) for a, v in _MORE]
    # Both four-card layouts, until a measurement decides which is the default.
    + [(a, 4, v, "any", 4, 1, True) for a, v in _MORE if (a, v) != ("sm_86", 24)]
    + [(a, 8, v, "any", 2, 4, False) for a, v in _MORE]
)
# Classes of that lane that can't hold this model: no room for the weights and 128K tokens.
TOO_SMALL: list[tuple[str, int, int]] = []


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def pages(tp: int, drafter: bool = True) -> tuple[int, int]:
    """(target tokens in one page, bytes of one layer's page), per card, all KV FP8. The engine makes every page as large
    as the largest one, the drafter's 16 tokens: a target page then holds 64 tokens (four cards: 32). Without the drafter
    a page is 16 target tokens."""
    target, draft = (max(heads // tp, 1) * HEAD * 2 * BLOCK for heads in (KV_HEADS, DRAFT_KV_HEADS))
    return (BLOCK * draft // target, draft) if drafter else (BLOCK, target)


SELECTOR_BYTES = 197 << 20  # the drafter's two selector tables, whole for every card of the last stage


# Host RAM a running server took, tables included, GiB (bench card, no clips, no RAM cache).
HOST_RAM_READ = {(2, 1): 20.4, (2, 2): 31.5}


def host_table_bytes(tp: int, pp: int, drafter: bool = True) -> int:
    """Host RAM of the embedding tables over all cards. With pipeline stages the drafter, on the last one, has its own copy
    of the target's table."""
    return TABLE_BYTES * (2 if drafter and pp > 1 else 1) + (tp * SELECTOR_BYTES if drafter else 0)


def block_bytes(partition: tuple[int, ...], tp: int, drafter: bool = True) -> list[int]:
    """Bytes of one KV block per card and stage. The engine deals the 13 full and 39 window layers into four groups of
    13; a block holds one group's pages on that stage, or the five drafter layers' on the last one if they are more."""
    window = [i for i in range(LAYERS) if i % 4 != 3]
    out, first = [], 0
    for count in partition:
        here = range(first, first + count)
        out.append(max([sum(i % 4 == 3 for i in here)] + [sum(i in here for i in window[g::3]) for g in range(3)]))
        first += count
    if drafter:
        out[-1] = max(out[-1], DRAFT_LAYERS)
    return [n * pages(tp, drafter)[1] for n in out]


DRAFTER_WHOLE_BYTES = 5 * HIDDEN * HIDDEN * 2  # the projection of its five target layers, whole on every card


def loaded_extra(tp: int) -> tuple[int, int]:
    """(target, drafter): bytes per card a start takes beyond the pack's own. Fitted to the readings on RTX 3090 (GiB per
    card): 12.64 and 15.72 without and with the drafter on two cards, 8.60 with it on four, 13.87 for the BF16 original."""
    return int((0.2 + 0.44 * (1 - 1 / tp)) * GIB), int(0.3 * GIB)


def weights(partition: tuple[int, ...], tp: int, pack: Pack = ROWS_PACK) -> list[int]:
    """GPU weight bytes per card and stage: the vision tower on the first stage, lm_head and drafter on the last."""
    out = [n * pack.layer for n in partition]
    out[0] += pack.vision
    out[-1] += pack.lm_head + pack.drafter - DRAFTER_WHOLE_BYTES
    target, drafter = loaded_extra(tp)
    out = [w // tp + target for w in out]
    out[0] += pack.vision_whole
    out[-1] += DRAFTER_WHOLE_BYTES + drafter
    return out


def request_blocks(tokens: int, tp: int, pp: int, drafter: bool = True, chunk: int = CHUNK, k: int = SPEC_K) -> int:
    """Blocks one request of ``tokens`` holds: full attention, three window groups, the drafter's window group."""
    page, steps, look = pages(tp, drafter)[0], pp + 1 if pp > 1 else 2, k + 1
    reach = WINDOW - 1 + steps * chunk
    window = cdiv(min(reach, tokens), page) + 1
    draft = min(cdiv(min(reach + look, tokens), BLOCK) + 1, (steps + 1) * (cdiv(WINDOW + k * steps + look, BLOCK) + 1))
    return cdiv(tokens, page) + 3 * window + (draft if drafter else 0)


def longest_request(blocks: int, tp: int, pp: int, drafter: bool = True, chunk: int = CHUNK, k: int = SPEC_K) -> int:
    """The most tokens one request can hold in a pool of ``blocks``, in whole pages (one block is the null block)."""
    page = pages(tp, drafter)[0]
    lo, hi = 0, blocks
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if request_blocks(mid * page, tp, pp, drafter, chunk, k) <= blocks - 1 else (lo, mid - 1)
    return lo * page


def restore_unit_rows(tp: int, drafter: bool = True, tokens: int = 1 << 18) -> int:
    """Host rows per card of one 262K restore unit of the KV RAM cache: the prefix in the full group and one window in
    each window group and the drafter's (kv_host_tier.min_tier_rows)."""
    page = pages(tp, drafter)[0]
    return cdiv(tokens, page) + 3 * cdiv(WINDOW - 1, page) + (cdiv(WINDOW - 1, BLOCK) if drafter else 0)


def size(vram: int, tp: int, partition: tuple[int, ...], pack: Pack = ROWS_PACK, more: int = 0) -> tuple[int, int] | None:
    """(blocks, pin bytes per card), or None when a stage has no room. ``more``: further bytes taken on every card."""
    free = [vram * GIB - HIDDEN_BY_DRIVER - TEXT - more - w for w in weights(partition, tp, pack)]
    free[0] -= IMAGE_MIB[tp] << 20
    free[-1] -= TEXT_LAST_STAGE if len(partition) > 1 else 0
    if min(free) <= 0:
        return None
    block = block_bytes(partition, tp)
    blocks = min(f // b for f, b in zip(free, block))
    return blocks, blocks * max(block)


def start_pin(pid: str, vram: int, tp: int, split: tuple[int, ...], pack: Pack) -> int:
    """The pin read under load, moved by the weight bytes ``pack`` saves against the pack it was read with; whole blocks."""
    if pack == LOADED_PACK:
        return LOADED_PINS[pid]
    saved = size(vram, tp, split, pack)[1] - size(vram, tp, split, LOADED_PACK)[1]
    block = max(block_bytes(split, tp))
    return (LOADED_PINS[pid] + saved) // block * block


# --swarm (serve.kv_tier_seqs), after the Qwen4-35B-A3B rows: 32 sessions on a pool that holds every one of them at the
# 44,885 tokens the thinnest of those rows has per session (2 x RTX 3090: 1,436,351 / 32), and a KV RAM cache with the
# 174,763 tokens per session of their four-card rows (12 GiB per rank for 24 sessions).
SWARM_SEQS, SWARM_POOL_TOKENS, SWARM_HOST_TOKENS = 32, 1_436_351 // 32, 174_763
SWARM_STEP_BYTES = (SWARM_SEQS - SEQS) * (SPEC_K + 1) * (2 << 20)  # 2 MiB per added verify row, the bound of those rows


# The rows whose --swarm test on the cards passed, with the KV RAM cache size per rank of that run. The launcher offers --swarm
# on these rows only. After a change run this file with --write.
SWARM_TESTED: dict[str, int] = {"muse-glimmer-quad-3090": 24}
# The KV pin of a row with --swarm, measured on the cards in bytes per card (rounded down to whole KV blocks). It is
# used in place of the calculated one, which has no room for the CUDA graphs of 32 sessions.
SWARM_PINS = {"muse-glimmer-quad-3090": 12_272_762_880}


def swarm(pin: int, tp: int, partition: tuple[int, ...]) -> dict | None:
    """The swarm block of a row with this pin, or None when the pool can't hold 32 sessions."""
    block = max(block_bytes(partition, tp))
    blocks = (pin - SWARM_STEP_BYTES) // block
    if blocks - 1 < SWARM_SEQS * request_blocks(SWARM_POOL_TOKENS, tp, len(partition)):
        return None
    host = SWARM_SEQS * restore_unit_rows(tp, tokens=SWARM_HOST_TOKENS) + 1
    return {
        "max_num_seqs": SWARM_SEQS, "min_gib_per_rank": cdiv(host * block, GIB), "kv_cache_memory": blocks * block,
        "status": "untested",
        "basis": (
            "Not offered yet. A calculated start value; the CUDA graphs for 32 sessions are not in it. "
            "Estimate, nothing measured (tools/merlin/muse_rows.py), after the Qwen4-35B-A3B swarm rows. The pin is the "
            f"row's less {SWARM_STEP_BYTES >> 20} MiB for the larger verify step, in whole KV blocks; it would hold {SWARM_SEQS} "
            f"sessions of {SWARM_POOL_TOKENS:,} tokens with their window and drafter pages. The KV RAM cache has room for "
            f"{SWARM_HOST_TOKENS:,} tokens per session."
        ),
    }


# The rows the release ran on their own cards; every other row is an untested estimate.
TESTED = frozenset({"muse-glimmer-2x3090", "muse-glimmer-quad-3090"})


def _splits(pp: int, longest: int, left: int = LAYERS):
    if pp == 1:
        if LAYERS // 13 <= left <= longest:
            yield (left,)
        return
    for n in range(LAYERS // 13, min(left - 1, longest) + 1):
        for rest in _splits(pp - 1, longest, left - n):
            yield (n, *rest)


@functools.lru_cache(maxsize=None)
def best_split(vram: int, tp: int, pp: int, pack: Pack = ROWS_PACK) -> tuple[int, ...]:
    """The split with the largest pool; of equal pools the one whose longest stage is shortest. The longest stage sets
    the step time, so it has at most two layers more than an even split (as in the Qwen4 rows)."""
    found = [(s[0], -max(p), p) for p in _splits(pp, cdiv(LAYERS, pp) + (2 if pp < 5 else 1)) if (s := size(vram, tp, p, pack))]
    return max(found)[2] if found else ()


def context_of(blocks: int, tp: int, pp: int) -> int | None:
    """The longest of 1M, 512K, 256K and 128K that one request can fill."""
    return next((n for n in (1 << 20, 1 << 19, 1 << 18, 1 << 17) if request_blocks(n, tp, pp) <= blocks - 1), None)


def row(arch: str, cards: int, vram: int, p2p: str, tp: int, pp: int, named: bool = False, pack: Pack = ROWS_PACK,
        pid: str = "", switches: dict[str, str] | None = None) -> dict | None:
    """``switches``: speed switches in place of the row's own (muse_speed.ROWS)."""
    split = best_split(vram, tp, pp, pack)
    got = size(vram, tp, split, pack) if split else None
    if got is None:
        return None
    blocks, pin = got
    loaded = pid in LOADED_PINS
    if loaded:
        pin = start_pin(pid, vram, tp, split, pack)
    read_pin = muse_speed.PINS.get(pid, 0) if switches is None else 0
    block = max(block_bytes(split, tp))
    if switches is None:
        switches = muse_speed.defaults(pid, arch, tp, pp, p2p == "on")
    graphs = muse_speed.graph_mib(switches)
    pin = (read_pin or pin - (graphs << 20)) // block * block
    blocks = pin // block
    length = context_of(blocks, tp, pp)
    if length is None:
        return None
    less = (size(vram, tp, split, pack, SPEED_SWITCHES) or (0, 0))
    look = SPEC_K + 1

    def fit(n):
        return (blocks - 1) // request_blocks(min(n + look, max(length, n)), tp, pp) if n <= length else 0

    layout = "TP" + str(tp) + (f" x PP{pp} ({','.join(map(str, split))})" if pp > 1 else "")
    name = f"muse-glimmer-{cards}x{vram}g-{arch.replace('_', '')}" + ("-nop2p" if p2p == "off" else "")
    context = {1 << 20: "1M", 1 << 19: "512K", 1 << 18: "256K", 1 << 17: "128K"}[length]
    read = pid in READ
    tested = pid in TESTED and bool(read_pin)
    out = {
        "id": pid or name + ("-tp4" if named else ""),
        "title": f"Muse Glimmer 1.5 30B: {cards} x {'RTX 3090 24 GB' if pid else f'{vram} GB {arch}'}, {layout}, FP8 KV, {context} ctx",
        "status": "tested" if tested else "untested",
        "auto_select": False,
        **({} if read else {"untested_label": "calculated, never run on these cards"}),
        "match": {"arch": [arch], "cards": cards, "vram_gib": vram, "p2p": p2p,
                  **({"tested_gpu_names": ["RTX 3090$"]} if tested else {})},  # not on another 24 GB card of the class
        "launcher": {"path": None},
        "env": {"MERLIN_PINNED_UVA_EXACT": "1"},
        "layout": {"tp": tp, "pp": pp, "ep": False, "partition": list(split) if pp > 1 else []},
        "serve": {
            "tensor_parallel": tp, "pipeline_parallel": pp, "block_size": BLOCK, "kv_cache_dtype": "fp8_e4m3",
            "kv_cache_memory": pin, "max_num_seqs": SEQS, "max_num_batched_tokens": CHUNK,
            "long_prefill_token_threshold": 512, "max_model_len": length, "default_spec": "dflash2",
            "spec_k": SPEC_K, "drafter": "meta-models/Muse-Glimmer-1.5-30B-assistant", "drafter_dtype": "bfloat16",
            "host_embed": True, "image_max_pixels": 8388608, "image_floor_mib": 524,
            **({"speed_switches": switches} if switches else {}),
        },
        "capacity": {
            "estimate": not tested, "engine_truth_pending": not tested, "kv_blocks": blocks,
            "pool_tokens": int(blocks / request_blocks(length, tp, pp) * length),
            "fit_131k": fit(1 << 17), "fit_262k": fit(1 << 18), "fit_1m": fit(1 << 20),
            # The calculated pool less the graphs of the speed switches; the pin of a calculated row that turns them on.
            "speed_switches": {"gib_per_card": 1.6, "kv_cache_memory": less[1], "max_model_len": context_of(less[0], tp, pp)},
            "basis": (
                "Read on these cards under load with this pack and the row's speed switches, "
                + ("after a start that compiles its kernels too: 730 MiB of room at the least." if cards == 4 else
                   "in a start that compiles, not only with a filled compile cache.") if read_pin else
                f"Start value until this pack is read under load. {LOADED_PINS[pid]:,} B were read on these cards on 12-23 with the pack "
                f"before (attention and lm_head BF16; 8 texts, 8-MP images beside them, drafter, 1M context); the {pin - LOADED_PINS[pid]:,} B "
                f"more are what this pack's weights save per card ({pack.text}). The speed switches' figure is calculated "
                "(tools/merlin/muse_rows.py)."
                if loaded else
                ("Estimate from the memory read on these cards with the pack before" if read else "Calculated for this hardware, nothing read on it")
                + " (tools/merlin/muse_rows.py): "
                f"{vram} GiB - 0.5 - {max(weights(split, tp, pack)) / GIB:.2f} GiB weights on the fullest card ({pack.text}, "
                f"embedding in host RAM) - {'3.0 GiB (last stage 3.2)' if pp > 1 else '3.0 GiB'} for text - {IMAGE_MIB[tp]} MiB for images on the first stage"
                f", in whole KV blocks. Weights and text are fitted to starts on RTX 3090, the images are calculated from the code."
            ) + ("" if read_pin or not graphs else f" {graphs} MiB less for the drafter's partial CUDA graphs."
                 if graphs == muse_speed.PARTIAL_DRAFT_MIB else  # no switch of the row has graphs of its own
                 f" {graphs} MiB less for the CUDA graphs and buffers of the row's speed switches."),
        },
        "evidence": ["Run on these cards for the 3.0.3.2 bench card (benchmarks/2026-12-24/)."] if tested else [],
        "notes": ["Tested on these cards."] if tested else ["Untested: no run with this pool. " + (
            "It follows a pin read under load on these cards with the pack before." if loaded else
            "It follows the memory read on these cards with the pack before." if read else "The pool is calculated, nothing was read on this hardware.")],
    }
    if gate := swarm(pin, tp, split):
        if pid in SWARM_TESTED:
            need = SWARM_TESTED[pid]
            gate.update(min_gib_per_rank=need, status="tested", kv_cache_memory=SWARM_PINS[pid] // block * block, basis=(
                f"Run on these cards with {SWARM_SEQS} sessions and {need * cards} GiB of KV RAM cache. The pin is measured on "
                "these cards, in whole KV blocks: lower than the row's, for the larger verify step and the CUDA graphs of "
                f"{SWARM_SEQS} sessions."))
        out["serve"]["kv_tier_seqs"] = gate
    return out


def rows(switches: dict[str, str] | None = None) -> list[dict]:
    made = [row(*c, pid=pid, switches=switches) for pid, c in RTX3090.items()] + [row(*c, switches=switches) for c in CLASSES]
    assert all(made)
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Muse Glimmer rows for every card class of the Qwen4-35B-A3B lane")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args(argv)
    if a.table:
        for r in rows():
            c, s = r["capacity"], r["serve"]
            print(f"{r['id']:38} {r['layout']['partition'] or '-'!s:18} pin {s['kv_cache_memory'] / GIB:6.2f} GiB "
                  f"pool {c['pool_tokens']:>11,} ctx {s['max_model_len']:>9,}")
        return 0
    text = PROFILES.read_text(encoding="utf-8")
    want = json.dumps({**json.loads(text), "profiles": [r for r in rows() if r["id"] in TESTED]}, indent=1, ensure_ascii=False) + "\n"
    if a.write:
        PROFILES.write_text(want, encoding="utf-8", newline="\n")
        return 0
    if text != want:
        print("profiles/muse-glimmer.json is not what tools/merlin/muse_rows.py makes; run it with --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
