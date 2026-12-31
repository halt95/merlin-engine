# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Settings for the cards that are there, calculated from a family's facts (gpu_facts.py): layout, KV pool, context.

    KV pool per card = card x usable share - what the fullest card holds besides KV, in whole KV blocks, never above a reading

Muse Glimmer starts from it: its registry file holds the tested profiles, ``fill`` adds the calculated ones when the file is loaded,
and ``row_of`` makes the profile of any other memory size or number of cards. The other families only compare for now."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import re

import gpu_facts as F
import muse_rows as M

CONTEXTS = (1 << 20, 1 << 19, 1 << 18, 1 << 17, 1 << 16)


@dataclasses.dataclass(frozen=True)
class Plan:
    tp: int
    pp: int
    split: tuple[int, ...]
    pool: int  # KV bytes per card
    blocks: int  # MiB where the block size isn't recorded
    context: int
    seats: int


@functools.lru_cache(maxsize=None)
def _splits(layers: int, pp: int) -> tuple[tuple[int, ...], ...]:
    """Every split whose stages differ from an even one by at most two layers."""
    even = layers // pp
    return tuple((*s, layers - sum(s)) for s in itertools.product(range(even - 2, even + 3), repeat=pp - 1)
                 if even - 2 <= layers - sum(s) <= even + 2)


def pool(f: F.Facts, gib: float, tp: int, pp: int, split: tuple[int, ...], seats: int, few: bool = False,
         cls: int | None = None) -> tuple[int, int] | None:
    """(KV bytes per card, blocks), or None when the model doesn't fit. The stage with room for the fewest blocks decides."""
    taken = f.taken(tp, pp, split, seats, gib, few)
    if taken is None:
        return None
    size = f.block(tp, split)
    blocks = min(int((gib * f.usable - t) * F.GIB) // b for t, b in zip(taken, size * len(taken) if len(size) == 1 else size))
    blocks = min(blocks, int(f.read.get((tp, pp, cls or round(gib)), gib) * F.GIB) // max(size))
    return (blocks * max(size), blocks) if blocks > 0 else None


def plan(family: str, cards: int, gib: float, p2p: bool, seats: int | None = None, layout: tuple[int, int] | None = None,
         split: tuple[int, ...] | None = None, cls: int | None = None) -> Plan | None:
    """The settings of ``family`` on ``cards`` cards of ``gib`` GiB, or None when it doesn't fit. ``layout`` and ``split``: only this one."""
    f = F.FACTS[family]
    layouts = (layout,) if layout else (not p2p and f.no_p2p.get(cards)) or f.layouts.get(cards, ())
    for (tp, pp), few in itertools.product(layouts, (False, True) if f.few else (False,)):
        most, longest = f.few(tp, pp) if few else (f.seats, f.context)
        n = seats or most
        got = [(size, -max(s), s) for s in ([split] if split else _splits(f.layers, pp)) if (size := pool(f, gib, tp, pp, s, n, few, cls))]
        if not got:
            continue
        (size, blocks), _, best = max(got, key=lambda x: (x[0][1], x[1]))
        context = next((c for c in CONTEXTS if f.least <= c <= longest and (f.request(c, tp, best) or blocks) < blocks), None)
        if context is None:
            continue
        return Plan(tp, pp, best, size, blocks, context, n)
    return None


# ---- Muse Glimmer: the profiles the launcher starts ----------------------------------------------------------------------

_NAMED = re.compile(r"muse-glimmer-([1-8])x(\d+)g-sm(\d+)(-nop2p)?(-tp4)?")
_LAYOUT = {1: (1, 1), 2: (2, 1), 3: (1, 3), 4: (2, 2), 5: (1, 5), 6: (2, 3), 7: (1, 7), 8: (2, 4)}


@functools.lru_cache(maxsize=None)
def _muse(arch: str, cards: int, gib: int, p2p: str, tp4: bool) -> dict | None:
    return M.row(arch, cards, gib, p2p, *((4, 1) if tp4 else _LAYOUT[cards]), tp4)


def fill(stored: list[dict]) -> list[dict]:
    """Muse's profiles in their usual order: a stored one as it is written, every other one calculated."""
    kept = {p["id"]: p for p in stored}
    made = [kept.pop(r["id"], r) for r in M.rows()]
    return made + list(kept.values())


def with_cards(reg: dict, cards: list[tuple[str | None, int]], counts: bool = True, name: str | None = None) -> dict:
    """``reg`` with a calculated profile for ``cards`` (generation, GB) nobody listed, and the one called ``name``. ``counts`` False:
    only for a memory size without any profile, so an odd number of listed cards keeps the listed profile it starts with today."""
    if reg.get("model") != "muse-glimmer":
        return reg
    have = {(a, p["match"]["vram_gib"], p["match"]["cards"]) for p in reg["profiles"] for a in p["match"]["arch"]}
    sizes, more = {h[:2] for h in have}, []
    for card in dict.fromkeys(cards):
        n = min(cards.count(card), 8)
        for k in [] if card[0] is None else range(1, n + 1) if card not in sizes else [n] if counts else []:
            if (*card, k) not in have and (p := row_of(f"muse-glimmer-{k}x{card[1]}g-{card[0].replace('_', '')}")):
                more.append(p)
    if name and name not in {p["id"] for p in reg["profiles"] + more} and (p := row_of(name)):
        more.append(p)
    return {**reg, "profiles": reg["profiles"] + more} if more else reg


def row_of(pid: str) -> dict | None:
    """The profile a name like muse-glimmer-2x16g-sm89 stands for, or None: no such name, or the model doesn't fit."""
    if not (m := _NAMED.fullmatch(pid)) or (m[5] and m[1] != "4") or m[3] not in ("80", "86", "89"):
        return None
    return _muse(f"sm_{m[3]}", int(m[1]), int(m[2]), "off" if m[4] else "any", bool(m[5]))
