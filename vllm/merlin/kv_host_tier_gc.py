# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""GC freeze for the host-RAM KV tier's long-lived tables.

``MERLIN_KV_TIER_GC_FREEZE=1`` (default off): the write-back walk calls
``gc.freeze()`` at two points, so the cyclic collector's full (generation 2)
passes stop rescanning the tier's long-lived objects (block tier state, unit
table rows, key maps, index nodes):

1. the first walk after the tier is mounted (the engine core froze its
   startup heap just before; this adds what the tier built since);
2. the first walk that finds the host pool full (the end of the warm-up fill,
   when the unit table and key maps reach their working size).

At the first point it also raises the gen-2 threshold (the number of gen-1
collections between full ones) from 10 to ``GEN2_THRESHOLD`` (1000): with
the heap frozen, full collections find almost nothing (INKSWARM24 repro: 30
objects over 50-70 full passes) yet each one still rescans every object
created since the freeze; freeze alone left ~35-50 of them at 150-250 ms
(measured: freeze + threshold 1000 gave 0 full collections,
p99 846 -> 463 ms). Young collections are unchanged.

Each point first runs one collection (full at the mount, right after the
engine core's own; the young generations at the fill, where a full pass cost
one 0.7 s pause in the repro) so no young garbage is frozen. Objects frozen
while live are still freed by reference counting when they die; only a
reference cycle among them would stay until ``gc.unfreeze()``. With two
freezes that is at most the requests in flight at those two moments, so the
freeze count is bounded on purpose (no periodic re-freeze).
"""

from __future__ import annotations

import gc
import time

from vllm.logger import init_logger

logger = init_logger(__name__)

GC_FREEZE_ENV = "MERLIN_KV_TIER_GC_FREEZE"
GEN2_THRESHOLD = 1000


def gc_freeze_on() -> bool:
    try:
        from vllm.merlin.envs import read_registered

        return bool(read_registered(GC_FREEZE_ENV))
    except Exception:
        return False


class TierGcFreeze:
    """The two freeze points of ``MERLIN_KV_TIER_GC_FREEZE`` (see module)."""

    __slots__ = ("mounted", "filled", "freezes", "frozen", "pause_s")

    def __init__(self) -> None:
        self.mounted = False
        self.filled = False
        self.freezes = 0
        self.frozen = 0
        self.pause_s = 0.0

    def _freeze(self, why: str, step: int, generation: int = 2) -> None:
        t0 = time.perf_counter()
        gc.collect(generation)
        gc.freeze()
        dt = time.perf_counter() - t0
        self.freezes += 1
        self.frozen = gc.get_freeze_count()
        self.pause_s += dt
        logger.info(
            "KV tier GC freeze (%s) at step %d: %d objects frozen, %.1f ms",
            why, step, self.frozen, dt * 1e3,
        )

    def on_walk(self, step: int, host_full: bool) -> None:
        if not self.mounted:
            self.mounted = True
            self._freeze("mount", step)
            t0, t1, _t2 = gc.get_threshold()
            gc.set_threshold(t0, t1, GEN2_THRESHOLD)
        if host_full and not self.filled:
            self.filled = True
            # Young generations only: a full pass here is one 0.7 s pause
            # in the CPU repro (everything allocated since the mount), and
            # full passes find ~nothing (see above).
            self._freeze("host-full", step, generation=1)
