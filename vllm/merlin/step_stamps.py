# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Step timestamps on every rank without a profiler (``MERLIN_STEP_STAMPS=N``).

A profiler adds about 3 ms of host work to an 11 ms decode step, so it cannot say
whether the GPUs wait for the host in normal serving. This probe can. At six points
of a serving step it notes the host clock and records one CUDA event on the main
stream: before and after the forward is launched, before and after the drafter,
after lookup drafting, and at the end of ``sample_tokens``.

Nothing is read back while requests run. When the engine has been idle, at the first
step of the next request or at shutdown, each rank writes one JSON line for the run
of steps before it to ``<tempdir>/merlin-step-stamps-rank<r>-<pid>.ndjson``. GPU
times are converted to the host's monotonic clock, which all ranks on a machine
share, by one synchronised event before and one after the run. N is the number of
steps kept per run (at most ``MAX_STEPS``); later steps are only counted.

How to read it: work between two points was fully submitted at the host time of the
second point. If the GPU reached the first point later than that, it cannot have
waited for the host in between; otherwise it waited at most the difference, and it
may not have waited at all. ``tools/merlin/step_stamps_report.py`` does this for a
pair of ranks.

Off (0, the default) every call returns at once. Only the last pipeline stage of a
generating model samples, which is where a step ends, so no other stage or model
records anything.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

logger = init_logger(__name__)

POINTS = (
    "forward_start",
    "forward_end",
    "draft_start",
    "draft_end",
    "lookup_end",
    "step_end",
)
FORWARD_START, FORWARD_END, DRAFT_START, DRAFT_END, LOOKUP_END, STEP_END = range(6)
MAX_STEPS = 5000
IDLE_NS = 250_000_000
_ANCHOR_TRIES = 5


def _new_event() -> Any:
    return torch.Event(enable_timing=True)


class _Step:
    __slots__ = ("seq", "tokens", "reqs", "full_graph", "lookup", "host", "events")

    def __init__(self, seq: int, tokens: int, reqs: int, full_graph: bool) -> None:
        self.seq = seq
        self.tokens = tokens
        self.reqs = reqs
        self.full_graph = full_graph
        self.lookup: bool | None = None
        self.host: list[int | None] = [None] * len(POINTS)
        self.events: list[Any] = [None] * len(POINTS)


class StepStamps:
    """One rank's recorder. Only the worker's main thread uses it."""

    def __init__(self, limit: int, rank: int, path: str) -> None:
        self.limit = limit
        self.rank = rank
        self.path = path
        self._seq = 0  # serving steps begun: the same number on every rank
        self._open: _Step | None = None
        self._steps: list[_Step] = []
        self._skipped = 0
        self._pool: list[Any] = []
        self._start: tuple[int, Any, int] | None = None
        self._tail_ns = 0
        self._tail: Any = None  # the event at the end of the newest step
        self._spare: Any = None  # that event for steps past the limit

    def begin(self, tokens: int, reqs: int, full_graph: bool) -> None:
        self._seq += 1
        self._open = None
        if (
            self._steps
            and time.monotonic_ns() - self._tail_ns > IDLE_NS
            and self._tail.query()
        ):
            self.write()
        if len(self._steps) >= self.limit:
            self._skipped += 1
            return
        if self._start is None:
            # Waits for the GPU, so once per run, also when a step never reaches its end.
            self._start = self._anchor()
        self._open = _Step(self._seq, tokens, reqs, full_graph)
        self.mark(FORWARD_START)

    def mark(self, point: int, lookup: bool | None = None) -> None:
        step = self._open
        now = time.monotonic_ns()
        if step is None:
            if point == STEP_END and self._skipped:
                # Past the limit: only the idle test needs to know where the end is.
                if self._spare is None:
                    self._spare = _new_event()
                self._spare.record()
                self._tail_ns, self._tail = now, self._spare
            return
        event = step.events[point] = self._event()
        event.record()
        step.host[point] = now
        if lookup is not None:
            step.lookup = lookup
        if point == STEP_END:
            self._steps.append(step)
            self._open = None
            self._tail_ns, self._tail = now, event

    def _event(self) -> Any:
        return self._pool.pop() if self._pool else _new_event()

    def _anchor(self) -> tuple[int, Any, int]:
        """(host ns, event, width ns): the event completed within that width."""
        best: tuple[int, Any, int] | None = None
        with gpu_sync_allowed():
            for attempt in range(_ANCHOR_TRIES + 1):
                event = _new_event()
                before = time.monotonic_ns()
                event.record()
                event.synchronize()
                after = time.monotonic_ns()
                # The first one waits for the work queued before it.
                if attempt and (best is None or after - before < best[2]):
                    best = ((before + after) // 2, event, after - before)
        assert best is not None
        return best

    def write(self) -> None:
        """Wait for the last step, convert the run's GPU times and write its line."""
        steps, self._steps = self._steps, []
        skipped, self._skipped = self._skipped, 0
        self._open = None
        if not steps:
            return
        assert self._start is not None
        base, first, width0 = self._start
        self._start = None
        end, last, width1 = self._anchor()
        span = first.elapsed_time(last) * 1e6
        # Host and GPU clocks drift apart by some microseconds per second.
        rate = (end - base) / span if span > 0 else 1.0

        def gpu_us(event: Any) -> float:
            return round(first.elapsed_time(event) * 1e3 * rate, 1)

        line = {
            "rank": self.rank,
            "mono_ns": base,
            "unix": round(time.time() - (time.monotonic_ns() - base) / 1e9, 6),
            "anchor_us": [round(width0 / 1e3, 1), round(width1 / 1e3, 1)],
            "skipped": skipped,
            "points": POINTS,
            "columns": ["seq", "tokens", "reqs", "full_graph", "lookup", "host", "gpu"],
            "steps": [
                [
                    s.seq,
                    s.tokens,
                    s.reqs,
                    int(s.full_graph),
                    None if s.lookup is None else int(s.lookup),
                    [None if h is None else round((h - base) / 1e3, 1) for h in s.host],
                    [None if e is None else gpu_us(e) for e in s.events],
                ]
                for s in steps
            ],
        }
        with open(self.path, "a", encoding="utf-8") as out:
            out.write(json.dumps(line) + "\n")
        for s in steps:
            self._pool.extend(e for e in s.events if e is not None)
        logger.info(
            "MERLIN_STEP_STAMPS: rank %d wrote %d steps (%d more not kept) to %s",
            self.rank,
            len(steps),
            skipped,
            self.path,
        )


_active: StepStamps | None = None


def _guarded(call: str, *args: Any) -> None:
    """A probe must not fail a step: on an error it says so and switches off."""
    global _active
    if _active is None:
        return
    try:
        getattr(_active, call)(*args)
    except (RuntimeError, OSError) as error:
        _active = None
        logger.warning("MERLIN_STEP_STAMPS is off from here on: %s", error)


def arm(device: torch.device, samples: bool) -> None:
    """Called once by the model runner, before any step. ``samples``: whether this rank
    ends its steps in ``sample_tokens`` (the last pipeline stage of a generating model)."""
    global _active
    _active = None
    limit = min(int(envs.MERLIN_STEP_STAMPS), MAX_STEPS)
    if limit <= 0:
        return
    if device.type != "cuda":
        stand_down(
            logger, "MERLIN_STEP_STAMPS", f"no CUDA events on {device.type}", "no stamps"
        )
        return
    if not samples:
        stand_down(
            logger, "MERLIN_STEP_STAMPS", "this rank samples no tokens", "no stamps from it"
        )
        return
    dist = torch.distributed
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    path = os.path.join(
        tempfile.gettempdir(), f"merlin-step-stamps-rank{rank}-{os.getpid()}.ndjson"
    )
    _active = StepStamps(limit, rank, path)
    logger.info(
        "MERLIN_STEP_STAMPS: rank %d keeps up to %d steps per run and writes them "
        "to %s when the engine has been idle",
        rank,
        limit,
        path,
    )


def begin(tokens: int, reqs: int, full_graph: bool) -> None:
    """A serving step is about to launch its forward."""
    if _active is not None:
        _guarded("begin", tokens, reqs, full_graph)


def mark(point: int, lookup: bool | None = None) -> None:
    if _active is not None:
        _guarded("mark", point, lookup)


def close() -> None:
    """Shutdown: write the last run."""
    if _active is not None:
        _guarded("write")
