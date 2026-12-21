# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""PP decode microbatch trace (``VLLM_MERLIN_PP_DECODE_TRACE=N``).

With PP and async scheduling a request decodes every ``pp_size`` scheduler steps,
so the running decodes form ``pp_size`` microbatches that keep the split their
prefills happened to give them. 8 decodes that all started on one step parity
run as ``[8, 0]``: one full batch every other step, an empty step between, and
the pipeline stages run one after the other. ``[4, 4]`` keeps both stages busy.
Nothing else in the engine says which one a run got, so this module logs it.

Every N scheduler steps one line goes to the log::

    PP decode trace: t=1766070123.45 steps=101-108 stagger=2 decode_rows=[4,4,4,4,4,4,4,4] other_rows=[0,0,0,0,0,0,0,0] tokens=[16,16,...] parity_rows=[16,16]

``decode_rows`` is each step's count of requests that were already decoding when
the step was scheduled (an empty step is 0), ``other_rows`` the rest of the
step's rows (prefill chunks, including a request's final chunk), ``tokens`` the
step's scheduled tokens and ``parity_rows`` the decode rows summed per
``step % stagger``: ``[16, 0]`` is the serial split, ``[8, 8]`` the balanced
one. ``t`` is ``time.time()`` at the line, for matching a client's window.
Off (the default) the scheduler holds no tracer; it pays one attribute check per step.
"""

import time
from typing import Any

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

LINE_PREFIX = "PP decode trace:"


class PPDecodeTrace:
    def __init__(self, every: int, stagger: int) -> None:
        self.every = every
        self.stagger = max(1, stagger)
        self._steps: list[int] = []
        self._decode: list[int] = []
        self._other: list[int] = []
        self._tokens: list[int] = []

    def record(
        self, current_step: int, num_decode_rows: int, scheduler_output: Any
    ) -> None:
        """One scheduler step (an empty one too): ``num_decode_rows`` is the count
        of decode rows the scheduler counted while building it."""
        self._steps.append(current_step)
        self._decode.append(num_decode_rows)
        self._other.append(
            max(0, len(scheduler_output.num_scheduled_tokens) - num_decode_rows)
        )
        self._tokens.append(scheduler_output.total_num_scheduled_tokens)
        if len(self._steps) >= self.every:
            self.flush()

    def flush(self) -> None:
        if not self._steps:
            return
        parity = [0] * self.stagger
        for step, rows in zip(self._steps, self._decode):
            parity[step % self.stagger] += rows
        logger.info(
            "%s t=%.2f steps=%d-%d stagger=%d decode_rows=%s other_rows=%s "
            "tokens=%s parity_rows=%s",
            LINE_PREFIX,
            time.time(),
            self._steps[0],
            self._steps[-1],
            self.stagger,
            _compact(self._decode),
            _compact(self._other),
            _compact(self._tokens),
            _compact(parity),
        )
        self._steps, self._decode, self._other, self._tokens = [], [], [], []


def _compact(values: list[int]) -> str:
    return "[" + ",".join(str(v) for v in values) + "]"


def create(stagger: int) -> "PPDecodeTrace | None":
    """The tracer for ``VLLM_MERLIN_PP_DECODE_TRACE=N`` (N > 0), else None. Only
    a scheduler with a PP decode cadence (``stagger`` > 1) has microbatches."""
    every = envs.VLLM_MERLIN_PP_DECODE_TRACE
    if not every or stagger <= 1:
        return None
    logger.info("%s every %d steps (decode stagger %d)", LINE_PREFIX, every, stagger)
    return PPDecodeTrace(every, stagger)


def observe(scheduler, scheduler_output) -> None:
    """The scheduler's per-step hook (AsyncScheduler._update_after_schedule): the
    tracer is created on the first step (None when the knob is off or there is no
    decode cadence) and kept on the scheduler as ``_pp_decode_trace``."""
    tracer = scheduler.__dict__.get("_pp_decode_trace", False)
    if tracer is False:
        tracer = scheduler._pp_decode_trace = create(scheduler.decode_stagger)
    if tracer is not None:
        tracer.record(
            scheduler.current_step, scheduler.pp_decode_rows_scheduled, scheduler_output
        )


def parse_line(line: str) -> dict[str, Any] | None:
    """A trace line's fields (None for any other line), for the benchmark harness and
    the tests: t, steps (first, last), stagger and the four lists."""
    at = line.find(LINE_PREFIX)
    if at < 0:
        return None
    fields: dict[str, Any] = {}
    for word in line[at + len(LINE_PREFIX) :].split():
        key, eq, value = word.partition("=")
        if not eq:
            continue
        if value.startswith("["):
            fields[key] = [int(x) for x in value.strip("[]").split(",") if x != ""]
        elif key == "steps":
            first, _, last = value.partition("-")
            fields[key] = (int(first), int(last))
        elif key == "t":
            fields[key] = float(value)
        else:
            try:
                fields[key] = int(value)
            except ValueError:
                fields[key] = value
    return fields if "decode_rows" in fields else None
