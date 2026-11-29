# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Next-input predictor for the first PP stage, and its live probe.

At one stream the first pipeline stage of the Hy4 Flash quad row is idle while
the last stage verifies and drafts. If it knew the next four-row verify input
it could compute it in that time. This module holds the predictor a lookahead
would use and a probe that measures, on a live row, how often the predictor is
exactly right. It runs no speculative pass and writes no cache.

Predictor (the rule of an offline replay that found 52 exact hits in 585 greedy
D4K rounds): take the current input ``[anchor, d1, d2, d3]`` at positions
``p..p+3``; in the last ``WINDOW`` committed tokens (everything up to and
including the anchor) find the rightmost earlier place where those four ids
occur with four more committed ids after them; the guess for the next input is
those four ids. It is a hit only when the next input is exactly the guess at
positions ``p+4..p+7`` (so every draft was accepted and the bonus and the three
fresh drafts all match).

``MERLIN_HY4_PP0_LOOK_PROBE=1`` (strict 0/1, default off): the first stage
predicts on every single-request four-row decode step, compares with the next
real input on the GPU and counts steps, attempts, full accepts, exact hits and
block-boundary skips. Tokens are untouched. It adds a handful of small eager
kernels per step and one host read of the counters every ``LOG_EVERY`` steps,
so it is for untimed diagnostic runs only; with the word off nothing here runs.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

WORD = "MERLIN_HY4_PP0_LOOK_PROBE"
WINDOW = 4096
ROWS = 4
LOG_EVERY = 256
COUNTERS = ("steps", "pairs", "attempts", "full_accepts", "hits", "boundary_skips")


def requested() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(WORD))


def predict_next_input(
    history: torch.Tensor,
    anchor_position: torch.Tensor,
    current: torch.Tensor,
    window: int = WINDOW,
    row: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(guess [ROWS], found [])`` for one request, with no host read.

    ``history``: token ids by position, 1-D for one request or the 2-D
    ``[requests, positions]`` table with ``row`` naming the request; entries
    below ``anchor_position`` are committed (later ones are ignored).
    ``anchor_position``: 0-d position ``p`` of ``current[0]``.
    ``current``: the ``ROWS`` ids of this step's input at ``p..p+ROWS-1``.
    """
    device = current.device
    p = anchor_position.to(device=device, dtype=torch.int64).reshape(())
    cur = current[:ROWS].to(torch.int64)
    # Committed tokens at positions p-window+1 .. p, right-aligned: slot j is
    # position p - window + 1 + j; the last slot is the anchor itself.
    slots = torch.arange(window, device=device)
    positions = p - (window - 1) + slots
    valid = positions >= 0
    index = positions.clamp(0, history.shape[-1] - 1)
    if row is None:
        stored = history[index]
    else:  # one request of the [requests, positions] table, WINDOW elements read
        stored = history[row.to(torch.int64).expand_as(index), index]
    stored = stored.to(device=device, dtype=torch.int64)
    stored = torch.where(positions == p, cur[0], stored)
    stored = torch.where(valid, stored, -1)
    # A start s matches when slots s..s+3 hold the current ids and slots
    # s+4..s+7 are committed too: s <= window - 2 * ROWS.
    starts = window - 2 * ROWS + 1
    match = valid[:starts]
    for offset in range(ROWS):
        match = match & (stored[offset : offset + starts] == cur[offset])
    index = torch.arange(starts, device=device)
    best = torch.where(match, index, -1).max()
    found = best >= 0
    take = best.clamp_min(0) + ROWS + torch.arange(ROWS, device=device)
    guess = torch.where(found, stored[take], -1)
    return guess, found


class LookProbe:
    """Counters of one first-stage worker; everything stays on the device."""

    def __init__(self, block_size: int):
        self.block_size = int(block_size)
        self.counts: torch.Tensor | None = None
        self.guess: torch.Tensor | None = None
        self.found: torch.Tensor | None = None
        self.position: torch.Tensor | None = None
        self.armed = False
        self.steps = 0

    def reset(self) -> None:
        """A step the probe does not cover breaks the pair of adjacent steps."""
        self.armed = False

    def observe(
        self,
        history: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
        row: torch.Tensor | None = None,
    ) -> None:
        """One covered step: score the stored guess, then store a new one."""
        device = input_ids.device
        if self.counts is None:
            self.counts = torch.zeros(len(COUNTERS), dtype=torch.int64, device=device)
        # Copies: both are views of the runner's persistent input buffers, which
        # the next step overwrites in place. A kept view of the position made
        # every step compare the new position with itself (test run 2026-11-25:
        # full_accepts=0 in 3,055 pairs).
        actual = input_ids[:ROWS].to(torch.int64, copy=True)
        p = positions[0].to(torch.int64, copy=True)
        one = torch.ones((), dtype=torch.int64, device=device)
        self.counts[0] += one
        if self.armed:
            full = p == self.position + ROWS
            hit = self.found & full & (self.guess == actual).all()
            self.counts[1] += one
            self.counts[2] += self.found.to(torch.int64)
            self.counts[3] += full.to(torch.int64)
            self.counts[4] += hit.to(torch.int64)
        # The lookahead rows p+4..p+7 must lie in the KV block of p+3.
        last = p + ROWS - 1
        crosses = (last + ROWS) // self.block_size != last // self.block_size
        self.counts[5] += crosses.to(torch.int64)
        self.guess, self.found = predict_next_input(history, p, actual, row=row)
        self.position = p
        self.armed = True
        self.steps += 1
        if self.steps % LOG_EVERY == 0:
            self.log()

    def snapshot(self) -> dict[str, int]:
        values = [0] * len(COUNTERS) if self.counts is None else self.counts.tolist()
        return dict(zip(COUNTERS, values))

    def log(self) -> None:
        c = self.snapshot()  # the one host read, every LOG_EVERY covered steps
        pairs = max(c["pairs"], 1)
        logger.info(
            "HY4 look probe (untimed diagnostic runs only, %s=1): steps=%d pairs=%d "
            "attempts=%d full_accepts=%d exact_hits=%d (%.4f of pairs) "
            "boundary_skips=%d block=%d",
            WORD,
            c["steps"],
            c["pairs"],
            c["attempts"],
            c["full_accepts"],
            c["hits"],
            c["hits"] / pairs,
            c["boundary_skips"],
            self.block_size,
        )


def covered(input_batch: Any) -> bool:
    """A single-request decode step of exactly ``ROWS`` rows (c1, K=3)."""
    return (
        input_batch.num_reqs == 1
        and input_batch.num_tokens == ROWS
        and not input_batch.has_prefill
    )


def observe_step(probe: LookProbe, input_batch: Any, req_states: Any) -> bool:
    """Feed one step to the probe; False (and the pair is broken) if not covered."""
    if not covered(input_batch) or input_batch.input_ids is None:
        probe.reset()
        return False
    history = req_states.all_token_ids.gpu
    probe.observe(
        history,
        input_batch.positions,
        input_batch.input_ids,
        row=input_batch.idx_mapping[0],
    )
    return True


_STATE_CLS: dict[type, type] = {}


def probe_model_state_cls(base: type) -> type:
    """``base`` with the probe fed at the end of ``prepare_inputs`` on the
    first PP stage. Other stages, and every stage with the word off, run
    ``base`` unchanged."""
    cls = _STATE_CLS.get(base)
    if cls is None:

        class Hy4LookProbeModelState(base):  # type: ignore[misc, valid-type]
            _look_probe = None

            def prepare_inputs(self, input_batch, req_states):
                model_inputs = super().prepare_inputs(input_batch, req_states)
                probe = self._look_probe
                if probe is None:
                    from vllm.distributed import get_pp_group

                    if not get_pp_group().is_first_rank:
                        self._look_probe = probe = False
                    else:
                        block = self.vllm_config.cache_config.block_size
                        self._look_probe = probe = LookProbe(block)
                        logger.info(
                            "HY4 look probe armed on the first PP stage "
                            "(untimed diagnostic runs only, %s=1)",
                            WORD,
                        )
                if probe is not False:
                    observe_step(probe, input_batch, req_states)
                return model_inputs

        cls = _STATE_CLS[base] = Hy4LookProbeModelState
    return cls
