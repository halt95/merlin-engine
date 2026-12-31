# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Draft from CUDA graphs that end before the four-card draft head.

A FULL draft graph with the head inside can't replay in a split step: stage 0
has posted round trips that the graph never makes. So the graph holds the
drafter's body only and hands its hidden states over in fixed buffers. The
exchange, the sampling and the input update run after each replay, on the
real request count.

``DraftBodyGraph`` is the shared part (NemoChonk always uses it).
``BodyGraphDraftHead`` is the Flash-Next / Swift1.5 MTP head with
MERLIN_FOUR_CARD_DRAFT_GRAPHS=1.
"""

import torch

from vllm.logger import init_logger
from vllm.merlin import four_card_draft_head as four
from vllm.merlin.four_card_draft_head_plan import SPLIT_CAP
from vllm.merlin.stand_down import stand_down

logger = init_logger(__name__)

GRAPHS_KNOB = "MERLIN_FOUR_CARD_DRAFT_GRAPHS"
# First pass count that is logged; every later line comes at twice the count.
_LOG_FIRST = 64


class DraftBodyGraph:
    """Hand-over between a captured drafter body and the head after it."""

    body_graph = True

    def alloc_body(self, rows: int, feedback_size: int | None = None) -> None:
        # Distinct output norm and feedback states must survive graph replay.
        # The feedback can be wider: Flash-Next keeps hc_count hidden streams.
        self.sample_buf = self.hidden_buf.new_empty((rows, self.hidden_size))
        self.feedback_buf = self.hidden_buf.new_empty(
            (rows, feedback_size or self.hidden_size)
        )

    def stage_body(self, sample, feedback=None):
        n = sample.shape[0]
        # A capture size above the buffers would write past them inside a graph.
        if n > self.sample_buf.shape[0] or n > self.feedback_buf.shape[0]:
            raise RuntimeError(
                f"draft body capture of {n} rows exceeds the "
                f"{self.sample_buf.shape[0]}-row sample/feedback buffers"
            )
        self.sample_buf[:n].copy_(sample)
        if feedback is not None:
            self.feedback_buf[:n].copy_(feedback[:n])

    def finish_replay(self, n, steps=None):
        # n is the real batch count, never the padded capture size.
        spec = self.speculator
        tokens = self.sample_draft(
            self.sample_buf[:n], spec.sample_src_positions[:n], spec.idx_mapping[:n],
            spec.temperature, spec.seeds, spec.current_draft_step, spec.draft_logits,
        )
        if steps is None:
            spec.draft_tokens[:n, 0] = tokens
            return

        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
            update_draft_inputs,
        )

        update_draft_inputs(
            tokens, spec.current_draft_step, self.feedback_buf[:n], spec.draft_tokens,
            spec.hidden_states, spec.input_buffers, spec.sample_src_positions,
            n, spec.max_model_len_gpu, steps,
            advance_draft_positions=spec.advance_draft_positions,
        )


class BodyGraphDraftHead(DraftBodyGraph, four.FourCardDraftHead):
    """The MTP split head with the drafter's body in the FULL draft graphs.

    Graphs above SPLIT_CAP requests never serve a split step, so they keep the
    local head and the sampling inside, as without the switch.
    """

    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self._reset_passes()

    def _reset_passes(self) -> None:
        # What ran, counted from arm() on.
        self.passes = dict.fromkeys(
            ("prefill graph", "decode graph", "prefill eager", "decode eager"), 0
        )
        self._next_log = _LOG_FIRST
        self._step_pass = 0
        self._replaying = False
        self._graph_ends_at_head = False
        self._captured = self._armed = self._noted_eager = False

    def bind_body(self, speculator) -> None:
        """Last stage, after the head is attached and before any capture."""
        self.alloc_body(SPLIT_CAP, speculator.hidden_states.shape[1])
        self.speculator = speculator
        self.sample_draft = speculator.sample_draft

    def arm(self) -> None:
        """Graph capture is over: say what it made and count passes from here.

        The kernel warm-up before the capture runs real split steps, always
        without graphs. Noted and counted, they would use up the one-time note
        below and leave start-up passes in the counters.
        """
        self._armed = True
        if self._captured:
            logger.info(
                "%s=1: FULL draft graphs up to %d requests end before the four-card "
                "draft head", GRAPHS_KNOB, SPLIT_CAP,
            )

    def begin_step(self, num_reqs, num_spec_tokens, real_step):
        self._step_pass = 0
        return super().begin_step(num_reqs, num_spec_tokens, real_step)

    def graph_desc(self, desc, graph_spec_tokens=None):
        # The descriptor of the pass (prefill) or passes (decode) that follow.
        self._graph_ends_at_head = (
            desc.num_reqs is not None and desc.num_reqs <= SPLIT_CAP
        )
        if self._graph_ends_at_head:
            return desc
        # Head inside the graph: a split step must run it eagerly.
        return super().graph_desc(desc, graph_spec_tokens)

    def capture_body(self, sample, feedback=None):
        if not four._capturing() or sample.shape[0] > SPLIT_CAP:
            return False
        self.stage_body(sample, feedback)
        self._captured = True
        return True

    def finish_replay(self, n, steps=None):
        if not self._graph_ends_at_head:
            return  # the graph has sampled
        self._replaying = True
        try:
            super().finish_replay(n, steps)
        finally:
            self._replaying = False

    def last_stage_logits(self, *args):
        """Every split draft pass goes through here exactly once: count it."""
        if self._armed:
            self._count_pass()
        return super().last_stage_logits(*args)

    def _count_pass(self) -> None:
        kind = "decode " if self._step_pass else "prefill "
        if self._step_pass and not self._replaying and not self._noted_eager:
            self._noted_eager = True
            logger.info("%s=1: no FULL graph for a draft decode pass of %d "
                        "requests; it runs eagerly. Logged once.",
                        GRAPHS_KNOB, self.serving_num_reqs)
        self.passes[kind + ("graph" if self._replaying else "eager")] += 1
        self._step_pass += 1
        total = sum(self.passes.values())
        if total >= self._next_log:
            self._next_log = 2 * total
            logger.info("%s: split draft passes so far: %s", GRAPHS_KNOB, self.passes)


def arm(runner) -> None:
    """The worker's start-up, after the graph capture (or without one)."""
    head = getattr(runner, "four_card_head", None)
    if isinstance(head, BodyGraphDraftHead):
        head.arm()


def requested() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_FOUR_CARD_DRAFT_GRAPHS)


def head_class(vllm_config):
    """The MTP / DFlash2 head class for this engine (NemoChonk has its own)."""
    if not requested():
        return four.FourCardDraftHead
    if four._dflash_topk_config(vllm_config.speculative_config) is not None:
        note_ignored(
            "DFlash2's draft graphs always end before the head", "the same as without it"
        )
        return four.FourCardDraftHead
    return BodyGraphDraftHead


def note_ignored(reason: str, instead: str) -> None:
    if requested():
        stand_down(logger, GRAPHS_KNOB, reason, instead)
