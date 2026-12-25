# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""DFly head batching: two full-vocabulary head reads per DFly query instead of three.

A K=3 DFly query reads the whole BF16 vocabulary head three times, one row
each, because draft j is corrected with draft j-1. Each read is bound by the
head's memory traffic, so extra rows on a read are nearly free (the verify read
carries four rows for the cost of one). With
``MERLIN_HY4_DFLY_HEAD_BATCH=1`` a single-request greedy query does:

- read A, two rows: the corrected row of draft 1, and the uncorrected hidden
  state of slot 2. It yields draft 1 and ``CANDIDATES`` candidate ids for
  draft 2;
- read B, ``1 + CANDIDATES`` rows: the row of draft 2 corrected with the real
  draft 1, and the row of draft 3 corrected with each candidate. It yields
  draft 2, and draft 3 whenever draft 2 is one of the candidates (a hit);
- on a miss only, read C: the stock third read, corrected with the real
  draft 2.

Every draft token is still the argmax of the full BF16 head over the whole
vocabulary on a hidden state corrected with the real previous draft: the same
proposal the stock query makes. Every hidden correction runs with the stock
row count (one call per candidate), because its projections are not
row-invariant on the GPU; only the vocabulary head sees more rows (2 and 4
instead of 1), and the head is row-invariant there (one-card check,
2026-11-25: head 0 mismatches, correction 756,803). The target verifies every
draft as before; emitted tokens do not depend on this word.

Cost of the decision: the host reads the miss flag after the query (one device
read per step), then runs read C eagerly on a miss. Hits and misses are counted
and logged, which is the lever's read-back.

Scope: K=3 (query width 4), one request, greedy drafts (no draft-logit cache)
and no acceptance estimator. Anything else runs the stock query. Refused with
MERLIN_HY4_ACCEPT_LOG and MERLIN_HY4_DFLY_LOOKUP.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down

logger = init_logger(__name__)

WORD = "MERLIN_HY4_DFLY_HEAD_BATCH"
WIDTH = 4
CANDIDATES = 3
LOG_EVERY = 512


def requested() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(WORD))


def check_supported() -> None:
    from vllm.merlin.envs import read_registered

    for other in ("MERLIN_HY4_ACCEPT_LOG", "MERLIN_HY4_DFLY_LOOKUP"):
        if read_registered(other):
            raise ValueError(f"{WORD} conflicts with {other}")


def run_dfly_query_batched(
    model: Any,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    target_hidden: torch.Tensor,
    active: torch.Tensor,
    draft_tokens: torch.Tensor,
    miss: torch.Tensor,
    tail_hidden: torch.Tensor,
    candidates: int = CANDIDATES,
) -> torch.Tensor:
    """``run_dfly_query`` for width 4 with reads A and B.

    Writes drafts 1 and 2, and draft 3 where draft 2 was a candidate; sets
    ``miss[:batch]`` for the active rows that still need read C and keeps their
    slot-3 hidden state in ``tail_hidden`` for ``finish_missed``.
    """
    batch = active.shape[0]
    embeddings = model.embed_input_ids(input_ids)
    embeddings[::WIDTH] = model.fuse(embeddings[::WIDTH], target_hidden)
    hidden = model(input_ids=input_ids, positions=positions, inputs_embeds=embeddings)
    hidden = hidden.view(batch, WIDTH, -1)
    anchor = input_ids.view(batch, WIDTH)[:, 0].long()

    first = model.apply_hidden_correction(hidden[:, 1], anchor)
    ids_a = model.get_top_k_tokens(torch.cat((first, hidden[:, 2])), candidates)
    draft_1 = ids_a[:batch, 0]
    guesses = ids_a[batch:]  # [batch, candidates]

    second = model.apply_hidden_correction(hidden[:, 2], draft_1)
    # One correction call per candidate, each with the stock row count: the
    # correction projections are not row-invariant on the GPU (one-card check
    # 2026-11-25), the vocabulary head is. Only head rows are batched.
    third = [
        model.apply_hidden_correction(hidden[:, 3], guesses[:, index])
        for index in range(candidates)
    ]
    ids_b = model.get_top_tokens(torch.cat((second, *third)))
    draft_2 = ids_b[:batch]
    draft_3_by_guess = ids_b[batch:].view(candidates, batch).transpose(0, 1)

    same = guesses == draft_2[:, None]
    hit = same.any(dim=-1)
    pick = same.to(torch.int64).argmax(dim=-1, keepdim=True)
    draft_3 = draft_3_by_guess.gather(1, pick).squeeze(1)

    draft_tokens[:batch, 0] = torch.where(active, draft_1, -1)
    draft_tokens[:batch, 1] = torch.where(active, draft_2, -1)
    draft_tokens[:batch, 2] = torch.where(active & hit, draft_3, -1)
    miss[:batch] = active & ~hit
    tail_hidden[:batch].copy_(hidden[:, 3])
    return draft_tokens[:batch]


def finish_missed(
    model: Any,
    draft_tokens: torch.Tensor,
    miss: torch.Tensor,
    tail_hidden: torch.Tensor,
    batch: int,
) -> None:
    """Read C, the stock third read, for the rows ``miss`` marks."""
    previous = draft_tokens[:batch, 1].clamp_min(0)
    corrected = model.apply_hidden_correction(tail_hidden[:batch], previous)
    draft_3 = model.get_top_tokens(corrected)
    draft_tokens[:batch, 2] = torch.where(
        miss[:batch], draft_3, draft_tokens[:batch, 2]
    )


class HeadBatch:
    """Per-speculator state: the two persistent buffers and the hit counters."""

    def __init__(self, tail_hidden: torch.Tensor, max_reqs: int):
        self.tail_hidden = tail_hidden
        self.miss = torch.zeros(max_reqs, dtype=torch.bool, device=tail_hidden.device)
        self.steps = 0
        self.hits = 0

    def eligible(self, speculator: Any, batch: int) -> bool:
        return (
            batch == 1
            and not getattr(speculator, "use_logit_correction", False)
            and speculator.draft_logits is None
            and speculator.acceptance_estimator is None
        )

    def run(self, model, input_ids, positions, target_hidden, active, draft_tokens):
        return run_dfly_query_batched(
            model,
            input_ids,
            positions,
            target_hidden,
            active,
            draft_tokens,
            self.miss,
            self.tail_hidden,
        )

    def finish(self, model: Any, draft_tokens: torch.Tensor, batch: int) -> bool:
        """After the query ran (eagerly or from its graph): the host decision.
        Returns True on a hit (no third read)."""
        missed = bool(self.miss[:batch].any())  # the one device read per step
        if missed:
            finish_missed(model, draft_tokens, self.miss, self.tail_hidden, batch)
        self.steps += 1
        self.hits += not missed
        if self.steps % LOG_EVERY == 0:
            logger.info(
                "HY4 DFly head batch (%s=1): queries=%d two-read hits=%d (%.4f), "
                "third reads=%d, candidates=%d",
                WORD,
                self.steps,
                self.hits,
                self.hits / self.steps,
                self.steps - self.hits,
                CANDIDATES,
            )
        return not missed


def make(speculator: Any) -> HeadBatch | None:
    """The speculator's head-batch state, or None when the word is off, on
    DFly2.1 (which already batches all K base head reads into one), or when
    the 4.0 query is not K=3."""
    if not requested():
        return None
    check_supported()
    # Stand down by drafter type BEFORE checking query width: K=4 on DFly2.1
    # (sample_from_anchor=True) has 4 query rows and would otherwise pass the
    # WIDTH==4 check by accident.
    if getattr(speculator, "use_logit_correction", False):
        stand_down(
            logger,
            WORD,
            "DFly2.1 logit correction already batches all K base head reads into one",
            "the single batched head read",
        )
        return None
    if speculator.num_query_per_req != WIDTH:
        stand_down(
            logger,
            WORD,
            f"it needs K={WIDTH - 1}, this server drafts "
            f"K={speculator.num_query_per_req - 1}",
            "one read per draft token",
        )
        return None
    logger.info(
        "HY4 DFly head batch on (%s=1): reads A (2 rows) and B (%d rows); a "
        "third read only on a miss",
        WORD,
        1 + CANDIDATES,
    )
    return HeadBatch(
        torch.zeros_like(speculator.target_hidden_states), speculator.max_num_reqs
    )
