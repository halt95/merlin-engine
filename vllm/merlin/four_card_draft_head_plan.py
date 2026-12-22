# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Pure TP2xPP2 exchange plan; M=1 must not pad."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

KNOB = "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD"

# Largest batch (requests per step) that uses the four-card split; larger
# batches keep the two-card projection. Each pass returns rows x 62,080
# BF16 logits (124,160 B per request) over the cross-pair link.
# The cap must also be a CUDA graph capture size (check_ladder).
SPLIT_CAP = 8
TOPK_SPLIT_CAP = 8
TOPK_DET_MAX_ROWS = 32


@dataclass(frozen=True)
class StepPlan:
    """What one step exchanges: ``passes`` round trips of ``rows`` rows."""

    rows: int
    passes: int


@dataclass(frozen=True)
class TopKStepPlan:
    """Row counts exchanged per top-k draft head pass within one step."""

    pass_rows: tuple[int, ...]


def split_ladder(capture_sizes: Iterable[int]) -> tuple[int, ...]:
    """Batch sizes (requests) that pad to themselves under the split."""
    return tuple(sorted({int(s) for s in capture_sizes if 0 < int(s) <= SPLIT_CAP}))


def uniform_graph_requests(
    capture_sizes: Iterable[int], query_len: int, max_num_reqs: int
) -> tuple[int, ...]:
    """Request counts of the uniform FULL graphs the draft managers capture."""
    sizes = [int(s) for s in capture_sizes if int(s) > 0]
    if not sizes:
        return ()
    largest = max(sizes)
    out = set()
    for s in sizes:
        tokens = -(-s // query_len) * query_len
        reqs = tokens // query_len
        if tokens > largest or reqs > max_num_reqs:
            continue
        out.add(reqs)
    return tuple(sorted(out))


def check_ladder(
    capture_sizes: Iterable[int], num_spec_tokens: int, max_num_reqs: int
) -> tuple[int, ...]:
    """The ladder, or ValueError if a FULL draft graph could pad differently."""
    sizes = list(capture_sizes)
    ladder = split_ladder(sizes)
    if 1 not in ladder:
        raise ValueError(f"{KNOB}=1 needs 1 in the ladder: M=1 must not pad.")
    if SPLIT_CAP not in ladder:
        raise ValueError(
            f"{KNOB}=1 needs {SPLIT_CAP} among the CUDA graph capture sizes "
            f"(got {sorted(set(sizes))})."
        )
    if max_num_reqs < SPLIT_CAP:
        raise ValueError(
            f"{KNOB}=1 needs --max-num-seqs >= {SPLIT_CAP} (got {max_num_reqs})."
        )
    for query_len, what in (
        (num_spec_tokens + 1, "draft prefill"),
        (1, "draft decode"),
    ):
        below = tuple(
            r
            for r in uniform_graph_requests(sizes, query_len, max_num_reqs)
            if r <= SPLIT_CAP
        )
        if below != ladder:
            raise ValueError(
                f"{KNOB}=1: the {what} graphs at or below {SPLIT_CAP} requests "
                f"have sizes {below}, not the split ladder {ladder}; a replay "
                "could pad to a size the other stage does not expect."
            )
    return ladder


def check_request_ladder(
    prefill_reqs: Iterable[int], decode_reqs: Iterable[int], max_num_reqs: int
) -> tuple[int, ...]:
    """The ladder from the request counts of the FULL draft graphs the draft
    managers capture (vLLM 0.35 keys them by requests, not by the token
    capture list), or ValueError if a replay could pad differently.

    ``prefill_reqs``: the draft prefill graphs (query length K + 1);
    ``decode_reqs``: the one-token draft decode graphs. The ladder is the
    prefill graphs at or below ``SPLIT_CAP``; the decode graphs there must be
    the same sizes, so every pass of a step pads to the same rows."""
    ladder = tuple(sorted({int(r) for r in prefill_reqs if 0 < int(r) <= SPLIT_CAP}))
    if 1 not in ladder:
        raise ValueError(f"{KNOB}=1 needs 1 in the ladder: M=1 must not pad.")
    if SPLIT_CAP not in ladder:
        raise ValueError(
            f"{KNOB}=1 needs a draft prefill CUDA graph of {SPLIT_CAP} requests "
            f"(got {ladder})."
        )
    if max_num_reqs < SPLIT_CAP:
        raise ValueError(
            f"{KNOB}=1 needs --max-num-seqs >= {SPLIT_CAP} (got {max_num_reqs})."
        )
    below = tuple(sorted({int(r) for r in decode_reqs if 0 < int(r) <= SPLIT_CAP}))
    if below != ladder:
        raise ValueError(
            f"{KNOB}=1: the draft decode graphs at or below {SPLIT_CAP} requests "
            f"have sizes {below}, not the split ladder {ladder}; a replay "
            "could pad to a size the other stage does not expect."
        )
    return ladder


def pad_rows(num_reqs: int, ladder: tuple[int, ...]) -> int | None:
    """Rows exchanged for ``num_reqs`` requests; None above the cap."""
    for size in ladder:
        if size >= num_reqs:
            return size
    return None


def plan_step(
    num_reqs: int, num_spec_tokens: int, ladder: tuple[int, ...]
) -> StepPlan | None:
    """The exchanges of one step, from scheduler-output values only."""
    if num_spec_tokens < 1 or num_reqs < 1:
        return None
    rows = pad_rows(num_reqs, ladder)
    if rows is None:
        return None
    return StepPlan(rows=rows, passes=num_spec_tokens)


def plan_topk_step(
    num_reqs: int,
    num_spec_tokens: int,
    pass_multipliers: tuple[int, ...],
) -> TopKStepPlan | None:
    """Per-pass row counts for top-k vocabulary exchange (unpadded rows)."""
    if (
        num_spec_tokens < 1
        or num_reqs < 1
        or num_reqs > TOPK_SPLIT_CAP
        or not pass_multipliers
    ):
        return None
    return TopKStepPlan(pass_rows=tuple(num_reqs * m for m in pass_multipliers))


@dataclass(frozen=True)
class VocabSplit:
    """Row ranges of one TP rank's half of the head, split in two quarters."""

    per_partition: int
    quarter: int
    local_start: int
    local_end: int
    peer_global_start: int
    peer_global_end: int


def vocab_split(
    vocab_size: int,
    tp_size: int,
    tp_rank: int,
    allowed_tp: tuple[int, ...] = (2,),
) -> VocabSplit:
    """Quarter ranges for an unpadded vocabulary sharded over ``tp_size``."""
    if tp_size not in allowed_tp or not (0 <= tp_rank < tp_size):
        allowed = ", ".join(str(t) for t in allowed_tp)
        raise ValueError(
            f"{KNOB}=1 requires TP in ({allowed}) with rank in [0, tp_size)."
        )
    if vocab_size % tp_size:
        raise ValueError(
            f"{KNOB}=1 needs the vocabulary ({vocab_size}) to shard evenly over "
            f"TP {tp_size}."
        )
    per = vocab_size // tp_size
    if per % 2:
        raise ValueError(
            f"{KNOB}=1 needs an even number of head rows per rank (got {per})."
        )
    quarter = per // 2
    start = tp_rank * per
    return VocabSplit(
        per_partition=per,
        quarter=quarter,
        local_start=0,
        local_end=quarter,
        peer_global_start=start + quarter,
        peer_global_end=start + per,
    )
