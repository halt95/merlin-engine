# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact greedy reduction of contiguous, already-softcapped vocab shards."""

import torch

_INDEX_SENTINEL = torch.iinfo(torch.int32).max


def local_argmax_pair(
    logits: torch.Tensor, vocab_start: int, vocab_size: int
) -> torch.Tensor:
    """Return [rows, 2] int32: (FP32 value bits, global token ID).

    BF16/FP16 values widen exactly. Indices are never converted to float.
    An entirely padded shard contributes (-inf, INT_MAX), including when
    every valid logit on other ranks is NaN or -inf.
    """
    assert logits.ndim == 2
    assert logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
    assert 0 < vocab_size < _INDEX_SENTINEL and vocab_start >= 0
    valid = max(0, min(logits.shape[1], vocab_size - vocab_start))
    if valid == 0:
        values = torch.full(
            (logits.shape[0],),
            -torch.inf,
            dtype=torch.float32,
            device=logits.device,
        )
        indices = torch.full(
            (logits.shape[0],),
            _INDEX_SENTINEL,
            dtype=torch.int32,
            device=logits.device,
        )
    else:
        scores = logits[:, :valid]
        scores = scores.masked_fill(scores.isnan(), -torch.inf)
        values, indices = scores.max(dim=-1)
        values = values.float()
        indices = (indices + vocab_start).to(torch.int32)
    return torch.stack((values.contiguous().view(torch.int32), indices), dim=-1)


def argmax_from_pairs(pairs: torch.Tensor) -> torch.Tensor:
    """Reduce [rows, ranks * 2] packed pairs; ties use the lowest global ID."""
    assert pairs.ndim == 2 and pairs.dtype == torch.int32
    assert pairs.shape[1] > 0 and pairs.shape[1] % 2 == 0
    values = pairs[:, 0::2].contiguous().view(torch.float32)
    indices = pairs[:, 1::2]
    best = values.amax(dim=-1, keepdim=True)
    return indices.masked_fill(values != best, _INDEX_SENTINEL).amin(-1).long()


def vocab_parallel_argmax(logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """One 8-byte pair per row/rank, with no host reads or graph-time flags.

    Shards have equal padded widths and rank-order contiguous vocabulary,
    matching Inkling2's full all-gather followed by [:, :vocab_size].
    Call only after the original projection/softcap/rounding operations.
    """
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )

    start = get_tensor_model_parallel_rank() * logits.shape[1]
    pair = local_argmax_pair(logits, start, vocab_size)
    if get_tensor_model_parallel_world_size() == 1:
        return pair[:, 1].long()
    pairs = tensor_model_parallel_all_gather(pair, dim=-1)
    return argmax_from_pairs(pairs)


def greedy_verify_tokens(
    target: torch.Tensor,
    draft_inputs: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_speculative_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard greedy verification from target winners, including the bonus.

    Each request's draft_inputs starts with the anchor; input i+1 is
    compared with target i. A negative draft is an invalid placeholder.
    Prefill suppression and rejected counts are handled by the caller.
    """
    steps = torch.arange(num_speculative_steps + 1, device=target.device)
    starts = cu_num_logits[:-1].long()
    lengths = cu_num_logits[1:] - cu_num_logits[:-1]
    rows = starts[:, None] + steps
    safe_rows = rows.clamp(max=target.shape[0] - 1)
    winners = target[safe_rows]
    drafts = draft_inputs[(rows + 1).clamp(max=target.shape[0] - 1)]
    matches = (
        (steps < (lengths - 1)[:, None])
        & (drafts >= 0)
        & (winners == drafts)
    )
    accepted = matches.to(torch.int32).cumprod(-1).sum(-1)
    sampled = winners.masked_fill(steps > accepted[:, None], -1)
    return sampled, (accepted + 1).to(torch.int32)
