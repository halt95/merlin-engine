# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact greedy reduction of contiguous, already-softcapped vocab shards."""

import torch

_INDEX_SENTINEL = torch.iinfo(torch.int32).max

# The V2 Sampler reduces greedy logits in 1024-token blocks.
NAN_CHUNK = 1024
# A pair row whose shard holds a whole all-NaN block sets the sign bit of its
# ID column and packs (block number + 1) above a 20-bit token ID. Every other
# pair is the plain (value bits, ID) of NaN-free logits. Vocabularies of 2**20
# or more skip the packing and fall back to NaN as -inf.
_PACK_FLAG = torch.iinfo(torch.int32).min
_ID_BITS = 20
_ID_MASK = (1 << _ID_BITS) - 1
_BLOCK_MASK = (1 << 11) - 1

# NaN handling of the cross-rank combine. The pair is mode independent.
#   legacy:    NaN is -inf, ties take the lowest ID (Inkling2).
#   sampler:   an all-NaN full block wins, the first such block, reported as
#              the block's last ID (what the V2 Sampler returns for it).
#   rejection: NaN is -inf; an all-NaN row picks the first block's last ID
#              (what the V2 RejectionSampler returns for it).
NAN_LEGACY = "legacy"
NAN_SAMPLER = "sampler"
NAN_REJECTION = "rejection"
_NAN_MODES = (NAN_LEGACY, NAN_SAMPLER, NAN_REJECTION)


def local_argmax_pair(
    logits: torch.Tensor, vocab_start: int, vocab_size: int
) -> torch.Tensor:
    """Return [rows, 2] int32: (FP32 value bits, global token ID).

    BF16/FP16 values widen exactly. Indices are never converted to float.
    An entirely padded shard contributes (-inf, INT_MAX), including when
    every valid logit on other ranks is NaN or -inf. Value and ID treat NaN
    as -inf; a row whose shard holds a whole 1024-aligned all-NaN block also
    packs that block's number into the ID (see _PACK_FLAG).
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
        nan_mask = scores.isnan()
        scores = scores.masked_fill(nan_mask, -torch.inf)
        values, indices = scores.max(dim=-1)
        values = values.float()
        indices = (indices + vocab_start).to(torch.int32)
        # Whole 1024-aligned blocks inside [vocab_start, vocab_start + valid).
        first = -(-vocab_start // NAN_CHUNK)
        last = (vocab_start + valid) // NAN_CHUNK
        if last > first and vocab_size <= _ID_MASK:
            whole = nan_mask[:, first * NAN_CHUNK - vocab_start : last * NAN_CHUNK - vocab_start]
            all_nan = whole.reshape(-1, last - first, NAN_CHUNK).all(dim=-1)
            block = all_nan.to(torch.int32).argmax(dim=-1) + (first + 1)
            packed = indices | (block.to(torch.int32) << _ID_BITS) | _PACK_FLAG
            indices = torch.where(all_nan.any(dim=-1), packed, indices)
    return torch.stack((values.contiguous().view(torch.int32), indices), dim=-1)


def argmax_from_pairs(
    pairs: torch.Tensor, nan_mode: str = NAN_LEGACY
) -> torch.Tensor:
    """Reduce [rows, ranks * 2] packed pairs; ties use the lowest global ID.

    ``nan_mode`` picks how all-NaN blocks are ordered (see NAN_*); NaN-free
    rows are identical in every mode.
    """
    assert pairs.ndim == 2 and pairs.dtype == torch.int32
    assert pairs.shape[1] > 0 and pairs.shape[1] % 2 == 0
    assert nan_mode in _NAN_MODES, nan_mode
    values = pairs[:, 0::2].contiguous().view(torch.float32)
    indices = pairs[:, 1::2]
    packed = indices < 0
    block = torch.where(packed, (indices >> _ID_BITS) & _BLOCK_MASK, 0)
    indices = torch.where(packed, indices & _ID_MASK, indices)
    # Last ID of each rank's first all-NaN block (INT_MAX if none).
    nan_end = torch.where(
        block > 0, block * NAN_CHUNK - 1, _INDEX_SENTINEL
    ).to(torch.int32)
    if nan_mode == NAN_REJECTION:
        # A -inf winner whose first -inf token sits at or after an all-NaN
        # block's start is that block's reported (last) ID.
        take_nan = (values == -torch.inf) & (block > 0) & (nan_end - (NAN_CHUNK - 1) <= indices)
        indices = torch.where(take_nan, nan_end, indices)
    best = values.amax(dim=-1, keepdim=True)
    result = indices.masked_fill(values != best, _INDEX_SENTINEL).amin(-1)
    if nan_mode == NAN_SAMPLER:
        first_nan = nan_end.amin(-1)
        result = torch.where(first_nan != _INDEX_SENTINEL, first_nan, result)
    return result.long()


def vocab_parallel_argmax(
    logits: torch.Tensor, vocab_size: int, nan_mode: str = NAN_LEGACY
) -> torch.Tensor:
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
    if get_tensor_model_parallel_world_size() == 1 and nan_mode == NAN_LEGACY:
        # A row with a whole all-NaN block carries a packed (negative) ID;
        # legacy mode ignores the block, so strip it as the combine does.
        index = pair[:, 1]
        return torch.where(index < 0, index & _ID_MASK, index).long()
    pairs = pair
    if get_tensor_model_parallel_world_size() > 1:
        from vllm.merlin.argmax_ipc import maybe_all_gather

        gathered = maybe_all_gather(pair)
        pairs = (
            gathered
            if gathered is not None
            else tensor_model_parallel_all_gather(pair, dim=-1)
        )
    return argmax_from_pairs(pairs, nan_mode)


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
