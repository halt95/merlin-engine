# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Sliding-window prefill pruning for DFlash / DFlash2 / DSpark drafters.

A sliding-window DFlash drafter projects target hidden states into per-position
context K/V and runs draft attention only after a request finishes prefilling.
On long prompts split into multiple prefill chunks, early chunks lie wholly
below the drafter's sliding window and (under sparse retention or with prefix
caching disabled) are never cached for later requests either.

This module computes the exact batch-row intervals ``[start, end)`` whose
context K/V must still be produced on the current step, purely from host-side
batch metadata (zero device-host synchronization):

- Decode / verify requests and prefill requests carrying draft tokens keep all
  of their scheduled rows.
- Pure prefill chunks keep:
  1. Every token inside the request's own draft attention window
     ``[prefill_len - (sliding_window_reach + 1), prefill_len)``.
  2. When prefix caching is enabled:
     - Sparse retention (``retention_interval is not None`` and
       ``alignment_tokens is not None``, ``DFlashSlidingWindowManager``):
       the whole block for every cached full block (replay tail or
       ``shared_prefix_boundary`` junction) and the whole block prefix up to
       the prompt-tail boundary, so any later partial hit that CoW-copies a
       keyed block and republishes a lower tail key inherits valid KV from
       block start. ``MERLIN_KV_PROMPT_TAIL_TOKENS`` adds the blocks of
       the end points kept before the prompt's end.
     - Dense retention (``retention_interval is None`` or
       ``alignment_tokens is None``, ``DFlashSlidingWindowManager``):
       every token in any block that is not guaranteed to be unbacked
       (``null_block``) on this chunk.
- ``MERLIN_DFLASH_PREFILL_WINDOW=0`` turns pruning off (default on).
- Disabling guards: full-attention draft groups, DCP/CP > 1, PCP, external KV
  transfer (``kv_transfer_config`` / ``context_kv_only``), custom
  ``prepare_context_anchor`` subclasses, ``dummy_run``, ``is_profile``, and
  GPU-compacted adaptive verification (``num_admitted_draft_tokens``) fall back
  to computing all rows unchanged.
- Not modelled: Hy4 chunk-grid replay boundaries (``_hy4_complete_tails``).
  Unreachable today (the Hy4 drafter is not a DFlashSpeculator subclass); a
  DFlash-family drafter on that grid needs a ``None`` guard here first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vllm.merlin.kv_prompt_tail import (
    prompt_tail_boundaries,
    prompt_tail_step,
    prompt_tail_tokens,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)


@dataclass(frozen=True, slots=True)
class DraftGroupWindowSpec:
    block_size: int
    sliding_window_reach: int
    prefix_cacheable: bool
    is_dflash_sw: bool
    tail_tokens: int
    num_lookahead_tokens: int


@dataclass(frozen=True, slots=True)
class PrefillWindowConfig:
    groups: tuple[DraftGroupWindowSpec, ...]
    enable_prefix_caching: bool
    retention_interval: int | None
    alignment_tokens: int | None
    hash_block_size: int | None
    max_hash_lookahead_tokens: int
    # MERLIN_KV_PROMPT_TAIL_TOKENS: the scheduler keys end points in the last
    # so many prompt tokens (kv_prompt_tail), one per step or a single one
    # (step 0); 0 = off.
    prompt_tail_tokens: int = 0
    prompt_tail_step: int = 0


def coalesce_intervals(
    intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Sort and merge overlapping or adjacent half-open ``[start, end)`` spans."""
    valid = [(s, e) for s, e in intervals if e > s]
    if len(valid) <= 1:
        return valid
    valid.sort()
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            if e > prev_e:
                merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    return merged


def clip_intervals(
    intervals: Sequence[tuple[int, int]],
    lo: int,
    hi: int,
) -> list[tuple[int, int]]:
    """Intersect sorted half-open intervals with ``[lo, hi)``."""
    if hi <= lo or not intervals:
        return []
    clipped: list[tuple[int, int]] = []
    for s, e in intervals:
        cs = lo if s < lo else s
        ce = hi if e > hi else e
        if ce > cs:
            clipped.append((cs, ce))
    return clipped


def build_prefill_window_config(
    *,
    vllm_config: Any,
    kv_cache_config: Any,
    draft_kv_cache_group_ids: Sequence[int],
    cp_size: int,
    dcp_size: int,
    has_pcp: bool,
    context_kv_only: bool,
    has_custom_context_anchor: bool,
) -> PrefillWindowConfig | None:
    """Resolve the prefill-window pruning config, or ``None`` if disabled."""
    from vllm import envs

    # Opt-out switch (default on): off stores every
    # prefill row exactly as before this change.
    if not envs.MERLIN_DFLASH_PREFILL_WINDOW:
        return None
    if (
        cp_size > 1
        or dcp_size > 1
        or has_pcp
        or context_kv_only
        or has_custom_context_anchor
    ):
        return None
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        return None
    if not draft_kv_cache_group_ids:
        return None

    cache_config = getattr(vllm_config, "cache_config", None)
    enable_prefix_caching = bool(
        getattr(cache_config, "enable_prefix_caching", False)
    )
    retention_interval = getattr(
        kv_cache_config, "prefix_cache_retention_interval", None
    )
    alignment_tokens = getattr(kv_cache_config, "cache_hit_alignment_tokens", None)
    hash_block_size = getattr(kv_cache_config, "hash_block_size", None)

    group_specs: list[DraftGroupWindowSpec] = []
    kv_groups = kv_cache_config.kv_cache_groups
    for gid in draft_kv_cache_group_ids:
        kv_group = kv_groups[gid]
        manager_cls = kv_group.manager_cls
        if not (
            isinstance(manager_cls, type)
            and issubclass(manager_cls, SlidingWindowManager)
        ):
            return None
        params = kv_group.manager_config.params
        sw = getattr(params, "sliding_window", None)
        if sw is None or sw <= 0:
            return None
        reach = int(manager_cls.sliding_window_reach(kv_group.manager_config))
        is_dflash_sw = issubclass(manager_cls, DFlashSlidingWindowManager)
        prefix_cacheable = bool(kv_group.prefix_cacheable)
        if enable_prefix_caching and prefix_cacheable and not is_dflash_sw:
            # Plain SlidingWindowManager caches segment-boundary tails in
            # reachable_block_mask; stay conservative and compute all tokens.
            return None
        tail_tokens = int(params.tail_tokens) if is_dflash_sw else 0
        num_lookahead = int(getattr(params, "num_lookahead_tokens", 0) or 0)
        group_specs.append(
            DraftGroupWindowSpec(
                block_size=int(kv_group.block_size),
                sliding_window_reach=reach,
                prefix_cacheable=prefix_cacheable,
                is_dflash_sw=is_dflash_sw,
                tail_tokens=tail_tokens,
                num_lookahead_tokens=num_lookahead,
            )
        )

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    num_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
    tail = prompt_tail_tokens(kv_groups)
    return PrefillWindowConfig(
        groups=tuple(group_specs),
        enable_prefix_caching=enable_prefix_caching,
        retention_interval=retention_interval,
        alignment_tokens=alignment_tokens,
        hash_block_size=hash_block_size,
        max_hash_lookahead_tokens=max(1, num_spec),
        prompt_tail_tokens=tail,
        prompt_tail_step=prompt_tail_step(kv_groups, tail, alignment_tokens or 0),
    )


def _append_clipped(
    out: list[tuple[int, int]],
    lo: int,
    hi: int,
    start_pos: int,
    end_pos: int,
) -> None:
    cs = start_pos if lo < start_pos else lo
    ce = end_pos if hi > end_pos else hi
    if ce > cs:
        out.append((cs, ce))


def _group_keep_token_intervals(
    g: DraftGroupWindowSpec,
    cfg: PrefillWindowConfig,
    start_pos: int,
    end_pos: int,
    prefill_len: int,
    prompt_len: int,
    shared_prefix_boundary: int,
) -> list[tuple[int, int]]:
    """Token-position intervals inside ``[start_pos, end_pos)`` required by ``g``."""
    out: list[tuple[int, int]] = []
    reach = g.sliding_window_reach
    # 1. Request's own draft attention window after prefill completes.
    # Exact earliest key is prefill_len - reach; keep 1 extra token margin.
    self_start = max(0, prefill_len - (reach + 1))
    _append_clipped(out, self_start, prefill_len, start_pos, end_pos)

    if not (cfg.enable_prefix_caching and g.prefix_cacheable):
        return out

    block_size = g.block_size
    if cfg.retention_interval is not None and cfg.alignment_tokens is not None:
        # Sparse retention under DFlashSlidingWindowManager: only full blocks
        # selected by reachable_block_mask (replay boundaries and
        # shared_prefix_boundary) and the prompt-tail partial block are cached.
        align = cfg.alignment_tokens
        hash_align = cfg.hash_block_size or align
        lookahead = cfg.max_hash_lookahead_tokens

        def add_full_block_run(first_blk: int, end_blk: int) -> None:
            if first_blk >= end_blk:
                return
            # Keep the whole block, not only its last reach+1 tokens: a later
            # request that prefix-hits this block partially gets a CoW copy and
            # republishes a lower tail key on it, so the copy must be valid
            # from the block start (inherited positions cannot be recomputed).
            keep_lo = first_blk * block_size
            _append_clipped(
                out, keep_lo, end_blk * block_size, start_pos, end_pos
            )

        # Replay boundaries span [max(0, prompt_len - lookahead), prompt_len].
        resend_lo = max(0, prompt_len - lookahead)
        replay_first_blk = max(0, resend_lo + 1 - reach) // block_size
        replay_end_blk = ((prompt_len // align) * align) // block_size
        add_full_block_run(replay_first_blk, replay_end_blk)

        for kept in prompt_tail_boundaries(
            prompt_len, cfg.prompt_tail_tokens, cfg.prompt_tail_step
        ):
            add_full_block_run(
                max(0, kept + 1 - reach) // block_size,
                kept // align * align // block_size,
            )

        # Prompt-tail partial block (_cache_prompt_tail_block when hash_align < B).
        if hash_align < block_size:
            tail_lo = (resend_lo // hash_align) * hash_align
            tail_hi = (prompt_len // hash_align) * hash_align
            if tail_hi > 0:
                _append_clipped(
                    out,
                    # Whole tail block (see add_full_block_run).
                    (tail_lo // block_size) * block_size,
                    tail_hi,
                    start_pos,
                    end_pos,
                )

        # Shared-prefix junction pinned for cross-request reuse.
        if shared_prefix_boundary > 0:
            sp_hit = (shared_prefix_boundary // align) * align
            sp_first_blk = (
                max(0, shared_prefix_boundary + 1 - reach) // block_size
            )
            sp_end_blk = sp_hit // block_size
            add_full_block_run(sp_first_blk, sp_end_blk)
        return out

    # Dense retention: any backed (non-null) block can be published to the
    # prefix cache. Skip only blocks guaranteed unbacked (null_block) on this
    # chunk by DFlashSlidingWindowManager._num_unbacked_leading_blocks.
    first_unbacked_blk = (
        0 if start_pos == 0 else cdiv(start_pos + g.num_lookahead_tokens, block_size)
    )
    end_unbacked_blk = max(end_pos - g.tail_tokens, 0) // block_size
    if first_unbacked_blk < end_unbacked_blk:
        _append_clipped(
            out, start_pos, first_unbacked_blk * block_size, start_pos, end_pos
        )
        _append_clipped(
            out, end_unbacked_blk * block_size, end_pos, start_pos, end_pos
        )
    else:
        out.append((start_pos, end_pos))
    return out


class DFlashPrefillWindowState:
    """Per-speculator host state for sliding-window prefill context pruning."""

    def __init__(self, max_num_reqs: int) -> None:
        self.max_num_reqs = max_num_reqs
        self.config: PrefillWindowConfig | None = None
        self._initialized = np.zeros(max_num_reqs, dtype=np.bool_)
        self._ineligible = np.zeros(max_num_reqs, dtype=np.bool_)
        self._prompt_lens = np.zeros(max_num_reqs, dtype=np.int64)
        self._shared_prefix_boundaries = np.zeros(max_num_reqs, dtype=np.int64)

    def configure(
        self,
        *,
        vllm_config: Any,
        kv_cache_config: Any,
        draft_kv_cache_group_ids: Sequence[int],
        cp_size: int,
        dcp_size: int,
        has_pcp: bool,
        context_kv_only: bool,
        has_custom_context_anchor: bool,
    ) -> PrefillWindowConfig | None:
        self.config = build_prefill_window_config(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            draft_kv_cache_group_ids=draft_kv_cache_group_ids,
            cp_size=cp_size,
            dcp_size=dcp_size,
            has_pcp=has_pcp,
            context_kv_only=context_kv_only,
            has_custom_context_anchor=has_custom_context_anchor,
        )
        return self.config

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        if req_index < 0 or req_index >= self.max_num_reqs:
            return
        prompt_len = int(getattr(new_req_data, "prompt_len", 0) or 0)
        replay_start = int(getattr(new_req_data, "replay_start", 0) or 0)
        shared_prefix_boundary = int(
            getattr(new_req_data, "shared_prefix_boundary", 0) or 0
        )
        self._initialized[req_index] = True
        self._ineligible[req_index] = replay_start > 0 or prompt_len <= 0
        self._prompt_lens[req_index] = prompt_len
        self._shared_prefix_boundaries[req_index] = shared_prefix_boundary

    def reset(self) -> None:
        self._initialized.fill(False)
        self._ineligible.fill(False)
        self._prompt_lens.fill(0)
        self._shared_prefix_boundaries.fill(0)

    def active_token_intervals(
        self, input_batch: Any, num_reqs: int
    ) -> list[tuple[int, int]] | None:
        """Return coalesced batch-row intervals needing context KV, or ``None``.

        Returns ``None`` when pruning does not apply (disabled config, pure
        decode step, adaptive verification GPU compaction, or incomplete batch
        metadata), signalling the caller to run the unmodified full-batch path.
        Returns ``[]`` when every scheduled token in the batch can be skipped.
        """
        cfg = self.config
        if cfg is None or num_reqs <= 0:
            return None
        if not bool(getattr(input_batch, "has_prefill", True)):
            return None
        if getattr(input_batch, "num_admitted_draft_tokens", None) is not None:
            return None

        is_prefilling_np = getattr(input_batch, "is_prefilling_np", None)
        prefill_len_np = getattr(input_batch, "prefill_len_np", None)
        num_computed_prefill_np = getattr(
            input_batch, "num_computed_prefill_tokens_np", None
        )
        query_start_loc_np = getattr(input_batch, "query_start_loc_np", None)
        idx_mapping_np = getattr(input_batch, "idx_mapping_np", None)
        if (
            is_prefilling_np is None
            or prefill_len_np is None
            or num_computed_prefill_np is None
            or query_start_loc_np is None
            or idx_mapping_np is None
        ):
            return None
        if (
            len(is_prefilling_np) < num_reqs
            or len(prefill_len_np) < num_reqs
            or len(num_computed_prefill_np) < num_reqs
            or len(query_start_loc_np) < num_reqs + 1
            or len(idx_mapping_np) < num_reqs
        ):
            return None
        num_tokens = int(input_batch.num_tokens)
        if int(query_start_loc_np[num_reqs]) != num_tokens:
            return None

        num_draft_per_req = getattr(input_batch, "num_draft_tokens_per_req", None)
        batch_intervals: list[tuple[int, int]] = []

        for i in range(num_reqs):
            q_start = int(query_start_loc_np[i])
            q_end = int(query_start_loc_np[i + 1])
            if q_end <= q_start:
                continue
            if not bool(is_prefilling_np[i]) or (
                num_draft_per_req is not None and int(num_draft_per_req[i]) > 0
            ):
                batch_intervals.append((q_start, q_end))
                continue

            start_pos = int(num_computed_prefill_np[i])
            end_pos = start_pos + (q_end - q_start)
            prefill_len = int(prefill_len_np[i])
            slot = int(idx_mapping_np[i])
            if (
                start_pos < 0
                or prefill_len <= 0
                or end_pos > prefill_len
                or slot < 0
                or slot >= self.max_num_reqs
                or bool(self._ineligible[slot])
            ):
                batch_intervals.append((q_start, q_end))
                continue

            if cfg.enable_prefix_caching:
                if not bool(self._initialized[slot]):
                    batch_intervals.append((q_start, q_end))
                    continue
                prompt_len = int(self._prompt_lens[slot])
                shared_prefix_boundary = int(self._shared_prefix_boundaries[slot])
                # A prefill past the prompt (resumed after preemption, host
                # tier restore) can publish blocks keyed on output tokens the
                # prompt-based boundaries below do not model: compute all rows.
                if prompt_len <= 0 or prefill_len > prompt_len:
                    batch_intervals.append((q_start, q_end))
                    continue
            else:
                prompt_len = prefill_len
                shared_prefix_boundary = 0

            for g in cfg.groups:
                for lo, hi in _group_keep_token_intervals(
                    g,
                    cfg,
                    start_pos,
                    end_pos,
                    prefill_len,
                    prompt_len,
                    shared_prefix_boundary,
                ):
                    batch_intervals.append(
                        (q_start + (lo - start_pos), q_start + (hi - start_pos))
                    )

        return coalesce_intervals(batch_intervals)
