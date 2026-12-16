# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling answer units on the host KV tier.

``MERLIN_KV_TIER_INKLING_ANSWER_UNITS=1`` (default off): a finished Inkling
request also records a restore unit at the end of its ANSWER, so a follow-up
turn whose prompt extends the previous prompt + answer restores the answer
tokens too, not only the previous prompt.

Why the finished unit stops at the prompt without it (3.0.3.0 stage 8):

* With ``prefix_cache_retention_interval=0`` (the default) sliding-window and
  sconv-tail pages are keyed only at the prompt's replay boundaries (the
  resend boundary and the full prompt, ``replay_boundaries``). The decode
  tail at the end of the answer is never keyed, so no complete state past the
  prompt exists in the key directory: the deepest complete boundary is the
  prompt end (``_find_complete_sliding_boundary`` walks back to it).
* vllm#66234 removed the EAGLE block drop, so a unit at the prompt end is out
  of reach of an identical resend (a lookup caps at ``num_tokens - 1``);
  stage 8 caps the finished unit at ``num_prompt_tokens - 1``
  (``UnitTable.prompt_resend_boundary``). One unit per request, so the resend
  won over the extension.

What makes the answer unit exact now:

* At finish every position below ``num_computed_tokens`` is accepted and
  final, in every group: full attention, the SWA tails, the sconv conv-input
  tails (the ring row only relabels columns; a tail page is still the
  request's own block) and the DSpark draft groups. Rejected draft slots lie
  at or past ``num_computed_tokens``.
* 0.35's block hash covers the ``num_hash_lookahead_tokens`` after a block
  (vllm#66234): a key proves the draft KV in it was computed with the same
  next tokens, so no block has to be dropped at the boundary. (DSpark's
  context KV reads only the target hidden state there: lookahead 0.)
* With the switch on, ``KVCacheCoordinator.cache_blocks`` also keys the
  retained tail of every restore-grid boundary the answer crosses
  (``decode_boundaries``), at the step that crosses it, while the request
  still holds those pages: the sconv ring backs only the last few tokens
  (``InklingSconvTailManager._backed_indices``), so at finish the tail of
  the last grid boundary is usually already released. A keyed page that is
  released joins the cached free queue with its content; the tier keeps a
  sliding page only inside a recorded unit's window (``UnitTable.retains``),
  so the extra keys cost no host rows by themselves.
* At finish the answer unit is the deepest complete boundary at or below
  ``min(num_computed_tokens, hashed tokens)`` (``UnitTable.manifest`` without
  the stage 8 cap).
* The answer unit is recorded next to the stage 8 resend unit and does not
  supersede it (``UnitTable.record_finished(answer=True, keep=...)``): an
  identical resend still restores at the prompt resend boundary.

With the switch off nothing here runs: the stage 8 behaviour is unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.merlin.kv_host_tier_units import RestoreUnit, UnitTable
    from vllm.v1.request import Request

ENV = "MERLIN_KV_TIER_INKLING_ANSWER_UNITS"


def enabled() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(ENV))


def active(units: UnitTable | None) -> bool:
    """The switch is on for this table: an Inkling loop cache
    (``mount`` sets ``inkling_answer_units``) whose finished unit is capped
    at the prompt resend boundary."""
    return bool(
        units is not None
        and getattr(units, "inkling_answer_units", False)
        and units.prompt_resend_boundary
    )


def decode_boundaries(block_pool, request: Request, num_tokens: int) -> tuple[int, ...]:
    """``KVCacheCoordinator.cache_blocks``: the restore-grid boundaries past
    the prompt that this call newly covers (switch on, Inkling table only),
    added to the replay boundaries so every sliding / sconv / draft SWA
    group keys the retained tail ending on each of them while the request
    still holds those pages (with retention interval 0 they are keyed at the
    prompt's replay boundaries only). Keyed is not retained: a released page
    joins the cached free queue, and the tier keeps a sliding page only in a
    recorded unit's window (``UnitTable.retains``)."""
    tier = block_pool.tier
    units = tier.listener if tier is not None else None
    if not active(units):
        return ()
    hbs = units.hash_block_size
    step = units._sliding_boundary_alignment or hbs
    # Pending boundaries. A hash covers
    # the ``num_hash_lookahead_tokens`` after its block (vllm#66234), so with a
    # lookahead (MTP / EAGLE lanes) the chain lags ``num_tokens``: the pages
    # ending before a boundary ``b`` are cached while ``b`` is still beyond the
    # hashed tokens. Such a boundary is reported as soon as ``num_tokens``
    # reaches it (``out``) and keeps being reported until the chain covers it
    # (``done``), so the pages of its tail that complete in between are keyed
    # with it; at lookahead 0 ``done`` equals the last reported boundary.
    hashed = len(request.block_hashes) * hbs
    top = min(num_tokens, hashed)
    grid = units.answer_grid
    seen = grid.get(request.request_id, 0)
    # A request that went back (preemption) starts again from its prompt.
    low = max(request.num_prompt_tokens, seen if seen <= top else 0)
    first = low // step * step + step
    out = tuple(range(first, num_tokens // step * step + 1, step))
    done = top // step * step
    if done >= first:
        grid[request.request_id] = done
    return out


def record(
    units: UnitTable | None,
    request: Request,
    resend: RestoreUnit | None,
) -> RestoreUnit | None:
    """At finish, after the stage 8 unit ``resend`` is recorded: record the
    answer unit (the deepest complete boundary, uncapped) when the answer
    crosses a restore-grid boundary past the prompt end. Returns the unit
    the copy scheduler is told about (the answer unit when recorded, else
    ``resend``). Switch off or not an Inkling table: ``resend``."""
    if not active(units):
        return resend
    assert units is not None
    units.answer_grid.pop(request.request_id, None)
    # Only an answer that reaches a grid boundary past the prompt end: a
    # short answer keeps the stage 8 unit alone (no extra host rows for a
    # prompt-end unit that only saves the resend tail).
    step = units._sliding_boundary_alignment or units.hash_block_size
    if request.num_computed_tokens // step * step <= request.num_prompt_tokens:
        return resend
    answer = units.record_finished(
        request,
        answer=True,
        keep=resend.uid if resend is not None else None,
    )
    if answer is None:
        return resend
    units.answer_units_recorded += 1
    return answer


def mount_flag(alignment: Any) -> bool:
    """``mount``: on for an Inkling loop cache (``loop_cache_alignment``)
    with the switch on."""
    return alignment is not None and enabled()
