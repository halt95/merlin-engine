# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Idle streaming-input sessions give their KV blocks back, so a parked session
does not hold them for a client that never comes back.

A resumable (streaming-input) session that finished a chunk is parked
(``WAITING_FOR_STREAMING_REQ``) and keeps every KV block it computed until its
client sends the next chunk. With nothing running, a request that needs those
blocks waits for a client that may never act (the scheduler's dead-end check
counts them as held by others, so the request neither runs nor errors).

After ``MERLIN_STREAMING_IDLE_EVICT_S`` seconds (default 30) parked, the
scheduler releases the session's blocks exactly as a stop-rewind does
(``Scheduler._rewind_session``: blocks freed behind the in-flight-step fence,
runner slot reset, computed tokens 0) after telling the host tier the prefix
was released, so the resume is booked as a restored prefix. On the next chunk
the session is admitted from computed 0: the prefix cache serves what is still
resident, the host tier restores what it holds, and the rest is recomputed.
The session's tokens are untouched: only where its KV lives changes. A
released session also gives back its seat: its runner slot was reset, so it no
longer counts against ``max_num_active_reqs`` (parked sessions filling every
seat kept a new request queued with the KV free) until its next chunk arrives.

The release is also made on an otherwise idle engine: the engine core wakes
from its blocking input read when the earliest parked session is due, releases
it, and takes one empty step so the runner drops the slot and the KV usage
gauge reads the freed blocks (without it a lone parked session kept its blocks
and the gauge until the next request arrived).

``MERLIN_STREAMING_IDLE_EVICT=0`` turns the release off (a parked session
holds its blocks until its client acts, as before).

A session its client closes (end of input: the final empty request) takes no
grace pin. On a hybrid pool (prefix-cache hits finer than a block) a finished
turn keeps one extra ref on its hashed blocks until its next turn is admitted
(``KVCacheManager._take_grace_pin``); the close finishes the session as a turn,
so without the release its whole history stays referenced (59 % of the pool
after a correct close in one measurement) for a next turn that cannot come,
ahead of other requests' cached prefixes. With ``MERLIN_STREAMING_CLOSE_RELEASE`` on (default) the closed
session's blocks go back to the pool like an unreferenced cached prefix (still
a prefix-cache hit until reused). An abort of a resumable session (a cancelled
``generate()``, a client disconnect, the input generator's ``aclose()``, an
explicit abort) ends it the same way and takes no grace either; an ordinary
request aborted after decoding keeps its grace. ``MERLIN_STREAMING_CLOSE_RELEASE=0``
keeps the grace, as before.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

logger = init_logger(__name__)

DEFAULT_IDLE_S = 30


def close_release_enabled() -> bool:
    """Whether a session closed by its client takes no grace pin."""
    from vllm import envs

    return bool(envs.MERLIN_STREAMING_CLOSE_RELEASE)


class IdleStreamingSessions:
    """Parked-since times of the streaming sessions that still hold blocks."""

    def __init__(
        self, timeout_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.clock = clock
        self._parked_at: dict[str, float] = {}
        # Released sessions still parked: their runner slot was reset, so they
        # own no seat (``max_num_active_reqs``) until their next chunk arrives
        # or they close (the scheduler discards them there).
        self.seat_released: set[str] = set()
        self.evicted = 0

    @classmethod
    def from_env(cls) -> IdleStreamingSessions:
        from vllm import envs

        if not envs.MERLIN_STREAMING_IDLE_EVICT:
            return cls(0.0)
        return cls(float(envs.MERLIN_STREAMING_IDLE_EVICT_S))

    @property
    def enabled(self) -> bool:
        return self.timeout_s > 0

    def park(self, request: Request) -> None:
        """A session was parked: start its idle clock when it holds blocks."""
        if self.enabled and request.num_computed_tokens > 0:
            self._parked_at[request.request_id] = self.clock()

    def seconds_to_next_release(self) -> float | None:
        """Seconds until the earliest parked session is due (0 if overdue);
        None with none parked. An idle engine core blocks on its input queue
        for this long at most, so a lone parked session is released on time
        (``schedule`` is not called while nothing is running or waiting)."""
        if not self._parked_at:
            return None
        return max(0.0, min(self._parked_at.values()) + self.timeout_s - self.clock())

    def evict_expired(self, sched: Scheduler) -> int:
        """Release the blocks of every session idle for the timeout."""
        if not self._parked_at:
            return 0
        from vllm.v1.request import RequestStatus

        now = self.clock()
        done = 0
        for req_id, since in list(self._parked_at.items()):
            request = sched.requests.get(req_id)
            if (
                request is None
                or request.status != RequestStatus.WAITING_FOR_STREAMING_REQ
                or request.num_computed_tokens <= 0
            ):
                # Resumed, finished or already released: nothing to give back.
                del self._parked_at[req_id]
            elif now - since >= self.timeout_s:
                del self._parked_at[req_id]
                self._release(sched, request, now - since)
                done += 1
        return done

    def _release(self, sched: Scheduler, request: Request, idle_s: float) -> None:
        held = request.num_computed_tokens
        # The tier books the released prefix before its blocks go (as a
        # preemption does), so the resume restores it from the host copy.
        record_preempted = getattr(sched.connector, "record_preempted", None)
        if record_preempted is not None:
            record_preempted(request)
        tier_preempted = getattr(
            getattr(sched.connector, "scheduler_manager", None),
            "tier_preempted",
            None,
        )
        if tier_preempted is not None:
            tier_preempted(request)
        sched.kv_holding_waiting.remove_requests([request])
        sched._pending_encoder_input_ids.pop(request.request_id, None)
        sched._rewind_session(request)  # frees the blocks, resets the slot
        sched.waiting.add_request(request)  # it holds none now
        self.seat_released.add(request.request_id)  # nor a runner seat
        self.evicted += 1
        logger.info(
            "Streaming session %s idle for %.0f s: released the KV blocks of "
            "its %d computed tokens; its next chunk resumes from the prefix "
            "cache, the host tier or a recompute.",
            request.request_id,
            idle_s,
            held,
        )
