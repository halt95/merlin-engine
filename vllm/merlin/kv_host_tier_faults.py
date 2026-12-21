# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Debug-only host-tier transfer faults, for fault-injection tests.

MERLIN_KV_HOST_TIER_FAIL_LOADS=N fails the first N nonempty restore transfers
on each rank's backend; 0/unset is off. Restart to reset the quota. A transfer
can contain multiple requests and blocks. On multi-chunk transfers the error
is raised before the final chunk, after earlier chunks have been submitted,
so the real failed-event fence must protect partially written destinations.

MERLIN_KV_HOST_TIER_FAIL_STORES=N does the same for the first N nonempty
demotion (GPU to host) transfers on each rank's store stream, so a fault-injection
test can drive a real failed demotion through the per-rank ledger: the rank reports
success=False, the scheduler publishes nothing, the sources stay GPU-resident
and dirty and the staged host blocks are released. Each quota is independent.

One-rank faults: MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS=2 (or 0,2) limits the
FAIL_LOADS quota to those global worker ranks (get_world_group().rank, 0-3, the
rank= of the KV verify lines); unset keeps every rank. MERLIN_KV_HOST_TIER_LOAD_DELAY_MS=N
sleeps N ms in the restore copy thread after the first chunk of each restore
transfer is submitted, on the ranks of MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS (unset =
every rank), so a restore stays in flight on one rank while another has finished.
Every injection logs "KV host-tier fault injection: rank=R event=E ...".
With none of the four knobs set the injector does nothing and the copy path is
unchanged.

The backend invokes this only for generated-tier restores (failed_events is
provided), inside the same try/except as copy_blocks. It does not fabricate
failed receives, invalidate host entries or change scheduler behavior.
"""


def global_rank() -> int:
    """The global worker rank (0-3 on the four-card row): the world group's rank."""
    from vllm.distributed import get_world_group

    return get_world_group().rank


def _log_rank():
    """The rank for a log line: never raises (a unit test has no world group)."""
    try:
        return global_rank()
    except Exception:  # noqa: BLE001
        return "unknown"


def _ranks_selected(knob: str, spec: str | None) -> bool | None:
    """None when the rank filter is unset (every rank); else whether this rank is in it.
    A rank beyond the world size is a boot error, so a typo never injects nothing."""
    if spec is None:
        return None
    from vllm.distributed import get_world_group

    wanted = {int(r) for r in spec.split(",")}
    size = get_world_group().world_size
    if max(wanted) >= size:
        raise ValueError(f"{knob}={spec} names a rank outside the world size {size}")
    return global_rank() in wanted


class RestoreFailureInjector:
    KNOB = "MERLIN_KV_HOST_TIER_FAIL_LOADS"
    RANKS_KNOB = "MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS"
    WHAT = "restore"

    def _limit(self) -> int:
        import vllm.envs as envs

        return envs.MERLIN_KV_HOST_TIER_FAIL_LOADS

    def _ranks(self) -> str | None:
        import vllm.envs as envs

        return envs.MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS

    def _delay_ms(self) -> int:
        import vllm.envs as envs

        return envs.MERLIN_KV_HOST_TIER_LOAD_DELAY_MS

    def __init__(self) -> None:
        self.limit = self._limit()
        self.delay_s = 0.0
        self.rank = None
        if self.limit and self._ranks() is not None:
            # A rank filter: the other ranks behave as with no fault set.
            selected = _ranks_selected(self.RANKS_KNOB, self._ranks())
            self.rank = global_rank()
            if not selected:
                from vllm.logger import init_logger

                init_logger(__name__).warning(
                    "DEBUG FAULT INJECTION: %s=%s; rank=%s is not selected, "
                    "its host-tier %s transfers are untouched",
                    self.RANKS_KNOB, self._ranks(), self.rank, self.WHAT,
                )
                self.limit = 0
        self._arm_delay()
        self.injected = 0
        self._remaining = self.limit
        self._selected = False
        if self.limit:
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "DEBUG FAULT INJECTION ACTIVE: %s=%d; the first %d host-tier "
                "%s transfers on this rank will fail (unset this knob after "
                "the test)",
                self.KNOB,
                self.limit,
                self.limit,
                self.WHAT,
            )
            if self.rank is not None:
                init_logger(__name__).warning(
                    "KV host-tier fault injection: rank=%s armed %s=%d",
                    self.rank, self.KNOB, self.limit,
                )

    def before_copy(
        self, event_idx: int, *, first_chunk: bool, last_chunk: bool
    ) -> None:
        if not self.limit:
            return
        if first_chunk:
            self._selected = self._remaining > 0
            self._remaining = max(0, self._remaining - 1)
        if self._selected and last_chunk:
            self.injected += 1
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "KV host-tier fault injection: rank=%s event=%d fail-%s %d/%d",
                self.rank if self.rank is not None else _log_rank(),
                event_idx, self.WHAT, self.injected, self.limit,
            )
            raise OSError(
                f"{self.KNOB}: injected {self.WHAT}-copy "
                f"failure {self.injected}/{self.limit} for event {event_idx}"
            )


    def _arm_delay(self) -> None:
        """The restore delay (stores have none): off unless LOAD_DELAY_MS is set."""
        ms = self._delay_ms()
        if not ms:
            return
        import vllm.envs as envs

        spec = envs.MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS
        if _ranks_selected("MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS", spec) is False:
            return
        self.delay_s = ms / 1000.0
        self.delay_ms = ms
        from vllm.logger import init_logger

        init_logger(__name__).warning(
            "DEBUG FAULT INJECTION ACTIVE: MERLIN_KV_HOST_TIER_LOAD_DELAY_MS=%d on "
            "rank=%s: each host-tier restore transfer here sleeps after its first "
            "chunk is submitted (unset this knob after the test)",
            ms, _log_rank(),
        )

    def after_first_chunk(self, event_idx: int) -> None:
        """Called once per transfer, after chunk 0 is submitted; only when delay_s is set."""
        import time

        from vllm.logger import init_logger

        init_logger(__name__).warning(
            "KV host-tier fault injection: rank=%s event=%d delay-restore %dms",
            _log_rank(), event_idx, self.delay_ms,
        )
        time.sleep(self.delay_s)


class StoreFailureInjector(RestoreFailureInjector):
    """FAIL_STORES: the same selection and chunk rule on the store stream."""

    KNOB = "MERLIN_KV_HOST_TIER_FAIL_STORES"
    RANKS_KNOB = ""
    WHAT = "demotion"

    def _limit(self) -> int:
        import vllm.envs as envs

        return envs.MERLIN_KV_HOST_TIER_FAIL_STORES

    def _ranks(self) -> None:
        return None  # stores have no rank filter

    def _delay_ms(self) -> int:
        return 0  # nor a delay
