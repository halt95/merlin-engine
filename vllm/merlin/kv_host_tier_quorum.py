# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Host-RAM KV tier: one completion rule for a restore, and per-rank evidence.

(astra review findings 1 and 4).

**Receive quorum (scheduler).** A restore is acked twice by every rank:

- the per-rank load transaction report ``(epoch, event, batch) -> {rank:
  (ok, quiescent)}`` (``SimpleCPUOffloadScheduler.report_load_txn``). It counts
  DISTINCT ranks (``TxnAcks``) and resolves COMMIT, UNWIND or stale;
- the upstream receive count, ``finished_recving`` per request id, which
  ``KVOutputAggregator`` counts per report, not per rank, and which is what
  moves the request out of WAITING_FOR_REMOTE_KVS in the scheduler, with
  ``failed_recving`` as the only failure signal it sees.

The worker emits both from one step (``get_finished`` then
``build_connector_worker_meta``), so on the ordinary path they agree. They can
disagree on a duplicate, replayed or misattributed receive report. The
transaction is the authority:

- a receive whose issued DMA transaction has not resolved is WITHHELD: the
  request stays waiting and its lease, refs and destination blocks stay held
  (``ReceiveQuorum.admit`` returns False);
- when that transaction resolves, the receive is released into the step's
  ``finished_recving``, provided the scheduler's view of the outcome matches
  (a failed transaction whose failure the scheduler already saw through
  ``failed_recving``, or a COMMIT it did not see as failed);
- any other combination cannot be repaired from here (the scheduler consumed
  ``failed_recving`` before the connector runs), so the engine stops with a
  RuntimeError naming the request and the outcomes: fail closed, never a
  restore the scheduler believes succeeded while a rank failed.

A no-DMA notice (cancel/reset of an unissued plan restore) has no transaction
and passes as before. A stale-epoch completion (the scheduler's cache epoch
moved while every rank copied successfully) keeps the pre-existing handling.

**Rank evidence (SYMMETRY bar).** Two ledgers, neither built from the
scheduler's metadata (identical on every rank by construction, so it proves
only that every rank bound every step):

- ``RankParticipation`` (scheduler): every ISSUED load and demotion
  transaction by its full key ``(epoch, txn, batch)`` until it resolves
  (``outstanding``: a transaction no rank ever reported stays visible), and
  every per-rank ``(ok, quiescent)`` report as it arrives in
  ``update_connector_output``, before any ownership or epoch filter. Per
  rank: ok / failed per kind and an order-independent digest of its
  ``(kind, epoch, txn, batch, ok)`` reports; its repeated reports, its late
  ones (a replay after the transaction resolved or was retired) and its
  bad-key ones (wrong epoch, wrong batch or unknown txn: never applied, so a
  wrong-batch report cannot retire a request). ``symmetric()`` is false while
  anything is outstanding, partial, repeated, late or mis-keyed, or the
  ranks' counts or digests differ.
- ``RankTxnLedger`` (worker): the copies this rank actually SUBMITTED to its
  copy backend (``start_load_kv`` / ``wait_for_save``: transactions, rows and
  a digest of (event, epoch, GPU ids, host ids)), and the outcomes it reported
  (ok / failed and a digest of (kind, epoch, event, ok)). ``open`` counts
  submitted copies with no outcome yet and ``orphans`` the outcomes of a copy
  this rank never submitted (an event retired by the high-water mark without
  a copy). The submitted fields are taken at bind time, before the step's
  copies, so a ``step=N`` line is comparable across ranks; outcome fields drain
  on each rank's own timing and are comparable only on the ``step=final``
  line, which is logged at shutdown after every copy was synchronised and its
  outcome drained (``drained=1``; open must be 0 there). The final outcome
  digest of rank r equals the scheduler's digest for rank r only if no report
  was lost (the last step's reports never reach a scheduler that is shutting
  down, so compare it against an idle-server line).

**Reconciliation (idle cutoff).** Each worker sends its ledger snapshot in
its worker metadata (``rank_ledgers``). When nothing is outstanding or
partial and the tier has no transfer queued or in flight, the scheduler logs
``host-tier idle cutoff: ... mismatches=N symmetric=0|1 reconciled=0|1``
once per state: every rank's emitted outcomes (per kind ok / failed and the
outcome digest) must equal what arrived for it, its ``open`` and ``orphans``
must be 0, and it must have submitted exactly the transactions and rows the
scheduler issued. The shutdown evidence logs the same line at
``step=final``; equal issued counts on the last idle cutoff and the final
line show nothing was issued after the cutoff.

Host-row eviction is a scheduler decision (one directory), so there is no
per-rank eviction to count.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

COMMIT, UNWIND, STALE = "commit", "unwind", "stale"
_FINAL_CAP = 8192
LEDGER_EVERY_STEPS = 512
_MASK = (1 << 64) - 1


class ReceiveQuorum:
    """Scheduler side: the load transaction decides when a receive is final."""

    def __init__(self, strict: bool = False) -> None:
        # The qualified NemoChonk geometry: a
        # receive of a live transaction no rank reported is HELD (fail
        # closed: it waits for its reports or the transfer timeout's engine
        # stop) instead of finishing on the bare receive count.
        self.strict = bool(strict)
        # request id -> whether the scheduler saw it in failed_recving.
        self.held: dict[str, bool] = {}
        self._release: set[str] = set()
        # request id -> outcome of its final transaction, for a receive count
        # that arrives later (bounded: a cancelled consumer never counts).
        self._final: OrderedDict[str, str] = OrderedDict()
        self.holds = 0
        self.released = 0
        # Receives of an issued DMA that finished with no transaction report
        # from any rank (the legacy count path; a real worker always sends
        # both from one step, so a box run expects 0).
        self.untracked = 0

    # -- request side -----------------------------------------------------
    def on_issue(self, req_id: str) -> None:
        """A load for ``req_id`` was issued: any final outcome kept for an
        earlier restore of the same request is stale (its receive count never
        arrived, e.g. after the aggregator kept a residue from a duplicate) and
        must not judge this restore's receive."""
        self._final.pop(req_id, None)

    def counters(self) -> dict[str, int]:
        """Cumulative, for the tier's ``SimpleCPU tier plans:`` line and the
        census events metric (``TierRuntime.extra_counters``). The box kit
        requires ``recv_untracked == 0``, and ``recv_held_now == 0`` (on
        ``line``) at the end of a run."""
        return {
            "recv_holds": self.holds,
            "recv_released": self.released,
            "recv_untracked": self.untracked,
        }

    def line(self) -> str:
        return "host-tier receive quorum: " + " ".join(
            f"{k}={v}"
            for k, v in (*self.counters().items(), ("recv_held_now", len(self.held)))
        )

    # -- transaction side -------------------------------------------------
    def on_txn_final(self, req_id: str, outcome: str) -> None:
        """``req_id``'s last load transaction resolved (COMMIT, UNWIND or
        STALE). A withheld receive is released if the scheduler's view agrees,
        else the engine stops."""
        if req_id in self.held:
            failed_seen = self.held.pop(req_id)
            _check(req_id, outcome, failed_seen, "withheld receive")
            self._release.add(req_id)
            self.released += 1
            return
        self._final[req_id] = outcome
        self._final.move_to_end(req_id)
        while len(self._final) > _FINAL_CAP:
            self._final.popitem(last=False)

    def release_into(self, connector_output: Any) -> None:
        """Surface the receives whose transaction resolved since they were
        withheld, in this step's ``finished_recving``."""
        if not self._release:
            return
        released, self._release = self._release, set()
        if connector_output.finished_recving is None:
            connector_output.finished_recving = set()
        connector_output.finished_recving.update(released)

    # -- receive-count side -----------------------------------------------
    def admit(
        self,
        req_id: str,
        txn_key: tuple[int, int, int] | None,
        resolved: Any,
        failed_seen: bool,
        pending: Any = (),
    ) -> bool:
        """Whether the receive count for ``req_id`` may finish its wait now.

        ``txn_key``: its issued DMA transaction (None for a no-DMA notice or
        a request already retired by its transaction); ``resolved``: the
        manager's resolved-key set; ``pending``: its partially reported
        transactions; ``failed_seen``: the request is in this step's
        ``failed_recving``. A transaction no rank reported at all keeps the
        legacy count path (counted in ``untracked``), or with ``strict``
        is held like a partial one (and still counted in ``untracked``)."""
        unreported = (
            txn_key is not None and txn_key not in resolved and txn_key not in pending
        )
        if unreported:
            self.untracked += 1
            if self.untracked == 1:
                logger.warning(
                    "host-RAM KV tier: request %s was counted received with no "
                    "load transaction report from any rank (txn %s); it "
                    "finishes on the bare receive count (held instead on the "
                    "qualified NemoChonk geometry). A box run expects "
                    "recv_untracked == 0 (logged once)",
                    req_id,
                    txn_key,
                )
        if (unreported and self.strict) or (
            not unreported and txn_key is not None and txn_key not in resolved
        ):
            # Counted complete before every rank acked: keep it waiting,
            # leased, until the transaction resolves.
            first = req_id not in self.held
            self.held[req_id] = self.held.get(req_id, False) or failed_seen
            if first:
                self.holds += 1
                logger.warning(
                    "host-RAM KV tier: request %s was counted received before "
                    "its load transaction %s resolved on every rank; held "
                    "until it does",
                    req_id,
                    txn_key,
                )
            return False
        outcome = self._final.pop(req_id, None)
        if outcome is not None:
            _check(req_id, outcome, failed_seen, "receive")
        return True


def _check(req_id: str, outcome: str, failed_seen: bool, what: str) -> None:
    if outcome == UNWIND and not failed_seen:
        raise RuntimeError(
            f"host-RAM KV tier: {what} of request {req_id} finished as a "
            "success, but its load transaction UNWOUND (a rank's copy "
            "failed); the scheduler would compute on a partial restore. "
            "Engine stopped (fail closed)"
        )
    if outcome == COMMIT and failed_seen:
        raise RuntimeError(
            f"host-RAM KV tier: {what} of request {req_id} was reported "
            "failed, but its load transaction COMMITTED on every rank; the "
            "per-rank reports disagree. Engine stopped (fail closed)"
        )


def txn_outcome(unwound: bool, failed: bool) -> str:
    return UNWIND if unwound else STALE if failed else COMMIT


def stuck_transfers(manager: Any, now: float, timeout_s: float) -> list[str]:
    """The issued transfers older than ``timeout_s``, each with the ranks
    that have not reported, for the fail-stop message."""
    out: list[str] = []
    world = manager._expected_worker_count
    for event, start in manager._store_issued_at.items():
        if now - start > timeout_s:
            out.append(f"store txn {event} ({now - start:.0f} s)")
    for req_id, state in manager._ready_promotions.items():
        # Its transaction already resolved on every rank; it waits for the
        # promotion's followers.
        if state.issued_at is not None and now - state.issued_at > timeout_s:
            out.append(
                f"ready promotion of {req_id} ({now - state.issued_at:.0f} s; "
                "resolved, waiting for followers)"
            )
    states = (
        *manager._reqs_to_load.items(),
        *manager._abandoned_reqs_to_load.items(),
    )
    for req_id, state in states:
        if state.issued_at is None or now - state.issued_at <= timeout_s:
            continue
        key = manager.load_txn_key(req_id)
        acks = manager._load_acks.get(key) if key is not None else None
        seen = set(acks.ranks) if acks is not None else set()
        quiet = {r for r, (_, q) in acks.ranks.items() if q} if acks else set()
        missing = sorted(set(range(world)) - seen)
        busy = sorted(seen - quiet)
        out.append(
            f"load of {req_id} txn {key} ({now - state.issued_at:.0f} s; "
            f"ranks not reported {missing}, not quiescent {busy})"
        )
    return out


def _digest(*parts: Any) -> int:
    h = hashlib.blake2b(repr(parts).encode(), digest_size=8)
    return int.from_bytes(h.digest(), "little")


def report_digest(kind: str, epoch: int, event: int, batch: int, ok: bool) -> int:
    """One per-rank transaction report, as the worker emits it and the
    scheduler resolves it (both sides use this, so they compare)."""
    return _digest(kind, int(epoch), int(event), int(batch), bool(ok))


class RankParticipation:
    """Scheduler side: every issued transaction and each rank's reports of it
    (see module doc).

    - ``issue`` / ``settle``: the full key ``(epoch, txn, batch)`` of every
      issued load and demotion transaction until it resolves. ``outstanding``
      counts the issued ones not yet resolved, so a transaction no rank ever
      reported stays visible.
    - ``receive``: every per-rank report AS IT ARRIVED (before any ownership
      or epoch filter), folded per rank into ok / failed counts and a digest
      of ``(kind, epoch, txn, batch, ok)``; this is what each worker's own
      ``RankTxnLedger`` outcome fields must equal (``reconcile``). A report is
      also classed: ``repeats`` (a rank reporting an open transaction again),
      ``late`` (a transaction already resolved or retired: a replay) and
      ``bad_keys`` (no issued transaction has that full key: wrong epoch,
      wrong batch or unknown txn). A bad-key report is never applied.
    - ``resolved``: the final per-rank ``(ok, _)`` of each resolved
      transaction (the earlier evidence, kept).
    - ``worker``: each rank's latest ledger snapshot, carried in its worker
      metadata (``rank_ledgers``).
    """

    KINDS = ("load", "store")
    _DONE_CAP = 8192

    def __init__(self, world: int) -> None:
        self.world = world
        self.resolved_txns = dict.fromkeys(self.KINDS, 0)
        self.ok = {k: [0] * world for k in self.KINDS}
        self.failed = {k: [0] * world for k in self.KINDS}
        self.repeats = [0] * world
        self.late = [0] * world
        self.bad_keys = [0] * world
        self.foreign = 0  # reports naming a rank outside the world
        self.digest = [0] * world
        # Reports as they arrived, per rank (the reconcile side).
        self.rx_ok = {k: [0] * world for k in self.KINDS}
        self.rx_failed = {k: [0] * world for k in self.KINDS}
        self.rx_digest = [0] * world
        # Issued transactions: txn id -> full key, until resolved.
        self.issued = dict.fromkeys(self.KINDS, 0)
        self.issued_rows = dict.fromkeys(self.KINDS, 0)
        self.open: dict[str, dict[int, tuple[int, int, int]]] = {
            k: {} for k in self.KINDS
        }
        self._done: dict[str, OrderedDict] = {k: OrderedDict() for k in self.KINDS}
        self.worker: dict[int, dict[str, int]] = {}
        self.cutoffs = 0
        self._cutoff_sig: tuple | None = None
        # demotion txn -> the cache epoch its accepted reports carried.
        self._store_epoch: dict[int, int] = {}
        # demotion txn -> ranks that sent any typed store report for that txn
        # (accepted or rejected), so a later bare legacy ack cannot rescue a
        # rejected rank or fabricate quiescence on non-strict lanes.
        self._store_typed: dict[int, set[int]] = {}

    # -- issue / settle ----------------------------------------------------
    def issue(self, kind: str, key: tuple[int, int, int], rows: int) -> None:
        self.issued[kind] += 1
        self.issued_rows[kind] += int(rows)
        self.open[kind][int(key[1])] = (int(key[0]), int(key[1]), int(key[2]))

    def settle(self, kind: str, txn: int) -> None:
        if kind == "store":
            self._store_typed.pop(int(txn), None)
        if self.open[kind].pop(int(txn), None) is not None:
            done = self._done[kind]
            done[int(txn)] = None
            while len(done) > self._DONE_CAP:
                done.popitem(last=False)

    def note_store_typed(self, txn: int, ranks: Iterable[int]) -> None:
        self._store_typed.setdefault(int(txn), set()).update(ranks)

    def typed_store_ranks(self, txn: int) -> frozenset[int]:
        return frozenset(self._store_typed.get(int(txn), ()))

    def note_bare_legacy_store(self, rank: int) -> None:
        """A bare legacy ``store_ack_ranks`` entry refused without an
        accompanying typed store report."""
        if not 0 <= rank < self.world:
            self.foreign += 1
        else:
            self.bad_keys[rank] += 1

    def issued_key(self, kind: str, txn: int) -> tuple[int, int, int] | None:
        return self.open[kind].get(int(txn))

    def key_is_open(self, kind: str, key: tuple[int, int, int]) -> bool:
        """``key`` is exactly the full key of an issued, unresolved txn."""
        return self.open[kind].get(int(key[1])) == tuple(int(x) for x in key)

    def outstanding(self) -> dict[str, int]:
        return {k: len(self.open[k]) for k in self.KINDS}

    # -- reports -----------------------------------------------------------
    def receive(
        self, kind: str, rank: int, key: tuple[int, int, int], ok: bool, cls: str
    ) -> None:
        """One rank's report of ``key`` as it arrived. ``cls``: "new",
        "repeat", "late" or "bad"."""
        if not 0 <= rank < self.world:
            self.foreign += 1
            return
        (self.rx_ok if ok else self.rx_failed)[kind][rank] += 1
        epoch, txn, batch = key
        self.rx_digest[rank] = (
            self.rx_digest[rank] + report_digest(kind, epoch, txn, batch, ok)
        ) & _MASK
        if cls == "repeat":
            self.repeats[rank] += 1
        elif cls == "late":
            self.late[rank] += 1
        elif cls == "bad":
            self.bad_keys[rank] += 1

    def classify(
        self, kind: str, key: tuple[int, int, int], rank_seen: bool
    ) -> str:
        if self.key_is_open(kind, key):
            return "repeat" if rank_seen else "new"
        if int(key[1]) in self._done[kind] and int(key[1]) not in self.open[kind]:
            return "late"
        return "bad"

    def arrival(self, rank: int, repeated: bool) -> None:
        """Legacy hook (kept for callers outside the tier path)."""
        if not 0 <= rank < self.world:
            self.foreign += 1
        elif repeated:
            self.repeats[rank] += 1

    def resolved(
        self, kind: str, key: tuple[int, int, int], ranks: dict[int, tuple[bool, bool]]
    ) -> None:
        self.resolved_txns[kind] += 1
        epoch, event, batch = key
        self.settle(kind, event)
        for rank, (ok, _) in ranks.items():
            if not 0 <= rank < self.world:
                continue
            (self.ok if ok else self.failed)[kind][rank] += 1
            self.digest[rank] = (
                self.digest[rank] + report_digest(kind, epoch, event, batch, ok)
            ) & _MASK

    def missing(self, pending: Iterable[tuple[str, Any, Iterable[int]]]) -> list[int]:
        """Per rank, the partially reported transactions it is missing from."""
        out = [0] * self.world
        for _, _, ranks in pending:
            seen = set(ranks)
            for r in range(self.world):
                if r not in seen:
                    out[r] += 1
        return out

    def asymmetries(self, pending=()) -> list[str]:
        """What breaks the SYMMETRY bar; empty when every issued transaction
        resolved, every rank reported the same outcomes of the same
        transactions exactly once, and no report was late or mis-keyed."""
        pending = list(pending)
        out: list[str] = []
        for kind in self.KINDS:
            for name, vals in (
                ("ok", self.ok[kind]),
                ("failed", self.failed[kind]),
                ("rx_ok", self.rx_ok[kind]),
                ("rx_failed", self.rx_failed[kind]),
            ):
                if len(set(vals)) > 1:
                    out.append(f"{kind}_{name}={vals}")
        for name, vals in (("digest", self.digest), ("rx_digest", self.rx_digest)):
            if len(set(vals)) > 1:
                out.append(
                    f"{name}s differ [" + ",".join(f"{d:016x}" for d in vals) + "]"
                )
        for name in ("repeats", "late", "bad_keys"):
            if any(getattr(self, name)):
                out.append(f"{name}={getattr(self, name)}")
        if self.foreign:
            out.append(f"foreign={self.foreign}")
        if pending:
            out.append(f"partial={len(pending)} missing={self.missing(pending)}")
        outstanding = self.outstanding()
        if any(outstanding.values()):
            out.append(
                "outstanding " + " ".join(f"{k}={v}" for k, v in outstanding.items())
            )
        return out

    def symmetric(self, pending=()) -> bool:
        return not self.asymmetries(pending)

    def reconcile(self) -> list[str]:
        """Each worker's latest ledger snapshot against this scheduler's
        record of that rank: the reports it emitted equal the reports that
        arrived (per kind ok / failed and the outcome digest), every copy it
        submitted has an outcome (open 0, orphans 0), and it submitted
        exactly the transactions and rows the scheduler issued. Empty when
        every rank reconciles."""
        out: list[str] = []
        missing = [r for r in range(self.world) if r not in self.worker]
        if missing:
            out.append(f"no_ledger={missing}")
        for r in sorted(self.worker):
            if not 0 <= r < self.world:
                out.append(f"r{r}:foreign")
                continue
            w = self.worker[r]
            want = {
                "outcome_digest": self.rx_digest[r],
                "open": 0,
                "orphans": 0,
            }
            for kind in self.KINDS:
                want[f"{kind}_ok"] = self.rx_ok[kind][r]
                want[f"{kind}_failed"] = self.rx_failed[kind][r]
                want[f"{kind}_txns"] = self.issued[kind]
                want[f"{kind}_rows"] = self.issued_rows[kind]
            for name, value in want.items():
                if w.get(name) != value:
                    out.append(f"r{r}:{name}={w.get(name)}!={value}")
        return out

    def line(self, step: int | str, pending=()) -> str:
        pending = list(pending)
        parts = [f"host-tier rank participation: step={step} world={self.world}"]
        for kind in self.KINDS:
            parts.append(
                f"{kind}_txns={self.resolved_txns[kind]} "
                f"{kind}_ok={self.ok[kind]} {kind}_failed={self.failed[kind]}"
            )
        parts.append(
            f"repeats={self.repeats} late={self.late} bad_keys={self.bad_keys} "
            f"foreign={self.foreign}"
        )
        parts.append("digest=[" + ",".join(f"{d:016x}" for d in self.digest) + "]")
        parts.append(f"partial={len(pending)} missing={self.missing(pending)}")
        out = self.outstanding()
        parts.append(
            f"issued_load={self.issued['load']} issued_store={self.issued['store']} "
            f"outstanding_load={out['load']} outstanding_store={out['store']}"
        )
        parts.append(f"symmetric={int(self.symmetric(pending))}")
        return " ".join(parts)

    def cutoff_line(self, step: int | str, pending=()) -> str:
        """The reconciliation line (``host-tier idle cutoff:``): taken when
        nothing is issued and unresolved, nothing is partially reported and
        the tier has no transfer queued or in flight, or at shutdown
        (``step=final``). ``reconciled=1`` is the bar."""
        pending = list(pending)
        out = self.outstanding()
        problems = self.reconcile()
        asym = self.asymmetries(pending)
        parts = [
            f"host-tier idle cutoff: step={step} world={self.world}",
            f"ranks={sorted(self.worker)}",
            f"issued_load={self.issued['load']} issued_store={self.issued['store']}",
            f"issued_load_rows={self.issued_rows['load']} "
            f"issued_store_rows={self.issued_rows['store']}",
            f"outstanding_load={out['load']} outstanding_store={out['store']}",
            f"partial={len(pending)}",
        ]
        for kind in self.KINDS:
            parts.append(
                f"rx_{kind}_ok={self.rx_ok[kind]} rx_{kind}_failed={self.rx_failed[kind]}"
            )
        parts.append(
            f"repeats={self.repeats} late={self.late} bad_keys={self.bad_keys}"
        )
        parts.append(
            "rx_digest=[" + ",".join(f"{d:016x}" for d in self.rx_digest) + "]"
        )
        parts.append(f"mismatches={len(problems)}")
        if problems:
            parts.append("recon=[" + ";".join(problems[:16]) + "]")
        parts.append(f"symmetric={int(not asym)}")
        parts.append(f"reconciled={int(not asym and not problems)}")
        return " ".join(parts)


class RankTxnLedger:
    """Worker side: the copies this rank submitted and the outcomes it
    reported (see module doc)."""

    FIELDS = (
        "store_txns",
        "store_rows",
        "load_txns",
        "load_rows",
        "store_ok",
        "store_failed",
        "load_ok",
        "load_failed",
        "orphans",
    )

    def __init__(self, rank: int, every: int = LEDGER_EVERY_STEPS) -> None:
        self.rank = rank
        self.every = every
        self.counts = dict.fromkeys(self.FIELDS, 0)
        self.store_digest = 0
        self.load_digest = 0
        self.outcome_digest = 0
        # (kind, epoch, event) submitted and not yet reported.
        self._open: dict[tuple[str, int, int], None] = {}
        self.drained = False
        self._last_logged: tuple | None = None

    def submitted(
        self,
        is_store: bool,
        event: int,
        epoch: int,
        gpu_ids: Iterable[int],
        cpu_ids: Iterable[int],
    ) -> None:
        """A copy handed to this rank's copy backend (or to the fused disk
        op), with the rows it was handed."""
        gpu, cpu = tuple(gpu_ids), tuple(cpu_ids)
        d = _digest(event, epoch, gpu, cpu)
        kind = "store" if is_store else "load"
        self.counts[f"{kind}_txns"] += 1
        self.counts[f"{kind}_rows"] += len(cpu)
        if is_store:
            self.store_digest = (self.store_digest + d) & _MASK
        else:
            self.load_digest = (self.load_digest + d) & _MASK
        self._open[(kind, int(epoch), int(event))] = None

    def outcome(self, is_store: bool, epoch: int, event: int, ok: bool) -> None:
        """An outcome this rank reported to the scheduler."""
        kind = "store" if is_store else "load"
        self.counts[f"{kind}_{'ok' if ok else 'failed'}"] += 1
        self.outcome_digest = (
            self.outcome_digest + report_digest(kind, epoch, event, 0, ok)
        ) & _MASK
        if self._open.pop((kind, int(epoch), int(event)), _MISSING) is _MISSING:
            self.counts["orphans"] += 1

    def snapshot(self) -> dict[str, int]:
        return dict(
            self.counts,
            store_digest=self.store_digest,
            load_digest=self.load_digest,
            outcome_digest=self.outcome_digest,
            open=len(self._open),
        )

    def line(self, step: int | str) -> str:
        c = self.counts
        return (
            f"host-tier rank ledger: rank={self.rank} step={step} "
            + " ".join(f"{k}={c[k]}" for k in self.FIELDS)
            + f" open={len(self._open)}"
            f" store_digest={self.store_digest:016x}"
            f" load_digest={self.load_digest:016x}"
            f" outcome_digest={self.outcome_digest:016x}"
            f" drained={int(self.drained)}"
        )

    def maybe_log(self, step: int | None, *, force: bool = False) -> str | None:
        """Log on every ``every``-th scheduled step (the same steps on every
        rank) or when forced (shutdown, after the drain); never twice for one
        state."""
        if not force and (step is None or step <= 0 or step % self.every):
            return None
        state = (
            step,
            tuple(self.counts.values()),
            self.store_digest,
            self.load_digest,
            self.outcome_digest,
            len(self._open),
            self.drained,
        )
        if state == self._last_logged:
            return None
        self._last_logged = state
        text = self.line("final" if force else step)
        logger.info("%s", text)
        return text


_MISSING = object()


# -- manager hooks (scheduler side; kept here so manager.py stays thin) -------
def participation(manager: Any) -> RankParticipation:
    """The manager's ``RankParticipation``, sized to its current world."""
    world = getattr(manager, "_expected_worker_count", None) or getattr(
        getattr(manager, "writeback", None), "world_size", 1
    )
    rp = getattr(manager, "rank_participation", None)
    if rp is None or rp.world != world:
        rp = manager.rank_participation = RankParticipation(world)
    return rp


def note_issued(manager: Any, kind: str, key: tuple[int, int, int], rows: int) -> None:
    """A load or demotion transaction was issued with full key ``key``."""
    participation(manager).issue(kind, key, rows)


def note_load_reports(manager: Any, key: tuple[int, int, int], reports: dict) -> bool:
    """Before ``report_load_txn`` applies one step's reports of ``key``:
    every report is recorded as it arrived. Returns False for a key that is
    not exactly an issued, unresolved load (wrong epoch or batch, unknown or
    already retired): those reports are counted (``bad_keys`` / ``late``) and
    never applied, so they cannot retire a request."""
    rp = participation(manager)
    acks = manager._load_acks.get(key)
    for rank, (ok, _) in reports.items():
        seen = acks is not None and rank in acks.ranks
        rp.receive("load", rank, key, ok, rp.classify("load", key, seen))
    return rp.key_is_open("load", key)


def load_key_ok(manager: Any, key: tuple[int, int, int]) -> bool:
    """``report_load_txn``'s guard: on the tier, only the full issued key of
    an unresolved load resolves anything."""
    rp = getattr(manager, "rank_participation", None)
    if rp is None or rp.key_is_open("load", key):
        return True
    manager.txn_report_mismatches += 1
    return False


def store_key_ok(manager: Any, transfer: Any, key: tuple[int, int, int]) -> bool:
    """A demotion report's full key against the issued one (the transfer's
    cache epoch, batch 0)."""
    rp = getattr(manager, "rank_participation", None)
    issued = rp.issued_key("store", key[1]) if rp is not None else None
    if issued is not None:
        return tuple(key) == issued
    return key[2] == 0 and (transfer is None or key[0] == transfer.cache_epoch)


def note_store_reports(manager: Any, event_idx: int, meta: Any) -> None:
    """Before ``WriteBack.report`` applies one step's reports of a demotion
    transaction it owns: every typed report is recorded as it arrived and
    classed (a wrong epoch or batch is a bad key, and the manager drops it)."""
    rp = participation(manager)
    txn = manager.writeback.txns.get(event_idx)
    acks = txn.acks if txn is not None else None
    for key, ranks in meta.store_reports.items():
        if key[1] != event_idx:
            continue
        for rank, (ok, _) in ranks.items():
            seen = acks is not None and rank in acks.ranks
            cls = rp.classify("store", key, seen)
            if cls == "new" and acks is not None:
                rp._store_epoch[event_idx] = key[0]
            rp.receive("store", rank, key, ok, cls)


def collect_store_reports(
    manager: Any, event_idx: int, transfer: Any, meta: Any
) -> tuple[list[tuple[int, bool, bool]], int]:
    """Collect per-rank ``(rank, ok, quiescent)`` reports for owned demotion
    transaction ``event_idx``, recording per-rank evidence first.

    Returns ``(reports, dropped)``.

    On the qualified NemoChonk geometry (``recv_quorum.strict``), every rank
    must provide an accepted typed full-key outcome in ``meta.store_reports``:
    the legacy ``store_ack_ranks`` fallback is never used, so neither a
    wrong-event typed failure nor a subsequent bare legacy ack can synthesize
    ``(rank, True, True)`` and publish an unverified store.

    On other lanes, legacy ``store_ack_ranks`` remains accepted for test
    harnesses that omit ``store_reports``, except for any rank that sent a
    typed report in this update (under any event) or previously sent a typed
    report for ``event_idx``.
    """
    note_store_reports(manager, event_idx, meta)
    rp = participation(manager)
    strict = bool(
        getattr(getattr(manager, "recv_quorum", None), "strict", False)
    )
    reports: list[tuple[int, bool, bool]] = []
    dropped = 0
    typed_for_event: set[int] = set()
    typed_any: set[int] = set()
    for (epoch, txn, batch), ranks in meta.store_reports.items():
        typed_any.update(ranks)
        if txn != event_idx:
            continue
        typed_for_event.update(ranks)
        rp.note_store_typed(event_idx, ranks)
        if not store_key_ok(manager, transfer, (epoch, txn, batch)):
            # A report from another cache epoch (or batch) proves nothing.
            manager.txn_report_mismatches += 1
            dropped += 1
            continue
        reports.extend((r, ok, quiet) for r, (ok, quiet) in ranks.items())

    legacy = meta.store_ack_ranks.get(event_idx)
    if legacy is not None:
        if strict:
            for r in sorted(legacy):
                if r in typed_for_event:
                    continue
                # Strict NemoChonk: never fall back to bare legacy acks.
                # Ownership and pins stay held until valid typed full-key
                # reports arrive (or the transfer timeout stops the engine).
                dropped += 1
                manager.txn_report_mismatches += 1
                rp.note_bare_legacy_store(r)
        else:
            blocked = typed_any | rp.typed_store_ranks(event_idx)
            for r in sorted(legacy):
                if r in blocked:
                    if r not in typed_for_event:
                        dropped += 1
                        manager.txn_report_mismatches += 1
                        rp.note_bare_legacy_store(r)
                else:
                    reports.append((r, True, True))
    return reports, dropped


def note_unowned_store(manager: Any, event_idx: int, meta: Any) -> None:
    """Reports of a demotion transaction the write-back no longer (or never)
    owned: a replay after retirement (``late``) or an unknown txn
    (``bad_keys``), counted before the ownership filter drops them (
    astra re-check F1). A bare legacy ack with no typed report counts too."""
    rp = participation(manager)
    typed: set[int] = set()
    for key, ranks in meta.store_reports.items():
        if key[1] != event_idx:
            continue
        for rank, (ok, _) in ranks.items():
            typed.add(rank)
            rp.receive("store", rank, key, ok, rp.classify("store", key, False))
    for rank in meta.store_ack_ranks.get(event_idx, ()):
        if rank not in typed and 0 <= rank < rp.world:
            if event_idx in rp._done["store"]:
                rp.late[rank] += 1
            else:
                rp.bad_keys[rank] += 1


def note_worker_ledgers(manager: Any, meta: Any) -> None:
    """Each rank's ledger snapshot carried in this step's worker metadata."""
    snaps = getattr(meta, "rank_ledgers", None)
    if snaps:
        participation(manager).worker.update(snaps)


def note_store_resolved(manager: Any, event_idx: int) -> None:
    """A demotion transaction resolved (COMMIT or UNWIND)."""
    rp = participation(manager)
    txn = manager.writeback.txns.get(event_idx)
    if txn is None or txn.acks is None:
        rp.settle("store", event_idx)
        return
    epoch = rp._store_epoch.pop(event_idx, txn.acks.epoch)
    rp.resolved("store", (epoch, event_idx, txn.acks.batch), txn.acks.ranks)


def maybe_cutoff(manager: Any) -> str | None:
    """After a step's reports were applied: when nothing is issued and
    unresolved, nothing is partially reported, the tier has no transfer
    queued or in flight and every rank sent its ledger, log the
    reconciliation line once per state (the post-drain snapshot a box kit
    judges; the last one before shutdown is the idle cutoff)."""
    rp = getattr(manager, "rank_participation", None)
    if rp is None or any(rp.outstanding().values()):
        return None
    pending = pending_reports(manager)
    if pending or manager.has_pending_stores() or len(rp.worker) < rp.world:
        return None
    sig = (
        tuple(rp.issued.values()),
        tuple(tuple(v) for v in rp.rx_ok.values()),
        tuple(tuple(v) for v in rp.rx_failed.values()),
        tuple(rp.rx_digest),
        tuple(rp.late),
        tuple(rp.bad_keys),
        tuple(rp.repeats),
        tuple(sorted((r, tuple(sorted(w.items()))) for r, w in rp.worker.items())),
    )
    if sig == rp._cutoff_sig:
        return None
    rp._cutoff_sig = sig
    rp.cutoffs += 1
    text = rp.cutoff_line(getattr(manager, "_sched_step", 0), pending)
    logger.info("%s", text)
    return text


def pending_reports(manager: Any) -> list[tuple[str, Any, tuple[int, ...]]]:
    """The partially reported transactions: some rank reported, not all."""
    out: list[tuple[str, Any, tuple[int, ...]]] = []
    for key, acks in getattr(manager, "_load_acks", {}).items():
        out.append(("load", key, tuple(acks.ranks)))
    wb = getattr(manager, "writeback", None)
    if wb is not None:
        for txn_id, txn in wb.txns.items():
            if txn.acks is not None and txn.acks.ranks:
                out.append(("store", txn_id, tuple(txn.acks.ranks)))
    return out


def log_evidence(manager: Any, step: int | str) -> tuple[str, str]:
    """The participation line and the receive-quorum line, at the tier log
    cadence and at scheduler shutdown (``step="final"``)."""
    rp = participation(manager)
    pending = pending_reports(manager)
    part = rp.line(step, pending)
    logger.info("%s", part)
    if step == "final":
        logger.info("%s", rp.cutoff_line(step, pending))
    quorum = getattr(manager, "recv_quorum", None)
    recv = quorum.line() + f" step={step}" if quorum is not None else ""
    if recv:
        logger.info("%s", recv)
    return part, recv


def final_evidence(manager: Any) -> None:
    """Scheduler shutdown: the last participation and receive-quorum lines.
    Never raises (teardown path)."""
    if manager is None or getattr(manager, "tier_runtime", None) is None:
        return
    try:
        log_evidence(manager, "final")
    except Exception:  # noqa: BLE001 - teardown goes on
        logger.exception("host-tier rank evidence: final line failed")
