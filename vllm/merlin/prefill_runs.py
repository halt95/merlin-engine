# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Prefill runs. ``VLLM_MERLIN_PREFILL_RUNS``, strict 0/1, default off.

With pipeline parallelism a decoding session advances once every ``pp_size``
steps, and a step that carries prefill tokens runs eagerly and costs several
times a graphed decode-only step. While a long cold prompt prefills, every
step carries a chunk, so the sessions that ride along keep only a small share
of their decode speed whatever the chunk size. Taking the chunk out of single
steps does not help either: an isolated chunk exposes the whole pipeline
latency, so the prompt's first token takes about twice as long.

With the switch on, the scheduler time-slices instead:

* A step's prefill tokens (running chunks and admissions together) never
  exceed ``CHUNK_TOKENS`` (Q). Run with ``--max-num-batched-tokens`` at least
  Q + max_num_seqs x (1 + speculative tokens): the headroom above Q is for
  decode rows only, so riding decoders never shrink a chunk and a chunk
  stays on the Mamba block grid (no short "runt" step before each block
  boundary). Without decoders a step therefore schedules what an engine
  with a budget of Q schedules (the adaptive threshold floor included),
  except that an admission with one token left (a full prefix-cache hit or
  a landed restore, padded to its verify rows) is a decode row and takes the
  headroom instead of the cap.
* A long prefill (more than ``CHUNKS`` x Q tokens left when first seen) is
  time-sliced while at least one session decodes: it advances in a run of
  ``CHUNKS`` (P) consecutive full chunks, with the decoders riding on the
  steps their pipeline cadence allows, then waits for a decode-only window.
* The window lasts ``rounds`` decoder rounds (one round = every decoder
  decodes once), counted in scheduled decode rows, never in time:

      f_n    = DECODE_SHARE / (number of pending long prefills)
      rounds = round(f_n / (1 - f_n) x (P + fill) x prefill_tick / decode_round)

  where ``TICK_COSTS`` = "prefill_tick ms,decode_round ms,fill ticks" are
  per-profile constants measured offline. The runs read no timer: their
  decisions follow from the scheduler-visible arrivals, completions and
  cache state (other admission rules keep their own timeouts).
* One long prefill holds the runs at a time (the first in ``running`` order);
  other long prefills, running or waiting, wait for it.
* A long prefill's step is all or nothing: it takes min(Q, left) tokens or it
  waits. A short prefill (a new turn, a late session, a landed restore)
  is scheduled ahead of it and delays it by whole steps; it is never resized.
* While the prefill runs, the long-prefill token threshold does not apply
  (the runs replace it); it applies as before whenever runs are inactive.

``IDLE_CHUNK_TOKENS`` (W, default 0 = off) widens the step while no
session decodes: nobody waits for a decode step then, and one step of 2,048
prompt tokens takes less time than two of 1,024. As soon as a request decodes,
the steps scheduled from then on are back at Q (up to a pipeline's worth of
wide steps may still be in flight). W is a whole multiple of Q, and the budget
must hold W plus the decode headroom. The long-prefill threshold of a wide step
grows to an equal share of W in whole thresholds, else two prompts would leave
half of it empty. A request's chunk ends stay on the Mamba block grid.
A lone request takes wide steps only if it can fill them and at least two follow
each other; else it takes steps of Q as without W. Two steps of Q overlap on the
pipeline stages, while a single wide step, or one the scheduler cuts (the prompt
ends, or a stop at a block boundary, a shared prefix or the prompt's last
reusable position lies inside), leaves a stage waiting; below W it isn't split
over the TP pair either (qwen4_hcsp_prefill). On Flash-Next (four RTX 3090,
2026-12-30) prompts of 2,100 to 4,096 tokens, with one wide step each, had their
first token up to 7 % later than with steps of Q; from two on it came no later.

``DECODE_SHARE=0`` keeps only the first point (the per-step prefill cap with
decode headroom): no runs, no windows.

Start-up refuses combinations that would fight over the same steps: the
decode-first budget (``VLLM_MERLIN_DECODE_FIRST``), a prefill schedule
interval above 1 and data parallelism; it also refuses a scheduled- or
batched-token budget without the decode headroom above Q, a chunk or a
nonzero long-prefill threshold below ``MIN_PREFILL_TOKENS``, a chunk that does
not tile the Mamba block, a chunk below the drafter's prefill lookahead (a
tail of Q+1..lookahead tokens could never be scheduled), chunked prefill off
with prompts longer than Q, whole multimodal items
(``--disable-chunked-mm-input``), bounded prefix replay, and tick costs or a
share that give no decoder round per window or one too large to count.

One long prefill holds the runs: the first in ``running`` order (after a
preemption another running long prefill may take over). A steady stream of
short prefills keeps it waiting, by the short-first rule, without a bound
unless ``AGE`` (N, default 0 = off) is set: every step a long prefill waits
only because of short ones counts one, every chunk it still gets takes N off,
and at N x P the long prefill takes one run ahead of the short ones (they
wait; decoders ride and windows open as in any run). While blocks are free a
long prefill of C chunks therefore waits at most N x (C + P) steps behind
short ones, not counting the decode windows between runs. Run, window and age counters belong to the scheduler, not to a request: a new holder continues
the current run. Long membership covers one prefill: it ends when that
prefill's tokens are computed, whatever the request's status.

With the switch off nothing here runs (``state`` returns None and every
scheduler hook is guarded): the scheduling decisions are those of the tree
without this module, which is still imported.

A lone request computes the same chunks it computes with the switch off on
an engine whose budget is Q (W when it is set); with decoders the steps it shares with them
change, so outputs at concurrency above 1 are not proven identical. Hence
default off in the engine; the Flash-Next launcher rows turn it on
(tools/merlin/launch.py, PREFILL_RUNS=0 turns it off there).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.merlin import prefill_balance

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

logger = init_logger(__name__)

KNOB = "VLLM_MERLIN_PREFILL_RUNS"
IDLE_KNOB = "VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS"
# Smallest per-request prefill cap the runs accept: the chunk Q, and a nonzero
# --long-prefill-token-threshold (which caps a request while the runs are
# inactive; its adaptive floor min(input budget, Q) // requests only raises
# it). A request stalls under a cap c exactly when it has between c + 1 and
# the drafter's prefill lookahead (K <= 3 on the served drafters) tokens left:
# _reserve_prefill_lookahead takes back every token the cap allows. Every cap
# >= this floor is far above any served lookahead (the lookahead check below
# stays for larger ones). Mamba block alignment never cuts a full-cap step to
# zero by itself; its stop at a block boundary within the lookahead of the
# prompt end does not depend on the cap and is the same with the runs off.
# The shipped chunks are 1024 and 2048 and the shipped threshold 512.
MIN_PREFILL_TOKENS = 256
# Waiting requests inspected per step for a short prefill to put first.
WAITING_SCAN = 8


@dataclass(frozen=True)
class RunsConfig:
    chunk: int  # Q: prefill tokens per step
    run_chunks: int  # P: full chunks per run
    decode_share: float  # f
    prefill_tick_ms: float
    decode_round_ms: float
    fill_ticks: float
    age: int = 0  # N: run lengths a long prefill waits behind short ones (0: no bound)
    idle_chunk: int = 0  # W: prefill tokens per step while nobody decodes (0: Q)

    @property
    def long_tokens(self) -> int:
        """A prefill with more tokens left than one run is long."""
        return self.run_chunks * self.chunk

    @property
    def widest(self) -> int:
        """The most prefill tokens a step takes: what the budget must hold."""
        return max(self.chunk, self.idle_chunk)


def window_rounds(cfg: RunsConfig, num_long: int) -> int:
    """Decoder rounds in one decode-only window with ``num_long`` long
    prefills pending (f is divided among them)."""
    share = cfg.decode_share / max(1, num_long)
    if share <= 0.0:
        return 0
    run_ms = (cfg.run_chunks + cfg.fill_ticks) * cfg.prefill_tick_ms
    window_ms = share / (1.0 - share) * run_ms
    rounds = window_ms / cfg.decode_round_ms + 0.5
    if not math.isfinite(rounds):
        # Each tunable is finite on its own, but their product overflowed.
        raise ValueError(
            f"VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS {cfg.prefill_tick_ms:g},"
            f"{cfg.decode_round_ms:g},{cfg.fill_ticks:g} with "
            f"VLLM_MERLIN_PREFILL_RUNS_CHUNKS {cfg.run_chunks} and "
            f"VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE {cfg.decode_share:g} give "
            "a decode window too large to count: set the tick costs in "
            "milliseconds (the default is 139,25,1)"
        )
    return int(rounds)


def config_from_env() -> RunsConfig:
    import vllm.envs as envs

    prefill_tick, decode_round, fill = envs.VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS
    return RunsConfig(
        chunk=envs.VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS,
        run_chunks=envs.VLLM_MERLIN_PREFILL_RUNS_CHUNKS,
        decode_share=envs.VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE,
        prefill_tick_ms=prefill_tick,
        decode_round_ms=decode_round,
        fill_ticks=fill,
        age=envs.VLLM_MERLIN_PREFILL_RUNS_AGE,
        idle_chunk=envs.VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS,
    )


def refusals(sched: Scheduler, cfg: RunsConfig) -> list[str]:
    """Why this engine cannot run prefill runs as configured (empty = it can)."""
    out = []
    if sched.decode_first is not None:
        out.append(
            "VLLM_MERLIN_DECODE_FIRST=1: decode-first sizes prefill chunks "
            "around decoders, prefill runs keep chunks whole and give "
            "decoders the budget headroom; set one of them"
        )
    interval = sched.scheduler_config.prefill_schedule_interval
    if interval > 1:
        out.append(
            f"--prefill-schedule-interval {interval}: the interval holds every "
            "prefill, short ones included; prefill runs replace it, drop the flag"
        )
    if sched.parallel_config.data_parallel_size > 1:
        out.append("data parallelism: the DP engine core drives its own prefill cadence")
    spec = sched.vllm_config.speculative_config
    draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
    rows = sched.max_num_running_reqs
    per_row = 1 + sched.num_spec_tokens
    need = cfg.widest + rows * per_row
    if sched.max_num_scheduled_tokens < need:
        set_by = (
            "--max-num-scheduled-tokens"
            if sched.scheduler_config.max_num_scheduled_tokens is not None
            else "--max-num-batched-tokens (--max-num-scheduled-tokens unset)"
        )
        out.append(
            f"token budget {sched.max_num_scheduled_tokens} < {need} "
            f"(chunk {cfg.widest} + {rows} sequences x {per_row} tokens), set "
            f"by {set_by}: raise --max-num-scheduled-tokens and "
            f"--max-num-batched-tokens to {need} or more, lower --max-num-seqs, "
            + (
                f"or lower {IDLE_KNOB}"
                if cfg.idle_chunk
                else "or lower VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS"
            )
        )
    if cfg.idle_chunk:
        if cfg.idle_chunk <= cfg.chunk or cfg.idle_chunk % cfg.chunk:
            out.append(
                f"{IDLE_KNOB} {cfg.idle_chunk} is not a larger whole multiple of "
                f"the chunk {cfg.chunk}: set a multiple, or 0 to turn it off"
            )
        if prefill_balance.enabled_from_env() and prefill_balance.eligible(sched, cfg):
            # The balance hands out Q on the same steps (nobody decodes).
            out.append(
                f"{IDLE_KNOB} {cfg.idle_chunk} and the prefill balance both size "
                "the steps without a decoder: set one of them "
                f"({IDLE_KNOB}=0 or {prefill_balance.KNOB}=0)"
            )
    need_input = need + (rows + 1) * draft_slots
    if sched.scheduler_config.max_num_batched_tokens < need_input:
        out.append(
            f"input budget {sched.scheduler_config.max_num_batched_tokens} < "
            f"{need_input} (as above plus {draft_slots} drafting slots per row)"
        )
    if sched.need_mamba_block_aligned_split:
        block = sched.mamba_block_size
        for chunk in {cfg.chunk, cfg.widest}:
            if block % chunk and chunk % block:
                out.append(
                    f"chunk {chunk} does not tile the Mamba block {block}: "
                    "chunk ends would fall off the block grid"
                )
    if (
        not sched.scheduler_config.enable_chunked_prefill
        and sched.max_model_len > cfg.chunk
    ):
        # Without chunking a prompt is admitted whole or not at all, and no
        # step's prefill may exceed the chunk: a longer prompt would wait
        # forever.
        out.append(
            f"chunked prefill is off and --max-model-len {sched.max_model_len} "
            f"exceeds the chunk {cfg.chunk}: enable chunked prefill, or keep "
            "every prompt within the chunk"
        )
    floor = MIN_PREFILL_TOKENS
    if cfg.chunk < floor:
        out.append(
            f"chunk {cfg.chunk} is below the {floor}-token floor for the "
            "per-step prefill cap: raise VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS "
            f"to {floor} or more"
        )
    lpt = getattr(sched.scheduler_config, "long_prefill_token_threshold", 0)
    if 0 < lpt < floor:
        # While the runs are inactive the threshold caps each request's
        # step; the adaptive floor only ever raises it (scheduler.py).
        out.append(
            f"--long-prefill-token-threshold {lpt} is below the {floor}-token "
            f"floor for a per-request prefill cap: set it to {floor} or more, "
            "or 0"
        )
    lookahead = getattr(sched, "num_prefill_lookahead", 0)
    if cfg.chunk < lookahead:
        # _reserve_prefill_lookahead never ends a chunk with fewer than
        # `lookahead` prefill tokens left; with c tokens left, Q < c <= lookahead,
        # the cap leaves Q and the reservation takes them all back: the
        # prefill could never advance. Q >= lookahead always leaves a step.
        out.append(
            f"chunk {cfg.chunk} is below the drafter's prefill lookahead "
            f"{lookahead} (a chunk never ends within {lookahead} tokens of the "
            "prompt end): raise VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS to "
            f"{lookahead} or more"
        )
    if getattr(sched.scheduler_config, "disable_chunked_mm_input", False):
        # A multimodal item is then scheduled whole or not at all, and an
        # item longer than Q would wait forever under the cap.
        out.append(
            "--disable-chunked-mm-input: an image longer than the chunk "
            f"{cfg.chunk} could never be scheduled; drop the flag"
        )
    if getattr(sched, "prefix_replay_tokens", 0):
        # A replayed hit grows an admission after its lookup, past the
        # one-token test that keeps decode rows off the prefill cap.
        out.append("bounded prefix replay (sliding-window prefix hits) is not supported")
    try:
        # With n long prefills the share is f / n: n = 1 gives the longest window.
        rounds = window_rounds(cfg, 1)
    except ValueError as e:
        out.append(str(e))
        rounds = 1
    if cfg.decode_share > 0 and rounds <= 0:
        out.append(
            f"decode share {cfg.decode_share} with tick costs "
            f"{cfg.prefill_tick_ms}/{cfg.decode_round_ms} ms gives no decoder "
            "round per window: raise the share or set it to 0"
        )
    return out


def state(sched: Scheduler) -> PrefillRuns | None:
    """The switch's per-scheduler state, or None when it is off (the default).
    Raises ValueError for a combination it refuses."""
    import vllm.envs as envs

    if not envs.VLLM_MERLIN_PREFILL_RUNS:
        return None
    cfg = config_from_env()
    bad = refusals(sched, cfg)
    if bad:
        raise ValueError(
            f"{KNOB}=1 refused: "
            + "; ".join(bad)
            + f". {KNOB}=0 turns the runs off (on the Flash-Next launcher rows, "
            "where they are the default: PREFILL_RUNS=0)"
        )
    logger.info(
        "Prefill runs: switch on; chunk %d, %d chunks per run, decode share "
        "%.2f (%d decoder rounds per window with one long prefill), tick "
        "costs %.1f / %.1f ms, fill %.1f ticks",
        cfg.chunk,
        cfg.run_chunks,
        cfg.decode_share,
        window_rounds(cfg, 1),
        cfg.prefill_tick_ms,
        cfg.decode_round_ms,
        cfg.fill_ticks,
    )
    if cfg.idle_chunk:
        logger.info(
            "Prefill runs: idle chunk on; a step takes up to %d prompt tokens "
            "while no session decodes, %d otherwise",
            cfg.idle_chunk,
            cfg.chunk,
        )
    balancer = prefill_balance.state(sched, cfg)
    return PrefillRuns(cfg, balancer=balancer)


@dataclass
class RunsStats:
    """Cumulative counters (one log line per 1000 steps when they move)."""

    runs: int = 0  # windows opened (a run reached P chunks)
    windows_cut: int = 0  # windows ended early: no decoder could decode
    long_chunks: int = 0  # full chunks given to the long prefill in runs
    long_deferred: int = 0  # steps the holding long prefill waited
    short_first: int = 0  # of those, steps a short prefill went first
    aged_runs: int = 0  # runs an aged long prefill took ahead of short ones
    _logged: tuple[int, ...] = ()
    _next_log_step: int = 0
    wide_steps: int = 0  # steps that took more than Q (IDLE_CHUNK_TOKENS)
    _next_wide_log_step: int = 0


class RunsStep:
    """One schedule() call's view: the prefill budget left and the decisions
    taken at the start of the step."""

    def __init__(
        self,
        prefill_budget: int,
        active: bool = False,
        window: bool = False,
        holder: str | None = None,
        short_running: bool = False,
        short_waiting: frozenset[str] = frozenset(),
        long_scheduled: bool = False,
        short_admitted: bool = False,
        decode_rows: int = 0,
        balance_caps: dict[str, int] | None = None,
        balance_admit_cap: int = 0,
    ) -> None:
        self._remaining_budget = prefill_budget
        self._req_cap: int | None = None
        self.active = active
        self.window = window
        self.holder = holder
        self.short_running = short_running
        self.short_waiting = short_waiting
        self.long_scheduled = long_scheduled
        self.short_admitted = short_admitted
        self.decode_rows = decode_rows
        self.balance_caps = balance_caps
        self.balance_admit_cap = balance_admit_cap
        # The aging bound (cfg.age): the short prefills yield this step / a long
        # prefill waited this step only because of short ones.
        self.aged = False
        self.long_behind_short = False
        # Nobody decodes and IDLE_CHUNK_TOKENS is set: the step's budget is W.
        self.wide = False
        # A wide step with one request in the engine, still waiting: its scheduler.
        self.lone_waiting: Scheduler | None = None

    @property
    def prefill_budget(self) -> int:
        if self._req_cap is not None:
            return min(self._remaining_budget, self._req_cap)
        return self._remaining_budget

    @prefill_budget.setter
    def prefill_budget(self, value: int) -> None:
        self._remaining_budget = value

    @property
    def short_first(self) -> bool:
        """A short prefill (running, or waiting at the front of the queue)
        takes this step ahead of the long one."""
        return self.short_running or bool(self.short_waiting)

    def note(self, request: Request, num_tokens: int, prefill: bool) -> None:
        """A RUNNING row was scheduled (``num_tokens`` > 0) or withdrawn by a
        preemption later in the step (``num_tokens`` < 0)."""
        if num_tokens > 0:
            self._req_cap = None
        sign = 1 if num_tokens > 0 else -1
        if prefill:
            self._remaining_budget -= num_tokens
            if request.request_id == self.holder:
                self.long_scheduled = sign > 0
        else:
            self.decode_rows += sign

    def note_admitted(
        self, request: Request, num_tokens: int, num_computed_tokens: int
    ) -> None:
        """An admission was scheduled. One with a single token left (a full
        prefix-cache hit, a landed restore) is a decode row: it takes the
        decode headroom, not the step's prefill cap."""
        self._req_cap = None
        if num_computed_tokens >= request.num_tokens - 1:
            self.decode_rows += 1
            return
        self._remaining_budget -= num_tokens
        if request.request_id == self.holder:
            self.long_scheduled = True
        else:
            self.short_admitted = True


@dataclass
class PrefillRuns:
    cfg: RunsConfig
    # Long prefills not done yet: request id -> the token count its prefill
    # ends at (insertion-ordered). Membership covers that prefill only: a
    # later turn of the same session is classified afresh.
    long_ids: dict[str, int] = field(default_factory=dict)
    in_window: bool = False
    run_done: int = 0  # full chunks in the current run
    window_rows: int = 0  # decode rows scheduled in the current window
    window_target: int = 0  # rounds of the current window
    behind_short: int = 0  # steps a long prefill waited behind short ones (see AGE)
    aged_left: int = 0  # chunks left in the run an aged long prefill takes
    # Waiting short candidates that went first and were not admitted, each
    # keyed by its status and readiness (see _key): they do not hold the long
    # prefill again until the candidate set or any member's state changes.
    short_miss: frozenset[tuple] | None = None
    # Free KV blocks when the miss was recorded: more free blocks later (a
    # request finished, was aborted or preempted) may let it fit, so it ends.
    miss_free_blocks: int | None = None
    stats: RunsStats = field(default_factory=RunsStats)
    balancer: prefill_balance.PrefillBalance | None = None

    @staticmethod
    def _free_blocks(sched: Scheduler) -> int | None:
        manager = getattr(sched, "kv_cache_manager", None)
        pool = getattr(manager, "block_pool", None)
        return pool.get_num_free_blocks() if pool is not None else None

    def _left(self, request: Request) -> int:
        return request.num_tokens - request.num_computed_tokens

    @staticmethod
    def _key(request: Request, landed: set[str]) -> tuple:
        """A waiting candidate's identity and state: any change of status,
        computed tokens, length or load readiness makes it a new candidate."""
        return (
            request.request_id,
            request.status,
            request.num_computed_tokens,
            request.num_tokens,
            request.request_id in landed,
        )

    def _check_miss(self, sched: Scheduler) -> None:
        """Drop the miss once any member left or changed state. Called at the
        start and the end of every step, so a member that starts a load (and
        later fails back to WAITING with its old state) is never stale."""
        if self.short_miss is None:
            return
        free = self._free_blocks(sched)
        if free is not None and self.miss_free_blocks is not None and (
            free > self.miss_free_blocks
        ):
            self.short_miss = None
            return
        landed = sched.finished_recving_kv_req_ids
        for key in self.short_miss:
            req = sched.requests.get(key[0])
            if req is None or req.is_finished() or self._key(req, landed) != key:
                self.short_miss = None
                return

    @staticmethod
    def _decodes(request: Request) -> bool:
        """A running request past its prefill that still needs a decode step
        (the scheduler's own test for a request already at max_tokens)."""
        return not request.is_prefill_chunk and not (
            request.num_output_placeholders > 0
            and request.num_computed_tokens + 2 - request.num_output_placeholders
            >= request.num_prompt_tokens + request.max_tokens
        )

    def begin_step(self, sched: Scheduler) -> RunsStep:
        from vllm.v1.request import RequestStatus

        cfg = self.cfg
        step = RunsStep(prefill_budget=cfg.chunk)
        self._check_miss(sched)
        for rid, end in list(self.long_ids.items()):
            req = sched.requests.get(rid)
            if (
                req is None
                or req.is_finished()
                # Its prefill is done, whatever the status now (running,
                # or a streaming session parked or continued with a new turn).
                or req.num_computed_tokens >= end
                or (req.status == RequestStatus.RUNNING and not req.is_prefill_chunk)
            ):
                del self.long_ids[rid]
        for req in sched.running:
            if req.is_prefill_chunk and self._left(req) > cfg.long_tokens:
                self.long_ids.setdefault(req.request_id, req.num_tokens)
        num_decoders = sum(1 for r in sched.running if self._decodes(r))
        # A long prompt not yet admitted (its prefix-cache hit is not known
        # yet, so this is an upper bound): its first chunk must already be a
        # full one, not one sized by the long-prefill threshold.
        long_arriving = not self.long_ids and any(
            self._left(r) > cfg.long_tokens
            for queue in (sched.kv_holding_waiting, sched.waiting)
            for r in itertools.islice(queue, WAITING_SCAN)
        )
        if cfg.decode_share <= 0.0 or not num_decoders or not (
            self.long_ids or long_arriving
        ):
            self.in_window = False
            self.run_done = 0
            self.behind_short = self.aged_left = 0
            if not num_decoders and self.balancer is not None:
                self.balancer.apply(sched, cfg, step)
            elif not num_decoders and cfg.idle_chunk:
                lone = sum(sched.get_request_counts()) == 1
                if lone and sched.running:
                    request = sched.running[0]
                    if self._keeps_q(sched, request, self._left(request)):
                        return step
                step.wide = True
                step.prefill_budget = cfg.idle_chunk
                step.lone_waiting = sched if lone and not sched.running else None
            return step

        if self.in_window and self.window_rows >= self.window_target * num_decoders:
            self.in_window = False
            self.run_done = 0
        if not self.in_window and self.run_done >= cfg.run_chunks:
            self.run_done = 0
            target = window_rounds(cfg, max(1, len(self.long_ids)))
            if target > 0:
                self.in_window = True
                self.window_rows = 0
                self.window_target = target
                self.stats.runs += 1

        step.active = True
        step.window = self.in_window
        step.holder = next(
            (
                r.request_id
                for r in sched.running
                if r.is_prefill_chunk and r.request_id in self.long_ids
            ),
            None,
        )
        if self.aged_left and not step.window:
            # No short candidate is looked at, so none is recorded as a miss.
            step.aged = True
            return step
        step.short_running = any(
            r.is_prefill_chunk and r.request_id not in self.long_ids
            for r in sched.running
        )
        if (
            len(sched.running) + sched.num_waiting_for_streaming_input
            < sched.max_num_active_reqs
        ):
            landed = sched.finished_recving_kv_req_ids
            waiting = frozenset(
                self._key(r, landed)
                for queue in (sched.kv_holding_waiting, sched.waiting)
                for r in itertools.islice(queue, WAITING_SCAN)
                if (
                    r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                    # A load that has landed is admitted this step.
                    or (
                        r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                        and r.request_id in landed
                    )
                )
                and r.request_id not in self.long_ids
                # One token left is a decode row: it needs no prefill step.
                and not (0 < r.num_computed_tokens >= r.num_tokens - 1)
            )
            if waiting and waiting != self.short_miss:
                step.short_waiting = frozenset(key[0] for key in waiting)
        return step

    def _keeps_q(self, sched: Scheduler, request: Request, left: int) -> bool:
        """Whether a lone request with ``left`` prefill tokens takes a step of Q
        where a wide one is allowed: the scheduler would cut the wide step to
        less than W (but more than Q), or it would stand alone, with no full wide
        step before or after it. The scheduler's own cut is asked, which changes
        nothing. The request carries the position its last wide step ends at; it
        counts only if the request stands exactly there, so it can't go stale."""
        cfg = self.cfg
        start = request.num_tokens - left

        def piece(ahead: int) -> int:
            size = min(left - ahead, cfg.idle_chunk)
            if size > cfg.chunk and sched.need_mamba_block_aligned_split:
                # A waiting request's prefix-cache hit is not in its own count yet.
                cached = start + ahead - request.num_computed_tokens
                size = sched._mamba_block_aligned_split(request, size, cached)
            return size

        first = piece(0)
        if first <= cfg.chunk:
            return False
        if first < cfg.idle_chunk or (
            getattr(request, "wide_prefill_end", -1) != start
            and piece(cfg.idle_chunk) < cfg.idle_chunk
        ):
            return True
        request.wide_prefill_end = start + cfg.idle_chunk  # type: ignore[attr-defined]
        return False

    def wide_threshold(self, step: RunsStep, threshold: int, num_requests: int) -> int:
        """The long-prefill threshold of a step: an equal share of a wide step in
        whole thresholds (2 prompts at 512 and W = 2,048: 1,024 each, so the
        step is full), never below ``threshold``; other steps keep it."""
        if not step.wide or threshold <= 0:
            return threshold
        share = self.cfg.idle_chunk // max(1, num_requests)
        return max(threshold, share // threshold * threshold)

    def _count_wide(self, sched: Scheduler, step: RunsStep) -> None:
        tokens = self.cfg.idle_chunk - step._remaining_budget
        if tokens <= self.cfg.chunk:
            return
        s = self.stats
        s.wide_steps += 1
        if sched.current_step >= s._next_wide_log_step:
            logger.info(
                "Prefill runs: %d wide steps (the last took %d prompt tokens, "
                "no session was decoding)",
                s.wide_steps,
                tokens,
            )
            s._next_wide_log_step = sched.current_step + 1000

    def defers(self, step: RunsStep, request: Request, token_avail: int) -> bool:
        """Whether the RUNNING prefill chunk of ``request`` waits this step."""
        if step.balance_caps is not None:
            cap = step.balance_caps.get(request.request_id, 0)
            if cap <= 0 or step._remaining_budget <= 0:
                step._req_cap = None
                return True
            step._req_cap = cap
            return False
        if not step.active or request.request_id not in self.long_ids:
            return step.aged
        holder = request.request_id == step.holder
        if (
            step.window
            or not holder
            or step.short_first
            or min(step.prefill_budget, token_avail)
            < min(self.cfg.chunk, self._left(request))
        ):
            if holder:
                self.stats.long_deferred += 1
                self.stats.short_first += step.short_first and not step.window
                step.long_behind_short |= step.short_first and not step.window
            return True
        return False

    def defers_admission(
        self, step: RunsStep, request: Request, left: int, token_avail: int
    ) -> bool:
        """Whether a waiting request with ``left`` prefill tokens after its
        prefix-cache lookup stays waiting this step (a long prefill while
        another holds the runs, in a window, or behind a short prefill; any
        prefill once the step's prefill budget is spent). Never called for an
        async KV load."""
        if step.balance_caps is not None:
            if left <= 1:
                step._req_cap = None
                return False
            rem_budget = step._remaining_budget
            if rem_budget <= 0:
                step._req_cap = None
                return True
            if left <= rem_budget:
                step._req_cap = rem_budget
                return False
            if rem_budget < step.balance_admit_cap:
                step._req_cap = None
                return True
            step._req_cap = step.balance_admit_cap
            return False
        if step.lone_waiting is not None and self._keeps_q(
            step.lone_waiting, request, left
        ):
            step.wide = False
            step.lone_waiting = None
            step.prefill_budget = min(step.prefill_budget, self.cfg.chunk)
        if not step.active or left <= 1:
            # A single token left is a decode row, admitted on the decode
            # headroom (see RunsStep.note_admitted).
            return False
        if step.prefill_budget <= 0:
            # The step's prefill is spent; the scan goes on so async KV
            # loads (no compute this step) still start.
            if left > self.cfg.long_tokens or request.request_id in self.long_ids:
                self._note_behind_short(step, request.request_id)
            return True
        rid = request.request_id
        if left <= self.cfg.long_tokens and rid not in self.long_ids:
            return step.aged
        self.long_ids.setdefault(rid, request.num_tokens)
        if (
            step.window
            or step.holder is not None
            # Not behind itself: a long prompt seen for the first time was
            # a waiting candidate until its lookup.
            or step.short_running
            or bool(step.short_waiting - {rid})
            or min(step.prefill_budget, token_avail) < min(self.cfg.chunk, left)
        ):
            self._note_behind_short(step, rid)
            return True
        step.holder = rid
        return False

    @staticmethod
    def _note_behind_short(step: RunsStep, rid: str) -> None:
        """A waiting long prefill stays out; only short ones keep it there."""
        if step.holder is None and not step.window:
            step.long_behind_short |= step.short_running or bool(
                step.short_waiting - {rid}
            )

    def _end_age(self, step: RunsStep) -> None:
        """Count this step towards the aging bound, or through an aged run."""
        limit = self.cfg.age * self.cfg.run_chunks
        if not limit or step.window:
            return
        if step.aged:
            # A long prefill that could not use its step (no free blocks, it
            # finished) gives the rest of the run back to the short ones.
            self.aged_left = self.aged_left - 1 if step.long_scheduled else 0
        elif step.long_scheduled:
            self.behind_short = max(0, self.behind_short - self.cfg.age)
        elif step.long_behind_short:
            self.behind_short += 1
            if self.behind_short >= limit:
                self.behind_short = 0
                self.aged_left = self.cfg.run_chunks
                self.stats.aged_runs += 1

    def end_step(self, sched: Scheduler, step: RunsStep) -> None:
        # Whether or not a candidate went first this step, a member of an
        # older miss that changed state here (started a load, was admitted,
        # aborted) ends that miss.
        self._check_miss(sched)
        step._req_cap = None
        if step.wide:
            self._count_wide(sched, step)
        if step.balance_caps is not None:
            if self.balancer is not None:
                self.balancer.end_step(sched, step)
            return
        if step.short_waiting:
            from vllm.v1.request import RequestStatus

            # A miss is a candidate still waiting to compute after the step. One
            # that started an async KV load is not: when it lands it is a new
            # candidate and goes ahead of the long prefill again.
            landed = sched.finished_recving_kv_req_ids
            still = frozenset(
                self._key(r, landed)
                for rid in step.short_waiting
                if (r := sched.requests.get(rid)) is not None
                and r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            )
            self.short_miss = None if step.short_admitted or not still else still
            self.miss_free_blocks = self._free_blocks(sched)
        if not step.active:
            return
        if step.long_scheduled and not step.window:
            self.run_done += 1
            self.stats.long_chunks += 1
        self._end_age(step)
        if step.window:
            self.window_rows += step.decode_rows
            if step.decode_rows == 0 and not any(
                self._decodes(r) and sched.current_step < r.next_decode_eligible_step
                for r in sched.running
            ):
                # No decoder decoded and none is waiting for its pipeline
                # cadence: nothing can use the window, end it.
                self.in_window = False
                self.run_done = 0
                self.stats.windows_cut += 1
        self._maybe_log(sched)

    def _maybe_log(self, sched: Scheduler) -> None:
        s = self.stats
        now = (
            s.runs,
            s.windows_cut,
            s.long_chunks,
            s.long_deferred,
            s.short_first,
            s.aged_runs,
        )
        if now != s._logged and sched.current_step >= s._next_log_step:
            logger.info(
                "Prefill runs: %d windows (%d cut short), %d long chunks in "
                "runs, long prefill held %d steps (%d behind a short prefill), "
                "%d aged runs",
                *now,
            )
            s._logged = now
            s._next_log_step = sched.current_step + 1000
