# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Adaptive DFlash2 verify width for Qwen 4 (``MERLIN_QWEN4_DFLASH_ADAPTIVE_W``).

Strict 0/1, default off. Scope: the Qwen4 suffix + DFlash2 hybrid in its
default width (``vllm/merlin/qwen4_suffix_draft.py``: official Qwen 4 target,
``--spec dflash2``, Model Runner V2, async scheduling, DP 1) on PP 1-2 rows
(the 2x3090 TP2 row and the opt-in TP2xPP2 quad row; PP 3+ stays full width).
On PP 2, ``MERLIN_QWEN4_STEP_MS`` ("rows:ms,rows:ms,...") supplies measured
step costs and ``MERLIN_QWEN4_WIDTH_SWEEP`` cycles widths to measure them;
without ``MERLIN_QWEN4_STEP_MS``, PP 2 uses a provisional, uncalibrated
placeholder copied from the 2-card fit and logs a warning. Elsewhere inert;
combined with ``MERLIN_QWEN4_SUFFIX_WIDE=1``, with the hybrid switched off on
an eligible config, or with a per-batch-size K schedule of its own (the
dynamic-K schedule) the boot is refused.

What it does
------------
The DFlash2 drafter always drafts its native K (one block of K + 1). At 3 or
more running requests the scheduler picks ONE verify width ``W`` per step from
``{4, 6, K + 1}`` (K = 7 on the Qwen4 rows) and schedules ``W - 1`` drafts per
request; the runner already trims the drafter's K columns to the scheduled
width. At 1-2 running requests the step is unchanged: full width (and the
suffix gate's own choice).

The pick maximises expected tokens per ms for the batch that drafts this step::

    U(W) = sum_r (1 + sum_{i < W-1} S_r[i])      # expected tokens emitted
    T(W) = STEP_FIXED_MS + ROW_MS * B * W         # step-cost model (B drafters)
    W*   = argmax U(W) / T(W), kept at the previous W within HYSTERESIS

``S_r[i]`` is request r's survival to draft position i: the running product
of its per-position conditional acceptance ``h_r[j] = P(accept j | accepted
0..j-1)``, an EMA over its own lagged verifies. Censoring-safe: a verify of
``n`` drafts that accepted ``a`` updates positions ``0..min(a, n-1)`` only
(positions beyond the verified width are not observed, so a narrow step never
drags the tail estimate down). A request with no history starts from the
engine-wide EMA, which starts from the coding-workload prior below. Suffix
verifies (point-mass drafts, 1-2 running only) are not counted.

Verification stays the normal lossless target verify of a prefix of the
drafter's proposal: dropping trailing drafts never changes which token the
target emits at a verified position. Greedy T=0 tokens can still differ from
the full-width run through batch-shape numerics (a W-row verify is a
different GEMM / attention shape).

CUDA graphs: the verify is uniform (``B x W`` tokens, ``W`` per request), so
``extend_decode_graphs`` adds one FULL uniform-decode graph per narrower width
and request count 1..max_num_seqs (20 graphs at {4, 6} x 10 seats). Async
proposals keep their width when requests leave the batch, so every 1..10 x W
shape is covered. The full-width graphs, the capture list, the mixed/prefill
graphs and the c1-c2 dispatch are untouched.

Muse Glimmer 1.5 (``MERLIN_MUSE_ADAPTIVE_W``, strict 0/1, default off) runs the
same controller with its own ``Lane``: K = 15, one narrow width, so a FULL graph
per request count is added, not two. The public pull request 66 of halt95/merlin-engine
offers four narrow widths for this model and keeps them off for their memory.
``MERLIN_MUSE_ROWS_32`` adds, per request count, the width that fills 32 verify
rows (10, 8, 6, 5, 4, 4 at 3..8 requests): the step jumps behind 32 rows.
Graphs exist for the count itself and one request fewer (a
request that ends leaves its step's width behind); any other shape runs on the
mixed graphs. ``MERLIN_MUSE_STEP_MS`` ("rows:ms,rows:ms,...") replaces the
calculated step costs with measured ones of the served pack, and
``MERLIN_MUSE_WIDTH_SWEEP`` measures them: it cycles through the widths and logs
the median step time and the tokens per request by request count and width.

Cost model (2x RTX 3090 TP2, Qwen4-35B-A3B, DFlash2 K=7): the steady c10 step
is ~28 ms at M = 80 rows; MTP c8 (M = 32) runs ~23.7 ms with a ~2 ms costlier
drafter, and fixed K = 5 at c10 (M = 60) implies ~25.3 ms. That gives
~0.13 ms per verify row on top of ~17.6 ms per step.
"""

from __future__ import annotations

import time
from bisect import bisect_left
from dataclasses import dataclass, field
from statistics import median
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

SWITCH = "MERLIN_QWEN4_DFLASH_ADAPTIVE_W"
#: Narrow verify widths offered next to the full K + 1.
NARROW_WIDTHS = (4, 6)
#: Full width at this many running requests or fewer (zero change at c1-c2;
#: equals the suffix gate's SUFFIX_MAX_RUNNING).
FULL_WIDTH_MAX_RUNNING = 2
#: Step-cost model, ms: fixed part (drafter, sampler, glue, per-step launch)
#: and per verify row (MoE / QSA / GDN / all-reduce rows).
STEP_FIXED_MS = 17.6
ROW_MS = 0.13
#: Keep the previous width unless another is better by more than this.
HYSTERESIS = 0.01
#: EMA weights: per request (responsive) and engine-wide (the new-request prior).
ALPHA_REQUEST = 0.3
ALPHA_GLOBAL = 0.02
#: Engine-wide prior: conditional per-position acceptance measured with 10
#: concurrent coding streams (per-position acceptance
#: .735 .525 .375 .270 .201 .145 .110 at K = 7).
PRIOR_SURVIVAL = (0.735, 0.525, 0.375, 0.270, 0.201, 0.145, 0.110)
#: Log the width histogram every this many adaptive picks.
LOG_EVERY = 500



@dataclass(frozen=True)
class Lane:
    """What differs between the models that use the adaptive width. The step
    model is ``fixed_ms + req_ms * B + row_ms * B * W``; ``req_ms`` is the part
    of the drafter that grows with the drafting requests at any width."""

    switch: str
    narrow: tuple[int, ...]
    fixed_ms: float
    row_ms: float
    req_ms: float
    prior: tuple[float, ...]
    #: Verify rows a request count's extra width fills; 0 = no extra width.
    fill_rows: int = 0
    #: Measured (rows, ms) points; they replace the three costs above.
    step_ms: tuple[tuple[int, float], ...] = field(default=())


QWEN4 = Lane(SWITCH, NARROW_WIDTHS, STEP_FIXED_MS, ROW_MS, 0.0, PRIOR_SURVIVAL)
STEP_MS_ENV = "MERLIN_QWEN4_STEP_MS"
WIDTH_SWEEP_ENV = "MERLIN_QWEN4_WIDTH_SWEEP"
#: Provisional, UNCALIBRATED TP2xPP2 (21/19 split) step-cost placeholder per
#: pipeline half-batch step (ms), copied from the 2-card TP2 fit until measured
#: on 4 cards with MERLIN_QWEN4_WIDTH_SWEEP=1 and overridden via
#: MERLIN_QWEN4_STEP_MS.
STEP_FIXED_MS_PP2 = 17.6
ROW_MS_PP2 = 0.13
QWEN4_STEP_MS_PP2 = {2: (STEP_FIXED_MS_PP2, ROW_MS_PP2, 0.0)}

MUSE_SWITCH = "MERLIN_MUSE_ADAPTIVE_W"
MUSE_STEP_MS_ENV = "MERLIN_MUSE_STEP_MS"
#: Muse Glimmer 1.5 (DFlash2 K = 15). One narrow width: each width adds a FULL
#: graph per request count. The step costs are CALCULATED for RTX 3090 cards at
#: 220 W, by tensor-parallel size (and TP2xPP2 28/24 two-stage split), not
#: measured; refit them from the first run with MERLIN_MUSE_WIDTH_SWEEP.
MUSE_NARROW_WIDTHS = (6,)
MUSE_STEP_MS = {2: (16.2, 0.44, 0.73), 4: (13.1, 0.30, 0.52)}
#: Two-stage TP2xPP2 (28, 24) step cost per pipeline half-batch step: stage 1
#: holds 24 layers + head + full 5-layer drafter, stage 0 holds 28 layers
#: (slower stage paces the step: ~28/52 * 0.44 = 0.24 ms/row, ~12.6 ms fixed,
#: ~0.73 ms/req for the drafter on stage 1).
MUSE_STEP_MS_PP2 = {2: (12.6, 0.24, 0.73)}
#: Three stages of one card or two and four of two (PP3 18,20,14 and TP2xPP4 15,15,15,7), from the
#: same calculation: the longest stage paces the step, and one card does 1.38 times the
#: fixed and 1.64 times the row work of two (from the TP2 and TP4 figures). No run has these
#: layouts yet.
MUSE_STEP_MS_PP3 = {1: (15.7, 0.28, 1.15), 2: (11.4, 0.17, 0.73)}
MUSE_STEP_MS_PP4 = {2: (10.7, 0.13, 0.73)}
#: Pipeline stages the width choice knows step costs for.
MUSE_MAX_PP = 4
#: Conditional acceptance 0.78 at every position: between the 0.71 and 0.86 that
#: the tokens per step of public pull request 66 give for its two reasoning efforts.
MUSE_PRIOR = tuple(0.78**i for i in range(1, 16))

_ATTR = "_merlin_qwen4_adaptive_w"
_LANE_ATTR = "_merlin_adaptive_w_lane"
_REQ_ATTR = "_merlin_aw_cond"


def switch_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_DFLASH_ADAPTIVE_W)


def muse_switch_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_MUSE_ADAPTIVE_W)


def qwen4_lane(tp: int = 2, pp: int = 1) -> Lane:
    import vllm.envs as envs

    if pp == 2:
        fixed, row, req = QWEN4_STEP_MS_PP2.get(tp, QWEN4_STEP_MS_PP2[2])
    else:
        fixed, row, req = STEP_FIXED_MS, ROW_MS, 0.0
    return Lane(
        SWITCH,
        NARROW_WIDTHS,
        fixed,
        row,
        req,
        PRIOR_SURVIVAL,
        step_ms=parse_step_ms(envs.MERLIN_QWEN4_STEP_MS, STEP_MS_ENV),
    )


def muse_lane(tp: int, pp: int = 1) -> Lane:
    import vllm.envs as envs

    deep = {2: MUSE_STEP_MS_PP2, 3: MUSE_STEP_MS_PP3, 4: MUSE_STEP_MS_PP4}
    table = deep.get(pp, MUSE_STEP_MS)
    fixed, row, req = table.get(tp) or next(iter(table.values()))
    return Lane(
        MUSE_SWITCH,
        MUSE_NARROW_WIDTHS,
        fixed,
        row,
        req,
        MUSE_PRIOR,
        fill_rows=32 if envs.MERLIN_MUSE_ROWS_32 else 0,
        step_ms=parse_step_ms(envs.MERLIN_MUSE_STEP_MS, MUSE_STEP_MS_ENV),
    )


def parse_step_ms(
    text: str, env_name: str = MUSE_STEP_MS_ENV
) -> tuple[tuple[int, float], ...]:
    """"16:20.5,32:24" -> ((16, 20.5), (32, 24.0)); at least two rising row counts."""
    if not text:
        return ()
    try:
        points = tuple((int(r), float(ms)) for r, ms in (p.split(":") for p in text.split(",")))
    except ValueError as error:
        raise ValueError(f"{env_name}={text!r}: expected rows:ms,rows:ms,...") from error
    rows = [r for r, _ in points]
    if len(points) < 2 or rows != sorted(set(rows)) or rows[0] < 1 or min(ms for _, ms in points) <= 0:
        raise ValueError(f"{env_name}={text!r}: at least two points, rows rising, times above 0")
    return points


def fill_width(b: int, lane: Lane, k: int) -> int | None:
    """The width that fills ``lane.fill_rows`` rows at ``b`` requests."""
    if not lane.fill_rows or b <= FULL_WIDTH_MAX_RUNNING:
        return None
    w = min(lane.fill_rows // b, k + 1)
    return w if w >= 2 else None


def _graph_shape(b: int, w: int, lane: Lane, k: int) -> bool:
    """Whether ``b`` requests can verify ``w`` rows each often enough for a graph."""
    return w in lane.narrow or w in (fill_width(b, lane, k), fill_width(b + 1, lane, k))


def max_reqs(vllm_config: Any, w: int) -> int:
    """The most requests a pass of width ``w`` runs at."""
    seats = int(vllm_config.scheduler_config.max_num_seqs)
    spec = vllm_config.speculative_config
    lane, k = getattr(spec, _LANE_ATTR), int(spec.num_speculative_tokens)
    if w in lane.narrow or w == k + 1:
        return seats
    return max(b for b in range(1, seats + 1) if fill_width(b, lane, k) == w)


def widths_for(k: int, narrow: tuple[int, ...] = NARROW_WIDTHS) -> tuple[int, ...]:
    """Sorted verify widths for DFlash2 K: the narrow widths within [2, K]
    plus the full K + 1."""
    return tuple(sorted({w for w in narrow if 2 <= w <= k} | {k + 1}))


def configure(vllm_config: VllmConfig, k: int, lane: Lane = QWEN4) -> None:
    """called by qwen4_suffix_draft's
    apply_engine_width once the hybrid is active in its default width. Records
    the width set on the speculative config (read by the scheduler gate and
    the worker's graph manager)."""
    if lane is QWEN4 and not switch_on():
        return
    spec = vllm_config.speculative_config
    if getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None:
        raise ValueError(
            f"{lane.switch}=1 cannot be combined with a per-batch-size K schedule "
            "(num_speculative_tokens_per_batch_size, the dynamic-K schedule)"
        )
    pp = int(vllm_config.parallel_config.pipeline_parallel_size)
    max_pp = {MUSE_SWITCH: MUSE_MAX_PP, SWITCH: 2}.get(lane.switch, 1)
    if not 1 <= pp <= max_pp:
        logger.info_once(
            "%s=1 is inert here: pipeline parallel size %d keeps the full verify "
            "width (supported up to PP%d)",
            lane.switch,
            pp,
            max_pp,
        )
        return
    if lane is QWEN4:
        tp = int(getattr(vllm_config.parallel_config, "tensor_parallel_size", 2))
        lane = qwen4_lane(tp, pp)
    seats = int(vllm_config.scheduler_config.max_num_seqs)
    fill = {fill_width(b, lane, k) for b in range(1, seats + 1)} - {None}
    widths = widths_for(k, (*lane.narrow, *fill))
    if len(widths) < 2:
        logger.info_once(
            "%s=1 is inert here: DFlash2 K=%d leaves no narrower verify width",
            lane.switch,
            k,
        )
        return
    object.__setattr__(spec, _ATTR, widths)
    object.__setattr__(spec, _LANE_ATTR, lane)
    if lane.switch == SWITCH and pp > 1 and not lane.step_ms:
        logger.warning(
            "%s=1 on PP%d is using provisional, uncalibrated step-cost "
            "placeholders (fixed=%.1f ms, row=%.2f ms/row, copied from the "
            "2-card TP2 fit); run with %s=1 to measure 4-card step times "
            "and pass them via %s",
            lane.switch,
            pp,
            lane.fixed_ms,
            lane.row_ms,
            WIDTH_SWEEP_ENV,
            STEP_MS_ENV,
        )
    pp_note = f" (PP{pp})" if pp > 1 else ""
    cost_note = (
        f"measured step_ms {list(lane.step_ms)}"
        if lane.step_ms
        else f"step-cost model {lane.fixed_ms:.1f} + {lane.row_ms:.2f} ms/row"
    )
    logger.info(
        "%s active%s: DFlash2 drafts K=%d; at > %d running requests each step "
        "verifies one width from %s (lagged acceptance x %s)",
        lane.switch,
        pp_note,
        k,
        FULL_WIDTH_MAX_RUNNING,
        list(widths),
        cost_note,
    )


def widths(vllm_config: Any) -> tuple[int, ...] | None:
    """The configured width set, or None when the switch is not active."""
    spec = getattr(vllm_config, "speculative_config", None)
    return getattr(spec, _ATTR, None) if spec is not None else None


def _prior_conditional(
    k: int, prior: tuple[float, ...] = PRIOR_SURVIVAL
) -> list[float]:
    surv = list(prior[:k])
    while len(surv) < k:  # K above the prior's length: extend geometrically
        surv.append(surv[-1] * (surv[-1] / surv[-2] if len(surv) > 1 else 0.7))
    cond, prev = [], 1.0
    for s in surv:
        cond.append(min(max(s / prev if prev > 0 else 0.0, 0.0), 1.0))
        prev = s
    return cond


# ------------------------------------------------------------------ scheduler
class WidthController:
    """Scheduler side: per-request lagged acceptance and the per-step pick."""

    def __init__(
        self,
        k: int,
        widths: tuple[int, ...],
        *,
        fixed_ms: float = STEP_FIXED_MS,
        row_ms: float = ROW_MS,
        req_ms: float = 0.0,
        prior: tuple[float, ...] = PRIOR_SURVIVAL,
        switch: str = SWITCH,
        lane: Lane | None = None,
        sweep: bool = False,
        pp_size: int = 1,
    ) -> None:
        assert widths and max(widths) == k + 1 and min(widths) >= 2
        self.k = k
        self.widths = tuple(sorted(widths))
        self.fixed_ms = fixed_ms
        self.row_ms = row_ms
        self.req_ms = req_ms
        self.switch = switch
        self.pp_size = max(int(pp_size), 1)
        self.global_cond = _prior_conditional(k, prior)
        self._last_widths = [k + 1] * self.pp_size
        self._pp_slot = 0
        self.counts: dict[int, int] = {w: 0 for w in self.widths}
        self._picks = 0
        self.lane = lane if lane is not None and lane.fill_rows else None
        self.step_ms = lane.step_ms if lane is not None else ()
        self.sweep = _Sweep(self) if sweep else None

    @property
    def last_width(self) -> int:
        return self._last_widths[self._pp_slot]

    @last_width.setter
    def last_width(self, value: int) -> None:
        self._last_widths = [int(value)] * self.pp_size

    def options(self, b: int) -> tuple[int, ...]:
        """The widths ``b`` drafting requests choose from."""
        if self.lane is None:
            return self.widths
        extra = fill_width(b, self.lane, self.k)
        return tuple(w for w in self.widths if w == self.k + 1 or w in self.lane.narrow or w == extra)

    # -- update_from_output
    def _cond(self, request: Any) -> list[float]:
        cond = getattr(request, _REQ_ATTR, None)
        if cond is None:
            cond = list(self.global_cond)
            setattr(request, _REQ_ATTR, cond)
        return cond

    def observe(self, request: Any, num_drafts: int, accepted: int) -> None:
        """A DFlash2 verify of ``num_drafts`` drafts that accepted ``accepted``."""
        n = min(int(num_drafts), self.k)
        if n <= 0:
            return
        a = max(0, min(int(accepted), n))
        if self.sweep is not None:
            self.sweep.accepted(n + 1, a + 1)
        cond = self._cond(request)
        g = self.global_cond
        # Positions 0..a-1 accepted; position a rejected if it was verified.
        for i in range(min(a + 1, n)):
            x = 1.0 if i < a else 0.0
            cond[i] += ALPHA_REQUEST * (x - cond[i])
            g[i] += ALPHA_GLOBAL * (x - g[i])

    # -- schedule
    def expected_tokens(self, drafting: list[Any]) -> list[float]:
        """Sum over requests of survival to each draft position (K values)."""
        sums = [0.0] * self.k
        for r in drafting:
            cond = getattr(r, _REQ_ATTR, None) or self.global_cond
            s = 1.0
            for i in range(self.k):
                s *= cond[i]
                sums[i] += s
        return sums

    def rate(self, sums: list[float], b: int, w: int) -> float:
        if self.step_ms:
            step_ms = interpolate(self.step_ms, b * w)
        else:
            step_ms = self.fixed_ms + self.req_ms * b + self.row_ms * b * w
        return (b + sum(sums[: w - 1])) / step_ms

    def choose(self, drafting: list[Any]) -> int:
        """The verify width for the drafts proposed this step."""
        b = len(drafting)
        full = self.k + 1
        if b == 0:
            return full
        options = self.options(b)
        if self.sweep is not None:
            return self.sweep.next(b, options)
        sums = self.expected_tokens(drafting)
        rates = {w: self.rate(sums, b, w) for w in options}
        best = max(options, key=lambda w: (rates[w], w))
        slot = self._pp_slot
        prev = self._last_widths[slot]
        if prev in rates and rates[prev] >= rates[best] * (1.0 - HYSTERESIS):
            best = prev
        self._last_widths[slot] = best
        self._pp_slot = (slot + 1) % self.pp_size
        self.counts[best] += 1
        self._picks += 1
        if self._picks % LOG_EVERY == 0:
            logger.info(
                "%s: verify widths over the last %d adaptive steps %s "
                "(engine-wide survival %s)",
                self.switch,
                LOG_EVERY,
                dict(self.counts),
                [round(x, 3) for x in self._global_survival()],
            )
            self.counts = {w: 0 for w in self.widths}
        return best

    def _global_survival(self) -> list[float]:
        out, s = [], 1.0
        for c in self.global_cond:
            s *= c
            out.append(s)
        return out


def interpolate(points: tuple[tuple[int, float], ...], rows: int) -> float:
    """Straight lines between the points, the outer ones extended."""
    i = min(max(bisect_left(points, (rows, 0.0)), 1), len(points) - 1)
    (r0, m0), (r1, m1) = points[i - 1], points[i]
    return max(m0 + (m1 - m0) * (rows - r0) / (r1 - r0), 0.1)


class _Sweep:
    """MERLIN_MUSE_WIDTH_SWEEP / MERLIN_QWEN4_WIDTH_SWEEP: each width for
    ``DWELL`` steps in turn (per PP half-batch on PP2, so unequal halves do not
    reset each other). Two steps are in flight, so the first steps after a
    change are not timed. Medians: a prefill between two steps is no step."""

    DWELL, SKIP = 40, 6

    def __init__(self, controller: WidthController) -> None:
        self.controller, self.now = controller, time.perf_counter
        self.pp = controller.pp_size
        self.ms: dict[tuple[int, int], list[float]] = {}
        self.tokens: dict[int, list[int]] = {}
        self.count, self.last = 0, None
        self._run = [0] * self.pp
        self._key: list[tuple[int, int] | None] = [None] * self.pp

    def accepted(self, width: int, tokens: int) -> None:
        t = self.tokens.setdefault(width, [0, 0])
        t[0] += tokens
        t[1] += 1

    def next(self, b: int, options: tuple[int, ...]) -> int:
        slot = self.count % self.pp
        step_in_slot = self.count // self.pp
        now, w = self.now(), options[step_in_slot // self.DWELL % len(options)]
        prev = (slot - 1) % self.pp
        if self._run[prev] > self.SKIP and self.last is not None and self._key[prev] is not None:
            self.ms.setdefault(self._key[prev], []).append((now - self.last) * 1e3)
        self._run[slot] = self._run[slot] + 1 if (b, w) == self._key[slot] else 0
        self._key[slot], self.last = (b, w), now
        self.count += 1
        if self.count % (self.DWELL * self.pp * len(options) * 2) == 0:
            logger.info(
                "%s sweep, median step ms by requests x width: %s; tokens per request and step by width: %s",
                self.controller.switch,
                ", ".join(f"{r}x{v}={median(ms):.2f} ({len(ms)})" for (r, v), ms in sorted(self.ms.items())),
                ", ".join(f"{v}={t / n:.3f} ({n})" for v, (t, n) in sorted(self.tokens.items())),
            )
        return w


def make_controller(vllm_config: Any, k: int) -> WidthController | None:
    w = widths(vllm_config)
    if not w:
        return None
    lane = getattr(vllm_config.speculative_config, _LANE_ATTR, QWEN4)
    pp_size = int(getattr(getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1))
    sweep = False
    if lane.switch == MUSE_SWITCH:
        import vllm.envs as envs

        sweep = bool(envs.MERLIN_MUSE_WIDTH_SWEEP)
    elif lane.switch == SWITCH:
        import vllm.envs as envs

        sweep = bool(envs.MERLIN_QWEN4_WIDTH_SWEEP)
    return WidthController(
        k,
        w,
        fixed_ms=lane.fixed_ms,
        row_ms=lane.row_ms,
        req_ms=lane.req_ms,
        prior=lane.prior,
        switch=lane.switch,
        lane=lane,
        sweep=sweep,
        pp_size=pp_size,
    )


# ------------------------------------------------------------------ worker
def extend_decode_graphs(manager: Any) -> int:
    """called at the end of
    ModelCudaGraphManager._init_candidates. Adds one FULL uniform-decode graph
    per narrow width W and request count 1..max_num_reqs (exact ``B x W``
    tokens), placed first in that token count's candidates so a ``W``-wide
    verify of ``B`` requests replays it. Other batches never match it
    (uniform_token_count differs), so the full-width and mixed dispatch is
    unchanged. Returns the number of graphs added."""
    w_set = widths(manager.vllm_config)
    if not w_set:
        return 0
    lane = getattr(manager.vllm_config.speculative_config, _LANE_ATTR, QWEN4)
    switch = lane.switch
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    mode = manager.cudagraph_mode
    if (
        not mode
        or manager.varlen_decode
        or manager.ubatch_runner is not None
        or not mode.separate_routine()
        or mode.decode_mode() != CUDAGraphMode.FULL
    ):
        stand_down(
            logger,
            switch,
            "there are no full decode graphs to add narrow widths to",
            "narrow verify steps on the mixed graphs",
        )
        return 0
    max_cap = manager.compilation_config.max_cudagraph_capture_size or 0
    full = manager._capture_descs.setdefault(CUDAGraphMode.FULL, [])
    added = 0
    for w in w_set:
        if w == manager.decode_query_len:
            continue
        for b in range(1, manager.max_num_reqs + 1):
            tokens = b * w
            if tokens > max_cap or not _graph_shape(b, w, lane, manager.decode_query_len - 1):
                continue
            for loras in manager.lora_capture_cases:
                desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.FULL,
                    num_tokens=tokens,
                    num_reqs=b,
                    uniform_token_count=w,
                    num_active_loras=loras,
                )
                if desc not in full:
                    full.append(desc)
                    added += 1
                cands = manager._candidates.setdefault((tokens, loras), [])
                if desc not in cands:
                    cands.insert(0, desc)
    full.sort(key=lambda d: d.num_tokens, reverse=True)
    manager._max_candidate_tokens = max(
        (key[0] for key in manager._candidates), default=0
    )
    if not added and any(w != manager.decode_query_len for w in w_set):
        stand_down(
            logger,
            switch,
            "max_cudagraph_capture_size leaves no room for a narrow graph",
            "narrow verify steps on the mixed graphs",
            detail=f"max_cudagraph_capture_size={max_cap}",
        )
    logger.info(
        "%s: added %d FULL uniform-decode graphs (widths %s, 1..%d requests)",
        switch,
        added,
        [w for w in w_set if w != manager.decode_query_len],
        manager.max_num_reqs,
    )
    return added
