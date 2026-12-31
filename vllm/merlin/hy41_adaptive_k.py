# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Zero-KV-loss adaptive verify width for Hy4.1 Flash DFly2.1 (``MERLIN_HY4_ADAPTIVE_K``).

Strict 0/1, default off. Scope: Hy4 / Hy4.1 Flash DFly (``method="dfly"``)
running with ``SPEC_K >= 4`` (recommended ``SPEC_K=5`` on ``hy4.1flash-quad-3090``
with ``MERLIN_HY4_SWA_DECODE_MAX_ROWS=32``).

Why this preserves the full 609,398-token KV pool
-------------------------------------------------
An earlier multi-K version captured FULL target CUDA graphs for
every ``K in 1..7`` across all batch sizes (~20+ graphs, ~400 MiB VRAM), forcing
a KV pool cut (609K -> 457K).

Instead, DFly2.1 always runs its single fixed ``K_max`` draft graph (e.g.
``K_max=5``, 5 query rows/req under ``sample_from_anchor=True``) while the
scheduler picks ONE uniform verify width ``W`` per step from ``{4, K_max + 1}``
(i.e. ``K in {3, 5}`` when ``K_max=5``), subject to a strict verify-row cap
``B * W <= MAX_VERIFY_ROWS`` (32 rows):

- ``B = 1..4``: chooses ``W = 6`` (``K = 5``) when expected ``tokens / step_ms``
  beats ``W = 4`` (e.g. thinking-on decode), and drops to ``W = 4`` (``K = 3``)
  when per-position acceptance is lower (e.g. thinking-off / high-entropy).
- ``B = 5..8``: ``B * 6 > 24`` (``WIDE_MAX_ROWS``), so the controller strictly selects ``W = 4``
  (``K = 3``, ``B * 4 <= 32`` rows), preserving 8-agent throughput and keeping
  every Hy4 decode fusion kernel (including SWA under
  ``MERLIN_HY4_SWA_DECODE_MAX_ROWS=32``) inside its 32-row decode cap.
- Target FULL CUDA graphs: ``W = 6`` stops at ``B = 4`` (rows 6..24) and
  ``W = 4`` has a graph for the request counts the fixed ``K = 3`` has, other
  counts pad up. On hy4.1flash-quad-3090 that is 4 + 6 graphs against 6, with
  ``kv_cache_memory = 1,599,842,304`` (6,351 blocks = 609,398 tokens) intact.

Verification remains 100% lossless (normal target verification of a prefix of
DFly2.1's proposal; ``model_runner.py`` trims ``draft_tokens[:, W-1:] = -1``).
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Any

from vllm.logger import init_logger
from vllm.merlin.envs import read_registered
from vllm.merlin.stand_down import stand_down

logger = init_logger(__name__)

SWITCH = "MERLIN_HY4_ADAPTIVE_K"
STEP_MS_ENV = "MERLIN_HY4_ADAPTIVE_K_STEP_MS"

#: Cap uniform verify rows ``B * W`` at 32 so zero >32-row FULL graphs are
#: captured, every Hy4 decode fusion stays active, and the 609,398-token KV
#: pool stays intact.
MAX_VERIFY_ROWS = 32
#: The wider widths stop at 24 rows (``W = 6``: 4 requests). Each full graph
#: takes about 16 MiB per card, and with 13 of them hy4.1flash-quad-3090 kept
#: 504 MiB free, under the bar of 524 (box run hy41ak, 2026-12-25).
WIDE_MAX_ROWS = 24
#: Narrow verify widths offered alongside full ``K_max + 1``.
#: For ``K_max = 5`` -> ``(4, 6)`` (K in {3, 5}).
#: For ``K_max = 7`` -> ``(4, 6, 8)`` (K in {3, 5, 7}).
NARROW_WIDTHS = (4, 6)

#: Step cost, measured on hy4.1flash-quad-3090 with each width forced (box run
#: hy41akw, 2026-12-25; ``K_max=5`` drafted in both), in ms:
#: 1 request 23.67 -> 25.98 (4K), 23.91 -> 26.27 (32K), 25.04 -> 27.70 (131K),
#: 2 requests 31.35 -> 34.00, 4 requests 37.62 -> 41.55. So ``W = 6`` costs 8.5
#: to 10.6 % more than ``W = 4`` at any request count, 4.9 % per extra row.
#: Only the ratio between widths decides; the first two just set the scale.
#: Override with measured points via ``MERLIN_HY4_ADAPTIVE_K_STEP_MS``.
HY41_STEP_FIXED_MS = 21.0
HY41_STEP_REQ_MS = 4.4
HY41_STEP_ROW_COST = 0.049

#: Keep previous width unless another improves tok/ms by more than 1%.
HYSTERESIS = 0.01
#: Censoring-safe EMA weights (per-request responsive, global slow prior).
ALPHA_REQUEST = 0.30
ALPHA_GLOBAL = 0.02
#: Prior survival probabilities P(accept 0..i) calibrated to Hy4.1 thinking-on
#: (~3.47 tok/step at K=3, ~4.41 tok/step at K=5).
HY41_PRIOR_SURVIVAL = (0.88, 0.78, 0.68, 0.58, 0.49, 0.41, 0.34)
LOG_EVERY = 500

_CFG_ATTR = "_merlin_hy41_adaptive_k"
_REQ_ATTR = "_merlin_hy41_ak_cond"


@dataclass(frozen=True)
class AdaptiveKConfig:
    k_max: int
    widths: tuple[int, ...]
    max_verify_rows: int = MAX_VERIFY_ROWS
    wide_max_rows: int = WIDE_MAX_ROWS
    fixed_ms: float = HY41_STEP_FIXED_MS
    row_cost: float = HY41_STEP_ROW_COST
    req_ms: float = HY41_STEP_REQ_MS
    step_ms: tuple[tuple[int, float], ...] = ()

    def row_cap(self, w: int) -> int:
        """Most verify rows a step of width ``w`` may have."""
        if w <= self.widths[0]:
            return self.max_verify_rows
        return min(self.wide_max_rows, self.max_verify_rows)


def switch_on() -> bool:
    """Strict 0/1 check for ``MERLIN_HY4_ADAPTIVE_K`` (default off)."""
    return bool(read_registered(SWITCH))


def parse_step_ms(text: str) -> tuple[tuple[int, float], ...]:
    """Parse ``"4:25.2,6:26.5,32:47.4"`` into sorted ``((rows, ms), ...)``."""
    text = text.strip()
    if not text:
        return ()
    try:
        points = tuple(
            (int(r.strip()), float(ms.strip()))
            for r, ms in (p.split(":") for p in text.split(","))
        )
    except ValueError as err:
        raise ValueError(
            f"{STEP_MS_ENV}={text!r}: expected 'rows:ms,rows:ms,...'"
        ) from err
    rows = [r for r, _ in points]
    if (
        len(points) < 2
        or rows != sorted(set(rows))
        or rows[0] < 1
        or min(ms for _, ms in points) <= 0.0
    ):
        raise ValueError(
            f"{STEP_MS_ENV}={text!r}: need >=2 strictly rising row counts with ms > 0"
        )
    return points


def widths_for(k_max: int) -> tuple[int, ...]:
    """Sorted verify widths in ``[4, k_max + 1]`` including full ``k_max + 1``."""
    narrow = tuple(w for w in NARROW_WIDTHS if 4 <= w <= k_max)
    return tuple(sorted(set(narrow) | {k_max + 1}))


def max_reqs_for_width(
    w: int, seats: int, max_verify_rows: int = MAX_VERIFY_ROWS
) -> int:
    """Largest request count ``b <= seats`` with ``b * w <= max_verify_rows``."""
    if w <= 0:
        return seats
    return min(seats, max(1, max_verify_rows // w))


def active_config(vllm_config: Any) -> AdaptiveKConfig | None:
    if not switch_on():
        return None
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return None
    return getattr(spec, _CFG_ATTR, None)


def configure(vllm_config: Any) -> AdaptiveKConfig | None:
    """attach AdaptiveKConfig on speculative_config."""
    if not switch_on():
        return None
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        stand_down(
            logger,
            SWITCH,
            "speculative decoding is not enabled",
            "standard decode",
        )
        return None
    if getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None:
        raise ValueError(
            f"{SWITCH}=1 cannot be combined with "
            "num_speculative_tokens_per_batch_size (dynamic-K schedule)"
        )
    method = getattr(spec, "method", None)
    if method != "dfly":
        stand_down(
            logger,
            SWITCH,
            "speculative method is not dfly",
            "fixed speculative width",
            detail=f"method={method!r}",
        )
        return None
    k_max = int(getattr(spec, "num_speculative_tokens", 0) or 0)
    w_set = widths_for(k_max)
    if k_max < 4 or len(w_set) < 2:
        stand_down(
            logger,
            SWITCH,
            "SPEC_K leaves no narrower verify width below K + 1 (need SPEC_K >= 4)",
            "fixed speculative width",
            detail=f"SPEC_K={k_max}",
        )
        return None
    step_ms = parse_step_ms(str(read_registered(STEP_MS_ENV)))
    cfg = AdaptiveKConfig(
        k_max=k_max,
        widths=w_set,
        max_verify_rows=MAX_VERIFY_ROWS,
        step_ms=step_ms,
    )
    object.__setattr__(spec, _CFG_ATTR, cfg)
    seats = int(
        getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 8) or 8
    )
    graph_summary = ", ".join(
        f"W={w}(K={w - 1}):B=1..{max_reqs_for_width(w, seats, cfg.row_cap(w))}"
        for w in w_set
    )
    logger.info_once(
        "%s=1 ACTIVE: DFly drafts K_max=%d; verify widths=%s capped at <=%d rows "
        "(%s); zero-KV-loss bounded FULL graph budget",
        SWITCH,
        k_max,
        w_set,
        cfg.max_verify_rows,
        graph_summary,
        scope="process",
    )
    return cfg


def decode_graph_max_reqs(
    vllm_config: Any,
    decode_query_len: int,
    max_num_reqs: int,
    *,
    is_target: bool = True,
) -> int:
    """cap target full-width ``W = K_max + 1``
    FULL decode graphs so ``B * W <= MAX_VERIFY_ROWS`` (no 36/42/48-row graphs)."""
    if not is_target:
        return max_num_reqs
    cfg = active_config(vllm_config)
    if cfg is None or decode_query_len not in cfg.widths:
        return max_num_reqs
    return max_reqs_for_width(
        decode_query_len, max_num_reqs, cfg.row_cap(decode_query_len)
    )


def extend_decode_graphs(manager: Any) -> int:
    """add narrow FULL uniform-decode graphs
    (e.g. ``W=4`` for ``B=1..8``) alongside the capped ``W=K_max+1`` graphs."""
    cfg = active_config(manager.vllm_config)
    if cfg is None:
        return 0
    from vllm.config import CUDAGraphMode
    from vllm.merlin.cudagraph_sizes import decode_cudagraph_capture_shapes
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
            SWITCH,
            "FULL uniform decode graphs are not active",
            "narrow verify steps on mixed graphs",
        )
        return 0

    max_cap = manager.compilation_config.max_cudagraph_capture_size or 0
    full = manager._capture_descs.setdefault(CUDAGraphMode.FULL, [])
    decode_descs = getattr(manager, "_decode_descs", None)
    added = 0
    narrow_widths = tuple(w for w in cfg.widths if w != manager.decode_query_len)
    for w in narrow_widths:
        b_cap = max_reqs_for_width(w, manager.max_num_reqs, cfg.row_cap(w))
        # The request counts the shipped width has graphs for; others pad up.
        sizes = getattr(
            manager.compilation_config, "decode_cudagraph_capture_request_sizes", None
        )
        shapes = decode_cudagraph_capture_shapes(
            [*sizes, b_cap] if sizes else range(1, b_cap + 1),
            {w: b_cap},
            cfg.row_cap(w),
        )
        for b, _ in shapes:
            if b > 4 and b % 2 and b != b_cap:
                continue  # 5 pads to 6, as with the fixed K = 3
            tokens = b * w
            if tokens > max_cap:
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
        if isinstance(decode_descs, dict):
            for loras in manager.lora_capture_cases:
                group = [
                    d
                    for d in full
                    if d.uniform_token_count == w
                    and d.num_active_loras == loras
                    and d.num_ubatches == 1
                ]
                if not group:
                    continue
                table: list[BatchExecutionDescriptor] = []
                for desc in sorted(group, key=lambda d: d.num_tokens):
                    assert desc.num_reqs is not None
                    table.extend([desc] * (desc.num_reqs + 1 - len(table)))
                decode_descs[(w, loras, 1)] = table
    full.sort(key=lambda d: d.num_tokens, reverse=True)
    manager._max_candidate_tokens = max(
        (key[0] for key in manager._candidates), default=0
    )
    if not added and narrow_widths:
        stand_down(
            logger,
            SWITCH,
            "max_cudagraph_capture_size leaves no room for narrow decode graphs",
            "narrow verify steps on mixed graphs",
            detail=f"max_cudagraph_capture_size={max_cap}",
        )
    logger.info_once(
        "%s=1: added %d narrow FULL decode graphs (narrow widths=%s, "
        "max_verify_rows=%d, total FULL decode graphs=%d)",
        SWITCH,
        added,
        narrow_widths,
        cfg.max_verify_rows,
        len(full),
        scope="process",
    )
    return added


def _prior_conditional(
    k: int, prior: tuple[float, ...] = HY41_PRIOR_SURVIVAL
) -> list[float]:
    surv = list(prior[:k])
    while len(surv) < k:
        ratio = surv[-1] / surv[-2] if len(surv) > 1 and surv[-2] > 0 else 0.8
        surv.append(surv[-1] * ratio)
    cond: list[float] = []
    prev = 1.0
    for s in surv:
        cond.append(min(max(s / prev if prev > 0 else 0.0, 0.0), 1.0))
        prev = s
    return cond


def interpolate_step_ms(points: tuple[tuple[int, float], ...], rows: int) -> float:
    i = min(max(bisect_left(points, (rows, 0.0)), 1), len(points) - 1)
    (r0, m0), (r1, m1) = points[i - 1], points[i]
    return max(m0 + (m1 - m0) * (rows - r0) / (r1 - r0), 0.1)


class HY41AdaptiveKController:
    """Scheduler-side per-step verify-width controller for Hy4.1 DFly2.1."""

    def __init__(self, cfg: AdaptiveKConfig, *, pp_size: int = 1) -> None:
        self.cfg = cfg
        self.k_max = cfg.k_max
        self.widths = cfg.widths
        self.max_verify_rows = cfg.max_verify_rows
        self.pp_size = max(int(pp_size), 1)
        self.global_cond = _prior_conditional(cfg.k_max)
        self._last_widths = [cfg.k_max + 1] * self.pp_size
        self._pp_slot = 0
        self.counts: dict[int, int] = {w: 0 for w in self.widths}
        self._picks = 0

    def options(self, b: int) -> tuple[int, ...]:
        """Allowed verify widths for ``b`` drafting requests under ``B * W <= cap``."""
        if b <= 0:
            return (self.k_max + 1,)
        valid = tuple(w for w in self.widths if b * w <= self.cfg.row_cap(w))
        return valid if valid else (self.widths[0],)

    def _cond(self, request: Any) -> list[float]:
        cond = getattr(request, _REQ_ATTR, None)
        if cond is None:
            cond = list(self.global_cond)
            setattr(request, _REQ_ATTR, cond)
        return cond

    def observe(self, request: Any, num_drafts: int, accepted: int) -> None:
        """Censoring-safe EMA update from a verified step of ``num_drafts``."""
        n = min(int(num_drafts), self.k_max)
        if n <= 0:
            return
        a = max(0, min(int(accepted), n))
        cond = self._cond(request)
        g = self.global_cond
        # Update only observed draft positions 0..min(a, n - 1).
        for i in range(min(a + 1, n)):
            x = 1.0 if i < a else 0.0
            cond[i] += ALPHA_REQUEST * (x - cond[i])
            g[i] += ALPHA_GLOBAL * (x - g[i])

    def expected_tokens(self, drafting: list[Any]) -> list[float]:
        sums = [0.0] * self.k_max
        for r in drafting:
            cond = getattr(r, _REQ_ATTR, None) or self.global_cond
            s = 1.0
            for i in range(self.k_max):
                s *= cond[i]
                sums[i] += s
        return sums

    def step_ms(self, b: int, w: int) -> float:
        if self.cfg.step_ms:
            return interpolate_step_ms(self.cfg.step_ms, b * w)
        cfg = self.cfg
        return (cfg.fixed_ms + cfg.req_ms * b) * (1.0 + cfg.row_cost * (w - 4))

    def rate(self, sums: list[float], b: int, w: int) -> float:
        return (b + sum(sums[: w - 1])) / self.step_ms(b, w)

    def choose(self, drafting: list[Any]) -> int:
        """Pick one uniform verify width ``W`` (``W - 1`` drafts) for this step."""
        b = len(drafting)
        if b == 0:
            return self.k_max + 1
        opts = self.options(b)
        if len(opts) == 1:
            best = opts[0]
        else:
            sums = self.expected_tokens(drafting)
            rates = {w: self.rate(sums, b, w) for w in opts}
            best = max(opts, key=lambda w: (rates[w], w))
            prev = self._last_widths[self._pp_slot]
            if prev in rates and rates[prev] >= rates[best] * (1.0 - HYSTERESIS):
                best = prev
        slot = self._pp_slot
        self._last_widths[slot] = best
        self._pp_slot = (slot + 1) % self.pp_size
        self.counts[best] = self.counts.get(best, 0) + 1
        self._picks += 1
        if self._picks % LOG_EVERY == 0:
            logger.info(
                "%s: verify widths over last %d steps %s (global survival %s)",
                SWITCH,
                LOG_EVERY,
                dict(self.counts),
                [round(x, 3) for x in self._global_survival()],
            )
            self.counts = {w: 0 for w in self.widths}
        return best

    def _global_survival(self) -> list[float]:
        out: list[float] = []
        s = 1.0
        for c in self.global_cond:
            s *= c
            out.append(s)
        return out


def make_controller(vllm_config: Any) -> HY41AdaptiveKController | None:
    cfg = active_config(vllm_config)
    if cfg is None:
        return None
    pp_size = int(
        getattr(
            getattr(vllm_config, "parallel_config", None),
            "pipeline_parallel_size",
            1,
        )
        or 1
    )
    return HY41AdaptiveKController(cfg, pp_size=pp_size)
