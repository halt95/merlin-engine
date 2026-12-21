# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Adaptive DFlash2 verify width for Qwen 4 (``MERLIN_QWEN4_DFLASH_ADAPTIVE_W``).

Strict 0/1, default off. Scope: the Qwen4 suffix + DFlash2 hybrid in its
default width (``vllm/merlin/qwen4_suffix_draft.py``: official Qwen 4 target,
``--spec dflash2``, Model Runner V2, async scheduling, DP 1) on PP 1 rows (the
2x3090 TP2 row; the TP2xPP2 quad row stays full width). Elsewhere inert;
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

Cost model (2x RTX 3090 TP2, Qwen4-35B-A3B, DFlash2 K=7): the steady c10 step
is ~28 ms at M = 80 rows; MTP c8 (M = 32) runs ~23.7 ms with a ~2 ms costlier
drafter, and fixed K = 5 at c10 (M = 60) implies ~25.3 ms. That gives
~0.13 ms per verify row on top of ~17.6 ms per step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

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

MUSE_SWITCH = "MERLIN_MUSE_ADAPTIVE_W"
MUSE_NARROW_WIDTHS = (4, 6, 8, 12)
# Linear fit from exp2b_i8ar_2x (2x RTX 3090 TP=2, MXFP4+Humming+I8-AR, DFlash2 K=15):
# c=1 (16 rows) = 20.85 ms, c=2 (32) = 25.72 ms, c=4 (64) = 35.17 ms,
# c=8 (128 rows) = 56.74 ms -> 15.7 ms + 0.32 ms/row.
MUSE_STEP_FIXED_MS = 15.7
MUSE_ROW_MS = 0.32
_ATTR = "_merlin_qwen4_adaptive_w"
_PARAMS_ATTR = "_merlin_qwen4_adaptive_w_params"
_REQ_ATTR = "_merlin_aw_cond"


def switch_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_DFLASH_ADAPTIVE_W)


def muse_switch_on() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(MUSE_SWITCH))


def widths_for(k: int, narrow: tuple[int, ...] = NARROW_WIDTHS) -> tuple[int, ...]:
    """Sorted verify widths for DFlash2 K: the narrow widths within [2, K]
    plus the full K + 1."""
    return tuple(sorted({w for w in narrow if 2 <= w <= k} | {k + 1}))


def configure(vllm_config: VllmConfig, k: int, *, is_muse: bool = False) -> None:
    """called by qwen4_suffix_draft's
    apply_engine_width once the hybrid is active in its default width. Records
    the width set on the speculative config (read by the scheduler gate and
    the worker's graph manager)."""
    active_switch = MUSE_SWITCH if is_muse else SWITCH
    if not (muse_switch_on() if is_muse else switch_on()):
        return
    spec = vllm_config.speculative_config
    if getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None:
        raise ValueError(
            f"{active_switch}=1 cannot be combined with a per-batch-size K schedule "
            "(num_speculative_tokens_per_batch_size, the dynamic-K schedule)"
        )
    if int(vllm_config.parallel_config.pipeline_parallel_size) != 1:
        logger.info_once(
            "%s=1 is inert here: pipeline parallel rows keep the full verify "
            "width (measured on the PP1 2x3090 row only)",
            active_switch,
        )
        return
    narrow = MUSE_NARROW_WIDTHS if is_muse else NARROW_WIDTHS
    fixed_ms = MUSE_STEP_FIXED_MS if is_muse else STEP_FIXED_MS
    row_ms = MUSE_ROW_MS if is_muse else ROW_MS
    widths = widths_for(k, narrow=narrow)
    if len(widths) < 2:
        logger.info_once(
            "%s=1 is inert here: DFlash2 K=%d leaves no narrower verify width",
            active_switch,
            k,
        )
        return
    object.__setattr__(spec, _ATTR, widths)
    object.__setattr__(spec, _PARAMS_ATTR, (fixed_ms, row_ms))
    logger.info(
        "%s active: DFlash2 drafts K=%d; at > %d running requests each step "
        "verifies one width from %s (lagged acceptance x step-cost model "
        "%.1f + %.2f ms/row)",
        active_switch,
        k,
        FULL_WIDTH_MAX_RUNNING,
        list(widths),
        fixed_ms,
        row_ms,
    )


def widths(vllm_config: Any) -> tuple[int, ...] | None:
    """The configured width set, or None when the switch is not active."""
    spec = getattr(vllm_config, "speculative_config", None)
    return getattr(spec, _ATTR, None) if spec is not None else None


def _prior_conditional(k: int) -> list[float]:
    surv = list(PRIOR_SURVIVAL[:k])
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
    ) -> None:
        assert widths and max(widths) == k + 1 and min(widths) >= 2
        self.k = k
        self.widths = tuple(sorted(widths))
        self.fixed_ms = fixed_ms
        self.row_ms = row_ms
        self.global_cond = _prior_conditional(k)
        self.last_width = k + 1
        self.counts: dict[int, int] = {w: 0 for w in self.widths}
        self._picks = 0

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
        return (b + sum(sums[: w - 1])) / (self.fixed_ms + self.row_ms * b * w)

    def choose(self, drafting: list[Any]) -> int:
        """The verify width for the drafts proposed this step."""
        b = len(drafting)
        full = self.k + 1
        if b == 0:
            return full
        sums = self.expected_tokens(drafting)
        rates = {w: self.rate(sums, b, w) for w in self.widths}
        best = max(self.widths, key=lambda w: (rates[w], w))
        prev = self.last_width
        if prev in rates and rates[prev] >= rates[best] * (1.0 - HYSTERESIS):
            best = prev
        self.last_width = best
        self.counts[best] += 1
        self._picks += 1
        if self._picks % LOG_EVERY == 0:
            logger.info(
                "%s: verify widths over the last %d adaptive steps %s "
                "(engine-wide survival %s)",
                SWITCH,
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


def make_controller(vllm_config: Any, k: int) -> WidthController | None:
    w = widths(vllm_config)
    if not w:
        return None
    spec = getattr(vllm_config, "speculative_config", None)
    fixed_ms, row_ms = getattr(spec, _PARAMS_ATTR, (STEP_FIXED_MS, ROW_MS))
    return WidthController(k, w, fixed_ms=fixed_ms, row_ms=row_ms)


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
        logger.info_once(
            "%s: no FULL uniform-decode routine here; narrow verifies run on "
            "the mixed graphs",
            SWITCH,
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
    full.sort(key=lambda d: d.num_tokens, reverse=True)
    manager._max_candidate_tokens = max(
        (key[0] for key in manager._candidates), default=0
    )
    logger.info(
        "%s: added %d FULL uniform-decode graphs (widths %s x 1..%d requests)",
        SWITCH,
        added,
        [w for w in w_set if w != manager.decode_query_len],
        manager.max_num_reqs,
    )
    return added
