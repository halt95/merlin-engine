# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen4 suffix + DFlash2 hybrid drafter (``MERLIN_QWEN4_SUFFIX_DRAFT``).

Strict 0/1, default on. Scope: official Qwen 4 targets (``qwen4``
/ ``qwen4_moe``) under ``--spec dflash2`` (method ``dflash``, a DFlash2
drafter), Model Runner V2 with async scheduling, DP 1, standard rejection
sampling, no adaptive verification / per-batch-size K / watermarking.
Elsewhere the switch is inert (plain DFlash2).

Adaptive verify width (``MERLIN_QWEN4_DFLASH_ADAPTIVE_W``, opt-in, default
off): on DFlash2 steps above ``SUFFIX_MAX_RUNNING`` running requests the gate
asks ``qwen4_adaptive_w.WidthController`` for the step's verify width (one of
{4, 6, K + 1}); suffix steps (1-2 running) and every step at 1-2 running keep
the full width. Not combinable with the wide mode or a per-batch-size K
schedule (dynamic-K): both refuse the boot.

What it does
------------
At most ``SUFFIX_MAX_RUNNING`` running requests, when every request that will
draft this step has a confident match of its own recent tokens earlier in its
prompt + output (``SUFFIX_GATE_MATCH`` tokens, aligned), the step drafts its
tokens from a GPU n-gram lookup over the request's own history and skips the
DFlash2 query pass. The drafter still stores the context K/V of the verified
tokens (DFlash's K=0 upkeep path), so the next DFlash2 step reads complete
context. Otherwise, and always above ``SUFFIX_MAX_RUNNING`` running requests,
the step is today's DFlash2 step (K from the row, e.g. 7). The scheduler
sends the step's kind to the worker (``SchedulerOutput.merlin_suffix_step``).

Default mode (width K)
----------------------
A suffix step drafts K tokens, the DFlash2 K. The engine's
``num_speculative_tokens``, the step budget, the verify width (K + 1), the
CUDA-graph capture list and every state/scratch sizing are those of plain
DFlash2: a suffix step only changes where the K draft tokens come from and
skips the drafter query. No shape changes, so no cost on non-suffix steps,
and the target's verify runs the same kernels on the same shapes.

Wide mode (``MERLIN_QWEN4_SUFFIX_WIDE=1``, opt-in, token-changing)
-----------------------------------------------------------------
Suffix steps draft ``SUFFIX_MAX_DRAFT`` (15, a 16-wide verify).

Verification is the normal target verify. Suffix drafts are point masses: the
rejection sampler runs with ``draft_logits=None`` (accept with p(x), residual p
with x removed), which is what vLLM's n-gram / suffix methods do for sampled
requests. Greedy output is the target's argmax chain either way.

Wide-mode engine width
----------------------
The scheduler can only verify what it scheduled, so the engine's
``num_speculative_tokens`` becomes ``SUFFIX_MAX_DRAFT`` (15, a verify of 16)
and a batch-size schedule ``[(1, 2, 15), (3, max, K)]`` makes the CUDA graph
manager capture both verify widths. The gate lowers 15 to K on steps that are
not confident. The DFlash2 speculator keeps its own K through a config view.
The wider engine width costs state rows (GDN RecoverSSM replay record and PLE
rows hold 16 rows instead of 8) and draft lookahead (16 slots instead of 8).
"""

from __future__ import annotations

import copy
from array import array
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.logger import init_logger
from vllm.merlin import dflash_short_block, qwen4_adaptive_w

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# ------------------------------------------------------------------ thresholds
#: Wide mode only: suffix drafts per step (verify width SUFFIX_MAX_DRAFT + 1 =
#: 16; the default mode drafts the DFlash2 K). Bounded by
#: the capture list (2 x 16 = 32 tokens is in every Qwen4 row's list), mnbt
#: (1,024) and the QSA indexer ring: compress ratio 4 + 15 drafts = 19 rows,
#: rounded to 32 (the next group multiple dividing the 4,096 block; 16 at
#: DFlash2 K=7). The QSA decode scratch and the sampled-verify workspace are
#: sized at max_num_seqs x 16 rows; the memory profiler counts all three.
SUFFIX_MAX_DRAFT = 15
#: Suffix steps only at this many running requests or fewer.
SUFFIX_MAX_RUNNING = 2
#: Scheduler gate: the last SUFFIX_GATE_MATCH tokens must occur earlier in the
#: request's own prompt + output (token-aligned) for a suffix step.
SUFFIX_GATE_MATCH = 16
#: GPU lookup n-gram range (longest n wins, rightmost occurrence on ties).
SUFFIX_NGRAM_MIN = 4
SUFFIX_NGRAM_MAX = 12
#: A suffix verify that accepted fewer drafts than this is a miss ...
SUFFIX_MIN_ACCEPTED = 4
#: ... and keeps that request on DFlash2 for this many scheduler steps.
SUFFIX_MISS_COOLDOWN = 4
#: Bounded retries when a byte match is not token-aligned.
_ALIGN_TRIES = 8

#: Official Qwen 4 model types (Flash-Next's qwen4_exp is not in scope).
QWEN4_MODEL_TYPES = frozenset({"qwen4", "qwen4_moe"})
MUSE_MODEL_TYPES = frozenset({"muse_glimmer"})
DFLASH2_ARCHS = frozenset({"DFlash2DraftModel", "DFlash2BeamDraftModel"})

# Attribute names on SpeculativeConfig / Request (Merlin-private).
_K_ATTR = "merlin_suffix_dflash_k"
_NO_SUFFIX_ATTR = "merlin_suffix_steps_off"
_KIND_ATTR = "_merlin_suffix_kind"
_HIST_ATTR = "_merlin_suffix_hist"
_COOL_ATTR = "_merlin_suffix_cooldown"


# ------------------------------------------------------------------ config
def switch_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_SUFFIX_DRAFT)


def wide_on() -> bool:
    """The opt-in wide mode (15 suffix drafts, a 16-wide verify)."""
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_SUFFIX_WIDE)


def _model_type(vllm_config: VllmConfig) -> str:
    mc = vllm_config.model_config
    hf = getattr(mc, "hf_config", None) if mc is not None else None
    return str(getattr(hf, "model_type", "") or "")


def _draft_archs(spec: Any) -> set[str]:
    dmc = getattr(spec, "draft_model_config", None)
    hf = getattr(dmc, "hf_config", None)
    return set(getattr(hf, "architectures", None) or [])


def eligible(
    vllm_config: VllmConfig, model_types: frozenset[str] = QWEN4_MODEL_TYPES
) -> bool:
    """A Qwen 4 target with a DFlash2 drafter under method dflash."""
    spec = vllm_config.speculative_config
    return (
        spec is not None
        and spec.method == "dflash"
        and _model_type(vllm_config) in model_types
        and bool(_draft_archs(spec) & DFLASH2_ARCHS)
    )


def _apply_muse(vllm_config: VllmConfig) -> None:
    """Muse Glimmer 1.5 + DFlash2: probabilistic draft sampling
    (MERLIN_MUSE_DRAFT_PROBABILISTIC), suffix steps (MERLIN_MUSE_SUFFIX_DRAFT)
    and the adaptive verify width (MERLIN_MUSE_ADAPTIVE_W), each opt-in and
    usable without the others. A config that cannot serve a switch that is on
    is refused, except the adaptive width above PP2 (inert)."""
    import vllm.envs as envs

    spec = vllm_config.speculative_config
    if (
        envs.MERLIN_MUSE_DRAFT_PROBABILISTIC
        and getattr(spec, "draft_sample_method", "greedy") != "probabilistic"
    ):
        object.__setattr__(spec, "draft_sample_method", "probabilistic")
        logger.info(
            "MERLIN_MUSE_DRAFT_PROBABILISTIC active: Muse Glimmer DFlash2 uses "
            "draft_sample_method='probabilistic' (exact rejection sampling at T>0)"
        )
    suffix = bool(envs.MERLIN_MUSE_SUFFIX_DRAFT)
    adaptive = qwen4_adaptive_w.muse_switch_on()
    dflash_short_block.check_config(adaptive)
    if not (suffix or adaptive) or getattr(spec, _K_ATTR, None) is not None:
        return
    k = int(spec.num_speculative_tokens or 0)
    problems = _problems(vllm_config, k, wide=False)
    if problems:
        on = [
            name
            for name, value in (
                ("MERLIN_MUSE_SUFFIX_DRAFT", suffix),
                (qwen4_adaptive_w.MUSE_SWITCH, adaptive),
            )
            if value
        ]
        raise ValueError(f"{', '.join(on)}=1 needs " + ", ".join(problems))
    object.__setattr__(spec, _K_ATTR, k)
    object.__setattr__(spec, _NO_SUFFIX_ATTR, not suffix)
    logger.info(
        "Muse Glimmer + DFlash2 K=%d: suffix steps at <= %d running requests %s",
        k,
        SUFFIX_MAX_RUNNING,
        "on" if suffix else "off",
    )
    if adaptive:
        tp = int(vllm_config.parallel_config.tensor_parallel_size)
        pp = int(vllm_config.parallel_config.pipeline_parallel_size)
        qwen4_adaptive_w.configure(vllm_config, k, qwen4_adaptive_w.muse_lane(tp, pp))


def dflash_k(vllm_config: VllmConfig) -> int | None:
    """The DFlash2 K when the hybrid is active on this config, else None."""
    spec = vllm_config.speculative_config
    return getattr(spec, _K_ATTR, None) if spec is not None else None


def active(vllm_config: VllmConfig) -> bool:
    return dflash_k(vllm_config) is not None


def _problems(vllm_config: VllmConfig, k: int, wide: bool) -> list[str]:
    spec = vllm_config.speculative_config
    problems = []
    if vllm_config.scheduler_config.async_scheduling is False:
        problems.append("async scheduling")
    if vllm_config.parallel_config.data_parallel_size != 1:
        problems.append("data parallel size 1")
    if spec.num_speculative_tokens_per_batch_size is not None:
        problems.append("no num_speculative_tokens_per_batch_size of its own")
    if spec.enable_adaptive_verification:
        problems.append("adaptive verification off")
    if spec.rejection_sample_method != "standard":
        problems.append("standard rejection sampling")
    if getattr(vllm_config, "watermark_config", None) is not None:
        problems.append("no watermarking")
    if wide and not 1 <= k < SUFFIX_MAX_DRAFT:
        problems.append(f"a DFlash2 K below {SUFFIX_MAX_DRAFT} (got {k})")
    if not wide and k < 1:
        problems.append(f"a DFlash2 K of at least 1 (got {k})")
    return problems


def apply_engine_width(vllm_config: VllmConfig) -> None:
    """called from VllmConfig.__post_init__.

    With the switch on (the default) and an eligible config, record the
    DFlash2 K, which makes the hybrid active. Default mode: nothing else
    changes (suffix steps draft K tokens; the engine config is plain
    DFlash2's), and a config the hybrid cannot serve stays plain DFlash2 with
    an info line. Wide mode (MERLIN_QWEN4_SUFFIX_WIDE=1, opt-in): widen the
    engine's num_speculative_tokens to SUFFIX_MAX_DRAFT and install the
    batch-size schedule that captures both verify widths; a config it cannot
    serve is refused. Idempotent."""
    if eligible(vllm_config, MUSE_MODEL_TYPES):
        _apply_muse(vllm_config)
        return
    if eligible(vllm_config):
        dflash_short_block.check_qwen4_config(qwen4_adaptive_w.switch_on())
    if not switch_on():
        if qwen4_adaptive_w.switch_on() and eligible(vllm_config):
            raise ValueError(
                f"{qwen4_adaptive_w.SWITCH}=1 requires MERLIN_QWEN4_SUFFIX_DRAFT=1"
            )
        return
    spec = vllm_config.speculative_config
    if spec is None or getattr(spec, _K_ATTR, None) is not None:
        return
    wide = wide_on()
    if wide and qwen4_adaptive_w.switch_on():
        raise ValueError(
            f"{qwen4_adaptive_w.SWITCH}=1 cannot be combined with "
            "MERLIN_QWEN4_SUFFIX_WIDE=1"
        )
    if not eligible(vllm_config):
        if wide:
            logger.info_once(
                "MERLIN_QWEN4_SUFFIX_WIDE=1 is inert here: it applies to Qwen 4 "
                "targets under --spec dflash2 (a DFlash2 drafter) only."
            )
        return
    k = int(spec.num_speculative_tokens or 0)
    problems = _problems(vllm_config, k, wide)
    if problems:
        if wide:
            raise ValueError(
                "MERLIN_QWEN4_SUFFIX_WIDE=1 needs " + ", ".join(problems)
            )
        if qwen4_adaptive_w.switch_on():
            raise ValueError(
                f"{qwen4_adaptive_w.SWITCH}=1 needs " + ", ".join(problems)
            )
        logger.info_once(
            "Qwen4 suffix + DFlash2 hybrid off for this config (plain DFlash2): "
            "it needs %s.",
            ", ".join(problems),
        )
        return
    object.__setattr__(spec, _K_ATTR, k)
    if not wide:
        logger.info(
            "Qwen4 suffix + DFlash2 hybrid on: DFlash2 K=%d, suffix drafts %d "
            "(same verify width) at <= %d running requests (gate match %d "
            "tokens, n-gram %d-%d)",
            k,
            k,
            SUFFIX_MAX_RUNNING,
            SUFFIX_GATE_MATCH,
            SUFFIX_NGRAM_MIN,
            SUFFIX_NGRAM_MAX,
        )
        qwen4_adaptive_w.configure(vllm_config, k)
        return
    max_seqs = int(vllm_config.scheduler_config.max_num_seqs)
    schedule: list[tuple[int, int, int]] = [
        (1, min(SUFFIX_MAX_RUNNING, max_seqs), SUFFIX_MAX_DRAFT)
    ]
    if max_seqs > SUFFIX_MAX_RUNNING:
        schedule.append((SUFFIX_MAX_RUNNING + 1, max_seqs, k))
    object.__setattr__(spec, "num_speculative_tokens", SUFFIX_MAX_DRAFT)
    object.__setattr__(spec, "num_speculative_tokens_per_batch_size", schedule)
    logger.info(
        "Qwen4 suffix + DFlash2 hybrid on (wide, MERLIN_QWEN4_SUFFIX_WIDE=1, "
        "token-changing): DFlash2 K=%d, suffix drafts %d at "
        "<= %d running requests (gate match %d tokens, n-gram %d-%d), "
        "schedule %s",
        k,
        SUFFIX_MAX_DRAFT,
        SUFFIX_MAX_RUNNING,
        SUFFIX_GATE_MATCH,
        SUFFIX_NGRAM_MIN,
        SUFFIX_NGRAM_MAX,
        schedule,
    )


def wide_active(vllm_config: VllmConfig) -> bool:
    """The hybrid is active in wide mode (engine K above the DFlash2 K)."""
    k = dflash_k(vllm_config)
    return k is not None and int(vllm_config.speculative_config.num_speculative_tokens) > k


def dflash_view(vllm_config: VllmConfig) -> VllmConfig:
    """A shallow config copy whose speculative config carries the DFlash2 K
    (and no batch-size schedule), for the DFlash2 speculator and its model."""
    k = dflash_k(vllm_config)
    assert k is not None
    spec = copy.copy(vllm_config.speculative_config)
    object.__setattr__(spec, "num_speculative_tokens", k)
    object.__setattr__(spec, "num_speculative_tokens_per_batch_size", None)
    view = copy.copy(vllm_config)
    object.__setattr__(view, "speculative_config", spec)
    return view


# ------------------------------------------------------------------ CPU gate
class _History:
    """A request's prompt + output tokens as int32 bytes, appended in place."""

    __slots__ = ("buf", "n")

    def __init__(self) -> None:
        self.buf = bytearray()
        self.n = 0

    def sync(self, tokens: Any) -> None:
        m = len(tokens)
        if m < self.n:  # never expected (tokens are append-only); rebuild
            self.buf = bytearray()
            self.n = 0
        if m > self.n:
            self.buf += array("i", list(tokens[self.n : m])).tobytes()
            self.n = m


def has_match(buf: bytes | bytearray, n_tokens: int, match: int) -> bool:
    """True when the last ``match`` tokens occur earlier (token-aligned) and
    end before the last token, so at least one continuation token follows."""
    if n_tokens < match + 1:
        return False
    width = 4 * match
    needle = bytes(buf[-width:])
    end = len(buf) - 4  # the occurrence must end before the last token
    for _ in range(_ALIGN_TRIES):
        pos = buf.rfind(needle, 0, end)
        if pos < 0:
            return False
        if pos % 4 == 0:
            return True
        end = pos + width - 1  # next occurrence must start before pos
    return False


class SuffixGate:
    """Scheduler side: picks each step's draft kind and keeps a verify batch to
    one kind (suffix drafts verify with draft_logits=None, DFlash2 drafts with
    the drafter's logits)."""

    def __init__(
        self,
        k: int,
        width: int = SUFFIX_MAX_DRAFT,
        *,
        adaptive: qwen4_adaptive_w.WidthController | None = None,
        suffix: bool = True,
    ) -> None:
        self.k = k
        # False: no step becomes a suffix step (Muse Glimmer, adaptive width only).
        self.suffix = suffix
        # Suffix-step draft width: k in the default mode, SUFFIX_MAX_DRAFT wide.
        self.width = width
        # MERLIN_QWEN4_DFLASH_ADAPTIVE_W (default mode only): the verify width
        # of DFlash2 steps above SUFFIX_MAX_RUNNING running requests.
        self.adaptive = adaptive if width == k else None
        self._verify_kind_by_step: dict[int, bool] = {}

    # -- per schedule() call
    @staticmethod
    def _scheduled_kind(
        scheduled_spec_decode_tokens: dict[str, Any], requests: dict[str, Any]
    ) -> bool | None:
        """The kind of the drafts scheduled so far this step (one kind: the
        gate admits no other), None before any. Read from the scheduled drafts,
        so a request skipped or preempted later in the step leaves no trace."""
        for req_id in scheduled_spec_decode_tokens:
            return bool(getattr(requests[req_id], _KIND_ATTR, False))
        return None

    def admit_drafts(
        self,
        request: Any,
        scheduled_spec_decode_tokens: dict[str, Any],
        requests: dict[str, Any],
    ) -> bool:
        """False when drafts of the other kind are already scheduled this step
        (the caller schedules this request without its drafts)."""
        kind = self._scheduled_kind(scheduled_spec_decode_tokens, requests)
        return kind is None or kind == bool(getattr(request, _KIND_ATTR, False))

    def confident(self, request: Any) -> bool:
        cool = getattr(request, _COOL_ATTR, 0)
        if cool > 0:
            setattr(request, _COOL_ATTR, cool - 1)
            return False
        hist = getattr(request, _HIST_ATTR, None)
        if hist is None:
            hist = _History()
            setattr(request, _HIST_ATTR, hist)
        hist.sync(request.all_token_ids)
        return has_match(hist.buf, hist.n, SUFFIX_GATE_MATCH)

    def step_kind(
        self, proposed: int, num_running: int, drafting: list[Any]
    ) -> tuple[int, bool]:
        """The step's draft width and kind (True = suffix drafts).

        Default mode (width == k): a step the engine would draft K for becomes
        a suffix step of the same width when every drafting request is
        confident. Wide mode: only a ``proposed`` value above K (the
        batch-size schedule's low tier) can become a suffix step of ``width``;
        otherwise the step drafts K. Adaptive width (default mode): a DFlash2
        step above SUFFIX_MAX_RUNNING running requests drafts the controller's
        width minus one; at 1-2 running nothing changes."""
        if proposed <= 0:
            return proposed, False
        if self.width > self.k:
            if proposed <= self.k:
                return proposed, False
        elif proposed != self.k:
            return proposed, False
        if num_running > SUFFIX_MAX_RUNNING:
            if self.adaptive is not None and drafting:
                return self.adaptive.choose(drafting) - 1, False
            return self.k, False
        if not drafting or not self.suffix:
            return self.k, False
        # Evaluate every request (cooldowns tick for all of them).
        ok = [self.confident(r) for r in drafting]
        if all(ok):
            return self.width, True
        return self.k, False

    def num_spec_tokens(
        self, proposed: int, num_running: int, drafting: list[Any]
    ) -> int:
        """The step's draft width (see ``step_kind``)."""
        return self.step_kind(proposed, num_running, drafting)[0]

    def end_step(
        self,
        step: int,
        suffix: bool,
        drafting: list[Any],
        scheduled_spec_decode_tokens: dict[str, Any],
        requests: dict[str, Any],
    ) -> None:
        """Record the kind of the drafts this step verifies (read before the
        new kinds are set), and the kind of the drafts it proposes (``suffix``)
        on the requests that receive them (none in a step that proposes no
        drafts)."""
        verify_kind = self._scheduled_kind(scheduled_spec_decode_tokens, requests)
        suffix = bool(suffix)
        for r in drafting:
            setattr(r, _KIND_ATTR, suffix)
        if verify_kind is not None:
            self._verify_kind_by_step[step] = verify_kind
        if len(self._verify_kind_by_step) > 64:  # outputs never returned
            for s in sorted(self._verify_kind_by_step)[:-32]:
                del self._verify_kind_by_step[s]

    # -- update_from_output
    def verified_kind(self, step: int) -> bool | None:
        return self._verify_kind_by_step.pop(step, None)

    def observe(
        self,
        request: Any,
        suffix_step: bool | None,
        accepted: int,
        num_drafts: int | None = None,
    ) -> None:
        if suffix_step and accepted < SUFFIX_MIN_ACCEPTED:
            setattr(request, _COOL_ATTR, SUFFIX_MISS_COOLDOWN)
        # Adaptive width: learn from DFlash2 verifies only (suffix drafts are
        # point masses with their own acceptance).
        if self.adaptive is not None and not suffix_step and num_drafts:
            self.adaptive.observe(request, num_drafts, accepted)


def make_gate(vllm_config: VllmConfig) -> SuffixGate | None:
    k = dflash_k(vllm_config)
    if k is None:
        return None
    return SuffixGate(
        k,
        int(vllm_config.speculative_config.num_speculative_tokens),
        adaptive=qwen4_adaptive_w.make_controller(vllm_config, k),
        suffix=not getattr(vllm_config.speculative_config, _NO_SUFFIX_ATTR, False),
    )


# ------------------------------------------------------------------ worker
def decode_graph_max_reqs(
    vllm_config: VllmConfig, decode_query_len: int, max_num_reqs: int
) -> int:
    """the most requests a uniform decode
    CUDA graph of this query length serves. A suffix-width verify (wider than
    DFlash2's K + 1) runs at <= SUFFIX_MAX_RUNNING requests; anything else, and
    every config without the hybrid, keeps ``max_num_reqs``."""
    spec = getattr(vllm_config, "speculative_config", None)
    k = getattr(spec, _K_ATTR, None) if spec is not None else None
    if isinstance(k, int) and decode_query_len > k + 1:
        return min(SUFFIX_MAX_RUNNING, max_num_reqs)
    return max_num_reqs


def propose_is_suffix(
    noted: bool, width: int, suffix_width: int, k: int, dummy: bool = False
) -> bool:
    """Whether a propose of ``width`` drafts is a suffix step (n-gram drafts,
    verified as point masses) on the worker.

    Wide mode (``suffix_width`` > K): the width alone says it. The scheduler
    widens a step past K only for a suffix step, and every other source of a
    SchedulerOutput (the warmup steps, which schedule the engine's full draft
    width with no step kind) must agree with it: a K-wide DFlash2 propose
    followed by a 16-wide verify is the mixed batch ``pick_draft_logits``
    refuses (it crashed a box boot).
    Default mode (``suffix_width`` == K): both kinds are K wide, so the
    scheduler's note decides. Dummy and profile runs are never suffix steps."""
    if dummy or width <= 0:
        return False
    if suffix_width > k:
        return width > k
    return bool(noted) and width == suffix_width


def note_step_kind(speculator: Any, scheduler_output: Any) -> None:
    """hand the scheduler's step kind to the
    hybrid speculator before the step's propose (no-op for any other
    speculator; execute_model and sample_tokens pair one step at a time)."""
    note = getattr(speculator, "note_suffix_step", None)
    if note is not None:
        note(bool(getattr(scheduler_output, "merlin_suffix_step", False)))


def verify_draft_logits(speculator: Any, input_batch: Any, dummy: bool = False) -> Any:
    """the draft logits a verify passes to the
    rejection sampler (the speculator's own unless it is the hybrid)."""
    pick = getattr(speculator, "verify_draft_logits", None)
    if pick is None:
        return speculator.draft_logits
    return pick(input_batch, dummy=dummy)


def verify_draft_plan(
    speculator: Any, input_batch: Any, dummy: bool = False
) -> tuple[Any, np.ndarray | None]:
    """(draft logits, drop mask) a verify
    passes to the rejection sampler. The mask is None unless the hybrid met a
    mixed batch (see ``plan_verify``)."""
    plan = getattr(speculator, "verify_draft_plan", None)
    if plan is None:
        return speculator.draft_logits, None
    return plan(input_batch, dummy=dummy)


def pick_draft_logits(
    draft_logits: Any,
    suffix_flags: np.ndarray,
    k: int,
    idx_mapping_np: np.ndarray,
    num_draft_tokens_per_req: np.ndarray | None,
    num_reqs: int,
    dummy: bool = False,
) -> Any:
    """The ``draft_logits`` argument of a verify: see ``plan_verify``."""
    return plan_verify(
        draft_logits,
        suffix_flags,
        k,
        idx_mapping_np,
        num_draft_tokens_per_req,
        num_reqs,
        dummy,
    )[0]


def plan_verify(
    draft_logits: Any,
    suffix_flags: np.ndarray,
    k: int,
    idx_mapping_np: np.ndarray,
    num_draft_tokens_per_req: np.ndarray | None,
    num_reqs: int,
    dummy: bool = False,
) -> tuple[Any, np.ndarray | None]:
    """(draft_logits argument, drop mask) of a verify batch.

    None for a batch of suffix drafts (point masses), the DFlash2 logits for
    a batch of DFlash2 drafts. A row wider than K can only hold suffix drafts.

    The scheduler keeps a verify batch to one kind, but the worker must not
    stop the engine if it ever is not: no single logits argument is right for
    both kinds (point-mass verification of sampled DFlash2 drafts would bias
    the output). A mixed batch (or a DFlash2-flagged row wider than K) keeps
    one kind, and the second return value is a per-batch-row bool mask of the
    requests whose drafts the verify must drop: the rejection sampler reads
    them as ``-1`` placeholders, i.e. rejected at once and resampled from the
    target, which is exact. The kept kind is the larger one (ties: DFlash2),
    except that wide rows only fit the point-mass path, so suffix is kept.
    The dropped requests re-propose on this step's propose. The mask is None
    when nothing is dropped."""
    if num_draft_tokens_per_req is None:
        return draft_logits, None
    counts = np.asarray(num_draft_tokens_per_req[:num_reqs])
    rows = counts > 0
    if not rows.any():
        return draft_logits, None
    wide = int(counts.max()) > k
    if dummy:
        # Dummy / profile verifies: no proposal behind the drafts; a width the
        # DFlash2 logits cannot index must not read them.
        return (None if wide else draft_logits), None
    row_suffix = np.asarray(suffix_flags)[np.asarray(idx_mapping_np[:num_reqs])]
    flags = row_suffix[rows]
    if flags.all():
        return None, None
    if not flags.any() and not wide:
        return draft_logits, None
    # Mixed batch (or DFlash2-flagged drafts in a row wider than K).
    keep_suffix = wide or int(flags.sum()) > int((~flags).sum())
    if keep_suffix:
        return None, rows & ~row_suffix
    return draft_logits, rows & row_suffix


def drop_draft_mask(
    cu_num_logits_np: np.ndarray, drop_reqs: np.ndarray, num_logits: int
) -> np.ndarray:
    """Flat bool mask over the verify batch's draft-token array: True for every
    draft of a request in ``drop_reqs``. Request r's drafts sit at flat indices
    cu[r] + 1 .. cu[r + 1] - 1 (row j's draft is read at index j + 1)."""
    mask = np.zeros(num_logits, dtype=bool)
    for r in np.nonzero(drop_reqs)[0]:
        mask[int(cu_num_logits_np[r]) + 1 : int(cu_num_logits_np[r + 1])] = True
    return mask
