# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Per-step suffix lookup drafter across DFlash2, MTP, and no-drafter modes.

Default OFF behind ``MERLIN_SPEC_LOOKUP`` (strict "0"/"1"). When off, all three
modes are byte-identical to the base engine: no spec config is synthesized,
no runner lookup hook is instantiated, and the inner speculator runs untouched.

When on, ``ModelRunner`` attaches one ``LookupProposeHook`` beside the bare
unwrapped speculator (DFlash2, MTP, or ``LookupOnlySpeculator``):
- TP-rank agreement: records are committed strictly by deterministic horizon
  (records older than the horizon are synchronized and committed; newer ones
  stay in flight — never ``copy_event.query()``). Both async and sync modes
  keep horizon >= 1 so propose never waits on step N's own copy event.
- Committed-history planning: hit candidates vs confirmed misses are decided
  strictly from committed history in a rank-identical way, so async and sync
  modes both reach DFlash2 ``propose(0)``, MTP ``propose(1)``, inner-drafter
  fallback, and no-drafter width-1 verification on confirmed misses.
- Off-critical-path build: prompts longer than ``eager_index_threshold`` are
  indexed off ``add_request``; cold prefill chunks share a per-step cap
  (default ``prefill_chunk_budget = 8192`` tokens/step), while any remainder,
  prefix-cache-skipped tokens, and decode catch-up draw from
  ``cache_catchup_budget`` (1024/step).
- Zero blocking H2D copies in the step path: all host-to-device metadata and
  draft transfers use a ring of reusable pinned staging buffers with
  ``non_blocking=True``, explicit per-stage copy events before reuse, and
  batched GPU scatter/point-mass writes.
- Slot generation counters prevent stale async outputs from double-appending
  after same-slot, same-ID preemption/resume.
- Per-slot device masking: padded tail positions are always masked directly
  from device ``_slot_valid_len_gpu`` with no batch-global flags that could
  be cleared by interleaved batches.
- Adaptive estimator isolation: lookup-sourced and skipped-drafter outcomes
  are masked out of ``OnlineAcceptanceEstimator``, shortened drafter fallbacks
  (e.g. MTP ``propose(1)`` divergence) cap estimator observations and zero
  stale tail confidences past ``valid_len``, and lookup rows override inner
  drafter confidences before ``AdaptiveVerificationManager.record_confidences``.
- Concurrency cutoff (no-drafter mode only, ``MERLIN_SPEC_LOOKUP_MAX_BATCH``,
  default 2): a step with more requests than the cutoff proposes nothing; its
  rows are confirmed misses without a match, so the next step drops to width
  1 and runs as plain decode (the w1-plain route). DFlash2/MTP: inert.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.spec_lookup_config import (
    EXACT_REJECTION_METHODS,
    LOOKUP_METHOD_NAME,
    NO_DRAFTER_LOOKUP_K,
    configure_spec_lookup,
    lookup_max_batch,
    validate_lookup_spec_config,
    verify_no_drafter_recoverssm,
)
from vllm.merlin.stand_down import stand_down
from vllm.merlin.spec_lookup_matcher import (
    DEFAULT_LOOKUP_MAX_N,
    DEFAULT_LOOKUP_MIN_N,
    ExtendedMatch,
    IncrementalSuffixIndex,
    LookupMatch,
    LookupMatcher,
)
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)

# Backward-compatible alias for callers importing config synthesis from here.
maybe_configure_no_drafter_spec = configure_spec_lookup

DFLASH2_LOOKUP_MAX_K: int = 7

# Off-critical-path prompt indexing budgets (deterministic across TP ranks).
# Cold prefill chunks share a per-step cap (default 8192 tokens/step); any
# remainder rolls into the existing bounded catch-up path (1024 tokens/step).
DEFAULT_EAGER_INDEX_THRESHOLD: int = 256
DEFAULT_PREFILL_CHUNK_INDEX_BUDGET: int = 8192
DEFAULT_CACHE_CATCHUP_BUDGET: int = 1024

# Source identifiers for tokens/step accounting (read by box ABBA).
SOURCE_NONE: int = 0
SOURCE_LOOKUP: int = 1
SOURCE_DFLASH2: int = 2
SOURCE_MTP: int = 3

SOURCE_NAMES: dict[int, str] = {
    SOURCE_NONE: "none",
    SOURCE_LOOKUP: "lookup",
    SOURCE_DFLASH2: "dflash2",
    SOURCE_MTP: "mtp",
}
VALID_SOURCES: tuple[str, ...] = ("lookup", "dflash2", "mtp", "none")

_PROM_LOCK = threading.Lock()
_PROM_COUNTERS: dict[str, Any] | None = None


def is_spec_lookup_enabled() -> bool:
    """Single worker read site for ``MERLIN_SPEC_LOOKUP`` (default False)."""
    return bool(envs.MERLIN_SPEC_LOOKUP)


def _is_tp_rank_zero() -> bool:
    """Return True on TP rank 0 (or when distributed state is not initialized)."""
    try:
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            return get_tensor_model_parallel_rank() == 0
    except Exception:
        pass
    return True


@contextlib.contextmanager
def _gpu_sync_allowed_ctx():
    try:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        with gpu_sync_allowed():
            yield
    except Exception:
        yield


def extract_mm_placeholder_token_ids(model_config: Any) -> frozenset[int]:
    """Collect multimodal placeholder token IDs that lookup must never copy."""
    if model_config is None:
        return frozenset()
    ids: set[int] = set()
    attr_names = (
        "image_token_id",
        "image_token_index",
        "video_token_id",
        "video_token_index",
        "audio_token_id",
        "audio_token_index",
        "vision_start_token_id",
        "vision_end_token_id",
        "image_start_token_id",
        "image_end_token_id",
        "media_placeholder_token_id",
    )
    for cfg in (
        getattr(model_config, "hf_config", None),
        getattr(model_config, "hf_text_config", None),
    ):
        if cfg is None:
            continue
        for attr in attr_names:
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                ids.add(val)
    return frozenset(ids)


def _get_prom_counters() -> dict[str, Any]:
    global _PROM_COUNTERS
    if _PROM_COUNTERS is not None:
        return _PROM_COUNTERS
    with _PROM_LOCK:
        if _PROM_COUNTERS is not None:
            return _PROM_COUNTERS
        try:
            from prometheus_client import Counter

            _PROM_COUNTERS = {
                "steps": Counter(
                    "vllm:merlin_spec_lookup_steps_total",
                    "Decode verification steps split by draft source.",
                    labelnames=("source",),
                ),
                "draft_tokens": Counter(
                    "vllm:merlin_spec_lookup_draft_tokens_total",
                    "Valid draft tokens verified, split by draft source.",
                    labelnames=("source",),
                ),
                "accepted_tokens": Counter(
                    "vllm:merlin_spec_lookup_accepted_tokens_total",
                    "Accepted draft tokens verified, split by draft source.",
                    labelnames=("source",),
                ),
                "emitted_tokens": Counter(
                    "vllm:merlin_spec_lookup_emitted_tokens_total",
                    "Total emitted tokens (accepted + bonus), split by draft source.",
                    labelnames=("source",),
                ),
            }
        except Exception as exc:
            logger.info(
                "MERLIN_SPEC_LOOKUP: its four Prometheus counters are missing from "
                "/metrics (%s); the lookup itself runs.", exc,
            )
            _PROM_COUNTERS = {}
        return _PROM_COUNTERS


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    arr = np.fromiter(values, dtype=np.float64, count=len(values))
    return float(np.percentile(arr, q))


@dataclass
class SourceBucket:
    steps: int = 0
    draft_tokens: int = 0
    accepted_tokens: int = 0
    emitted_tokens: int = 0

    @property
    def tokens_per_step(self) -> float:
        return (self.emitted_tokens / self.steps) if self.steps > 0 else 0.0

    @property
    def acceptance_rate(self) -> float:
        return (
            (self.accepted_tokens / self.draft_tokens)
            if self.draft_tokens > 0
            else 0.0
        )


class LookupSourceStats:
    """Tracks per-source tokens/step, hit rate, and mixed-decode indexing p99."""

    def __init__(
        self,
        mode: str,
        log_interval_s: float = 30.0,
        *,
        log_enabled: bool | None = None,
        keep_place: bool = False,
    ) -> None:
        self.mode = mode
        self.keep_place = bool(keep_place)
        # Matches that stayed on the place being copied (MERLIN_SPEC_LOOKUP_KEEP_PLACE).
        self.kept_places: int = 0
        self.log_interval_s = float(log_interval_s)
        self._log_enabled = (
            _is_tp_rank_zero() if log_enabled is None else bool(log_enabled)
        )
        self.buckets: dict[str, SourceBucket] = {
            name: SourceBucket() for name in VALID_SOURCES
        }
        self.lookup_hits: int = 0
        self.lookup_misses: int = 0
        self._index_ms_window: deque[float] = deque(maxlen=4096)
        self._mixed_decode_index_ms_window: deque[float] = deque(maxlen=4096)
        self._decode_index_ms_window: deque[float] = deque(maxlen=4096)
        self.index_steps: int = 0
        self.index_tokens_total: int = 0
        self.index_max_ms: float = 0.0
        self.mixed_decode_steps: int = 0
        self.mixed_decode_index_steps: int = 0
        self.mixed_decode_index_tokens: int = 0
        self.mixed_decode_index_max_ms: float = 0.0
        self.decode_index_steps: int = 0
        # Steps above the no-drafter concurrency cutoff (no lookup proposed).
        self.cutoff_steps: int = 0
        self._last_log_t: float = time.monotonic()
        # Per-source Prometheus children, bound on first use (rank 0 only).
        self._prom_children: dict[str, tuple[Any, ...]] = {}

    def record_proposal(self, matched: bool) -> None:
        if matched:
            self.lookup_hits += 1
        else:
            self.lookup_misses += 1

    def record_indexing(
        self,
        *,
        elapsed_ms: float,
        tokens: int,
        is_mixed_decode: bool,
        has_decode: bool,
    ) -> None:
        ms = max(0.0, float(elapsed_ms))
        toks = max(0, int(tokens))
        if toks > 0:
            self.index_steps += 1
            self.index_tokens_total += toks
            self._index_ms_window.append(ms)
            if ms > self.index_max_ms:
                self.index_max_ms = ms
            if has_decode:
                self.decode_index_steps += 1
                self._decode_index_ms_window.append(ms)
        if is_mixed_decode:
            self.mixed_decode_steps += 1
            self._mixed_decode_index_ms_window.append(ms)
            if toks > 0:
                self.mixed_decode_index_steps += 1
                self.mixed_decode_index_tokens += toks
            if ms > self.mixed_decode_index_max_ms:
                self.mixed_decode_index_max_ms = ms

    def record_verification(
        self,
        source_name: str,
        *,
        draft_tokens: int,
        accepted_tokens: int,
        emitted_tokens: int,
    ) -> None:
        bucket = self.buckets.get(source_name)
        if bucket is None:
            bucket = self.buckets[source_name] = SourceBucket()
        bucket.steps += 1
        bucket.draft_tokens += max(0, int(draft_tokens))
        bucket.accepted_tokens += max(0, int(accepted_tokens))
        bucket.emitted_tokens += max(0, int(emitted_tokens))

        if not self._log_enabled:
            return
        children = self._prom_children.get(source_name)
        if children is None:
            # Bound once per source: labels() takes the metric's lock and
            # builds the label key on every call; the child it returns is the
            # same object each time, so increments land on the same series.
            prom = _get_prom_counters()
            if not prom:
                return
            try:
                children = tuple(
                    prom[name].labels(source=source_name)
                    for name in (
                        "steps", "draft_tokens", "accepted_tokens", "emitted_tokens"
                    )
                )
            except Exception:
                return
            self._prom_children[source_name] = children
        try:
            steps_c, draft_c, accepted_c, emitted_c = children
            steps_c.inc(1)
            if draft_tokens > 0:
                draft_c.inc(int(draft_tokens))
            if accepted_tokens > 0:
                accepted_c.inc(int(accepted_tokens))
            if emitted_tokens > 0:
                emitted_c.inc(int(emitted_tokens))
        except Exception:
            pass

    @property
    def lookup_hit_rate(self) -> float:
        total = self.lookup_hits + self.lookup_misses
        return (self.lookup_hits / total) if total > 0 else 0.0

    def snapshot(self) -> dict[str, Any]:
        total_steps = sum(b.steps for b in self.buckets.values())
        total_emitted = sum(b.emitted_tokens for b in self.buckets.values())
        by_source: dict[str, dict[str, Any]] = {}
        for name, b in self.buckets.items():
            by_source[name] = {
                "steps": b.steps,
                "draft_tokens": b.draft_tokens,
                "accepted_tokens": b.accepted_tokens,
                "emitted_tokens": b.emitted_tokens,
                "tokens_per_step": b.tokens_per_step,
                "acceptance_rate": b.acceptance_rate,
            }
        return {
            "mode": self.mode,
            "lookup_hits": self.lookup_hits,
            "lookup_misses": self.lookup_misses,
            "lookup_hit_rate": self.lookup_hit_rate,
            "cutoff_steps": self.cutoff_steps,
            "kept_places": self.kept_places,
            "total_steps": total_steps,
            "total_emitted_tokens": total_emitted,
            "overall_tokens_per_step": (
                (total_emitted / total_steps) if total_steps > 0 else 0.0
            ),
            "by_source": by_source,
            "indexing": {
                "index_steps": self.index_steps,
                "index_tokens_total": self.index_tokens_total,
                "index_p99_ms": _percentile(self._index_ms_window, 99.0),
                "index_max_ms": self.index_max_ms,
                "mixed_decode_steps": self.mixed_decode_steps,
                "mixed_decode_index_steps": self.mixed_decode_index_steps,
                "mixed_decode_index_tokens": self.mixed_decode_index_tokens,
                "mixed_decode_index_p50_ms": _percentile(
                    self._mixed_decode_index_ms_window, 50.0
                ),
                "mixed_decode_index_p99_ms": _percentile(
                    self._mixed_decode_index_ms_window, 99.0
                ),
                "mixed_decode_index_max_ms": self.mixed_decode_index_max_ms,
                "decode_index_steps": self.decode_index_steps,
                "decode_index_p99_ms": _percentile(
                    self._decode_index_ms_window, 99.0
                ),
            },
        }

    def format_log_line(self) -> str:
        snap = self.snapshot()
        parts = [
            f"MERLIN_SPEC_LOOKUP stats: mode={snap['mode']}",
            f"hits={snap['lookup_hits']}/{snap['lookup_hits'] + snap['lookup_misses']}"
            f" ({snap['lookup_hit_rate'] * 100.0:.1f}%)",
            f"overall_tok_per_step={snap['overall_tokens_per_step']:.3f}",
        ]
        if snap["cutoff_steps"] > 0:
            parts.append(f"cutoff_steps={snap['cutoff_steps']}")
        if self.keep_place:
            parts.append(f"kept_places={snap['kept_places']}")
        for name in VALID_SOURCES:
            b = snap["by_source"][name]
            if b["steps"] == 0:
                continue
            parts.append(
                f"{name}[steps={b['steps']} draft={b['draft_tokens']} "
                f"acc={b['accepted_tokens']} emit={b['emitted_tokens']} "
                f"tok/step={b['tokens_per_step']:.3f}]"
            )
        idx_snap = snap["indexing"]
        if idx_snap["mixed_decode_steps"] > 0 or idx_snap["index_steps"] > 0:
            parts.append(
                f"idx[toks={idx_snap['index_tokens_total']} "
                f"p99={idx_snap['index_p99_ms']:.2f}ms "
                f"mixed_dec_n={idx_snap['mixed_decode_steps']} "
                f"mixed_dec_idx_n={idx_snap['mixed_decode_index_steps']} "
                f"mixed_dec_p99={idx_snap['mixed_decode_index_p99_ms']:.2f}ms "
                f"mixed_dec_max={idx_snap['mixed_decode_index_max_ms']:.2f}ms]"
            )
        return " ".join(parts)

    def maybe_log(self, *, force: bool = False) -> None:
        if not self._log_enabled:
            return
        total = self.lookup_hits + self.lookup_misses
        if (
            total == 0
            and not any(b.steps > 0 for b in self.buckets.values())
            and self.mixed_decode_steps == 0
            and self.index_steps == 0
            and self.cutoff_steps == 0
        ):
            return
        now = time.monotonic()
        if not force and (now - self._last_log_t) < self.log_interval_s:
            return
        self._last_log_t = now
        logger.info("%s", self.format_log_line())


class _PinnedH2DBuffer:
    """Reusable pinned CPU + GPU buffer pair for non-blocking H2D transfers."""

    __slots__ = ("_pin", "cpu", "gpu", "np")

    def __init__(
        self,
        *shape: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self._pin = device.type != "cpu" and torch.cuda.is_available()
        with torch.inference_mode(False):
            self.cpu = torch.zeros(
                shape, dtype=dtype, device="cpu", pin_memory=self._pin
            )
            self.gpu = torch.zeros(shape, dtype=dtype, device=device)
        self.np: np.ndarray = self.cpu.numpy()

    def copy_to_gpu(self, n: int) -> torch.Tensor:
        if n <= 0:
            return self.gpu[:0]
        dst = self.gpu[:n]
        dst.copy_(self.cpu[:n], non_blocking=self._pin)
        return dst


class _StepStagingBuffers:
    """One slot in the pinned H2D staging ring with explicit reuse event."""

    __slots__ = (
        "meta_reqs",
        "meta_src",
        "meta_vlen",
        "hit_rows",
        "hit_toks",
        "miss_none_rows",
        "miss_none_reqs",
        "pm_rows",
        "pm_toks",
        "async_miss_reqs",
        "async_miss_rows",
        "async_cand_meta",
        "async_cand_win",
        "async_pm_local_rows",
        "async_pm_cand_idx",
        "copy_event",
        "_in_use",
        "_device",
        "_max_reqs",
    )

    def __init__(
        self,
        max_reqs: int,
        width: int,
        win_cap: int,
        device: torch.device,
    ) -> None:
        self._device = device
        self._max_reqs = max(1, int(max_reqs))
        w = max(1, int(width))
        wc = max(1, int(win_cap))
        m = self._max_reqs
        self.meta_reqs = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        self.meta_src = _PinnedH2DBuffer(m, dtype=torch.int8, device=device)
        self.meta_vlen = _PinnedH2DBuffer(m, dtype=torch.int32, device=device)
        self.hit_rows = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        self.hit_toks = _PinnedH2DBuffer(m, w, dtype=torch.int64, device=device)
        self.miss_none_rows = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        self.miss_none_reqs = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        self.pm_rows = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        self.pm_toks = _PinnedH2DBuffer(m, w, dtype=torch.int64, device=device)
        self.async_miss_reqs = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        self.async_miss_rows = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        # Packs [row_i, req_idx, base_len, max_shift, win_len] into one H2D copy.
        self.async_cand_meta = _PinnedH2DBuffer(m, 5, dtype=torch.int64, device=device)
        self.async_cand_win = _PinnedH2DBuffer(m, wc, dtype=torch.int64, device=device)
        self.async_pm_local_rows = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        self.async_pm_cand_idx = _PinnedH2DBuffer(m, dtype=torch.int64, device=device)
        self.copy_event: Any = (
            torch.Event(blocking=False)
            if (device.type != "cpu" and torch.cuda.is_available())
            else None
        )
        self._in_use: bool = False

    def wait_for_reuse(self) -> None:
        """Synchronize this slot's prior H2D copy event before overwriting buffers."""
        if self._in_use and self.copy_event is not None:
            sync_fn = getattr(self.copy_event, "synchronize", None)
            if sync_fn is not None:
                with _gpu_sync_allowed_ctx():
                    sync_fn()
            self._in_use = False

    def mark_copied(self) -> None:
        """Record completion of this slot's non-blocking H2D copies."""
        if self.copy_event is not None:
            rec_fn = getattr(self.copy_event, "record", None)
            if rec_fn is not None:
                rec_fn()
            self._in_use = True

    def ensure_win_cap(self, needed_cols: int) -> None:
        if needed_cols > self.async_cand_win.np.shape[1]:
            new_cap = max(needed_cols, self.async_cand_win.np.shape[1] * 2)
            self.async_cand_win = _PinnedH2DBuffer(
                self._max_reqs, new_cap, dtype=torch.int64, device=self._device
            )


def _resolve_draft_logits_row(
    draft_logits: Any,
    req_state_idx: int,
    *,
    batch_pos: int | None = None,
) -> int:
    """Resolve local row index in a replicated or batch-sharded DraftLogitsCache.

    Uses host-known shard metadata (``_num_shards`` / ``_shard_idx``) when
    available so batch-sharded TP never triggers a GPU ``.item()`` sync.
    """
    row_mapping = getattr(draft_logits, "row_mapping", None)
    if row_mapping is None:
        return int(req_state_idx)
    num_shards = getattr(draft_logits, "_num_shards", None)
    shard_idx = getattr(draft_logits, "_shard_idx", None)
    if batch_pos is not None and num_shards is not None and shard_idx is not None:
        if (batch_pos % int(num_shards)) != int(shard_idx):
            return -1
        return batch_pos // int(num_shards)
    if isinstance(row_mapping, torch.Tensor) and row_mapping.device.type == "cpu":
        return int(row_mapping[req_state_idx].item())
    return -1


def write_point_mass_draft_logits(
    draft_logits: Any,
    candidate_sampler: Any,
    req_state_idx: int,
    tokens: Sequence[int],
    num_steps: int,
    *,
    batch_pos: int | None = None,
) -> None:
    """Write exact one-hot point-mass draft logits for one confirmed lookup hit."""
    if draft_logits is None:
        return
    row = _resolve_draft_logits_row(
        draft_logits, req_state_idx, batch_pos=batch_pos
    )
    if row < 0:
        return
    values: torch.Tensor = (
        draft_logits.values if hasattr(draft_logits, "values") else draft_logits
    )
    steps = min(int(num_steps), int(values.shape[1]), len(tokens))
    if steps <= 0:
        return
    rows_t = torch.tensor([row], dtype=torch.int64, device=values.device)
    toks_t = torch.tensor(
        [[int(t) for t in tokens[:steps]]], dtype=torch.int64, device=values.device
    )
    step_arange = torch.arange(steps, dtype=torch.int64, device=values.device)
    write_point_mass_draft_logits_batch(
        draft_logits,
        candidate_sampler,
        rows_t,
        toks_t,
        steps,
        step_arange=step_arange,
    )


def write_point_mass_draft_logits_batch(
    draft_logits: Any,
    candidate_sampler: Any,
    local_rows: torch.Tensor,  # [P], int64 on device
    tokens: torch.Tensor,  # [P, >=steps], int64 on device
    num_steps: int,
    *,
    step_arange: torch.Tensor,
    zero_t: torch.Tensor | None = None,
) -> None:
    """Batched point-mass draft logits write (zero per-row/per-step Python loops)."""
    if draft_logits is None or int(local_rows.shape[0]) == 0:
        return
    values: torch.Tensor = (
        draft_logits.values if hasattr(draft_logits, "values") else draft_logits
    )
    vocab_size = int(values.shape[-1])
    steps = min(int(num_steps), int(values.shape[1]), int(tokens.shape[1]))
    if steps <= 0:
        return
    p_count = int(local_rows.shape[0])
    tok_slice = tokens[:, :steps]
    tok_valid = (tok_slice >= 0) & (tok_slice < vocab_size)
    tok_clamped = tok_slice.clamp(0, vocab_size - 1)
    step_ids = step_arange[:steps]
    row_2d = local_rows.unsqueeze(1).expand(p_count, steps)
    step_2d = step_ids.unsqueeze(0).expand(p_count, steps)
    z_t = (
        zero_t.to(values.dtype)
        if zero_t is not None
        else torch.zeros((), dtype=values.dtype, device=values.device)
    )

    cached_ids = (
        getattr(candidate_sampler, "cached_candidate_ids", None)
        if candidate_sampler is not None
        else None
    )
    if cached_ids is not None:
        old_ids = cached_ids[local_rows, :steps]  # [P, steps, top_k]
        row_3d = local_rows[:, None, None].expand_as(old_ids)
        step_3d = step_ids[None, :, None].expand_as(old_ids)
        values[row_3d, step_3d, old_ids] = float("-inf")
        cur_vals = values[row_2d, step_2d, tok_clamped]
        values[row_2d, step_2d, tok_clamped] = torch.where(tok_valid, z_t, cur_vals)
        safe_toks = torch.where(tok_valid, tok_clamped, torch.zeros_like(tok_clamped))
        cached_ids[local_rows, :steps] = safe_toks.unsqueeze(-1).expand_as(old_ids)
        return

    values[local_rows, :steps] = float("-inf")
    cur_vals = values[row_2d, step_2d, tok_clamped]
    values[row_2d, step_2d, tok_clamped] = torch.where(tok_valid, z_t, cur_vals)


def _write_point_mass_draft_logits_conditional_batch(
    draft_logits: Any,
    candidate_sampler: Any,
    local_rows: torch.Tensor,  # [P], int64 on device
    cand_tokens: torch.Tensor,  # [P, >=steps], int64 on device
    hit_flags: torch.Tensor,  # [P], bool on device
    num_steps: int,
    *,
    step_arange: torch.Tensor,
    neg_inf_t: torch.Tensor,
    zero_t: torch.Tensor,
) -> None:
    """Zero-sync batched conditional point-mass update on device."""
    if draft_logits is None or int(local_rows.shape[0]) == 0:
        return
    values: torch.Tensor = (
        draft_logits.values if hasattr(draft_logits, "values") else draft_logits
    )
    vocab_size = int(values.shape[-1])
    steps = min(int(num_steps), int(values.shape[1]), int(cand_tokens.shape[1]))
    if steps <= 0:
        return
    p_count = int(local_rows.shape[0])
    ni_t = neg_inf_t.to(values.dtype) if neg_inf_t.dtype != values.dtype else neg_inf_t
    z_t = zero_t.to(values.dtype) if zero_t.dtype != values.dtype else zero_t

    step_ids = step_arange[:steps]
    tok_clamped = cand_tokens[:, :steps].clamp(0, vocab_size - 1)
    row_2d = local_rows.unsqueeze(1).expand(p_count, steps)
    step_2d = step_ids.unsqueeze(0).expand(p_count, steps)
    hit_2d = hit_flags.unsqueeze(1)

    cached_ids = (
        getattr(candidate_sampler, "cached_candidate_ids", None)
        if candidate_sampler is not None
        else None
    )
    if cached_ids is not None:
        old_ids = cached_ids[local_rows, :steps]  # [P, steps, top_k]
        row_3d = local_rows[:, None, None].expand_as(old_ids)
        step_3d = step_ids[None, :, None].expand_as(old_ids)
        hit_3d = hit_flags[:, None, None]
        old_vals = values[row_3d, step_3d, old_ids]
        values[row_3d, step_3d, old_ids] = torch.where(hit_3d, ni_t, old_vals)
        cur_vals = values[row_2d, step_2d, tok_clamped]
        values[row_2d, step_2d, tok_clamped] = torch.where(hit_2d, z_t, cur_vals)
        cached_ids[local_rows, :steps] = torch.where(
            hit_3d, tok_clamped.unsqueeze(-1).expand_as(old_ids), old_ids
        )
        return

    dense_slice = values[local_rows, :steps]  # [P, steps, vocab_size]
    values[local_rows, :steps] = torch.where(
        hit_flags[:, None, None], ni_t, dense_slice
    )
    cur_vals = values[row_2d, step_2d, tok_clamped]
    values[row_2d, step_2d, tok_clamped] = torch.where(hit_2d, z_t, cur_vals)


def _unwrap_gpu_tensor(buf: Any) -> torch.Tensor | np.ndarray:
    if hasattr(buf, "gpu"):
        return buf.gpu
    return buf


def _infer_mode(vllm_config: "VllmConfig", speculator: BaseSpeculator | None) -> str:
    if speculator is None or isinstance(speculator, LookupOnlySpeculator):
        return "none"
    spec = getattr(vllm_config, "speculative_config", None)
    method = getattr(spec, "method", None)
    if method == LOOKUP_METHOD_NAME:
        return "none"
    if method in ("dflash", "dspark"):
        return "dflash2"
    if method == "mtp":
        return "mtp"
    cls_name = type(speculator).__name__.lower()
    if "dflash" in cls_name or "dspark" in cls_name:
        return "dflash2"
    if "mtp" in cls_name:
        return "mtp"
    stand_down(
        logger,
        "MERLIN_SPEC_LOOKUP (drafter)",
        f"it does not know the drafter {method or cls_name}",
        "the lookup drives it like an MTP drafter",
    )
    return "mtp"


class LookupOnlySpeculator(BaseSpeculator):
    """Minimal standalone speculator for no-drafter per-step lookup mode."""

    num_query_per_req: int = 1
    num_extra_query_per_req: int = 0
    supports_mm_inputs: bool = False
    draft_logits = None

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        req_states: "RequestState",
    ) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        spec = vllm_config.speculative_config
        assert spec is not None
        self.num_speculative_steps = int(spec.num_speculative_tokens)
        self.max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self._draft_buf = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=device,
        )

    def init_cudagraph_manager(self, cudagraph_mode: "CUDAGraphMode") -> None:
        del cudagraph_mode

    def capture(self) -> None:
        return

    def propose(
        self,
        input_batch: "InputBatch",
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: "DPSyncState | None" = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        del (
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state,
            dummy_run,
            skip_attn_for_dummy_run,
            mm_inputs,
            is_profile,
            num_speculative_tokens,
        )
        return self._draft_buf[: int(input_batch.num_reqs)]


@dataclass(slots=True)
class _PendingStepOutput:
    """In-flight step output committed strictly by deterministic horizon."""

    req_ids: tuple[str, ...]
    idx_mapping_np: np.ndarray
    slot_generations_np: np.ndarray
    async_output: Any
    slot_sources_np: np.ndarray
    slot_valid_lens_np: np.ndarray
    slot_had_pending: np.ndarray
    slot_was_decode: np.ndarray
    meta_event: Any = None
    _gpu_keepalive: tuple[torch.Tensor, ...] = ()

    def synchronize(self) -> None:
        """Synchronize completed horizon-aged D2H events (never polls .query())."""
        copy_event = getattr(self.async_output, "copy_event", None)
        if copy_event is not None:
            sync_fn = getattr(copy_event, "synchronize", None)
            if sync_fn is not None:
                with _gpu_sync_allowed_ctx():
                    sync_fn()
        if self.meta_event is not None:
            sync_fn = getattr(self.meta_event, "synchronize", None)
            if sync_fn is not None:
                with _gpu_sync_allowed_ctx():
                    sync_fn()


@dataclass(slots=True)
class _LookupStepPlan:
    """Host-side per-step lookup plan built identically on every TP rank."""

    width: int
    cap_k: int
    propose_width: int
    idx_list: list[int]
    is_prefilling: list[bool]
    # Exact CPU-committed decisions: inflight == 0 matches/misses plus
    # inflight > 0 confirmed misses (committed history has no candidate).
    cpu_matches: dict[int, LookupMatch]
    # Async in-flight candidates with a confirmed committed-history match
    # (inflight > 0 and ext is not None and len(ext.cont_tokens) > 1):
    # maps row_i -> (base_len, max_shift, ExtendedMatch).
    async_cands: dict[int, tuple[int, int, ExtendedMatch]]
    all_confirmed_hit: bool
    all_confirmed_miss: bool
    # No-drafter step above the concurrency cutoff: no row was matched.
    cut_off: bool = False


class LookupProposeHook:
    """Post-propose lookup hook attached to ``ModelRunner`` beside the bare speculator.

    Never subclasses or wraps ``DraftModelSpeculator``; the inner speculator
    keeps every override, attribute, and CUDA-graph manager intact.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        req_states: "RequestState",
        speculator: BaseSpeculator,
        *,
        min_n: int = DEFAULT_LOOKUP_MIN_N,
        max_n: int = DEFAULT_LOOKUP_MAX_N,
        inflight_horizon: int | None = None,
        eager_index_threshold: int = DEFAULT_EAGER_INDEX_THRESHOLD,
        prefill_chunk_budget: int | None = DEFAULT_PREFILL_CHUNK_INDEX_BUDGET,
        cache_catchup_budget: int = DEFAULT_CACHE_CATCHUP_BUDGET,
    ) -> None:
        validate_lookup_spec_config(vllm_config)

        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        self.speculator = speculator
        self.mode = _infer_mode(vllm_config, speculator)
        self.fallback_source: int = (
            SOURCE_DFLASH2
            if self.mode == "dflash2"
            else (SOURCE_MTP if self.mode == "mtp" else SOURCE_NONE)
        )

        spec = vllm_config.speculative_config
        assert spec is not None
        self.num_speculative_steps = int(spec.num_speculative_tokens)
        if self.mode == "dflash2" and self.num_speculative_steps > DFLASH2_LOOKUP_MAX_K:
            stand_down(
                logger,
                "MERLIN_SPEC_LOOKUP",
                f"a copy holds at most {DFLASH2_LOOKUP_MAX_K} tokens and only a full "
                f"row may replace this drafter's K={self.num_speculative_steps}",
                "the drafter alone",
            )
        self.max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.async_scheduling = bool(
            getattr(vllm_config.scheduler_config, "async_scheduling", False)
        )
        self.dp_size = int(vllm_config.parallel_config.data_parallel_size)
        self.pp_size = int(
            getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1)
        )

        # Deterministic TP-identical commit horizon (never polls event.query()):
        # records older than _inflight_horizon are synchronized and committed;
        # newer ones stay in flight on every rank. Both async and sync modes
        # default to horizon >= 1 so propose never waits on step N's own event.
        if inflight_horizon is not None:
            self._inflight_horizon = max(0, int(inflight_horizon))
        elif self.async_scheduling:
            async_depth = int(
                getattr(vllm_config.scheduler_config, "async_scheduling_depth", 2)
            )
            default_batches = self.pp_size + max(1, async_depth) - 1
            self._inflight_horizon = max(
                1, int(getattr(vllm_config, "max_concurrent_batches", default_batches))
            )
        else:
            self._inflight_horizon = max(1, self.pp_size - 1)

        self._eager_index_threshold = max(0, int(eager_index_threshold))
        self._prefill_chunk_budget: int | None = (
            None if prefill_chunk_budget is None else max(1, int(prefill_chunk_budget))
        )
        self._cache_catchup_budget = max(1, int(cache_catchup_budget))

        excluded = extract_mm_placeholder_token_ids(vllm_config.model_config)
        self.matcher = LookupMatcher(
            min_n=min_n,
            max_n=max_n,
            excluded_token_ids=excluded,
            keep_place=bool(envs.MERLIN_SPEC_LOOKUP_KEEP_PLACE),
        )
        self.stats = LookupSourceStats(
            mode=self.mode, keep_place=self.matcher.keep_place
        )
        # No-drafter concurrency cutoff: propose only at <= this many requests.
        # None (DFlash2/MTP) = no cutoff; those modes keep their verify width.
        self._max_batch: int | None = (
            lookup_max_batch() if self.mode == "none" else None
        )

        # Per-request incremental committed-token indices (keyed by slot index).
        self._indices: list[IncrementalSuffixIndex | None] = [None] * self.max_num_reqs
        self._slot_req_id: list[str | None] = [None] * self.max_num_reqs
        self._slot_generation = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._pending_prompt_tokens: list[list[int] | None] = [None] * self.max_num_reqs
        self._indexed_prompt_len = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._index_ready = np.zeros(self.max_num_reqs, dtype=bool)
        self._deferred_gen_tokens: list[list[int]] = [
            [] for _ in range(self.max_num_reqs)
        ]
        self._inflight_count = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._pending_outputs: deque[_PendingStepOutput] = deque()

        # Per-slot pending draft metadata (host mirror + device mirror).
        init_valid = 0 if self.mode == "none" else self.num_speculative_steps
        self.slot_source = np.full(
            self.max_num_reqs, self.fallback_source, dtype=np.int8
        )
        self.slot_valid_len = np.full(self.max_num_reqs, init_valid, dtype=np.int32)
        self.slot_has_pending = np.zeros(self.max_num_reqs, dtype=bool)
        # Rank-identical host flag: True iff the slot's pending draft step had
        # a committed-history lookup match/candidate.
        self._slot_has_lookup_cand = np.zeros(self.max_num_reqs, dtype=bool)
        # Per-slot host flag: True iff the slot's pending source/valid_len was
        # decided on GPU (async candidate path) and must be read back from device.
        self._slot_gpu_decided = np.zeros(self.max_num_reqs, dtype=bool)
        # Per-slot host flag: True iff the device mirrors below hold exactly the
        # host slot_source / slot_valid_len (every write since was host-decided).
        # Lets post_propose skip unchanged metadata copies and the verify-side
        # helpers skip no-op masking on steady drafter steps (no device reads).
        self._slot_gpu_synced = np.ones(self.max_num_reqs, dtype=bool)
        self._slot_source_gpu = torch.full(
            (self.max_num_reqs,),
            self.fallback_source,
            dtype=torch.int8,
            device=device,
        )
        self._slot_valid_len_gpu = torch.full(
            (self.max_num_reqs,),
            init_valid,
            dtype=torch.int32,
            device=device,
        )
        self._draft_buf = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=device,
        )
        self._last_step_all_miss: bool = False
        self._meta_copy_stream: Any = None
        if device.type != "cpu":
            try:
                from vllm.v1.worker.gpu.async_utils import new_d2h_stream

                self._meta_copy_stream = new_d2h_stream(device)
            except Exception:
                self._meta_copy_stream = None

        # Ring of reusable pinned H2D staging buffers (zero blocking copies).
        win_cap = max(
            1,
            max(self._inflight_horizon, 1) * (self.num_speculative_steps + 1)
            + self.num_speculative_steps,
        )
        num_stage_slots = max(3, self._inflight_horizon + 2)
        self._staging_ring: list[_StepStagingBuffers] = [
            _StepStagingBuffers(
                self.max_num_reqs, self.num_speculative_steps, win_cap, device
            )
            for _ in range(num_stage_slots)
        ]
        self._staging_idx: int = 0

        # Preallocated GPU constants / index ramps (avoid per-step allocations).
        self._k_idx = torch.arange(
            max(1, self.num_speculative_steps), dtype=torch.int64, device=device
        )
        self._offsets_buf = torch.arange(
            max(1, win_cap), dtype=torch.int64, device=device
        )
        self._neg_inf_t = torch.tensor(float("-inf"), dtype=torch.float32, device=device)
        self._zero_t = torch.tensor(0.0, dtype=torch.float32, device=device)
        self._src_none_t = torch.tensor(SOURCE_NONE, dtype=torch.int8, device=device)
        self._src_lookup_t = torch.tensor(SOURCE_LOOKUP, dtype=torch.int8, device=device)
        self._src_fallback_t = torch.tensor(
            self.fallback_source, dtype=torch.int8, device=device
        )

    def _next_stage(self) -> _StepStagingBuffers:
        stage = self._staging_ring[self._staging_idx]
        self._staging_idx = (self._staging_idx + 1) % len(self._staging_ring)
        stage.wait_for_reuse()
        return stage

    def _ensure_offsets_cap(self, needed: int) -> torch.Tensor:
        if needed > int(self._offsets_buf.shape[0]):
            self._offsets_buf = torch.arange(needed, dtype=torch.int64, device=self.device)
        return self._offsets_buf[:needed]

    def _cap_k_for_width(self, width: int) -> int:
        if self.mode == "dflash2":
            return min(width, DFLASH2_LOOKUP_MAX_K)
        if self.mode == "none":
            return min(width, NO_DRAFTER_LOOKUP_K)
        return width

    # -------------------------------------------------------- Request lifecycle

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        """Register a request slot (O(1) off-critical-path for long prompts)."""
        req_id = str(getattr(new_req_data, "req_id", f"slot-{req_index}"))
        tokens = getattr(new_req_data, "prefill_token_ids", None)
        if tokens is None:
            tokens = getattr(new_req_data, "prompt_token_ids", ())
        self.add_request_tokens(req_index, req_id, tokens)

    def add_request_tokens(
        self, req_index: int, req_id: str, token_ids: Sequence[int]
    ) -> None:
        self._slot_generation[req_index] += 1
        self._slot_req_id[req_index] = req_id
        self._inflight_count[req_index] = 0
        self._deferred_gen_tokens[req_index].clear()
        self.slot_has_pending[req_index] = False
        self._slot_has_lookup_cand[req_index] = False
        self._slot_gpu_decided[req_index] = False
        self.slot_source[req_index] = self.fallback_source
        init_valid = 0 if self.mode == "none" else self.num_speculative_steps
        self.slot_valid_len[req_index] = init_valid
        self._slot_source_gpu[req_index].fill_(self.fallback_source)
        self._slot_valid_len_gpu[req_index].fill_(init_valid)
        self._slot_gpu_synced[req_index] = True

        toks = list(token_ids)
        if len(toks) <= self._eager_index_threshold:
            self._indices[req_index] = self.matcher.create_index(toks)
            self._pending_prompt_tokens[req_index] = None
            self._indexed_prompt_len[req_index] = len(toks)
            self._index_ready[req_index] = True
        else:
            # Defer prompt indexing off add_request critical path.
            self._indices[req_index] = self.matcher.create_index()
            self._pending_prompt_tokens[req_index] = toks
            self._indexed_prompt_len[req_index] = 0
            self._index_ready[req_index] = False

    def remove_request(self, req_index: int, req_id: str | None = None) -> None:
        del req_id
        if 0 <= req_index < self.max_num_reqs:
            self._slot_generation[req_index] += 1
            self._indices[req_index] = None
            self._slot_req_id[req_index] = None
            self._pending_prompt_tokens[req_index] = None
            self._indexed_prompt_len[req_index] = 0
            self._index_ready[req_index] = False
            self._deferred_gen_tokens[req_index].clear()
            self._inflight_count[req_index] = 0
            self.slot_has_pending[req_index] = False
            self._slot_has_lookup_cand[req_index] = False
            self._slot_gpu_decided[req_index] = False
            self.slot_source[req_index] = self.fallback_source
            init_valid = 0 if self.mode == "none" else self.num_speculative_steps
            self.slot_valid_len[req_index] = init_valid
            self._slot_source_gpu[req_index].fill_(self.fallback_source)
            self._slot_valid_len_gpu[req_index].fill_(init_valid)
            self._slot_gpu_synced[req_index] = True

    def reset_state(self) -> None:
        self._pending_outputs.clear()
        for stage in self._staging_ring:
            stage.wait_for_reuse()
        self._slot_generation += 1
        self._indices = [None] * self.max_num_reqs
        self._slot_req_id = [None] * self.max_num_reqs
        self._pending_prompt_tokens = [None] * self.max_num_reqs
        self._indexed_prompt_len.fill(0)
        self._index_ready.fill(False)
        for buf in self._deferred_gen_tokens:
            buf.clear()
        self._inflight_count.fill(0)
        self.slot_has_pending.fill(False)
        self._slot_has_lookup_cand.fill(False)
        self._slot_gpu_decided.fill(False)
        self.slot_source.fill(self.fallback_source)
        init_valid = 0 if self.mode == "none" else self.num_speculative_steps
        self.slot_valid_len.fill(init_valid)
        self._slot_source_gpu.fill_(self.fallback_source)
        self._slot_valid_len_gpu.fill_(init_valid)
        self._slot_gpu_synced.fill(True)
        self._last_step_all_miss = False

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = int(max_model_len)

    # ----------------------------------------- Committed async output ingestion

    def record_async_output(
        self, input_batch: "InputBatch", async_output: Any
    ) -> None:
        """Register step's AsyncOutput and commit only horizon-aged records."""
        num_reqs = int(input_batch.num_reqs)
        if num_reqs == 0:
            self.drain_committed()
            return
        idx_np = np.asarray(input_batch.idx_mapping_np[:num_reqs], dtype=np.int64)
        req_ids = tuple(input_batch.req_ids[:num_reqs])
        slot_gens_np = self._slot_generation[idx_np].copy()
        is_prefilling = getattr(input_batch, "is_prefilling_np", None)
        was_decode = np.asarray(
            [
                False
                if (is_prefilling is not None and bool(is_prefilling[i]))
                else True
                for i in range(num_reqs)
            ],
            dtype=bool,
        )
        had_pending = self.slot_has_pending[idx_np].copy()
        self.slot_has_pending[idx_np] = False
        use_gpu_meta = bool(np.any(self._slot_gpu_decided[idx_np]))
        self._slot_gpu_decided[idx_np] = False

        meta_event = None
        keepalive: tuple[torch.Tensor, ...] = ()
        if use_gpu_meta:
            idx_t = input_batch.idx_mapping[:num_reqs]
            src_gpu = self._slot_source_gpu.index_select(0, idx_t)
            vlen_gpu = self._slot_valid_len_gpu.index_select(0, idx_t)
            if self.device.type == "cpu":
                sources_np = src_gpu.numpy().copy()
                vlens_np = vlen_gpu.numpy().copy()
            else:
                from vllm.v1.worker.gpu.async_utils import async_copy_to_np, stream

                main_stream = torch.accelerator.current_stream(self.device)
                copy_stream = self._meta_copy_stream or main_stream
                meta_event = torch.Event(blocking=True)
                with stream(copy_stream, main_stream):
                    copy_stream.wait_stream(main_stream)
                    sources_np = async_copy_to_np(src_gpu)
                    vlens_np = async_copy_to_np(vlen_gpu)
                    meta_event.record(copy_stream)
                keepalive = (src_gpu, vlen_gpu)
        else:
            sources_np = self.slot_source[idx_np].copy()
            vlens_np = self.slot_valid_len[idx_np].copy()

        for req_idx in idx_np:
            if 0 <= int(req_idx) < self.max_num_reqs:
                self._inflight_count[int(req_idx)] += 1

        self._pending_outputs.append(
            _PendingStepOutput(
                req_ids=req_ids,
                idx_mapping_np=idx_np,
                slot_generations_np=slot_gens_np,
                async_output=async_output,
                slot_sources_np=sources_np,
                slot_valid_lens_np=vlens_np,
                slot_had_pending=had_pending,
                slot_was_decode=was_decode,
                meta_event=meta_event,
                _gpu_keepalive=keepalive,
            )
        )
        # Commit strictly by deterministic horizon (identical across all TP ranks).
        self.drain_committed()

    def drain_committed(self, *, force_all: bool = False) -> int:
        """Synchronize and commit records older than the fixed horizon."""
        target_len = 0 if force_all else self._inflight_horizon
        drained = 0
        while len(self._pending_outputs) > target_len:
            rec = self._pending_outputs.popleft()
            rec.synchronize()
            self._commit_ready_record(rec)
            drained += 1
        return drained

    def _commit_ready_record(self, rec: _PendingStepOutput) -> None:
        sampled_arr = getattr(rec.async_output, "sampled_token_ids", None)
        num_sampled_arr = getattr(rec.async_output, "num_sampled_tokens_np", None)
        if sampled_arr is None or num_sampled_arr is None:
            return
        for row_i, (req_id, req_idx_raw, rec_gen) in enumerate(
            zip(rec.req_ids, rec.idx_mapping_np, rec.slot_generations_np)
        ):
            req_idx = int(req_idx_raw)
            if req_idx < 0 or req_idx >= self.max_num_reqs:
                continue
            n_samp = int(num_sampled_arr[row_i])

            # Guard by BOTH req_id AND slot generation so late outputs after
            # same-slot, same-ID preempt/resume can never append twice or
            # decrement the resumed request's inflight counter.
            if (
                self._slot_req_id[req_idx] == req_id
                and int(self._slot_generation[req_idx]) == int(rec_gen)
            ):
                if self._inflight_count[req_idx] > 0:
                    self._inflight_count[req_idx] -= 1
                if n_samp > 0:
                    new_toks = sampled_arr[row_i, :n_samp].tolist()
                    if self._index_ready[req_idx]:
                        idx = self._indices[req_idx]
                        if idx is not None:
                            idx.extend(new_toks)
                    else:
                        self._deferred_gen_tokens[req_idx].extend(new_toks)

            if n_samp <= 0 or not bool(rec.slot_had_pending[row_i]):
                continue
            src_code = int(rec.slot_sources_np[row_i])
            src_name = SOURCE_NAMES.get(src_code, "none")
            valid_drafts = int(rec.slot_valid_lens_np[row_i])
            accepted = max(0, min(valid_drafts, n_samp - 1))
            self.stats.record_verification(
                src_name,
                draft_tokens=valid_drafts,
                accepted_tokens=accepted,
                emitted_tokens=n_samp,
            )
            if bool(rec.slot_was_decode[row_i]):
                self.stats.record_proposal(src_code == SOURCE_LOOKUP)
        self.stats.maybe_log()

    # ---------------------------------------------- Off-critical-path indexing

    def _advance_prompt_indexing(
        self,
        input_batch: "InputBatch",
        idx_list: list[int],
        is_prefilling: list[bool],
        *,
        prefill_rows_only: bool = False,
    ) -> None:
        """Advance deferred prompt indexing deterministically per step.

        Cold prefill chunks share a per-step cap (``_prefill_chunk_budget``,
        default 8192 tokens/step) in batch order; any unindexed remainder,
        prefix-cache-skipped tokens, and decode-phase catch-up draw from the
        shared per-step ``_cache_catchup_budget`` (1024/step). Identical across
        all TP ranks because every input comes from ``InputBatch``.
        ``prefill_rows_only`` (a step that proposes nothing) leaves decode rows
        to the next drafting step.
        """
        has_prefill = any(is_prefilling)
        has_decode = not all(is_prefilling)
        is_mixed_decode = has_prefill and has_decode

        any_pending = False
        for row_i, req_idx in enumerate(idx_list):
            if not self._index_ready[req_idx] and (
                is_prefilling[row_i] or not prefill_rows_only
            ):
                any_pending = True
                break
        if not any_pending:
            if is_mixed_decode and not prefill_rows_only:
                self.stats.record_indexing(
                    elapsed_ms=0.0,
                    tokens=0,
                    is_mixed_decode=True,
                    has_decode=True,
                )
            return

        t0 = time.perf_counter()
        num_computed_arr = getattr(input_batch, "num_computed_prefill_tokens_np", None)
        num_scheduled_arr = getattr(input_batch, "num_scheduled_tokens", None)
        cold_remaining: int | None = self._prefill_chunk_budget
        catchup_remaining = self._cache_catchup_budget
        total_indexed = 0

        for row_i, req_idx in enumerate(idx_list):
            if self._index_ready[req_idx]:
                continue
            if prefill_rows_only and not is_prefilling[row_i]:
                continue
            prompt_toks = self._pending_prompt_tokens[req_idx]
            idx = self._indices[req_idx]
            if prompt_toks is None or idx is None:
                continue

            prompt_len = len(prompt_toks)
            indexed = int(self._indexed_prompt_len[req_idx])
            take = 0
            if (
                is_prefilling[row_i]
                and num_computed_arr is not None
                and num_scheduled_arr is not None
            ):
                chunk_start = int(num_computed_arr[row_i])
                n_sched = int(num_scheduled_arr[row_i])
                chunk_end = min(prompt_len, chunk_start + n_sched)
                if indexed >= chunk_start:
                    # Cold prefill chunk: bounded by shared per-step cold cap.
                    cold_need = max(0, chunk_end - indexed)
                    if cold_remaining is not None:
                        take = min(cold_need, cold_remaining)
                        cold_remaining -= take
                    else:
                        take = cold_need
                else:
                    # Prefix-cache-skipped or cap-deferred tokens
                    # [indexed, chunk_start) share the bounded catch-up budget;
                    # if that catches up to chunk_start, also draw from the
                    # shared per-step cold cap for this chunk.
                    skipped_gap = chunk_start - indexed
                    if skipped_gap <= catchup_remaining:
                        catchup_remaining -= skipped_gap
                        cold_need = max(0, chunk_end - chunk_start)
                        if cold_remaining is not None:
                            cold_take = min(cold_need, cold_remaining)
                            cold_remaining -= cold_take
                        else:
                            cold_take = cold_need
                        take = skipped_gap + cold_take
                    else:
                        take = catchup_remaining
                        catchup_remaining = 0
            else:
                # Decode-phase catch-up (prefix-cache hit or cold-cap remainder).
                take = min(max(0, prompt_len - indexed), catchup_remaining)
                catchup_remaining -= take

            if take > 0:
                idx.extend(prompt_toks[indexed : indexed + take])
                indexed += take
                total_indexed += take
                self._indexed_prompt_len[req_idx] = indexed

            if indexed >= prompt_len:
                deferred = self._deferred_gen_tokens[req_idx]
                if deferred:
                    idx.extend(deferred)
                    deferred.clear()
                self._pending_prompt_tokens[req_idx] = None
                self._index_ready[req_idx] = True

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if total_indexed > 0 or is_mixed_decode:
            self.stats.record_indexing(
                elapsed_ms=elapsed_ms,
                tokens=total_indexed,
                is_mixed_decode=is_mixed_decode,
                has_decode=has_decode,
            )

    # ---------------------------------------------- Adaptive estimator isolation

    def mask_estimator_outcomes(
        self,
        input_batch: "InputBatch",
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exclude non-drafter outcomes and cap observations to valid draft length.

        Setting ``num_sampled = 0`` and ``num_rejected = 0`` on lookup/skipped
        rows gives ``num_admitted = 0``, so ``_accumulate_kernel`` marks every
        draft position unobserved. On shortened drafter fallbacks (e.g. MTP
        ``propose(1)`` divergence with ``valid_len = 1 < K``), capping
        ``num_admitted <= valid_len`` prevents masked tail slots beyond
        ``valid_len`` from being observed as false rejections against stale
        features/predictions.
        """
        if getattr(self.speculator, "acceptance_estimator", None) is None:
            return num_sampled, num_rejected
        num_reqs = int(input_batch.num_reqs)
        if num_reqs <= 0:
            return num_sampled, num_rejected
        idx_t = input_batch.idx_mapping[:num_reqs]
        src = self._slot_source_gpu[idx_t]
        was_non_drafter = (src == SOURCE_LOOKUP) | (src == SOURCE_NONE)
        vlen = self._slot_valid_len_gpu[idx_t].to(num_sampled.dtype).clamp(min=0)
        accepted = (num_sampled - 1).clamp(min=0)
        capped_accepted = torch.minimum(accepted, vlen)
        capped_sampled = torch.where(
            num_sampled > 0, capped_accepted + 1, num_sampled
        )
        rem_valid = (vlen - capped_accepted).clamp(min=0).to(num_rejected.dtype)
        capped_rejected = torch.minimum(num_rejected, rem_valid)
        zero_s = torch.zeros_like(num_sampled)
        zero_r = torch.zeros_like(num_rejected)
        return (
            torch.where(was_non_drafter, zero_s, capped_sampled),
            torch.where(was_non_drafter, zero_r, capped_rejected),
        )

    def adjust_adaptive_confidences(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
    ) -> torch.Tensor:
        """Replace lookup/skipped confidences and zero stale tails past valid_len.

        Valid lookup slots (``step < valid_len``) receive confidence 1.0 and
        padded/skipped slots receive 0.0. Drafter rows (including shortened MTP
        ``propose(1)`` divergence where ``valid_len < K``) keep fresh drafter
        confidences for ``step < valid_len`` and zero any stale tail beyond
        ``valid_len``.
        """
        num_reqs = int(input_batch.num_reqs)
        if num_reqs <= 0:
            return confidence_probs
        width = int(confidence_probs.shape[1])
        idx_t = input_batch.idx_mapping[:num_reqs]
        src = self._slot_source_gpu[idx_t]
        is_override = ((src == SOURCE_LOOKUP) | (src == SOURCE_NONE)).unsqueeze(1)
        vlen = self._slot_valid_len_gpu[idx_t].unsqueeze(1)
        valid_mask = self._k_idx[:width].unsqueeze(0) < vlen
        lookup_conf = valid_mask.to(confidence_probs.dtype)
        base_conf = torch.where(
            valid_mask,
            confidence_probs[:num_reqs],
            torch.zeros_like(confidence_probs[:num_reqs]),
        )
        return torch.where(is_override, lookup_conf, base_conf)

    # ---------------------------------------- Verification masking & accounting

    def adjust_drafted_and_verified(
        self,
        input_batch: "InputBatch",
        num_drafted: torch.Tensor | None,
        num_verified: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return explicit zeros on width-1 drops and count only valid lookup slots.

        Width-1 no-drafter miss drops clear ``input_batch.num_draft_tokens_per_req``
        while the scheduler still has scheduled placeholders; returning explicit
        zeros prevents ``scheduler.py`` from counting every scheduled placeholder
        as drafted/verified. On active verify batches, padded lookup slots hold
        non-negative pad IDs in ``req_states.draft_tokens``, so capping counts by
        ``_slot_valid_len_gpu`` counts only valid draft positions.
        """
        num_reqs = int(input_batch.num_reqs)
        if num_drafted is None or num_verified is None:
            zeros = torch.zeros(
                num_reqs, dtype=torch.int64, device=input_batch.idx_mapping.device
            )
            return zeros, zeros
        if self._batch_valid_len_full(input_batch):
            # Every row's valid length covers all K slots: the caps below
            # leave both counts unchanged (num_verified <= num_drafted <= K).
            return num_drafted, num_verified
        vlen = (
            self._slot_valid_len_gpu[input_batch.idx_mapping[:num_reqs]]
            .to(num_drafted.dtype)
            .clamp(min=0)
        )
        adj_drafted = torch.minimum(num_drafted, vlen)
        adj_verified = torch.minimum(num_verified, adj_drafted.to(num_verified.dtype))
        return adj_drafted, adj_verified

    def _batch_valid_len_full(self, input_batch: "InputBatch") -> bool:
        """True iff every row's device valid length is known on the host (no
        GPU-decided write since its last host write) and covers all K draft
        slots, so the verify-side caps and masks are exact no-ops."""
        num_reqs = int(input_batch.num_reqs)
        idx_np = getattr(input_batch, "idx_mapping_np", None)
        if idx_np is None or num_reqs <= 0 or len(idx_np) < num_reqs:
            return False
        idx = idx_np[:num_reqs]
        if bool(np.any((idx < 0) | (idx >= self.max_num_reqs))):
            return False
        return bool(
            np.all(self._slot_gpu_synced[idx])
            and np.all(self.slot_valid_len[idx] >= self.num_speculative_steps)
        )

    def get_invalid_drafts(self, input_batch: "InputBatch") -> torch.Tensor | None:
        """Return a flat bool mask over ``logits`` for padded lookup slots.

        Pure GPU operation (zero CPU-GPU sync). Always computes directly from
        device per-slot ``_slot_valid_len_gpu`` so no batch-global flag can
        drop masking across skipped or interleaved batches.
        """
        num_drafts_per_req = getattr(input_batch, "num_draft_tokens_per_req", None)
        if num_drafts_per_req is None or int(input_batch.num_reqs) == 0:
            return None
        if self._batch_valid_len_full(input_batch):
            # local_pos <= K <= valid_len on every row: the mask is all False.
            return None
        valid_t = self._slot_valid_len_gpu[input_batch.expanded_idx_mapping]
        local_pos = input_batch.expanded_local_pos
        return (local_pos > 0) & (local_pos > valid_t)

    def maybe_drop_batch_drafts(
        self,
        num_scheduled_tokens: np.ndarray,
        num_draft_tokens_np: np.ndarray | None,
        idx_mapping_np: np.ndarray,
    ) -> tuple[np.ndarray, None, int, int] | None:
        """In no-drafter mode, drop scheduled verify width to 1 on all-miss batches.

        Works under both async and sync scheduling; 100% deterministic and
        TP-rank identical because ``_slot_has_lookup_cand`` is decided strictly
        from committed history.
        """
        if self.mode != "none" or self.pp_size > 1:
            return None
        if num_draft_tokens_np is None or not bool(np.any(num_draft_tokens_np > 0)):
            return None
        draft_rows = num_draft_tokens_np > 0
        draft_slots = idx_mapping_np[draft_rows]
        if bool(np.any(self._slot_has_lookup_cand[draft_slots])):
            return None
        dropped_sched = num_scheduled_tokens - num_draft_tokens_np
        return (
            dropped_sched,
            None,
            int(dropped_sched.sum()),
            int(dropped_sched.max()),
        )

    def apply_sync_draft_filter(
        self, draft_tokens_handler: Any, input_batch: "InputBatch"
    ) -> None:
        """In sync no-drafter mode, drop drafts to plain 1-token decode on all-miss."""
        if self.mode != "none" or self.async_scheduling:
            return
        if not self._last_step_all_miss:
            return
        by_req = getattr(draft_tokens_handler, "_draft_tokens_by_req", None)
        if not isinstance(by_req, dict):
            stand_down(
                logger,
                "MERLIN_SPEC_LOOKUP (one-token step on a miss)",
                "the draft token store has another layout",
                "a full-width step without drafts",
            )
            return
        for req_id in input_batch.req_ids[: int(input_batch.num_reqs)]:
            by_req[req_id] = 0

    # -------------------------------------------- Pre-propose & post-propose

    def _can_use_all_hit_fast_path(
        self,
        input_batch: "InputBatch",
        all_confirmed_hit: bool,
        dp_sync_state: "DPSyncState | None",
    ) -> bool:
        if not all_confirmed_hit or self.mode == "none":
            return False
        if self.dp_size > 1 or self.pp_size > 1 or dp_sync_state is not None:
            return False
        if getattr(self.speculator, "pcp_manager", None) is not None:
            return False
        if getattr(self.speculator, "four_card_head", None) is not None:
            return False
        # Inkling2SpeedSpeculator sets ink_width from num_speculative_tokens;
        # shrinking propose width would cause model_runner to -1 out lookup drafts.
        if hasattr(self.speculator, "ink_width"):
            return False
        if bool(getattr(input_batch, "has_prefill", False)):
            return False
        is_prefilling = getattr(input_batch, "is_prefilling_np", None)
        if is_prefilling is not None and bool(
            np.any(is_prefilling[: int(input_batch.num_reqs)])
        ):
            return False
        return True

    def _ensure_cpu_index_if_cpu_only(
        self, req_idx: int, req_id: str
    ) -> IncrementalSuffixIndex | None:
        """Fallback seeder for standalone CPU unit tests that skip add_request."""
        idx = self._indices[req_idx]
        if idx is not None:
            return idx
        if self.device.type != "cpu":
            return None
        total_len_src = _unwrap_gpu_tensor(self.req_states.total_len)
        all_ids_src = _unwrap_gpu_tensor(self.req_states.all_token_ids)
        if isinstance(total_len_src, torch.Tensor) and total_len_src.device.type != "cpu":
            return None
        if isinstance(all_ids_src, torch.Tensor) and all_ids_src.device.type != "cpu":
            return None
        tlen = int(total_len_src[req_idx])
        if tlen <= 0:
            return None
        row = all_ids_src[req_idx, :tlen]
        toks = row.tolist() if isinstance(row, torch.Tensor) else list(row)
        self.add_request_tokens(req_idx, req_id, toks)
        return self._indices[req_idx]

    def _advance_width0_prefill_indexing(
        self, input_batch: "InputBatch", num_reqs: int
    ) -> None:
        """Prompt indexing on a step that proposes nothing: prefill rows only, same budgets."""
        is_prefilling_arr = getattr(input_batch, "is_prefilling_np", None)
        if is_prefilling_arr is None:
            return
        is_prefilling = [bool(is_prefilling_arr[i]) for i in range(num_reqs)]
        if not any(is_prefilling):
            return
        idx_list = [int(x) for x in input_batch.idx_mapping_np[:num_reqs]]
        self._advance_prompt_indexing(
            input_batch, idx_list, is_prefilling, prefill_rows_only=True
        )

    def prepare_step(
        self,
        input_batch: "InputBatch",
        num_spec_tokens: int,
        *,
        dp_sync_state: "DPSyncState | None" = None,
    ) -> tuple[_LookupStepPlan | None, int]:
        """Build the deterministic TP-identical lookup plan and propose width."""
        self.drain_committed()

        num_reqs = int(input_batch.num_reqs)
        width = int(num_spec_tokens)
        if width <= 0 or num_reqs <= 0:
            if num_reqs > 0:
                idx_np = np.asarray(input_batch.idx_mapping_np[:num_reqs], dtype=np.int64)
                self._slot_has_lookup_cand[idx_np] = False
                # The scheduler drafts nothing on intermediate prefill chunks: index those
                # chunks now, so a long cold prompt is indexed by its first decode step.
                self._advance_width0_prefill_indexing(input_batch, num_reqs)
            self._last_step_all_miss = False
            return None, width

        cap_k = self._cap_k_for_width(width)
        idx_list = [int(x) for x in input_batch.idx_mapping_np[:num_reqs]]
        req_ids = input_batch.req_ids[:num_reqs]
        is_prefilling_arr = getattr(input_batch, "is_prefilling_np", None)
        is_prefilling = [
            bool(is_prefilling_arr[i]) if is_prefilling_arr is not None else False
            for i in range(num_reqs)
        ]

        # Advance deferred prompt indexing deterministically before matching.
        # Above the cutoff too, so the index is current when the batch shrinks.
        self._advance_prompt_indexing(input_batch, idx_list, is_prefilling)

        if self._max_batch is not None and num_reqs > self._max_batch:
            return self._cut_off_plan(width, cap_k, idx_list, is_prefilling)

        cpu_matches: dict[int, LookupMatch] = {}
        async_cands: dict[int, tuple[int, int, ExtendedMatch]] = {}
        confirmed_hits = 0
        async_fast_hits = 0
        confirmed_misses = 0
        decode_count = 0

        for row_i, req_idx in enumerate(idx_list):
            if is_prefilling[row_i]:
                continue
            decode_count += 1
            idx = self._ensure_cpu_index_if_cpu_only(req_idx, req_ids[row_i])
            ready = bool(self._index_ready[req_idx]) and idx is not None
            inflight = int(self._inflight_count[req_idx])

            if inflight == 0:
                if not ready or len(idx) <= self.matcher.min_n:
                    pad_tok = idx.last_valid_token(0) if (ready and idx is not None) else 0
                    m = LookupMatch(
                        matched=False,
                        match_len=0,
                        match_pos=-1,
                        valid_len=0,
                        tokens=(pad_tok,) * width,
                    )
                else:
                    m = idx.match(
                        cap_k=cap_k,
                        pad_to_k=width,
                        max_model_len=self.max_model_len,
                        pad_token_id=idx.last_valid_token(0),
                    )
                    self.stats.kept_places += m.matched and idx.kept_place
                cpu_matches[row_i] = m
                if m.matched:
                    # Fewer than K tokens to copy: the drafter runs and keeps its own full row.
                    if m.valid_len >= width:
                        confirmed_hits += 1
                else:
                    confirmed_misses += 1
            else:
                max_shift = inflight * (self.num_speculative_steps + 1)
                ext: ExtendedMatch | None = None
                if ready and len(idx) > self.matcher.min_n:
                    ext = idx.match_extended(max_window=max_shift + cap_k)
                    self.stats.kept_places += ext is not None and idx.kept_place
                # Decide candidate vs confirmed miss strictly from committed
                # history (rank-identical across TP). GPU shift requires
                # actual_shift >= 1 and avail_drafts >= 1, so len(cont) <= 1
                # can never hit on device.
                if ext is None or len(ext.cont_tokens) <= 1:
                    pad_tok = idx.last_valid_token(0) if (ready and idx is not None) else 0
                    cpu_matches[row_i] = LookupMatch(
                        matched=False,
                        match_len=0,
                        match_pos=-1,
                        valid_len=0,
                        tokens=(pad_tok,) * width,
                    )
                    confirmed_misses += 1
                else:
                    async_cands[row_i] = (len(idx), max_shift, ext)
                    # Not checked against the in-flight tokens yet: if the text diverged, a step whose drafter was
                    # skipped has no drafts left (MTP: one). DFlash2 skips its drafter only on a checked match, so
                    # its step always has the copy or the drafter's K drafts. MTP skips only on a match of the full
                    # suffix length; the copy and the remaining context must still hold K tokens after the longest
                    # possible shift.
                    if (
                        self.mode == "mtp"
                        and cap_k >= width
                        and ext.match_len >= self.matcher.max_n
                        and len(ext.cont_tokens) >= max_shift + cap_k
                        and len(idx) + max_shift + cap_k <= self.max_model_len
                    ):
                        async_fast_hits += 1

        all_confirmed_hit = (
            decode_count == num_reqs
            and (confirmed_hits + async_fast_hits) == num_reqs
        )
        all_confirmed_miss = (
            decode_count > 0
            and confirmed_misses == decode_count
            and not async_cands
        )

        propose_num_spec = width
        if self._can_use_all_hit_fast_path(
            input_batch, all_confirmed_hit, dp_sync_state
        ):
            if self.mode == "dflash2":
                propose_num_spec = 0
            elif self.mode == "mtp" and width > 1:
                propose_num_spec = 1

        plan = _LookupStepPlan(
            width=width,
            cap_k=cap_k,
            propose_width=propose_num_spec,
            idx_list=idx_list,
            is_prefilling=is_prefilling,
            cpu_matches=cpu_matches,
            async_cands=async_cands,
            all_confirmed_hit=all_confirmed_hit,
            all_confirmed_miss=all_confirmed_miss,
        )
        return plan, propose_num_spec

    def _cut_off_plan(
        self,
        width: int,
        cap_k: int,
        idx_list: list[int],
        is_prefilling: list[bool],
    ) -> tuple[_LookupStepPlan, int]:
        """No-drafter step with more requests than ``MERLIN_SPEC_LOOKUP_MAX_BATCH``.

        Every decode row is a confirmed miss without a match (rank-identical:
        the request count is the same on every TP rank). ``post_propose`` then
        clears ``_slot_has_lookup_cand`` for every row, so the next step's
        scheduled drafts drop to width 1 (``maybe_drop_batch_drafts``, or the
        sync filter) and the step runs the plain-decode path. The rows that
        verify at the next step are this step's rows, so a verify step never
        has more rows than the cutoff (its CUDA graphs stop there)."""
        miss = LookupMatch(
            matched=False,
            match_len=0,
            match_pos=-1,
            valid_len=0,
            tokens=(0,) * width,
        )
        cpu_matches = {
            row_i: miss
            for row_i in range(len(idx_list))
            if not is_prefilling[row_i]
        }
        self.stats.cutoff_steps += 1
        plan = _LookupStepPlan(
            width=width,
            cap_k=cap_k,
            propose_width=width,
            idx_list=idx_list,
            is_prefilling=is_prefilling,
            cpu_matches=cpu_matches,
            async_cands={},
            all_confirmed_hit=False,
            all_confirmed_miss=bool(cpu_matches),
            cut_off=True,
        )
        return plan, width

    def post_propose(
        self,
        plan: _LookupStepPlan,
        input_batch: "InputBatch",
        draft_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        last_sampled: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        """Apply lookup replacements using reusable pinned staging (zero sync)."""
        del num_sampled
        num_reqs = int(input_batch.num_reqs)
        if num_reqs == 0 or width <= 0:
            if num_reqs > 0:
                idx_np = np.asarray(input_batch.idx_mapping_np[:num_reqs], dtype=np.int64)
                self._slot_has_lookup_cand[idx_np] = False
            self._last_step_all_miss = False
            return draft_tokens

        last_sampled_1d = last_sampled.reshape(-1)
        out = self._draft_buf[:num_reqs]
        if draft_tokens.data_ptr() != out.data_ptr():
            out.copy_(draft_tokens)

        draft_logits = getattr(self.speculator, "draft_logits", None)
        candidate_sampler = getattr(self.speculator, "candidate_sampler", None)
        # The staging slot (and its reuse wait) is taken only when this step
        # copies something: a steady drafter step whose rows keep their
        # metadata stages nothing.
        stage: _StepStagingBuffers | None = None

        def _stage() -> _StepStagingBuffers:
            nonlocal stage
            if stage is None:
                stage = self._next_stage()
            return stage

        synced = self._slot_gpu_synced
        slot_source = self.slot_source
        slot_valid_len = self.slot_valid_len

        def _meta_unchanged(req_idx: int, src: int, vlen: int) -> bool:
            # The device mirror already holds (src, vlen): writing it again
            # would copy the same values.
            return (
                bool(synced[req_idx])
                and int(slot_source[req_idx]) == src
                and int(slot_valid_len[req_idx]) == vlen
            )

        has_async = bool(plan.async_cands)
        self._last_step_all_miss = plan.all_confirmed_miss
        min_copy = self._min_copy_len(plan, width)

        meta_n = 0
        hit_n = 0
        miss_none_n = 0
        pm_n = 0

        for row_i, req_idx in enumerate(plan.idx_list):
            if plan.is_prefilling[row_i]:
                init_v = 0 if self.mode == "none" else width
                if not _meta_unchanged(req_idx, self.fallback_source, init_v):
                    st = _stage()
                    st.meta_reqs.np[meta_n] = req_idx
                    st.meta_src.np[meta_n] = self.fallback_source
                    st.meta_vlen.np[meta_n] = init_v
                    meta_n += 1
                self.slot_source[req_idx] = self.fallback_source
                self.slot_valid_len[req_idx] = init_v
                self.slot_has_pending[req_idx] = False
                self._slot_has_lookup_cand[req_idx] = False
                self._slot_gpu_decided[req_idx] = False
                if self.mode == "none":
                    st = _stage()
                    st.miss_none_rows.np[miss_none_n] = row_i
                    st.miss_none_reqs.np[miss_none_n] = req_idx
                    miss_none_n += 1
                continue

            if row_i not in plan.cpu_matches:
                continue

            m = plan.cpu_matches[row_i]
            if m.matched and m.valid_len >= min_copy:
                st = _stage()
                st.hit_rows.np[hit_n] = row_i
                st.hit_toks.np[hit_n, :width] = m.tokens[:width]
                hit_n += 1
                if draft_logits is not None:
                    local_row = _resolve_draft_logits_row(
                        draft_logits, req_idx, batch_pos=row_i
                    )
                    if local_row >= 0:
                        st.pm_rows.np[pm_n] = local_row
                        st.pm_toks.np[pm_n, :width] = m.tokens[:width]
                        pm_n += 1
                if not _meta_unchanged(req_idx, SOURCE_LOOKUP, m.valid_len):
                    st.meta_reqs.np[meta_n] = req_idx
                    st.meta_src.np[meta_n] = SOURCE_LOOKUP
                    st.meta_vlen.np[meta_n] = m.valid_len
                    meta_n += 1
                self.slot_source[req_idx] = SOURCE_LOOKUP
                self.slot_valid_len[req_idx] = m.valid_len
                self.slot_has_pending[req_idx] = True
                self._slot_has_lookup_cand[req_idx] = True
                self._slot_gpu_decided[req_idx] = False
            else:
                vlen = 0 if self.mode == "none" else width
                if not _meta_unchanged(req_idx, self.fallback_source, vlen):
                    st = _stage()
                    st.meta_reqs.np[meta_n] = req_idx
                    st.meta_src.np[meta_n] = self.fallback_source
                    st.meta_vlen.np[meta_n] = vlen
                    meta_n += 1
                self.slot_source[req_idx] = self.fallback_source
                self.slot_valid_len[req_idx] = vlen
                # A row above the cutoff proposed nothing: keep it out of the
                # lookup hit-rate and per-source stats.
                self.slot_has_pending[req_idx] = not plan.cut_off
                self._slot_has_lookup_cand[req_idx] = False
                self._slot_gpu_decided[req_idx] = False
                if self.mode == "none":
                    st = _stage()
                    st.miss_none_rows.np[miss_none_n] = row_i
                    st.miss_none_reqs.np[miss_none_n] = req_idx
                    miss_none_n += 1

        # Batched non-blocking H2D metadata update (replaces 2*N scalar writes).
        if meta_n > 0:
            assert stage is not None
            reqs_g = stage.meta_reqs.copy_to_gpu(meta_n)
            self._slot_source_gpu[reqs_g] = stage.meta_src.copy_to_gpu(meta_n)
            self._slot_valid_len_gpu[reqs_g] = stage.meta_vlen.copy_to_gpu(meta_n)
            synced[stage.meta_reqs.np[:meta_n]] = True

        if hit_n > 0:
            assert stage is not None
            rows_g = stage.hit_rows.copy_to_gpu(hit_n)
            toks_g = stage.hit_toks.copy_to_gpu(hit_n)[:, :width]
            out[rows_g, :width] = toks_g.to(out.dtype)

        if pm_n > 0 and draft_logits is not None:
            pm_rows_g = stage.pm_rows.copy_to_gpu(pm_n)
            pm_toks_g = stage.pm_toks.copy_to_gpu(pm_n)[:, :width]
            write_point_mass_draft_logits_batch(
                draft_logits,
                candidate_sampler,
                pm_rows_g,
                pm_toks_g,
                width,
                step_arange=self._k_idx,
                zero_t=self._zero_t,
            )

        if miss_none_n > 0:
            assert stage is not None
            miss_rows_g = stage.miss_none_rows.copy_to_gpu(miss_none_n)
            miss_reqs_g = stage.miss_none_reqs.copy_to_gpu(miss_none_n)
            pad_vals = last_sampled_1d[miss_reqs_g].clamp(min=0).to(out.dtype)
            out[miss_rows_g, :width] = pad_vals.unsqueeze(1).expand(-1, width)

        if has_async:
            self._apply_async_gpu_candidates(
                plan=plan,
                stage=_stage(),
                out=out,
                last_sampled_1d=last_sampled_1d,
                draft_logits=draft_logits,
                candidate_sampler=candidate_sampler,
                width=width,
            )

        if stage is not None:
            stage.mark_copied()

        # Ensure Inkling2's ink_width never truncates/wipes lookup drafts in
        # model_runner (`draft_tokens[:, num_spec_tokens:] = -1`).
        if hasattr(self.speculator, "ink_width") and (hit_n > 0 or has_async):
            cur_ink = int(getattr(self.speculator, "ink_width", width))
            if cur_ink < width:
                self.speculator.ink_width = width

        return out

    def _min_copy_len(self, plan: _LookupStepPlan, width: int) -> int:
        """Tokens a copy must hold to replace a row. Near the end of the text few are left: when the model's drafter filled
        all K slots, only a full K may replace them; without a drafter (or with it skipped) any copy beats no draft."""
        return width if self.mode != "none" and plan.propose_width >= width else 1

    def _apply_async_gpu_candidates(
        self,
        *,
        plan: _LookupStepPlan,
        stage: _StepStagingBuffers,
        out: torch.Tensor,
        last_sampled_1d: torch.Tensor,
        draft_logits: Any,
        candidate_sampler: Any,
        width: int,
    ) -> None:
        """Verify in-flight tokens on GPU and shift continuation (zero sync)."""
        device = out.device
        miss_n = 0
        cand_n = 0
        max_shift_batch = 0
        max_win = 0
        cand_windows: list[tuple[int, ...]] = []
        cand_row_req_pairs: list[tuple[int, int]] = []

        for row_i, (base_len, max_shift, ext) in plan.async_cands.items():
            req_idx = plan.idx_list[row_i]
            self.slot_has_pending[req_idx] = True
            self._slot_gpu_decided[req_idx] = True
            self._slot_gpu_synced[req_idx] = False
            if ext is None or len(ext.cont_tokens) <= 1:
                self._slot_has_lookup_cand[req_idx] = False
                stage.async_miss_rows.np[miss_n] = row_i
                stage.async_miss_reqs.np[miss_n] = req_idx
                miss_n += 1
            else:
                self._slot_has_lookup_cand[req_idx] = True
                wlen = len(ext.cont_tokens)
                stage.async_cand_meta.np[cand_n, 0] = row_i
                stage.async_cand_meta.np[cand_n, 1] = req_idx
                stage.async_cand_meta.np[cand_n, 2] = base_len
                stage.async_cand_meta.np[cand_n, 3] = max_shift
                stage.async_cand_meta.np[cand_n, 4] = wlen
                cand_windows.append(ext.cont_tokens)
                cand_row_req_pairs.append((row_i, req_idx))
                cand_n += 1
                if max_shift > max_shift_batch:
                    max_shift_batch = max_shift
                if wlen > max_win:
                    max_win = wlen

        if miss_n > 0:
            miss_reqs_g = stage.async_miss_reqs.copy_to_gpu(miss_n)
            fallback_vlen = 0 if self.mode == "none" else width
            self._slot_source_gpu[miss_reqs_g] = self.fallback_source
            self._slot_valid_len_gpu[miss_reqs_g] = fallback_vlen
            if self.mode == "none":
                miss_rows_g = stage.async_miss_rows.copy_to_gpu(miss_n)
                pad_vals = last_sampled_1d[miss_reqs_g].clamp(min=0).to(out.dtype)
                out[miss_rows_g, :width] = pad_vals.unsqueeze(1).expand(-1, width)

        if cand_n == 0:
            return

        all_ids = _unwrap_gpu_tensor(self.req_states.all_token_ids)
        total_len_src = _unwrap_gpu_tensor(self.req_states.total_len)
        assert isinstance(all_ids, torch.Tensor)
        assert isinstance(total_len_src, torch.Tensor)

        stage.ensure_win_cap(max_win)
        stage.async_cand_win.np[:cand_n, :max_win] = 0
        for c, toks in enumerate(cand_windows):
            stage.async_cand_win.np[c, : len(toks)] = toks

        # Single batched non-blocking H2D copy for metadata + one for windows.
        meta_g = stage.async_cand_meta.copy_to_gpu(cand_n)
        win_t = stage.async_cand_win.copy_to_gpu(cand_n)[:, :max_win]
        cand_rows_t = meta_g[:, 0]
        cand_reqs_t = meta_g[:, 1]
        base_lens_t = meta_g[:, 2]
        max_shifts_t = meta_g[:, 3]
        win_lens_t = meta_g[:, 4]

        total_lens = total_len_src.index_select(0, cand_reqs_t).to(torch.int64)
        actual_shift = total_lens - base_lens_t
        max_seq_cap = int(all_ids.shape[1])

        offsets = self._ensure_offsets_cap(max_shift_batch)
        check_mask = offsets.unsqueeze(0) < actual_shift.unsqueeze(1)
        pos_idx = (base_lens_t.unsqueeze(1) + offsets.unsqueeze(0)).clamp(
            0, max(0, max_seq_cap - 1)
        )
        gpu_toks = all_ids[cand_reqs_t.unsqueeze(1), pos_idx].to(torch.int64)
        if max_win < max_shift_batch:
            expected_shift = torch.full(
                (cand_n, max_shift_batch), -2, dtype=torch.int64, device=device
            )
            expected_shift[:, :max_win] = win_t
        else:
            expected_shift = win_t[:, :max_shift_batch]
        prefix_ok = ((gpu_toks == expected_shift) | ~check_mask).all(dim=1)

        rem_model = (self.max_model_len - total_lens).clamp(min=0)
        avail_drafts = (win_lens_t - actual_shift).clamp(min=0, max=plan.cap_k)
        avail_drafts = torch.minimum(avail_drafts, rem_model)

        shift_ok = (
            (actual_shift >= 1)
            & (actual_shift <= max_shifts_t)
            & (actual_shift < win_lens_t)
            & ((base_lens_t + actual_shift) <= max_seq_cap)
        )
        is_hit = shift_ok & prefix_ok & (avail_drafts >= self._min_copy_len(plan, width))

        k_idx = self._k_idx[:width]
        src_idx = (actual_shift.unsqueeze(1) + k_idx.unsqueeze(0)).clamp(
            0, max(0, max_win - 1)
        )
        gathered = win_t.gather(1, src_idx)
        slot_valid = k_idx.unsqueeze(0) < avail_drafts.unsqueeze(1)
        pad_toks = last_sampled_1d[cand_reqs_t].clamp(min=0).to(torch.int64).unsqueeze(1)
        cand_drafts = torch.where(slot_valid, gathered, pad_toks)

        if self.mode == "none" or plan.propose_width == 0:
            # No-drafter mode or DFlash2 propose(0) fast path: no fresh inner
            # drafts exist for this step, so on GPU-side in-flight divergence
            # mask all K draft slots (valid_len=0) rather than reusing stale
            # draft tokens/logits.
            final_drafts = torch.where(
                is_hit.unsqueeze(1), cand_drafts, pad_toks.expand(-1, width)
            )
            out[cand_rows_t, :width] = final_drafts.to(out.dtype)
            fallback_vlen = 0
            fallback_src_t = self._src_none_t
        elif plan.propose_width < width:
            # MTP propose(1) fast path: step 0 produced fresh drafts & logits
            # in cols [0..propose_width-1], while trailing steps were skipped.
            # On GPU-side in-flight divergence keep the fresh prefix and mask
            # the skipped tail (valid_len = propose_width).
            existing = out[cand_rows_t, :width]
            keep_mask = (k_idx < plan.propose_width).unsqueeze(0)
            fallback_drafts = torch.where(
                keep_mask, existing, pad_toks.to(out.dtype).expand(-1, width)
            )
            out[cand_rows_t, :width] = torch.where(
                is_hit.unsqueeze(1), cand_drafts.to(out.dtype), fallback_drafts
            )
            fallback_vlen = plan.propose_width
            fallback_src_t = self._src_fallback_t
        else:
            existing = out[cand_rows_t, :width]
            out[cand_rows_t, :width] = torch.where(
                is_hit.unsqueeze(1), cand_drafts.to(out.dtype), existing
            )
            fallback_vlen = width
            fallback_src_t = self._src_fallback_t

        final_vlen = torch.where(
            is_hit, avail_drafts, torch.full_like(avail_drafts, fallback_vlen)
        ).to(torch.int32)
        final_src = torch.where(
            is_hit,
            self._src_lookup_t.expand(cand_n),
            fallback_src_t.expand(cand_n),
        )
        self._slot_valid_len_gpu[cand_reqs_t] = final_vlen
        self._slot_source_gpu[cand_reqs_t] = final_src

        if draft_logits is not None:
            pm_n = 0
            for c, (row_i, req_idx) in enumerate(cand_row_req_pairs):
                local_row = _resolve_draft_logits_row(
                    draft_logits, req_idx, batch_pos=row_i
                )
                if local_row < 0:
                    continue
                stage.async_pm_local_rows.np[pm_n] = local_row
                stage.async_pm_cand_idx.np[pm_n] = c
                pm_n += 1
            if pm_n > 0:
                pm_rows_g = stage.async_pm_local_rows.copy_to_gpu(pm_n)
                pm_c_g = stage.async_pm_cand_idx.copy_to_gpu(pm_n)
                _write_point_mass_draft_logits_conditional_batch(
                    draft_logits,
                    candidate_sampler,
                    pm_rows_g,
                    cand_drafts.index_select(0, pm_c_g),
                    is_hit.index_select(0, pm_c_g),
                    width,
                    step_arange=self._k_idx,
                    neg_inf_t=self._neg_inf_t,
                    zero_t=self._zero_t,
                )

    def get_source_stats_snapshot(self, *, flush: bool = False) -> dict[str, Any]:
        if flush:
            self.drain_committed(force_all=True)
        return self.stats.snapshot()

    def shutdown(self) -> None:
        self.drain_committed(force_all=True)
        self.stats.maybe_log(force=True)


def maybe_build_lookup_hook(
    vllm_config: "VllmConfig",
    device: torch.device,
    req_states: "RequestState",
    speculator: BaseSpeculator | None,
) -> LookupProposeHook | None:
    """Build ``LookupProposeHook`` iff ``MERLIN_SPEC_LOOKUP=1`` and speculator exists."""
    if not is_spec_lookup_enabled() or speculator is None:
        return None
    return LookupProposeHook(vllm_config, device, req_states, speculator)


__all__ = [
    "DEFAULT_LOOKUP_MIN_N",
    "DEFAULT_LOOKUP_MAX_N",
    "DEFAULT_EAGER_INDEX_THRESHOLD",
    "DEFAULT_PREFILL_CHUNK_INDEX_BUDGET",
    "DEFAULT_CACHE_CATCHUP_BUDGET",
    "DFLASH2_LOOKUP_MAX_K",
    "NO_DRAFTER_LOOKUP_K",
    "LOOKUP_METHOD_NAME",
    "EXACT_REJECTION_METHODS",
    "SOURCE_NONE",
    "SOURCE_LOOKUP",
    "SOURCE_DFLASH2",
    "SOURCE_MTP",
    "SOURCE_NAMES",
    "VALID_SOURCES",
    "LookupMatch",
    "ExtendedMatch",
    "IncrementalSuffixIndex",
    "LookupMatcher",
    "LookupSourceStats",
    "LookupOnlySpeculator",
    "LookupProposeHook",
    "is_spec_lookup_enabled",
    "configure_spec_lookup",
    "maybe_configure_no_drafter_spec",
    "validate_lookup_spec_config",
    "verify_no_drafter_recoverssm",
    "extract_mm_placeholder_token_ids",
    "write_point_mass_draft_logits",
    "write_point_mass_draft_logits_batch",
    "maybe_build_lookup_hook",
]
