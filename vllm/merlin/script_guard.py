# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Per-request script guard logits processors for Model Runner V1 and V2.

Applies precomputed per-tokenizer UTF-8 prefix DFA masks (``-inf`` logits on
tokens whose decoded bytes—including cross-token completions of pending
ambiguous UTF-8 prefixes—are definitely CJK, Hiragana, Katakana, or Hangul)
only to the rows of requests that opted in via ``vllm_xargs={"merlin_script":
"latin"}`` (or the server-wide ``MERLIN_SCRIPT_GUARD`` default).

Default-off requests execute zero extra GPU kernels, zero host-history copies,
and remain byte-identical to base. A row whose supported set would be empty
(every candidate masked or already ``-inf``) is left unguarded for that step so
an explicit allowlist or logit constraint still decides the token. All GPU masking uses standard ATen tensor
ops with asynchronous H2D uploads and live device predicates for CUDA graph
capture and replay.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.exceptions import VLLMValidationError
from vllm.merlin.script_guard_mask import (
    ENV_NAME,
    SCOPE_ARG_NAME,
    SCRIPT_ARG_NAME,
    STATE_BLOCK_CONT,
    STATE_CLEAN,
    SUPPORTED_SCOPES,
    SUPPORTED_SCRIPTS,
    ScriptGuardStats,
    ScriptGuardTables,
    build_script_mask_cpu,
    build_script_tables_cpu,
    bytes_definitely_in_script,
    extract_reasoning_markers,
    get_script_guard_stats,
    is_blocked_codepoint,
    parse_env_script_guard,
    range_is_fully_blocked,
    record_script_guard_apply,
    reset_script_guard_stats,
    resolve_script_guard,
    validate_script_guard_params,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.sample.logits_processor.builtin import process_dict_updates
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor as V1LogitsProcessor,
)
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor as V2LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

_MODE_OFF = 0
_MODE_LATIN_ALL = 1
_MODE_LATIN_CONTENT = 2

# How many recent tokens a UTF-8 state lookback walks (specials are skipped).
_UTF8_LOOKBACK = 128


@dataclass(frozen=True)
class _DeviceTables:
    state_masks: torch.Tensor   # [num_states, vocab_size] bool on target device
    next_state: torch.Tensor    # [num_states, vocab_size] uint8 on target device
    next_state_np: np.ndarray   # [num_states, vocab_size] uint8 on host
    preserve: torch.Tensor      # [vocab_size] bool on target device: keeps every state


def _canonical_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _resolve_tokenizer_from_config(vllm_config: Any) -> Any:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    if getattr(model_config, "skip_tokenizer_init", False):
        return None
    if getattr(model_config, "tokenizer", None) is None:
        return None
    from vllm.tokenizers import cached_tokenizer_from_config

    return cached_tokenizer_from_config(model_config=model_config)


def _to_device_long(indices: Sequence[int], device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return torch.tensor(indices, dtype=torch.long, device=device)
    return async_tensor_h2d(list(indices), dtype=torch.long, device=device)


def _to_device_int32(values: Sequence[int], device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return torch.tensor(values, dtype=torch.int32, device=device)
    return async_tensor_h2d(list(values), dtype=torch.int32, device=device)


def _upload_tensor_async(
    cpu_tensor: torch.Tensor, device: torch.device
) -> torch.Tensor:
    if device.type == "cpu":
        return cpu_tensor
    return async_tensor_h2d(cpu_tensor, device=device)


def _mask_with_support_(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``masked_fill_(mask, -inf)`` except on rows with no unmasked finite logit.

    A row whose every finite candidate is masked keeps its logits, so an
    explicit allowlist or bias still decides the token instead of an all
    ``-inf`` row falling through to token 0. Device predicated (no host sync).
    Returns the per-row ``has_support`` flags ([rows, 1] bool).
    """
    neg_inf = float("-inf")
    has_support = ((logits > neg_inf) & ~mask).any(dim=1, keepdim=True)
    logits.masked_fill_(mask & has_support, neg_inf)
    return has_support


def _find_last_subsequence_end(
    seq: Sequence[int],
    marker: Sequence[int],
    *,
    start: int = 0,
    base_offset: int = 0,
) -> int:
    """Return inclusive end index of the last match of ``marker`` in ``seq[start:]``."""
    m_len = len(marker)
    if m_len == 0:
        return -1
    seq_len = len(seq)
    if seq_len - start < m_len:
        return -1
    if m_len == 1:
        target = marker[0]
        for idx in range(seq_len - 1, start - 1, -1):
            if seq[idx] == target:
                return base_offset + idx
        return -1
    marker_list = list(marker)
    for idx in range(seq_len - m_len, start - 1, -1):
        if list(seq[idx : idx + m_len]) == marker_list:
            return base_offset + idx + m_len - 1
    return -1


def _find_last_any_marker_end(
    seq: Sequence[int],
    markers: Sequence[Sequence[int]],
    *,
    start: int = 0,
    base_offset: int = 0,
) -> int:
    best = -1
    for marker in markers:
        pos = _find_last_subsequence_end(
            seq, marker, start=start, base_offset=base_offset
        )
        if pos > best:
            best = pos
    return best


def _resolved_prefix_len(seq: Sequence[int], start: int = 0) -> int:
    """Length of contiguous non-placeholder (``>= 0``) prefix starting from ``start``."""
    n = len(seq)
    i = start
    while i < n and seq[i] >= 0:
        i += 1
    return i


class ScriptGuardState(V2LogitsProcessor):
    """Model Runner V2 built-in logits processor for per-request script guard."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        req_states: LogitsProcRequestState,
        *,
        tokenizer: Any = None,
    ) -> None:
        self.vllm_config = vllm_config
        self.req_states = req_states
        self.max_num_reqs = req_states.max_num_reqs
        self.vocab_size = req_states.vocab_size
        self.device = _canonical_device(req_states.device)
        self._tokenizer = tokenizer

        self.mode_np = np.zeros(self.max_num_reqs, dtype=np.int32)
        self.mode_device: torch.Tensor | None = None
        self._dirty = False
        self._capture_prepared = False

        reasoning_config = getattr(vllm_config, "reasoning_config", None)
        self.start_ids, self.end_markers = extract_reasoning_markers(reasoning_config)
        self.end_ids: list[int] = self.end_markers[0] if self.end_markers else []
        self._start_ids_device: torch.Tensor | None = None
        self._end_ids_devices: list[torch.Tensor] = []

        spec_config = getattr(vllm_config, "speculative_config", None)
        raw_spec = (
            getattr(spec_config, "num_speculative_tokens", 0)
            if spec_config is not None
            else 0
        )
        self.num_spec_tokens = int(raw_spec) if isinstance(raw_spec, int) else 0
        self._max_marker_len = max(
            [len(self.start_ids), *(len(m) for m in self.end_markers), 1]
        )
        self._scan_slack = (
            max(2 * (self.num_spec_tokens + 1), 16) + self._max_marker_len
        )

        self.cached_last_start: torch.Tensor | None = None
        self.cached_last_end: torch.Tensor | None = None
        self._neg_one: torch.Tensor | None = None
        self.scanned_lo_np = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._reset_content_slots: list[int] = []

        self._device_tables: dict[tuple[str, int, torch.device], _DeviceTables] = {}
        self._n_guarded = 0
        self._forbidden_drafts: tuple[torch.Tensor, torch.Tensor] | None = None
        self.apply_calls: int = 0
        self.masked_rows: int = 0

        if parse_env_script_guard() is not None:
            tok = self._get_tokenizer()
            if tok is not None:
                self._ensure_tables("latin", self.vocab_size, self.device)

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = _resolve_tokenizer_from_config(self.vllm_config)
        return self._tokenizer

    def _ensure_mode_device(self, device: torch.device) -> torch.Tensor:
        """Fixed-address device mode vector (readable by captured graphs).

        Host edits reach it through a stream-ordered copy from a fresh pinned
        staging tensor, so a still-queued or replayed reader can never see a
        half-rewritten host buffer (no UVA host window to retire).
        """
        target_device = _canonical_device(device)
        if self.mode_device is not None and self.mode_device.device == target_device:
            return self.mode_device
        self.mode_device = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=target_device
        )
        if target_device.type == "cpu":
            self.mode_device.copy_(torch.from_numpy(self.mode_np))
        else:
            async_tensor_h2d(self.mode_np, out=self.mode_device)
        return self.mode_device

    def _ensure_content_buffers(self, device: torch.device) -> None:
        target_device = _canonical_device(device)
        if (
            self.cached_last_start is not None
            and self.cached_last_start.device == target_device
        ):
            return
        self.cached_last_start = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int32, device=target_device
        )
        self.cached_last_end = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int32, device=target_device
        )
        self._neg_one = torch.full((), -1, dtype=torch.int32, device=target_device)
        self._start_ids_device = (
            _to_device_int32(self.start_ids, target_device) if self.start_ids else None
        )
        self._end_ids_devices = [
            _to_device_int32(marker, target_device) for marker in self.end_markers
        ]

    def _ensure_tables(
        self,
        script: str,
        vocab_size: int,
        device: torch.device | None = None,
    ) -> _DeviceTables:
        target_device = _canonical_device(device) if device is not None else self.device
        key = (script, vocab_size, target_device)
        tables = self._device_tables.get(key)
        if tables is not None:
            return tables
        tokenizer = self._get_tokenizer()
        if tokenizer is None:
            raise VLLMValidationError(
                f"{SCRIPT_ARG_NAME}={script!r} requires an initialized tokenizer.",
                parameter="vllm_xargs",
            )
        cpu_tables = build_script_tables_cpu(
            tokenizer, vocab_size=vocab_size, script=script
        )
        state_masks = _upload_tensor_async(cpu_tables.state_masks, target_device)
        next_state = _upload_tensor_async(cpu_tables.next_state, target_device)
        ns_cpu = cpu_tables.next_state
        preserve_cpu = (
            ns_cpu == torch.arange(ns_cpu.shape[0], dtype=ns_cpu.dtype)[:, None]
        ).all(dim=0)
        tables = _DeviceTables(
            state_masks=state_masks,
            next_state=next_state,
            next_state_np=ns_cpu.numpy(),
            preserve=_upload_tensor_async(preserve_cpu, target_device),
        )
        self._device_tables[key] = tables
        self._ensure_mode_device(target_device)
        if self.end_markers:
            self._ensure_content_buffers(target_device)
        return tables

    def prepare_for_capture(
        self,
        vocab_size: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Pre-stage device tables and buffers before CUDA graph capture.

        Ensures even an all-off capture records the full device-predicated path
        so later opt-in, opt-out, content transitions, and UTF-8 split-byte
        updates are respected on replay.
        """
        target_device = _canonical_device(device) if device is not None else self.device
        resolved_vocab = vocab_size if vocab_size is not None else self.vocab_size
        self._ensure_tables("latin", resolved_vocab, target_device)
        self._capture_prepared = True
        self.apply_staged_writes()

    def capture_pass(self, logits: torch.Tensor) -> bool:
        """True when a sampler graph capture must still record the guard.

        Only after ``prepare_for_capture``; a default-off sampler never pays a
        host capture query or any launch (the flag stays False).
        """
        return (
            self._capture_prepared
            and logits.is_cuda
            and torch.cuda.is_current_stream_capturing()
        )

    def add_request(self, req_idx: int, sampling_params: "SamplingParams") -> bool:
        script, scope = resolve_script_guard(sampling_params)
        if script is None:
            if self.mode_np[req_idx] != _MODE_OFF:
                self.mode_np[req_idx] = _MODE_OFF
                self._n_guarded -= 1
                self._dirty = True
            return False

        if scope == "content" and not self.end_markers:
            raise VLLMValidationError(
                f"{SCOPE_ARG_NAME}='content' requires reasoning_config with "
                "reasoning end token IDs.",
                parameter="vllm_xargs",
            )

        self._ensure_tables(script, self.vocab_size, self.device)
        new_mode = _MODE_LATIN_CONTENT if scope == "content" else _MODE_LATIN_ALL
        if self.mode_np[req_idx] != new_mode:
            if self.mode_np[req_idx] == _MODE_OFF:
                self._n_guarded += 1
            self.mode_np[req_idx] = new_mode
            self._dirty = True
        if new_mode == _MODE_LATIN_CONTENT:
            self.scanned_lo_np[req_idx] = 0
            self._reset_content_slots.append(req_idx)
        return True

    def apply_staged_writes(self) -> None:
        if not self._dirty and not self._reset_content_slots:
            return
        # A slot recycled from a guarded request to an unguarded one leaves the
        # device mode stale until a guarded request exists again (apply reads
        # it only then, or in a prepared capture): no copy for unguarded work.
        if self._n_guarded == 0 and not self._capture_prepared:
            return
        if self._dirty:
            mode_dev = self._ensure_mode_device(self.device)
            if self.device.type == "cpu":
                mode_dev.copy_(torch.from_numpy(self.mode_np))
            else:
                async_tensor_h2d(self.mode_np, out=mode_dev)
            self._dirty = False
        if self._reset_content_slots:
            self._ensure_content_buffers(self.device)
            assert self.cached_last_start is not None
            assert self.cached_last_end is not None
            slots = sorted(set(self._reset_content_slots))
            idx = _to_device_long(slots, self.device)
            self.cached_last_start.index_fill_(0, idx, -1)
            self.cached_last_end.index_fill_(0, idx, -1)
            self._reset_content_slots.clear()
            # Full-history marker scan once at admission (eager, outside any
            # capture): a captured sampler only re-reads the bounded tail window,
            # so a `</think>` earlier in a long prompt or resumed output must
            # already be in the cache before the first captured replay.
            self._scan_admission_history(slots)

    def _scan_admission_history(self, slots: Sequence[int]) -> None:
        assert self.cached_last_start is not None
        assert self.cached_last_end is not None
        assert self._neg_one is not None
        all_token_ids = self.req_states.all_token_ids.gpu
        total_len_gpu = self.req_states.total_len.gpu
        max_model_len = int(all_token_ids.shape[1])
        if max_model_len <= 0:
            return
        positions = torch.arange(
            max_model_len, device=all_token_ids.device, dtype=torch.int32
        )
        for slot in slots:
            toks = all_token_ids[slot]
            tlen = total_len_gpu[slot]
            found_start = self._scan_committed_slice_1d(
                toks, positions, tlen, self._start_ids_device, self._neg_one
            )
            if found_start is not None:
                self.cached_last_start[slot] = torch.maximum(
                    self.cached_last_start[slot], found_start
                )
            for end_marker in self._end_ids_devices:
                found_end = self._scan_committed_slice_1d(
                    toks, positions, tlen, end_marker, self._neg_one
                )
                if found_end is not None:
                    self.cached_last_end[slot] = torch.maximum(
                        self.cached_last_end[slot], found_end
                    )

    def _scan_committed_slice_1d(
        self,
        toks: torch.Tensor,
        positions: torch.Tensor,
        tlen: torch.Tensor,
        marker: torch.Tensor | None,
        neg_one: torch.Tensor,
    ) -> torch.Tensor | None:
        if marker is None:
            return None
        m_len = int(marker.shape[0])
        seg_len = int(toks.shape[0])
        if m_len == 0 or seg_len < m_len:
            return None
        if m_len == 1:
            match = (positions < tlen) & (toks == marker[0])
            return torch.where(match, positions, neg_one).max()
        windows = toks.unfold(0, m_len, 1)
        win_start = positions[: seg_len - m_len + 1]
        win_end = win_start + (m_len - 1)
        match = (win_end < tlen) & (windows == marker.unsqueeze(0)).all(dim=-1)
        return torch.where(match, win_end, neg_one).max()

    def _scan_window_marker_2d(
        self,
        toks: torch.Tensor,
        positions: torch.Tensor,
        tlen: torch.Tensor,
        marker: torch.Tensor,
        neg_one: torch.Tensor,
    ) -> torch.Tensor:
        m_len = int(marker.shape[0])
        seg_len = int(toks.shape[1])
        if m_len == 0 or seg_len < m_len:
            return torch.full(
                (int(toks.shape[0]),), -1, dtype=torch.int32, device=toks.device
            )
        tlen_col = tlen.unsqueeze(1)
        if m_len == 1:
            match = (positions >= 0) & (positions < tlen_col) & (toks == marker[0])
            return torch.where(match, positions, neg_one).max(dim=1).values
        windows = toks.unfold(1, m_len, 1)
        win_start = positions[:, : seg_len - m_len + 1]
        win_end = win_start + (m_len - 1)
        match = (
            (win_start >= 0)
            & (win_end < tlen_col)
            & (windows == marker.view(1, 1, m_len)).all(dim=-1)
        )
        return torch.where(match, win_end, neg_one).max(dim=1).values

    def _update_committed_markers_eager(
        self,
        ctx: LogitsContext,
        modes_in_batch: np.ndarray,
        device: torch.device,
    ) -> None:
        """Cold/long-prompt scan for content slots when host upper bound exceeds tail window."""
        self._ensure_content_buffers(device)
        assert self.cached_last_start is not None
        assert self.cached_last_end is not None
        assert self._neg_one is not None

        all_token_ids = self.req_states.all_token_ids.gpu
        total_len_gpu = self.req_states.total_len.gpu
        max_model_len = int(all_token_ids.shape[1])
        if max_model_len <= 0:
            return

        for req_pos in np.flatnonzero(modes_in_batch == _MODE_LATIN_CONTENT):
            slot = int(ctx.idx_mapping_np[req_pos])
            hi = min(int(ctx.seq_lens_upper_bound_np[req_pos]), max_model_len)
            if hi <= 0:
                continue
            lo = int(self.scanned_lo_np[slot])
            # If the unscanned prefix fits inside the live-GPU tail window, the
            # vectorized device scan below handles it directly.
            if lo > 0 and hi - lo <= self._scan_slack:
                continue
            if lo >= hi:
                continue
            toks = all_token_ids[slot, lo:hi]
            tlen = total_len_gpu[slot]
            positions = torch.arange(lo, hi, device=device, dtype=torch.int32)

            found_start = self._scan_committed_slice_1d(
                toks, positions, tlen, self._start_ids_device, self._neg_one
            )
            if found_start is not None:
                self.cached_last_start[slot] = torch.maximum(
                    self.cached_last_start[slot], found_start
                )
            for end_marker in self._end_ids_devices:
                found_end = self._scan_committed_slice_1d(
                    toks, positions, tlen, end_marker, self._neg_one
                )
                if found_end is not None:
                    self.cached_last_end[slot] = torch.maximum(
                        self.cached_last_end[slot], found_end
                    )
            next_lo = max(0, hi - self._scan_slack)
            if next_lo > self.scanned_lo_np[slot]:
                self.scanned_lo_np[slot] = next_lo

    def _update_committed_markers_device(
        self,
        ctx: LogitsContext,
        device: torch.device,
    ) -> None:
        """Graph-safe live-GPU tail scan over ``[total_len - W, total_len)`` for all slots."""
        assert self.cached_last_start is not None
        assert self.cached_last_end is not None
        assert self._neg_one is not None
        assert self.mode_device is not None

        all_token_ids = self.req_states.all_token_ids.gpu
        max_model_len = int(all_token_ids.shape[1])
        if max_model_len <= 0:
            return
        win_len = min(self._scan_slack, max_model_len)
        if win_len <= 0:
            return

        slots = ctx.idx_mapping.long()
        if slots.numel() == 0:
            return
        tlen = self.req_states.total_len.gpu[slots].to(torch.int32)
        offsets = torch.arange(win_len, device=device, dtype=torch.int32)
        positions = tlen.unsqueeze(1) - win_len + offsets.unsqueeze(0)
        safe_pos = positions.clamp(0, max_model_len - 1).long()
        toks = all_token_ids[slots.unsqueeze(1), safe_pos]

        is_content_req = self.mode_device[slots] == _MODE_LATIN_CONTENT

        if self._start_ids_device is not None:
            found_start = self._scan_window_marker_2d(
                toks, positions, tlen, self._start_ids_device, self._neg_one
            )
            prev_start = self.cached_last_start.index_select(0, slots)
            new_start = torch.where(
                is_content_req, torch.maximum(prev_start, found_start), prev_start
            )
            self.cached_last_start.index_copy_(0, slots, new_start)

        if self._end_ids_devices:
            prev_end = self.cached_last_end.index_select(0, slots)
            best_end = prev_end
            for end_marker in self._end_ids_devices:
                found_end = self._scan_window_marker_2d(
                    toks, positions, tlen, end_marker, self._neg_one
                )
                best_end = torch.maximum(best_end, found_end)
            new_end = torch.where(is_content_req, best_end, prev_end)
            self.cached_last_end.index_copy_(0, slots, new_end)

    def _scan_draft_markers(
        self,
        row_last: torch.Tensor,
        marker: torch.Tensor | None,
        row_slots: torch.Tensor,
        row_first: torch.Tensor,
        row_local_pos: torch.Tensor,
        row_total_len: torch.Tensor,
        all_token_ids: torch.Tensor,
        input_ids: torch.Tensor,
        max_draft: int,
    ) -> torch.Tensor:
        if marker is None or int(marker.shape[0]) == 0 or max_draft <= 0:
            return row_last
        m_len = int(marker.shape[0])
        num_rows = int(input_ids.shape[0])
        max_model_len = int(all_token_ids.shape[1])

        for step_offset in range(1, max_draft + 1):
            has_draft = row_local_pos >= step_offset
            end_pos = row_total_len + (step_offset - 1)
            start_pos = end_pos - (m_len - 1)
            if m_len == 1:
                input_pos = (row_first + step_offset).clamp(0, num_rows - 1)
                tok = input_ids[input_pos]
                match = has_draft & (tok == marker[0])
            else:
                match = has_draft & (start_pos >= 0)
                for j in range(m_len):
                    pos_j = start_pos + j
                    in_committed = pos_j < row_total_len
                    committed_tok = all_token_ids[
                        row_slots, pos_j.clamp(0, max_model_len - 1).long()
                    ].to(torch.int64)
                    draft_input_pos = (
                        row_first + (pos_j - row_total_len).long() + 1
                    ).clamp(0, num_rows - 1)
                    draft_tok = input_ids[draft_input_pos].to(torch.int64)
                    tok_j = torch.where(in_committed, committed_tok, draft_tok)
                    match = match & (tok_j == marker[j].to(torch.int64))
            row_last = torch.where(match, end_pos, row_last)
        return row_last

    def _compute_row_in_content(
        self, ctx: LogitsContext, num_rows: int, device: torch.device
    ) -> torch.Tensor:
        assert self.cached_last_start is not None
        assert self.cached_last_end is not None

        row_slots = ctx.expanded_idx_mapping.long()
        row_last_start = self.cached_last_start[row_slots]
        row_last_end = self.cached_last_end[row_slots]

        num_reqs = int(ctx.idx_mapping.shape[0])
        if num_rows > num_reqs:
            max_draft = (
                min(self.num_spec_tokens, num_rows - 1)
                if self.num_spec_tokens > 0
                else num_rows - num_reqs
            )
            row_local_pos = ctx.expanded_local_pos.to(torch.int32)
            row_idx = torch.arange(num_rows, device=device, dtype=torch.int64)
            row_first = row_idx - row_local_pos.long()
            row_total_len = self.req_states.total_len.gpu[row_slots].to(torch.int32)
            all_token_ids = self.req_states.all_token_ids.gpu
            row_last_start = self._scan_draft_markers(
                row_last_start,
                self._start_ids_device,
                row_slots,
                row_first,
                row_local_pos,
                row_total_len,
                all_token_ids,
                ctx.input_ids,
                max_draft,
            )
            for end_marker in self._end_ids_devices:
                row_last_end = self._scan_draft_markers(
                    row_last_end,
                    end_marker,
                    row_slots,
                    row_first,
                    row_local_pos,
                    row_total_len,
                    all_token_ids,
                    ctx.input_ids,
                    max_draft,
                )

        return (row_last_end >= 0) & (row_last_end > row_last_start)

    def _compute_row_utf8_states(
        self,
        ctx: LogitsContext,
        tables: _DeviceTables,
        vocab_size: int,
        num_rows: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Pending UTF-8 DFA state per row from its last 3 byte-carrying tokens.

        Walks back over a window of ``_UTF8_LOOKBACK`` positions (committed
        ids, then this step's draft ids), skips state-preserving tokens
        (skipped specials, unmapped ids) and replays the last three others.
        """
        state = torch.zeros(num_rows, dtype=torch.long, device=device)
        all_token_ids = self.req_states.all_token_ids.gpu
        max_model_len = int(all_token_ids.shape[1])
        if max_model_len <= 0 or vocab_size <= 0:
            return state

        row_slots = ctx.expanded_idx_mapping.long()
        row_local_pos = ctx.expanded_local_pos.to(torch.int32)
        row_idx = torch.arange(num_rows, device=device, dtype=torch.int64)
        row_first = row_idx - row_local_pos.long()
        row_total_len = self.req_states.total_len.gpu[row_slots].to(torch.int32)
        effective_len = row_total_len + row_local_pos

        # Column 0 is the most recent position.
        back = torch.arange(1, _UTF8_LOOKBACK + 1, device=device, dtype=torch.int32)
        p = effective_len[:, None] - back[None, :]
        in_committed = p < row_total_len[:, None]
        committed_tok = all_token_ids[
            row_slots[:, None], p.clamp(0, max_model_len - 1).long()
        ].to(torch.int64)
        draft_input_pos = (
            row_first[:, None] + (p - row_total_len[:, None]).long() + 1
        ).clamp(0, num_rows - 1)
        draft_tok = ctx.input_ids[draft_input_pos].to(torch.int64)
        tok = torch.where(in_committed, committed_tok, draft_tok)
        valid = (p >= 0) & (tok >= 0) & (tok < vocab_size)
        safe_tok = tok.clamp(0, vocab_size - 1)
        keep = valid & ~tables.preserve[safe_tok]
        rank = keep.long().cumsum(dim=1)
        for want in (3, 2, 1):
            hit = keep & (rank == want)
            found = hit.any(dim=1)
            col = hit.long().argmax(dim=1, keepdim=True)
            t = safe_tok.gather(1, col).squeeze(1)
            next_s = tables.next_state[state, t].long()
            state = torch.where(found, next_s, state)
        return state

    def _record_apply(self, num_rows: int) -> None:
        self.apply_calls += 1
        self.masked_rows += num_rows
        record_script_guard_apply(num_rows)

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        num_rows = int(logits.shape[0])
        if num_rows == 0:
            return logits
        # No slot holds a guarded request and no capture is prepared: nothing
        # to do, and nothing (no host query, no copy) is spent doing it.
        if self._n_guarded == 0 and not self._capture_prepared:
            return logits

        # The host capture query runs only once the guard is in play (capture
        # prepared, or a guarded row in the batch): a default-off batch pays no
        # extra host call.
        capturing = (
            self._capture_prepared
            and logits.is_cuda
            and torch.cuda.is_current_stream_capturing()
        )
        modes_in_batch = self.mode_np[ctx.idx_mapping_np]
        any_active = bool(np.any(modes_in_batch))

        if not capturing and not any_active:
            return logits
        if not capturing and not self._capture_prepared and logits.is_cuda:
            # A guarded row is in the batch (the guard is in play, so the host
            # query is no longer an extra): record an unprepared capture too.
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing:
                # A graph now reads the device mode: no deferred copies from here.
                self._capture_prepared = True

        vocab_size = int(logits.shape[1])
        logits_device = _canonical_device(logits.device)
        if capturing:
            tables = self._device_tables.get(("latin", vocab_size, logits_device))
            if tables is None or self.mode_device is None:
                return logits
        else:
            if self._dirty or self._reset_content_slots or self.mode_device is None:
                self.apply_staged_writes()
            tables = self._ensure_tables("latin", vocab_size, logits_device)

        assert self.mode_device is not None
        row_slots = ctx.expanded_idx_mapping.long()
        row_modes = self.mode_device[row_slots]

        has_content_active = bool(np.any(modes_in_batch == _MODE_LATIN_CONTENT))
        run_content = (
            capturing
            and bool(self._end_ids_devices)
            and self.cached_last_start is not None
        ) or (not capturing and has_content_active)

        if run_content:
            if not capturing:
                self._update_committed_markers_eager(ctx, modes_in_batch, logits_device)
            self._update_committed_markers_device(ctx, logits_device)
            row_in_content = self._compute_row_in_content(
                ctx, num_rows, logits_device
            )
            row_active = (row_modes == _MODE_LATIN_ALL) | (
                (row_modes == _MODE_LATIN_CONTENT) & row_in_content
            )
        else:
            row_active = row_modes == _MODE_LATIN_ALL

        row_states = self._compute_row_utf8_states(
            ctx, tables, vocab_size, num_rows, logits_device
        )
        row_masks = tables.state_masks[row_states]
        # Empty support: if masking would leave no finite candidate (e.g. an
        # allowlist of only blocked tokens), leave that row to its own
        # constraints instead of sampling from an all -inf row. Device
        # predicated, so it is graph-safe and costs nothing when off.
        has_support = _mask_with_support_(logits, row_active.unsqueeze(1) & row_masks)
        if not capturing:
            self._record_apply(int(np.count_nonzero(modes_in_batch)))
            self._stage_forbidden_drafts(
                ctx, row_active, row_masks, has_support, row_slots, num_rows
            )
        return logits

    def _stage_forbidden_drafts(
        self,
        ctx: LogitsContext,
        row_active: torch.Tensor,
        row_masks: torch.Tensor,
        has_support: torch.Tensor,
        row_slots: torch.Tensor,
        num_rows: int,
    ) -> None:
        """Remember, per row, whether the NEXT row's draft token is guard-forbidden.

        Only rows the empty-support fallback left unmasked matter: elsewhere a
        forbidden draft already has a ``-inf`` target logit and cannot be
        accepted. Consumed by ``invalidate_forbidden_drafts`` (same input ids).
        """
        self._forbidden_drafts = None
        if num_rows < 2:
            return
        fallback = row_active & ~has_support.squeeze(1)
        local_pos = ctx.expanded_local_pos.long()
        next_is_draft = (
            (row_slots[1:] == row_slots[:-1]) & (local_pos[1:] == local_pos[:-1] + 1)
        )
        draft = ctx.input_ids[1:num_rows].to(torch.int64)
        vocab_size = int(row_masks.shape[1])
        in_vocab = (draft >= 0) & (draft < vocab_size)
        forbidden_tok = row_masks[:-1].gather(
            1, draft.clamp(0, vocab_size - 1).unsqueeze(1)
        ).squeeze(1)
        flags = fallback[:-1] & next_is_draft & in_vocab & forbidden_tok
        self._forbidden_drafts = (ctx.input_ids, flags)

    def invalidate_forbidden_drafts(
        self, verify_draft_sampled: torch.Tensor, draft_sampled: torch.Tensor
    ) -> torch.Tensor:
        """``verify_draft_sampled`` with fallback-row forbidden drafts set to ``-1``.

        Returns the argument itself (no launch) unless the guard staged flags for
        exactly this ``draft_sampled`` tensor, so a default-off step is untouched.
        """
        staged = self._forbidden_drafts
        if staged is None or staged[0] is not draft_sampled:
            return verify_draft_sampled
        self._forbidden_drafts = None
        flags = staged[1]
        invalid = torch.zeros_like(verify_draft_sampled, dtype=torch.bool)
        invalid[1 : 1 + flags.shape[0]] = flags
        return verify_draft_sampled.masked_fill(invalid, -1)


@dataclass
class _V1ReqState:
    script: str
    scope: str
    output_tok_ids: list[int]
    prompt_len: int
    prompt_tail: list[int]
    prompt_last_start: int
    prompt_last_end: int
    last_start: int
    last_end: int
    scanned_output_len: int = 0


class ScriptGuardLogitsProcessor(V1LogitsProcessor):
    """Model Runner V1 built-in logits processor for per-request script guard."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        is_pin_memory: bool,
        *,
        tokenizer: Any = None,
    ) -> None:
        _ = is_pin_memory
        self.vllm_config = vllm_config
        self.device = _canonical_device(device)
        self._tokenizer = tokenizer
        self.req_state: dict[int, _V1ReqState] = {}

        reasoning_config = getattr(vllm_config, "reasoning_config", None)
        self.start_ids, self.end_markers = extract_reasoning_markers(reasoning_config)
        self.end_ids: list[int] = self.end_markers[0] if self.end_markers else []
        self._max_marker_len = max(
            [len(self.start_ids), *(len(m) for m in self.end_markers), 1]
        )

        self._device_tables: dict[tuple[str, int, torch.device], _DeviceTables] = {}
        self._preserve_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._last_spec_active_rows: list[int] | None = None
        self._last_spec_active_states: list[int] | None = None
        self.apply_calls: int = 0
        self.masked_rows: int = 0

        if parse_env_script_guard() is not None:
            tok = self._get_tokenizer()
            if tok is not None:
                self._prewarm_tables("latin")

    def is_argmax_invariant(self) -> bool:
        return False

    def has_tracked_requests(self) -> bool:
        """True when at least one active request in the batch uses script guard."""
        return bool(self.req_state)

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = _resolve_tokenizer_from_config(self.vllm_config)
        return self._tokenizer

    def _configured_vocab_size(self) -> int | None:
        model_config = getattr(self.vllm_config, "model_config", None)
        if model_config is not None and hasattr(model_config, "get_vocab_size"):
            return int(model_config.get_vocab_size())
        return None

    def _prewarm_tables(self, script: str) -> None:
        if self._get_tokenizer() is None:
            return
        self._ensure_tables(script, self._configured_vocab_size(), self.device)

    def _ensure_tables(
        self,
        script: str,
        vocab_size: int | None,
        device: torch.device | None = None,
    ) -> _DeviceTables:
        target_device = _canonical_device(device) if device is not None else self.device
        tokenizer = self._get_tokenizer()
        if tokenizer is None:
            raise VLLMValidationError(
                f"{SCRIPT_ARG_NAME}={script!r} requires an initialized tokenizer.",
                parameter="vllm_xargs",
            )
        if vocab_size is None:
            cpu_tables = build_script_tables_cpu(
                tokenizer, vocab_size=None, script=script
            )
            vocab_size = int(cpu_tables.state_masks.shape[1])
        else:
            cpu_tables = None
        key = (script, vocab_size, target_device)
        tables = self._device_tables.get(key)
        if tables is not None:
            return tables
        if cpu_tables is None:
            cpu_tables = build_script_tables_cpu(
                tokenizer, vocab_size=vocab_size, script=script
            )
        state_masks = _upload_tensor_async(cpu_tables.state_masks, target_device)
        next_state = _upload_tensor_async(cpu_tables.next_state, target_device)
        ns_cpu = cpu_tables.next_state
        preserve_cpu = (
            ns_cpu == torch.arange(ns_cpu.shape[0], dtype=ns_cpu.dtype)[:, None]
        ).all(dim=0)
        tables = _DeviceTables(
            state_masks=state_masks,
            next_state=next_state,
            next_state_np=ns_cpu.numpy(),
            preserve=_upload_tensor_async(preserve_cpu, target_device),
        )
        self._device_tables[key] = tables
        return tables

    def _new_request_state(
        self,
        params: "SamplingParams",
        prompt_tok_ids: list[int] | None,
        output_tok_ids: list[int],
    ) -> _V1ReqState | None:
        script, scope = resolve_script_guard(params)
        if script is None:
            return None
        if scope == "content" and not self.end_markers:
            raise VLLMValidationError(
                f"{SCOPE_ARG_NAME}='content' requires reasoning_config with "
                "reasoning end token IDs.",
                parameter="vllm_xargs",
            )
        self._prewarm_tables(script)
        prompt_len = len(prompt_tok_ids) if prompt_tok_ids is not None else 0
        tail_keep = max(self._max_marker_len - 1, _UTF8_LOOKBACK)
        prompt_tail = (
            list(prompt_tok_ids[-tail_keep:])
            if (prompt_tok_ids and tail_keep > 0)
            else []
        )
        last_start = -1
        last_end = -1
        if scope == "content" and prompt_tok_ids:
            last_start = _find_last_subsequence_end(prompt_tok_ids, self.start_ids)
            last_end = _find_last_any_marker_end(prompt_tok_ids, self.end_markers)
        return _V1ReqState(
            script=script,
            scope=scope,
            output_tok_ids=output_tok_ids,
            prompt_len=prompt_len,
            prompt_tail=prompt_tail,
            prompt_last_start=last_start,
            prompt_last_end=last_end,
            last_start=last_start,
            last_end=last_end,
            scanned_output_len=0,
        )

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        process_dict_updates(self.req_state, batch_update, self._new_request_state)

    def _refresh_committed(self, state: _V1ReqState) -> int:
        """Scan newly resolved committed output tokens, never advancing past ``-1`` placeholders."""
        out = state.output_tok_ids
        if len(out) < state.scanned_output_len:
            state.last_start = state.prompt_last_start
            state.last_end = state.prompt_last_end
            state.scanned_output_len = 0

        resolved_len = _resolved_prefix_len(out, state.scanned_output_len)
        if resolved_len <= state.scanned_output_len:
            return resolved_len

        overlap = self._max_marker_len - 1
        start_out = max(0, state.scanned_output_len - overlap)
        if start_out == 0 and overlap > 0 and state.prompt_tail:
            prompt_part = state.prompt_tail[-overlap:]
            window: Sequence[int] = [*prompt_part, *out[:resolved_len]]
            base_offset = state.prompt_len - len(prompt_part)
        else:
            window = out[start_out:resolved_len]
            base_offset = state.prompt_len + start_out

        found_start = _find_last_subsequence_end(
            window, self.start_ids, base_offset=base_offset
        )
        if found_start > state.last_start:
            state.last_start = found_start
        found_end = _find_last_any_marker_end(
            window, self.end_markers, base_offset=base_offset
        )
        if found_end > state.last_end:
            state.last_end = found_end
        state.scanned_output_len = resolved_len
        return resolved_len

    def _is_in_content(
        self, state: _V1ReqState, extra_tokens: Sequence[int] = ()
    ) -> bool:
        resolved_len = self._refresh_committed(state)
        last_start = state.last_start
        last_end = state.last_end
        if extra_tokens:
            extra_resolved = _resolved_prefix_len(extra_tokens, 0)
            if extra_resolved > 0:
                overlap = self._max_marker_len - 1
                out = state.output_tok_ids
                if overlap > 0:
                    if resolved_len >= overlap:
                        prefix: list[int] = list(
                            out[resolved_len - overlap : resolved_len]
                        )
                        base_offset = state.prompt_len + resolved_len - overlap
                    else:
                        need_from_prompt = overlap - resolved_len
                        prompt_part = (
                            state.prompt_tail[-need_from_prompt:]
                            if state.prompt_tail
                            else []
                        )
                        prefix = [*prompt_part, *out[:resolved_len]]
                        base_offset = state.prompt_len - len(prompt_part)
                else:
                    prefix = []
                    base_offset = state.prompt_len + resolved_len
                window = [*prefix, *extra_tokens[:extra_resolved]]
                found_start = _find_last_subsequence_end(
                    window, self.start_ids, base_offset=base_offset
                )
                if found_start > last_start:
                    last_start = found_start
                found_end = _find_last_any_marker_end(
                    window, self.end_markers, base_offset=base_offset
                )
                if found_end > last_end:
                    last_end = found_end
        return last_end >= 0 and last_end > last_start

    def _preserving_np(self, next_state_np: np.ndarray) -> np.ndarray:
        """Bool [vocab]: tokens that keep the UTF-8 state in every state."""
        key = id(next_state_np)
        cached = self._preserve_cache.get(key)
        if cached is None or cached[0] is not next_state_np:
            ident = np.arange(next_state_np.shape[0], dtype=next_state_np.dtype)
            preserve = (next_state_np == ident[:, None]).all(axis=0)
            cached = (next_state_np, preserve)
            self._preserve_cache[key] = cached
        return cached[1]

    def _compute_utf8_state(
        self,
        state: _V1ReqState,
        next_state_np: np.ndarray,
        extra_tokens: Sequence[int] = (),
    ) -> int:
        """Pending UTF-8 state from the last 3 byte-carrying tokens.

        State-preserving tokens (skipped specials, unmapped ids) are walked
        past, however many there are within the lookback, so a partial
        character survives any run of them.
        """
        out = state.output_tok_ids
        scan_start = 0 if len(out) < state.scanned_output_len else state.scanned_output_len
        resolved_len = _resolved_prefix_len(out, scan_start)
        extra_resolved = _resolved_prefix_len(extra_tokens, 0) if extra_tokens else 0
        vocab_size = int(next_state_np.shape[1])
        preserve = self._preserving_np(next_state_np)

        def _recent_first():
            for idx in range(extra_resolved - 1, -1, -1):
                yield extra_tokens[idx]
            for idx in range(resolved_len - 1, -1, -1):
                yield out[idx]
            for tok in reversed(state.prompt_tail):
                yield tok

        tail: list[int] = []
        for steps, tok in enumerate(_recent_first()):
            if steps >= _UTF8_LOOKBACK:
                break
            if 0 <= tok < vocab_size and not preserve[tok]:
                tail.append(tok)
                if len(tail) == 3:
                    break
        s = STATE_CLEAN
        for tok in reversed(tail):
            s = int(next_state_np[s, tok])
        return s

    def _apply_mask_to_rows(
        self,
        logits: torch.Tensor,
        active_rows: list[int],
        active_states: list[int],
        tables: _DeviceTables,
    ) -> torch.Tensor:
        if not active_rows:
            return logits
        state_masks = tables.state_masks
        num_rows = int(logits.shape[0])

        order = sorted(range(len(active_rows)), key=active_rows.__getitem__)
        rows_sorted = [active_rows[i] for i in order]
        states_sorted = [active_states[i] for i in order]

        # Empty support: a row where every finite candidate is masked (e.g. an
        # allowlist of only blocked tokens) is left to its own constraints
        # rather than sampled from an all -inf row.
        if all(s == STATE_CLEAN for s in states_sorted):
            base_mask = state_masks[STATE_CLEAN]
            if (
                len(rows_sorted) == num_rows
                and rows_sorted[0] == 0
                and rows_sorted[-1] == num_rows - 1
            ):
                view = logits
                _mask_with_support_(view, base_mask.unsqueeze(0))
            elif rows_sorted[-1] - rows_sorted[0] + 1 == len(rows_sorted):
                lo = rows_sorted[0]
                hi = rows_sorted[-1] + 1
                view = logits[lo:hi]
                _mask_with_support_(view, base_mask.unsqueeze(0))
            else:
                row_idx = _to_device_long(rows_sorted, logits.device)
                sub = logits.index_select(0, row_idx)
                _mask_with_support_(sub, base_mask.unsqueeze(0))
                logits.index_copy_(0, row_idx, sub)
        else:
            row_idx = _to_device_long(rows_sorted, logits.device)
            state_idx = _to_device_long(states_sorted, logits.device)
            row_masks = state_masks.index_select(0, state_idx)
            sub = logits.index_select(0, row_idx)
            _mask_with_support_(sub, row_masks)
            logits.index_copy_(0, row_idx, sub)

        count = len(rows_sorted)
        self.apply_calls += 1
        self.masked_rows += count
        record_script_guard_apply(count)
        return logits

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.req_state:
            return logits
        num_rows = int(logits.shape[0])
        if num_rows == 0:
            return logits
        tables = self._ensure_tables("latin", int(logits.shape[1]), logits.device)
        active_rows: list[int] = []
        active_states: list[int] = []
        for req_idx, state in self.req_state.items():
            if req_idx >= num_rows:
                continue
            if state.scope == "all" or self._is_in_content(state):
                active_rows.append(req_idx)
                active_states.append(
                    self._compute_utf8_state(state, tables.next_state_np)
                )
        return self._apply_mask_to_rows(logits, active_rows, active_states, tables)

    def apply_for_bonus_tokens(
        self,
        logits: torch.Tensor,
        spec_token_ids: Sequence[Sequence[int]] | None = None,
    ) -> torch.Tensor:
        """Apply script guard to V1 spec-decode bonus token logits."""
        if not self.req_state:
            return logits
        num_rows = int(logits.shape[0])
        if num_rows == 0:
            return logits
        tables = self._ensure_tables("latin", int(logits.shape[1]), logits.device)
        active_rows: list[int] = []
        active_states: list[int] = []
        for req_idx, state in self.req_state.items():
            if req_idx >= num_rows:
                continue
            drafts = (
                spec_token_ids[req_idx]
                if (spec_token_ids is not None and req_idx < len(spec_token_ids))
                else ()
            )
            if state.scope == "all" or self._is_in_content(state, extra_tokens=drafts):
                active_rows.append(req_idx)
                active_states.append(
                    self._compute_utf8_state(
                        state, tables.next_state_np, extra_tokens=drafts
                    )
                )
        return self._apply_mask_to_rows(logits, active_rows, active_states, tables)

    def _collect_spec_active_rows(
        self,
        num_rows: int,
        num_draft_tokens: Sequence[int],
        spec_token_ids: Sequence[Sequence[int]] | None,
        next_state_np: np.ndarray | None,
    ) -> tuple[list[int], list[int]]:
        offsets: list[int] = [0]
        total = 0
        for count in num_draft_tokens:
            total += int(count)
            offsets.append(total)

        active_rows: list[int] = []
        active_states: list[int] = []
        for req_idx, state in self.req_state.items():
            if req_idx >= len(num_draft_tokens):
                continue
            n_draft = int(num_draft_tokens[req_idx])
            if n_draft <= 0:
                continue
            base = offsets[req_idx]
            drafts = (
                spec_token_ids[req_idx]
                if (spec_token_ids is not None and req_idx < len(spec_token_ids))
                else ()
            )
            for d in range(n_draft):
                row = base + d
                if row >= num_rows:
                    break
                prefix_drafts = drafts[:d]
                if state.scope == "all" or self._is_in_content(
                    state, extra_tokens=prefix_drafts
                ):
                    active_rows.append(row)
                    if next_state_np is not None:
                        active_states.append(
                            self._compute_utf8_state(
                                state, next_state_np, extra_tokens=prefix_drafts
                            )
                        )
        return active_rows, active_states

    def apply_with_spec_decode(
        self,
        logits: torch.Tensor,
        num_draft_tokens: Sequence[int],
        spec_token_ids: Sequence[Sequence[int]] | None = None,
    ) -> torch.Tensor:
        """Apply script guard to V1 spec-decode target verification logits."""
        if not self.req_state:
            self._last_spec_active_rows = None
            self._last_spec_active_states = None
            return logits
        num_rows = int(logits.shape[0])
        if num_rows == 0:
            self._last_spec_active_rows = []
            self._last_spec_active_states = []
            return logits
        tables = self._ensure_tables("latin", int(logits.shape[1]), logits.device)
        active_rows, active_states = self._collect_spec_active_rows(
            num_rows, num_draft_tokens, spec_token_ids, tables.next_state_np
        )
        self._last_spec_active_rows = list(active_rows)
        self._last_spec_active_states = list(active_states)
        return self._apply_mask_to_rows(logits, active_rows, active_states, tables)

    def mask_unsupported_draft_tokens(
        self,
        draft_token_ids: torch.Tensor,
        target_logits: torch.Tensor,
        num_draft_tokens: Sequence[int],
        spec_token_ids: Sequence[Sequence[int]] | None = None,
    ) -> torch.Tensor:
        """Replace zero-target-support draft tokens on guarded rows with ``-1``.

        Ensures V1 greedy/random synthetic verification (even at rate=1.0) and
        standard random verification (even at u=0.0) never accept a token
        masked to ``-inf`` on a guarded row, while returning ``draft_token_ids``
        untouched when no rows are guarded.
        """
        active_rows = self._last_spec_active_rows
        active_states = self._last_spec_active_states
        self._last_spec_active_rows = None
        self._last_spec_active_states = None
        if not self.req_state:
            return draft_token_ids
        num_tokens = int(draft_token_ids.shape[0])
        if num_tokens == 0:
            return draft_token_ids
        vocab_size = int(target_logits.shape[-1])
        tables = self._ensure_tables("latin", vocab_size, target_logits.device)
        if active_rows is None or active_states is None:
            active_rows, active_states = self._collect_spec_active_rows(
                num_tokens, num_draft_tokens, spec_token_ids, tables.next_state_np
            )
        if not active_rows:
            return draft_token_ids

        pairs = [
            (r, st)
            for r, st in zip(active_rows, active_states)
            if 0 <= r < num_tokens
        ]
        if not pairs:
            return draft_token_ids
        valid_rows = [r for r, _ in pairs]
        valid_states = [st for _, st in pairs]

        row_idx = _to_device_long(valid_rows, draft_token_ids.device)
        drafts = draft_token_ids.index_select(0, row_idx)
        in_vocab = (drafts >= 0) & (drafts < vocab_size)
        safe_drafts = drafts.clamp(0, vocab_size - 1).long()
        draft_logits = target_logits[row_idx, safe_drafts]
        # A draft the guard forbids is never acceptable, even when the empty-
        # support fallback left its row unmasked (so its logit is finite).
        state_idx = _to_device_long(valid_states, draft_token_ids.device)
        guard_forbidden = tables.state_masks[state_idx, safe_drafts]
        unsupported = in_vocab & (~(draft_logits > float("-inf")) | guard_forbidden)
        masked_drafts = torch.where(
            unsupported,
            torch.full_like(drafts, -1),
            drafts,
        )
        out = draft_token_ids.clone()
        out.index_copy_(0, row_idx, masked_drafts)
        return out


__all__ = [
    "ENV_NAME",
    "SCOPE_ARG_NAME",
    "SCRIPT_ARG_NAME",
    "STATE_BLOCK_CONT",
    "STATE_CLEAN",
    "SUPPORTED_SCOPES",
    "SUPPORTED_SCRIPTS",
    "ScriptGuardLogitsProcessor",
    "ScriptGuardState",
    "ScriptGuardStats",
    "ScriptGuardTables",
    "build_script_mask_cpu",
    "build_script_tables_cpu",
    "bytes_definitely_in_script",
    "extract_reasoning_markers",
    "get_script_guard_stats",
    "is_blocked_codepoint",
    "parse_env_script_guard",
    "range_is_fully_blocked",
    "reset_script_guard_stats",
    "resolve_script_guard",
    "validate_script_guard_params",
]
