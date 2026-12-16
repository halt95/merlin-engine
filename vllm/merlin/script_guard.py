# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Per-request script guard logits processor for Model Runner V2.

Applies precomputed per-tokenizer UTF-8 prefix DFA masks (``-inf`` logits on
tokens whose decoded bytes—including cross-token completions of pending
ambiguous UTF-8 prefixes—are definitely CJK, Hiragana, Katakana, or Hangul)
only to the rows of requests that opted in via ``vllm_xargs={"merlin_script":
"latin"}`` (or the server-wide ``MERLIN_SCRIPT_GUARD`` default).

Default-off requests execute zero extra GPU kernels, zero host-history copies,
and remain byte-identical to base. A row whose supported set would be empty
(every candidate masked or already ``-inf``) is left unguarded for that step so
an explicit allowlist or logit constraint still decides the token. On CUDA (and
under ``TRITON_INTERPRET=1`` on CPU), masking runs through a device-predicated,
CUDA-graph-safe Triton kernel set that fuses the FP32 logits copy with masking
when no earlier logits processor ran; plain CPU falls back to the bit-identical
ATen reference implementation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.exceptions import VLLMValidationError
from vllm.merlin.script_guard_kernels import (
    run_guard_invalidate_drafts,
    run_guard_mask_copy_and_fixup,
    run_guard_mask_inplace,
    run_guard_row_state,
    use_triton_kernels,
    warmup_script_guard_kernels,
)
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
    state_masks: torch.Tensor     # [num_states, vocab_size] bool on target device
    state_masks_u8: torch.Tensor  # [num_states, vocab_size] uint8 view of state_masks
    next_state: torch.Tensor      # [num_states, vocab_size] uint8 on target device
    next_state_np: np.ndarray     # [num_states, vocab_size] uint8 on host
    preserve: torch.Tensor        # [vocab_size] bool on target device: keeps every state
    preserve_u8: torch.Tensor     # [vocab_size] uint8 view of preserve


@dataclass
class _RowWorkspace:
    row_active: torch.Tensor   # [cap] uint8
    has_support: torch.Tensor  # [cap] int32
    row_states: torch.Tensor   # [cap] int32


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
        self._workspaces: dict[torch.device, _RowWorkspace] = {}
        self._n_guarded = 0
        self._forbidden_drafts: tuple[torch.Tensor, torch.Tensor] | None = None
        self._forbidden_drafts_fast: tuple[Any, ...] | None = None
        self.apply_calls: int = 0
        self.masked_rows: int = 0

        if self.device.type == "cuda":
            warmup_script_guard_kernels(self.device, lookback=_UTF8_LOOKBACK)

        if parse_env_script_guard() is not None:
            tok = self._get_tokenizer()
            if tok is not None:
                self._ensure_tables("latin", self.vocab_size, self.device)

    def _default_workspace_rows(self) -> int:
        return max(self.max_num_reqs * (self.num_spec_tokens + 1), 64)

    def _get_workspace(
        self,
        device: torch.device,
        num_rows: int,
        *,
        capturing: bool,
    ) -> _RowWorkspace:
        ws = self._workspaces.get(device)
        if ws is not None and int(ws.row_active.shape[0]) >= num_rows:
            return ws
        cap = num_rows if capturing else max(num_rows, self._default_workspace_rows())
        ws = _RowWorkspace(
            row_active=torch.empty(cap, dtype=torch.uint8, device=device),
            has_support=torch.empty(cap, dtype=torch.int32, device=device),
            row_states=torch.empty(cap, dtype=torch.int32, device=device),
        )
        if not capturing:
            self._workspaces[device] = ws
        return ws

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
        state_masks = _upload_tensor_async(
            cpu_tables.state_masks.contiguous(), target_device
        )
        next_state = _upload_tensor_async(
            cpu_tables.next_state.contiguous(), target_device
        )
        ns_cpu = cpu_tables.next_state
        preserve_cpu = (
            ns_cpu == torch.arange(ns_cpu.shape[0], dtype=ns_cpu.dtype)[:, None]
        ).all(dim=0).contiguous()
        preserve = _upload_tensor_async(preserve_cpu, target_device)
        tables = _DeviceTables(
            state_masks=state_masks,
            state_masks_u8=state_masks.view(torch.uint8),
            next_state=next_state,
            next_state_np=ns_cpu.numpy(),
            preserve=preserve,
            preserve_u8=preserve.view(torch.uint8),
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
        if use_triton_kernels(target_device):
            if target_device.type == "cuda":
                warmup_script_guard_kernels(target_device, lookback=_UTF8_LOOKBACK)
            self._get_workspace(
                target_device, self._default_workspace_rows(), capturing=False
            )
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

    def can_fuse_copy(
        self,
        logits: torch.Tensor,
        ctx: LogitsContext,
        *,
        capturing: bool = False,
    ) -> bool:
        """True when ``apply_fused_copy`` can replace Sampler's FP32 copy."""
        if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] == 0:
            return False
        if logits.stride(1) != 1:
            return False
        if not use_triton_kernels(_canonical_device(logits.device)):
            return False
        if capturing:
            return True
        if self._n_guarded == 0 and not self._capture_prepared:
            return False
        if bool(np.any(self.mode_np[ctx.idx_mapping_np])):
            return True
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
        """Reference UTF-8 DFA state per row from its last 3 byte-carrying tokens.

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
        return self._apply_impl(logits, logits, ctx, force_eager=False)

    def apply_fused_copy(
        self,
        src_logits: torch.Tensor,
        dst_logits: torch.Tensor,
        ctx: LogitsContext,
    ) -> torch.Tensor:
        """Copy ``src_logits`` to FP32 ``dst_logits`` with guard masks fused in."""
        return self._apply_impl(src_logits, dst_logits, ctx, force_eager=False)

    def _apply_reference(
        self, logits: torch.Tensor, ctx: LogitsContext
    ) -> torch.Tensor:
        """Run the eager ATen reference path directly (for bit-for-bit tests)."""
        return self._apply_impl(logits, logits, ctx, force_eager=True)

    def _apply_impl(
        self,
        src_logits: torch.Tensor,
        dst_logits: torch.Tensor,
        ctx: LogitsContext,
        *,
        force_eager: bool,
    ) -> torch.Tensor:
        fused = src_logits is not dst_logits
        num_rows = int(dst_logits.shape[0])
        if num_rows == 0:
            return dst_logits
        # No slot holds a guarded request and no capture is prepared: nothing
        # to do, and nothing (no host query, no copy) is spent doing it.
        if self._n_guarded == 0 and not self._capture_prepared:
            if fused:
                dst_logits.copy_(src_logits)
            return dst_logits

        # The host capture query runs only once the guard is in play (capture
        # prepared, or a guarded row in the batch): a default-off batch pays no
        # extra host call.
        capturing = (
            self._capture_prepared
            and dst_logits.is_cuda
            and torch.cuda.is_current_stream_capturing()
        )
        modes_in_batch = self.mode_np[ctx.idx_mapping_np]
        any_active = bool(np.any(modes_in_batch))

        if not capturing and not any_active:
            if fused:
                dst_logits.copy_(src_logits)
            return dst_logits
        if not capturing and not self._capture_prepared and dst_logits.is_cuda:
            # A guarded row is in the batch (the guard is in play, so the host
            # query is no longer an extra): record an unprepared capture too.
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing:
                # A graph now reads the device mode: no deferred copies from here.
                self._capture_prepared = True

        vocab_size = int(dst_logits.shape[1])
        logits_device = _canonical_device(dst_logits.device)
        if capturing:
            tables = self._device_tables.get(("latin", vocab_size, logits_device))
            if tables is None or self.mode_device is None:
                if fused:
                    dst_logits.copy_(src_logits)
                return dst_logits
        else:
            self._forbidden_drafts = None
            self._forbidden_drafts_fast = None
            if self._dirty or self._reset_content_slots or self.mode_device is None:
                self.apply_staged_writes()
            tables = self._ensure_tables("latin", vocab_size, logits_device)

        assert self.mode_device is not None

        has_content_active = bool(np.any(modes_in_batch == _MODE_LATIN_CONTENT))
        run_content = (
            capturing
            and bool(self._end_ids_devices)
            and self.cached_last_start is not None
        ) or (not capturing and has_content_active)

        row_in_content: torch.Tensor | None = None
        if run_content:
            if not capturing:
                self._update_committed_markers_eager(ctx, modes_in_batch, logits_device)
            self._update_committed_markers_device(ctx, logits_device)
            row_in_content = self._compute_row_in_content(
                ctx, num_rows, logits_device
            )

        if (
            not force_eager
            and use_triton_kernels(logits_device)
            and dst_logits.stride(1) == 1
        ):
            if fused and src_logits.stride(1) != 1:
                src_logits = src_logits.contiguous()
            ws = self._get_workspace(logits_device, num_rows, capturing=capturing)
            row_active_u8 = ws.row_active[:num_rows]
            has_support = ws.has_support[:num_rows]
            row_states = ws.row_states[:num_rows]
            in_content_u8 = (
                row_in_content.contiguous().view(torch.uint8)
                if row_in_content is not None
                else None
            )

            run_guard_row_state(
                expanded_idx_mapping=ctx.expanded_idx_mapping,
                expanded_local_pos=ctx.expanded_local_pos,
                input_ids=ctx.input_ids,
                mode_device=self.mode_device,
                in_content_u8=in_content_u8,
                all_token_ids=self.req_states.all_token_ids.gpu,
                total_len=self.req_states.total_len.gpu,
                preserve_u8=tables.preserve_u8,
                next_state=tables.next_state,
                row_active_out=row_active_u8,
                has_support_out=has_support,
                row_states_out=row_states,
                num_rows=num_rows,
                vocab_size=vocab_size,
                lookback=_UTF8_LOOKBACK,
            )

            if fused:
                run_guard_mask_copy_and_fixup(
                    src_logits=src_logits,
                    dst_logits=dst_logits,
                    row_active_u8=row_active_u8,
                    row_states=row_states,
                    state_masks_u8=tables.state_masks_u8,
                    has_support=has_support,
                )
            else:
                run_guard_mask_inplace(
                    logits=dst_logits,
                    row_active_u8=row_active_u8,
                    row_states=row_states,
                    state_masks_u8=tables.state_masks_u8,
                    has_support=has_support,
                )

            if not capturing:
                self._record_apply(int(np.count_nonzero(modes_in_batch)))
                if num_rows >= 2:
                    self._forbidden_drafts_fast = (
                        ctx.input_ids,
                        row_active_u8,
                        has_support,
                        row_states,
                        tables.state_masks_u8,
                        ctx.expanded_idx_mapping,
                        ctx.expanded_local_pos,
                        num_rows,
                        vocab_size,
                    )
            return dst_logits

        if fused:
            dst_logits.copy_(src_logits)
        row_slots = ctx.expanded_idx_mapping.long()
        row_modes = self.mode_device[row_slots]
        if row_in_content is not None:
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
        has_support = _mask_with_support_(
            dst_logits, row_active.unsqueeze(1) & row_masks
        )
        if not capturing:
            self._record_apply(int(np.count_nonzero(modes_in_batch)))
            self._stage_forbidden_drafts(
                ctx, row_active, row_masks, has_support, row_slots, num_rows
            )
        return dst_logits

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
        staged_fast = self._forbidden_drafts_fast
        if staged_fast is not None:
            if staged_fast[0] is not draft_sampled:
                return verify_draft_sampled
            self._forbidden_drafts_fast = None
            self._forbidden_drafts = None
            (
                draft_ids,
                row_active_u8,
                has_support,
                row_states,
                state_masks_u8,
                expanded_idx_mapping,
                expanded_local_pos,
                num_rows,
                vocab_size,
            ) = staged_fast
            return run_guard_invalidate_drafts(
                verify_draft_sampled=verify_draft_sampled,
                draft_ids=draft_ids,
                row_active_u8=row_active_u8,
                has_support=has_support,
                row_states=row_states,
                state_masks_u8=state_masks_u8,
                expanded_idx_mapping=expanded_idx_mapping,
                expanded_local_pos=expanded_local_pos,
                num_rows=num_rows,
                vocab_size=vocab_size,
            )
        staged = self._forbidden_drafts
        if staged is None or staged[0] is not draft_sampled:
            return verify_draft_sampled
        self._forbidden_drafts = None
        flags = staged[1]
        invalid = torch.zeros_like(verify_draft_sampled, dtype=torch.bool)
        invalid[1 : 1 + flags.shape[0]] = flags
        return verify_draft_sampled.masked_fill(invalid, -1)


__all__ = [
    "ENV_NAME",
    "SCOPE_ARG_NAME",
    "SCRIPT_ARG_NAME",
    "STATE_BLOCK_CONT",
    "STATE_CLEAN",
    "SUPPORTED_SCOPES",
    "SUPPORTED_SCRIPTS",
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
