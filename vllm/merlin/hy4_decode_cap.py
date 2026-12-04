# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Config-driven token caps and one-shot stand-down logging for Hy4 fusions."""

from __future__ import annotations

from typing import Any

DEFAULT_MAX_DECODE_TOKENS = 32
DEFAULT_MAX_ATTN_GATE_TOKENS = 1024

_STAND_DOWN_SEEN: set[tuple[str, str]] = set()


def decode_token_cap(vllm_config: Any = None) -> int:
    """Maximum tokens on a pure-decode step: ``max_num_seqs * (K + 1)``.

    Reads the active ``VllmConfig`` when available; falls back to
    ``DEFAULT_MAX_DECODE_TOKENS`` (32, matching the ``hy4flash-quad-3090``
    ``max_num_seqs=8, K=3`` row) when no engine config is active.
    """
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
        except Exception:
            vllm_config = None
    if vllm_config is None:
        return DEFAULT_MAX_DECODE_TOKENS
    scheduler = getattr(vllm_config, "scheduler_config", None)
    seqs = getattr(scheduler, "max_num_seqs", None)
    if not isinstance(seqs, int) or isinstance(seqs, bool) or seqs <= 0:
        return DEFAULT_MAX_DECODE_TOKENS
    speculative = getattr(vllm_config, "speculative_config", None)
    drafts = int(getattr(speculative, "num_speculative_tokens", 0) or 0)
    return seqs * (1 + max(drafts, 0))


def attention_gate_token_cap(vllm_config: Any = None) -> int:
    """Maximum tokens for fused ``attention_gate`` (covers prefill chunks up to 1024)."""
    return max(DEFAULT_MAX_ATTN_GATE_TOKENS, decode_token_cap(vllm_config))


def stand_down_once(logger: Any, path: str, reason: str, detail: str = "") -> bool:
    """Log once per ``(path, reason)`` when an enabled Hy4 gate falls back.

    Returns True if this call emitted the log line, False if already logged.
    Pure Python (no CUDA calls or allocations): safe during CUDA graph capture.
    """
    key = (path, reason)
    if key in _STAND_DOWN_SEEN:
        return False
    _STAND_DOWN_SEEN.add(key)
    if detail:
        logger.info("HY4 fusion stand-down [%s/%s]: %s", path, reason, detail)
    else:
        logger.info("HY4 fusion stand-down [%s/%s]", path, reason)
    return True


def reset_stand_down_log() -> None:
    """Clear the stand-down deduplication set (for unit tests)."""
    _STAND_DOWN_SEEN.clear()
