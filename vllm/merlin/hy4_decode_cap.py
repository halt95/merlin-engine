# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Config-driven token caps and one-shot stand-down logging for Hy4 fusions."""

from __future__ import annotations

from typing import Any

from vllm.merlin.stand_down import asked, reset, stand_down

DEFAULT_MAX_DECODE_TOKENS = 32
DEFAULT_MAX_ATTN_GATE_TOKENS = 1024

# Every path that calls ``stand_down_once``, and the switch that asks for it.
PATH_WORDS = {
    "attention_gate": "MERLIN_HY4_ATTN_GATE",
    "engram_gate": "MERLIN_HY4_ENGRAM_EPILOGUE",
    "engram_merge": "MERLIN_HY4_ENGRAM_EPILOGUE",
    "engram_query_pack": "MERLIN_HY4_ENGRAM_QUERY_PACK",
    "lookup_norm": "MERLIN_HY4_ENGRAM_LOOKUP_NORM",
    "pair_reduce": "MERLIN_HY4_PAIR_REDUCE",
    "router_down_overlap": "MERLIN_HY4_ROUTER_DOWN_OVERLAP",
}
# Logged at INFO. By design: a step outside the row cap, or a packed shape the
# boot did not prepare. Known on shipped rows, so no news at every start: the
# rows with four cards per stage hold 4 Engram heads each and the kernel takes
# 8 or 16; the row without P2P prepares no packed shapes at all.
QUIET_REASONS = frozenset(
    {"m_out_of_range", "packed_shape_not_prepared", "heads_per_rank"}
)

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

    A call outside the row cap is no stand-down: these kernels serve decode
    steps and leave prefill chunks to the stock code (INFO). Any other reason
    means the switch does not do its job on this model or card: a WARNING that
    names the switch, when it was asked for (``vllm/merlin/stand_down.py``).

    Returns True if this call emitted the log line, False if already logged.
    Pure Python (no CUDA calls or allocations): safe during CUDA graph capture.
    """
    key = (path, reason)
    if key in _STAND_DOWN_SEEN:
        return False
    _STAND_DOWN_SEEN.add(key)
    word = PATH_WORDS[path]
    if reason not in QUIET_REASONS and asked(word):
        return stand_down(
            logger, word, f"{path}: {reason}", "the stock code", detail=detail
        )
    if detail:
        logger.info("HY4 fusion stand-down [%s/%s]: %s", path, reason, detail)
    else:
        logger.info("HY4 fusion stand-down [%s/%s]", path, reason)
    return True


def reset_stand_down_log() -> None:
    """Clear the stand-down deduplication set (for unit tests)."""
    _STAND_DOWN_SEEN.clear()
    reset()
