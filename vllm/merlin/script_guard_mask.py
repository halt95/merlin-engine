# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Request parsing, validation, and UTF-8 DFA mask tables for script guard.

Computes per-tokenizer UTF-8 prefix DFA tables for ``merlin_script="latin"``,
blocking tokens whose decoded UTF-8 bytes (including completions across token
boundaries from a pending ambiguous UTF-8 prefix) are definitely in CJK,
Hiragana, Katakana, or Hangul. Ambiguous lead bytes and continuation bytes stay
unmasked on clean boundaries while cross-token assembly of blocked code points
(such as ``E4 | B8 | AD`` -> U+4E2D) is blocked by tracking the pending prefix
state.
"""

from __future__ import annotations

import json
import os
import re
import threading
import weakref
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.exceptions import VLLMValidationError

SCRIPT_ARG_NAME = "merlin_script"
SCOPE_ARG_NAME = "merlin_script_scope"
ENV_NAME = "MERLIN_SCRIPT_GUARD"

SUPPORTED_SCRIPTS: tuple[str, ...] = ("latin",)
SUPPORTED_SCOPES: tuple[str, ...] = ("all", "content")

STATE_CLEAN = 0
STATE_BLOCK_CONT = 1

_DISABLED_VALUES: frozenset[str] = frozenset(("", "0", "off", "none", "false"))
_EXPLICIT_OFF_VALUES: frozenset[str] = frozenset(("0", "off", "none", "false"))
_BYTE_FALLBACK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

# Canonically merged, strictly sorted, non-adjacent inclusive (lo, hi) Unicode
# code point ranges covering CJK (Han, radicals, strokes, compatibility
# ideographs, extensions A-I), Hiragana, Katakana (including halfwidth),
# Bopomofo, Kanbun, and Hangul (syllables, Jamo, halfwidth).
#
# Explicitly excludes non-script punctuation, emojis, and squared Latin units:
# - U+3000..U+303F CJK Symbols & Punctuation (e.g. '。' U+3002, emoji '〰' U+3030, '〽' U+303D),
#   except the Han-script members U+3005 (々), U+3007 (〇), U+3021..U+3029
#   (Hangzhou numerals) and U+3038..U+303B, which are blocked
# - U+30FB (・ Katakana middle dot) is script-Common punctuation and stays allowed
# - U+3248..U+325F, U+32B1..U+32BF circled numbers
# - U+3297 ('㊗'), U+3299 ('㊙') emoji
# - U+3371..U+337A, U+3380..U+33DF, U+33FF squared Latin SI units
# - U+FE30..U+FE4F vertical punctuation forms
# - U+FF65 halfwidth middle dot
_LATIN_BLOCKED_RANGES: tuple[tuple[int, int], ...] = (
    (0x1100, 0x11FF),    # Hangul Jamo
    (0x2E80, 0x2FDF),    # CJK Radicals Supplement + Kangxi Radicals
    (0x3005, 0x3005),    # 々 ideographic iteration mark (Han)
    (0x3007, 0x3007),    # 〇 ideographic number zero (Han)
    (0x3021, 0x3029),    # Hangzhou numerals (Han)
    (0x3038, 0x303B),    # Hangzhou numerals 10/20/30, vertical ideographic iteration (Han)
    (0x3040, 0x30FA),    # Hiragana, Katakana (up to U+30FA)
    (0x30FC, 0x3247),    # Katakana (after the U+30FB middle dot), Bopomofo,
                         # Hangul Compat Jamo, Kanbun, Bopomofo Ext, CJK Strokes,
                         # Katakana Phonetic Ext, Enclosed CJK Hangul / ideographs
    (0x3260, 0x3296),    # Circled Hangul / ideographs
    (0x3298, 0x3298),    # Circled Ideograph Advantage
    (0x329A, 0x32B0),    # Circled ideographs
    (0x32C0, 0x3370),    # Ideographic telegraph months, circled & squared Katakana
    (0x337B, 0x337F),    # Squared Japanese era names
    (0x33E0, 0x33FE),    # Ideographic telegraph days
    (0x3400, 0x4DBF),    # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs
    (0xA960, 0xA97F),    # Hangul Jamo Extended-A
    (0xAC00, 0xD7FF),    # Hangul Syllables + Hangul Jamo Extended-B
    (0xF900, 0xFAFF),    # CJK Compatibility Ideographs
    (0xFF66, 0xFFDC),    # Halfwidth Katakana + Halfwidth Hangul
    (0x1AFF0, 0x1B16F),  # Kana Extended-B, Supplement, Ext-A, Small Kana Ext
    (0x20000, 0x2A6DF),  # CJK Unified Ideographs Extension B
    (0x2A700, 0x2EE5F),  # CJK Unified Ideographs Extensions C, D, E, F, I
    (0x2F800, 0x2FA1F),  # CJK Compatibility Ideographs Supplement
    (0x30000, 0x323AF),  # CJK Unified Ideographs Extensions G, H
)
_LATIN_BLOCKED_STARTS: tuple[int, ...] = tuple(lo for lo, _ in _LATIN_BLOCKED_RANGES)


def _build_unicode_to_bytes() -> dict[str, int]:
    """Build the inverse GPT-2 / Qwen byte-level BPE printable-char map."""
    bs = (
        list(range(0x21, 0x7F))
        + list(range(0xA1, 0xAD))
        + list(range(0xAE, 0x100))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_UNICODE_TO_BYTES: dict[str, int] = _build_unicode_to_bytes()


@dataclass
class ScriptGuardStats:
    """Process-wide ran-proof counters for script guard execution."""

    apply_calls: int = 0
    masked_rows: int = 0
    mask_builds: int = 0


@dataclass(frozen=True)
class ScriptGuardTables:
    """Precomputed per-tokenizer UTF-8 prefix DFA tables for script guard."""

    state_masks: torch.Tensor   # [num_states, vocab_size] bool
    next_state: torch.Tensor    # [num_states, vocab_size] uint8
    base_mask: torch.Tensor     # [vocab_size] bool view of state_masks[STATE_CLEAN]
    prefix_bytes: tuple[bytes, ...]


_STATS_LOCK = threading.Lock()
_STATS = ScriptGuardStats()
_TABLE_CACHE: weakref.WeakKeyDictionary[
    Any, dict[tuple[str, int], ScriptGuardTables]
] = weakref.WeakKeyDictionary()


def get_script_guard_stats() -> ScriptGuardStats:
    """Return a snapshot of the process-wide script guard counters."""
    with _STATS_LOCK:
        return ScriptGuardStats(
            apply_calls=_STATS.apply_calls,
            masked_rows=_STATS.masked_rows,
            mask_builds=_STATS.mask_builds,
        )


def reset_script_guard_stats() -> None:
    """Reset the process-wide script guard counters."""
    with _STATS_LOCK:
        _STATS.apply_calls = 0
        _STATS.masked_rows = 0
        _STATS.mask_builds = 0


def record_script_guard_apply(num_rows: int) -> None:
    """Increment the global ran-proof counters for one masked batch."""
    with _STATS_LOCK:
        _STATS.apply_calls += 1
        _STATS.masked_rows += num_rows


def _record_mask_build() -> None:
    with _STATS_LOCK:
        _STATS.mask_builds += 1


def parse_env_script_guard() -> str | None:
    """Parse ``MERLIN_SCRIPT_GUARD`` server-wide default (defaults to off)."""
    raw = os.environ.get(ENV_NAME, "")
    norm = raw.strip().lower()
    if norm in _DISABLED_VALUES:
        return None
    if norm in ("1", "latin"):
        return "latin"
    raise ValueError(
        f"Invalid {ENV_NAME}={raw!r}; expected 'off', 'none', '0', '1', or 'latin'."
    )


def extract_reasoning_markers(
    reasoning_config: Any,
) -> tuple[list[int], list[list[int]]]:
    """Return ``(start_token_ids, end_marker_sequences)`` from a ReasoningConfig.

    Includes both ``natural_reasoning_end_token_ids`` and any distinct
    ``reasoning_end_token_ids`` forced terminator so content-only scope
    recognizes both natural and forced exits from reasoning.
    """
    if reasoning_config is None:
        return [], []

    def _as_int_list(value: Any) -> list[int]:
        if (
            isinstance(value, (list, tuple))
            and value
            and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
        ):
            return list(value)
        return []

    start_ids = _as_int_list(
        getattr(reasoning_config, "reasoning_start_token_ids", None)
    )
    natural_end = _as_int_list(
        getattr(reasoning_config, "natural_reasoning_end_token_ids", None)
    )
    forced_end = _as_int_list(
        getattr(reasoning_config, "reasoning_end_token_ids", None)
    )
    end_markers: list[list[int]] = []
    if natural_end:
        end_markers.append(natural_end)
    if forced_end and forced_end != natural_end:
        end_markers.append(forced_end)
    return start_ids, end_markers


def resolve_script_guard(sampling_params: Any) -> tuple[str | None, str]:
    """Resolve ``(script, scope)`` from ``SamplingParams.extra_args`` and env."""
    extra_args = getattr(sampling_params, "extra_args", None)
    if not isinstance(extra_args, dict):
        extra_args = {}

    script: str | None = None
    explicit_off = False
    if SCRIPT_ARG_NAME in extra_args:
        raw_script = extra_args[SCRIPT_ARG_NAME]
        if raw_script is not None:
            if not isinstance(raw_script, str):
                raise VLLMValidationError(
                    f"{SCRIPT_ARG_NAME} must be a string, got {type(raw_script).__name__}.",
                    parameter="vllm_xargs",
                    value=raw_script,
                )
            norm = raw_script.strip().lower()
            if norm in _EXPLICIT_OFF_VALUES:
                explicit_off = True
            elif norm == "":
                pass
            elif norm in SUPPORTED_SCRIPTS:
                script = norm
            else:
                raise VLLMValidationError(
                    f"Unsupported {SCRIPT_ARG_NAME}={raw_script!r}; "
                    f"expected one of {SUPPORTED_SCRIPTS} or 'off'.",
                    parameter="vllm_xargs",
                    value=raw_script,
                )

    if script is None and not explicit_off:
        try:
            script = parse_env_script_guard()
        except ValueError as exc:
            raise VLLMValidationError(str(exc), parameter="vllm_xargs") from exc

    scope = "all"
    if SCOPE_ARG_NAME in extra_args:
        raw_scope = extra_args[SCOPE_ARG_NAME]
        if raw_scope is not None:
            if not isinstance(raw_scope, str):
                raise VLLMValidationError(
                    f"{SCOPE_ARG_NAME} must be a string, got {type(raw_scope).__name__}.",
                    parameter="vllm_xargs",
                    value=raw_scope,
                )
            norm_scope = raw_scope.strip().lower()
            if norm_scope == "":
                scope = "all"
            elif norm_scope in SUPPORTED_SCOPES:
                scope = norm_scope
            else:
                raise VLLMValidationError(
                    f"Unsupported {SCOPE_ARG_NAME}={raw_scope!r}; "
                    f"expected one of {SUPPORTED_SCOPES}.",
                    parameter="vllm_xargs",
                    value=raw_scope,
                )

    return script, scope


def validate_script_guard_params(
    sampling_params: Any,
    *,
    reasoning_config: Any = None,
    tokenizer: Any = None,
    check_tokenizer: bool = False,
) -> tuple[str | None, str]:
    """Validate script guard request options at engine admission."""
    script, scope = resolve_script_guard(sampling_params)
    if script is None:
        return None, scope

    if check_tokenizer and tokenizer is None:
        raise VLLMValidationError(
            f"{SCRIPT_ARG_NAME}={script!r} requires an initialized tokenizer "
            "(not supported with skip_tokenizer_init).",
            parameter="vllm_xargs",
        )

    if scope == "content":
        _, end_markers = extract_reasoning_markers(reasoning_config)
        if not end_markers:
            raise VLLMValidationError(
                f"{SCOPE_ARG_NAME}='content' requires reasoning_config with "
                "reasoning end token IDs (configure --reasoning-parser or "
                "--reasoning-config).",
                parameter="vllm_xargs",
            )

    return script, scope


def is_blocked_codepoint(cp: int, script: str = "latin") -> bool:
    """Return True if Unicode code point ``cp`` belongs to a blocked script."""
    if script != "latin":
        raise ValueError(f"Unsupported {SCRIPT_ARG_NAME}: {script!r}")
    idx = bisect_right(_LATIN_BLOCKED_STARTS, cp) - 1
    return idx >= 0 and cp <= _LATIN_BLOCKED_RANGES[idx][1]


def range_is_fully_blocked(lo: int, hi: int, script: str = "latin") -> bool:
    """Return True iff every code point in ``[lo, hi]`` is blocked."""
    if script != "latin":
        raise ValueError(f"Unsupported {SCRIPT_ARG_NAME}: {script!r}")
    if lo > hi:
        return False
    idx = bisect_right(_LATIN_BLOCKED_STARTS, lo) - 1
    return idx >= 0 and hi <= _LATIN_BLOCKED_RANGES[idx][1]


def _classify_range(lo: int, hi: int, script: str = "latin") -> int:
    """Classify ``[lo, hi]``: 0=none blocked, 1=ambiguous, 2=all blocked."""
    if lo > hi:
        return 0
    if range_is_fully_blocked(lo, hi, script):
        return 2
    idx = bisect_right(_LATIN_BLOCKED_STARTS, hi) - 1
    if idx >= 0 and _LATIN_BLOCKED_RANGES[idx][1] >= lo:
        return 1
    return 0


def _build_ambiguous_prefixes(script: str = "latin") -> tuple[bytes, ...]:
    """Enumerate all valid RFC 3629 UTF-8 prefixes with mixed allowed/blocked completions."""
    prefixes: list[bytes] = []
    # 2-byte leads: 0xC2..0xDF
    for b0 in range(0xC2, 0xE0):
        lo = (b0 & 0x1F) << 6
        if _classify_range(lo, lo | 0x3F, script) == 1:
            prefixes.append(bytes([b0]))
    # 3-byte leads: 0xE0..0xEF
    for b0 in range(0xE0, 0xF0):
        b1_min = 0xA0 if b0 == 0xE0 else 0x80
        b1_max = 0x9F if b0 == 0xED else 0xBF
        lo1 = ((b0 & 0x0F) << 12) | ((b1_min & 0x3F) << 6)
        hi1 = ((b0 & 0x0F) << 12) | ((b1_max & 0x3F) << 6) | 0x3F
        if _classify_range(lo1, hi1, script) != 1:
            continue
        prefixes.append(bytes([b0]))
        for b1 in range(b1_min, b1_max + 1):
            lo2 = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6)
            if _classify_range(lo2, lo2 | 0x3F, script) == 1:
                prefixes.append(bytes([b0, b1]))
    # 4-byte leads: 0xF0..0xF4
    for b0 in range(0xF0, 0xF5):
        b1_min = 0x90 if b0 == 0xF0 else 0x80
        b1_max = 0x8F if b0 == 0xF4 else 0xBF
        lo1 = ((b0 & 0x07) << 18) | ((b1_min & 0x3F) << 12)
        hi1 = ((b0 & 0x07) << 18) | ((b1_max & 0x3F) << 12) | 0xFFF
        if _classify_range(lo1, hi1, script) != 1:
            continue
        prefixes.append(bytes([b0]))
        for b1 in range(b1_min, b1_max + 1):
            lo2 = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12)
            hi2 = lo2 | 0xFFF
            if _classify_range(lo2, hi2, script) != 1:
                continue
            prefixes.append(bytes([b0, b1]))
            for b2 in range(0x80, 0xC0):
                lo3 = lo2 | ((b2 & 0x3F) << 6)
                if _classify_range(lo3, lo3 | 0x3F, script) == 1:
                    prefixes.append(bytes([b0, b1, b2]))
    return tuple(prefixes)


_LATIN_AMBIGUOUS_PREFIXES: tuple[bytes, ...] = _build_ambiguous_prefixes("latin")
# State 0 = clean boundary (b""), State 1 = blocked-completion prefix sentinel,
# States 2..N-1 = ambiguous UTF-8 prefixes.
_LATIN_STATE_PREFIXES: tuple[bytes, ...] = (b"", b"") + _LATIN_AMBIGUOUS_PREFIXES
_LATIN_PREFIX_TO_STATE: dict[bytes, int] = {
    prefix: idx + 2 for idx, prefix in enumerate(_LATIN_AMBIGUOUS_PREFIXES)
}
assert len(_LATIN_STATE_PREFIXES) <= 255


def _analyze_utf8_bytes(
    raw: bytes,
    script: str,
    prefix_to_state: dict[bytes, int],
) -> tuple[bool, int]:
    """Analyze raw UTF-8 bytes from a clean start.

    Returns ``(definitely_blocked, trailing_state)``.
    """
    if script != "latin":
        raise ValueError(f"Unsupported {SCRIPT_ARG_NAME}: {script!r}")
    n = len(raw)
    i = 0
    blocked = False
    end_state = STATE_CLEAN
    while i < n:
        b0 = raw[i]
        if b0 < 0x80:
            i += 1
            continue
        if b0 <= 0xBF:
            i += 1
            continue
        if 0xC2 <= b0 <= 0xDF:
            if i + 1 < n and 0x80 <= raw[i + 1] <= 0xBF:
                cp = ((b0 & 0x1F) << 6) | (raw[i + 1] & 0x3F)
                if is_blocked_codepoint(cp, script):
                    blocked = True
                i += 2
            elif i + 1 == n:
                base = (b0 & 0x1F) << 6
                cls = _classify_range(base, base | 0x3F, script)
                if cls == 2:
                    blocked = True
                    end_state = STATE_BLOCK_CONT
                elif cls == 1:
                    end_state = prefix_to_state[raw[i:]]
                i += 1
            else:
                i += 1
            continue
        if 0xE0 <= b0 <= 0xEF:
            if b0 == 0xE0:
                b1_min, b1_max = 0xA0, 0xBF
            elif b0 == 0xED:
                b1_min, b1_max = 0x80, 0x9F
            else:
                b1_min, b1_max = 0x80, 0xBF
            if (
                i + 2 < n
                and b1_min <= raw[i + 1] <= b1_max
                and 0x80 <= raw[i + 2] <= 0xBF
            ):
                cp = (
                    ((b0 & 0x0F) << 12)
                    | ((raw[i + 1] & 0x3F) << 6)
                    | (raw[i + 2] & 0x3F)
                )
                if is_blocked_codepoint(cp, script):
                    blocked = True
                i += 3
            elif i + 2 == n and b1_min <= raw[i + 1] <= b1_max:
                base = ((b0 & 0x0F) << 12) | ((raw[i + 1] & 0x3F) << 6)
                cls = _classify_range(base, base | 0x3F, script)
                if cls == 2:
                    blocked = True
                    end_state = STATE_BLOCK_CONT
                elif cls == 1:
                    end_state = prefix_to_state[raw[i:]]
                i += 2
            elif i + 1 == n:
                lo = ((b0 & 0x0F) << 12) | ((b1_min & 0x3F) << 6)
                hi = ((b0 & 0x0F) << 12) | ((b1_max & 0x3F) << 6) | 0x3F
                cls = _classify_range(lo, hi, script)
                if cls == 2:
                    blocked = True
                    end_state = STATE_BLOCK_CONT
                elif cls == 1:
                    end_state = prefix_to_state[raw[i:]]
                i += 1
            else:
                i += 1
            continue
        if 0xF0 <= b0 <= 0xF4:
            if b0 == 0xF0:
                b1_min, b1_max = 0x90, 0xBF
            elif b0 == 0xF4:
                b1_min, b1_max = 0x80, 0x8F
            else:
                b1_min, b1_max = 0x80, 0xBF
            if (
                i + 3 < n
                and b1_min <= raw[i + 1] <= b1_max
                and 0x80 <= raw[i + 2] <= 0xBF
                and 0x80 <= raw[i + 3] <= 0xBF
            ):
                cp = (
                    ((b0 & 0x07) << 18)
                    | ((raw[i + 1] & 0x3F) << 12)
                    | ((raw[i + 2] & 0x3F) << 6)
                    | (raw[i + 3] & 0x3F)
                )
                if is_blocked_codepoint(cp, script):
                    blocked = True
                i += 4
            elif (
                i + 3 == n
                and b1_min <= raw[i + 1] <= b1_max
                and 0x80 <= raw[i + 2] <= 0xBF
            ):
                base = (
                    ((b0 & 0x07) << 18)
                    | ((raw[i + 1] & 0x3F) << 12)
                    | ((raw[i + 2] & 0x3F) << 6)
                )
                cls = _classify_range(base, base | 0x3F, script)
                if cls == 2:
                    blocked = True
                    end_state = STATE_BLOCK_CONT
                elif cls == 1:
                    end_state = prefix_to_state[raw[i:]]
                i += 3
            elif i + 2 == n and b1_min <= raw[i + 1] <= b1_max:
                base = ((b0 & 0x07) << 18) | ((raw[i + 1] & 0x3F) << 12)
                cls = _classify_range(base, base | 0xFFF, script)
                if cls == 2:
                    blocked = True
                    end_state = STATE_BLOCK_CONT
                elif cls == 1:
                    end_state = prefix_to_state[raw[i:]]
                i += 2
            elif i + 1 == n:
                lo = ((b0 & 0x07) << 18) | ((b1_min & 0x3F) << 12)
                hi = ((b0 & 0x07) << 18) | ((b1_max & 0x3F) << 12) | 0xFFF
                cls = _classify_range(lo, hi, script)
                if cls == 2:
                    blocked = True
                    end_state = STATE_BLOCK_CONT
                elif cls == 1:
                    end_state = prefix_to_state[raw[i:]]
                i += 1
            else:
                i += 1
            continue
        i += 1
    return blocked, end_state


def bytes_definitely_in_script(raw: bytes, script: str = "latin") -> bool:
    """Return True iff raw UTF-8 bytes definitely contain a blocked script char.

    Handles partial UTF-8 pieces cleanly:
    - Complete valid UTF-8 code points inside ``raw`` are checked directly.
    - Leading or interior stray continuation bytes (0x80..0xBF) are ignored on a
      clean boundary (cross-token assembly is tracked by the UTF-8 prefix DFA).
    - Trailing incomplete RFC 3629 UTF-8 lead prefixes (1..3 bytes) are masked
      only if EVERY valid Unicode completion ``[cp_min, cp_max]`` of that prefix
      lies inside the blocked script ranges.
    """
    blocked, _ = _analyze_utf8_bytes(raw, script, _LATIN_PREFIX_TO_STATE)
    return blocked


def _has_byte_level_component(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("type") == "ByteLevel":
        return True
    for key in ("decoders", "decoder", "pretokenizers", "pre_tokenizer"):
        child = node.get(key)
        if isinstance(child, list):
            if any(_has_byte_level_component(item) for item in child):
                return True
        elif isinstance(child, dict) and _has_byte_level_component(child):
            return True
    return False


def _tokenizer_uses_byte_level(tokenizer: Any) -> bool:
    if isinstance(getattr(tokenizer, "byte_decoder", None), dict):
        return True
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        try:
            cfg = json.loads(backend.to_str())
        except (TypeError, ValueError):
            return False
        return _has_byte_level_component(cfg.get("decoder")) or (
            _has_byte_level_component(cfg.get("pre_tokenizer"))
        )
    return False


def _get_added_tokens_decoder(tokenizer: Any) -> dict[int, Any]:
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added, dict):
        return added
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None and hasattr(backend, "get_added_tokens_decoder"):
        try:
            res = backend.get_added_tokens_decoder()
            if isinstance(res, dict):
                return res
        except Exception:
            pass
    return {}


def _get_tiktoken_encoding(tokenizer: Any) -> Any:
    if hasattr(tokenizer, "decode_single_token_bytes"):
        return tokenizer
    enc = getattr(tokenizer, "encoding", None)
    if enc is not None and hasattr(enc, "decode_single_token_bytes"):
        return enc
    return None


def build_script_tables_cpu(
    tokenizer: Any,
    vocab_size: int | None = None,
    script: str = "latin",
) -> ScriptGuardTables:
    """Build (and cache) CPU UTF-8 prefix DFA mask and transition tables.

    ``state_masks[s, tid]`` is True iff emitting ``tid`` from pending UTF-8
    prefix state ``s`` definitely produces or commits to a blocked code point.
    ``next_state[s, tid]`` is the resulting pending UTF-8 prefix state after
    emitting ``tid``. Special tokens (and ids with no vocabulary entry) are never
    masked and keep the pending state unchanged: with ``skip_special_tokens`` the
    detokenizer drops them, so ``E4 | <special> | B8 | AD`` still renders one
    character and the prefix must survive the special token.
    """
    if script != "latin":
        raise ValueError(f"Unsupported {SCRIPT_ARG_NAME}: {script!r}")

    vocab = tokenizer.get_vocab()
    max_id = max(vocab.values(), default=-1)
    tok_len = len(tokenizer) if hasattr(tokenizer, "__len__") else 0
    resolved_size = vocab_size if vocab_size is not None else max(max_id + 1, tok_len)
    cache_key = (script, resolved_size)

    cache_entry: dict[tuple[str, int], ScriptGuardTables] | None = None
    try:
        cache_entry = _TABLE_CACHE.get(tokenizer)
        if cache_entry is not None and cache_key in cache_entry:
            return cache_entry[cache_key]
    except TypeError:
        cache_entry = None

    num_states = len(_LATIN_STATE_PREFIXES)
    base_mask_np = np.zeros(resolved_size, dtype=bool)
    base_next_np = np.zeros(resolved_size, dtype=np.uint8)
    processed_np = np.zeros(resolved_size, dtype=bool)
    cont_tokens: list[tuple[int, bytes]] = []

    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    added = _get_added_tokens_decoder(tokenizer)
    for tid, added_tok in added.items():
        if getattr(added_tok, "special", False):
            special_ids.add(tid)

    tiktoken_enc = _get_tiktoken_encoding(tokenizer)
    uses_byte_level = _tokenizer_uses_byte_level(tokenizer)
    byte_decoder = (
        getattr(tokenizer, "byte_decoder", None)
        if isinstance(getattr(tokenizer, "byte_decoder", None), dict)
        else _UNICODE_TO_BYTES
    )

    for tok_str, tid in vocab.items():
        if tid < 0 or tid >= resolved_size or tid in special_ids:
            continue
        if tid in added:
            content = getattr(added[tid], "content", tok_str)
            raw = content.encode("utf-8")
        elif tiktoken_enc is not None:
            try:
                raw = tiktoken_enc.decode_single_token_bytes(tid)
            except KeyError:
                continue
        elif uses_byte_level:
            try:
                raw = bytes(byte_decoder[ch] for ch in tok_str)
            except KeyError:
                raw = tok_str.encode("utf-8")
        else:
            match = _BYTE_FALLBACK_RE.match(tok_str)
            if match is not None:
                raw = bytes([int(match.group(1), 16)])
            else:
                raw = tok_str.encode("utf-8")

        blocked, next_s = _analyze_utf8_bytes(raw, script, _LATIN_PREFIX_TO_STATE)
        base_mask_np[tid] = blocked
        base_next_np[tid] = next_s
        processed_np[tid] = True
        if raw and 0x80 <= raw[0] <= 0xBF:
            cont_tokens.append((tid, raw))

    # Tokens not starting with a continuation byte (0x80..0xBF) abort any pending
    # UTF-8 prefix, so their mask and transition are identical in every state.
    state_masks_np = np.broadcast_to(
        base_mask_np[None, :], (num_states, resolved_size)
    ).copy()
    next_state_np = np.broadcast_to(
        base_next_np[None, :], (num_states, resolved_size)
    ).copy()
    # Special / unmapped ids never text-decode on their own: keep the state.
    identity = np.arange(num_states, dtype=np.uint8)[:, None]
    next_state_np = np.where(processed_np[None, :], next_state_np, identity).astype(
        np.uint8
    )

    # State 1 (STATE_BLOCK_CONT): every valid continuation completes or extends
    # a blocked prefix, so mask every token starting with a continuation byte.
    for tid, raw in cont_tokens:
        state_masks_np[STATE_BLOCK_CONT, tid] = True
        if len(raw) <= 2 and all(0x80 <= b <= 0xBF for b in raw):
            next_state_np[STATE_BLOCK_CONT, tid] = STATE_BLOCK_CONT

    # States 2..N-1: ambiguous UTF-8 prefixes (evaluate prefix + raw).
    for state_id in range(2, num_states):
        prefix = _LATIN_STATE_PREFIXES[state_id]
        for tid, raw in cont_tokens:
            blocked, next_s = _analyze_utf8_bytes(
                prefix + raw, script, _LATIN_PREFIX_TO_STATE
            )
            state_masks_np[state_id, tid] = blocked
            next_state_np[state_id, tid] = next_s

    state_masks = torch.from_numpy(state_masks_np)
    next_state = torch.from_numpy(next_state_np)
    tables = ScriptGuardTables(
        state_masks=state_masks,
        next_state=next_state,
        base_mask=state_masks[STATE_CLEAN],
        prefix_bytes=_LATIN_STATE_PREFIXES,
    )
    _record_mask_build()
    try:
        if cache_entry is None:
            cache_entry = {}
            _TABLE_CACHE[tokenizer] = cache_entry
        cache_entry[cache_key] = tables
    except TypeError:
        pass
    return tables


def build_script_mask_cpu(
    tokenizer: Any,
    vocab_size: int | None = None,
    script: str = "latin",
) -> torch.Tensor:
    """Build (and cache) the clean-boundary 1D CPU bool mask for a tokenizer.

    True entries receive ``-inf`` logits when the script guard is active at a
    clean UTF-8 boundary. Special tokens are never masked.
    """
    return build_script_tables_cpu(
        tokenizer, vocab_size=vocab_size, script=script
    ).base_mask
