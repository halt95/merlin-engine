# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Lean per-request Latin script guard logits processor for Model Runner V2.

One fixed per-tokenizer bool table (built once on the CPU: at start-up when the
server default is on, else at the first guarded request) masks Han, Hiragana, Katakana, Hangul, and split
UTF-8 prefixes into those ranges. Default off. A request whose own output format
asks for such characters (or lists its token ids) is not masked.
"""
from __future__ import annotations

from bisect import bisect_right
import json
import os
import re
from typing import TYPE_CHECKING, Any
import weakref

import numpy as np
import torch

from vllm.exceptions import VLLMValidationError
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext, LogitsProcessor, LogitsProcRequestState

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

SCRIPT_ARG_NAME, SCOPE_ARG_NAME, ENV_NAME = "merlin_script", "merlin_script_scope", "MERLIN_SCRIPT_GUARD"
_ON_WORDS = frozenset(("latin", "1"))
_OFF_WORDS = frozenset(("", "0", "off", "none", "false"))
_BYTE_FALLBACK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
# Inclusive (lo, hi) ranges: Han, Hiragana, Katakana, Bopomofo, Kanbun, Hangul.
_LATIN_BLOCKED_RANGES: tuple[tuple[int, int], ...] = (
    (0x1100, 0x11FF), (0x2E80, 0x2FDF), (0x3005, 0x3005), (0x3007, 0x3007), (0x3021, 0x3029),
    (0x3038, 0x303B), (0x3040, 0x30FA), (0x30FC, 0x3247), (0x3260, 0x3296), (0x3298, 0x3298),
    (0x329A, 0x32B0), (0x32C0, 0x3370), (0x337B, 0x337F), (0x33E0, 0x33FE), (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF), (0xA960, 0xA97F), (0xAC00, 0xD7FF), (0xF900, 0xFAFF), (0xFF66, 0xFFDC),
    (0x1AFF0, 0x1B16F), (0x20000, 0x2A6DF), (0x2A700, 0x2EE5F), (0x2F800, 0x2FA1F), (0x30000, 0x323AF),
)
# a format that names such a character, also as an escape or a script class
_FORMAT_NEEDS_RE = re.compile(r"\\u|\\p\{|[" + "".join(f"{chr(lo)}-{chr(hi)}" for lo, hi in _LATIN_BLOCKED_RANGES) + "]")
_LATIN_BLOCKED_STARTS = tuple(lo for lo, _ in _LATIN_BLOCKED_RANGES)
_BS = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
_EX = [b for b in range(256) if b not in _BS]
_UNICODE_TO_BYTES = {chr(c): b for b, c in zip(_BS + _EX, _BS + list(range(256, 256 + len(_EX))))}
_MASK_CACHE: weakref.WeakKeyDictionary[Any, dict[int, torch.Tensor]] = weakref.WeakKeyDictionary()

def parse_env_script_guard() -> str | None:
    """Parse ``MERLIN_SCRIPT_GUARD`` server default (unset is off)."""
    norm = (raw := os.environ.get(ENV_NAME, "")).strip().lower()
    if norm in _OFF_WORDS:
        return None
    if norm in _ON_WORDS:
        return "latin"
    raise ValueError(f"Invalid {ENV_NAME}={raw!r}; expected 'latin' (or '1') or 'off' ('0', 'none', 'false').")

def _has_output_restriction(sp: Any) -> bool:
    """The output format may leave no other token: token ids, or a format with such characters. Tool calls stay masked."""
    if getattr(sp, "allowed_token_ids", None):
        return True
    fmt = getattr(sp, "structured_outputs", None)
    parts = [getattr(fmt, k, None) for k in ("json", "regex", "choice", "grammar", "structural_tag")] if fmt is not None else []
    return any(_FORMAT_NEEDS_RE.search(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)) for x in parts if x)

def resolve_script_guard(sampling_params: Any) -> str | None:
    """Resolve ``'latin'`` or ``None`` from ``extra_args`` and env."""
    extra = x if isinstance(x := getattr(sampling_params, "extra_args", None), dict) else {}
    if (raw_scope := extra.get(SCOPE_ARG_NAME)) is not None:
        if not isinstance(raw_scope, str):
            raise VLLMValidationError(f"{SCOPE_ARG_NAME} must be a string.", parameter="vllm_xargs", value=raw_scope)
        norm_scope = raw_scope.strip().lower()
        if norm_scope == "content":
            raise VLLMValidationError(f"{SCOPE_ARG_NAME}='content' is no longer supported; the guard covers thinking and answer.", parameter="vllm_xargs", value=raw_scope)
        if norm_scope not in ("", "all"):
            raise VLLMValidationError(f"Unsupported {SCOPE_ARG_NAME}={raw_scope!r}; expected 'all'.", parameter="vllm_xargs", value=raw_scope)
    if (raw := extra.get(SCRIPT_ARG_NAME)) is not None:
        if not isinstance(raw, str):
            raise VLLMValidationError(f"{SCRIPT_ARG_NAME} must be a string.", parameter="vllm_xargs", value=raw)
        norm = raw.strip().lower()
        if norm in _OFF_WORDS:
            return None
        if norm in _ON_WORDS:
            return "latin"
        raise VLLMValidationError(f"Unsupported {SCRIPT_ARG_NAME}={raw!r}; expected 'latin' (or '1') or 'off' ('0', 'none', 'false').", parameter="vllm_xargs", value=raw)
    try:
        return parse_env_script_guard()
    except ValueError as exc:
        raise VLLMValidationError(str(exc), parameter="vllm_xargs") from exc

def validate_script_guard_params(sampling_params: Any, *, tokenizer: Any = None, check_tokenizer: bool = False) -> str | None:
    """Validate script guard request options at engine admission."""
    script = resolve_script_guard(sampling_params)
    if script is None or _has_output_restriction(sampling_params):
        return None
    if check_tokenizer and tokenizer is None:
        raise VLLMValidationError(f"{SCRIPT_ARG_NAME}={script!r} requires an initialized tokenizer.", parameter="vllm_xargs")
    return script

def _range_blocked(lo: int, hi: int) -> bool:
    idx = bisect_right(_LATIN_BLOCKED_STARTS, lo) - 1
    return idx >= 0 and hi <= _LATIN_BLOCKED_RANGES[idx][1]

def _is_blocked_prefix(b0: int, b1: int | None = None, b2: int | None = None) -> bool:
    if 0xE3 <= b0 <= 0xE9:
        return True
    if 0xEA <= b0 <= 0xED:
        return b1 is None or (b1 >= 0xB0 if b0 == 0xEA else (b1 <= 0x9F if b0 == 0xED else True))
    if b0 == 0xF0 and b1 is not None:
        if 0xA0 <= b1 <= 0xB2:
            return True
        lo = ((b1 & 0x3F) << 12) | (((b2 & 0x3F) << 6) if b2 is not None else 0)
        return _range_blocked(lo, lo | (0x3F if b2 is not None else 0xFFF))
    if 0xE0 <= b0 <= 0xEF and b1 is not None:
        lo = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6)
        return _range_blocked(lo, lo | 0x3F)
    return False

def _bytes_blocked(raw: bytes) -> bool:
    n, i = len(raw), 0
    while i < n:
        b0 = raw[i]
        if b0 < 0xC2 or b0 > 0xF4:
            i += 1
            continue
        need = 2 if b0 <= 0xDF else (3 if b0 <= 0xEF else 4)
        lo1 = 0xA0 if b0 == 0xE0 else (0x90 if b0 == 0xF0 else 0x80)
        hi1 = 0x9F if b0 == 0xED else (0x8F if b0 == 0xF4 else 0xBF)
        got = 1
        if i + 1 < n and lo1 <= raw[i + 1] <= hi1:
            got = 2
            while got < need and i + got < n and 0x80 <= raw[i + got] <= 0xBF:
                got += 1
        if got == need and need >= 3:
            cp = (b0 & (0x0F if need == 3 else 0x07)) << (6 * (need - 1))
            for k in range(1, need):
                cp |= (raw[i + k] & 0x3F) << (6 * (need - 1 - k))
            if _range_blocked(cp, cp):
                return True
        elif got < need and need >= 3 and _is_blocked_prefix(b0, raw[i + 1] if got >= 2 else None, raw[i + 2] if got >= 3 else None):
            return True
        i += got
    return False

def _has_byte_level(node: Any) -> bool:
    if isinstance(node, list):
        return any(_has_byte_level(x) for x in node)
    return isinstance(node, dict) and (node.get("type") == "ByteLevel" or any(_has_byte_level(node.get(k)) for k in ("decoders", "decoder", "pretokenizers", "pre_tokenizer")))

def _tokenizer_meta(tok: Any) -> tuple[bool, set[int]]:
    be = getattr(tok, "backend_tokenizer", None) or getattr(tok, "_tokenizer", None)
    byte_level = isinstance(getattr(tok, "byte_decoder", None), dict)
    if not byte_level and be is not None and hasattr(be, "to_str"):
        try:
            cfg = json.loads(be.to_str())
            byte_level = _has_byte_level(cfg.get("decoder")) or _has_byte_level(cfg.get("pre_tokenizer"))
        except (TypeError, ValueError):
            pass
    added = getattr(tok, "added_tokens_decoder", None)
    if not isinstance(added, dict) and be is not None and hasattr(be, "get_added_tokens_decoder"):
        try:
            added = be.get_added_tokens_decoder()
        except Exception:
            added = None
    return byte_level, set(getattr(tok, "all_special_ids", ()) or ()) | (set(added) if isinstance(added, dict) else set())

def build_script_mask_cpu(tokenizer: Any, vocab_size: int | None = None) -> torch.Tensor:
    """Build and cache the 1D CPU bool mask of blocked token IDs for ``tokenizer``."""
    vocab = tokenizer.get_vocab()
    size = vocab_size if vocab_size is not None else max(max(vocab.values(), default=-1) + 1, len(tokenizer) if hasattr(tokenizer, "__len__") else 0)
    try:
        if (cached := _MASK_CACHE.get(tokenizer)) is not None and size in cached:
            return cached[size]
    except TypeError:
        pass
    mask = torch.zeros(size, dtype=torch.bool)
    byte_level, skip = _tokenizer_meta(tokenizer)
    enc = tokenizer if hasattr(tokenizer, "decode_single_token_bytes") else getattr(tokenizer, "encoding", None)
    enc = enc if hasattr(enc, "decode_single_token_bytes") else None
    bdec = bd if isinstance(bd := getattr(tokenizer, "byte_decoder", None), dict) else _UNICODE_TO_BYTES
    tekken = getattr(tokenizer, "tokenizer", None) if getattr(tokenizer, "is_tekken", False) is True else None
    # Tekken: several byte tokens share one replacement-character string in get_vocab(), so go by id
    for tok_str, tid in ((None, i) for i in range(size)) if tekken is not None else vocab.items():
        if tid < 0 or tid >= size or tid in skip:
            continue
        if tekken is not None:
            if tid >= tekken.n_words:
                break
            from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
            raw = tekken.id_to_byte_piece(tid, SpecialTokenPolicy.KEEP)
        elif enc is not None:
            try:
                raw = enc.decode_single_token_bytes(tid)
            except KeyError:
                continue
        elif byte_level:
            raw = bytes(bdec[c] for c in tok_str) if all(c in bdec for c in tok_str) else tok_str.encode("utf-8")
        else:
            raw = bytes([int(m.group(1), 16)]) if (m := _BYTE_FALLBACK_RE.match(tok_str)) else tok_str.encode("utf-8")
        if _bytes_blocked(raw):
            mask[tid] = True
    try:
        _MASK_CACHE.setdefault(tokenizer, {})[size] = mask
    except TypeError:
        pass
    return mask

class ScriptGuardState(LogitsProcessor):
    """Model Runner V2 logits processor for per-request Latin script masking."""
    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState, *, tokenizer: Any = None) -> None:
        self.vllm_config, self.max_num_reqs, self.vocab_size = vllm_config, req_states.max_num_reqs, req_states.vocab_size
        dev = torch.device(req_states.device)
        self.device = torch.device("cuda", torch.cuda.current_device()) if dev.type == "cuda" and dev.index is None else dev
        self._tokenizer = tokenizer
        self.active_np = np.zeros(self.max_num_reqs, dtype=bool)
        self._n_active, self._active_dev, self._dirty = 0, None, False
        self._mask_dev: dict[tuple[int, torch.device], torch.Tensor] = {}
        if os.environ.get(ENV_NAME, "").strip().lower() in _ON_WORDS:
            self._get_mask(self.vocab_size, self.device)  # about 3 s for a large vocabulary: at start-up, not in the first request

    def _get_mask(self, vocab_size: int, device: torch.device) -> torch.Tensor:
        if (mask := self._mask_dev.get((vocab_size, device))) is not None:
            return mask
        if self._tokenizer is None:
            mc = getattr(self.vllm_config, "model_config", None)
            if mc is not None and not getattr(mc, "skip_tokenizer_init", False) and getattr(mc, "tokenizer", None) is not None:
                from vllm.tokenizers import cached_tokenizer_from_config
                self._tokenizer = cached_tokenizer_from_config(model_config=mc)
        if self._tokenizer is None:
            raise VLLMValidationError(f"{SCRIPT_ARG_NAME}='latin' requires an initialized tokenizer.", parameter="vllm_xargs")
        cpu_mask = build_script_mask_cpu(self._tokenizer, vocab_size=vocab_size)
        self._mask_dev[(vocab_size, device)] = cpu_mask if device.type == "cpu" else async_tensor_h2d(cpu_mask, device=device)
        return self._mask_dev[(vocab_size, device)]

    def _sync_active(self, device: torch.device) -> torch.Tensor:
        if self._active_dev is None or self._active_dev.device != device:
            self._active_dev = torch.zeros(self.max_num_reqs, dtype=torch.bool, device=device)
        self._active_dev.copy_(torch.from_numpy(self.active_np)) if device.type == "cpu" else async_tensor_h2d(self.active_np, out=self._active_dev)
        self._dirty = False
        return self._active_dev

    def add_request(self, req_idx: int, sampling_params: "SamplingParams") -> bool:
        active = resolve_script_guard(sampling_params) is not None and not _has_output_restriction(sampling_params)
        if active:
            self._get_mask(self.vocab_size, self.device)
        if active != bool(self.active_np[req_idx]):
            self.active_np[req_idx] = active
            self._n_active += 1 if active else -1
            self._dirty = True
        return active

    def apply_staged_writes(self) -> None:
        if self._dirty and self._n_active > 0:
            self._sync_active(self.device)

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if self._n_active == 0 or logits.numel() == 0 or not np.any(batch_active := self.active_np[ctx.idx_mapping_np]):
            return logits
        mask = self._get_mask(int(logits.shape[1]), logits.device)
        if bool(np.all(batch_active)):
            logits.masked_fill_(mask, float("-inf"))
            return logits
        active_dev = self._sync_active(logits.device) if (self._dirty or self._active_dev is None or self._active_dev.device != logits.device) else self._active_dev
        logits.masked_fill_(active_dev[ctx.expanded_idx_mapping].unsqueeze(1) & mask, float("-inf"))
        return logits
