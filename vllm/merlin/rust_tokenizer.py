# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in hybrid Rust tokenizer shim for ``transformers`` v5 fast tokenizers.

When ``VLLM_MERLIN_RUST_TOKENIZER=1`` is set, this patches
``TokenizersBackend.from_pretrained`` so:
- Normal ``encode`` / ``encode_batch`` (including ``stride == 0`` left/right
  truncation and ``return_special_tokens_mask=True``) run on ``fastokens``
  (PCRE2 JIT) inside ``vllm._rust_merlin_tokenizer``, releasing the GIL.
- ``encode_special_tokens=True``, ``decode``, ``decode_batch``, vocabulary
  lookups, and streaming ``DecodeStream`` run on Rust ``tokenizers`` v1.0.0
  (with ``set_max_threads(1)`` to avoid rayon oversubscription under
  concurrent serving).
- Unsupported options (``return_offsets_mapping=True``,
  ``return_overflowing_tokens=True``, ``padding``, sequence pairs,
  ``is_pretokenized=True``, ``stride > 0``, ``return_tensors``), ``.model`` /
  ``.pre_tokenizer`` inspection, and mutations transparently use the underlying
  ``tokenizers 0.23.x`` object (recompiling the Rust backend after
  ``add_tokens`` / ``add_special_tokens``).
- Mutable flags (``padding``, ``truncation``, ``encode_special_tokens``) are
  stored in ``threading.local()``, so ``maybe_make_thread_pool`` can skip
  deep-copying and share one immutable Rust tokenizer across all threads.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

_logger = logging.getLogger(__name__)

_patched = False
_orig_decode_stream: Any = None
_orig_encode_plus: Any = None
_tls = threading.local()


def _tls_state() -> threading.local:
    if not hasattr(_tls, "initialized"):
        _tls.encode_special_tokens = False
        _tls.padding = None
        _tls.truncation = None
        _tls.force_orig = False
        _tls.initialized = True
    return _tls


def _apply_truncation(ids: list[int], trunc: dict[str, Any] | None) -> list[int]:
    if trunc is None:
        return ids
    max_length = trunc.get("max_length")
    if max_length is None or len(ids) <= max_length:
        return ids
    direction = str(trunc.get("direction", "right")).lower()
    if direction == "left":
        return ids[-max_length:] if max_length > 0 else []
    return ids[:max_length]


def _post_processor_adds_specials(raw_json: str) -> bool:
    """True when `tokenizer.json` has a post-processor that may insert special tokens."""
    try:
        pp = json.loads(raw_json).get("post_processor")
    except (ValueError, AttributeError):
        return True
    if pp is None:
        return False
    if isinstance(pp, dict) and pp.get("type") == "ByteLevel":
        return False
    return True


class _EncodingV1:
    """Minimal ``tokenizers.Encoding``-compatible wrapper for ``transformers`` v5."""

    __slots__ = (
        "_ids",
        "_tok",
        "_type_ids",
        "_attention_mask",
        "_special_tokens_mask",
        "_tokens",
    )

    def __init__(self, ids: list[int], tok: Any) -> None:
        self._ids = ids
        self._tok = tok
        self._type_ids: list[int] | None = None
        self._attention_mask: list[int] | None = None
        self._special_tokens_mask: list[int] | None = None
        self._tokens: list[str] | None = None

    @property
    def ids(self) -> list[int]:
        return self._ids

    @property
    def type_ids(self) -> list[int]:
        if self._type_ids is None:
            self._type_ids = [0] * len(self._ids)
        return self._type_ids

    @property
    def attention_mask(self) -> list[int]:
        if self._attention_mask is None:
            self._attention_mask = [1] * len(self._ids)
        return self._attention_mask

    @property
    def special_tokens_mask(self) -> list[int]:
        # In `tokenizers`, `special_tokens_mask` marks ONLY tokens inserted by
        # the post-processor (not added/special tokens present in input text).
        # Encodings that reach `_EncodingV1` have no post-processor-inserted
        # specials, so every position is 0.
        if self._special_tokens_mask is None:
            self._special_tokens_mask = [0] * len(self._ids)
        return self._special_tokens_mask

    @property
    def tokens(self) -> list[str]:
        if self._tokens is None:
            id_to_token = self._tok.id_to_token
            self._tokens = [id_to_token(i) or "" for i in self._ids]
        return self._tokens

    @property
    def overflowing(self) -> list[Any]:
        return []

    @property
    def n_sequences(self) -> int:
        return 1

    @property
    def sequence_ids(self) -> list[int]:
        return [0] * len(self._ids)

    @property
    def offsets(self) -> list[tuple[int, int]]:
        raise NotImplementedError("EncodingV1 does not track character offsets")

    def __len__(self) -> int:
        return len(self._ids)


class _DecodeStreamV1Compat:
    """Drop-in ``tokenizers.decoders.DecodeStream`` wrapper.

    Routes calls with a ``_TokenizerV1Shim`` to ``DecodeStreamV1`` (Rust v1
    bound stream) and falls back to the original ``tokenizers 0.23.x`` stream
    for everything else.
    """

    def __init__(self, ids: list[int] | None = None, skip_special_tokens: bool = True):
        self._prompt_ids = list(ids) if ids is not None else None
        self._skip_special_tokens = skip_special_tokens
        self._impl: Any = None
        self._is_v1: bool | None = None

    def step(self, tokenizer: Any, token_id: int) -> str | None:
        if self._impl is None:
            if isinstance(tokenizer, _TokenizerV1Shim):
                self._impl = tokenizer._v1.decode_stream(
                    prompt_ids=self._prompt_ids,
                    skip_special_tokens=self._skip_special_tokens,
                )
                self._is_v1 = True
            else:
                self._impl = _orig_decode_stream(
                    ids=self._prompt_ids,
                    skip_special_tokens=self._skip_special_tokens,
                )
                self._is_v1 = False
        if self._is_v1:
            return self._impl.step(token_id)
        return self._impl.step(tokenizer, token_id)


def _import_native() -> Any:
    try:
        from vllm import _rust_merlin_tokenizer
    except ImportError as e:
        raise ImportError(
            "VLLM_MERLIN_RUST_TOKENIZER=1 requires the native extension "
            "'vllm._rust_merlin_tokenizer' to be built."
        ) from e
    return _rust_merlin_tokenizer


class _TokenizerV1Shim:
    """Thread-safe proxy pairing hybrid Rust backend with ``0.23.x`` fallback."""

    def __init__(self, orig_tokenizer: Any, v1_tokenizer: Any | None = None) -> None:
        native = _import_native()
        self._orig = orig_tokenizer
        self._lock = threading.Lock()
        raw_json = orig_tokenizer.to_str()
        self._post_adds_specials = _post_processor_adds_specials(raw_json)
        if v1_tokenizer is None:
            v1_tokenizer = native.CompiledTokenizerV1.from_str(raw_json)
        self._v1 = v1_tokenizer
        self._is_tokenizers_v1_shim = True
        self.backend_name = v1_tokenizer.backend_name()
        _logger.info(
            "merlin rust tokenizer shim active: backend=%s", self.backend_name
        )

    def _recompile_v1(self) -> None:
        native = _import_native()
        with self._lock:
            raw_json = self._orig.to_str()
            self._post_adds_specials = _post_processor_adds_specials(raw_json)
            self._v1 = native.CompiledTokenizerV1.from_str(raw_json)
            self.backend_name = self._v1.backend_name()

    # -- Thread-local mutable config flags used by transformers v5 ---------

    @property
    def encode_special_tokens(self) -> bool:
        return _tls_state().encode_special_tokens

    @encode_special_tokens.setter
    def encode_special_tokens(self, value: bool) -> None:
        _tls_state().encode_special_tokens = bool(value)

    @property
    def padding(self) -> Any:
        return _tls_state().padding

    @padding.setter
    def padding(self, value: Any) -> None:
        _tls_state().padding = value

    @property
    def truncation(self) -> Any:
        return _tls_state().truncation

    @truncation.setter
    def truncation(self, value: Any) -> None:
        _tls_state().truncation = value

    def enable_padding(self, **kwargs: Any) -> None:
        _tls_state().padding = kwargs

    def no_padding(self) -> None:
        _tls_state().padding = None

    def enable_truncation(self, max_length: int, **kwargs: Any) -> None:
        _tls_state().truncation = {"max_length": max_length, **kwargs}

    def no_truncation(self) -> None:
        _tls_state().truncation = None

    # -- Fast paths routed to immutable lock-free Rust backend -------------

    @staticmethod
    def _trunc_supported(trunc: dict[str, Any] | None) -> bool:
        if trunc is None:
            return True
        if trunc.get("stride", 0):
            return False
        direction = str(trunc.get("direction", "right")).lower()
        return direction in ("left", "right")

    def _can_use_v1(self, inputs: Any, is_pretokenized: bool) -> bool:
        st = _tls_state()
        if (
            st.force_orig
            or is_pretokenized
            or st.padding is not None
            or not self._trunc_supported(st.truncation)
        ):
            return False
        return all(isinstance(x, str) for x in inputs)

    def encode(
        self,
        sequence: Any,
        pair: Any = None,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> Any:
        st = _tls_state()
        if (
            pair is None
            and isinstance(sequence, str)
            and not is_pretokenized
            and not st.force_orig
            and st.padding is None
            and self._trunc_supported(st.truncation)
            and not (add_special_tokens and self._post_adds_specials and getattr(st, "want_special_mask", False))
        ):
            ids = self._v1.encode_ids(
                sequence,
                add_special_tokens=add_special_tokens,
                encode_special_tokens=st.encode_special_tokens,
            )
            ids = _apply_truncation(ids, st.truncation)
            return _EncodingV1(ids, self._v1)
        with self._lock:
            self._sync_orig_state(st)
            return self._orig.encode(
                sequence,
                pair=pair,
                is_pretokenized=is_pretokenized,
                add_special_tokens=add_special_tokens,
            )

    def encode_batch(
        self,
        input: list[Any],
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
    ) -> list[Any]:
        st = _tls_state()
        if self._can_use_v1(input, is_pretokenized) and not (
            add_special_tokens
            and self._post_adds_specials
            and getattr(st, "want_special_mask", False)
        ):
            v1 = self._v1
            trunc = st.truncation
            if len(input) == 1:
                ids = v1.encode_ids(
                    input[0],
                    add_special_tokens=add_special_tokens,
                    encode_special_tokens=st.encode_special_tokens,
                )
                return [_EncodingV1(_apply_truncation(ids, trunc), v1)]
            batch_ids = v1.encode_batch_ids(
                input,
                add_special_tokens=add_special_tokens,
                encode_special_tokens=st.encode_special_tokens,
            )
            return [
                _EncodingV1(_apply_truncation(ids, trunc), v1)
                for ids in batch_ids
            ]
        with self._lock:
            self._sync_orig_state(st)
            return self._orig.encode_batch(
                input,
                is_pretokenized=is_pretokenized,
                add_special_tokens=add_special_tokens,
            )

    def _sync_orig_state(self, st: threading.local) -> None:
        self._orig.encode_special_tokens = st.encode_special_tokens
        if st.padding is None:
            self._orig.no_padding()
        else:
            self._orig.enable_padding(**st.padding)
        if st.truncation is None:
            self._orig.no_truncation()
        else:
            self._orig.enable_truncation(**st.truncation)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._v1.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(
        self, sequences: list[list[int]], skip_special_tokens: bool = True
    ) -> list[str]:
        return self._v1.decode_batch(sequences, skip_special_tokens=skip_special_tokens)

    def id_to_token(self, id: int) -> str | None:
        return self._v1.id_to_token(id)

    def token_to_id(self, token: str) -> int | None:
        return self._v1.token_to_id(token)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self._v1.vocab_size(with_added_tokens)

    # -- Mutations recompile Rust backend & refresh special IDs ------------

    def add_tokens(self, tokens: list[Any]) -> int:
        with self._lock:
            added = self._orig.add_tokens(tokens)
        if added:
            self._recompile_v1()
        return added

    def add_special_tokens(self, tokens: list[Any]) -> int:
        with self._lock:
            added = self._orig.add_special_tokens(tokens)
        if added:
            self._recompile_v1()
        return added

    # -- Copy / pickle share immutable Rust backend ------------------------

    def __copy__(self) -> _TokenizerV1Shim:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _TokenizerV1Shim:
        memo[id(self)] = self
        return self

    def __getstate__(self) -> Any:
        return self._orig

    def __setstate__(self, state: Any) -> None:
        self.__init__(state)

    # -- Delegate everything else (model, normalizer, vocab, etc.) ---------

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


def is_rust_tokenizer(tokenizer: Any) -> bool:
    return isinstance(getattr(tokenizer, "_tokenizer", None), _TokenizerV1Shim)


def apply_rust_tokenizer_patch() -> None:
    global _patched, _orig_decode_stream, _orig_encode_plus
    if _patched:
        return

    native = _import_native()
    import tokenizers.decoders as _td
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    # Prevent rayon thread oversubscription when concurrent server threads
    # encode requests in parallel.
    native.set_max_threads(1)

    _orig_fp = TokenizersBackend.from_pretrained
    _orig_encode_plus = TokenizersBackend._encode_plus

    @classmethod
    def _patched_from_pretrained(cls, *args, **kwargs):
        tokenizer = _orig_fp.__func__(cls, *args, **kwargs)
        backend = getattr(tokenizer, "_tokenizer", None)
        if backend is not None and not isinstance(backend, _TokenizerV1Shim):
            tokenizer._tokenizer = _TokenizerV1Shim(backend)
        return tokenizer

    def _patched_encode_plus(self, *args, **kwargs):
        # `return_special_tokens_mask` and `stride == 0` truncation are handled
        # directly on the fast path; only offsets, overflowing tokens, and
        # tensor outputs need the underlying `0.23.x` backend.
        need_orig = bool(
            kwargs.get("return_offsets_mapping")
            or kwargs.get("return_overflowing_tokens")
            or kwargs.get("return_tensors") is not None
        )
        st = _tls_state()
        prev_force = st.force_orig
        prev_mask = getattr(st, "want_special_mask", False)
        if need_orig:
            st.force_orig = True
        st.want_special_mask = bool(kwargs.get("return_special_tokens_mask"))
        try:
            return _orig_encode_plus(self, *args, **kwargs)
        finally:
            st.force_orig = prev_force
            st.want_special_mask = prev_mask

    TokenizersBackend.from_pretrained = _patched_from_pretrained
    TokenizersBackend._encode_plus = _patched_encode_plus

    _orig_decode_stream = _td.DecodeStream
    _td.DecodeStream = _DecodeStreamV1Compat

    _patched = True
