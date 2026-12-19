# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU unit tests for the opt-in hybrid Rust tokenizer shim."""

from __future__ import annotations

import concurrent.futures
import copy
import pickle
import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer

import vllm.envs as vllm_envs
import vllm.merlin.envs as merlin_envs
from vllm.merlin.rust_tokenizer import (
    _DecodeStreamV1Compat,
    _EncodingV1,
    _TokenizerV1Shim,
    _apply_truncation,
    _tls_state,
    is_rust_tokenizer,
)


@pytest.fixture(autouse=True)
def _reset_tls_state():
    def _reset() -> None:
        st = _tls_state()
        st.encode_special_tokens = False
        st.padding = None
        st.truncation = None
        st.force_orig = False
        st.want_special_mask = False

    _reset()
    yield
    _reset()


def _has_native() -> bool:
    try:
        from vllm import _rust_merlin_tokenizer  # noqa: F401
    except ImportError:
        return False
    return True


def _make_tiny_byte_level_tokenizer() -> Tokenizer:
    alphabet = sorted(ByteLevelPreTokenizer.alphabet())
    vocab = {tok: idx for idx, tok in enumerate(alphabet)}
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    tok.add_special_tokens(
        [
            AddedToken("<|im_start|>", special=True, normalized=False),
            AddedToken("<|im_end|>", special=True, normalized=False),
        ]
    )
    tok.add_tokens([AddedToken("<|fim_prefix|>", special=False, normalized=False)])
    return tok


def test_env_default_off_and_ignored():
    assert vllm_envs.VLLM_MERLIN_RUST_TOKENIZER is False
    assert "VLLM_MERLIN_RUST_TOKENIZER" in merlin_envs.MERLIN_IGNORED


def test_apply_truncation_left_and_right():
    ids = [10, 20, 30, 40, 50]
    assert _apply_truncation(ids, None) == ids
    assert _apply_truncation(ids, {"max_length": 10, "direction": "right"}) == ids
    assert _apply_truncation(ids, {"max_length": 3, "direction": "right"}) == [10, 20, 30]
    assert _apply_truncation(ids, {"max_length": 3, "direction": "Left"}) == [30, 40, 50]
    assert _apply_truncation(ids, {"max_length": 0, "direction": "left"}) == []


@pytest.mark.skipif(
    not _has_native(), reason="vllm._rust_merlin_tokenizer native extension not built"
)
class TestHybridRustTokenizerShim:
    def test_encode_decode_parity_and_special_tokens(self):
        orig = _make_tiny_byte_level_tokenizer()
        shim = _TokenizerV1Shim(orig)

        samples = [
            "",
            "Hello, world!",
            "Cafe\u0301 中文测试 🚀",
            "<|im_start|>user\nhi<|im_end|>",
            "<|fim_prefix|>x<|im_end|>",
        ]
        for esc in (False, True):
            orig.encode_special_tokens = esc
            shim.encode_special_tokens = esc
            for add_sp in (False, True):
                for s in samples:
                    e_orig = orig.encode(s, add_special_tokens=add_sp)
                    e_shim = shim.encode(s, add_special_tokens=add_sp)
                    assert isinstance(e_shim, _EncodingV1)
                    assert e_shim.ids == e_orig.ids
                    assert e_shim.special_tokens_mask == e_orig.special_tokens_mask
                    assert e_shim.tokens == e_orig.tokens
                    assert e_shim.attention_mask == e_orig.attention_mask
                    assert e_shim.type_ids == e_orig.type_ids
                    assert e_shim.n_sequences == 1

                b_orig = orig.encode_batch(samples, add_special_tokens=add_sp)
                b_shim = shim.encode_batch(samples, add_special_tokens=add_sp)
                for eo, es in zip(b_orig, b_shim):
                    assert isinstance(es, _EncodingV1)
                    assert es.ids == eo.ids
                    assert es.special_tokens_mask == eo.special_tokens_mask

        ids = orig.encode(samples[2] + samples[3], add_special_tokens=False).ids
        for skip in (False, True):
            assert shim.decode(ids, skip_special_tokens=skip) == orig.decode(
                ids, skip_special_tokens=skip
            )
        assert shim.decode_batch([ids, ids], skip_special_tokens=True) == (
            orig.decode_batch([ids, ids], skip_special_tokens=True)
        )

    def test_truncation_runs_on_fast_path(self):
        orig = _make_tiny_byte_level_tokenizer()
        shim = _TokenizerV1Shim(orig)
        text = "abcdefghijklmnopqrstuvwxyz0123456789"

        for direction in ("left", "right"):
            orig.enable_truncation(max_length=10, direction=direction, stride=0)
            shim.enable_truncation(max_length=10, direction=direction, stride=0)
            eo = orig.encode(text, add_special_tokens=False)
            es = shim.encode(text, add_special_tokens=False)
            assert isinstance(es, _EncodingV1)
            assert es.ids == eo.ids
            assert len(es.ids) == 10

        shim.no_truncation()
        orig.no_truncation()

    def test_offset_mapping_delegates_to_orig(self):
        orig = _make_tiny_byte_level_tokenizer()
        shim = _TokenizerV1Shim(orig)
        text = "Hello <|im_end|> world"

        eo = orig.encode(text, add_special_tokens=False)
        st = _tls_state()
        st.force_orig = True
        try:
            es = shim.encode(text, add_special_tokens=False)
        finally:
            st.force_orig = False
        assert not isinstance(es, _EncodingV1)
        assert es.ids == eo.ids
        assert es.offsets == eo.offsets

    def test_decode_stream_multibyte_utf8(self):
        orig = _make_tiny_byte_level_tokenizer()
        shim = _TokenizerV1Shim(orig)
        text = "Hello 中文 🚀 <|im_end|> tail"
        ids = orig.encode(text, add_special_tokens=False).ids

        stream = _DecodeStreamV1Compat(ids=ids[:3], skip_special_tokens=True)
        chunks = []
        for tid in ids[3:]:
            out = stream.step(shim, tid)
            if out:
                chunks.append(out)
        assert "".join(chunks) == "lo 中文 🚀  tail"

    def test_mutations_recompile_and_refresh_vocab(self):
        orig = _make_tiny_byte_level_tokenizer()
        shim = _TokenizerV1Shim(orig)
        base_size = shim.get_vocab_size(True)

        shim.add_special_tokens([AddedToken("<|new_special|>", special=True)])
        assert shim.get_vocab_size(True) == base_size + 1
        new_id = shim.token_to_id("<|new_special|>")
        assert new_id is not None
        enc = shim.encode("a<|new_special|>b", add_special_tokens=False)
        assert new_id in enc.ids
        assert enc.special_tokens_mask == [0] * len(enc.ids)

    def test_copy_deepcopy_pickle_and_thread_pool_bypass(self):
        orig = _make_tiny_byte_level_tokenizer()
        shim = _TokenizerV1Shim(orig)

        assert copy.copy(shim) is shim
        assert copy.deepcopy(shim) is shim
        restored = pickle.loads(pickle.dumps(shim))
        assert isinstance(restored, _TokenizerV1Shim)
        assert restored.encode("hello", add_special_tokens=False).ids == shim.encode(
            "hello", add_special_tokens=False
        ).ids

        class _FakeTok:
            def __init__(self, backend):
                self._tokenizer = backend

        assert is_rust_tokenizer(_FakeTok(shim)) is True
        assert is_rust_tokenizer(_FakeTok(orig)) is False

    def test_concurrent_thread_local_isolation(self):
        orig = _make_tiny_byte_level_tokenizer()
        shim = _TokenizerV1Shim(orig)
        text = "abc<|im_start|>def<|im_end|>ghi"

        orig.encode_special_tokens = False
        expected_normal = orig.encode(text, add_special_tokens=False).ids
        orig.encode_special_tokens = True
        expected_escaped = orig.encode(text, add_special_tokens=False).ids
        assert expected_normal != expected_escaped

        def worker(i: int) -> bool:
            esc = (i % 2) == 1
            shim.encode_special_tokens = esc
            if i % 3 == 0:
                shim.enable_truncation(max_length=5, direction="left")
            else:
                shim.no_truncation()
            got = shim.encode(text, add_special_tokens=False).ids
            exp = expected_escaped if esc else expected_normal
            if i % 3 == 0:
                exp = exp[-5:]
            return got == exp

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(worker, range(64)))
        assert all(results)
