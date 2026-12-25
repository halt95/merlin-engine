# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for NemoChonk ADAPTIVE_MTP=1 + host-RAM KV tier admission."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_TOOLS_MERLIN = str(Path(__file__).resolve().parents[2] / "tools" / "merlin")
if _TOOLS_MERLIN not in sys.path:
    sys.path.insert(0, _TOOLS_MERLIN)

import nemochonk_lane  # noqa: E402
from vllm.config.vllm import _NEMOCHONK_RECOVERSSM_ARCHS  # noqa: E402
from vllm.merlin import kv_host_tier  # noqa: E402

ARCH = next(iter(_NEMOCHONK_RECOVERSSM_ARCHS))


def _make_cfg(
    *,
    tp: int = 2,
    pp: int = 2,
    dcp: int = 2,
    part: str = "20,20",
    spec: str | None = "default",
    max_seqs: int = 8,
    use_replay: bool = True,
    kv_bytes: int = 5_304_499_200,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", part)
    if spec == "default":
        sc = types.SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            num_speculative_tokens_per_batch_size=None,
            use_heterogeneous_vocab=False,
            draft_vocab_size=None,
            kv_cache_dtype="fp8_ds_mla",
            draft_tensor_parallel_size=None,
            draft_decode_context_parallel_size=None,
        )
    elif spec == "adaptive":
        sc = types.SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            num_speculative_tokens_per_batch_size=[(1, 2, 3), (3, max_seqs, 2)],
            use_heterogeneous_vocab=False,
            draft_vocab_size=None,
            kv_cache_dtype="fp8_ds_mla",
            draft_tensor_parallel_size=None,
            draft_decode_context_parallel_size=None,
        )
    elif spec == "bad_sched":
        sc = types.SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            num_speculative_tokens_per_batch_size=[(1, 2, 3), (3, max_seqs, 1)],
            use_heterogeneous_vocab=False,
            draft_vocab_size=None,
            kv_cache_dtype="fp8_ds_mla",
            draft_tensor_parallel_size=None,
            draft_decode_context_parallel_size=None,
        )
    elif spec == "bad_k":
        sc = types.SimpleNamespace(
            method="mtp",
            num_speculative_tokens=2,
            num_speculative_tokens_per_batch_size=None,
            use_heterogeneous_vocab=False,
            draft_vocab_size=None,
            kv_cache_dtype="fp8_ds_mla",
            draft_tensor_parallel_size=None,
            draft_decode_context_parallel_size=None,
        )
    elif spec == "reduced_vocab":
        sc = types.SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            num_speculative_tokens_per_batch_size=None,
            use_heterogeneous_vocab=True,
            draft_vocab_size=32000,
            kv_cache_dtype="fp8_ds_mla",
            draft_tensor_parallel_size=None,
            draft_decode_context_parallel_size=None,
        )
    elif spec == "bad_kv_dtype":
        sc = types.SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            num_speculative_tokens_per_batch_size=None,
            use_heterogeneous_vocab=False,
            draft_vocab_size=None,
            kv_cache_dtype="bfloat16",
            draft_tensor_parallel_size=None,
            draft_decode_context_parallel_size=None,
        )
    else:
        sc = None
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(architecture=ARCH),
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=1,
            prefill_context_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=True,
        ),
        speculative_config=sc,
        scheduler_config=types.SimpleNamespace(max_num_seqs=max_seqs),
        cache_config=types.SimpleNamespace(
            use_replayssm=use_replay,
            kv_cache_memory_bytes=kv_bytes,
        ),
    )


@pytest.mark.parametrize("part", ["20,20", "21,19"])
def test_fixed_k3_admitted_tp2_pp2_dcp2(monkeypatch, part):
    cfg = _make_cfg(part=part, spec="default", monkeypatch=monkeypatch)
    assert kv_host_tier.nemochonk_tier_refusal(cfg) is None


@pytest.mark.parametrize("part", ["20,20", "21,19"])
def test_adaptive_mtp_admitted_tp2_pp2_dcp2(monkeypatch, part):
    cfg = _make_cfg(part=part, spec="adaptive", monkeypatch=monkeypatch)
    assert kv_host_tier.nemochonk_tier_refusal(cfg) is None


@pytest.mark.parametrize("spec", ["bad_sched", "bad_k", None, "reduced_vocab", "bad_kv_dtype"])
def test_invalid_spec_refused(monkeypatch, spec):
    cfg = _make_cfg(spec=spec, monkeypatch=monkeypatch)
    assert kv_host_tier.nemochonk_tier_refusal(cfg) is not None


def test_lane_kv_tier_spec_refusal():
    fixed = {"method": "mtp", "num_speculative_tokens": 3, "kv_cache_dtype": "fp8_ds_mla"}
    adaptive = {**fixed, "num_speculative_tokens_per_batch_size": [[1, 2, 3], [3, 8, 2]]}
    bad_sched = {**fixed, "num_speculative_tokens_per_batch_size": [[1, 2, 3], [3, 8, 1]]}
    bad_k = {**fixed, "num_speculative_tokens": 2}
    assert nemochonk_lane.kv_tier_spec_refusal(fixed, max_num_seqs=8) is None
    assert nemochonk_lane.kv_tier_spec_refusal(adaptive, max_num_seqs=8) is None
    assert nemochonk_lane.kv_tier_spec_refusal(bad_sched, max_num_seqs=8) is not None
    assert nemochonk_lane.kv_tier_spec_refusal(bad_k, max_num_seqs=8) is not None
