# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Muse Glimmer 1.5 optimization switches and argmax gating."""

from types import SimpleNamespace

import pytest

from vllm.merlin import envs as merlin_envs
from vllm.merlin.inkling2_argmax import (
    MUSE_TARGET_ARGMAX_ENV,
    _is_hy4_model,
    _is_inkling2_model,
    _is_muse_model,
    vocab_parallel_argmax_enabled,
)


def _make_runner(vocab_env: str | None, tp_size: int = 2):
    model = SimpleNamespace(vocab_parallel_argmax_env=vocab_env)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        model_config=SimpleNamespace(architectures=["MuseGlimmerForConditionalGeneration"]),
    )
    return SimpleNamespace(model=model, vllm_config=vllm_config)


def test_muse_switches_registered_and_default_off(monkeypatch):
    monkeypatch.delenv("MERLIN_MUSE_TARGET_ARGMAX", raising=False)
    monkeypatch.delenv("MERLIN_MUSE_FUSED_QKNORM_ROPE", raising=False)
    assert merlin_envs.MERLIN_ENV["MERLIN_MUSE_TARGET_ARGMAX"]() is False
    assert merlin_envs.MERLIN_ENV["MERLIN_MUSE_FUSED_QKNORM_ROPE"]() is False
    assert "MERLIN_MUSE_TARGET_ARGMAX" in merlin_envs.MERLIN_IGNORED
    assert "MERLIN_MUSE_FUSED_QKNORM_ROPE" in merlin_envs.MERLIN_IGNORED


def test_muse_switches_strict_validation(monkeypatch):
    monkeypatch.setenv("MERLIN_MUSE_TARGET_ARGMAX", "yes")
    with pytest.raises(ValueError):
        merlin_envs.MERLIN_ENV["MERLIN_MUSE_TARGET_ARGMAX"]()
    monkeypatch.setenv("MERLIN_MUSE_FUSED_QKNORM_ROPE", "2")
    with pytest.raises(ValueError):
        merlin_envs.MERLIN_ENV["MERLIN_MUSE_FUSED_QKNORM_ROPE"]()


def test_compile_factor_isolation(monkeypatch):
    monkeypatch.delenv("MERLIN_MUSE_FUSED_QKNORM_ROPE", raising=False)
    monkeypatch.delenv("MERLIN_MUSE_TARGET_ARGMAX", raising=False)
    factors_off: dict = {}
    merlin_envs.add_merlin_compile_factors(factors_off)
    assert "MERLIN_MUSE_FUSED_QKNORM_ROPE" not in factors_off
    assert "MERLIN_MUSE_TARGET_ARGMAX" not in factors_off

    monkeypatch.setenv("MERLIN_MUSE_FUSED_QKNORM_ROPE", "1")
    factors_on: dict = {}
    merlin_envs.add_merlin_compile_factors(factors_on)
    assert factors_on.get("MERLIN_MUSE_FUSED_QKNORM_ROPE") is True
    assert "MERLIN_MUSE_TARGET_ARGMAX" not in factors_on


def test_muse_vocab_parallel_argmax_gating(monkeypatch):
    runner_tp2 = _make_runner(MUSE_TARGET_ARGMAX_ENV, tp_size=2)
    runner_tp1 = _make_runner(MUSE_TARGET_ARGMAX_ENV, tp_size=1)
    assert _is_muse_model(runner_tp2) is True
    assert _is_hy4_model(runner_tp2) is False
    assert _is_inkling2_model(runner_tp2) is False

    monkeypatch.delenv("MERLIN_MUSE_TARGET_ARGMAX", raising=False)
    monkeypatch.delenv("MERLIN_HY4_TARGET_ARGMAX", raising=False)
    assert vocab_parallel_argmax_enabled(runner_tp2) is False

    monkeypatch.setenv("MERLIN_HY4_TARGET_ARGMAX", "1")
    assert vocab_parallel_argmax_enabled(runner_tp2) is False

    monkeypatch.delenv("MERLIN_HY4_TARGET_ARGMAX", raising=False)
    monkeypatch.setenv("MERLIN_MUSE_TARGET_ARGMAX", "1")
    assert vocab_parallel_argmax_enabled(runner_tp2) is True
    assert vocab_parallel_argmax_enabled(runner_tp1) is False


def test_muse_uniform_verify_env_registered_and_strict(monkeypatch):
    monkeypatch.delenv("MERLIN_MUSE_UNIFORM_VERIFY", raising=False)
    assert merlin_envs.MERLIN_ENV["MERLIN_MUSE_UNIFORM_VERIFY"]() is False
    assert "MERLIN_MUSE_UNIFORM_VERIFY" in merlin_envs.MERLIN_IGNORED
    monkeypatch.setenv("MERLIN_MUSE_UNIFORM_VERIFY", "true")
    with pytest.raises(ValueError):
        merlin_envs.MERLIN_ENV["MERLIN_MUSE_UNIFORM_VERIFY"]()
    monkeypatch.setenv("MERLIN_MUSE_UNIFORM_VERIFY", "1")
    assert merlin_envs.MERLIN_ENV["MERLIN_MUSE_UNIFORM_VERIFY"]() is True


def test_muse_uniform_verify_active_gating(monkeypatch):
    import vllm.envs as envs
    from vllm.v1 import qwen35_series

    def _cfg(arch: str):
        return SimpleNamespace(model_config=SimpleNamespace(architecture=arch))

    monkeypatch.setattr(qwen35_series, "_executes_on_sm86", lambda device=None: True)
    monkeypatch.setattr(qwen35_series, "_MUSE_UV_LOGGED", True)

    for arch in ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"):
        monkeypatch.setattr(envs, "MERLIN_MUSE_UNIFORM_VERIFY", False)
        assert qwen35_series.uniform_verify_active(_cfg(arch), device=0) is False

        monkeypatch.setattr(envs, "MERLIN_MUSE_UNIFORM_VERIFY", True)
        assert qwen35_series.uniform_verify_active(_cfg(arch), device=0) is True

    # Unrelated architecture stays False even with MERLIN_MUSE_UNIFORM_VERIFY=1.
    monkeypatch.setattr(envs, "MERLIN_MUSE_UNIFORM_VERIFY", True)
    assert qwen35_series.uniform_verify_active(_cfg("LlamaForCausalLM"), device=0) is False

    # Non-sm86 or unresolved device stays False.
    monkeypatch.setattr(qwen35_series, "_executes_on_sm86", lambda device=None: False)
    assert (
        qwen35_series.uniform_verify_active(
            _cfg("MuseGlimmerForConditionalGeneration"), device=0
        )
        is False
    )


def test_muse_glimmer_model_pp_aux_hidden_states_source():
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[2]
        / "vllm"
        / "model_executor"
        / "models"
        / "muse_glimmer.py"
    ).read_text()
    assert "class MuseGlimmerModel(nn.Module, EagleModelMixin):" in src
    assert "supports_aux_hidden_states_over_pp = True" in src
    assert "pack_local_aux_hidden_states(aux_hidden_states)" in src


def test_warmup_memory_resets_peak_stats():
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[2]
        / "vllm"
        / "merlin"
        / "warmup_memory.py"
    ).read_text()
    assert "record_transient_peak()" in src
    assert "reset_peak_memory_stats(" in src


def test_muse_fused_qkv_gate_switch_and_compile_factor(monkeypatch):
    monkeypatch.delenv("MERLIN_MUSE_FUSED_QKV_GATE", raising=False)
    assert merlin_envs.MERLIN_ENV["MERLIN_MUSE_FUSED_QKV_GATE"]() is False
    assert "MERLIN_MUSE_FUSED_QKV_GATE" in merlin_envs.MERLIN_IGNORED
    factors_off: dict = {}
    merlin_envs.add_merlin_compile_factors(factors_off)
    assert "MERLIN_MUSE_FUSED_QKV_GATE" not in factors_off

    monkeypatch.setenv("MERLIN_MUSE_FUSED_QKV_GATE", "invalid")
    with pytest.raises(ValueError):
        merlin_envs.MERLIN_ENV["MERLIN_MUSE_FUSED_QKV_GATE"]()

    monkeypatch.setenv("MERLIN_MUSE_FUSED_QKV_GATE", "1")
    assert merlin_envs.MERLIN_ENV["MERLIN_MUSE_FUSED_QKV_GATE"]() is True
    factors_on: dict = {}
    merlin_envs.add_merlin_compile_factors(factors_on)
    assert factors_on.get("MERLIN_MUSE_FUSED_QKV_GATE") is True


def test_muse_uniform_verify_flashinfer_wiring(monkeypatch):
    from pathlib import Path
    import vllm.envs as envs
    from vllm.v1 import qwen35_series

    def _cfg(arch: str):
        return SimpleNamespace(model_config=SimpleNamespace(architecture=arch))

    monkeypatch.setattr(qwen35_series, "_executes_on_sm86", lambda device=None: True)
    monkeypatch.setattr(qwen35_series, "_MUSE_UV_LOGGED", True)
    monkeypatch.setattr(envs, "MERLIN_MUSE_UNIFORM_VERIFY", True)
    assert (
        qwen35_series.muse_uniform_verify_active(
            _cfg("MuseGlimmerForConditionalGeneration"), device=0
        )
        is True
    )
    assert qwen35_series.muse_uniform_verify_active(_cfg("Qwen3_5ForCausalLM"), device=0) is False

    fi_src = (
        Path(__file__).resolve().parents[2]
        / "vllm"
        / "v1"
        / "attention"
        / "backends"
        / "flashinfer.py"
    ).read_text()
    assert "muse_uniform_verify_active" in fi_src
    assert "self._muse_uniform_verify = muse_uniform_verify_active(" in fi_src
    assert "self._qwen35_series or self._muse_uniform_verify" in fi_src


def test_muse_glimmer_pp_drops_residual_and_has_qkv_gate_mapping():
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[2]
        / "vllm"
        / "model_executor"
        / "models"
        / "muse_glimmer.py"
    ).read_text()
    assert '"qkv_gate_proj": ["q_proj", "k_proj", "v_proj", "gate_proj"]' in src
    assert 'make_empty_intermediate_tensors_factory(\n            ["hidden_states"], config.hidden_size' in src
    assert '"residual": residual,' not in src


def test_custom_ar_prefill_chunk_switch(monkeypatch):
    from pathlib import Path

    monkeypatch.delenv("MERLIN_CUSTOM_AR_PREFILL_CHUNK", raising=False)
    assert merlin_envs.MERLIN_ENV["MERLIN_CUSTOM_AR_PREFILL_CHUNK"]() is False
    assert "MERLIN_CUSTOM_AR_PREFILL_CHUNK" in merlin_envs.MERLIN_IGNORED
    monkeypatch.setenv("MERLIN_CUSTOM_AR_PREFILL_CHUNK", "yes")
    with pytest.raises(ValueError):
        merlin_envs.MERLIN_ENV["MERLIN_CUSTOM_AR_PREFILL_CHUNK"]()
    monkeypatch.setenv("MERLIN_CUSTOM_AR_PREFILL_CHUNK", "1")
    assert merlin_envs.MERLIN_ENV["MERLIN_CUSTOM_AR_PREFILL_CHUNK"]() is True
    car_src = (
        Path(__file__).resolve().parents[2]
        / "vllm"
        / "distributed"
        / "device_communicators"
        / "custom_all_reduce.py"
    ).read_text()
    assert "MERLIN_CUSTOM_AR_PREFILL_CHUNK" in car_src
    assert "self.world_size == 2 and self._prefill_chunk_ar" in car_src


def test_default_model_state_forwards_seq_lens_cpu_exact():
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[2]
        / "vllm"
        / "v1"
        / "worker"
        / "gpu"
        / "model_states"
        / "default.py"
    ).read_text()
    assert (
        "seq_lens_cpu_exact=None if for_capture else input_batch.seq_lens_cpu_exact,"
        in src
    )
