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
    assert '"qkv_gate_proj": ["q_proj", "k_proj", "v_proj", "output_gate_proj"]' in src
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


def test_wave4_muse_switches_registered_strict_default_off(monkeypatch):
    flags = [
        "MERLIN_MUSE_FUSED_SANDWICH_NORM",
        "MERLIN_MUSE_FUSED_GREEDY_VERIFY",
        "MERLIN_MUSE_SUFFIX_DRAFT",
        "MERLIN_MUSE_ADAPTIVE_W",
        "MERLIN_MUSE_FAST_VIDEO_RESIZE",
    ]
    for f in flags:
        monkeypatch.delenv(f, raising=False)
        assert merlin_envs.MERLIN_ENV[f]() is False, f
        assert f in merlin_envs.MERLIN_IGNORED, f
        monkeypatch.setenv(f, "invalid")
        with pytest.raises(ValueError):
            merlin_envs.MERLIN_ENV[f]()
        monkeypatch.setenv(f, "1")
        assert merlin_envs.MERLIN_ENV[f]() is True, f

    # Only MERLIN_MUSE_FUSED_SANDWICH_NORM should be an on-only compile factor.
    for f in flags:
        monkeypatch.delenv(f, raising=False)
    off_factors: dict = {}
    merlin_envs.add_merlin_compile_factors(off_factors)
    for f in flags:
        assert f not in off_factors

    for f in flags:
        monkeypatch.setenv(f, "1")
    on_factors: dict = {}
    merlin_envs.add_merlin_compile_factors(on_factors)
    assert on_factors.get("MERLIN_MUSE_FUSED_SANDWICH_NORM") is True
    for f in flags:
        if f != "MERLIN_MUSE_FUSED_SANDWICH_NORM":
            assert f not in on_factors


def test_muse_suffix_and_adaptive_w_gating(monkeypatch):
    from vllm.merlin import qwen4_adaptive_w, qwen4_suffix_draft

    def _make_cfg(model_type: str = "muse_glimmer", k: int = 15, pp: int = 1):
        spec = SimpleNamespace(
            method="dflash",
            num_speculative_tokens=k,
            num_speculative_tokens_per_batch_size=None,
            enable_adaptive_verification=False,
            rejection_sample_method="standard",
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["DFlash2DraftModel"])
            ),
        )
        return SimpleNamespace(
            speculative_config=spec,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type=model_type)
            ),
            scheduler_config=SimpleNamespace(async_scheduling=True, max_num_seqs=16),
            parallel_config=SimpleNamespace(
                data_parallel_size=1, pipeline_parallel_size=pp
            ),
            watermark_config=None,
        )

    # Default off: Muse is NOT activated even when Qwen4 suffix draft is default on.
    monkeypatch.delenv("MERLIN_MUSE_SUFFIX_DRAFT", raising=False)
    monkeypatch.delenv("MERLIN_MUSE_ADAPTIVE_W", raising=False)
    cfg_off = _make_cfg()
    qwen4_suffix_draft.apply_engine_width(cfg_off)
    assert qwen4_suffix_draft.active(cfg_off) is False
    assert qwen4_adaptive_w.widths(cfg_off) is None

    # Suffix only: active, allow_suffix=True, adaptive=None.
    monkeypatch.setenv("MERLIN_MUSE_SUFFIX_DRAFT", "1")
    cfg_suf = _make_cfg()
    qwen4_suffix_draft.apply_engine_width(cfg_suf)
    assert qwen4_suffix_draft.active(cfg_suf) is True
    gate_suf = qwen4_suffix_draft.make_gate(cfg_suf)
    assert gate_suf is not None and gate_suf.allow_suffix is True
    assert gate_suf.adaptive is None

    # Adaptive W only: active, allow_suffix=False, Muse widths & cost model.
    monkeypatch.delenv("MERLIN_MUSE_SUFFIX_DRAFT", raising=False)
    monkeypatch.setenv("MERLIN_MUSE_ADAPTIVE_W", "1")
    cfg_aw = _make_cfg()
    qwen4_suffix_draft.apply_engine_width(cfg_aw)
    assert qwen4_suffix_draft.active(cfg_aw) is True
    assert qwen4_adaptive_w.widths(cfg_aw) == (4, 6, 8, 12, 16)
    gate_aw = qwen4_suffix_draft.make_gate(cfg_aw)
    assert gate_aw is not None and gate_aw.allow_suffix is False
    assert gate_aw.adaptive is not None
    assert gate_aw.adaptive.fixed_ms == qwen4_adaptive_w.MUSE_STEP_FIXED_MS
    assert gate_aw.adaptive.row_ms == qwen4_adaptive_w.MUSE_ROW_MS
    # c=2 keeps full width and does not trigger suffix when allow_suffix=False.
    assert gate_aw.step_kind(15, 2, [SimpleNamespace(all_token_ids=[1] * 32)]) == (
        15,
        False,
    )
    # PP=2 leaves adaptive widths inert.
    cfg_pp2 = _make_cfg(pp=2)
    qwen4_suffix_draft.apply_engine_width(cfg_pp2)
    assert qwen4_adaptive_w.widths(cfg_pp2) is None


def test_muse_mxfp4_compressed_tensors_mapping_and_schemes(monkeypatch):
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_embedding import (  # noqa: E501
        CompressedTensorsEmbeddingMxfp4,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Mxfp4,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w4a4_mxfp4 as mxfp4_scheme_mod,
    )
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM

    monkeypatch.setattr(
        mxfp4_scheme_mod,
        "init_mxfp4_linear_kernel",
        lambda activation_quant_key=None: SimpleNamespace(
            config=SimpleNamespace(activation_quant_key=activation_quant_key)
        ),
    )

    assert MuseGlimmerForCausalLM.packed_modules_mapping["qkv_gate_proj"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "output_gate_proj",
    ]

    mxfp4_w = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.GROUP,
        group_size=32,
        symmetric=True,
        dynamic=False,
    )
    mxfp4_a = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.GROUP,
        group_size=32,
        symmetric=True,
        dynamic=True,
    )
    cfg = CompressedTensorsConfig(
        target_scheme_map={
            "model.language_model.embed_tokens": {"weights": mxfp4_w},
            "model.language_model.layers.0.self_attn.gate_proj": {"weights": mxfp4_w},
            "model.language_model.layers.0.mlp.down_proj": {
                "weights": mxfp4_w,
                "input_activations": mxfp4_a,
            },
            "model.vision_tower.layers.0.attn.proj": {"weights": mxfp4_w},
            "model.vision_tower.layers.0.mlp.fc1": {"weights": mxfp4_w},
            "model.vision_tower.layers.0.mlp.fc2": {"weights": mxfp4_w},
        },
        ignore=[
            "model.vision_adapter.fc1",
            "model.vision_tower.patch_embedder.patch_embedding",
        ],
        quant_format="mixed-precision",
    )
    cfg.apply_vllm_mapper(MuseGlimmerForCausalLM.hf_to_vllm_mapper)

    assert "model.embed_tokens" in cfg.target_scheme_map
    assert "model.layers.0.self_attn.output_gate_proj" in cfg.target_scheme_map
    assert "vision_encoder.transformer.0.attn.o_proj" in cfg.target_scheme_map
    assert "vision_encoder.transformer.0.mlp.c_fc" in cfg.target_scheme_map
    assert "vision_encoder.transformer.0.mlp.c_proj" in cfg.target_scheme_map
    assert "vision_adapter.c_fc" in cfg.ignore
    assert "vision_encoder.conv1_linear" in cfg.ignore

    w4a16_scheme = cfg._get_scheme_from_parts(mxfp4_w, None)
    assert isinstance(w4a16_scheme, CompressedTensorsW4A4Mxfp4)
    assert w4a16_scheme.kernel.config.activation_quant_key is None

    w4a4_scheme = cfg._get_scheme_from_parts(mxfp4_w, mxfp4_a)
    assert isinstance(w4a4_scheme, CompressedTensorsW4A4Mxfp4)
    assert w4a4_scheme.kernel.config.activation_quant_key is not None

    emb = CompressedTensorsEmbeddingMxfp4(mxfp4_w)
    assert emb.group_size == 32


def test_muse_mxfp4_embedding_cpu_parity_and_pp_finder(tmp_path, monkeypatch):
    import json

    import torch
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )
    from safetensors.torch import save_file

    import vllm.model_executor.parameter as param_mod
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_embedding import (  # noqa: E501
        CompressedTensorsEmbeddingMxfp4,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
        _find_target_mxfp4_embed_tensors,
    )

    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    mxfp4_w = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.GROUP,
        group_size=32,
        symmetric=True,
        dynamic=False,
    )
    method = CompressedTensorsEmbeddingMxfp4(mxfp4_w)
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        input_size_per_partition=64,
        output_partition_sizes=[16],
        input_size=64,
        output_size=16,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *a, **kw: None,
    )
    assert hasattr(layer, "weight_packed")
    assert hasattr(layer, "weight_scale")
    assert not hasattr(layer, "weight_shape")
    with torch.no_grad():
        layer.weight_packed.copy_(torch.randint(0, 256, (16, 32), dtype=torch.uint8))
        scales = torch.randint(100, 140, (16, 2), dtype=torch.uint8)
        scales[0, 0] = 0
        scales[1, 1] = 1
        scales[2, 0] = 254
        layer.weight_scale.copy_(scales)
    ids = torch.tensor([0, 1, 2, 15, 7], dtype=torch.long)
    got = method.embedding(layer, ids)
    ref = dequantize_mxfp4_e8m0(
        layer.weight_packed[ids], layer.weight_scale[ids], torch.bfloat16
    )
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, ref)

    st_path = tmp_path / "model-00001.safetensors"
    save_file(
        {
            "model.language_model.embed_tokens.weight_packed": torch.zeros(
                (4, 32), dtype=torch.uint8
            ),
            "model.language_model.embed_tokens.weight_scale": torch.zeros(
                (4, 2), dtype=torch.uint8
            ),
        },
        str(st_path),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.embed_tokens.weight_packed": st_path.name,
                    "model.language_model.embed_tokens.weight_scale": st_path.name,
                }
            }
        )
    )
    found = _find_target_mxfp4_embed_tensors(str(tmp_path))
    assert found is not None
    assert found[1] == "model.language_model.embed_tokens.weight_packed"
    assert found[3] == "model.language_model.embed_tokens.weight_scale"


def test_muse_mxfp4_opt_bc_switches_strict_default_off(monkeypatch):
    for f in ("MERLIN_MUSE_CROSS_LAYER_NORM", "MERLIN_MUSE_FUSED_GATE_MUL"):
        monkeypatch.delenv(f, raising=False)
        assert merlin_envs.MERLIN_ENV[f]() is False, f
        assert f in merlin_envs.MERLIN_IGNORED, f
        monkeypatch.setenv(f, "yes")
        with pytest.raises(ValueError):
            merlin_envs.MERLIN_ENV[f]()
        monkeypatch.setenv(f, "1")
        assert merlin_envs.MERLIN_ENV[f]() is True, f

    for f in ("MERLIN_MUSE_CROSS_LAYER_NORM", "MERLIN_MUSE_FUSED_GATE_MUL"):
        monkeypatch.delenv(f, raising=False)
    off_factors: dict = {}
    merlin_envs.add_merlin_compile_factors(off_factors)
    assert "MERLIN_MUSE_CROSS_LAYER_NORM" not in off_factors
    assert "MERLIN_MUSE_FUSED_GATE_MUL" not in off_factors

    for f in ("MERLIN_MUSE_CROSS_LAYER_NORM", "MERLIN_MUSE_FUSED_GATE_MUL"):
        monkeypatch.setenv(f, "1")
    on_factors: dict = {}
    merlin_envs.add_merlin_compile_factors(on_factors)
    assert on_factors.get("MERLIN_MUSE_CROSS_LAYER_NORM") is True
    assert on_factors.get("MERLIN_MUSE_FUSED_GATE_MUL") is True


def test_muse_i8_ar_switch_and_guards(monkeypatch):
    from vllm.merlin import dflash_sm86_linear, muse_i8_ar

    monkeypatch.delenv("MERLIN_MUSE_I8_AR", raising=False)
    assert merlin_envs.MERLIN_ENV["MERLIN_MUSE_I8_AR"]() is False
    assert "MERLIN_MUSE_I8_AR" in merlin_envs.MERLIN_IGNORED
    monkeypatch.setenv("MERLIN_MUSE_I8_AR", "bad")
    with pytest.raises(ValueError):
        merlin_envs.MERLIN_ENV["MERLIN_MUSE_I8_AR"]()
    monkeypatch.setenv("MERLIN_MUSE_I8_AR", "1")
    assert merlin_envs.MERLIN_ENV["MERLIN_MUSE_I8_AR"]() is True
    on_factors: dict = {}
    merlin_envs.add_merlin_compile_factors(on_factors)
    assert on_factors.get("MERLIN_MUSE_I8_AR") is True

    # Guard logic on mock tensors
    import torch

    cpu_t = torch.empty((64, 6656), dtype=torch.bfloat16)
    assert (
        muse_i8_ar.should_use_muse_i8_ar(cpu_t, world_size=2, disabled=False) is False
    )
    assert dflash_sm86_linear.should_route_sm86_draft_linear(16, 6656, 33280) == "cublas"
    assert dflash_sm86_linear.should_route_sm86_draft_linear(16, 6656, 9984) == "det"
    assert dflash_sm86_linear.should_route_sm86_draft_linear(1, 6656, 33280) == "det"


def test_container_dockerfile_installs_ffmpeg():
    from pathlib import Path

    dockerfile = Path(__file__).resolve().parents[2] / "container" / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    assert "apt-get install" in text
    install_block = text.split("apt-get install", 1)[1].split("&&", 1)[0]
    assert "ffmpeg" in install_block.split()
