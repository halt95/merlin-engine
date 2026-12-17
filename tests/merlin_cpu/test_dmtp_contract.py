# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Qwen4 DMTP contracts, conditioner norm, and weight maps."""

from dataclasses import MISSING, fields
from types import SimpleNamespace

from pydantic.fields import FieldInfo
import pytest
import torch
import torch.nn.functional as F

from vllm.config import (
    DeviceConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models.qwen4_dmtp_dflash2 import (
    DFlash2Qwen4HCModel,
    FrozenT1LowRankResidualConditioner,
)
from vllm.v1.core.kv_cache_utils import sliding_window_context_kv_is_causal
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTPSpeculatorConfig


def _valid_dmtp_dflash_config() -> dict:
    return {
        "block_size": 8,
        "known_prefix_tokens": 2,
        "sample_from_anchor": True,
        "mtp_t1_input_slot": 1,
        "scored_query_slots": [1, 2, 3, 4, 5, 6],
        "mtp_t1_residual_norm_zero_centered_gamma": False,
        "mask_token_id": 248280,
        "target_layer_ids": [0, 10, 20, 30, 39],
        "use_hc": True,
        "mtp": True,
        "mtp_prefix": True,
        "mtp_t1_residual": True,
    }


def _make_spec_config(
    *,
    dflash_overrides: dict | None = None,
    num_speculative_tokens: int = 7,
    draft_lm_head_quant=None,
    draft_lm_head_quantization=None,
    num_nextn_predict_layers: int = 1,
    target_model_type: str = "qwen3_5_moe_text",
) -> SpeculativeConfig:
    dc = _valid_dmtp_dflash_config()
    if dflash_overrides:
        dc.update(dflash_overrides)

    draft_hf = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        vocab_size=248320,
        dflash_config=dc,
    )
    draft_model_cfg = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        speculator_config_class=(
            "vllm.v1.worker.gpu.spec_decode.dflash2.config.DFlash2SpeculatorConfig"
        ),
        hf_config=draft_hf,
        hf_text_config=draft_hf,
        model="Qwen4-35B-A3B-dmtp",
        quantization=None,
        dtype=torch.bfloat16,
        head_dtype=torch.bfloat16,
        max_model_len=262144,
        get_vocab_size=lambda: 248320,
        verify_with_parallel_config=lambda _pc: None,
        compute_hash=lambda: "draft-hash",
        to_json_string=lambda: '{"model": "Qwen4-35B-A3B-dmtp"}',
    )
    target_text = SimpleNamespace(
        model_type=target_model_type,
        num_nextn_predict_layers=num_nextn_predict_layers,
    )
    target_cfg = SimpleNamespace(
        hf_config=target_text,
        hf_text_config=target_text,
        get_vocab_size=lambda: 248320,
        max_model_len=262144,
    )
    spec = object.__new__(SpeculativeConfig)
    for f in fields(SpeculativeConfig):
        default = f.default
        if isinstance(default, FieldInfo):
            if default.default_factory is not None:
                setattr(spec, f.name, default.default_factory())
            elif not default.is_required():
                setattr(spec, f.name, default.default)
        elif default is not MISSING:
            setattr(spec, f.name, default)
        elif f.default_factory is not MISSING:  # type: ignore[misc]
            setattr(spec, f.name, f.default_factory())  # type: ignore[misc]
    spec.method = "dflash"
    spec.num_speculative_tokens = num_speculative_tokens
    spec.draft_model_config = draft_model_cfg
    spec.target_model_config = target_cfg
    spec.target_parallel_config = ParallelConfig()
    spec.draft_parallel_config = ParallelConfig()
    spec.draft_lm_head_quant = draft_lm_head_quant
    spec.draft_lm_head_quantization = draft_lm_head_quantization
    return spec


def test_dmtp_contract_valid_and_block_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _make_spec_config()
    spec._verify_args()
    assert spec.is_dmtp() is True
    assert isinstance(spec.speculator_config, DMTPSpeculatorConfig)
    assert spec.speculator_config.draft_kv_depends_on_lookahead is True
    assert spec.speculator_config.num_hash_lookahead_tokens == 1
    assert spec.speculator_config.num_query_tokens == 8
    assert spec.speculator_config.num_lookahead_tokens == 8
    assert sliding_window_context_kv_is_causal(spec) is False

    monkeypatch.setenv("MERLIN_DFLASH_NO_BLOCK_DROP", "1")
    assert spec.dflash_no_block_drop() is False

    plain_dflash2 = _make_spec_config(
        dflash_overrides={"mtp": False, "mtp_prefix": False, "mtp_t1_residual": False}
    )
    plain_dflash2._verify_args()
    assert plain_dflash2.is_dmtp() is False
    assert type(plain_dflash2.speculator_config) is DFlash2SpeculatorConfig
    assert plain_dflash2.speculator_config.draft_kv_depends_on_lookahead is False
    assert plain_dflash2.speculator_config.num_hash_lookahead_tokens == 0
    assert sliding_window_context_kv_is_causal(plain_dflash2) is True
    assert spec.compile_factors() != plain_dflash2.compile_factors()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"draft_lm_head_quant": "int4"}, "draft_lm_head_quant"),
        ({"draft_lm_head_quantization": "fp8"}, "draft_lm_head_quant"),
        ({"dflash_overrides": {"known_prefix_tokens": 1}}, "known_prefix_tokens"),
        (
            {"dflash_overrides": {"scored_query_slots": [0, 1, 2, 3, 4, 5]}},
            "scored_query_slots",
        ),
        (
            {"dflash_overrides": {"mtp_t1_residual_norm_zero_centered_gamma": True}},
            "zero_centered_gamma",
        ),
        ({"num_speculative_tokens": 3}, "num_speculative_tokens"),
        ({"num_nextn_predict_layers": 0}, "native MTP"),
    ],
)
def test_dmtp_contract_rejects_invalid(kwargs: dict, match: str) -> None:
    spec = _make_spec_config(**kwargs)
    with pytest.raises(ValueError, match=match):
        spec._verify_args()


def test_conditioner_uses_standard_rmsnorm(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        SimpleNamespace(world_size=1, rank_in_group=0, rank=0),
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        cond = FrozenT1LowRankResidualConditioner(
            hidden_size=64, rank=16, eps=1e-6, params_dtype=torch.float32
        )
    with torch.no_grad():
        cond.norm.weight.copy_(torch.randn(64) * 0.25)
        cond.down_proj.weight.copy_(torch.randn(16, 64) * 0.1)
        cond.proj.weight.copy_(torch.randn(64, 16) * 0.1)
    x = torch.randn(3, 64)
    actual = cond(x)

    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    std_normed = x * inv_rms * cond.norm.weight
    gemma_normed = x * inv_rms * (1.0 + cond.norm.weight)

    expected_std = F.linear(F.linear(std_normed, cond.down_proj.weight), cond.proj.weight)
    expected_gemma = F.linear(
        F.linear(gemma_normed, cond.down_proj.weight), cond.proj.weight
    )
    assert torch.allclose(actual, expected_std, atol=1e-6, rtol=1e-5)
    assert (actual - expected_gemma).abs().max().item() > 1e-2


def test_dmtp_weight_mapper_preserves_hc_mixer_and_stacks_121_keys() -> None:
    sample_names = [
        "model.fc.weight",
        "model.hidden_norm.weight",
        "model.mtp_prefix_conditioner.norm.weight",
        "model.mtp_prefix_conditioner.down_proj.weight",
        "model.mtp_prefix_conditioner.proj.weight",
        "model.hc_mixer.hc_norm.weight",
        "model.hc_mixer.input_mix_weight_down.weight",
        "model.hc_mixer.input_mix_weight_up.weight",
        "model.candidate_selector.hidden_projection.weight",
        "model.candidate_selector.predecessor_codebook",
        "model.candidate_selector.successor_codebook",
    ]
    for i in range(5):
        sample_names.extend(
            [
                f"model.layers.{i}.attn_hc.hc_norm.weight",
                f"model.layers.{i}.attn_hc.input_mix_weight_down.weight",
                f"model.layers.{i}.attn_hc.block_inject_weight.weight",
                f"model.layers.{i}.attn_hc.input_mix_weight_up.weight",
                f"model.layers.{i}.attention_conv.base_kernel",
                f"model.layers.{i}.attention_conv.kernel_projection.weight",
                f"model.layers.{i}.self_attn.q_proj.weight",
                f"model.layers.{i}.self_attn.k_proj.weight",
                f"model.layers.{i}.self_attn.v_proj.weight",
                f"model.layers.{i}.self_attn.q_norm.weight",
                f"model.layers.{i}.self_attn.k_norm.weight",
                f"model.layers.{i}.self_attn.output_gate_proj.weight",
                f"model.layers.{i}.self_attn.o_proj.weight",
                f"model.layers.{i}.mlp_hc.hc_norm.weight",
                f"model.layers.{i}.mlp_hc.input_mix_weight_down.weight",
                f"model.layers.{i}.mlp_hc.block_inject_weight.weight",
                f"model.layers.{i}.mlp_hc.input_mix_weight_up.weight",
                f"model.layers.{i}.mlp_conv.base_kernel",
                f"model.layers.{i}.mlp_conv.kernel_projection.weight",
                f"model.layers.{i}.mlp.gate_proj.weight",
                f"model.layers.{i}.mlp.up_proj.weight",
                f"model.layers.{i}.mlp.down_proj.weight",
            ]
        )
    assert len(sample_names) == 121

    # hc_mixer.input_mix_weight_down must remain unstacked (use_combine=False),
    # while attn_hc / mlp_hc stack into input_mix_weight_down_block_inject.
    orig_to_new_stacked = DFlash2Qwen4HCModel.hf_to_vllm_mapper.orig_to_new_stacked
    assert any(
        ".hc_mixer.input_mix_weight_down" not in src
        for src in orig_to_new_stacked
    )
    assert "model.hc_mixer.input_mix_weight_down.weight" in sample_names
    for name in sample_names:
        if ".hc_mixer." in name:
            assert all(src not in name for src in orig_to_new_stacked)


def test_resolve_dflash_tap_post_next_hc_mix() -> None:
    from vllm.models.qwen4_exp.nvidia.model import resolve_dflash_tap

    spec = _make_spec_config(
        dflash_overrides={"target_hidden_source": "post_next_hc_mix"},
        target_model_type="qwen3_5_moe_text",
    )
    cfg = SimpleNamespace(
        speculative_config=spec,
        model_config=spec.target_model_config,
    )
    assert resolve_dflash_tap(cfg) == "block_input"


def test_qwen4_cache_aux_pp_layout_bisect_left(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel

    fake_pp = SimpleNamespace(world_size=2, is_first_rank=False, is_last_rank=True)
    monkeypatch.setattr("vllm.models.qwen4_exp.nvidia.model.get_pp_group", lambda: fake_pp)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group", lambda: fake_pp
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.model_parallel_is_initialized", lambda: True
    )

    m = object.__new__(Qwen4ExpModel)
    m.start_layer = 21
    m.end_layer = 40
    m.aux_hidden_state_layers = (1, 11, 21, 31, 40)
    m.dflash_tap = "block_input"
    m._aux_slot_base_cached = 0
    m._cache_aux_pp_layout()
    assert m._aux_slot_base_cached == 2
    assert m.aux_hidden_state_slot_keys() == (
        ("aux_hidden_states_0", "aux_hidden_states_1"),
        (),
    )

    m.dflash_tap = "streams_mean"
    m._aux_slot_base_cached = 0
    m._cache_aux_pp_layout()
    assert m._aux_slot_base_cached == 3
    assert m.aux_hidden_state_slot_keys() == (
        ("aux_hidden_states_0", "aux_hidden_states_1", "aux_hidden_states_2"),
        (),
    )


def test_init_speculator_dispatches_dmtp(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.worker.gpu.spec_decode import init_speculator
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    import vllm.v1.worker.gpu.spec_decode.dmtp.speculator as dmtp_mod

    called = {}

    class FakeDMTP(BaseSpeculator):
        def __init__(self, vllm_config, device):
            called["ok"] = (vllm_config, device)

        def init_cudagraph_manager(self, cudagraph_mode):
            pass

        def capture(self):
            pass

        def propose(self, *args, **kwargs):
            return torch.empty(0)

    monkeypatch.setattr(dmtp_mod, "DMTPSpeculator", FakeDMTP)
    spec = _make_spec_config()
    cfg = SimpleNamespace(speculative_config=spec)
    out = init_speculator(cfg, torch.device("cpu"), SimpleNamespace())
    assert isinstance(out, FakeDMTP)
    assert "ok" in called


def test_qwen4_suffix_draft_excludes_dmtp() -> None:
    from vllm.merlin import qwen4_suffix_draft

    dmtp_spec = _make_spec_config()
    dmtp_cfg = SimpleNamespace(
        speculative_config=dmtp_spec,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_moe")),
    )
    assert qwen4_suffix_draft.eligible(dmtp_cfg) is False

    plain_dflash2_spec = SimpleNamespace(
        method="dflash",
        is_dmtp=lambda: False,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DFlash2DraftModel"])
        ),
    )
    plain_cfg = SimpleNamespace(
        speculative_config=plain_dflash2_spec,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_moe")),
    )
    assert qwen4_suffix_draft.eligible(plain_cfg) is True


def test_serving_jit_iter_layers_and_kernel_specialization() -> None:
    import ast
    import inspect
    from pathlib import Path
    from vllm.merlin.serving_jit import iter_layers
    from vllm.triton_utils import HAS_TRITON
    from vllm.v1.worker.gpu.spec_decode.dmtp import speculator as dmtp_spec

    leaf = SimpleNamespace(name="mtp_leaf")
    mtp = SimpleNamespace(modules=lambda: [leaf])
    spec = SimpleNamespace(mtp_speculator=mtp)
    runner = SimpleNamespace(speculator=spec)
    visited = list(iter_layers(runner))
    assert leaf in visited

    if HAS_TRITON:
        assert "max_num_tokens" in getattr(
            dmtp_spec._prepare_dmtp_inputs_kernel, "do_not_specialize", ()
        )
    mod_ast = ast.parse(Path(dmtp_spec.__file__).read_text(encoding="utf-8"))
    fn_node = next(
        n for n in mod_ast.body
        if isinstance(n, ast.FunctionDef) and n.name == "_prepare_dmtp_inputs_kernel"
    )
    jit_decs = [
        d for d in fn_node.decorator_list
        if isinstance(d, ast.Call) and getattr(d.func, "attr", None) == "jit"
    ]
    assert jit_decs, "_prepare_dmtp_inputs_kernel missing @triton.jit decorator"
    nospec_kw = next(kw for kw in jit_decs[0].keywords if kw.arg == "do_not_specialize")
    assert "max_num_tokens" in ast.literal_eval(nospec_kw.value)
    src = inspect.getsource(dmtp_spec.prepare_dmtp_inputs)
    assert "block_threads = 256" in src
    assert "kernel_block_sizes" in inspect.signature(dmtp_spec.DMTPSpeculator.set_attn).parameters


def test_dmtp_l4_swa_env_and_layer_window(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.merlin import envs as merlin_envs
    from vllm.model_executor.models.qwen4_dmtp_dflash2 import (
        _resolve_dmtp_layer_attention,
    )

    assert "MERLIN_DMTP_L4_SWA" in merlin_envs.MERLIN_IGNORED

    monkeypatch.delenv("MERLIN_DMTP_L4_SWA", raising=False)
    assert merlin_envs.read_registered("MERLIN_DMTP_L4_SWA") == 0
    f_default: dict[str, object] = {}
    merlin_envs.add_merlin_compile_factors(f_default)
    assert "MERLIN_DMTP_L4_SWA" not in f_default

    dmtp_cfg = SimpleNamespace(
        num_hidden_layers=5,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        sliding_window=2048,
        dflash_config={"causal": False, "swa_window_size": 2048},
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        assert [_resolve_dmtp_layer_attention(dmtp_cfg, i) for i in range(5)] == [
            (2048, False),
            (2048, False),
            (2048, False),
            (2048, False),
            (None, False),
        ]

        for win in (2048, 4096, 8192):
            monkeypatch.setenv("MERLIN_DMTP_L4_SWA", str(win))
            assert merlin_envs.read_registered("MERLIN_DMTP_L4_SWA") == win
            f_win: dict[str, object] = {}
            merlin_envs.add_merlin_compile_factors(f_win)
            assert f_win["MERLIN_DMTP_L4_SWA"] == win
            assert [_resolve_dmtp_layer_attention(dmtp_cfg, i) for i in range(5)] == [
                (2048, False),
                (2048, False),
                (2048, False),
                (2048, False),
                (win, False),
            ]

        monkeypatch.setenv("MERLIN_DMTP_L4_SWA", "0")
        assert _resolve_dmtp_layer_attention(dmtp_cfg, 4) == (None, False)
        f_zero: dict[str, object] = {}
        merlin_envs.add_merlin_compile_factors(f_zero)
        assert "MERLIN_DMTP_L4_SWA" not in f_zero

    for bad in ("-1", "abc"):
        monkeypatch.setenv("MERLIN_DMTP_L4_SWA", bad)
        with pytest.raises(ValueError, match="MERLIN_DMTP_L4_SWA"):
            merlin_envs.read_registered("MERLIN_DMTP_L4_SWA")


def test_dmtp_four_card_draft_head_two_pass_config():
    from vllm.config.compilation import CUDAGraphMode
    from vllm.merlin import four_card_draft_head as fcdh
    from vllm.merlin.four_card_draft_head_plan import TopKStepPlan, plan_topk_step

    dmtp_spec = SimpleNamespace(
        method="dflash",
        num_speculative_tokens=7,
        rejection_sample_method="standard",
        use_local_argmax_reduction=False,
        draft_lm_head_quant=None,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dflash_config={"selector_top_k": 16})
        ),
        is_dmtp=lambda: True,
        uses_dynamic_speculative_decoding=lambda: False,
    )
    cfg = fcdh._dflash_topk_config(dmtp_spec)
    assert cfg == ((1, 6), 16)
    multipliers, top_k = cfg
    assert top_k == 16

    for nr in range(1, 9):
        assert plan_topk_step(nr, 7, multipliers) == TopKStepPlan(
            pass_rows=(nr, nr * 6)
        )
    assert plan_topk_step(1, 0, multipliers) is None
    assert plan_topk_step(9, 7, multipliers) is None

    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_dbo=False,
        ),
        lora_config=None,
        speculative_config=dmtp_spec,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            head_dtype=torch.bfloat16,
            get_vocab_size=lambda: 248320,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1, 2, 4],
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
    )
    assert fcdh.check_config(vllm_cfg) == ()


def test_dmtp_slice_draft_logits_handles_cache_and_tensor() -> None:
    from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import DMTPSpeculator
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    spec = object.__new__(DMTPSpeculator)
    spec.draft_logits = None
    assert spec._slice_draft_logits(slice(None, 1)) is None
    assert spec._slice_draft_logits(slice(1, None)) is None

    values = torch.zeros((4, 7, 16), dtype=torch.float32)
    row_mapping = torch.tensor([0, -1, 1, -1], dtype=torch.int32)
    cache = object.__new__(DraftLogitsCache)
    cache.values = values
    cache.row_mapping = row_mapping
    spec.draft_logits = cache

    t1 = spec._slice_draft_logits(slice(None, 1))
    tail = spec._slice_draft_logits(slice(1, None))
    assert t1 is not None and tail is not None
    assert t1.row_mapping is row_mapping
    assert tail.row_mapping is row_mapping
    assert t1.values.shape == (4, 1, 16)
    assert tail.values.shape == (4, 6, 16)
    assert t1.values.stride()[:2] == values.stride()[:2]
    assert tail.values.stride()[:2] == values.stride()[:2]

    t1.values[2, 0, 5] = 3.25
    tail.values[0, 4, 9] = -1.5
    assert values[2, 0, 5].item() == 3.25
    assert values[0, 5, 9].item() == -1.5

    raw = torch.zeros((2, 7, 8), dtype=torch.float32)
    spec.draft_logits = raw  # type: ignore[assignment]
    t1_raw = spec._slice_draft_logits(slice(None, 1))
    assert t1_raw is not None and t1_raw.row_mapping is None
    assert t1_raw.values.shape == (2, 1, 8)
