# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Qwen4 DMTP contracts, conditioner norm, and weight maps."""

import copy
import json
import sys
from dataclasses import MISSING, fields
from pathlib import Path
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
    repo = Path(__file__).resolve().parents[2]
    for p in (str(repo), str(repo / "tools" / "merlin")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import tools.merlin.launch as L
    from vllm.merlin import envs as merlin_envs
    from vllm.model_executor.models.qwen4_dmtp_dflash2 import (
        _resolve_dmtp_layer_attention,
    )

    assert "MERLIN_DMTP_L4_SWA" in L.FN_ENGINE_PASSTHROUGH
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


def test_registry_check_qwen4_dmtp() -> None:
    tools_dir = str(Path(__file__).resolve().parents[2] / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import registry as R

    reg = R.load_registry("flash-next")
    prof = copy.deepcopy(
        next(p for p in reg["profiles"] if p["id"] == "fn-qwen4-35b-quad-3090")
    )
    assert R._check_qwen4_dmtp(prof) == []

    bad_k = copy.deepcopy(prof)
    bad_k["serve"]["qwen4_dmtp"]["num_speculative_tokens"] = 3
    assert any("num_speculative_tokens must be 7" in e for e in R._check_qwen4_dmtp(bad_k))

    bad_sw_pin = copy.deepcopy(prof)
    bad_sw_pin["serve"]["qwen4_dmtp"]["swarm"]["kv_cache_memory"] = bad_sw_pin["serve"]["qwen4_dmtp"]["kv_cache_memory"]
    assert any("below the DMTP pin" in e for e in R._check_qwen4_dmtp(bad_sw_pin))

    no_gate = copy.deepcopy(prof)
    del no_gate["serve"]["kv_tier_seqs"]
    assert any("serve.kv_tier_seqs" in e for e in R._check_qwen4_dmtp(no_gate))

    bad_pin = copy.deepcopy(prof)
    bad_pin["serve"]["qwen4_dmtp"]["kv_cache_memory"] = bad_pin["serve"]["kv_cache_memory"]
    assert any("must be below the MTP pin" in e for e in R._check_qwen4_dmtp(bad_pin))


def test_launch_and_serve_cli_spec_dmtp(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import launch as L
    import serve_cli as S

    ckpt_dir = tmp_path / "qwen4-ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "num_nextn_predict_layers": 1,
                    "mamba_ssm_dtype": "float32",
                },
            }
        ),
        encoding="utf-8",
    )

    dmtp_dir = tmp_path / "Qwen4-35B-A3B-dmtp"
    dmtp_dir.mkdir()
    (dmtp_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 2048,
                "dflash_config": {
                    "block_size": 8,
                    "scored_query_slots": [1, 2, 3, 4, 5, 6],
                    "target_layer_ids": [0, 10, 20, 30, 39],
                    "mtp": True,
                    "mtp_prefix": True,
                    "mtp_t1_residual": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (dmtp_dir / "model.safetensors").write_bytes(b"")

    plain_dir = tmp_path / "plain-dflash2"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 2048,
                "dflash_config": {
                    "block_size": 8,
                    "target_layer_ids": [0, 10, 20, 30, 38],
                },
            }
        ),
        encoding="utf-8",
    )

    base_env = {
        "SPEC": "dmtp",
        "DMTP_MODEL": str(dmtp_dir),
        "KV_BYTES": "7526154240",
        "TREE": str(repo),
        "VENV": str(tmp_path),
    }
    for pid, exp_max_cg in (("fn-qwen4-35b-quad-3090", 192), ("fn-qwen4-35b-2x3090", 128)):
        plan = L.build(
            "flash-next",
            pid,
            str(ckpt_dir),
            dict(base_env),
            [],
            None,
            "qwen4-35b-a3b",
            repo,
        )
        sc_idx = plan.args.index("--speculative-config") + 1
        sc = json.loads(plan.args[sc_idx])
        assert sc["method"] == "dflash"
        assert sc["num_speculative_tokens"] == 7
        assert sc["model"] == str(dmtp_dir)
        cg_idx = plan.args.index("--compilation-config") + 1
        cg = json.loads(plan.args[cg_idx])
        assert max(cg["cudagraph_capture_sizes"]) == exp_max_cg

    with pytest.raises(L.LaunchError, match="not a DMTP checkpoint"):
        L.build(
            "flash-next",
            "fn-qwen4-35b-quad-3090",
            str(ckpt_dir),
            {**base_env, "DMTP_MODEL": str(plain_dir)},
            [],
            None,
            "qwen4-35b-a3b",
            repo,
        )

    for pid, bad_key, bad_val, pat in (
        ("fn-qwen4-35b-quad-3090", "DRAFT_HEAD", "int4", "Rule #7"),
        ("fn-qwen4-35b-quad-3090", "DRAFT_MOE_QUANT", "fp8", "Rule #7"),
        ("fn-qwen4-35b-2x3090", "SWARM", "1", "SWARM"),
        ("fn-qwen4-35b-quad-3090", "MERLIN_KV_HOST_TIER_GIB", "2", "restore unit"),
    ):
        env_bad = dict(base_env)
        env_bad[bad_key] = bad_val
        with pytest.raises(L.LaunchError, match=pat):
            L.build(
                "flash-next",
                pid,
                str(ckpt_dir),
                env_bad,
                [],
                None,
                "qwen4-35b-a3b",
                repo,
            )

    tier_plan = L.build(
        "flash-next",
        "fn-qwen4-35b-quad-3090",
        str(ckpt_dir),
        {**base_env, "MERLIN_KV_HOST_TIER_GIB": "16"},
        [],
        None,
        "qwen4-35b-a3b",
        repo,
    )
    assert tier_plan.env["MERLIN_KV_HOST_TIER_GIB"] == "16"

    with pytest.raises(L.LaunchError, match="sequence-parallel"):
        L.build(
            "flash-next",
            "fn-qwen4-35b-quad-3090",
            str(ckpt_dir),
            dict(base_env),
            ["--sequence-parallel"],
            None,
            "qwen4-35b-a3b",
            repo,
        )

    no_kv_env = dict(base_env)
    no_kv_env.pop("KV_BYTES")
    with pytest.raises(L.LaunchError, match="KV_BYTES"):
        L.build(
            "flash-next",
            "fn-qwen4-35b-2x24g-sm89",
            str(ckpt_dir),
            dict(no_kv_env),
            [],
            None,
            "qwen4-35b-a3b",
            repo,
        )

    with pytest.raises(L.LaunchError, match="flash-next and Qwen4-35B-A3B"):
        L.build(
            "flash-next",
            "fn-swift1.5-quad-3090",
            str(ckpt_dir),
            dict(base_env),
            [],
            None,
            "swift1.5",
            repo,
        )

    loc, _why = S.dmtp_location(ckpt_dir, environ={}, model="qwen4-35b-a3b")
    assert loc == dmtp_dir
    assert S._spec_env(SimpleNamespace(spec="dmtp"), "qwen4-35b-a3b", str(ckpt_dir)) == {
        "SPEC": "dmtp",
        "DMTP_MODEL": str(dmtp_dir),
    }
    with pytest.raises(S.CliError, match="flash-next and Qwen4-35B-A3B"):
        S._spec_env(SimpleNamespace(spec="dmtp"), "swift1.5", str(ckpt_dir))


def _make_dmtp_6group_config(hash_block_size: int = 64, num_blocks: int = 64):
    import vllm.v1.kv_cache_interface as kvi
    from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )

    mamba_mgr = kvi.ManagerConfig(
        MambaManager,
        MambaManager.Params(enable_prefix_caching=True),
    )
    full_mgr = kvi.ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
    swa_mgr = kvi.ManagerConfig(
        SlidingWindowManager,
        SlidingWindowManager.Params(sliding_window=2048, extra_retained_tokens=7),
    )
    groups = [
        kvi.KVCacheGroup(
            {"layers.0": kvi.MambaSpec(
                shapes=((1, 1, 1),),
                dtypes=(torch.bfloat16,),
                block_size=4096,
                page_size_padded=4096,
            )},
            manager_config=mamba_mgr,
            block_size=4096,
        ),
        kvi.KVCacheGroup(
            {"layers.1.ple": kvi.MambaSpec(
                shapes=((1, 1, 1),),
                dtypes=(torch.bfloat16,),
                block_size=4096,
                page_size_padded=4096,
            )},
            manager_config=mamba_mgr,
            block_size=4096,
        ),
        kvi.KVCacheGroup(
            {
                "layers.3": kvi.AttentionSpec(
                    block_size=4096,
                    num_kv_heads=2,
                    head_size=256,
                    dtype=torch.float8_e4m3fn,
                ),
            },
            manager_config=full_mgr,
            block_size=4096,
        ),
        kvi.KVCacheGroup(
            {"layers.44": kvi.AttentionSpec(
                block_size=4096,
                num_kv_heads=2,
                head_size=256,
                dtype=torch.bfloat16,
            )},
            manager_config=full_mgr,
            block_size=4096,
        ),
        kvi.KVCacheGroup(
            {"layers.41": kvi.AttentionSpec(
                block_size=2048,
                num_kv_heads=2,
                head_size=256,
                dtype=torch.bfloat16,
            )},
            manager_config=swa_mgr,
            block_size=2048,
        ),
    ]
    cfg = kvi.KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hash_block_size=hash_block_size,
    )
    coord = get_kv_cache_coordinator(
        kv_cache_config=cfg,
        max_model_len=1048576,
        max_in_flight_tokens=2048,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=4096,
        hash_block_size=hash_block_size,
        num_hash_lookahead_tokens=1,
        allow_partial_hash_hits=True,
        causal_sliding_window_kv=False,
    )
    return cfg, coord


def test_dmtp_restore_unit_blocks_engine_replay_132() -> None:
    from vllm.merlin import kv_host_tier
    from vllm.merlin.kv_restore_dependencies import restore_capacity_blocks

    for hbs in (64, 2048):
        cfg, coord = _make_dmtp_6group_config(hash_block_size=hbs, num_blocks=256)
        assert coord.enable_partial_hash_hits is (hbs == 2048)
        blocks = kv_host_tier.restore_unit_blocks(cfg, coordinator=coord)
        assert blocks == 132
        assert kv_host_tier.restore_unit_blocks(cfg) == 132
        assert restore_capacity_blocks(blocks) == 133


def test_dmtp_unit_table_record_and_union_hit_groups() -> None:
    import hashlib
    from vllm.merlin import kv_host_tier_units
    from vllm.merlin.kv_restore_dependencies import fine_grained_group_ids
    from vllm.merlin.kv_tier_lookup import Tier, tier_version
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import (
        BlockHash,
        init_none_hash,
        make_block_hash_with_group_id,
    )

    init_none_hash(get_hash_fn_by_name("sha256"))
    hbs = 64
    cfg, gpu_coord = _make_dmtp_6group_config(hash_block_size=hbs, num_blocks=64)
    gpu_pool = gpu_coord.block_pool
    host_pool = BlockPool(
        num_gpu_blocks=64,
        enable_caching=True,
        hash_block_size=hbs,
        enable_kv_cache_events=False,
    )
    units = kv_host_tier_units.mount(
        gpu_pool,
        host_pool,
        cfg,
        cfg.prefix_cacheable_group_ids,
        gpu_coord.group_block_sizes,
        hbs,
        fine_group_ids=fine_grained_group_ids(gpu_coord),
    )

    n_hashes = 8320 // hbs
    block_hashes = [
        BlockHash(hashlib.sha256(f"dmtp-unit-{i}".encode()).digest())
        for i in range(n_hashes)
    ]
    req = SimpleNamespace(
        request_id="req-dmtp-6g",
        block_hashes=block_hashes,
        num_computed_tokens=8320,
        num_prompt_tokens=8320,
    )

    gpu_tier = gpu_pool.tier
    assert gpu_tier is not None
    gpu_tier.advance_step(1)

    alloc_per_group: dict[int, list] = {}
    for gid in cfg.prefix_cacheable_group_ids:
        bsize = gpu_coord.group_block_sizes[gid]
        n_full = 8192 // bsize
        blks = gpu_pool.get_new_blocks(n_full + 1)
        gpu_pool.cache_full_blocks(
            request=req,
            blocks=blks[:n_full],
            num_cached_blocks=0,
            num_full_blocks=n_full,
            block_size=bsize,
            kv_cache_group_id=gid,
        )
        if gid in (2, 3, 4):
            proof_blk = blks[n_full]
            proof_key = make_block_hash_with_group_id(block_hashes[8256 // hbs - 1], gid)
            gpu_pool._insert_block_hash(proof_key, proof_blk, num_tokens=8256)
            gpu_tier.on_published(proof_blk, req)
        alloc_per_group[gid] = blks

    gpu_tier.set_acked_step(1)
    unit = units.record_finished(req)
    assert unit is not None
    assert unit.boundary == 8192

    for gid in cfg.prefix_cacheable_group_ids:
        bsize = gpu_coord.group_block_sizes[gid]
        n_full = 8192 // bsize
        hblks = host_pool.get_new_blocks(n_full + 1)
        host_pool.cache_full_blocks(
            request=req,
            blocks=hblks[:n_full],
            num_cached_blocks=0,
            num_full_blocks=n_full,
            block_size=bsize,
            kv_cache_group_id=gid,
        )
        if gid in (2, 3, 4):
            hproof = hblks[n_full]
            host_pool._insert_block_hash(
                make_block_hash_with_group_id(block_hashes[8256 // hbs - 1], gid),
                hproof,
                num_tokens=8256,
            )
        for gblk in alloc_per_group[gid]:
            gpu_pool.free_blocks([gblk])
    gpu_pool.reset_prefix_cache()

    plan = gpu_coord.find_longest_union_hit(
        block_hashes, 8320 - 1, host_pool, version=tier_version, epoch=0
    )
    assert plan.boundary == 8192
    assert plan.gpu_boundary == 0
    for gid in cfg.prefix_cacheable_group_ids:
        assert plan.groups[gid], f"group {gid} missing host hit"
        assert all(s.tier is Tier.HOST for s in plan.groups[gid] if s is not None)


def test_dmtp_restore_unit_min_gib_floor_cli() -> None:
    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import preflight as pf
    import registry as R
    import setup_cli as setup

    reg = R.load_registry("flash-next")
    p4 = R.get_profile(reg, "fn-qwen4-35b-quad-3090")
    p2 = R.get_profile(reg, "fn-qwen4-35b-2x3090")

    assert R.restore_unit_rows("flash-next", p4, spec="dmtp") == 132
    assert R.restore_unit_min_gib_per_rank("flash-next", p4, 4, spec="dmtp") == 3
    assert R.restore_unit_min_gib_per_rank("flash-next", p2, 2, spec="dmtp") == 4
    # MTP floor remains unchanged
    assert R.restore_unit_rows("flash-next", p4, spec=None) == 68
    assert R.restore_unit_min_gib_per_rank("flash-next", p4, 4, spec=None) == 1

    inv4 = pf.simulate("4x3090:p2p")
    inv4.spec = "dmtp"
    inv4.kv_tier_gib = 2
    rep_bad = pf.evaluate(inv4, reg, model="flash-next", want_profile="fn-qwen4-35b-quad-3090")
    assert any(f.level == "FAIL" and f.code == "kv-tier" and "3 GiB per rank" in f.text for f in rep_bad.findings)
    inv4.kv_tier_gib = 3
    rep_ok = pf.evaluate(inv4, reg, model="flash-next", want_profile="fn-qwen4-35b-quad-3090")
    assert not any(f.level == "FAIL" and f.code == "kv-tier" for f in rep_ok.findings)

    assert pf.dflash2_tier_conflicts("flash-next", {"SPEC": "dmtp", "MERLIN_KV_HOST_TIER_GIB": "8"}, None) == []

    a_bad = setup.Answers(model="qwen4-35b-a3b", spec="dmtp", kv_ram_cache_gib=8)
    args_dummy = SimpleNamespace(ple=None, kv_ram_cache_gib=8)
    probs_bad = setup.ple_tier_problems(a_bad, args_dummy, repo, {"cuda_arch": "8.6"}, [4], rows=["fn-qwen4-35b-quad-3090"])
    assert any(p.code == "kv-tier" and "12g" in p.text for p in probs_bad)

    a_ok = setup.Answers(model="qwen4-35b-a3b", spec="dmtp", kv_ram_cache_gib=12)
    probs_ok = setup.ple_tier_problems(a_ok, SimpleNamespace(ple=None, kv_ram_cache_gib=12), repo, {"cuda_arch": "8.6"}, [4], rows=["fn-qwen4-35b-quad-3090"])
    assert not any(p.code == "kv-tier" for p in probs_ok)


def test_dmtp_swarm_schema_and_gating(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import launch as L
    import registry as R
    import setup_cli as setup

    reg = R.load_registry("flash-next")
    prof_base = R.get_profile(reg, "fn-qwen4-35b-quad-3090")

    def make_prof(sw_status: str):
        p = copy.deepcopy(prof_base)
        p["serve"]["qwen4_dmtp"]["swarm"]["status"] = sw_status
        return p

    p_untested = make_prof("untested")
    p_tested = make_prof("tested")
    assert L.swarm_dmtp_ok(p_untested) is False
    assert L.swarm_dmtp_ok(p_tested) is True

    a_sw = setup.Answers(model="qwen4-35b-a3b", spec="dmtp", swarm=True, kv_ram_cache_gib=64)
    fake_plan = SimpleNamespace(vllm=SimpleNamespace(profile=p_untested))
    assert any(pr.code == "swarm" and "untested" in pr.text for pr in setup.swarm_problems(a_sw, [fake_plan], [4]))
    assert setup.swarm_problems(a_sw, [SimpleNamespace(vllm=SimpleNamespace(profile=p_tested))], [4]) == []


def test_dmtp_rtx3090_profiles_and_swarm_contract(tmp_path: Path) -> None:
    """Both 2x and 4x RTX 3090 carry whole-block reconciled DMTP pins; only 4x offers --swarm."""
    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import launch as L
    import registry as R
    import setup_cli as setup

    ckpt_dir = tmp_path / "qwen4-ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "num_nextn_predict_layers": 1,
                    "mamba_ssm_dtype": "float32",
                },
            }
        ),
        encoding="utf-8",
    )
    dmtp_dir = tmp_path / "Qwen4-35B-A3B-dmtp"
    dmtp_dir.mkdir()
    (dmtp_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 2048,
                "dflash_config": {
                    "block_size": 8,
                    "scored_query_slots": [1, 2, 3, 4, 5, 6],
                    "target_layer_ids": [0, 10, 20, 30, 39],
                    "mtp": True,
                    "mtp_prefix": True,
                    "mtp_t1_residual": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (dmtp_dir / "model.safetensors").write_bytes(b"")

    reg = R.load_registry("flash-next")
    p_quad = R.get_profile(reg, "fn-qwen4-35b-quad-3090")
    p_2x = R.get_profile(reg, "fn-qwen4-35b-2x3090")
    assert p_quad["serve"]["default_spec"] == "dflash2"
    assert p_2x["serve"]["default_spec"] == "dflash2"
    assert L.swarm_dmtp_ok(p_quad) is True
    assert L.swarm_dmtp_ok(p_2x) is False

    base_env = {"SPEC": "dmtp", "DMTP_MODEL": str(dmtp_dir), "TREE": str(repo), "VENV": str(tmp_path)}
    for pid, exp_kv, exp_mb, exp_seqs, exp_four_card, exp_l4_swa in (
        ("fn-qwen4-35b-quad-3090", "13212057600", "4288", "24", "1", None),
        ("fn-qwen4-35b-2x3090", "7526154240", "2176", "16", None, "8192"),
    ):
        plan = L.build("flash-next", pid, str(ckpt_dir), dict(base_env), [], None, "qwen4-35b-a3b", repo)
        assert plan.args[plan.args.index("--kv-cache-memory-bytes") + 1] == exp_kv
        assert plan.args[plan.args.index("--max-num-batched-tokens") + 1] == exp_mb
        assert plan.args[plan.args.index("--max-num-seqs") + 1] == exp_seqs
        assert plan.env.get("MERLIN_FA2_TRITON_SPLITKV") == "1"
        assert plan.env.get("MERLIN_DFLASH_SM86_LINEAR") == "1"
        assert plan.env.get("VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD") == exp_four_card
        assert plan.env.get("MERLIN_DMTP_L4_SWA") == exp_l4_swa

    sw_quad = L.build(
        "flash-next",
        "fn-qwen4-35b-quad-3090",
        str(ckpt_dir),
        {**base_env, "SWARM": "1"},
        [],
        None,
        "qwen4-35b-a3b",
        repo,
    )
    assert sw_quad.args[sw_quad.args.index("--kv-cache-memory-bytes") + 1] == "12478054400"
    assert sw_quad.args[sw_quad.args.index("--max-num-seqs") + 1] == "32"
    assert sw_quad.env["MERLIN_KV_HOST_TIER_GIB"] == "16"
    assert max(json.loads(sw_quad.args[sw_quad.args.index("--compilation-config") + 1])["cudagraph_capture_sizes"]) == 256

    with pytest.raises(L.LaunchError, match="SWARM"):
        L.build("flash-next", "fn-qwen4-35b-2x3090", str(ckpt_dir), {**base_env, "SWARM": "1"}, [], None, "qwen4-35b-a3b", repo)
    assert setup.swarm_problems(setup.Answers(model="qwen4-35b-a3b", spec="dmtp", swarm=True, kv_ram_cache_gib=64), [SimpleNamespace(vllm=SimpleNamespace(profile=p_quad))], [4]) == []
    assert any(pr.code == "swarm" for pr in setup.swarm_problems(setup.Answers(model="qwen4-35b-a3b", spec="dmtp", swarm=True, kv_ram_cache_gib=48), [SimpleNamespace(vllm=SimpleNamespace(profile=p_2x))], [2]))
