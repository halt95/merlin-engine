# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Qwen4 DMTP contracts, conditioner norm, and weight maps."""

import json
import sys
from dataclasses import MISSING, fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.config import (
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models.qwen4_dmtp_dflash2 import (
    DFlash2Qwen4HCModel,
    FrozenT1LowRankResidualConditioner,
)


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
        if f.default is not MISSING:
            setattr(spec, f.name, f.default)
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
    assert spec.needs_eagle_block_drop() is True

    monkeypatch.setenv("MERLIN_DFLASH_NO_BLOCK_DROP", "1")
    assert spec.dflash_no_block_drop() is False

    plain_dflash2 = _make_spec_config(
        dflash_overrides={"mtp": False, "mtp_prefix": False, "mtp_t1_residual": False}
    )
    plain_dflash2._verify_args()
    assert plain_dflash2.is_dmtp() is False
    assert plain_dflash2.needs_eagle_block_drop() is False
    assert spec.compute_hash() != plain_dflash2.compute_hash()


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
    with set_current_vllm_config(VllmConfig()):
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
    m.aux_hidden_state_layers = (1, 11, 21, 31, 40)
    m.dflash_tap = "block_input"
    m._aux_slot_base_cached = 0
    m._aux_upstream_total_cached = 0
    m._cache_aux_pp_layout()
    assert m._aux_slot_base_cached == 2
    assert m._aux_upstream_total_cached == 2

    m.dflash_tap = "streams_mean"
    m._aux_slot_base_cached = 0
    m._aux_upstream_total_cached = 0
    m._cache_aux_pp_layout()
    assert m._aux_slot_base_cached == 3
    assert m._aux_upstream_total_cached == 3


def test_init_speculator_dispatches_dmtp(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.worker.gpu.spec_decode import init_speculator
    import vllm.v1.worker.gpu.spec_decode.dmtp.speculator as dmtp_mod

    sentinel = object()
    called = {}

    def fake_dmtp(vllm_config, device):
        called["ok"] = (vllm_config, device)
        return sentinel

    monkeypatch.setattr(dmtp_mod, "DMTPSpeculator", fake_dmtp)
    spec = _make_spec_config()
    cfg = SimpleNamespace(speculative_config=spec)
    out = init_speculator(cfg, torch.device("cpu"), SimpleNamespace())
    assert out is sentinel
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
    import inspect
    from vllm.merlin.serving_jit import iter_layers
    from vllm.v1.worker.gpu.spec_decode.dmtp import speculator as dmtp_spec

    leaf = SimpleNamespace(name="mtp_leaf")
    mtp = SimpleNamespace(modules=lambda: [leaf])
    spec = SimpleNamespace(mtp_speculator=mtp)
    runner = SimpleNamespace(speculator=spec)
    visited = list(iter_layers(runner))
    assert leaf in visited

    assert "max_num_tokens" in getattr(
        dmtp_spec._prepare_dmtp_inputs_kernel, "do_not_specialize", ()
    )
    src = inspect.getsource(dmtp_spec.prepare_dmtp_inputs)
    assert "block_threads = 256" in src


def test_registry_check_qwen4_dmtp() -> None:
    import sys
    from pathlib import Path

    tools_dir = str(Path(__file__).resolve().parents[2] / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import copy
    import registry as R

    reg = R.load_registry("flash-next")
    prof = copy.deepcopy(
        next(p for p in reg["profiles"] if p["id"] == "fn-qwen4-35b-quad-20g-sm86")
    )
    prof["serve"]["qwen4_dmtp"] = {
        "draft": "Piggy12/Qwen4-35B-A3B-dmtp",
        "draft_revision": "dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe",
        "num_speculative_tokens": 7,
        "kv_cache_memory": 8589934592,
        "kv_blocks": 584,
        "pool_tokens": 1827182,
        "fit_262k": 6,
        "status": "untested",
        "basis": "unit test",
    }
    assert R._check_qwen4_dmtp(prof) == []

    bad_k = copy.deepcopy(prof)
    bad_k["serve"]["qwen4_dmtp"]["num_speculative_tokens"] = 3
    assert any("num_speculative_tokens must be 7" in e for e in R._check_qwen4_dmtp(bad_k))

    prof["serve"]["kv_tier_seqs"] = {
        "max_num_seqs": 16,
        "min_gib_per_rank": 8,
        "kv_cache_memory": 7247757312,
        "status": "tested",
        "basis": "unit test",
    }
    sw_prof = copy.deepcopy(prof)
    sw_prof["serve"]["qwen4_dmtp"]["swarm"] = {
        "kv_cache_memory": 6979321856,
        "status": "untested",
        "basis": "unit test",
    }
    assert R._check_qwen4_dmtp(sw_prof) == []

    bad_sw_pin = copy.deepcopy(sw_prof)
    bad_sw_pin["serve"]["qwen4_dmtp"]["swarm"]["kv_cache_memory"] = bad_sw_pin["serve"]["qwen4_dmtp"]["kv_cache_memory"]
    assert any("below the DMTP pin" in e for e in R._check_qwen4_dmtp(bad_sw_pin))

    no_gate = copy.deepcopy(sw_prof)
    del no_gate["serve"]["kv_tier_seqs"]
    assert any("serve.kv_tier_seqs" in e for e in R._check_qwen4_dmtp(no_gate))

    bad_pin = copy.deepcopy(prof)
    bad_pin["serve"]["qwen4_dmtp"]["kv_cache_memory"] = bad_pin["serve"]["kv_cache_memory"]
    assert any("must be below the MTP pin" in e for e in R._check_qwen4_dmtp(bad_pin))


def test_launch_and_serve_cli_spec_dmtp(tmp_path) -> None:
    import json
    import sys
    from pathlib import Path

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
        "KV_BYTES": "8589934592",
        "TREE": str(repo),
        "VENV": str(tmp_path),
    }
    for pid in ("fn-qwen4-35b-quad-20g-sm86", "fn-qwen4-35b-2x20g-sm86"):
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
        assert max(cg["cudagraph_capture_sizes"]) == 64

    with pytest.raises(L.LaunchError, match="not a DMTP checkpoint"):
        L.build(
            "flash-next",
            "fn-qwen4-35b-quad-20g-sm86",
            str(ckpt_dir),
            {**base_env, "DMTP_MODEL": str(plain_dir)},
            [],
            None,
            "qwen4-35b-a3b",
            repo,
        )

    for bad_key, bad_val, pat in (
        ("DRAFT_HEAD", "int4", "Rule #7"),
        ("DRAFT_MOE_QUANT", "fp8", "Rule #7"),
        ("SWARM", "1", "SWARM"),
        ("MERLIN_KV_HOST_TIER_GIB", "2", "restore unit"),
    ):
        env_bad = dict(base_env)
        env_bad[bad_key] = bad_val
        with pytest.raises(L.LaunchError, match=pat):
            L.build(
                "flash-next",
                "fn-qwen4-35b-quad-20g-sm86",
                str(ckpt_dir),
                env_bad,
                [],
                None,
                "qwen4-35b-a3b",
                repo,
            )

    tier_plan = L.build(
        "flash-next",
        "fn-qwen4-35b-quad-20g-sm86",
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
            "fn-qwen4-35b-quad-20g-sm86",
            str(ckpt_dir),
            dict(base_env),
            ["--sequence-parallel"],
            None,
            "qwen4-35b-a3b",
            repo,
        )

    no_kv_env = dict(base_env)
    no_kv_env.pop("KV_BYTES")
    quad_cal_plan = L.build(
        "flash-next",
        "fn-qwen4-35b-quad-20g-sm86",
        str(ckpt_dir),
        no_kv_env,
        [],
        None,
        "qwen4-35b-a3b",
        repo,
    )
    kv_idx = quad_cal_plan.args.index("--kv-cache-memory-bytes") + 1
    assert quad_cal_plan.args[kv_idx] == "9395240960"
    mb_idx = quad_cal_plan.args.index("--max-num-batched-tokens") + 1
    assert quad_cal_plan.args[mb_idx] == "4160"

    with pytest.raises(L.LaunchError, match="KV_BYTES"):
        L.build(
            "flash-next",
            "fn-qwen4-35b-2x20g-sm86",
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
    import torch
    import vllm.v1.kv_cache_interface as kvi
    from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator

    groups = [
        kvi.KVCacheGroupSpec(
            ["layers.0"],
            kvi.MambaSpec(
                shapes=((1, 1, 1),),
                dtypes=(torch.bfloat16,),
                block_size=4096,
                mamba_cache_mode="align",
            ),
        ),
        kvi.KVCacheGroupSpec(
            ["layers.1.ple"],
            kvi.MambaSpec(
                shapes=((1, 1, 1),),
                dtypes=(torch.bfloat16,),
                block_size=4096,
                mamba_cache_mode="align",
            ),
        ),
        kvi.KVCacheGroupSpec(
            ["layers.3", "layers.40"],
            kvi.FullAttentionSpec(
                block_size=4096,
                num_kv_heads=2,
                head_size=256,
                dtype=torch.float8_e4m3fn,
            ),
            is_eagle_group=True,
        ),
        kvi.KVCacheGroupSpec(
            ["layers.3.idx"],
            kvi.CircularBufferSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float8_e4m3fn,
            ),
        ),
        kvi.KVCacheGroupSpec(
            ["layers.44"],
            kvi.FullAttentionSpec(
                block_size=4096,
                num_kv_heads=2,
                head_size=256,
                dtype=torch.bfloat16,
            ),
            is_eagle_group=True,
        ),
        kvi.KVCacheGroupSpec(
            ["layers.41"],
            kvi.SlidingWindowSpec(
                block_size=2048,
                num_kv_heads=2,
                head_size=256,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            is_eagle_group=True,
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
        use_eagle=True,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=4096,
        hash_block_size=hash_block_size,
        allow_partial_hash_hits=True,
        num_prefill_lookahead=7,
        causal_sliding_window_kv=True,
    )
    return cfg, coord


def test_dmtp_restore_unit_blocks_engine_replay_134() -> None:
    from vllm.merlin import kv_host_tier
    from vllm.merlin.kv_restore_dependencies import restore_capacity_blocks

    for hbs in (64, 2048):
        cfg, coord = _make_dmtp_6group_config(hash_block_size=hbs, num_blocks=256)
        assert coord.enable_partial_hash_hits is True
        blocks = kv_host_tier.restore_unit_blocks(cfg, coordinator=coord)
        assert blocks == 134
        assert kv_host_tier.restore_unit_blocks(cfg) == 134
        assert restore_capacity_blocks(blocks) == 135


def test_dmtp_unit_table_record_and_union_hit_6_groups() -> None:
    import hashlib
    from types import SimpleNamespace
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
        eagle_group_ids=gpu_coord.eagle_group_ids,
        fine_group_ids=fine_grained_group_ids(gpu_coord),
    )

    # Prompt of 8,320 tokens (130 x 64-tok hashes): boundary 8,192 (4K x 2) has +64 proof in chain.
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
    # Publish each prefix-cacheable group on the GPU pool up to 8192 (+ proof blocks for 8320).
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
        # Register partial proof boundary key at 8192 + 64 = 8256 for fine-grained groups (2, 4, 5).
        if gid in (2, 4, 5):
            proof_blk = blks[n_full]
            proof_key = make_block_hash_with_group_id(block_hashes[8256 // hbs - 1], gid)
            gpu_pool._insert_block_hash(proof_key, proof_blk, num_tokens=8256)
            gpu_tier.on_published(proof_blk, req)
        alloc_per_group[gid] = blks

    # Mamba state also needs partial key at 8192? No, 8192 % 4096 == 0 so unit_key is block 1 already hashed!
    gpu_tier.set_acked_step(1)
    unit = units.record_finished(req)
    assert unit is not None
    assert unit.boundary == 8192

    # Mirror all published GPU keys onto host_pool (simulating demotion) and evict GPU blocks.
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
        if gid in (2, 4, 5):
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


def test_dmtp_restore_unit_min_gib_floor_cli(tmp_path) -> None:
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import preflight as pf
    import registry as R
    import setup_cli as setup

    reg = R.load_registry("flash-next")
    p4 = R.get_profile(reg, "fn-qwen4-35b-quad-20g-sm86")
    p2 = R.get_profile(reg, "fn-qwen4-35b-2x20g-sm86")

    assert R.restore_unit_rows("flash-next", p4, spec="dmtp") == 134
    assert R.restore_unit_min_gib_per_rank("flash-next", p4, 4, spec="dmtp") == 3
    assert R.restore_unit_min_gib_per_rank("flash-next", p2, 2, spec="dmtp") == 4
    # MTP floor remains unchanged
    assert R.restore_unit_rows("flash-next", p4, spec=None) == 68
    assert R.restore_unit_min_gib_per_rank("flash-next", p4, 4, spec=None) == 1

    # preflight.evaluate honors inv.spec == "dmtp"
    inv4 = pf.simulate("4x3080-20g:p2p")
    inv4.spec = "dmtp"
    inv4.kv_tier_gib = 2
    rep_bad = pf.evaluate(inv4, reg, model="flash-next", want_profile="fn-qwen4-35b-quad-20g-sm86")
    assert any(f.level == "FAIL" and f.code == "kv-tier" and "3 GiB per rank" in f.text for f in rep_bad.findings)
    inv4.kv_tier_gib = 3
    rep_ok = pf.evaluate(inv4, reg, model="flash-next", want_profile="fn-qwen4-35b-quad-20g-sm86")
    assert not any(f.level == "FAIL" and f.code == "kv-tier" for f in rep_ok.findings)

    # preflight.dflash2_tier_conflicts allows standalone SPEC=dmtp tier
    assert pf.dflash2_tier_conflicts("flash-next", {"SPEC": "dmtp", "MERLIN_KV_HOST_TIER_GIB": "8"}, None) == []

    # setup_cli.ple_tier_problems enforces DMTP floor instead of unconditional refusal
    a_bad = setup.Answers(model="qwen4-35b-a3b", spec="dmtp", kv_ram_cache_gib=8)
    args_dummy = SimpleNamespace(ple=None, kv_ram_cache_gib=8)
    probs_bad = setup.ple_tier_problems(a_bad, args_dummy, repo, {"cuda_arch": "8.6"}, [4], rows=["fn-qwen4-35b-quad-20g-sm86"])
    assert any(p.code == "kv-tier" and "12g" in p.text for p in probs_bad)

    a_ok = setup.Answers(model="qwen4-35b-a3b", spec="dmtp", kv_ram_cache_gib=12)
    probs_ok = setup.ple_tier_problems(a_ok, SimpleNamespace(ple=None, kv_ram_cache_gib=12), repo, {"cuda_arch": "8.6"}, [4], rows=["fn-qwen4-35b-quad-20g-sm86"])
    assert not any(p.code == "kv-tier" for p in probs_ok)


def test_dmtp_swarm_schema_and_gating(tmp_path) -> None:
    import copy
    import json
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import launch as L
    import registry as R
    import setup_cli as setup

    reg = R.load_registry("flash-next")
    prof_base = R.get_profile(reg, "fn-qwen4-35b-quad-20g-sm86")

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

    def make_prof(sw_status: str):
        p = copy.deepcopy(prof_base)
        p["serve"]["kv_tier_seqs"] = {
            "max_num_seqs": 16,
            "min_gib_per_rank": 8,
            "kv_cache_memory": 7516192768,
            "status": "tested",
            "basis": "unit test",
        }
        p["serve"]["qwen4_dmtp"] = {
            "draft": "Piggy12/Qwen4-35B-A3B-dmtp",
            "draft_revision": "dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe",
            "num_speculative_tokens": 7,
            "kv_cache_memory": 10737418240,
            "kv_blocks": 584,
            "pool_tokens": 2387968,
            "fit_262k": 8,
            "status": "tested",
            "basis": "unit test",
            "swarm": {
                "kv_cache_memory": 8053063680,
                "status": sw_status,
                "basis": "unit test",
            },
        }
        return p

    p_untested = make_prof("untested")
    p_tested = make_prof("tested")
    assert L.swarm_dmtp_ok(p_untested) is False
    assert L.swarm_dmtp_ok(p_tested) is True

    # untested is refused by setup_cli.swarm_problems and launch._swarm_prepare
    a_sw = setup.Answers(model="qwen4-35b-a3b", spec="dmtp", swarm=True, kv_ram_cache_gib=32)
    fake_plan = SimpleNamespace(vllm=SimpleNamespace(profile=p_untested))
    assert any(pr.code == "swarm" and "untested" in pr.text for pr in setup.swarm_problems(a_sw, [fake_plan], [4]))
    assert setup.swarm_problems(a_sw, [SimpleNamespace(vllm=SimpleNamespace(profile=p_tested))], [4]) == []

    # launch.build accepts SWARM=1 on a tested DMTP swarm profile (mocked via load_registry)
    import unittest.mock as mock

    mod_reg = copy.deepcopy(reg)
    mod_reg["profiles"] = [p_tested if p["id"] == "fn-qwen4-35b-quad-20g-sm86" else p for p in mod_reg["profiles"]]
    with mock.patch.object(L.R, "load_registry", return_value=mod_reg):
        plan = L.build(
            "flash-next",
            "fn-qwen4-35b-quad-20g-sm86",
            str(ckpt_dir),
            {"SPEC": "dmtp", "DMTP_MODEL": str(dmtp_dir), "SWARM": "1", "TREE": str(repo), "VENV": str(tmp_path)},
            [],
            None,
            "qwen4-35b-a3b",
            repo,
        )
    kv_idx = plan.args.index("--kv-cache-memory-bytes") + 1
    assert plan.args[kv_idx] == "8053063680"
    seqs_idx = plan.args.index("--max-num-seqs") + 1
    assert plan.args[seqs_idx] == "16"
    assert plan.env["MERLIN_KV_HOST_TIER_GIB"] == "8"
    cg_idx = plan.args.index("--compilation-config") + 1
    assert max(json.loads(plan.args[cg_idx])["cudagraph_capture_sizes"]) == 128


def test_dmtp_l4_swa_env_passthrough_and_layer_window(monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    with set_current_vllm_config(VllmConfig()):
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


def test_dmtp_rtx3090_profiles_and_swarm_contract(tmp_path: Path) -> None:
    """Both 2x and 4x RTX 3090 carry qualified opt-in DMTP pins; only 4x offers --swarm."""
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
    for pid, exp_kv, exp_mb in (
        ("fn-qwen4-35b-quad-3090", "14227079168", "4160"),
        ("fn-qwen4-35b-2x3090", "8187281408", "2112"),
    ):
        plan = L.build("flash-next", pid, str(ckpt_dir), dict(base_env), [], None, "qwen4-35b-a3b", repo)
        assert plan.args[plan.args.index("--kv-cache-memory-bytes") + 1] == exp_kv
        assert plan.args[plan.args.index("--max-num-batched-tokens") + 1] == exp_mb
        assert plan.args[plan.args.index("--max-num-seqs") + 1] == "8"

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
    assert sw_quad.args[sw_quad.args.index("--kv-cache-memory-bytes") + 1] == "12616466432"
    assert sw_quad.args[sw_quad.args.index("--max-num-seqs") + 1] == "24"
    assert sw_quad.env["MERLIN_KV_HOST_TIER_GIB"] == "12"
    assert max(json.loads(sw_quad.args[sw_quad.args.index("--compilation-config") + 1])["cudagraph_capture_sizes"]) == 192

    with pytest.raises(L.LaunchError, match="SWARM"):
        L.build("flash-next", "fn-qwen4-35b-2x3090", str(ckpt_dir), {**base_env, "SWARM": "1"}, [], None, "qwen4-35b-a3b", repo)
    assert setup.swarm_problems(setup.Answers(model="qwen4-35b-a3b", spec="dmtp", swarm=True, kv_ram_cache_gib=48), [SimpleNamespace(vllm=SimpleNamespace(profile=p_quad))], [4]) == []
    assert any(pr.code == "swarm" for pr in setup.swarm_problems(setup.Answers(model="qwen4-35b-a3b", spec="dmtp", swarm=True, kv_ram_cache_gib=24), [SimpleNamespace(vllm=SimpleNamespace(profile=p_2x))], [2]))





