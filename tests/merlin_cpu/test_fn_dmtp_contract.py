# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Flash-Next DMTP (`Qwen4DMTPT1DraftModel`, `t1_fusion`)."""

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
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM,
    T1Conditioner,
)
from vllm.models.qwen4_exp.nvidia.model import resolve_dflash_tap
from vllm.transformers_utils.configs import Qwen4DMTPDraftConfig


def _valid_fn_dmtp_dflash_config() -> dict:
    return {
        "block_size": 8,
        "sample_from_anchor": True,
        "mask_token_id": 248077,
        "mask_mode": "shared",
        "is_causal": False,
        "swa_window_size": 2048,
        "full_attention_layer_ids": [],
        "num_target_layers": 48,
        "target_layer_ids": [5, 15, 25, 35, 45],
        "target_hidden_source": "layer_output_mean",
        "target_hidden_size": 2560,
        "fc_in_features": 12800,
        "use_hc": False,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "mtp_prefix": True,
        "mtp_t1_fusion": True,
        "mtp_drop_anchor": False,
        "mtp_t1_residual": True,
        "mtp_t1_input_slot": 1,
        "known_prefix_tokens": 2,
        "mtp_prefix_concat_order": ["T1_embedding", "mtp_t1_hidden"],
        "mtp_fusion_norm_zero_centered_gamma": False,
        "total_proposal_token_count": 8,
        "scored_query_slots": [1, 2, 3, 4, 5, 6, 7],
    }


def _make_fn_spec_config(
    *,
    dflash_overrides: dict | None = None,
    num_speculative_tokens: int = 7,
    draft_lm_head_quant=None,
    draft_lm_head_quantization=None,
    mtp_num_hidden_layers: int = 1,
    num_nextn_predict_layers=None,
    architectures: list[str] | None = None,
) -> SpeculativeConfig:
    dc = _valid_fn_dmtp_dflash_config()
    if dflash_overrides:
        dc.update(dflash_overrides)
    archs = architectures or ["Qwen4DMTPT1DraftModel"]
    draft_hf = SimpleNamespace(
        architectures=archs,
        model_type="qwen4_dmtp_draft",
        vocab_size=248320,
        hidden_size=2560,
        intermediate_size=7680,
        hidden_act="silu",
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=262144,
        rope_theta=10000.0,
        layer_types=["sliding_attention"] * 5,
        sliding_window=2049,
        is_causal=False,
        dflash_config=dc,
    )
    draft_model_cfg = SimpleNamespace(
        architectures=archs,
        speculator_config_class=(
            "vllm.v1.worker.gpu.spec_decode.dflash2.config.DFlash2SpeculatorConfig"
        ),
        hf_config=draft_hf,
        hf_text_config=draft_hf,
        model="Qwen3.8-next-120b-dmtp",
        quantization=None,
        dtype=torch.bfloat16,
        head_dtype=torch.bfloat16,
        max_model_len=262144,
        get_vocab_size=lambda: 248320,
        verify_with_parallel_config=lambda _pc: None,
        compute_hash=lambda: "fn-dmtp-hash",
        to_json_string=lambda: '{"model": "Qwen3.8-next-120b-dmtp"}',
    )
    target_text = SimpleNamespace(
        model_type="qwen4_exp_text",
        num_hidden_layers=48,
        num_nextn_predict_layers=num_nextn_predict_layers,
        mtp_num_hidden_layers=mtp_num_hidden_layers,
    )
    target_cfg = SimpleNamespace(
        hf_config=target_text,
        hf_text_config=target_text,
        get_vocab_size=lambda: 248320,
        get_total_num_hidden_layers=lambda: 48,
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


def test_qwen4_dmtp_draft_config_schema() -> None:
    raw = {
        "architectures": ["Qwen4DMTPT1DraftModel"],
        "model_type": "qwen4_dmtp_draft",
        "hidden_size": 2560,
        "intermediate_size": 7680,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "rope_theta": 10000.0,
        "layer_types": ["sliding_attention"] * 5,
        "sliding_window": 2049,
        "is_causal": False,
        "dflash_config": _valid_fn_dmtp_dflash_config(),
    }
    cfg = Qwen4DMTPDraftConfig.from_dict(raw)
    assert cfg.model_type == "qwen4_dmtp_draft"
    assert cfg.hidden_size == 2560
    assert cfg.dflash_config["mask_mode"] == "shared"

    from vllm.model_executor.models.qwen3_dflash import (
        _dflash_layer_causal,
        dflash_has_any_non_causal,
    )
    from vllm.transformers_utils.configs.eagle import EAGLEConfig

    eagle_cfg = EAGLEConfig(cfg, method="dflash", model_type="eagle")
    assert eagle_cfg.architectures == ["Qwen4DMTPT1DraftModel"]
    assert _dflash_layer_causal(eagle_cfg, 0) is False
    assert dflash_has_any_non_causal(eagle_cfg) is True


def test_fn_dmtp_contract_valid_and_tap() -> None:
    spec = _make_fn_spec_config()
    spec._verify_args()
    assert spec.is_dmtp() is True
    assert spec.dflash_no_block_drop() is False
    assert spec.speculator_config.draft_kv_depends_on_lookahead is True
    assert spec.speculator_config.num_query_tokens == 8
    assert isinstance(spec.compile_factors(), dict)

    vllm_cfg = SimpleNamespace(
        speculative_config=spec,
        model_config=spec.target_model_config,
    )
    assert resolve_dflash_tap(vllm_cfg) == "streams_mean"

    spec_hc_mean = _make_fn_spec_config(
        dflash_overrides={"target_hidden_source": "post_layer_hc_mean"}
    )
    spec_hc_mean._verify_args()
    vllm_cfg_hc = SimpleNamespace(
        speculative_config=spec_hc_mean,
        model_config=spec_hc_mean.target_model_config,
    )
    assert resolve_dflash_tap(vllm_cfg_hc) == "streams_mean"


@pytest.mark.parametrize(
    ("kwargs", "err_sub"),
    [
        ({"draft_lm_head_quant": "int4"}, "BF16"),
        ({"draft_lm_head_quantization": "int8"}, "BF16|not supported"),
        ({"mtp_num_hidden_layers": 0, "num_nextn_predict_layers": None}, "native MTP"),
        ({"dflash_overrides": {"mtp_drop_anchor": True}}, "mtp_drop_anchor"),
        (
            {"dflash_overrides": {"mtp_fusion_norm_zero_centered_gamma": True}},
            "zero_centered_gamma",
        ),
        (
            {"dflash_overrides": {"mtp_prefix_concat_order": ["mtp_t1_hidden", "T1_embedding"]}},
            "concat_order",
        ),
        ({"dflash_overrides": {"scored_query_slots": [1, 2, 3, 4, 5, 6]}}, "scored_query_slots"),
        ({"dflash_overrides": {"mask_mode": "consecutive"}}, "mask_mode"),
        ({"dflash_overrides": {"use_hc": True}}, "use_hc=False"),
    ],
)
def test_fn_dmtp_contract_rejections(kwargs: dict, err_sub: str) -> None:
    spec = _make_fn_spec_config(**kwargs)
    with pytest.raises(ValueError, match=err_sub):
        spec._verify_args()


def test_t1_conditioner_math_and_concat_order(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(42)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        SimpleNamespace(world_size=1, rank_in_group=0, rank=0),
    )
    h, eps = 64, 1e-6
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        cond = T1Conditioner(hidden_size=h, eps=eps, params_dtype=torch.float32)
    with torch.no_grad():
        cond.norm1.weight.copy_(torch.randn(h) + 0.5)
        cond.norm2.weight.copy_(torch.randn(h) - 0.3)
        cond.linear_fc.weight.copy_(torch.randn(h, 2 * h) * 0.1)

    raw_embeds = torch.randn(2 * 8, h, dtype=torch.float32)
    h_mtp = torch.randn(2, h, dtype=torch.float32)

    # Reference standard RMSNorm + [T1_embedding, mtp_t1_hidden] concat
    ref_blocks = raw_embeds.view(2, 8, h).clone()
    t1 = ref_blocks[:, 1]
    n1 = t1 * torch.rsqrt(t1.square().mean(-1, keepdim=True) + eps) * cond.norm1.weight
    n2 = h_mtp * torch.rsqrt(h_mtp.square().mean(-1, keepdim=True) + eps) * cond.norm2.weight
    ref_delta = F.linear(torch.cat((n1, n2), dim=-1), cond.linear_fc.weight)
    ref_blocks[:, 1] = t1 + ref_delta

    # Non-inplace forward via DFlash2Qwen3Model-style wrapper
    delta = cond(raw_embeds.view(2, 8, h)[:, 1].contiguous(), h_mtp)
    assert torch.allclose(delta, ref_delta, atol=1e-6, rtol=1e-6)

    # Confirm concat order sensitivity (swapped order differs)
    swapped = F.linear(torch.cat((n2, n1), dim=-1), cond.linear_fc.weight)
    assert not torch.allclose(delta, swapped, atol=1e-3)


def test_fn_dmtp_start_layer_id_and_model_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_HOST_EMBED_TABLE", "0")
    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        SimpleNamespace(world_size=1, rank_in_group=0, rank=0, cpu_group=None),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state._PP",
        SimpleNamespace(world_size=1, rank_in_group=0, rank=0, is_first_rank=True, is_last_rank=True),
    )
    spec = _make_fn_spec_config()
    spec._verify_args()
    vllm_cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_cfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=torch.bfloat16,
        quantization=None,
        is_mm_prefix_lm=False,
        is_multimodal_model=False,
        disable_cascade_attn=True,
        rswa_window=None,
        is_hybrid=False,
        use_mla=False,
        uses_mrope=False,
        uses_xdrope_dim=0,
        enforce_eager=False,
        hf_config=spec.target_model_config.hf_config,
        hf_text_config=spec.target_model_config.hf_text_config,
        get_vocab_size=lambda: 248320,
        get_total_num_hidden_layers=lambda: 48,
        max_model_len=262144,
    )
    vllm_cfg.speculative_config = spec

    class _DummyAttnImpl:
        supports_quant_query_input = False

        def __init__(self, *args, **kwargs) -> None:
            pass

    class _DummyAttnBackend:
        @staticmethod
        def get_name() -> str:
            return "FLASH_ATTN"

        @staticmethod
        def supports_alibi_sqrt() -> bool:
            return False

        @staticmethod
        def get_impl_cls():
            return _DummyAttnImpl

    monkeypatch.setattr(
        "vllm.model_executor.layers.attention.attention.get_attn_backend",
        lambda *args, **kwargs: _DummyAttnBackend,
    )

    with set_current_vllm_config(vllm_cfg):
        model = DFlash2Qwen3ForCausalLM(vllm_config=vllm_cfg)
    assert isinstance(model.model.mtp_prefix_conditioner, T1Conditioner)
    layer_names = model.get_draft_kv_cache_layer_names()
    assert layer_names[0].startswith("model.layers.49.")
    assert layer_names[-1].startswith("model.layers.53.")
    assert model.get_draft_attn_causal() == [False] * 5

    raw = torch.randn(16, 2560, dtype=torch.bfloat16)
    h_mtp = torch.randn(2, 2560, dtype=torch.bfloat16)
    out_copy = model.apply_mtp_prefix_conditioner(raw, h_mtp, inplace=False)
    out_inp = raw.clone()
    ret_inp = model.apply_mtp_prefix_conditioner(out_inp, h_mtp, inplace=True)
    assert ret_inp.data_ptr() == out_inp.data_ptr()
    assert torch.equal(out_copy, out_inp)


def test_fn_dmtp_cold_experts_exempt() -> None:
    from vllm.merlin import cold_experts

    dummy_drafter = SimpleNamespace(
        config=SimpleNamespace(dflash_config={"mtp_t1_fusion": True})
    )
    assert (
        cold_experts.attach(
            dummy_drafter,
            "/nonexistent/dmtp",
            environ={"MERLIN_COLD_EXPERTS": "bogus.json"},
        )
        == 0
    )


def test_fn_dmtp_restore_unit_rows_70_and_host_row_bytes() -> None:
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import registry as R

    reg = R.load_registry("flash-next")
    p_fn = R.get_profile(reg, "fn-quad-3090")
    p_nop2p = R.get_profile(reg, "fn-quad-3090-nop2p")
    p_q4 = R.get_profile(reg, "fn-qwen4-35b-quad-3090")
    assert p_fn["serve"]["dflash2"]["swarm"]["kv_cache_memory"] == 3628072960
    assert R.restore_unit_rows("flash-next", p_fn, spec="dmtp") == 70
    assert R.restore_unit_rows("flash-next", p_q4, spec="dmtp") == 132
    assert R.host_row_bytes(p_fn, spec="dmtp") == 20971520
    assert R.host_row_bytes(p_nop2p, spec="dmtp") == R.host_row_bytes(p_nop2p)
    assert R.restore_unit_min_gib_per_rank("flash-next", p_fn, 4, spec="dmtp") == 2


def test_fn_dmtp_cli_launch_and_rule7(tmp_path) -> None:
    import json
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import launch as L
    import serve_cli as S
    import setup_cli as setup

    ckpt_dir = tmp_path / "flash-next"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2560,
                "num_hidden_layers": 48,
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )
    dmtp_dir = tmp_path / "Qwen3.8-next-120b-dmtp"
    dmtp_dir.mkdir()
    (dmtp_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4DMTPT1DraftModel"],
                "model_type": "qwen4_dmtp_draft",
                "hidden_size": 2560,
                "dflash_config": {
                    "block_size": 8,
                    "scored_query_slots": [1, 2, 3, 4, 5, 6, 7],
                    "target_layer_ids": [5, 15, 25, 35, 45],
                    "mtp_t1_fusion": True,
                    "mtp_prefix": True,
                    "mtp_t1_residual": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (dmtp_dir / "model-00001-of-00001.safetensors").write_bytes(b"")
    assert S.dmtp_missing(dmtp_dir, model="flash-next") == []

    table = json.loads((repo / "release" / "download-sizes.json").read_text(encoding="utf-8"))
    assert setup.dflash2_list("flash-next", spec="dmtp") == "models/flash-next/dmtp.sha256"
    entry = setup.dflash2_entry(table, "flash-next", spec="dmtp")
    assert entry["repo"] == "Piggy12/Qwen3.8-next-120b-dmtp"
    assert (repo / "models" / "flash-next" / "dmtp.sha256").is_file()

    assert S._spec_env(SimpleNamespace(spec="dmtp"), "flash-next", ckpt=str(ckpt_dir)) == {
        "SPEC": "dmtp",
        "DMTP_MODEL": str(dmtp_dir),
    }
    with pytest.raises(S.CliError, match="only available for flash-next and Qwen4-35B-A3B"):
        S._spec_env(SimpleNamespace(spec="dmtp"), "swift1.5", ckpt=str(ckpt_dir))

    plan_pin = L.build(
        "flash-next",
        "fn-quad-3090",
        str(ckpt_dir),
        {
            "SPEC": "dmtp",
            "DMTP_MODEL": str(dmtp_dir),
            "VENV": str(tmp_path),
            "TREE": str(repo),
        },
        checkpoint="flash-next",
        repo=repo,
    )
    assert plan_pin.args[plan_pin.args.index("--kv-cache-memory-bytes") + 1] == "3082813440"
    assert plan_pin.args[plan_pin.args.index("--max-num-batched-tokens") + 1] == "2112"
    assert plan_pin.env.get("VLLM_MERLIN_DRAFT_HEAD_KERNEL") is None
    assert plan_pin.env.get("VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD") == "1"

    plan_dmtp_swarm = L.build(
        "flash-next",
        "fn-quad-3090",
        str(ckpt_dir),
        {
            "SPEC": "dmtp",
            "SWARM": "1",
            "MERLIN_KV_HOST_TIER_GIB": "12",
            "DMTP_MODEL": str(dmtp_dir),
            "VENV": str(tmp_path),
            "TREE": str(repo),
        },
        checkpoint="flash-next",
        repo=repo,
    )
    assert plan_dmtp_swarm.args[plan_dmtp_swarm.args.index("--kv-cache-memory-bytes") + 1] == "2495610880"
    assert plan_dmtp_swarm.args[plan_dmtp_swarm.args.index("--max-num-seqs") + 1] == "24"

    plan = L.build(
        "flash-next",
        "fn-quad-3090",
        str(ckpt_dir),
        {
            "SPEC": "dmtp",
            "DMTP_MODEL": str(dmtp_dir),
            "KV_BYTES": "2500000000",
            "VENV": str(tmp_path),
            "TREE": str(repo),
        },
        checkpoint="flash-next",
        repo=repo,
    )
    spec_idx = plan.args.index("--speculative-config")
    spec_arg = json.loads(plan.args[spec_idx + 1])
    assert spec_arg == {
        "method": "dflash",
        "model": str(dmtp_dir),
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
        "kv_cache_dtype": "auto",
    }
    with pytest.raises(L.LaunchError, match="Rule #7"):
        L.build(
            "flash-next",
            "fn-quad-3090",
            str(ckpt_dir),
            {
                "SPEC": "dmtp",
                "DMTP_MODEL": str(dmtp_dir),
                "KV_BYTES": "2500000000",
                "DRAFT_HEAD": "int4",
                "VENV": str(tmp_path),
                "TREE": str(repo),
            },
            checkpoint="flash-next",
            repo=repo,
        )
