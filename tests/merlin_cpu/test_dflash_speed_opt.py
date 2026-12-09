"""CPU unit tests for standalone DFlash / DFlash2 speed optimizations."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.merlin import envs as merlin_envs
from vllm.merlin.dflash_sm86_linear import (
    Sm86DraftLMHeadProxy,
    Sm86DraftLinearMethod,
    install_sm86_draft_linear,
    should_route_sm86_draft_linear,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)

M_GRID = (1, 5, 6, 7, 8, 16, 48, 56, 64)


def test_merlin_env_switches_and_compile_factors(monkeypatch: pytest.MonkeyPatch):
    for name in ("MERLIN_FA2_TRITON_SPLITKV", "MERLIN_DFLASH_SM86_LINEAR"):
        monkeypatch.delenv(name, raising=False)
        assert merlin_envs.MERLIN_ENV[name]() is True
        assert name in merlin_envs.MERLIN_IGNORED
        monkeypatch.setenv(name, "0")
        assert merlin_envs.MERLIN_ENV[name]() is False
        monkeypatch.setenv(name, "1")
        assert merlin_envs.MERLIN_ENV[name]() is True
        monkeypatch.setenv(name, "maybe")
        with pytest.raises(ValueError):
            merlin_envs.MERLIN_ENV[name]()
        monkeypatch.delenv(name, raising=False)

    factors_on: dict[str, object] = {}
    merlin_envs.add_merlin_compile_factors(factors_on)
    assert factors_on.get("MERLIN_DFLASH_SM86_LINEAR") is True
    assert "MERLIN_FA2_TRITON_SPLITKV" not in factors_on

    monkeypatch.setenv("MERLIN_DFLASH_SM86_LINEAR", "0")
    factors_off: dict[str, object] = {}
    merlin_envs.add_merlin_compile_factors(factors_off)
    assert "MERLIN_DFLASH_SM86_LINEAR" not in factors_off


def test_should_route_sm86_draft_linear_shape_table():
    eligible_shapes = (
        (124160, 2048),
        (62080, 2048),
        (6144, 2048),
        (3072, 2048),
        (2048, 3072),
        (1280, 2048),
        (2048, 1024),
        (2048, 10240),
        (4096, 2048),
        (2560, 2048),
        (2048, 256),
    )
    for n, k in eligible_shapes:
        for m in (1, 5, 6, 7, 8, 16):
            assert should_route_sm86_draft_linear(m, n, k) == "det"
        for m in (17, 32, 48, 56, 64):
            assert should_route_sm86_draft_linear(m, n, k) == "cublas"

    # Skinny N < 1024 and wide skinny-K (8192, 256) stay cuBLAS for all M
    for n, k in ((512, 2048), (256, 2048), (256, 8192), (8192, 256)):
        for m in M_GRID + (17, 32):
            assert should_route_sm86_draft_linear(m, n, k) == "cublas"


def test_lm_head_proxy_zero_copy_and_non_mutating():
    orig_qm = UnquantizedLinearMethod()
    w = nn.Parameter(torch.zeros((62080, 2048), dtype=torch.bfloat16), requires_grad=False)
    lm_head = SimpleNamespace(
        weight=w,
        quant_method=orig_qm,
        tp_size=2,
        org_vocab_size=248320,
    )
    proxy = Sm86DraftLMHeadProxy(lm_head)
    assert proxy.weight is w
    assert proxy.tp_size == 2
    assert proxy.org_vocab_size == 248320
    assert lm_head.quant_method is orig_qm
    assert proxy.quant_method is not orig_qm


def test_install_skips_gated_residual_and_wraps_eligible(monkeypatch: pytest.MonkeyPatch):
    class _ToyLinear(LinearBase):
        def __init__(self, in_f: int, out_f: int) -> None:
            nn.Module.__init__(self)
            self.weight = nn.Parameter(
                torch.zeros((out_f, in_f), dtype=torch.bfloat16), requires_grad=False
            )
            self.bias = None
            self.quant_method = UnquantizedLinearMethod()

    class GatedResidual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = _ToyLinear(256, 8192)

    class ToyDraft(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = _ToyLinear(10240, 2048)
            self.kproj = _ToyLinear(2048, 512)
            self.hc = GatedResidual()

    toy = ToyDraft()
    monkeypatch.setattr(
        "vllm.merlin.dflash_sm86_linear.sm86_draft_linear_enabled", lambda: True
    )
    count = install_sm86_draft_linear(toy)
    assert count == 1
    assert isinstance(toy.fc.quant_method, Sm86DraftLinearMethod)
    assert type(toy.kproj.quant_method) is UnquantizedLinearMethod
    assert type(toy.hc.up.quant_method) is UnquantizedLinearMethod


def test_launch_passthrough_and_flash_attn_guard():
    import importlib.util
    import sys
    from pathlib import Path

    tools_dir = str(Path(__file__).resolve().parents[2] / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import launch

    assert "MERLIN_FA2_TRITON_SPLITKV" in launch.FN_ENGINE_PASSTHROUGH
    assert "MERLIN_DFLASH_SM86_LINEAR" in launch.FN_ENGINE_PASSTHROUGH

    spec = importlib.util.find_spec("vllm.v1.attention.backends.flash_attn")
    assert spec is not None and spec.origin is not None
    flash_attn_src = Path(spec.origin).read_text(encoding="utf-8")
    assert "self.head_size_v" not in flash_attn_src


def test_four_card_topk_plan_pack_and_check_config():
    from vllm.config.compilation import CUDAGraphMode
    from vllm.merlin import four_card_draft_head as fcdh
    from vllm.merlin.four_card_draft_head_plan import TopKStepPlan, plan_topk_step

    assert plan_topk_step(0, 7, (7,)) is None
    assert plan_topk_step(1, 0, (7,)) is None
    assert plan_topk_step(9, 7, (7,)) is None
    assert plan_topk_step(4, 7, ()) is None
    assert plan_topk_step(1, 7, (7,)) == TopKStepPlan(pass_rows=(7,))
    assert plan_topk_step(8, 7, (7,)) == TopKStepPlan(pass_rows=(56,))

    # Bit-exact BF16 + vocab ID roundtrip (incl. -inf, -0.0, negative values, max ID)
    vals = torch.tensor(
        [[-float("inf"), -0.0, -3.5, 0.0, 12.25, 65000.0]], dtype=torch.bfloat16
    )
    ids = torch.tensor([[0, 1, 62080, 124159, 186240, 248319]], dtype=torch.int64)
    packed = fcdh._pack_topk(vals, ids)
    assert packed.dtype == torch.int64
    uvals, uids = fcdh._unpack_topk(packed)
    assert uvals.dtype == torch.bfloat16
    assert torch.equal(uvals.view(torch.int16), vals.view(torch.int16))
    assert torch.equal(uids, ids)

    # Quarter top-16 merge matches full-shard top-16
    logits_q0 = torch.randn((4, 128), dtype=torch.bfloat16)
    logits_q1 = torch.randn((4, 128), dtype=torch.bfloat16)
    full = torch.cat([logits_q0, logits_q1], dim=-1)
    fv, _ = torch.topk(full, 16, dim=-1)
    v0, i0 = torch.topk(logits_q0, 16, dim=-1)
    v1, i1 = torch.topk(logits_q1, 16, dim=-1)
    pv1, pi1 = fcdh._unpack_topk(fcdh._pack_topk(v1, i1 + 128))
    mv, msel = torch.topk(torch.cat([v0, pv1], dim=-1), 16, dim=-1)
    mi = torch.cat([i0, pi1], dim=-1).gather(-1, msel)
    assert torch.equal(mv, fv)
    assert torch.equal(full.gather(-1, mi), mv)

    dflash_spec = SimpleNamespace(
        method="dflash",
        num_speculative_tokens=7,
        rejection_sample_method="block",
        use_local_argmax_reduction=False,
        draft_lm_head_quant=None,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dflash_config={"selector_top_k": 16})
        ),
        uses_dynamic_speculative_decoding=lambda: False,
    )
    assert fcdh._dflash_topk_config(dflash_spec) == ((7,), 16)

    good_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_dbo=False,
        ),
        lora_config=None,
        speculative_config=dflash_spec,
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
    assert fcdh.check_config(good_cfg) == ()

    bad_pp = SimpleNamespace(
        **{
            **good_cfg.__dict__,
            "parallel_config": SimpleNamespace(
                **{**good_cfg.parallel_config.__dict__, "pipeline_parallel_size": 1}
            ),
        }
    )
    with pytest.raises(ValueError, match="pipeline parallel 2"):
        fcdh.check_config(bad_pp)

    bad_head = SimpleNamespace(
        **{
            **good_cfg.__dict__,
            "model_config": SimpleNamespace(
                dtype=torch.bfloat16,
                head_dtype=torch.float16,
                get_vocab_size=lambda: 248320,
            ),
        }
    )
    with pytest.raises(ValueError, match="BF16 head"):
        fcdh.check_config(bad_head)


def test_four_card_head_skips_stage0_on_suffix_step():
    import importlib.util
    from pathlib import Path

    from vllm.merlin import qwen4_suffix_draft as sd

    assert sd.propose_is_suffix(True, 7, 7, 7) is True
    assert sd.propose_is_suffix(False, 7, 7, 7) is False
    assert sd.propose_is_suffix(True, 7, 7, 7, dummy=True) is False
    assert sd.propose_is_suffix(True, 0, 7, 7) is False

    spec = importlib.util.find_spec("vllm.v1.worker.gpu.model_runner")
    assert spec is not None and spec.origin is not None
    src = Path(spec.origin).read_text(encoding="utf-8")
    assert "merlin_suffix_step: bool = False" in src
    assert "qwen4_suffix_propose_is_suffix" in src
    assert "and not merlin_suffix_step" in src

