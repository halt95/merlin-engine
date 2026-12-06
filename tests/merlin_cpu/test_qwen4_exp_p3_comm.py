# SPDX-License-Identifier: Apache-2.0
"""CPU and GPU parity tests for Qwen4Exp Phase 3 communication eliminations."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


def _find_repo_root() -> Path:
    candidates = [*Path(__file__).resolve().parents, Path.cwd(), *(Path(p) for p in sys.path if p)]
    for cand in candidates:
        if (cand / "vllm" / "merlin" / "envs.py").is_file():
            return cand
    raise FileNotFoundError("Could not locate repo root containing vllm/merlin/envs.py")


_REPO_ROOT = _find_repo_root()

try:
    import torch
    import vllm.merlin.envs as merlin_envs
    from vllm.merlin import inkling2_argmax
    from vllm.merlin.vocab_parallel_argmax import (
        NAN_LEGACY,
        NAN_REJECTION,
        NAN_SAMPLER,
        argmax_from_pairs,
        local_argmax_pair,
    )
    from vllm.model_executor.layers.linear import ReplicatedLinear
except ModuleNotFoundError:
    torch = None


def _make_runner(
    *,
    arch: str | None = None,
    vocab_parallel_argmax_env: str | None = None,
    tp_size: int = 2,
    module_name: str = "vllm.models.qwen4_exp.nvidia.model",
):
    class _DummyModel:
        pass

    _DummyModel.__name__ = arch or "DummyModel"
    _DummyModel.__module__ = module_name
    model = _DummyModel()
    if vocab_parallel_argmax_env is not None:
        model.vocab_parallel_argmax_env = vocab_parallel_argmax_env
    model.compute_greedy_tokens = lambda rows, nan_mode="legacy": rows[:, 0].long()
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architectures=[arch] if arch else []),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )
    return SimpleNamespace(model=model, vllm_config=vllm_cfg)


class Qwen4ExpP3CommStaticTests(unittest.TestCase):
    """Pure-Python checks that run cleanly with or without torch installed."""

    def test_env_registration_and_compile_factor_policy(self) -> None:
        envs_src = (_REPO_ROOT / "vllm" / "merlin" / "envs.py").read_text()
        self.assertIn("VLLM_QWEN4_EXP_MTP_REPLICATED_FC: bool = True", envs_src)
        self.assertIn("MERLIN_QWEN4_EXP_TARGET_ARGMAX: bool = True", envs_src)
        self.assertIn('"VLLM_QWEN4_EXP_MTP_REPLICATED_FC": lambda:', envs_src)
        self.assertIn('"MERLIN_QWEN4_EXP_TARGET_ARGMAX": lambda:', envs_src)

        ignored_section = (
            envs_src.split("MERLIN_IGNORED: frozenset[str] = frozenset(", 1)[1]
            .split("\n)", 1)[0]
        )
        self.assertNotIn("VLLM_QWEN4_EXP_MTP_REPLICATED_FC", ignored_section)
        self.assertIn('"MERLIN_QWEN4_EXP_TARGET_ARGMAX"', ignored_section)

    def test_model_and_mtp_wiring_present(self) -> None:
        mtp_src = (
            _REPO_ROOT / "vllm" / "models" / "qwen4_exp" / "nvidia" / "mtp.py"
        ).read_text()
        model_src = (
            _REPO_ROOT / "vllm" / "models" / "qwen4_exp" / "nvidia" / "model.py"
        ).read_text()
        self.assertIn("ReplicatedLinear", mtp_src)
        self.assertIn("VLLM_QWEN4_EXP_MTP_REPLICATED_FC", mtp_src)
        self.assertIn(
            'vocab_parallel_argmax_env = "MERLIN_QWEN4_EXP_TARGET_ARGMAX"', model_src
        )
        self.assertEqual(model_src.count("def compute_greedy_tokens("), 2)


@unittest.skipIf(torch is None, "torch/vllm not installed in host Python")
class Qwen4ExpP3CommRuntimeTests(unittest.TestCase):
    """Runtime env validation, family isolation, and numeric parity tests."""

    def test_merlin_env_defaults_strict_validation_and_ignored(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "VLLM_QWEN4_EXP_MTP_REPLICATED_FC",
                "MERLIN_QWEN4_EXP_TARGET_ARGMAX",
            )
        }
        with patch.dict(os.environ, clean_env, clear=True):
            self.assertTrue(
                merlin_envs.read_registered("VLLM_QWEN4_EXP_MTP_REPLICATED_FC")
            )
            self.assertTrue(
                merlin_envs.read_registered("MERLIN_QWEN4_EXP_TARGET_ARGMAX")
            )

        with patch.dict(
            os.environ, {"VLLM_QWEN4_EXP_MTP_REPLICATED_FC": "invalid"}, clear=False
        ):
            with self.assertRaises(ValueError):
                merlin_envs.read_registered("VLLM_QWEN4_EXP_MTP_REPLICATED_FC")

        with patch.dict(
            os.environ, {"VLLM_QWEN4_EXP_MTP_REPLICATED_FC": "2"}, clear=False
        ):
            with self.assertLogs("vllm.merlin.envs", level="WARNING"):
                self.assertTrue(
                    merlin_envs.read_registered("VLLM_QWEN4_EXP_MTP_REPLICATED_FC")
                )

        with patch.dict(
            os.environ, {"MERLIN_QWEN4_EXP_TARGET_ARGMAX": "yes"}, clear=False
        ):
            with self.assertRaises(ValueError):
                merlin_envs.read_registered("MERLIN_QWEN4_EXP_TARGET_ARGMAX")

        self.assertIn("VLLM_QWEN4_EXP_MTP_REPLICATED_FC", merlin_envs.MERLIN_ENV)
        self.assertIn("MERLIN_QWEN4_EXP_TARGET_ARGMAX", merlin_envs.MERLIN_ENV)
        self.assertNotIn("VLLM_QWEN4_EXP_MTP_REPLICATED_FC", merlin_envs.MERLIN_IGNORED)
        self.assertIn("MERLIN_QWEN4_EXP_TARGET_ARGMAX", merlin_envs.MERLIN_IGNORED)

    def test_target_argmax_family_isolation_and_tp_gate(self) -> None:
        q4_runner = _make_runner(
            arch="Qwen4ExpForConditionalGeneration",
            vocab_parallel_argmax_env="MERLIN_QWEN4_EXP_TARGET_ARGMAX",
            tp_size=2,
        )
        q4_tp1 = _make_runner(
            arch="Qwen4ExpForConditionalGeneration",
            vocab_parallel_argmax_env="MERLIN_QWEN4_EXP_TARGET_ARGMAX",
            tp_size=1,
        )
        hy4_runner = _make_runner(
            arch="HYV4FlashForCausalLM",
            vocab_parallel_argmax_env="MERLIN_HY4_TARGET_ARGMAX",
            tp_size=4,
            module_name="vllm.models.hy_v4_flash.nvidia.model",
        )
        ink_runner = _make_runner(
            arch="Inkling2ForConditionalGeneration",
            vocab_parallel_argmax_env=None,
            tp_size=4,
            module_name="vllm.models.inkling2.nvidia.model",
        )

        # Default state: Qwen4Exp active on TP>1 only; Hy4 off unless enabled; Inkling2 unaffected.
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "MERLIN_HY4_TARGET_ARGMAX",
                "MERLIN_QWEN4_EXP_TARGET_ARGMAX",
            )
        }
        with patch.dict(os.environ, clean_env, clear=True):
            self.assertTrue(inkling2_argmax.vocab_parallel_argmax_enabled(q4_runner))
            self.assertFalse(inkling2_argmax.vocab_parallel_argmax_enabled(q4_tp1))
            self.assertFalse(inkling2_argmax.vocab_parallel_argmax_enabled(hy4_runner))
            self.assertFalse(inkling2_argmax._is_inkling2_model(q4_runner))
            self.assertFalse(inkling2_argmax._is_hy4_model(q4_runner))
            self.assertTrue(inkling2_argmax._is_inkling2_model(ink_runner))

        # Flipping Hy4 does not affect Qwen4Exp, and turning Qwen4Exp off leaves Hy4 unchanged.
        with patch.dict(
            os.environ,
            {
                "MERLIN_HY4_TARGET_ARGMAX": "1",
                "MERLIN_QWEN4_EXP_TARGET_ARGMAX": "0",
            },
            clear=False,
        ):
            self.assertFalse(inkling2_argmax.vocab_parallel_argmax_enabled(q4_runner))
            self.assertTrue(inkling2_argmax.vocab_parallel_argmax_enabled(hy4_runner))

    def test_qwen4_try_vocab_parallel_sample_passes_nan_mode(self) -> None:
        observed_modes: list[str] = []

        q4_runner = _make_runner(
            arch="Qwen4ExpForConditionalGeneration",
            vocab_parallel_argmax_env="MERLIN_QWEN4_EXP_TARGET_ARGMAX",
            tp_size=2,
        )

        def _compute(rows: torch.Tensor, nan_mode: str = "legacy") -> torch.Tensor:
            observed_modes.append(nan_mode)
            return torch.full((rows.shape[0],), 42, dtype=torch.int64)

        q4_runner.model.compute_greedy_tokens = _compute

        from vllm.v1.worker.gpu.sample.sampler import Sampler
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        dummy_sampler = object.__new__(Sampler)
        dummy_sampler.compute_nans = False
        dummy_sampler.return_sampling_mask = False
        dummy_sampler.trace_replay_state = None
        dummy_sampler.needs_logits_processing = np.zeros(4, dtype=bool)
        dummy_sampler.sampling_states = SimpleNamespace(
            temperature=SimpleNamespace(np=np.zeros(4, dtype=np.float32)),
            top_k=SimpleNamespace(np=np.full(4, 248320, dtype=np.int32)),
            top_p=SimpleNamespace(np=np.ones(4, dtype=np.float32)),
            min_p=SimpleNamespace(np=np.zeros(4, dtype=np.float32)),
            vocab_size=248320,
        )
        dummy_sampler.get_logprobs_dims = lambda indices: None
        dummy_sampler.req_states = SimpleNamespace(
            prefill_len=SimpleNamespace(gpu=torch.zeros(4, dtype=torch.int32))
        )

        dummy_rej = object.__new__(RejectionSampler)
        dummy_rej.enable_adaptive_verification = False
        dummy_rej.synthetic_conditional_rates = None
        dummy_rej.use_block_verification = False
        dummy_rej.fly_window_size = 0
        dummy_rej.watermark_key = None
        dummy_rej.step_keyed_rng = False
        dummy_rej.residual_diag = None
        dummy_rej.num_speculative_steps = 3

        q4_runner.sampler = dummy_sampler
        q4_runner.prompt_logprobs_worker = None
        q4_runner.batch_sharder = None
        q4_runner.rejection_sampler = dummy_rej
        q4_runner.vllm_config.lora_config = None

        hidden = torch.zeros((4, 16), dtype=torch.bfloat16)
        batch_no_verify = SimpleNamespace(
            num_reqs=1,
            num_draft_tokens=0,
            has_structured_output_reqs=False,
            idx_mapping=torch.tensor([0], dtype=torch.int32),
            idx_mapping_np=np.array([0], dtype=np.int64),
            logits_indices=torch.tensor([0], dtype=torch.int64),
            cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
            cu_num_logits_np=np.array([0, 1], dtype=np.int64),
            seq_lens=torch.tensor([10], dtype=torch.int32),
        )
        batch_verify = SimpleNamespace(
            num_reqs=1,
            num_draft_tokens=3,
            has_structured_output_reqs=False,
            idx_mapping=torch.tensor([0], dtype=torch.int32),
            idx_mapping_np=np.array([0], dtype=np.int64),
            logits_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            cu_num_logits=torch.tensor([0, 4], dtype=torch.int32),
            cu_num_logits_np=np.array([0, 4], dtype=np.int64),
            seq_lens=torch.tensor([10], dtype=torch.int32),
            input_ids=torch.zeros((4,), dtype=torch.int64),
            positions=torch.arange(4, dtype=torch.int64),
            expanded_idx_mapping=torch.zeros((4,), dtype=torch.int32),
            expanded_local_pos=torch.arange(4, dtype=torch.int32),
        )

        with patch.dict(os.environ, {"MERLIN_QWEN4_EXP_TARGET_ARGMAX": "1"}):
            with patch(
                "vllm.v1.worker.gpu.input_batch.get_num_sampled_and_rejected",
                side_effect=lambda c, *_args: (c, torch.zeros_like(c)),
            ):
                inkling2_argmax.try_vocab_parallel_sample(
                    q4_runner, hidden, batch_no_verify, None
                )
                with patch(
                    "vllm.v1.worker.gpu.spec_decode.rejection_sampler.gather_draft_sampled",
                    return_value=(torch.full((4,), 42, dtype=torch.int64), None),
                ):
                    inkling2_argmax.try_vocab_parallel_sample(
                        q4_runner, hidden, batch_verify, None
                    )

        self.assertEqual(observed_modes, [NAN_SAMPLER, NAN_REJECTION])

    def test_replicated_linear_and_vocab_parallel_argmax_parity(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(0)
        h = 2560
        full_w = torch.randn((h, h), dtype=torch.bfloat16, device=device) * 0.02

        # ReplicatedLinear [H, H] matches ColumnParallelLinear TP2/TP4 gathered output within 1 BF16 ULP.
        with patch(
            "vllm.distributed.parallel_state._TP",
            SimpleNamespace(rank_in_group=0, world_size=4),
        ):
            layer = ReplicatedLinear(
                h,
                h,
                bias=False,
                return_bias=False,
                params_dtype=torch.bfloat16,
            ).to(device)
            layer.weight_loader(layer.weight, full_w)

        for m in (1, 3, 4, 8, 16, 32):
            x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
            rep_out = layer(x)
            sharded = torch.cat(
                [torch.nn.functional.linear(x, chunk) for chunk in full_w.chunk(4, dim=0)],
                dim=-1,
            )
            ref_f32 = torch.nn.functional.linear(x.float(), full_w.float())
            self.assertTrue(
                torch.allclose(rep_out, sharded, atol=2e-2, rtol=2e-2),
                msg=f"ReplicatedLinear vs sharded diverged at M={m}",
            )
            max_abs = float((rep_out.float() - ref_f32).abs().max().item())
            self.assertLessEqual(
                max_abs,
                0.03125,
                msg=f"ReplicatedLinear max_abs={max_abs} > 0.03125 at M={m}",
            )

        # Sharded vocab-parallel argmax bit-exact parity incl. ties and all-NaN 1024-blocks.
        vocab = 248320
        for tp in (2, 4):
            shard_w = vocab // tp
            logits = torch.randn((6, vocab), dtype=torch.bfloat16, device=device)
            # Force cross-shard equal tie on row 1
            logits[1, 17] = torch.tensor(3.5, dtype=torch.bfloat16, device=device)
            logits[1, shard_w + 99] = torch.tensor(
                3.5, dtype=torch.bfloat16, device=device
            )
            # Force a whole 1024-aligned all-NaN block on row 2 inside shard 1, with valid logits on shard 0
            aligned_start = ((shard_w + 1023) // 1024) * 1024
            logits[2, aligned_start : aligned_start + 1024] = float("nan")
            # Force all-NaN across an entire row (row 3)
            logits[3, :] = float("nan")

            # Clean rows (0, 1 ties, 4, 5): match full-vocab argmax exactly
            pairs = torch.cat(
                [
                    local_argmax_pair(
                        logits[:, r * shard_w : (r + 1) * shard_w], r * shard_w, vocab
                    )
                    for r in range(tp)
                ],
                dim=-1,
            )
            got_rej = argmax_from_pairs(pairs, NAN_REJECTION)
            got_smp = argmax_from_pairs(pairs, NAN_SAMPLER)
            ref_clean = logits.float().argmax(dim=-1)
            for row in (0, 1, 4, 5):
                self.assertEqual(int(got_rej[row]), int(ref_clean[row]))
                self.assertEqual(int(got_smp[row]), int(ref_clean[row]))
            # Sampler: first all-NaN 1024-block's last ID wins; Rejection: -inf fallback selects valid token
            self.assertEqual(int(got_smp[2]), aligned_start + 1023)
            self.assertEqual(int(got_rej[3]), 1023)
