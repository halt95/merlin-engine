# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch and sm_86 CUDA parity tests for QSA sparse attention."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

try:
    import torch
    import vllm.envs as envs
    from vllm.merlin.envs import read_registered
    from vllm.models.qwen4_exp.common.qsa_config import (
        QSA_TUNED_CAPABILITIES,
        qsa_sparse_warmup_profiles,
        select_qsa_sparse_config,
    )
    from vllm.models.qwen4_exp.nvidia.ops.qsa_launch import qsa_partial_num_stages
except ModuleNotFoundError:
    torch = None


def _is_sm86() -> bool:
    return (
        torch is not None
        and torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() == (8, 6)
    )


@unittest.skipIf(torch is None, "torch/vllm not installed in host Python")
class QsaSm86ConfigTests(unittest.TestCase):
    """Tests for sm_86 QSA dispatch, 1-stage launch, and E4M3 parity."""

    def test_sm86_dispatch_and_other_caps_unchanged(self) -> None:
        self.assertEqual(QSA_TUNED_CAPABILITIES, (86, 90, 120))

        # sm_86 FP8 sametree vs retuned buckets (block_n, num_warps, num_tiles, num_splits).
        expected_sametree = {
            (1, False): (32, 4, 64, 64),
            (6, False): (32, 4, 64, 64),
            (12, False): (32, 4, 64, 64),
            (24, False): (32, 4, 64, 64),
            (32, False): (32, 4, 64, 16),
            (64, False): (32, 4, 64, 8),
            (128, False): (32, 4, 64, 4),
            (256, False): (32, 4, 64, 8),
            (512, True): (64, 4, 32, 4),
            (1024, True): (64, 4, 32, 1),
            (2048, True): (64, 4, 32, 1),
            (2080, False): (64, 4, 32, 1),
            (2080, True): (32, 4, 64, 1),
        }
        expected_retuned = {
            (1, False): (32, 4, 64, 64),
            (4, False): (32, 4, 64, 64),
            (6, False): (32, 4, 64, 64),
            (8, False): (32, 4, 64, 32),
            (10, False): (32, 4, 64, 32),
            (12, False): (32, 4, 64, 16),
            (16, False): (32, 4, 64, 16),
            (24, False): (32, 4, 64, 16),
            (32, False): (32, 4, 64, 16),
            (48, False): (32, 4, 64, 8),
            (64, False): (32, 4, 64, 8),
            (80, False): (32, 4, 64, 8),
            (96, False): (32, 4, 64, 8),
            (128, False): (32, 4, 64, 8),
            (256, False): (32, 4, 64, 8),
            (512, True): (64, 4, 32, 4),
            (1024, True): (64, 4, 32, 1),
            (2048, True): (64, 4, 32, 1),
            (2080, False): (64, 4, 32, 1),
            (2080, True): (32, 4, 64, 1),
            (4096, True): (32, 4, 64, 1),
        }
        for gs in (None, 4, 8, 16):
            for (nr, pf), exp in expected_sametree.items():
                self.assertEqual(
                    select_qsa_sparse_config(
                        nr, 1, pf, 2048, is_fp8=True, capability=86, group_size=gs, sm86_table="auto"
                    ),
                    exp,
                    msg=f"sametree auto mismatch at gs={gs} nr={nr} pf={pf}",
                )
        for gs in (6, 12, 24):
            for (nr, pf), exp in expected_retuned.items():
                self.assertEqual(
                    select_qsa_sparse_config(
                        nr, 1, pf, 2048, is_fp8=True, capability=86, group_size=gs, sm86_table="auto"
                    ),
                    exp,
                    msg=f"retuned auto mismatch at gs={gs} nr={nr} pf={pf}",
                )

        # Explicit overrides win regardless of group_size; invalid table fails closed.
        self.assertEqual(
            select_qsa_sparse_config(
                8, 1, False, 2048, is_fp8=True, capability=86, group_size=12, sm86_table="sametree"
            ),
            (32, 4, 64, 64),
        )
        self.assertEqual(
            select_qsa_sparse_config(
                8, 1, False, 2048, is_fp8=True, capability=86, group_size=8, sm86_table="retuned"
            ),
            (32, 4, 64, 32),
        )
        with self.assertRaises(ValueError):
            select_qsa_sparse_config(
                16, 1, False, 2048, is_fp8=True, capability=86, group_size=12, sm86_table="bogus"
            )

        # Env validation & compile-factor default.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_QWEN4_EXP_SM86_QSA_TABLE", None)
            self.assertEqual(read_registered("VLLM_QWEN4_EXP_SM86_QSA_TABLE"), "auto")
            os.environ["VLLM_QWEN4_EXP_SM86_QSA_TABLE"] = "sametree"
            self.assertEqual(read_registered("VLLM_QWEN4_EXP_SM86_QSA_TABLE"), "sametree")
            os.environ["VLLM_QWEN4_EXP_SM86_QSA_TABLE"] = "retuned"
            self.assertEqual(read_registered("VLLM_QWEN4_EXP_SM86_QSA_TABLE"), "retuned")
            os.environ["VLLM_QWEN4_EXP_SM86_QSA_TABLE"] = "invalid"
            with self.assertRaises(ValueError):
                read_registered("VLLM_QWEN4_EXP_SM86_QSA_TABLE")
        with patch.object(envs, "VLLM_QWEN4_EXP_SM86_QSA_TABLE", "sametree"):
            self.assertEqual(
                select_qsa_sparse_config(8, 1, False, 2048, is_fp8=True, capability=86, group_size=12),
                (32, 4, 64, 64),
            )

        # sm_86 BF16 matches default table (capability=None)
        for nr in (1, 8, 24, 32, 512, 2048, 2080):
            for pf in (False, True):
                self.assertEqual(
                    select_qsa_sparse_config(nr, 1, pf, 2048, is_fp8=False, capability=86),
                    select_qsa_sparse_config(nr, 1, pf, 2048, is_fp8=False, capability=None),
                )

        # None / sm_80 / sm_89 keep exact default table behavior
        self.assertEqual(
            select_qsa_sparse_config(2080, 1, True, 2048, is_fp8=True, capability=None),
            (32, 1, 64, 1),
        )
        self.assertEqual(
            select_qsa_sparse_config(512, 1, True, 2048, is_fp8=True, capability=None),
            (64, 2, 32, 4),
        )
        for cap in (80, 89):
            for nr in (8, 16, 24, 96, 1024, 2080):
                for pf in (False, True):
                    self.assertEqual(
                        select_qsa_sparse_config(nr, 1, pf, 2048, is_fp8=True, capability=cap),
                        select_qsa_sparse_config(nr, 1, pf, 2048, is_fp8=True, capability=None),
                    )
        # stages: 1 across sm_86, unchanged for None/sm_90/sm_120
        self.assertEqual(qsa_partial_num_stages(32, 4, 1, 86), 1)
        self.assertEqual(qsa_partial_num_stages(64, 4, 4, 86), 1)
        self.assertEqual(qsa_partial_num_stages(32, 1, 1, 90), 2)

        profiles_retuned = qsa_sparse_warmup_profiles(
            1, 2048, max_num_rows=4096, max_num_decode_rows=128, is_fp8=True, capability=86, group_size=12, sm86_table="auto"
        )
        profiles_sametree = qsa_sparse_warmup_profiles(
            1, 2048, max_num_rows=4096, max_num_decode_rows=128, is_fp8=True, capability=86, group_size=8, sm86_table="auto"
        )
        self.assertLessEqual(len(profiles_retuned), 8)
        self.assertIn((32, 4, 64, 32), profiles_retuned)
        self.assertNotIn((32, 4, 64, 32), profiles_sametree)
        self.assertNotIn((32, 4, 64, 2), profiles_retuned)
        self.assertIn((64, 4, 32, 4), profiles_retuned)
        self.assertIn((64, 4, 32, 4), profiles_sametree)

    @unittest.skipUnless(_is_sm86(), "Requires sm_86 GPU")
    def test_sm86_e4m3_folded_attention_parity_and_nan(self) -> None:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

        torch.manual_seed(7)
        num_blocks, page_size, num_kv_heads, head_dim = 16, 4096, 1, 256
        topk = 2048
        kv_pool = (
            torch.randn((num_blocks, page_size, num_kv_heads, 2 * head_dim), device="cuda", dtype=torch.float32)
            * 1.4
        ).to(torch.float8_e4m3fn)
        k_cache, v_cache = kv_pool.split(head_dim, dim=-1)
        k_scale = torch.tensor(0.05, device="cuda", dtype=torch.float32)
        v_scale = torch.tensor(0.04, device="cuda", dtype=torch.float32)
        num_requests = 4
        pages_per_req = num_blocks // num_requests
        block_table = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(
            num_requests, pages_per_req
        )
        total_seq = pages_per_req * page_size

        kf = k_cache.to(torch.float32) * k_scale
        vf = v_cache.to(torch.float32) * v_scale
        scale = head_dim**-0.5

        group_cases = (
            (12, ((1, False), (4, False), (8, False), (12, False), (16, False), (24, False), (32, False), (96, False), (128, False), (512, True), (1024, True), (2048, True), (2080, True))),
            (6, ((4, False), (16, False), (96, False), (1024, True), (2048, True))),
            (8, ((4, False), (16, False), (96, False), (1024, True), (2048, True))),
        )
        for group_size, row_cases in group_cases:
            num_heads = num_kv_heads * group_size
            for nrows, use_pf in row_cases:
                q = torch.randn((nrows, num_heads, head_dim), device="cuda", dtype=torch.bfloat16)
                gate = torch.randn((nrows, num_heads, head_dim), device="cuda", dtype=torch.bfloat16)
                row_idx, _ = torch.sort(
                    torch.randint(0, total_seq, (nrows, topk), device="cuda", dtype=torch.int32), dim=-1
                )
                logical_indices = torch.empty((nrows, topk + 1), device="cuda", dtype=torch.int32)
                logical_indices[:, :topk] = row_idx
                logical_indices[:, topk] = topk
                token_to_req = (torch.arange(nrows, device="cuda", dtype=torch.int32) * num_requests) // nrows

                out = qsa_sparse_paged_attention(
                    q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                    use_pf, k_scale=k_scale, v_scale=v_scale, output_gate=gate,
                )
                self.assertTrue(torch.isfinite(out).all())

                sample_rows = [0, nrows // 2, nrows - 1]
                for r in sample_rows:
                    req = int(token_to_req[r].item())
                    toks = logical_indices[r, :topk]
                    pages = block_table[req, toks // page_size]
                    offs = toks % page_size
                    k_sel = kf[pages, offs, 0, :]
                    v_sel = vf[pages, offs, 0, :]
                    probs = torch.softmax((q[r].float() @ k_sel.T) * scale, dim=-1)
                    ref_r = ((probs @ v_sel).bfloat16().float() * torch.sigmoid(gate[r].float())).bfloat16()
                    diff = (out[r].float() - ref_r.float()).abs().max().item()
                    cos = torch.nn.functional.cosine_similarity(
                        out[r].flatten().float().unsqueeze(0), ref_r.flatten().float().unsqueeze(0)
                    ).item()
                    self.assertLess(diff, 2e-3, msg=f"gs={group_size} nrows={nrows} pf={use_pf} r={r} diff={diff}")
                    self.assertGreater(cos, 0.99995, msg=f"gs={group_size} nrows={nrows} pf={use_pf} r={r} cos={cos}")

        # NaN visibility check for E4M3 0x7F and 0xFF through BF16 V dot
        num_heads = num_kv_heads * 12
        v_nan = v_cache.view(torch.uint8).clone()
        v_nan[0, 0, 0, 0] = 0x7F
        v_nan[0, 1, 0, 0] = 0xFF
        q_nan = torch.ones((1, num_heads, head_dim), device="cuda", dtype=torch.bfloat16)
        g_nan = torch.zeros_like(q_nan)
        idx_nan = torch.zeros((1, topk + 1), device="cuda", dtype=torch.int32)
        idx_nan[0, :2] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        idx_nan[0, topk] = 2
        out_nan = qsa_sparse_paged_attention(
            q_nan, k_cache.view(torch.uint8), v_nan, idx_nan, block_table[:1],
            torch.zeros((1,), device="cuda", dtype=torch.int32),
            False, k_scale=k_scale, v_scale=v_scale, output_gate=g_nan,
        )
        self.assertTrue(torch.isnan(out_nan).any())
