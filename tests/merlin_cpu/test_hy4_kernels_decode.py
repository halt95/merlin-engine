# SPDX-License-Identifier: Apache-2.0
"""Unit and CUDA parity tests for Hy4 sparse/SWA decode split tuning and P_MODE."""

from __future__ import annotations

import math
import os
import unittest
from unittest import mock

try:
    import torch
    from vllm.merlin import envs as merlin_envs
    from vllm.merlin import hy4_backend as hb
    from vllm.merlin import hy4_kernels as hk
except ModuleNotFoundError:
    torch = None
    merlin_envs = None
    hb = None
    hk = None


@unittest.skipIf(
    torch is None or hk is None or hb is None or merlin_envs is None,
    "torch/vllm not installed in host Python",
)
class Hy4KernelsDecodeTests(unittest.TestCase):
    """Tests for ``decode_splits``, ``swa_decode_splits``, ``P_MODE``, and SWA bypass."""

    def test_decode_splits_one_wave_per_sm_and_tile_cap(self) -> None:
        expected_hg1 = {
            68: {1: 32, 4: 16, 6: 8, 8: 8, 12: 4, 16: 4, 24: 2, 32: 2, 48: 2, 64: 2},
            82: {1: 32, 4: 16, 6: 8, 8: 8, 12: 4, 16: 4, 24: 2, 32: 2, 48: 2, 64: 2},
            108: {1: 32, 4: 16, 6: 16, 8: 8, 12: 8, 16: 4, 24: 4, 32: 2, 48: 2, 64: 2},
            128: {1: 32, 4: 32, 6: 16, 8: 16, 12: 8, 16: 8, 24: 4, 32: 4, 48: 2, 64: 2},
        }
        for sms, table in expected_hg1.items():
            for rows, want in table.items():
                got = hk.decode_splits(rows, head_groups=1, k=2048, sms=sms)
                self.assertEqual(got, want, f"sms={sms} rows={rows}: got {got}, want {want}")
                self.assertLessEqual(rows * got, max(sms, rows * 2))

        # Small top-k tile cap: k=64, block_n=32 -> at most 2 splits.
        self.assertEqual(hk.decode_splits(1, head_groups=1, k=64, sms=82, block_n=32), 2)
        self.assertEqual(hk.decode_splits(1, head_groups=1, k=16, sms=82, block_n=32), 1)

    def test_swa_decode_splits_targets_underfilled_waves_within_workspace(self) -> None:
        expected_hg1 = {4: 8, 8: 8, 12: 4, 16: 4, 24: 2, 32: 2, 48: 4, 64: 1}
        expected_hg2 = {8: 4, 16: 2, 32: 1, 48: 1}
        for sms in (68, 82):
            for t, want in expected_hg1.items():
                got = hk.swa_decode_splits(t, head_groups=1, k=512, sms=sms)
                self.assertEqual(got, want, f"hg=1 sms={sms} t={t}: got {got}, want {want}")
                self.assertLessEqual(t * got, 248)

            # TP2 SWA (h=32 -> head_groups=2) caps splits to 1xSM wave within workspace.
            for t, want in expected_hg2.items():
                got = hk.swa_decode_splits(t, head_groups=2, k=512, sms=sms)
                self.assertEqual(got, want, f"hg=2 sms={sms} t={t}: got {got}, want {want}")
                self.assertLessEqual(t * got, 248)

            # Small k (<=256) never overrides stock defaults.
            self.assertIsNone(hk.swa_decode_splits(32, head_groups=1, k=256, sms=sms))

    def test_sparse_decode_settings_and_env_registration(self) -> None:
        self.assertEqual(hb.sparse_decode_settings({}), (False, None, None))
        self.assertEqual(
            hb.sparse_decode_settings(
                {
                    "MERLIN_HY4_SPARSE_DECODE": "1",
                    "MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK": "32",
                    "MERLIN_HY4_SPARSE_DECODE_P_MODE": "input",
                }
            ),
            (True, 32, "input"),
        )
        for mode in ("split", "ieee", "input"):
            self.assertEqual(
                hb.sparse_decode_settings({"MERLIN_HY4_SPARSE_DECODE_P_MODE": mode}),
                (False, None, mode),
            )
        for bad_env in (
            {"MERLIN_HY4_SPARSE_DECODE": "2"},
            {"MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK": "64"},
            {"MERLIN_HY4_SPARSE_DECODE_P_MODE": "fp8"},
        ):
            with self.assertRaises(ValueError):
                hb.sparse_decode_settings(bad_env)

        self.assertEqual(hb.Hy4TritonSparseImpl.sparse_decode_max_rows, hk.DECODE_MAX_ROWS)
        self.assertEqual(hb.Hy4TritonSWAImpl.sparse_decode_max_rows, 4)

        self.assertIn("MERLIN_HY4_SPARSE_DECODE_P_MODE", merlin_envs.MERLIN_ENV)
        self.assertIn("MERLIN_HY4_SPARSE_DECODE_P_MODE", merlin_envs.MERLIN_IGNORED)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MERLIN_HY4_SPARSE_DECODE_P_MODE", None)
            factors: dict[str, object] = {}
            merlin_envs.add_merlin_compile_factors(factors)
            self.assertNotIn("MERLIN_HY4_SPARSE_DECODE_P_MODE", factors)

            os.environ["MERLIN_HY4_SPARSE_DECODE_P_MODE"] = "input"
            factors = {}
            merlin_envs.add_merlin_compile_factors(factors)
            self.assertEqual(factors.get("MERLIN_HY4_SPARSE_DECODE_P_MODE"), "input")

    def test_dcp_spec_verify_dispatches_even_when_is_decode_false(self) -> None:
        sparse_dummy = hb.Hy4TritonSparseImpl.__new__(hb.Hy4TritonSparseImpl)
        sparse_dummy.scale = 1.0
        sparse_dummy.sinks = None
        sparse_dummy._use_reserved_output = False
        sparse_dummy.need_to_return_lse_for_decode = False

        swa_dummy = hb.Hy4TritonSWAImpl.__new__(hb.Hy4TritonSWAImpl)
        swa_dummy.scale = 1.0
        swa_dummy.sinks = None
        swa_dummy._use_reserved_output = False
        swa_dummy.need_to_return_lse_for_decode = False

        kv_cache = torch.empty((16, 64, 576), dtype=torch.bfloat16)
        dec_calls: list[int] = []
        stk_calls: list[tuple[int, int | None]] = []

        def fake_decode(q, *args, **kwargs):
            dec_calls.append(q.shape[0])
            return torch.empty((q.shape[0], q.shape[1], 512)), None

        def fake_stock(q, *args, num_splits=None, **kwargs):
            stk_calls.append((q.shape[0], num_splits))
            return torch.empty((q.shape[0], q.shape[1], 512)), None

        with (
            mock.patch.object(hb, "_SPARSE_DECODE", True),
            mock.patch.object(hb, "_SPARSE_DECODE_P_MODE", "input"),
            mock.patch.object(hb, "_sm_count", return_value=82),
            mock.patch.object(hb, "sparse_mla_decode", side_effect=fake_decode),
            mock.patch.object(hb, "sparse_mla", side_effect=fake_stock),
        ):
            for t in (4, 16, 32):
                q = torch.empty((t, 16, 576), dtype=torch.bfloat16)
                idx = torch.zeros((t, 2048), dtype=torch.int32)
                sparse_dummy._forward_mqa_kernel(
                    q, kv_cache, idx, None, layer=None, block_size=64, is_decode=False
                )
            for t in (4, 16, 32, 128):
                q = torch.empty((t, 16, 576), dtype=torch.bfloat16)
                idx = torch.zeros((t, 512), dtype=torch.int32)
                swa_dummy._forward_mqa_kernel(
                    q, kv_cache, idx, None, layer=None, block_size=64, is_decode=False
                )

        self.assertEqual(dec_calls, [4, 16, 32, 4])
        self.assertEqual(stk_calls, [(16, 4), (32, 2), (128, None)])

    def test_dcp_valid_counts_forwarded_as_lengths(self) -> None:
        sparse_dummy = hb.Hy4TritonSparseImpl.__new__(hb.Hy4TritonSparseImpl)
        sparse_dummy.scale = 1.0
        sparse_dummy.sinks = None
        sparse_dummy._use_reserved_output = False
        sparse_dummy.need_to_return_lse_for_decode = False
        sparse_dummy.dcp_world_size = 2

        kv_cache = torch.empty((16, 64, 576), dtype=torch.bfloat16)
        seen_lengths: list[tuple[str, object]] = []

        def fake_decode(q, *args, lengths=None, **kwargs):
            seen_lengths.append(("decode", lengths))
            return torch.empty((q.shape[0], q.shape[1], 512)), None

        def fake_prefill(q, *args, lengths=None, **kwargs):
            seen_lengths.append(("prefill", lengths))
            return torch.empty((q.shape[0], q.shape[1], 512)), None

        vc_dec = torch.tensor([8, 8, 8, 8], dtype=torch.int32)
        vc_pf = torch.full((65,), 16, dtype=torch.int32)
        with (
            mock.patch.object(hb, "_SPARSE_DECODE", True),
            mock.patch.object(hb, "_SPARSE_PREFILL", True),
            mock.patch.object(hb, "sparse_mla_decode", side_effect=fake_decode),
            mock.patch.object(hb, "sparse_mla_prefill", side_effect=fake_prefill),
        ):
            sparse_dummy._forward_mqa_kernel(
                torch.empty((4, 16, 576), dtype=torch.bfloat16),
                kv_cache,
                torch.zeros((4, 2048), dtype=torch.int32),
                vc_dec,
                layer=None,
                block_size=64,
                is_decode=True,
            )
            sparse_dummy._forward_mqa_kernel(
                torch.empty((65, 16, 576), dtype=torch.bfloat16),
                kv_cache,
                torch.zeros((65, 2048), dtype=torch.int32),
                vc_pf,
                layer=None,
                block_size=64,
                is_decode=False,
            )

        self.assertEqual(seen_lengths[0][0], "decode")
        self.assertIs(seen_lengths[0][1], vc_dec)
        self.assertEqual(seen_lengths[1][0], "prefill")
        self.assertIs(seen_lengths[1][1], vc_pf)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "CUDA GPU required for sparse_mla decode parity",
    )
    def test_cuda_sparse_decode_and_swa_split_parity(self) -> None:
        torch.manual_seed(11)
        device = torch.device("cuda")
        scale = 1.0 / math.sqrt(576)

        # Sparse DCP2 (h=32, k=1024 with DCP -1 holes): split & input vs ieee
        kv = torch.randn((2048, 576), dtype=torch.bfloat16, device=device) * 0.25
        q = torch.randn((8, 32, 576), dtype=torch.bfloat16, device=device) * 0.25
        idx = torch.randint(0, 2048, (8, 1024), dtype=torch.int32, device=device)
        idx[:, ::2] = -1  # simulate DCP rank-interleaved -1 holes
        sinks = torch.randn((32,), dtype=torch.float32, device=device) * 0.1

        ref_out, ref_lse = hk.sparse_mla_decode(
            q, kv, idx, scale, sinks=sinks, p_mode="ieee", use_reserved_output=False
        )
        for mode in ("split", "input"):
            out, lse = hk.sparse_mla_decode(
                q, kv, idx, scale, sinks=sinks, p_mode=mode, use_reserved_output=False
            )
            self.assertLess((out.float() - ref_out.float()).abs().max().item(), 1e-3)
            self.assertLess((lse - ref_lse).abs().max().item(), 1e-4)

        # Dense SWA (h=16, k=512): num_splits=2 (t=32) and num_splits=4 (t=48) vs num_splits=1
        sinks_swa = torch.randn((16,), dtype=torch.float32, device=device) * 0.1
        for t, sp in ((32, 2), (48, 4)):
            q_swa = torch.randn((t, 16, 576), dtype=torch.bfloat16, device=device) * 0.25
            idx_swa = (
                torch.arange(512, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .expand(t, 512)
                .contiguous()
            )
            ref_swa, ref_lse_swa = hk.sparse_mla(
                q_swa,
                kv,
                idx_swa,
                scale,
                sinks=sinks_swa,
                num_splits=1,
                use_reserved_output=False,
            )
            out_swa, lse_swa = hk.sparse_mla(
                q_swa,
                kv,
                idx_swa,
                scale,
                sinks=sinks_swa,
                num_splits=sp,
                use_reserved_output=False,
            )
            self.assertLess((out_swa.float() - ref_swa.float()).abs().max().item(), 1e-3)
            self.assertLess((lse_swa - ref_lse_swa).abs().max().item(), 1e-4)
