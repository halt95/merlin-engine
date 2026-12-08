# SPDX-License-Identifier: Apache-2.0
"""Unit and CUDA parity tests for Hy4 sparse/SWA non-pow2 decode, skip-OOB, and preload."""

from __future__ import annotations

import math
import unittest
from unittest import mock

try:
    import torch
    from vllm.merlin import hy4_backend as hb
    from vllm.merlin import hy4_kernels as hk
except ModuleNotFoundError:
    torch = None
    hb = None
    hk = None


@unittest.skipIf(
    torch is None or hk is None or hb is None,
    "torch/vllm not installed in host Python",
)
class Hy4KernelsDecodeTests(unittest.TestCase):
    """Tests for ``decode_splits``, ``swa_decode_splits``, ``skip_oob``, and non-pow2 parity."""

    def test_decode_splits_one_wave_stock_and_hi_occ(self) -> None:
        expected_hg1 = {
            68: {1: 32, 4: 16, 6: 8, 8: 8, 12: 5, 16: 4, 24: 2, 32: 2, 48: 2, 64: 2},
            82: {1: 32, 4: 16, 6: 8, 8: 8, 12: 6, 16: 5, 24: 3, 32: 2, 48: 2, 64: 2},
            108: {1: 32, 4: 16, 6: 16, 8: 8, 12: 8, 16: 6, 24: 4, 32: 3, 48: 2, 64: 2},
            128: {1: 32, 4: 32, 6: 16, 8: 16, 12: 8, 16: 8, 24: 5, 32: 4, 48: 2, 64: 2},
        }
        for sms, table in expected_hg1.items():
            for rows, want in table.items():
                got = hk.decode_splits(rows, head_groups=1, k=2048, sms=sms, one_wave=True)
                self.assertEqual(got, want, f"sms={sms} rows={rows}: got {got}, want {want}")
                self.assertLessEqual(rows * got, max(sms, rows * 2))

        # Preserve 4xSM pow2 schedule when one_wave=False.
        self.assertEqual(hk.decode_splits(12, head_groups=1, k=2048, sms=82, one_wave=False), 32)
        self.assertEqual(hk.decode_splits(16, head_groups=1, k=2048, sms=82, one_wave=False), 32)

        expected_hi_occ_82 = {8: 20, 12: 10, 16: 10, 24: 6, 32: 5, 48: 3, 64: 2}
        for rows, want in expected_hi_occ_82.items():
            got = hk.decode_splits(rows, head_groups=1, k=2048, sms=82, block_n=16, hi_occ=True)
            self.assertEqual(got, want, f"hi_occ rows={rows}: got {got}, want {want}")
            self.assertLessEqual(rows * got, max(2 * 82, rows * 2))

        # Small top-k tile cap: k=64, block_n=32 -> at most 2 splits.
        self.assertEqual(hk.decode_splits(1, head_groups=1, k=64, sms=82, block_n=32, one_wave=True), 2)
        self.assertEqual(hk.decode_splits(1, head_groups=1, k=16, sms=82, block_n=32, one_wave=True), 1)

    def test_swa_decode_splits_targets_underfilled_waves_within_workspace(self) -> None:
        expected_hg1 = {
            68: {4: 8, 8: 8, 12: 8, 16: 8, 24: 5, 32: 4, 48: 2, 64: 2},
            82: {4: 8, 8: 8, 12: 8, 16: 8, 24: 6, 32: 5, 48: 3, 64: 2},
        }
        expected_hg2 = {8: 4, 16: 2, 32: 1, 48: 1}
        for sms, table in expected_hg1.items():
            for t, want in table.items():
                got = hk.swa_decode_splits(t, head_groups=1, k=512, sms=sms)
                self.assertEqual(got, want, f"hg=1 sms={sms} t={t}: got {got}, want {want}")
                self.assertLessEqual(t * got, 248)

            for t, want in expected_hg2.items():
                got = hk.swa_decode_splits(t, head_groups=2, k=512, sms=sms)
                self.assertEqual(got, want, f"hg=2 sms={sms} t={t}: got {got}, want {want}")
                self.assertLessEqual(t * got, 248)

            self.assertIsNone(hk.swa_decode_splits(32, head_groups=1, k=256, sms=sms))

    def test_paged_mqa_oob_blocks(self) -> None:
        self.assertEqual(hk.paged_mqa_oob_blocks(4, 16384, 82), 128)
        self.assertEqual(hk.paged_mqa_oob_blocks(16, 16384, 82), 64)
        self.assertEqual(hk.paged_mqa_oob_blocks(4, 512, 82), 16)
        self.assertEqual(hk.paged_mqa_oob_blocks(0, 512, 82), 1)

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
        dec_calls: list[tuple[int, bool]] = []
        stk_calls: list[tuple[int, int | None]] = []

        def fake_decode(q, *args, one_wave=False, **kwargs):
            dec_calls.append((q.shape[0], bool(one_wave)))
            return torch.empty((q.shape[0], q.shape[1], 512)), None

        def fake_stock(q, *args, num_splits=None, **kwargs):
            stk_calls.append((q.shape[0], num_splits))
            return torch.empty((q.shape[0], q.shape[1], 512)), None

        with (
            mock.patch.object(hb, "_SPARSE_DECODE", True),
            mock.patch.object(hb, "_SPARSE_DECODE_GRAPHS", True),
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
            for t in (4, 16, 32, 48, 128):
                q = torch.empty((t, 16, 576), dtype=torch.bfloat16)
                idx = torch.zeros((t, 512), dtype=torch.int32)
                swa_dummy._forward_mqa_kernel(
                    q, kv_cache, idx, None, layer=None, block_size=64, is_decode=False
                )

        self.assertEqual(dec_calls, [(4, True), (16, True), (32, True), (4, True)])
        self.assertEqual(stk_calls, [(16, 8), (32, 5), (48, 3), (128, None)])

    def test_cuda_non_pow2_and_skip_oob_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        device = torch.device("cuda", 0)
        scale = 1.0 / math.sqrt(576.0)
        sinks_swa = torch.randn((16,), dtype=torch.float32, device=device) * 0.1

        # Packed fp8_ds_mla hi_occ (4-warp, BLOCK_N=16) and non-pow2 splits parity.
        kv_p = torch.empty((2048, 656), dtype=torch.uint8, device=device)
        kv_p[:, :512] = (
            torch.randn((2048, 512), dtype=torch.bfloat16, device=device) * 0.25
        ).to(torch.float8_e4m3fn).view(torch.uint8)
        kv_p[:, :512].masked_fill_((kv_p[:, :512] & 0x7F) == 0x7F, 0x76)
        kv_p[:, 512:528].view(torch.float32).copy_(
            torch.rand((2048, 4), dtype=torch.float32, device=device) * 0.03 + 0.01
        )
        kv_p[:, 528:656].view(torch.bfloat16).copy_(
            torch.randn((2048, 64), dtype=torch.bfloat16, device=device) * 0.2
        )
        for t, sp in ((16, 5), (16, 10), (24, 6), (32, 5)):
            q_sp = torch.randn((t, 16, 576), dtype=torch.bfloat16, device=device) * 0.2
            idx_sp = torch.randint(0, 2048, (t, 2048), dtype=torch.int32, device=device)
            idx_sp[:, ::2] = -1
            ref_sp, ref_lse_sp = hk.sparse_mla_decode(
                q_sp, kv_p, idx_sp, scale, sinks=sinks_swa,
                num_splits=16 if t <= 4 else 8, head_block=16, p_mode="ieee",
                use_reserved_output=False,
            )
            for pm in ("split", "input"):
                got_sp, got_lse_sp = hk.sparse_mla_decode(
                    q_sp, kv_p, idx_sp, scale, sinks=sinks_swa,
                    num_splits=sp, head_block=16, p_mode=pm,
                    use_reserved_output=False,
                )
                self.assertLess((got_sp.float() - ref_sp.float()).abs().max().item(), 1e-3)
                self.assertLess((got_lse_sp - ref_lse_sp).abs().max().item(), 1e-4)

        for t, sp in ((16, 8), (24, 6), (32, 5), (48, 3)):
            q_sw = torch.randn((t, 16, 576), dtype=torch.bfloat16, device=device) * 0.2
            idx_sw = torch.randint(0, 2048, (t, 512), dtype=torch.int32, device=device)
            ref_sw, ref_lse_sw = hk.sparse_mla(
                q_sw, kv_p, idx_sw, scale, sinks=sinks_swa,
                num_splits=1, use_reserved_output=False,
            )
            got_sw, got_lse_sw = hk.sparse_mla(
                q_sw, kv_p, idx_sw, scale, sinks=sinks_swa,
                num_splits=sp, use_reserved_output=False,
            )
            self.assertLess((got_sw.float() - ref_sw.float()).abs().max().item(), 1e-3)
            self.assertLess((got_lse_sw - ref_lse_sw).abs().max().item(), 1e-4)

        # Bitwise parity of _paged_mqa_skip_oob vs _paged_mqa_skip on [0, upper).
        t, h, pages, page, cols, max_groups = 8, 16, 64, 64, 128, 4096
        q_idx = torch.randint(0, 256, (t, h, 128), dtype=torch.uint8, device=device)
        q_idx.masked_fill_((q_idx & 0x7F) == 0x7F, 0x76)
        cache = torch.randint(0, 256, (pages, page, 132), dtype=torch.uint8, device=device)
        flat_cache = cache.view(pages, page * 132)
        flat_keys = flat_cache[:, : page * 128]
        flat_keys.masked_fill_((flat_keys & 0x7F) == 0x7F, 0x76)
        flat_cache[:, page * 128 :].copy_(
            (torch.rand((pages, page), dtype=torch.float32, device=device) * 0.2 + 0.01)
            .view(torch.uint8)
            .reshape(pages, page * 4)
        )
        weights = torch.randn((t, h), dtype=torch.float32, device=device)
        table = torch.randint(-1, pages, (4, cols), dtype=torch.int32, device=device)
        owners = torch.tensor([0, 1, 2, -1, 5, 0, 3, 1], dtype=torch.int32, device=device)
        upper = torch.tensor([129, 0, 2048, 500, 300, 4096, 64, 5120], dtype=torch.int32, device=device)
        ref_out = hk.paged_mqa_logits(
            q_idx, cache, weights, owners, upper, table, max_groups, early_exit=True, skip_oob=False
        )
        got_out = torch.full((t, max_groups), -123.0, dtype=torch.float32, device=device)
        hk.paged_mqa_logits(
            q_idx, cache, weights, owners, upper, table, max_groups,
            early_exit=True, skip_oob=True, out=got_out,
        )
        for row in range(t):
            bound = max(0, min(int(upper[row].item()), max_groups))
            if bound > 0:
                self.assertTrue(
                    torch.equal(got_out[row, :bound], ref_out[row, :bound]),
                    f"row={row} bound={bound} mismatch",
                )
            if bound < max_groups:
                self.assertTrue(
                    torch.all(got_out[row, bound:] == -123.0),
                    f"row={row} wrote past upper={bound}",
                )
