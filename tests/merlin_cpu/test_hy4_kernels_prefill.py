# SPDX-License-Identifier: Apache-2.0
"""Unit and CUDA parity tests for Hy4 fast E4M3 decode and sparse/SWA prefill kernels."""

from __future__ import annotations

import math
import os
import struct
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import torch
    from vllm.merlin import envs as merlin_envs
    from vllm.merlin import hy4_backend as hb
    from vllm.merlin import hy4_kernels as hk
    from vllm.merlin import triton_preload as tp
    from vllm.merlin.hy4_reference import window_indices
    from vllm.triton_utils import tl, triton
except ModuleNotFoundError:
    torch = None
    merlin_envs = None
    hb = None
    hk = None
    tp = None
    window_indices = None
    tl = None
    triton = None


if triton is not None:

    @triton.jit
    def _decode_all_256_kernel(RAW, OUT):
        i = tl.arange(0, 256)
        raw = tl.load(RAW + i)
        tl.store(OUT + i, hk._decode_e4m3(raw))


def _ref_e4m3fn_f32_bits(code: int) -> int:
    sign = (code & 0x80) << 24
    mag = code & 0x7F
    if mag == 0x7F:
        return sign | 0x7FC00000
    if mag < 8:
        bits = struct.unpack(">I", struct.pack(">f", mag / 512.0))[0]
        return sign | bits
    return sign | ((mag << 20) + (120 << 23))


def _make_packed_fp8_kv(n_slots: int, device: torch.device) -> torch.Tensor:
    kv = torch.empty((n_slots, 656), dtype=torch.uint8, device=device)
    kv[:, :512] = torch.randint(0, 255, (n_slots, 512), dtype=torch.uint8, device=device)
    kv[:, :512].masked_fill_((kv[:, :512] & 127) == 127, 0x7E)
    scales = torch.rand((n_slots, 4), dtype=torch.float32, device=device) * 0.02 + 0.005
    kv[:, 512:528].view(torch.float32).copy_(scales)
    rope = torch.randn((n_slots, 64), dtype=torch.bfloat16, device=device) * 0.2
    kv[:, 528:656].view(torch.bfloat16).copy_(rope)
    return kv


@unittest.skipIf(
    torch is None or hk is None or hb is None or merlin_envs is None or tp is None,
    "torch/vllm not installed in host Python",
)
class Hy4KernelsPrefillTests(unittest.TestCase):
    """Tests for ``_decode_e4m3``, ``sparse_mla_prefill``, dispatch, and warmup."""

    def test_sparse_prefill_env_and_dispatch(self) -> None:
        self.assertFalse(hb.sparse_prefill_enabled({}))
        self.assertFalse(hb.sparse_prefill_enabled({"MERLIN_HY4_SPARSE_PREFILL": "0"}))
        self.assertTrue(hb.sparse_prefill_enabled({"MERLIN_HY4_SPARSE_PREFILL": "1"}))
        with self.assertRaises(ValueError):
            hb.sparse_prefill_enabled({"MERLIN_HY4_SPARSE_PREFILL": "2"})

        self.assertIn("MERLIN_HY4_SPARSE_PREFILL", merlin_envs.MERLIN_ENV)
        self.assertIn("MERLIN_HY4_SPARSE_PREFILL", merlin_envs.MERLIN_IGNORED)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MERLIN_HY4_SPARSE_PREFILL", None)
            factors: dict[str, object] = {}
            merlin_envs.add_merlin_compile_factors(factors)
            self.assertNotIn("MERLIN_HY4_SPARSE_PREFILL", factors)

            os.environ["MERLIN_HY4_SPARSE_PREFILL"] = "1"
            factors = {}
            merlin_envs.add_merlin_compile_factors(factors)
            self.assertTrue(factors.get("MERLIN_HY4_SPARSE_PREFILL"))

        sparse_dummy = hb.Hy4TritonSparseImpl.__new__(hb.Hy4TritonSparseImpl)
        sparse_dummy.scale = 1.0
        sparse_dummy.sinks = None
        sparse_dummy._use_reserved_output = False
        sparse_dummy.need_to_return_lse_for_decode = True

        swa_dummy = hb.Hy4TritonSWAImpl.__new__(hb.Hy4TritonSWAImpl)
        swa_dummy.scale = 1.0
        swa_dummy.sinks = None
        swa_dummy._use_reserved_output = False
        swa_dummy.need_to_return_lse_for_decode = False

        kv_cache = torch.empty((8, 64, 656), dtype=torch.uint8)
        prefill_calls: list[tuple[int, bool]] = []
        stock_calls: list[int] = []

        def fake_prefill(q, *args, is_swa=False, **kwargs):
            prefill_calls.append((q.shape[0], is_swa))
            return (
                torch.empty((q.shape[0], q.shape[1], 512)),
                torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32),
            )

        def fake_stock(q, *args, **kwargs):
            stock_calls.append(q.shape[0])
            return (
                torch.empty((q.shape[0], q.shape[1], 512)),
                torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32),
            )

        with (
            mock.patch.object(hb, "sparse_mla_prefill", side_effect=fake_prefill),
            mock.patch.object(hb, "sparse_mla", side_effect=fake_stock),
        ):
            q_dec = torch.empty((64, 16, 576), dtype=torch.bfloat16)
            idx_dec = torch.zeros((64, 2048), dtype=torch.int32)
            q = torch.empty((128, 16, 576), dtype=torch.bfloat16)
            idx_sp = torch.zeros((128, 2048), dtype=torch.int32)
            idx_swa = torch.zeros((128, 512), dtype=torch.int32)
            with mock.patch.object(hb, "_SPARSE_PREFILL", True):
                sparse_dummy._forward_mqa_kernel(
                    q_dec, kv_cache, idx_dec, None, layer=None, block_size=64, is_decode=False
                )
                out, lse = sparse_dummy._forward_mqa_kernel(
                    q, kv_cache, idx_sp, None, layer=None, block_size=64, is_decode=False
                )
                self.assertIsNotNone(lse)
                out_s, lse_s = swa_dummy._forward_mqa_kernel(
                    q, kv_cache, idx_swa, None, layer=None, block_size=64, is_decode=False
                )
                self.assertIsNone(lse_s)
            with mock.patch.object(hb, "_SPARSE_PREFILL", False):
                sparse_dummy._forward_mqa_kernel(
                    q, kv_cache, idx_sp, None, layer=None, block_size=64, is_decode=False
                )
        self.assertEqual(prefill_calls, [(128, False), (128, True)])
        self.assertEqual(stock_calls, [64, 128])

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "CUDA GPU required for Triton prefill tests",
    )
    def test_cuda_decode_e4m3_exhaustive_bitwise(self) -> None:
        device = torch.device("cuda")
        raw = torch.arange(256, dtype=torch.uint8, device=device)
        out = torch.empty((256,), dtype=torch.float32, device=device)
        _decode_all_256_kernel[(1,)](raw, out)
        got_bits = out.cpu().view(torch.uint32).tolist()
        for code in range(256):
            want_bits = _ref_e4m3fn_f32_bits(code)
            if (code & 0x7F) == 0x7F:
                self.assertTrue(math.isnan(out[code].item()), f"code {code:#x} should be NaN")
            else:
                self.assertEqual(
                    got_bits[code],
                    want_bits,
                    f"bitwise mismatch at code {code:#x}: got {got_bits[code]:#010x}, want {want_bits:#010x}",
                )

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "CUDA GPU required for Triton prefill tests",
    )
    def test_cuda_prefill_scratch_and_fallbacks(self) -> None:
        device = torch.device("cuda")
        old_ws = dict(hk._SPARSE_WORKSPACE)
        try:
            hk._SPARSE_WORKSPACE.clear()
            buf = hk._prefill_int32_scratch(device, 1024)
            self.assertEqual(buf.dtype, torch.int32)
            self.assertEqual(buf.numel(), 1024)

            hk.reserve_sparse_workspace(device, 64, 16, 512)
            key = (device.type, device.index)
            ws_ptr = hk._SPARSE_WORKSPACE[key][0].data_ptr()
            reused = hk._prefill_int32_scratch(device, 4096)
            self.assertEqual(reused.data_ptr(), ws_ptr)

            # Too small reservation falls back cleanly to a fresh tensor.
            too_big = hk._prefill_int32_scratch(device, hk._SPARSE_WORKSPACE[key][0].numel() + 64)
            self.assertNotEqual(too_big.data_ptr(), ws_ptr)
        finally:
            hk._SPARSE_WORKSPACE.clear()
            hk._SPARSE_WORKSPACE.update(old_ws)

        # Fallback parity on non-packed BF16 KV, T<4 SWA, and explicit lengths.
        torch.manual_seed(3)
        scale = 1.0 / math.sqrt(576)
        kv_bf16 = torch.randn((128, 576), dtype=torch.bfloat16, device=device) * 0.2
        q = torch.randn((16, 16, 576), dtype=torch.bfloat16, device=device) * 0.2
        idx = torch.randint(0, 128, (16, 512), dtype=torch.int32, device=device)
        sinks = torch.randn((16,), dtype=torch.float32, device=device) * 0.1
        lengths = torch.full((16,), 64, dtype=torch.int32, device=device)

        ref_o, ref_l = hk.sparse_mla(
            q, kv_bf16, idx, scale, sinks=sinks, num_splits=1,
            output_dtype=torch.float32, use_reserved_output=False,
        )
        got_o, got_l = hk.sparse_mla_prefill(
            q, kv_bf16, idx, scale, sinks=sinks,
            output_dtype=torch.float32, use_reserved_output=False, is_swa=True,
        )
        torch.testing.assert_close(got_o, ref_o, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_l, ref_l, atol=1e-5, rtol=1e-5)

        kv_p = _make_packed_fp8_kv(256, device)
        q3 = q[:3]
        idx3 = idx[:3]
        ref3_o, ref3_l = hk.sparse_mla(
            q3, kv_p, idx3, scale, sinks=sinks, num_splits=1,
            output_dtype=torch.float32, use_reserved_output=False,
        )
        got3_o, got3_l = hk.sparse_mla_prefill(
            q3, kv_p, idx3, scale, sinks=sinks,
            output_dtype=torch.float32, use_reserved_output=False, is_swa=True,
        )
        torch.testing.assert_close(got3_o, ref3_o, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got3_l, ref3_l, atol=1e-5, rtol=1e-5)

        idx_sp = torch.randint(0, 256, (16, 128), dtype=torch.int32, device=device)
        ref_len_o, ref_len_l = hk.sparse_mla(
            q, kv_p, idx_sp, scale, sinks=sinks, lengths=lengths, num_splits=1,
            output_dtype=torch.float32, use_reserved_output=False,
        )
        got_len_o, got_len_l = hk.sparse_mla_prefill(
            q, kv_p, idx_sp, scale, sinks=sinks, lengths=lengths,
            output_dtype=torch.float32, use_reserved_output=False, is_swa=False,
        )
        torch.testing.assert_close(got_len_o, ref_len_o, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_len_l, ref_len_l, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "CUDA GPU required for Triton prefill tests",
    )
    def test_cuda_swa_prefill_parity(self) -> None:
        torch.manual_seed(42)
        device = torch.device("cuda")
        n_slots = 4096
        kv = _make_packed_fp8_kv(n_slots, device)
        scale = 1.0 / math.sqrt(576)
        perm = torch.randperm(n_slots, device=device, dtype=torch.int32)

        def build_swa_idx(t: int, idx_dtype: torch.dtype) -> torch.Tensor:
            if t >= 32:
                pos = torch.cat([
                    torch.arange(0, 7, device=device),
                    torch.arange(0, t - 7, device=device),
                ])
            else:
                pos = torch.arange(0, t, device=device)
            logical = window_indices(pos, 512, 512)
            valid = logical >= 0
            idx = torch.full_like(logical, -1)
            idx[valid] = perm[logical[valid].long() % n_slots]
            if t >= 10:
                # Inject an all -1 row and out-of-range slots inside a boundary row.
                idx[9, :] = -1
                idx[8, 509] = n_slots + 17
                idx[8, 510] = -9
            return idx.to(idx_dtype).contiguous()

        for h in (16, 32):
            sinks_full = torch.randn((h,), dtype=torch.float32, device=device) * 0.1
            cases = (
                [(17, torch.int64, sinks_full, True), (64, torch.int32, None, False),
                 (512, torch.int32, sinks_full, False), (1455, torch.int32, sinks_full, True)]
                if h == 16
                else [(17, torch.int32, sinks_full, True), (512, torch.int64, sinks_full, True),
                      (1455, torch.int32, sinks_full, True)]
            )
            for t, idtype, sinks, owner in cases:
                q = torch.randn((t, h, 576), dtype=torch.bfloat16, device=device) * 0.25
                idx = build_swa_idx(t, idtype)
                idx_orig = idx.clone()

                ref32, rl32 = hk.sparse_mla(
                    q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                    num_splits=1, output_dtype=torch.float32, use_reserved_output=False,
                )
                got32, gl32 = hk.sparse_mla_prefill(
                    q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                    output_dtype=torch.float32, use_reserved_output=False, is_swa=True,
                )
                self.assertTrue(torch.equal(idx, idx_orig), "SWA prefill mutated indices")
                self.assertFalse(torch.isnan(got32).any())
                self.assertFalse(torch.isnan(gl32).any())
                # i == 0 uses BN=64 vs stock BN=32 (closer than shifted i > 0 rows);
                # boundary block [8:12] uses BN=32 and matches stock within 1e-4.
                torch.testing.assert_close(got32[::4], ref32[::4], atol=5e-3, rtol=5e-3)
                if t >= 12:
                    torch.testing.assert_close(got32[8:12], ref32[8:12], atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(got32, ref32, atol=1.2e-2, rtol=1e-2)
                torch.testing.assert_close(gl32, rl32, atol=1e-4, rtol=1e-5)

                ref16, _ = hk.sparse_mla(
                    q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                    num_splits=1, output_dtype=torch.bfloat16, use_reserved_output=False,
                )
                got16, _ = hk.sparse_mla_prefill(
                    q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                    output_dtype=torch.bfloat16, use_reserved_output=False, is_swa=True,
                )
                self.assertFalse(torch.isnan(got16).any())
                torch.testing.assert_close(got16, ref16, atol=2e-2, rtol=2e-2)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "CUDA GPU required for Triton prefill tests",
    )
    def test_cuda_sparse_prefill_parity(self) -> None:
        torch.manual_seed(99)
        device = torch.device("cuda")
        n_slots = 4096
        kv = _make_packed_fp8_kv(n_slots, device)
        scale = 1.0 / math.sqrt(576)

        for h in (16, 32):
            sinks_full = torch.randn((h,), dtype=torch.float32, device=device) * 0.1
            configs = (
                [(17, 0.50, torch.int64, sinks_full, True),
                 (64, 0.00, torch.int32, None, False),
                 (513, 0.25, torch.int32, sinks_full, True)]
                if h == 16
                else [(17, 1.00, torch.int32, sinks_full, False),
                      (64, 0.50, torch.int64, sinks_full, True),
                      (513, 0.25, torch.int32, sinks_full, True)]
            )
            for t, vfrac, idtype, sinks, owner in configs:
                q = torch.randn((t, h, 576), dtype=torch.bfloat16, device=device) * 0.25
                idx = torch.randint(0, n_slots, (t, 2048), dtype=idtype, device=device)
                if vfrac == 0.0:
                    idx.fill_(-1)
                elif vfrac < 1.0:
                    holes = torch.rand((t, 2048), device=device) >= vfrac
                    idx[holes] = -1
                    # Row 0 all -1 (0 usable) and row 1 with out-of-range indices.
                    idx[0, :] = -1
                    idx[1, :8] = n_slots + 11
                idx_orig = idx.clone()

                ref32, rl32 = hk.sparse_mla(
                    q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                    num_splits=1, output_dtype=torch.float32, use_reserved_output=False,
                )
                got32, gl32 = hk.sparse_mla_prefill(
                    q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                    output_dtype=torch.float32, use_reserved_output=False, is_swa=False,
                )
                self.assertTrue(torch.equal(idx, idx_orig), "Sparse prefill mutated indices")
                self.assertFalse(torch.isnan(got32).any())
                self.assertFalse(torch.isnan(gl32).any())
                torch.testing.assert_close(got32, ref32, atol=2e-3, rtol=2e-3)
                torch.testing.assert_close(gl32, rl32, atol=1e-4, rtol=1e-5)

                ref16, _ = hk.sparse_mla(
                    q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                    num_splits=1, output_dtype=torch.bfloat16, use_reserved_output=False,
                )
                got16, _ = hk.sparse_mla_prefill(
                    q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                    output_dtype=torch.bfloat16, use_reserved_output=False, is_swa=False,
                )
                self.assertFalse(torch.isnan(got16).any())
                torch.testing.assert_close(got16, ref16, atol=2e-2, rtol=2e-2)

                if t == 64:
                    lengths = torch.randint(0, 1025, (t,), dtype=torch.int32, device=device)
                    lengths[0] = 0
                    ref_len, rl_len = hk.sparse_mla(
                        q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                        lengths=lengths, num_splits=1, output_dtype=torch.float32,
                        use_reserved_output=False,
                    )
                    got_len, gl_len = hk.sparse_mla_prefill(
                        q, kv, idx, scale, sinks=sinks, sink_owner=owner,
                        lengths=lengths, output_dtype=torch.float32,
                        use_reserved_output=False, is_swa=False,
                    )
                    # Compaction folds scattered valid entries into fewer BN=32 tiles,
                    # changing BF16 softmax weight rounding order vs uncompacted sparse_mla
                    # (verified <= ref error against FP32 sparse_mla_reference).
                    torch.testing.assert_close(got_len, ref_len, atol=6e-3, rtol=5e-3)
                    torch.testing.assert_close(gl_len, rl_len, atol=1e-4, rtol=1e-5)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "CUDA GPU required for Triton prefill tests",
    )
    def test_cuda_warm_hy4_prefill_kernels_smoke(self) -> None:
        device = torch.device("cuda")
        sparse_impl = hb.Hy4TritonSparseImpl.__new__(hb.Hy4TritonSparseImpl)
        sparse_impl.scale = 1.0 / math.sqrt(576)
        sparse_impl.sinks = torch.zeros((32,), dtype=torch.float32, device=device)
        sparse_impl.topk_indices_buffer = torch.zeros((64, 2048), dtype=torch.int32, device=device)
        sparse_impl.kv_cache_dtype = "fp8_ds_mla"
        sparse_impl._use_reserved_output = False
        sparse_impl.num_heads = 16
        sparse_impl.dcp_world_size = 2

        swa_impl = hb.Hy4TritonSWAImpl.__new__(hb.Hy4TritonSWAImpl)
        swa_impl.scale = 1.0 / math.sqrt(576)
        swa_impl.sinks = torch.zeros((16,), dtype=torch.float32, device=device)
        swa_impl.topk_indices_buffer = torch.zeros((64, 512), dtype=torch.int32, device=device)
        swa_impl.kv_cache_dtype = "fp8_ds_mla"
        swa_impl._use_reserved_output = False
        swa_impl.num_heads = 16
        swa_impl.dcp_world_size = 1

        fake_model = SimpleNamespace(
            modules=lambda: [SimpleNamespace(impl=sparse_impl), SimpleNamespace(impl=swa_impl)]
        )
        runner = SimpleNamespace(
            model=fake_model,
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        )
        with mock.patch.object(hb, "_SPARSE_PREFILL", True):
            warmed = tp.warm_hy4_prefill_kernels(runner)
        self.assertEqual(warmed, 2)


if __name__ == "__main__":
    unittest.main()
