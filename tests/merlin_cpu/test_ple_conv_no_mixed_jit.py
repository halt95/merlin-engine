# SPDX-License-Identifier: Apache-2.0
"""CPU and CUDA tests eliminating mixed-batch PLE short-conv runtime Triton JIT compiles."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

try:
    import torch
    from vllm.merlin.triton_preload import _compiled_kernels
    from vllm.models.qwen4_exp.common.ops.ple import (
        _ple_conv_kernel,
        _ple_conv_writeback_kernel,
        ple_conv,
    )
except ModuleNotFoundError:
    torch = None


_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPECTED_ALIGN_PTRS = (
    "state_idx_ptr",
    "qsl_ptr",
    "num_acc_ptr",
    "has_init_ptr",
    "token_idx_ptr",
)


def _cuda_ready() -> bool:
    return torch is not None and torch.cuda.is_available() and torch.version.hip is None


class PleConvNoMixedJitTests(unittest.TestCase):
    """Verify mixed-batch PLE conv kernels ignore scalar index/flag alignment & warm all modes."""

    def test_decorator_alignment_and_warmup_wiring(self) -> None:
        ple_path = _REPO_ROOT / "vllm" / "models" / "qwen4_exp" / "common" / "ops" / "ple.py"
        ple_src = ple_path.read_text(encoding="utf-8")
        tree = ast.parse(ple_src, filename=str(ple_path))
        assigns = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                assigns[node.targets[0].id] = node.value
        self.assertIn("_PLE_CONV_NO_ALIGN", assigns)
        no_align = ast.literal_eval(assigns["_PLE_CONV_NO_ALIGN"])
        for ptr_name in _EXPECTED_ALIGN_PTRS:
            self.assertIn(ptr_name, no_align, msg=f"{ptr_name} missing in _PLE_CONV_NO_ALIGN")
        self.assertIn("state_idx_stride", ple_src)
        if torch is not None:
            for kernel in (_ple_conv_kernel, _ple_conv_writeback_kernel):
                self.assertIn("state_idx_stride", kernel.do_not_specialize)
                for ptr_name in _EXPECTED_ALIGN_PTRS:
                    self.assertIn(ptr_name, kernel.do_not_specialize_on_alignment)

        profiles_path = _REPO_ROOT / "vllm" / "merlin" / "serving_jit_profiles.py"
        src = profiles_path.read_text(encoding="utf-8")
        self.assertIn("def warm_ple_short_conv(", src)
        self.assertIn("warm_ple_short_conv(", src)

    @unittest.skipUnless(_cuda_ready(), "Requires CUDA GPU and Triton runtime")
    def test_mixed_alignment_zero_extra_compiles_and_parity(self) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        dev_idx = dev.index
        channels, kernel_size, dilation = 10240, 4, 3
        state_len = (kernel_size - 1) * dilation
        spec_tokens = 3
        state_cap = state_len + spec_tokens
        num_reqs = 2
        tokens_p = 4

        torch.manual_seed(23)
        weights = torch.randn((channels, kernel_size), device=dev, dtype=torch.bfloat16) * 0.1
        base_inputs = torch.randn((tokens_p, channels), device=dev, dtype=torch.bfloat16) * 0.25
        base_res = torch.randn((tokens_p, channels), device=dev, dtype=torch.bfloat16) * 0.25
        base_outer = torch.randn((tokens_p, channels), device=dev, dtype=torch.bfloat16) * 0.25
        base_state = torch.randn((4, channels, state_cap), device=dev, dtype=torch.bfloat16) * 0.1

        def _run(offset: int):
            inputs = base_inputs.clone()
            res_p = base_res.clone()
            state_p = base_state.clone()
            idx_buf = torch.tensor([0] * offset + [1, 2], device=dev, dtype=torch.int32)
            state_idx_p = idx_buf[offset : offset + num_reqs]
            tok_buf = torch.cat(
                [torch.zeros(offset, device=dev, dtype=torch.int64), torch.arange(tokens_p, device=dev, dtype=torch.int64)]
            )
            tok_p = tok_buf[offset : offset + tokens_p]
            qsl_buf = torch.tensor([0] * offset + [0, 2, 4], device=dev, dtype=torch.int32)
            qsl_p = qsl_buf[offset : offset + num_reqs + 1]
            init_buf = torch.tensor([False] * offset + [True, False], device=dev, dtype=torch.bool)
            has_init_p = init_buf[offset : offset + num_reqs]
            ple_conv(
                inputs=inputs,
                residual=res_p,
                conv_state=state_p,
                conv_weights=weights,
                state_indices=state_idx_p,
                outer_residual=base_outer,
                mode="prefill",
                dilation=dilation,
                query_start_loc=qsl_p,
                has_initial_states=has_init_p,
                token_indices=tok_p,
            )

            res_d = base_res[:num_reqs].clone()
            state_d = base_state.clone()
            tok_d = tok_buf[offset : offset + num_reqs]
            ple_conv(
                inputs=base_inputs[:num_reqs],
                residual=res_d,
                conv_state=state_d,
                conv_weights=weights,
                state_indices=state_idx_p,
                outer_residual=base_outer[:num_reqs],
                mode="decode",
                dilation=dilation,
                has_initial_states=has_init_p,
                token_indices=tok_d,
            )
            torch.cuda.synchronize(dev)
            return res_p, state_p, res_d, state_d

        ref_rp, ref_sp, ref_rd, ref_sd = _run(0)
        before_conv = len(_compiled_kernels(_ple_conv_kernel, dev_idx))
        before_wb = len(_compiled_kernels(_ple_conv_writeback_kernel, dev_idx))
        self.assertGreater(before_conv, 0)
        self.assertGreater(before_wb, 0)

        for off in (1, 2, 3):
            rp, sp, rd, sd = _run(off)
            self.assertTrue(torch.equal(rp, ref_rp), msg=f"prefill residual mismatch at offset={off}")
            self.assertTrue(torch.equal(sp, ref_sp), msg=f"prefill state mismatch at offset={off}")
            self.assertTrue(torch.equal(rd, ref_rd), msg=f"decode residual mismatch at offset={off}")
            self.assertTrue(torch.equal(sd, ref_sd), msg=f"decode state mismatch at offset={off}")
            self.assertEqual(
                len(_compiled_kernels(_ple_conv_kernel, dev_idx)),
                before_conv,
                msg=f"Unexpected _ple_conv_kernel compile at offset={off}",
            )
            self.assertEqual(
                len(_compiled_kernels(_ple_conv_writeback_kernel, dev_idx)),
                before_wb,
                msg=f"Unexpected _ple_conv_writeback_kernel compile at offset={off}",
            )


if __name__ == "__main__":
    unittest.main()
