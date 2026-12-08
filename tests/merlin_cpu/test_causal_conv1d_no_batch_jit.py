# SPDX-License-Identifier: Apache-2.0
"""CPU and CUDA tests preventing runtime Triton batch specialization in causal_conv1d_update."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

try:
    import torch
    from vllm.merlin.triton_preload import _compiled_kernels
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        _causal_conv1d_update_kernel,
        causal_conv1d_update,
    )
except ModuleNotFoundError:
    torch = None


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _cuda_ready() -> bool:
    return torch is not None and torch.cuda.is_available() and torch.version.hip is None


class CausalConv1dNoBatchJitTests(unittest.TestCase):
    """Verify _causal_conv1d_update_kernel disables Triton specialization on batch."""

    def test_decorator_declares_do_not_specialize_batch(self) -> None:
        src_path = (
            _REPO_ROOT / "vllm" / "model_executor" / "layers" / "mamba" / "ops" / "causal_conv1d.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        target_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_causal_conv1d_update_kernel"
        )
        self.assertTrue(target_fn.decorator_list)
        jit_call = target_fn.decorator_list[0]
        self.assertIsInstance(jit_call, ast.Call)
        kw = {k.arg: ast.literal_eval(k.value) for k in jit_call.keywords if k.arg}
        self.assertIn("batch", kw.get("do_not_specialize", []))
        self.assertIn("num_cache_lines", kw.get("do_not_specialize_on_alignment", []))

    @unittest.skipUnless(_cuda_ready(), "Requires CUDA GPU and Triton runtime")
    def test_varlen_spec_update_zero_extra_compiles_across_batches(self) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        dev_idx = dev.index
        dim, width, seqlen = 2560, 4, 4
        # stride_istate_tok = dim = 2560 (same memory layout as Qwen4Exp GDN state).
        state_len = 8
        num_cache_lines = 45  # non-multiple of 16

        torch.manual_seed(17)
        weight = torch.randn((dim, width), device=dev, dtype=torch.bfloat16) * 0.1
        bias = None

        base_x = torch.randn((20 * seqlen, dim), device=dev, dtype=torch.bfloat16) * 0.25
        init_state = (
            torch.randn((num_cache_lines, state_len, dim), device=dev, dtype=torch.bfloat16)
            .transpose(1, 2)
            * 0.1
        )

        def _run_batch(batch: int):
            x = base_x[: batch * seqlen].clone()
            out = torch.empty_like(x)
            conv_state = init_state.clone()
            conv_state_indices = torch.arange(1, batch + 1, device=dev, dtype=torch.int32)
            num_accepted = torch.ones((batch,), device=dev, dtype=torch.int32)
            query_start_loc = torch.arange(
                0, (batch + 1) * seqlen, seqlen, device=dev, dtype=torch.int32
            )
            res = causal_conv1d_update(
                x,
                conv_state,
                weight,
                bias,
                activation="silu",
                conv_state_indices=conv_state_indices,
                num_accepted_tokens=num_accepted,
                query_start_loc=query_start_loc,
                max_query_len=seqlen,
                validate_data=False,
                out=out,
            )
            torch.cuda.synchronize(dev)
            return res, conv_state

        out_b1, st_b1 = _run_batch(1)
        self.assertTrue(torch.isfinite(out_b1).all())
        before = len(_compiled_kernels(_causal_conv1d_update_kernel, dev_idx))
        self.assertGreater(before, 0)

        results = {}
        for batch in (3, 16, 20):
            out_b, st_b = _run_batch(batch)
            self.assertTrue(torch.isfinite(out_b).all())
            self.assertTrue(torch.equal(out_b[:seqlen], out_b1), msg=f"out mismatch at batch={batch}")
            self.assertTrue(torch.equal(st_b[1], st_b1[1]), msg=f"state mismatch at batch={batch}")
            results[batch] = len(_compiled_kernels(_causal_conv1d_update_kernel, dev_idx))

        for batch, count in results.items():
            self.assertEqual(
                count,
                before,
                msg=f"Unexpected extra Triton compile at batch={batch}: {before} -> {count}",
            )


if __name__ == "__main__":
    unittest.main()
