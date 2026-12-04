# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hy4 paired routed/shared MoE all-reduce EP>=2 eligibility."""

from __future__ import annotations

import types
import unittest

try:
    import torch
    from vllm.merlin import hy4_pair_reduce as pr
    from vllm.merlin.hy4_decode_cap import reset_stand_down_log
except ModuleNotFoundError:
    torch = None
    pr = None
    reset_stand_down_log = None


@unittest.skipIf(torch is None or pr is None, "torch/vllm not installed in host Python")
class Hy4PairReduceTests(unittest.TestCase):
    """Tests for ``vllm.merlin.hy4_pair_reduce``."""

    def tearDown(self) -> None:
        if pr is not None:
            pr.set_prepared_shapes(None)
        if reset_stand_down_log is not None:
            reset_stand_down_log()

    def _cfg(
        self,
        *,
        tp_size: int = 1,
        ep_size: int = 4,
        dp_size: int = 1,
        pcp_size: int = 1,
        is_sequence_parallel: bool = False,
        skip_final_all_reduce: bool = False,
    ):
        return types.SimpleNamespace(
            tp_size=tp_size,
            ep_size=ep_size,
            dp_size=dp_size,
            pcp_size=pcp_size,
            is_sequence_parallel=is_sequence_parallel,
            skip_final_all_reduce=skip_final_all_reduce,
        )

    def _transform(
        self,
        *,
        merlin_pair_reduce: bool = True,
        merlin_pair_reduce_cap: int = 64,
        reduce_commutative: bool = False,
    ):
        return types.SimpleNamespace(
            merlin_pair_reduce=merlin_pair_reduce,
            merlin_pair_reduce_cap=merlin_pair_reduce_cap,
            reduce_commutative=reduce_commutative,
        )

    def test_pack_unpack_roundtrip_even_and_odd(self) -> None:
        for m in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
            routed = torch.randn((m, pr.LATENT_DIM), dtype=torch.bfloat16)
            shared = torch.randn((m, pr.HIDDEN_DIM), dtype=torch.bfloat16)
            packed_shape = pr.packed_pair_shape(m)
            pr.set_prepared_shapes({packed_shape})
            self.assertTrue(pr.can_pair(routed, shared, max_tokens=64))
            packed = pr.pack_pair(routed, shared)
            self.assertEqual(packed.shape, packed_shape)
            out_r, out_s = pr.unpack_pair(packed)
            self.assertTrue(torch.equal(routed, out_r))
            self.assertTrue(torch.equal(shared, out_s))

    def test_ep2_and_ep4_eligible_while_invalid_topologies_rejected(self) -> None:
        routed = torch.zeros((4, pr.LATENT_DIM), dtype=torch.bfloat16)
        shared = torch.zeros((4, pr.HIDDEN_DIM), dtype=torch.bfloat16)
        shapes = {pr.packed_pair_shape(4)}
        tx = self._transform()

        for ep in (2, 4):
            self.assertTrue(
                pr.pair_reduce_eligible(
                    self._cfg(ep_size=ep),
                    tx,
                    routed,
                    shared,
                    already_reduced=False,
                    require_cuda=False,
                    prepared_shapes=shapes,
                ),
                f"expected EP={ep} to be eligible",
            )

        for bad_cfg in (
            self._cfg(ep_size=1),
            self._cfg(tp_size=2, ep_size=2),
            self._cfg(dp_size=2, ep_size=4),
            self._cfg(is_sequence_parallel=True, ep_size=4),
        ):
            self.assertFalse(
                pr.pair_reduce_eligible(
                    bad_cfg,
                    tx,
                    routed,
                    shared,
                    already_reduced=False,
                    require_cuda=False,
                    prepared_shapes=shapes,
                )
            )


if __name__ == "__main__":
    unittest.main()
