# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MERLIN_HY4_ARGMAX_IPC P2P IPC AllGather dispatch."""

from __future__ import annotations

import os
import types
import unittest
from unittest import mock

try:
    import torch
    import vllm.distributed as vllm_dist
    import vllm.distributed.parallel_state as parallel_state
    import vllm.merlin.envs as merlin_envs
    from vllm.merlin import argmax_ipc, pp_comm_eager, vocab_parallel_argmax
except ModuleNotFoundError:
    torch = None
    vllm_dist = None
    parallel_state = None
    merlin_envs = None
    argmax_ipc = None
    pp_comm_eager = None
    vocab_parallel_argmax = None


@unittest.skipIf(
    torch is None or argmax_ipc is None or vocab_parallel_argmax is None,
    "torch/vllm not installed in host Python",
)
class Hy4ArgmaxIpcTests(unittest.TestCase):
    """Tests for MERLIN_HY4_ARGMAX_IPC gating, fallback, and warmup wiring."""

    def test_env_default_off_and_compile_factor(self) -> None:
        self.assertIn("MERLIN_HY4_ARGMAX_IPC", merlin_envs.MERLIN_ENV)
        self.assertIn("MERLIN_HY4_ARGMAX_IPC", merlin_envs.MERLIN_IGNORED)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MERLIN_HY4_ARGMAX_IPC", None)
            self.assertFalse(merlin_envs.read_registered("MERLIN_HY4_ARGMAX_IPC"))
            factors: dict[str, object] = {}
            merlin_envs.add_merlin_compile_factors(factors)
            self.assertNotIn("MERLIN_HY4_ARGMAX_IPC", factors)
        with mock.patch.dict(os.environ, {"MERLIN_HY4_ARGMAX_IPC": "1"}, clear=False):
            self.assertTrue(merlin_envs.read_registered("MERLIN_HY4_ARGMAX_IPC"))
            factors = {}
            merlin_envs.add_merlin_compile_factors(factors)
            self.assertIs(factors.get("MERLIN_HY4_ARGMAX_IPC"), True)

    def test_maybe_all_gather_guards(self) -> None:
        cpu_pair = torch.zeros((2, 2), dtype=torch.int32)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MERLIN_HY4_ARGMAX_IPC", None)
            self.assertIsNone(argmax_ipc.maybe_all_gather(cpu_pair))

        # Non-CUDA tensor or unsupported TP world size returns None even when enabled.
        with (
            mock.patch.dict(os.environ, {"MERLIN_HY4_ARGMAX_IPC": "1"}, clear=False),
            mock.patch.object(
                vllm_dist, "get_tensor_model_parallel_world_size", return_value=4
            ),
        ):
            self.assertIsNone(argmax_ipc.maybe_all_gather(cpu_pair))

        fake_cuda = mock.MagicMock()
        fake_cuda.is_cuda = True
        fake_cuda.dtype = torch.int32
        fake_cuda.ndim = 2
        fake_cuda.shape = (4, 2)
        with (
            mock.patch.dict(os.environ, {"MERLIN_HY4_ARGMAX_IPC": "1"}, clear=False),
            mock.patch.object(
                vllm_dist, "get_tensor_model_parallel_world_size", return_value=8
            ),
        ):
            self.assertIsNone(argmax_ipc.maybe_all_gather(fake_cuda))

    def test_internal_op_falls_back_to_tp_all_gather_when_ineligible(self) -> None:
        cpu_pair = torch.zeros((argmax_ipc.MAX_ROWS + 1, 2), dtype=torch.int32)
        expected = torch.zeros((argmax_ipc.MAX_ROWS + 1, 8), dtype=torch.int32)
        with (
            mock.patch.object(vllm_dist, "get_tp_group", return_value=object()),
            mock.patch.object(
                vllm_dist, "tensor_model_parallel_all_gather", return_value=expected
            ) as ag_mock,
        ):
            out = argmax_ipc._hy4_argmax_ipc_all_gather(cpu_pair)
        self.assertIs(out, expected)
        ag_mock.assert_called_once_with(cpu_pair, dim=-1)

    def test_vocab_parallel_argmax_uses_ipc_and_falls_back(self) -> None:
        logits = torch.tensor([[1.0, 5.0], [3.0, 2.0]], dtype=torch.float32)
        gathered_pairs = torch.cat(
            [
                vocab_parallel_argmax.local_argmax_pair(logits, 0, 4),
                vocab_parallel_argmax.local_argmax_pair(logits - 10.0, 2, 4),
            ],
            dim=-1,
        )
        with (
            mock.patch.object(
                vllm_dist, "get_tensor_model_parallel_rank", return_value=0
            ),
            mock.patch.object(
                vllm_dist, "get_tensor_model_parallel_world_size", return_value=2
            ),
            mock.patch.object(
                argmax_ipc, "maybe_all_gather", return_value=gathered_pairs
            ) as ipc_mock,
            mock.patch.object(
                vllm_dist, "tensor_model_parallel_all_gather"
            ) as nccl_mock,
        ):
            out = vocab_parallel_argmax.vocab_parallel_argmax(logits, 4)
        self.assertEqual(out.tolist(), [1, 0])
        ipc_mock.assert_called_once()
        nccl_mock.assert_not_called()

        with (
            mock.patch.object(
                vllm_dist, "get_tensor_model_parallel_rank", return_value=0
            ),
            mock.patch.object(
                vllm_dist, "get_tensor_model_parallel_world_size", return_value=2
            ),
            mock.patch.object(argmax_ipc, "maybe_all_gather", return_value=None),
            mock.patch.object(
                vllm_dist,
                "tensor_model_parallel_all_gather",
                return_value=gathered_pairs,
            ) as nccl_mock,
        ):
            out_fb = vocab_parallel_argmax.vocab_parallel_argmax(logits, 4)
        self.assertEqual(out_fb.tolist(), [1, 0])
        nccl_mock.assert_called_once()

    def test_warm_tp_pcie_ipc_communicator_only_warms_on_last_pp_rank(self) -> None:
        dev = torch.device("cpu")
        tp_group = types.SimpleNamespace(
            world_size=4, device_communicator=types.SimpleNamespace(fi_pcie_ipc_ar_comm=None)
        )
        with (
            mock.patch.object(parallel_state, "get_tp_group", return_value=tp_group),
            mock.patch.object(
                parallel_state,
                "get_pp_group",
                return_value=types.SimpleNamespace(is_last_rank=True),
            ),
            mock.patch.object(argmax_ipc, "warm_argmax_ipc") as warm_mock,
        ):
            pp_comm_eager.warm_tp_pcie_ipc_communicator(dev)
        warm_mock.assert_called_once_with(dev)

        with (
            mock.patch.object(parallel_state, "get_tp_group", return_value=tp_group),
            mock.patch.object(
                parallel_state,
                "get_pp_group",
                return_value=types.SimpleNamespace(is_last_rank=False),
            ),
            mock.patch.object(argmax_ipc, "warm_argmax_ipc") as warm_mock,
        ):
            pp_comm_eager.warm_tp_pcie_ipc_communicator(dev)
        warm_mock.assert_not_called()
