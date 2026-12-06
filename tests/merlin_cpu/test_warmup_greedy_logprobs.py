# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for greedy logprobs=0 speculative warmup."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu import warmup as gpu_warmup


def _fake_runner(spec_config):
    return SimpleNamespace(
        adaptive_verification=None,
        rejection_sampler=None,
        speculative_config=spec_config,
    )


class TestWarmupGreedyLogprobs(unittest.TestCase):
    def test_speculative_runner_warms_greedy_and_greedy_logprobs0(self) -> None:
        calls = []

        def fake_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            greedy=False,
            logprobs=None,
        ):
            calls.append((greedy, logprobs))

        runner = _fake_runner(spec_config=SimpleNamespace(method="mtp"))
        with patch.object(gpu_warmup, "_warmup_kernels", side_effect=fake_warmup):
            gpu_warmup.warmup_kernels(runner, lambda *a: None, lambda *a: None)

        self.assertEqual(
            calls,
            [
                (False, None),
                (True, None),
                (True, 0),
            ],
        )

    def test_non_speculative_runner_skips_greedy_passes(self) -> None:
        calls = []

        def fake_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            greedy=False,
            logprobs=None,
        ):
            calls.append((greedy, logprobs))

        runner = _fake_runner(spec_config=None)
        with patch.object(gpu_warmup, "_warmup_kernels", side_effect=fake_warmup):
            gpu_warmup.warmup_kernels(runner, lambda *a: None, lambda *a: None)

        self.assertEqual(calls, [(False, None)])

    def test_sampling_params_greedy_logprobs_zero(self) -> None:
        params = SamplingParams(temperature=0, logprobs=0)
        self.assertEqual(params.temperature, 0)
        self.assertEqual(params.logprobs, 0)


if __name__ == "__main__":
    unittest.main()
