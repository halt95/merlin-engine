# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side eligibility for Inkling2's target vocab-parallel greedy path."""

import numpy as np

import vllm.envs as envs
from vllm.merlin.vocab_parallel_argmax import greedy_verify_tokens


def greedy_batch_eligible(
    temperatures: np.ndarray,
    needs_processing: np.ndarray,
    *,
    has_logprobs: bool,
    has_prompt_logprobs: bool,
) -> bool:
    return bool(
        temperatures.size
        and np.all(temperatures == 0.0)
        and not np.any(needs_processing)
        and not has_logprobs
        and not has_prompt_logprobs
    )


def try_vocab_parallel_sample(runner, hidden_states, input_batch, grammar_output):
    """Return SamplerOutput, or None before doing any GPU work.

    Evaluated afresh on the active request-state indices, outside the
    forward CUDA graph. Every TP rank makes the same collective decision.
    """
    if not envs.VLLM_INKLING2_VOCAB_PARALLEL_ARGMAX:
        return None

    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        RejectionSampler,
        gather_draft_sampled,
    )

    compute = getattr(runner.model, "compute_greedy_tokens", None)
    sampler = runner.sampler
    if (
        compute is None
        or runner.vllm_config.lora_config is not None
        or runner.batch_sharder is not None
        or grammar_output is not None
        or input_batch.has_structured_output_reqs
        or input_batch.num_reqs == 0
        or type(sampler) is not Sampler
        or sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
    ):
        return None

    indices = input_batch.idx_mapping_np
    prompt = runner.prompt_logprobs_worker
    states = sampler.sampling_states
    if not greedy_batch_eligible(
        states.temperature.np[indices],
        sampler.needs_logits_processing[indices],
        has_logprobs=sampler.get_logprobs_dims(indices) is not None,
        has_prompt_logprobs=(
            prompt is not None and np.any(prompt.uses_prompt_logprobs[indices])
        ),
    ):
        return None
    # Preserve any explicit filtering, including unusual internal callers
    # that have not normalized temperature-zero SamplingParams.
    if (
        np.any(states.top_k.np[indices] != states.vocab_size)
        or np.any(states.top_p.np[indices] != 1.0)
        or np.any(states.min_p.np[indices] != 0.0)
        or np.any(np.diff(input_batch.cu_num_logits_np) < 1)
    ):
        return None

    rejection = runner.rejection_sampler
    verify = input_batch.num_draft_tokens > 0 and rejection is not None
    if verify and (
        type(rejection) is not RejectionSampler
        or rejection.enable_adaptive_verification
        or rejection.synthetic_conditional_rates is not None
        or rejection.use_block_verification
        or rejection.fly_window_size != 0
        or rejection.watermark_key is not None
        or rejection.step_keyed_rng
        or rejection.residual_diag is not None
    ):
        return None

    target = compute(hidden_states[input_batch.logits_indices])
    if verify:
        drafts, _ = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            sampler.req_states.prefill_len.gpu,
        )
        sampled, counts = greedy_verify_tokens(
            target,
            drafts,
            input_batch.cu_num_logits,
            rejection.num_speculative_steps,
        )
    else:
        sampled = target.view(-1, 1)
        counts = input_batch.seq_lens.new_ones(input_batch.num_reqs)

    counts, rejected = get_num_sampled_and_rejected(
        counts,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        sampler.req_states.prefill_len.gpu,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=counts,
        num_rejected=rejected,
    )
