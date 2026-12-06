# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side eligibility for target vocab-parallel greedy argmax."""

import numpy as np

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.vocab_parallel_argmax import (
    NAN_REJECTION,
    NAN_SAMPLER,
    greedy_verify_tokens,
)

logger = init_logger(__name__)

HY4_TARGET_ARGMAX_ENV = "MERLIN_HY4_TARGET_ARGMAX"
QWEN4_EXP_TARGET_ARGMAX_ENV = "MERLIN_QWEN4_EXP_TARGET_ARGMAX"
_REGISTERED_TARGET_ARGMAX_ENVS = frozenset({
    HY4_TARGET_ARGMAX_ENV,
    QWEN4_EXP_TARGET_ARGMAX_ENV,
})
_INKLING2_ARCHS = frozenset({
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
})

_VOCAB_PARALLEL_SAMPLE_COUNT = 0


def vocab_parallel_sample_count() -> int:
    """Host-side counter of completed vocab-parallel greedy sample calls."""
    return _VOCAB_PARALLEL_SAMPLE_COUNT


def reset_vocab_parallel_sample_count() -> None:
    """Clear the vocab-parallel greedy sample counter (for tests)."""
    global _VOCAB_PARALLEL_SAMPLE_COUNT
    _VOCAB_PARALLEL_SAMPLE_COUNT = 0


def _model_target_argmax_env(runner) -> str | None:
    model = getattr(runner, "model", None)
    if model is None:
        return None
    env_name = getattr(model, "vocab_parallel_argmax_env", None)
    if env_name in _REGISTERED_TARGET_ARGMAX_ENVS:
        return env_name
    return None


def _is_hy4_model(runner) -> bool:
    return _model_target_argmax_env(runner) == HY4_TARGET_ARGMAX_ENV


def _is_inkling2_model(runner) -> bool:
    """True only for Inkling2 models (never Hy4/Qwen4Exp or other architectures)."""
    model = getattr(runner, "model", None)
    if model is None:
        return False
    if getattr(model, "vocab_parallel_argmax_env", None) is not None:
        return False
    cls = type(model)
    if cls.__name__ in _INKLING2_ARCHS:
        return True
    if getattr(cls, "__module__", "").startswith("vllm.models.inkling2."):
        return True
    model_cfg = getattr(getattr(runner, "vllm_config", None), "model_config", None)
    archs = getattr(model_cfg, "architectures", None) or ()
    return any(arch in _INKLING2_ARCHS for arch in archs)


def vocab_parallel_argmax_enabled(runner) -> bool:
    """True when the runner should take the vocab-parallel greedy path.

    - Inkling2 models are gated strictly by ``VLLM_INKLING2_VOCAB_PARALLEL_ARGMAX``.
    - Models declaring a registered ``vocab_parallel_argmax_env``
      (``MERLIN_HY4_TARGET_ARGMAX`` for Hy4, ``MERLIN_QWEN4_EXP_TARGET_ARGMAX``
      for Qwen4Exp) are gated strictly by their own registered switch and
      require ``TP > 1`` (at TP1 there is no full-vocab logits AllGather to skip).
    Neither switch enables any other model family.
    """
    env_name = _model_target_argmax_env(runner)
    if env_name is not None:
        from vllm.merlin.envs import read_registered

        if not bool(read_registered(env_name)):
            return False
        parallel = getattr(
            getattr(runner, "vllm_config", None), "parallel_config", None
        )
        return getattr(parallel, "tensor_parallel_size", 1) > 1
    if _is_inkling2_model(runner):
        return bool(envs.VLLM_INKLING2_VOCAB_PARALLEL_ARGMAX)
    return False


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
    if not vocab_parallel_argmax_enabled(runner):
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

    global _VOCAB_PARALLEL_SAMPLE_COUNT
    rows = hidden_states[input_batch.logits_indices]
    env_name = _model_target_argmax_env(runner)
    if env_name is not None:
        logger.info_once(
            "Vocab-parallel target greedy argmax active (env=%s)",
            env_name,
            scope="process",
        )
        # Order all-NaN blocks like the sampler this path replaces.
        target = compute(rows, nan_mode=NAN_REJECTION if verify else NAN_SAMPLER)
    else:
        target = compute(rows)
    _VOCAB_PARALLEL_SAMPLE_COUNT += 1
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
