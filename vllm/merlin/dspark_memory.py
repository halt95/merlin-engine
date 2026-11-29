# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Late DSpark TP1 memory, measured with real attention before KV sizing."""

MIB = 1 << 20
HEADROOM_BYTES = 524 * MIB
SLACK_BYTES = 256 * MIB


INKLING2_MODEL_TYPES = ("inkling2", "inkling2_loop")


def is_inkling2(model_config):
    """Target architecture from the model config; no flag."""
    return getattr(getattr(model_config, "hf_config", None),
                   "model_type", None) in INKLING2_MODEL_TYPES


def inkling2_dense_history(speculative_config, model_config):
    """Dense committed-token history for MERLIN_INKLING2_DRAFT=lookup|all: Inkling2
    DSpark targets only; every other runner keeps its stock history layout."""
    if getattr(speculative_config, "method", None) != "dspark" or not is_inkling2(model_config):
        return False
    from vllm import envs

    return envs.MERLIN_INKLING2_DRAFT in ("lookup", "all")


def needs_runtime_profile(runner):
    # Inkling2 targets only: other DSpark TP1 launches keep the stock path.
    return (
        getattr(getattr(runner, "speculative_config", None), "method", None)
        == "dspark"
        and getattr(getattr(runner, "parallel_config", None),
                    "tensor_parallel_size", None) == 1
        and is_inkling2(getattr(runner, "model_config", None))
    )


def profile_runtime(runner):
    """Use the throwaway KV cache; no serving KV exists yet.

    Include c1 and maximum concurrency at both prefill and K+1 verification,
    near the configured context ceiling. The sampler runs while target aux
    outputs are still live. Return persistent device growth separately from
    transient torch peak so an earlier image/forward peak is not counted twice.
    """
    import gc
    import torch

    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.empty_cache()
    free_before = torch.accelerator.get_memory_info()[0]
    torch.accelerator.reset_peak_memory_stats()
    for num_reqs in sorted({1, runner.max_num_reqs}):
        for decode in (False, True):
            tokens = (num_reqs * runner.decode_query_len
                      if decode else runner.max_num_tokens)
            hs, shs = runner._dummy_run(
                tokens,
                uniform_decode=decode,
                profile_num_reqs=num_reqs,
                profile_sampler=True,
                context_len=runner.max_model_len,
                is_profile=True,
            )
            del hs, shs
    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.empty_cache()
    stats = torch.accelerator.memory_stats()
    transient = max(
        stats["allocated_bytes.all.peak"] - stats["allocated_bytes.all.current"], 0
    )
    persistent = max(
        free_before - torch.accelerator.get_memory_info()[0], 0
    )
    return transient, persistent


def kv_budget(requested, free_before, non_kv, initial_peak, runtime_peak,
              late_persistent, graphs, kv_init, *, pin=None):
    """Retain the larger activation peak, late allocations and physical room."""
    extra = late_persistent + max(runtime_peak - initial_peak, 0)
    limit = min(requested, free_before - HEADROOM_BYTES)
    budget = limit - non_kv - graphs - kv_init - extra - SLACK_BYTES
    if budget <= 0:
        raise ValueError("DSpark TP1 cannot retain 524 MiB headroom")
    if pin is not None:
        if pin <= 0 or pin > budget:
            raise ValueError(
                f"DSpark TP1 KV pin {pin} exceeds safe budget {budget}; "
                "reduce KV_BYTES to retain 524+256 MiB"
            )
        return pin
    return budget


def check_headroom(peak):
    """Fail boot if real init/capture/preload growth consumed the free floor."""
    import torch

    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    room = torch.accelerator.get_memory_info()[0] - peak
    if room < HEADROOM_BYTES + SLACK_BYTES:
        raise ValueError("DSpark TP1 post-warmup peak headroom is below 524+256 MiB")
    return room
