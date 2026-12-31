# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Host-only verify fast-path eligibility checks; no device reads or RNG state."""

from typing import Any

import numpy as np

_resample_compiled: set[tuple] = set()


def sampling_may_mask_logits(
    temperature: float, min_p: float, top_k: int, top_p: float, vocab_size: int
) -> bool:
    """Inputs are the normalized values in SamplingStates."""
    return bool(
        temperature != 0.0
        and (min_p != 0.0 or top_k != vocab_size or top_p != 1.0)
    )


def guard_spec_verify_fast_paths(
    all_greedy: bool,
    skip_masked_vocab_blocks: bool,
    *,
    synthetic: bool,
    step_keyed_rng: bool,
    watermark: bool,
) -> tuple[bool, bool]:
    """Keep Merlin's protected verification paths on the original kernels."""
    if synthetic or step_keyed_rng or watermark:
        return False, False
    return bool(all_greedy), bool(skip_masked_vocab_blocks)


def spec_verify_batch_flags(
    temperature: np.ndarray | None,
    may_mask: np.ndarray | None,
    idx_mapping: np.ndarray,
) -> tuple[bool, bool]:
    """Only the current chunk's persistent request slots determine eligibility.

    Without the host mirrors (``None``) both shortcuts stay off: the legacy launch.
    """
    if temperature is None or may_mask is None or idx_mapping.size == 0:
        return False, False
    return (
        bool(np.all(temperature[idx_mapping] == 0.0)),
        bool(np.any(may_mask[idx_mapping])),
    )


def resample_launcher(kernel: Any, grid: tuple[int, int]) -> Any:
    """``kernel[grid]``; before serving starts, each launch also compiles the kernel for the other kind of batch.

    The kernel exists twice: for batches in which some request masks tokens (top-p, top-k, min-p) and for batches in
    which none does. The warm-up's sampled steps mask and its greedy steps don't, on logits of different types. So the
    first request with a temperature and nothing else compiled its variant while serving. Same arguments, compiled only.
    """
    from vllm.merlin.triton_preload import serving_started

    launch = kernel[grid]
    if serving_started() or not hasattr(kernel, "warmup"):  # Triton's interpreter compiles nothing
        return launch

    def launch_and_compile(*args: Any, SKIP_MASKED_BLOCKS: bool, **kwargs: Any) -> Any:
        masks = {} if kwargs["WATERMARK"] else {"SKIP_MASKED_BLOCKS": not SKIP_MASKED_BLOCKS}  # never masked there
        dtypes = tuple(getattr(a, "dtype", a is None) for a in args)
        if masks and (kernel, dtypes, *masks.values()) not in _resample_compiled:
            _resample_compiled.add((kernel, dtypes, *masks.values()))
            kernel.warmup(*args, grid=grid, **kwargs, **masks)
        return launch(*args, SKIP_MASKED_BLOCKS=SKIP_MASKED_BLOCKS, **kwargs)

    return launch_and_compile
