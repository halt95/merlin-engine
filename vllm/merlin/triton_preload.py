# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Load warmed Triton kernels onto the device at boot.

``JITFunction.warmup()`` compiles a specialization and caches it, but Triton
loads the binary (``CompiledKernel._init_handles`` -> ``load_binary``:
cuModuleLoadData, cuModuleGetFunction, cuFuncGetAttribute/SetAttribute) only
at the first real launch, from ``launch_metadata``. That first launch can come
in the middle of a forward pass. Under CUDA lazy module loading it then runs
while device work is pending, such as the PLE host-mapped pull's host-flag
wait, and can hang the worker. Loading every warmed specialization while
the boot warm-up still owns an idle device removes that first-launch load.

Loading only creates the module and function handles and sets the function's
shared-memory attribute. Nothing is launched and no tensor is read or
written, so no state is left behind.

Also here: the boot launch of the Mamba-hybrid accepted-count kernels, which
no warm-up reached (``warm_num_accepted_kernels``), and the post-warm-up
kernel-load monitor (``install_kernel_load_monitor``).

``preload_boot_kernels`` is general: it loads every specialization any boot
compile left in a JITFunction cache: the functions in Triton's registry plus
those a ``jit_post_compile_hook`` recorder saw (``install_compile_recorder``,
from ``Worker.load_model``).
A specialization first compiled while serving (one no warm-up produced)
still compiles and loads in the forward that needs it; the recorder logs it
(once per specialization, every rank) and nothing is written to disk.
"""

from __future__ import annotations

import contextlib
import functools
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_load_monitor_installed = False
_load_monitor_warns = True
_loads_seen: set[tuple[str, Any]] = set()

_recorder_installed = False
# id -> JITFunction compiled since the recorder went in (kept alive here).
_recorded: dict[int, Any] = {}
# After warm-up: a compile is a serving compile, logged once per key.
_serving_record = False
_serving_compiles_seen: set[tuple[str, str]] = set()
# Quiesce-before-load hook state.
_quiesce_installed = False
_serving_started = False
_quiesced_seen: set[tuple[str, Any]] = set()
_quiesce_failures_seen: set[str] = set()


def _current_device() -> Any:
    """The key Triton files this process's compiled kernels under: its
    ``driver.active.get_current_device()`` (the current CUDA device index)."""
    try:
        from triton.runtime import driver

        return driver.active.get_current_device()
    except Exception:
        import torch

        return torch.cuda.current_device()


def _compiled_kernels(jit_fn: Any, device: Any) -> list[Any]:
    """Every specialization a Triton ``JITFunction`` has cached for
    ``device``. ``load_binary`` loads into whatever CUDA context is current,
    so a kernel compiled for another device is never touched here."""
    fn = jit_fn
    # Autotuner / Heuristics wrap the JITFunction in ``.fn``.
    while not hasattr(fn, "device_caches") and hasattr(fn, "fn"):
        fn = fn.fn
    caches = getattr(fn, "device_caches", None)
    if not caches:
        return []
    # ``.get``: ``device_caches`` is a defaultdict; indexing would add a key.
    entry = caches.get(device)
    # (kernel_cache, kernel_key_cache, target, backend, binder) in Triton
    # 3.4+ (3.8.0 jit.py:689-700); the kernel cache is the first element.
    kernel_cache = entry[0] if isinstance(entry, tuple) else None
    return list(kernel_cache.values()) if isinstance(kernel_cache, dict) else []


def preload_triton_kernels(
    *jit_fns: Any, label: str = "", expected: int | None = None
) -> int:
    """Load each specialization of ``jit_fns`` cached for the current device
    now; return how many are loaded (already-loaded ones count, a second call
    is a no-op).

    A specialization that fails to load is logged and left to load at its
    first launch, as it would without the preload; boot does not fail for it.
    A shortfall (any failure, or fewer loaded than ``expected``, the number the
    warm-up compiled) is a WARNING with the counts, so a serving log shows when
    the preload did not take effect.
    """
    loaded, failed = _preload(jit_fns, _current_device())
    if not label:
        return loaded
    if failed or (expected is not None and loaded < expected):
        logger.warning(
            "Triton preload short for %s: loaded=%d failed=%d "
            "expected=%s; the rest load at their first launch",
            label, loaded, failed, expected,
        )
    else:
        logger.info(
            "Loaded %d warmed %s kernel binaries at boot.", loaded, label
        )
    return loaded


def preload_qsa_sparse_kernels(warmed: Any = None) -> int:
    """End of ``warmup_qsa_sparse_paged_attention``: the split-K partial
    kernel and its merge. ``warmed`` is the warm-up's (block_n, splits, warps)
    list: one partial per entry plus one merge per distinct split count > 1."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    expected = None
    if warmed is not None:
        expected = len(warmed) + len({s for _, s, _ in warmed if s > 1})
    return preload_triton_kernels(
        qsa._qsa_sparse_paged_gqa_splitk_kernel,
        qsa._qsa_merge_splitk_kernel,
        label="Qwen4Exp QSA sparse attention",
        expected=expected,
    )


def preload_qsa_indexer_decode_kernels(expected: int | None = None) -> int:
    """End of ``warmup_qsa_mqa_paged_decode``: the uniform decode scorer,
    one specialization per warm-up profile."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    return preload_triton_kernels(
        qsa_indexer._qsa_mqa_paged_uniform_kernel,
        label="Qwen4Exp QSA indexer decode",
        expected=expected,
    )


def _preload(
    jit_fns: tuple[Any, ...],
    device: Any,
    *,
    new_names: list[str] | None = None,
    failed_names: list[str] | None = None,
) -> tuple[int, int]:
    """Load every cached specialization of ``jit_fns`` on ``device``.
    Returns (loaded incl. already resident, failed). ``new_names`` collects
    the kernels this call loaded; with ``failed_names`` given, failures are
    collected there and logged at DEBUG instead of one WARNING each."""
    loaded = failed = 0
    for jit_fn in jit_fns:
        for cached in _compiled_kernels(jit_fn, device):
            kernel = None
            try:
                # An async compile (triton.AsyncCompileMode) caches a
                # FutureKernel, which forwards attribute reads to result():
                # resolve it explicitly, inside the try, so a failed compile
                # is caught here and the reset below lands on the real kernel.
                kernel = (cached.result()
                          if callable(getattr(type(cached), "result", None))
                          else cached)
                init_handles = getattr(kernel, "_init_handles", None)
                if init_handles is None:
                    continue
                if getattr(kernel, "module", None) is not None:
                    # Already loaded: never re-enter _init_handles for a
                    # resident key. Triton keeps the module while the kernel
                    # cache holds the CompiledKernel (3.8.0 compiler.py:439
                    # unloads it only when the kernel object is freed).
                    loaded += 1
                    continue
                init_handles()
                if new_names is not None:
                    new_names.append(str(getattr(kernel, "name", jit_fn)))
            except Exception:
                # Triton sets ``_run`` before ``load_binary`` (3.8.0
                # compiler.py:464/:479): when the load itself failed (module
                # still None) clear it, so the first launch rebuilds the
                # handles and retries. A failure after the module is set (the
                # thread-count check, a kernel_load_end_hook: :482-485) keeps
                # ``_run``: the launch then skips _init_handles and must still
                # have its launcher.
                if kernel is not None and getattr(kernel, "module", None) is None:
                    with contextlib.suppress(Exception):
                        kernel._run = None
                failed += 1
                if failed_names is not None:
                    failed_names.append(str(getattr(kernel, "name", jit_fn)))
                    logger.debug("Triton boot load of %s failed",
                                 failed_names[-1], exc_info=True)
                    continue
                logger.warning(
                    "Triton preload: %s did not load at boot; it loads at its "
                    "first launch instead",
                    getattr(kernel, "name", jit_fn),
                    exc_info=True,
                )
                continue
            loaded += 1
    return loaded, failed


def warm_num_accepted_kernels(runner: Any) -> bool:
    """Compile and load the Mamba-hybrid accepted-count kernels at boot.

    ``MambaHybridModelState.postprocess_state`` launches
    ``_fill_num_accepted_kernel`` on a non-last PP rank after every non-final
    prefill chunk (model_runner.py ``sample_tokens``: ``postprocess_state(
    idx_mapping, 0)``), and ``_scatter_num_accepted_kernel`` with a sampled
    count tensor. The boot warm-up prefills one-chunk prompts, so neither ran
    before serving, and the first real one could compile the fill kernel on
    PP0 inside the same window as the QSA load. A
    real launch with a ``-1`` request index returns before its store, so it
    changes nothing and leaves both kernels compiled and loaded.

    The argument types are the production ones, because Triton keys each
    specialization on them: ``idx_mapping`` is int64 (model_runner.py builds
    it with ``dtype=torch.int64``; the PP receive filter's ``async_tensor_h2d``
    of an intp array is int64 too), ``num_accepted_tokens_gpu`` is the state's
    own int32 buffer, the fill value is ``max(num_sampled, 1)`` = 1 (Triton
    specializes the int 1 on its own), and the scatter's sampled counts are
    int32 (sampler / rejection sampler).
    """
    # The GDN in_proj_ba split-K kernel has the same boot gap (see below); the
    # worker calls this function once, after every warm-up and capture.
    warm_gdn_ba_splitk_kernels(runner)
    # The prefill-checkpoint store kernel compiled mid-run on the Qwen4 quad soak.
    warm_checkpoint_export_kernels(runner)
    # The conv, RecoverSSM verify and QSA prefill kernels the same soak compiled.
    warm_serving_conv_kernels(runner)
    warm_qsa_prefill_logits_kernel(runner)
    # Flash-Next PP0 compiled _post_update_kernel after READY in serving.
    warm_post_update_kernel(runner)
    warm_inkling2_combine_kernel()
    warm_hy4_prefill_attn_kernels(runner)
    warm_cold_experts_count_kernel()
    warm_vision_rotary_kernel(runner)
    warm_short_draft_lane_kernels(runner)
    state = getattr(runner, "model_state", None)
    accepted = getattr(state, "num_accepted_tokens_gpu", None)
    if accepted is None:
        return False
    import torch

    from vllm.v1.worker.gpu.model_states import mamba_hybrid

    skip = torch.full((1,), -1, dtype=torch.int64, device=accepted.device)
    sampled = torch.ones(1, dtype=torch.int32, device=accepted.device)
    mamba_hybrid._fill_num_accepted_kernel[(1,)](skip, accepted, 1)
    mamba_hybrid._scatter_num_accepted_kernel[(1,)](skip, sampled, accepted)
    torch.cuda.synchronize(accepted.device)
    logger.info(
        "Warmed Mamba-hybrid fill/scatter num_accepted kernels at boot."
    )
    return True


def _post_update_warmup_cases(runner):
    """Scratch post_update arguments for this rank's serving signatures.

    Every row has idx_mapping -1, so the kernel returns before any load or
    store beyond its own index. Non-last PP ranks pass no bin counts and no
    query_start_loc; their num_rejected is the second row of one [2, n]
    int32 receive buffer (16-byte aligned only for n % 4 == 0); the token
    width is 1 without drafts and K + 1 with them; drafts may be absent.
    The last rank passes its sampler's bin counts and query_start_loc.
    """
    import torch

    states = getattr(runner, "req_states", None)
    handler = getattr(runner, "pp_handler", None)
    if states is None or handler is None:
        return  # only pipeline-parallel ranks were seen compiling it while serving
    device = runner.device

    def like(t):
        t = getattr(t, "gpu", t)
        return torch.empty_strided(
            (1,) * t.dim(), t.stride(), dtype=t.dtype, device=t.device
        )

    computed = like(states.num_computed_tokens)
    last = like(states.last_sampled_tokens)
    tokens = like(states.all_token_ids)
    total = like(states.total_len)
    drafts_out = getattr(states, "draft_tokens", None)
    steps = int(drafts_out.shape[1]) if drafts_out is not None else 0
    last_rank = handler.is_last_rank
    sampler = getattr(runner, "sampler", None)
    bins = None
    if last_rank and sampler is not None:
        counts = getattr(getattr(sampler, "penalties_state", None),
                         "output_bin_counts", None)
        bins = like(counts) if counts is not None else None
    for n in (1, 2, 3, 4):
        idx = torch.full((n,), -1, dtype=torch.int64, device=device)
        combined = torch.zeros((2, n), dtype=torch.int32, device=device)
        num_sampled, num_rejected = combined.unbind(0)
        for width in sorted({1, steps + 1}):
            sampled = torch.zeros((n, width), dtype=torch.int64, device=device)
            if last_rank:
                qsl = torch.zeros(n + 1, dtype=torch.int32, device=device)
                yield (idx, computed, last, bins, sampled, num_sampled.clone(),
                       num_rejected.clone(), qsl, tokens, total, None, drafts_out)
                continue
            draft_options = [None]
            if steps and drafts_out is not None:
                draft_options.append(sampled.new_zeros((n, steps)))
            for drafts in draft_options:
                out = (torch.empty((1, steps), dtype=drafts_out.dtype, device=device)
                       if drafts is not None else drafts_out)
                yield (idx, computed, last, None, sampled, num_sampled,
                       num_rejected, None, tokens, total, drafts, out)


def warm_post_update_kernel(runner: Any) -> int:
    """Compile _post_update_kernel's serving variants at boot (fail-soft)."""
    import torch

    try:
        from vllm.v1.worker.gpu.input_batch import post_update
    except Exception:
        return 0
    count = 0
    try:
        with torch.inference_mode():
            for args in _post_update_warmup_cases(runner):
                post_update(*args)
                count += 1
        if count:
            torch.cuda.synchronize(runner.device)
    except Exception as exc:
        logger.warning(
            "post_update warm-up failed (%s: %s); _post_update_kernel compiles "
            "on first use.", type(exc).__name__, exc,
        )
    return count


def warm_inkling2_combine_kernel() -> int:
    """Inkling 2 split-decode combine: every boot launch configuration with
    every padding class pair. Fail-soft; no-op unless the
    Inkling 2 attention ops were imported (only that lane launches them)."""
    import sys

    ops = sys.modules.get("vllm.models.inkling2.nvidia.ops.attention")
    if ops is None or not hasattr(ops, "warm_combine_padding_classes"):
        return 0
    try:
        count = ops.warm_combine_padding_classes()
    except Exception as exc:
        logger.warning(
            "Inkling 2 combine warm-up failed (%s: %s); its padding variants "
            "compile on first use.", type(exc).__name__, exc,
        )
        return 0
    if count:
        logger.info("Warmed %d Inkling 2 combine padding variant(s) at boot.", count)
    return count


def warm_vision_rotary_kernel(runner: Any) -> int:
    """Muse Glimmer's vision tower: the rotation for patch counts the start never encodes
    (``MuseGlimmerVisionEncoder.warm_rotary_kernel``). Fail-soft; no-op for every other
    model, and on pipeline stages behind the first, which never encode an image."""
    encoder = getattr(getattr(runner, "model", None), "vision_encoder", None)
    if not hasattr(encoder, "warm_rotary_kernel") or not getattr(runner, "is_first_pp_rank", True):
        return 0
    import torch

    try:
        with torch.inference_mode():
            count = encoder.warm_rotary_kernel()
        torch.cuda.synchronize()
    except Exception as exc:
        logger.warning(
            "Vision rotary warm-up failed (%s: %s); the kernel compiles at the "
            "first image that needs it.", type(exc).__name__, exc,
        )
        return 0
    logger.info("Warmed the vision tower's rotary kernel at boot: %d patch-count class(es).", count)
    return count


def _warm_one_token_slot_mapping(tables: Any, device: Any) -> int:
    """The slot mapping of a step with one token after another such step: Triton keys on the 1."""
    import torch

    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm.v1.worker import guard_telemetry
    from vllm.v1.worker.gpu import block_table

    if tables.num_kv_cache_groups == 0:
        return 0
    block_table._compute_slot_mappings_kernel.warmup(
        1,
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.zeros(2, dtype=torch.int32, device=device),
        torch.zeros(1, dtype=torch.int64, device=device),
        tables.block_table_ptrs,
        tables.block_table_strides,
        tables.num_blocks.gpu.stride(0),
        guard_telemetry.counter(guard_telemetry.SITE_SLOT_MAPPING, device),
        tables.block_sizes_tensor,
        tables.slot_mapping_enabled,
        tables.dcp_sharded,
        tables.ring,
        tables.slot_mappings,
        tables.slot_mappings.stride(0),
        tables.cp_rank,
        grid=(tables.num_kv_cache_groups, 2),
        CP_SIZE=tables.cp_size,
        CP_INTERLEAVE=tables.cp_interleave,
        PAD_ID=PAD_SLOT_ID,
        TRITON_BLOCK_SIZE=1024,
    )
    return 1


def _topk_beside_token_ids(limit: int) -> int:
    """How many top tokens a batch reads when one of its requests brings its own token ids and another
    one asks for top tokens. The kernel that joins them has this number as a constant: always the most
    that a request may ask for is one constant instead of 20. Each request still gets what it asked for,
    as in every batch of different numbers."""
    from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS

    return limit if 0 <= limit <= MAX_LOGPROB_TOKEN_IDS else 20


def _warm_token_logprobs(model_config: Any, device: Any) -> int:
    """The log-softmax of ``logprobs`` requests for every number of tokens the server allows, top ones or
    the request's own ``logprob_token_ids``, on logits in the model's dtype (greedy batches) and in
    FP32. The warm-up steps ask for 0 and 5."""
    import torch

    from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.sample import logprob

    vocab, limit = model_config.get_vocab_size(), model_config.max_logprobs
    widest = max(MAX_LOGPROB_TOKEN_IDS, vocab if limit < 0 else limit)
    # What Triton keys on: 1, a multiple of 16, or neither, and the block that holds the columns. One
    # more column than tokens (the sampled one); past two blocks of the largest size nothing new comes.
    columns = {}
    for n in range(1, min(widest, 2 * logprob._MAX_TOPK_BLOCK) + 2):
        block = min(triton.next_power_of_2(n), logprob._MAX_TOPK_BLOCK)
        columns.setdefault((n == 1, n % 16 == 0, block), n)
    count = 0
    for dtype in dict.fromkeys((model_config.dtype, torch.float32)):
        logits = torch.empty(1, dtype=dtype, device=device)
        for (_, _, block), n in columns.items():
            logprob._topk_log_softmax_kernel.warmup(
                torch.empty(n, dtype=torch.float32, device=device),
                logits,
                vocab,
                torch.empty(n, dtype=torch.int64, device=device),
                n,
                n,
                vocab,
                grid=(1,),
                BLOCK_SIZE=1024,
                TOPK_BLOCK_SIZE=block,
            )
            count += 1
    return count


def _warm_own_token_ids(sampler: Any, device: Any) -> int:
    """The kernel that puts a request's own ``logprob_token_ids`` (up to 256) beside the sampled token,
    alone and in a batch with top-token requests. No warm-up step has such a request."""
    import torch

    from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.sample import logprob

    state = sampler.logprob_token_ids_state
    own, num_own = state.token_ids.gpu, state.num_token_ids.gpu
    row = torch.empty(1, dtype=torch.int64, device=device)
    valid = torch.empty(1, dtype=torch.bool, device=device)
    variants = {}
    for top in sorted({0, sampler.min_topk_beside_token_ids}):
        for cols in range(max(top, 1), MAX_LOGPROB_TOKEN_IDS + 1):
            variants.setdefault((top, triton.next_power_of_2(cols), (cols + 1) % 16 == 0), cols)
    for (top, padded, _), cols in variants.items():
        logprob._fill_logprob_token_ids_kernel.warmup(
            row,
            cols + 1,
            valid,
            cols + 1,
            row,
            own,
            top or own.stride(0),
            row,
            num_own,
            own,
            own.stride(0),
            grid=(1,),
            NUM_TOPK=top,
            PADDED_COLS=padded,
        )
    return len(variants)


def warm_short_draft_lane_kernels(runner: Any) -> int:
    """Muse Glimmer with short drafter passes: the variants of three shared kernels that the warm-up
    steps do not reach. Compiled only, nothing is launched; ``preload_boot_kernels`` loads them.
    Fail-soft; no-op for every other lane."""
    from vllm.merlin import dflash_short_block

    config = getattr(runner, "vllm_config", None)
    if getattr(config, "speculative_config", None) is None or not dflash_short_block.short_widths(config):
        return 0
    if runner.is_last_pp_rank:
        # Before anything that can fail: every card of the stage needs the same number.
        runner.sampler.min_topk_beside_token_ids = _topk_beside_token_ids(config.model_config.max_logprobs)
    count = 0
    try:
        count += _warm_one_token_slot_mapping(runner.block_tables, runner.device)
        if runner.is_last_pp_rank:
            count += _warm_token_logprobs(config.model_config, runner.device)
            count += _warm_own_token_ids(runner.sampler, runner.device)
    except Exception as exc:
        logger.warning(
            "Short-draft kernel warm-up failed (%s: %s); the rest compile on first use.",
            type(exc).__name__, exc,
        )
    return count


def warm_cold_experts_count_kernel() -> int:
    """Adaptive cold-experts 1-CTA Triton counter: warm every production
    (device, E, BINS, dtype, alignment) specialization before READY. Fail-soft;
    no-op unless ``vllm.merlin.cold_experts`` is loaded with adaptive layers."""
    import sys

    ce = sys.modules.get("vllm.merlin.cold_experts")
    if ce is None:
        return 0
    seen: set[tuple[Any, int]] = set()
    try:
        if ce.adaptive_settings() is None:
            return 0
        layers = [
            s for s in ce.registered()
            if s.counts is not None and s.counts.is_cuda
        ]
        if not layers:
            return 0
        import torch

        from vllm.merlin.cold_experts_kernels import warm_count_decode_triton

        for s in layers:
            key = (s.counts.device, int(s.counts.numel()))
            if key in seen:
                continue
            seen.add(key)
            warm_count_decode_triton(*key)
        for device, _ in seen:
            torch.cuda.synchronize(device)
    except Exception as exc:
        logger.warning(
            "Cold-experts count_decode warm-up failed (%s: %s); its variants "
            "compile on first use.", type(exc).__name__, exc,
        )
        return 0
    if seen:
        logger.info(
            "Warmed cold-experts count_decode Triton kernel at boot: %d "
            "(device, E) signature(s).", len(seen),
        )
    return len(seen)


def warm_gdn_ba_splitk_kernels(runner: Any) -> int:
    """Compile and load every GDN in_proj_ba split-K specialization at boot.

    ``gdn_ba_splitk`` runs ``_ba_splitk_kernel`` only for ``M <= SPLITK_MAX_M``
    (16) tokens, and Triton specializes the int ``M`` (``M == 1``,
    ``M % 16 == 0``, other). The profile run (``M`` = max batched tokens) takes
    ``F.linear``, and CUDA-graph capture only reaches the configured capture
    sizes, so a specialization whose ``M`` is not among them (``M == 16`` when
    16 is not a capture size) is first reached by an eager forward, such as a
    short prefill, and would otherwise compile while serving. Launching
    the production function once per ``M`` in 1..16 on each distinct
    (weight shape, dtype, device) compiles every specialization the dispatch can
    reach; ``preload_boot_kernels`` then loads them. The launches write only
    their own temporary output, so serving state and numerics are unchanged
    (same kernel, same arguments as a serving call of that ``M``).

    Returns the number of distinct projections warmed."""
    get_model = getattr(runner, "get_model", None)
    model = None
    with contextlib.suppress(Exception):
        model = get_model() if callable(get_model) else getattr(runner, "model", None)
    if model is None or not hasattr(model, "modules"):
        return 0
    import torch

    from vllm.model_executor.layers.mamba.gdn import ba_splitk
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        ba_splitk_applies,
    )

    seen: set[tuple] = set()
    for module in model.modules():
        proj = getattr(module, "in_proj_ba", None)
        if proj is None or not hasattr(module, "use_ba_splitk"):
            continue
        if getattr(module, "use_ba_aux_stream", False):
            continue  # the aux-stream path never calls split-K
        if not ba_splitk_applies(module.use_ba_splitk, proj):
            continue
        weight = proj.weight
        key = (tuple(weight.shape), weight.dtype, weight.device)
        if key in seen:
            continue
        seen.add(key)
        with torch.inference_mode():
            for m in range(1, ba_splitk.SPLITK_MAX_M + 1):
                x = torch.zeros(
                    (m, weight.shape[1]), dtype=weight.dtype, device=weight.device
                )
                ba_splitk.gdn_ba_splitk(x, weight)
        torch.cuda.synchronize(weight.device)
    if seen:
        logger.info(
            "Warmed GDN in_proj_ba split-K kernels at boot: %d projection "
            "shape(s), M=1..%d.", len(seen), ba_splitk.SPLITK_MAX_M,
        )
    return len(seen)


def _bound_cache(layer: Any, count: int) -> Any:
    """The layer's first ``count`` bound cache tensors, or None while any of
    them is still the empty placeholder."""
    cache = getattr(layer, "kv_cache", None)
    if not isinstance(cache, (tuple, list)) or len(cache) < count:
        return None
    head = cache[:count]
    if any(not hasattr(c, "numel") or c.numel() == 0 for c in head):
        return None
    return head


def warm_checkpoint_export_kernels(runner: Any) -> int:
    """Compile and load the prefill-checkpoint store kernel at boot.

    ``store_cache_checkpoints_kernel`` (``MambaPrefillCheckpointExporter``)
    first runs when a prefill batch carries an internal prefix-cache
    checkpoint, which needs prefix caching with a host tier or a long shared
    prefix; the boot warm-up prefills short prompts, so it never reached it.
    The Qwen4 quad --swarm soak (MTP, TP2xPP2) logged it compiling on all
    four ranks mid-run (two specializations: the GDN layers' conv window plus
    recurrent state, and the PLE short-conv layers' conv window with an int64
    token map) next to a ~1.5 s whole-engine pause.

    Every layer that exports checkpoints (GDN and Mamba2 through
    ``warm_checkpoint``, Qwen4 PLE through ``warm_ple_checkpoint``) runs its
    production exporter once per argument variant on a scratch copy of its own
    cache layout, once per distinct layer signature; ``preload_boot_kernels``
    then loads the binaries. The stores go to scratch only, so serving state
    and numerics are unchanged. Not behind a knob: it is the same fail-soft
    boot warm-up as the other kernels here (a failed layer is logged and its
    kernel compiles at first use, as before).

    Returns the number of distinct layer signatures warmed."""
    vllm_config = getattr(runner, "vllm_config", None)
    if vllm_config is None:
        return 0
    import torch

    from vllm.merlin.serving_jit import iter_layers
    from vllm.merlin.serving_jit_profiles import (
        _is_ple_conv_layer,
        warm_checkpoint,
        warm_ple_checkpoint,
    )
    from vllm.model_executor.layers.mamba.abstract import (
        get_mamba_prefill_checkpoint_alignment,
    )
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2

    try:
        if get_mamba_prefill_checkpoint_alignment(vllm_config) is None:
            return 0  # no prefix cache, or a Mamba layer that cannot export
    except Exception:
        logger.warning(
            "Checkpoint-export warm-up skipped: could not read the checkpoint "
            "alignment", exc_info=True,
        )
        return 0
    dtype = vllm_config.model_config.dtype
    seen: set[tuple] = set()
    warmed = {"mamba": 0, "ple": 0}
    device = None
    start = time.perf_counter()
    with torch.inference_mode():
        for layer in iter_layers(runner):
            if isinstance(layer, MambaMixer2) or (
                isinstance(layer, QwenGatedDeltaNetAttention)
                and layer._exports_checkpoints
            ):
                caches, kind, warm = _bound_cache(layer, 2), "mamba", warm_checkpoint
            elif _is_ple_conv_layer(layer) and hasattr(layer, "_checkpoint_exporter"):
                caches, kind, warm = _bound_cache(layer, 1), "ple", warm_ple_checkpoint
            else:
                continue
            if caches is None:
                continue
            signature = (
                kind, type(layer), getattr(layer, "gdn_prefill_backend", None),
                getattr(layer, "conv_kernel_size", None),
                getattr(layer, "short_conv_dilation", None),
                tuple((tuple(c.shape[1:]), c.stride(), c.dtype) for c in caches),
                getattr(layer, "_checkpoint_buffer_spec", (None, None))[1:],
            )
            if signature in seen:
                continue
            seen.add(signature)
            device = caches[0].device
            try:
                warm(layer, dtype)
            except Exception:
                logger.warning(
                    "Checkpoint-export warm-up failed for %s; its store kernel "
                    "compiles at first use", type(layer).__name__, exc_info=True,
                )
                continue
            warmed[kind] += 1
    if device is not None:
        torch.cuda.synchronize(device)
    if seen:
        logger.info(
            "Warmed prefill-checkpoint store kernels at boot: %d GDN/Mamba2 "
            "and %d PLE layer signature(s) in %.1fs.",
            warmed["mamba"], warmed["ple"], time.perf_counter() - start,
        )
    return len(seen)


def warm_serving_conv_kernels(runner: Any) -> int:
    """Compile and load the spec-decode conv and verify kernels at boot.

    The Qwen4 quad --swarm soak (MTP, TP2xPP2) logged these compiling while
    serving, right after the first real request: the GDN layers'
    ``_causal_conv1d_update_kernel`` (spec/varlen path) and
    ``_gdn_recoverssm_verify_kernel``, and the PLE short-conv layers'
    ``_ple_conv_kernel`` and ``_ple_conv_writeback_kernel`` (the PLE warm-up
    existed, but only behind MERLIN_PREFILL_JIT_WARMUP and
    MERLIN_QWEN4_PLE_CONV_NOSPEC; it is called here directly, with neither
    switch set, and gained the unaligned token-map variant serving reaches).

    Every layer runs its production launch once per distinct layer signature on
    a scratch copy of its own cache layout (null-block state indices for the
    GDN kernels, three-row scratch for PLE), so no serving state is read or
    written. A failed layer is logged and its kernels compile at first use, as
    before. Returns the number of distinct layer signatures warmed."""
    vllm_config = getattr(runner, "vllm_config", None)
    if vllm_config is None:
        return 0
    import torch

    from vllm.merlin.serving_jit import iter_layers
    from vllm.merlin.serving_jit_profiles import (
        _is_ple_conv_layer,
        warm_gdn_recoverssm_verify,
        warm_gdn_spec_conv,
        warm_ple_short_conv,
    )
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return 0
    dtype = model_config.dtype
    seen: set[tuple] = set()
    ple_shapes: set[tuple] = set()
    warmed = {"conv": 0, "verify": 0, "ple": 0}
    device = None
    start = time.perf_counter()
    with torch.inference_mode():
        for layer in iter_layers(runner):
            jobs = []
            if isinstance(layer, QwenGatedDeltaNetAttention):
                if int(getattr(layer, "num_spec", 0) or 0) <= 0:
                    continue
                caches = _bound_cache(layer, 1)
                if caches is not None:
                    jobs.append(("conv", caches, lambda: warm_gdn_spec_conv(layer, dtype)))
                caches = _bound_cache(layer, 3)
                if caches is not None and getattr(layer, "use_gdn_recoverssm", False):
                    jobs.append(
                        ("verify", caches, lambda: warm_gdn_recoverssm_verify(layer, dtype))
                    )
            elif _is_ple_conv_layer(layer):
                caches = _bound_cache(layer, 1)
                if caches is not None:
                    jobs.append((
                        "ple", caches,
                        lambda: warm_ple_short_conv(layer, dtype, ple_shapes),
                    ))
            for kind, caches, warm in jobs:
                signature = (
                    kind, type(layer), getattr(layer, "num_spec", None),
                    getattr(layer, "short_conv_dilation", None),
                    tuple((tuple(c.shape[1:]), c.stride(), c.dtype) for c in caches),
                )
                if signature in seen:
                    continue
                seen.add(signature)
                device = caches[0].device
                try:
                    warm()
                except Exception:
                    logger.warning(
                        "Serving conv warm-up (%s) failed for %s; its kernel "
                        "compiles at first use", kind, type(layer).__name__,
                        exc_info=True,
                    )
                    continue
                warmed[kind] += 1
    if device is not None:
        torch.cuda.synchronize(device)
    if seen:
        logger.info(
            "Warmed spec-decode conv kernels at boot: %d GDN conv-update, %d "
            "GDN RecoverSSM verify and %d PLE short-conv layer signature(s) in "
            "%.1fs.",
            warmed["conv"], warmed["verify"], warmed["ple"],
            time.perf_counter() - start,
        )
    return len(seen)


def warm_qsa_prefill_logits_kernel(runner: Any) -> int:
    """Compile and load ``_qsa_mqa_paged_prefill_kernel`` at boot.

    ``_prefill_logits`` (QSA indexer prefill) first runs on the first real
    prefill; the Qwen4 quad soak logged its compile there. The boot warm-up
    covers the decode scorer only. This runs the production ladder walk (the
    first rung that fits the GPU, remembered in ``_prefill_config_index`` just
    as a real call remembers it) once on scratch tensors with no visible block,
    so the kernel returns before reading any cache or storing any logit.

    Triton keys the launch on what serving passes: the key cache's dtype,
    strides and whether its block count is 1 / a multiple of 16 / neither, the
    block table's width, an int32 ``query_start_loc`` and ``visible_blocks``
    that are slices of larger tensors (16-byte aligned only at some offsets: the
    unaligned one is warmed) and the guard counter, an unaligned int64 slice.
    The scratch uses its own counter, never the engine's, so no gate sees a
    launch outside an engine call. Returns the number of indexers warmed."""
    import sys

    qsa_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa_indexer")
    ops = sys.modules.get("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
    if qsa_module is None or ops is None:
        return 0
    import torch

    from vllm.merlin.serving_jit import iter_layers

    seen: set[tuple] = set()
    device = None
    start = time.perf_counter()
    with torch.inference_mode():
        for layer in iter_layers(runner):
            if not isinstance(layer, qsa_module.QSAIndexer):
                continue
            try:
                k_cache = layer.compressed_key_cache.kv_cache
                if not hasattr(k_cache, "numel") or k_cache.numel() == 0:
                    continue
                table = _block_table_for(runner, layer.compressed_key_cache.prefix)
                signature = (
                    layer.index_n_heads, layer.index_head_dim, k_cache.dtype,
                    tuple(k_cache.shape[1:]), k_cache.stride(),
                    1 if k_cache.shape[0] == 1 else k_cache.shape[0] % 16 == 0,
                    table.shape[1], table.stride(0),
                )
                if signature in seen:
                    continue
                seen.add(signature)
                device = k_cache.device
                _warm_qsa_prefill(ops, layer, k_cache, table)
            except Exception:
                logger.warning(
                    "QSA prefill kernel warm-up failed; it compiles at its "
                    "first launch", exc_info=True,
                )
    if device is not None:
        torch.cuda.synchronize(device)
    if seen:
        logger.info(
            "Warmed the QSA prefill logits kernel at boot: %d indexer "
            "signature(s) in %.1fs.", len(seen), time.perf_counter() - start,
        )
    return len(seen)


def _block_table_for(runner: Any, prefix: str) -> Any:
    group_id = next(
        i for i, group in enumerate(runner.kv_cache_config.kv_cache_groups)
        if prefix in group.layer_names
    )
    return runner.block_tables.input_block_tables[group_id]


def _warm_qsa_prefill(ops: Any, layer: Any, k_cache: Any, table: Any) -> None:
    import torch

    device = k_cache.device
    blocks = int(k_cache.shape[0])
    # Only the block count's class (== 1, % 16 == 0, other) is in the key.
    scratch_blocks = 1 if blocks == 1 else 16 if blocks % 16 == 0 else 3
    keys = torch.empty_strided(
        (scratch_blocks, *k_cache.shape[1:]), k_cache.stride(),
        dtype=k_cache.dtype, device=device,
    ).zero_()
    q = torch.zeros((1, layer.index_n_heads, layer.index_head_dim),
                    dtype=k_cache.dtype, device=device)
    width = int(table.shape[1])
    row = max(int(table.stride(0)), width)
    page_table = torch.zeros((1, row), dtype=torch.int32, device=device)[:, :width]
    logits = torch.zeros((1, 64), dtype=torch.float32, device=device)
    guard = torch.zeros(4, dtype=torch.int64, device=device)[1:]  # unaligned
    # (query_start_loc, visible_blocks) are slices of larger tensors: the soak
    # logged both unaligned (offset 1); the aligned pair is what any chunk start
    # that is a multiple of 4 passes.
    qsl_pair = torch.zeros(3, dtype=torch.int32, device=device)
    vis_pair = torch.zeros(2, dtype=torch.int32, device=device)
    variants = ((qsl_pair[1:], vis_pair[1:]), (qsl_pair[:2], vis_pair[:1]))
    key = ops._prefill_config_key(q, keys)
    candidates = ops._prefill_configs(keys.dtype, q.shape[1])
    index = ops._prefill_config_index.get(key, 0)

    def launch(rung, qsl, visible):
        tile_r, stages, num_warps, block_n = candidates[rung]
        ops._qsa_mqa_paged_prefill_kernel[(1, 1, 1)](
            q, keys, page_table, qsl, visible, logits,
            *q.stride()[:-1], *keys.stride()[:2],
            *page_table.stride()[:-1], *logits.stride()[:-1],
            1, 0, page_table.shape[1], keys.shape[0], guard,
            PAGE_SIZE=keys.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            TILE_R=tile_r,
            BLOCK_N=block_n,
            K_TILES=ops._PREFILL_K_TILES,
            STAGES=stages,
            num_warps=num_warps,
        )

    first = index
    while True:
        try:
            launch(index, *variants[0])
            break
        except ops._TritonOutOfResources:
            # Raised by the launcher before any launch, so nothing ran; the
            # real call walks to the next rung the same way.
            if index + 1 == len(candidates):
                raise
            index += 1
    if index != first:
        ops._prefill_config_index[key] = index
    for qsl, visible in variants[1:]:
        launch(index, qsl, visible)


# Scratch-only launches before serving.
def _hy4_indexer_warmup_cases(device, heads, budget, ratio, stride, sharded):
    """Serving signatures, including every chunk-start alignment modulo 16.

    Scalar scorer sizes/strides are unspecialized. Expansion has a fixed K/R
    and row strides. Only pointer alignment varies with the chunk start.
    DCP creates a fresh int64 upper bound; DCP1 slices the int32 metadata.
    No model weight, cache, output buffer or collective is touched.
    """
    import torch

    width = (budget + 1) * ratio
    groups = torch.full((1, budget), -1, dtype=torch.int32, device=device)
    positions = torch.full((16,), -1, dtype=torch.int64, device=device)
    active = torch.zeros(16, dtype=torch.bool, device=device)
    output = torch.empty_strided(
        (16, width), (stride, 1), dtype=torch.int32, device=device
    )
    q = torch.zeros((16, heads, 128), dtype=torch.uint8, device=device)
    weights = torch.zeros((16, heads), dtype=torch.float32, device=device)
    owners = torch.full((16,), -1, dtype=torch.int64, device=device)
    upper = torch.zeros(16, dtype=torch.int32, device=device)
    local_upper = torch.zeros(1, dtype=torch.int64, device=device)
    cache = torch.zeros((1, 64, 132), dtype=torch.uint8, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    for begin in range(16):
        row = slice(begin, begin + 1)
        expand = (groups, positions[row], ratio, active[row])
        score = (
            q[row], cache, weights[row], owners[row],
            local_upper if sharded else upper[row], table, 64,
        )
        yield expand, output[row], score


def _hy4_select_warmup_cases(device, budget):
    """Group-selection inputs whose Triton specializations serving can reach.

    The fused chain (_mask, _pack, _merge, _pick, _finish) specializes its
    integer sizes on ==1 and %16: the scoring width W (eager steps size it
    from the batch's longest context, so any W occurs), the candidate count
    min(budget, W) and the chunk's token count T. ``upper`` is a slice of the
    int32 per-token bound, so its pointer is 16-byte aligned only for chunk
    starts that are multiples of 4. The logits are a fresh float32 [T, W].
    """
    import torch

    wide = (budget // 16 + 2) * 16
    upper = torch.zeros(4 + 17, dtype=torch.int32, device=device)
    for width in (1, 16, 17, wide, wide + 1):
        for tokens in (1, 16, 17):
            logits = torch.full(
                (tokens, width), float("-inf"), dtype=torch.float32, device=device
            )
            for begin in (0, 1):  # aligned and misaligned bound slices
                yield logits, upper[begin:begin + tokens]


# (GitHub PR #40 by brandon-nuttall)
def _hy4_occ_kernels() -> bool:
    """MERLIN_HY4_OCC_KERNELS as hy4_kernels read it at import (False if not loaded)."""
    import sys

    module = sys.modules.get("vllm.merlin.hy4_kernels")
    return bool(getattr(module, "_OCC_KERNELS", False))


def warm_hy4_indexer_kernels(runner: Any) -> int:
    """Reach _expand, _paged_mqa_skip and the group-selection kernels on every
    participating PP/TP rank."""
    import sys

    # A no-op unless MERLIN_HY4_SPARSE_PREFILL=1.
    warm_hy4_prefill_kernels(runner)
    # Do not import a model (or evaluate its environment flags) on other lanes.
    module = sys.modules.get("vllm.models.hy_v4_flash.nvidia.compressed_indexer")
    if module is None:
        return 0
    fast = bool(module._INDEXER_FAST)
    # Still warm enabled A2 kernels when FAST=0.
    A2 = None
    a2_enabled = False
    try:
        from vllm.merlin import hy4_indexer_a2 as A2

        a2_enabled = A2.tiled_scorer_enabled() or A2.radix_select_enabled()
    except Exception as exc:
        logger.warning(
            "Hy4 indexer warm-up of a2 indexer failed (%s: %s); it compiles "
            "on first use.", type(exc).__name__, exc,
        )
    if not fast and not a2_enabled:
        return 0
    get_model = getattr(runner, "get_model", None)
    model = get_model() if callable(get_model) else getattr(runner, "model", None)
    if model is None:
        return 0
    import torch

    from vllm.merlin.hy4_indexer_glue import expand_groups_fused
    from vllm.merlin.hy4_kernels import paged_mqa_logits
    from vllm.merlin.hy4_kvshard import sharded_select_groups

    seen = set()
    failed: dict[str, BaseException] = {}
    for indexer in model.modules():
        if not isinstance(indexer, module.FlashCompressedIndexer):
            continue
        output = indexer.topk_indices_buffer
        if output.device.type != "cuda":
            continue
        key = (
            output.device, indexer.num_heads, indexer.group_budget,
            indexer.ratio, output.stride(0), indexer.layout.sharded,
        )
        if key in seen:
            continue
        seen.add(key)
        layout = indexer.layout
        # Fail soft: a warm-up error never aborts boot. One WARNING names the
        # kernel; the serving-time JIT monitor still reports its first compile.
        with torch.inference_mode():
            if fast:
                for expand, scratch, score in _hy4_indexer_warmup_cases(*key):
                    if scratch.shape[1] <= 8192 and "_expand" not in failed:
                        try:  # same fast-path limit as indexpool_ops
                            expand_groups_fused(*expand, out=scratch)
                        except Exception as exc:
                            failed["_expand"] = exc
                    if "_paged_mqa_skip" not in failed:
                        try:
                            paged_mqa_logits(*score, early_exit=True)
                            if _hy4_occ_kernels():
                                paged_mqa_logits(*score, early_exit=True, skip_oob=True)
                        except Exception as exc:
                            failed["_paged_mqa_skip"] = exc
                # Group selection exactly as the indexer calls it (fused or not,
                # per MERLIN_HY4_INDEXER_SELECT); the DCP all-gather is replaced
                # by a local stack of this rank's candidates (same shape/strides).
                if layout.sharded:
                    size = int(layout.dcp_size)

                    def gather(packed, size=size):
                        return torch.stack([packed] * size)

                for logits, upper in _hy4_select_warmup_cases(
                    output.device, indexer.group_budget
                ):
                    if "group select" in failed:
                        break
                    try:
                        if layout.sharded:
                            sharded_select_groups(
                                logits, upper, layout, indexer.group_budget, gather
                            )
                        else:
                            module.select_groups(logits, upper, indexer.group_budget)
                    except Exception as exc:
                        failed["group select"] = exc
            # Warm opt-in A2 kernels only when enabled.
            if a2_enabled and A2 is not None and "a2 indexer" not in failed:
                try:
                    A2.warm_a2_kernels(
                        output.device,
                        indexer.num_heads,
                        indexer.group_budget,
                        layout,
                    )
                except Exception as exc:
                    failed["a2 indexer"] = exc
        try:
            torch.cuda.synchronize(output.device)
        except Exception as exc:
            failed.setdefault("synchronize", exc)
    for kernel, exc in failed.items():
        logger.warning(
            "Hy4 indexer warm-up of %s failed (%s: %s); it compiles on first use.",
            kernel, type(exc).__name__, exc,
        )
    if seen:
        logger.info("Warmed Hy4 indexer kernels at boot: %d signature(s).", len(seen))
    return len(seen)


# compile/load prefill attention kernels at boot.
def warm_hy4_prefill_attn_kernels(runner: Any) -> int:
    """Compile every Hy4 prefill-attention Triton kernel at boot (fail-soft).

    No-op unless ``vllm.merlin.hy4_backend`` is loaded and
    ``MERLIN_HY4_PREFILL_ATTN=1``. Launches SWA, DSA dense-prefix, and DSA
    union on tiny scratch CUDA tensors for each distinct local
    ``Hy4TritonSparseImpl`` / ``Hy4TritonSWAImpl`` signature (on both the main
    model and any draft model) so serving-shaped prefills compile nothing after
    READY.
    """
    import sys

    hy4_backend = sys.modules.get("vllm.merlin.hy4_backend")
    if hy4_backend is None:
        return 0
    from vllm.merlin.hy4_prefill_attn import (
        prefill_attn_enabled,
        warm_prefill_attn_signature,
    )

    if not prefill_attn_enabled():
        return 0

    import torch

    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    vllm_config = getattr(runner, "vllm_config", None)
    model_config = getattr(runner, "model_config", None) or getattr(
        vllm_config, "model_config", None
    )
    main_dtype = getattr(model_config, "dtype", None) or torch.get_default_dtype()
    if main_dtype not in (torch.bfloat16, torch.float16):
        main_dtype = torch.bfloat16

    model_entries: list[tuple[Any, torch.dtype]] = []
    get_model = getattr(runner, "get_model", None)
    main_model = None
    with contextlib.suppress(Exception):
        main_model = (
            get_model() if callable(get_model) else getattr(runner, "model", None)
        )
    if main_model is not None and hasattr(main_model, "modules"):
        model_entries.append((main_model, main_dtype))
    speculator = getattr(runner, "speculator", None)
    draft_model = getattr(speculator, "model", None)
    if (
        draft_model is not None
        and draft_model is not main_model
        and hasattr(draft_model, "modules")
    ):
        draft_cfg = getattr(speculator, "draft_model_config", None)
        draft_dtype = getattr(draft_cfg, "dtype", None) or main_dtype
        if draft_dtype not in (torch.bfloat16, torch.float16):
            draft_dtype = main_dtype
        model_entries.append((draft_model, draft_dtype))
    if not model_entries:
        return 0

    impl_cls = hy4_backend.Hy4TritonSparseImpl
    runner_device = getattr(runner, "device", None)

    seen: set[tuple] = set()
    devices: set[Any] = set()
    failed = False
    for model, dtype in model_entries:
        for module in model.modules():
            impl = (
                module
                if isinstance(module, impl_cls)
                else getattr(module, "impl", None)
            )
            if not isinstance(impl, impl_cls):
                continue
            if not getattr(impl, "_prefill_attn", False):
                continue
            if isinstance(getattr(impl, "index_group", None), HiSparseMLAIndexGroup):
                continue
            sinks = getattr(impl, "sinks", None)
            topk_buf = getattr(impl, "topk_indices_buffer", None)
            device = (
                sinks.device
                if sinks is not None and hasattr(sinks, "device")
                else topk_buf.device
                if topk_buf is not None and hasattr(topk_buf, "device")
                else runner_device
            )
            if device is None or getattr(device, "type", None) != "cuda":
                continue
            sliding_window = getattr(impl, "sliding_window", None)
            is_swa = isinstance(sliding_window, int) and sliding_window > 0
            dcp_world_size = int(getattr(impl, "dcp_world_size", 1))
            if is_swa and dcp_world_size > 1:
                continue
            packed = getattr(impl, "kv_cache_dtype", "") == "fp8_ds_mla"
            use_dcp = (not is_swa) and dcp_world_size > 1
            has_sink = sinks is not None
            write_lse = bool(getattr(impl, "need_to_return_lse_for_decode", False))
            scale = float(impl.scale)
            key = (
                device,
                dtype,
                packed,
                is_swa,
                use_dcp,
                has_sink,
                write_lse,
                scale,
            )
            if key in seen:
                continue
            seen.add(key)
            devices.add(device)
            try:
                with torch.inference_mode():
                    warm_prefill_attn_signature(
                        device=device,
                        dtype=dtype,
                        packed=packed,
                        is_swa=is_swa,
                        use_dcp=use_dcp,
                        has_sink=has_sink,
                        write_lse=write_lse,
                        scale=scale,
                    )
            except Exception as exc:
                if not failed:
                    failed = True
                    logger.warning(
                        "Hy4 prefill-attention warm-up failed (%s: %s); "
                        "its kernels compile on first use.",
                        type(exc).__name__,
                        exc,
                    )
    for dev in devices:
        with contextlib.suppress(Exception):
            torch.cuda.synchronize(dev)
    if seen:
        logger.info(
            "Warmed Hy4 prefill-attention kernels at boot: %d signature(s).",
            len(seen),
        )
    return len(seen)


# (GitHub PR #21 by brandon-nuttall)
def warm_hy4_prefill_kernels(runner: Any) -> int:
    """With MERLIN_HY4_SPARSE_PREFILL=1 only: warm the Hy4 prefill kernels (stock
    ``num_splits=1`` and ``sparse_mla_prefill``) on every participating rank so
    the first prefill has no runtime JIT compile. Off, it returns 0 at once and
    allocates nothing (no boot change)."""
    import sys

    # Only act when the Hy4 backend is actually loaded in this worker process.
    module = sys.modules.get("vllm.merlin.hy4_backend")
    # The decode split warm-up below also runs
    # on a sparse-decode-only lane, but only with MERLIN_HY4_OCC_KERNELS=1.
    occ = _hy4_occ_kernels()
    if module is None or not (
        getattr(module, "_SPARSE_PREFILL", False)
        or (occ and getattr(module, "_SPARSE_DECODE", False))
    ):
        return 0
    get_model = getattr(runner, "get_model", None)
    model = get_model() if callable(get_model) else getattr(runner, "model", None)
    if model is None:
        return 0

    import torch

    from vllm.merlin import hy4_kernels as hk
    from vllm.merlin.hy4_reference import window_indices

    impl_cls = module.Hy4TritonSparseImpl
    seen: set[tuple] = set()
    failed: dict[str, BaseException] = {}
    devices_seen: set[torch.device] = set()
    cfg_dtype = getattr(getattr(runner, "model_config", None), "dtype", None)
    if cfg_dtype in (torch.float16, torch.bfloat16):
        default_q_dtype = cfg_dtype
    else:
        default_q_dtype = (
            torch.float16 if torch.get_default_dtype() == torch.float16 else torch.bfloat16
        )

    for mod in model.modules():
        impl = getattr(mod, "impl", None)
        if impl is None or not isinstance(impl, impl_cls):
            continue
        sinks = getattr(impl, "sinks", None)
        topk = getattr(impl, "topk_indices_buffer", None)
        if sinks is not None:
            device = sinks.device
            heads = int(sinks.shape[0])
            has_sink = True
        elif topk is not None:
            device = topk.device
            heads = int(impl.num_heads) * int(impl.dcp_world_size)
            has_sink = False
        else:
            continue
        if device.type != "cuda":
            continue
        is_swa = bool(getattr(impl, "is_swa_attention", False))
        dcp_ws = int(getattr(impl, "dcp_world_size", 1))
        has_lengths = (not is_swa) and (dcp_ws > 1)
        k_width = int(topk.shape[1]) if topk is not None else (512 if is_swa else 2048)
        idx_dtype = topk.dtype if topk is not None else torch.int32
        packed = getattr(impl, "kv_cache_dtype", "fp8_ds_mla") == "fp8_ds_mla"
        scale = float(impl.scale)
        use_res = bool(getattr(impl, "_use_reserved_output", False))
        key = (
            device, heads, packed, scale, has_sink, is_swa, has_lengths,
            k_width, idx_dtype, default_q_dtype, use_res,
        )
        if key in seen:
            continue
        seen.add(key)
        devices_seen.add(device)

        t_warm = 65
        if use_res:
            out_ws = hk._SPARSE_OUTPUT.get((device.type, device.index))
            if out_ws is not None:
                t_warm = min(t_warm, int(out_ws.rows))
        n_rows = 64
        kv_shape = (n_rows, 656) if packed else (n_rows, 576)
        kv_dtype = torch.uint8 if packed else default_q_dtype
        with torch.inference_mode():
            kv = torch.zeros(kv_shape, dtype=kv_dtype, device=device)
            q = torch.zeros((t_warm, heads, 576), dtype=default_q_dtype, device=device)
            sinks_arg = (
                torch.zeros((heads,), dtype=torch.float32, device=device)
                if has_sink else None
            )
            lengths_arg = (
                torch.full((t_warm,), k_width, dtype=torch.int32, device=device)
                if has_lengths else None
            )
            if is_swa:
                pos = torch.arange(511, 511 + t_warm, device=device)
                logical = window_indices(pos, min(k_width, 512), k_width)
                idx = torch.where(logical >= 0, logical % n_rows, -1).to(idx_dtype)
                if t_warm >= 5:
                    # Force block 1 into boundary path so _swa_boundary_rows compiles too.
                    idx[4] = idx[0]
            else:
                idx = torch.zeros((t_warm, k_width), dtype=idx_dtype, device=device)

            tag = "swa" if is_swa else "sparse"
            if module._SPARSE_PREFILL and f"stock_{tag}" not in failed:
                try:
                    hk.sparse_mla(
                        q, kv, idx, scale, sinks=sinks_arg, lengths=lengths_arg,
                        num_splits=1, use_reserved_output=use_res,
                    )
                except Exception as exc:
                    failed[f"stock_{tag}"] = exc
            if module._SPARSE_PREFILL and f"prefill_{tag}" not in failed:
                try:
                    hk.sparse_mla_prefill(
                        q, kv, idx, scale, sinks=sinks_arg, lengths=lengths_arg,
                        use_reserved_output=use_res, is_swa=is_swa,
                    )
                except Exception as exc:
                    failed[f"prefill_{tag}"] = exc
            # (GitHub PR #40) - every split count
            # the OCC schedules can pick, so post-ready JIT stays 0.
            if occ and getattr(module, "_SPARSE_DECODE", False) and f"decode_{tag}" not in failed:
                # SPLITS stays a constexpr in this port (the stock kernels keep
                # their exact binaries), so each split count is its own variant:
                # warm every count both below (t <= 8) and above (t = 64) the
                # high-occupancy row floor, so hi_occ and stock tiles are covered.
                try:
                    t8 = min(8, t_warm)
                    t64 = min(64, t_warm)
                    hb = getattr(module, "_SPARSE_DECODE_HEAD_BLOCK", None)
                    lens = lengths_arg
                    if is_swa:
                        for sp in hk.SWA_ALLOWED_SPLITS[1:]:
                            for tw in dict.fromkeys((t8, t64)):
                                hk.sparse_mla(
                                    q[:tw], kv, idx[:tw], scale, sinks=sinks_arg,
                                    lengths=None, num_splits=sp, use_reserved_output=use_res,
                                )
                        # The backend sends SWA rows to sparse_mla_decode only
                        # up to its row cap (4: below the hi_occ floor), with
                        # the runtime split choice: warm exactly those calls.
                        cap = int(getattr(impl, "sparse_decode_max_rows", 4))
                        for tw in range(1, min(cap, t_warm) + 1):
                            hk.sparse_mla_decode(
                                q[:tw], kv, idx[:tw], scale, sinks=sinks_arg,
                                lengths=None, head_block=hb,
                                use_reserved_output=use_res, one_wave=True,
                            )
                    else:
                        for sp in hk.OCC_DECODE_SPLITS[1:]:
                            for tw in dict.fromkeys((min(4, t_warm), t8)):
                                hk.sparse_mla_decode(
                                    q[:tw], kv, idx[:tw], scale, sinks=sinks_arg,
                                    lengths=(lens[:tw] if lens is not None else None),
                                    num_splits=sp, head_block=hb,
                                    use_reserved_output=use_res,
                                )
                except Exception as exc:
                    failed[f"decode_{tag}"] = exc

    for device in devices_seen:
        try:
            torch.cuda.synchronize(device)
        except Exception as exc:
            failed.setdefault("synchronize", exc)
    for kernel, exc in failed.items():
        logger.warning(
            "Hy4 prefill warm-up of %s failed (%s: %s); it compiles on first use.",
            kernel, type(exc).__name__, exc,
        )
    if seen:
        logger.info("Warmed Hy4 prefill kernels at boot: %d signature(s).", len(seen))
    return len(seen)


# --- Every boot compile loaded at boot -------------------------------------


def _jit_function_registry() -> dict[str, Any]:
    """Triton's own map of every JITFunction constructed, keyed
    ``module:qualname`` (3.8.0 jit.py:799, ``JITFunction.__init__``)."""
    try:
        from triton.runtime import jit as triton_jit
    except Exception:
        return {}
    registry = getattr(triton_jit, "_triton_jit_function_registry", None)
    return registry if isinstance(registry, dict) else {}


def _guard_specialization_serializer(jit_module: Any = None) -> None:
    """With any post-compile hook set, Triton serializes each compile's
    specialization (3.8.0 jit.py:654) and a non-JSON constexpr raises out of
    the compile. Same guard as ``vllm.utils.jit_monitor`` (whose marker it
    sets, so neither wraps twice), needed earlier: the recorder runs during
    warm-up, before the JIT monitor."""
    if jit_module is None:
        try:
            from triton.runtime import jit as jit_module
        except Exception:
            return
    original = getattr(jit_module, "serialize_specialization_data", None)
    if original is None or getattr(original, "_vllm_guarded", False):
        return

    @functools.wraps(original)
    def _guarded(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        except (TypeError, ValueError):
            return None

    _guarded._vllm_guarded = True  # type: ignore[attr-defined]
    jit_module.serialize_specialization_data = _guarded


def _log_serving_compile(kwargs: dict) -> None:
    name = str(getattr(kwargs.get("fn"), "name", "<unknown>"))
    ident = (name, str(kwargs.get("key")))
    if ident in _serving_compiles_seen:
        return
    _serving_compiles_seen.add(ident)
    # The launch repr carries each argument's specialised type (alignment,
    # ==1, %16 classes) and the key the full specialisation, so a serving log names
    # the exact variant a warm-up must add.
    logger.warning(
        "Triton kernel first compiled while serving: %s (no warm-up "
        "produced this specialization; it loads in this forward) repr=%s key=%s",
        name, str(kwargs.get("repr"))[:1500], str(kwargs.get("key"))[:1500],
    )


def _on_compile(**kwargs: Any) -> None:
    # Never let the recorder break a compile.
    with contextlib.suppress(Exception):
        jit_fn = getattr(kwargs.get("fn"), "jit_function", None)
        if jit_fn is None:
            return
        _recorded.setdefault(id(jit_fn), jit_fn)
        if _serving_record:
            _log_serving_compile(kwargs)


def install_compile_recorder(knobs: Any = None, *, jit_module: Any = None) -> bool:
    """Record every JITFunction compiled from now on (call before the model
    loads): ``preload_boot_kernels`` loads what they cached, and once armed
    (``arm_serving_recorder``) a compile is logged as a serving compile.
    Chains any existing ``knobs.runtime.jit_post_compile_hook``; the JIT
    monitor installed later chains this one. Idempotent. ``jit_module``
    (default ``triton.runtime.jit``) is where the serializer is guarded."""
    global _recorder_installed
    if _recorder_installed:
        return True
    if knobs is None:
        try:
            from triton import knobs
        except Exception:
            return False
    # Before the hook goes in: from then on every compile serializes.
    _guard_specialization_serializer(jit_module)
    runtime = getattr(knobs, "runtime", None)
    if runtime is None or not hasattr(runtime, "jit_post_compile_hook"):
        return False
    hook = runtime.jit_post_compile_hook
    if callable(getattr(hook, "add", None)):
        hook.add(_on_compile)
    elif hook is None:
        runtime.jit_post_compile_hook = _on_compile
    else:
        previous = hook

        def _chained(**kwargs: Any) -> Any:
            _on_compile(**kwargs)
            return previous(**kwargs)

        runtime.jit_post_compile_hook = _chained
    _recorder_installed = True
    return True


def serving_started() -> bool:
    """Whether the warm-up is over and the kernel-load monitor watches."""
    return _serving_started


def arm_serving_recorder(enabled: bool) -> None:
    """From here on a compile is a serving compile: log it (``enabled``),
    or only record it (JIT warm-up off)."""
    global _serving_record
    _serving_record = bool(enabled)

    from vllm.merlin.serving_jit import arm

    arm()


def preload_boot_kernels() -> int:
    """Load every specialization a boot compile left cached for this device:
    Triton's registry plus the recorder's functions (a factory closure's
    function is shadowed in the registry). Call after the last warm-up
    launch, before the monitors. Returns how many it newly loaded; one that
    cannot load (e.g. a too-large autotune config) stays for its first
    launch, which fails or loads as it did before."""
    functions: dict[int, Any] = {}
    for jit_fn in list(_jit_function_registry().values()):
        functions.setdefault(id(jit_fn), jit_fn)
    for jit_fn in list(_recorded.values()):
        functions.setdefault(id(jit_fn), jit_fn)
    new_names: list[str] = []
    failed_names: list[str] = []
    free_before = _device_free_bytes()
    loaded, failed = _preload(tuple(functions.values()), _current_device(),
                              new_names=new_names, failed_names=failed_names)
    free_after = _device_free_bytes()
    cost = ("n/a" if free_before is None or free_after is None
            else f"{(free_before - free_after) / 2**20:.1f} MiB")
    args = (len(new_names), loaded, cost,
            ", ".join(sorted(set(new_names))) or "-")
    if failed:
        logger.warning(
            "Triton boot load: loaded=%d new of %d resident, device "
            "memory %s (%s); failed=%d (%s), those load at their first launch",
            *args, failed, ", ".join(sorted(set(failed_names))),
        )
    else:
        logger.info(
            "Triton boot load: loaded=%d new of %d resident, device "
            "memory %s (%s)", *args,
        )
    # Clear cold-expert boot-warmup routing counters and staging stats before READY
    # so profile_run / serving_jit dummy forwards leave no prefill_pending state.
    try:
        from vllm.merlin import cold_experts

        cold_experts.reset_runtime_state()
    except Exception:
        logger.debug(
            "cold_experts.reset_runtime_state skipped during boot preload",
            exc_info=True,
        )
    return len(new_names)


def _device_free_bytes() -> int | None:
    """Free device memory, so the boot log shows what the loads cost."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.mem_get_info()[0])
    except Exception:
        return None


def _hook_kernel_name(args: tuple, kwargs: dict) -> str:
    name = kwargs.get("name")
    if isinstance(name, str):
        return name
    # Triton calls the hook positionally: (module, function, name,
    # metadata_group, hash).
    if len(args) > 2 and isinstance(args[2], str):
        return args[2]
    return next((a for a in args if isinstance(a, str)), "<unknown>")


def _hook_kernel_hash(args: tuple, kwargs: dict) -> Any:
    if "hash" in kwargs:
        return kwargs["hash"]
    return args[4] if len(args) > 4 else None


def _on_kernel_load(*args: Any, **kwargs: Any) -> None:
    # Never let logging break a kernel load.
    with contextlib.suppress(Exception):
        name = _hook_kernel_name(args, kwargs)
        key = (name, _hook_kernel_hash(args, kwargs))
        # Once per kernel binary: a load that keeps failing re-fires the hook
        # on every launch attempt.
        if key in _loads_seen:
            return
        _loads_seen.add(key)
        if _load_monitor_warns:
            logger.warning(
                "Triton kernel load after warm-up: %s (a module load in the "
                "middle of a forward can hang a pipeline-parallel step; warm "
                "it)", name,
            )
        else:
            logger.info(
                "Triton kernel load after warm-up: %s (JIT warm-up is off, so "
                "first launches load lazily)", name,
            )


def install_kernel_load_monitor(knobs: Any = None, *, warn: bool = True) -> bool:
    """Log every Triton kernel binary load from now on (call once warm-up and
    graph capture are done), once per (name, hash). Uses
    ``knobs.runtime.kernel_load_start_hook`` (Triton 3.8.0: a HookChain fired
    in ``CompiledKernel._init_handles`` before ``load_binary``). ``warn``
    False (JIT warm-up disabled, so lazy first loads are expected) logs at
    INFO; the monitor stays installed either way. Returns False when this
    Triton has no such hook. Idempotent: a second call adds no second hook."""
    global _load_monitor_installed, _load_monitor_warns, _serving_started
    _load_monitor_warns = warn
    # Warm-up and capture are over: from here a load is a serving load,
    # which the quiesce hook drains the stream for.
    _serving_started = True
    # Compiles from here on are serving compiles: log them, unless
    # JIT warm-up is off.
    install_compile_recorder(knobs)
    arm_serving_recorder(warn)
    if _load_monitor_installed:
        return True
    if knobs is None:
        try:
            from triton import knobs
        except Exception:
            return False
    runtime = getattr(knobs, "runtime", None)
    if runtime is None or not hasattr(runtime, "kernel_load_start_hook"):
        logger.warning("Triton has no kernel_load_start_hook; the kernel-load "
                       "monitor is not installed")
        return False
    _chain_load_start_hook(runtime, _on_kernel_load)
    _load_monitor_installed = True
    logger.info("Triton kernel-load monitor armed: any later binary "
                "load logs 'Triton kernel load after warm-up'.")
    return True


def _chain_load_start_hook(runtime: Any, fn: Any) -> None:
    """Add ``fn`` to ``runtime.kernel_load_start_hook``: a 3.8.0 HookChain
    (``add``), else become the hook or wrap the existing one, so the monitor
    and the quiesce hook both run whichever is installed first."""
    hook = runtime.kernel_load_start_hook
    if callable(getattr(hook, "add", None)):
        hook.add(fn)
    elif hook is None:
        runtime.kernel_load_start_hook = fn
    else:
        previous = hook

        def _chained(*args: Any, **kwargs: Any) -> Any:
            fn(*args, **kwargs)
            return previous(*args, **kwargs)

        runtime.kernel_load_start_hook = _chained


# --- Quiesce the compute stream before a serving-time load ----------------


def _torch_cuda() -> Any:
    import torch

    return torch.cuda


def _gpu_sync_allowed() -> Any:
    try:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    except Exception:
        return contextlib.nullcontext()
    return gpu_sync_allowed()


# A kernel binary takes a few MiB of driver memory; below this much free, PyTorch's
# unused cached blocks go back to the driver first.
_LOAD_MIN_FREE_BYTES = 64 << 20


def _free_memory_for_load(cuda: Any, name: str) -> None:
    """PyTorch keeps the memory a large step took, so a kernel first loaded after it can
    find none ("Triton Error [CUDA]: out of memory") with plenty cached and unused."""
    try:
        free, _total = cuda.mem_get_info()
        if free >= _LOAD_MIN_FREE_BYTES:
            return
        cuda.empty_cache()
        after, _total = cuda.mem_get_info()
    except Exception as e:
        logger.warning(
            "Could not free cached memory before loading a Triton kernel: %s", e
        )
        return
    logger.info(
        "Freed cached memory before loading Triton kernel %s: %d MiB free, %d before",
        name, after >> 20, free >> 20,
    )


def _quiesce_before_load(*args: Any, **kwargs: Any) -> None:
    """``kernel_load_start_hook``: runs on the loading thread just before
    ``load_binary`` (3.8.0 compiler.py:476-479). Once serving has started,
    drain this thread's current stream first, so no PLE host-flag wait (or
    other host-dependent work) is pending on it while the module loads (a
    wait cycle). ``Stream.synchronize`` releases the GIL
    (torch cuda/Stream.cpp:134-142), so the PLE connector can publish the
    flag meanwhile. Only the current stream: a device-wide sync would also
    wait on the PP broadcast stream, which depends on PP1. Never while the
    stream is capturing (a sync there invalidates the capture). Never
    raises: a failed quiesce leaves the load as it was before."""
    if not _serving_started:
        return
    name = "<unknown>"
    with contextlib.suppress(Exception):
        name = _hook_kernel_name(args, kwargs)
    try:
        cuda = _torch_cuda()
        if cuda.is_current_stream_capturing():
            return
        # A deliberate sync: inside VLLM_GPU_SYNC_CHECK's allowance, which
        # the worker turns on after warm-up.
        with _gpu_sync_allowed():
            cuda.current_stream().synchronize()
            _free_memory_for_load(cuda, name)
    except Exception as e:
        cls = type(e).__name__
        if cls not in _quiesce_failures_seen:
            _quiesce_failures_seen.add(cls)
            logger.warning(
                "Triton quiesce before loading %s failed: %s; loading without "
                "a drain", name, cls, exc_info=True,
            )
        return
    with contextlib.suppress(Exception):
        key = (name, _hook_kernel_hash(args, kwargs))
        if key not in _quiesced_seen:
            _quiesced_seen.add(key)
            logger.info(
                "Quiesced the current stream before loading Triton kernel %s",
                name,
            )


def install_quiesce_before_load(knobs: Any = None) -> bool:
    """Install ``_quiesce_before_load`` on ``kernel_load_start_hook``
    (chained with the load monitor in either order). It acts only once
    ``install_kernel_load_monitor`` has started serving. Idempotent."""
    global _quiesce_installed
    if _quiesce_installed:
        return True
    if knobs is None:
        try:
            from triton import knobs
        except Exception:
            return False
    runtime = getattr(knobs, "runtime", None)
    if runtime is None or not hasattr(runtime, "kernel_load_start_hook"):
        return False
    _chain_load_start_hook(runtime, _quiesce_before_load)
    _quiesce_installed = True
    return True
