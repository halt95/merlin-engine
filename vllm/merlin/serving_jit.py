# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Additional serial warmup through the serving runner, before its READY audit."""

from contextlib import ExitStack, contextmanager
from inspect import signature

_runner = None


@contextmanager
def temporary(obj, name, value):
    missing = object()
    previous = vars(obj).get(name, missing)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if previous is missing:
            delattr(obj, name)
        else:
            setattr(obj, name, previous)


def lengths(limit):
    if limit < 1:
        raise ValueError("positive token budget required")
    values = {1, 2, 16, 96, 97, 112, limit}
    boundary = 2
    while boundary <= limit * 2:
        for delta in (-1, 0, 1, 16):
            values.add(boundary + delta)
        boundary *= 2
    return tuple(sorted(n for n in values if 1 <= n <= limit))


def iter_layers(runner):
    """Include the distinct draft model and its private static context."""
    pending = [runner]
    owners, layers = set(), set()
    while pending:
        owner = pending.pop()
        if owner is None or id(owner) in owners:
            continue
        owners.add(id(owner))
        modules = getattr(owner, "modules", None)
        if callable(modules):
            for layer in modules():
                if id(layer) not in layers:
                    layers.add(id(layer))
                    yield layer
        for config in (owner, getattr(owner, "vllm_config", None),
                       getattr(owner, "_draft_vllm_config", None)):
            compilation = getattr(config, "compilation_config", None)
            for layer in getattr(compilation, "static_forward_context", {}).values():
                if id(layer) not in layers:
                    layers.add(id(layer))
                    yield layer
        pending.extend(getattr(owner, name, None) for name in (
            "model", "draft_model", "model_runner", "drafter", "speculator",
            "mtp_speculator",
        ))


def schedules(token_limit, batch_limit, query_limit):
    """Prefill, mixed prefill/decode, and every admitted verify batch size."""
    if min(token_limit, batch_limit, query_limit) < 1:
        raise ValueError("positive serving limits required")
    seen = set()
    for tokens in lengths(token_limit):
        for batch in sorted({1, min(2, tokens, batch_limit),
                             min(16, tokens, batch_limit),
                             min(tokens, batch_limit)}):
            base, extra = divmod(tokens, batch)
            balanced = (base,) * (batch - extra) + (base + 1,) * extra
            ragged = (1,) * (batch - 1) + (tokens - batch + 1,)
            for rows in (ragged, balanced):
                if rows not in seen:
                    seen.add(rows)
                    yield rows
    for query in range(1, query_limit + 1):
        for batch in range(1, min(batch_limit, token_limit // query) + 1):
            rows = (query,) * batch
            if rows not in seen:
                seen.add(rows)
                yield rows
    # (gh26, GitHub PR #26) - mixed verify +
    # prefill batches (a verify row of query_limit tokens beside a prefill
    # row longer than it, with and without a decode row in front).
    from vllm.merlin.spec_jit_nospec import on as _spec_nospec_on

    if _spec_nospec_on() and query_limit > 1 and batch_limit >= 2:
        prefill_min = query_limit + 1
        if query_limit + prefill_min <= token_limit:
            for p_len in sorted(
                {prefill_min, min(token_limit - query_limit, max(prefill_min, 64))}
            ):
                for rows in ((query_limit, p_len), (1, query_limit, p_len)):
                    if len(rows) > batch_limit or sum(rows) > token_limit:
                        continue
                    if rows not in seen:
                        seen.add(rows)
                        yield rows


def shape_dummy(batch, rows, query_limit, context_len, prefill):
    import numpy as np
    import torch

    rows = np.asarray(rows, dtype=np.int32)
    cu = np.concatenate((np.zeros(1, dtype=np.int32), rows.cumsum(dtype=np.int32)))
    batch.num_scheduled_tokens = rows
    batch.query_start_loc_np = cu
    batch.query_start_loc.copy_(torch.from_numpy(cu))
    batch.seq_lens.copy_(torch.from_numpy(rows))
    batch.seq_lens_cpu_upper_bound = torch.from_numpy(rows.copy())
    batch.max_query_len = int(rows.max())
    flags = rows > query_limit if prefill is None else np.full(len(rows), prefill)
    batch.is_prefilling_np = flags
    batch.has_prefill = bool(flags.any())
    batch.decode_graph_eligible = not batch.has_prefill
    batch.prefill_len_np = np.where(flags, rows + context_len, context_len)
    batch.num_draft_tokens_per_req = np.where(flags, 0, rows - 1)
    batch.num_draft_tokens = int(batch.num_draft_tokens_per_req.sum())
    logits_per_req = np.where(flags, 1, rows).astype(np.int32)
    logits_cu = np.concatenate((
        np.zeros(1, dtype=np.int32), logits_per_req.cumsum(dtype=np.int32),
    ))
    device = batch.query_start_loc.device
    batch.cu_num_logits_np = logits_cu
    batch.cu_num_logits = torch.from_numpy(logits_cu).to(device)
    indices = np.concatenate([
        np.arange(end - count, end, dtype=np.int64)
        for end, count in zip(cu[1:], logits_per_req)
    ])
    batch.logits_indices = torch.from_numpy(indices).to(device)
    repeats = torch.from_numpy(logits_per_req).to(device)
    batch.expanded_idx_mapping = torch.repeat_interleave(batch.idx_mapping, repeats)
    local = np.concatenate([np.arange(n, dtype=np.int32) for n in logits_per_req])
    batch.expanded_local_pos = torch.from_numpy(local).to(device)
    positions = np.arange(int(rows.sum()), dtype=np.int64) - np.repeat(cu[:-1], rows)
    batch.positions.copy_(torch.from_numpy(positions))


def run_schedule(runner, rows, context_len, query_limit=1, prefill=None):
    """Use V2's real metadata builders and its actual speculator.propose()."""
    original = runner.execute_model
    original_attn = runner.prepare_dummy_attn
    total = sum(rows)

    def prepare(batch, *args, **kwargs):
        shape_dummy(batch, rows, query_limit, context_len, prefill)
        return original_attn(batch, *args, **kwargs)

    def execute(output, *args, **kwargs):
        current = output.num_scheduled_tokens
        if len(current) != len(rows) or sum(current.values()) != total:
            raise RuntimeError("dummy runner clipped the requested warmup shape")
        output.num_scheduled_tokens = dict(zip(current, rows))
        return original(output, *args, **kwargs)

    with (
        temporary(runner, "max_num_reqs", len(rows)),
        temporary(runner, "execute_model", execute),
        temporary(runner, "prepare_dummy_attn", prepare),
    ):
        # _dummy_run also runs DSpark/MTP propose, with attention metadata,
        # in the draft workspace lane. A drafter.dummy_run(None) is insufficient.
        runner._dummy_run(
            total, skip_attn=False, context_len=context_len, skip_eplb=True,
        )


def _is_standalone_ar(speculator) -> bool:
    """Whether ``speculator`` drafts with the standalone AR expanded prefill.

    3.0.2.5 (vLLM 0.33) flagged it with ``num_extra_query_per_req = 1``; vLLM 0.35
    removed that attribute, so a ``getattr`` on it reads 0 for every speculator and
    the guard never fired. The class is the signal now (the attribute still counts
    for a speculator that carries it).
    """
    if speculator is None:
        return False
    if getattr(speculator, "num_extra_query_per_req", 0):
        return True
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
        StandaloneARSpeculator,
    )

    return isinstance(speculator, StandaloneARSpeculator)


def warm_runner(runner):
    import torch

    config = runner.vllm_config
    if "context_len" not in signature(runner._dummy_run).parameters:
        raise RuntimeError("complete serving warmup currently requires Model Runner V2")
    spec = config.speculative_config
    query = 1 + (spec.num_speculative_tokens if spec is not None else 0)
    # These profiles are target-dependent (MTP/DSpark), with no correction
    # slots. Reject standalone AR instead of silently warming clipped shapes.
    if _is_standalone_ar(getattr(runner, "speculator", None)):
        raise RuntimeError("standalone AR needs its own serving warmup schedule")
    limit = config.scheduler_config.max_num_batched_tokens
    draft_queries = 1
    if spec is not None and spec.method == "dspark":
        anchor = getattr(spec.draft_model_config.hf_config, "sample_from_anchor", True)
        draft_queries = spec.num_speculative_tokens + int(not anchor)
    batch_limit = min(config.scheduler_config.max_num_seqs, limit // draft_queries)
    if not batch_limit:
        raise ValueError("token budget cannot hold one speculative request")
    managers = [runner.cudagraph_manager]
    draft = getattr(runner, "speculator", None)
    if draft is not None:
        draft_managers = [
            getattr(draft, name, None) for name in (
                "cudagraph_manager", "prefill_cudagraph_manager",
                "decode_cudagraph_manager", "query_cudagraph_manager",
            )
        ]
        draft_managers = [m for m in draft_managers if m is not None]
        if not draft_managers:
            raise RuntimeError("draft CUDA graph managers are unavailable")
        managers.extend(draft_managers)
    if any(manager._graphs_captured for manager in managers):
        raise RuntimeError("serving warmup must precede CUDA graph capture")
    with ExitStack() as stack:
        for manager in managers:
            stack.enter_context(temporary(manager, "_graphs_captured", False))
        stack.enter_context(torch.inference_mode())
        max_len = config.model_config.max_model_len
        for rows in schedules(limit, batch_limit, query):
            if max(rows) > max_len:
                continue
            for context in sorted({0, min(16, max_len - max(rows))}):
                run_schedule(runner, rows, context, query)
            if len(rows) == 1 and max(rows) <= query:
                run_schedule(runner, rows, 0, query, prefill=True)
        torch.cuda.synchronize(runner.device)


def prepare(runner):
    """Serial registry callback, before graph capture and the READY audit."""
    global _runner
    from vllm import envs

    if not envs.MERLIN_PREFILL_JIT_WARMUP:
        return
    if _runner is runner:
        return
    if _runner is not None:
        raise RuntimeError("multiple serving runners in one warmup audit")
    from vllm.merlin.serving_jit_profiles import warm_profiles
    from vllm.merlin.warmup_memory import disposable_attention_caches

    with disposable_attention_caches(runner):
        warm_runner(runner)
        warm_profiles(runner)
    # Set only after all warmups succeed. No READY marker on an exception.
    _runner = runner


def arm():
    if _runner is not None:
        from vllm.merlin.ready_jit import arm as arm_audit

        arm_audit(_runner)
