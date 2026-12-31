# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Concurrency-adaptive MTP depth policy for NemoChonk / Mistral Large 5.

Distribution-exact dynamic speculative decoding schedule for the NemoChonk
95B-A7B lanes (``nemochonk-pp2tp2-3090`` and ``nemochonk-tp4-3090``):

* Low step load (``B_step <= 2``): ``K = 3`` (preserves single-stream and
  low-concurrency speed: ``c1-c2`` on every layout, plus ``c1-c4`` under
  2-way overlapped PP2).
* High step load (``B_step >= 3``): ``K = 2`` (drops the 3rd draft pass and
  shrinks target verify from ``4*B_step`` to ``3*B_step`` tokens: ``c6-c8``
  under 2-way overlapped PP2, and ``c3-c8`` under TP4 or serial PP2).

The draft head stays BF16 with the full vocabulary, KV stays ``fp8_ds_mla``,
recurrent GDP state stays FP32, and standard probabilistic rejection sampling
keeps the output distribution exact. Upstream's dynamic speculative decoding
path (``SpeculativeConfig.num_speculative_tokens_per_batch_size``) executes
this schedule across the scheduler, target/draft CUDA graphs, RecoverSSM,
and PP broadcasts without changing any upstream file.

Both the engine verification hook (``merlin_verify.check_speculative``) and
the host-RAM KV tier gate (``kv_host_tier.nemochonk_tier_refusal``)
call ``nemochonk_mtp_spec_refusal`` so that only fixed ``K = 3`` or this
exact adaptive ``K = 3/2`` schedule is admitted; every other ``K`` or
dynamic schedule is refused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SPEC_K = 3
ADAPTIVE_LOW_K = 2
ADAPTIVE_HIGH_K_MAX_BATCH = 2
# Most pipeline stages the schedule is admitted with: the sampled-token relay
# (vllm/merlin/pp_sampled_width.py) is tested with two. Equal to the launcher's.
ADAPTIVE_MTP_MAX_PP = 2
SEATS_CAP = 16
# Under --swarm (the launcher's SWARM_SEATS_CAP): the largest cap the schedule covers.
SWARM_SEATS_CAP = 24
KV_DTYPE = "fp8_ds_mla"
DRAFT_SAMPLE = "probabilistic"

# Mirrors tools/merlin/registry.py _LADDER (kept equal by CPU parity tests).
_CAPTURE_LADDER: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    40,
    48,
    64,
    80,
    96,
    112,
    128,
)


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _spec_field(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, Mapping):
        return spec.get(key, default)
    return getattr(spec, key, default)


def build_adaptive_mtp_schedule(max_num_seqs: int) -> list[tuple[int, int, int]]:
    """Return the approved NemoChonk adaptive MTP schedule for ``max_num_seqs``.

    ``[(1, 2, 3), (3, max(max_num_seqs, 3), 2)]``: ``K = 3`` for step batch
    sizes ``1..2``, ``K = 2`` for ``3..max_num_seqs``.
    """
    if not _is_strict_int(max_num_seqs) or not 1 <= max_num_seqs <= SWARM_SEATS_CAP:
        raise ValueError(
            f"NemoChonk max_num_seqs must be an int in 1..{SWARM_SEATS_CAP}, "
            f"got {max_num_seqs!r}"
        )
    high_end = max(max_num_seqs, ADAPTIVE_HIGH_K_MAX_BATCH + 1)
    return [
        (1, ADAPTIVE_HIGH_K_MAX_BATCH, SPEC_K),
        (ADAPTIVE_HIGH_K_MAX_BATCH + 1, high_end, ADAPTIVE_LOW_K),
    ]


def adaptive_mtp_k_for_batch_size(batch_size: int, max_num_seqs: int = 8) -> int:
    """Resolve the active MTP draft depth ``K`` for a runtime step batch size."""
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

    schedule = build_adaptive_mtp_schedule(max_num_seqs)
    if not _is_strict_int(batch_size) or not 1 <= batch_size <= max_num_seqs:
        raise ValueError(
            f"batch_size must be an int in 1..{max_num_seqs}, got {batch_size!r}"
        )
    lookup = build_dynamic_sd_schedule_lookup(
        schedule,
        vllm_max_batch_size=max_num_seqs,
        vllm_num_speculative_tokens=SPEC_K,
    )
    return lookup[batch_size]


def adaptive_decode_request_sizes(
    max_num_seqs: int, pipeline_parallel_size: int = 1
) -> list[int]:
    """Decode request counts covered without padding for adaptive ``K = 3/2``.

    Every integer request count ``1..min(max_num_seqs, 8)`` gets an exact
    graph (eliminating padding waste at ``c5``/``c7`` and serial layouts), plus
    step-2 sizes up to ``SEATS_CAP``.

    Under pipeline parallelism (PP2 overlapped, 2 microbatches) a step carries
    at most ``ceil(max_num_seqs / 2)`` requests, except a ramp-up step that
    schedules every seat into one microbatch: only ``1..ceil(max_num_seqs/2)``
    and ``max_num_seqs`` itself are reachable, so the sizes in between (n=5, 6, 7
    -> 15, 18, 21 tokens at SEQS=8) are not captured: every graph costs memory
    on a stage with 14 MiB of headroom; a step that does land there
    pads to the next captured size.
    """
    if not _is_strict_int(max_num_seqs) or not 1 <= max_num_seqs <= SWARM_SEATS_CAP:
        raise ValueError(
            f"NemoChonk max_num_seqs must be an int in 1..{SWARM_SEATS_CAP}, "
            f"got {max_num_seqs!r}"
        )
    reqs = set(range(1, min(max_num_seqs, 8) + 1))
    reqs.update(n for n in (10, 12, 14, 16) if n <= max_num_seqs)
    if pipeline_parallel_size > 1:
        cap = -(-max_num_seqs // 2)
        reqs = {n for n in reqs if n <= cap}
    reqs.add(max_num_seqs)
    return sorted(reqs)


def adaptive_capture_sizes(
    max_num_seqs: int,
    base_sizes: Sequence[int] | None = None,
    pipeline_parallel_size: int = 1,
) -> list[int]:
    """CUDA-graph token capture sizes covering both ``K = 3`` and ``K = 2``.

    Retains the baseline ladder up to ``max_num_seqs * (SPEC_K + 1)`` (keeping
    prefill piecewise sizes and the PCIe IPC all-reduce workspace bound
    unchanged) and adds every exact ``n * 4`` (``n <= 2``) and ``n * 3``
    (``n in adaptive_decode_request_sizes(max_num_seqs, pp)``) decode token
    count. ``VllmConfig._split_cudagraph_capture_sizes`` then pairs ``q = 4``
    only with ``n <= 2`` and ``q = 3`` with ``n <= max_num_seqs``.
    """
    reqs = adaptive_decode_request_sizes(max_num_seqs, pipeline_parallel_size)
    if base_sizes is None:
        top = max_num_seqs * (SPEC_K + 1)
        sizes = {s for s in _CAPTURE_LADDER if s <= top}
        sizes.add(top)
    else:
        sizes = {int(s) for s in base_sizes}
    sizes.update(n * (SPEC_K + 1) for n in reqs if n <= ADAPTIVE_HIGH_K_MAX_BATCH)
    sizes.update(n * (ADAPTIVE_LOW_K + 1) for n in reqs)
    return sorted(sizes)


def adaptive_mtp_schedule_refusal(
    schedule: object,
    *,
    max_num_seqs: int | None = None,
) -> str | None:
    """Return a refusal reason when ``schedule`` is not None and not the exact
    approved NemoChonk adaptive ``K = 3/2`` schedule; ``None`` otherwise."""
    if schedule is None:
        return None
    if not isinstance(schedule, (list, tuple)) or len(schedule) != 2:
        return (
            "num_speculative_tokens_per_batch_size must be a 2-range schedule "
            f"[[1, {ADAPTIVE_HIGH_K_MAX_BATCH}, {SPEC_K}], "
            f"[{ADAPTIVE_HIGH_K_MAX_BATCH + 1}, <max_num_seqs>, "
            f"{ADAPTIVE_LOW_K}]], got {schedule!r}"
        )
    parsed: list[tuple[int, int, int]] = []
    for entry in schedule:
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) != 3
            or not all(_is_strict_int(v) for v in entry)
        ):
            return (
                "each adaptive MTP schedule entry must be 3 ints "
                f"(start, end, k), got {entry!r}"
            )
        parsed.append((entry[0], entry[1], entry[2]))

    first, second = parsed
    want_first = (1, ADAPTIVE_HIGH_K_MAX_BATCH, SPEC_K)
    if first != want_first:
        return (
            f"first adaptive MTP range must be {list(want_first)} "
            f"(K={SPEC_K} for step batch <= {ADAPTIVE_HIGH_K_MAX_BATCH}), "
            f"got {list(first)}"
        )
    sec_start, sec_end, sec_k = second
    min_end = max(max_num_seqs, ADAPTIVE_HIGH_K_MAX_BATCH + 1) if (
        max_num_seqs is not None and _is_strict_int(max_num_seqs)
    ) else (ADAPTIVE_HIGH_K_MAX_BATCH + 1)
    if (
        sec_start != ADAPTIVE_HIGH_K_MAX_BATCH + 1
        or sec_k != ADAPTIVE_LOW_K
        or not min_end <= sec_end <= SWARM_SEATS_CAP
    ):
        return (
            f"second adaptive MTP range must be "
            f"[{ADAPTIVE_HIGH_K_MAX_BATCH + 1}, end, {ADAPTIVE_LOW_K}] with "
            f"{min_end} <= end <= {SWARM_SEATS_CAP}, got {list(second)}"
        )
    return None


def nemochonk_mtp_spec_refusal(
    spec: Any,
    *,
    max_num_seqs: int | None = None,
    require_spec: bool = True,
    check_draft_sample: bool = False,
) -> str | None:
    """Validate a NemoChonk speculative config (object or dict) against the
    standing K=3 / adaptive K=3->2 gate.

    Admits ONLY:
    * fixed ``method="mtp"``, ``num_speculative_tokens=3``, full vocab,
      ``kv_cache_dtype in (None, "fp8_ds_mla")``, no dynamic schedule; OR
    * the exact approved adaptive ``K=3/2`` schedule
      ``[(1, 2, 3), (3, end, 2)]`` on top of ``num_speculative_tokens=3``.

    Refuses static ``K != 3`` (including static ``K=2``, ``K=1``, ``K=4``),
    any other dynamic schedule (e.g. ``K=3->1``, ``K=3->0``, altered
    switch-over), non-MTP methods, reduced draft vocab, and non-FP8 draft KV.
    """
    if spec is None:
        if require_spec:
            return "needs the MTP drafter (SPEC=mtp; SPEC=none is not qualified)"
        return None
    if isinstance(spec, Mapping) and not spec:
        if require_spec:
            return "needs the MTP drafter (SPEC=mtp; empty speculative config)"
        return None
    method = _spec_field(spec, "method")
    if method != "mtp":
        return f"needs speculative method mtp (got {method!r})"
    num_spec = _spec_field(spec, "num_speculative_tokens")
    if not _is_strict_int(num_spec) or num_spec != SPEC_K:
        return (
            f"needs num_speculative_tokens {SPEC_K} (fixed K={SPEC_K} or "
            f"approved adaptive K={SPEC_K}/{ADAPTIVE_LOW_K} only; got "
            f"{num_spec!r})"
        )
    if (
        _spec_field(spec, "use_heterogeneous_vocab", False)
        or _spec_field(spec, "draft_vocab_size") is not None
    ):
        return "MTP draft head must keep the full vocabulary (no reduced draft vocab)"
    kv_dtype = _spec_field(spec, "kv_cache_dtype")
    if kv_dtype not in (None, KV_DTYPE):
        return (
            f"speculative kv_cache_dtype {kv_dtype!r} refused; MTP draft "
            f"keeps FP8 KV ({KV_DTYPE})"
        )
    if check_draft_sample:
        sample_method = _spec_field(spec, "draft_sample_method")
        if sample_method not in (None, DRAFT_SAMPLE):
            return (
                f"MTP draft_sample_method must be {DRAFT_SAMPLE!r} (or unset), "
                f"got {sample_method!r}"
            )
    schedule = _spec_field(spec, "num_speculative_tokens_per_batch_size")
    return adaptive_mtp_schedule_refusal(schedule, max_num_seqs=max_num_seqs)


def check_nemochonk_dynamic_sd(
    spec: Any,
    *,
    max_num_seqs: int | None = None,
    data_parallel_size: int | None = None,
    pipeline_parallel_size: int | None = None,
) -> None:
    """Engine-level gate for dynamic speculative decoding on NemoChonk.

    No-op when ``num_speculative_tokens_per_batch_size`` is unset (leaving
    fixed-K checks untouched). When set, raises ``NotImplementedError`` unless
    the speculative config matches the exact approved adaptive ``K = 3/2``
    contract.
    """
    if spec is None:
        return
    if _spec_field(spec, "num_speculative_tokens_per_batch_size") is None:
        return
    if data_parallel_size is not None and data_parallel_size > 1:
        # Upstream (VllmConfig, runs after the ML5 verify hook) silently drops
        # the schedule for an MoE model under DP; never switch off silently
        #.
        raise NotImplementedError(
            "NemoChonk: adaptive MTP depth is refused with data "
            f"parallelism (data_parallel_size={data_parallel_size}): upstream "
            "would drop num_speculative_tokens_per_batch_size with only a "
            "warning and serve fixed K=3"
        )
    if (
        pipeline_parallel_size is not None
        and pipeline_parallel_size > ADAPTIVE_MTP_MAX_PP
    ):
        raise NotImplementedError(
            "NemoChonk: adaptive MTP depth is refused with more than "
            f"{ADAPTIVE_MTP_MAX_PP} pipeline stages (pipeline_parallel_size="
            f"{pipeline_parallel_size}): not tested there; use fixed K={SPEC_K}"
        )
    if (
        _is_strict_int(max_num_seqs)
        and max_num_seqs <= ADAPTIVE_HIGH_K_MAX_BATCH
    ):
        raise NotImplementedError(
            f"NemoChonk: adaptive MTP depth does nothing at "
            f"max_num_seqs={max_num_seqs} (K drops to {ADAPTIVE_LOW_K} only at "
            f"step batch >= {ADAPTIVE_HIGH_K_MAX_BATCH + 1}); use fixed K={SPEC_K}"
        )
    why = nemochonk_mtp_spec_refusal(
        spec,
        max_num_seqs=max_num_seqs,
        require_spec=True,
    )
    if why is not None:
        raise NotImplementedError(
            f"NemoChonk: dynamic speculative decoding refused ({why})"
        )
