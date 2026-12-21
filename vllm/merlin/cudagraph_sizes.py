# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""CUDA-graph capture-size rules of a uniform decode batch (standard library only).

The engine (``VllmConfig._split_cudagraph_capture_sizes``) and the Merlin launcher (``tools/merlin/launch.py``,
which loads this file by path without importing vllm) read the same functions, so the sizes a plan declares are the
sizes the engine captures. An explicit ``cudagraph_capture_sizes`` list is not captured as given: each size is also
rounded up to a whole number of requests for every decode query length, and every request count is captured at every
query length, so a lookup-only plan (query lengths 1 and 1 + K) captures more graphs than its list names.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Mapping


def decode_cudagraph_capture_shapes(
    sizes: Iterable[int], query_lens: Mapping[int, int], max_tokens: int
) -> list[tuple[int, int]]:
    """The `(num_reqs, query_len)` uniform decode graphs for the request counts
    `sizes`, for each query length up to the most requests it maps to and
    `max_tokens` tokens. A batch pads to the smallest graph that holds it, so
    the first size above a limit is captured at the limit and larger ones are
    unreachable."""
    sizes = sorted(set(sizes))
    shapes: set[tuple[int, int]] = set()
    for q, max_reqs in query_lens.items():
        limit = min(max_reqs, max_tokens // q)
        reachable = sizes[: bisect.bisect_left(sizes, limit) + 1]
        shapes.update((min(n, limit), q) for n in reachable if limit >= 1)
    return sorted(shapes, key=lambda shape: (shape[1], shape[0]))


def decode_request_sizes_from_token_sizes(
    shared_sizes: Iterable[int],
    query_lens: Mapping[int, int],
    max_num_seqs: int,
    shared_max: int,
    *,
    cap_per_query_len: bool = False,
) -> list[int]:
    """The request counts each target query length rounds the shared token
    sizes up to within the shared bound `shared_max`.

    `cap_per_query_len` (lookup-only plans): each query length's counts
    stop at the most requests it runs at (`query_lens[q]`), so a verify width
    that only runs at a few requests adds no request count above them to the
    other widths' graphs. Off, every count stops at `max_num_seqs` only."""
    return sorted(
        {
            min(-(-s // q), query_lens[q] if cap_per_query_len else max_num_seqs)
            for s in shared_sizes
            for q in query_lens
            if -(-s // q) * q <= shared_max
        }
    )


def lookup_decode_query_lens(
    decode_query_len: int,
    num_speculative_tokens: int,
    max_num_seqs: int,
    max_batch: int | None = None,
) -> dict[int, int]:
    """Decode query lengths of a lookup-only (no-drafter) plan: a step that
    verifies `decode_query_len` tokens per request, and the width-1 step of an
    all-miss fallback. `{}` when the verify width leaves no width-1 step.

    The width-1 step runs up to `max_num_seqs` requests. The verify step runs
    up to `max_batch` requests (MERLIN_SPEC_LOOKUP_MAX_BATCH, the lookup
    concurrency cutoff: above it lookup proposes nothing and every step is
    width 1), or `max_num_seqs` when `max_batch` is None or not below it."""
    num_new_sampled_tokens = decode_query_len - num_speculative_tokens
    if not 0 < num_new_sampled_tokens < decode_query_len:
        return {}
    verify_max = max_num_seqs if max_batch is None else min(max_batch, max_num_seqs)
    return {
        num_new_sampled_tokens: max_num_seqs,
        decode_query_len: verify_max,
    }


def lookup_cutoff_capture(
    plain_sizes: Iterable[int],
    num_speculative_tokens: int,
    max_batch: int,
    max_num_seqs: int,
    max_num_tokens: int,
    max_decode_tokens: int | None = None,
) -> tuple[list[int], list[int]]:
    """The CUDA graphs of a lookup-only plan with a concurrency cutoff
    (`max_batch` below `max_num_seqs`), from the plain-decode list
    `plain_sizes` (the list the same plan has with lookup off).

    Returns `(recorded, decode_request_sizes)`: the token counts the engine
    records for every graph, and the decode graphs' request counts. The
    prefill (token-keyed) graphs are `plain_sizes` as given. The width-1
    decode graphs take the request counts plain decode rounds `plain_sizes` to,
    so a batch above the cutoff pads to the graph it pads to with lookup off;
    the verify graphs run at `max_batch` requests or fewer and add only their
    own token counts. A plan states all three (prefill, decode, recorded) so the
    engine captures exactly this, with no rounding fed back into the
    width-1 request counts."""
    query_lens = lookup_decode_query_lens(
        1 + num_speculative_tokens, num_speculative_tokens, max_num_seqs, max_batch
    )
    plain = sorted({s for s in plain_sizes if s <= max_num_tokens})
    if not plain or not query_lens:
        return plain, []
    decode_sizes = decode_request_sizes_from_token_sizes(
        plain, query_lens, max_num_seqs, plain[-1], cap_per_query_len=True
    )
    decode_max_tokens = min(max_num_tokens, max_decode_tokens or max_num_tokens)
    token_sizes = {
        n * q
        for n, q in decode_cudagraph_capture_shapes(
            decode_sizes, query_lens, decode_max_tokens
        )
    }
    return sorted(token_sizes | set(plain)), decode_sizes


def expanded_capture_sizes(
    capture_sizes: Iterable[int],
    query_lens: Mapping[int, int],
    max_num_seqs: int,
    max_num_tokens: int,
    max_decode_tokens: int | None = None,
) -> list[int]:
    """The `cudagraph_capture_sizes` the engine records for an explicit list on
    a plan with no draft decodes and no adaptive verification: the list within
    `max_num_tokens`, plus the token count of every uniform decode graph."""
    shared = sorted({s for s in capture_sizes if s <= max_num_tokens})
    if not shared:
        return []
    decode_sizes = decode_request_sizes_from_token_sizes(
        shared, query_lens, max_num_seqs, shared[-1]
    )
    decode_max_tokens = min(max_num_tokens, max_decode_tokens or max_num_tokens)
    token_sizes = {
        n * q
        for n, q in decode_cudagraph_capture_shapes(
            decode_sizes, query_lens, decode_max_tokens
        )
    }
    return sorted(token_sizes | set(shared))


def settled_capture_sizes(
    capture_sizes: Iterable[int],
    query_lens: Mapping[int, int],
    max_num_seqs: int,
    max_num_tokens: int,
    max_decode_tokens: int | None = None,
) -> list[int]:
    """The smallest list holding `capture_sizes` that the engine captures
    exactly as given: `expanded_capture_sizes` of it is itself. A list the
    engine would still widen on every boot is declared, and memory-planned,
    short."""
    sizes = sorted(set(capture_sizes))
    for _ in range(16):
        wider = expanded_capture_sizes(
            sizes, query_lens, max_num_seqs, max_num_tokens, max_decode_tokens
        )
        if wider == sizes:
            return sizes
        sizes = wider
    raise ValueError(f"capture sizes {sizes} do not settle under {dict(query_lens)}")
