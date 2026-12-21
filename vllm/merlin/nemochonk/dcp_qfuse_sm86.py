# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk DCP phase A (lane ``DCP_COMM=a2a2``): the attention query
heads ride the indexer's candidate all-gather, so a DCP sparse-MQA call takes
two exchanges (candidates + query, then the a2a output + LSE) instead of
three. The keys are byte copies (``dcp_topk_sm86.gather_keys_with_payload``);
the selection and the attention inputs are unchanged."""

from __future__ import annotations

import torch

QFUSE_ENV = "MERLIN_NEMOCHONK_DCP_QFUSE"


def qfuse_enabled() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_NEMOCHONK_DCP_QFUSE)  # QFUSE_ENV, strict 0/1


def exchange_rows(vllm_config) -> int:
    """Query rows the exchange buffer holds: a decode step's largest padded
    batch (max_num_seqs x (1 + spec tokens), or the largest CUDA-graph
    capture size), capped at max_num_batched_tokens. Larger (prefill) batches
    take the stock query gather."""
    sched = vllm_config.scheduler_config
    rows = sched.max_num_seqs * (1 + vllm_config.num_speculative_tokens)
    cap = vllm_config.compilation_config.max_cudagraph_capture_size or 0
    return min(max(rows, cap), sched.max_num_batched_tokens)


class QueryExchange:
    """Phase A of the 2-exchange DCP attention (lane ``DCP_COMM=a2a2``):
    the indexer op sends this rank's attention query heads in the same
    all-gather as its top-k candidates and writes the gathered heads
    (``[T, N*H, D]``, rank-major heads: ``GroupCoordinator.all_gather(q,
    dim=1)``) into ``buffer``; the sparse-MQA attention right after it reads
    them instead of running its own query all-gather.

    ``rows`` is the host-side hand-off: the indexer sets it to the query row
    count it filled, the attention takes the buffer only when its own query
    has that many rows and resets it, so a layer without a fresh fill (or a
    batch past ``buffer``'s rows) takes the stock gather. Both ops are
    piecewise split points (eager) or captured together in a full graph, so
    the hand-off is the same on every rank and in every replay."""

    def __init__(self, buffer: torch.Tensor):
        self.buffer = buffer
        self.rows = -1

    def fits(self, rows: int) -> bool:
        return 0 < rows <= self.buffer.shape[0]

    def payload(self, query: torch.Tensor) -> torch.Tensor:
        """This rank's query heads as flat bytes (``[T, H, D]`` order)."""
        return query.contiguous().view(-1).view(torch.uint8)

    def store(self, gathered: torch.Tensor, rows: int) -> None:
        """``[N, T*H*D*2]`` gathered bytes -> ``buffer[:T]`` as ``[T, N*H, D]``."""
        world = gathered.shape[0]
        _, nh, d = self.buffer.shape
        q = gathered.view(self.buffer.dtype).view(world, rows, nh // world, d)
        self.buffer[:rows].view(rows, world, nh // world, d).copy_(q.permute(1, 0, 2, 3))
        self.rows = rows

    def take(self, rows: int) -> torch.Tensor | None:
        """The gathered query for an attention call of ``rows`` rows, or None
        (stock gather). Consumes the fill."""
        filled, self.rows = self.rows, -1
        if filled != rows:
            return None
        return self.buffer[:rows]


_EXCHANGES: dict[tuple, QueryExchange] = {}


def query_exchange(
    rows: int, heads: int, head_dim: int, dtype: torch.dtype, device
) -> QueryExchange:
    """The process's one exchange buffer for this shape (shared by every
    sparse-MQA layer, target and drafter: each layer consumes it right after
    its indexer fills it, like the shared ``topk_indices_buffer``)."""
    key = (str(device), rows, heads, head_dim, dtype)
    ex = _EXCHANGES.get(key)
    if ex is None:
        ex = QueryExchange(torch.empty((rows, heads, head_dim), dtype=dtype, device=device))
        _EXCHANGES[key] = ex
    return ex


def exchange_for(buffer: torch.Tensor) -> QueryExchange | None:
    """The exchange owning ``buffer`` (the indexer op receives the tensor)."""
    for ex in _EXCHANGES.values():
        if ex.buffer.data_ptr() == buffer.data_ptr():
            return ex
    return None
