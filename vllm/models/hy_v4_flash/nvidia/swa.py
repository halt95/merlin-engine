# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Causal window indexing over engine-managed sliding MLA pages.

Merlin: ``FlashWindowIndexer.forward`` is split into ``select`` (callable by
the CPU gate without a forward context) and the opt-in window reuse
(hy4-swa-window-reuse, hy4-swa-reuse-groups). The FlashMLA backends below are
upstream's Hopper/Blackwell path; the sm_86 lane binds the Hy4 Triton backends
instead (``vllm.models.hy_v4_flash.backend``).
"""

from contextlib import contextmanager
from contextvars import ContextVar
import os
from typing import Any

import torch
from torch import nn

from vllm.forward_context import get_forward_context
from vllm.models.hy_v4.nvidia.flashmla_sparse import HYV4FlashMLASparseBackend
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadataBuilder


class FlashSparseMetadataBuilder(FlashMLASparseMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        assert layer.topk_buffer_width is not None
        self.topk_tokens = layer.topk_buffer_width
        self.topk_tokens_tensor.fill_(self.topk_tokens)
        # The direct paged kernel never gathers evicted SWA history.
        self.fp8_use_mixed_batch = True


class FlashSparseBackend(HYV4FlashMLASparseBackend):
    @staticmethod
    def get_builder_cls():
        return FlashSparseMetadataBuilder

    @classmethod
    def supports_pcp(cls):
        return False

    @classmethod
    def supports_dcp(cls):
        return False


class FlashSWABackend(FlashSparseBackend):
    @classmethod
    def supports_sliding_window(cls):
        return True


@triton.jit(do_not_specialize=["num_requests", "num_tokens"])
def _window_indices_kernel(
    Out,
    Starts,
    SeqLens,
    num_requests,
    num_tokens,
    OUT_ROW,
    WINDOW: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
):
    row = tl.program_id(0)
    lo = 0
    hi = num_requests
    while lo < hi:
        mid = (lo + hi) // 2
        right = tl.load(Starts + mid + 1) <= row
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    request = tl.minimum(lo, num_requests - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    position = tl.load(SeqLens + request) - (end - start) + row - start
    live = (row < num_tokens) & (row < tl.load(Starts + num_requests))
    position = tl.where(live, position, -1)
    column = tl.arange(0, WIDTH_P2)
    index = position - WINDOW + 1 + column
    valid = (position >= 0) & (column < WINDOW) & (index >= 0)
    tl.store(
        Out + row.to(tl.int64) * OUT_ROW + column,
        tl.where(valid, index, -1),
        column < WIDTH,
    )


# The causal window rows depend only on the
# layer's attention metadata and the window, not on the layer: with
# MERLIN_HY4_SWA_WINDOW_REUSE=1 the first SWA layer of a forward computes them
# (about 30 small torch kernels) and keeps a copy on the invocation scope (or
# forward context for standalone callers); every later SWA layer with the same
# inputs and window copies that instead (one kernel), or skips the copy entirely
# inside a model invocation's ``topk_writer_scope`` when no intervening writer
# touched the shared topk_indices_buffer. The rows are identical, so the
# attention is unchanged. Inside a CUDA graph capture the first layer's kernels
# are captured and recompute the copy from the live metadata on every replay.
# Unset/blank/0 = stock.
def swa_window_reuse_requested(environ=None) -> bool:
    raw = (
        (os.environ if environ is None else environ).get(
            "MERLIN_HY4_SWA_WINDOW_REUSE", ""
        )
        or ""
    ).strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"MERLIN_HY4_SWA_WINDOW_REUSE must be 0 or 1 (got {raw!r})")


_WINDOW_REUSE = swa_window_reuse_requested()
_CACHE_ATTR = "_merlin_swa_window"
_WRITER_ATTR = "_merlin_topk_buffer_writer"


class _TopkWriterScope:
    """Per-model-invocation SWA reuse and last-writer state.

    Scoped to one ``HYV4FlashModel.forward`` invocation so two independent
    captures or forwards that share a ``ForwardContext`` never share cached
    rows or last-writer markers.
    """

    __slots__ = ("writers", "kept", "copy_skips")

    def __init__(self) -> None:
        self.writers: dict[int, Any] = {}
        self.kept: dict[Any, tuple[Any, torch.Tensor]] = {}
        self.copy_skips: int = 0


_WRITER_SCOPE: ContextVar[_TopkWriterScope | None] = ContextVar(
    "_merlin_topk_writer_scope", default=None
)


@contextmanager
def topk_writer_scope():
    """Scope SWA reuse and last-writer copy skipping to one model invocation."""
    scope = _TopkWriterScope()
    token = _WRITER_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _WRITER_SCOPE.reset(token)


def _tensor_key(t):
    """Identity of a tensor's values within one forward."""
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _storage_key(t: torch.Tensor) -> int:
    """Identity of a tensor's underlying storage within one forward."""
    return t.untyped_storage().data_ptr() or t.data_ptr()


def invalidate_topk_buffer(context: Any, buf: torch.Tensor) -> None:
    """Clear the SWA last-writer marker when another writer touches ``buf``."""
    storage_id = _storage_key(buf)
    scope = _WRITER_SCOPE.get()
    if scope is not None:
        scope.writers.pop(storage_id, None)
    writers = getattr(context, _WRITER_ATTR, None)
    if isinstance(writers, dict):
        writers.pop(storage_id, None)


class FlashWindowIndexer(nn.Module):
    def __init__(self, window: int, topk_indices_buffer, attention_prefix: str):
        super().__init__()
        self.window = window
        self.attention_prefix = attention_prefix
        # Logical-to-physical remapping uses 128-column tiles.
        width = round_up(window, 128)
        if window < 1 or topk_indices_buffer.shape[1] < width:
            raise ValueError("SWA index width must cover its causal window")
        rows = topk_indices_buffer.shape[0]
        # Reuse the shared scratch storage with a packed, window-sized stride.
        self.topk_indices_buffer = topk_indices_buffer.view(-1)[: rows * width].view(
            rows, width
        )

    def forward(self, hidden_states, q_c, positions, rope=None):
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        context = get_forward_context()
        metadata = context.attn_metadata
        if metadata is None:
            invalidate_topk_buffer(context, output)
            return output.fill_(-1)
        if not isinstance(metadata, dict):
            raise TypeError("Flash SWA requires per-layer metadata")
        meta: Any = metadata[self.attention_prefix]
        if not _WINDOW_REUSE:
            invalidate_topk_buffer(context, output)
            return self.select(meta, output)
        return self.select_reused(context, meta, output, skip_unchanged=True)


    def select_reused(self, context, meta, output, *, skip_unchanged: bool = False):
        """``select`` once per forward invocation and window-row inputs; later
        layers copy the kept rows into their (shared) index buffer, or skip the
        copy when ``skip_unchanged=True`` inside an active ``topk_writer_scope``
        and this buffer already holds the same SWA rows.

        the hybrid KV planner deals SWA
        layers out to its groups round-robin (``layers[i::num_groups]``), so
        neighbouring SWA layers carry different metadata objects and a one-slot
        cache keyed on the object missed on every layer. The cache holds one
        entry per input set, keyed on the storage of the tensors the rows are
        computed from (query_start_loc, seq_lens) plus num_actual_tokens, the
        window and the output shape: groups whose metadata share those tensors
        share one entry, other groups get their own. The rows are a pure
        function of those inputs, so the copy is bitwise the rows ``select``
        would write. Each entry keeps its metadata object alive, so no key's
        storage can be reused within the forward."""
        capturing = output.is_cuda and torch.cuda.is_current_stream_capturing()
        key = (_tensor_key(meta.query_start_loc), _tensor_key(meta.seq_lens),
               int(meta.num_actual_tokens), self.window, tuple(output.shape),
               capturing)
        scope = _WRITER_SCOPE.get()
        if scope is not None:
            writer_sig = (
                key,
                output.data_ptr(),
                tuple(output.stride()),
                output.dtype,
                output.device,
            )
            storage_id = _storage_key(output)
            entry = scope.kept.get(key)
            if entry is not None:
                if skip_unchanged and scope.writers.get(storage_id) == writer_sig:
                    scope.copy_skips += 1
                    return output
                output.copy_(entry[1])
                scope.writers[storage_id] = writer_sig
                return output
            self.select(meta, output)
            scope.kept[key] = (meta, output.clone())
            scope.writers[storage_id] = writer_sig
            return output
        kept = getattr(context, _CACHE_ATTR, None)
        if not isinstance(kept, dict):
            kept = {}
            setattr(context, _CACHE_ATTR, kept)
        entry = kept.get(key)
        if entry is not None:
            return output.copy_(entry[1])
        self.select(meta, output)
        kept[key] = (meta, output.clone())
        return output

    def select(self, meta, output):
        """Fill ``output`` from one layer's attention metadata (split for tests)."""
        if meta.num_actual_tokens == 0 or meta.seq_lens.numel() == 0:
            return output.fill_(-1)
        if not output.is_cuda:
            return self._select_reference(meta, output)
        num_requests = meta.query_start_loc.numel() - 1
        _window_indices_kernel[(output.shape[0],)](
            output,
            meta.query_start_loc,
            meta.seq_lens,
            num_requests,
            meta.num_actual_tokens,
            output.stride(0),
            self.window,
            output.shape[1],
            triton.next_power_of_2(output.shape[1]),
        )
        return output

    # The torch rows #68770's kernel replaced (the
    # 3.0.2.x select, line for line the kernel's math), for CPU tensors only.
    def _select_reference(self, meta, output):
        from vllm.merlin.hy4_reference import window_indices

        rows = torch.arange(output.shape[0], device=output.device)
        starts = meta.query_start_loc
        requests = torch.searchsorted(starts[1:], rows, right=True)
        requests = requests.clamp_max(starts.numel() - 2).long()
        logical = meta.seq_lens[requests] - (starts[requests + 1] - starts[requests])
        logical = logical + rows - starts[requests]
        live = (rows < meta.num_actual_tokens) & (rows < starts[-1])
        output.copy_(
            window_indices(torch.where(live, logical, -1), self.window, output.shape[1])
        )
        return output
