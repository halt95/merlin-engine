# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Post-verify tail CUDA graph (NemoChonk single-stream Lever #5).

Gated by ``MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH=1`` (default off).

Captures the post-sampling request-state update (`post_update`) into a
standalone CUDA graph per uniform decode/verify request count `num_reqs`
during the quiescent `capture_model()` phase (`capture_error_mode="global"`).
At serving time, pointer-unstable per-step inputs (`idx_mapping`,
`sampled_tokens`, `num_sampled`, `num_rejected`, `query_start_loc`, and
optional `draft_tokens` on non-last PP ranks) are staged into persistent
buffers via `torch._foreach_copy_`, and the captured graph replays the exact
same `_post_update_kernel` on the pinned persistent `req_states` tensors.

Also exposes ``post_verify_tail_graph_enabled()`` so ``RecoverSSMCommitGraphs``
and ``RecoverSSMState`` share the same default-off gate for PP0 deferred
RecoverSSM commit graphs.

Bitwise identical to eager `post_update` by construction: same Triton kernel,
same grid, same arguments, same stream. Fail closed: any shape/dtype/pointer
mismatch or uncaptured bucket falls back cleanly to eager `post_update`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_NAME = "MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH"


def post_verify_tail_graph_enabled() -> bool:
    """Whether post-verify tail graphs and deferred RecoverSSM commit graphs
    are enabled (``MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH=1``, default off)."""
    import vllm.envs as envs

    return bool(envs.MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH)


def _tensor_binding(t: torch.Tensor | None) -> Any:
    if t is None:
        return None
    return (t.data_ptr(), t.dtype, t.device, tuple(t.shape), tuple(t.stride()))


@dataclass
class PostVerifyTailStats:
    replays: int = 0
    captures: int = 0
    eager_steps: int = 0
    fallbacks: dict[str, int] = field(default_factory=dict)

    def fallback(self, reason: str) -> None:
        self.fallbacks[reason] = self.fallbacks.get(reason, 0) + 1


@dataclass
class _TailEntry:
    graph: Any
    staging: tuple[torch.Tensor, ...]
    dest_bindings: tuple[Any, ...]


class PostVerifyTailGraph:
    """Stages and replays `post_update` as a standalone CUDA graph."""

    def __init__(
        self,
        *,
        max_num_reqs: int,
        num_speculative_steps: int,
        device: torch.device,
        launch: Callable[..., None] | None = None,
        require_cuda: bool = True,
    ) -> None:
        if launch is None:
            from vllm.v1.worker.gpu.input_batch import post_update

            launch = post_update
        self._launch = launch
        self.max_num_reqs = max(1, int(max_num_reqs))
        self.num_speculative_steps = max(0, int(num_speculative_steps))
        self.device = torch.device(device)
        self._require_cuda = require_cuda
        self._graphs: dict[tuple[Any, ...], _TailEntry] = {}
        self._staging: dict[tuple[Any, ...], torch.Tensor] = {}
        self._capture_stream: torch.cuda.Stream | None = None
        self.stats = PostVerifyTailStats()
        self._logged_replay = False

    def reset(self) -> None:
        self._graphs.clear()
        self._staging.clear()

    @property
    def num_graphs(self) -> int:
        return len(self._graphs)

    def _buf(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        allocate: bool,
    ) -> torch.Tensor | None:
        # Buffers are keyed by name, shape, dtype and device and are never
        # replaced, so a captured graph's staging storage stays valid for the
        # graph's lifetime. Only capture allocates (allocate=True); at serve
        # time a missing buffer means "not captured" and the caller falls back
        # to eager without allocating or dropping any captured graph.
        key = (name, shape, dtype, self.device)
        buf = self._staging.get(key)
        if buf is None and allocate:
            buf = torch.zeros(shape, dtype=dtype, device=self.device)
            self._staging[key] = buf
        return buf

    def _dest_bindings(
        self,
        num_computed_tokens: torch.Tensor,
        last_sampled_tokens: torch.Tensor,
        output_bin_counts: torch.Tensor | None,
        all_token_ids: torch.Tensor,
        total_len: torch.Tensor,
        draft_tokens_out: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        return (
            _tensor_binding(num_computed_tokens),
            _tensor_binding(last_sampled_tokens),
            _tensor_binding(output_bin_counts),
            _tensor_binding(all_token_ids),
            _tensor_binding(total_len),
            _tensor_binding(draft_tokens_out),
        )

    def _key(
        self,
        *,
        num_reqs: int,
        sampled_cols: int,
        draft_cols: int,
        has_qsl: bool,
        has_bin_counts: bool,
        has_drafts: bool,
        idx_dtype: torch.dtype,
        sampled_dtype: torch.dtype,
        num_sampled_dtype: torch.dtype,
        num_rejected_dtype: torch.dtype,
        qsl_dtype: torch.dtype | None,
        draft_dtype: torch.dtype | None,
        dest_bindings: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        return (
            num_reqs,
            sampled_cols,
            draft_cols,
            has_qsl,
            has_bin_counts,
            has_drafts,
            idx_dtype,
            sampled_dtype,
            num_sampled_dtype,
            num_rejected_dtype,
            qsl_dtype,
            draft_dtype,
            dest_bindings,
        )

    def _stage_buffers(
        self,
        *,
        num_reqs: int,
        sampled_cols: int,
        draft_cols: int,
        has_qsl: bool,
        has_drafts: bool,
        idx_dtype: torch.dtype,
        sampled_dtype: torch.dtype,
        num_sampled_dtype: torch.dtype,
        num_rejected_dtype: torch.dtype,
        qsl_dtype: torch.dtype | None,
        draft_dtype: torch.dtype | None,
        allocate: bool,
    ) -> (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | None
    ):
        """Persistent staging views; None (serve time only) if any buffer
        the request needs was never allocated by a capture."""
        cap = self.max_num_reqs
        specs: list[tuple[str, tuple[int, ...], torch.dtype, int] | None] = [
            ("idx_mapping", (cap,), idx_dtype, num_reqs),
            ("sampled_tokens", (cap, sampled_cols), sampled_dtype, num_reqs),
            ("num_sampled", (cap,), num_sampled_dtype, num_reqs),
            ("num_rejected", (cap,), num_rejected_dtype, num_reqs),
            (
                ("query_start_loc", (cap + 1,), qsl_dtype, num_reqs + 1)
                if has_qsl and qsl_dtype is not None
                else None
            ),
            (
                ("draft_tokens", (cap, draft_cols), draft_dtype, num_reqs)
                if has_drafts and draft_dtype is not None and draft_cols > 0
                else None
            ),
        ]
        views: list[torch.Tensor | None] = []
        for spec in specs:
            if spec is None:
                views.append(None)
                continue
            name, shape, dtype, rows = spec
            buf = self._buf(name, shape, dtype, allocate=allocate)
            if buf is None:
                return None
            views.append(buf[:rows])
        idx_buf, st_buf, ns_buf, nr_buf, qsl_buf, dr_buf = views
        assert idx_buf is not None and st_buf is not None
        assert ns_buf is not None and nr_buf is not None
        return idx_buf, st_buf, ns_buf, nr_buf, qsl_buf, dr_buf

    def _copy_inputs(
        self,
        dsts: Sequence[torch.Tensor | None],
        srcs: Sequence[torch.Tensor | None],
    ) -> None:
        by_dtype: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for d, s in zip(dsts, srcs, strict=True):
            if d is None:
                continue
            assert s is not None
            pair = by_dtype.setdefault(d.dtype, ([], []))
            pair[0].append(d)
            pair[1].append(s)
        for ds, ss in by_dtype.values():
            if len(ds) == 1:
                ds[0].copy_(ss[0], non_blocking=True)
            else:
                torch._foreach_copy_(ds, ss, non_blocking=True)

    def capture_warmup(
        self,
        *,
        num_reqs_list: Sequence[int],
        num_computed_tokens: torch.Tensor,
        last_sampled_tokens: torch.Tensor,
        output_bin_counts: torch.Tensor | None,
        all_token_ids: torch.Tensor,
        total_len: torch.Tensor,
        draft_tokens_out: torch.Tensor | None,
        is_last_pp_rank: bool,
        sampled_dtype: torch.dtype = torch.int64,
        idx_dtype: torch.dtype = torch.int64,
        count_dtype: torch.dtype = torch.int32,
        qsl_dtype: torch.dtype = torch.int32,
    ) -> int:
        """Capture `post_update` graphs for each uniform decode request count
        in `num_reqs_list`. Runs only during quiescent boot capture.

        The captured signature is the serving one: sampled tokens are INT64
        (rejection_sample, and PPHandler's receive buffer), and only the last
        PP rank passes `query_start_loc` (the other ranks' post_update gets
        None from PPHandler.get_prev_sampled_outputs). Any other signature
        never matches a step and silently leaves every step eager."""
        if not post_verify_tail_graph_enabled():
            return 0
        if self._require_cuda and self.device.type != "cuda":
            return 0

        sampled_cols = self.num_speculative_steps + 1
        has_drafts = (not is_last_pp_rank) and self.num_speculative_steps > 0
        has_qsl = is_last_pp_rank
        draft_cols = self.num_speculative_steps if has_drafts else 0
        draft_dtype = (
            draft_tokens_out.dtype
            if has_drafts and draft_tokens_out is not None
            else None
        )
        # draft_tokens_out is a destination only when drafts are written (non-
        # last PP ranks); elsewhere the kernel never reads it, so it is not
        # part of the binding.
        dest_bindings = self._dest_bindings(
            num_computed_tokens,
            last_sampled_tokens,
            output_bin_counts,
            all_token_ids,
            total_len,
            draft_tokens_out if has_drafts else None,
        )
        captured = 0
        for raw_n in sorted({int(n) for n in num_reqs_list if 0 < int(n) <= self.max_num_reqs}):
            key = self._key(
                num_reqs=raw_n,
                sampled_cols=sampled_cols,
                draft_cols=draft_cols,
                has_qsl=has_qsl,
                has_bin_counts=output_bin_counts is not None,
                has_drafts=has_drafts,
                idx_dtype=idx_dtype,
                sampled_dtype=sampled_dtype,
                num_sampled_dtype=count_dtype,
                num_rejected_dtype=count_dtype,
                qsl_dtype=qsl_dtype if has_qsl else None,
                draft_dtype=draft_dtype,
                dest_bindings=dest_bindings,
            )
            if key in self._graphs:
                continue
            staged = self._stage_buffers(
                num_reqs=raw_n,
                sampled_cols=sampled_cols,
                draft_cols=draft_cols,
                has_qsl=has_qsl,
                has_drafts=has_drafts,
                idx_dtype=idx_dtype,
                sampled_dtype=sampled_dtype,
                num_sampled_dtype=count_dtype,
                num_rejected_dtype=count_dtype,
                qsl_dtype=qsl_dtype if has_qsl else None,
                draft_dtype=draft_dtype,
                allocate=True,
            )
            assert staged is not None
            idx_buf, st_buf, ns_buf, nr_buf, qsl_buf, dr_buf = staged
            # Safe no-op stand-ins: idx_mapping=-1 makes _post_update_kernel
            # return immediately without mutating any persistent request state.
            idx_buf.fill_(-1)
            st_buf.zero_()
            ns_buf.zero_()
            nr_buf.zero_()
            if qsl_buf is not None:
                qsl_buf.zero_()
            if dr_buf is not None:
                dr_buf.zero_()

            # Warmup JIT with exact capture arguments.
            self._launch(
                idx_buf,
                num_computed_tokens,
                last_sampled_tokens,
                output_bin_counts,
                st_buf,
                ns_buf,
                nr_buf,
                qsl_buf,
                all_token_ids,
                total_len,
                dr_buf,
                draft_tokens_out,
            )
            graph = self._capture(
                idx_buf,
                num_computed_tokens,
                last_sampled_tokens,
                output_bin_counts,
                st_buf,
                ns_buf,
                nr_buf,
                qsl_buf,
                all_token_ids,
                total_len,
                dr_buf,
                draft_tokens_out,
            )
            staging = tuple(
                t for t in (idx_buf, st_buf, ns_buf, nr_buf, qsl_buf, dr_buf) if t is not None
            )
            self._graphs[key] = _TailEntry(graph, staging, dest_bindings)
            self.stats.captures += 1
            captured += 1
        if captured:
            logger.info(
                "[nemochonk-tail-graph] captured %d post-verify tail graphs (%d total)",
                captured,
                len(self._graphs),
            )
        return captured

    def _capture(self, *launch_args: Any) -> Any:
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=self.device)
        side = self._capture_stream
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            graph.capture_begin(capture_error_mode="global")
            try:
                self._launch(*launch_args)
            finally:
                graph.capture_end()
        torch.cuda.synchronize(self.device)
        return graph

    def run(
        self,
        idx_mapping: torch.Tensor,
        num_computed_tokens: torch.Tensor,
        last_sampled_tokens: torch.Tensor,
        output_bin_counts: torch.Tensor | None,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None,
        all_token_ids: torch.Tensor,
        total_len: torch.Tensor,
        draft_tokens: torch.Tensor | None = None,
        draft_tokens_out: torch.Tensor | None = None,
    ) -> bool:
        """Replay a captured `post_update` tail graph if eligible; return False
        to fall back to eager `post_update`."""
        if not post_verify_tail_graph_enabled():
            self.stats.eager_steps += 1
            return False
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            # Never replay a graph inside another graph's capture.
            self.stats.eager_steps += 1
            self.stats.fallback("capturing")
            return False
        if idx_mapping.ndim != 1 or idx_mapping.shape[0] == 0:
            self.stats.eager_steps += 1
            self.stats.fallback("empty_or_bad_idx")
            return False
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs > self.max_num_reqs:
            self.stats.eager_steps += 1
            self.stats.fallback("num_reqs_cap")
            return False
        if idx_mapping.device != self.device:
            self.stats.eager_steps += 1
            self.stats.fallback("device")
            return False
        if (
            sampled_tokens.ndim != 2
            or sampled_tokens.shape[0] < num_reqs
            or num_sampled.ndim != 1
            or num_sampled.shape[0] < num_reqs
            or num_rejected.ndim != 1
            or num_rejected.shape[0] < num_reqs
        ):
            self.stats.eager_steps += 1
            self.stats.fallback("shape")
            return False
        if query_start_loc is not None and (
            query_start_loc.ndim != 1 or query_start_loc.shape[0] < num_reqs + 1
        ):
            self.stats.eager_steps += 1
            self.stats.fallback("qsl_shape")
            return False
        has_drafts = draft_tokens is not None
        draft_cols = int(draft_tokens.shape[1]) if has_drafts else 0
        if has_drafts and (
            draft_tokens_out is None
            or draft_tokens.ndim != 2
            or draft_tokens.shape[0] < num_reqs
            or not draft_tokens.is_contiguous()
            or not draft_tokens_out.is_contiguous()
        ):
            self.stats.eager_steps += 1
            self.stats.fallback("draft_shape")
            return False

        dest_bindings = self._dest_bindings(
            num_computed_tokens,
            last_sampled_tokens,
            output_bin_counts,
            all_token_ids,
            total_len,
            draft_tokens_out if has_drafts else None,
        )
        key = self._key(
            num_reqs=num_reqs,
            sampled_cols=int(sampled_tokens.shape[1]),
            draft_cols=draft_cols,
            has_qsl=query_start_loc is not None,
            has_bin_counts=output_bin_counts is not None,
            has_drafts=has_drafts,
            idx_dtype=idx_mapping.dtype,
            sampled_dtype=sampled_tokens.dtype,
            num_sampled_dtype=num_sampled.dtype,
            num_rejected_dtype=num_rejected.dtype,
            qsl_dtype=None if query_start_loc is None else query_start_loc.dtype,
            draft_dtype=None if draft_tokens is None else draft_tokens.dtype,
            dest_bindings=dest_bindings,
        )
        entry = self._graphs.get(key)
        if entry is None:
            self.stats.eager_steps += 1
            self.stats.fallback("not_captured")
            return False

        staged = self._stage_buffers(
            num_reqs=num_reqs,
            sampled_cols=int(sampled_tokens.shape[1]),
            draft_cols=draft_cols,
            has_qsl=query_start_loc is not None,
            has_drafts=has_drafts,
            idx_dtype=idx_mapping.dtype,
            sampled_dtype=sampled_tokens.dtype,
            num_sampled_dtype=num_sampled.dtype,
            num_rejected_dtype=num_rejected.dtype,
            qsl_dtype=None if query_start_loc is None else query_start_loc.dtype,
            draft_dtype=None if draft_tokens is None else draft_tokens.dtype,
            allocate=False,
        )
        if staged is None:
            self.stats.eager_steps += 1
            self.stats.fallback("staging_missing")
            return False
        idx_buf, st_buf, ns_buf, nr_buf, qsl_buf, dr_buf = staged
        current_staging = tuple(
            t for t in (idx_buf, st_buf, ns_buf, nr_buf, qsl_buf, dr_buf) if t is not None
        )
        if len(current_staging) != len(entry.staging) or any(
            a.data_ptr() != b.data_ptr()
            for a, b in zip(current_staging, entry.staging, strict=True)
        ):
            del self._graphs[key]
            self.stats.eager_steps += 1
            self.stats.fallback("staging_moved")
            return False

        self._copy_inputs(
            (idx_buf, st_buf, ns_buf, nr_buf, qsl_buf, dr_buf),
            (
                idx_mapping[:num_reqs],
                sampled_tokens[:num_reqs],
                num_sampled[:num_reqs],
                num_rejected[:num_reqs],
                None if query_start_loc is None else query_start_loc[: num_reqs + 1],
                None if draft_tokens is None else draft_tokens[:num_reqs],
            ),
        )
        entry.graph.replay()
        self.stats.replays += 1
        if not self._logged_replay:
            self._logged_replay = True
            logger.info(
                "[nemochonk-tail-graph] first post-verify tail replay n=%d (%d captured)",
                num_reqs,
                len(self._graphs),
            )
        return True


def create_post_verify_tail_graph(
    *, max_num_reqs: int, num_speculative_steps: int, device: torch.device
) -> PostVerifyTailGraph | None:
    """The runner's tail graph, or None when the switch is off (default)."""
    if not post_verify_tail_graph_enabled():
        return None
    return PostVerifyTailGraph(
        max_num_reqs=max_num_reqs,
        num_speculative_steps=num_speculative_steps,
        device=device,
    )


def warmup_runner_tail_graphs(runner: Any) -> int:
    """Capture `PostVerifyTailGraph` buckets for a GPUModelRunner at boot."""
    tail = getattr(runner, "_post_verify_tail_graph", None)
    if tail is None or not post_verify_tail_graph_enabled():
        return 0
    if runner.is_pooling_model:
        return 0
    cg_mgr = getattr(runner, "cudagraph_manager", None)
    if cg_mgr is None:
        return 0
    decode_qlen = max(1, int(getattr(runner, "decode_query_len", 1)))
    raw_sizes = getattr(cg_mgr, "cudagraph_capture_sizes", ()) or ()
    num_reqs_list: list[int] = []
    for tok_sz in raw_sizes:
        tok_sz = int(tok_sz)
        if tok_sz > 0 and tok_sz % decode_qlen == 0:
            n = tok_sz // decode_qlen
            if 1 <= n <= runner.max_num_reqs:
                num_reqs_list.append(n)
    if 1 <= runner.max_num_reqs and 1 not in num_reqs_list:
        num_reqs_list.append(1)
    if not num_reqs_list:
        return 0
    output_bin_counts = (
        runner.sampler.penalties_state.output_bin_counts
        if runner.is_last_pp_rank and runner.sampler is not None
        else None
    )
    return tail.capture_warmup(
        num_reqs_list=num_reqs_list,
        num_computed_tokens=runner.req_states.num_computed_tokens.gpu,
        last_sampled_tokens=runner.req_states.last_sampled_tokens,
        output_bin_counts=output_bin_counts,
        all_token_ids=runner.req_states.all_token_ids.gpu,
        total_len=runner.req_states.total_len.gpu,
        draft_tokens_out=runner.req_states.draft_tokens,
        is_last_pp_rank=runner.is_last_pp_rank,
    )
