# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Q4TAILG: the speculative-verify tail of a Qwen4 DFlash2 step as a
CUDA graph. MERLIN_QWEN4_TAIL_GRAPH=1 (strict 0/1, default off).

Region ``verify`` (astra's region S, raw entry form): after the eager target
logits (LM head, TP all-gather, masked-token fill) the spec-verify sampler
launches ``gather_draft_sampled``, the cumulative-offset subtraction of its
single chunk, the ``rejection_sample`` kernels and
``get_num_sampled_and_rejected``, each with Python checks and allocator calls.
This module captures that chain once per key at boot and replays it.

Lossless by construction:

- Same kernels, same arguments, same grids, same order, same stream; the
  target logits are those of the eager path (staged by a same-dtype device copy
  when their address moved), and every index tensor is staged from the live
  batch (no value is assumed: idx_mapping, expanded mappings, logits indices,
  cumulative offsets). Randomness is the sampler's own seed/position addressing
  (Triton, no torch generator), so a replay draws the same numbers.
- Admitted only where the eager ``apply_sampling_params`` is the identity (no
  request needs logits processing; the script guard's capture pass is never
  true outside capture) and nothing else runs between the kernels: one chunk, no
  logprobs, no sampling mask, no NaN count, no watermark, no trace replay, no
  residual diagnostics, no adaptive verification, no suffix-draft drop mask, no
  Inkling coupled verify, no batch sharder, no PP, no PCP.
- Fail closed: every persistent tensor the graph reads in place (input ids,
  positions, sequence lengths, prefill lengths, temperature, seeds, the draft
  logits cache) is checked by address, dtype and shape before each replay;
  a miss runs the unchanged eager path. The region writes only its own outputs
  (no request or KV state), so a miss never needs an undo.
- Outputs live in the tail graph pool; before a replay overwrites them, the
  main stream waits for the previous step's output-copy event (no CPU wait).

Region ``dflash_prep`` (astra's region D): ``DFlashSpeculator.propose``'s
input preparation before a FULL draft replay: ``prepare_dflash_inputs`` once per
draft KV cache group, then ``_prepare_graph_replay`` (hidden-state staging,
rejected counts and their pad slots, the PAD fill of the context slots past the
batch). The parked design's dispatch-once hook: the step's draft descriptor is dispatched first and reused by the
eager path, so a miss never dispatches twice. Lossless the same way:

- The capture body calls the speculator's own ``_prepare_graph_replay`` and the
  eager group loop (``_prep_groups`` is that loop verbatim, a CPU test pins the
  two ASTs together), so kernels, arguments, grids and order are the eager ones.
  The grid is keyed: (requests, target tokens, longest target query) fixes
  ``num_blocks``; the draft descriptor and the query pad end are compared whole.
- Read in place, checked by address, dtype and strides before every replay: the
  target positions and query start locations (runner input buffers), the
  last-sampled and next-prefill token buffers, the target hidden states (or the
  aux layers when the drafter stages them), and every speculator buffer the
  chain writes. Staged from the live step (same values at the same stream
  point): idx_mapping, num_sampled, num_rejected and the per-slot temperature
  and seeds mirrors (UVA ring views, never bound by pointer).
- Candidates only: DP size 1 without a DP sync, no PCP, drafts requested, not a
  dummy or profile step. Anything else returns None and the eager path is
  untouched. No RNG, no allocation; the region writes only speculator buffers
  the eager path writes, so a miss needs no undo.

Not in this build (each stays on its existing path): the RecoverSSM commit
(already a standalone CUDA graph on FN lanes, VLLM_RECOVERSSM_COMMIT_GRAPH=graph,
recoverssm_commit_graph.py; its mode and replay count are printed with this
module's counters) and draft publication.

Proof lines (both TP ranks):
  MERLIN_QWEN4_TAIL_GRAPH active regions=verify,dflash_prep keys=[...] prep_keys=[...] ...
  MERLIN_QWEN4_TAIL_GRAPH replayed: verify R=<r> N=<n> greedy=<b> skip_masked=<b>
  MERLIN_QWEN4_TAIL_GRAPH replayed: dflash_prep R=<r> T=<t> Q=<q> graph_reqs=<g> pad_end=<p>
  MERLIN_QWEN4_TAIL_GRAPH fallback: <region> reason=<reason> <detail>  (once per reason)
  MERLIN_QWEN4_TAIL_GRAPH counters: candidate=.. eligible=.. replayed=.. ...
  MERLIN_QWEN4_TAIL_GRAPH counters: dflash_prep candidate=.. eligible=.. replayed=.. ...
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "MERLIN_QWEN4_TAIL_GRAPH"
PREFIX = "MERLIN_QWEN4_TAIL_GRAPH"
# Request counts captured at boot (c1, c2). Larger batches stage a larger
# logits copy (R x W x V) and stay eager.
CAPTURE_REQS = (1, 2)
# Counter line period, in candidate steps.
COUNTER_PERIOD = 2048


def tail_graph_enabled() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(ENV))


def _sig(t: torch.Tensor | None, shape: bool = True) -> tuple[Any, ...] | None:
    """Address (storage offset included), dtype, shape and strides of a tensor
    the graph reads in place. ``shape=False`` for a buffer read only through
    staged indices (input ids, positions: the batch's padded length varies)."""
    if t is None:
        return None
    return (
        t.data_ptr(), t.dtype, tuple(t.shape) if shape else None,
        tuple(t.stride()), t.device,
    )


_INDEXED_ONLY = ("input_ids", "positions")


def _persist_sig(persist: dict[str, Any]) -> tuple[Any, ...]:
    return tuple((k, _sig(v, k not in _INDEXED_ONLY)) for k, v in persist.items())


def _draft_logits_sig(cache: Any) -> tuple[Any, ...] | None:
    if cache is None:
        return None
    return (
        id(cache),
        _sig(getattr(cache, "values", None)),
        _sig(getattr(cache, "row_mapping", None)),
    )


def refusal_reason(runner: Any) -> str | None:
    """Why this runner gets no tail graphs (None = it does). Pure host checks."""
    rs = getattr(runner, "rejection_sampler", None)
    if rs is None or getattr(runner, "speculator", None) is None:
        return "no_spec_decode"
    if getattr(runner, "num_speculative_steps", 0) < 1:
        return "no_spec_decode"
    if not getattr(runner, "is_last_pp_rank", True) or getattr(runner, "pp_handler", None) is not None:
        return "pp"
    if getattr(runner, "pcp_manager", None) is not None:
        return "pcp"
    if getattr(runner, "batch_sharder", None) is not None:
        return "batch_sharder"
    if getattr(runner, "four_card_head", None) is not None:
        return "four_card_head"
    if getattr(runner, "adaptive_verification", None) is not None or getattr(
        rs, "enable_adaptive_verification", False
    ):
        return "adaptive_verification"
    if getattr(rs, "ink_coupled", False):
        return "ink_coupled"
    if getattr(rs, "watermark_key", None) is not None:
        return "watermark"
    if getattr(rs, "residual_diag", None) is not None:
        return "residual_diag"
    if not torch.cuda.is_available():
        return "no_cuda"
    return None


def _algo_sig(rs: Any) -> tuple[Any, ...]:
    """The rejection settings a captured graph freezes (host constants)."""
    rates = getattr(rs, "synthetic_conditional_rates", None)
    return (
        rs.num_speculative_steps,
        _sig(rates),
        bool(rs.sampler.use_fp64_gumbel),
        bool(rs.use_block_verification),
        rs.fly_window_size,
        rs.fly_entropy_threshold,
        rs.fly_entropy_top_k,
        bool(rs.stable_residual),
        bool(rs.step_keyed_rng),
    )


@dataclass
class _Inputs:
    """Static graph inputs of one (R, N, logits dtype): staged every replay."""

    logits: torch.Tensor
    idx_mapping: torch.Tensor
    expanded_idx_mapping: torch.Tensor
    expanded_local_pos: torch.Tensor
    logits_indices: torch.Tensor
    cu_num_logits: torch.Tensor
    # Per-request-slot sampling mirrors: their .gpu is a UVA view that moves to
    # another ring buffer whenever the host rewrites them, so they are staged
    # whole (same values the eager kernels read at this stream point).
    temperature: torch.Tensor
    seeds: torch.Tensor

    def small(self) -> list[torch.Tensor]:
        return [
            self.idx_mapping,
            self.expanded_idx_mapping,
            self.expanded_local_pos,
            self.logits_indices,
            self.cu_num_logits,
            self.temperature,
            self.seeds,
        ]


@dataclass
class _Entry:
    graph: Any
    inputs: _Inputs
    sampled: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor


@dataclass
class _Counters:
    candidate: int = 0
    eligible: int = 0
    replayed: int = 0
    fallback: Counter = field(default_factory=Counter)
    replayed_by_key: Counter = field(default_factory=Counter)


# ---- region dflash_prep: data ------------------------------------------------


class PrepTail(NamedTuple):
    """What the propose hook returns for a candidate step: the draft dispatch
    (reused by the eager path, so a step never dispatches twice) and whether
    the captured input prep was replayed."""

    batch_desc: Any
    batch_sync: Any
    replayed: bool


@dataclass
class _PrepBatch:
    """The InputBatch fields ``prepare_dflash_inputs`` and
    ``_prepare_graph_replay`` read (host values fixed per key, device tensors
    bound or staged)."""

    num_reqs: int
    num_tokens: int
    num_scheduled_tokens: np.ndarray
    positions: torch.Tensor
    query_start_loc: torch.Tensor
    idx_mapping: torch.Tensor


@dataclass
class _PrepStage:
    """Staged every replay from the live step."""

    idx_mapping: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    temperature: torch.Tensor
    seeds: torch.Tensor

    def tensors(self) -> list[torch.Tensor]:
        return [
            self.idx_mapping, self.num_sampled, self.num_rejected,
            self.temperature, self.seeds,
        ]


@dataclass
class _PrepEntry:
    graph: Any
    desc: Any  # the draft BatchExecutionDescriptor dispatched at capture
    query_pad_end: int
    stage: _PrepStage


class Qwen4TailGraphs:
    """Per-runner owner of the verify tail graphs."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.rs = runner.rejection_sampler
        self.device = runner.device
        self.W = int(runner.num_speculative_steps) + 1
        self.entries: dict[tuple[Any, ...], _Entry] = {}
        self.inputs: dict[tuple[Any, ...], _Inputs] = {}
        self.pool: Any = None
        self.bound: dict[str, tuple[Any, ...] | None] = {}
        self.algo: tuple[Any, ...] | None = None
        self.last_copy_event: Any = None
        self.counters = _Counters()
        self._logged: set[Any] = set()
        self.refused: dict[str, str] = {}
        # Region dflash_prep (keyed by (requests, target tokens, longest query)).
        self.prep_entries: dict[tuple[int, int, int], _PrepEntry] = {}
        self.prep_bound: tuple[Any, ...] | None = None
        self.prep_counters = _Counters()

    # ---- boot -------------------------------------------------------------

    def reset(self) -> None:
        self.entries.clear()
        self.inputs.clear()
        self.bound.clear()
        self.pool = None
        self.last_copy_event = None
        self.refused = {}
        self.prep_entries.clear()
        self.prep_bound = None

    def _persistent(self, batch: Any) -> dict[str, torch.Tensor | None]:
        rs = self.rs
        return {
            "input_ids": batch.input_ids,
            "positions": batch.positions,
            "seq_lens": batch.seq_lens,
            "prefill_len": rs.sampler.req_states.prefill_len.gpu,
        }

    def _live_small(self, batch: Any) -> list[torch.Tensor]:
        ss = self.rs.sampler.sampling_states
        return [
            batch.idx_mapping,
            batch.expanded_idx_mapping,
            batch.expanded_local_pos,
            batch.logits_indices,
            batch.cu_num_logits,
            ss.temperature.gpu,
            ss.seeds.gpu,
        ]

    def _body(
        self, inp: _Inputs, persist: dict[str, Any], draft_logits: Any,
        all_greedy: bool, skip_masked: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The eager chain of RejectionSampler.__call__ for one admitted chunk."""
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
            gather_draft_sampled,
        )
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            rejection_sample,
        )

        rs = self.rs
        draft_sampled, pos = gather_draft_sampled(
            persist["input_ids"],
            persist["positions"],
            inp.logits_indices,
            inp.expanded_idx_mapping,
            inp.expanded_local_pos,
            persist["prefill_len"],
        )
        # _verify_in_chunks: one chunk starting at 0 (cu_num_logits - lo).
        chunk_cu_num_logits = inp.cu_num_logits - 0
        sampled, num_sampled = rejection_sample(
            inp.logits,
            draft_logits,
            draft_sampled,
            chunk_cu_num_logits,
            pos,
            inp.idx_mapping,
            inp.expanded_idx_mapping,
            inp.expanded_local_pos,
            inp.temperature,
            inp.seeds,
            rs.num_speculative_steps,
            rs.synthetic_conditional_rates,
            use_fp64=rs.sampler.use_fp64_gumbel,
            use_block_verification=rs.use_block_verification,
            fly_window_size=rs.fly_window_size,
            all_greedy=all_greedy,
            skip_masked_vocab_blocks=skip_masked,
            fly_entropy_threshold=rs.fly_entropy_threshold,
            fly_entropy_top_k=rs.fly_entropy_top_k,
            stable_residual=rs.stable_residual,
            residual_diag=None,
            step_keyed_rng=rs.step_keyed_rng,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            persist["seq_lens"],
            inp.cu_num_logits,
            inp.idx_mapping,
            persist["prefill_len"],
        )
        return sampled, num_sampled, num_rejected

    def _logits_spec(self) -> tuple[int, torch.dtype]:
        runner = self.runner
        vocab = int(runner.model_config.get_vocab_size())
        dtype = None
        for mod in runner.model.modules():
            head = getattr(mod, "head_dtype", None)
            if isinstance(head, torch.dtype) and type(mod).__name__ == "LogitsProcessor":
                dtype = head
                break
        return vocab, dtype or runner.model_config.dtype

    @torch.inference_mode()
    def capture(self) -> None:
        from vllm.v1.worker.gpu.input_batch import InputBatch

        self.reset()
        runner, rs = self.runner, self.rs
        self.algo = _algo_sig(rs)
        draft_logits = getattr(runner.speculator, "draft_logits", None)
        vocab, dtype = self._logits_spec()
        self.pool = torch.cuda.graph_pool_handle()
        for R in CAPTURE_REQS:
            if R > runner.max_num_reqs:
                continue
            N = R * self.W
            if N > runner.max_num_tokens:
                self.refused[f"R={R}"] = "token_budget"
                continue
            batch = InputBatch.make_dummy(
                R, N, runner.input_buffers, num_logits_per_req=self.W
            )
            if batch.logits_indices.shape[0] != N or batch.cu_num_logits.shape[0] != R + 1:
                self.refused[f"R={R}"] = "dummy_shape"
                continue
            persist = self._persistent(batch)
            self.bound[f"R={R}"] = _persist_sig(persist) + (
                ("draft_logits", _draft_logits_sig(draft_logits)),
            )
            # The serving dtypes (prepare_inputs: idx_mapping int64 and its
            # expansion, local positions int32, logits indices int64,
            # cumulative offsets int32), with the dummy batch's values.
            dev = self.device
            inp = _Inputs(
                logits=torch.zeros((N, vocab), dtype=dtype, device=dev),
                idx_mapping=batch.idx_mapping.to(torch.int64).clone(),
                expanded_idx_mapping=batch.expanded_idx_mapping.to(torch.int64).clone(),
                expanded_local_pos=batch.expanded_local_pos.to(torch.int32).clone(),
                logits_indices=batch.logits_indices.to(torch.int64).clone(),
                cu_num_logits=batch.cu_num_logits.to(torch.int32).clone(),
                temperature=rs.sampler.sampling_states.temperature.gpu.clone(),
                seeds=rs.sampler.sampling_states.seeds.gpu.clone(),
            )
            self.inputs[(R, N, dtype)] = inp
            for all_greedy in (True, False):
                if not all_greedy and draft_logits is None:
                    self.refused[f"R={R},sampled"] = "no_draft_logits_at_capture"
                    continue
                for skip_masked in (False, True):
                    key = (R, N, vocab, dtype, all_greedy, skip_masked)
                    self.entries[key] = self._capture_one(
                        inp, persist, draft_logits, all_greedy, skip_masked
                    )
        self._capture_prep_safe()
        regions = ",".join(
            r for r, on in (("verify", self.entries), ("dflash_prep", self.prep_entries)) if on
        ) or "none"
        logger.info(
            "%s active regions=%s keys=%s prep_keys=%s refused=%s commit_graph=%s",
            PREFIX, regions,
            [f"R={k[0]},N={k[1]},greedy={k[4]},skip_masked={k[5]}" for k in self.entries],
            [f"R={k[0]},T={k[1]},Q={k[2]}" for k in self.prep_entries],
            self.refused or "{}", _commit_mode(),
        )

    def _capture_one(
        self, inp: _Inputs, persist: dict[str, Any], draft_logits: Any,
        all_greedy: bool, skip_masked: bool,
    ) -> _Entry:
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            # Compile/autotune every kernel before capture (read-only inputs;
            # the chain writes only its own outputs).
            for _ in range(2):
                self._body(inp, persist, draft_logits, all_greedy, skip_masked)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            sampled, num_sampled, num_rejected = self._body(
                inp, persist, draft_logits, all_greedy, skip_masked
            )
        torch.cuda.synchronize(self.device)
        return _Entry(graph, inp, sampled, num_sampled, num_rejected)

    # ---- serving ----------------------------------------------------------

    def note_copy_event(self, event: Any) -> None:
        self.last_copy_event = event

    def _fallback(self, reason: str, detail: str = "") -> None:
        self.counters.fallback[reason] += 1
        if reason not in self._logged:
            self._logged.add(reason)
            logger.info("%s fallback: verify reason=%s %s", PREFIX, reason, detail)

    def _prep_fallback(self, tail: PrepTail, reason: str, detail: str = "") -> PrepTail:
        self.prep_counters.fallback[reason] += 1
        if ("dflash_prep", reason) not in self._logged:
            self._logged.add(("dflash_prep", reason))
            logger.info("%s fallback: dflash_prep reason=%s %s", PREFIX, reason, detail)
        return tail

    def _maybe_log_counters(self) -> None:
        c = self.counters
        if c.candidate % COUNTER_PERIOD:
            return
        logger.info(
            "%s counters: candidate=%d eligible=%d replayed=%d replay_pct=%.1f "
            "fallback=%s by_key=%s commit_graph=%s",
            PREFIX, c.candidate, c.eligible, c.replayed,
            100.0 * c.replayed / max(c.candidate, 1),
            dict(c.fallback), dict(c.replayed_by_key), _commit_stats_short(),
        )

    def try_verify(
        self,
        logits: torch.Tensor,
        input_batch: Any,
        draft_logits: Any,
        drop_draft_reqs: np.ndarray | None,
    ) -> Any:
        """SamplerOutput from a replay, or None (the caller runs eager)."""
        rs = self.rs
        R = input_batch.num_reqs
        N = int(logits.shape[0])
        if R not in CAPTURE_REQS or not self.entries:
            return None
        c = self.counters
        c.candidate += 1
        try:
            return self._try(logits, input_batch, draft_logits, drop_draft_reqs, R, N)
        finally:
            self._maybe_log_counters()

    def _try(self, logits, input_batch, draft_logits, drop_draft_reqs, R, N):
        rs, sampler, c = self.rs, self.rs.sampler, self.counters
        if drop_draft_reqs is not None and drop_draft_reqs.any():
            return self._fallback("drop_draft_reqs")
        if sampler.compute_nans:
            return self._fallback("compute_nans")
        if getattr(sampler, "trace_replay_state", None) is not None:
            return self._fallback("trace_replay")
        if sampler.return_sampling_mask:
            return self._fallback("sampling_mask")
        if rs.residual_diag is not None or rs.watermark_key is not None:
            return self._fallback("diag_or_watermark")
        if input_batch.num_reqs_after_padding != R:
            return self._fallback("padded_reqs", f"R={R}")
        if N != R * self.W or input_batch.cu_num_logits.shape[0] != R + 1:
            return self._fallback("shape_not_captured", f"R={R} N={N}")
        idx_np = input_batch.idx_mapping_np
        if np.any(sampler.needs_logits_processing[idx_np]):
            return self._fallback("logits_processing")
        if sampler.get_logprobs_dims(idx_np) is not None:
            return self._fallback("logprobs")
        if self._algo_changed():
            return self._fallback("algorithm_changed")
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
            get_max_chunk_logits,
        )
        from vllm.merlin.spec_verify_fast_paths import spec_verify_batch_flags

        if N > get_max_chunk_logits(logits.shape[1]):
            return self._fallback("chunked")
        all_greedy, skip_masked = spec_verify_batch_flags(
            rs._temperature_np, rs._may_mask_logits, idx_np
        )
        vocab = int(logits.shape[1])
        key = (R, N, vocab, logits.dtype, bool(all_greedy), bool(skip_masked))
        entry = self.entries.get(key)
        if entry is None:
            return self._fallback(
                "key_not_captured", f"key={key[:2] + key[4:]} vocab={vocab} dtype={logits.dtype}"
            )
        persist = self._persistent(input_batch)
        live = _persist_sig(persist) + (
            ("draft_logits", _draft_logits_sig(draft_logits)),
        )
        if live != self.bound.get(f"R={R}"):
            bad = [
                k for (k, s), (_, b) in zip(live, self.bound.get(f"R={R}", ())) if s != b
            ]
            return self._fallback("binding_changed", f"R={R} tensors={bad}")
        inp = entry.inputs
        src = self._live_small(input_batch)
        for s, d in zip(src, inp.small()):
            if s.dtype != d.dtype or s.shape != d.shape:
                return self._fallback(
                    "index_layout", f"{tuple(s.shape)}/{s.dtype} vs {tuple(d.shape)}/{d.dtype}"
                )
        c.eligible += 1
        stream = self._stream()
        if self.last_copy_event is not None:
            # The previous step's output copy reads this pool's outputs.
            stream.wait_event(self.last_copy_event)
        # Same dtype (key), so a bit copy; a strided live view (the LM head's
        # vocab slice) lands contiguous, and the kernels read by stride.
        inp.logits.copy_(logits)
        torch._foreach_copy_(inp.small(), src)
        entry.graph.replay()
        c.replayed += 1
        tag = f"R={R} N={N} greedy={key[4]} skip_masked={key[5]}"
        c.replayed_by_key[tag] += 1
        if ("replayed", tag) not in self._logged:
            self._logged.add(("replayed", tag))
            logger.info("%s replayed: verify %s", PREFIX, tag)
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        return SamplerOutput(
            sampled_token_ids=entry.sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=entry.num_sampled,
            num_rejected=entry.num_rejected,
            sampling_mask_tensors=None,
        )

    def _stream(self) -> Any:
        return torch.cuda.current_stream()

    def _algo_changed(self) -> bool:
        return _algo_sig(self.rs) != self.algo

    # ---- region dflash_prep -------------------------------------------------

    def _prep_refusal(self, spec: Any) -> str | None:
        """Why the drafter gets no input-prep graph (None = it does)."""
        if spec is None or not hasattr(spec, "_prepare_graph_replay") or not hasattr(
            spec, "draft_kv_cache_group_ids"
        ):
            return "not_dflash"
        if getattr(spec, "context_kv_only", False):
            return "context_kv_only"
        if getattr(spec, "pcp_manager", None) is not None:
            return "pcp"
        if getattr(spec, "dp_size", 1) != 1:
            return "dp"
        if getattr(spec, "query_cudagraph_manager", None) is None:
            return "no_draft_graphs"
        cg = getattr(self.runner, "cudagraph_manager", None)
        if cg is None or getattr(cg, "hidden_states", None) is None:
            return "no_target_hidden_buffer"
        aux = list(cg.aux_hidden_states) if cg.use_aux_hidden_state_outputs else []
        staging = getattr(spec, "_aux_staging", None) is not None
        if staging and not aux:
            return "aux_staging_without_aux_buffers"
        if aux and not staging:
            # Eager _store_hidden_states combines the aux layers (a model op).
            return "aux_combine_eager"
        return None

    def _prep_hidden(self, spec: Any) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """The target hidden-state buffers the graph reads in place."""
        cg = self.runner.cudagraph_manager
        if spec._aux_staging is not None:
            return cg.hidden_states, list(cg.aux_hidden_states)
        return cg.hidden_states, None

    @staticmethod
    def _prep_bound_sig(
        spec: Any, positions: torch.Tensor, query_start_loc: torch.Tensor,
        last_sampled: torch.Tensor, next_prefill_tokens: torch.Tensor,
        last_hidden_states: torch.Tensor, aux_hidden_states: list[torch.Tensor] | None,
    ) -> tuple[Any, ...]:
        """Everything the prep graph reads or writes in place. The step's
        inputs by address, dtype and strides (lengths vary with padding); the
        speculator's own buffers (allocated once at init) by address."""
        if spec._aux_staging is not None:
            hidden = ("aux", tuple(_sig(h, False) for h in aux_hidden_states or ()))
        elif aux_hidden_states:
            hidden = ("combine", None)
        else:
            hidden = ("last", _sig(last_hidden_states, False))
        ib, bt = spec.input_buffers, spec.block_tables
        owned = (
            ib.input_ids, ib.positions, ib.is_padding, ib.query_start_loc, ib.seq_lens,
            bt.slot_mappings, spec.context_positions, spec._context_slot_mappings,
            spec.sample_indices, spec.sample_pos, spec.sample_idx_mapping,
            spec.temperature, spec.seeds, spec.hidden_states, spec._aux_staging,
            spec._num_rejected,
            *(bt.input_block_tables[gid] for gid in spec.draft_kv_cache_group_ids),
        )
        return (
            ("positions", _sig(positions, False)),
            ("query_start_loc", _sig(query_start_loc, False)),
            ("last_sampled", _sig(last_sampled)),
            ("next_prefill_tokens", _sig(next_prefill_tokens)),
            ("hidden", hidden),
            ("speculator_buffers", tuple(
                None if t is None else t.data_ptr() for t in owned
            )),
        )

    def _prep_dispatch(self, spec: Any, num_reqs: int) -> tuple[Any, Any]:
        """The eager propose dispatch for a DP-1 step without a DP sync (same
        arguments: num_reqs x num_query_per_req tokens, uniform, not eager)."""
        from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp

        return dispatch_cg_and_sync_dp(
            spec.query_cudagraph_manager,
            num_reqs,
            num_reqs * spec.num_query_per_req,
            uniform_token_count=spec.num_query_per_req,
            dp_size=spec.dp_size,
            dp_rank=spec.dp_rank,
            need_eager=False,
            dp_sync_state=None,
            parallel_config=spec.vllm_config.parallel_config,
        )

    def _capture_prep_safe(self) -> None:
        spec = getattr(self.runner, "speculator", None)
        reason = self._prep_refusal(spec)
        if reason is not None:
            self.refused["dflash_prep"] = reason
            return
        try:
            self._capture_prep(spec)
        except Exception as exc:  # capture failure: eager input prep
            self.prep_entries.clear()
            self.prep_bound = None
            self.refused["dflash_prep"] = f"capture_error:{type(exc).__name__}"
            logger.warning(
                "%s refused: dflash_prep capture failed (%s: %s); eager input prep",
                PREFIX, type(exc).__name__, exc,
            )
        finally:
            _reset_prep_buffers(spec)
            torch.cuda.synchronize(self.device)

    def _capture_prep(self, spec: Any) -> None:
        from vllm.v1.worker.gpu.input_batch import InputBatch

        runner = self.runner
        rq = runner.req_states
        ss = (getattr(runner, "sampler", None) or self.rs.sampler).sampling_states
        hidden, aux = self._prep_hidden(spec)
        qpe = _steady_query_pad_end(spec)
        ib = runner.input_buffers
        for R in CAPTURE_REQS:
            if R > runner.max_num_reqs:
                continue
            T = R * self.W
            if T > runner.max_num_tokens:
                self.refused[f"prep R={R}"] = "token_budget"
                continue
            desc, _ = self._prep_dispatch(spec, R)
            if not _is_full(desc.cg_mode) or desc.num_reqs is None:
                self.refused[f"prep R={R}"] = f"draft_mode_{desc.cg_mode}"
                continue
            if T > spec._num_graph_context_tokens(desc.num_reqs):
                self.refused[f"prep R={R}"] = "exceeds_graph_context"
                continue
            dummy = InputBatch.make_dummy(R, T, ib, num_logits_per_req=self.W)
            nst = np.asarray(dummy.num_scheduled_tokens[:R]).copy()
            dev = self.device
            # Serving dtypes: idx_mapping int64, num_sampled/num_rejected int32.
            stage = _PrepStage(
                idx_mapping=torch.arange(R, dtype=torch.int64, device=dev),
                num_sampled=torch.ones(R, dtype=torch.int32, device=dev),
                num_rejected=torch.zeros(R, dtype=torch.int32, device=dev),
                temperature=ss.temperature.gpu.clone(),
                seeds=ss.seeds.gpu.clone(),
            )
            pb = _PrepBatch(
                num_reqs=R, num_tokens=T, num_scheduled_tokens=nst,
                positions=ib.positions, query_start_loc=ib.query_start_loc,
                idx_mapping=stage.idx_mapping,
            )
            args = (
                spec, pb, stage, rq.last_sampled_tokens, rq.next_prefill_tokens,
                hidden, aux, int(desc.num_reqs), qpe,
            )
            graph = self._capture_prep_one(args)
            self.prep_entries[(R, T, int(nst.max()))] = _PrepEntry(graph, desc, qpe, stage)
        if self.prep_entries:
            self.prep_bound = self._prep_bound_sig(
                spec, ib.positions, ib.query_start_loc, rq.last_sampled_tokens,
                rq.next_prefill_tokens, hidden, aux,
            )

    def _capture_prep_one(self, args: tuple[Any, ...]) -> Any:
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            # Compile/autotune before capture (writes only speculator buffers,
            # reset after the capture).
            for _ in range(2):
                _prep_body(*args)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            _prep_body(*args)
        torch.cuda.synchronize(self.device)
        return graph

    def _maybe_log_prep_counters(self) -> None:
        c = self.prep_counters
        if c.candidate % COUNTER_PERIOD:
            return
        logger.info(
            "%s counters: dflash_prep candidate=%d eligible=%d replayed=%d "
            "replay_pct=%.1f fallback=%s by_key=%s",
            PREFIX, c.candidate, c.eligible, c.replayed,
            100.0 * c.replayed / max(c.candidate, 1),
            dict(c.fallback), dict(c.replayed_by_key),
        )

    def try_prep(
        self, spec: Any, input_batch: Any, last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None, num_sampled: torch.Tensor,
        num_rejected: torch.Tensor, last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor, temperature: torch.Tensor,
        seeds: torch.Tensor, query_pad_end: int, num_speculative_tokens: int | None,
        dp_sync_state: Any, dummy_run: bool, is_profile: bool,
    ) -> PrepTail | None:
        """None: not a candidate (eager path untouched). Else the step's draft
        dispatch and whether the captured prep was replayed."""
        if (
            not self.prep_entries
            or num_speculative_tokens == 0
            or dummy_run
            or is_profile
            or dp_sync_state is not None
            or spec.dp_size != 1
            or spec.pcp_manager is not None
        ):
            return None
        R = int(input_batch.num_reqs)
        if R not in CAPTURE_REQS:
            return None
        self.prep_counters.candidate += 1
        try:
            return self._try_prep(
                spec, input_batch, R, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens,
                temperature, seeds, query_pad_end,
            )
        finally:
            self._maybe_log_prep_counters()

    def _try_prep(
        self, spec, input_batch, R, last_hidden_states, aux_hidden_states,
        num_sampled, num_rejected, last_sampled, next_prefill_tokens,
        temperature, seeds, query_pad_end,
    ) -> PrepTail:
        c = self.prep_counters
        desc, sync = self._prep_dispatch(spec, R)
        tail = PrepTail(desc, sync, False)
        if not _is_full(desc.cg_mode):
            return self._prep_fallback(tail, "not_full_cg", f"R={R} mode={desc.cg_mode}")
        T = int(input_batch.num_tokens)
        Q = int(input_batch.num_scheduled_tokens[:R].max())
        entry = self.prep_entries.get((R, T, Q))
        if entry is None:
            return self._prep_fallback(tail, "shape_not_captured", f"R={R} T={T} Q={Q}")
        if desc != entry.desc:
            return self._prep_fallback(
                tail, "descriptor_changed", f"live={desc} captured={entry.desc}"
            )
        if query_pad_end != entry.query_pad_end:
            return self._prep_fallback(
                tail, "query_pad_end", f"live={query_pad_end} captured={entry.query_pad_end}"
            )
        live = self._prep_bound_sig(
            spec, input_batch.positions, input_batch.query_start_loc, last_sampled,
            next_prefill_tokens, last_hidden_states, aux_hidden_states,
        )
        if live != self.prep_bound:
            bad = [k for (k, s), (_, b) in zip(live, self.prep_bound or ()) if s != b]
            return self._prep_fallback(tail, "binding_changed", f"R={R} tensors={bad}")
        st = entry.stage
        src = [
            input_batch.idx_mapping[:R], num_sampled[:R], num_rejected[:R],
            temperature, seeds,
        ]
        for s, d in zip(src, st.tensors()):
            if s.dtype != d.dtype or s.shape != d.shape or s.device != d.device:
                return self._prep_fallback(
                    tail, "index_layout",
                    f"{tuple(s.shape)}/{s.dtype} vs {tuple(d.shape)}/{d.dtype}",
                )
        c.eligible += 1
        torch._foreach_copy_(st.tensors(), src)
        entry.graph.replay()
        c.replayed += 1
        tag = (
            f"R={R} T={T} Q={Q} graph_reqs={entry.desc.num_reqs} "
            f"pad_end={entry.query_pad_end}"
        )
        c.replayed_by_key[tag] += 1
        if ("replayed_prep", tag) not in self._logged:
            self._logged.add(("replayed_prep", tag))
            logger.info("%s replayed: dflash_prep %s", PREFIX, tag)
        return PrepTail(desc, sync, True)


# ---- region dflash_prep: the eager chain ------------------------------------


def _is_full(mode: Any) -> bool:
    """``mode == CUDAGraphMode.FULL`` (by member name: no config import here)."""
    return getattr(mode, "name", None) == "FULL"


def _steady_query_pad_end(spec: Any) -> int:
    """DFlashSpeculator._query_pad_end() on a decode step (the slot-pad high
    water below the drafter's own bound), without its side effect. After a
    wider target step the live value is larger for one step: that step misses."""
    bound = getattr(spec.block_tables, "slot_pad_end_partial", None)
    if bound is None:
        return int(spec.max_num_tokens)
    n = min(int(spec._query_pad_tokens), int(spec.block_tables.slot_mappings.shape[1]))
    return min(int(spec.max_num_tokens), n)


def _prep_groups(
    self: Any,
    input_batch: Any,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    query_pad_end: int,
    num_reqs: int,
) -> None:
    """The per-group loop of DFlashSpeculator.propose, verbatim (``self`` is
    the speculator). test_prep_groups_mirror_eager_loop pins the loop body's
    AST to the eager one."""
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        prepare_dflash_inputs,
    )

    for i, gid in enumerate(self.draft_kv_cache_group_ids):
        block_stride = self.block_tables.block_sizes[gid]
        group = self.attn_groups[gid][0]
        if group.kernel_block_stride:
            assert group.kernel_block_size is not None
            block_stride = group.kernel_block_stride * group.kernel_block_size
        prepare_dflash_inputs(
            self.input_buffers,
            self.block_tables.slot_mappings[gid],
            self.context_positions,
            self._context_slot_mappings[i],
            self.sample_indices,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            self.block_tables.input_block_tables[gid],
            self.block_tables.block_sizes[gid],
            block_stride,
            self.block_tables.cp_rank,
            self.dcp_size,
            self.block_tables.cp_interleave,
            self.parallel_drafting_token_id,
            self.num_query_per_req,
            self.num_speculative_steps,
            self.max_num_reqs,
            query_pad_end,
            self.max_model_len,
            self.sample_from_anchor,
            num_reqs,
        )


def _prep_body(
    spec: Any, pb: _PrepBatch, stage: _PrepStage, last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor, hidden: torch.Tensor,
    aux: list[torch.Tensor] | None, graph_num_reqs: int, query_pad_end: int,
) -> None:
    """propose() from the group loop to the FULL-replay staging, in order."""
    _prep_groups(
        spec, pb, stage.num_sampled, stage.num_rejected, last_sampled,
        next_prefill_tokens, stage.temperature, stage.seeds, query_pad_end,
        pb.num_reqs,
    )
    spec._prepare_graph_replay(
        pb, graph_num_reqs, hidden, aux, stage.num_rejected, False
    )


def _reset_prep_buffers(spec: Any) -> None:
    """Back to the state DFlashSpeculator.capture() leaves (the capture wrote
    dummy rows): no sample row scatters into a live request, no context or
    draft query slot writes K/V. Every step's prep rewrites them anyway."""
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    spec.sample_indices.zero_()
    spec.sample_pos.zero_()
    spec.sample_idx_mapping.fill_(-1)
    spec._context_slot_mappings.fill_(PAD_SLOT_ID)
    for gid in spec.draft_kv_cache_group_ids:
        spec.block_tables.slot_mappings[gid].fill_(PAD_SLOT_ID)


def _commit_mode() -> str:
    try:
        from vllm.v1.worker.gpu.model_states.recoverssm_commit_graph import (
            get_commit_mode,
        )

        return get_commit_mode()
    except Exception as exc:  # diagnostics only
        return f"unknown({type(exc).__name__})"


def _commit_stats_short() -> str:
    try:
        from vllm.v1.worker.gpu.model_states.recoverssm_commit_graph import (
            commit_stats,
        )

        s = commit_stats()
        return f"{s['mode']}/replays={s['replays']}/eager={s['eager_steps']}/staged={s['staged_steps']}"
    except Exception as exc:  # diagnostics only
        return f"unknown({type(exc).__name__})"


# ---- runner hooks (each a one-line call site) -------------------------------


def maybe_capture_tail_graphs(runner: Any) -> None:
    """At the end of the decoder + drafter capture: (re)capture the tail graphs
    (a re-capture drops the previous generation first)."""
    mgr = getattr(runner, "_q4_tail_graph", None)
    if mgr is not None:
        mgr.reset()
    if not tail_graph_enabled():
        return
    if mgr is None:
        reason = refusal_reason(runner)
        if reason is not None:
            logger.info("%s refused: %s (eager tail)", PREFIX, reason)
            return
        mgr = Qwen4TailGraphs(runner)
        runner._q4_tail_graph = mgr
        runner.rejection_sampler._q4_tail_graph = mgr
        runner.speculator._q4_tail_graph = mgr
    mgr.capture()


def note_tail_graph_output(runner: Any, async_output: Any) -> None:
    mgr = getattr(runner, "_q4_tail_graph", None)
    if mgr is not None:
        mgr.note_copy_event(async_output.copy_event)


def maybe_verify_tail_graph(
    rs: Any, logits: torch.Tensor, input_batch: Any, draft_logits: Any,
    drop_draft_reqs: np.ndarray | None,
) -> Any:
    mgr = getattr(rs, "_q4_tail_graph", None)
    if mgr is None:
        return None
    return mgr.try_verify(logits, input_batch, draft_logits, drop_draft_reqs)


def maybe_dflash_prep_tail_graph(
    spec: Any, input_batch: Any, last_hidden_states: torch.Tensor,
    aux_hidden_states: list[torch.Tensor] | None, num_sampled: torch.Tensor,
    num_rejected: torch.Tensor, last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor, temperature: torch.Tensor,
    seeds: torch.Tensor, query_pad_end: int, num_speculative_tokens: int | None,
    dp_sync_state: Any, dummy_run: bool, is_profile: bool,
) -> PrepTail | None:
    mgr = getattr(spec, "_q4_tail_graph", None)
    if mgr is None:
        return None
    return mgr.try_prep(
        spec, input_batch, last_hidden_states, aux_hidden_states, num_sampled,
        num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
        query_pad_end, num_speculative_tokens, dp_sync_state, dummy_run, is_profile,
    )
