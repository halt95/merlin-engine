# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""HY4 PP0 exact lookahead (``MERLIN_HY4_PP_LOOKAHEAD``), default off.

At one stream the first pipeline stage of the Hy4 Flash quad row
(TP2xPP2xDCP2) is idle while the last stage verifies, samples and drafts. When
the next four-row verify input can be guessed from the committed history (the
look-ahead predictor, ``hy4_pp0_look.predict_next_input``), the first stage runs
that guessed step in its idle time. When the real next input arrives and is
exactly the guess (all three drafts accepted, the bonus token and the three
new drafts equal to the four guessed ids, same request, same position, same
graph), the guessed step's output is the output of the real step: the same
graph replayed on the same inputs over the same committed cache.

Modes (the word is read once, at runner construction):

* ``0`` / unset: off. Nothing here runs; the runner and worker hooks are one
  ``is None`` check each.
* ``shadow``: the guessed step runs, the real step ALWAYS runs the ordinary
  forward and is ALWAYS what is sent on. On an exact hit the two are compared
  byte for byte (hidden outputs, the request's ring-buffer cache blocks and the
  adaptive-expert counts); hits, parity passes and parity failures are counted
  on the device. For untimed qualification runs (one host read of the counters
  every ``LOG_EVERY`` checked steps).
* ``1``: as shadow for the first ``PROVE_HITS`` exact hits, each with a host
  read of its parity result agreed across the stage's TP ranks (MIN
  all-reduce). After ``PROVE_HITS`` consecutive passes an exact hit skips the
  forward and sends the guessed step's output; a parity failure while proving
  turns reuse off for the rest of the run (the ordinary path stays). One host
  read of the hit flag on every real step whose host-side checks pass (same
  request, scheduler reports a full accept).

What a guessed step may change, and how it is kept exact:

* Position-paged caches (every group addressed through a slot mapping: MLA,
  sliding-window, compressed and IndexPool pool pages): the guessed step writes
  positions ``p+4..p+7``, which lie in the KV block already allocated for
  ``p+3`` (steps whose four rows would cross a block of any group are
  skipped). Those positions are past the committed length, exactly like the
  rows of rejected drafts: nothing reads them before a real step writes them.
  On a hit the real step would write the same bytes to the same slots.
* Ring-buffer state (``CircularBufferSpec`` groups: the compressor state ring
  and the IndexPool tail ring, one block per request; the grouping wraps them
  in ``UniformTypeKVCacheSpecs`` like every other group, so a group's kind is
  read from its per-layer specs): NOT position-safe (the
  ring wraps), so the request's ring block of every such layer is saved before
  the guessed forward, its guessed contents stashed after it and the saved
  contents restored. On a reused hit the stash is installed.
* Adaptive-expert counts (``cold_experts``, counted inside the graph): saved,
  stashed and restored the same way; a step whose ``adaptive_step`` ran a swap
  or decay pass drops the slot.
* Request state the input preparation reads (host ``num_computed_tokens`` and
  the three draft ids at ``p+1..p+3`` of the device token history, needed by
  the Engram lookback window) is set for the guessed step and restored before
  this function returns; device input buffers are per-step and rewritten.

The guessed step sends nothing to the next stage, advances no scheduler or PP
ring slot, draws no RNG and records no adaptive-expert observation. Any group
kind other than slot-mapped pages and ring buffers (Mamba state, ...), a host
KV tier or other connector, PLE offload, LoRA, input embeddings, micro-batches,
PCP, adaptive verification, fast prefill, EPLB, DP > 1, expert hot counts, the
LOOK probe or a stage without FULL graphs refuses the word at boot (one line,
ordinary path).

Counters (one line every ``LOG_EVERY`` checked steps and at shutdown):
steps, eligible, predictions, not_found, boundary_skips, refused, checks,
invalidated, full_accepts, hits, reused, parity_ok, parity_fail (hidden /
state split), proven.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

WORD = "MERLIN_HY4_PP_LOOKAHEAD"
ROWS = 4
DRAFTS = ROWS - 1
PROVE_HITS = 8
LOG_EVERY = 256

OFF, SHADOW, REUSE = "off", "shadow", "reuse"

HOST_COUNTERS = (
    "steps",
    "eligible",
    "predictions",
    "not_found",
    "boundary_skips",
    "refused",
    "checks",
    "invalidated",
    "full_accepts",
    "reused",
    "proven",
    "hits_reuse_mode",
)
DEVICE_COUNTERS = (
    "hits",
    "parity_ok",
    "parity_fail",
    "parity_fail_hidden",
    "parity_fail_state",
)


def parse_mode(raw: str | None) -> str:
    """``""``/``"0"`` -> off, ``"shadow"`` -> shadow, ``"1"`` -> reuse."""
    value = (raw or "").strip()
    if value in ("", "0"):
        return OFF
    if value == "shadow":
        return SHADOW
    if value == "1":
        return REUSE
    raise ValueError(f"{WORD} must be 0, shadow or 1 (got {raw!r})")


def requested_mode() -> str:
    from vllm.merlin.envs import read_registered

    return read_registered(WORD)


# ---------------------------------------------------------------- host rules


def crosses_block(position: int, granularity: int) -> bool:
    """True when rows ``p+4..p+7`` are not in the block holding ``p+3``."""
    last = position + ROWS - 1
    return (last + ROWS) // granularity != last // granularity


def base_refusal(
    *,
    num_reqs: int,
    live_reqs: int,
    num_tokens: int,
    num_drafts: int,
    has_prefill: bool,
    full_graph: bool,
    structured: bool,
    position: int,
    max_model_len: int,
    granularity: int,
) -> str | None:
    """Why this real step cannot be the base of a guessed step (None = it can)."""
    if num_reqs != 1 or num_tokens != ROWS or num_drafts != DRAFTS or has_prefill:
        return "shape"
    if live_reqs != 1:
        return "live"
    if not full_graph:
        return "graph"
    if structured:
        return "structured"
    if position + 2 * ROWS > max_model_len:
        return "context"
    if crosses_block(position, granularity):
        return "boundary"
    return None


@dataclasses.dataclass
class SlotRecord:
    """Host identity of one guessed step (the device parts ride along)."""

    req_id: str
    req_index: int
    generation: int
    position: int  # p: the base step's first row
    batch_desc: Any
    identity: tuple
    adaptive_epoch: int
    guess: Any = None  # device [ROWS] int64
    block_ids: Any = None  # device [ring groups] int64


def slot_refusal(
    record: SlotRecord,
    *,
    req_ids: list[str],
    req_index: int,
    generation: int,
    num_tokens: int,
    num_drafts: int,
    has_prefill: bool,
    batch_desc: Any,
    adaptive_epoch: int,
) -> str | None:
    """Why a ready slot cannot be matched against this real step (None = can)."""
    if len(req_ids) != 1 or req_ids[0] != record.req_id:
        return "request"
    if req_index != record.req_index or generation != record.generation:
        return "request"
    if num_tokens != ROWS or num_drafts != DRAFTS or has_prefill:
        return "shape"
    if batch_desc != record.batch_desc:
        return "graph"
    if adaptive_epoch != record.adaptive_epoch:
        return "placement"
    return None


def full_accept(record: SlotRecord, num_computed: int) -> bool:
    """The scheduler's computed count says all three drafts were accepted."""
    return num_computed == record.position + ROWS


def reuse_action(mode: str, proven: int, latched_off: bool, hit: bool) -> str:
    """``ordinary`` / ``prove`` / ``reuse`` for a real step with a checked slot."""
    if mode != REUSE or latched_off or not hit:
        return "ordinary"
    if proven < PROVE_HITS:
        return "prove"
    return "reuse"


# ------------------------------------------------------------- device state


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Device bool: the two tensors hold the same bytes (no host read)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return torch.zeros((), dtype=torch.bool, device=a.device)
    x = a.contiguous().reshape(-1).view(torch.uint8)
    y = b.contiguous().reshape(-1).view(torch.uint8)
    return (x == y).all()


class StateSnapshot:
    """Save / stash-and-restore / install of the request's ring blocks and of
    whole small tensors (adaptive-expert counts) around a guessed forward.

    ``rings``: ``(cache, group)`` pairs; ``cache`` is a layer's ring tensor
    with the block on dim 0, ``group`` indexes the block-id vector passed to
    every call. ``whole``: tensors saved whole.
    """

    def __init__(self, rings: list[tuple[torch.Tensor, int]], whole: list[torch.Tensor]):
        self.rings = rings
        self.whole = whole
        self.saved = [torch.empty_like(c[:1]) for c, _ in rings]
        self.stash = [torch.empty_like(c[:1]) for c, _ in rings]
        self.saved_whole = [torch.empty_like(t) for t in whole]
        self.stash_whole = [torch.empty_like(t) for t in whole]

    @property
    def ring_bytes(self) -> int:
        return 2 * sum(s.numel() * s.element_size() for s in self.saved)

    @property
    def whole_bytes(self) -> int:
        return 2 * sum(s.numel() * s.element_size() for s in self.saved_whole)

    def _index(self, block_ids: torch.Tensor, group: int) -> torch.Tensor:
        return block_ids[group : group + 1]

    def save(self, block_ids: torch.Tensor) -> None:
        for (cache, group), saved in zip(self.rings, self.saved):
            torch.index_select(cache, 0, self._index(block_ids, group), out=saved)
        for t, saved in zip(self.whole, self.saved_whole):
            saved.copy_(t)

    def stash_and_restore(self, block_ids: torch.Tensor) -> None:
        for (cache, group), saved, stash in zip(self.rings, self.saved, self.stash):
            index = self._index(block_ids, group)
            torch.index_select(cache, 0, index, out=stash)
            cache.index_copy_(0, index, saved)
        for t, saved, stash in zip(self.whole, self.saved_whole, self.stash_whole):
            stash.copy_(t)
            t.copy_(saved)

    def install(self, block_ids: torch.Tensor) -> None:
        for (cache, group), stash in zip(self.rings, self.stash):
            cache.index_copy_(0, self._index(block_ids, group), stash)
        for t, stash in zip(self.whole, self.stash_whole):
            t.copy_(stash)

    def equals_stash(self, block_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        ok = torch.ones((), dtype=torch.bool, device=device)
        for (cache, group), stash in zip(self.rings, self.stash):
            now = cache.index_select(0, self._index(block_ids, group))
            ok = ok & bitwise_equal(now, stash)
        for t, stash in zip(self.whole, self.stash_whole):
            ok = ok & bitwise_equal(t, stash)
        return ok


class HiddenSlot:
    """The guessed step's stage output, one fixed buffer per tensor key.

    Sized for ``ROWS`` rows at boot; a graph padded past ``ROWS`` rows grows
    the buffers once (the send must carry the rows the next stage's graph
    copies). Only the first ``ROWS`` rows are compared: padding rows hold
    whatever the padded inputs gave."""

    def __init__(self, template: dict[str, torch.Tensor]):
        self.buffers = {k: torch.empty_like(v[:ROWS]) for k, v in template.items()}

    @property
    def nbytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in self.buffers.values())

    def store(self, tensors: dict[str, torch.Tensor]) -> None:
        for k, b in list(self.buffers.items()):
            src = tensors[k]
            if b.shape != src.shape:
                self.buffers[k] = b = torch.empty_like(src)
                logger.info("HY4 PP lookahead: hidden slot %s now %s rows (%d bytes)",
                            k, src.shape[0], b.numel() * b.element_size())
            b.copy_(src)

    def equals(self, tensors: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
        ok = torch.ones((), dtype=torch.bool, device=device)
        if set(tensors) != set(self.buffers):
            return ~ok
        for k, b in self.buffers.items():
            ok = ok & bitwise_equal(tensors[k][:ROWS], b[:ROWS])
        return ok

    def output(self) -> dict[str, torch.Tensor]:
        # Copies: the next guessed step rewrites the buffers while the send of
        # this output may still be in flight.
        return {k: b.clone() for k, b in self.buffers.items()}


def hit_flag(
    record: SlotRecord, positions: torch.Tensor, input_ids: torch.Tensor
) -> torch.Tensor:
    """Device bool: the real input is the guess, at ``p+4`` (no host read)."""
    at = positions[0].to(torch.int64) == record.position + ROWS
    same = (input_ids[:ROWS].to(torch.int64) == record.guess).all()
    return at & same


@dataclasses.dataclass
class _Check:
    record: SlotRecord
    hit: torch.Tensor
    prove: bool = False


@dataclasses.dataclass
class _Base:
    req_id: str
    req_index: int
    position: int
    batch_req_state: Any
    batch_desc: Any
    current: torch.Tensor  # device [ROWS] int64 copy of the step's input ids
    guess: torch.Tensor
    found: torch.Tensor


# ---------------------------------------------------------------- controller


def create(runner: Any) -> Hy4PPLookahead | None:
    """The controller for the first PP stage, or None (word off / other stage)."""
    mode = requested_mode()
    if mode == OFF:
        return None
    if not getattr(runner, "is_first_pp_rank", False) or getattr(
        runner, "is_last_pp_rank", True
    ):
        logger.info("%s=%s: not the first of several PP stages; inert here", WORD, mode)
        return None
    return Hy4PPLookahead(mode)


def static_refusal(runner: Any) -> str | None:
    """Why this runner cannot run the lookahead (checked once, at boot)."""
    from vllm.merlin import expert_hot_counts, hy4_pp0_look

    if runner.num_speculative_steps != DRAFTS or runner.decode_query_len != ROWS:
        return "needs K=3 drafts (4-row verify)"
    checks = (
        (runner.pcp_manager is not None, "PCP"),
        (runner.ubatch_runner is not None, "micro-batches"),
        (runner.lora_config is not None, "LoRA"),
        (runner.uses_inputs_embeds, "input embeddings"),
        (runner._ple_offload_connector is not None, "PLE offload"),
        (runner.kv_connector is not _no_op_connector(), "KV connector / host tier"),
        (runner.adaptive_verification is not None, "adaptive verification"),
        (runner.fast_prefill is not None, "fast prefill"),
        (getattr(runner, "_target_seq_lens", None) is not None, "target seq-lens snapshot"),
        (runner.parallel_config.enable_eplb, "EPLB"),
        (runner.parallel_config.data_parallel_size > 1, "DP > 1"),
        (runner.cudagraph_manager is None, "no CUDA graphs"),
        (runner.pp_handler is None, "no PP handler"),
        (hy4_pp0_look.requested(), "MERLIN_HY4_PP0_LOOK_PROBE"),
        (expert_hot_counts.counts_dir() is not None, "expert hot counts"),
    )
    for bad, why in checks:
        if bad:
            return why
    if getattr(runner.cudagraph_manager, "intermediate_tensors", None) is None:
        return "no captured stage output"
    return None


def _no_op_connector() -> Any:
    from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

    return NO_OP_KV_CONNECTOR


def group_kind(spec: Any) -> str:
    """``ring``, ``paged``, ``mamba``, ``mixed`` (ring and non-ring layers in
    one group) or ``unmapped`` (no slot mapping and not a ring) for one KV cache
    group spec.

    The kind is read from the group's per-layer specs: the grouping wraps
    every group of a mixed-spec model in ``UniformTypeKVCacheSpecs`` (the Hy4
    quad's ring group is one: the six IndexPool tail rings of a stage), so an
    ``isinstance`` on the group spec alone misses the rings.
    """
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        MambaSpec,
        UniformTypeKVCacheSpecs,
    )

    if isinstance(spec, UniformTypeKVCacheSpecs):
        layer_specs = list(spec.kv_cache_specs.values())
        if not layer_specs:
            return "paged"  # an empty wrapper: no layer, nothing to save
    else:
        layer_specs = [spec]
    rings = [isinstance(s, CircularBufferSpec) for s in layer_specs]
    if all(rings):
        return "ring"
    if any(rings):
        return "mixed"
    if any(isinstance(s, MambaSpec) for s in layer_specs):
        return "mamba"
    if not all(getattr(s, "uses_slot_mapping", True) for s in layer_specs):
        return "unmapped"
    return "paged"


def ring_layers(runner: Any) -> tuple[list[tuple[torch.Tensor, int]], list[int], str | None]:
    """``(cache, group position)`` for every ring layer, the ring groups' indices
    in the KV config, and a refusal for any group kind that is neither."""
    context = runner.compilation_config.static_forward_context
    groups = runner.kv_cache_config.kv_cache_groups
    ring_groups: list[int] = []
    rings: list[tuple[torch.Tensor, int]] = []
    seen: set[tuple] = set()
    for index, group in enumerate(groups):
        spec = group.kv_cache_spec
        kind = group_kind(spec)
        if kind == "ring":
            if not group.layer_names:
                continue  # no layer of this group on this stage
            position = len(ring_groups)
            ring_groups.append(index)
            for name in group.layer_names:
                layer = context.get(name)
                cache = getattr(layer, "kv_cache", None)
                if isinstance(cache, (list, tuple)):
                    cache = cache[0] if cache else None
                if not isinstance(cache, torch.Tensor) or cache.dim() < 2:
                    return [], [], f"ring layer {name} has no bound cache"
                if cache.shape[1] != spec.block_size:
                    # The whole ring must be one block on dim 0 (one block id).
                    return [], [], f"ring layer {name} spans kernel blocks"
                if cache.device != runner.device:
                    continue
                # A cache bound to two layer names (KV sharing) is saved once:
                # a second save after the first restore would stash the
                # restored bytes and a reuse would install them.
                key = (cache.data_ptr(), tuple(cache.shape), cache.stride(), position)
                if key in seen:
                    continue
                seen.add(key)
                rings.append((cache, position))
        elif kind == "mamba":
            return [], [], f"group {index} is Mamba state"
        elif kind == "mixed":
            return [], [], f"group {index} mixes ring and paged layers"
        elif kind == "unmapped":
            return [], [], f"group {index} ({type(spec).__name__}) is not slot-mapped"
    return rings, ring_groups, None


def boundary_granularity(runner: Any) -> int:
    """The smallest token block of any slot-mapped group (and the base block)."""
    sizes = [int(runner.cache_config.block_size)]
    for group in runner.kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if group_kind(spec) != "ring":
            sizes.append(int(spec.block_size))
    return max(1, min(sizes))


class Hy4PPLookahead:
    """One per first-stage worker. Hooks: boot, on_prepared, reuse,
    after_forward, launch, shutdown."""

    def __init__(self, mode: str):
        self.mode = mode
        self.active = False
        self.booted = False
        self.host = dict.fromkeys(HOST_COUNTERS, 0)
        self.refusals: dict[str, int] = {}
        self.invalid: dict[str, int] = {}
        self.device_counts: torch.Tensor | None = None
        self.device_dirty = False
        self.device_values = [0] * len(DEVICE_COUNTERS)
        self.latched_off = False
        self.snapshot: StateSnapshot | None = None
        self.hidden: HiddenSlot | None = None
        self.ring_groups: list[int] = []
        self.granularity = 1
        self.base: _Base | None = None
        self.pending: SlotRecord | None = None
        self.check: _Check | None = None
        self.side_stream = None
        self.found_event = None
        self.found_host: torch.Tensor | None = None
        self.tp_rank = 0
        self.device = None
        self.last_log = 0

    # ---------------------------------------------------------------- boot
    def boot(self, runner: Any) -> None:
        if self.booted:
            return
        self.booted = True
        self.device = runner.device
        try:
            from vllm.distributed import get_tp_group

            self.tp_rank = get_tp_group().rank_in_group
        except Exception:  # noqa: BLE001 - no TP group in unit harnesses
            self.tp_rank = 0
        reason = static_refusal(runner)
        rings: list = []
        if reason is None:
            rings, self.ring_groups, reason = ring_layers(runner)
        if reason is not None:
            logger.warning(
                "HY4 PP lookahead refused: mode=%s reason=%s (%s ignored; "
                "ordinary path)", self.mode, reason, WORD,
            )
            return
        from vllm.merlin import cold_experts

        whole = [
            s.counts
            for s in cold_experts.registered()
            if s.counts is not None and s.counts.device == runner.device
        ]
        with torch.inference_mode():
            self.snapshot = StateSnapshot(rings, whole)
            self.hidden = HiddenSlot(runner.cudagraph_manager.intermediate_tensors.tensors)
            self.device_counts = torch.zeros(
                len(DEVICE_COUNTERS), dtype=torch.int64, device=runner.device
            )
            if runner.device.type == "cuda":
                self.side_stream = torch.cuda.Stream(runner.device)
                self.found_host = torch.zeros(1, dtype=torch.bool, pin_memory=True)
            else:
                self.found_host = torch.zeros(1, dtype=torch.bool)
        self.granularity = boundary_granularity(runner)
        self.active = True
        logger.info(
            "HY4 PP lookahead armed: mode=%s tp_rank=%d slot_bytes=%d "
            "(hidden=%d rings=%d in %d layers of %d ring groups counts=%d) "
            "block=%d prove_hits=%d",
            self.mode, self.tp_rank, self.slot_bytes, self.hidden.nbytes,
            self.snapshot.ring_bytes, len(rings), len(self.ring_groups),
            self.snapshot.whole_bytes, self.granularity, PROVE_HITS,
        )

    @property
    def slot_bytes(self) -> int:
        if self.hidden is None or self.snapshot is None:
            return 0
        return self.hidden.nbytes + self.snapshot.ring_bytes + self.snapshot.whole_bytes

    # ------------------------------------------------------- real step hooks
    def on_prepared(
        self,
        runner: Any,
        scheduler_output: Any,
        batch_req_state: Any,
        batch_desc: Any,
        input_batch: Any,
    ) -> None:
        """After ``prepare_inputs`` of every real step on this stage."""
        if not self.active:
            return
        self.host["steps"] += 1
        self.check = None
        record, self.pending = self.pending, None
        num_drafts = int(input_batch.num_draft_tokens)
        if record is not None:
            idx = int(input_batch.idx_mapping_np[0]) if input_batch.num_reqs else -1
            reason = slot_refusal(
                record,
                req_ids=list(input_batch.req_ids),
                req_index=idx,
                generation=self._generation(runner, idx),
                num_tokens=int(input_batch.num_tokens),
                num_drafts=num_drafts,
                has_prefill=bool(input_batch.has_prefill),
                batch_desc=batch_desc,
                adaptive_epoch=_adaptive_epoch(),
            )
            if reason is not None:
                self._count(self.invalid, reason)
                self.host["invalidated"] += 1
            else:
                self.host["checks"] += 1
                if full_accept(record, int(input_batch.num_computed_tokens_np[0])):
                    self.host["full_accepts"] += 1
                    self.check = _Check(
                        record,
                        hit_flag(record, input_batch.positions, input_batch.input_ids),
                    )
        self._prepare_base(runner, scheduler_output, batch_req_state, batch_desc,
                           input_batch, num_drafts)

    def _prepare_base(self, runner, scheduler_output, batch_req_state, batch_desc,
                      input_batch, num_drafts) -> None:
        self.base = None
        from vllm.config import CUDAGraphMode

        position = int(input_batch.num_computed_tokens_np[0]) if input_batch.num_reqs else 0
        reason = base_refusal(
            num_reqs=int(input_batch.num_reqs),
            live_reqs=len(runner.req_states.req_id_to_index),
            num_tokens=int(input_batch.num_tokens),
            num_drafts=num_drafts,
            has_prefill=bool(input_batch.has_prefill),
            full_graph=(batch_desc.cg_mode == CUDAGraphMode.FULL
                        and getattr(batch_desc, "num_ubatches", 1) <= 1),
            structured=bool(scheduler_output.has_structured_output_requests),
            position=position,
            max_model_len=int(runner.max_model_len),
            granularity=self.granularity,
        )
        if reason == "shape" or reason == "live":
            return  # not a single-stream K3 decode step: nothing to count
        self.host["eligible"] += 1
        if reason == "boundary":
            self.host["boundary_skips"] += 1
            return
        if reason is not None:
            self.host["refused"] += 1
            self._count(self.refusals, reason)
            return
        from vllm.merlin.hy4_pp0_look import predict_next_input

        main = torch.cuda.current_stream() if self.side_stream is not None else None
        history = runner.req_states.all_token_ids.gpu
        if main is not None:
            ready = main.record_event()
            self.side_stream.wait_event(ready)
            context = torch.cuda.stream(self.side_stream)
        else:
            context = _null_context()
        with context:
            current = input_batch.input_ids[:ROWS].to(torch.int64, copy=True)
            anchor = input_batch.positions[0].to(torch.int64, copy=True)
            guess, found = predict_next_input(
                history, anchor, current, row=input_batch.idx_mapping[0]
            )
            self.found_host.copy_(found.reshape(1), non_blocking=main is not None)
            if main is not None:
                for t in (current, guess, found):
                    t.record_stream(main)
                self.found_event = self.side_stream.record_event()
        self.base = _Base(
            req_id=input_batch.req_ids[0],
            req_index=int(input_batch.idx_mapping_np[0]),
            position=position,
            batch_req_state=batch_req_state,
            batch_desc=batch_desc,
            current=current,
            guess=guess,
            found=found,
        )

    def reuse(self, runner: Any, batch_desc: Any, identity: tuple) -> Any:
        """Right before the forward: the stage output to send instead of running
        it (reuse mode, proven, exact hit), else None."""
        check = self.check
        if check is None:
            return None
        if batch_desc != check.record.batch_desc or identity != check.record.identity:
            self.check = None
            self.host["invalidated"] += 1
            self._count(self.invalid, "graph")
            return None
        if self.mode != REUSE:
            return None  # shadow: compared after the ordinary forward
        if self.latched_off:
            self.check = None
            return None
        hit = bool(check.hit.item())  # the one host read per full-accept step
        action = reuse_action(self.mode, self.host["proven"], self.latched_off, hit)
        if action == "ordinary":
            self.check = None
            return None
        self.host["hits_reuse_mode"] += 1
        if action == "prove":
            check.prove = True
            return None
        self.check = None
        assert self.snapshot is not None and self.hidden is not None
        self.snapshot.install(check.record.block_ids)
        self.host["reused"] += 1
        from vllm.sequence import IntermediateTensors

        return IntermediateTensors(self.hidden.output())

    def after_forward(self, runner: Any, model_output: Any) -> None:
        """After the ordinary forward of a real step: parity of a checked hit."""
        check, self.check = self.check, None
        if check is None:
            self._maybe_log()
            return
        assert self.snapshot is not None and self.hidden is not None
        tensors = getattr(model_output, "tensors", None)
        device = check.hit.device
        if tensors is None:
            hidden_ok = torch.zeros((), dtype=torch.bool, device=device)
        else:
            hidden_ok = self.hidden.equals(tensors, device)
        state_ok = self.snapshot.equals_stash(check.record.block_ids, device)
        ok = hidden_ok & state_ok
        if self.mode == SHADOW:
            hit = check.hit
            self._device_add("hits", hit)
            self._device_add("parity_ok", hit & ok)
            self._device_add("parity_fail", hit & ~ok)
            self._device_add("parity_fail_hidden", hit & ~hidden_ok)
            self._device_add("parity_fail_state", hit & ~state_ok)
        elif check.prove:
            agreed = _tp_min(ok.to(torch.int32))
            self._device_add("parity_ok", ok)
            self._device_add("parity_fail", ~ok)
            self._device_add("parity_fail_hidden", ~hidden_ok)
            self._device_add("parity_fail_state", ~state_ok)
            if agreed:
                self.host["proven"] += 1
                if self.host["proven"] == PROVE_HITS:
                    logger.info(
                        "HY4 PP lookahead: parity proven on %d exact hits; reuse on "
                        "(tp_rank=%d)", PROVE_HITS, self.tp_rank,
                    )
            else:
                self.latched_off = True
                logger.warning(
                    "HY4 PP lookahead: PARITY FAILURE while proving (hit %d, "
                    "tp_rank=%d); reuse off for this run, ordinary path kept",
                    self.host["proven"] + 1, self.tp_rank,
                )
        self._maybe_log()

    # ----------------------------------------------------------- the guess
    def launch(self, runner: Any, send_handles: list | None) -> None:
        """After the stage's step is handed on (worker ``sample_tokens``): run
        the guessed next step while the last stage works."""
        base, self.base = self.base, None
        if not self.active or base is None:
            return
        if self.found_event is not None:
            self.found_event.synchronize()
            torch.cuda.current_stream().wait_event(self.found_event)
            self.found_event = None
        if not bool(self.found_host[0]):
            self.host["not_found"] += 1
            return
        # The step's stage output is the captured graph's static buffer: its
        # send must be complete before the guessed replay overwrites it.
        for handle in send_handles or ():
            handle.wait()
        self.pending = self._guessed_step(runner, base)
        if self.pending is not None:
            self.host["predictions"] += 1

    def _guessed_step(self, runner: Any, base: _Base) -> SlotRecord | None:
        from vllm.config import CUDAGraphMode

        assert self.snapshot is not None and self.hidden is not None
        states = runner.req_states
        idx, p = base.req_index, base.position
        computed = states.num_computed_tokens_np
        tokens = states.all_token_ids.gpu
        saved_computed = int(computed[idx])
        saved_tokens = tokens[idx, p + 1 : p + ROWS].clone()
        proxy = SimpleNamespace(
            scheduled_spec_decode_tokens={base.req_id: [-1] * DRAFTS},
            has_structured_output_requests=False,
            scheduler_step=-1,
        )
        batch_desc = base.batch_desc
        computed[idx] = p + ROWS
        tokens[idx, p + 1 : p + ROWS] = base.current[1:ROWS].to(tokens.dtype)
        try:
            batch = runner.prepare_inputs(proxy, base.batch_req_state, batch_desc, 0)
            batch.input_ids[:ROWS].copy_(base.guess.to(batch.input_ids.dtype))
            block_tables, slot_mappings = runner.prepare_attn(batch)
            runner.model_state.preprocess_state(
                batch, block_tables, runner.kv_cache_config,
                states.num_computed_tokens.gpu,
            )
            if runner.dcp_size > 1:  # as execute_model, from the runner's imports
                from vllm.v1.worker.gpu import model_runner as mr

                batch.dcp_local_seq_lens = mr.prepare_dcp_local_seq_lens(
                    runner.input_buffers.dcp_local_seq_lens,
                    batch.seq_lens,
                    batch.num_reqs,
                    runner.dcp_size,
                    runner.dcp_rank,
                    runner.cp_interleave,
                    num_reqs_padded=batch.num_reqs_after_padding,
                )
            attn_metadata = runner.model_state.prepare_attn(
                batch, CUDAGraphMode.FULL, block_tables, slot_mappings,
                runner.attn_groups, runner.kv_cache_config, for_capture=False,
            )
            identity: tuple = ()
            if runner._workload_tile:
                from vllm.v1.worker.gpu import model_runner as mr

                identity = mr.plan_identity(attn_metadata)
                if not runner.cudagraph_manager.has_fullgraph(batch_desc, identity):
                    raise _Skip("graph")
            runner.model_state.prepare_inputs(batch, states)
            block_ids = torch.stack(
                [block_tables[g][0, 0] for g in self.ring_groups]
            ).to(torch.int64) if self.ring_groups else torch.zeros(
                0, dtype=torch.int64, device=runner.device)
            self.snapshot.save(block_ids)
            if identity:
                output = runner.cudagraph_manager.run_fullgraph(batch_desc, identity)
            else:
                output = runner.cudagraph_manager.run_fullgraph(batch_desc)
            self.hidden.store(output.tensors)
            self.snapshot.stash_and_restore(block_ids)
        except _Skip as skip:
            self.host["refused"] += 1
            self._count(self.refusals, str(skip))
            return None
        finally:
            computed[idx] = saved_computed
            tokens[idx, p + 1 : p + ROWS] = saved_tokens
        return SlotRecord(
            req_id=base.req_id,
            req_index=idx,
            generation=self._generation(runner, idx),
            position=p,
            batch_desc=batch_desc,
            identity=identity,
            adaptive_epoch=_adaptive_epoch(),
            guess=base.guess,
            block_ids=block_ids,
        )

    # ------------------------------------------------------------ counters
    def counters(self) -> dict[str, int]:
        """Host counters plus the device ones (read only when they changed)."""
        out = dict(self.host)
        if self.device_counts is not None and self.device_dirty:
            self.device_values = self.device_counts.tolist()
            self.device_dirty = False
        out.update(zip(DEVICE_COUNTERS, self.device_values))
        out["hits"] += out.pop("hits_reuse_mode")
        return out

    def log(self, final: bool = False) -> None:
        if not self.active:
            return
        c = self.counters()
        logger.info(
            "HY4 PP lookahead counters%s: mode=%s tp_rank=%d steps=%d eligible=%d "
            "predictions=%d not_found=%d boundary_skips=%d refused=%d checks=%d "
            "invalidated=%d full_accepts=%d hits=%d reused=%d parity_ok=%d "
            "parity_fail=%d parity_fail_hidden=%d parity_fail_state=%d proven=%d "
            "latched_off=%d refusals=%s invalid=%s",
            " (final)" if final else "", self.mode, self.tp_rank, c["steps"],
            c["eligible"], c["predictions"], c["not_found"], c["boundary_skips"],
            c["refused"], c["checks"], c["invalidated"], c["full_accepts"], c["hits"],
            c["reused"], c["parity_ok"], c["parity_fail"], c["parity_fail_hidden"],
            c["parity_fail_state"], c["proven"], int(self.latched_off),
            _fmt(self.refusals), _fmt(self.invalid),
        )

    def shutdown(self) -> None:
        self.log(final=True)

    # -------------------------------------------------------------- helpers
    def _maybe_log(self) -> None:
        if self.host["eligible"] - self.last_log >= LOG_EVERY:
            self.last_log = self.host["eligible"]
            self.log()

    def _device_add(self, name: str, flag: torch.Tensor) -> None:
        assert self.device_counts is not None
        i = DEVICE_COUNTERS.index(name)
        self.device_counts[i] += flag.to(torch.int64)
        self.device_dirty = True

    @staticmethod
    def _count(table: dict[str, int], reason: str) -> None:
        table[reason] = table.get(reason, 0) + 1

    @staticmethod
    def _generation(runner: Any, idx: int) -> int:
        handler = getattr(runner, "pp_handler", None)
        if handler is None or idx < 0:
            return -1
        return int(handler.req_idx_gen_np[idx])


class _Skip(Exception):
    pass


class _null_context:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fmt(table: dict[str, int]) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(table.items())) or "-"


def _adaptive_epoch() -> int:
    from vllm.merlin import cold_experts

    return cold_experts.adaptive_epoch()


def _tp_min(flag: torch.Tensor) -> bool:
    """MIN of a 0/1 device flag over the stage's TP ranks, read on the host."""
    try:
        from vllm.distributed import get_tp_group

        group = get_tp_group()
    except Exception:  # noqa: BLE001 - unit harness without a TP group
        group = None
    if group is not None and group.world_size > 1:
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.device_group
        )
    return bool(flag.item())
