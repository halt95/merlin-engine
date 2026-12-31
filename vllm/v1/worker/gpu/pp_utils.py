# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Pipeline Parallelism utils for V2 Model Runner."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group
# Deferred writer's producing step and row identities.
from vllm.merlin.kv_commit_acks import DeferredCommitAck
from vllm.merlin.pp_sampled_width import StageWidthCheck, mismatch_text, pad_to_wire
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.input_batch import InputBatch

PP_POSITIONS_KEY = "pp_positions"


@dataclass(slots=True)
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    event: torch.cuda.Event

    sampled_tokens: torch.Tensor  # [num_reqs, sample_len]
    num_sampled: torch.Tensor  # [num_reqs]
    num_rejected: torch.Tensor  # [num_reqs]
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]
    draft_tokens: torch.Tensor | None = None  # [num_reqs, num_speculative_steps]

    # Model-state data the step's postprocess needs once the sampled tokens
    # arrive (RecoverSSM: the snapshot of the step's deferred commits).
    deferred_state: object | None = None

    commit_ack: DeferredCommitAck | None = None
    # Recorded after the token and count
    # broadcasts, before the draft broadcast (`event` covers all three). None:
    # one event (no drafts received, or VLLM_RECOVERSSM_PP_SPLIT_RECV off).
    counts_event: "torch.cuda.Event | None" = None
    # num_rejected on its way to the host.
    lens_counts: tuple | None = None


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""
    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    need_sampled_mask = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    if input_batch.max_seq_len_np is not None:
        # Also exclude final prefill chunks whose single sampled token reaches
        # the request's length cap.
        finished_prefill = prefill_len + 1 >= input_batch.max_seq_len_np
        finished_prefill &= input_batch.is_prefilling_np
        need_sampled_mask &= ~finished_prefill
    return need_sampled_mask if need_sampled_mask.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    Uses a dedicated NCCL communicator (sibling of the PP `device_group`)
    for the broadcast so it does not serialize on the wire with the
    inter-stage hidden-state p2p send/recv ops.
    """

    # Set by the runner under a dynamic K.
    width_check: StageWidthCheck | None = None
    # StageSeqLens on a non-last stage
    # under VLLM_TARGET_SEQ_LENS_ASYNC_PP, set by the runner.
    seq_lens = None

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        self.is_last_rank = get_pp_group().is_last_rank
        self.last_rank = get_pp_group().last_rank
        self.max_sample_len = num_speculative_steps + 1
        self.num_speculative_steps = num_speculative_steps
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        # Only XPU can disable microbatching via VLLM_XPU_PP_MICROBATCH.
        ring_depth = get_pp_group().world_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            ring_depth = 1
        self.queue: deque[PendingRecv | None] = (
            deque() if self.is_last_rank else deque([None] * ring_depth)
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        # Dedicated subgroup for the sampled-token broadcast.
        self.broadcast_group = get_pp_group().make_sibling_device_group(
            group_desc="pp_broadcast"
        )
        # Whether sampled tokens were broadcast this step.
        self.sampled_tokens_broadcast = False
        # Read once, before any step.
        self.split_recv_events = bool(envs.VLLM_RECOVERSSM_PP_SPLIT_RECV)
        # Aux hidden states taken by earlier stages, and by this non-last stage.
        self.upstream_aux_keys: tuple[str, ...] = ()
        self.local_aux_keys: tuple[str, ...] = ()
        self.num_aux_hidden_states = 0
        # Whether positions depend on encoder outputs, which only the first
        # stage has, so later stages use the first stage's positions.
        self.relay_positions = False
        # Create the PP communicators before
        # the memory profile and the KV cache, not lazily at the first step.
        from vllm.merlin.pp_comm_eager import warm_pp_communicators

        warm_pp_communicators(self.broadcast_group, self.last_rank, device)

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def _sample_len(self, input_batch: InputBatch) -> int:
        # Width of the sampled-token broadcast. Must be the same on all ranks.
        return self.max_sample_len if input_batch.num_draft_tokens > 0 else 1

    def configure_aux_hidden_state_relay(self, model: torch.nn.Module) -> None:
        from vllm.model_executor.models.interfaces import get_eagle_decoder

        decoder = get_eagle_decoder(model)
        assert decoder is not None
        self.upstream_aux_keys, self.local_aux_keys = (
            decoder.aux_hidden_state_slot_keys()
        )
        self.num_aux_hidden_states = len(decoder.aux_hidden_state_layers)

    def relay_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        output_intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        """Forward earlier stages' aux hidden states next to this stage's."""
        missing = [
            key
            for key in self.local_aux_keys
            if key not in output_intermediate_tensors.tensors
        ]
        if missing:
            raise RuntimeError(
                f"The model did not send aux hidden states {missing} to the next "
                "PP stage; its forward must add pack_local_aux_hidden_states() "
                "to the IntermediateTensors it returns."
            )
        if not self.upstream_aux_keys:
            return output_intermediate_tensors
        assert intermediate_tensors is not None
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {key: intermediate_tensors[key] for key in self.upstream_aux_keys}
        )

    def add_positions_buffer(
        self,
        intermediate_tensors: IntermediateTensors,
        max_num_tokens: int,
        num_dims: int,
    ) -> None:
        """Add the relayed positions to the persistent intermediate tensors,
        which every PP transport checks received tensors against."""
        if not self.relay_positions:
            return
        intermediate_tensors[PP_POSITIONS_KEY] = torch.zeros(
            (max_num_tokens, num_dims), dtype=torch.int64, device=self.device
        )

    def send_positions(
        self, output_intermediate_tensors: IntermediateTensors, positions: torch.Tensor
    ) -> IntermediateTensors:
        """Add this step's positions to the tensors sent to the next stage."""
        if not self.relay_positions:
            return output_intermediate_tensors
        # Token-major, since IntermediateTensors are sliced along dim 0.
        token_major = positions.movedim(-1, 0).contiguous()
        return IntermediateTensors(
            output_intermediate_tensors.tensors | {PP_POSITIONS_KEY: token_major}
        )

    def receive_positions(
        self,
        intermediate_tensors: IntermediateTensors,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> None:
        """Overwrite the locally prepared positions with the first stage's."""
        if not self.relay_positions:
            return
        received = intermediate_tensors[PP_POSITIONS_KEY][:num_tokens]
        positions[..., :num_tokens].copy_(received.movedim(0, -1))

    def add_upstream_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        model_output: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Turn the last stage's model output, which carries only the aux hidden
        states this stage took, into the full list the speculator reads. Call it
        once per forward."""
        if isinstance(model_output, tuple):
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states, aux_hidden_states = model_output, []
        if self.upstream_aux_keys:
            assert intermediate_tensors is not None
            aux_hidden_states = [
                intermediate_tensors[key] for key in self.upstream_aux_keys
            ] + aux_hidden_states
        if len(aux_hidden_states) != self.num_aux_hidden_states:
            raise RuntimeError(
                f"The last PP stage has {len(aux_hidden_states)} aux hidden states "
                f"for {self.num_aux_hidden_states} requested layers; the model's "
                "forward must take them at global layer indices."
            )
        return hidden_states, aux_hidden_states

    def get_prev_sampled_outputs(self) -> dict[str, torch.Tensor | None] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`.
        """

        if self.width_check is not None:
            self.width_check.poll()
        if not self.queue:
            return None
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            return None

        # Skip requests which did not need sampled output and/or those already
        # finished. The post_update kernel skips the -1 entries.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        # Capture dispositions before all-excluded return.
        if slot.commit_ack is not None:
            slot.commit_ack.mask(freed & slot.need_sampled_mask)
        idx_mapping = slot.idx_mapping
        # With a counts event the main stream
        # waits here only for the tokens and counts; the caller waits on
        # `drafts_event` before anything that reads the drafts (post_update).
        first_event = slot.event if slot.counts_event is None else slot.counts_event
        drafts_event = None if slot.counts_event is None else slot.event
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                # Forward must still be GPU-complete.
                if slot.commit_ack is not None:
                    self.main_stream.wait_event(slot.event)
                    slot.commit_ack.finish()
                return None
            # Filter excluded request indices.
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)

        # The rows post_update corrects
        if self.seq_lens is not None and slot.lens_counts is not None:
            self.seq_lens.reject(
                slot.lens_counts, np.where(exclude_mask, -1, slot.idx_mapping_np)
            )

        # Wait on the first (counts) event when
        # receives are split
        self.main_stream.wait_event(first_event)
        return dict(
            sampled_tokens=slot.sampled_tokens,
            num_sampled=slot.num_sampled,
            num_rejected=slot.num_rejected,
            idx_mapping=idx_mapping,
            draft_tokens=slot.draft_tokens,

            deferred_state=slot.deferred_state,

            commit_ack=slot.commit_ack,

            drafts_event=drafts_event,
        )

    def attach_deferred_state(self, state: object | None) -> None:
        """Attach model-state data to the entry `receive` just reserved for this
        step. Called right after `receive` in the same step."""
        assert not self.is_last_rank
        if state is None:
            return
        slot = self.queue[-1]
        if slot is None:
            # receive() skipped the broadcast: no row of this step samples, so
            # no row can have a speculative window to commit.
            raise RuntimeError(
                "deferred model state for a step without sampled outputs"
            )
        self.queue[-1] = replace(slot, deferred_state=state)

    def drop_deferred_states(self) -> int:
        """Release every pending entry's deferred state (profiling teardown: the
        state references the KV cache it was built for). Returns the count."""
        dropped = 0
        for i, slot in enumerate(self.queue):
            if slot is not None and slot.deferred_state is not None:
                self.queue[i] = replace(slot, deferred_state=None)
                dropped += 1
        return dropped

    def broadcast_drafts(self, draft_tokens: torch.Tensor) -> None:
        """Broadcast draft proposals so non-last ranks can embed real token ids."""
        assert self.is_last_rank
        if self.sampled_tokens_broadcast:
            with torch.cuda.stream(self.broadcast_stream):
                self.broadcast_stream.wait_stream(self.main_stream)
                torch.distributed.broadcast(
                    draft_tokens, src=self.last_rank, group=self.broadcast_group
                )
                draft_tokens.record_stream(self.broadcast_stream)


    def receive(
        self,
        input_batch: InputBatch,
        recv_drafts: bool,
        before_drafts: Callable[[], None] | None = None,
    ) -> bool:
        """Receive samples/counts, run before_drafts, then receive drafts.

        Returns True iff all requests need sampled tokens. The callback also
        runs when no sampled outputs are relayed: PP1 still runs its drafter.
        `recv_drafts` must match PP1's `broadcast_drafts` call.
        """
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:

            if before_drafts is not None:
                before_drafts()
            # Leave this step's reserved slot as None.
            return False

        # Snapshot the per-slot generation counter so a later free of any of
        # these RequestStates request indices is detectable at consume time.
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]

        num_reqs = input_batch.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            sample_len = self._sample_len(input_batch)
            sampled_tokens = torch.empty(
                num_reqs, sample_len, dtype=torch.int64, device=self.device
            )
            # A third row carries the widths.
            combined = torch.empty(
                2 if self.width_check is None else 3,
                num_reqs,
                dtype=torch.int32,
                device=self.device,
            )
            torch.distributed.broadcast(
                sampled_tokens, src=self.last_rank, group=self.broadcast_group
            )
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            # Ahead of the head and the drafts,
            # which never arrive if the last stage failed.
            if self.width_check is not None:
                self.width_check.expect(combined[2], input_batch, self.broadcast_stream)
            # Ahead of the head and the drafts
            lens_counts = None
            if self.seq_lens is not None:
                lens_counts = self.seq_lens.copy_counts(
                    combined[1], self.broadcast_stream
                )
            draft_tokens = None
            # Counts-only receive event (None unless
            # split receives are on)
            counts_event = None

            # Keep the counts-only event ahead of both the head and drafts.
            if recv_drafts and self.split_recv_events:
                counts_event = self.broadcast_stream.record_event()
            if before_drafts is not None:
                before_drafts()
            if recv_drafts:
                draft_tokens = sampled_tokens.new_empty(
                    num_reqs, self.num_speculative_steps
                )
                torch.distributed.broadcast(
                    draft_tokens, src=self.last_rank, group=self.broadcast_group
                )
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined[:2].unbind(dim=0)
            # Must record_stream since these were allocated on broadcast stream but
            # later used on the main stream.
            sampled_tokens.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)
            if draft_tokens is not None:
                draft_tokens.record_stream(self.main_stream)
        self.queue[-1] = PendingRecv(
            event,
            sampled_tokens,
            num_sampled,
            num_rejected,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
            draft_tokens,
            counts_event=counts_event,
            lens_counts=lens_counts,
        )
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
    ) -> torch.Tensor:
        """Returns the sampled tokens at the broadcast width."""
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            # No request needs sampled outputs for a subsequent decode step.
            self.sampled_tokens_broadcast = False
            return sampled_token_ids

        assert sampled_token_ids.dtype == torch.int64
        self.sampled_tokens_broadcast = True
        # A batch sampled at a lower K, or
        # whose drafts were all cut at max_model_len, is narrower than the width
        # the other stages receive. With the check on, a mismatch still
        # completes their receives, marked, before it raises here.
        width = self._sample_len(input_batch)
        wire = pad_to_wire(sampled_token_ids, width, input_batch)
        error = None
        if wire is None:
            error = mismatch_text(sampled_token_ids, width, input_batch)
            if self.width_check is None:
                raise RuntimeError(error)
            wire = sampled_token_ids.new_zeros(input_batch.num_reqs, width)

        if current_platform.is_xpu():
            self.main_stream.synchronize()

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            torch.distributed.broadcast(
                wire.contiguous(),
                src=self.last_rank,
                group=self.broadcast_group,
            )
            combined = torch.stack((num_sampled, num_rejected), dim=0)

            if self.width_check is not None:
                combined = self.width_check.attach(
                    combined, input_batch, error is not None
                )
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            for tensor in (wire, num_sampled, num_rejected):
                tensor.record_stream(self.broadcast_stream)

        if error is not None:
            raise RuntimeError(error)
        return wire
