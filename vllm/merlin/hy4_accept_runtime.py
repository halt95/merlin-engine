# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Default-off observation and fixed-K3 lookup replacement for Hy4 DFly."""
import json

import torch

import vllm.envs as envs
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import init_logger
from vllm.merlin.hy4_accept import validate_lookup, verification_record
from vllm.models.hy_v4.nvidia.dfly_speculator import HYV4DFlySpeculator

logger = init_logger(__name__)


class HY4AcceptanceSpeculator(HYV4DFlySpeculator):
    def __init__(self, config, device, req_states):
        super().__init__(config, device)
        self.states = req_states
        self.log_accept = (envs.MERLIN_HY4_ACCEPT_LOG
                           and get_tensor_model_parallel_rank() == 0)
        self.lookup = None
        self.producers = {}
        self.confidence = None
        if self.log_accept:
            self.confidence = torch.full(
                (self.max_num_reqs + 1, self.num_speculative_steps),
                float("nan"), dtype=torch.float32, device=device)
        spec = config.speculative_config
        # Logging reads
        # gathered draft logits; lookup proposes target-vocabulary token ids into
        # a full-vocabulary verify and must not skip a DP-synchronised draft.
        if self.log_accept and getattr(spec, "use_local_argmax_reduction", False):
            raise ValueError("MERLIN_HY4_ACCEPT_LOG needs gathered draft logits "
                             "(use_local_argmax_reduction off)")
        if envs.MERLIN_HY4_DFLY_LOOKUP:
            if (config.parallel_config.data_parallel_size != 1
                    or getattr(spec, "use_heterogeneous_vocab", False)
                    or getattr(spec, "draft_lm_head_quant", None) is not None
                    or getattr(spec, "draft_lm_head_quantization", None) is not None):
                raise ValueError("MERLIN_HY4_DFLY_LOOKUP needs DP1, the target "
                                 "vocabulary and the full BF16 draft head")
            validate_lookup(self.num_speculative_steps, spec.draft_sample_method,
                            spec.rejection_sample_method,
                            spec.enable_adaptive_verification)
            from vllm.merlin.hy4_accept_lookup import Lookup

            self.lookup = Lookup(req_states.all_token_ids.gpu,
                                 req_states.total_len.gpu)

    def _record_confidence(self, logits: torch.Tensor, spec_step_idx: int) -> None:
        if self.confidence is not None:
            # T=1 softmax maximum is a diagnostic, not q for a greedy proposal.
            x = logits.float()
            confidence = (x.amax(-1) - x.logsumexp(-1)).exp()
            slots = self.idx_mapping[: logits.shape[0]].long() + 1
            self.confidence[:, spec_step_idx].index_copy_(0, slots, confidence)

    def compute_draft_logits(self, hidden_states, spec_step_idx):
        logits = super().compute_draft_logits(hidden_states, spec_step_idx)
        self._record_confidence(logits, spec_step_idx)
        return logits

    def _sample_from_logits(self, step: int, logits: torch.Tensor) -> torch.Tensor:
        self._record_confidence(logits, step)
        return super()._sample_from_logits(step, logits)

    def observe_verification(self, idx_mapping, num_sampled, num_rejected):
        super().observe_verification(idx_mapping, num_sampled, num_rejected)
        if not self.log_accept:
            return
        # Diagnostic-only synchronization. Disable logging in timed runs.
        rows = torch.stack((idx_mapping, num_sampled, num_rejected), 1).cpu().tolist()
        confidences = self.confidence[idx_mapping.long() + 1].cpu().tolist()
        ends = self.states.total_len.gpu[idx_mapping.long().clamp_min(0)].cpu().tolist()
        for (slot, n, r), confidence, end in zip(rows, confidences, ends):
            record = verification_record(n + r - 1, n, r)
            req = self.states.index_to_req_id.get(slot)
            if record is None or req is None:
                continue
            record.update(req=req, end_length=end,
                          producer=self.producers.get(req, "unknown"),
                          softmax_t1_max=[
                              c if c == c else None for c in confidence])
            logger.info("HY4_ACCEPT %s", json.dumps(record, allow_nan=False))

    @torch.inference_mode()
    def propose(self, input_batch, attn_metadata, slot_mappings,
                last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False,
                mm_inputs=None, is_profile=False, num_speculative_tokens=None):
        real = not dummy_run and not is_profile
        if real and self.confidence is not None:
            self.confidence.fill_(float("nan"))
        cap = (self.num_speculative_steps if num_speculative_tokens is None
               else num_speculative_tokens)
        if (real and self.lookup is not None and input_batch.num_reqs == 1
                and not input_batch.has_prefill and cap == 3):
            if self.lookup.propose(input_batch.idx_mapping, num_sampled,
                                   self.draft_tokens[:1]):
                self.producers = {input_batch.req_ids[0]: "lookup"}
                return self.draft_tokens[:1]
        if real:
            self.producers = {req: "dfly" for req in input_batch.req_ids}
        return super().propose(
            input_batch, attn_metadata, slot_mappings, last_hidden_states,
            aux_hidden_states, num_sampled, num_rejected, last_sampled,
            next_prefill_tokens, temperature, seeds, dp_sync_state=dp_sync_state,
            dummy_run=dummy_run, skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs, is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens)
