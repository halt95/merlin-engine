# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The worker half of MERLIN_QWEN4_SUFFIX_DRAFT: DFlash2 with suffix steps.

The step kind comes from the scheduler (``SchedulerOutput.merlin_suffix_step``,
handed over by ``note_suffix_step`` in execute_model). A suffix step

1. runs DFlash's K=0 upkeep (store the verified tokens' hidden states and
   their drafter context K/V), so a later DFlash2 step reads complete context;
2. drafts ``width`` tokens with the GPU n-gram lookup over the request's own
   prompt + output (vLLM's V2 n-gram kernels, longest n then rightmost);
3. skips the DFlash2 query pass.

Default mode: ``width`` is the DFlash2 K, the engine config is plain
DFlash2's, and a DFlash2 step returns the DFlash2 speculator's drafts as is.
Wide mode (MERLIN_QWEN4_SUFFIX_WIDE=1): ``width`` is 15 and a DFlash2 step
places its K drafts in the first K columns of the engine-wide draft row. No
host synchronisation is added: the kind is decided on the host by the
scheduler before the step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.merlin import qwen4_suffix_draft as sd
from vllm.merlin.dflash_short_block import ShortBlockMixin
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

logger = init_logger(__name__)


class Qwen4SuffixDFlash2Speculator(ShortBlockMixin, DFlash2Speculator):
    # Verify batches that mixed the two draft kinds (minority dropped), and the
    # requests whose drafts were dropped. Class defaults; instances count up.
    mixed_verify_steps = 0
    mixed_dropped_reqs = 0

    _speculator_name = "DFlash2"

    def __init__(self, vllm_config: Any, device: torch.device, req_states: Any):
        k = sd.dflash_k(vllm_config)
        assert k is not None, "the hybrid needs apply_engine_width"
        self.engine_vllm_config = vllm_config
        self.suffix_width = int(vllm_config.num_speculative_tokens)
        self.wide = self.suffix_width > k
        # Default mode: the engine config is plain DFlash2's; use it as is.
        super().__init__(sd.dflash_view(vllm_config) if self.wide else vllm_config, device)
        assert self.num_speculative_steps == k
        self.dflash_k = k
        self._init_short_block(vllm_config)
        # The scheduler's kind for the step being executed (note_suffix_step).
        self._step_suffix = False
        self.req_states = req_states
        n = self.suffix_width
        self.wide_drafts = torch.full(
            (self.max_num_reqs, n), -1, dtype=torch.int64, device=device
        )
        # Host-side kind of each request slot's current drafts.
        self.suffix_flags = np.zeros(self.max_num_reqs, dtype=bool)
        self.max_model_len_ = int(vllm_config.model_config.max_model_len)
        L = self.max_model_len_
        self.block_l = 256 if L >= 1024 else max(16, triton.next_power_of_2(L))
        self.n_blocks = triton.cdiv(L, self.block_l)
        self.suffix_scratch = torch.zeros(
            (self.max_num_reqs, self.n_blocks), dtype=torch.int64, device=device
        )
        self.suffix_steps = 0
        self.dflash_steps = 0

    def note_suffix_step(self, suffix: bool) -> None:
        self._step_suffix = bool(suffix)

    # ------------------------------------------------------------ verify side
    def verify_draft_plan(
        self, input_batch: Any, dummy: bool = False
    ) -> tuple[Any, Any]:
        """(draft logits, drop mask) of this verify batch. A batch that mixes
        the two draft kinds is verified safely: the minority kind's drafts are
        dropped (mask) and counted, never raised on."""
        plan = sd.plan_verify(
            self.draft_logits,
            self.suffix_flags,
            self.dflash_k,
            input_batch.idx_mapping_np,
            input_batch.num_draft_tokens_per_req,
            input_batch.num_reqs,
            dummy=dummy,
        )
        if plan[1] is not None and plan[1].any():
            self.mixed_verify_steps += 1
            self.mixed_dropped_reqs += int(plan[1].sum())
            if self.mixed_verify_steps == 1:
                logger.warning(
                    "MERLIN_QWEN4_SUFFIX_DRAFT: a verify batch mixed suffix and "
                    "DFlash2 drafts; the minority kind's drafts were dropped "
                    "for that step (counted in mixed_verify_steps)."
                )
        return plan

    def verify_draft_logits(self, input_batch: Any, dummy: bool = False) -> Any:
        return self.verify_draft_plan(input_batch, dummy=dummy)[0]

    # ------------------------------------------------------------ propose
    def _suffix_lookup(
        self,
        input_batch: Any,
        num_sampled: torch.Tensor,
        last_sampled: torch.Tensor,
        num_reqs: int,
    ) -> None:
        from vllm.v1.worker.gpu.spec_decode.ngram.speculator import (
            _ngram_finalize_kernel,
            _ngram_scan_kernel,
        )

        token_ids = self.req_states.all_token_ids.gpu
        total_len = self.req_states.total_len.gpu
        idx_mapping = input_batch.idx_mapping
        _ngram_scan_kernel[(num_reqs, self.n_blocks)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            self.suffix_scratch,
            self.suffix_scratch.stride(0),
            self.max_model_len_,
            sd.SUFFIX_NGRAM_MIN,
            sd.SUFFIX_NGRAM_MAX,
            triton.next_power_of_2(sd.SUFFIX_NGRAM_MAX),
            self.block_l,
            num_warps=4,
            num_stages=2,
        )
        _ngram_finalize_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            last_sampled.view(-1),
            self.suffix_scratch,
            self.suffix_scratch.stride(0),
            self.wide_drafts,
            self.max_model_len_,
            self.n_blocks,
            self.suffix_width,
            triton.next_power_of_2(self.suffix_width),
            triton.next_power_of_2(self.n_blocks),
            num_warps=2,
            num_stages=1,
        )

    @torch.inference_mode()
    def propose(
        self,
        input_batch: Any,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: Any = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        width = (
            self.suffix_width
            if num_speculative_tokens is None
            else int(num_speculative_tokens)
        )
        step_suffix, self._step_suffix = self._step_suffix, False
        suffix = sd.propose_is_suffix(
            step_suffix,
            width,
            self.suffix_width,
            self.dflash_k,
            dummy=dummy_run or is_profile,
        )
        num_reqs = input_batch.num_reqs
        if dummy_run and dp_sync_state is not None:
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)

        def dflash(n: int) -> torch.Tensor:
            return super(Qwen4SuffixDFlash2Speculator, self).propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=n,
            )

        if suffix:
            # Drafter context upkeep for the verified tokens, no query pass.
            dflash(0)
            self._suffix_lookup(input_batch, num_sampled, last_sampled, num_reqs)
            self.suffix_flags[input_batch.idx_mapping_np[:num_reqs]] = True
            self.suffix_steps += 1
            return self.wide_drafts[:num_reqs]

        n = min(width, self.dflash_k)
        if self._shadow and n == self.dflash_k and not dummy_run and not is_profile:
            drafts = self._shadow_step(dflash, input_batch, num_reqs)
        else:
            with self._block_scope(self._pass_width(n, num_reqs)):
                drafts = dflash(n)
        if width > 0 and not dummy_run and not is_profile:
            self.suffix_flags[input_batch.idx_mapping_np[:num_reqs]] = False
            self.dflash_steps += 1
        if not self.wide:
            return drafts  # default mode: the DFlash2 step as is
        k = self.dflash_k
        self.wide_drafts[:num_reqs, :k].copy_(drafts[:num_reqs])
        self.wide_drafts[:num_reqs, k:].fill_(-1)
        return self.wide_drafts[:num_reqs]
