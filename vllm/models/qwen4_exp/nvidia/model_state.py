# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Model-runner state for Qwen4Exp PLE inputs."""

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState

from ..common.ple_config import ple_eos_token_id
from .ngram_embedding import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLEHostStagedEmbedding,
    stage_host_rows,
)


class Qwen4ExpModelState(MambaHybridModelState):
    """Add rollback-safe PLE n-gram context to the model inputs."""

    # The batch whose PLE inputs prepare_ple_inputs already wrote (early PLE
    # request); prepare_inputs reuses them for that batch only.
    _ple_prepared_batch: InputBatch | None = None
    # Empty unless __init__ finds host-staged PLE tables (a class default so
    # states built without __init__, as in the PLE early-request tests, work).
    host_staged_modules: (
        list[tuple[Qwen4ExpNGramEmbedding, Qwen4ExpPLEHostStagedEmbedding]]
        | tuple[()]
    ) = ()

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        config = self.model_config.hf_text_config
        self.uses_ngram_embedding = bool(config.ple_layer_ids)
        if not self.uses_ngram_embedding:
            self.ngram_context_len = 0
            self.ngram_eos_token_id = 0
            return

        self.ngram_context_len = int(config.ngram_size) - 1
        if self.ngram_context_len <= 0:
            raise ValueError("N-gram embedding requires context length >= 1.")
        self.ngram_eos_token_id = ple_eos_token_id(config)
        # PLE runs inside captured regions, so these buffers keep a fixed shape
        # and address as the active request count changes between replays.
        self.ngram_context = torch.full(
            (self.max_num_reqs, self.ngram_context_len),
            self.ngram_eos_token_id,
            dtype=torch.int32,
            device=self.device,
        )
        self.ngram_context_offsets = torch.arange(
            -self.ngram_context_len,
            0,
            dtype=torch.int64,
            device=self.device,
        )
        self.ple_query_start_loc = torch.zeros(
            self.max_num_reqs + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self._ple_prepared_batch = None
        self.host_staged_modules = [
            (module, module.ngram_embedding)
            for module in model.modules()
            if isinstance(module, Qwen4ExpNGramEmbedding)
            # The GPU pull placeholder has no table
            and isinstance(getattr(module, "ngram_embedding", None), Qwen4ExpPLEHostStagedEmbedding)  # noqa: E501
        ]

    def _prepare_ngram_context(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            return context

        request_indices = input_batch.idx_mapping[:num_reqs].long()
        context_end = req_states.num_computed_tokens.gpu[request_indices].long()
        token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
        valid_tokens = token_indices >= 0
        token_indices.clamp_min_(0)
        context_tokens = req_states.all_token_ids.gpu[
            request_indices.unsqueeze(1), token_indices
        ]
        context[:num_reqs].copy_(
            torch.where(
                valid_tokens,
                context_tokens,
                context_tokens.new_full((), self.ngram_eos_token_id),
            )
        )
        return context

    def prepare_ple_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> dict[str, torch.Tensor]:
        """Write the PLE sources (query_start_loc, n-gram context) for a batch.

        Called by prepare_inputs, or earlier by the runner when it issues the
        PLE request right after its own prepare_inputs; a later prepare_inputs
        for the SAME batch then reuses these buffers instead of rewriting them.
        """
        if not self.uses_ngram_embedding:
            return {}
        num_reqs_padded = input_batch.num_reqs_after_padding
        query_start_loc = self.ple_query_start_loc
        query_start_loc[: num_reqs_padded + 1].copy_(input_batch.query_start_loc)
        # Represent unused capacity as trailing zero-length requests.
        query_start_loc[num_reqs_padded + 1 :].copy_(input_batch.query_start_loc[-1])
        ngram_context = self._prepare_ngram_context(input_batch, req_states)
        if self.host_staged_modules:
            stage_host_rows(
                self.host_staged_modules,
                input_batch.input_ids,
                query_start_loc,
                ngram_context,
            )
        self._ple_prepared_batch = input_batch
        return {"query_start_loc": query_start_loc, "ngram_context": ngram_context}

    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if not self.uses_ngram_embedding:
            return model_inputs

        if self._ple_prepared_batch is input_batch:
            # Already written (and host-staged rows staged) for this batch by
            # the early PLE request.
            ple_inputs = {
                "query_start_loc": self.ple_query_start_loc,
                "ngram_context": self.ngram_context,
            }
        else:
            ple_inputs = self.prepare_ple_inputs(input_batch, req_states)
        self._ple_prepared_batch = None
        model_inputs.update(ple_inputs)
        return model_inputs

    def prepare_dummy_inputs(
        self,
        num_reqs: int,
        num_tokens: int,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if not self.uses_ngram_embedding:
            return model_inputs

        query_start_loc = self.ple_query_start_loc
        query_start_loc[0] = 0
        tokens_per_req, num_extra_tokens = divmod(num_tokens, num_reqs)
        query_lens = torch.full(
            (num_reqs,),
            tokens_per_req,
            dtype=query_start_loc.dtype,
            device=query_start_loc.device,
        )
        if num_extra_tokens > 0:
            query_lens[-num_extra_tokens:] += 1
        torch.cumsum(query_lens, dim=0, out=query_start_loc[1 : num_reqs + 1])
        query_start_loc[num_reqs + 1 :].fill_(num_tokens)

        self._ple_prepared_batch = None
        ngram_context = self.ngram_context
        ngram_context.fill_(self.ngram_eos_token_id)
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs


__all__ = ["Qwen4ExpModelState"]
