# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk's packed GDP RecoverSSM decode path on SM86."""

import os
from collections.abc import Callable

import torch

from vllm import envs
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.models.mistral.mistral_large5.gdp_recoverssm import gdp_recoverssm_verify
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.gdp_decode_prep import (
    MAX_NUM_LOGITS,
    _MAX_GEMV_BATCH,
    gdn_decode_prep,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)

_SWITCH = "NEMOCHONK_GDP_FUSED_VERIFY"


def gdp_fused_verify_enabled() -> bool:
    value = os.environ.get(_SWITCH, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{_SWITCH} must be 0 or 1, got {value!r}")
    return value == "1"


class MistralGDPFusedVerifyAttention(MistralGDPAttention):
    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str, reduce_results: bool = True
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
        )
        self.fused_recoverssm_verify = (
            gdp_fused_verify_enabled()
            and self.use_gdp_recoverssm
            and self.sm8x_decode
            and current_platform.is_device_capability((8, 6))
            and self.conv_kernel_size == 4
            and self.local_v_heads * (1 + self.num_householder) <= MAX_NUM_LOGITS
            and not envs.VLLM_BATCH_INVARIANT
        )
        if self.fused_recoverssm_verify:
            logger.info_once("NemoChonk GDP fused RecoverSSM verify enabled on SM86")

    def _use_packed_verify(
        self, hidden_states: torch.Tensor, metadata: GDNAttentionMetadata | None
    ) -> bool:
        return bool(
            metadata is not None
            and not metadata.num_prefills
            and not metadata.num_decodes
            # The GEMV prep needs no split-K semaphore workspace. Large
            # unsplit batches keep the existing GEMM path.
            and 0 < metadata.num_spec_decode_tokens <= _MAX_GEMV_BATCH
            and metadata.num_spec_decodes
            and hidden_states.ndim == 2
            and hidden_states.shape[0] >= metadata.num_spec_decode_tokens
            and hidden_states.stride(1) == 1
            and hidden_states.dtype == torch.bfloat16
            and not isinstance(self.w_decay_beta, BaseLayerWithLoRA)
            and self.w_decay_beta.weight.dtype == torch.bfloat16
            and self.w_decay_beta.weight.stride(1) == 1
            and self.conv1d.weight.is_contiguous()
            and self.kv_cache[0].dtype == torch.bfloat16
            and self.kv_cache[1].dtype == torch.float32
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        )

    def _decay_beta(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.fused_recoverssm_verify and self._use_packed_verify(
            hidden_states, self._metadata()
        ):
            # Keep this predicate in sync with _forward_core: the packed
            # consumer ignores this placeholder. PIECEWISE uses stock at both sites.
            return hidden_states.new_empty(
                hidden_states.shape[0],
                self.local_v_heads * (1 + self.num_householder),
            )
        return super()._decay_beta(hidden_states)

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if self.fused_recoverssm_verify:
            metadata = self._metadata()
            if metadata is not None and self._use_packed_verify(hidden_states, metadata):
                self._packed_verify(metadata, mixed_qkv, hidden_states, output)
                return
        super()._forward_core(mixed_qkv, decay, beta, hidden_states, output)

    def _packed_verify(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        state_indices = metadata.spec_state_indices_tensor
        query_start_loc = metadata.spec_query_start_loc
        accepted = metadata.num_accepted_tokens
        assert state_indices is not None and query_start_loc is not None
        assert accepted is not None

        windows = metadata.num_spec_decodes
        tokens = metadata.num_spec_decode_tokens
        conv_state, conv_weight = self._conv_state_and_weight()
        gdp_fused_verify(
            mixed_qkv[:tokens],
            hidden_states[:tokens],
            self.w_decay_beta.weight,
            conv_state,
            conv_weight,
            self.kv_cache[1],
            self.kv_cache[2],
            state_indices[:windows, 0],
            query_start_loc[:windows + 1],
            accepted[:windows],
            (self.A_log, self.dt_bias, self.decay_lower_bound),
            self._split_qkv,
            output[:tokens].view(tokens, self.local_v_heads, self.head_v_dim),
            spec_query_len=self.num_spec + 1,
            num_householder=self.num_householder,
        )
        if tokens < output.shape[0]:
            output[tokens:].zero_()


def gdp_fused_verify(
    mixed_qkv: torch.Tensor,
    hidden_states: torch.Tensor,
    decay_beta_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    accepted: torch.Tensor,
    decay_params: tuple[torch.Tensor, torch.Tensor, float | None],
    split_qkv: Callable[
        [torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ],
    out: torch.Tensor,
    *,
    spec_query_len: int,
    num_householder: int,
) -> torch.Tensor:
    """Fold the projection into convolution prep, then verify from packed rows."""
    heads = checkpoint_state.shape[1]
    decay, beta_update_major = gdn_decode_prep(
        mixed_qkv,
        conv_state,
        conv_weight,
        state_indices,
        hidden_states,
        decay_beta_weight,
        heads,
        num_householder,
        NULL_BLOCK_ID,
        query_start_loc=query_start_loc,
        num_accepted_tokens=accepted,
    )
    # beta_update_major is already [token, head, update]; its strides
    # (1, heads) are passed to the verify kernel as-is (zero copy).
    q, k, v = split_qkv(mixed_qkv)
    return gdp_recoverssm_verify(
        q,
        k,
        v,
        decay,
        beta_update_major,
        checkpoint_state=checkpoint_state,
        replay_cache=replay_cache,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        spec_query_len=spec_query_len,
        out=out,
        decay_params=decay_params,
    )
