# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Final-layer work on prompt chunks that nobody reads.

A long prompt is computed in chunks. Every chunk but the last samples no token
and drafts nothing. All that later steps need from the last decoder layer of the
stack that runs then is what it writes from its *input*: K, V and the sparse
index keys. Its index search, its attention and its experts come after those
writes, and on such a chunk their result goes nowhere.

Which stack that is depends on the drafter:

===============  =====================================  ========================
drafter          what it reads on such a chunk          layer that can be cut
===============  =====================================  ========================
DFlash2          its taps, all below the final layer's  the target's final layer
                 output on the shipped drafters
none             nothing                                the target's final layer
MTP              the target's final output at EVERY     the drafter's one layer,
                 prompt position (its K and V come      not the target's
                 from it)
===============  =====================================  ========================

``MERLIN_QWEN4_FINAL_LAYER_KV=1`` (strict 0/1, default off; Qwen4 and Flash-Next
on NVIDIA) leaves that work out. A target step qualifies only if

* every row belongs to a prompt chunk that is not its request's last,
* the scheduler asks for no drafts (``skip_drafts``),
* no request in it wants prompt logprobs.

A drafter pass qualifies when it drafts nothing (K = 0). One decode row, final
chunk or scored prompt in the step keeps all of it on the normal path.

The cache bytes are the ones the normal path writes, so later tokens are too.
The hidden state of a cut step is finite but meaningless; the sampler still runs
on it and its token is thrown away, as it always was on such a chunk.

Nothing compiled changes. The attention and the experts are opaque custom ops
that run as Python when no CUDA graph is replayed, and they ask for the flag
there. A captured graph cannot see it: a FULL replay runs no Python, and only
eager target steps are cut. All TP ranks see the same batch, so they leave out
the same index gather. The two all-reduces after the ops stay in the compiled
graph and carry zeros.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down

logger = init_logger(__name__)

ENV_SWITCH = "MERLIN_QWEN4_FINAL_LAYER_KV"
LOG_TAG = "FINAL-LAYER-KV"


class ExpertsHook:
    """Stands in for one expert runner's ``_forward_impl``, the body of the
    ``moe_forward`` ops: zeros of the ops' shapes while ``cache_only`` is set."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.run = runner._forward_impl
        self.cache_only = False
        runner._forward_impl = self

    def __call__(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
    ) -> Any:
        if not self.cache_only:
            return self.run(
                hidden_states, router_logits, shared_experts_input, input_ids
            )
        routed = torch.zeros_like(hidden_states)
        if self.runner.shared_experts is None:
            return routed
        like = hidden_states if shared_experts_input is None else shared_experts_input
        return torch.zeros_like(like), routed


class FinalLayerKV:
    """The one layer this boot may cut, and when."""

    def __init__(self, scope: str, attention: Any, experts: Any | None) -> None:
        assert scope in ("target", "draft")
        self.scope = scope
        self.indexer = attention.indexer
        self.experts = None if experts is None else ExpertsHook(experts)
        self.steps = 0

    @contextmanager
    def cache_only(self) -> Iterator[None]:
        if self.steps == 0:
            logger.info(
                "%s: first prompt chunk nobody reads: the %s's final layer wrote "
                "its caches and left out its index search, attention%s",
                LOG_TAG,
                "target" if self.scope == "target" else "MTP drafter",
                "" if self.experts is None else " and experts",
            )
        self.steps += 1
        self.indexer.cache_only = True
        if self.experts is not None:
            self.experts.cache_only = True
        try:
            yield
        finally:
            self.indexer.cache_only = False
            if self.experts is not None:
                self.experts.cache_only = False


def target_output_is_read(
    scheduler_output: Any, input_batch: Any, prompt_logprobs: Any, drafts: bool
) -> bool:
    """Whether anything reads the target's final hidden states of this step."""
    if drafts and not scheduler_output.skip_drafts:
        return True
    end = input_batch.num_computed_prefill_tokens_np + input_batch.num_scheduled_tokens
    if (end >= input_batch.prefill_len_np).any():
        return True  # a decode row, or a chunk that reaches the last known token
    if prompt_logprobs is None:
        return False
    if prompt_logprobs.uses_prompt_logprobs[input_batch.idx_mapping_np].any():
        return True
    scored = prompt_logprobs.token_id_scores
    return bool(scored) and any(req_id in scored for req_id in input_batch.req_ids)


def target_step(
    runner: Any, scheduler_output: Any, input_batch: Any, dummy_run: bool
) -> Any:
    """Context for one eager target forward."""
    state: FinalLayerKV | None = getattr(runner, "_final_layer_kv", None)
    if state is None or state.scope != "target" or dummy_run:
        return nullcontext()
    if target_output_is_read(
        scheduler_output,
        input_batch,
        runner.prompt_logprobs_worker,
        drafts=runner.speculator is not None,
    ):
        return nullcontext()
    return state.cache_only()


def draft_step(runner: Any, num_speculative_tokens: int) -> Any:
    """Context for one ``propose``; K = 0 only keeps the drafter's cache in step."""
    state: FinalLayerKV | None = getattr(runner, "_final_layer_kv", None)
    if state is None or state.scope != "draft" or num_speculative_tokens != 0:
        return nullcontext()
    return state.cache_only()


# ---------------------------------------------------------------------------
# Boot: which layer, or why none
# ---------------------------------------------------------------------------
def _runner_refusal(runner: Any) -> str | None:
    config = runner.vllm_config
    parallel = config.parallel_config
    if runner.is_pooling_model:
        return "a pooling model reads its hidden states"
    if config.aux_output_config.enabled:
        return "the routed experts of every layer are returned"
    if config.lora_config is not None:
        return "LoRA is on"
    if parallel.data_parallel_size > 1:
        return "data-parallel ranks would have to agree on every step"
    if parallel.use_ubatching:
        return "microbatches share the layer's flag"
    if parallel.enable_eplb:
        return "expert balancing counts the tokens of every layer"
    if parallel.use_sequence_parallel_moe:
        return "sequence-parallel experts are not covered"
    return None


def taps_final_output(aux_layers: tuple[int, ...], num_layers: int) -> bool:
    """Tap L is layer L's attention input or layer L - 1's output, so only
    L = ``num_layers`` needs the final layer to finish. No taps at all means the
    drafter falls back to the final hidden states."""
    return not aux_layers or max(aux_layers) >= num_layers


def _target_layer(runner: Any) -> tuple[Any | None, str]:
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    model = getattr(runner.model, "language_model", runner.model)
    backbone = getattr(model, "model", None)
    if not isinstance(backbone, Qwen4ExpModel):
        return None, "the model is not a Qwen4 or Flash-Next checkpoint"
    num_layers = backbone.config.num_hidden_layers
    if backbone.end_layer != num_layers:
        return None, "this pipeline stage does not hold the final layer"
    if runner.speculator is not None:
        if not isinstance(runner.speculator, DFlash2Speculator):
            return None, "this drafter may read the final layer's output"
        if not runner.use_aux_hidden_state_outputs or taps_final_output(
            backbone.aux_hidden_state_layers, num_layers
        ):
            return None, "the drafter taps the final layer's output"
    return backbone.layers[num_layers - 1], ""


def _draft_layer(runner: Any) -> tuple[Any | None, str]:
    from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    if not isinstance(runner.speculator, MTPSpeculator) or not isinstance(
        runner.speculator.model, Qwen4ExpMTP
    ):
        return None, "the drafter is not the Qwen4 MTP head"
    predictor = runner.speculator.model.model
    if predictor.num_mtp_layers != 1:
        return None, "the MTP head has more than one layer"
    return predictor.layers[0], ""


def _parts(layer: Any) -> tuple[Any | None, Any | None]:
    """The layer's sparse attention and expert runner, None where not covered."""
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    attention = getattr(layer, "self_attn", None)
    if (
        not isinstance(attention, Qwen4ExpQSAAttention)
        or attention.index_group is not None
    ):
        attention = None
    experts = None
    if isinstance(layer.mlp, Qwen4ExpSparseMoeBlock):
        experts = layer.mlp.experts
        if experts._quant_method.has_unpadded_output:
            experts = None
    return attention, experts


def build(runner: Any) -> FinalLayerKV | None:
    """Called once the target and the drafter are loaded. None when off."""
    if not envs.MERLIN_QWEN4_FINAL_LAYER_KV:
        return None
    if not runner.is_last_pp_rank:
        return None  # the last stage holds the final layer and the drafter
    from vllm.platforms import current_platform

    scope, layer, reason = "target", None, _runner_refusal(runner)
    if reason is None and not (
        current_platform.is_cuda() and current_platform.opaque_attention_op()
    ):
        reason = "it needs the NVIDIA attention op"
    if reason is None:
        layer, reason = _target_layer(runner)
        if layer is None:
            draft_layer, _ = _draft_layer(runner)
            if draft_layer is not None:
                scope, layer = "draft", draft_layer
    attention = experts = None
    if layer is not None:
        attention, experts = _parts(layer)
        if attention is None:
            reason = "the final layer is not plain sparse attention"
    if attention is None:
        stand_down(
            logger, ENV_SWITCH, reason, "every prompt chunk runs the whole final layer"
        )
        return None
    logger.info(
        "%s=1: prompt chunks nobody reads leave out the index search, attention%s "
        "of %s",
        ENV_SWITCH,
        "" if experts is None else " and experts",
        attention.layer_name,
    )
    return FinalLayerKV(scope, attention, experts)


__all__ = [
    "ENV_SWITCH",
    "ExpertsHook",
    "FinalLayerKV",
    "build",
    "draft_step",
    "target_output_is_read",
    "target_step",
    "taps_final_output",
]
