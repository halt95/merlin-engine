# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Prefill-only HC/PLE sequence parallelism for Qwen4Exp.

``--enable-hc-sp`` shards the inter-GEMM regions (hyper-connection mix and
combine, PLE gate) along the token axis on every step. Cold prefill gets
about 7 % faster on 2x3090 TP2, but decode pays about 80 extra collective
launches per step (c1 -28 %, c8 -21 %). This module applies that layout only
to steps of at least ``MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS`` tokens.

Design (two compiled entry points over one set of weights):

* The model is built exactly as with the switch off: ``--enable-hc-sp`` off,
  every row-parallel projection reducing its own output, the PLE tables
  replicated. ``Qwen4ExpForCausalLM.model`` is the same compiled module, with
  the same graph, cache key and CUDA graphs, as today. Every step below the
  threshold calls it, so pure decode and verify steps are today's path.
* ``Qwen4HCSPPrefillForward`` is a second ``@support_torch_compile`` module
  (its own model tag, compile cache and Dynamo code object) whose forward runs
  the same backbone ``_forward_impl`` with ``hc_sp=True``. Steps at or above
  the threshold call it. Its layout is ``--enable-hc-sp``'s, the same code.
* The SP layout needs the projections before a reduce-scatter NOT to
  all-reduce (``RowParallelLinear.reduce_results``, the MoE's
  ``skip_final_all_reduce``). vLLM drops all Dynamo guards, so those
  attributes are read once, when a module is traced. ``sp_reduce_view`` sets
  them to the values ``--enable-hc-sp`` would have built for the duration of
  each SP call (the trace on the first call; eager mode on every call) and
  restores them after, so the replicated module never sees them.
* A Python branch on the token count inside one compiled graph would be frozen
  at the compile-time size (guards are dropped), which is why the switch is a
  second entry point and not an ``if`` in the forward.

A step made only of decode and verify rows can never take the SP entry: the
boot refuses a threshold at or below the largest CUDA-graph capture size or
the largest uniform decode step (``max_num_seqs * (1 + num_speculative_tokens)``),
a threshold above ``max_num_batched_tokens`` (the SP entry could never run), and
microbatching (DBO / ubatching: two threads would race the reduce view).

The decision is per step, on all its tokens (``should_shard_step``). A decode
or verify row that the scheduler batches with another request's prefill chunk
is therefore computed in the SP layout whenever that step reaches the
threshold, and in the replicated layout otherwise. The two layouts are
numerically equivalent, not bitwise equal (the same class of difference as
ordinary co-batching), so a row's logits can depend on what it shares a step
with. For that reason the boot also refuses ``VLLM_BATCH_INVARIANT=1``.

Kernel tuning: Inductor picks the tile size of each compiled Triton kernel once,
on the first step the module runs, and stores it with the compiled code. That
step is the KV profile's, of prompt size, where some choices are too close to
tell apart: on an RTX 3090 the two seen for ``mul_silu_slice``, a kernel every
layer runs, take 10.5 and 10.8 us at 3,648 tokens, but 2.1 and 3.9 us at 64. So
the pick is chance, and decode may keep the slow one.
``MERLIN_QWEN4_HCSP_DECODE_TUNE=1`` (strict 0/1, default 0; not measured on
serving speed) runs one replicated step of decode size before the others.
``MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS`` sets that size, 0 (default) takes the
largest decode step. Both are compile-cache factors, but only with the prefill
switch on, so a cache tuned on a prompt step is not loaded.

Memory: the KV profile runs one SP dummy step at ``max_num_batched_tokens``
and, with the switch on, one replicated dummy step at ``threshold - 1`` tokens
(``profile_replicated_step``), so the peak of both layouts sizes the pool. The
replicated layout holds the full-M HC state, the SP layout only M/TP of it, so
the largest replicated step is the one the SP profile cannot see.

Pipeline stages: the split stays inside a stage. What crosses a stage boundary
is complete rows on every TP rank in both layouts, so the PP transport, the
runner's persistent buffers and the aux-tap relay do not know about it: a stage
that receives takes its shard of ``hidden_states`` on entry
(``shard_intermediate_hidden``), a stage that sends gathers its rows, and the
DFlash2 stream-mean taps it took, on exit (``gather_intermediate_outputs``).
Both run inside the SP entry; ``Qwen4ExpModel`` must not do the same again.

Switches (read at model build; none is a compile-cache factor, because the
replicated module's graph does not change and the SP module has its own model
tag):

* ``MERLIN_QWEN4_HCSP_PREFILL`` strict 0/1, default 0.
* ``MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS`` positive int, default 2048.
* ``MERLIN_QWEN4_HCSP_PREFILL_PP`` strict 0/1, default 0: allows the split at
  PP>1, on Flash-Next (``qwen4_exp``) only. Without it, and on the official
  Qwen 4 models, PP>1 is refused at boot.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)

ENV_SWITCH = "MERLIN_QWEN4_HCSP_PREFILL"
ENV_MIN_TOKENS = "MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS"
ENV_PP = "MERLIN_QWEN4_HCSP_PREFILL_PP"
MODEL_TAG = "qwen4_hcsp_prefill"
LOG_TAG = "HCSP-PREFILL"
ENV_DECODE_TUNE = "MERLIN_QWEN4_HCSP_DECODE_TUNE"
ENV_DECODE_TUNE_TOKENS = "MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS"

# Same dims as Qwen4ExpModel's decorator (the test pins the two together).
DYNAMIC_ARG_DIMS: dict[str, int] = {
    "input_ids": 0,
    "positions": -1,
    "intermediate_tensors": 0,
    "inputs_embeds": 0,
    "query_start_loc": 0,
    "ngram_context": 0,
    "deepstack_input_embeds": 0,
}


# ---------------------------------------------------------------------------
# Switches and boot validation
# ---------------------------------------------------------------------------
def requested() -> bool:
    return bool(envs.MERLIN_QWEN4_HCSP_PREFILL)


def min_tokens() -> int:
    return int(envs.MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS)


def pp_requested() -> bool:
    return bool(envs.MERLIN_QWEN4_HCSP_PREFILL_PP)


def is_qwen4_exp_config(vllm_config: Any) -> bool:
    """True only for Flash-Next (``qwen4_exp``), never official Qwen 4."""
    from vllm.flashnext_family import CANONICAL_MODEL_TYPES

    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    for cfg_attr in ("hf_text_config", "hf_config"):
        cfg = getattr(model_config, cfg_attr, None)
        model_type = str(getattr(cfg, "model_type", "") or "")
        if model_type:
            return model_type in CANONICAL_MODEL_TYPES
    return False


def should_shard_step(num_tokens: int, threshold: int) -> bool:
    """The per-step decision: SP layout iff the step has >= threshold tokens.

    ``num_tokens`` is the step's padded token count (``positions.shape[-1]``),
    prefill and decode tokens together, so a mixed step takes the SP layout
    when its total reaches the threshold.
    """
    return num_tokens >= threshold


def max_decode_step_tokens(vllm_config: Any) -> int:
    """Largest uniform decode / verify step: every seat at 1 + K tokens."""
    seqs = int(vllm_config.scheduler_config.max_num_seqs)
    spec = int(getattr(vllm_config, "num_speculative_tokens", 0) or 0)
    return seqs * (1 + spec)


def decode_tune_requested() -> bool:
    return bool(envs.MERLIN_QWEN4_HCSP_DECODE_TUNE)


def decode_tune_tokens(vllm_config: Any, peak: int) -> int | None:
    """Size of the decode-sized start-up step, None for no such step; raises on
    a size that isn't one.

    ``peak`` is the replicated profile step it has to run before. One token is
    refused as well: Dynamo would fix the token axis at 1.
    """
    explicit = int(envs.MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS)
    if not decode_tune_requested():
        if explicit:
            stand_down(
                logger,
                ENV_DECODE_TUNE_TOKENS,
                f"{ENV_DECODE_TUNE} is not 1",
                "start-up without a decode-sized step",
            )
        return None
    decode = max_decode_step_tokens(vllm_config)
    capture = int(
        getattr(vllm_config.compilation_config, "max_cudagraph_capture_size", 0) or 0
    )
    if explicit:
        largest = min(max(decode, capture), peak - 1)
        if not 2 <= explicit <= largest:
            raise ValueError(
                f"{ENV_DECODE_TUNE_TOKENS}={explicit} is not a decode size here: "
                f"use 2 to {largest}, or 0 for the largest decode step"
            )
        return explicit
    auto = min(decode, capture) if capture else decode
    if not 2 <= auto < peak:
        stand_down(
            logger,
            ENV_DECODE_TUNE,
            "no decode step is smaller than the profile step",
            "start-up without a decode-sized step",
            detail=f"decode {decode}, profile {peak} tokens",
        )
        return None
    return auto


def resolve_threshold(vllm_config: Any) -> int | None:
    """The SP threshold for this boot, None when off; raises on a bad layout."""
    pp_opt_in = pp_requested()
    if not requested():
        if pp_opt_in:
            stand_down(
                logger,
                ENV_PP,
                f"{ENV_SWITCH} is off",
                "no prompt step is split",
            )
        return None
    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size != 1:
        if not pp_opt_in or not is_qwen4_exp_config(vllm_config):
            raise ValueError(
                f"{ENV_SWITCH}=1 requires PP=1 (the HC/PLE SP layout, like "
                f"--enable-hc-sp, is refused at PP>1 unless {ENV_PP}=1 on "
                f"qwen4_exp), got PP={parallel.pipeline_parallel_size}"
            )
    if parallel.enable_hc_sp or parallel.use_sequence_parallel_moe:
        raise ValueError(
            f"{ENV_SWITCH}=1 is the prefill-only form of --enable-hc-sp; it "
            "cannot be combined with --enable-hc-sp or sequence-parallel MoE, "
            "which shard every step"
        )
    if parallel.tensor_parallel_size == 1:
        stand_down(
            logger,
            ENV_SWITCH,
            "there is nothing to split at TP=1",
            "the whole prompt step on one card",
        )
        return None
    if pp_opt_in and parallel.pipeline_parallel_size == 1:
        stand_down(
            logger,
            ENV_PP,
            "there is only one pipeline stage",
            f"the split as {ENV_SWITCH}=1 alone sets it",
        )
    if parallel.use_ubatching:
        raise ValueError(
            f"{ENV_SWITCH}=1 cannot be combined with microbatching (DBO / "
            "ubatching): two ubatch threads would enter the SP call together "
            "and race the reduce view"
        )
    if envs.VLLM_BATCH_INVARIANT:
        raise ValueError(
            f"{ENV_SWITCH}=1 cannot be combined with VLLM_BATCH_INVARIANT=1: a "
            "decode or verify row batched with a long prompt step is computed "
            "in the SP layout, so its numerics would depend on the other "
            f"requests in the step. Set {ENV_SWITCH}=0"
        )
    threshold = min_tokens()
    max_batched = int(vllm_config.scheduler_config.max_num_batched_tokens)
    if threshold > max_batched:
        raise ValueError(
            f"{ENV_MIN_TOKENS}={threshold} exceeds max_num_batched_tokens="
            f"{max_batched}: no step could reach the SP layout"
        )
    capture = int(
        getattr(vllm_config.compilation_config, "max_cudagraph_capture_size", 0)
        or 0
    )
    decode = max_decode_step_tokens(vllm_config)
    floor = max(capture, decode)
    if threshold <= floor:
        raise ValueError(
            f"{ENV_MIN_TOKENS}={threshold} must exceed both the largest CUDA "
            f"graph capture size ({capture}) and the largest decode/verify step "
            f"({decode} = max_num_seqs x (1 + K)), so decode, verify and every "
            "captured graph keep the replicated layout"
        )
    return threshold


# ---------------------------------------------------------------------------
# The SP reduce view: what --enable-hc-sp would have built, per SP call
# ---------------------------------------------------------------------------
def _attn_projection(layer: nn.Module) -> nn.Module:
    if layer.layer_type == "linear_attention":
        return layer.linear_attn.out_proj
    return layer.self_attn.o_proj


def moe_skip_final_all_reduce_under_sp(mlp: nn.Module) -> bool:
    """``skip_final_all_reduce`` as ``reduce_results=False`` would have set it.

    FusedMoE (layer.py) skips the final all-reduce when the caller does not
    reduce, unless it runs all2all kernels or MoE sequence parallelism (zero
    experts never occur on Qwen4Exp); Qwen4ExpSparseMoeBlock then forces it off
    again when the shared expert is replicated (the layer then shards an
    already reduced output).
    """
    moe_config = mlp.experts.moe_config
    skip = not moe_config.moe_parallel_config.use_all2all_kernels and not (
        moe_config.is_sequence_parallel
    )
    if mlp.replicate_shared_expert and not mlp.is_sequence_parallel:
        skip = False
    return skip


def build_reduce_plan(
    layers: list[nn.Module], moe_block_cls: type
) -> list[tuple[Any, str, Any, Any]]:
    """(object, attribute, replicated value, SP value) for every switched field.

    Refuses a layer the prefill switch does not cover (dense MLP, Mega-MoE):
    ``--enable-hc-sp`` refuses dense Qwen4Exp and asserts the sparse MoE block.
    """
    plan: list[tuple[Any, str, Any, Any]] = []
    for layer in layers:
        proj = _attn_projection(layer)
        if proj.reduce_results is not True:
            raise RuntimeError(
                f"{LOG_TAG}: {proj.prefix if hasattr(proj, 'prefix') else proj} "
                "does not reduce its own output; the replicated build expected"
            )
        plan.append((proj, "reduce_results", True, False))
        mlp = layer.mlp
        if not isinstance(mlp, moe_block_cls):
            raise ValueError(
                f"{ENV_SWITCH}=1 covers the sparse-MoE Qwen4Exp layers only; "
                f"layer {getattr(layer, 'layer_idx', '?')} has "
                f"{type(mlp).__name__}"
            )
        moe_config = mlp.experts.moe_config
        if moe_config.skip_final_all_reduce is not False:
            raise RuntimeError(
                f"{LOG_TAG}: layer {getattr(layer, 'layer_idx', '?')} MoE already "
                "skips its final all-reduce; the replicated build expected"
            )
        skip_under_sp = moe_skip_final_all_reduce_under_sp(mlp)
        # MoERunner._maybe_reduce_final_output asserts that skip_final_all_reduce
        # never meets a kernel that reduces its own output. The kernel is chosen
        # from the replicated config (skip False), so refuse here, not on the
        # first SP step. The kernel is picked when the weights are processed,
        # after construction: the build-time plan sees none (nothing to refuse),
        # and the plan rebuilt on every SP call, the first at the boot profile
        # run, sees the real one.
        if skip_under_sp and mlp.experts._fused_output_is_reduced:
            raise RuntimeError(
                f"{LOG_TAG}: layer {getattr(layer, 'layer_idx', '?')} MoE kernel "
                "reduces its own output (output_is_reduced), which cannot run "
                "with skip_final_all_reduce under the SP layout"
            )
        plan.append((moe_config, "skip_final_all_reduce", False, skip_under_sp))
    return plan


@contextmanager
def sp_reduce_view(plan: list[tuple[Any, str, Any, Any]]) -> Iterator[None]:
    """Hold the SP values for the duration of one SP call; always restore."""
    applied: list[tuple[Any, str, Any]] = []
    try:
        for obj, attr, replicated, sp in plan:
            current = getattr(obj, attr)
            if current != replicated:
                raise RuntimeError(
                    f"{LOG_TAG}: {type(obj).__name__}.{attr} is {current!r} "
                    f"outside an SP call, expected {replicated!r}"
                )
            setattr(obj, attr, sp)
            applied.append((obj, attr, replicated))
        yield
    finally:
        for obj, attr, replicated in reversed(applied):
            setattr(obj, attr, replicated)


def shard_complete_rows(rows: torch.Tensor) -> torch.Tensor:
    """This TP rank's ``sp_shard`` rows of complete (already reduced) rows.

    The PLE embedding of a replicated build returns complete rows; under SP the
    layer needs its token shard, which ``Qwen4ExpNGramEmbedding._sp_shard_embeddings``
    takes the same way on its non-reducing branch (FP8 rows move as int8).
    """
    from vllm.model_executor.layers.quantization.utils.fp8_utils import is_fp8

    dtype = rows.dtype
    if is_fp8(rows):
        rows = rows.view(torch.int8)
    return sp_shard(rows).view(dtype)


def shard_intermediate_hidden(
    intermediate_tensors: IntermediateTensors,
) -> IntermediateTensors:
    """Shard incoming PP ``hidden_states`` to this TP rank's SP rows.

    Relayed upstream aux tensors stay full-M, and a fresh ``IntermediateTensors``
    wrapper is returned so the runner's persistent buffers are never mutated.
    """
    tensors = {
        k: (sp_shard(v) if k == "hidden_states" else v)
        for k, v in intermediate_tensors.tensors.items()
    }
    return IntermediateTensors(tensors)


def gather_intermediate_outputs(
    out: IntermediateTensors,
    full_num_tokens: int,
    *,
    gather_aux: bool,
    aux_key_prefix: str = "aux_hidden_states_",
) -> IntermediateTensors:
    """Gather a non-last PP stage's SP outputs back to full-M replicated rows.

    Packs ``hidden_states`` with any local sharded aux tensors (DFlash2
    ``streams_mean`` taps) into one ``sp_all_gather`` so the PP wire contract
    stays full-M replicated for both SP and replicated steps.
    """
    hidden = out.tensors["hidden_states"]
    aux_keys = (
        [k for k in out.tensors if k.startswith(aux_key_prefix)]
        if gather_aux
        else []
    )
    if aux_keys:
        sizes = [hidden.shape[-1]] + [out.tensors[k].shape[-1] for k in aux_keys]
        packed = torch.cat(
            [hidden] + [out.tensors[k] for k in aux_keys], dim=-1
        )
        gathered = sp_all_gather(packed)[:full_num_tokens]
        parts = gathered.split(sizes, dim=-1)
        tensors = dict(out.tensors)
        tensors["hidden_states"] = parts[0].contiguous()
        for key, part in zip(aux_keys, parts[1:]):
            tensors[key] = part.contiguous()
        return IntermediateTensors(tensors)
    tensors = {
        k: (
            sp_all_gather(v)[:full_num_tokens].contiguous()
            if k == "hidden_states"
            else v
        )
        for k, v in out.tensors.items()
    }
    return IntermediateTensors(tensors)


# ---------------------------------------------------------------------------
# The second compiled entry point
# ---------------------------------------------------------------------------
@support_torch_compile(dynamic_arg_dims=DYNAMIC_ARG_DIMS)
class Qwen4HCSPPrefillForward(nn.Module):
    """Compiled SP-layout forward over the replicated backbone's weights.

    Holds the backbone outside ``_modules`` so its parameters keep one owner
    (loading, quantization and ``named_parameters`` see them once).
    """

    def __init__(
        self,
        *,
        vllm_config: Any,
        prefix: str = "",
        backbone: nn.Module | None = None,
        threshold: int = 0,
        moe_block_cls: type | None = None,
        pp_shard_in: bool = False,
        pp_gather_out: bool = False,
    ) -> None:
        super().__init__()
        assert backbone is not None and moe_block_cls is not None
        object.__setattr__(self, "_backbone", backbone)
        self.threshold = threshold
        self._moe_block_cls = moe_block_cls
        self._pp_shard_in = pp_shard_in
        self._pp_gather_out = pp_gather_out
        self.sp_steps = 0
        self.replicated_steps = 0
        self.min_sp_tokens = 0
        self.max_replicated_tokens = 0
        # Set by ``build``: the decode-sized start-up step, None for none.
        self.decode_tune_tokens: int | None = None

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: Any = None,
    ) -> Any:
        if self._pp_shard_in and intermediate_tensors is not None:
            intermediate_tensors = shard_intermediate_hidden(intermediate_tensors)
        out = self._backbone._forward_impl(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
            hc_sp=True,
        )
        if self._pp_gather_out:
            return gather_intermediate_outputs(
                out,
                positions.shape[-1],
                gather_aux=(
                    getattr(self._backbone, "dflash_tap", "streams_mean")
                    != "block_input"
                ),
                aux_key_prefix=getattr(
                    self._backbone, "AUX_HIDDEN_STATE_KEY", "aux_hidden_states_"
                ),
            )
        return out

    def reduce_plan(self) -> list[tuple[Any, str, Any, Any]]:
        """The switched fields of the live modules, rebuilt per SP call.

        Rebuilt rather than cached so a module swapped after construction
        (weight processing, EPLB) is still the one switched.
        """
        from itertools import islice

        backbone = self._backbone
        layers = islice(backbone.layers, backbone.start_layer, backbone.end_layer)
        return build_reduce_plan(list(layers), self._moe_block_cls)

    def note_step(self, num_tokens: int, sharded: bool) -> None:
        """Step counters; logs at 1, 2, 4, 8 ... SP steps (the box proof line)."""
        if sharded:
            self.sp_steps += 1
            self.min_sp_tokens = (
                num_tokens
                if self.sp_steps == 1
                else min(self.min_sp_tokens, num_tokens)
            )
            if self.sp_steps & (self.sp_steps - 1) == 0:
                logger.info(
                    "%s step: SP layout M=%d | sp_steps=%d min_sp_M=%d | "
                    "replicated_steps=%d max_replicated_M=%d | threshold=%d",
                    LOG_TAG,
                    num_tokens,
                    self.sp_steps,
                    self.min_sp_tokens,
                    self.replicated_steps,
                    self.max_replicated_tokens,
                    self.threshold,
                )
        else:
            self.replicated_steps += 1
            if num_tokens > self.max_replicated_tokens:
                self.max_replicated_tokens = num_tokens


def build(
    lm: nn.Module, vllm_config: Any, prefix: str, moe_block_cls: type
) -> Qwen4HCSPPrefillForward | None:
    """Build the SP entry for ``lm`` (a Qwen4ExpForCausalLM), None when off."""
    threshold = resolve_threshold(vllm_config)
    if threshold is None:
        return None
    pp_size = int(vllm_config.parallel_config.pipeline_parallel_size)
    pp_shard_in = False
    pp_gather_out = False
    if pp_size > 1:
        from vllm.distributed import get_pp_group

        pp = get_pp_group()
        pp_shard_in = not pp.is_first_rank
        pp_gather_out = not pp.is_last_rank
    from vllm.compilation.backends import set_model_tag

    with set_model_tag(MODEL_TAG):
        entry = Qwen4HCSPPrefillForward(
            vllm_config=vllm_config,
            prefix=f"{prefix}.{MODEL_TAG}" if prefix else MODEL_TAG,
            backbone=lm.model,
            threshold=threshold,
            moe_block_cls=moe_block_cls,
            pp_shard_in=pp_shard_in,
            pp_gather_out=pp_gather_out,
        )
    # Refuses an uncovered layer (dense, Mega-MoE) at boot, not mid-serve.
    plan = entry.reduce_plan()
    pp_note = (
        f", PP={pp_size} with {ENV_PP}=1: this stage splits its input={pp_shard_in}, "
        f"gathers its output={pp_gather_out}"
        if pp_size > 1
        else ""
    )
    logger.info(
        "%s on: %s=1, SP layout on steps of >= %d tokens (TP=%d%s; pure "
        "decode/verify steps max %d tokens, capture max %s); every smaller step "
        "runs the replicated module unchanged; decode/verify rows batched into "
        "a step of >= %d tokens take the SP layout with it; %d switched fields",
        LOG_TAG,
        ENV_SWITCH,
        threshold,
        vllm_config.parallel_config.tensor_parallel_size,
        pp_note,
        max_decode_step_tokens(vllm_config),
        getattr(vllm_config.compilation_config, "max_cudagraph_capture_size", None),
        threshold,
        len(plan),
    )
    # Here and not in the profile, so a wrong size fails before the weights load.
    entry.decode_tune_tokens = decode_tune_tokens(vllm_config, threshold - 1)
    return entry


def find_entry(model: nn.Module) -> Qwen4HCSPPrefillForward | None:
    """The SP entry of a runner's model (CausalLM or the VL wrapper), or None."""
    entry = getattr(model, "hcsp_prefill", None)
    if entry is None:
        entry = getattr(getattr(model, "language_model", None), "hcsp_prefill", None)
    return entry


def replicated_profile_tokens(model: nn.Module, max_num_tokens: int) -> int | None:
    """Token count of the extra replicated KV-profile step, None when off.

    The profile's main dummy step has ``max_num_tokens`` tokens and takes the SP
    entry. The largest step the replicated module can run is one token below
    the threshold, and it holds the full-M HC state the SP step only holds a
    shard of, so it is profiled too.
    """
    entry = find_entry(model)
    if entry is None:
        return None
    return min(entry.threshold - 1, max_num_tokens)


def profile_replicated_step(runner: Any, randomize_inputs: bool) -> int | None:
    """Run the replicated-layout dummy step of the KV profile (see the module).

    Called by the runner's ``profile_run`` before its main dummy step, so the
    larger SP step's outputs are not alive during this one. With
    ``MERLIN_QWEN4_HCSP_DECODE_TUNE=1`` a decode-sized step runs first. Returns
    the profile step's token count, None when the switch is off (a no-op).
    """
    entry = find_entry(runner.model)
    n = replicated_profile_tokens(runner.model, runner.max_num_tokens)
    if entry is None or n is None:
        if decode_tune_requested():
            stand_down(
                logger,
                ENV_DECODE_TUNE,
                "this start splits no prompt step",
                "start-up without a decode-sized step",
            )
        return None
    sizes = [n]
    if entry.decode_tune_tokens is not None:
        sizes.insert(0, entry.decode_tune_tokens)
        logger.info(
            "%s decode-tune: %s=1, start-up runs a step of %d tokens before the "
            "one of %d, so kernels compiled now are tuned at a decode size",
            LOG_TAG,
            ENV_DECODE_TUNE,
            *sizes,
        )
    for tokens in sizes:
        hidden_states, sample_hidden_states = runner._dummy_run(
            tokens,
            skip_attn=True,
            skip_eplb=True,
            is_profile=True,
            randomize_inputs=randomize_inputs,
        )
        del hidden_states, sample_hidden_states
        torch.accelerator.synchronize()
    return n


def forward_backbone(
    lm: nn.Module, num_tokens: int, *args: Any, **kwargs: Any
) -> Any:
    """Run one step: the replicated backbone, or the SP entry at >= threshold."""
    entry: Qwen4HCSPPrefillForward | None = getattr(lm, "hcsp_prefill", None)
    if entry is None:
        return lm.model(*args, **kwargs)
    if not should_shard_step(num_tokens, entry.threshold):
        entry.note_step(num_tokens, False)
        return lm.model(*args, **kwargs)
    entry.note_step(num_tokens, True)
    with sp_reduce_view(entry.reduce_plan()):
        return entry(*args, **kwargs)


__all__ = [
    "DYNAMIC_ARG_DIMS",
    "ENV_DECODE_TUNE",
    "ENV_DECODE_TUNE_TOKENS",
    "ENV_MIN_TOKENS",
    "ENV_PP",
    "ENV_SWITCH",
    "Qwen4HCSPPrefillForward",
    "build",
    "build_reduce_plan",
    "decode_tune_requested",
    "decode_tune_tokens",
    "find_entry",
    "forward_backbone",
    "gather_intermediate_outputs",
    "is_qwen4_exp_config",
    "max_decode_step_tokens",
    "moe_skip_final_all_reduce_under_sp",
    "pp_requested",
    "profile_replicated_step",
    "replicated_profile_tokens",
    "resolve_threshold",
    "shard_complete_rows",
    "shard_intermediate_hidden",
    "should_shard_step",
    "sp_reduce_view",
]
