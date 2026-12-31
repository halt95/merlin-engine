# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse target verify logits for official Qwen 4 at TP > 1.

MERLIN_QWEN4_SPARSE_VERIFY_LOGITS=1 (default off). The spec-verify sampler
normally all-gathers the full-vocab target logits (8 rows x 248,320 BF16 at
c1, ~175 us of NCCL ring LL over PCIe on 2x3090). Every request it serves here
either samples with top_k (k <= 64, exact Triton mask on) or is greedy, so
only the best k (or 1) logits of each row can survive the mask. Each rank
takes its shard's top-M logits (M = max(2 x the batch's largest k, 8)),
all-gathers the (id, value) pairs (a few hundred bytes) and scatters them into
a -inf full-vocab tensor of the same shape and dtype. The sampler, the exact
top-k/top-p mask and the rejection kernels then run unchanged.

Exactness. Let v_k and v_M be a shard row's k-th and M-th largest logits.
Every logit above v_M is in that shard's top-M, so when v_k > v_M every logit
>= v_k is present with its own value at its own index. The row's global top-k
(ties by lowest index, or tie-inclusive) lies inside the union of the shards'
logits >= their v_k, so the mask keeps the same set, with the same values, and
writes -inf everywhere else, as on the full tensor: processed logits, draws and
tokens are bitwise identical. A row with v_k == v_M (a tie group of > M - k
equal logits across the boundary) is counted on the device; the count is
logged every REPORT_EVERY calls, so a run whose count stays 0 was exact by
this argument alone. NaN logits are out of scope (as on the full path).

Collective safety: the decision uses only host state that is identical on
every TP rank (batch layout and sampling params), like try_vocab_parallel_sample.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down

logger = init_logger(__name__)

_INSTEAD = "spec verify gathers the full vocabulary"
_STAGE_ROW = (
    "a row has a logits stage (bias, penalties, bad words, "
    "script guard, thinking budget or custom processor)"
)

ENV = "MERLIN_QWEN4_SPARSE_VERIFY_LOGITS"
# Muse Glimmer: its own switch, named by the model class in ``sparse_verify_env``.
# The model scales and soft-caps its logits (``finish_logits``). Both are monotone, so the raw
# top-M is the finished top-M; the guard reads the finished values, where the cap adds ties.
# A greedy batch needs no guard: each shard finishes all its logits and sends the best one, of equal
# ones the lowest id, so the lowest id of the whole row's best is always there, as on the full path.
MUSE_ENV = "MERLIN_MUSE_SPARSE_VERIFY"
MAX_K = 64
MIN_M = 8
REPORT_EVERY = 4096

_STATE_ATTR = "_merlin_sparse_verify"


def candidate_count(k_max: int, local_vocab: int) -> int:
    """Pairs each rank contributes per row: twice the largest k, at least 8."""
    return min(max(2 * k_max, MIN_M), local_vocab)


class _State:
    def __init__(self, owner: Any, device: torch.device, env: str = ENV) -> None:
        self.env = env
        self.finish = owner.finish_logits if env == MUSE_ENV else None
        self.lp = owner.logits_processor
        self.lm_head = owner.lm_head
        self.guard = torch.zeros((), dtype=torch.int64, device=device)
        self.calls = 0
        self.announced = False
        # Refusal and skip reasons already logged (each once per runner).
        self.noted: set[str] = set()
        self._masked: torch.Tensor | None = None

    def masked_columns(self, token_ids: torch.Tensor | None, local_vocab: int) -> torch.Tensor | None:
        """This shard's columns of --masked-token-ids, looked up once."""
        if token_ids is None:
            return None
        if self._masked is None:
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed

            with gpu_sync_allowed():
                columns = token_ids - int(self.lm_head.shard_indices.org_vocab_start_index)
                self._masked = columns[(columns >= 0) & (columns < local_vocab)]
        return self._masked


# compute_logits methods known to be exactly ``logits_processor(lm_head, h)`` on
# the head owner, or a plain delegate to ``language_model.compute_logits``.
_OWNER_COMPUTE = frozenset({"Qwen4ExpForCausalLM.compute_logits"})
# finish_logits(logits_processor(lm_head, h))
_MUSE_COMPUTE = "MuseGlimmerForCausalLM.compute_logits"
_DELEGATE_COMPUTE = frozenset({"Qwen3VLForConditionalGeneration.compute_logits"})


def _compute_qualname(obj: Any) -> str:
    fn = getattr(type(obj), "compute_logits", None)
    return getattr(fn, "__qualname__", repr(fn))


def resolve_head_owner(model: Any) -> tuple[Any | None, str | None]:
    """(module holding logits_processor + lm_head, None) or (None, refusal reason).

    Official Qwen 4 is Qwen4MoeForConditionalGeneration, served by
    Qwen4ExpForConditionalGeneration: the head lives on ``model.language_model``
    (a Qwen4ExpForCausalLM) and the wrapper's compute_logits only delegates to it.
    """
    if model is None:
        return None, "no model on the runner"
    if _model_env(model) == MUSE_ENV:
        if _compute_qualname(model) != _MUSE_COMPUTE:
            return None, f"{type(model).__name__}.compute_logits is {_compute_qualname(model)}"
        return model, None
    module = type(model).__module__
    if not module.startswith("vllm.models.qwen4_exp."):
        return None, f"model {type(model).__name__} ({module}) is not official Qwen 4"
    owner = model
    if getattr(model, "logits_processor", None) is None:
        inner = getattr(model, "language_model", None)
        if inner is None:
            return None, f"{type(model).__name__} has no logits_processor or language_model"
        if _compute_qualname(model) not in _DELEGATE_COMPUTE:
            return None, (
                f"{type(model).__name__}.compute_logits is {_compute_qualname(model)}, "
                "not a plain language_model delegate"
            )
        owner = inner
    if not type(owner).__module__.startswith("vllm.models.qwen4_exp."):
        return None, f"head owner {type(owner).__name__} is not official Qwen 4"
    if _compute_qualname(owner) not in _OWNER_COMPUTE:
        return None, f"head owner compute_logits is {_compute_qualname(owner)}"
    return owner, None


def model_refusal(model: Any) -> tuple[Any | None, str | None]:
    """(head owner, None) when the model can take the sparse path, else (None, reason)."""
    owner, reason = resolve_head_owner(model)
    if owner is None:
        return None, reason
    lp = getattr(owner, "logits_processor", None)
    lm_head = getattr(owner, "lm_head", None)
    if lp is None or lm_head is None:
        return None, "head owner has no logits_processor or lm_head"
    if lp.logits_as_input:
        return None, "logits_processor.logits_as_input is set"
    if lp.soft_cap is not None:
        return None, f"logits soft cap {lp.soft_cap}"
    if lp.scale != 1.0:
        return None, f"logits scale {lp.scale}"
    if not lp.use_all_gather:
        return None, "platform gathers logits to rank 0 (use_all_gather False)"
    if getattr(lm_head, "tp_size", 1) <= 1:
        return None, f"lm_head tp_size {getattr(lm_head, 'tp_size', None)} (needs TP > 1)"
    if getattr(lm_head, "shard_indices", None) is None:
        return None, "lm_head has no shard_indices"
    return owner, None


def _model_env(model: Any) -> str:
    return getattr(type(model), "sparse_verify_env", ENV)


def _enabled(env: str = ENV) -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(env))


def _state(runner: Any) -> _State | None:
    state = getattr(runner, _STATE_ATTR, None)
    if state is None:
        model = getattr(runner, "model", None)
        env = _model_env(model)
        if not _enabled(env):
            state = False
        else:
            owner, reason = model_refusal(model)
            if owner is None:
                state = False
                stand_down(logger, env, reason, _INSTEAD)
            else:
                state = _State(owner, runner.device, env)
                logger.info(
                    "%s=1: spec verify exchanges top-M target logit pairs "
                    "instead of all-gathering the full vocabulary (head %s, "
                    "tp_size %d).",
                    env,
                    type(owner).__name__,
                    int(owner.lm_head.tp_size),
                )
        setattr(runner, _STATE_ATTR, state)
    return state or None


def _note(state: _State, reason: str, fixed: bool = False) -> None:
    if fixed:  # the server's set-up, not this batch: no step can take the path
        stand_down(logger, state.env, reason, _INSTEAD)
        return
    if reason not in state.noted:
        state.noted.add(reason)
        logger.info(
            "%s: full-vocab all-gather this step: %s (logged once per reason).",
            state.env,
            reason,
        )


def note_skip(runner: Any, branch: str) -> None:
    """Log once when the switch is on but a runner branch never reaches the hook."""
    state = _state(runner)
    if state is not None:
        _note(
            state,
            f"sampler branch {branch} skips the sparse hook",
            fixed=runner.batch_sharder is not None,
        )


def batch_k_max_reason(
    temperature: np.ndarray,
    top_k: np.ndarray,
    min_p: np.ndarray,
    stage_rows: np.ndarray,
    vocab_size: int,
    exact_mask: bool,
) -> tuple[int | None, str | None]:
    """(largest k the batch's mask can keep, None), or (None, refusal reason).

    All rows greedy: 1 (argmax). All rows sampled: their largest top_k, only
    with the exact sampled-verify mask (a mixed or greedy batch takes another
    top-k path) and k <= MAX_K. Rows with min_p in [0, 1] are allowed when the
    batch satisfies those rules: each shard's rank-1 max is inside top-M, so
    the min_p threshold is exact, -inf entries stay -inf, and min_p only cuts
    a suffix of the sorted top-k set. Rows a logits stage may rewrite are
    refused (their surviving set is not a function of the raw top-k).
    """
    if temperature.size == 0:
        return None, "no sampling rows"
    if np.any(stage_rows):
        return None, _STAGE_ROW
    if not np.all((min_p >= 0.0) & (min_p <= 1.0)):
        return None, "a row sets invalid min_p"
    if np.all(temperature == 0.0):
        return 1, None
    if np.any(temperature == 0.0):
        return None, "mixed greedy and sampled rows"
    if not exact_mask:
        return None, "sampled rows without the exact sampled-verify mask"
    if np.any(top_k >= vocab_size) or np.any(top_k < 1):
        return None, "a sampled row has no top_k"
    k_max = int(np.max(top_k))
    if k_max > MAX_K:
        return None, f"top_k {k_max} above {MAX_K}"
    return k_max, None


def batch_k_max(
    temperature: np.ndarray,
    top_k: np.ndarray,
    min_p: np.ndarray,
    stage_rows: np.ndarray,
    vocab_size: int,
    exact_mask: bool,
) -> int | None:
    """The largest k the batch's mask can keep, or None if a row may keep more."""
    return batch_k_max_reason(
        temperature, top_k, min_p, stage_rows, vocab_size, exact_mask
    )[0]


def _server_refusal(runner: Any) -> str | None:
    """A reason that holds for every step of this server, or None."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    sampler = runner.sampler
    rejection = runner.rejection_sampler
    checks = (
        (runner.batch_sharder is not None, "batch-sharded sampling"),
        (runner.vllm_config.lora_config is not None, "LoRA"),
        (type(sampler) is not Sampler, f"sampler {type(sampler).__name__}"),
        (sampler.compute_nans, "sampler NaN counting"),
        (sampler.return_sampling_mask, "sampler returns the sampling mask"),
        (sampler.trace_replay_state is not None, "trace replay"),
        (rejection is None, "no rejection sampler"),
    )
    for hit, reason in checks:
        if hit:
            return reason
    checks = (
        (type(rejection) is not RejectionSampler,
         f"rejection sampler {type(rejection).__name__}"),
        (rejection.watermark_key is not None, "watermark"),
        (rejection.residual_diag is not None, "residual diag"),
        (rejection.ink_coupled, "Inkling coupled verify"),
    )
    for hit, reason in checks:
        if hit:
            return reason
    return None


def _runner_refusal(runner: Any, input_batch: Any, grammar_output: Any) -> str | None:
    checks = (
        (grammar_output is not None, "grammar bitmask"),
        (input_batch.has_structured_output_reqs, "structured output request"),
        (input_batch.num_reqs == 0, "no requests on this step"),
        (input_batch.num_draft_tokens == 0, "no draft tokens (not a verify step)"),
    )
    for hit, reason in checks:
        if hit:
            return reason
    reason = _server_refusal(runner)
    if reason is not None:
        return reason
    sampler = runner.sampler
    indices = input_batch.idx_mapping_np
    if sampler.get_logprobs_dims(indices) is not None:
        return "logprobs requested"
    prompt = runner.prompt_logprobs_worker
    if prompt is not None and np.any(prompt.uses_prompt_logprobs[indices]):
        return "prompt logprobs requested"
    return None


def _eligible_k_max(
    runner: Any, input_batch: Any, grammar_output: Any
) -> tuple[int | None, str | None]:
    reason = _runner_refusal(runner, input_batch, grammar_output)
    if reason is not None:
        return None, reason
    sampler = runner.sampler
    indices = input_batch.idx_mapping_np
    states = sampler.sampling_states
    return batch_k_max_reason(
        states.temperature.np[indices],
        states.top_k.np[indices],
        states.min_p.np[indices],
        sampler.logits_stage_rows[indices],
        states.vocab_size,
        bool(runner.rejection_sampler._verify_mask_kwargs.get("sampled_verify", False)),
    )


def sparse_logits_from_local(
    local: torch.Tensor,
    k_max: int,
    vocab_start: int,
    num_pad: int,
    org_vocab_size: int,
    guard: torch.Tensor,
    all_gather: Any,
    tp_size: int,
    topk: Any,
    finish: Any = None,
    masked: torch.Tensor | None = None,
) -> torch.Tensor:
    """Full-vocab logits holding each shard's top-M values, -inf elsewhere.

    ``local`` is this rank's [rows, local_vocab] head output, exactly the slice
    the full all-gather would contribute. ``all_gather(t)`` gathers along dim 0.
    ``finish`` is a monotone elementwise function of the logits, applied to the kept ones. With k_max 1
    it is applied to all of ``local``, because it can make any number of them equal.
    ``masked`` are columns of ``local`` the runner masks in the full logits later: masked here first,
    they take no candidate's place and don't hide a tie from the guard.
    """
    greedy = finish is not None and k_max == 1
    if greedy:
        local = finish(local)  # before the masks: it would make -inf finite
    if num_pad > 0:
        local[..., -num_pad:] = -float("inf")
    if masked is not None and masked.numel():
        local.index_fill_(-1, masked, -float("inf"))
    rows, local_vocab = local.shape
    if greedy:
        m = 1
        vals, ids = local.max(dim=-1, keepdim=True)  # of equal values the first, as torch documents
    else:
        m = candidate_count(k_max, local_vocab)
        vals, ids = topk(local, m)  # values sorted descending
        if finish is not None:
            # A shard with fewer than m real tokens also returns padding, which stays -inf.
            vals = torch.where(vals == -float("inf"), vals, finish(vals))
        if m > k_max:
            guard.add_(vals[:, k_max - 1].eq(vals[:, m - 1]).sum())
        else:
            guard.add_(rows)
    packed = torch.empty((rows, 2 * m), dtype=torch.int32, device=local.device)
    packed[:, :m].copy_(ids)
    if vocab_start:
        packed[:, :m].add_(vocab_start)
    if local.dtype.itemsize == 2:
        packed[:, m:].copy_(vals.view(torch.int16))
    elif local.dtype.itemsize == 4:
        packed[:, m:].copy_(vals.view(torch.int32))
    else:
        raise ValueError(f"unsupported logits dtype {local.dtype}")
    gathered = all_gather(packed).view(tp_size, rows, 2 * m).transpose(0, 1)
    all_ids = gathered[..., :m].reshape(rows, tp_size * m).long()
    bits = gathered[..., m:].reshape(rows, tp_size * m)
    if local.dtype.itemsize == 2:
        all_vals = bits.to(torch.int16).view(local.dtype)
    else:
        all_vals = bits.contiguous().view(local.dtype)
    # A last shard with fewer than m real tokens sends padding columns, whose ids lie behind the vocabulary.
    width = org_vocab_size
    if org_vocab_size - (tp_size - 1) * local_vocab < m:
        width = tp_size * local_vocab
    out = torch.full(
        (rows, width), -float("inf"), dtype=local.dtype, device=local.device
    )
    out.scatter_(1, all_ids, all_vals)
    return out[:, :org_vocab_size]


def _holds_every_step(runner: Any, reason: str | None) -> bool:
    if reason == _STAGE_ROW:  # the server-wide guard puts a stage on every row
        from vllm.merlin.script_guard import parse_env_script_guard

        return parse_env_script_guard() is not None
    return reason is not None and reason == _server_refusal(runner)


def prebuild_topk(runner: Any) -> None:
    """Last stage, at the end of the model load: build or load FlashInfer's top-k module.

    Flash-Next uses this module only in the sparse verify. Left to its first call, it was built
    inside a warm-up step (204 s on two RTX 3090) while the first stage waited for that step, and
    the PLE worker ends the start after 120 s (MERLIN_QWEN4_PLE_GPU_READY). The load is the last
    point where no rank is ahead: the engine sends the warm-up only once every rank has loaded.
    In ``kernel_warmup`` the first stage would already go on to the steps.
    """
    setattr(runner, _STATE_ATTR, None)  # a second load brings a new head
    state = _state(runner)
    if state is None or state.env != ENV:
        return
    if _server_refusal(runner) is not None or _holds_every_step(runner, _STAGE_ROW):
        return  # no step of this server takes the sparse path

    from vllm.model_executor.layers.logits_processor import _topk

    weight = state.lm_head.weight
    local_vocab = int(weight.shape[0])
    logger.info(
        "%s: building or loading FlashInfer's top-k module before the warm-up. The first time "
        "this is a compile on the CPU and can take several minutes; later starts load it.",
        state.env,
    )
    with torch.inference_mode():
        row = torch.zeros((1, local_vocab), dtype=weight.dtype, device=runner.device)
        _topk(row, candidate_count(1, local_vocab))


def prebuild_sampling(runner: Any) -> None:
    """Last stage, at the end of the model load: build or load FlashInfer's sampling module.

    With MERLIN_QWEN4_PLE_GPU_READY the PLE worker ends the start after 120 s. The first user of
    this module is warm-up step 1 (the sampled prefill), where the first build (90 s on our box,
    longer on a slower CPU or beside another build) stands inside a step. Same reason for the load
    as for the top-k module above. ``flashinfer_sample`` is the sampler's own call; all its forms
    (top-k, top-p, both) are in the one module.
    """
    from vllm.v1.ple_offload.connector import gpu_ready_requested

    if not gpu_ready_requested(runner.vllm_config):
        return
    sampler = runner.sampler
    if not getattr(sampler, "use_flashinfer", False):
        return  # this server samples without FlashInfer

    from vllm.v1.sample.ops.topk_topp_sampler import flashinfer_sample

    logger.info(
        "MERLIN_QWEN4_PLE_GPU_READY: building or loading FlashInfer's sampling module before the "
        "warm-up. The first time this is a compile on the CPU and can take several minutes; later "
        "starts load it."
    )
    with torch.inference_mode():
        # The dtypes of a sampled step: FP32 processed logits, INT32 top_k, FP32 top_p.
        logits = torch.zeros(
            (1, sampler.sampling_states.vocab_size), dtype=torch.float32, device=runner.device
        )
        k = torch.full((1,), 50, dtype=torch.int32, device=runner.device)
        p = torch.full((1,), 0.9, dtype=torch.float32, device=runner.device)
        flashinfer_sample(logits, k, p)


def prebuild_jit(runner: Any) -> None:
    """The model runner's one call: every FlashInfer module that must not be built in a step."""
    prebuild_topk(runner)
    prebuild_sampling(runner)


def maybe_sparse_verify_logits(
    runner: Any,
    sample_hidden_states: torch.Tensor,
    input_batch: Any,
    grammar_output: Any,
) -> torch.Tensor | None:
    """Sparse full-vocab target logits for this verify batch, or None (no GPU work)."""
    state = _state(runner)
    if state is None:
        return None
    k_max, reason = _eligible_k_max(runner, input_batch, grammar_output)
    if k_max is None:
        _note(state, reason or "refused", fixed=_holds_every_step(runner, reason))
        return None

    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.model_executor.layers.logits_processor import _topk

    lp, lm_head = state.lp, state.lm_head
    local = lp._apply_head(lm_head, sample_hidden_states, None)
    masked = state.masked_columns(getattr(runner, "masked_token_ids", None), local.shape[-1])
    out = sparse_logits_from_local(
        local,
        k_max,
        int(lm_head.shard_indices.org_vocab_start_index),
        int(lm_head.shard_indices.num_org_vocab_padding),
        int(lp.org_vocab_size),
        state.guard,
        lambda t: tensor_model_parallel_all_gather(t, dim=0),
        int(lm_head.tp_size),
        _topk,
        state.finish,
        masked,
    )
    state.calls += 1
    if not state.announced:
        state.announced = True
        logger.info("%s: first sparse verify call (k_max=%d).", state.env, k_max)
    if state.calls % REPORT_EVERY == 0:
        logger.info(
            "%s: %d sparse verify calls, %d rows outside the exactness proof "
            "(tie group across the top-M boundary; exact by top-k tie order).",
            state.env,
            state.calls,
            int(state.guard.item()),
        )
    return out
