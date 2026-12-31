# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Draft-only TP2xPP2 vocabulary exchange, from the earlier four-card prototype.

Stage 0 holds one quarter head per card (303.1 MiB on Flash-Next,
384 MiB on NemoChonk). Target projection, sampling and rejection stay on
the last stage. NemoChonk exchanges full FP32 rows by request owner.
Both stages use the same scheduler-derived exchange plan.
Default off: no extra weight, buffers or communicator are constructed.
"""

from __future__ import annotations

import json
import os

import torch

from vllm.logger import init_logger
from vllm.merlin.four_card_draft_head_plan import (
    KNOB,
    SPLIT_CAP,
    TOPK_DET_MAX_ROWS,
    TOPK_SPLIT_CAP,
    StepPlan,
    TopKStepPlan,
    VocabSplit,
    check_ladder,
    check_request_ladder,
    plan_step,
    plan_topk_step,
    vocab_split,
)

logger = init_logger(__name__)

# 1 = the MTP head uses the PP group's communicator; default 0.
PP_COMM_KNOB = "MERLIN_FOUR_CARD_HEAD_PP_COMM"

# Rank of each stage inside the pair communicator.
STAGE0 = 0
LAST = 1


def is_enabled() -> bool:
    import vllm.envs as envs

    return bool(envs.VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD)


def draft_decodes_follow_prefill(vllm_config) -> bool:
    """Whether the one-token draft decodes take the draft prefill's request
    counts (``decode_cudagraph_capture_request_sizes``) rather than vLLM
    0.35's request grid up to ``max_num_seqs`` (VllmConfig.
    get_draft_decode_cudagraph_request_sizes).

    With the head on under MTP, every pass of a step must pad to the same
    split-ladder rows. 0.35's grid holds every count up to 6 (5 included),
    while the row's prefill graphs hold its own list (no 5 on fn-quad-3090),
    so the decodes follow the prefill: the same draft graphs as 3.0.2.5."""
    spec = getattr(vllm_config, "speculative_config", None)
    return (
        spec is not None and getattr(spec, "method", None) == "mtp" and is_enabled()
    )


def draft_graph_requests(vllm_config) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Request counts of the FULL draft prefill and draft decode graphs that
    the MTP drafter's graph managers capture (target_dependent_ar and
    autoregressive speculators), from the resolved config; None before the
    0.35 capture sizes are resolved."""
    cc = vllm_config.compilation_config
    sizes = getattr(cc, "decode_cudagraph_capture_request_sizes", None)
    if sizes is None:
        return None
    from vllm.config.compilation import (
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )
    from vllm.merlin.qwen4_suffix_draft import decode_graph_max_reqs

    max_reqs = vllm_config.scheduler_config.max_num_seqs
    max_tokens = decode_cudagraph_capture_max_tokens(cc)
    query_lens = vllm_config.get_decode_cudagraph_query_lens(
        vllm_config.speculative_config.num_speculative_tokens + 1
    )
    prefill = decode_cudagraph_capture_shapes(
        sizes,
        {
            q: decode_graph_max_reqs(vllm_config, q, min(m, max_reqs))
            for q, m in query_lens.items()
        },
        max_tokens,
    )
    decode = decode_cudagraph_capture_shapes(
        vllm_config.get_draft_decode_cudagraph_request_sizes(),
        {1: max_reqs},
        max_tokens,
    )
    return tuple(n for n, _ in prefill), tuple(n for n, _ in decode)


def _dflash_topk_config(spec) -> tuple[tuple[int, ...], int] | None:
    """Return ``(pass_multipliers, top_k)`` for supported DFlash top-k modes."""
    if spec is None or getattr(spec, "method", None) != "dflash":
        return None
    draft_mc = getattr(spec, "draft_model_config", None)
    hf_cfg = getattr(draft_mc, "hf_config", None)
    dc = getattr(hf_cfg, "dflash_config", None) or {}
    if "selector_top_k" not in dc:
        return None
    top_k = int(dc["selector_top_k"])
    num_spec = int(getattr(spec, "num_speculative_tokens", 0) or 0)
    if top_k <= 0 or num_spec <= 0:
        return None
    return (num_spec,), top_k


def _pack_topk(values: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Losslessly pack BF16 logits and int32/int64 token IDs into int64."""
    v_u16 = values.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return (v_u16 << 32) | (ids.to(torch.int64) & 0xFFFFFFFF)


def _unpack_topk(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack BF16 logits and global token IDs from ``_pack_topk``."""
    vals = ((packed >> 32) & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    ids = (packed & 0xFFFFFFFF).to(torch.int64)
    return vals, ids


def _project_quarter(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project hidden states against one 1/4-vocabulary shard in pure BF16."""
    if hidden.shape[0] <= TOPK_DET_MAX_ROWS:
        from vllm.merlin.draft_head_gemm import det_linear

        return det_linear(hidden, weight)
    return torch.nn.functional.linear(hidden, weight)


def _is_ml5(config) -> bool:
    hf = getattr(getattr(config, "model_config", None), "hf_config", None)
    return any(
        arch in ("MistralLarge5ForCausalLM", "MistralLarge5ForConditionalGeneration")
        for arch in (getattr(hf, "architectures", None) or ())
    )


def check_config(vllm_config) -> tuple[int, ...]:
    """Config-only refusals, identical on every rank. Returns the ladder."""
    from vllm.config.compilation import CUDAGraphMode

    pc = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    mc = vllm_config.model_config
    topk_cfg = _dflash_topk_config(spec)
    reasons = []
    if pc.tensor_parallel_size != 2:
        reasons.append("tensor parallel 2")
    if getattr(vllm_config, "lora_config", None) is not None:
        reasons.append("no LoRA head adapters")
    # No reduced-draft-vocab path exists in this tree (it is never a lever),
    # so the draft head always sees the full vocabulary.
    if pc.pipeline_parallel_size != 2:
        reasons.append(f"pipeline parallel 2 (got {pc.pipeline_parallel_size})")
    if pc.data_parallel_size != 1:
        reasons.append(f"data parallel 1 (got {pc.data_parallel_size})")
    ml5 = _is_ml5(vllm_config)
    allowed_dcp = (1, 2) if ml5 else (1,)
    if (
        pc.prefill_context_parallel_size != 1
        or pc.decode_context_parallel_size not in allowed_dcp
    ):
        reasons.append("PCP1 with DCP1 or DCP2" if ml5 else "no context parallelism")
    if getattr(pc, "enable_dbo", False):
        reasons.append("no dual-batch overlap")
    if topk_cfg is None and (spec is None or spec.method != "mtp"):
        reasons.append("the MTP or DFlash2 top-k drafter")
    else:
        if spec.rejection_sample_method not in ("standard", "block"):
            reasons.append("exact rejection sampling (no synthetic acceptance)")
        if spec.uses_dynamic_speculative_decoding() and not ml5:
            reasons.append("fixed K (no dynamic speculative schedule)")
        if spec.use_local_argmax_reduction:
            reasons.append("use_local_argmax_reduction off")
        if spec.draft_lm_head_quant is not None or (
            getattr(spec, "draft_lm_head_quantization", None) is not None
        ):
            reasons.append("an unquantized draft head")
    if ml5:
        from vllm.merlin import draft_head_gemm

        if draft_head_gemm.is_enabled():
            reasons.append("VLLM_MERLIN_DRAFT_HEAD_KERNEL off for FP32 logits")
        if mc.dtype != torch.bfloat16 or mc.head_dtype != torch.float32:
            reasons.append("BF16 weights with FP32 logits")
        if not pc.enable_batch_sharded_sampling:
            reasons.append("--enable-batch-sharded-sampling")
        if (
            spec is None
            or spec.method != "mtp"
            or spec.draft_sample_method != "probabilistic"
            or spec.enable_adaptive_verification
            or getattr(vllm_config, "watermark_config", None) is not None
        ):
            reasons.append("probabilistic MTP without watermark or acceptance estimator")
    elif mc.head_dtype != mc.dtype or mc.dtype != torch.bfloat16:
        reasons.append("a BF16 head in the model dtype")
    vocab = mc.get_vocab_size()
    # The head pads its vocabulary to a multiple of 64 rows; an unpadded
    # vocabulary keeps padding rows out of the stage-0 copy.
    if vocab % 64:
        reasons.append(f"an unpadded vocabulary (got {vocab})")
    if topk_cfg is not None and vocab >= (1 << 31):
        reasons.append(f"vocab_size < 2^31 for packed top-k ids (got {vocab})")
    if topk_cfg is None and not ml5:
        from vllm.merlin import draft_head_gemm

        if not draft_head_gemm.is_enabled():
            reasons.append(
                f"{draft_head_gemm.KNOB}=1 (cuBLAS picks a different kernel and split "
                "of K for half the head rows, so only the deterministic draft-head "
                "kernel gives the split the same draft logits as one card)"
            )
    cg_mode = vllm_config.compilation_config.cudagraph_mode
    if cg_mode is not None and cg_mode.mixed_mode() == CUDAGraphMode.FULL:
        reasons.append("no FULL graphs for mixed batches")
    if reasons:
        raise ValueError(f"{KNOB}=1 needs " + "; ".join(reasons) + ".")
    vocab_split(vocab, pc.tensor_parallel_size, 0)
    if topk_cfg is not None:
        return ()
    if ml5:
        # Both PP stages consume the scheduled K for this step, including
        # dynamic K. Only the head runs outside a FULL body graph.
        return tuple(range(1, SPLIT_CAP + 1))
    return graph_ladder(vllm_config)


def graph_ladder(vllm_config) -> tuple[int, ...]:
    """The MTP split ladder of the resolved CUDA graph sizes, or ValueError.

    vLLM 0.35: ``cudagraph_capture_sizes`` is the union of every graph's
    tokens (the one-token draft decode requests among them), so the draft
    graphs are read from the request lists the draft managers capture."""
    spec = vllm_config.speculative_config
    max_num_seqs = vllm_config.scheduler_config.max_num_seqs
    graphs = draft_graph_requests(vllm_config)
    if graphs is not None:
        return check_request_ladder(*graphs, max_num_seqs)
    sizes = vllm_config.compilation_config.cudagraph_capture_sizes or []
    return check_ladder(sizes, spec.num_speculative_tokens, max_num_seqs)


def _capturing() -> bool:
    """True inside a CUDA graph capture on the current stream."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _gpu_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    free, _ = torch.accelerator.get_memory_info(device)
    return free / (1 << 20)


class FourCardDraftHead:
    """Per-rank state; built on every rank of the TP2xPP2 engine when on."""

    serving_num_reqs: int | None = None
    # True: FULL draft graphs end before the head (vllm.merlin.draft_body_graph).
    body_graph: bool = False
    # Class defaults keep every construction
    # path (including object.__new__ in tests) on the MTP split head; only
    # __init__ with a DFlash2 selector_top_k config turns top-k mode on.
    topk_mode: bool = False
    pass_multipliers: tuple[int, ...] = ()
    top_k: int = 0
    peer_topk_packed: torch.Tensor | None = None
    stage0_topk_packed: torch.Tensor | None = None
    serving_topk_plan: TopKStepPlan | None = None
    _topk_pass_idx: int = 0

    def __init__(self, vllm_config, device: torch.device):
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        self.ladder = check_config(vllm_config)
        topk_cfg = _dflash_topk_config(vllm_config.speculative_config)
        self.topk_mode = topk_cfg is not None
        self.device = device
        mc = vllm_config.model_config
        self.vocab_size = mc.get_vocab_size()
        self.hidden_size = mc.get_hidden_size()
        self.dtype = mc.dtype
        tp = get_tp_group()
        self.split: VocabSplit = vocab_split(
            self.vocab_size, tp.world_size, tp.rank_in_group
        )
        pp = get_pp_group()
        self.is_last = pp.is_last_rank
        self.vllm_config = vllm_config

        free_before = _gpu_mib(device)
        self.comm = self._pair_comm(pp, device)
        if self.comm.disabled:
            raise RuntimeError(f"{KNOB}: pair NCCL communicator is unavailable.")
        self.stream = None if self.is_last else torch.cuda.Stream(device)

        if topk_cfg is not None:
            self.pass_multipliers, self.top_k = topk_cfg
            cap = TOPK_SPLIT_CAP * max(self.pass_multipliers)
            self.hidden_buf = torch.zeros(
                cap, self.hidden_size, dtype=self.dtype, device=device
            )
            self.peer_logits = None
            self.peer_topk_packed = (
                torch.zeros(cap, self.top_k, dtype=torch.int64, device=device)
                if self.is_last
                else None
            )
            self.stage0_topk_packed = (
                None
                if self.is_last
                else torch.zeros(cap, self.top_k, dtype=torch.int64, device=device)
            )
        else:
            self.pass_multipliers = ()
            self.top_k = 0
            cap = SPLIT_CAP
            self.hidden_buf = torch.zeros(
                cap, self.hidden_size, dtype=self.dtype, device=device
            )
            self.peer_logits = (
                torch.zeros(
                    cap, self.split.quarter, dtype=mc.head_dtype, device=device
                )
                if self.is_last
                else None
            )
            self.peer_topk_packed = None
            self.stage0_topk_packed = None
        self._warm()
        torch.accelerator.synchronize(device)
        self.comm_mib = free_before - _gpu_mib(device)
        logger.info(
            "%s: pair communicator and buffers on %s took %.1f MiB "
            "(stage %s; %s, cap %d requests)",
            KNOB,
            device,
            self.comm_mib,
            "last" if self.is_last else "0",
            f"top-k={self.top_k} passes={self.pass_multipliers}"
            if self.topk_mode
            else f"split ladder {self.ladder}",
            TOPK_SPLIT_CAP if self.topk_mode else SPLIT_CAP,
        )
        self.weight: torch.Tensor | None = None
        # Last stage: the plan of the step being proposed (None = no exchange).
        self.serving_plan: StepPlan | None = None
        self.serving_num_reqs: int | None = None
        self.serving_topk_plan: TopKStepPlan | None = None
        self._topk_pass_idx: int = 0

    def _pair_comm(self, pp, device: torch.device):
        """The NCCL communicator of this rank's PP pair (ranks STAGE0, LAST).

        With ``MERLIN_FOUR_CARD_HEAD_PP_COMM=1`` the MTP head runs on the PyNccl
        communicator the PP group already holds over the same two ranks in the
        same order, instead of building a second one. Hidden states and the
        token relay go through torch's own groups, so the head is its only user
        and the order of sends on both stages is the head's own. The DFlash2
        top-k head keeps its second one.
        """
        import vllm.envs as envs

        if envs.MERLIN_FOUR_CARD_HEAD_PP_COMM:
            own = getattr(pp.device_communicator, "pynccl_comm", None)
            if own is None or own.disabled or self.topk_mode:
                logger.warning(
                    "%s=1 has no effect: %s. The draft head builds its own "
                    "communicator.",
                    PP_COMM_KNOB,
                    "the DFlash2 top-k head is not covered"
                    if self.topk_mode
                    else "the PP group has no usable NCCL communicator",
                )
            elif own.world_size != 2 or own.rank != (LAST if self.is_last else STAGE0):
                raise RuntimeError(
                    f"{PP_COMM_KNOB}=1: the split head needs the two-rank PP pair."
                )
            else:
                logger.info(
                    "%s=1: the draft head runs on the PP group's communicator; "
                    "no second one is created.",
                    PP_COMM_KNOB,
                )
                return own

        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        # Collective over the world, as make_sibling_device_group: every rank
        # creates every pair's group and keeps its own. PyNccl needs a CPU
        # group for its unique-id exchange.
        cpu_group = None
        for ranks in pp.group_ranks:
            group = torch.distributed.new_group(ranks, backend="gloo")
            if pp.rank in ranks:
                cpu_group = group
        assert cpu_group is not None
        return PyNcclCommunicator(cpu_group, device=device)

    def _warm(self) -> None:
        """Allocate NCCL peer buffers before the memory profile."""
        probe = torch.zeros(1, dtype=self.dtype, device=self.device)
        if self.is_last:
            self.comm.send(probe, STAGE0)
            self.comm.recv(probe, STAGE0)
        else:
            self.comm.recv(probe, LAST)
            self.comm.send(probe, LAST)

    def _warm_topk_kernels(self, weight: torch.Tensor) -> None:
        """Pre-compile Triton/top-k kernels used in top-k mode before serving."""
        if not self.topk_mode or self.device.type != "cuda":
            return
        from vllm.merlin.draft_head_gemm import det_linear
        from vllm.model_executor.layers.logits_processor import _topk

        cap = self.hidden_buf.shape[0]
        with torch.inference_mode():
            for m in (1, 2, 17):
                if m > cap:
                    continue
                logits = det_linear(self.hidden_buf[:m], weight)
                vals, ids = _topk(logits, self.top_k)
                _pack_topk(vals, ids)
        torch.accelerator.synchronize(self.device)

    # ----- load ---------------------------------------------------------

    def load_stage0_slice(self, load_dummy: bool) -> None:
        """Stage 0: copy the peer rows of the target head from the checkpoint."""
        assert not self.is_last
        s = self.split
        before = _gpu_mib(self.device)
        if load_dummy:
            weight = torch.zeros(
                s.quarter, self.hidden_size, dtype=self.dtype, device=self.device
            )
        else:
            rows = _read_head_rows(
                self.vllm_config.model_config.model,
                s.peer_global_start,
                s.peer_global_end,
            )
            if tuple(rows.shape) != (s.quarter, self.hidden_size):
                raise ValueError(
                    f"{KNOB}=1: checkpoint head rows have shape {tuple(rows.shape)}, "
                    f"expected {(s.quarter, self.hidden_size)}."
                )
            weight = rows.to(device=self.device, dtype=self.dtype).contiguous()
        if weight.is_cuda:
            from vllm.merlin.draft_head_gemm import unsupported_reason

            reason = unsupported_reason(weight)
            if reason is not None:
                raise ValueError(f"{KNOB}=1: the draft-head kernel needs {reason}.")
        self.weight = weight
        logger.info(
            "%s: stage-0 head rows [%d, %d) on %s: %.1f MiB",
            KNOB,
            s.peer_global_start,
            s.peer_global_end,
            self.device,
            before - _gpu_mib(self.device),
        )

    def verify_pair(
        self,
        lm_head: torch.nn.Module | None,
        logits_processor: torch.nn.Module | None,
        load_dummy: bool,
    ) -> None:
        """Check both stages' fingerprints of the copied BF16 rows at load."""
        if self.is_last:
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                UnquantizedEmbeddingMethod,
            )

            assert lm_head is not None and logits_processor is not None
            lp = logits_processor
            if lp.logits_as_input or lp.soft_cap is not None or lp.scale != 1.0:
                raise ValueError(
                    f"{KNOB}=1 needs plain draft logits (no soft cap, no scale)."
                )
            from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
                Qwen4ExpLowLatencyEmbeddingMethod,
            )

            w = lm_head.weight
            # MERLIN_SM86_SKINNY_GEMM swaps the shared Qwen4 target head (the
            # DFlash2 drafter's lm_head) to the low-latency method: the same
            # BF16 weight, only the target-logits GEMM differs. The draft top-k
            # below reads lm_head.weight directly, so it is unaffected.
            if type(lm_head.quant_method) not in (
                UnquantizedEmbeddingMethod,
                Qwen4ExpLowLatencyEmbeddingMethod,
            ):
                raise ValueError(
                    f"{KNOB}=1 needs the plain BF16 head method, got "
                    f"{type(lm_head.quant_method).__name__}."
                )
            if lm_head.shard_indices.num_org_vocab_padding or (
                w.shape[0] != self.split.per_partition
            ):
                raise ValueError(
                    f"{KNOB}=1: last-stage head shard has {w.shape[0]} rows "
                    f"(padding {lm_head.shard_indices.num_org_vocab_padding}), "
                    f"expected {self.split.per_partition} unpadded."
                )
            mine = _fingerprint(w[self.split.quarter :])
            theirs = torch.empty_like(mine)
            self.comm.recv(theirs, STAGE0)
        else:
            assert self.weight is not None
            mine = _fingerprint(self.weight)
            self.comm.send(mine, LAST)
            if self.device.type == "cuda":
                # The side stream first reads the copy in a later step; make
                # the load visible to every stream now.
                torch.accelerator.synchronize(self.device)
            return
        if self.device.type == "cuda":
            torch.accelerator.synchronize(self.device)
        if not load_dummy and not torch.equal(mine, theirs):
            raise ValueError(
                f"{KNOB}=1: the stage-0 head copy differs from the last stage's "
                "rows; refusing to serve."
            )

    # ----- stage 0 ------------------------------------------------------

    def post_stage0(self, num_reqs: int, num_spec_tokens: int) -> None:
        """Stage 0, once per step: queue the plan's round trips."""
        if self.topk_mode:
            topk_plan = plan_topk_step(
                num_reqs, num_spec_tokens, self.pass_multipliers
            )
            if topk_plan is None:
                return
            assert (
                self.stream is not None
                and self.weight is not None
                and self.stage0_topk_packed is not None
            )
            from vllm.model_executor.layers.logits_processor import _topk

            caller = torch.cuda.current_stream()
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                for rows in topk_plan.pass_rows:
                    hidden = self.hidden_buf[:rows]
                    self.comm.recv(hidden, LAST, stream=self.stream)
                    logits = _project_quarter(hidden, self.weight)
                    vals, ids = _topk(logits, self.top_k)
                    ids = ids.to(torch.int64) + self.split.peer_global_start
                    packed = self.stage0_topk_packed[:rows]
                    packed.copy_(_pack_topk(vals, ids))
                    self.comm.send(packed, LAST, stream=self.stream)
            caller.wait_stream(self.stream)
            return

        plan = plan_step(num_reqs, num_spec_tokens, self.ladder)
        if plan is None:
            return
        assert self.stream is not None and self.weight is not None
        from vllm.merlin.draft_head_gemm import det_linear

        hidden = self.hidden_buf[: plan.rows]
        # The caller has received sampled tokens/counts, but has not queued
        # the draft-token receive yet. Finish every head round trip before
        # that receive: PP1 cannot broadcast drafts until these complete.
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            for _ in range(plan.passes):
                self.comm.recv(hidden, LAST, stream=self.stream)
                logits = det_linear(hidden, self.weight)
                self.comm.send(logits, LAST, stream=self.stream)
        caller.wait_stream(self.stream)

    # ----- last stage ---------------------------------------------------

    def begin_step(
        self, num_reqs: int, num_spec_tokens: int, real_step: bool
    ) -> StepPlan | None:
        """Last stage, at propose: the step's plan (None for dummy runs)."""
        if self.topk_mode:
            self.serving_topk_plan = (
                plan_topk_step(num_reqs, num_spec_tokens, self.pass_multipliers)
                if real_step
                else None
            )
            self._topk_pass_idx = 0
            self.serving_plan = None
            self.serving_num_reqs = num_reqs if self.serving_topk_plan is not None else None
            return None
        self.serving_plan = (
            plan_step(num_reqs, num_spec_tokens, self.ladder) if real_step else None
        )
        self.serving_num_reqs = num_reqs if self.serving_plan is not None else None
        return self.serving_plan

    def end_step(self) -> None:
        self.serving_plan = None
        self.serving_num_reqs = None
        self.serving_topk_plan = None
        self._topk_pass_idx = 0

    def exchange_topk_rows(self, rows: int) -> int | None:
        """Rows to exchange for the current top-k head pass, or None."""
        if _capturing():
            return None
        plan = self.serving_topk_plan
        if plan is None:
            return None
        if self._topk_pass_idx >= len(plan.pass_rows):
            raise RuntimeError(
                f"{KNOB}: unexpected extra top-k draft pass #{self._topk_pass_idx + 1} "
                f"for plan {plan}."
            )
        expected = plan.pass_rows[self._topk_pass_idx]
        if rows != expected:
            raise RuntimeError(
                f"{KNOB}: top-k draft pass #{self._topk_pass_idx} rows={rows}, "
                f"expected {expected} for plan {plan}."
            )
        self._topk_pass_idx += 1
        return rows

    def graph_has_exchange(self, graph_num_reqs: int | None) -> bool:
        """Draft graphs are local to PP1; PP0 never captures the drafter."""
        return False

    def check_replay(self, graph_num_reqs: int | None) -> None:
        """Local FULL graphs cannot replay during a split step."""
        if self.serving_plan is not None:
            raise RuntimeError(
                f"{KNOB}: local FULL draft graph of {graph_num_reqs} requests "
                f"cannot replay during split step {self.serving_plan}."
            )

    def graph_desc(self, desc, graph_spec_tokens: int | None = None):
        """Keep split projections outside last-stage-only FULL graphs.

        Draft decode passes ``graph_spec_tokens`` and builds its own attention
        metadata for ``desc``: unpad ``num_reqs`` and ``num_tokens`` back to
        the real batch size so eager decode never pairs a FULL graph's padded
        request count with unpadded tokens. Draft prefill leaves
        ``graph_spec_tokens`` as None because it reuses the target's already
        padded attention metadata.
        """
        from dataclasses import replace

        from vllm.config.compilation import CUDAGraphMode

        if desc.cg_mode == CUDAGraphMode.FULL and self.serving_plan is not None:
            if graph_spec_tokens is not None and self.serving_num_reqs is not None:
                query_len = desc.uniform_token_count or 1
                return replace(
                    desc,
                    cg_mode=CUDAGraphMode.NONE,
                    num_reqs=self.serving_num_reqs,
                    num_tokens=self.serving_num_reqs * query_len,
                )
            return replace(desc, cg_mode=CUDAGraphMode.NONE)
        return desc

    def exchange_rows(self, rows: int) -> int | None:
        """Rows to exchange in a serving pass; profiling/capture stays local."""
        if _capturing():
            # Capture is not a scheduler step: PP0 has no matching calls.
            # These local graphs are only replayed when serving_plan is None.
            return None
        plan = self.serving_plan
        if plan is None:
            return None
        if rows > plan.rows:
            raise RuntimeError(
                f"{KNOB}: draft pass with {rows} rows exceeds the plan {plan}."
            )
        return plan.rows

    def last_stage_logits(
        self,
        lm_head: torch.nn.Module,
        logits_processor: torch.nn.Module,
        hidden_states: torch.Tensor,
        exchange: int,
    ) -> torch.Tensor:
        """Last stage: one draft pass's full-vocabulary logits on all ranks."""
        assert self.peer_logits is not None
        rows = hidden_states.shape[0]
        send = self.hidden_buf[:exchange]
        send[:rows].copy_(hidden_states)
        send[rows:].zero_()
        self.comm.send(send, STAGE0)
        from vllm.merlin.draft_head_gemm import det_linear

        local = det_linear(hidden_states, lm_head.weight[: self.split.quarter])
        peer = self.peer_logits[:exchange]
        self.comm.recv(peer, STAGE0)
        half = torch.cat([local, peer[:rows]], dim=-1)
        logits = logits_processor._gather_logits(half)
        return logits[..., : self.vocab_size]

    def last_stage_top_k(
        self,
        lm_head: torch.nn.Module,
        logits_processor: torch.nn.Module,
        hidden_states: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Last stage: compute global top-k across PP0 + PP1 head quarters."""
        assert self.peer_topk_packed is not None
        if k != self.top_k:
            raise ValueError(f"{KNOB}: expected top_k={self.top_k}, got {k}.")
        from vllm.distributed import tensor_model_parallel_all_gather
        from vllm.model_executor.layers.logits_processor import _topk

        rows = hidden_states.shape[0]
        send = self.hidden_buf[:rows]
        send.copy_(hidden_states)
        self.comm.send(send, STAGE0)

        local_logits = _project_quarter(hidden_states, lm_head.weight[: self.split.quarter])
        local_vals, local_ids = _topk(local_logits, k)
        local_ids = local_ids.to(torch.int64) + lm_head.shard_indices.org_vocab_start_index

        packed = self.peer_topk_packed[:rows]
        self.comm.recv(packed, STAGE0)
        peer_vals, peer_ids = _unpack_topk(packed)

        cat_vals = torch.cat([local_vals, peer_vals], dim=-1)
        cat_ids = torch.cat([local_ids, peer_ids], dim=-1)
        values, selected = _topk(cat_vals, k)
        ids = cat_ids.gather(-1, selected)

        if lm_head.tp_size > 1:
            values = tensor_model_parallel_all_gather(values, dim=-1)
            ids = tensor_model_parallel_all_gather(ids, dim=-1)
            values, selected = _topk(values, k)
            ids = ids.gather(-1, selected)

        values = values.float()
        if logits_processor.scale != 1.0:
            values = values * logits_processor.scale
        if logits_processor.soft_cap is not None:
            values = (
                torch.tanh(values / logits_processor.soft_cap)
                * logits_processor.soft_cap
            )
        return ids, values


def _fingerprint(weight: torch.Tensor) -> torch.Tensor:
    """Order-sensitive integer fingerprint of a 2-D BF16 tensor's bits."""
    rows, cols = weight.shape
    out = torch.zeros(3, dtype=torch.int64, device=weight.device)
    out[2] = rows * cols
    step = 2048
    for lo in range(0, rows, step):
        chunk = weight[lo : lo + step].contiguous().view(torch.int16).to(torch.int64)
        idx = torch.arange(
            lo * cols, lo * cols + chunk.numel(), device=weight.device
        ).view_as(chunk)
        out[0] += chunk.sum()
        out[1] += (chunk * ((idx % 65521) + 1)).sum()
    return out


def _head_tensor_name(weight_map: dict[str, str]) -> str:
    names = [
        n
        for n in weight_map
        if n.endswith("lm_head.weight") and "mtp" not in n.split(".")
    ]
    if len(names) != 1:
        raise ValueError(
            f"{KNOB}=1: expected one target head tensor in the checkpoint, "
            f"found {sorted(names)}."
        )
    return names[0]


def _read_head_rows(model_dir: str, start: int, end: int) -> torch.Tensor:
    """Rows [start, end) of the target head, read from the safetensors shard."""
    from safetensors import safe_open

    if not os.path.isdir(model_dir):
        raise ValueError(
            f"{KNOB}=1 needs a local checkpoint directory (got {model_dir!r})."
        )
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        name = _head_tensor_name(weight_map)
        path = os.path.join(model_dir, weight_map[name])
    else:
        path = os.path.join(model_dir, "model.safetensors")
        with safe_open(path, framework="pt", device="cpu") as f:
            name = _head_tensor_name({k: path for k in f.keys()})  # noqa: SIM118
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.get_slice(name)[start:end]


def build(vllm_config, device: torch.device) -> FourCardDraftHead | None:
    """Every rank, at runner init: the head state when the switch is on."""
    from vllm.merlin import draft_body_graph

    if not is_enabled():
        draft_body_graph.note_ignored(f"{KNOB} is off", "draft graphs with the head")
        return None
    if _is_ml5(vllm_config):
        from vllm.merlin.nemochonk.split_head import NemoDraftHead

        draft_body_graph.note_ignored(
            "NemoChonk's draft graphs always end before the head",
            "the same as without it",
        )
        return NemoDraftHead(vllm_config, device)
    return draft_body_graph.head_class(vllm_config)(vllm_config, device)


def load_rows(head: FourCardDraftHead, load_format: str) -> None:
    """Load stage-0 rows inside the runner's profiled model-load region."""
    if not head.is_last:
        head.load_stage0_slice(load_format == "dummy")


def attach(head: FourCardDraftHead, speculator, load_format: str) -> None:
    """Every rank, after model load (a pairwise step: both stages)."""
    load_dummy = load_format == "dummy"
    if getattr(head, "attach_mtp", None) is not None:
        head.attach_mtp(speculator)
        return
    if head.topk_mode:
        if not head.is_last:
            if head.weight is None:
                head.load_stage0_slice(load_dummy)
            head.verify_pair(None, None, load_dummy)
            if head.device.type == "cuda" and head.weight is not None:
                head._warm_topk_kernels(head.weight)
            return
        model = getattr(speculator, "model", None)
        attach_fn = getattr(speculator, "attach_four_card_head", None)
        lp = getattr(model, "candidate_logits_processor", None)
        if (
            model is None
            or attach_fn is None
            or getattr(model, "lm_head", None) is None
            or lp is None
        ):
            raise ValueError(
                f"{KNOB}=1 top-k mode requires a DFlash2 speculator with "
                f"candidate_logits_processor, got {type(speculator).__name__}."
            )
        head.verify_pair(model.lm_head, lp, load_dummy)
        if head.device.type == "cuda":
            head._warm_topk_kernels(model.lm_head.weight[: head.split.quarter])
        attach_fn(head)
        return
    if not head.is_last:
        if head.weight is None:
            head.load_stage0_slice(load_dummy)
        head.verify_pair(None, None, load_dummy)
        if head.device.type == "cuda" and head.weight is not None:
            from vllm.merlin import draft_head_gemm

            draft_head_gemm.warm_kernels(head.weight, max_rows=SPLIT_CAP)
        logger.info_once(
            "%s active on stage 0 (vocab_quarter=%d hidden=%d)",
            KNOB,
            head.split.quarter,
            head.hidden_size,
            scope="process",
        )
        return
    from vllm.merlin import draft_head_gemm

    model = getattr(speculator, "model", None)
    if type(model).__name__ not in draft_head_gemm.ALLOWED_MTP_ARCHES:
        raise ValueError(
            f"{KNOB}=1 supports Flash-Next and Qwen3.5-MoE MTP drafters only, "
            f"got {type(model).__name__}."
        )
    head.verify_pair(model.lm_head, model.logits_processor, load_dummy)
    if head.device.type == "cuda":
        draft_head_gemm.warm_kernels(
            model.lm_head.weight[: head.split.quarter], max_rows=SPLIT_CAP
        )
        max_seqs = int(
            getattr(
                getattr(head.vllm_config, "scheduler_config", None),
                "max_num_seqs",
                SPLIT_CAP,
            )
            or SPLIT_CAP
        )
        if max_seqs > SPLIT_CAP:
            draft_head_gemm.warm_kernels(model.lm_head.weight, max_rows=max_seqs)
    speculator.four_card_head = head
    logger.info_once(
        "%s active on last stage (model=%s vocab_quarter=%d hidden=%d)",
        KNOB,
        type(model).__name__,
        head.split.quarter,
        head.hidden_size,
        scope="process",
    )
    if head.body_graph:
        head.bind_body(speculator)


__all__ = [
    "FourCardDraftHead",
    "attach",
    "build",
    "check_config",
    "draft_decodes_follow_prefill",
    "draft_graph_requests",
    "graph_ladder",
    "is_enabled",
    "load_rows",
]
