# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk MTP on PP2 x TP2 / TP4. The two ranks of each PP pair project
disjoint halves of each TP rank's vocabulary shard. Only the owner of a request
needs its full logits, both for Gumbel sampling now and for verification next step.
"""

import torch

from vllm.logger import init_logger
from vllm.merlin.four_card_draft_head import (
    LAST,
    STAGE0,
    FourCardDraftHead,
    _capturing,
    _fingerprint,
)
from vllm.merlin.four_card_draft_head_plan import plan_step

logger = init_logger(__name__)


def project(hidden, weight):
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("NemoChonk split projection requires BF16 operands")
    return torch.mm(hidden, weight.t(), out_dtype=torch.float32)


def owner_logits(near, far, rank, exchange, tp_size=2):
    """Match DraftLogitsCache.assign: pack by TP owner, cache by request slot."""
    if near.dtype != torch.float32 or far.dtype != torch.float32:
        raise ValueError("NemoChonk split logits must stay FP32")
    n = near.shape[0]
    splits = [
        (n - i + tp_size - 1) // tp_size if n > i else 0 for i in range(tp_size)
    ]
    packed = torch.cat(
        [
            torch.cat((near[i::tp_size], far[i::tp_size]), dim=1)
            for i in range(tp_size)
        ]
    )
    return exchange(packed, splits, splits[rank])


def restore_order(tokens, n, gather, tp_size=2):
    """Equal-size token gather even when trailing requests leave ranks empty."""
    width = (n + tp_size - 1) // tp_size
    if tokens.numel() < width:
        tokens = torch.cat(
            (tokens, tokens.new_zeros(width - tokens.numel()))
        )
    return gather(tokens, dim=0).view(tp_size, width).t().reshape(-1)[:n]


class NemoDraftHead(FourCardDraftHead):
    announced = False
    body_graph = True
    # E1 (default off): c1 splits the BF16 target and MTP heads over both PP
    # stages at a singleton batch. Set by MERLIN_NEMOCHONK_C1_HEAD=1 (strict 0/1).
    c1 = False
    # True when MERLIN_NEMOCHONK_W8A16_LM_HEAD=1: target stays local on PP1 and
    # both stages skip the c1 target-head exchange while keeping step_samples
    # and every draft exchange paired.
    target_w8a16 = False
    # False on steps where no request samples a token it needs (mid-prefill).
    step_samples = True

    def __init__(self, vllm_config, device, cpu_group=None):
        super().__init__(vllm_config, device, cpu_group=cpu_group)
        import vllm.envs as envs

        self.c1 = bool(envs.MERLIN_NEMOCHONK_C1_HEAD)  # strict 0/1, default off
        self.target_w8a16 = bool(envs.MERLIN_NEMOCHONK_W8A16_LM_HEAD)

    def bind_target(self, runner):
        if not self.is_last:
            return
        from vllm.merlin.nemochonk.w8a16_trunk import (
            BF16_DRAFT_SOURCE_ATTR,
            BF16_DRAFT_SOURCE_FP_ATTR,
            DRAFT_SOURCE_WEIGHT_ATTR,
            is_w8a16_linear_module,
        )
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )

        model = getattr(runner.model, "language_model", runner.model)
        lp = model.logits_processor
        if (
            runner.batch_sharder is None
            or lp.head_dtype != torch.float32
            or lp.org_vocab_size != self.vocab_size
            or lp.logits_as_input
            or lp.soft_cap is not None
            or lp.scale != 1.0
        ):
            raise ValueError("E1 requires the shared MTP head and plain FP32 target")
        target_head = model.lm_head
        draft_model = self.speculator.model
        draft_head = draft_model.lm_head
        if self.target_w8a16:
            if not is_w8a16_linear_module(target_head):
                raise ValueError(
                    "E1 with MERLIN_NEMOCHONK_W8A16_LM_HEAD=1 requires a W8A16 "
                    "target lm_head"
                )
            if draft_head is target_head:
                raise ValueError(
                    "E1 with INT8 target requires an independent BF16 draft head"
                )
            if not getattr(draft_model, "has_own_lm_head", False):
                raise ValueError("E1 with INT8 target requires has_own_lm_head=True")
            qm = getattr(draft_head, "quant_method", None)
            if not isinstance(qm, UnquantizedEmbeddingMethod):
                raise ValueError(
                    "E1 with INT8 target requires an unquantized BF16 draft head"
                )
            draft_weight = getattr(draft_head, "weight", None)
            if (
                not isinstance(draft_weight, torch.Tensor)
                or draft_weight.is_meta
                or draft_weight.dtype != torch.bfloat16
                or not draft_weight.is_contiguous()
            ):
                raise ValueError(
                    "E1 with INT8 target requires a contiguous BF16 draft head weight"
                )
            split = getattr(self, "split", None)
            hidden_size = getattr(self, "hidden_size", None)
            if split is not None and hidden_size is not None:
                expected_shape = (split.per_partition, hidden_size)
            else:
                expected_shape = (
                    target_head.output_size_per_partition,
                    target_head.input_size_per_partition,
                )
            if tuple(draft_weight.shape) != expected_shape:
                raise ValueError(
                    f"E1 draft head shape {tuple(draft_weight.shape)} != "
                    f"{expected_shape}"
                )
            target_src = getattr(target_head, BF16_DRAFT_SOURCE_ATTR, None)
            draft_src = getattr(draft_head, DRAFT_SOURCE_WEIGHT_ATTR, None)
            target_fp = getattr(target_head, BF16_DRAFT_SOURCE_FP_ATTR, None)
            if (
                not target_src
                or target_src != draft_src
                or not isinstance(target_fp, torch.Tensor)
                or not torch.equal(_fingerprint(draft_weight).cpu(), target_fp.cpu())
            ):
                raise ValueError(
                    "E1 draft head does not match the target's preserved source weight"
                )
            logger.info(
                "NemoChonk E1 enabled, INT8 W8A16 target head with own BF16 MTP head"
            )
            return
        if is_w8a16_linear_module(target_head) or target_head is not draft_head:
            raise ValueError("E1 requires the shared MTP head and plain FP32 target")
        logger.info("NemoChonk E1 enabled, shared BF16 target and MTP quarters")

    def verify_rows(self, batch):
        # Both stages decide before sampling, independent of next step's K, from
        # the same CPU arrays as the PP token relay. A step that relays nothing
        # has no split: its drafts are dropped, and serving it would hold PP0's
        # main stream, so its next prefill chunk, until PP1 finishes this one.
        from vllm.v1.worker.gpu.pp_utils import compute_need_sampled_mask

        self.step_samples = compute_need_sampled_mask(batch) is not None
        if not self.step_samples:
            return 0
        rows = batch.logits_indices.numel()
        return rows if batch.num_reqs == 1 and 1 <= rows <= 4 else 0

    def quarters(self, states):
        assert self.peer_logits is not None
        n = states.shape[0]
        hidden = self.hidden_buf[:n]
        hidden.copy_(states)
        self.comm.send(hidden, STAGE0)
        weight = self.speculator.model.lm_head.weight
        local = project(hidden, weight[: self.split.quarter])
        peer = self.peer_logits[:n]
        self.comm.recv(peer, STAGE0)
        return local, peer

    def target_local(self, states):
        if self.target_w8a16:
            raise RuntimeError(
                "NemoChonk split target_local cannot run with W8A16 INT8 target lm_head"
            )
        # TP shard order, before the stock previous-owner exchange.
        return torch.cat(self.quarters(states), dim=1)

    def _pair_comm(self, pp, device):
        # The PP group already holds a PyNccl communicator over the same two
        # ranks in the same order. Hidden states and the token relay go through
        # torch's own groups, so nothing else uses it; a second one would only
        # cost device memory on the stage that limits the KV pool.
        comm = getattr(pp.device_communicator, "pynccl_comm", None)
        if comm is None:
            return super()._pair_comm(pp, device)
        if comm.world_size != 2 or comm.rank != (LAST if self.is_last else STAGE0):
            raise RuntimeError("NemoChonk split head needs the two-rank PP pair")
        return comm

    def graph_desc(self, desc, graph_spec_tokens=None):
        # FULL graphs end before the head. Padded rows stay inside the body.
        return desc

    def capture_body(self, sample, feedback=None):
        if not _capturing():
            return False
        n = sample.shape[0]
        # The buffers hold max_num_reqs rows (the request-row cache's rows). A
        # capture size above that would write past them inside a graph.
        if n > self.sample_buf.shape[0] or n > self.feedback_buf.shape[0]:
            raise RuntimeError(
                f"NemoChonk body capture of {n} rows exceeds the "
                f"{self.sample_buf.shape[0]}-row sample/feedback buffers"
            )
        self.sample_buf[:n].copy_(sample)
        if feedback is not None:
            self.feedback_buf[:n].copy_(feedback[:n])
        return True

    def finish_replay(self, n, steps=None):
        # n is the real batch count, never the padded capture size.
        spec = self.speculator
        tokens = self.sample_draft(
            self.sample_buf[:n], spec.sample_src_positions[:n], spec.idx_mapping[:n],
            spec.temperature, spec.seeds, spec.current_draft_step, spec.draft_logits,
        )
        if steps is None:
            spec.draft_tokens[:n, 0] = tokens
            return

        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
            update_draft_inputs,
        )

        update_draft_inputs(
            tokens, spec.current_draft_step, self.feedback_buf[:n], spec.draft_tokens,
            spec.hidden_states, spec.input_buffers, spec.sample_src_positions,
            n, spec.max_model_len_gpu, steps,
            advance_draft_positions=spec.advance_draft_positions,
        )

    def load_stage0_slice(self, load_dummy):
        # Account for the persistent copy during model loading. Fill it from
        # PP1 at attach, after the Mistral loader has resolved output.weight.
        self.weight = torch.empty(
            self.split.quarter, self.hidden_size, dtype=self.dtype, device=self.device
        )

    def attach_mtp(self, speculator):
        if not self.is_last:
            assert self.weight is not None
            self.comm.recv(self.weight, LAST)
            self.comm.send(_fingerprint(self.weight), LAST)
            torch.accelerator.synchronize(self.device)
            logger.info("NemoChonk PP0 BF16 draft rows %s", self.weight.shape)
            return

        from vllm.distributed.parallel_state import get_tp_group

        model = speculator.model
        if type(model).__name__ != "MistralLarge5MTP":
            raise ValueError("NemoChonk split requires MistralLarge5MTP")
        head, lp = model.lm_head, model.logits_processor
        weight = head.weight
        cache = speculator.draft_logits
        tp = get_tp_group()
        self.rank = tp.rank_in_group
        self.tp_size = tp.world_size
        if (
            weight.dtype != torch.bfloat16
            or weight.shape != (self.split.per_partition, self.hidden_size)
            or not weight.is_contiguous()
            or head.tp_size != self.tp_size
            or head.shard_indices.num_org_vocab_padding
            or head.shard_indices.org_vocab_start_index != self.rank * weight.shape[0]
            or lp.head_dtype != torch.float32
            or lp.org_vocab_size != self.vocab_size
            or lp.logits_as_input
            or lp.soft_cap is not None
            or lp.scale != 1.0
            or cache is None
            or not cache.request_rows
            or cache.row_mapping is None
            or cache.values.dtype != torch.float32
            or cache.values.shape[-1] != self.vocab_size
            or speculator.draft_watermarker is not None
            or speculator.acceptance_estimator is not None
        ):
            raise ValueError("Expected plain BF16 head and sharded FP32 draft cache")
        peer = weight[self.split.quarter :]
        self.comm.send(peer, STAGE0)
        mine = _fingerprint(peer)
        theirs = torch.empty_like(mine)
        self.comm.recv(theirs, STAGE0)
        if not torch.equal(mine, theirs):
            raise ValueError("NemoChonk PP0 draft rows differ from PP1")

        # Install on this MTP instance only. Preserve the regular sampler
        # for profile, graph capture, singleton and above-cap steps.
        # Distinct output norm and feedback states must survive graph replay.
        self.sample_buf = self.hidden_buf.new_empty(
            (cache.values.shape[0], self.hidden_size)
        )
        self.feedback_buf = torch.empty_like(self.sample_buf)
        self.original = speculator.sample_draft
        self.speculator = speculator
        speculator.four_card_head = self
        speculator.sample_draft = self.sample_draft
        logger.info("NemoChonk PP1 verified BF16 draft rows, FP32 owner sampling")

    def step_plan(self, num_reqs, num_spec_tokens):
        # Both PP ranks consume this step's scheduler K. Never infer it from
        # the previous proposal, padded descriptor or configured maximum.
        if num_reqs < 1 or (num_reqs == 1 and not self.c1):
            return None
        if self.c1 and not self.step_samples:  # set by verify_rows, both stages
            return None
        return plan_step(num_reqs, num_spec_tokens, self.ladder)

    def begin_step(self, num_reqs, num_spec_tokens, real_step):
        self.serving_plan = (
            self.step_plan(num_reqs, num_spec_tokens) if real_step else None
        )
        self.serving_num_reqs = num_reqs if self.serving_plan is not None else None
        return self.serving_plan

    def post_stage0(self, num_reqs, num_spec_tokens):
        plan = self.step_plan(num_reqs, num_spec_tokens)
        if plan is None:
            return
        self.serve(plan.rows, plan.passes)

    def serve(self, rows, passes):
        assert self.stream is not None and self.weight is not None
        hidden = self.hidden_buf[:rows]
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            for _ in range(passes):
                self.comm.recv(hidden, LAST, stream=self.stream)
                self.comm.send(project(hidden, self.weight), LAST, stream=self.stream)
        caller.wait_stream(self.stream)

    def sample_draft(
        self, hidden_states, sample_src_positions, idx_mapping, temperature,
        seeds, draft_step, draft_logits, spec_step_idx=0, num_steps=1,
    ):
        n = hidden_states.shape[0]
        rows = self.exchange_rows(n)
        if rows is None:
            return self.original(
                hidden_states, sample_src_positions, idx_mapping, temperature,
                seeds, draft_step, draft_logits, spec_step_idx, num_steps,
            )
        if rows != n or draft_step.ndim != 0:
            raise RuntimeError("NemoChonk split expects unpadded MTP and scalar step")

        from vllm.distributed import tensor_model_parallel_all_gather
        from vllm.v1.worker.gpu.sample.batch_shard import all_to_all_vocab_shards
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

        spec = self.speculator
        local, peer = self.quarters(hidden_states)
        logits = owner_logits(
            local, peer, self.rank, all_to_all_vocab_shards, tp_size=self.tp_size
        )
        if self.rank >= n:
            # No owned row. Match owning ranks' token gather without a zero-grid launch.
            empty = logits.new_empty(0, dtype=torch.int64)
            return restore_order(
                empty, n, tensor_model_parallel_all_gather, tp_size=self.tp_size
            )
        # .clone() guarantees 16B-aligned pointers even for 1-element odd-rank
        # slices (avoiding Triton's unaligned _gumbel_sample_kernel recompile).
        owner_idx = idx_mapping[self.rank :: self.tp_size].clone()
        owner_pos = sample_src_positions[self.rank :: self.tp_size].clone()
        tokens = gumbel_sample(
            logits, owner_idx, temperature, seeds,
            owner_pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=draft_logits.values,
            logits_cache_col=draft_step,
            use_fp64=spec.use_fp64_gumbel,
            logits_cache_row_mapping=draft_logits.row_mapping,
            step_keyed_draft_step=draft_step if spec.step_keyed_rng else None,
        )
        if not self.announced:
            logger.info("NemoChonk first split draft: %d rows, TP rank %d/%d", n, self.rank, self.tp_size)
            self.announced = True
        return restore_order(
            tokens, n, tensor_model_parallel_all_gather, tp_size=self.tp_size
        )
