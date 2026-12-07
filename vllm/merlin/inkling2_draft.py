# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Opt-in c1/TP1 DSpark policy. No device-to-host wait in the draft loop."""
from collections import deque

import torch

import vllm.envs as envs
from vllm.merlin.inkling2_draft_kernels import lookup
from vllm.merlin.inkling2_draft_policy import WIDTHS, WidthPolicy
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample


class Inkling2SpeedSpeculator(Inkling2DSparkSpeculator):
    def __init__(self, config, device, req_states):
        parallel, scheduler = config.parallel_config, config.scheduler_config
        if (device.type != "cuda" or parallel.tensor_parallel_size != 1
                or parallel.pipeline_parallel_size != 1
                or parallel.data_parallel_size != 1
                or parallel.decode_context_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or scheduler.max_num_seqs != 1 or scheduler.async_scheduling):
            raise ValueError("Inkling2 draft policy: requires CUDA, TP=DP=PP=1, "
                             "max_num_seqs=1 and async_scheduling=False")
        if (config.lora_config is not None
                or getattr(config, "watermark_config", None) is not None):
            raise ValueError("Inkling2 draft policy: does not support LoRA or watermarking")
        if envs.VLLM_SPEC_STEP_KEYED_RNG:
            raise ValueError("Inkling2 draft policy: coupling cannot use step-keyed rejection RNG")
        super().__init__(config, device)
        self.ink_mode = envs.MERLIN_INKLING2_DRAFT
        self.ink_width = 7
        self.ink_states = req_states
        self.ink_policy = WidthPolicy()
        self.ink_pending = deque()
        self.ink_start = None
        self.ink_lookup = torch.full((1, 7), -1, dtype=torch.int64, device=device)
        self.ink_scratch = torch.zeros(
            (1, (self.max_model_len + 255) // 256),
            dtype=torch.int64, device=device)

    def ink_begin_step(self):
        if self.ink_mode in ("adaptive", "all"):
            self.ink_start = torch.cuda.Event(enable_timing=True)
            self.ink_start.record()

    def _poll(self):
        while self.ink_pending and self.ink_pending[0][-1].query():
            window, k, w, host, start, middle, end = self.ink_pending.popleft()
            n = int(host[0])
            if n:
                window.observe(k, min(k, n - 1), start.elapsed_time(middle),
                               w, middle.elapsed_time(end))

    def init_cudagraph_manager(self, cudagraph_mode):
        # Separate graph objects, one global allocator pool. Expose managers as
        # attributes so the existing profiling teardown can release ALL of them.
        widths = WIDTHS[1:] if self.ink_mode in ("adaptive", "all") else (7,)
        for width in widths:
            super().init_cudagraph_manager(cudagraph_mode)
            setattr(self, f"ink_graph_{width}", self.query_cudagraph_manager)
        self.query_cudagraph_manager = self.ink_graph_7

    def capture(self):
        widths = WIDTHS[1:] if self.ink_mode in ("adaptive", "all") else (7,)
        stream = getattr(self.ink_graph_7, "capture_stream", None)
        for width in widths:
            self.ink_width = width
            self.query_cudagraph_manager = getattr(self, f"ink_graph_{width}")
            if stream is not None:
                self.query_cudagraph_manager.capture_stream = stream
            super().capture()
        self.ink_width = 7
        self.query_cudagraph_manager = self.ink_graph_7

    def prepare_watermarking(self, *args, **kwargs):
        raise ValueError("Inkling2 draft policy: does not support watermark sampling")

    @torch.inference_mode()
    def propose(self, input_batch, attn_metadata, slot_mappings,
                last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False,
                mm_inputs=None, is_profile=False, num_speculative_tokens=None):
        cap = 7 if num_speculative_tokens is None else num_speculative_tokens
        if dummy_run or is_profile:
            self.ink_width = 7
            if hasattr(self, "ink_graph_7"):
                self.query_cudagraph_manager = self.ink_graph_7
            return super().propose(
                input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync_state=dp_sync_state,
                dummy_run=dummy_run, skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs, is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens)
        self._poll()
        depth = int(input_batch.seq_lens_cpu_upper_bound[0])
        window = self.ink_policy.window(depth)
        eligible = not input_batch.has_prefill and self.ink_start is not None
        middle = None
        if eligible and self.ink_mode in ("adaptive", "all"):
            middle = torch.cuda.Event(enable_timing=True)
            middle.record()
        width = window.choose(cap) if self.ink_mode in ("adaptive", "all") else cap
        self.ink_width = width
        self.ink_lookup.fill_(-1)
        if width and self.ink_mode in ("lookup", "all"):
            lookup(self.ink_states.all_token_ids.gpu, input_batch.idx_mapping,
                   self.ink_states.total_len.gpu, num_sampled,
                   self.ink_scratch, self.ink_lookup)
        if width:
            # Non-adaptive modes use only the width-7 graph.
            graph_width = width if self.ink_mode in ("adaptive", "all") else 7
            self.query_cudagraph_manager = getattr(self, f"ink_graph_{graph_width}")
        self.draft_tokens.fill_(-1)
        out = super().propose(
            input_batch, attn_metadata, slot_mappings, last_hidden_states,
            aux_hidden_states, num_sampled, num_rejected, last_sampled,
            next_prefill_tokens, temperature, seeds, dp_sync_state=dp_sync_state,
            mm_inputs=mm_inputs, num_speculative_tokens=width)
        # K=0 uses DFlash's context-KV maintenance path. Resuming drafting
        # therefore never reads stale target features or skipped context K/V.
        if middle is not None and len(self.ink_pending) < 16:
            host = torch.empty(1, dtype=num_sampled.dtype, pin_memory=True)
            host.copy_(num_sampled[:1], non_blocking=True)
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.ink_pending.append((
                window, input_batch.num_draft_tokens, width, host,
                self.ink_start, middle, end))
        self.ink_start = None
        return out

    def _sample_sequential(self, num_reqs, head_hidden):
        # Keep the checkpoint's bidirectional eight-position backbone and
        # seven-row head GEMMs unchanged. Only the emitted Markov prefix varies.
        n = self.num_speculative_steps
        rows = num_reqs * n
        hidden = head_hidden[self.sample_indices[:rows]]
        base = self.model.compute_base_logits(hidden).view(num_reqs, n, -1)
        context = self.model.model.markov_head.context(hidden, self.f_rnn[:num_reqs])
        mapping = self.sample_idx_mapping[:rows].view(num_reqs, n)
        positions = self.sample_pos[:rows].view(num_reqs, n)
        state = hidden.new_zeros(num_reqs, self.model.config.markov_rank)
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        for i in range(self.ink_width):
            state, bias = self.model.markov_step(state, prev, context[i])
            if self.draft_logits is None:
                token = self.model.markov_argmax(base[:, i], bias)
            elif self.ink_mode == "adaptive":
                logits = self.model.markov_logits(base[:, i], bias)
                token = self._sample_logits(logits, mapping[:, i], positions[:, i], i)
            else:
                logits = self.model.markov_logits(base[:, i], bias)
                token = gumbel_sample(
                    logits, mapping[:, i], self.temperature, self.seeds,
                    positions[:, i] - 1, apply_temperature=True,
                    is_drafting=False, use_fp64=self.use_fp64_gumbel)
            copied = self.ink_lookup[:num_reqs, i]
            prev = torch.where(copied >= 0, copied, token)
            self.draft_tokens[:num_reqs, i] = prev
