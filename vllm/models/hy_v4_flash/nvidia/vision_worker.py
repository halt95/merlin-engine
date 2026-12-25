# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The GPU worker of the Hy4 Flash image class.

Only that class names this worker (``vllm/model_executor/models/config.py``);
every other model, and Hy4 Flash without pictures, keeps the stock one. Three
things differ: the last stage encodes the step's pictures and hands them to the
first before the step starts, the start-up profile measures that and admits the
fixed KV pool against it, and the drafter's positions follow the pictures.
"""

import torch

from vllm.logger import init_logger
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.utils.mem_utils import memory_profiling
from vllm.v1.ple_offload.fatal import fail_ple_execute_model
from vllm.v1.worker import guard_telemetry
from vllm.v1.worker.gpu_worker import _MAX_SPLIT_SIZE_MB, Worker

from ..vision_utils import draft_rope_positions, same_1d_rotary

logger = init_logger(__name__)


def attach_draft(speculator, state):
    """Shift the draft queries by their request's picture delta.

    The queries are text after the pictures: all three axes are the offset plus
    that delta, which the draft's own 1-D rotary turns by exactly like the
    target. Picture keys are read from the shared cache as the target wrote
    them. The drafter's own buffer keeps the offsets, for its slots and hashes.
    """
    if speculator is None:
        return
    if not hasattr(speculator, "_prepare_query"):
        raise ValueError("Hy4 pictures run with DFly2 or without a drafter")
    for source, dest in speculator.reuse.layer_pairs:
        # The target's rotary is a copy of the 1-D one it turns with.
        if not same_1d_rotary(source.rotary_emb, dest.rotary_emb):
            raise ValueError("The draft's RoPE is not its target layer's")
    shifted = torch.zeros_like(speculator.input_buffers.positions)
    prepare = speculator._prepare_query

    def prepare_query(inputs, num_reqs, batch, with_slots):
        prepare(inputs, num_reqs, batch, with_slots)
        draft_rope_positions(
            shifted, speculator.input_buffers.positions,
            state.rope_state.prefill_delta.gpu, speculator.idx_mapping[:batch],
            speculator.active_requests, speculator.num_query_per_req,
        )

    def positions(module, args, kwargs):
        kwargs["positions"] = shifted[:kwargs["positions"].shape[0]]
        return args, kwargs

    speculator._prepare_query = prepare_query
    speculator.model.register_forward_pre_hook(positions, with_kwargs=True)


class HY4VisionWorker(Worker):
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        super().load_model(load_dummy_weights=load_dummy_weights)
        runner = self.model_runner
        attach_draft(runner.speculator, runner.model_state)

    @guard_telemetry.engine_call
    @fail_ple_execute_model
    @torch.inference_mode()
    def execute_model(self, scheduler_output):
        # As the stock worker: the previous step's sends end first. Then the last
        # stage encodes and relays, and only after that it may wait for hidden
        # states: the first stage does not start its forward without the pictures.
        for handle in self._pp_send_work or ():
            handle.wait()
        self._pp_send_work = []
        self.model_runner.model_state.prepare_pp_mm(scheduler_output)
        return super().execute_model(scheduler_output)

    @torch.inference_mode()
    def determine_available_memory(self) -> int:
        runner, pin = self.model_runner, self.cache_config.kv_cache_memory_bytes
        stock, state, measured = runner.profile_run, runner.model_state, None

        def encode_and_run(randomize_inputs=False):
            self._profile_last_stage_encoder()
            stock(randomize_inputs=randomize_inputs)

        def profile_run(randomize_inputs=False):
            nonlocal measured
            if not pin:  # the stock worker measures around this call
                return encode_and_run(randomize_inputs)
            with memory_profiling(
                self.init_snapshot, weights_memory=int(runner.model_memory_usage),
            ) as measured, self._scoped_allocator_max_split(
                max_split_size_mb=_MAX_SPLIT_SIZE_MB
            ):
                encode_and_run(randomize_inputs)

        runner.profile_run = profile_run
        try:
            available = super().determine_available_memory()
        finally:
            del runner.profile_run
        if pin:
            state.validate_kv_cache_memory(
                pin, measured, int(getattr(runner, "kv_init_overhead_bytes", 0) or 0),
            )
            if available != pin:
                raise ValueError("Hy4 vision must preserve the fixed KV pool")
            logger.info("Profiled non-KV memory; keeping KV pin at %d bytes", pin)
        return available

    def _profile_last_stage_encoder(self) -> None:
        """The runner profiles the encoder on the first stage only, where the
        model state waits for this stage's outputs."""
        runner = self.model_runner
        mm_config = self.model_config.multimodal_config
        if (
            runner.is_first_pp_rank or mm_config is None
            or mm_config.skip_mm_profiling
            or not runner.model.image_encoder_enabled
        ):
            return
        budget = MultiModalBudget(
            self.vllm_config, runner.mm_registry, enable_cache=False,
        )
        runner.model_state.profile_mm_encoder(
            budget.get_dummy_encoder_profile_inputs(), budget,
        )
