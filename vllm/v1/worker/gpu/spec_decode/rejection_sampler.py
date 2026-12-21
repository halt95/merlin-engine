# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
import torch

from vllm import envs
from vllm.config import SpeculativeConfig
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.logger import init_logger
from vllm.merlin import spec_residual_diag
from vllm.merlin.spec_verify_fast_paths import spec_verify_batch_flags
from vllm.merlin.qwen4_tail_graph import maybe_verify_tail_graph
from vllm.merlin.spec_jit_nospec import nospec as _spec_nospec  # (gh26)
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.sample.ops.topk_topp_sampler import exact_sampled_verify_enabled
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    get_num_sampled_and_rejected,
)
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    rejection_sample,
)
from vllm.v1.worker.gpu.spec_decode.step_keyed_rng import (
    check_step_keyed_rng_rejection_support,
    resolve_step_keyed_rng,
)

logger = init_logger(__name__)

# Cap on the FP32 target-logits buffer materialized by apply_sampling_params.
# TODO(mgoin): Chunking is a workaround. The rejection kernels already upcast
# per vocab block on load and apply ops like temperature and gumbel, so folding
# sampling-param application into those kernels would remove this buffer and
# its traffic entirely.
MAX_CHUNK_BYTES = 2**30  # 1GB
_FP32_BYTES = 4


def unconditional_to_conditional_rates(rates: list[float]) -> list[float]:
    """Convert per-position unconditional rates to per-position conditional
    rates for the early-terminating rejection loop (c_i = p_i / p_{i-1})."""
    return [p / q if q > 0.0 else 0.0 for p, q in zip(rates, [1.0, *rates[:-1]])]


def get_max_chunk_logits(vocab_size: int) -> int:
    """Largest number of logits rows one verification chunk may hold."""
    return max(1, MAX_CHUNK_BYTES // (vocab_size * _FP32_BYTES))


def _iter_request_chunks(
    cu_num_logits: np.ndarray, max_chunk_logits: int
) -> Iterator[tuple[int, int]]:
    """Yield maximally packed request ranges without splitting requests."""
    assert max_chunk_logits > 0
    num_reqs = cu_num_logits.size - 1
    start = 0
    while start < num_reqs:
        max_logit = int(cu_num_logits[start]) + max_chunk_logits
        end = int(np.searchsorted(cu_num_logits, max_logit, side="right") - 1)
        end = min(num_reqs, max(start + 1, end))
        yield start, end
        start = end


@triton.jit
def _flatten_sampled_kernel(
    # [num_logits]
    flat_sampled_ptr,
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    for i in range(num_sampled):
        token_id = tl.load(sampled_ptr + req_idx * sampled_stride + i)
        tl.store(flat_sampled_ptr + start_idx + i, token_id)


# (gh26)
@triton.jit(do_not_specialize=_spec_nospec("num_logits"))
def _gather_draft_sampled_kernel(
    # [num_logits]
    draft_sampled_ptr,
    # [num_logits]
    pos_ptr,
    # [num_tokens]
    input_ids_ptr,
    # [num_tokens]
    positions_ptr,
    # [num_logits]
    logits_indices_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [num_logits]
    expanded_local_pos_ptr,
    # [max_num_reqs]
    prefill_len_ptr,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
):
    block = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < num_logits
    token_idx = tl.load(logits_indices_ptr + block, mask=mask)
    token_id = tl.load(input_ids_ptr + token_idx, mask=mask)
    pos = tl.load(positions_ptr + token_idx, mask=mask)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + block, mask=mask)
    local_pos = tl.load(expanded_local_pos_ptr + block, mask=mask)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx, mask=mask)
    # Drafts are only proposed after sampling past the prefill, so any draft
    # slots in a step starting within the prefill are placeholders (e.g. the
    # padded first step after a P/D remote KV load).
    is_placeholder = (local_pos > 0) & (pos - local_pos < prefill_len)
    token_id = tl.where(is_placeholder, -1, token_id)
    tl.store(draft_sampled_ptr + block, token_id, mask=mask)
    tl.store(pos_ptr + block, pos, mask=mask)


def gather_draft_sampled(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    prefill_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the input token and position of each logits row.

    Draft rows of requests that have not yet sampled past their prefill are
    set to -1 so that the rejection kernels reject them.
    """
    num_logits = logits_indices.shape[0]
    draft_sampled = input_ids.new_empty(num_logits)
    pos = positions.new_empty(num_logits)
    BLOCK_SIZE = 1024
    _gather_draft_sampled_kernel[(triton.cdiv(num_logits, BLOCK_SIZE),)](
        draft_sampled,
        pos,
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        num_logits,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return draft_sampled, pos


class RejectionSampler:
    # Host mirrors, resolved in
    # __init__; None (both shortcuts off) for a sampler built without them.
    _temperature_np: np.ndarray | None = None
    _may_mask_logits: np.ndarray | None = None
    _verify_mask_kwargs: dict[str, bool] = {}
    # None unless MERLIN_SPEC_RESIDUAL_DIAG=1.
    residual_diag: spec_residual_diag.ResidualDiag | None = None

    def __init__(
        self,
        sampler: Sampler,
        spec_config: SpeculativeConfig,
        device: torch.device,
        *,
        watermark_key: int | None = None,
    ):

        self.ink_coupled = (
            envs.MERLIN_INKLING2_DRAFT in ("coupled", "lookup", "all")
            and getattr(getattr(spec_config.draft_model_config, "hf_config", None),
                        "model_type", None) == "inkling2_dspark"
        )
        if self.ink_coupled and (watermark_key is not None
                                or spec_config.rejection_sample_method != "standard"
                                or envs.VLLM_SPEC_STEP_KEYED_RNG):
            raise ValueError(
                "Inkling2 draft policy: requires standard mode, no watermark or step RNG"
            )
        self.sampler = sampler
        self.watermark_key = watermark_key
        if watermark_key is not None:
            assert isinstance(sampler, GPUWatermarkSampler)
        self.num_speculative_steps = spec_config.num_speculative_tokens
        if (
            exact_sampled_verify_enabled()
            and device.type == "cuda"
            and isinstance(sampler, Sampler)
            and not self.ink_coupled
        ):
            from vllm.v1.sample.ops import topk_topp_exact_triton

            states = sampler.sampling_states
            vocab = states.vocab_size
            if topk_topp_exact_triton.is_supported(vocab):
                max_rows = min(
                    get_max_chunk_logits(vocab),
                    states.max_num_reqs * (self.num_speculative_steps + 1),
                )
                topk_topp_exact_triton.reserve_workspace(device, max_rows, vocab)
                self._verify_mask_kwargs = {"sampled_verify": True}
                logger.info_once(
                    "Enabled exact Triton masking for sampled verification."
                )
        self.enable_adaptive_verification = spec_config.enable_adaptive_verification
        rejection_sample_method = spec_config.rejection_sample_method
        self.use_block_verification: bool = False
        self.fly_window_size = 0
        self.fly_entropy_threshold = spec_config.fly_entropy_threshold
        self.fly_entropy_top_k = spec_config.fly_entropy_top_k
        self.synthetic_conditional_rates: torch.Tensor | None = None
        if rejection_sample_method == "synthetic":
            assert spec_config.synthetic_acceptance_rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(
                    spec_config.synthetic_acceptance_rates
                ),
                dtype=torch.float32,
                device=device,
            )
            # Optional FLy cost overlay: entropy is computed but never defers.
            if spec_config.fly_window_size is not None:
                self.fly_window_size = spec_config.fly_window_size
        elif rejection_sample_method == "block":
            self.use_block_verification = True
        elif rejection_sample_method == "fly":
            assert spec_config.fly_window_size is not None
            self.fly_window_size = spec_config.fly_window_size
        # The stable-residual switch is resolved once at init.
        self.stable_residual = bool(envs.VLLM_SPEC_STABLE_RESIDUAL)
        # The in-process read-back line.
        self.residual_diag = spec_residual_diag.at_init(self, spec_config, device)
        # The sampler's host
        # mirrors once here, not per verify step. Both are allocated once and
        # written in place (add_request), so the references stay current. A
        # sampler without them (a custom or stub sampler) keeps the legacy
        # launch: both shortcuts off.
        self._temperature_np = getattr(
            getattr(getattr(sampler, "sampling_states", None), "temperature", None),
            "np",
            None,
        )
        self._may_mask_logits = getattr(sampler, "may_mask_logits", None)
        # Step-keyed acceptance draws (block only). Static: read once
        # here, before any graph is captured.
        self.step_keyed_rng = resolve_step_keyed_rng(rejection_sample_method)
        if self.step_keyed_rng:
            check_step_keyed_rng_rejection_support(watermark=watermark_key is not None)

    def _get_logprobs_tensors(
        self,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        cu_num_logits_np: np.ndarray,
        expanded_idx_mapping: torch.Tensor,
        logprobs_dims: tuple[int, int] | None,
    ) -> LogprobsTensors | None:
        if logprobs_dims is None:
            return None
        num_logprobs, max_token_ids = logprobs_dims

        num_reqs = cu_num_logits.shape[0] - 1
        num_logits = logits.shape[0]
        flat_sampled = torch.zeros(
            num_logits, dtype=sampled.dtype, device=sampled.device
        )
        _flatten_sampled_kernel[(num_reqs,)](
            flat_sampled,
            sampled,
            sampled.stride(0),
            num_sampled,
            cu_num_logits,
            num_warps=1,
        )
        expanded_logits = num_logits != num_reqs
        cu_num_generated_tokens: list[int] | torch.Tensor | None = None
        if expanded_logits:
            if self.enable_adaptive_verification:
                # Adaptive verification keeps the true per-request boundaries
                # on device only; cu_num_logits_np holds the pre-compacted layout.
                cu_num_generated_tokens = cu_num_logits.clone()
            else:
                cu_num_generated_tokens = cu_num_logits_np.tolist()
        return compute_topk_scores(
            logits,
            num_logprobs,
            flat_sampled,
            cu_num_generated_tokens,
            logprob_token_ids_state=self.sampler.logprob_token_ids_state,
            expanded_idx_mapping=expanded_idx_mapping,
            max_per_req_token_ids=max_token_ids,
            logits_mode=self.sampler.logprobs_mode
            in ("raw_logits", "processed_logits"),
        )

    def _watermarking_kwargs(
        self,
        draft_sampled: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
    ) -> dict[str, Any]:
        if self.watermark_key is None:
            return {}
        assert isinstance(self.sampler, GPUWatermarkSampler)
        contexts = self.sampler._get_contexts(
            expanded_idx_mapping, expanded_local_pos, draft_sampled
        )
        watermarking_skip_mask = (contexts < 0).any(dim=-1)
        if self.sampler.deduplicate_contexts != "none":
            watermarking_skip_mask |= self.sampler._get_repeated_contexts(
                expanded_idx_mapping, contexts, expanded_local_pos
            )
        return {
            "contexts": contexts,
            "watermarking": self.sampler.watermarking.gpu,
            "watermarking_skip_mask": watermarking_skip_mask,
            "watermark_key": self.watermark_key,
        }

    def _verify(
        self,
        logits: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
        verify_draft_sampled: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Verification reads its own copy of the draft
        # ids (forbidden drafts set to -1); `apply_sampling_params`, watermarking
        # and trace replay keep the real ids. 0.35 dropped upstream's grammar
        # `invalid_drafts` copy (vllm#63219 retains drafts per request instead),
        # so the copy defaults to the real ids.
        if verify_draft_sampled is None:
            verify_draft_sampled = draft_sampled
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            draft_sampled,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            **self._verify_mask_kwargs,
        )
        # (a guard-forbidden draft is never accepted,
        # even where the empty-support fallback left its row unmasked)
        guard_state = getattr(self.sampler, "script_guard_state", None)
        if guard_state is not None:
            verify_draft_sampled = guard_state.invalidate_forbidden_drafts(
                verify_draft_sampled, draft_sampled
            )
        # Processors and grammar run before coupling.
        if self.ink_coupled:
            from vllm.merlin.inkling2_draft_kernels import coupled_verify

            sampled, num_sampled = coupled_verify(
                processed_logits, verify_draft_sampled, cu_num_logits, pos,
                expanded_idx_mapping, self.sampler.sampling_states.temperature.gpu,
                self.sampler.sampling_states.seeds.gpu, self.num_speculative_steps,
                self.sampler.use_fp64_gumbel)
            return processed_logits, sampled, num_sampled
        # Host flags for this chunk,
        # derived from the mirrors resolved in __init__.
        all_greedy, skip_masked_vocab_blocks = spec_verify_batch_flags(
            self._temperature_np, self._may_mask_logits, idx_mapping_np
        )
        sampled, num_sampled = rejection_sample(
            processed_logits,
            draft_logits,
            verify_draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            self.sampler.sampling_states.temperature.gpu,
            self.sampler.sampling_states.seeds.gpu,
            self.num_speculative_steps,
            self.synthetic_conditional_rates,
            use_fp64=self.sampler.use_fp64_gumbel,
            use_block_verification=self.use_block_verification,
            fly_window_size=self.fly_window_size,
            all_greedy=all_greedy,
            skip_masked_vocab_blocks=skip_masked_vocab_blocks,
            fly_entropy_threshold=self.fly_entropy_threshold,
            fly_entropy_top_k=self.fly_entropy_top_k,
            stable_residual=self.stable_residual,

            residual_diag=self.residual_diag,
            step_keyed_rng=self.step_keyed_rng,
            **self._watermarking_kwargs(
                draft_sampled, expanded_idx_mapping, expanded_local_pos
            ),
        )
        if self.sampler.trace_replay_state is not None:
            self.sampler.trace_replay_state.apply_trace_to_verified(
                sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
            )
        return processed_logits, sampled, num_sampled

    def _verify_in_chunks(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        max_chunk_logits: int,
        logprobs_dims: tuple[int, int] | None,
        verify_draft_sampled: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        LogprobsTensors | None,
        SamplingMaskTensors | None,
    ]:
        cu_num_logits_np = input_batch.cu_num_logits_np
        use_processed_logits = self.sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES
        num_reqs = input_batch.num_reqs

        if logits.shape[0] <= max_chunk_logits:
            # One chunk covers the batch. Adaptive verification compacts the logits
            # without updating cu_num_logits_np (it keeps the pre-compacted layout),
            # so the stale sums must not pick chunk boundaries; its budget cap
            # guarantees the compacted batch always lands here.
            request_chunks: Iterable[tuple[int, int]] = ((0, num_reqs),)
        else:
            assert not self.enable_adaptive_verification
            request_chunks = _iter_request_chunks(cu_num_logits_np, max_chunk_logits)

        sampled_chunks: list[torch.Tensor] = []
        num_sampled_chunks: list[torch.Tensor] = []
        logprobs_chunks: list[LogprobsTensors] = []
        sampling_mask_chunks: list[SamplingMaskTensors] = []
        max_num_kept = None
        if self.sampler.return_sampling_mask:
            max_num_kept = int(
                np.max(
                    self.sampler.sampling_states.top_k.np[input_batch.idx_mapping_np]
                )
            )

        for start, end in request_chunks:
            lo = int(cu_num_logits_np[start])
            hi = int(cu_num_logits_np[end])
            chunk_cu_num_logits_np = cu_num_logits_np[start : end + 1] - lo
            chunk_cu_num_logits = input_batch.cu_num_logits[start : end + 1] - lo
            # draft_logits uses persistent request-state indices, not batch rows.
            processed_logits, sampled, num_sampled = self._verify(
                logits[lo:hi],
                draft_logits,
                draft_sampled[lo:hi],
                pos[lo:hi],
                chunk_cu_num_logits,
                input_batch.idx_mapping[start:end],
                input_batch.idx_mapping_np[start:end],
                input_batch.expanded_idx_mapping[lo:hi],
                input_batch.expanded_local_pos[lo:hi],
                input_batch.seq_lens_cpu_upper_bound.numpy()[start:end],
                # Drafts dropped from a mixed
                # batch verify as -1 placeholders (rejected, resampled).
                verify_draft_sampled=(
                    None
                    if verify_draft_sampled is None
                    else verify_draft_sampled[lo:hi]
                ),
            )
            chunk_logprobs = self._get_logprobs_tensors(
                sampled,
                num_sampled,
                processed_logits if use_processed_logits else logits[lo:hi],
                chunk_cu_num_logits,
                chunk_cu_num_logits_np,
                input_batch.expanded_idx_mapping[lo:hi],
                logprobs_dims,
            )
            if chunk_logprobs is not None:
                logprobs_chunks.append(chunk_logprobs)
            if max_num_kept is not None:
                sampling_mask_chunks.append(
                    SamplingMaskTensors.from_logits(
                        processed_logits,
                        chunk_cu_num_logits,
                        num_sampled,
                        max_num_kept,
                        self.num_speculative_steps + 1,
                    )
                )
            del processed_logits
            sampled_chunks.append(sampled)
            num_sampled_chunks.append(num_sampled)

        if len(sampled_chunks) == 1:
            logprobs_tensors = logprobs_chunks[0] if logprobs_chunks else None
            sampling_mask_tensors = (
                sampling_mask_chunks[0] if sampling_mask_chunks else None
            )
            return (
                sampled_chunks[0],
                num_sampled_chunks[0],
                logprobs_tensors,
                sampling_mask_tensors,
            )

        logprobs_tensors = None
        if logprobs_chunks:
            expanded_logits = logits.shape[0] != input_batch.num_reqs
            logprobs_tensors = LogprobsTensors.cat(
                logprobs_chunks,
                cu_num_generated_tokens=(
                    cu_num_logits_np.tolist() if expanded_logits else None
                ),
            )

        sampled = torch.cat(sampled_chunks)
        num_sampled = torch.cat(num_sampled_chunks)
        sampling_mask_tensors = (
            SamplingMaskTensors.cat(sampling_mask_chunks)
            if sampling_mask_chunks
            else None
        )
        return sampled, num_sampled, logprobs_tensors, sampling_mask_tensors

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
        # Per-batch-row bool: requests whose
        # drafts this verify drops (a batch that mixed suffix and DFlash2 drafts).
        drop_draft_reqs: np.ndarray | None = None,
        # Flat bool mask for padded lookup slots.
        invalid_draft_mask: torch.Tensor | None = None,
    ) -> SamplerOutput:
        # MERLIN_QWEN4_TAIL_GRAPH=1: replay this call's chain
        if (tail := maybe_verify_tail_graph(self, logits, input_batch, draft_logits, drop_draft_reqs)) is not None:
            return tail
        # NOTE(woosuk): We intentionally compute num_nans before sampling to make clear
        # that num_nans is computed before applying penalties and temperature.
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None

        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            self.sampler.req_states.prefill_len.gpu,
        )

        verify_draft_sampled = None
        if drop_draft_reqs is not None and drop_draft_reqs.any():
            # The hybrid never runs adaptive verification, so the logits layout
            # is the batch's cu_num_logits_np.
            assert not self.enable_adaptive_verification
            from vllm.merlin.qwen4_suffix_draft import drop_draft_mask

            drop = drop_draft_mask(
                input_batch.cu_num_logits_np,
                drop_draft_reqs,
                draft_sampled.shape[0],
            )
            verify_draft_sampled = draft_sampled.masked_fill(
                torch.from_numpy(drop).to(draft_sampled.device), -1
            )
        # Mask padded lookup draft positions to -1.
        if invalid_draft_mask is not None:
            base = draft_sampled if verify_draft_sampled is None else verify_draft_sampled
            verify_draft_sampled = base.masked_fill(invalid_draft_mask, -1)

        logprobs_dims = self.sampler.get_logprobs_dims(input_batch.idx_mapping_np)
        chunk_logit_limit = get_max_chunk_logits(logits.shape[1])

        if self.residual_diag is not None:
            self.residual_diag.begin_step(
                input_batch.req_ids, input_batch.idx_mapping_np
            )
        (
            sampled,
            num_sampled,
            logprobs_tensors,
            sampling_mask_tensors,
        ) = self._verify_in_chunks(
            logits,
            input_batch,
            draft_logits,
            draft_sampled,
            pos,
            chunk_logit_limit,
            logprobs_dims,
            verify_draft_sampled,
        )

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )

        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=sampling_mask_tensors,
        )
