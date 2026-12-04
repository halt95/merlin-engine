# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Host-retained prompt scoring and a per-step GPU tensor budget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import vllm.envs as envs
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request
    from vllm.v1.outputs import LogprobsTensors


logger = init_logger(__name__)

LEGACY_SCORE_CHUNK_SIZE = 128
# A fitted chunk keeps top-20 requests (OpenAI's top_logprobs cap) admissible.
FIT_NUM_LOGPROBS = 20


@dataclass(frozen=True)
class PromptLogprobsBudget:
    vocab_size: int
    chunk_size: int
    logits_element_size: int
    max_num_batched_tokens: int
    tensor_parallel_size: int = 1
    tensor_budget_bytes: int = 384 * 1024**2
    use_v2_model_runner: bool = False
    logits_mode: bool = False
    rows: int = field(init=False)
    workspace: int = field(init=False)
    # ``chunk_size`` when its top-20 bound fits; otherwise the largest row
    # count (>= 1) whose bound fits, or one row if no row fits.
    effective_chunk_size: int = field(init=False)

    def _workspace(self, rows: int) -> int:
        alignment = 64 * self.tensor_parallel_size
        padded_vocab = (self.vocab_size + alignment - 1) // alignment * alignment
        # Projection can hold three TP local/gather/layout buffers.
        workspace = 3 * rows * padded_vocab * self.logits_element_size
        if not self.use_v2_model_runner:
            score_rows = min(rows, LEGACY_SCORE_CHUNK_SIZE)
            # BF16 log_softmax(dtype=float32) creates an FP32 input copy
            # and output while the full projection remains live. Charge the
            # same conservative conversion peak for other non-FP32 heads.
            score_bytes = 4
            if not self.logits_mode and self.logits_element_size != 4:
                score_bytes += 4
            scoring_workspace = padded_vocab * (
                rows * self.logits_element_size + score_rows * score_bytes
            )
            workspace = max(workspace, scoring_workspace)
        return workspace

    def _bound(self, rows: int, num_logprobs: int | None, fixed_width: int) -> int:
        temporary = rows * fixed_width * (8 + self.logits_element_size + 4)
        if num_logprobs is not None:
            k = self.vocab_size if num_logprobs == -1 else num_logprobs
            row_bytes = (k + 1) * 12 + 8
            temporary += 2 * self.max_num_batched_tokens * row_bytes
            temporary += rows * k * (max(self.logits_element_size, 4) + 8)
        # Reserve separate allowances for the maximum top-k and fixed-ID
        # widths, which can come from different concurrently scheduled requests.
        return self._workspace(rows) + 2 * temporary

    def __post_init__(self) -> None:
        rows = min(self.chunk_size, self.max_num_batched_tokens)
        effective = self.chunk_size
        if self._bound(rows, FIT_NUM_LOGPROBS, 0) > self.tensor_budget_bytes:
            # Monotonic in rows. If one row does not fit, validate() refuses
            # scoring per request; startup never fails.
            lo, hi = 1, rows
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._bound(mid, FIT_NUM_LOGPROBS, 0) <= self.tensor_budget_bytes:
                    lo = mid
                else:
                    hi = mid - 1
            rows = effective = lo
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "effective_chunk_size", effective)
        object.__setattr__(self, "workspace", self._workspace(rows))

    @property
    def chunk_reduced(self) -> bool:
        return self.effective_chunk_size != self.chunk_size

    def memory_bound(self, num_logprobs: int | None, fixed_width: int = 0) -> int:
        """Bound a whole scheduler step; retained results reside on the host.

        Workspace covers TP projection buffers and the legacy conversion/
        softmax peak separately. Count both sides of batch output concatenation
        and top-k temporaries. Fixed-ID requests transfer one chunk at a time.
        Backend scratch and allocator fragmentation require a measurement on the target GPU.
        """
        return self._bound(self.rows, num_logprobs, fixed_width)

    def validate(self, params: SamplingParams) -> None:
        fixed_ids = params.prompt_logprob_token_ids
        bound = self.memory_bound(
            params.prompt_logprobs,
            fixed_ids.shape[1] if fixed_ids is not None else 0,
        )
        if bound > self.tensor_budget_bytes:
            parameter = (
                "prompt_logprobs"
                if params.prompt_logprobs is not None
                else "prompt_logprob_token_ids"
            )
            raise VLLMValidationError(
                f"{parameter} per-step prompt-scoring tensor bound is "
                f"{bound} bytes, exceeding the {self.tensor_budget_bytes}-byte "
                f"({self.tensor_budget_bytes / 1024**2:g} MiB) limit. "
                "Reduce the requested score count or "
                "VLLM_MERLIN_PROMPT_LOGPROBS_CHUNK_SIZE, or calibrate "
                "VLLM_MERLIN_PROMPT_LOGPROBS_TENSOR_BUDGET_MIB. "
                "Prompt length and the KV pin do not need to change.",
                parameter=parameter,
                value=bound,
            )


def prompt_logprobs_budget_from_config(
    config: VllmConfig,
) -> PromptLogprobsBudget | None:
    if config.model_config.runner_type != "generate":
        return None
    model = config.model_config
    budget = PromptLogprobsBudget(
        vocab_size=model.get_vocab_size(),
        chunk_size=envs.VLLM_MERLIN_PROMPT_LOGPROBS_CHUNK_SIZE,
        logits_element_size=(model.head_dtype or model.dtype).itemsize,
        max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
        tensor_parallel_size=config.parallel_config.tensor_parallel_size,
        use_v2_model_runner=config.use_v2_model_runner,
        logits_mode=model.logprobs_mode in ("raw_logits", "processed_logits"),
        tensor_budget_bytes=(
            envs.VLLM_MERLIN_PROMPT_LOGPROBS_TENSOR_BUDGET_MIB * 1024**2
        ),
    )
    if budget.chunk_reduced:
        logger.warning_once(
            "Prompt-scoring chunk reduced from %d to %d rows for the top-20 "
            "tensor bound (%d bytes; budget %d bytes, vocab %d, %d-byte head).",
            budget.chunk_size,
            budget.effective_chunk_size,
            budget.memory_bound(FIT_NUM_LOGPROBS),
            budget.tensor_budget_bytes,
            budget.vocab_size,
            budget.logits_element_size,
        )
    return budget


def prompt_logprobs_chunk_size(config: VllmConfig) -> int:
    """Projection rows per scoring chunk; the workers and admission share it."""
    budget = prompt_logprobs_budget_from_config(config)
    if budget is None:
        return envs.VLLM_MERLIN_PROMPT_LOGPROBS_CHUNK_SIZE
    return budget.effective_chunk_size


# Dtypes of the retained tensors: token ids int64, FP32 scores, int64 ranks. The
# worker pins them on CUDA, and the pinned host allocator rounds each block up
# to a power of two, so every tensor is charged at its rounded size (an upper
# bound for unpinned memory too).
_ID_BYTES = 8
_SCORE_BYTES = 4
_RANK_BYTES = 8
# Fixed-ID scoring keeps FP32 scores plus an int64 ID copy and a bool pad copy.
_FIXED_ID_TENSOR_BYTES = (4, 8, 1)


def _pinned_size(nbytes: int) -> int:
    """Bytes the pinned host allocator reserves for an ``nbytes`` tensor."""
    return 1 << (nbytes - 1).bit_length() if nbytes > 0 else 0


def prompt_score_host_bytes(
    params: SamplingParams | None,
    num_prompt_tokens: int,
    vocab_size: int,
    replicas: int = 1,
) -> int:
    """Upper bound of the host bytes one request's retained prompt scores take.

    Zero for a request that does not score its prompt. It is the preallocated
    result of every worker that scores (``replicas``: one per tensor-parallel
    rank), each tensor at its pinned-allocator size. The engine-side tensors
    only: the frontend's decoded copy is outside this count.
    """
    if params is None:
        return 0
    rows = max(num_prompt_tokens - 1, 0)
    total = 0
    if params.prompt_logprobs is not None and rows:
        k = vocab_size if params.prompt_logprobs == -1 else params.prompt_logprobs
        width = k + 1
        total += _pinned_size(rows * width * _ID_BYTES)
        total += _pinned_size(rows * width * _SCORE_BYTES)
        total += _pinned_size(rows * _RANK_BYTES)
    fixed_ids = params.prompt_logprob_token_ids
    if fixed_ids is not None:
        total += sum(
            _pinned_size(int(fixed_ids.size) * b) for b in _FIXED_ID_TENSOR_BYTES
        )
    return total * max(replicas, 1)


class HostScoreBudget:
    """Host-byte budget for retained prompt scores (scheduler side).

    A scoring request reserves its bytes when the scheduler admits it and gives
    them back as soon as its scores have been handed to the output (or when it
    finishes, aborts, errors, or ends a streaming turn, whichever is first). A
    request that does not fit the remainder waits. One bigger than the whole
    budget is admitted alone, when nothing else holds bytes. Nothing is refused.

    Waiting is per scheduling pass. ``begin_pass`` clears the waiter set; within
    the pass, the first scoring request the budget refuses holds back every
    later scoring request the queue presents (so a large request is not
    overtaken forever), and the refused ones are the pass's waiters. A request
    an earlier admission gate (blocked-wait, stale output, LoRA, ...) skips
    never reaches the budget, so it is no waiter and blocks nobody. Scoring
    requests are therefore served in the order the queue presents them: arrival
    order under the FCFS policy, the priority order under the priority policy.

    The reservation is transactional: ``try_admit`` may take bytes before the
    later admission gates have run, and ``settle`` returns the bytes of every
    request those gates then kept out. The scheduler settles before it judges
    the next request (so a request skipped by a later gate never holds bytes
    against the ones behind it in the same pass) and again at the end of the
    pass, so an idle request never holds any.
    """

    def __init__(self, total_bytes: int, vocab_size: int, replicas: int = 1) -> None:
        if total_bytes <= 0:
            raise ValueError("host score budget must be positive")
        self.total_bytes = total_bytes
        self.vocab_size = vocab_size
        self.replicas = replicas
        self.held_bytes = 0
        self._held: dict[str, int] = {}
        self._delivered: set[str] = set()
        self._tentative: set[str] = set()
        # Requests the budget refused in the current pass: request id -> bytes.
        self._waiting: dict[str, int] = {}
        self._blocked = False
        self._announced: set[str] = set()

    @property
    def num_waiting(self) -> int:
        return len(self._waiting)

    def is_waiting(self, request_id: str) -> bool:
        return request_id in self._waiting

    def holds(self, request_id: str) -> bool:
        return request_id in self._held

    def begin_pass(self) -> None:
        """Start of an admission pass: nobody is waiting on the budget yet."""
        self._waiting.clear()
        self._blocked = False

    def _need(self, request: Request) -> int:
        return prompt_score_host_bytes(
            request.sampling_params,
            request.num_prompt_tokens,
            self.vocab_size,
            self.replicas,
        )

    def try_admit(self, request: Request) -> bool:
        """Whether ``request`` may be scheduled now; reserves on the first yes."""
        request_id = request.request_id
        if request_id in self._held or request_id in self._delivered:
            return True
        need = self._need(request)
        if need <= 0:
            return True
        fits = self.held_bytes == 0 or self.held_bytes + need <= self.total_bytes
        if self._blocked or not fits:
            if request_id not in self._announced:
                self._announced.add(request_id)
                logger.info(
                    "Prompt-scoring request %s waits for host score budget: needs "
                    "%d bytes, %d of %d held.",
                    request_id,
                    need,
                    self.held_bytes,
                    self.total_bytes,
                )
            self._blocked = True
            self._waiting[request_id] = need
            return False
        self._held[request_id] = need
        self._tentative.add(request_id)
        self.held_bytes += need
        return True

    def settle(self, is_scheduled: Callable[[str], bool]) -> None:
        """Return the bytes of every request reserved since the last settle that
        the later gates did not schedule. Reservations held from before (earlier
        iterations or passes) are never touched."""
        for request_id in list(self._tentative):
            if not is_scheduled(request_id):
                self.release(request_id)
        self._tentative.clear()

    def mark_delivered(self, request_id: str) -> None:
        """The request's scores were handed to the output: give the bytes back.
        Later admissions of the same request (after preemption) take none."""
        if request_id in self._held:
            self.held_bytes -= self._held.pop(request_id)
            self._tentative.discard(request_id)
            self._delivered.add(request_id)

    def release(self, request_id: str) -> None:
        """Forget the request entirely (finish, abort, error, end of turn);
        safe to call any number of times."""
        self._waiting.pop(request_id, None)
        self._announced.discard(request_id)
        self._tentative.discard(request_id)
        self._delivered.discard(request_id)
        self.held_bytes -= self._held.pop(request_id, 0)


def host_score_budget_from_config(config: VllmConfig) -> HostScoreBudget | None:
    """The scheduler's host score budget, or ``None`` when it is off (0)."""
    mib = envs.VLLM_MERLIN_PROMPT_LOGPROBS_HOST_BUDGET_MIB
    if mib <= 0 or config.model_config.runner_type != "generate":
        return None
    return HostScoreBudget(
        mib * 1024**2,
        config.model_config.get_vocab_size(),
        config.parallel_config.tensor_parallel_size,
    )


def prompt_logprobs_to_host(
    logprobs: LogprobsTensors, *, pin_memory: bool = False
) -> LogprobsTensors:
    """Start compact, non-blocking host copies of one request's slice.

    Host values are valid only after the step's AsyncOutput copy event. The
    device sources may be freed at once: the caching allocator reuses them only
    behind the copy on the same stream.
    """
    import torch

    from vllm.v1.outputs import LogprobsTensors

    def copy(tensor: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            tensor.shape,
            dtype=tensor.dtype,
            pin_memory=pin_memory and tensor.device.type == "cuda",
        )
        return out.copy_(tensor.contiguous(), non_blocking=True)

    return LogprobsTensors(
        copy(logprobs.logprob_token_ids),
        copy(logprobs.logprobs),
        copy(logprobs.selected_token_ranks),
    )


class PromptScoreBuffer:
    """One preallocated host result for a chunked prompt's retained scores.

    Each partial is copied straight into the next rows, so no second buffer
    holds the whole result when the prompt finishes. A partial that does not
    fit (more rows than planned, another width or dtype) is copied standalone
    and the buffer stops joining: ``result()`` is then ``None`` and the caller
    concatenates the partials as before.
    """

    __slots__ = ("capacity", "filled", "token_ids", "scores", "ranks", "_joins")

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.filled = 0
        self.token_ids: torch.Tensor | None = None
        self.scores: torch.Tensor | None = None
        self.ranks: torch.Tensor | None = None
        self._joins = capacity > 0

    def append(
        self, logprobs: LogprobsTensors, *, pin_memory: bool = False
    ) -> LogprobsTensors:
        """Start the non-blocking copies of one slice; return its host rows."""
        import torch

        from vllm.v1.outputs import LogprobsTensors

        rows = logprobs.logprobs.shape[0]
        if self._joins and self.token_ids is None:
            pin = pin_memory and logprobs.logprobs.device.type == "cuda"
            width = logprobs.logprobs.shape[1]
            self.token_ids = torch.empty(
                (self.capacity, width),
                dtype=logprobs.logprob_token_ids.dtype,
                pin_memory=pin,
            )
            self.scores = torch.empty(
                (self.capacity, width), dtype=logprobs.logprobs.dtype, pin_memory=pin
            )
            self.ranks = torch.empty(
                (self.capacity,),
                dtype=logprobs.selected_token_ranks.dtype,
                pin_memory=pin,
            )
        if (
            not self._joins
            or self.token_ids is None
            or self.scores is None
            or self.ranks is None
            or self.filled + rows > self.capacity
            or logprobs.logprobs.shape[1] != self.scores.shape[1]
            or logprobs.logprobs.dtype != self.scores.dtype
            or logprobs.logprob_token_ids.dtype != self.token_ids.dtype
            or logprobs.selected_token_ranks.dtype != self.ranks.dtype
        ):
            self._joins = False
            return prompt_logprobs_to_host(logprobs, pin_memory=pin_memory)
        window = slice(self.filled, self.filled + rows)
        self.token_ids[window].copy_(
            logprobs.logprob_token_ids.contiguous(), non_blocking=True
        )
        self.scores[window].copy_(logprobs.logprobs.contiguous(), non_blocking=True)
        self.ranks[window].copy_(
            logprobs.selected_token_ranks.contiguous(), non_blocking=True
        )
        self.filled += rows
        return LogprobsTensors(
            self.token_ids[window], self.scores[window], self.ranks[window]
        )

    def result(self) -> LogprobsTensors | None:
        """The joined host rows, or ``None`` if any partial did not join."""
        from vllm.v1.outputs import LogprobsTensors

        if not self._joins or self.token_ids is None:
            return None
        assert self.scores is not None and self.ranks is not None
        rows = slice(0, self.filled)
        return LogprobsTensors(
            self.token_ids[rows], self.scores[rows], self.ranks[rows]
        )


class PendingPromptLogprobs:
    """Host partials of a finished prompt whose copies may still be in flight."""

    __slots__ = ("partials", "joined")

    def __init__(
        self,
        partials: list[LogprobsTensors],
        joined: LogprobsTensors | None = None,
    ) -> None:
        self.partials = tuple(partials)
        # The partials as one preallocated buffer, when they were written into one.
        self.joined = joined

    def to_cpu_nonblocking(self) -> PendingPromptLogprobs:
        return self

    def resolve(self) -> LogprobsTensors:
        from vllm.v1.outputs import LogprobsTensors

        if self.joined is not None:
            return self.joined
        return LogprobsTensors.cat(self.partials)


def resolve_prompt_logprobs(
    prompt_logprobs: dict[str, LogprobsTensors | PendingPromptLogprobs | None],
) -> dict[str, LogprobsTensors | None]:
    """Concatenate pending partials; call only after the output copy event."""
    return {
        req_id: value.resolve() if isinstance(value, PendingPromptLogprobs) else value
        for req_id, value in prompt_logprobs.items()
    }


def score_legacy_prompt_chunks(
    runner,
    hidden_states: torch.Tensor,
    req_id: str,
    num_logits: int,
) -> None:
    """Copy chunked scores into the legacy runner's existing host buffers."""
    import torch

    request = runner.requests[req_id]
    output = request.in_progress_prompt_logprobs_cpu
    start_idx = request.num_computed_tokens
    req_idx = runner.input_batch.req_id_to_index[req_id]
    offset = runner.query_start_loc.np[req_idx].item()
    num_logprobs = runner.num_prompt_logprobs[req_id]
    for start in range(0, num_logits, runner.prompt_logprobs_chunk_size):
        end = min(start + runner.prompt_logprobs_chunk_size, num_logits)
        logits = runner.model.compute_logits(
            hidden_states[offset + start : offset + end]
        )
        # Keep the projection cap independent of legacy FP32 scoring storage.
        for score_start in range(0, end - start, LEGACY_SCORE_CHUNK_SIZE):
            score_end = min(score_start + LEGACY_SCORE_CHUNK_SIZE, end - start)
            a, b = start + score_start, start + score_end
            chunk_logits = logits[score_start:score_end]
            targets = torch.tensor(
                request.prompt_token_ids[start_idx + 1 + a : start_idx + 1 + b],
                dtype=torch.int64,
                device=runner.device,
            )
            if runner.model_config.logprobs_mode in ("raw_logits", "processed_logits"):
                scores = chunk_logits.to(torch.float32)
            else:
                scores = runner.sampler.compute_logprobs(chunk_logits)
            token_ids, logprobs, ranks, *_ = runner.sampler.gather_logprobs(
                scores, num_logprobs, targets
            )
            chunk_slice = slice(start_idx + a, start_idx + b)
            # Complete each host copy before allocating the next score chunk.
            output.logprob_token_ids[chunk_slice].copy_(token_ids)
            output.logprobs[chunk_slice].copy_(logprobs)
            output.selected_token_ranks[chunk_slice].copy_(ranks)
            del chunk_logits, scores, token_ids, logprobs, ranks, targets
        del logits
