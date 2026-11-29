# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Early Engram: the token-only half of Flash Engram ahead of the PP receive.

At one stream the two pipeline stages of the Hy4 Flash quad row never overlap:
a later stage sits in the PP receive while the earlier one computes. Part of
what the later stage then runs depends on the step's tokens only, not on the
hidden states it is waiting for: the n-gram hashes, the Engram table rows,
their key and value projections with the TP sums, the key norms and the value
signal. With ``MERLIN_HY4_ENGRAM_EARLY=1`` a non-first stage computes those
eagerly in ``ModelState.prepare_inputs`` (after the lookback window is
gathered, before the runner waits for the previous stage) into persistent
buffers, and its FULL decode graphs are captured reading the buffers instead
of recomputing them.

Bit-identical by construction: ``FlashEngram.prepare`` and ``.finish`` are the
stock ``forward`` cut in two, the hash call takes the arguments the stock FULL
graph takes (padded token count, padded request offsets), and the buffers keep
each result's dtype. Only the FULL graphs the V2 runner captures read the buffers (the capture
is tied to the metadata ``prepare_attn`` built for it), only FULL replays of a
captured width are staged, and a replay that cannot be staged raises. Eager and
breakable passes (prefill) run the stock code and stage nothing.

Scope: batches of at most ``max_num_seqs * (1 + num_speculative_tokens)``
tokens (the decode shapes). Refused with the disk Engram store and DBO. It
stacks with MERLIN_HY4_ENGRAM_EPILOGUE and MERLIN_HY4_ENGRAM_LOOKUP_NORM: the
staged halves then run the fused operators and stage the value, not the signal.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

WORD = "MERLIN_HY4_ENGRAM_EARLY"


def requested() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(WORD))


def staged_token_cap(vllm_config: Any) -> int:
    """The largest decode batch in tokens: every sequence with its drafts."""
    seqs = int(vllm_config.scheduler_config.max_num_seqs)
    speculative = getattr(vllm_config, "speculative_config", None)
    drafts = int(getattr(speculative, "num_speculative_tokens", 0) or 0)
    return seqs * (1 + drafts)


def check_supported(vllm_config: Any, *, disk: bool) -> None:
    """Refuse the combinations this word does not cover (boot-time, loud)."""
    if disk:
        raise ValueError(f"{WORD} does not support VLLM_E2_PLE_STORE=disk")
    if getattr(getattr(vllm_config, "parallel_config", None), "enable_dbo", False):
        raise ValueError(f"{WORD} does not support DBO")


class EngramEarly:
    """Persistent staging buffers of one PP stage's Engram layers."""

    def __init__(self, slots: int, max_tokens: int):
        self.slots = slots
        self.max_tokens = max_tokens
        self.hashes: torch.Tensor | None = None
        self.keys: list[torch.Tensor] = []
        self.signal: list[torch.Tensor] = []
        self.capture_metadata = None
        self.captured: set[int] = set()

    @property
    def allocated(self) -> bool:
        return self.hashes is not None

    def allocate(
        self, device, dtype, columns: int, channels: int, hidden_size: int
    ) -> None:
        """Called outside graph capture only: these must outlive every graph."""
        if self.allocated:
            return
        assert not is_capturing(device)
        self.hashes = torch.full(
            (self.slots, self.max_tokens, columns), -1, dtype=torch.int32, device=device
        )
        self.keys = [
            torch.zeros(
                (channels, self.max_tokens, hidden_size), dtype=dtype, device=device
            )
            for _ in range(self.slots)
        ]
        self.signal = [
            torch.zeros(
                (self.max_tokens, hidden_size), dtype=torch.float32, device=device
            )
            for _ in range(self.slots)
        ]

    def covers(self, tokens: int) -> bool:
        return 0 < tokens <= self.max_tokens

    def reads_staged(self, input_ids: torch.Tensor) -> bool:
        """True while a FULL graph is being captured for a covered batch."""
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        return (
            self.allocated
            and self.covers(input_ids.numel())
            and self.capture_metadata is not None
            and is_capturing(input_ids.device)
            and is_forward_context_available()
            and get_forward_context().attn_metadata is self.capture_metadata
        )

    def store(self, slot: int, tokens: int, keys, signal) -> None:
        target = self.keys[slot]
        for channel, key in enumerate(keys):
            if key.dtype != target.dtype or key.shape != target[channel, :tokens].shape:
                raise RuntimeError(f"{WORD}: Engram key layout changed")
            target[channel, :tokens].copy_(key)
        if signal.dtype != torch.float32:
            raise RuntimeError(f"{WORD}: Engram signal dtype changed")
        self.signal[slot][:tokens].copy_(signal)

    def load(self, slot: int, tokens: int):
        return self.keys[slot][:, :tokens], self.signal[slot][:tokens]

    def note_capture(self, tokens: int) -> None:
        self.capture_metadata = None
        if tokens not in self.captured:
            self.captured.add(tokens)
            logger.info(
                "HY4 Engram early: FULL graph for %d tokens reads the staged "
                "token-only half (%s=1, %d Engram layers on this stage)",
                tokens,
                WORD,
                self.slots,
            )


def is_capturing(device) -> bool:
    """A plain ``torch.cuda.graph`` capture (FULL), not a breakable segment."""
    if torch.device(device).type != "cuda":
        return False
    if not torch.cuda.is_current_stream_capturing():
        return False
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    return not BreakableCUDAGraphCapture.is_active()


def stage_of(model: Any):
    """``(HYV4FlashModel, its EngramEarly)`` of a served model; early may be None."""
    flash = getattr(model, "model", None)
    return flash, getattr(flash, "engram_early", None)


def stage_before_receive(model: Any, input_batch: Any, model_inputs: dict) -> bool:
    """Stage the live batch; True when the buffers were refreshed.

    Mirrors the arguments of the stock FULL graph: the padded token count, the
    padded request offsets and the persistent lookback buffer.
    """
    flash, early = stage_of(model)
    if early is None:
        return False
    tokens = int(input_batch.num_tokens_after_padding)
    lookback = model_inputs.get("lookback_token_ids")
    input_ids = input_batch.input_ids
    if not early.covers(tokens):
        return False
    if lookback is None or input_ids is None:
        raise RuntimeError(f"{WORD}: missing token inputs for FULL replay")
    positions = model_inputs.get("positions")
    if positions is None:
        positions = input_batch.positions
    requests = int(input_batch.num_reqs_after_padding)
    flash.stage_engram(
        input_ids[:tokens],
        positions[:tokens],
        lookback,
        input_batch.query_start_loc[: requests + 1],
        tokens,
    )
    return True


_STATE_CLS: dict[type, type] = {}


def early_model_state_cls(base: type) -> type:
    """``base`` with the staging call at the end of ``prepare_inputs``."""
    cls = _STATE_CLS.get(base)
    if cls is None:

        class Hy4EngramEarlyModelState(base):  # type: ignore[misc, valid-type]
            _engram_batch = None

            def prepare_attn(
                self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                attn_groups, kv_cache_config, for_capture=False, *args, **kwargs,
            ):
                from vllm.config import CUDAGraphMode

                metadata = super().prepare_attn(
                    input_batch, cudagraph_mode, block_tables, slot_mappings,
                    attn_groups, kv_cache_config, for_capture, *args, **kwargs,
                )
                _, early = stage_of(self.model)
                self._engram_batch = None
                if early is not None:
                    # V2 builds FULL capture metadata in NONE runtime mode.
                    capturing = for_capture and cudagraph_mode == CUDAGraphMode.NONE
                    early.capture_metadata = metadata if capturing else None
                    if (
                        cudagraph_mode == CUDAGraphMode.FULL
                        and input_batch.num_tokens_after_padding in early.captured
                    ):
                        self._engram_batch = input_batch
                return metadata

            def prepare_inputs(self, input_batch, req_states):
                model_inputs = super().prepare_inputs(input_batch, req_states)
                if self._engram_batch is input_batch:
                    self._engram_batch = None
                    filled = stage_before_receive(self.model, input_batch, model_inputs)
                    if not filled:
                        raise RuntimeError(f"{WORD}: FULL replay was not staged")
                return model_inputs

        cls = _STATE_CLS[base] = Hy4EngramEarlyModelState
    return cls
