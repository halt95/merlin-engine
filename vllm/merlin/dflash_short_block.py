# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""DFlash2 drafter passes as short as the drafts the next step verifies
(``MERLIN_MUSE_SHORT_DRAFT``, strict 0/1, default off; needs ``MERLIN_MUSE_ADAPTIVE_W``).

One draft graph per (requests, positions); the block size of the grouped convolutions is read when
the op runs.

The scheduler picks the width ``W`` of the next verify before the drafter runs. A full pass still
computes 16 positions per request and throws the last ``16 - W`` away. A short pass computes ``W``.

What stays equal by construction, for the ``W - 1`` drafts that are verified: the context K/V, the
inputs and positions of the first ``W`` rows, the convolutions (each row reads only earlier rows of
its block), the candidate walk (left to right) and its random draws (keyed by step and position).
What changes: the drafter's attention is not causal, so in a full pass the first rows also see the
mask rows behind them. Drafts can therefore differ, and how many the target accepts has to be
measured (``MERLIN_MUSE_DRAFT_SHADOW``). The served tokens stay the target's own either way.

The same for Qwen 4 (``MERLIN_QWEN4_SHORT_DRAFT``, strict 0/1, default off; needs
``MERLIN_QWEN4_DFLASH_ADAPTIVE_W``): passes of 4 or 6 positions instead of 8 at 3 or more requests.
That drafter's attention is causal, so a row never reads the rows left out and the first ``W - 1``
drafts are the full pass's, up to the rounding of a GEMM with fewer rows. A drafter that is not
causal is refused there.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger

logger = init_logger(__name__)

SWITCH = "MERLIN_MUSE_SHORT_DRAFT"
QWEN4_SWITCH = "MERLIN_QWEN4_SHORT_DRAFT"
SHADOW = "MERLIN_MUSE_DRAFT_SHADOW"
#: Committed tokens logged per step: one more than a full verify can commit.
_TAIL = 17

# Block of the running pass while it is shorter than the drafter's own. Read by the op itself:
# the compiled model holds the block it was traced with as a constant.
_block: list[int] = []


def conv_block_size(native: int) -> int:
    return _block[-1] if _block else native


def _lane_switch(vllm_config: Any) -> str | None:
    """The short-draft switch of the model being served; None without adaptive width."""
    from vllm.merlin import qwen4_adaptive_w

    lane = getattr(vllm_config.speculative_config, qwen4_adaptive_w._LANE_ATTR, None)
    if lane is None:
        return None  # another model, or pipeline stages, where the width stays full
    return {qwen4_adaptive_w.MUSE_SWITCH: SWITCH, qwen4_adaptive_w.SWITCH: QWEN4_SWITCH}.get(lane.switch)


def short_widths(vllm_config: Any) -> tuple[int, ...]:
    """The narrow verify widths that get their own drafter pass; () when off."""
    import vllm.envs as envs
    from vllm.merlin import qwen4_adaptive_w

    if envs.MERLIN_MUSE_DRAFT_SHADOW and not envs.MERLIN_MUSE_SHORT_DRAFT:
        raise ValueError(f"{SHADOW} needs {SWITCH}=1")
    on = {SWITCH: envs.MERLIN_MUSE_SHORT_DRAFT, QWEN4_SWITCH: envs.MERLIN_QWEN4_SHORT_DRAFT}
    if not any(on.values()) or not on.get(_lane_switch(vllm_config)):
        return ()
    spec = vllm_config.speculative_config
    return tuple(w for w in qwen4_adaptive_w.widths(vllm_config) if w <= spec.num_speculative_tokens)


def check_config(adaptive: bool) -> None:
    """Refuse the switch without the widths it depends on (Muse only)."""
    import vllm.envs as envs

    if envs.MERLIN_MUSE_SHORT_DRAFT and not adaptive:
        raise ValueError(f"{SWITCH}=1 needs MERLIN_MUSE_ADAPTIVE_W=1")


def check_qwen4_config(adaptive: bool) -> None:
    """The same for Qwen 4."""
    import vllm.envs as envs

    if envs.MERLIN_QWEN4_SHORT_DRAFT and not adaptive:
        raise ValueError(f"{QWEN4_SWITCH}=1 needs MERLIN_QWEN4_DFLASH_ADAPTIVE_W=1")


class ShortBlockMixin:
    """Mixed into the DFlash2 speculator. ``num_speculative_steps`` (the layout of every per-draft
    buffer) stays K; only ``num_query_per_req`` follows the pass."""

    short_block_widths: tuple[int, ...] = ()
    _short_reqs: dict[int, int] = {}
    _full_block: int | None = None  # the drafter's own block; unset while its __init__ runs
    _shadow_file: Any = None
    _switch: str = SWITCH  # the one that is on, for messages

    def _init_short_block(self, vllm_config: Any) -> None:
        self.short_block_widths = short_widths(vllm_config)
        self._full_block = self.num_query_per_req
        import vllm.envs as envs

        if not self.short_block_widths:
            if envs.MERLIN_QWEN4_SHORT_DRAFT:
                logger.info("%s=1 does nothing here: this model or layout has one verify width", QWEN4_SWITCH)
            return
        from vllm.merlin.qwen4_adaptive_w import max_reqs

        self._switch = _lane_switch(vllm_config) or SWITCH
        if envs.VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD:
            raise ValueError(
                f"{self._switch}=1 cannot be combined with "
                "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=1 (the four-card draft head "
                "plans full K rows per pass; set "
                "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=0 to run short drafter passes)"
            )
        if self._switch == QWEN4_SWITCH and self.requires_non_causal:
            raise ValueError(f"{QWEN4_SWITCH}=1 needs a drafter with causal attention")

        self._short_reqs = {w: max_reqs(vllm_config, w) for w in self.short_block_widths}
        if self.sample_from_anchor or self._full_block != self.num_speculative_steps + 1:
            raise ValueError(f"{self._switch}=1 supports the DFlash2 block of K + 1 positions only")
        logger.info(
            "%s active: the drafter runs %s positions per request where the verify is that narrow, else %d",
            self._switch, list(self.short_block_widths), self._full_block,
        )
        path = envs.MERLIN_MUSE_DRAFT_SHADOW if self._switch == SWITCH else ""
        if path:
            from vllm.distributed import get_tensor_model_parallel_rank

            if get_tensor_model_parallel_rank() == 0:
                self._shadow_file = open(path, "a", encoding="utf-8")  # noqa: SIM115
            self._shadow = True
            logger.warning("%s: every full pass is preceded by the short ones and logged; SLOW, measurement only", SHADOW)

    _shadow = False

    @contextmanager
    def _block_scope(self, width: int):
        if width == self.num_query_per_req:
            yield
            return
        before, self.num_query_per_req = self.num_query_per_req, width
        _block.append(width)
        try:
            yield
        finally:
            _block.pop()
            self.num_query_per_req = before

    def _is_full_pass(self) -> bool:
        return self._full_block in (None, self.num_query_per_req)

    def _pass_width(self, num_drafts: int, num_reqs: int) -> int:
        """Positions for a pass of ``num_drafts``: the narrowest graph that holds them and the batch.
        ``num_reqs`` counts every request of the batch: the drafter also runs for those still reading
        their prompt, which the scheduler leaves out when it picks the verify width."""
        if num_drafts > 0:
            for w in self.short_block_widths:
                if w > num_drafts and num_reqs <= self._short_reqs[w]:
                    return w
        return self._full_block or self.num_query_per_req

    # ---------------------------------------------------------------- hooks of DFlashSpeculator
    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        super().init_cudagraph_manager(cudagraph_mode)
        if not self.short_block_widths or getattr(self, "context_kv_only", False):
            return
        if getattr(getattr(self.vllm_config, "model_config", None), "enforce_eager", False):
            return
        if (
            self.query_cudagraph_manager is None
            or self.query_cudagraph_manager.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        ):
            if cudagraph_mode.decode_mode() != CUDAGraphMode.FULL:
                hint = " (set MERLIN_MUSE_UNIFORM_VERIFY=1)" if self._switch == SWITCH else ""
                raise ValueError(f"{self._switch}=1 needs FULL verify CUDA graphs{hint}")
            backend = getattr(getattr(self, "attn_cg_support", None), "min_cg_attn_backend", None)
            if self._switch == QWEN4_SWITCH:
                raise ValueError(
                    f"{QWEN4_SWITCH}=1 needs a draft attention backend with FULL CUDA graphs (got {backend})"
                )
            raise ValueError(
                f"{SWITCH}=1 needs a draft attention backend with FULL CUDA graphs "
                f"(got {backend}; with FP8 drafter KV leave MERLIN_MUSE_DRAFT_WINDOW unset or 1)"
            )

    def _query_graph_lens(self) -> dict[int, int]:
        lens = {w: min(n, self.max_num_reqs) for w, n in self._short_reqs.items()}
        return {**lens, self.num_query_per_req: self.max_num_reqs}

    def _query_lens_to_warm(self) -> tuple[int, ...]:
        """The start runs full passes only, and Triton keys the input kernel on whether 16 divides the
        row count: until serving starts, each pass also compiles it for a narrow width, which stands
        for all of them. ``preload_boot_kernels`` loads what this compiled."""
        from vllm.merlin import triton_preload

        return () if triton_preload.serving_started() else self.short_block_widths[:1]

    def _num_graph_context_tokens(self, num_reqs: int) -> int:
        if self._is_full_pass():
            return super()._num_graph_context_tokens(num_reqs)
        # A narrow pass mostly follows a narrow verify; rows beyond are stored before the replay.
        return min(num_reqs * self.num_query_per_req, self.max_num_tokens)

    def capture(self) -> None:
        if not self.short_block_widths:
            return super().capture()
        manager = self.query_cudagraph_manager
        everything = manager._capture_descs
        lens = {d.uniform_token_count for descs in everything.values() for d in descs}
        assert lens <= {self._full_block, *self.short_block_widths}, lens
        try:
            for w in (self._full_block, *sorted(self.short_block_widths, reverse=True)):
                manager._capture_descs = {
                    mode: [d for d in descs if d.uniform_token_count == w] for mode, descs in everything.items()
                }
                with self._block_scope(w):
                    super().capture()
        finally:
            manager._capture_descs = everything

    def _generate_draft(
        self, num_reqs, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    ):
        width = self.num_query_per_req
        if self._is_full_pass():
            return super()._generate_draft(
                num_reqs, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
            )
        out = self._run_model(
            num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
        )
        k, n, top = self.num_speculative_steps, width - 1, self.top_k
        rows = self.sample_indices[: num_reqs * k].view(num_reqs, k)[:, :n].reshape(-1)
        hidden = out[rows].view(num_reqs, n, -1)
        ids, unary = self._compute_candidates(hidden.flatten(0, 1))
        ids = ids.view(num_reqs, n, top)
        anchor = self.input_buffers.input_ids[: num_reqs * width : width]
        # .forward: the compiled selector was traced with K steps and has no guards.
        scores = self.model.model.candidate_selector.forward(ids, unary.view_as(ids), hidden, anchor)
        ids, scores, pos, slots = pad_to_k(
            ids, scores, self.sample_pos[: num_reqs * k].view(num_reqs, k),
            self.sample_idx_mapping[: num_reqs * k].view(num_reqs, k),
        )
        self.candidate_sampler.sample(
            ids, scores, num_reqs, pos, slots, self.temperature, self.seeds, self.draft_tokens, self.draft_logits,
            self.use_fp64_gumbel,
        )

    # ---------------------------------------------------------------- measurement
    def _shadow_step(self, dflash: Any, input_batch: Any, num_reqs: int) -> torch.Tensor:
        """The short passes, then the full one (last, so that its drafts and proposal cache are the
        ones verified), and one line per request with all drafts and the newest committed tokens."""
        drafts = {}
        for w in (*self.short_block_widths, self._full_block):
            with self._block_scope(w):
                drafts[w] = dflash(w - 1)[:, : w - 1].clone()
        if self._shadow_file is not None:
            idx = input_batch.idx_mapping[:num_reqs]
            total = self.req_states.total_len.gpu[idx].tolist()
            slots = idx.tolist()
            host = {w: d.tolist() for w, d in drafts.items()}
            for r in range(num_reqs):
                tail = self.req_states.all_token_ids.gpu[slots[r], max(0, total[r] - _TAIL) : total[r]].tolist()
                line = {"req": input_batch.req_ids[r], "len": total[r], "tail": tail}
                line["drafts"] = {str(w): d[r] for w, d in host.items()}
                self._shadow_file.write(json.dumps(line) + "\n")
            self._shadow_file.flush()
        return self.draft_tokens[:num_reqs]


def pad_to_k(ids: torch.Tensor, scores: torch.Tensor, pos: torch.Tensor, slots: torch.Tensor):
    """Lay a short pass out as K steps, the layout of the sampler and of the proposal cache. The
    steps behind the pass get distinct filler candidates; no verify reads them. ``pos`` and
    ``slots`` hold only this pass's steps, the rest is left over from earlier passes."""
    b, n, top = ids.shape
    k = pos.shape[1]
    filler = torch.arange(top, dtype=ids.dtype, device=ids.device).expand(b, k - n, top)
    steps = torch.arange(k, dtype=pos.dtype, device=pos.device)
    return (
        torch.cat([ids, filler], dim=1),
        F.pad(scores, (0, 0, 0, 0, 0, k - n)),
        (pos[:, :1] + steps).reshape(-1),
        slots[:, :1].expand(b, k).reshape(-1),
    )
