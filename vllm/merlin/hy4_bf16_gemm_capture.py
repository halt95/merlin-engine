# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Untimed eager worker extension. Never enable on a timed serving boot."""

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from vllm.merlin.hy4_bf16_gemm import (
    BMM_ROUTES, LINEAR_ROUTES, SUFFIXES, bmm_key, linear_key,
)


def _verify_batch(input_batch, include_skinny=False):
    # DCP can classify speculative verification as attention prefill.
    if input_batch.has_prefill:
        return False
    return include_skinny or input_batch.num_draft_tokens > 0


def _capture_forward(state):
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    return metadata is not None and (
        metadata is state["verify_metadata"] or state["in_draft_verify"]
    )


class CaptureWorker:
    def hy4_capture_start(self, directory, checkpoint_id, include_skinny=False):
        from vllm.merlin.envs import read_registered
        assert not read_registered("MERLIN_HY4_BF16_GEMM")
        assert not hasattr(self, "_hy4_capture"), "Capture already active"
        skinny_max_m = 0
        skinny_shapes = ()
        skinny_suffixes = ()
        if include_skinny:
            from vllm.merlin.hy4_skinny_gemm import (
                HY4_SKINNY_MAX_M,
                HY4_SKINNY_SHAPES,
                HY4_SKINNY_SUFFIXES,
            )

            skinny_max_m = HY4_SKINNY_MAX_M
            skinny_shapes = HY4_SKINNY_SHAPES
            skinny_suffixes = HY4_SKINNY_SUFFIXES
        runner = self.model_runner
        model_state, speculator = runner.model_state, runner.speculator
        self._hy4_capture = {
            "directory": directory, "checkpoint_id": checkpoint_id,
            "prompt": "", "cases": {}, "linear": F.linear, "bmm": torch.bmm,
            "prepare_attn": model_state.prepare_attn, "verify_metadata": None,
            "propose": speculator.propose if speculator is not None else None,
            "in_draft_verify": False,
            "include_skinny": bool(include_skinny),
            "skinny_max_m": skinny_max_m,
            "skinny_shapes": skinny_shapes,
            "skinny_suffixes": skinny_suffixes,
        }
        state = self._hy4_capture

        def capture_prepare_attn(input_batch, *args, **kwargs):
            metadata = state["prepare_attn"](input_batch, *args, **kwargs)
            state["verify_metadata"] = (
                metadata
                if _verify_batch(input_batch, state["include_skinny"])
                else None
            )
            return metadata

        def capture_propose(input_batch, *args, **kwargs):
            # The eager drafter creates its own forward context on the last PP rank.
            state["in_draft_verify"] = _verify_batch(
                input_batch, state["include_skinny"]
            )
            try:
                return state["propose"](input_batch, *args, **kwargs)
            finally:
                state["in_draft_verify"] = False

        def capture_linear(x, w, bias=None):
            layer = sys._getframe(1).f_locals.get("layer")
            name = getattr(layer, "prefix", "")
            y = state["linear"](x, w, bias)
            if bias is None:
                matched_bf16 = (
                    name.endswith(SUFFIXES)
                    and LINEAR_ROUTES.get(linear_key(x, w)) is not None
                )
                matched_skinny = False
                if state["include_skinny"] and not matched_bf16:
                    matched_skinny = (
                        x.ndim == 2
                        and w.ndim == 2
                        and 1 <= x.shape[0] <= state["skinny_max_m"]
                        and x.shape[1] == w.shape[1]
                        and name.endswith(state["skinny_suffixes"])
                        and (w.shape[0], w.shape[1]) in state["skinny_shapes"]
                    )
                if matched_bf16 or matched_skinny:
                    self._hy4_record("linear", name, x, w, y)
            return y

        def capture_bmm(x, w, *, out=None, **kwargs):
            owner = sys._getframe(1).f_locals.get("self")
            name = getattr(owner, "layer_name", "")
            y = (state["bmm"](x, w, **kwargs) if out is None
                 else state["bmm"](x, w, out=out, **kwargs))
            if name and BMM_ROUTES.get(bmm_key(x, w)) is not None:
                self._hy4_record("bmm", name, x, w, y)
            return y

        model_state.prepare_attn = capture_prepare_attn
        if speculator is not None:
            speculator.propose = capture_propose
        F.linear, torch.bmm = capture_linear, capture_bmm
        return self.rank

    def hy4_capture_prompt(self, prompt_id):
        self._hy4_capture["prompt"] = prompt_id

    def _hy4_record(self, kind, name, x, w, y):
        state = self._hy4_capture
        if not state["prompt"] or not _capture_forward(state):
            return
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("HY4 capture requires eager execution")
        if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
            return
        key = (kind, name, tuple(x.shape), tuple(w.shape),
               tuple(x.stride()), tuple(w.stride()), tuple(y.stride()))
        case = state["cases"].get(key)
        if case is None:
            case = {
                "schema": 1, "kind": kind, "name": name, "rank": self.rank,
                "base": "a040361fd9", "checkpoint_id": state["checkpoint_id"],
                "real_decode": True, "x_stride": x.stride(),
                "w_stride": w.stride(), "y_stride": y.stride(),
                "weight": w.detach().to("cpu", copy=True), "samples": [],
                "bf16_reduced": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            }
            state["cases"][key] = case
        if sum(s["prompt"] == state["prompt"] for s in case["samples"]) < 4:
            case["samples"].append({
                "prompt": state["prompt"],
                "x": x.detach().to("cpu", copy=True),
                "stock": y.detach().to("cpu", copy=True),
            })

    def hy4_capture_stop(self):
        state = self._hy4_capture
        F.linear, torch.bmm = state["linear"], state["bmm"]
        runner = self.model_runner
        runner.model_state.prepare_attn = state["prepare_attn"]
        if runner.speculator is not None:
            runner.speculator.propose = state["propose"]
        try:
            root = Path(state["directory"]) / f"rank{self.rank}"
            root.mkdir(parents=True, exist_ok=False)
            for i, case in enumerate(state["cases"].values()):
                torch.save(case, root / f"{i:04d}.pt")
            return {"rank": self.rank, "cases": len(state["cases"])}
        finally:
            del self._hy4_capture
