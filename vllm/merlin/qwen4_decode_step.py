# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen4 decode-step switches that change launch layout only, never arithmetic.

``MERLIN_QWEN4_GDN_BA_OVERLAP`` (strict 0/1, default 1): every official Qwen 4
(``qwen4`` / ``qwen4_moe``) GDN layer
runs ``in_proj_ba`` on the aux stream while ``in_proj_qkvz`` runs on the
current stream, through the existing ``VLLM_GDN_BA_AUX_STREAM`` path
(``qwen_gdn_in_proj_ba_aux``). On the 2x3090 TP2 profile (2026-12-04) the ba
GEMM is a 2-block cuBLAS kernel (N = 32 per rank, K = 2048) that takes 14.3 us
serially after qkvz on each of the 30 GDN layers. Same kernels, same ready
input, disjoint fresh outputs, join before use: bit-identical by construction.
``VLLM_GDN_BA_AUX_STREAM`` keeps its meaning for every other model.

Flash-Next (``qwen4_exp``) stays serial by default (as in 3.0.2.4) and opts
in to ``MERLIN_QWEN4_GDN_BA_OVERLAP`` only when the switch is set explicitly to
``1``. Building a Qwen4 or Flash-Next GDN layer sets ``qwen4_built()``;
``qwen4_official_built()`` is true only for the official Qwen 4 types, and the
other Qwen4-only switches use it to stay scoped.
"""

from __future__ import annotations

import os

from vllm.flashnext_family import CANONICAL_MODEL_TYPES, is_official_qwen4_model_type

# Set when a Qwen4 GDN layer is built in this process (the first decoder layer
# is GDN).
_QWEN4_BUILT = False
# The model_type of that layer's config (the sm_86 switches in qwen4_sm86_kernels
# apply to the official Qwen 4 types and leave the qwen4_exp Flash-Next family out).
_QWEN4_MODEL_TYPE = ""


def _is_qwen4(config) -> bool:
    model_type = str(getattr(config, "model_type", "") or "")
    return model_type.startswith("qwen4")


def qwen4_built() -> bool:
    return _QWEN4_BUILT


def _current_model_type() -> str | None:
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    model_config = getattr(cfg, "model_config", None)
    text = getattr(model_config, "hf_text_config", None)
    if text is None:
        return None
    return str(getattr(text, "model_type", "") or "")


def official_qwen4_process() -> bool | None:
    """True/False when the vLLM config being built is/is not an official Qwen 4
    (``qwen4`` / ``qwen4_moe`` family; Flash-Next ``qwen4_exp`` is not), None
    when no config is set (unit tests that build a layer directly). Lets a
    switch decide at layer init without relying on a GDN layer having been
    built first (a PP rank can start on a full-attention layer)."""
    model_type = _current_model_type()
    if model_type is None:
        return None
    return is_official_qwen4_model_type(model_type)


def qwen4_exp_process() -> bool:
    """True when the vLLM config being built is the Flash-Next ``qwen4_exp``
    family."""
    model_type = _current_model_type()
    return bool(model_type) and model_type.startswith(CANONICAL_MODEL_TYPES[0])


def flash_next_opted_in(name: str) -> bool:
    """True when this is a Flash-Next process and the environment sets the
    switch ``name`` to 1: its default (on for official Qwen 4) does not count."""
    return qwen4_exp_process() and os.environ.get(name) == "1"


def qwen4_official_built() -> bool:
    """A Qwen 4 (``qwen4``/``qwen4_moe`` family) GDN layer was built here; the
    Flash-Next ``qwen4_exp`` family does not count."""
    return _QWEN4_BUILT and is_official_qwen4_model_type(_QWEN4_MODEL_TYPE)


def gdn_ba_overlap_requested(config) -> bool:
    """True when the GDN layer built from ``config`` requests the aux-stream
    overlap: official Qwen 4 uses MERLIN_QWEN4_GDN_BA_OVERLAP (default on,
    =0 opts out); Flash-Next (``qwen4_exp`` family) keeps the 3.0.2.4 serial
    order unless MERLIN_QWEN4_GDN_BA_OVERLAP=1 is set explicitly. Eligibility
    and the split-K refusal stay in ``resolve_ba_aux_stream``."""
    if not _is_qwen4(config):
        return False
    global _QWEN4_BUILT, _QWEN4_MODEL_TYPE
    _QWEN4_BUILT = True
    _QWEN4_MODEL_TYPE = str(getattr(config, "model_type", "") or "")
    if os.environ.get("MERLIN_QWEN4_MOE_ALIGN_FUSED_512") == "1":
        from vllm.merlin.qwen4_moe_align import report_align_512_status

        report_align_512_status()
    import vllm.envs as envs

    enabled = bool(envs.MERLIN_QWEN4_GDN_BA_OVERLAP)
    if is_official_qwen4_model_type(_QWEN4_MODEL_TYPE):
        return enabled
    return enabled and os.environ.get("MERLIN_QWEN4_GDN_BA_OVERLAP") == "1"


_BA_OVERLAP_LOGGED = False


def note_gdn_ba_overlap(config, active: bool) -> None:
    """Say once whether the Flash-Next opt-in runs. ``active`` is the layer's
    resolved decision (``resolve_ba_aux_stream``). Silent for official Qwen 4,
    other models and an unset or off switch."""
    global _BA_OVERLAP_LOGGED
    model_type = str(getattr(config, "model_type", "") or "")
    if not (
        model_type.startswith(CANONICAL_MODEL_TYPES[0])
        and os.environ.get("MERLIN_QWEN4_GDN_BA_OVERLAP") == "1"
    ):
        return
    from vllm.logger import init_logger

    logger = init_logger(__name__)
    if not active:
        from vllm.merlin.stand_down import stand_down

        stand_down(
            logger,
            "MERLIN_QWEN4_GDN_BA_OVERLAP",
            "it needs CUDA, an aux stream and no micro-batching",
            "the serial GDN input projections",
        )
    elif not _BA_OVERLAP_LOGGED:
        _BA_OVERLAP_LOGGED = True
        logger.info(
            "MERLIN_QWEN4_GDN_BA_OVERLAP=1: Flash-Next GDN in_proj_ba runs on "
            "the aux stream."
        )
