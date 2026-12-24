# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen 4 kernel launch switches for sm_86 (RTX 3090).

All four are strict 0/1. SM86_QSA_DECODE and QSA_PAD_ZERO default on;
GDN_PREFILL and QSA_E4M3_FOLD default off. They act only in a process that
built a Qwen 4 GDN layer (``qwen4_decode_step.qwen4_official_built``: the ``qwen4`` /
``qwen4_moe`` model types; the ``qwen4_exp`` Flash-Next family is left out).
Each is read once and frozen (before capture).

``MERLIN_QWEN4_SM86_GDN_PREFILL``
    GDN chunked-prefill launch configs on sm_86 for the Qwen 4 per-rank shape
    (K = V = 128). ``chunk_gated_delta_rule_fwd_kernel_h_blockdim64``: BV 64 ->
    32 (grid V/BV x heads: 32 -> 64 CTAs on 82 SMs for one sequence).
    ``chunk_fwd_kernel_o``: BV 32 -> 64 and 2 -> 4 warps (QK^T recomputed per
    V block: 4x -> 2x). BK stays 32 and every accumulation keeps its order:
    BV and the warp count only tile the output columns of each tl.dot, whose
    reduction axis (K in h@w / q@h, BT in k@v / A@v) is unchanged. Expected
    bit-identical.

``MERLIN_QWEN4_SM86_QSA_DECODE``
    An sm_86 table for the QSA split-K partial kernel with E4M3 K/V, decode and
    verify launches only (not the prefill table), base programs <= 512. The
    default table runs 1 warp at 25..512 programs (c8 MTP: 173 us per launch,
    255 registers). CHANGES THE REDUCTION ORDER (BLOCK_N and split count).

``MERLIN_QWEN4_QSA_E4M3_FOLD``
    The sm_8x E4M3 byte decoder multiplies every K and V element by 256 (the
    E4M3 -> FP16 bias fix). With the switch on it skips that multiply and the
    2^8 goes into the scalar score scale and the scalar V epilogue scale
    instead. Power-of-two scaling is exact in binary floating point, so scores
    and outputs are bit-identical unless an intermediate leaves the FP32
    normal range (see qsa.py: _decode_e4m3_to_bf16_unscaled).

``MERLIN_QWEN4_QSA_PAD_ZERO``
    The QSA layer zeroes only the padding rows of its output; the kernel
    already writes every element of the real rows (split 1 stores every
    head row; the split-K merge stores every (row, head)). Bit-identical by
    construction.
"""

from __future__ import annotations

from functools import lru_cache

from vllm.logger import init_logger
from vllm.merlin import qwen4_decode_step as _step
from vllm.merlin.stand_down import asked, stand_down

logger = init_logger(__name__)

_ACTIVE_LOGGED: set[str] = set()


def _log_active(name: str) -> None:
    """One info line per switch, on its first use on the active path (never
    while a CUDA graph is being captured)."""
    if name in _ACTIVE_LOGGED:
        return
    import torch

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    _ACTIVE_LOGGED.add(name)
    logger.info_once("%s active", name)

#: Qwen 4 GDN per-rank key/value head dims the GDN prefill table was set for.
QWEN4_GDN_HEAD_DIM = 128

# The sm_86 Qwen 4 GDN chunked-prefill launches (chosen by a sweep on RTX 3090).
GDN_H_SM86_QWEN4 = {"BV": 32, "num_warps": 4, "num_stages": 2}
GDN_O_SM86_QWEN4 = {"BK": 32, "BV": 64, "num_warps": 4, "num_stages": 3}


@lru_cache(maxsize=1)
def _is_sm86() -> bool:
    from vllm.platforms import current_platform

    capability = current_platform.get_device_capability()
    return capability is not None and capability.to_int() == 86


@lru_cache(maxsize=None)
def _switch(name: str) -> bool:
    import vllm.envs as envs

    return bool(getattr(envs, name))


def _on(name: str, instead: str, needs_sm86: bool = True) -> bool:
    if not _switch(name):
        return False
    if not _step.qwen4_official_built():
        reason = "this process holds no official Qwen 4 GDN layer"
    elif needs_sm86 and not _is_sm86():
        reason = "the card is not an sm_86 one (RTX 3090)"
    else:
        return True
    if asked(name):  # by default they are for that one card and model
        stand_down(logger, name, reason, instead)
    return False


def gdn_prefill_launch(default: dict, tuned: dict, k_dim: int, v_dim: int) -> dict:
    """The launch kwargs of an ``autotune_off_sm8x`` GDN prefill kernel."""
    if (
        default
        and k_dim == QWEN4_GDN_HEAD_DIM
        and v_dim == QWEN4_GDN_HEAD_DIM
        and _on("MERLIN_QWEN4_SM86_GDN_PREFILL", "the stock GDN prefill launch")
    ):
        _log_active("MERLIN_QWEN4_SM86_GDN_PREFILL")
        return tuned
    return default


def qsa_sm86_decode_table_on() -> bool:
    if _on("MERLIN_QWEN4_SM86_QSA_DECODE", "the stock QSA decode launch"):
        _log_active("MERLIN_QWEN4_SM86_QSA_DECODE")
        return True
    return False


def qsa_e4m3_fold_on() -> bool:
    """Fold the byte decoder's x256 into the scalar scales (sm_8x E4M3 only;
    the kernel path that reads it exists only there)."""
    if _on("MERLIN_QWEN4_QSA_E4M3_FOLD", "the stock byte decoder", needs_sm86=False):
        _log_active("MERLIN_QWEN4_QSA_E4M3_FOLD")
        return True
    return False


def qsa_zero_output(output, num_tokens: int) -> None:
    """Zero what the QSA kernel will not write (the padding rows), or the
    whole buffer when the switch is off (stock)."""
    if _on("MERLIN_QWEN4_QSA_PAD_ZERO", "zeroing the whole output", needs_sm86=False):
        _log_active("MERLIN_QWEN4_QSA_PAD_ZERO")
        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()
        return
    output.zero_()
