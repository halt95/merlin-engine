# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen 4 kernel launch switches for sm_86 (RTX 3090).

All six are strict 0/1. SM86_QSA_DECODE and QSA_PAD_ZERO default on; the
others default off. The defaults act only in a process that built an official
Qwen 4 GDN layer (``qwen4_decode_step.qwen4_official_built``: the ``qwen4`` /
``qwen4_moe`` model types). Each is read once and frozen (before capture).

The Flash-Next family (``qwen4_exp``) gets SM86_QSA_DECODE, QSA_PAD_ZERO, and
(opt-in only, default off) SM86_GDN_PREFILL when the environment sets
the switch to 1; unset, it runs the stock path. SM86_GDN_PREFILL still requires
``k_dim == v_dim == 128`` (fails closed to ``default`` otherwise).
QSA_E4M3_FOLD stays official-Qwen4-only (the uint16 unpack is faster),
and QSA_INDEXER_FUSED_TOPK is left unchanged (from 65K on
``MERLIN_QSA_PREFILL_CUT_TOPK`` is faster).
The other two never act on Flash-Next.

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

``MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86``
    ``qsa_prepare`` also does the main attention's QK-norm, RoPE, gate copy and
    FP8 K/V write on RTX 30 cards, as it does where the card has FP8
    instructions; the E4M3 rounding is ``nemochonk/e4m3.py: f32_to_e4m3``. Gate
    and V are the separate launches' to the bit; the cache write is the CUDA
    writer's (BF16 / scale, rounded to nearest even, saturated at +-448). Q and K
    follow the formula of ``fused_qk_rmsnorm_rope_gate``, but the squares of the
    norm are summed by one warp instead of four, so IN ANOTHER ORDER: single values
    can land one BF16 step away before the rotation. As accurate, not bit-equal.

``MERLIN_QWEN4_QSA_INT16_UNPACK``
    QSA attention reads its FP8 K/V as 16-bit pairs and multiplies even and odd
    columns apart (``ops/qsa_int16.py``). Decode only (``not use_prefill_config``)
    within ``[QWEN4_QSA_INT16_MIN_ROWS, QWEN4_QSA_INT16_MAX_ROWS]`` (16..64
    rows); outside-window decode rows and prefill stay on the stock kernel.
    CHANGES THE REDUCTION ORDER of the scores (two half sums, then one
    addition); values as the stock kernel.

``MERLIN_FN_QSA_INT16_UNPACK``
    Opt-in Flash-Next (``qwen4_exp``) equivalent of ``QSA_INT16_UNPACK`` on
    sm_86: strict 0/1, default off, decode only (never prefill or grouped),
    requires ``MERLIN_QWEN4_SM86_QSA_DECODE=1``, row bounds
    ``FN_QSA_INT16_MIN_ROWS..FN_QSA_INT16_MAX_ROWS`` (1..128).
    Leaves official Qwen 4 untouched.
"""

from __future__ import annotations

from functools import lru_cache

from vllm.logger import init_logger
from vllm.merlin import qwen4_decode_step as _step
from vllm.merlin.stand_down import asked, stand_down

logger = init_logger(__name__)

_ACTIVE_LOGGED: set[str] = set()


def _is_compiling() -> bool:
    import torch

    return bool(torch.compiler.is_compiling())


def _log_active(name: str) -> None:
    """One info line per switch, on its first use on the active path (never
    while a CUDA graph is being captured)."""
    if name in _ACTIVE_LOGGED:
        return
    import torch

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    _ACTIVE_LOGGED.add(name)
    logger.info_once("%s active", name, scope="process")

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


def _on(
    name: str,
    instead: str,
    needs_sm86: bool = True,
    official: bool | None = None,
    flashnext: bool = False,
) -> bool:
    """``official``: the caller knows the model type of its own layer, which is
    needed before the first GDN layer is built. ``flashnext``: a Flash-Next
    process may ask for this switch too."""
    if not _switch(name):
        return False
    if official is None:
        official = _step.qwen4_official_built()
    # a Qwen 4 GDN layer that is not an official one is a Flash-Next one
    opt_in = flashnext and not official and _step.qwen4_built()
    if opt_in and not asked(name):
        return False  # the default is for official Qwen 4: nobody asked here
    if not (official or opt_in):
        reason = (
            "this process holds no Qwen 4 GDN layer"
            if flashnext
            else "this process holds no official Qwen 4 GDN layer"
        )
    elif needs_sm86 and not _is_sm86():
        reason = "the card is not an sm_86 one (RTX 3090)"
    else:
        return True
    if asked(name):  # by default they are for that one card and model
        stand_down(logger, name, reason, instead)
    return False


def gdn_prefill_launch(default: dict, tuned: dict, k_dim: int, v_dim: int) -> dict:
    """The launch kwargs of an ``autotune_off_sm8x`` GDN prefill kernel.

    Admits official Qwen 4 and (opt-in only, default off) Flash-Next
    (``qwen4_exp``) when ``k_dim == v_dim == 128`` on sm_86; fails closed to
    ``default`` on any mismatched head dimension.
    """
    if (
        default
        and k_dim == QWEN4_GDN_HEAD_DIM
        and v_dim == QWEN4_GDN_HEAD_DIM
        and _on(
            "MERLIN_QWEN4_SM86_GDN_PREFILL",
            "the stock GDN prefill launch",
            flashnext=True,
        )
    ):
        _log_active("MERLIN_QWEN4_SM86_GDN_PREFILL")
        return tuned
    return default


def qsa_sm86_decode_table_on() -> bool:
    if _on(
        "MERLIN_QWEN4_SM86_QSA_DECODE", "the stock QSA decode launch", flashnext=True
    ):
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


def qsa_fused_prepare_sm86_on(official: bool) -> bool:
    """One launch for the indexer prepare and the main attention's Q/K/V work
    (asked while the QSA layer is built)."""
    if _on("MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86", "the separate QK-norm and cache-write launches", official=official):
        _log_active("MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86")
        return True
    return False


#: Official Qwen 4 QSA uint16 FP8-KV unpack row bounds.
#: Decode only (``not use_prefill_config``); rows outside [16, 64] and prefill
#: stay on the stock kernel.
QWEN4_QSA_INT16_MIN_ROWS = 16
QWEN4_QSA_INT16_MAX_ROWS = 64

#: Flash-Next (qwen4_exp) QSA uint16 FP8-KV unpack row bounds.
#: Decode only (never prefill or grouped), requires MERLIN_QWEN4_SM86_QSA_DECODE=1.
#: Rows 1..128 are measured and gated together; rows 129..512 use a different
#: 1-split table entry and stay on stock.
FN_QSA_INT16_MIN_ROWS = 1
FN_QSA_INT16_MAX_ROWS = 128


def qsa_int16_unpack_on() -> bool:
    """FP8 K/V read as byte pairs in the QSA attention kernels."""
    if _on("MERLIN_QWEN4_QSA_INT16_UNPACK", "the byte decoder"):
        _log_active("MERLIN_QWEN4_QSA_INT16_UNPACK")
        return True
    return False


def fn_qsa_int16_unpack_on(num_rows: int, use_prefill_config: bool) -> bool:
    """FP8 K/V read as 16-bit pairs for Flash-Next (``qwen4_exp``) QSA decode
    only, within ``[FN_QSA_INT16_MIN_ROWS, FN_QSA_INT16_MAX_ROWS]`` on sm_86
    with ``MERLIN_QWEN4_SM86_QSA_DECODE=1``.

    Reads the env switch FIRST, before model type, engine config, device
    capability, or decode-table checks, so ``torch.compile`` tracing performs
    zero config lookups while the switch is off. The ``active`` line is logged
    only at the first real Flash-Next launch in ``ops/qsa_int16.py``.
    """
    if not _switch("MERLIN_FN_QSA_INT16_UNPACK"):
        return False
    if use_prefill_config:
        return False
    if num_rows < FN_QSA_INT16_MIN_ROWS or num_rows > FN_QSA_INT16_MAX_ROWS:
        return False
    if _step.qwen4_official_built() or not _step.qwen4_built():
        reason = "this process holds no Flash-Next (qwen4_exp) GDN layer"
    elif not _is_sm86():
        reason = "the card is not an sm_86 one (RTX 3090)"
    elif not qsa_sm86_decode_table_on():
        if not _is_compiling():
            stand_down(
                logger,
                "MERLIN_FN_QSA_INT16_UNPACK",
                "requires MERLIN_QWEN4_SM86_QSA_DECODE=1",
                "stock QSA paged decode",
            )
        return False
    else:
        return True
    if not _is_compiling() and asked("MERLIN_FN_QSA_INT16_UNPACK"):
        stand_down(logger, "MERLIN_FN_QSA_INT16_UNPACK", reason, "the byte decoder")
    return False


def qsa_zero_output(output, num_tokens: int) -> None:
    """Zero what the QSA kernel will not write (the padding rows), or the
    whole buffer when the switch is off (stock)."""
    if _on(
        "MERLIN_QWEN4_QSA_PAD_ZERO",
        "zeroing the whole output",
        needs_sm86=False,
        flashnext=True,
    ):
        _log_active("MERLIN_QWEN4_QSA_PAD_ZERO")
        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()
        return
    output.zero_()
