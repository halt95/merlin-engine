# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""``MERLIN_QWEN4_MOE_ALIGN_FUSED`` (strict 0/1, default 1) and opt-in 512-expert
support via ``MERLIN_QWEN4_MOE_ALIGN_FUSED_512`` (strict 0/1, default 0).

The Marlin MoE align step (``moe_align_block_size`` +
``count_and_sort_expert_tokens``, two launches, 7.5 us per MoE layer on the
2x3090 TP2 profile of 2026-12-04) for Qwen4's 256 routed experts at decode
sizes (at most 8 tokens x top-8) runs as one Triton launch
(``vllm/merlin/hy4_chain_fuse_kernels.py``: the Hy4 512-expert kernel with the
expert count as a parameter).

Why Flash-Next stays off the default-on switch:
``_is_qwen4 = model_type.startswith('qwen4')`` matched
``qwen4_exp_text`` / ``qwen4_exp`` / ``qwen4_exp_mtp``, so the default-on
switches (``MERLIN_QWEN4_GDN_BA_OVERLAP`` and ``MERLIN_QWEN4_MOE_ALIGN_FUSED``)
unintentionally reached Flash-Next. Both are now gated to
``qwen4_official_built()``, so Flash-Next kept 3.0.2.4 behavior (and
``MERLIN_QWEN4_HC_FUSED`` is gated the same way).

Opt-in 512-expert extension: ``MERLIN_QWEN4_MOE_ALIGN_FUSED_512=1``
admits ``num_experts == 512`` for Flash-Next (``qwen4_exp``, top-8) and
NemoChonk (``mistral_large5``, top-10 via ``ALIGN_MAX_TOPK_512``) through a
separate ``qwen4_moe_align_512`` custom op, leaving the default-on 256-expert
Qwen4 path untouched.

``ALIGN_MAX_ROWS`` stays 8 by default: ``_align[(1,)]`` is a single 4-warp
CTA; raising it blindly to 64 (``BCAP=32,768..65,536``) risks register spills
against the multi-CTA stock CUDA align. For 1-card microbenching of ``M=12..16``
only, ``MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS`` accepts an integer in ``1..16``
(``0``/unset keeps 8; values above 16 fail closed with ``ValueError``).

Integer work only: every expert block holds the same routed rows as stock
(stock's own row order inside an expert comes from atomics), and Marlin
computes each row independently, so the expert outputs are unchanged.
"""

import torch

from vllm.logger import init_logger
from vllm.merlin import qwen4_decode_step as _step
from vllm.merlin.stand_down import _speaks_for_the_engine, asked, stand_down
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

QWEN4_ROUTED_EXPERTS = 256
ALIGN_512_EXPERTS = 512
ALIGN_SUPPORTED_EXPERTS = (QWEN4_ROUTED_EXPERTS, ALIGN_512_EXPERTS)
ALIGN_MAX_ROWS = 8
ALIGN_MAX_ROWS_OVERRIDE_LIMIT = 16
ALIGN_MAX_TOPK = 8
ALIGN_MAX_TOPK_512 = 10
ALIGN_BLOCKS = (8, 16, 32, 48, 64)

QWEN35_MOE_ALIGN_KNOB = "MERLIN_QWEN35_MOE_ALIGN_FUSED"

_ALIGN_ON: bool | None = None
_ALIGN_512_ON: bool | None = None
_QWEN35_MOE_ALIGN_ON: bool | None = None
_ALIGN_MAX_ROWS: int | None = None
_NEMOCHONK_BUILT = False
_NEMOCHONK_MODEL_TYPE = ""
_QWEN35_MOE_BUILT = False
_QWEN35_MOE_MODEL_TYPE = ""
_ALIGN_512_LOGGED = False
_QWEN35_MOE_ALIGN_LOGGED = False


def align_fused_on() -> bool:
    """MERLIN_QWEN4_MOE_ALIGN_FUSED, read once (before capture) and frozen."""
    global _ALIGN_ON
    if _ALIGN_ON is None:
        import vllm.envs as envs

        _ALIGN_ON = bool(envs.MERLIN_QWEN4_MOE_ALIGN_FUSED)
    return _ALIGN_ON


def align_fused_512_on() -> bool:
    """MERLIN_QWEN4_MOE_ALIGN_FUSED_512, read once (before capture) and frozen."""
    global _ALIGN_512_ON
    if _ALIGN_512_ON is None:
        import vllm.envs as envs

        _ALIGN_512_ON = bool(envs.MERLIN_QWEN4_MOE_ALIGN_FUSED_512)
    return _ALIGN_512_ON


def align_qwen35_moe_on() -> bool:
    """MERLIN_QWEN35_MOE_ALIGN_FUSED, read once (before capture) and frozen."""
    global _QWEN35_MOE_ALIGN_ON
    if _QWEN35_MOE_ALIGN_ON is None:
        import vllm.envs as envs

        _QWEN35_MOE_ALIGN_ON = bool(envs.MERLIN_QWEN35_MOE_ALIGN_FUSED)
    return _QWEN35_MOE_ALIGN_ON


def align_max_rows() -> int:
    """Effective max rows for the fused align (default 8; bounded override <= 16)."""
    global _ALIGN_MAX_ROWS
    if _ALIGN_MAX_ROWS is None:
        import vllm.envs as envs

        override = int(envs.MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS)
        if override == 0:
            _ALIGN_MAX_ROWS = ALIGN_MAX_ROWS
        elif 1 <= override <= ALIGN_MAX_ROWS_OVERRIDE_LIMIT:
            _ALIGN_MAX_ROWS = override
        else:
            raise ValueError(
                "MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS must be 0 or between 1 and "
                f"{ALIGN_MAX_ROWS_OVERRIDE_LIMIT}, got {override}"
            )
    return _ALIGN_MAX_ROWS


def nemochonk_built() -> bool:
    """True once a NemoChonk model or MTP model has been built in this process."""
    return _NEMOCHONK_BUILT


def nemochonk_model_type() -> str:
    """The latched NemoChonk ``model_type`` (empty if none was built)."""
    return _NEMOCHONK_MODEL_TYPE


def _log_align_512_active(model_type: str, max_topk: int, max_rows: int) -> None:
    """Emit the active proof line once per speaking process (host Python only)."""
    global _ALIGN_512_LOGGED
    if _ALIGN_512_LOGGED or torch.compiler.is_compiling():
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    _ALIGN_512_LOGGED = True
    if _speaks_for_the_engine():
        logger.info(
            "MERLIN_QWEN4_MOE_ALIGN_FUSED_512 active: model=%s num_experts=512 "
            "max_topk=%d max_rows=%d",
            model_type,
            max_topk,
            max_rows,
        )


def _resolve_512_target() -> tuple[str, int] | None:
    """Return ``(model_type, max_topk)`` from latched build state, or ``None``."""
    if _is_nemochonk_process():
        return _NEMOCHONK_MODEL_TYPE, ALIGN_MAX_TOPK_512
    if _is_flash_next_process():
        return _step._QWEN4_MODEL_TYPE or "qwen4_exp", ALIGN_MAX_TOPK
    return None


def report_align_512_status() -> None:
    """Report once whether ``MERLIN_QWEN4_MOE_ALIGN_FUSED_512`` is active or
    stands down. Silent when the switch is off and skipped while compiling."""
    if not align_fused_512_on() or torch.compiler.is_compiling():
        return
    target = _resolve_512_target()
    if target is None:
        if asked("MERLIN_QWEN4_MOE_ALIGN_FUSED_512"):
            stand_down(
                logger,
                "MERLIN_QWEN4_MOE_ALIGN_FUSED_512",
                "model is not Flash-Next or NemoChonk",
                "stock moe_align_block_size",
            )
        return
    if torch.version.hip is not None:
        if asked("MERLIN_QWEN4_MOE_ALIGN_FUSED_512"):
            stand_down(
                logger,
                "MERLIN_QWEN4_MOE_ALIGN_FUSED_512",
                "ROCm/HIP is not supported",
                "stock moe_align_block_size",
            )
        return
    model_type, max_topk = target
    _log_align_512_active(model_type, max_topk, align_max_rows())


def mark_nemochonk_built(model_type: str | None) -> bool:
    """Latch once at model construction that this process builds NemoChonk."""
    global _NEMOCHONK_BUILT, _NEMOCHONK_MODEL_TYPE
    mt = str(model_type or "")
    if not mt.startswith("mistral_large5"):
        return False
    if not _NEMOCHONK_BUILT:
        _NEMOCHONK_BUILT = True
        _NEMOCHONK_MODEL_TYPE = mt
    elif not _NEMOCHONK_MODEL_TYPE:
        _NEMOCHONK_MODEL_TYPE = mt
    report_align_512_status()
    return True


def _is_flash_next_process() -> bool:
    return _step.qwen4_built() and not _step.qwen4_official_built()


def _is_nemochonk_process() -> bool:
    return _NEMOCHONK_BUILT


def align_512_eligible_process() -> bool:
    """Whether this process may opt into 512-expert fused align."""
    return _is_flash_next_process() or _is_nemochonk_process()


def qwen35_moe_built() -> bool:
    """True once a Qwen3.5-MoE model has been built in this process."""
    return _QWEN35_MOE_BUILT


def qwen35_moe_model_type() -> str:
    """The latched Qwen3.5-MoE ``model_type`` (empty if none was built)."""
    return _QWEN35_MOE_MODEL_TYPE


def _log_qwen35_moe_align_active(
    model_type: str, max_topk: int, max_rows: int
) -> None:
    """Emit the active proof line once per process (host Python only)."""
    global _QWEN35_MOE_ALIGN_LOGGED
    if _QWEN35_MOE_ALIGN_LOGGED or torch.compiler.is_compiling():
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    _QWEN35_MOE_ALIGN_LOGGED = True
    logger.info_once(
        "%s active: model=%s num_experts=%d max_topk=%d max_rows=%d",
        QWEN35_MOE_ALIGN_KNOB,
        model_type,
        QWEN4_ROUTED_EXPERTS,
        max_topk,
        max_rows,
        scope="process",
    )


def report_qwen35_moe_align_status() -> None:
    """Report once whether ``MERLIN_QWEN35_MOE_ALIGN_FUSED`` is active or
    stands down. Silent when the switch is off and skipped while compiling."""
    if not align_qwen35_moe_on() or torch.compiler.is_compiling():
        return
    if not _QWEN35_MOE_BUILT:
        if asked(QWEN35_MOE_ALIGN_KNOB):
            stand_down(
                logger,
                QWEN35_MOE_ALIGN_KNOB,
                "model is not Qwen3.5-MoE",
                "stock moe_align_block_size",
            )
        return
    if torch.version.hip is not None:
        if asked(QWEN35_MOE_ALIGN_KNOB):
            stand_down(
                logger,
                QWEN35_MOE_ALIGN_KNOB,
                "ROCm/HIP is not supported",
                "stock moe_align_block_size",
            )
        return
    _log_qwen35_moe_align_active(
        _QWEN35_MOE_MODEL_TYPE or "qwen3_5_moe", ALIGN_MAX_TOPK, align_max_rows()
    )


def mark_qwen35_moe_built(model_type: str | None) -> bool:
    """Latch once at model construction that this process builds Qwen3.5-MoE."""
    global _QWEN35_MOE_BUILT, _QWEN35_MOE_MODEL_TYPE
    mt = str(model_type or "")
    if not mt.startswith("qwen3_5_moe"):
        return False
    if not _QWEN35_MOE_BUILT:
        _QWEN35_MOE_BUILT = True
        _QWEN35_MOE_MODEL_TYPE = mt
    elif not _QWEN35_MOE_MODEL_TYPE:
        _QWEN35_MOE_MODEL_TYPE = mt
    report_qwen35_moe_align_status()
    return True


def warmup_qwen35_moe_align(
    device: torch.device | None,
    expert_map: torch.Tensor | None = None,
    block_sizes: tuple[int, ...] = ALIGN_BLOCKS,
    top_k: int = ALIGN_MAX_TOPK,
    rows: tuple[int, ...] = (1, 2, 4, 8),
) -> int:
    """Warm the MAP0_ON=True 256-expert fused align Triton specializations at
    boot when ``MERLIN_QWEN35_MOE_ALIGN_FUSED=1`` on Qwen3.5-MoE. Returns the
    number of ``(M, block_size)`` cases compiled."""
    if not (align_qwen35_moe_on() and _QWEN35_MOE_BUILT):
        return 0
    if device is None or device.type != "cuda" or torch.version.hip is not None:
        return 0
    from vllm.merlin.hy4_chain_fuse_kernels import align_experts

    max_rows = align_max_rows()
    warm_rows = tuple(m for m in rows if 1 <= m <= max_rows)
    if not warm_rows:
        return 0
    if expert_map is None:
        emap = torch.full((QWEN4_ROUTED_EXPERTS,), -1, dtype=torch.int32, device=device)
        half = QWEN4_ROUTED_EXPERTS // 2
        emap[:half] = torch.arange(half, dtype=torch.int32, device=device)
    else:
        emap = expert_map
    count = 0
    with torch.inference_mode():
        for m in warm_rows:
            ids = (
                torch.arange(m * top_k, dtype=torch.int32, device=device)
                % QWEN4_ROUTED_EXPERTS
            ).view(m, top_k)
            for block in block_sizes:
                if block not in ALIGN_BLOCKS:
                    continue
                out = _align_fake_for(ids, block, QWEN4_ROUTED_EXPERTS)
                align_experts(ids, emap, out, block, QWEN4_ROUTED_EXPERTS)
                count += 1
    torch.accelerator.synchronize(device)
    _log_qwen35_moe_align_active(
        _QWEN35_MOE_MODEL_TYPE or "qwen3_5_moe", ALIGN_MAX_TOPK, max_rows
    )
    return count


def align_applies(topk_ids, num_experts: int, block_size: int, expert_map,
                  ignore_invalid_experts: bool, pad_sorted_ids: bool,
                  return_scatter_idx: bool) -> bool:
    """The fused align serves the official Qwen4 decode shape by default,
    opt-in Qwen3.5-MoE (256 experts, top-8, ``MERLIN_QWEN35_MOE_ALIGN_FUSED=1``),
    and opt-in 512-expert Flash-Next / NemoChonk shapes only when
    ``MERLIN_QWEN4_MOE_ALIGN_FUSED_512=1``. Falls back to stock otherwise."""
    model_name = ""
    qwen35_active = False
    if num_experts == QWEN4_ROUTED_EXPERTS:
        if _step.qwen4_official_built() and align_fused_on():
            max_topk = ALIGN_MAX_TOPK
        elif align_qwen35_moe_on():
            if not _QWEN35_MOE_BUILT:
                if (
                    not torch.compiler.is_compiling()
                    and asked(QWEN35_MOE_ALIGN_KNOB)
                ):
                    stand_down(
                        logger,
                        QWEN35_MOE_ALIGN_KNOB,
                        "model is not Qwen3.5-MoE",
                        "stock moe_align_block_size",
                    )
                return False
            if torch.version.hip is not None:
                if (
                    not torch.compiler.is_compiling()
                    and asked(QWEN35_MOE_ALIGN_KNOB)
                ):
                    stand_down(
                        logger,
                        QWEN35_MOE_ALIGN_KNOB,
                        "ROCm/HIP is not supported",
                        "stock moe_align_block_size",
                    )
                return False
            qwen35_active = True
            model_name = _QWEN35_MOE_MODEL_TYPE or "qwen3_5_moe"
            max_topk = ALIGN_MAX_TOPK
        else:
            return False
    elif num_experts == ALIGN_512_EXPERTS:
        # The switch first: off, no other 512-expert model reads any flag or
        # logs while torch.compile traces this call.
        if not align_fused_512_on():
            return False
        target = _resolve_512_target()
        if target is None:
            if (
                not torch.compiler.is_compiling()
                and asked("MERLIN_QWEN4_MOE_ALIGN_FUSED_512")
            ):
                stand_down(
                    logger,
                    "MERLIN_QWEN4_MOE_ALIGN_FUSED_512",
                    "model is not Flash-Next or NemoChonk",
                    "stock moe_align_block_size",
                )
            return False
        if torch.version.hip is not None:
            if (
                not torch.compiler.is_compiling()
                and asked("MERLIN_QWEN4_MOE_ALIGN_FUSED_512")
            ):
                stand_down(
                    logger,
                    "MERLIN_QWEN4_MOE_ALIGN_FUSED_512",
                    "ROCm/HIP is not supported",
                    "stock moe_align_block_size",
                )
            return False
        model_name, max_topk = target
    else:
        if (
            align_fused_512_on()
            and not torch.compiler.is_compiling()
            and asked("MERLIN_QWEN4_MOE_ALIGN_FUSED_512")
        ):
            stand_down(
                logger,
                "MERLIN_QWEN4_MOE_ALIGN_FUSED_512",
                "num_experts is not 512",
                "stock moe_align_block_size",
                detail=f"num_experts={num_experts}",
            )
        return False
    if pad_sorted_ids or return_scatter_idx:
        return False
    if expert_map is not None and not ignore_invalid_experts:
        return False
    max_rows = align_max_rows()
    if not (topk_ids.dim() == 2 and 1 <= topk_ids.shape[0] <= max_rows
            and 1 <= topk_ids.shape[1] <= max_topk
            and topk_ids.dtype in (torch.int32, torch.int64)
            and block_size in ALIGN_BLOCKS
            and topk_ids.is_cuda and topk_ids.is_contiguous()
            and torch.version.hip is None):
        return False
    if expert_map is not None and not (
        expert_map.shape == (num_experts,)
        and expert_map.dtype == torch.int32 and expert_map.is_cuda
        and expert_map.is_contiguous() and expert_map.device == topk_ids.device
    ):
        return False
    if qwen35_active and not _QWEN35_MOE_ALIGN_LOGGED:
        _log_qwen35_moe_align_active(model_name, max_topk, max_rows)
    if num_experts == ALIGN_512_EXPERTS and not _ALIGN_512_LOGGED:
        _log_align_512_active(model_name, max_topk, max_rows)
    return True


def align(topk_ids, block_size: int, expert_map):
    """(sorted_ids, expert_ids, num_tokens_post_pad), stock allocation sizes (E=256)."""
    return torch.ops.vllm.qwen4_moe_align(topk_ids, expert_map, block_size)


def align_512(topk_ids, block_size: int, expert_map):
    """(sorted_ids, expert_ids, num_tokens_post_pad), stock allocation sizes (E=512)."""
    return torch.ops.vllm.qwen4_moe_align_512(topk_ids, expert_map, block_size)


def _align_sizes(n: int, block: int, experts: int) -> tuple[int, int]:
    # Stock moe_align_block_size allocation (pad_sorted_ids off).
    cap = n + experts * (block - 1)
    if n < experts:
        cap = min(n * block, cap)
    return cap, (cap + block - 1) // block


def _align_fake_for(ids: torch.Tensor, block: int,
                    experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cap, blocks = _align_sizes(ids.numel(), block, experts)
    return (ids.new_empty((cap,), dtype=torch.int32),
            ids.new_empty((blocks,), dtype=torch.int32),
            ids.new_empty((1,), dtype=torch.int32))


def _align_fake(ids: torch.Tensor, expert_map: torch.Tensor | None,
                block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _align_fake_for(ids, block, QWEN4_ROUTED_EXPERTS)


def _align_impl(ids: torch.Tensor, expert_map: torch.Tensor | None,
                block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.merlin.hy4_chain_fuse_kernels import align_experts

    out = _align_fake(ids, expert_map, block)
    align_experts(ids, expert_map, out, block, QWEN4_ROUTED_EXPERTS)
    return out


def _align_512_fake(ids: torch.Tensor, expert_map: torch.Tensor | None,
                    block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _align_fake_for(ids, block, ALIGN_512_EXPERTS)


def _align_512_impl(ids: torch.Tensor, expert_map: torch.Tensor | None,
                    block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.merlin.hy4_chain_fuse_kernels import align_experts

    out = _align_512_fake(ids, expert_map, block)
    align_experts(ids, expert_map, out, block, ALIGN_512_EXPERTS)
    return out


def _register() -> None:
    direct_register_custom_op(
        op_name="qwen4_moe_align", op_func=_align_impl, fake_impl=_align_fake,
        mutates_args=[], dispatch_key="CompositeExplicitAutograd",
        tags=(torch.Tag.needs_fixed_stride_order,),
    )
    direct_register_custom_op(
        op_name="qwen4_moe_align_512", op_func=_align_512_impl,
        fake_impl=_align_512_fake, mutates_args=[],
        dispatch_key="CompositeExplicitAutograd",
        tags=(torch.Tag.needs_fixed_stride_order,),
    )


_register()
