# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Lightweight SpeculatorConfig and config-time validation for lookup.

Kept strictly free of ``torch``, ``numpy``, and worker modules at import time
so config processes resolve ``MerlinLookupSpeculatorConfig`` and run config-time
synthesis/validation without changing knob-off import footprint.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig

logger = init_logger(__name__)

# Fixed K=4 (verify width 1+K=5) for no-drafter mode: matches 27B/Ornith MTP
# K=4 verify width, fits one FlashInfer cta32 verify tile (<=8 tokens/req) and
# Qwen4Exp RecoverSSM replay record (3+K=7 conv slots, K+1=5 GDN checkpoints),
# and captures >=4-token copy runs without paying 7-row verify width on misses.
NO_DRAFTER_LOOKUP_K: int = 4
# No-drafter lookup concurrency cutoff: the default of
# MERLIN_SPEC_LOOKUP_MAX_BATCH. Suite (Qwen4 2x3090, lookup on vs off, ABBA):
# c1d4k +1.8 %, c8d4k -9.1 %; a straight line through the two crosses zero near
# 2.2 requests, so 2 is the largest batch expected not to lose. The box tunes it.
DEFAULT_LOOKUP_MAX_BATCH: int = 2
LOOKUP_METHOD_NAME: str = "merlin_lookup"
EXACT_REJECTION_METHODS: frozenset[str] = frozenset({"standard", "block"})
_INKLING2_LOOKUP_MODES: frozenset[str] = frozenset({"lookup", "all"})


class MerlinLookupSpeculatorConfig(SpeculatorConfig):
    """SpeculatorConfig for no-drafter per-step suffix lookup mode."""

    base_method = LOOKUP_METHOD_NAME
    speculator_class = "vllm.merlin.spec_lookup.LookupOnlySpeculator"
    # Incremental CPU suffix index + tiny GPU tail check reads <=K+1 tokens
    # from UVA all_token_ids without full-row GPU scans or dense VRAM cost.
    prefer_dense_token_history = False

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        if not is_spec_lookup_enabled():
            raise ValueError(
                f"speculative_config method={LOOKUP_METHOD_NAME!r} requires "
                "MERLIN_SPEC_LOOKUP=1; enable MERLIN_SPEC_LOOKUP=1 or omit "
                f"method={LOOKUP_METHOD_NAME!r}."
            )
        super().configure(spec)


def is_spec_lookup_enabled() -> bool:
    """Return True when ``MERLIN_SPEC_LOOKUP=1``."""
    return bool(envs.MERLIN_SPEC_LOOKUP)


def lookup_max_batch() -> int:
    """``MERLIN_SPEC_LOOKUP_MAX_BATCH``: the most requests a step may have for
    no-drafter lookup to propose (default ``DEFAULT_LOOKUP_MAX_BATCH``)."""
    return int(envs.MERLIN_SPEC_LOOKUP_MAX_BATCH)


def is_lookup_only_spec(speculative_config: Any) -> bool:
    """True for the no-drafter lookup plan (method ``merlin_lookup``).

    Its steps with no lookup draft in any row (width 1 everywhere) run the
    plain-decode GDN path, so they match SPEC=none. DFlash2/MTP lookup modes
    keep their drafter's method and are never matched here."""
    return (
        speculative_config is not None
        and getattr(speculative_config, "method", None) == LOOKUP_METHOD_NAME
    )


def _recoverssm_architectures() -> frozenset[str]:
    """Read the canonical RecoverSSM architecture list from ``vllm.config.vllm``."""
    from vllm.config import vllm as vllm_cfg_mod

    archs = getattr(vllm_cfg_mod, "RECOVERSSM_ARCHITECTURES", None)
    if archs is not None:
        return frozenset(archs)
    # Fallback before companion diff exposes RECOVERSSM_ARCHITECTURES.
    from vllm import flashnext_family, qwen35_family

    return (
        frozenset(
            {
                "KimiLinearForCausalLM",
                "KimiK3ForConditionalGeneration",
                "KimiK31ForConditionalGeneration",
                "NemotronHForCausalLM",
                "NemotronH_Nano_VL_V2",
                "NemotronH_Nano_Omni_Reasoning_V3",
                "NemotronH_Super_Omni_Reasoning_V3",
                "NemotronH_Omni_Reasoning_V3",
            }
        )
        | frozenset(flashnext_family.archs())
        | frozenset(qwen35_family.dense_archs())
        | frozenset(qwen35_family.moe_archs())
    )


def is_recoverssm_architecture(arch: str | None) -> bool:
    """Whether ``arch`` uses RecoverSSM under ``--use-replayssm``."""
    return bool(arch) and arch in _recoverssm_architectures()


def is_hybrid_or_ssm_model(model_config: Any) -> bool:
    """Whether ``model_config`` has GDN/Mamba/hybrid recurrent state."""
    if model_config is None:
        return False
    arch = getattr(model_config, "architecture", None)
    if is_recoverssm_architecture(arch):
        return True
    if bool(getattr(model_config, "is_hybrid", False)):
        return True
    if bool(getattr(model_config, "has_inner_state", False)):
        return True
    return False


def _is_qwen4_dflash2_eligible(vllm_config: Any) -> bool:
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None or getattr(spec, "method", None) != "dflash":
        return False
    mc = getattr(vllm_config, "model_config", None)
    hf = getattr(mc, "hf_config", None) if mc is not None else None
    model_type = str(getattr(hf, "model_type", "") or "")
    if model_type not in ("qwen4", "qwen4_moe"):
        return False
    dmc = getattr(spec, "draft_model_config", None)
    dhf = getattr(dmc, "hf_config", None) if dmc is not None else None
    draft_archs = set(getattr(dhf, "architectures", None) or ())
    return bool(draft_archs & {"DFlash2DraftModel", "DFlash2BeamDraftModel"})


def validate_lookup_spec_config(vllm_config: Any) -> None:
    """Enforce config-time exactness and mutual-exclusion guards for lookup.

    Refuses:
    - Combination with ``MERLIN_QWEN4_SUFFIX_DRAFT`` / ``MERLIN_QWEN4_SUFFIX_WIDE``
      (never silently drops either knob).
    - Combination with Inkling2's own lookup modes (``MERLIN_INKLING2_DRAFT``
      in ``{"lookup", "all"}``).
    - Non-exact rejection sampling (``synthetic`` or ``fly`` rejection, synthetic
      acceptance rates/length, or FLy window size).
    """
    if not is_spec_lookup_enabled():
        return

    # 1. Mutual exclusion with Qwen4 suffix + DFlash2 hybrid.
    qwen4_suffix_on = bool(envs.MERLIN_QWEN4_SUFFIX_DRAFT)
    qwen4_suffix_explicit = os.environ.get("MERLIN_QWEN4_SUFFIX_DRAFT") == "1"
    qwen4_wide_on = bool(envs.MERLIN_QWEN4_SUFFIX_WIDE)
    if qwen4_wide_on:
        raise ValueError(
            "MERLIN_SPEC_LOOKUP=1 cannot be combined with "
            "MERLIN_QWEN4_SUFFIX_WIDE=1; disable MERLIN_QWEN4_SUFFIX_WIDE=0 "
            "and MERLIN_QWEN4_SUFFIX_DRAFT=0 to use MERLIN_SPEC_LOOKUP=1."
        )
    if qwen4_suffix_explicit or (
        qwen4_suffix_on and _is_qwen4_dflash2_eligible(vllm_config)
    ):
        raise ValueError(
            "MERLIN_SPEC_LOOKUP=1 cannot be combined with "
            "MERLIN_QWEN4_SUFFIX_DRAFT=1; set MERLIN_QWEN4_SUFFIX_DRAFT=0 "
            "to use MERLIN_SPEC_LOOKUP=1."
        )

    # 2. Mutual exclusion with Inkling2's own lookup modes.
    ink_mode = str(getattr(envs, "MERLIN_INKLING2_DRAFT", "off") or "off")
    if ink_mode in _INKLING2_LOOKUP_MODES:
        raise ValueError(
            "MERLIN_SPEC_LOOKUP=1 cannot be combined with "
            f"MERLIN_INKLING2_DRAFT={ink_mode!r} (Inkling2's own lookup mode); "
            "set MERLIN_INKLING2_DRAFT=off (or a non-lookup mode) to use "
            "MERLIN_SPEC_LOOKUP=1."
        )

    # 3. Exactness: refuse synthetic and FLy rejection sampling.
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return
    rejection_method = getattr(spec, "rejection_sample_method", "standard")
    if rejection_method not in EXACT_REJECTION_METHODS:
        raise ValueError(
            "MERLIN_SPEC_LOOKUP=1 requires exact rejection sampling "
            f"({sorted(EXACT_REJECTION_METHODS)}), got "
            f"rejection_sample_method={rejection_method!r} "
            "(synthetic and FLy rejection are refused)."
        )
    if (
        getattr(spec, "synthetic_acceptance_rates", None) is not None
        or getattr(spec, "synthetic_acceptance_length", None) is not None
    ):
        raise ValueError(
            "MERLIN_SPEC_LOOKUP=1 cannot be combined with synthetic "
            "acceptance rates/length."
        )
    if getattr(spec, "fly_window_size", None) is not None:
        raise ValueError(
            "MERLIN_SPEC_LOOKUP=1 cannot be combined with FLy rejection "
            "(fly_window_size is set)."
        )


def configure_spec_lookup(vllm_config: "VllmConfig") -> bool:
    """Validate lookup config and synthesize no-drafter lookup spec when needed.

    Called from ``VllmConfig.__post_init__`` only when ``MERLIN_SPEC_LOOKUP=1``,
    before ``try_verify_and_update_config()`` and Pydantic post-validators.

    In no-drafter mode on RecoverSSM/GDN/hybrid architectures, enables
    ``cache_config.use_replayssm = True`` so RecoverSSM activates cleanly, and
    fails loudly if the hybrid/SSM architecture does not support RecoverSSM.
    Returns True if a lookup-only ``SpeculativeConfig`` was synthesized.
    """
    if not is_spec_lookup_enabled():
        return False

    validate_lookup_spec_config(vllm_config)

    if vllm_config.speculative_config is not None:
        return False

    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    reason = None
    if getattr(model_config, "runner_type", "generate") != "generate":
        reason = "this model does not generate text"
    elif getattr(model_config, "is_diffusion", False):
        reason = "this is a diffusion model"
    elif getattr(vllm_config, "is_mm_encoder_only", False):
        reason = "this server only encodes images"
    if reason is not None:
        stand_down(logger, "MERLIN_SPEC_LOOKUP", reason, "no lookup drafts")
        return False

    arch = getattr(model_config, "architecture", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    if is_recoverssm_architecture(arch):
        if getattr(model_config, "supports_replayssm", True) is False:
            raise ValueError(
                "MERLIN_SPEC_LOOKUP=1 no-drafter mode requires RecoverSSM "
                f"on architecture {arch!r}, but supports_replayssm is False."
            )
        if cache_config is None:
            raise ValueError(
                "MERLIN_SPEC_LOOKUP=1 no-drafter mode requires cache_config "
                f"to enable RecoverSSM on architecture {arch!r}."
            )
        if not getattr(cache_config, "use_replayssm", False):
            cache_config.use_replayssm = True
            logger.info(
                "MERLIN_SPEC_LOOKUP=1 no-drafter mode on %s: enabled "
                "use_replayssm=True so RecoverSSM activates for K=%d.",
                arch,
                NO_DRAFTER_LOOKUP_K,
            )
    elif is_hybrid_or_ssm_model(model_config):
        raise ValueError(
            "MERLIN_SPEC_LOOKUP=1 no-drafter mode requires RecoverSSM on "
            f"hybrid/SSM architecture {arch!r}, which does not support "
            "RecoverSSM."
        )

    from vllm.config.speculative import SpeculativeConfig

    vllm_config.speculative_config = SpeculativeConfig(
        method=LOOKUP_METHOD_NAME,
        num_speculative_tokens=NO_DRAFTER_LOOKUP_K,
        draft_sample_method="greedy",
        target_model_config=model_config,
        target_parallel_config=vllm_config.parallel_config,
    )
    validate_lookup_spec_config(vllm_config)
    logger.info(
        "MERLIN_SPEC_LOOKUP=1 with no drafter: enabled lookup-only spec decode "
        "(method=%s, K=%d, verify_width=%d).",
        LOOKUP_METHOD_NAME,
        NO_DRAFTER_LOOKUP_K,
        NO_DRAFTER_LOOKUP_K + 1,
    )
    return True


def verify_no_drafter_recoverssm(vllm_config: Any) -> None:
    """Post-validator guard: guarantee activation & RecoverSSM for lookup-only."""
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None or getattr(spec, "method", None) != LOOKUP_METHOD_NAME:
        return
    if not is_spec_lookup_enabled():
        raise ValueError(
            f"speculative_config method={LOOKUP_METHOD_NAME!r} requires "
            "MERLIN_SPEC_LOOKUP=1."
        )
    model_config = getattr(vllm_config, "model_config", None)
    if not is_hybrid_or_ssm_model(model_config):
        return
    cache_config = getattr(vllm_config, "cache_config", None)
    if not bool(getattr(cache_config, "use_recoverssm", False)):
        arch = getattr(model_config, "architecture", None)
        raise ValueError(
            "MERLIN_SPEC_LOOKUP=1 no-drafter mode (method='merlin_lookup') "
            f"requires cache_config.use_recoverssm=True on hybrid/GDN "
            f"architecture {arch!r}; pass --use-replayssm and a RecoverSSM-"
            "compatible Mamba/Triton config."
        )
