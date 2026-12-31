# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Family gates for the Qwen3.5 sm_86 patches.

The Qwen3.8-27B series patches (uniform multi-token FlashInfer decode, the decode-plan
cache, the MTP draft seq_lens no-sync and the GDN in_proj_ba split-K) were validated
only for the dense Qwen3.5 architectures on Ampere sm_86. On the shared engine every
other family (Flash-Next = Qwen4Exp included) and every other device must take the
stock path, so each patch asks series_active() and fails closed. The FULL-graph MTP
verify sites ask uniform_verify_active(), which also admits Qwen3.5 MoE when
MERLIN_MOE_UNIFORM_VERIFY=1.

The architecture names come from the one Qwen3.5-lineage table
(vllm/qwen35_family.py): today's Qwen3_5* names, the default Qwen 4 candidates
and MERLIN_QWEN35_ARCH_ALIASES, resolved once at import.
"""

from vllm import qwen35_family

DENSE_QWEN35_ARCHS = qwen35_family.dense_archs()


def is_dense_qwen35(architecture: str | None) -> bool:
    return architecture in DENSE_QWEN35_ARCHS


# Qwen3.5 MoE (Ornith-1.5-122B) may take the
# FULL-graph MTP verify path (and only that path; see uniform_verify_active).
QWEN35_MOE_ARCHS = qwen35_family.moe_archs()

# Muse Glimmer 1.5 takes the same path when
# MERLIN_MUSE_UNIFORM_VERIFY=1. Same idea as public pull request 66 of halt95/merlin-engine.
MUSE_GLIMMER_ARCHS = frozenset(
    {"MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"}
)
# Cards besides sm_86 where Muse may take that path: RTX 40
# (sm_89), A100 and its relatives (sm_80). Below sm_90 FlashInfer has one decode kernel ("fa2"),
# compiled from the same source for each of them, and it takes several tokens per request; upstream
# vLLM #60532 gives all of them these graphs. Not run on such a card yet.
MUSE_UNTESTED_CARDS = frozenset({80, 89})

# Nemotron Super VL takes the FULL-graph MTP verify
# path only when MERLIN_NEMOTRON_UNIFORM_VERIFY=1 with RecoverSSM on sm_86.
NEMOTRONH_UV_ARCHS = frozenset({"NemotronH_Omni_Reasoning_V3"})


_UNRESOLVED_WARNED = False
_UV_LOGGED = False
_NEMOTRON_UV_LOGGED = False
_MOE_PLAN_CACHE_LOGGED = False
_MOE_DRAFT_NOSYNC_LOGGED = False
_MOE_TSL_LOGGED = False
_CAP_QUERY_WARNED = False
# series_active() calls that failed closed because the capability query raised.
CAP_QUERY_FAILURES = 0


def execution_device_index(device=None) -> int | None:
    """CUDA ordinal of the device the caller executes on, or None when it is unknown.

    ``device`` is the caller's own execution device (``torch.device``, ``"cuda:N"``
    or an int ordinal) for callers that own one, e.g. an attention metadata builder.
    Without it the process's current device counts only once CUDA is initialised:
    before that, ``current_device()`` reports the default ordinal 0, which need not be
    the card this worker will run on. Never substitutes device 0 for an unknown device.
    """
    try:
        import torch

        if device is not None:
            if isinstance(device, bool):
                return None
            if isinstance(device, int):
                return device if device >= 0 else None
            dev = torch.device(device)
            if dev.type != "cuda":
                return None
            if dev.index is not None:
                return dev.index
            # "cuda" without an index means the current device: resolve it below.
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return torch.cuda.current_device()
    except Exception:
        return None
    return None


def series_active(vllm_config, device=None) -> bool:
    """True only for a dense Qwen3.5 target executing on an sm_86 device.

    Fails closed (False) when the executing device cannot be resolved; pass ``device``
    from callers that own one.
    """
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None or not is_dense_qwen35(model_config.architecture):
        return False
    return _executes_on_sm86(device)


def moe_plan_cache_active(vllm_config, device=None) -> bool:
    """Opt-in gate for the FA2 decode plan cache on Qwen3.5 MoE / sm_86.

    Leaves series_active() dense-only. Emits stand_down() when explicitly set
    on an ineligible architecture or device, and a process-scoped info line when
    active.
    """
    import vllm.envs as envs

    if not envs.MERLIN_MOE_PLAN_CACHE:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    arch = None if model_config is None else model_config.architecture
    reason: str | None = None
    detail = ""
    if arch not in QWEN35_MOE_ARCHS:
        reason = "it is qualified only for Qwen3.5 MoE"
        detail = f"architecture={arch!r}"
    elif not _executes_on_sm86(device):
        reason = "it is qualified only on sm_86 (RTX 3090)"
    if reason is not None:
        if device is not None:
            from vllm.logger import init_logger
            from vllm.merlin.stand_down import stand_down

            stand_down(
                init_logger(__name__),
                "MERLIN_MOE_PLAN_CACHE",
                reason,
                "un-cached FlashInfer FA2 decode plans",
                detail=detail,
            )
        return False
    global _MOE_PLAN_CACHE_LOGGED
    if device is not None and not _MOE_PLAN_CACHE_LOGGED:
        _MOE_PLAN_CACHE_LOGGED = True
        from vllm.logger import init_logger

        init_logger(__name__).info_once(
            "MERLIN_MOE_PLAN_CACHE=1: FA2 decode plan cache ACTIVE (arch=%s, sm_86)",
            arch,
            scope="process",
        )
    return True


def moe_draft_seq_lens_nosync_active(vllm_config, device=None) -> bool:
    """Opt-in gate for VLLM_DRAFT_SEQ_LENS_NOSYNC on Qwen3.5 MoE / sm_86.

    Leaves series_active() dense-only and does NOT enable
    VLLM_DRAFT_BOUNDED_PLAN (which stays dense/PP1-only).
    """
    import vllm.envs as envs

    if not envs.MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    arch = None if model_config is None else model_config.architecture
    reason: str | None = None
    detail = ""
    if arch not in QWEN35_MOE_ARCHS:
        reason = "it is qualified only for Qwen3.5 MoE"
        detail = f"architecture={arch!r}"
    elif not _executes_on_sm86(device):
        reason = "it is qualified only on sm_86 (RTX 3090)"
    if reason is not None:
        if device is not None:
            from vllm.logger import init_logger
            from vllm.merlin.stand_down import stand_down

            stand_down(
                init_logger(__name__),
                "MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC",
                reason,
                "a length read from the GPU per draft step",
                detail=detail,
            )
        return False
    global _MOE_DRAFT_NOSYNC_LOGGED
    if device is not None and not _MOE_DRAFT_NOSYNC_LOGGED:
        _MOE_DRAFT_NOSYNC_LOGGED = True
        from vllm.logger import init_logger

        init_logger(__name__).info_once(
            "MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC=1: draft seq_lens no-sync ACTIVE "
            "(arch=%s, sm_86; bounded plan stays dense/PP1-only)",
            arch,
            scope="process",
        )
    return True


def report_no_sync_draft(vllm_config, device, shared: bool, bounded: bool) -> None:
    """Say so when VLLM_DRAFT_SEQ_LENS_NOSYNC or VLLM_DRAFT_BOUNDED_PLAN is set but
    the MTP drafter cannot use it. ``shared``: the no-sync state exists; ``bounded``:
    the bounded plan is on. A default nobody set is not reported."""
    from vllm import envs
    from vllm.logger import init_logger
    from vllm.merlin.stand_down import asked, stand_down

    for word, on, runs in (
        ("VLLM_DRAFT_SEQ_LENS_NOSYNC", envs.VLLM_DRAFT_SEQ_LENS_NOSYNC, shared),
        ("VLLM_DRAFT_BOUNDED_PLAN", envs.VLLM_DRAFT_BOUNDED_PLAN, bounded),
    ):
        if not on or runs or not asked(word):
            continue
        if word == "VLLM_DRAFT_SEQ_LENS_NOSYNC" and moe_draft_seq_lens_nosync_active(
            vllm_config, device=device
        ):
            reason = "the FlashInfer attention backend could not be loaded"
        elif not series_active(vllm_config, device=device):
            reason = "it is for the dense Qwen3.5 / Qwen3.8 models on sm_86 (RTX 3090)"
        elif not shared:
            reason = "the FlashInfer attention backend could not be loaded"
        else:
            reason = "more than two steps run at once (PP or a deeper async queue)"
        stand_down(
            init_logger(__name__), word, reason, "a length read from the GPU per draft step"
        )


def nemotron_uv_off_reason(
    vllm_config, architecture: str | None, device=None
) -> tuple[str | None, str]:
    """Return ``(reason, detail)`` why MERLIN_NEMOTRON_UNIFORM_VERIFY cannot run,
    or ``(None, "")`` when every precondition holds."""
    if architecture not in NEMOTRONH_UV_ARCHS:
        return (
            "it is qualified only for NemotronH_Omni_Reasoning_V3",
            f"architecture={architecture!r}",
        )
    cache_config = getattr(vllm_config, "cache_config", None)
    if not bool(getattr(cache_config, "use_recoverssm", False)):
        return ("Mamba-2 RecoverSSM is not active", "")
    if not _executes_on_sm86(device):
        return ("it is qualified only on sm_86 (RTX 3090)", "")
    return (None, "")


def _nemotron_uniform_verify(vllm_config, architecture: str | None, device=None) -> bool:
    reason, detail = nemotron_uv_off_reason(vllm_config, architecture, device=device)
    if reason is not None:
        if device is not None:
            from vllm.logger import init_logger
            from vllm.merlin.stand_down import stand_down

            stand_down(
                init_logger(__name__),
                "MERLIN_NEMOTRON_UNIFORM_VERIFY",
                reason,
                "piecewise CUDA graphs for MTP verify",
                detail=detail,
            )
        return False
    global _NEMOTRON_UV_LOGGED
    if device is not None and not _NEMOTRON_UV_LOGGED:
        _NEMOTRON_UV_LOGGED = True
        from vllm.logger import init_logger

        init_logger(__name__).info_once(
            "MERLIN_NEMOTRON_UNIFORM_VERIFY=1: FULL-graph MTP verify ACTIVE "
            "(arch=%s, RecoverSSM, sm_86)",
            architecture,
            scope="process",
        )
    return True


def uniform_verify_active(vllm_config, device=None) -> bool:
    """Gate of the FULL-graph MTP verify path (uniform multi-token FlashInfer decode).

    The 27B series as before, plus Qwen3.5 MoE on sm_86 when MERLIN_MOE_UNIFORM_VERIFY=1,
    Muse Glimmer on sm_86, sm_89 and sm_80 when MERLIN_MUSE_UNIFORM_VERIFY=1, and Nemotron
    Super VL (NemotronH_Omni_Reasoning_V3 with RecoverSSM) on sm_86 when
    MERLIN_NEMOTRON_UNIFORM_VERIFY=1 (all opt-in; off by default). Only the
    spec-as-decode / uniform-batch sites ask this; every other series patch stays
    dense-only via series_active().
    """
    if series_active(vllm_config, device=device):
        return True
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    import vllm.envs as envs

    arch = model_config.architecture
    # Each family has its own switch
    label: str | None = None
    on = False
    more_cards: frozenset[int] = frozenset()
    if arch in QWEN35_MOE_ARCHS:
        label, on = "MERLIN_MOE_UNIFORM_VERIFY=1: FULL-graph MTP", (
            envs.MERLIN_MOE_UNIFORM_VERIFY
        )
    elif arch in MUSE_GLIMMER_ARCHS:
        label, on = "MERLIN_MUSE_UNIFORM_VERIFY=1: FULL-graph DFlash2", (
            envs.MERLIN_MUSE_UNIFORM_VERIFY
        )
        more_cards = MUSE_UNTESTED_CARDS
    if on:
        tested = _executes_on_sm86(device)
        active = tested or (bool(more_cards) and _executing_card(device) in more_cards)
        global _UV_LOGGED
        if device is not None and not _UV_LOGGED:
            _UV_LOGGED = True
            from vllm.logger import init_logger

            cards = ", ".join(f"sm_{c}" for c in sorted({86, *more_cards}))
            init_logger(__name__).info(
                "%s verify %s",
                label,
                "active"
                if tested
                else f"active on sm_{_executing_card(device)}, where it is untested"
                if active
                else f"OFF ({cards} only; the device is another one or unresolved)",
            )
        return active
    # Opt-in Super VL FULL-graph MTP verify gate.
    if envs.MERLIN_NEMOTRON_UNIFORM_VERIFY:
        return _nemotron_uniform_verify(vllm_config, arch, device=device)
    return False


def target_seq_lens_active(vllm_config, device=None) -> bool:
    """Gate of VLLM_TARGET_SEQ_LENS_ASYNC: the 27B series, Muse Glimmer where its
    verify is a uniform decode batch (MERLIN_MUSE_UNIFORM_VERIFY=1), and
    Qwen3.5 MoE when both MERLIN_MOE_TARGET_SEQ_LENS_ASYNC=1 and
    MERLIN_MOE_UNIFORM_VERIFY=1 are enabled on sm_86. Every attention group of
    the step reads the same exact lengths, so the sliding-window groups need
    nothing of their own."""
    if series_active(vllm_config, device=device):
        return True
    model_config = getattr(vllm_config, "model_config", None)
    arch = None if model_config is None else model_config.architecture
    if arch in MUSE_GLIMMER_ARCHS:
        return uniform_verify_active(vllm_config, device=device)
    import vllm.envs as envs

    if not envs.MERLIN_MOE_TARGET_SEQ_LENS_ASYNC:
        return False
    reason: str | None = None
    detail = ""
    if arch not in QWEN35_MOE_ARCHS:
        reason = "it is qualified only for Qwen3.5 MoE"
        detail = f"architecture={arch!r}"
    elif not envs.MERLIN_MOE_UNIFORM_VERIFY:
        reason = "it requires MERLIN_MOE_UNIFORM_VERIFY=1 (uniform verify batch)"
    elif not uniform_verify_active(vllm_config, device=device):
        reason = "it is qualified only on sm_86 (RTX 3090)"
    if reason is not None:
        if device is not None:
            from vllm.logger import init_logger
            from vllm.merlin.stand_down import stand_down

            stand_down(
                init_logger(__name__),
                "MERLIN_MOE_TARGET_SEQ_LENS_ASYNC",
                reason,
                "blocking seq_lens.cpu() on verify builds",
                detail=detail,
            )
        return False
    global _MOE_TSL_LOGGED
    if device is not None and not _MOE_TSL_LOGGED:
        _MOE_TSL_LOGGED = True
        from vllm.logger import init_logger

        init_logger(__name__).info_once(
            "MERLIN_MOE_TARGET_SEQ_LENS_ASYNC=1: target seq_lens async gate "
            "ACTIVE (arch=%s, UV=1, sm_86)",
            arch,
            scope="process",
        )
    return True


def _executes_on_sm86(device=None) -> bool:
    """True when the executing device resolves to sm_86; fails closed otherwise."""
    return _executing_card(device) == 86


def _executing_card(device=None) -> int | None:
    """86 for sm_86 and so on, of the executing device; None when it can't be resolved."""
    global _UNRESOLVED_WARNED, _CAP_QUERY_WARNED, CAP_QUERY_FAILURES
    from vllm.platforms import current_platform

    device_id = execution_device_index(device)
    if device_id is None:
        if not _UNRESOLVED_WARNED:
            _UNRESOLVED_WARNED = True
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "Qwen3.5 sm_86 gate: executing device unresolved (device=%r, CUDA "
                "not initialised or no CUDA device); the gated patches stay OFF for "
                "this caller",
                device,
            )
        return None
    try:
        cap = current_platform.get_device_capability(device_id=device_id)
    except Exception as exc:  # noqa: BLE001
        CAP_QUERY_FAILURES += 1
        if not _CAP_QUERY_WARNED:
            _CAP_QUERY_WARNED = True
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "Qwen3.5 sm_86 gate: device capability query failed for device %r "
                "(%s: %s); the gated patches stay OFF (failing closed). Counted in "
                "qwen35_series.CAP_QUERY_FAILURES; this warning is logged once.",
                device_id,
                type(exc).__name__,
                exc,
            )
        return None
    return None if cap is None else cap.to_int()
