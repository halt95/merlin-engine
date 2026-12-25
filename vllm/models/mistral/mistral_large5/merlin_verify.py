# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Merlin config verification for Mistral Large 5 / NemoChonk.

Based on ``MistralLarge5ForCausalLMConfig`` from upstream vLLM PR #75326
(``vllm/model_executor/models/config.py``), registered through
``register_model_config`` so the upstream-owned config map is not edited.

Merlin rules applied here (each refuses rather than silently switching):

* FP8 KV on every layer: ``--kv-cache-dtype auto`` becomes ``fp8_ds_mla``
  (528-byte rows of FP8 K and V with their scales); any other KV dtype is
  refused. The draft layer shares the cache config, and its HF config is
  forced to ``dsa_fp8_kv_cache=True`` (``config_remap``).
* FP32 recurrent (GDP/GDN) state: ``mamba_ssm_cache_dtype`` ``auto`` becomes
  ``float32``; any other value is refused.
* Tensor parallel first: pipeline parallel and expert parallel are refused
  until they are validated on hardware, unless ``MERLIN_NEMOCHONK_PP_EP=1``
  (validation rows only). Admitted: TP-only at a TP that divides the heads
  (1, 2, 4, 8) and TP2 x PP2, TP2 x PP4, TP4 x PP2, each + EP.
* Vision tower resident: ``MistralLarge5ForConditionalGeneration`` refuses the
  UVA weight offloader (the only backend that offloads towers) while images
  are enabled; ``--limit-mm-per-prompt image=0`` / ``--language-model-only``
  build no tower and say so in a WARNING (text-only serve).
"""

import os
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

ML5_ARCHITECTURES = (
    "MistralLarge5ForCausalLM",
    "MistralLarge5ForConditionalGeneration",
)
ML5_VISION_ARCHITECTURES = ("MistralLarge5ForConditionalGeneration",)
FP8_KV_DTYPE = "fp8_ds_mla"


def check_parallel(vllm_config: "VllmConfig", allow_pp_ep: bool) -> None:
    """Admit TP-only (TP 1, 2, 4, 8) and the PP/EP layouts of
    ``pp_ep.ADMITTED_PP_EP_LAYOUTS`` (TP2 x PP2 the default lane, TP1 x PP3 for
    three cards, TP2 x PP4 and TP4 x PP2 for eight); refuse other layouts unless
    ``MERLIN_NEMOCHONK_PP_EP=1``.

    For PP the block partition (``VLLM_PP_LAYER_PARTITION``, counted in the 40
    fused blocks, not the 72 sublayers) is validated and logged per stage.
    """
    from vllm.models.mistral.mistral_large5 import pp_ep

    parallel = vllm_config.parallel_config
    tp = int(getattr(parallel, "tensor_parallel_size", 1))
    pp = int(parallel.pipeline_parallel_size)
    ep = bool(parallel.enable_expert_parallel)
    reason = pp_ep.check_layout(tp, pp, ep)
    if reason is not None:
        if not allow_pp_ep:
            what = (
                "pipeline parallel"
                if pp > 1
                else "expert parallel"
                if ep
                else "tensor parallel size"
            )
            raise NotImplementedError(
                f"NemoChonk: {what} is not validated at TP{tp} x PP{pp}"
                f"{' + EP' if ep else ''} ({reason}). Use tensor parallel only "
                "(TP 1, 2, 4, 8), TP1 x PP3, TP2 x PP2 + EP, TP2 x PP4 + EP or "
                "TP4 x PP2 + EP, or set MERLIN_NEMOCHONK_PP_EP=1 for a validation row."
            )
        logger.warning(
            "NemoChonk: MERLIN_NEMOCHONK_PP_EP=1, running an "
            "UNVALIDATED layout (TP%d x PP%d, EP=%s); validation rows only.",
            tp,
            pp,
            ep,
        )
    check_dcp(tp, pp, ep, parallel, allow_pp_ep)
    check_layout_levers(tp, pp, ep, allow_pp_ep)
    if pp > 1:
        model_config = getattr(vllm_config, "model_config", None)
        hf = getattr(model_config, "hf_text_config", None)
        pattern = getattr(hf, "hybrid_layer_pattern", None)
        if pattern:
            value = pp_ep.default_partition_env(len(pp_ep.block_kinds(pattern)), pp)
            if value is not None:
                # make_layers reads the split from the environment; vLLM's own
                # even split for PP3 (13,14,13) is not the planned one.
                os.environ["VLLM_PP_LAYER_PARTITION"] = value
                logger.info(
                    "NemoChonk: PP%d default split VLLM_PP_LAYER_PARTITION=%s",
                    pp,
                    value,
                )
            counts = pp_ep.parse_partition(
                pp_ep.env_partition(), len(pp_ep.block_kinds(pattern)), pp
            )
            # Workers get the split with the config and check their own against
            # it (nvidia/model.py): a node whose environment says otherwise must
            # not build other layers than the plan.
            hf.merlin_pp_partition = list(counts)
            for sc in pp_ep.stage_contents(pattern, counts):
                logger.info(
                    "NemoChonk PP stage %d: blocks %d-%d (%d attention, "
                    "%d GDP, %d MoE, %d dense)",
                    sc.stage,
                    sc.start,
                    sc.end - 1,
                    sc.attention,
                    sc.gdp,
                    sc.moe,
                    sc.dense,
                )


# Speed levers built for the 4-card TP2 x PP2 lane: (env name, what it assumes,
# the layouts it is proven on). They read their own env switch; an octo or any
# other layout must not run them silently (the 8-card audit).
_LAYOUT_LEVERS = (
    (
        "MERLIN_NEMOCHONK_PAIR_REDUCE",
        "the paired MoE all-reduce packs two TP2 reductions (BF16 commutativity "
        "of two addends; a larger TP group changes the reduction order)",
        lambda tp, pp, ep: tp == 2,
        "TP2",
    ),
    (
        "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD",
        "the split draft head splits the head between stage 0 and the last "
        "stage over TP2 or TP4 (TP2xPP2, TP4xPP2, or TP2xPP4)",
        lambda tp, pp, ep: (tp, pp, ep) in ((2, 2, True), (4, 2, True), (2, 4, True)),
        "TP2 x PP2 + EP, TP4 x PP2 + EP, or TP2 x PP4 + EP",
    ),
    (
        "MERLIN_NEMOCHONK_C1_HEAD",
        "the c1 split head pairs stage 0 and the last stage (TP2xPP2, TP4xPP2, or TP2xPP4)",
        lambda tp, pp, ep: (tp, pp, ep) in ((2, 2, True), (4, 2, True), (2, 4, True)),
        "TP2 x PP2 + EP, TP4 x PP2 + EP, or TP2 x PP4 + EP",
    ),
)


def check_layout_levers(tp: int, pp: int, ep: bool, allow_pp_ep: bool) -> None:
    """Refuse a TP2 x PP2 lever switched on at a layout it was not proven on.

    The fused all-reduce + wide residual and the DCP IPC combine return to the
    stock path on their own at a TP/DCP group that is not 2 (they fail closed);
    the levers above have no such guard, so the engine refuses them here.
    ``MERLIN_NEMOCHONK_PP_EP=1`` (validation rows) lets one through."""
    for name, why, ok, where in _LAYOUT_LEVERS:
        if os.environ.get(name, "0").strip() != "1" or ok(tp, pp, ep):
            continue
        if not allow_pp_ep:
            raise NotImplementedError(
                f"NemoChonk: {name}=1 is refused at TP{tp} x PP{pp}"
                f"{' + EP' if ep else ''}: {why}; it is validated at {where} only. "
                f"Unset {name}, or set MERLIN_NEMOCHONK_PP_EP=1 for a validation row."
            )
        logger.warning(
            "NemoChonk: MERLIN_NEMOCHONK_PP_EP=1, %s=1 on an UNVALIDATED "
            "layout (TP%d x PP%d, EP=%s); validation rows only.",
            name,
            tp,
            pp,
            ep,
        )


# DCP is admitted where each stage's TP group is the validated pair (TP2, the
# two-rank IPC combine and fused select): TP2 x PP2 + EP, TP2 x PP4 + EP and the
# two-card TP2 x PP1 (EP off; the pair check runs exactly this group). TP4 x PP2 would
# be DCP4: the fused select sorts world * K = 8,192 keys in registers
# (``dcp_topk_sm86._select_gathered_kernel``) and the IPC combine is two-rank, so
# it stays refused until a box row proves it.
DCP_LAYOUTS = ((2, 2, True), (2, 4, True), (2, 1, False))


def check_dcp(tp: int, pp: int, ep: bool, parallel, allow_pp_ep: bool) -> None:
    """Decode context parallelism (DCP2).

    The single KV head's tokens are split over the ranks of each stage's TP
    group, so DCP must span that group (DCP == TP) and PCP stays off. The
    validated layouts are TP2 x PP2 + EP with DCP2 (the pp2tp2 lane), TP2 x PP4
    + EP and TP2 x PP1 (two cards, EP off); DCP on any other layout needs ``MERLIN_NEMOCHONK_PP_EP=1`` (validation rows only).
    """
    dcp = int(getattr(parallel, "decode_context_parallel_size", 1) or 1)
    if dcp == 1:
        return
    pcp = int(getattr(parallel, "prefill_context_parallel_size", 1) or 1)
    if pcp != 1:
        raise NotImplementedError("NemoChonk: DCP with PCP is not supported")
    if dcp != tp:
        raise NotImplementedError(
            f"NemoChonk: DCP {dcp} must equal the stage's TP size ({tp}): "
            "the one KV head's tokens are split over the whole TP group"
        )
    interleave = int(getattr(parallel, "cp_kv_cache_interleave_size", 1) or 1)
    validated = (tp, pp, ep) in DCP_LAYOUTS
    if not validated:
        if not allow_pp_ep:
            raise NotImplementedError(
                f"NemoChonk: DCP{dcp} is validated on TP2 x PP2 + EP, "
                "TP2 x PP4 + EP and TP2 x PP1 (two cards, no EP) only "
                f"(got TP{tp} x PP{pp}{' + EP' if ep else ''}); set "
                "MERLIN_NEMOCHONK_PP_EP=1 for a validation row."
            )
        logger.warning(
            "NemoChonk: MERLIN_NEMOCHONK_PP_EP=1, DCP%d on an UNVALIDATED "
            "layout (TP%d x PP%d, EP=%s); validation rows only.",
            dcp,
            tp,
            pp,
            ep,
        )
    logger.info(
        "NemoChonk DCP%d: each TP%d group splits the single KV head's "
        "tokens (interleave %d); attention LSE-merged, indexer top-k merged exactly",
        dcp,
        tp,
        interleave,
    )


def _uva_offload_active(offload_config) -> bool:
    if offload_config is None:
        return False
    backend = getattr(offload_config, "offload_backend", "auto")
    uva_gb = getattr(getattr(offload_config, "uva", None), "cpu_offload_gb", 0) or 0
    group = getattr(getattr(offload_config, "prefetch", None), "offload_group_size", 0)
    if backend == "uva":
        return uva_gb > 0
    if backend == "auto":
        return not (group or 0) > 0 and uva_gb > 0
    return False


def check_vision_resident(vllm_config: "VllmConfig") -> None:
    """The Pixtral-style tower stays resident on the GPU (no staged or offloaded
    vision tower). Only the UVA offloader wraps towers (``supports_tower_offload``),
    so it is refused while images are enabled. On PP > 1 the tower is built on
    the first stage only, which is resident (encoders run there)."""
    model_config = vllm_config.model_config
    if model_config is None:
        return
    archs = getattr(model_config, "architectures", None) or []
    if not any(a in ML5_VISION_ARCHITECTURES for a in archs):
        return
    mm_config = getattr(model_config, "multimodal_config", None)
    images_on = mm_config is not None and not getattr(
        mm_config, "language_model_only", False
    )
    if images_on and hasattr(mm_config, "get_limit_per_prompt"):
        images_on = mm_config.get_limit_per_prompt("image") != 0
    if not images_on:
        logger.warning(
            "NemoChonk: images disabled for this serve (image limit 0 or "
            "language-model-only); the vision tower is NOT built and image "
            "inputs are refused. Text-only serve."
        )
        return
    if _uva_offload_active(getattr(vllm_config, "offload_config", None)):
        raise NotImplementedError(
            "NemoChonk: CPU (UVA) weight offload would offload the vision "
            "tower; Merlin keeps the vision tower resident. Drop --cpu-offload-gb "
            "or serve text-only with --limit-mm-per-prompt '{\"image\": 0}'."
        )


def apply_cache_rules(vllm_config: "VllmConfig") -> None:
    """FP8 KV on every attention layer; FP32 recurrent state."""
    cache_config = vllm_config.cache_config
    if cache_config.cache_dtype == "auto":
        cache_config.cache_dtype = FP8_KV_DTYPE
        logger.info_once("NemoChonk: fp8_ds_mla KV cache on every layer")
    elif cache_config.cache_dtype != FP8_KV_DTYPE:
        raise NotImplementedError(
            f"NemoChonk: kv-cache-dtype {cache_config.cache_dtype!r} "
            f"refused; Merlin serves FP8 KV ({FP8_KV_DTYPE}) on every layer"
        )
    if cache_config.mamba_ssm_cache_dtype == "auto":
        cache_config.mamba_ssm_cache_dtype = "float32"
    elif cache_config.mamba_ssm_cache_dtype != "float32":
        raise NotImplementedError(
            "NemoChonk: mamba_ssm_cache_dtype "
            f"{cache_config.mamba_ssm_cache_dtype!r} refused; the GDP recurrent "
            "state stays FP32"
        )
    if not cache_config.user_specified_block_size:
        cache_config.block_size = 64


def check_speculative(vllm_config: "VllmConfig") -> None:
    """FP8 KV on the MTP draft; RecoverSSM advice; adaptive MTP gate.

    A ``speculative_config.kv_cache_dtype`` other than ``fp8_ds_mla`` and any
    ``--kv-cache-dtype-skip-layers`` entry are refused: either would put a
    layer, the draft included, on BF16 KV. Dynamic speculative decoding is
    admitted only for the exact approved adaptive ``K=3/2`` schedule
    (``vllm.merlin.nemochonk.adaptive_mtp``). GDP RecoverSSM
    (``gdp_recoverssm``) is the speculative path; MTP without
    ``--use-replayssm`` keeps the baseline per-draft state blocks and a warning
    says so."""
    cache_config = vllm_config.cache_config
    if cache_config.kv_cache_dtype_skip_layers:
        raise NotImplementedError(
            "NemoChonk: --kv-cache-dtype-skip-layers "
            f"{cache_config.kv_cache_dtype_skip_layers!r} refused; Merlin serves "
            f"FP8 KV ({FP8_KV_DTYPE}) on every layer, the MTP draft included"
        )
    spec = vllm_config.speculative_config
    if spec is None:
        return

    from vllm.merlin.nemochonk.w8a16_trunk import check_w8a16_speculative_rules

    check_w8a16_speculative_rules(
        spec, model_config=getattr(vllm_config, "model_config", None)
    )
    if spec.kv_cache_dtype not in (None, FP8_KV_DTYPE):
        raise NotImplementedError(
            "NemoChonk: speculative kv_cache_dtype "
            f"{spec.kv_cache_dtype!r} refused; the MTP draft keeps FP8 KV "
            f"({FP8_KV_DTYPE}), as every target layer does"
        )
    if getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None:
        from vllm.merlin.nemochonk.adaptive_mtp import check_nemochonk_dynamic_sd

        sched_cfg = getattr(vllm_config, "scheduler_config", None)
        max_seqs = getattr(sched_cfg, "max_num_seqs", None)
        parallel_cfg = getattr(vllm_config, "parallel_config", None)
        dp = getattr(parallel_cfg, "data_parallel_size", None)
        pp = getattr(parallel_cfg, "pipeline_parallel_size", None)
        check_nemochonk_dynamic_sd(
            spec,
            max_num_seqs=max_seqs,
            data_parallel_size=dp if isinstance(dp, int) else None,
            pipeline_parallel_size=pp if isinstance(pp, int) else None,
        )
        logger.info_once(
            "NemoChonk: adaptive MTP depth active (K=3 for B_step<=2, "
            "K=2 for B_step>=3; distribution-exact)"
        )
    num_spec = spec.num_speculative_tokens or 0
    draft = getattr(spec, "draft_model_config", None)
    depth = getattr(getattr(draft, "hf_config", None), "mtp_depth", None)
    if depth and num_spec > int(depth):
        logger.warning(
            "NemoChonk: num_speculative_tokens=%d exceeds the MTP "
            "head's trained depth %d; acceptance past depth is untrained.",
            num_spec,
            int(depth),
        )
    if num_spec and not cache_config.use_replayssm:
        logger.warning(
            "NemoChonk: MTP without --use-replayssm keeps %d extra GDP "
            "state blocks per request (the KV pool shrinks); pass "
            "--use-replayssm for GDP RecoverSSM.",
            num_spec,
        )


def register() -> None:
    """Register the verify hook for the ML5 architectures (idempotent)."""
    from vllm import envs
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        HybridAttentionMambaModelConfig,
        VerifyAndUpdateConfig,
        _set_deepseek_indexer_logits_dtype,
        register_model_config,
    )

    class MistralLarge5ForCausalLMConfig(VerifyAndUpdateConfig):
        """Model config verification for Mistral Large 5 on Merlin."""

        @staticmethod
        def verify_and_update_config(vllm_config: "VllmConfig") -> None:
            check_parallel(vllm_config, bool(envs.MERLIN_NEMOCHONK_PP_EP))
            check_vision_resident(vllm_config)
            # KV and state dtypes first: the hybrid check sizes pages with them.
            apply_cache_rules(vllm_config)
            check_speculative(vllm_config)  # FP8 draft KV, RecoverSSM
            HybridAttentionMambaModelConfig.verify_and_update_config(vllm_config)
            model_config = vllm_config.model_config
            if model_config is not None and getattr(
                model_config.hf_text_config, "index_topk", None
            ):
                _set_deepseek_indexer_logits_dtype(vllm_config)

    for arch in ML5_ARCHITECTURES:
        if getattr(MODELS_CONFIG_MAP.get(arch), "__name__", "") != (
            MistralLarge5ForCausalLMConfig.__name__
        ):
            register_model_config(arch, MistralLarge5ForCausalLMConfig)
