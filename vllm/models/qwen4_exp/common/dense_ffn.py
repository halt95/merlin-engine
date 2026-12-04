# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Dense-FFN layer selection for Qwen4Exp-style checkpoints.

Flash-Next (Qwen3.8-Flash-Next) puts a routed MoE block on every decoder layer
and on its MTP layer. A dense model built from the same blocks (hyper-connections
+ GDN + QSA attention) needs a gated MLP (gate/up/down) instead. Upstream had this
branch until vllm PR 57387; this module restores its selection rule.

A layer is dense when any of these holds (checked in order):

1. ``VLLM_QWEN4EXP_DENSE_FFN=1`` (registered in ``vllm/merlin/envs.py``, so it
   is a compile/AOT cache factor; exactly ``"0"``/``"1"``, anything else is a
   boot error): every layer, the MTP layer included. This is for a dense
   checkpoint loaded through the ``Qwen4ExpTextConfig`` class (directly or
   through the alias table): that class fills in ``num_experts=512`` when
   ``config.json`` has no such key, and refuses ``num_experts=0``, so the config
   alone can't say "dense".
2. The model has no routed experts: ``num_experts`` is missing, ``None`` or 0.
   ``intermediate_size`` is then required.
3. Upstream's per-layer rule (as before vllm PR 57387, Qwen2-MoE/Qwen3-Next
   convention). A layer is dense when its 0-based index is in
   ``mlp_only_layers``, or when ``(index + 1) % decoder_sparse_step != 0``.
   ``decoder_sparse_step`` defaults to 1, which means every layer is MoE.

MTP layers sit at index ``num_hidden_layers + i`` and take rule 3 at that index,
exactly as upstream did. So ``decoder_sparse_step`` reaches the MTP layer, and
listing every backbone index in ``mlp_only_layers`` does NOT make the MTP layer
dense: an all-dense model says so through rule 1, rule 2, or by listing the MTP
index in ``mlp_only_layers`` too.

``intermediate_size`` alone (with ``num_experts > 0``) does not select dense:
Qwen3-Next configs carry both. A Flash-Next config has no ``intermediate_size``,
no ``mlp_only_layers`` and no ``decoder_sparse_step``, so it builds MoE on every
layer exactly as before.
"""

from typing import Any

from vllm import envs

ENV_DENSE_FFN = "VLLM_QWEN4EXP_DENSE_FFN"


def env_forces_dense() -> bool:
    """The registered strict 0/1 switch; raises on any other value."""
    return bool(envs.VLLM_QWEN4EXP_DENSE_FFN)


def has_routed_experts(config: Any) -> bool:
    """False when the config declares no routed experts (or the env forces dense)."""
    if env_forces_dense():
        return False
    return bool(getattr(config, "num_experts", None) or 0)


def _sparse_step(config: Any) -> int:
    step = getattr(config, "decoder_sparse_step", None)
    step = 1 if step is None else int(step)
    if step < 1:
        raise ValueError(f"Qwen4Exp decoder_sparse_step must be >= 1, got {step}")
    return step


def is_moe_layer(config: Any, layer_idx: int) -> bool:
    """Whether decoder layer ``layer_idx`` (0-based; MTP layers continue the
    numbering at ``num_hidden_layers``) builds the routed MoE block."""
    if not has_routed_experts(config):
        return False
    mlp_only_layers = getattr(config, "mlp_only_layers", None) or ()
    if layer_idx in mlp_only_layers:
        return False
    return (layer_idx + 1) % _sparse_step(config) == 0


def dense_intermediate_size(config: Any) -> int:
    """The dense MLP width. Fails loudly when a dense layer has none."""
    size = getattr(config, "intermediate_size", None)
    if not size or int(size) <= 0:
        raise ValueError(
            "Qwen4Exp dense FFN layer selected (no routed experts, "
            f"mlp_only_layers, decoder_sparse_step or {ENV_DENSE_FFN}=1) but the "
            f"config has no positive intermediate_size (got {size!r})"
        )
    return int(size)


def refuse_dense_expert_parallel(config: Any, parallel_config: Any) -> None:
    """Config-time refusal of ``--enable-expert-parallel`` on a dense model.

    On the env path ``num_experts`` stays at the class default (512), so
    ``model_config.is_moe`` is True and vLLM would set EP up although no layer
    builds a MoE block. A config that declares no routed experts is refused
    the same way.
    """
    if not getattr(parallel_config, "enable_expert_parallel", False):
        return
    if has_routed_experts(config):
        return
    reason = (
        f"{ENV_DENSE_FFN}=1"
        if env_forces_dense()
        else f"num_experts={getattr(config, 'num_experts', None)!r}"
    )
    raise ValueError(
        f"Qwen4Exp dense FFN ({reason}) builds no MoE layer, so "
        "--enable-expert-parallel has nothing to shard; drop it "
        "(profile rows: ep false)"
    )


def has_dense_layer(config: Any) -> bool:
    """Whether any decoder layer (MTP layers included) builds the dense MLP."""
    total = int(getattr(config, "num_hidden_layers", 0) or 0)
    total += int(getattr(config, "mtp_num_hidden_layers", 0) or 0)
    return any(not is_moe_layer(config, i) for i in range(max(total, 1)))


def refuse_dense_on_rocm(config: Any, is_rocm: bool) -> None:
    """the ROCm Qwen4Exp decoder (``amd/model.py``)
    builds the routed MoE block on every layer; the dense MLP exists on the
    CUDA path only. A dense model (dense Qwen 4 ``qwen4``/``Qwen4For*``, or
    any config selecting a dense layer) is refused there with a clear error
    instead of a MoE block with no checkpoint weights."""
    if not is_rocm or not has_dense_layer(config):
        return
    raise NotImplementedError(
        "dense Qwen4Exp / dense Qwen 4 (a dense MLP in place of the MoE block) "
        "is implemented on CUDA only in this release; the ROCm Qwen4Exp model "
        "builds the MoE block on every layer. Serve it on an NVIDIA GPU"
    )
