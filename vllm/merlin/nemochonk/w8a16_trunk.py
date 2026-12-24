# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Load-time per-channel symmetric INT8 W8A16 Marlin quantization for NemoChonk.

Quantizes selected BF16 trunk linears (and optionally ``lm_head`` on an
independent switch) module-by-module at load time into Marlin ``uint8b128``
packed weights with per-output-channel BF16 scales (``group_size=-1``,
``zero_points=False``, ``use_fp32_reduce=True``).

Two independent switches, both default off:

* ``MERLIN_NEMOCHONK_W8A16_TRUNK``: converts the 32 GDP blocks' ``wqkv_gate``
  and ``o_proj`` (64 modules), the 28 MoE blocks' ``shared_experts.{w1,w2}``
  (56 modules), and the 4 dense FFN blocks' ``mlp.{w1,w2}`` (8 modules) --
  128 trunk modules total.
* ``MERLIN_NEMOCHONK_W8A16_LM_HEAD``: converts the target ``lm_head``
  (``ParallelLMHead``) independently. Under MTP speculative decoding, the
  original BF16 tensor-parallel shard is preserved as the drafter's own head
  before the target ``lm_head`` is quantized; otherwise MTP is refused.

Left untouched (BF16 / FP32 / MXFP4): routed experts (MXFP4), router/gate,
``routed_expert_{down,up}_proj``, GDP ``w_decay_beta`` and ``conv1d``,
sparse-MQA ``qkv_proj`` and ``o_proj``, sparse indexer, norms, embeddings,
vision tower, and all MTP draft layers and draft head.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
    MarlinLinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    amax_for_tp_weight_quant,
    weight_amax,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader.reload.layerwise import (
    initialize_online_processing,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.parameter import BasevLLMParameter, ModelWeightParameter
from vllm.model_executor.utils import (
    is_weights_pre_processed,
    replace_parameter,
    set_weight_attrs,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

logger = init_logger(__name__)

TRUNK_SWITCH_NAME = "MERLIN_NEMOCHONK_W8A16_TRUNK"
LM_HEAD_SWITCH_NAME = "MERLIN_NEMOCHONK_W8A16_LM_HEAD"
PRESERVED_BF16_WEIGHT_ATTR = "_nemochonk_bf16_draft_lm_head_weight"
PRESERVED_BF16_SOURCE_ATTR = "_nemochonk_bf16_draft_lm_head_source"
BF16_DRAFT_SOURCE_ATTR = "_nemochonk_bf16_draft_source_weight"
BF16_DRAFT_SOURCE_FP_ATTR = "_nemochonk_bf16_draft_source_fingerprint"
DRAFT_SOURCE_WEIGHT_ATTR = "_nemochonk_source_weight"

INT8_SYM_MAX = 127.0
INT8_UINT8_BIAS = 128
MIN_CHANNEL_SCALE = 1e-12
# Process at most ~16M elements per chunk (~64 MiB FP32 scratch) so peak load
# memory stays bounded even on lm_head (131072 x 3072 at TP2).
_QUANT_CHUNK_ELEMS = 16 * 1024 * 1024

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_VISION_PREFIXES: tuple[str, ...] = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.",
)

# Always-excluded suffixes inside trunk decoder layers (documented for audits).
_EXCLUDED_SUBLAYERS: frozenset[str] = frozenset(
    {
        "self_attn.qkv_proj",
        "self_attn.w_decay_beta",
        "self_attn.conv1d",
        "mlp.gate",
        "mlp.routed_expert_down_proj",
        "mlp.routed_expert_up_proj",
    }
)

# Rank-local (N, K) shapes of every NemoChonk W8A16 target across TP1/TP2/TP4.
NEMOCHONK_W8A16_SHAPES: dict[str, dict[int, tuple[int, int]]] = {
    "gdp.wqkv_gate": {1: (18432, 3072), 2: (9216, 3072), 4: (4608, 3072)},
    "gdp.o_proj": {1: (3072, 1536), 2: (3072, 768), 4: (3072, 384)},
    "shared_experts.w1": {1: (4096, 3072), 2: (2048, 3072), 4: (1024, 3072)},
    "shared_experts.w2": {1: (3072, 4096), 2: (3072, 2048), 4: (3072, 1024)},
    "dense_ffn.w1": {1: (12288, 3072), 2: (6144, 3072), 4: (3072, 3072)},
    "dense_ffn.w2": {1: (3072, 12288), 2: (3072, 6144), 4: (3072, 3072)},
    "lm_head": {1: (262144, 3072), 2: (131072, 3072), 4: (65536, 3072)},
}


def w8a16_trunk_enabled() -> bool:
    """True when ``MERLIN_NEMOCHONK_W8A16_TRUNK=1`` (strict 0/1, default off)."""
    return bool(envs.MERLIN_NEMOCHONK_W8A16_TRUNK)


def w8a16_lm_head_enabled() -> bool:
    """True when ``MERLIN_NEMOCHONK_W8A16_LM_HEAD=1`` (strict 0/1, default off)."""
    return bool(envs.MERLIN_NEMOCHONK_W8A16_LM_HEAD)


def _is_ml5_mtp_draft_config(speculative_config: Any) -> bool:
    if getattr(speculative_config, "method", None) != "mtp":
        return False
    draft_mc = getattr(speculative_config, "draft_model_config", None)
    draft_hf = getattr(draft_mc, "hf_config", None) if draft_mc is not None else None
    if draft_hf is not None and hasattr(draft_hf, "get_text_config"):
        draft_hf = draft_hf.get_text_config()
    if draft_hf is None:
        return False
    if getattr(draft_hf, "model_type", None) == "mistral_large5_mtp":
        return True
    archs = getattr(draft_hf, "architectures", None) or ()
    return "MistralLarge5MTP" in archs


def drafter_needs_own_bf16_head(speculative_config: Any) -> bool:
    """Whether the ML5 MTP drafter was built to own its BF16 head (it is then an
    uninitialized placeholder until the target's shard is installed)."""
    return w8a16_lm_head_enabled() and _is_ml5_mtp_draft_config(speculative_config)


def _is_mtp_speculative_config(speculative_config: Any) -> bool:
    return speculative_config is not None and _is_ml5_mtp_draft_config(
        speculative_config
    )


def _bf16_draft_head_missing_reason(
    speculative_config: Any,
    *,
    draft_model: Any = None,
    target_lm_head: Any = None,
    model_config: Any = None,
) -> str | None:
    """Return None if the drafter owns (or will own) a BF16 head, else reason."""
    if getattr(speculative_config, "draft_lm_head_quant", None) is not None:
        return "draft_lm_head_quant must be unset"
    if getattr(speculative_config, "draft_lm_head_quantization", None) is not None:
        return "draft_lm_head_quantization must be unset"
    if draft_model is not None:
        if not getattr(draft_model, "has_own_lm_head", False):
            return "drafter does not set has_own_lm_head=True"
        draft_head = getattr(draft_model, "lm_head", None)
        if draft_head is None:
            return "drafter is missing lm_head"
        if target_lm_head is not None and draft_head is target_lm_head:
            return "drafter lm_head still aliases target lm_head"
        qm = getattr(draft_head, "quant_method", None)
        if not isinstance(qm, UnquantizedEmbeddingMethod):
            return (
                "drafter lm_head must use UnquantizedEmbeddingMethod, "
                f"got {type(qm).__name__}"
            )
        weight = getattr(draft_head, "weight", None)
        if not isinstance(weight, torch.Tensor):
            return "drafter lm_head has no weight tensor"
        if weight.is_meta:
            return "drafter lm_head weight is still on meta"
        if weight.dtype != torch.bfloat16:
            return f"drafter lm_head weight must be bfloat16, got {weight.dtype}"
        if not weight.is_contiguous():
            return "drafter lm_head weight must be contiguous"
        # The placeholder passes every check above with uninitialized values, so
        # require the mark install_preserved_bf16_draft_lm_head leaves.
        if not getattr(draft_head, DRAFT_SOURCE_WEIGHT_ATTR, None):
            return "drafter lm_head was not filled from the target's BF16 shard"
        return None
    if getattr(speculative_config, "method", None) != "mtp":
        method = getattr(speculative_config, "method", None)
        return (
            "only MTP with MistralLarge5MTP preserves its own BF16 draft head "
            f"(got method={method!r})"
        )
    if not _is_ml5_mtp_draft_config(speculative_config):
        return "draft_model_config is not MistralLarge5MTP (missing own BF16 head)"
    if model_config is not None:
        dtype = getattr(model_config, "dtype", None)
        if dtype is not None and dtype != torch.bfloat16:
            return f"target model dtype must be bfloat16, got {dtype}"
    return None


def check_w8a16_speculative_rules(
    speculative_config: Any,
    *,
    draft_model: Any = None,
    target_lm_head: Any = None,
    model_config: Any = None,
) -> None:
    """Enforce the BF16 draft-head rule when speculative decoding is on.

    Allows ``MERLIN_NEMOCHONK_W8A16_LM_HEAD=1`` only when the drafter owns an
    unquantized BF16 ``lm_head`` (verified against the live ``draft_model`` at
    load time, and against the MTP draft config before model construction).
    Otherwise fails closed and names what is missing.
    """
    if speculative_config is None or not w8a16_lm_head_enabled():
        return
    reason = _bf16_draft_head_missing_reason(
        speculative_config,
        draft_model=draft_model,
        target_lm_head=target_lm_head,
        model_config=model_config,
    )
    if reason is not None:
        raise NotImplementedError(
            "NemoChonk: MERLIN_NEMOCHONK_W8A16_LM_HEAD=1 is refused with "
            f"speculative decoding because the draft head must stay BF16 "
            f"({reason}). Keep MERLIN_NEMOCHONK_W8A16_LM_HEAD=0 (trunk W8A16 "
            "runs independently), or provide an owned BF16 MTP draft head."
        )


def _strip_language_model_prefix(prefix: str) -> str:
    if prefix.startswith("language_model."):
        return prefix.removeprefix("language_model.")
    return prefix


def classify_nemochonk_w8a16_target(
    prefix: str,
    *,
    layer_types: Sequence[str] | None = None,
    is_lm_head: bool = False,
    is_draft: bool = False,
    trunk_enabled: bool | None = None,
    lm_head_enabled: bool | None = None,
) -> str | None:
    """Return ``'trunk'``, ``'lm_head'``, or ``None`` for a NemoChonk module.

    Pure classifier over module prefix and model layer layout:
    - Rejects draft models (``is_draft=True``), vision prefixes, and any layer
      index outside ``0..len(layer_types)-1``.
    - For ``lm_head``: matches only exact ``lm_head`` (or
      ``language_model.lm_head``) when ``is_lm_head=True`` and the head switch
      is enabled.
    - For trunk: matches only GDP ``self_attn.wqkv_gate`` and
      ``self_attn.o_proj`` (verified via ``layer_types[idx] ==
      'linear_attention'`` so sparse-MQA ``o_proj`` is never converted),
      ``mlp.shared_experts.{w1,w2}``, and dense ``mlp.{w1,w2}``.
    """
    if is_draft or not prefix:
        return None
    if prefix.startswith(_VISION_PREFIXES):
        return None
    rel = _strip_language_model_prefix(prefix)
    if rel.startswith(_VISION_PREFIXES) or "mtp" in rel.split("."):
        return None

    if is_lm_head:
        head_on = (
            w8a16_lm_head_enabled()
            if lm_head_enabled is None
            else bool(lm_head_enabled)
        )
        return "lm_head" if (head_on and rel == "lm_head") else None

    trunk_on = (
        w8a16_trunk_enabled() if trunk_enabled is None else bool(trunk_enabled)
    )
    if not trunk_on:
        return None

    match = _LAYER_RE.match(rel)
    if match is None:
        return None
    layer_idx = int(match.group(1))
    sub = match.group(2)
    if sub in _EXCLUDED_SUBLAYERS or sub.startswith("self_attn.indexer."):
        return None
    if layer_types is not None and not (0 <= layer_idx < len(layer_types)):
        return None

    if sub == "self_attn.wqkv_gate":
        if layer_types is not None and layer_types[layer_idx] != "linear_attention":
            return None
        return "trunk"
    if sub == "self_attn.o_proj":
        # Sparse-MQA blocks also name their output projection self_attn.o_proj;
        # fail closed unless layer_types confirms this block is GDP.
        if layer_types is None or layer_types[layer_idx] != "linear_attention":
            return None
        return "trunk"
    if sub in ("mlp.shared_experts.w1", "mlp.shared_experts.w2"):
        return "trunk"
    if sub in ("mlp.w1", "mlp.w2"):
        return "trunk"
    return None


def compute_per_channel_int8_scales(
    weight: torch.Tensor,
    *,
    scale_dtype: torch.dtype | None = None,
    reduce_tp: bool = False,
    all_reduce_max: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute symmetric per-output-channel INT8 scales ``[N_local, 1]``.

    For ``RowParallelLinear`` (where input dimension ``K`` is sharded across TP
    ranks), ``reduce_tp=True`` performs an exact ``MAX`` reduction of per-row
    ``amax`` over the TP group before dividing by 127, so every rank derives
    the exact same scale a single TP1 rank would compute over the full row.
    """
    if weight.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor [N, K], got shape {tuple(weight.shape)}"
        )
    target_dtype = weight.dtype if scale_dtype is None else scale_dtype
    amax = weight_amax(weight, dim=1, keepdim=True).to(torch.float32).contiguous()
    if reduce_tp:
        if all_reduce_max is not None:
            amax = all_reduce_max(amax)
        else:
            amax = amax_for_tp_weight_quant(amax, is_sharded=True)
    scales = (amax / INT8_SYM_MAX).clamp_min(MIN_CHANNEL_SCALE).to(target_dtype)
    return scales.contiguous()


def quantize_per_channel_int8(
    weight: torch.Tensor,
    *,
    scales: torch.Tensor | None = None,
    scale_dtype: torch.dtype | None = None,
    reduce_tp: bool = False,
    all_reduce_max: Callable[[torch.Tensor], torch.Tensor] | None = None,
    chunk_elems: int = _QUANT_CHUNK_ELEMS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D BF16/FP16 ``weight`` ``[N, K]`` into Marlin ``uint8b128``.

    Quantizes in bounded row chunks to avoid materializing a full FP32 copy.
    Returns ``(packed, scales)`` where ``packed`` is ``[N, K // 4]`` ``int32``
    with 4 unsigned ``q_s8 + 128`` bytes packed little-endian along ``dim=1``
    and ``scales`` is ``[N, 1]`` in ``scale_dtype`` (default ``weight.dtype``).
    """
    if weight.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor [N, K], got shape {tuple(weight.shape)}"
        )
    n, k = weight.shape
    if k % 4 != 0:
        raise ValueError(
            f"Input dimension K={k} must be divisible by 4 for INT8 packing"
        )
    if scales is None:
        scales = compute_per_channel_int8_scales(
            weight,
            scale_dtype=scale_dtype,
            reduce_tp=reduce_tp,
            all_reduce_max=all_reduce_max,
        )
    elif tuple(scales.shape) != (n, 1):
        raise ValueError(
            f"Expected scales shape ({n}, 1), got {tuple(scales.shape)}"
        )

    scales_f32 = scales.to(torch.float32)
    packed = torch.empty((n, k // 4), dtype=torch.int32, device=weight.device)
    chunk_rows = max(1, chunk_elems // max(k, 1))
    little_endian = sys.byteorder == "little"

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        w_chunk = weight[start:end].to(torch.float32)
        s_chunk = scales_f32[start:end]
        q_s8 = torch.round(w_chunk / s_chunk).clamp_(-INT8_SYM_MAX, INT8_SYM_MAX)
        q_u8 = (q_s8.to(torch.int32) + INT8_UINT8_BIAS).to(torch.uint8)
        if little_endian:
            packed[start:end] = q_u8.contiguous().view(torch.int32)
        else:
            q_i32 = q_u8.to(torch.int32).view(end - start, k // 4, 4)
            packed[start:end] = (
                q_i32[..., 0]
                | (q_i32[..., 1] << 8)
                | (q_i32[..., 2] << 16)
                | (q_i32[..., 3] << 24)
            )
    return packed, scales


def dequantize_per_channel_int8(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dequantize pre-repack ``[N, K // 4]`` ``int32`` ``uint8b128`` weights."""
    if packed.ndim != 2 or packed.dtype != torch.int32:
        raise ValueError(
            f"Expected 2D int32 packed weights, got {tuple(packed.shape)} {packed.dtype}"
        )
    n, k_packed = packed.shape
    if tuple(scales.shape) != (n, 1):
        raise ValueError(
            f"Expected scales shape ({n}, 1), got {tuple(scales.shape)}"
        )
    if sys.byteorder == "little":
        q_u8 = packed.contiguous().view(torch.uint8)
    else:
        bytes_list = [
            ((packed >> (8 * i)) & 0xFF).to(torch.uint8) for i in range(4)
        ]
        q_u8 = torch.stack(bytes_list, dim=-1).reshape(n, k_packed * 4)
    q_s8 = q_u8.to(torch.float32) - float(INT8_UINT8_BIAS)
    deq = q_s8 * scales.to(torch.float32)
    return deq.to(scales.dtype if out_dtype is None else out_dtype)


def _make_vllm_param(
    data: torch.Tensor,
    *,
    input_dim: int,
    output_dim: int,
    packed_dim: int | None = None,
    weight_loader: Callable = default_weight_loader,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> BasevLLMParameter:
    """Build a ``BasevLLMParameter`` without requiring distributed TP init."""
    param = torch.Tensor._make_subclass(BasevLLMParameter, data, False)
    param._weight_loader = weight_loader
    param.tp_rank = tp_rank
    param.tp_size = tp_size
    param.input_dim = input_dim
    param.output_dim = output_dim
    if packed_dim is not None:
        param.packed_dim = packed_dim
    return param


class NemoChonkW8A16LinearMethod(LinearMethodBase):
    """Online per-channel INT8 W8A16 Marlin linear method for NemoChonk.

    Creates the checkpoint weight on ``meta`` and registers layerwise online
    processing so each module is quantized and repacked immediately after its
    own BF16 shards finish loading, freeing the BF16 copy before the next
    module loads.
    """

    uses_meta_device: bool = True
    loads_bf16_weights: bool = True
    supports_lm_head: bool = True
    activation_quant_key = None

    def __init__(
        self,
        *,
        is_lm_head: bool = False,
        preserve_bf16_weight: bool = False,
    ) -> None:
        super().__init__()
        self.is_lm_head = is_lm_head
        self.preserve_bf16_weight = bool(is_lm_head and preserve_bf16_weight)
        self.mp_config: MPLinearLayerConfig | None = None
        self.kernel_cls: type[MPLinearKernel] | None = None
        self.kernel: MPLinearKernel | None = None

    @property
    def supports_pre_processed_weights(self) -> bool:  # type: ignore[override]
        return isinstance(
            self.kernel, MarlinLinearKernel
        ) and self.kernel.config.act_type in (torch.float16, torch.bfloat16)

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        output_size_per_partition = sum(output_partition_sizes)
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                "NemoChonk W8A16 requires bfloat16 or float16 activations, "
                f"got {params_dtype}."
            )
        if input_size_per_partition % 4 != 0:
            raise ValueError(
                "NemoChonk W8A16 requires input_size_per_partition divisible "
                f"by 4, got {input_size_per_partition}."
            )

        self.mp_config = MPLinearLayerConfig(
            full_weight_shape=(input_size, output_size),
            partition_weight_shape=(
                input_size_per_partition,
                output_size_per_partition,
            ),
            weight_type=scalar_types.uint8b128,
            act_type=params_dtype,
            group_size=-1,
            zero_points=False,
        )
        if current_platform.is_cuda():
            ok, reason = MarlinLinearKernel.can_implement(self.mp_config)
            if not ok:
                raise NotImplementedError(
                    "NemoChonk W8A16 requires MarlinLinearKernel: "
                    f"{reason or 'unsupported configuration'}"
                )
            self.kernel_cls = MarlinLinearKernel
        else:
            self.kernel_cls = None
        self.kernel = None

        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.output_partition_sizes = output_partition_sizes
        layer.params_dtype = params_dtype

        weight_loader = extra_weight_attrs.pop("weight_loader", default_weight_loader)
        meta_weight = torch.empty(
            output_size_per_partition,
            input_size_per_partition,
            device="meta",
            dtype=params_dtype,
        )
        try:
            weight: BasevLLMParameter = ModelWeightParameter(
                data=meta_weight,
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
        except AssertionError:
            weight = _make_vllm_param(
                meta_weight,
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
                tp_rank=getattr(layer, "tp_rank", 0),
                tp_size=getattr(layer, "tp_size", 1),
            )
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_parameter("weight", weight)
        initialize_online_processing(layer)

    def process_weights_after_loading(
        self,
        layer: nn.Module,
        *,
        all_reduce_max: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        assert self.mp_config is not None, "create_weights must run first"

        if is_weights_pre_processed():
            if self.kernel_cls is not None:
                self.kernel = self.kernel_cls(
                    self.mp_config,
                    w_q_param_name="weight",
                    w_s_param_name="weight_scale",
                    w_zp_param_name="w_zp",
                )
            layer._already_called_process_weights_after_loading = True
            return

        weight = layer.weight
        if weight.is_meta:
            raise RuntimeError(
                "NemoChonk W8A16 cannot quantize unmaterialized meta weight on "
                f"{getattr(layer, 'prefix', type(layer).__name__)}."
            )

        tp_size = int(getattr(layer, "tp_size", 1))
        tp_rank = int(getattr(layer, "tp_rank", 0))
        is_input_sharded = (
            tp_size > 1
            and layer.input_size_per_partition != layer.input_size
        )
        packed, scales = quantize_per_channel_int8(
            weight.data,
            scale_dtype=layer.params_dtype,
            reduce_tp=is_input_sharded,
            all_reduce_max=all_reduce_max,
        )
        packed_is_cuda = packed.is_cuda

        if self.preserve_bf16_weight:
            from vllm.merlin.four_card_draft_head import _fingerprint

            saved = weight.detach().as_subclass(torch.Tensor)
            if saved.dtype != torch.bfloat16 or not saved.is_contiguous():
                saved = saved.to(dtype=torch.bfloat16).contiguous()
            source = getattr(layer, "prefix", "") or "lm_head"
            setattr(layer, PRESERVED_BF16_WEIGHT_ATTR, saved)
            setattr(layer, PRESERVED_BF16_SOURCE_ATTR, source)
            setattr(layer, BF16_DRAFT_SOURCE_FP_ATTR, _fingerprint(saved))

        # Replace weight and release BF16 source storage BEFORE Marlin repack.
        # When preserving the BF16 shard for the MTP drafter, never call
        # replace_parameter: _in_own_storage would copy the smaller INT8 tensor
        # into the preserved BF16 storage and corrupt it.
        if isinstance(layer.weight, BasevLLMParameter):
            set_weight_attrs(packed, {"packed_dim": 1})
            if self.preserve_bf16_weight:
                layer.register_parameter(
                    "weight",
                    _make_vllm_param(
                        packed,
                        input_dim=1,
                        output_dim=0,
                        packed_dim=1,
                        weight_loader=getattr(
                            layer.weight, "weight_loader", default_weight_loader
                        ),
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                    ),
                )
            else:
                replace_parameter(layer, "weight", packed)
        else:
            layer.register_parameter(
                "weight",
                _make_vllm_param(
                    packed,
                    input_dim=1,
                    output_dim=0,
                    packed_dim=1,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                ),
            )
        del weight

        existing_scale = getattr(layer, "weight_scale", None)
        if isinstance(existing_scale, BasevLLMParameter):
            replace_parameter(layer, "weight_scale", scales)
        else:
            layer.register_parameter(
                "weight_scale",
                _make_vllm_param(
                    scales,
                    input_dim=1,
                    output_dim=0,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                ),
            )

        if self.kernel_cls is not None and packed_is_cuda:
            self.kernel = self.kernel_cls(
                self.mp_config,
                w_q_param_name="weight",
                w_s_param_name="weight_scale",
                w_zp_param_name=None,
            )
            self.kernel.process_weights_after_loading(layer)
            logger.info_once(
                "NemoChonk W8A16 (%s): quantized to Marlin uint8b128 "
                "per-channel symmetric (%d x %d per rank)",
                "lm_head" if self.is_lm_head else "trunk",
                layer.output_size_per_partition,
                layer.input_size_per_partition,
            )
        else:
            self.kernel = None

        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.kernel is not None:
            return self.kernel.apply_weights(layer, x, bias)
        w_deq = dequantize_per_channel_int8(
            layer.weight, layer.weight_scale, out_dtype=x.dtype
        )
        return F.linear(x, w_deq, bias)


def is_w8a16_linear_module(module: nn.Module | None) -> bool:
    """True when ``module`` uses ``NemoChonkW8A16LinearMethod``."""
    return isinstance(
        getattr(module, "quant_method", None), NemoChonkW8A16LinearMethod
    )


def _current_ml5_text_config() -> Any:
    vc = get_current_vllm_config_or_none()
    if vc is None or getattr(vc, "model_config", None) is None:
        return None
    mc = vc.model_config
    return getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)


def install_preserved_bf16_draft_lm_head(
    draft_model: nn.Module,
    target_lm_head: nn.Module,
) -> nn.Module | None:
    """Install the target's preserved BF16 lm_head shard onto the drafter.

    Moves ownership to ``draft_model.lm_head`` without copying the tensor,
    records the source weight name on both modules (keeping only the 24-byte
    fingerprint on the target), and drops the temporary BF16 reference from
    ``target_lm_head``.
    """
    saved = getattr(target_lm_head, PRESERVED_BF16_WEIGHT_ATTR, None)
    if not isinstance(saved, torch.Tensor):
        return None
    if saved.is_meta or saved.dtype != torch.bfloat16 or not saved.is_contiguous():
        raise ValueError(
            "NemoChonk: preserved BF16 draft lm_head shard must be a "
            f"contiguous materialized BF16 tensor, got dtype={saved.dtype}, "
            f"is_meta={saved.is_meta}, contiguous={saved.is_contiguous()}."
        )
    draft_lm_head = getattr(draft_model, "lm_head", None)
    if not isinstance(draft_lm_head, ParallelLMHead):
        raise ValueError(
            "NemoChonk: drafter must provide a ParallelLMHead to own the "
            f"preserved BF16 shard, got {type(draft_lm_head).__name__}."
        )
    if not isinstance(draft_lm_head.quant_method, UnquantizedEmbeddingMethod):
        raise ValueError(
            "NemoChonk: draft lm_head must use UnquantizedEmbeddingMethod, "
            f"got {type(draft_lm_head.quant_method).__name__}."
        )
    expected_shape = (
        draft_lm_head.output_size_per_partition,
        draft_lm_head.input_size_per_partition,
    )
    if tuple(saved.shape) != expected_shape:
        raise ValueError(
            "NemoChonk: preserved BF16 draft lm_head shard shape "
            f"{tuple(saved.shape)} does not match draft head {expected_shape}."
        )
    target_expected = (
        getattr(target_lm_head, "output_size_per_partition", None),
        getattr(target_lm_head, "input_size_per_partition", None),
    )
    if target_expected != (None, None) and tuple(saved.shape) != target_expected:
        raise ValueError(
            "NemoChonk: preserved BF16 draft lm_head shard shape "
            f"{tuple(saved.shape)} does not match target head {target_expected}."
        )
    source = getattr(target_lm_head, PRESERVED_BF16_SOURCE_ATTR, None) or "lm_head"
    old_param = getattr(draft_lm_head, "weight", None)
    weight_loader = getattr(old_param, "weight_loader", default_weight_loader)
    tp_rank = int(getattr(draft_lm_head, "tp_rank", 0))
    tp_size = int(getattr(draft_lm_head, "tp_size", 1))
    draft_lm_head.register_parameter(
        "weight",
        _make_vllm_param(
            saved,
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
            tp_rank=tp_rank,
            tp_size=tp_size,
        ),
    )
    if hasattr(draft_lm_head, "update_param_tp_status"):
        draft_lm_head.update_param_tp_status()
    setattr(draft_lm_head, DRAFT_SOURCE_WEIGHT_ATTR, source)
    setattr(target_lm_head, BF16_DRAFT_SOURCE_ATTR, source)
    delattr(target_lm_head, PRESERVED_BF16_WEIGHT_ATTR)
    if hasattr(target_lm_head, PRESERVED_BF16_SOURCE_ATTR):
        delattr(target_lm_head, PRESERVED_BF16_SOURCE_ATTR)
    return draft_lm_head


def maybe_get_w8a16_quant_method(
    layer: nn.Module,
    prefix: str,
    *,
    layer_types: Sequence[str] | None = None,
    is_draft: bool | None = None,
    trunk_enabled: bool | None = None,
    lm_head_enabled: bool | None = None,
    preserve_bf16_weight: bool | None = None,
) -> NemoChonkW8A16LinearMethod | None:
    """Return ``NemoChonkW8A16LinearMethod`` when ``layer``/``prefix`` is
    selected by the NemoChonk W8A16 switches, else ``None``.
    """
    is_head = isinstance(layer, ParallelLMHead)
    if not is_head and not isinstance(layer, LinearBase):
        return None

    trunk_on = (
        w8a16_trunk_enabled() if trunk_enabled is None else bool(trunk_enabled)
    )
    head_on = (
        w8a16_lm_head_enabled()
        if lm_head_enabled is None
        else bool(lm_head_enabled)
    )
    if is_head and not head_on:
        return None
    if not is_head and not trunk_on:
        return None

    if layer_types is None or is_draft is None:
        hf_cfg = _current_ml5_text_config()
        if hf_cfg is not None:
            if is_draft is None:
                is_draft = getattr(hf_cfg, "model_type", None) == "mistral_large5_mtp"
            if layer_types is None:
                layer_types = getattr(hf_cfg, "layer_types", None)
    if is_draft is None:
        is_draft = False

    kind = classify_nemochonk_w8a16_target(
        prefix,
        layer_types=layer_types,
        is_lm_head=is_head,
        is_draft=is_draft,
        trunk_enabled=trunk_on,
        lm_head_enabled=head_on,
    )
    if kind is None:
        return None
    preserve = False
    if kind == "lm_head":
        if preserve_bf16_weight is None:
            vc = get_current_vllm_config_or_none()
            spec = getattr(vc, "speculative_config", None) if vc is not None else None
            preserve = _is_mtp_speculative_config(spec)
        else:
            preserve = bool(preserve_bf16_weight)
    return NemoChonkW8A16LinearMethod(
        is_lm_head=(kind == "lm_head"),
        preserve_bf16_weight=preserve,
    )


def compute_w8a16_logits(
    logits_processor: Any,
    lm_head: ParallelLMHead,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None = None,
    skip_gather: bool = False,
) -> torch.Tensor | None:
    """Compute logits for a W8A16 ``ParallelLMHead`` honoring ``head_dtype``."""
    bias = (
        embedding_bias
        if embedding_bias is not None
        else getattr(lm_head, "bias", None)
    )
    logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=bias)
    head_dtype = getattr(logits_processor, "head_dtype", None)
    if head_dtype is not None and logits.dtype != head_dtype:
        logits = logits.to(head_dtype)
    if not skip_gather and lm_head.tp_size > 1:
        logits = logits_processor._gather_logits(logits)
    if logits is not None:
        if not skip_gather:
            logits = logits[..., : logits_processor.org_vocab_size]
        soft_cap = getattr(logits_processor, "soft_cap", None)
        if soft_cap is not None:
            logits.div_(soft_cap).tanh_().mul_(soft_cap)
        scale = getattr(logits_processor, "scale", 1.0)
        if scale != 1.0:
            logits *= scale
    return logits


__all__ = [
    "BF16_DRAFT_SOURCE_ATTR",
    "BF16_DRAFT_SOURCE_FP_ATTR",
    "DRAFT_SOURCE_WEIGHT_ATTR",
    "INT8_SYM_MAX",
    "INT8_UINT8_BIAS",
    "LM_HEAD_SWITCH_NAME",
    "MIN_CHANNEL_SCALE",
    "NEMOCHONK_W8A16_SHAPES",
    "NemoChonkW8A16LinearMethod",
    "PRESERVED_BF16_SOURCE_ATTR",
    "PRESERVED_BF16_WEIGHT_ATTR",
    "TRUNK_SWITCH_NAME",
    "check_w8a16_speculative_rules",
    "classify_nemochonk_w8a16_target",
    "compute_per_channel_int8_scales",
    "compute_w8a16_logits",
    "dequantize_per_channel_int8",
    "drafter_needs_own_bf16_head",
    "install_preserved_bf16_draft_lm_head",
    "is_w8a16_linear_module",
    "maybe_get_w8a16_quant_method",
    "quantize_per_channel_int8",
    "w8a16_lm_head_enabled",
    "w8a16_trunk_enabled",
]
