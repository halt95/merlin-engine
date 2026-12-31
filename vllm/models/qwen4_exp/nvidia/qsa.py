# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""NVIDIA QSA owner with Triton kernels."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.hisparse.runtime import (
    HiSparsePrefillStagingPlan,
    build_hisparse_prefill_staging_plan,
    hisparse_staging_block_capacity,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    SparseCacheRole,
    get_kv_quant_mode,
)

from ..common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from ..common.qsa_indexer import QSAIndexerMetadata, qsa_kv_cache_dtype
from .ops.qsa_flashinfer import (
    GROUP_SIZE,
    get_workspace_size,
    is_flashinfer_qsa_supported,
    qsa_sparse_paged_prefill,
)
from .qsa_indexer import QSAIndexer
from .mtp_kv_scales import qsa_kv_scale_entries
from .ops.qsa import qsa_e4m3_uses_native_cast

logger = init_logger(__name__)

_QSA_CLIP_ENV = "VLLM_QSA_KV_CLIP_COUNT"
_qsa_clip_raw = os.environ.get(_QSA_CLIP_ENV, "").strip()
try:
    _qsa_clip_interval = float(_qsa_clip_raw) if _qsa_clip_raw else 0.0
except ValueError as exc:  # fail closed: a set-but-broken gate must not be silent
    raise ValueError(
        f"{_QSA_CLIP_ENV} must be a read interval in seconds, got {_qsa_clip_raw!r}"
    ) from exc
if _qsa_clip_raw and not (math.isfinite(_qsa_clip_interval) and _qsa_clip_interval > 0.0):
    raise ValueError(
        f"{_QSA_CLIP_ENV} must be a finite positive number of seconds, got {_qsa_clip_raw!r}"
    )
_qsa_clip_counters: dict[str, torch.Tensor] = {}
# Per layer [k, v] peak |x| / ceiling (written, finite rows): >1 is how far past the
# scale a run reached (how much headroom it needed); <1 is the headroom left.
_qsa_clip_peaks: dict[str, torch.Tensor] = {}
# The reader must never block on the compute stream; see
# guard_telemetry.NonBlockingReader.
from vllm.v1.worker.guard_telemetry import (  # noqa: E402
    NonBlockingReader as _NonBlockingReader,
)

_qsa_clip_nb = _NonBlockingReader()
_qsa_clip_reader_started = False
_qsa_clip_lock = threading.Lock()


def _qsa_clip_reader() -> None:
    # A reading lags the counter by up to two intervals: write a pass line on every
    # change (a short run read "layers=0" from the one pre-traffic line) and warn when no layer was seen.
    last: dict[str, tuple[int, int]] = {}
    peaks_seen: dict[str, tuple[float, float]] = {}
    seen: tuple[int, int, int] | None = None
    passes = 0
    while True:
        time.sleep(_qsa_clip_interval)
        passes += 1
        try:
            totals_k = totals_v = 0
            for name, ctr in list(_qsa_clip_counters.items()):
                if not _qsa_clip_nb.registered(name):
                    _qsa_clip_nb.register(name, ctr)  # reader thread: never capturing
            for name, pk in list(_qsa_clip_peaks.items()):
                if not _qsa_clip_nb.registered((name, "peak")):
                    _qsa_clip_nb.register((name, "peak"), pk)
            ready = _qsa_clip_nb.poll()
            for name in list(_qsa_clip_peaks):
                row = ready.get((name, "peak"))
                peak = None if row is None else (round(float(row[0]), 3), round(float(row[1]), 3))
                if peak is not None and peak != peaks_seen.get(name):
                    peaks_seen[name] = peak
                    logger.info("QSA clip peak on %s: k %.3f v %.3f of the E4M3 ceiling (above 1 clips)", name, *peak)
            for name, ctr in list(_qsa_clip_counters.items()):
                row = ready.get(name)
                if row is None:
                    # copy still in flight: report on the next pass
                    prev_k, prev_v = last.get(name, (0, 0))
                    totals_k += prev_k
                    totals_v += prev_v
                    continue
                k_total = int(row[0])
                v_total = int(row[1])
                totals_k += k_total
                totals_v += v_total
                prev_k, prev_v = last.get(name, (0, 0))
                if k_total > prev_k or v_total > prev_v:
                    logger.warning(
                        "QSA KV CLIPPING on %s: k +%d (total %d), v +%d (total %d)"
                        " -- inputs exceeded the calibration absmax; the scales"
                        " sidecar may need re-calibration",
                        name,
                        k_total - prev_k,
                        k_total,
                        v_total - prev_v,
                        v_total,
                    )
                last[name] = (k_total, v_total)
            state = (len(_qsa_clip_counters), totals_k, totals_v)
            if passes % 10 == 1 or state != seen:
                logger.info(
                    "QSA clip counters alive: %d layer(s), totals k=%d v=%d",
                    len(_qsa_clip_counters),
                    totals_k,
                    totals_v,
                )
            elif state[0] == 0:
                logger.warning(
                    "QSA clip counter armed but no FP8 layer has reached it after %d pass(es) of %.0fs: either no"
                    " request has run, or the K/V write path in use does not call the counter (a zero total then"
                    " means nothing)",
                    passes,
                    _qsa_clip_interval,
                )
            seen = state
        except Exception:
            logger.exception("QSA clip reader pass failed; thread continues")


def _qsa_clip_start_reader() -> None:
    """Start the reader thread. Runs after warmup + capture (post-capture hook); idempotent."""
    global _qsa_clip_reader_started
    with _qsa_clip_lock:
        if _qsa_clip_reader_started:
            return
        _qsa_clip_reader_started = True
        threading.Thread(
            target=_qsa_clip_reader,
            name="qsa-clip-reader",
            daemon=True,
        ).start()
    # Log readers match the leading "QSA clip counter armed (read interval Ns)";
    # keep it verbatim when editing this line.
    logger.info(
        "QSA clip counter armed (read interval %.0fs); reader started after capture "
        "(%d layer(s) registered)",
        _qsa_clip_interval,
        len(_qsa_clip_counters),
    )


if _qsa_clip_interval > 0.0:
    from vllm.v1.worker.guard_telemetry import register_post_capture_hook  # noqa: E402

    register_post_capture_hook(_qsa_clip_start_reader)


def _qsa_clip_count(
    layer: Qwen4ExpQSAAttention,
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor | None = None,
) -> None:
    ctr = _qsa_clip_counters.get(layer.layer_name)
    if ctr is None:
        ctr = torch.zeros(2, dtype=torch.int64, device=key.device)
        _qsa_clip_counters[layer.layer_name] = ctr  # registered with the reader by the reader thread (never during capture)
    k_ceiling = (448.0 * layer._k_scale).to(torch.float32).view(1)
    v_ceiling = (448.0 * layer._v_scale).to(torch.float32).view(1)
    # Non-finite K/V count too: abs(NaN) > ceiling is False, and a NaN code in
    # the cache is a fault that must stay visible.
    k_over = (key.detach().abs() > k_ceiling) | ~torch.isfinite(key.detach())
    v_over = (value.detach().abs() > v_ceiling) | ~torch.isfinite(value.detach())
    if slot_mapping is not None:
        n = min(slot_mapping.shape[0], key.shape[0])
        written = (slot_mapping[:n] >= 0).view(-1, 1, 1)
        k_over = k_over[:n] & written
        v_over = v_over[:n] & written
    ctr[0] += k_over.sum()
    ctr[1] += v_over.sum()
    # Running peak |x| / ceiling over written, finite elements.
    pk = _qsa_clip_peaks.get(layer.layer_name)
    if pk is None:
        pk = torch.zeros(2, dtype=torch.float32, device=key.device)
        _qsa_clip_peaks[layer.layer_name] = pk
    k_abs = key.detach().float().abs()
    v_abs = value.detach().float().abs()
    k_abs = torch.where(torch.isfinite(k_abs), k_abs, 0.0)
    v_abs = torch.where(torch.isfinite(v_abs), v_abs, 0.0)
    if slot_mapping is not None:
        k_abs = torch.where(written, k_abs[:n], 0.0)
        v_abs = torch.where(written, v_abs[:n], 0.0)
    if k_abs.numel():
        torch.maximum(pk, torch.stack((k_abs.amax() / k_ceiling[0], v_abs.amax() / v_ceiling[0])), out=pk)


def _qsa_flashinfer_prefill_supported(kv_dtype: torch.dtype, *args: int) -> bool:
    """FlashInfer QSA prefill (Blackwell) for a BF16 cache only.

    (quality rule). FlashInfer's FP8-cache plan takes
    an FP8 query, which this fork never builds, so an FP8 cache keeps every
    prefill row on the Triton kernel with a BF16 query.
    """
    return kv_dtype == torch.bfloat16 and is_flashinfer_qsa_supported(
        kv_dtype, *args
    )


_QSA_FP8_CACHE_DTYPES = ("fp8", "fp8_e4m3")
_QSA_SUPPORTED_CACHE_DTYPES = ("auto", "bfloat16", *_QSA_FP8_CACHE_DTYPES)


def _is_qsa_fp8_cache_dtype(cache_dtype: str) -> bool:
    return cache_dtype in _QSA_FP8_CACHE_DTYPES


def _validated_qsa_fp8_dtype(cache_dtype: str) -> torch.dtype | None:
    """Return the platform E4M3 dtype after enforcing the supported HW gate.

    SM80/SM86 use the byte decoder; SM89+ uses FP8
    (vllm#55557). On SM80 the FP8 cache is used only when an FP8 KV cache
    dtype is requested; it has not been tested on SM80 hardware.
    SM87, ROCm and other unsupported capabilities remain refused.
    """
    if not _is_qsa_fp8_cache_dtype(cache_dtype):
        return None
    if not current_platform.is_cuda():
        raise ValueError(
            "Qwen4Exp QSA E4M3 KV cache is supported only on CUDA; "
            "ROCm and other platforms have not been validated"
        )

    capability = current_platform.get_device_capability()
    if capability is None or (
        capability.to_int() not in (80, 86) and not qsa_e4m3_uses_native_cast()
    ):
        cap_str = (
            capability.as_version_str() if capability is not None else "unknown"
        )
        raise ValueError(
            "Qwen4Exp QSA E4M3 KV cache needs SM80/SM86 (byte decoder) or SM89+ "
            f"(native FP8), but {current_platform.get_device_name()} has "
            f"compute capability {cap_str}."
        )
    return current_platform.fp8_dtype()


@dataclass
class Qwen4ExpQSAHiSparsePrefillMetadata:
    host_staging_plan: HiSparsePrefillStagingPlan


@dataclass(kw_only=True)
class Qwen4ExpQSAHiSparseMetadata(Qwen4ExpQSAMetadata):
    """The batch fields `HiSparseMLAIndexGroup` reads."""

    num_reqs: int
    num_decodes: int
    num_decode_tokens: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    prefill: Qwen4ExpQSAHiSparsePrefillMetadata | None


class Qwen4ExpQSAQKVIndexerLinear(MergedColumnParallelLinear):
    """Pack sharded Q/gate, K, V and replicated indexer Q/K in one GEMM."""

    def __init__(
        self,
        qkv_proj: QKVParallelLinear,
        index_size: int,
        quant_config: QuantizationConfig | None,
    ) -> None:
        self.num_kv_head_replicas = qkv_proj.num_kv_head_replicas
        super().__init__(
            input_size=qkv_proj.input_size,
            output_sizes=[*qkv_proj.output_sizes, index_size * qkv_proj.tp_size],
            bias=False,
            params_dtype=qkv_proj.params_dtype,
            quant_config=quant_config,
            prefix=qkv_proj.prefix,
        )

    def _load_shard(
        self,
        loader: Callable[..., None],
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | tuple[int, ...] | None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id == 3:
            shard_rank = 0
        elif loaded_shard_id in (1, 2):
            shard_rank = tp_rank // self.num_kv_head_replicas
        else:
            shard_rank = tp_rank
        self.tp_rank = shard_rank
        if param_tp_rank is not None:
            param.tp_rank = shard_rank
        try:
            loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(super().weight_loader, param, loaded_weight, loaded_shard_id)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(
            super().weight_loader_v2, param, loaded_weight, loaded_shard_id
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        def remap_shards():
            for name, weight in weights:
                shard_id = getattr(weight, "shard_id", None)
                if isinstance(shard_id, str):
                    weight = weight.detach()
                    weight.shard_id = {"q": 0, "k": 1, "v": 2}[shard_id]
                yield name, weight

        return super().load_weights(remap_shards())


class Qwen4ExpQSAHiSparseMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    """Order decodes first and add the batch fields HiSparse reads."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSAHiSparseMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold or 1
        )
        block_size = self.kv_cache_spec.block_size
        prefill = None
        if num_prefills:
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefill = Qwen4ExpQSAHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    common_attn_metadata.block_table_tensor[num_decodes:],
                    common_attn_metadata.seq_lens[num_decodes:],
                    block_size,
                    hisparse_staging_block_capacity(
                        seq_lens_cpu[num_decodes:], block_size
                    ),
                )
            )
        return Qwen4ExpQSAHiSparseMetadata(
            **vars(metadata),
            num_reqs=common_attn_metadata.num_reqs,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            block_size=block_size,
            req_id_per_token=common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            ),
            query_start_loc=common_attn_metadata.query_start_loc,
            prefill=prefill,
        )


@dataclass
class Qwen4ExpQSAFlashInferPrefillMetadata:
    """FlashInfer inputs for the prefill rows."""

    # [num_prefills]
    seq_lens: torch.Tensor
    # Offsets of the routes over the prefill rows.
    qo_indptr: torch.Tensor
    block_size: int
    max_seq_len_kv: int
    # The largest step's, so the caching allocator reuses one block.
    workspace_size: int


@dataclass
class Qwen4ExpQSANvidiaMetadata(AttentionMetadata):
    num_actual_tokens: int
    max_query_len: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    # Decode requests lead the batch.
    num_decodes: int
    num_decode_tokens: int
    flashinfer_prefill: Qwen4ExpQSAFlashInferPrefillMetadata | None


class Qwen4ExpQSANvidiaMetadataBuilder(
    AttentionMetadataBuilder[Qwen4ExpQSANvidiaMetadata]
):
    """Order decodes first; prefill rows run FlashInfer where supported."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        text_config = vllm_config.model_config.hf_text_config
        self.block_size = text_config.indexer_compress_ratio
        block_topk = text_config.indexer_budget // self.block_size
        num_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        self.use_flashinfer = _qsa_flashinfer_prefill_supported(
            kv_cache_spec.dtype,
            self.block_size,
            block_topk,
            kv_cache_spec.head_size,
            num_heads,
            kv_cache_spec.num_kv_heads,
        )
        if not self.use_flashinfer:
            return
        page_size = kv_cache_spec.block_size
        self.max_seq_len_kv = (
            cdiv(vllm_config.model_config.max_model_len, page_size) * page_size
        )
        scheduler_config = vllm_config.scheduler_config
        self.workspace_size = get_workspace_size(
            scheduler_config.max_num_batched_tokens,
            scheduler_config.max_num_seqs,
            num_heads,
            kv_cache_spec.num_kv_heads,
            kv_cache_spec.head_size,
            page_size,
            self.max_seq_len_kv,
            self.block_size,
            block_topk,
            kv_cache_spec.dtype,
            device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSANvidiaMetadata:
        cm = common_attn_metadata
        # Exact under adaptive verification, which trims drafts only on device.
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                cm, decode_threshold=self.reorder_batch_threshold or 1
            )
        )
        metadata = Qwen4ExpQSANvidiaMetadata(
            num_actual_tokens=cm.num_actual_tokens,
            max_query_len=cm.max_query_len,
            block_table=cm.block_table_tensor,
            slot_mapping=cm.slot_mapping,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            flashinfer_prefill=None,
        )
        if not self.use_flashinfer or fast_build or num_prefills == 0:
            return metadata
        query_start_loc = cm.query_start_loc_cpu[num_decodes : cm.num_reqs + 1]
        from flashinfer.attention.prims_ts import make_q_token_kv_block_sparse_qo_indptr

        qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
            query_start_loc - num_decode_tokens,
            num_prefill_tokens,
            group_size=GROUP_SIZE,
            device="cpu",
        )
        # A fresh pinned tensor per step: async scheduling builds the next step
        # while this copy may still be in flight.
        qo_indptr = qo_indptr.pin_memory().to(self.device, non_blocking=True)
        return replace(
            metadata,
            flashinfer_prefill=Qwen4ExpQSAFlashInferPrefillMetadata(
                seq_lens=cm.seq_lens[num_decodes : cm.num_reqs],
                qo_indptr=qo_indptr,
                block_size=self.block_size,
                max_seq_len_kv=self.max_seq_len_kv,
                workspace_size=self.workspace_size,
            ),
        )

    def update_block_table(
        self,
        metadata: Qwen4ExpQSANvidiaMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> Qwen4ExpQSANvidiaMetadata:
        return replace(metadata, block_table=blk_table, slot_mapping=slot_mapping)

    def update_draft_decode_metadata(self, metadata: Qwen4ExpQSANvidiaMetadata) -> None:
        """Decode batch bounds stay fixed and addresses reference runner buffers."""


class Qwen4ExpQSABackend(AttentionBackend):
    """Full-attention backend used by the merged QSA owner."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    # fp8/fp8_e4m3: e4m3 bytes in a uint8 cache, written by reshape_and_cache
    # with the layer's per-tensor scales and dequantized on load inside the QSA
    # Triton kernel.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
    ]

    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAImpl]:
        return Qwen4ExpQSAImpl

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return Qwen4ExpQSANvidiaMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class Qwen4ExpQSAHiSparseBackend(Qwen4ExpQSABackend):
    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAHiSparseMetadataBuilder]:
        return Qwen4ExpQSAHiSparseMetadataBuilder


class Qwen4ExpQSAImpl(
    AttentionImplBase[Qwen4ExpQSANvidiaMetadata | Qwen4ExpQSAHiSparseMetadata]
):
    """Run paged sparse GQA with the QSA Triton kernel, or FlashInfer for
    prefill rows on Blackwell."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
        index_group: HiSparseMLAIndexGroup | None = None,
    ) -> None:
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if kv_cache_dtype not in _QSA_SUPPORTED_CACHE_DTYPES:
            raise NotImplementedError(
                "Qwen4Exp QSA supports BF16 or static per-tensor E4M3 main "
                f"KV caches, not {kv_cache_dtype!r}"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.index_group = index_group
        # SM80/SM86 byte decoder or SM89+ native.
        self.qsa_fp8_dtype = _validated_qsa_fp8_dtype(self.kv_cache_dtype)
        self.supports_quant_query_input = False

    def kv_view(self, rows: torch.Tensor) -> torch.Tensor:
        """View `[blocks, block_size, row_width]` rows as this impl's KV cache."""
        return rows.unflatten(-1, (self.num_kv_heads, 2 * self.head_size)).transpose(
            1, 2
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Scatter K/V using the same layout and scales as the fused writer."""
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSANvidiaMetadata | Qwen4ExpQSAHiSparseMetadata,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output_gate: torch.Tensor,
        block_indices: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        # MERLIN_QWEN4_QSA_PAD_ZERO: padding rows only.
        # 0.35 drops the zero fill (the stock kernel writes every actual row); the
        # fork keeps its qualified fill until a tokcmp row proves no-fill on sm86.
        from vllm.merlin.qwen4_sm86_kernels import qsa_zero_output

        qsa_zero_output(output, num_tokens)
        if num_tokens == 0:
            return output
        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        selected = topk_buffer[:num_tokens]
        query = query[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        out = output[:num_tokens]
        output_gate = output_gate[:num_tokens]
        if self.index_group is None:
            nvidia_metadata = cast(Qwen4ExpQSANvidiaMetadata, attn_metadata)
            num_decode_tokens = nvidia_metadata.num_decode_tokens
            self.attend(
                layer,
                query[:num_decode_tokens],
                kv_cache,
                selected[:num_decode_tokens],
                nvidia_metadata.block_table,
                token_to_req[:num_decode_tokens],
                False,
                out[:num_decode_tokens],
                output_gate[:num_decode_tokens],
            )
            if num_decode_tokens == num_tokens:
                return output
            prefill_rows = slice(num_decode_tokens, num_tokens)
            flashinfer_prefill = nvidia_metadata.flashinfer_prefill
            if flashinfer_prefill is None:
                # The grouped-row kernel
                # serves the genuine prefill rows only (decode and spec-verify rows
                # lead the batch and took the stock call above); the switch off, or
                # a prefill tail below the grouped minimum, keeps the stock kernel
                # (compress_ratio None) and never reads the grouped state.
                split = _qsa_grouped_split(
                    layer, True, num_tokens, num_decode_tokens
                )
                self.attend(
                    layer,
                    query[prefill_rows],
                    kv_cache,
                    selected[prefill_rows],
                    nvidia_metadata.block_table,
                    token_to_req[prefill_rows],
                    True,
                    out[prefill_rows],
                    output_gate[prefill_rows],
                    compress_ratio=None if split is None else split[0],
                )
            else:
                k_scale = v_scale = 1.0
                if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                    k_scale = cast(float, layer._k_scale_float)
                    v_scale = cast(float, layer._v_scale_float)
                qsa_sparse_paged_prefill(
                    query[prefill_rows],
                    kv_cache,
                    nvidia_metadata.block_table,
                    nvidia_metadata.num_decodes,
                    flashinfer_prefill.seq_lens,
                    block_indices[prefill_rows],
                    token_to_req[prefill_rows],
                    positions[prefill_rows],
                    flashinfer_prefill.qo_indptr,
                    flashinfer_prefill.block_size,
                    flashinfer_prefill.max_seq_len_kv,
                    flashinfer_prefill.workspace_size,
                    self.scale,
                    output_gate[prefill_rows],
                    out[prefill_rows],
                    k_scale=k_scale,
                    v_scale=v_scale,
                )
            return output

        group = self.index_group
        metadata = cast(Qwen4ExpQSAHiSparseMetadata, attn_metadata)
        cache = group.cache(0)
        num_decode_tokens = metadata.num_decode_tokens
        if cache.all_context_pages_resident and num_decode_tokens < num_tokens:
            # The kernel resolves logical indices against the resident view.
            state_indices = cache.runtime.request_state_indices
            assert cache.view is not None and cache.block_table is not None
            assert state_indices is not None
            self.attend(
                layer,
                query,
                self.kv_view(cache.view.cache),
                selected,
                cache.block_table,
                state_indices[token_to_req],
                use_prefill_config,
                out,
                output_gate,
            )
            return output
        if num_decode_tokens:
            physical = group.convert_logical_to_physical_topk(
                0,
                selected[:num_decode_tokens, :-1],
                metadata,
                block_stride_rows=None,
                return_valid_counts=False,
            )
            assert isinstance(physical, torch.Tensor)
            self.attend(
                layer,
                query[:num_decode_tokens],
                self.kv_view(group.physical_kv_cache(0)),
                physical,
                metadata.block_table,
                token_to_req[:num_decode_tokens],
                use_prefill_config,
                out[:num_decode_tokens],
                output_gate[:num_decode_tokens],
                valid_counts=selected[:num_decode_tokens, -1],
            )
        if num_decode_tokens < num_tokens:
            host_rows = cache.runtime.host_cache.view(
                -1, metadata.block_size, cache.runtime.row_width
            )
            staged_cache, block_table, req_ids = group.stage_prefill_rows(
                0, host_rows, metadata
            )
            self.attend(
                layer,
                query[num_decode_tokens:],
                self.kv_view(staged_cache),
                selected[num_decode_tokens:],
                block_table,
                req_ids,
                use_prefill_config,
                out[num_decode_tokens:],
                output_gate[num_decode_tokens:],
            )
        return output

    def attend(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        selected_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output: torch.Tensor,
        output_gate: torch.Tensor,
        valid_counts: torch.Tensor | None = None,
        compress_ratio: int | None = None,
    ) -> None:
        if query.shape[0] == 0:
            return
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        # Layer-side cache dtype checks for the
        # byte-decode path.
        # (quality rule) - the query is BF16 for every
        # cache dtype (upstream #70349 checks against an FP8 layer.q_dtype).
        if query.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA requires a BF16 query")
        if key_cache.dtype != value_cache.dtype:
            raise TypeError("Qwen4Exp QSA K and V cache dtypes must match")
        if _is_qsa_fp8_cache_dtype(self.kv_cache_dtype):
            if self.qsa_fp8_dtype is None:
                raise RuntimeError("QSA FP8 dtype was not initialized")
            if key_cache.dtype not in (torch.uint8, self.qsa_fp8_dtype):
                raise NotImplementedError(
                    "Qwen4Exp QSA E4M3 cache storage must use raw uint8 or "
                    f"the platform FP8 dtype, not {key_cache.dtype}"
                )
        elif key_cache.dtype != torch.bfloat16:
            raise NotImplementedError(
                "Qwen4Exp QSA BF16 mode requires a BF16 main KV cache"
            )

        from .ops.qsa import qsa_sparse_paged_attention

        if _is_qsa_fp8_cache_dtype(self.kv_cache_dtype) and not getattr(
            self, "_qsa_scales_logged", False
        ):
            self._qsa_scales_logged = True
            logger.info(
                "Qwen4Exp QSA E4M3 KV active on %s: k_scale=%.6g v_scale=%.6g%s",
                getattr(layer, "layer_name", "<unnamed>"),
                float(layer._k_scale),
                float(layer._v_scale),
                "" if float(layer._k_scale) != 1.0 or float(layer._v_scale) != 1.0
                else "  (DEFAULT 1.0 -- no static calibration loaded)",
            )

        qsa_sparse_paged_attention(
            query,
            key_cache,
            value_cache,
            selected_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            output,
            # Scalar float32 scale tensors.
            k_scale=layer._k_scale,
            v_scale=layer._v_scale,
            output_gate=output_gate,
            valid_counts=valid_counts,
            # The grouped-row prefill
            # kernel needs the indexer's compress ratio (None keeps stock).
            compress_ratio=compress_ratio,
        )


_QWEN4_OFFICIAL_TEXT_TYPES = frozenset(
    {"qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text"}
)


def _qsa_grouped_prefill_model(model_type: str) -> bool:
    """Whether the grouped-row QSA prefill path is enabled for ``model_type``.

    Official Qwen 4 checkpoints keep the existing default-on behavior.
    Flash-Next (``qwen4_exp`` family) enters the path only when
    ``MERLIN_QWEN4_QSA_SPARSE_PREFILL=1`` is explicitly set, so unset stays
    on the stock kernel until a box A/B flips its default."""
    if model_type in _QWEN4_OFFICIAL_TEXT_TYPES:
        return True
    from vllm.flashnext_family import model_types

    if model_type in model_types():
        from vllm.models.qwen4_exp.nvidia.ops.qsa_grouped import (
            grouped_prefill_explicit_on,
        )

        return grouped_prefill_explicit_on()
    return False


def _qsa_grouped_split(
    layer: torch.nn.Module,
    use_prefill_config: bool,
    num_tokens: int,
    num_decode_tokens: int,
) -> tuple[int, int] | None:
    """(compress_ratio, decode_rows) when the grouped-row kernel may run on the
    trailing prefill rows, else None (the whole batch takes the stock call).

    Decode and spec-verify batches (use_prefill_config False, i.e. at most
    1 + num_speculative_tokens query rows per request) and prefill tails
    shorter than the grouped minimum return None before any grouped state is
    read, so they are the switch-off call with no added work."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_grouped import MIN_GROUPED_ROWS

    if not use_prefill_config or num_tokens - num_decode_tokens < MIN_GROUPED_ROWS:
        return None
    compress_ratio = _qsa_grouped_compress_ratio(layer)
    if compress_ratio is None:
        return None
    return compress_ratio, num_decode_tokens


def _qsa_grouped_compress_ratio(layer: torch.nn.Module) -> int | None:
    """The indexer's compress ratio when MERLIN_QWEN4_QSA_SPARSE_PREFILL=1 and
    the layer belongs to an official Qwen 4 checkpoint; None keeps stock."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_grouped import grouped_prefill_on

    if not grouped_prefill_on() or not getattr(
        layer, "qsa_grouped_prefill_model", False
    ):
        return None
    indexer = getattr(layer, "indexer", None)
    ratio = getattr(indexer, "compress_ratio", None)
    return int(ratio) if ratio else None


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA indexer branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")
        if cache_config.cache_dtype not in _QSA_SUPPORTED_CACHE_DTYPES:
            raise NotImplementedError(
                "Qwen4Exp QSA supports BF16 or static per-tensor E4M3 main "
                f"KV caches, not {cache_config.cache_dtype!r}"
            )
        # The SM86 E4M3 gate applies to this layer's effective dtype: a layer
        # named in --kv-cache-dtype-skip-layers runs a BF16 cache (vllm#60023).
        qsa_fp8_dtype = _validated_qsa_fp8_dtype(
            qsa_kv_cache_dtype(cache_config, prefix)
        )
        kv_cache_scheme = getattr(quant_config, "kv_cache_scheme", None)
        if kv_cache_scheme is not None:
            raise NotImplementedError(
                "Qwen4Exp QSA does not implement kv_cache_scheme variants. "
                "Dynamic, per-head, per-token, and other non-scalar KV scales "
                "are unsupported; use static scalar per-layer K/V scales from "
                "load_qsa_static_kv_scales()."
            )
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        # Decode/verify batches have at most 1 + num_spec query tokens per
        # request; use_prefill_config (max_query_len > this) steers the
        # config table. Shorter batches take the decode profile — harmless,
        # the difference is tile-shape tuning, not correctness.
        self._max_decode_query_len = 1 + vllm_config.num_speculative_tokens
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        # Deferred import: model.py imports this
        # module at top level.
        from . import model

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and supports_dtype
            and (not mrope_section or supports_mrope)
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if _is_qsa_fp8_cache_dtype(self.kv_cache_dtype):
            if qsa_fp8_dtype is None:
                raise RuntimeError("QSA FP8 dtype was not initialized")
            if self.kv_cache_torch_dtype not in (torch.uint8, qsa_fp8_dtype):
                raise NotImplementedError(
                    "Qwen4Exp QSA E4M3 cache storage resolved to unsupported "
                    f"dtype {self.kv_cache_torch_dtype}"
                )
        elif self.kv_cache_torch_dtype != torch.bfloat16:
            raise NotImplementedError(
                "Qwen4Exp QSA BF16 mode requires BF16 cache storage"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)
        # Official Qwen 4 keeps the
        # default-on grouped kernel; Flash-Next (qwen4_exp*) opts in only with
        # MERLIN_QWEN4_QSA_SPARSE_PREFILL=1 until a box A/B flips its default.
        self.qsa_grouped_prefill_model = _qsa_grouped_prefill_model(
            str(getattr(config, "model_type", "") or "")
        )

        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        self.block_topk = self.indexer.token_topk // self.indexer.compress_ratio
        # (quality rule) - upstream #70349 picks FP8 Q
        # whenever the cache is FP8 (uint8 storage). Ours keeps QSA queries BF16
        # for every cache dtype; FP8 KV itself stays on. sm_86 has no FP8 MMA.
        self.q_dtype = torch.bfloat16
        # One launch does the indexer prepare, the main QK-norm/RoPE/gate and
        # the main K/V cache write (see QSAIndexer.forward); otherwise all of
        # them take the separate kernels.

        from vllm.merlin.qwen4_sm86_kernels import qsa_fused_prepare_sm86_on

        fp8_layer = _is_qsa_fp8_cache_dtype(self.kv_cache_dtype)
        self.use_fused_qsa_prepare = (
            self.use_fused_qk_norm_rope_gate
            and self.indexer.use_fused_pre_indexer
            # The fused writer takes an FP8 cache
            # only with a native E4M3 cast (Triton cannot lower an fp8 pointer
            # below sm_89) and no clip interval.
            and not (fp8_layer and _qsa_clip_interval > 0.0)
            and (
                not fp8_layer
                or qsa_e4m3_uses_native_cast()
                # Or, opt-in, by rounding in software
                or qsa_fused_prepare_sm86_on(
                    str(getattr(config, "model_type", "") or "") in _QWEN4_OFFICIAL_TEXT_TYPES
                )
            )
        )
        # Without a quant config here (BF16, or ModelOpt FP4, which keeps
        # attention in BF16) the fused layer is unquantized. Otherwise the
        # indexer shares the q/k/v GEMM only if it uses the same quant method.
        fused_quant_config = model.without_modelopt_fp4(quant_config)
        projection_method = type(self.qkv_proj.quant_method)
        self.fuse_indexer_projection = vllm_config.lora_config is None and (
            fused_quant_config is None
            or projection_method is type(self.indexer.index_qk_proj.quant_method)
        )
        if self.fuse_indexer_projection:
            self.index_qk_size = self.indexer.index_qk_proj.output_size
            self.qkv_proj = Qwen4ExpQSAQKVIndexerLinear(
                self.qkv_proj,
                self.index_qk_size,
                fused_quant_config,
            )
            del self.indexer.index_qk_proj

        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        # PACKED selection buffer: the trailing column holds each row's
        # valid-entry count (written by the expand kernel) — never a token
        # index; the sparse attention kernel reads it as its loop bound.
        # MTP skip_topk steps reuse rows frozen from step 0; the count is
        # a row column, so compaction/reuse keep it paired with the content.
        # The target model's layers on
        # one stage share this buffer; the MTP drafter keeps its own.
        from vllm.merlin.qsa_shared_index import qsa_topk_index_buffer
        self.register_buffer(
            "topk_indices_buffer",
            qsa_topk_index_buffer(
                max_tokens,
                self.indexer.packed_output_width,
                dtype=torch.int32,
            ),
            persistent=False,
        )

        index_group: HiSparseMLAIndexGroup | None = None
        if vllm_config.attention_config.hisparse_config is not None:
            group, _ = SparseMLAIndexGroupBuilder(
                self.topk_indices_buffer[:, :-1],
                get_sparse_mla_index_group_max_rows(vllm_config),
            ).register_layer(
                True,
                vllm_config,
                row_width=self.num_kv_heads * 2 * self.head_dim,
                kv_cache_dtype=self.kv_cache_dtype,
            )
            assert isinstance(group, HiSparseMLAIndexGroup)
            index_group = group
        self.index_group = index_group
        self.hisparse_cache = index_group.cache(0) if index_group else None
        self.attn_backend = (
            Qwen4ExpQSAHiSparseBackend if index_group else Qwen4ExpQSABackend
        )
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
            index_group=index_group,
        )
        # Placed after index_group exists (built later here than upstream).
        self.flashinfer_qsa_supported = index_group is None and (
            _qsa_flashinfer_prefill_supported(
                self.kv_cache_torch_dtype,
                self.indexer.compress_ratio,
                self.block_topk,
                self.head_dim,
                self.num_heads,
                self.num_kv_heads,
            )
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def process_weights_after_loading(self) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = None
        if self.fuse_indexer_projection:
            mapper = WeightsMapper(
                orig_to_new_stacked={
                    "indexer.index_qk_proj.": ("qkv_proj.", 3),
                }
            )
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=self.indexer.output_width,
            is_index_group_leader=True,
        )
        return FullAttentionManager.layer_config(spec)

    @eager_break_during_capture
    def _run_qsa(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        output_gate: torch.Tensor | None,
        qkv: torch.Tensor,
    ) -> None:
        # query/key/value/output_gate are None when the fused prepare runs
        # inside the indexer launch.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            # The profile run never
            # reaches the indexer, so touch its on-demand
            # selection scratch here (VLLM_MERLIN_QSA_SCRATCH; off by default).
            self.indexer.reserve_profile_scratch(output.device)
            # Upstream's FlashInfer prefill workspace (Blackwell, BF16 cache
            # only here) is still touched for the memory profiler.
            cfg = get_current_vllm_config_or_none()
            if self.flashinfer_qsa_supported and cfg is not None:
                block_size = cfg.cache_config.block_size
                _ = torch.empty(
                    get_workspace_size(
                        cfg.scheduler_config.max_num_batched_tokens,
                        cfg.scheduler_config.max_num_seqs,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        block_size,
                        cdiv(cfg.model_config.max_model_len, block_size) * block_size,
                        self.indexer.compress_ratio,
                        self.block_topk,
                        self.kv_cache_torch_dtype,
                        output.device,
                    ),
                    dtype=torch.uint8,
                    device=output.device,
                )
            output.zero_()
            return
        main_metadata = cast(
            Qwen4ExpQSANvidiaMetadata | Qwen4ExpQSAHiSparseMetadata,
            metadata[self.layer_name],
        )
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        main_kv_cache = self.kv_cache
        slot_mapping = main_metadata.slot_mapping
        block_indices = torch.empty(
            num_tokens,
            self.block_topk,
            dtype=torch.int32,
            device=projected_qk.device,
        )
        if self.index_group is not None:
            self.index_group.prepare_for_batch(0, main_metadata)
            resident, slot_mapping, _ = self.index_group.cache(0).write_target(
                num_tokens, slot_mapping.shape[0]
            )
            main_kv_cache = self.impl.kv_view(resident)
        selected, main_outputs = self.indexer(
            projected_qk,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=slot_mapping,
            main_kv_cache=main_kv_cache,
            block_indices=block_indices,
        )
        if selected.shape != (num_tokens, self.indexer.packed_output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        if _qsa_clip_interval > 0.0 and _is_qsa_fp8_cache_dtype(
            self.kv_cache_dtype
        ):
            # The clip counter keeps E4M3 layers off the fused prepare.
            assert key is not None and value is not None
            _qsa_clip_count(self, key, value, main_metadata.slot_mapping)
        if self.index_group is not None:
            self.index_group.set_logical_topk_ready(0)
        if main_outputs is None:
            assert key is not None and value is not None
            num_rows = slot_mapping.shape[0]
            self.impl.do_kv_cache_update(
                self, key[:num_rows], value[:num_rows], main_kv_cache, slot_mapping
            )
            assert query is not None
            if query.dtype != self.q_dtype:
                # Unit scale, as in qsa_prepare.
                query = query[:num_tokens].to(self.q_dtype)
        else:
            query, output_gate = main_outputs
        if self.index_group is not None:
            self.index_group.cache(0).finish_kv_update()
        # K, V and the index keys are
        # written and nobody reads this step's output.
        if self.indexer.cache_only:
            output.zero_()
            return
        assert query is not None and output_gate is not None
        self.impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=indexer_metadata.token_to_req,
            use_prefill_config=main_metadata.max_query_len > self._max_decode_query_len,
            output_gate=output_gate,
            block_indices=block_indices,
            positions=indexer_metadata.logical_positions,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if self.fuse_indexer_projection:
            qkv, projected_qk = qkv.split(
                [2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1
            )
        else:
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        if not self.use_fused_qsa_prepare:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            assert gate is not None
            query = q.view(num_tokens, self.num_heads, self.head_dim)
            key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        else:
            # Norm/RoPE/gate and the K/V cache write happen inside _run_qsa.
            query = key = value = gate = None
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        # QSA runs through the opaque custom op when
        # the platform requires it
        encoded_layer_name = _encode_layer_name(self.layer_name)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.qwen4_exp_nv_qsa_with_output(
                projected_qk,
                positions,
                query,
                key,
                value,
                attn_output,
                gate,
                qkv,
                encoded_layer_name,
            )
        else:
            qwen4_exp_qsa_with_output(
                projected_qk,
                positions,
                query,
                key,
                value,
                attn_output,
                gate,
                qkv,
                encoded_layer_name,
            )
        flat_output = attn_output.view(num_tokens, -1)
        output, _ = self.o_proj(flat_output)
        return output


def load_qsa_static_kv_scales(
    layers: nn.Module | Mapping[str, nn.Module],
    sidecar_path: str | Path,
    *,
    strict: bool = True,
    expected_layer_names: Collection[str] | None = None,
    mtp: bool = False,
) -> list[str]:
    """Load static scalar QSA K/V scales into already-loaded model layers.

    Call this on every model worker after checkpoint weight loading finishes
    and before any profiling, warmup, or cudagraph capture. ``layers`` may be
    the loaded root module or ``compilation_config.static_forward_context``.

    The JSON schema is::

        {
          "model.layers.3.self_attn.attn": {
            "k_scale": 0.25,
            "v_scale": 2.0
          }
        }

    ``strict=False`` permits a deliberate subset; omitted layers keep the
    vLLM default scale of 1.0. Unknown names and non-scalar values are always
    errors.

    Pipeline parallelism: a rank holds only its stage's layers, so the sidecar
    legitimately names layers this rank does not own. Pass
    ``expected_layer_names`` = the QSA layer names of the WHOLE model; names are
    validated against that set, ``strict`` requires the sidecar to cover all
    of it (checkable on every rank), and the scales are applied to the local
    intersection only. Without it (TP-only callers) the local layers are the
    universe.
    """

    path = Path(sidecar_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object keyed by layer name")
    # Targets ignore the optional mtp object.
    raw = qsa_kv_scale_entries(raw, path, mtp=mtp)

    if isinstance(layers, nn.Module):
        qsa_layers = {
            layer.layer_name: layer
            for layer in layers.modules()
            if isinstance(layer, Qwen4ExpQSAAttention)
        }
    else:
        qsa_layers = {
            name: layer
            for name, layer in layers.items()
            if isinstance(name, str)
            and isinstance(layer, Qwen4ExpQSAAttention)
        }

    if not qsa_layers and expected_layer_names is None:
        raise ValueError("No Qwen4Exp QSA attention layers were supplied")
    non_fp8_layers = sorted(
        name
        for name, layer in qsa_layers.items()
        if not _is_qsa_fp8_cache_dtype(layer.kv_cache_dtype)
    )
    if non_fp8_layers:
        raise ValueError(
            "Static QSA KV scales may only be injected into E4M3 layers; "
            f"non-FP8 layers: {non_fp8_layers}"
        )

    if expected_layer_names is None:
        universe = set(qsa_layers)
    else:
        universe = set(expected_layer_names)
        not_expected = sorted(name for name in qsa_layers if name not in universe)
        if not_expected:
            raise ValueError(
                "Local QSA layers outside expected_layer_names: "
                f"{not_expected}"
            )
    unknown = sorted(name for name in raw if name not in universe)
    if unknown:
        raise ValueError(f"Unknown QSA layer names in {path}: {unknown}")
    missing = sorted(name for name in universe if name not in raw)
    if strict and missing:
        raise ValueError(f"Missing QSA layer scales in {path}: {missing}")
    remote = sorted(name for name in raw if name not in qsa_layers)
    if remote:
        logger.info(
            "Qwen4Exp QSA: %d sidecar layer(s) belong to other pipeline stages "
            "and are skipped on this rank: %s%s",
            len(remote),
            ", ".join(remote[:4]),
            " ..." if len(remote) > 4 else "",
        )

    validated: dict[str, tuple[float, float]] = {}
    for layer_name, entry in raw.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{layer_name} scales must be a JSON object")
        if set(entry) != {"k_scale", "v_scale"}:
            raise ValueError(
                f"{layer_name} must contain exactly k_scale and v_scale"
            )

        values: list[float] = []
        for field in ("k_scale", "v_scale"):
            value = entry[field]
            if type(value) not in (int, float):
                raise ValueError(
                    f"{layer_name}.{field} must be a scalar JSON number"
                )
            scale = float(value)
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(
                    f"{layer_name}.{field} must be finite and positive"
                )
            values.append(scale)

        layer = qsa_layers.get(layer_name)
        if layer is None:
            continue  # another pipeline stage's layer: schema-checked only
        for field in ("_k_scale", "_v_scale"):
            tensor = getattr(layer, field, None)
            if not isinstance(tensor, torch.Tensor) or tensor.numel() != 1:
                raise ValueError(
                    f"{layer_name}.{field} must be an existing scalar tensor"
                )
        validated[layer_name] = (values[0], values[1])

    with torch.no_grad():
        for layer_name, (k_scale, v_scale) in validated.items():
            layer = qsa_layers[layer_name]
            layer._k_scale.fill_(k_scale)
            layer._v_scale.fill_(v_scale)
            # The SM89+ fused prepare (upstream's path) quantizes with the
            # host-float copies; keep them equal to the tensors.
            layer._k_scale_float = k_scale
            layer._v_scale_float = v_scale

    return sorted(validated)


def qwen4_exp_qsa_with_output(
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    qkv: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run the complete QSA state/update/attend transaction.

    query/key/value/output_gate are None when the layer uses the fused QSA
    prepare (main QK-norm/RoPE/gate and K/V cache write inside the indexer
    launch, which reads ``qkv``).
    """
    layer_name = _resolve_layer_name(layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen4Exp QSA owner")
    layer._run_qsa(
        projected_qk,
        positions,
        query,
        key,
        value,
        output,
        output_gate,
        qkv,
    )


def qwen4_exp_qsa_with_output_fake(
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    qkv: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    del projected_qk, positions, query, key, value, output, output_gate, qkv
    del layer_name


# Registered as qwen4_exp_nv_qsa_with_output (like
# qwen4_exp_nv_ple_short_conv) under a distinct name, so this module and amd/qsa.py,
# whose op has a different schema, can load in one process.
direct_register_custom_op(
    op_name="qwen4_exp_nv_qsa_with_output",
    op_func=qwen4_exp_qsa_with_output,
    mutates_args=["output"],
    fake_impl=qwen4_exp_qsa_with_output_fake,
)


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
    "load_qsa_static_kv_scales",
    "qwen4_exp_qsa_with_output",
]
