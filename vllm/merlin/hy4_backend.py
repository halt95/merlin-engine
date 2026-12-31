# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Model-private Hy4 sparse MLA backend.

Pass the backend class explicitly to MLAAttention. Distributed ownership is
provided by the DCP policy in ``vllm.merlin.hy4_kvshard``; PCP remains unsupported.
"""

import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.merlin.hy4_kernels import (
    DECODE_MAX_ROWS,
    _sm_count,
    reserve_sparse_output,
    reserve_sparse_workspace,
    sparse_mla,
    sparse_mla_decode,
    sparse_mla_prefill,
    sparse_split_32_enabled,
    swa_decode_splits,
)
from vllm.merlin.hy4_kvshard import Hy4ReplicatedKVImplMixin
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
)
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices


logger = init_logger(__name__)


def _require_sparse_mqa(config):
    if not config.attention_config.sparse_mla_force_mqa:
        raise ValueError(
            "Hy4 sinks require sparse_mla_force_mqa (dense prefill drops the sink)"
        )


class Hy4TritonMetadataBuilder(SparseMLACommonMetadataBuilder):
    metadata_cls = SparseMLACommonMetadata
    # FULL graphs for uniform decode / spec-verify batches, also under DCP: the
    # query gather, DCP index filter, sparse_mla with the owner sink and the LSE
    # combine take shapes from the padded batch and read only device tensors.
    # Mixed batches run as breakable PIECEWISE graphs with this layer eager.
    # tests (development tree): merlin_cpu/test_hy4_cudagraph.py,
    # merlin/test_hy4_dcp_cudagraph_gpu.py
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    # This backend never gathers a dense prefill context: MLAAttention's
    # profile-run dummy reads the size below instead of the 64K-token default.
    never_gathers_prefill_context = True

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config):
        # This backend never gathers a dense prefill context.
        return vllm_config.cache_config.block_size or 64

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        _require_sparse_mqa(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        if layer.topk_buffer_width is None:
            raise ValueError("Hy4 requires an explicit logical top-k buffer")
        self.topk_tokens = layer.topk_buffer_width
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.supports_draft_decode_metadata_update = self.dcp_world_size == 1
        # Cache knob once at init so decode/spec
        # steps under DCP2 avoid per-step imports and env reads.
        from vllm.merlin.hy4_prefill_attn import (
            DSA_DENSE_MIN_ROWS,
            prefill_attn_enabled,
        )

        self._prefill_attn = prefill_attn_enabled()
        self._prefill_min_query_len = DSA_DENSE_MIN_ROWS

    def update_draft_decode_metadata(self, metadata):
        count = metadata.num_decode_tokens
        if count:
            compute_token_to_req_indices(
                metadata.query_start_loc, metadata.req_id_per_token, count, count
            )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        # Carry host-side prefill spans when the
        # opt-in prefill attention path is enabled and a request can meet the
        # fast-path row floor (avoids metadata D2H sync in forward; the DSA
        # union path still reads per-block counts under gpu_sync_allowed();
        # off leaves metadata untouched).
        meta = super().build(
            common_prefix_len, common_attn_metadata, fast_build=fast_build
        )
        if (
            getattr(self, "_prefill_attn", False)
            and meta.num_prefills > 0
            and getattr(meta, "max_query_len", 0)
            >= getattr(self, "_prefill_min_query_len", 32)
        ):
            qsl_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
            seq_cpu = getattr(
                common_attn_metadata, "seq_lens_cpu_upper_bound", None
            )
            if qsl_cpu is not None and seq_cpu is not None:
                meta._hy4_prefill_qsl_cpu = qsl_cpu[: meta.num_reqs + 1].clone()
                meta._hy4_prefill_seq_cpu = seq_cpu[: meta.num_reqs].clone()
        return meta


class Hy4TritonSparseBackend(AttentionBackend):
    supported_dtypes = [torch.bfloat16, torch.float16]
    supported_kv_cache_dtypes = ["auto", "bfloat16", "float16", "fp8_ds_mla"]

    @staticmethod
    def get_name():
        return "HY4_TRITON_SPARSE"

    @staticmethod
    def get_impl_cls():
        return Hy4TritonSparseImpl

    @staticmethod
    def get_builder_cls():
        return Hy4TritonMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(16)]

    @classmethod
    def customize_spec(cls, spec):
        return align_blocks_to_rows(spec)

    @classmethod
    def get_supported_head_sizes(cls):
        return [576]

    @classmethod
    def is_mla(cls):
        return True

    @classmethod
    def is_sparse(cls):
        return True

    @classmethod
    def supports_sink(cls):
        return True

    @classmethod
    def supports_compute_capability(cls, capability):
        return capability >= DeviceCapability(8, 0)

    @classmethod
    def supports_pcp(cls):
        return False

    @classmethod
    def supports_dcp(cls):
        return True


class Hy4TritonSWABackend(Hy4TritonSparseBackend):
    @staticmethod
    def get_impl_cls():
        return Hy4TritonSWAImpl

    @classmethod
    def supports_sliding_window(cls):
        return True


def sparse_decode_settings(environ=None) -> tuple[bool, int | None]:
    """``MERLIN_HY4_SPARSE_DECODE`` (1 = decode path, unset/blank/0 = stock) and
    ``MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK`` (16 or 32; unset = 32 when the layer
    has at least 32 heads)."""
    import os

    env = os.environ if environ is None else environ
    raw = (env.get("MERLIN_HY4_SPARSE_DECODE", "") or "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"MERLIN_HY4_SPARSE_DECODE must be 0 or 1 (got {raw!r})")
    block = (env.get("MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK", "") or "").strip()
    if block not in ("", "16", "32"):
        raise ValueError(
            f"MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK must be 16 or 32 (got {block!r})"
        )
    return raw == "1", int(block) if block else None


_SPARSE_DECODE, _SPARSE_DECODE_HEAD_BLOCK = sparse_decode_settings()


# (GitHub PR #21 by brandon-nuttall)
def sparse_decode_graphs_enabled() -> bool:
    """``MERLIN_HY4_SPARSE_DECODE_GRAPHS`` (strict 0/1, default 0; acts only with
    ``MERLIN_HY4_SPARSE_DECODE=1``): take the decode kernel on every batch of at
    most ``sparse_decode_max_rows`` query rows, not only ``is_decode`` ones.
    For the SWA layers that limit is ``MERLIN_HY4_SWA_DECODE_MAX_ROWS``.
    Under DCP > 1 the backend sets reorder_batch_threshold = 1, so spec-verify
    batches and FULL graph captures arrive with is_decode False and missed the
    decode path. Also forwards the DCP valid counts as ``lengths``, sizes
    decode splits to one SM wave, and gives dense SWA layers (above their rows
    on the decode kernel) one-wave ``swa_decode_splits`` on ``sparse_mla``."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered("MERLIN_HY4_SPARSE_DECODE_GRAPHS"))


# (GitHub PR #21 by brandon-nuttall)
def sparse_prefill_enabled() -> bool:
    """``MERLIN_HY4_SPARSE_PREFILL`` (strict 0/1, default 0): tiled SWA prefill and
    compacted single-pass Sparse prefill (``hy4_kernels.sparse_mla_prefill``) for
    batches above ``DECODE_MAX_ROWS`` query rows. Not bitwise (BF16 tolerance)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered("MERLIN_HY4_SPARSE_PREFILL"))


def swa_decode_max_rows() -> int:
    """``MERLIN_HY4_SWA_DECODE_MAX_ROWS`` (4, 8, 16, 32 or 64; default 4): the
    most query rows the SWA layers put on ``sparse_mla_decode`` under
    ``MERLIN_HY4_SPARSE_DECODE_GRAPHS=1``; above it they stay on ``sparse_mla``."""
    from vllm.merlin.envs import read_registered

    return read_registered("MERLIN_HY4_SWA_DECODE_MAX_ROWS")


def _log_swa_decode_rows(limit: int) -> None:
    """One line per process: a raised limit is in use (never inside torch.compile)."""
    if not torch.compiler.is_compiling():
        logger.info_once(
            "MERLIN_HY4_SWA_DECODE_MAX_ROWS=%d: the window layers run the decode "
            "kernel with more than 4 query rows",
            limit,
            scope="process",  # whichever stage has the window layers
        )


_SPARSE_DECODE_GRAPHS = sparse_decode_graphs_enabled()
_SWA_DECODE_MAX_ROWS = swa_decode_max_rows()
_SPARSE_PREFILL = sparse_prefill_enabled()


class Hy4TritonSparseImpl(SparseMLACommonImpl):
    supports_dcp = True
    # Read only with the switch on.
    is_swa_attention = False
    sparse_decode_max_rows = DECODE_MAX_ROWS
    group_conversion_decode_only = True
    supports_dense_mha_prefill = False
    supports_quant_query_input = False
    can_return_lse_for_decode = True
    lse_base_on_e = True
    # Spec-verify (DFly2 K+1 query tokens per
    # request) under DCP at any cp_kv_cache_interleave_size: causality comes
    # only from each token's own top-k positions, never a per-request seq len.
    # Under DCP SparseMLACommonImpl._forward_mqa (sparse_mla_attention.py)
    # maps every index of every token to its owner rank and local row with
    # triton_filter_and_convert_dcp_index(..., cp_kv_cache_interleave_size)
    # (v1/attention/backends/mla/sparse_utils.py), the same path
    # FlashMLASparseImpl declares this for; the LSE combine is per token. The
    # SWA impl is replicated (dcp_world_size 1) and needs no interleave at all.
    supports_mtp_with_cp_non_trivial_interleave_size = True

    def __init__(self, *, sinks=None, **kwargs):
        _require_sparse_mqa(get_current_vllm_config())
        if self.pcp_world_size != 1:
            raise ValueError("Hy4 does not support PCP")
        if kwargs["attn_type"] != AttentionType.DECODER:
            raise ValueError("Hy4 supports decoder self-attention")
        if kwargs["alibi_slopes"] is not None or kwargs["logits_soft_cap"] is not None:
            raise ValueError("Hy4 does not support ALiBi or logits soft caps")
        supported = Hy4TritonSparseBackend.supported_kv_cache_dtypes
        if kwargs["kv_cache_dtype"] not in supported:
            raise ValueError("Hy4 requires auto/BF16/FP16 or explicit fp8_ds_mla")
        if (
            kwargs["kv_cache_dtype"] == "fp8_ds_mla"
            and torch.get_default_dtype() != torch.bfloat16
        ):
            raise ValueError("Hy4 fp8_ds_mla requires BF16 model inputs")
        if kwargs["kv_lora_rank"] != 512 or kwargs["qk_rope_head_dim"] != 64:
            raise ValueError("Hy4 requires latent512 + rotary64")
        heads = kwargs["num_heads"]
        if sinks is not None and (
            sinks.shape != (heads * self.dcp_world_size,)
            or sinks.dtype != torch.float32
        ):
            raise ValueError("Hy4 sinks must be FP32 [local_heads * dcp_world_size]")
        super().__init__(**kwargs)
        if self.topk_indices_buffer is None:
            raise ValueError("Hy4 requires a logical top-k buffer")
        self.sinks = sinks
        self.masked_mha_available = False
        # The split partials of the largest call
        # this layer serves (a full chunk; decode rows split 8 ways), reserved
        # here so they are resident before the KV pin is allocated
        # Resolve once per backend instance so
        # boot reservation and forward split dispatch always use the same value.
        self._split_32 = sparse_split_32_enabled()
        self._use_reserved_output = False
        if torch.cuda.is_available():
            chunk = get_current_vllm_config().scheduler_config.max_num_batched_tokens
            split_rows = (32 if self._split_32 else 31) * 8
            reserve_sparse_workspace(
                torch.device("cuda", torch.cuda.current_device()),
                max(int(chunk), split_rows), heads * self.dcp_world_size,
            )
            # A tier-on run ran out of memory on this 32 MiB output, not the
            # split partials.
            # Reserve once during model load, before the unchanged KV pool;
            # host-RAM KV tier on only (tier off: per-call outputs, as before).
            from vllm.merlin.hy4_kv_tier import sparse_output_rows

            rows = sparse_output_rows(get_current_vllm_config(), chunk)
            self._use_reserved_output = bool(rows)
            if rows:
                reserve_sparse_output(
                    torch.device("cuda", torch.cuda.current_device()),
                    rows, heads * self.dcp_world_size,
                    get_current_vllm_config().model_config.dtype,
                )
        # Opt-in unique-KV SWA & union-block DSA prefill.
        self.sliding_window = kwargs.get("sliding_window")
        from vllm.merlin.hy4_prefill_attn import (
            DSA_DENSE_MIN_ROWS,
            prefill_attn_enabled,
        )

        self._prefill_attn = prefill_attn_enabled()
        self._prefill_min_query_len = DSA_DENSE_MIN_ROWS

    def _forward_mqa_kernel(
        self,
        q,
        kv_cache,
        topk_indices,
        valid_counts,
        *,
        layer,
        block_size,
        is_decode,
    ):
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        rows, _ = flat_kv_row_view(kv_cache, block_size)
        # Replicated SWA can have leading -1 holes, so lengths stays None there.
        # Under DCP, triton_filter_and_convert_dcp_index compacts valid slots to
        # [0, valid_counts) (sparse_utils.py), so valid_counts is a prefix length.
        dcp_lengths = (
            valid_counts
            if valid_counts is not None and getattr(self, "dcp_world_size", 1) > 1
            else None
        )
        # With the switch on, gate on the
        # row count alone: under DCP > 1 verify batches and FULL graph captures
        # arrive with is_decode False. Both kernels take causality only from each
        # token's own top-k indices + sink, so a small prefill is also served.
        if (
            _SPARSE_DECODE_GRAPHS
            and _SPARSE_DECODE
            and q.shape[0] <= self.sparse_decode_max_rows
        ):
            output, lse = sparse_mla_decode(
                q, rows, topk_indices, self.scale, sinks=self.sinks,
                lengths=dcp_lengths,
                head_block=_SPARSE_DECODE_HEAD_BLOCK,
                use_reserved_output=self._use_reserved_output,
                one_wave=True,
            )

            cap = self.sparse_decode_max_rows
            if self.is_swa_attention and cap > 4 and q.shape[0] > 4:
                _log_swa_decode_rows(cap)
            return output, lse if self.need_to_return_lse_for_decode else None
        # Opt-in decode path (same contract)
        if (
            is_decode
            and _SPARSE_DECODE
            and not _SPARSE_DECODE_GRAPHS
            and q.shape[0] <= DECODE_MAX_ROWS
        ):
            output, lse = sparse_mla_decode(
                q, rows, topk_indices, self.scale, sinks=self.sinks,
                head_block=_SPARSE_DECODE_HEAD_BLOCK,
                use_reserved_output=self._use_reserved_output,
            )
            return output, lse if self.need_to_return_lse_for_decode else None
        # Opt-in fused prefill kernels
        if _SPARSE_PREFILL and q.shape[0] > DECODE_MAX_ROWS:
            output, lse = sparse_mla_prefill(
                q, rows, topk_indices, self.scale, sinks=self.sinks,
                lengths=dcp_lengths,
                use_reserved_output=self._use_reserved_output,
                is_swa=self.is_swa_attention,
            )
            return output, lse if self.need_to_return_lse_for_decode else None
        sparse_kwargs = {
            "sinks": self.sinks,
            "use_reserved_output": self._use_reserved_output,
        }
        # Dense SWA rows above the decode
        # kernel's row cap: one-SM-wave split count on stock sparse_mla.
        if (
            _SPARSE_DECODE_GRAPHS
            and _SPARSE_DECODE
            and self.sparse_decode_max_rows < DECODE_MAX_ROWS
            and q.shape[0] <= DECODE_MAX_ROWS
        ):
            splits = swa_decode_splits(
                q.shape[0],
                (q.shape[1] + 15) // 16,
                topk_indices.shape[1],
                _sm_count(q.device),
            )
            if splits is not None:
                sparse_kwargs["num_splits"] = splits
        if valid_counts is not None and getattr(self, "dcp_world_size", 1) > 1:
            sparse_kwargs["lengths"] = valid_counts
        if hasattr(self, "_split_32"):
            sparse_kwargs["split_32"] = self._split_32
        output, lse = sparse_mla(q, rows, topk_indices, self.scale, **sparse_kwargs)
        return output, lse if self.need_to_return_lse_for_decode else None


    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        if (
            getattr(self, "_prefill_attn", False)
            and attn_metadata.num_prefills > 0
            and getattr(attn_metadata, "max_query_len", 0)
            >= getattr(self, "_prefill_min_query_len", 32)
            and kv_c_and_k_pe_cache.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm.merlin.hy4_prefill_attn import prefill_forward_mqa

            handled = prefill_forward_mqa(
                self, q, kv_c_and_k_pe_cache, attn_metadata
            )
            if handled is not None:
                return handled
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)


class Hy4TritonSWAImpl(Hy4ReplicatedKVImplMixin, Hy4TritonSparseImpl):
    """Replicated SWA KV uses local TP heads and a local sink."""

    # Inside CUDA graphs dense SWA
    # (k=512) beats sparse_mla_decode above 4 rows when paired with one-wave
    # swa_decode_splits on stock sparse_mla (contributor measurement, sm_86).
    # MERLIN_HY4_SWA_DECODE_MAX_ROWS moves that limit.
    is_swa_attention = True
    sparse_decode_max_rows = _SWA_DECODE_MAX_ROWS

    # Check env switch FIRST before super init.
    def __init__(self, *args, **kwargs):
        from vllm.merlin.hy4_swa_multirow import swa_multirow_enabled

        self._swa_multirow = swa_multirow_enabled()
        super().__init__(*args, **kwargs)


    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        if getattr(self, "_swa_multirow", False):
            from vllm.merlin.hy4_swa_multirow import try_swa_multirow_forward_mqa

            handled = try_swa_multirow_forward_mqa(
                self, q, kv_c_and_k_pe_cache, attn_metadata
            )
            if handled is not None:
                return handled
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)
