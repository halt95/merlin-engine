# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Flash coarse-only gated IndexPool with bounded paged FP8 scoring.

Merlin sm_86 path (below compute capability 9
or on the CPU gate): ``select`` keeps upstream's module, parameter names and
step order with three substitutions: DeepGEMM paged MQA scoring -> the Hy4
``paged_mqa_logits`` (sm_80+, software E4M3 decode; no head padding, no MX
scales), and ``write_pool`` -> the Hy4 ``write_index_pool`` on physical group
slots. Under DCP (hy4-dcp) the pool is sharded: only the owner rank writes a
group, each rank scores its local groups and the global top-k comes from
``vllm.merlin.hy4_kvshard.sharded_select_groups``; output indices are global
per-request token positions on every rank. Upstream's DeepGEMM forward stays
for Hopper/Blackwell.
"""

import os

import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.merlin import hy4_chain_fuse as _chain_fuse
# Share an exact upcast, not a GEMM.
from vllm.merlin.hy4_copy_reuse import pool_projections
from vllm.merlin.hy4_group_select import (
    candidate_rows_for,
    reserve_candidate_workspace,
    scoring_chunk_rows,
    select_fused_requested,
)

from vllm.merlin.hy4_kvshard import (
    _SELECT_FUSED,  # (GitHub PR #40)
    Hy4ShardLayout,
    local_group_slots,
    shard_pool_writes,
    sharded_select_groups,
)
from vllm.merlin.envs import read_registered as envs_merlin_read
from vllm.merlin.kv_host_tier import is_active as host_tier_active
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    has_deep_gemm,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units

from ..common.indexpool_cache import POOL_PAGE_SIZE, IndexPoolCache, IndexPoolMetadata
from .indexpool_ops import (
    INDEX_DIM,
    expand_groups,
    fwht_quantize,
    gated_pool,
    paged_mqa_logits,
    rotate_indexer,
    select_groups,
    write_index_pool,
    write_pool,
)
from .indexpool_prepare import prepare_groups, write_tails
from .swa import invalidate_topk_buffer


# MERLIN_HY4_INDEXER_FAST=1: the FWHT/FP8 chain as
# one Triton kernel (bitwise with the torch path) and IndexPool scoring that skips
# tiles past each row's bound (same scores), stable expansion and RoPE.
# Unset/blank/0 = stock. FAST2 independently enables experimental pooling.
def indexer_fast_requested(environ=None, *, name="MERLIN_HY4_INDEXER_FAST") -> bool:
    raw = ((os.environ if environ is None else environ).get(name, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"{name} must be 0 or 1 (got {raw!r})")


_INDEXER_FAST = indexer_fast_requested()
# (GitHub PR #40) - MERLIN_HY4_OCC_KERNELS, read once.
_HY4_OCC_KERNELS = bool(envs_merlin_read("MERLIN_HY4_OCC_KERNELS"))
# FAST2: the pooling reduction order needs
# separate bitwise qualification; default off.
_INDEXER_FAST2 = indexer_fast_requested(name="MERLIN_HY4_INDEXER_FAST2")


def _quantize(vectors):
    """fwht_quantize, through the fused kernel when asked for and on CUDA."""
    if _INDEXER_FAST and vectors.is_cuda:
        from vllm.merlin.hy4_kernels import fwht_quantize_fused

        return fwht_quantize_fused(vectors)
    return fwht_quantize(vectors)


def shard_layout_for(vllm_config, ratio: int):
    """this rank's IndexPool placement over its DCP group
    (DCP 1: unsharded)."""
    parallel = vllm_config.parallel_config
    size = getattr(parallel, "decode_context_parallel_size", 1) or 1
    if size == 1:
        return Hy4ShardLayout(ratio=ratio)
    from vllm.distributed import get_dcp_group

    return Hy4ShardLayout(
        dcp_size=size,
        dcp_rank=get_dcp_group().rank_in_group,
        interleave=parallel.cp_kv_cache_interleave_size,
        ratio=ratio,
    )


class FlashCompressedIndexer(nn.Module):
    def __init__(
        self,
        vllm_config,
        config,
        topk_indices_buffer,
        prefix,
        *,
        layout=None,
        all_gather=None,
        rope_parameters=None,
    ):
        super().__init__()
        from .attention import merlin_ampere_path

        # Below sm_90 the Hy4 kernels score.
        self.merlin_ampere = merlin_ampere_path()
        if not self.merlin_ampere and not has_deep_gemm():
            raise RuntimeError("Flash IndexPool requires DeepGEMM paged MQA")
        # Frozen before graph capture.
        from vllm.merlin.envs import read_registered

        self.reuse_pool_cast = bool(read_registered("MERLIN_HY4_INDEXER_CAST_REUSE"))
        self.ratio = config.compressed_indexer_compress_ratio
        if _INDEXER_FAST2 and self.ratio != 4:
            from vllm.logger import init_logger
            from vllm.merlin.stand_down import stand_down

            stand_down(
                init_logger(__name__),
                "MERLIN_HY4_INDEXER_FAST2",
                f"it pools 4 tokens per group, this model {self.ratio}",
                "the stock pooling",
            )
        self.group_budget = config.compressed_indexer_group_topk - 1
        self.num_heads = config.compressed_indexer_num_attention_heads
        if not 1 <= self.num_heads <= 64:
            raise ValueError("IndexPool requires 1..64 scoring heads")
        width = (self.group_budget + 1) * self.ratio
        if topk_indices_buffer.shape[1] != width:
            raise ValueError(
                f"IndexPool writes {width} indices per token; the top-k buffer "
                f"is {topk_indices_buffer.shape[1]} wide"
            )
        self.rope_dim = config.qk_rope_head_dim
        # The Merlin factory passes config.rope_for_layer(layer_idx); upstream's
        # attention passes a config copy with the layer's rope set.
        self.rope_parameters = (
            config.rope_parameters if rope_parameters is None else rope_parameters
        )
        # Prebuild the immutable FP32 inverse
        # vector at model init and establish readiness before serving streams or
        # cold CUDA graph capture read it.
        self._indexer_inverse: torch.Tensor | None = None
        self._indexer_inverse_theta: float | None = None
        if (
            topk_indices_buffer.is_cuda
            and self.rope_dim > 0
            and self.rope_parameters.get("rope_type", "default") == "default"
        ):
            from vllm.merlin.hy4_indexer_glue import prepare_indexer_inverse

            theta = float(self.rope_parameters.get("rope_theta", 10000.0))
            self._indexer_inverse = prepare_indexer_inverse(
                topk_indices_buffer.device, self.rope_dim, theta
            )
            self._indexer_inverse_theta = theta
        self.eps = config.rms_norm_eps
        self.topk_indices_buffer = topk_indices_buffer
        self.max_model_len = vllm_config.model_config.max_model_len
        self.logits_budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024 // 4

        from vllm.merlin.envs import read_registered
        from vllm.merlin.hy4_prefill_workspace import reserve

        self.prefill_workspace = None
        if read_registered("MERLIN_HY4_PREFILL_WORKSPACE"):
            if read_registered("MERLIN_HY4_INDEXER_SELECT") != "1":
                raise ValueError("Hy4 prefill workspace requires INDEXER_SELECT=1")
            if vllm_config.parallel_config.enable_dbo:
                raise ValueError("Hy4 prefill workspace requires serial execution")
            # Shares MLA's boot-accounted scratch; no extra 64 MiB on this row.
            self.prefill_workspace = reserve(topk_indices_buffer, self.logits_budget)
        # Frozen before graph capture; default off.
        self._tiled_scorer = bool(read_registered("MERLIN_HY4_INDEXER_TILED_SCORER"))
        self._decode_tokens_per_req = 1 + max(
            int(getattr(vllm_config, "num_speculative_tokens", 0) or 0), 0
        )
        for name, input_size, output_size in (
            ("query_projection", config.q_lora_rank, self.num_heads * 128),
            ("head_weight_projection", config.hidden_size, self.num_heads),
            ("token_key_projection", config.hidden_size, 128),
        ):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    input_size,
                    output_size,
                    bias=False,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.{name}",
                ),
            )
        self.token_key_norm = nn.RMSNorm(128, eps=self.eps)
        self.key_value_projection = nn.Linear(128, 128, bias=False, dtype=torch.float32)
        self.key_gate_projection = nn.Linear(128, 128, bias=False, dtype=torch.float32)
        self.key_norm = nn.RMSNorm(128, eps=self.eps, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, 128, dtype=torch.float32)
        )
        self.k_cache = IndexPoolCache(
            f"{prefix}.k_cache", vllm_config.cache_config, self.ratio
        )
        self.tail_cache = IndexPoolCache(
            f"{prefix}.tail_cache",
            vllm_config.cache_config,
            self.ratio,
            tail=True,
        )
        if self.merlin_ampere:

            self.layout = (
                layout
                if layout is not None
                else shard_layout_for(vllm_config, self.ratio)
            )
            if self.layout.ratio != self.ratio:
                raise ValueError("IndexPool shard layout has a different ratio")
            # None: the runtime DCP all-gather (tests inject a fake one).
            self.all_gather = all_gather
            # MERLIN_HY4_DCP_IPC_INDEXER=1: the candidate
            # gather on peer buffers (vllm/merlin/hy4_dcp_ipc.py), built here, before
            # the KV profile and graph capture; off = stock.
            self._hy4_ipc_gather = None
            self._hy4_ipc_max_tokens = 0
            from vllm.merlin.hy4_dcp_ipc import install_indexer

            install_indexer(self, vllm_config, topk_indices_buffer.device)
            # Pre-reserve write-once radix workspace
            # before KV profiling and CUDA graph capture (zero A2 imports when off).
            if (
                topk_indices_buffer.is_cuda
                and self.layout.sharded
                and bool(read_registered("MERLIN_HY4_INDEXER_RADIX_SELECT"))
            ):
                from vllm.merlin.hy4_indexer_a2 import (
                    maybe_reserve_indexer_radix_workspace,
                )

                maybe_reserve_indexer_radix_workspace(
                    topk_indices_buffer, self.layout, self.group_budget, vllm_config
                )
            # Reserve and bound scoring on tier boots only.
            self._tier_active = topk_indices_buffer.is_cuda and host_tier_active(vllm_config)
            self.candidate_rows = None
            if (
                self._tier_active
                and self.layout.sharded
                and select_fused_requested()
            ):
                self.candidate_rows = candidate_rows_for(
                    vllm_config.scheduler_config.max_num_seqs,
                    vllm_config.num_speculative_tokens,
                    vllm_config.compilation_config.cudagraph_capture_sizes,
                )
                reserve_candidate_workspace(
                    topk_indices_buffer.device,
                    self.candidate_rows,
                    self.layout.local_scoring_width(self.max_model_len),
                )
            return
        self.num_sms = num_compute_units()
        self.varlen = current_platform.is_device_capability_family(100)

    def _ready_indexer_inverse(self, device: torch.device) -> torch.Tensor | None:
        inv = self._indexer_inverse
        if (
            inv is not None
            and inv.device == device
            and self.rope_parameters.get("rope_type", "default") == "default"
            and float(self.rope_parameters.get("rope_theta", 10000.0))
            == self._indexer_inverse_theta
        ):
            return inv
        return None

    def forward(self, hidden_states, q_c, positions, rope=None):
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        context = get_forward_context()
        invalidate_topk_buffer(context, output)
        metadata = context.attn_metadata
        if metadata is None:
            return output.fill_(-1)
        if not isinstance(metadata, dict):
            raise TypeError("IndexPool requires per-layer metadata")
        km = metadata[self.k_cache.prefix]
        tm = metadata[self.tail_cache.prefix]
        if not isinstance(km, IndexPoolMetadata) or not isinstance(
            tm, IndexPoolMetadata
        ):
            raise TypeError("IndexPool cache metadata has an incompatible type")
        if self.merlin_ampere:
            full_graph = context.cudagraph_runtime_mode == CUDAGraphMode.FULL
            return self.select(hidden_states, q_c, positions, km, tm, output, full_graph)
        tokens = km.num_actual_tokens
        if tokens == 0 or km.seq_lens.numel() == 0:
            return output
        keys = self.token_key_norm(
            self.token_key_projection(hidden_states)[0]
        ).bfloat16()
        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        (
            raw,
            group_positions,
            group_owner,
            groups,
            group_live,
            owner,
            logical,
            upper,
            live,
        ) = prepare_groups(
            keys,
            positions,
            tail,
            tm.block_table,
            km.query_start_loc,
            km.seq_lens,
            tokens,
            self.ratio,
        )
        if raw.shape[0]:
            values = self.key_value_projection(raw.float())
            gates = self.key_gate_projection(raw.float())
            pooled = gated_pool(
                values, gates, self.intra_group_ape, self.key_norm.weight, self.eps
            ).bfloat16()
            quant, scales = fwht_quantize(
                rotate_indexer(
                    pooled, group_positions, self.rope_dim, self.rope_parameters
                )
            )
            if mqa_logits_use_mx_scales():
                scales = (scales.view(torch.int32) >> 23) * 0x01010101
            write_pool(
                cache, km.block_table, group_owner, groups, group_live, quant, scales
            )
        write_tails(
            keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens
        )
        query = self.query_projection(q_c)[0][:tokens].reshape(
            tokens, self.num_heads, 128
        )
        query = rotate_indexer(
            query, positions[..., :tokens], self.rope_dim, self.rope_parameters
        )
        quant_q, scales_q = fwht_quantize(query.reshape(-1, 128).bfloat16())
        heads = 32 if self.num_heads <= 32 else 64
        quant_q = F.pad(
            quant_q.view(torch.uint8).reshape(tokens, self.num_heads, 128),
            (0, 0, 0, heads - self.num_heads),
        ).view(torch.float8_e4m3fn)
        weights = self.head_weight_projection(hidden_states)[0][:tokens].float()
        weights = weights * (self.num_heads**-0.5 * 128**-0.5)
        weights = F.pad(
            weights * scales_q.reshape(tokens, self.num_heads),
            (0, heads - self.num_heads),
        )
        quant_q = quant_q[:, None]
        mx_scales, weights = mqa_logits_mx_inputs(quant_q, None, weights, torch.float32)
        max_seq_len = (
            self.max_model_len
            if context.cudagraph_runtime_mode == CUDAGraphMode.FULL
            else km.max_seq_len
        )
        width = max(
            POOL_PAGE_SIZE,
            cdiv(max_seq_len, self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE,
        )
        if self.logits_budget < width:
            raise ValueError("IndexPool logits budget cannot hold a single scoring row")
        chunk = max(1, self.logits_budget // width)
        for begin in range(0, tokens, chunk):
            end = min(tokens, begin + chunk)
            bounds = upper[begin:end]
            lengths = bounds.clamp_min(1).int()[:, None].contiguous()
            indices = owner[begin:end].int().contiguous() if self.varlen else None
            schedule = get_paged_mqa_logits_metadata(
                lengths, POOL_PAGE_SIZE, self.num_sms, indices=indices
            )
            table = km.block_table[owner[begin:end]]
            logits = fp8_fp4_paged_mqa_logits(
                (
                    quant_q[begin:end],
                    mx_scales[begin:end] if mx_scales is not None else None,
                ),
                cache.unsqueeze(2),
                weights[begin:end],
                lengths,
                table,
                schedule,
                max_model_len=width,
                indices=indices,
            )
            recalled = select_groups(logits, bounds, self.group_budget)
            output[begin:end].copy_(
                expand_groups(
                    recalled,
                    logical[begin:end],
                    self.ratio,
                    active=live[begin:end],
                )
            )
        return output

    def select(self, hidden_states, q_c, positions, km, tm, output, full_graph=False):
        """One IndexPool step on bound caches; unwritten rows are filled with -1."""
        tokens = km.num_actual_tokens
        if tokens == 0 or km.seq_lens.numel() == 0:
            return output.fill_(-1)
        if tokens < output.shape[0]:
            output[tokens:].fill_(-1)
        keys = self.token_key_norm(
            self.token_key_projection(hidden_states)[0]
        ).bfloat16()
        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        (
            raw,
            group_positions,
            group_owner,
            groups,
            group_live,
            owner,
            logical,
            upper,
            live,
        ) = prepare_groups(
            keys,
            positions,
            tail,
            tm.block_table,
            km.query_start_loc,
            km.seq_lens,
            tokens,
            self.ratio,
        )
        if raw.shape[0]:
            # Both linears only read raw.
            values, gates = pool_projections(
                raw, self.key_value_projection, self.key_gate_projection,
                enabled=self.reuse_pool_cast,
            )
            pooled = gated_pool(
                values, gates, self.intra_group_ape, self.key_norm.weight, self.eps,
                experimental=_INDEXER_FAST2,
            ).bfloat16()
            quant, scales = _quantize(
                rotate_indexer(
                    pooled, group_positions, self.rope_dim, self.rope_parameters,
                    fast=_INDEXER_FAST,
                    inverse=self._ready_indexer_inverse(pooled.device),
                )
            )
            # DCP: every rank pools (inputs are replicated); the owner writes.
            if _chain_fuse.INDEXER:
                _chain_fuse.pool_commit(
                    cache, km.block_table, group_owner, groups, group_live,
                    quant, scales, self.layout, hidden_states.shape[0],
                )
            else:
                local, active = shard_pool_writes(groups, group_live, self.layout)
                slots = local_group_slots(km.block_table, group_owner, local, active)
                write_index_pool(cache, slots, quant, scales)
        write_tails(
            keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens
        )
        query = self.query_projection(q_c)[0][:tokens].reshape(
            tokens, self.num_heads, INDEX_DIM
        )
        query = rotate_indexer(
            query, positions[..., :tokens], self.rope_dim, self.rope_parameters,
            fast=_INDEXER_FAST,
            inverse=self._ready_indexer_inverse(query.device),
        )
        quant_q, scales_q = _quantize(
            query.reshape(-1, INDEX_DIM).bfloat16()
        )
        quant_q = quant_q.reshape(tokens, self.num_heads, INDEX_DIM)
        weights = self.head_weight_projection(hidden_states)[0][:tokens].float()
        weights = weights * (self.num_heads**-0.5 * INDEX_DIM**-0.5)
        weights = weights * scales_q.reshape(tokens, self.num_heads)
        max_seq_len = self.max_model_len if full_graph else km.max_seq_len
        # Upstream width on DCP 1; the per-rank local width under DCP.
        width = self.layout.local_scoring_width(max_seq_len)
        # All ranks share the row bound and width, hence the same collectives.
        # Bound prefill too: reserving only decode rows while allowing a full
        # 1024-row mask here leaves the original 60 MiB OOM in place.
        chunk = scoring_chunk_rows(
            self.logits_budget, width, self.candidate_rows
        )
        # Gate the whole forward, not each logits
        # chunk: a prefill stays stock even when one chunk fits the decode cap.
        gather = self.all_gather
        if self._hy4_ipc_gather is not None and tokens <= self._hy4_ipc_max_tokens:
            gather = self._hy4_ipc_gather
        for begin in range(0, tokens, chunk):
            end = min(tokens, begin + chunk)
            bounds = upper[begin:end]
            if self.layout.sharded:
                local_bounds = self.layout.num_local_groups(bounds.long())
            else:
                local_bounds = bounds

            scratch = (
                self.prefill_workspace.view(end - begin, width, full_graph=full_graph)
                if self.prefill_workspace is not None else None
            )
            # Multi-row tiled scorer on non-graph prefill.
            capturing = quant_q.is_cuda and torch.cuda.is_current_stream_capturing()
            use_tiled = (
                getattr(self, "_tiled_scorer", False)
                and not full_graph
                and not capturing
                and (end - begin) >= 16
                and tokens
                > km.seq_lens.numel() * getattr(self, "_decode_tokens_per_req", 4)
            )
            # (GitHub PR #40) - the sharded fused
            # select reads [0, max_col) only, so the scorer may skip OOB tiles.
            skip_oob = (
                _HY4_OCC_KERNELS
                and _INDEXER_FAST
                and not _chain_fuse.INDEXER
                and self.layout.sharded
                and _SELECT_FUSED
            )
            logits = paged_mqa_logits(
                quant_q[begin:end],
                cache,
                weights[begin:end],
                owner[begin:end],
                local_bounds,
                km.block_table,
                width,
                early_exit=_INDEXER_FAST,
                out=scratch,
                tiled=use_tiled,
                skip_oob=skip_oob,
            )
            if _chain_fuse.INDEXER and self.layout.sharded:
                _chain_fuse.select_expand(
                    logits, bounds, self.layout, self.group_budget, gather,
                    logical[begin:end], live[begin:end], self.ratio,
                    output[begin:end],
                )
                continue
            if self.layout.sharded:
                recalled = sharded_select_groups(
                    logits, bounds, self.layout, self.group_budget, gather,
                    inplace=scratch is not None,
                    use_reserved=self.candidate_rows is not None,
                )
            else:
                recalled = select_groups(logits, bounds, self.group_budget)
            expand_groups(  # writes into output
                recalled,
                logical[begin:end],
                self.ratio,
                active=live[begin:end],
                fast=_INDEXER_FAST,
                out=output[begin:end],
            )
            if self._tier_active:
                del logits, recalled
        return output
