# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk sm_8x DSA indexer attention backend & metadata builder.

Upstream's `DeepseekV32IndexerMetadataBuilder` falls back to flattening
`[B, next_n]` into `[B * next_n, 1]` whenever DeepGEMM is absent (all sm_8x
GPUs) and `next_n > 2`, which multiplies paged K-cache traffic by `next_n` and
copies block tables on every MTP K=3 verify step. It also leaves
`metadata.slot_mapping` stale in `update_draft_decode_metadata` for
self-addressed (`compress_ratio == 1`) caches.

`NemoChonkSm8xIndexerMetadataBuilder` keeps native `[B, next_n]` decode rows
with exact per-row causal lengths written directly into the persistent
`decode_seq_lens_buffer` (zero host syncs, zero block-table copies, padded
requests zeroed) and refreshes self-addressed 64-token kernel slots in place
during fused multi-step MTP draft decode CUDA graph replay.

Under DCP the rows stay native too: `_build_decode_rows` writes
the GLOBAL per-row causal bounds, and the upstream builder then localizes
every row in place (`_dcp_localize_decode_seq_lens`, elementwise over the
`[B, next_n]` view), which is the P0-b rule: expand first, localize each row
independently. The op's ragged pack/unpack is zero-sync, so the padded branch
that forced flattening under DCP (a device `.item()`) is gone; the per-rank
top-k merge runs over the `[B * next_n]` rows (a shape known on every rank;
inactive rows are empty on both).

Draft-step fused metadata updates default to DCP1-only. Setting
`MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS=1` (Lever #5) enables in-place DCP2
self-addressed slot mapping and localized decode seq_lens updates in
`update_draft_decode_metadata` via a single Triton kernel
(`update_dcp_draft_indexer_metadata`), unlocking fused multi-step MTP draft
decode FULL CUDA graphs under DCP2 (bitwise identical to non-fused DCP2 draft
decode).

Mixed draft widths: under the adaptive MTP depth schedule one
decode batch can hold q=4 and q=3 requests side by side (every K transition,
every PP2 balance deferral). Upstream's uniform-width split would keep only the
leading run as decode rows and send the rest down the indexer *prefill* path
(a different kernel and top-k route that reads the whole context). With
`accepts_mixed_decode_widths` the split is by width <= decode_threshold, the
rows are padded to the widest request (`_build_decode_rows`, inactive rows 0)
and the op packs the ragged Q (`pack_ragged_qw_sm86`). Only with
`MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS=1` (strict 0/1, default off) or a dynamic
MTP schedule (ADAPTIVE_MTP=1 forces it on); with both off the upstream split is
kept byte-for-byte.
Any decode-width request that still lands on the prefill path is counted and
logged (`indexer_fallback_stats`, log prefix `NCK-IDXFB`).

`MERLIN_NEMOCHONK_IDX_DECODE=flat` keeps upstream's flattened decode rows
(one row per query token), the earlier behaviour: the baseline A/B arm.
"""

import threading

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.merlin.nemochonk import memory_cap
from vllm.merlin.nemochonk.dcp_topk_sm86 import replan_query_slices
from vllm.models.kimi_k3.common.dsa_cache import (
    KimiK3IndexerBackend,
    KimiK3IndexerMetadataBuilder,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_compressed_slot_mapping,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.kv_cache_interface import KVCacheSpec

logger = init_logger(__name__)

IDX_DECODE_ENV = "MERLIN_NEMOCHONK_IDX_DECODE"
IDX_DECODE_MODES = ("native", "flat")
DCP_DRAFT_GRAPHS_ENV = "MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS"


def idx_decode_mode() -> str:
    """native (default): `[B, next_n]` rows; flat: upstream's flattening
    (``IDX_DECODE_ENV``, parsed in vllm/merlin/envs.py)."""
    import vllm.envs as envs

    return envs.MERLIN_NEMOCHONK_IDX_DECODE


NCK_IDXFB_LOG_EVERY = 1000

_fallback_lock = threading.Lock()
_fallback_stats = {"builds": 0, "fallback_builds": 0, "fallback_rows": 0}


def indexer_fallback_stats() -> dict[str, int]:
    """Per-process counters (all builders): metadata builds, builds that put at
    least one decode-width (q <= decode_threshold) request on the indexer
    prefill path, and how many such requests (read by both A/B arms)."""
    with _fallback_lock:
        return dict(_fallback_stats)


def reset_indexer_fallback_stats() -> None:
    with _fallback_lock:
        for key in _fallback_stats:
            _fallback_stats[key] = 0


def mixed_decode_widths_switch() -> bool:
    """MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS (strict 0/1, default off), parsed in
    vllm/merlin/envs.py. Forced on by a dynamic MTP schedule (see below)."""
    import vllm.envs as envs

    return bool(envs.MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS)


def _adaptive_schedule_set(vllm_config) -> bool:
    spec = getattr(vllm_config, "speculative_config", None)
    return getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None


def dcp_draft_graphs_enabled() -> bool:
    """Whether DCP > 1 in-place draft decode metadata updates are enabled
    (``MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS=1``, default off)."""
    import vllm.envs as envs

    return bool(envs.MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS)


@triton.jit(do_not_specialize=["block_table_stride", "num_tokens"])
def _dcp_draft_indexer_update_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    block_table_ptr,
    block_table_stride,
    slot_mapping_ptr,
    decode_seq_lens_ptr,
    per_req_decode_lens_ptr,
    decode_lens_ptr,
    num_tokens,
    block_size,
    dcp_world_size,
    dcp_rank,
    cp_interleave,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused 1-token-per-request DCP draft metadata refresh for self-addressed
    (`compress_ratio == 1`) indexer caches.

    Updates `per_req_decode_lens`, `decode_lens` (= 1), DCP-localized
    `decode_seq_lens` (masked to 0 for CUDA-graph padded rows), and DCP-owned
    kernel-block `slot_mapping` (`PAD_ID` for non-local tokens and padded rows)
    in a single zero-sync launch.
    """
    pid = tl.program_id(0)
    r = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = r < num_tokens
    r64 = r.to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + r, mask=mask, other=0)
    q_end = tl.load(query_start_loc_ptr + r + 1, mask=mask, other=0)
    q_len = q_end - q_start

    tl.store(per_req_decode_lens_ptr + r, q_len, mask=mask)
    tl.store(decode_lens_ptr + r, 1, mask=mask)

    # `_update_draft_inputs_kernel` advances `input_buffers.seq_lens` for all
    # captured rows (including padding rows 0 -> 1 on step 2); masking with
    # `q_len` (0 for padded rows, 1 for active draft rows) keeps padded rows at
    # length 0 before DCP localization.
    seq_len = tl.load(seq_lens_ptr + r, mask=mask, other=0)
    masked_global = tl.where(q_len > 0, seq_len, 0)

    group_stride = dcp_world_size * cp_interleave
    rounds = masked_global // group_stride
    rem = masked_global % group_stride
    rem = tl.maximum(rem - dcp_rank * cp_interleave, 0)
    rem = tl.minimum(rem, cp_interleave)
    local_len = rounds * cp_interleave + rem
    tl.store(decode_seq_lens_ptr + r, local_len, mask=mask)

    # Self-addressed (`compress_ratio == 1`) 1-token draft write at global
    # position `pos = seq_len - 1`. Owned by this rank iff
    # `(pos // cp_interleave) % dcp_world_size == dcp_rank`.
    pos = seq_len - 1
    is_local = (
        mask
        & (q_len > 0)
        & (pos >= 0)
        & (((pos // cp_interleave) % dcp_world_size) == dcp_rank)
    )
    safe_pos = tl.where(is_local, pos, 0)
    local_pos = (
        (safe_pos // group_stride) * cp_interleave + (safe_pos % cp_interleave)
    )
    blk_idx = local_pos // block_size
    blk_num = tl.load(
        block_table_ptr + r64 * block_table_stride + blk_idx.to(tl.int64),
        mask=is_local,
        other=0,
    )
    slot = tl.where(
        is_local,
        blk_num.to(tl.int64) * block_size + (local_pos % block_size).to(tl.int64),
        PAD_ID,
    )
    tl.store(slot_mapping_ptr + r, slot, mask=mask)


def update_dcp_draft_indexer_metadata(
    *,
    num_tokens: int,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    decode_seq_lens: torch.Tensor,
    per_req_decode_lens: torch.Tensor,
    decode_lens: torch.Tensor,
    block_size: int,
    dcp_world_size: int,
    dcp_rank: int,
    cp_interleave: int,
) -> None:
    """Refresh DCP self-addressed slot_mapping and localized decode seq_lens in
    place for a 1-token-per-request fused multi-step draft decode step."""
    if slot_mapping.shape[0] > num_tokens:
        slot_mapping[num_tokens:].fill_(-1)
    if num_tokens == 0:
        return
    block = 128
    grid = (triton.cdiv(num_tokens, block),)
    _dcp_draft_indexer_update_kernel[grid](
        query_start_loc,
        seq_lens,
        block_table,
        block_table.stride(0),
        slot_mapping,
        decode_seq_lens,
        per_req_decode_lens,
        decode_lens,
        num_tokens,
        int(block_size),
        int(dcp_world_size),
        int(dcp_rank),
        int(cp_interleave),
        PAD_ID=-1,
        BLOCK_SIZE=block,
        num_warps=4,
    )


class NemoChonkSm8xIndexerMetadataBuilder(KimiK3IndexerMetadataBuilder):
    """Native `next_n` decode + fused draft-decode metadata builder for sm_8x."""

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        if idx_decode_mode() == "flat":
            return super().get_cudagraph_support(vllm_config, kv_cache_spec)
        return AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.native_rows = idx_decode_mode() == "native"
        # Custom `[B, next_n]` rows only for a configured next_n > 1 (MTP).
        # At next_n == 1 (SPEC=none) upstream's vector path already is the
        # native layout, and its DCP localization copies into a `[B]` view
        # (`seq_lens_is_buffer_view` is False there): a `[B, 1]` custom
        # result cannot be copied into it.
        self.custom_rows = self.native_rows and self.num_speculative_tokens > 0
        if not self.native_rows:
            # The flat-rows step: no fused draft decode updates (the sparse-MQA
            # builder had none, so the runner never fused the draft steps).
            self.supports_draft_decode_metadata_update = False
            logger.info_once(
                "NemoChonk sm_8x indexer metadata builder: %s=flat, upstream "
                "flattened decode rows (use_flattening=%s)",
                IDX_DECODE_ENV,
                self.use_flattening,
            )
            return
        # sm_8x runs `_paged_logits_kernel` natively for any `next_n` (K-tile
        # shared across all `next_n` verify rows), never flattening to 1-row,
        # at DCP1 and under DCP (rows localized by the upstream builder).
        self.use_flattening = False
        self.supports_varlen = False
        # Mixed draft widths in one decode batch: on with
        # MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS=1, and always under a dynamic
        # (adaptive) MTP schedule, where every K transition mixes widths. Both
        # off = the upstream uniform-width split, exactly.
        self.accepts_mixed_decode_widths = self.custom_rows and (
            mixed_decode_widths_switch() or _adaptive_schedule_set(self.vllm_config)
        )
        self._dcp_draft_graphs = (
            self.dcp_world_size > 1 and dcp_draft_graphs_enabled()
        )
        self.supports_draft_decode_metadata_update = (
            self.dcp_world_size == 1 or self._dcp_draft_graphs
        )
        self._zero_i32 = torch.tensor(0, dtype=torch.int32, device=self.device)
        next_n = 1 + self.num_speculative_tokens
        min_decode_buf = self.vllm_config.scheduler_config.max_num_seqs * next_n
        if self.decode_seq_lens_buffer.numel() < min_decode_buf:
            self.decode_seq_lens_buffer = torch.zeros(
                (min_decode_buf,), dtype=torch.int32, device=self.device
            )
        logger.info_once(
            "NemoChonk sm_8x indexer metadata builder: native next_n=%d decode "
            "(no flattening), DCP %d%s, fused draft decode update=%s, "
            "mixed decode widths=%s",
            next_n,
            self.dcp_world_size,
            " (rows localized per row after expansion)"
            if self.dcp_world_size > 1
            else "",
            self.supports_draft_decode_metadata_update,
            self.accepts_mixed_decode_widths,
        )

    def _split_indexer_prefill_chunks(  # type: ignore[override]
        self,
        compressed_seq_lens_cpu,
        prefill_query_lens_cpu,
        workspace_size: int,
        max_logits_bytes: int,
        request_offset: int = 0,
        fused_mqa_topk_eligible: bool = False,
    ) -> list[tuple[slice, slice]]:
        """Upstream's chunks; under DCP with MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH=1
        a long request's query rows are cut for the narrower logits rows the
        op will allocate."""
        specs = super()._split_indexer_prefill_chunks(
            compressed_seq_lens_cpu,
            prefill_query_lens_cpu,
            workspace_size,
            max_logits_bytes,
            request_offset=request_offset,
            fused_mqa_topk_eligible=fused_mqa_topk_eligible,
        )
        if (
            self.dcp_world_size <= 1
            or fused_mqa_topk_eligible
            or not envs.MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH
        ):
            return specs
        return replan_query_slices(
            specs,
            compressed_seq_lens_cpu,
            request_offset,
            max_logits_bytes,
            self.dcp_world_size,
            self.compressed_cp_interleave_size,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if metadata.num_prefills > 0:
            memory_cap.refresh()
        if self.custom_rows:
            self._count_prefill_path_decode_rows(metadata, common_attn_metadata)
        return metadata

    def _count_prefill_path_decode_rows(
        self, metadata, common_attn_metadata: CommonAttentionMetadata
    ) -> None:
        """Per-step counter: requests of decode width (0 < q <= decode_threshold)
        that the split put on the indexer prefill path. Host tensors only, no
        device sync. One log line per `NCK_IDXFB_LOG_EVERY` builds (and the
        first fallback), so both box arms can report the rate."""
        fell = 0
        if metadata.num_prefills > 0:
            qsl = common_attn_metadata.query_start_loc_cpu
            first = metadata.num_decodes
            qlens = qsl[first + 1 : first + 1 + metadata.num_prefills] - qsl[
                first : first + metadata.num_prefills
            ]
            fell = int(((qlens > 0) & (qlens <= self.decode_threshold)).sum().item())
        with _fallback_lock:
            st = _fallback_stats
            st["builds"] += 1
            first_fallback = fell > 0 and st["fallback_builds"] == 0
            if fell:
                st["fallback_builds"] += 1
                st["fallback_rows"] += fell
            builds, fb_builds, fb_rows = (
                st["builds"], st["fallback_builds"], st["fallback_rows"]
            )
        if first_fallback:
            logger.warning(
                "NCK-IDXFB first fallback: %d decode-width request(s) (q <= %d) "
                "went down the indexer prefill path (builds=%d, mixed decode "
                "widths accepted=%s)",
                fell,
                self.decode_threshold,
                builds,
                self.accepts_mixed_decode_widths,
            )
        if builds % NCK_IDXFB_LOG_EVERY == 0:
            logger.info(
                "NCK-IDXFB builds=%d fallback_builds=%d fallback_rows=%d "
                "mixed_ok=%s dcp=%d",
                builds,
                fb_builds,
                fb_rows,
                self.accepts_mixed_decode_widths,
                self.dcp_world_size,
            )

    def should_build_custom_decode_rows(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> bool:
        # Under DCP the rows hold global bounds here; build() localizes them
        # in place right after (`_dcp_localize_decode_seq_lens`).
        return self.custom_rows and not self.supports_varlen

    def _prepare_global_decode_seq_lens(
        self,
        global_seq_lens: torch.Tensor | None,
        decode_lens: torch.Tensor,
        decode_lens_cpu: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_decode_tokens: int,
        use_native: bool,
        max_decode_len: int,
    ) -> torch.Tensor | None:
        # Native rows: the per-request global lengths, as upstream's native
        # path returns them. The flattened expansion would read
        # `decode_lens_buffer` before `_build_decode_rows` has written it.
        if self.custom_rows:
            return global_seq_lens
        return super()._prepare_global_decode_seq_lens(
            global_seq_lens,
            decode_lens,
            decode_lens_cpu,
            query_start_loc,
            num_decode_tokens,
            use_native,
            max_decode_len,
        )

    def _build_decode_rows(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        num_decodes: int,
        num_decode_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build native `[num_decodes, width]` per-row causal context lengths
        (global positions) into persistent `decode_seq_lens_buffer` with zero
        host syncs and zero block-table copies."""
        torch.diff(
            common_attn_metadata.query_start_loc[: num_decodes + 1],
            out=self.decode_lens_buffer[:num_decodes],
        )
        decode_lens = self.decode_lens_buffer[:num_decodes]
        self.per_req_decode_lens_buffer[:num_decodes].copy_(decode_lens)

        decode_lens_cpu = torch.diff(
            common_attn_metadata.query_start_loc_cpu[: num_decodes + 1]
        )
        max_decode_len = int(decode_lens_cpu.max().item())
        if max_decode_len > 0:
            width = max_decode_len
        elif num_decode_tokens > 0 and num_decode_tokens % num_decodes == 0:
            width = num_decode_tokens // num_decodes
        else:
            width = 1
        assert width <= self.offsets_buffer.shape[0], (
            f"NemoChonk sm_8x decode width {width} exceeds configured "
            f"next_n={self.offsets_buffer.shape[0]}"
        )

        seq_lens_buf = self.decode_seq_lens_buffer[: num_decodes * width].view(
            num_decodes, width
        )
        req_seq_lens = common_attn_metadata.seq_lens[:num_decodes]
        offsets = self.offsets_buffer[:width]
        # Row j of request r (decode_len d_r, seq_len L_r) attends to
        # [0, L_r - d_r + 1 + j). Padded requests (d_r == 0) and trailing
        # inactive slots (j >= d_r) are forced to 0 so `_paged_logits_kernel`
        # skips them without touching block_table.
        row_lens = (req_seq_lens - decode_lens + 1).unsqueeze(1) + offsets
        active = offsets.unsqueeze(0) < decode_lens.unsqueeze(1)
        torch.where(active, row_lens.clamp_(min=0), self._zero_i32, out=seq_lens_buf)
        block_table = common_attn_metadata.block_table_tensor[:num_decodes]
        return seq_lens_buf, block_table, decode_lens

    def update_draft_decode_metadata(
        self,
        metadata: DeepseekV32IndexerMetadata,
    ) -> None:
        """Refresh self-addressed 64-token slot_mapping and decode seq_lens in
        place for fused multi-step MTP draft decode CUDA graph replay."""
        decode = metadata.decode
        if decode is None or metadata.num_decode_tokens == 0:
            return

        assert metadata.num_prefills == 0
        assert metadata.num_decodes == metadata.num_decode_tokens
        assert decode.seq_lens.numel() == metadata.num_decode_tokens
        assert metadata.block_table is not None
        assert decode.query_start_loc is not None
        assert decode.per_req_decode_lens is not None
        assert self.supports_draft_decode_metadata_update

        num_tokens = metadata.num_decode_tokens
        block_table = metadata.block_table[:num_tokens]
        if decode.block_table.data_ptr() != block_table.data_ptr():
            decode.block_table.copy_(block_table)
        if decode.indices is not None:
            decode.indices.copy_(self.arange_buffer[:num_tokens])

        q_start = decode.query_start_loc[: num_tokens + 1]
        if self.dcp_world_size > 1:
            assert decode.global_seq_lens is not None
            update_dcp_draft_indexer_metadata(
                num_tokens=num_tokens,
                query_start_loc=q_start,
                seq_lens=metadata.seq_lens[:num_tokens],
                block_table=decode.block_table,
                slot_mapping=metadata.slot_mapping,
                decode_seq_lens=decode.seq_lens.view(-1),
                per_req_decode_lens=decode.per_req_decode_lens,
                decode_lens=decode.decode_lens,
                block_size=self.kv_cache_spec.block_size,
                dcp_world_size=self.dcp_world_size,
                dcp_rank=self.dcp_rank,
                cp_interleave=self.cp_kv_cache_interleave_size,
            )
            return

        # 1 for active draft requests, 0 for CUDA-graph padded rows (where
        # query_start_loc[r+1] == query_start_loc[r]).
        torch.sub(q_start[1:], q_start[:-1], out=decode.per_req_decode_lens)
        decode.decode_lens.fill_(1)

        # Self-addressed cache (compress_ratio == 1): derive each active
        # token's 64-token kernel slot from the mapped kernel block table.
        # Padded rows have query_len == 0 in q_start so their slot stays -1.
        get_compressed_slot_mapping(
            num_tokens,
            self.arange_buffer[:num_tokens],
            q_start,
            metadata.seq_lens[:num_tokens],
            decode.block_table,
            self.kv_cache_spec.block_size,
            compress_ratio=1,
            out=metadata.slot_mapping,
        )

        # `_update_draft_inputs_kernel` advances `input_buffers.seq_lens` for
        # all captured rows (including padding rows 0 -> 1 on step 2); masking
        # with `per_req_decode_lens` keeps padded rows at length 0.
        torch.mul(
            metadata.seq_lens[:num_tokens],
            decode.per_req_decode_lens,
            out=decode.seq_lens.view(-1),
        )


class NemoChonkSm8xIndexerBackend(KimiK3IndexerBackend):
    @staticmethod
    def get_builder_cls() -> type[NemoChonkSm8xIndexerMetadataBuilder]:
        return NemoChonkSm8xIndexerMetadataBuilder
