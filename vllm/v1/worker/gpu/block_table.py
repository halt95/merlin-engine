# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
from collections.abc import Iterable

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker import guard_telemetry
from vllm.v1.worker.gpu.buffer_utils import (
    FusedStagedWriter,
    StagedWriteTensor,
    UvaBackedTensor,
    _load_ptr,
)

_GUARD_BIAS = tl.constexpr(guard_telemetry.GUARD_BIAS)


def make_slot_mappings(
    num_groups: int, num_tokens: int, device: torch.device
) -> torch.Tensor:
    """Allocate a [num_groups, num_tokens] int64 slot-mapping buffer.

    Each group's row is handed to attention as its own tensor, and some
    kernels assume an aligned base address (DeepSeek-V4's CuTe DSL compressor
    requires 64 bytes). Pad the row stride so every row starts 128-byte
    aligned whatever num_tokens is.
    """
    buffer = torch.zeros(
        num_groups, round_up(num_tokens, 16), dtype=torch.int64, device=device
    )
    return buffer[:, :num_tokens]


class BlockTables:
    # Set by the elastic EP warmup so KV writes land in the null block.
    redirect_writes_to_null_block = False

    # Groups with a ring row (see __init__); empty for a table built without one.
    _ring_groups: frozenset[int] = frozenset()

    def __init__(
        self,
        block_sizes: list[int],
        max_num_reqs: int,
        max_num_batched_tokens: int,
        max_num_blocks_per_group: list[int],
        device: torch.device,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_interleave: int = 1,
        slot_mapping_enabled: list[bool] | None = None,
        dcp_sharded: list[bool] | None = None,
        sliding_window_reach: list[int] | None = None,

        ring: list[bool] | None = None,
    ):
        self.block_sizes = block_sizes
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device

        self.cp_size = cp_size
        self.cp_rank = cp_rank
        self.cp_interleave = cp_interleave

        self.num_kv_cache_groups = len(self.block_sizes)
        assert len(max_num_blocks_per_group) == self.num_kv_cache_groups
        if slot_mapping_enabled is None:
            slot_mapping_enabled = [True] * self.num_kv_cache_groups
        assert len(slot_mapping_enabled) == self.num_kv_cache_groups
        self._slot_mapping_enabled = slot_mapping_enabled
        if dcp_sharded is None:
            dcp_sharded = [True] * self.num_kv_cache_groups
        assert len(dcp_sharded) == self.num_kv_cache_groups
        self.dcp_sharded = torch.tensor(dcp_sharded, dtype=torch.bool, device=device)
        # Per group, how many tokens below a request's first scheduled position
        # attention can still read; 0 disables it for the group. Under context
        # parallelism a block-table column does not map to a contiguous token
        # range, so the masking in gather_block_tables is disabled.
        if sliding_window_reach is None or cp_size > 1:
            sliding_window_reach = [0] * self.num_kv_cache_groups
        assert len(sliding_window_reach) == self.num_kv_cache_groups
        self._sliding_window_reach = sliding_window_reach
        self.has_sliding_window_groups = any(r > 0 for r in sliding_window_reach)

        # Ring groups (Inkling sconv_tail conv states) keep only the newest
        # row-width logical columns of each request: logical column l lives at
        # column l % width, and num_blocks still counts logical columns. Every
        # reader of such a group (append_block_ids, the gather, the slot
        # mapping and the Inkling2 conv lookup) indexes it modulo the width.
        # The width must hold every column a step can touch (see
        # SlidingWindowSpec.ring_block_table_width). An overrun fails closed:
        # append_block_ids raises before a write clobbers a column a step can
        # still read (when given the request's computed count), and the gather
        # counts SITE_BT_RING_OVERRUN, an always-fatal guard site.
        if ring is None:
            ring = [False] * self.num_kv_cache_groups
        assert len(ring) == self.num_kv_cache_groups
        assert cp_size == 1 or not any(ring), "ring block tables need cp_size 1"
        # The gather's sliding-window mask is what tells it which logical
        # columns a step can read; without a reach it cannot check the ring.
        assert all(
            sliding_window_reach[i] > 0 for i, r in enumerate(ring) if r
        ), "ring block tables need a sliding-window reach"
        self._ring = ring
        self._ring_groups = frozenset(i for i, r in enumerate(ring) if r)
        # (group, req_index) ring rows appended since the last apply.
        self._ring_appended: set[tuple[int, int]] = set()

        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.block_tables: list[StagedWriteTensor] = []
        for max_num_blocks in max_num_blocks_per_group:
            block_table = StagedWriteTensor(
                (self.max_num_reqs, max_num_blocks), dtype=torch.int32, device=device
            )
            self.block_tables.append(block_table)

        self.num_blocks = UvaBackedTensor(
            (self.num_kv_cache_groups, self.max_num_reqs), dtype=torch.int32
        )
        self.fused_writer: FusedStagedWriter | None = None
        if self.num_kv_cache_groups > 1:
            # Only the multi-group path uses the fused writer.
            self.fused_writer = FusedStagedWriter(
                self.device, self.num_kv_cache_groups * self.max_num_reqs
            )

        # Block tables used for model's forward pass.
        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.input_block_tables: list[torch.Tensor] = [
            torch.zeros_like(b.gpu) for b in self.block_tables
        ]
        self._num_dirty_rows = 0
        # per-(group, batch_idx) high-water mark
        # of written columns in input_block_tables so shrinking a row zeroes
        # any stale tail left by a longer request in the same batch slot.
        self._input_row_num_blocks = torch.zeros(
            (self.num_kv_cache_groups, self.max_num_reqs),
            dtype=torch.int32,
            device=device,
        )

        self.slot_mappings = make_slot_mappings(
            self.num_kv_cache_groups, self.max_num_batched_tokens, self.device
        )
        # Every column at or past this
        # bound holds PAD_SLOT_ID in every group row. The buffer starts as zeros
        # (slot 0 is a real slot), so the first step pads the whole width.
        self._slot_pad_hw = self.max_num_batched_tokens

        self.init_block_table_layout_tensors()

    def _make_ptr_tensor(self, x: Iterable[torch.Tensor]) -> torch.Tensor:
        # NOTE(woosuk): Use uint64 instead of int64 to cover all possible addresses.
        return torch.tensor(
            [t.data_ptr() for t in x], dtype=torch.uint64, device=self.device
        )

    def init_block_table_layout_tensors(self) -> None:
        self.block_table_ptrs = self._make_ptr_tensor(
            [b.gpu for b in self.block_tables]
        )
        self.block_table_strides = torch.tensor(
            [b.gpu.stride(0) for b in self.block_tables],
            dtype=torch.int64,
            device=self.device,
        )
        self.block_sizes_tensor = torch.tensor(
            self.block_sizes, dtype=torch.int32, device=self.device
        )
        self.slot_mapping_enabled = torch.tensor(
            self._slot_mapping_enabled, dtype=torch.bool, device=self.device
        )
        self.sliding_window_reach = torch.tensor(
            self._sliding_window_reach, dtype=torch.int32, device=self.device
        )

        self.ring = torch.tensor(self._ring, dtype=torch.bool, device=self.device)
        self.input_block_table_ptrs = self._make_ptr_tensor(self.input_block_tables)

    def append_block_ids(
        self,
        req_index: int,
        new_block_ids: tuple[list[int], ...],
        overwrite: bool,

        num_computed_tokens: int | None = None,
    ) -> None:

        """Stage new block ids for a request row.

        Precondition on ring groups: at most one call per req_index between two
        apply_staged_writes (asserted below). The staged writes of one apply
        run in parallel, and a second call on a ring row could stage columns
        the first call already covers.

        num_computed_tokens is the scheduler's count, which is never below the
        worker's first position, so a hit here is a hit on the GPU too. With it,
        a ring group refuses a write that would overwrite a column the step can
        still read, before apply_staged_writes does it.
        """
        for i in range(self.num_kv_cache_groups):
            # Remember prior row length so a
            # shorter overwrite zeroes any stale tail in the persistent table.
            prev_num_blocks = int(self.num_blocks.np[i, req_index])
            start = prev_num_blocks if not overwrite else 0
            block_ids = new_block_ids[i]
            if self.redirect_writes_to_null_block:
                block_ids = [0] * len(block_ids)
            end = start + len(block_ids)
            row_capacity = self.block_tables[i].gpu.shape[1]

            if i in self._ring_groups:
                assert (i, req_index) not in self._ring_appended, (
                    f"two appends for request {req_index}, ring group {i}, "
                    "before apply_staged_writes"
                )
                if num_computed_tokens is not None:
                    self._check_ring_overrun(i, req_index, end, num_computed_tokens)
                self._ring_appended.add((i, req_index))
                self._stage_ring_write(i, req_index, start, block_ids)
                self.num_blocks.np[i, req_index] = end
                continue
            if end > row_capacity:
                raise RuntimeError(
                    f"Block table write for request {req_index}, group {i} exceeds "
                    f"row capacity ({end} > {row_capacity})"
                )
            # Zero stale persistent tail on shrink.
            if overwrite and end < prev_num_blocks:
                clear_end = min(prev_num_blocks, row_capacity)
                if end < clear_end:
                    block_ids = list(block_ids) + [0] * (clear_end - end)
            self.block_tables[i].stage_write(req_index, start, block_ids)
            self.num_blocks.np[i, req_index] = end


    def _check_ring_overrun(
        self, group: int, req_index: int, end: int, num_computed_tokens: int
    ) -> None:
        """Raise if a write ending at logical column `end` would overwrite a
        column the step can still read.

        The write leaves only the newest `width` logical columns; columns
        [num_null, end) are readable (num_null as in the gather).
        """
        width = self.block_tables[group].gpu.shape[1]
        reach = self._sliding_window_reach[group]
        num_null = (
            max(num_computed_tokens - reach, 0) // self.block_sizes[group]
            if reach > 0
            else 0
        )
        if end - width > num_null:
            raise RuntimeError(
                f"Ring block table overrun for request {req_index}, group "
                f"{group}: logical columns [{num_null}, {end}) are readable "
                f"({end - num_null} > ring width {width})"
            )


    def _stage_ring_write(
        self, group: int, req_index: int, start: int, block_ids: list[int]
    ) -> None:
        """Stage logical columns [start, start + len(block_ids)) of a ring row.

        Column l goes to l % width. The writes of one apply run in parallel, so
        the staged ranges must not overlap: a run of at least `width` columns
        is folded on the host into one whole-row write of its newest `width`
        columns (the older ones would be overwritten anyway); a shorter run is
        at most two disjoint ranges, the second one wrapping to column 0.
        """
        table = self.block_tables[group]
        width = table.gpu.shape[1]
        n = len(block_ids)
        if n == 0:
            return
        end = start + n
        if n >= width:
            newest = list(block_ids[n - width :])
            # newest[k] is logical column end - width + k, at (end + k) % width.
            shift = end % width
            table.stage_write(
                req_index, 0, newest[width - shift :] + newest[: width - shift]
            )
            return
        col = start % width
        first = min(n, width - col)
        table.stage_write(req_index, col, block_ids[:first])
        if first < n:
            table.stage_write(req_index, 0, block_ids[first:])

    def apply_staged_writes(self) -> None:
        self._ring_appended.clear()
        if self.num_kv_cache_groups == 0:
            return
        if self.num_kv_cache_groups == 1:
            # Single group: write directly, skipping the per-write group lookup.
            self.block_tables[0].apply_write()
        elif self.num_kv_cache_groups > 1:
            # Multiple groups: apply all block tables with one fused kernel.
            assert self.fused_writer is not None
            self.fused_writer.apply(
                self.block_tables, self.block_table_ptrs, self.block_table_strides
            )
        self.num_blocks.copy_to_uva()

    def gather_block_tables(
        self,
        idx_mapping: torch.Tensor,
        num_reqs_padded: int,
        out: tuple[torch.Tensor, ...] | None = None,
        out_ptrs: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Gather the batch's block-table rows into the forward-pass tables.

        When num_computed_tokens ([max_num_reqs], indexed like the block tables)
        is given, sliding-window groups get every entry wholly below the window
        of the request's first scheduled token replaced by the null block. Those
        blocks may already have been freed by the sliding-window manager and
        reused, while attention kernels can still load them as part of a KV
        tile that straddles the window start: masked-out NaN in such a tile
        propagates into the output.
        """
        if self.num_kv_cache_groups == 0:
            return ()
        mask_sliding_window = (
            self.has_sliding_window_groups and num_computed_tokens is not None
        )
        if not mask_sliding_window:
            # Unused by the kernel; any int32 tensor satisfies the signature.
            num_computed_tokens = self.sliding_window_reach
        num_reqs = idx_mapping.shape[0]
        num_rows = num_reqs_padded
        # Track high-water written widths on the
        # persistent input_block_tables so shorter rows zero stale tails.
        using_default_out = out is None
        if using_default_out:
            out = tuple(self.input_block_tables)
            out_ptrs = self.input_block_table_ptrs
            num_rows = max(num_rows, self._num_dirty_rows)
            self._num_dirty_rows = num_reqs
        else:
            assert out_ptrs is not None
            assert len(out) == self.num_kv_cache_groups
        # Also clear rows left by a larger batch in the shared buffer.
        _gather_block_tables_kernel[(self.num_kv_cache_groups, num_rows)](
            idx_mapping,
            self.block_table_ptrs,
            out_ptrs,
            self.block_table_strides,
            self.num_blocks.gpu,
            self.num_blocks.gpu.stride(0),
            self._input_row_num_blocks,
            self._input_row_num_blocks.stride(0),
            num_reqs,
            guard_telemetry.counter(
                guard_telemetry.SITE_BT_GATHER, idx_mapping.device
            ),

            guard_telemetry.counter(
                guard_telemetry.SITE_BT_RING_OVERRUN, idx_mapping.device
            ),
            num_computed_tokens,
            self.sliding_window_reach,
            self.block_sizes_tensor,
            self.ring,
            MASK_SLIDING_WINDOW=mask_sliding_window,
            TRACK_INPUT_HW=using_default_out,
            BLOCK_SIZE=1024,  # type: ignore
        )
        return tuple(bt[:num_reqs_padded] for bt in out)

    def get_dummy_block_tables(self, num_reqs: int) -> tuple[torch.Tensor, ...]:
        # NOTE(woosuk): The output may be used for CUDA graph capture.
        # Therefore, this method must return the persistent tensor
        # with the same memory address as that used during the model's forward pass,
        # rather than allocating a new tensor.
        #
        # Zero the rows so dummy runs write mamba state to the reserved null
        # block rather than through the previous real step's (stale) block
        # ids, which may point at blocks since freed and reallocated.
        num_rows = max(num_reqs, self._num_dirty_rows)
        for block_table in self.input_block_tables:
            block_table[:num_rows].zero_()
        # Keep per-row high-water marks aligned
        # with zeroed dummy rows; profiling may populate the returned rows.
        if self.num_kv_cache_groups > 0:
            self._input_row_num_blocks[:, :num_rows].zero_()
            for g, block_table in enumerate(self.input_block_tables):
                self._input_row_num_blocks[g, :num_reqs] = block_table.shape[1]
        # Profiling may populate the returned rows with valid block IDs.
        self._num_dirty_rows = num_reqs
        return tuple(block_table[:num_reqs] for block_table in self.input_block_tables)

    def clear_input_block_tables(self) -> None:
        for block_table in self.input_block_tables:
            block_table.zero_()
        self._num_dirty_rows = 0

        self._input_row_num_blocks.zero_()

    def compute_slot_mappings(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        num_tokens_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.num_kv_cache_groups == 0:
            return (self.slot_mappings if out is None else out)[:, :num_tokens_padded]
        num_reqs = idx_mapping.shape[0]
        num_groups = self.num_kv_cache_groups
        slot_mappings = self.slot_mappings if out is None else out
        # Pad to this step's padded
        # width plus whatever an earlier, wider step left, not the whole
        # max_num_batched_tokens row (4096 columns x every group per decode step
        # at chunk 4096). A caller-owned `out` keeps the full-width pad.
        pad_end = (
            self.slot_pad_end(num_tokens_padded)
            if out is None
            else slot_mappings.shape[1]
        )
        _compute_slot_mappings_kernel[(num_groups, num_reqs + 1)](
            pad_end,
            idx_mapping,
            query_start_loc,
            positions,
            self.block_table_ptrs,
            self.block_table_strides,
            self.num_blocks.gpu.stride(0),
            guard_telemetry.counter(
                guard_telemetry.SITE_SLOT_MAPPING, idx_mapping.device
            ),
            self.block_sizes_tensor,
            self.slot_mapping_enabled,
            self.dcp_sharded,
            self.ring,
            slot_mappings,
            slot_mappings.stride(0),
            self.cp_rank,
            CP_SIZE=self.cp_size,
            CP_INTERLEAVE=self.cp_interleave,
            PAD_ID=PAD_SLOT_ID,
            TRITON_BLOCK_SIZE=1024,  # type: ignore
        )
        return slot_mappings[:, :num_tokens_padded]


    def slot_pad_end(self, num_tokens_padded: int) -> int:
        """Where the pad of a full rewrite of columns [0, num_tokens_padded)
        must end so every column past num_tokens_padded is PAD afterwards: the
        larger of the two widths (an earlier, wider step's tail is cleared once).
        Every group row is rewritten, so the bound drops to num_tokens_padded."""
        width = self.slot_mappings.shape[1]
        n = min(int(num_tokens_padded), width)
        end = max(n, self._slot_pad_hw)
        self._slot_pad_hw = n
        return end

    def slot_pad_end_partial(self, num_tokens_padded: int) -> int:
        """The same bound for a writer that rewrites [0, num_tokens_padded) of
        only some group rows (the DSpark query slots): the bound never drops,
        since the other rows keep what they hold."""
        width = self.slot_mappings.shape[1]
        n = min(int(num_tokens_padded), width)
        end = max(n, self._slot_pad_hw)
        self._slot_pad_hw = end
        return end

    def get_dummy_slot_mappings(self, num_tokens: int) -> torch.Tensor:
        # Fill the entire slot_mappings tensor, not just the first `num_tokens` entries.
        # This is because the padding logic is complex and kernels may access beyond
        # the requested range.
        self.slot_mappings.fill_(PAD_SLOT_ID)
        self._slot_pad_hw = 0
        # NOTE(woosuk): The output may be used for CUDA graph capture.
        # Therefore, this method must return the persistent tensor
        # with the same memory address as that used during the model's forward pass,
        # rather than allocating a new tensor.
        return self.slot_mappings[:, :num_tokens]


@triton.jit(do_not_specialize=["num_reqs"])
def _gather_block_tables_kernel(
    batch_idx_to_req_idx,  # [batch_size]
    src_block_table_ptrs,  # [num_kv_cache_groups]
    dst_block_table_ptrs,  # [num_kv_cache_groups]
    block_table_strides,  # [num_kv_cache_groups]
    num_blocks_ptr,  # [num_kv_cache_groups, max_num_reqs]
    num_blocks_stride,
    input_row_num_blocks_ptr,  # [num_kv_cache_groups, max_num_reqs]
    input_row_num_blocks_stride,
    num_reqs,  # actual number of requests (for padding)
    guard_ctr,  # bounds-guard instrumentation: persistent int64[3]
    ring_guard_ctr,  # SITE_BT_RING_OVERRUN counter
    num_computed_tokens_ptr,  # [max_num_reqs]
    sliding_window_reach_ptr,  # [num_kv_cache_groups]
    block_sizes_ptr,  # [num_kv_cache_groups]
    ring_ptr,  # [num_kv_cache_groups] bool
    MASK_SLIDING_WINDOW: tl.constexpr,
    TRACK_INPUT_HW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # kv cache group id
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)

    stride = tl.load(block_table_strides + group_id)
    max_num_blocks = stride  # stride equals max_num_blocks for this group.
    dst_block_table_ptr = _load_ptr(dst_block_table_ptrs + group_id, tl.int32)
    dst_row_ptr = dst_block_table_ptr + batch_idx * stride

    hw_ptr = (
        input_row_num_blocks_ptr + group_id * input_row_num_blocks_stride + batch_idx
    )

    if batch_idx >= num_reqs:
        # Zero padded rows (bounded by prior
        # high-water mark when tracking persistent input_block_tables).
        if TRACK_INPUT_HW:
            prev_num_blocks = tl.load(hw_ptr)
            clear_end = tl.minimum(
                tl.maximum(prev_num_blocks, 0), max_num_blocks
            ).to(tl.int32)
            for i in tl.range(0, clear_end, BLOCK_SIZE):
                offset = i + tl.arange(0, BLOCK_SIZE)
                tl.store(dst_row_ptr + offset, 0, mask=offset < clear_end)
            tl.store(hw_ptr, 0)
        else:
            # Zero out padded rows.
            for i in tl.range(0, max_num_blocks, BLOCK_SIZE):
                offset = i + tl.arange(0, BLOCK_SIZE)
                tl.store(dst_row_ptr + offset, 0, mask=offset < max_num_blocks)
        return

    req_idx = tl.load(batch_idx_to_req_idx + batch_idx)
    # Bounds-guard instrumentation: req_idx indexes both num_blocks_ptr and the
    # persistent source table, which have max_num_reqs rows. num_blocks_stride
    # IS max_num_reqs, so the bound needs no new argument. Zero the destination
    # row and return, mirroring the padded-row path above.
    if (req_idx < 0) or (req_idx >= num_blocks_stride):
        tl.atomic_add(guard_ctr, 1)
        tl.atomic_max(guard_ctr + 1, (batch_idx).to(tl.int64) + _GUARD_BIAS)
        tl.atomic_max(guard_ctr + 2, (req_idx).to(tl.int64) + _GUARD_BIAS)
        for i in tl.range(0, max_num_blocks, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < max_num_blocks)

        if TRACK_INPUT_HW:
            tl.store(hw_ptr, 0)
        return

    group_num_blocks_ptr = num_blocks_ptr + group_id * num_blocks_stride
    num_blocks = tl.load(group_num_blocks_ptr + req_idx)

    if tl.load(ring_ptr + group_id):
        _gather_ring_row(
            src_block_table_ptrs,
            group_id,
            req_idx,
            batch_idx,
            stride,
            dst_row_ptr,
            num_blocks,
            guard_ctr,
            ring_guard_ctr,
            num_computed_tokens_ptr,
            sliding_window_reach_ptr,
            block_sizes_ptr,
            MASK_SLIDING_WINDOW,
            BLOCK_SIZE,
        )
        # Zero any stale ring tail beyond num_cols.
        ring_cols = tl.minimum(tl.maximum(num_blocks, 0), max_num_blocks).to(tl.int32)
        if TRACK_INPUT_HW:
            prev_num_blocks = tl.load(hw_ptr)
            prev_end = tl.minimum(
                tl.maximum(prev_num_blocks, 0), max_num_blocks
            ).to(tl.int32)
            for i in tl.range(ring_cols, prev_end, BLOCK_SIZE):
                offset = i + tl.arange(0, BLOCK_SIZE)
                tl.store(dst_row_ptr + offset, 0, mask=offset < prev_end)
            tl.store(hw_ptr, ring_cols)
        else:
            for i in tl.range(ring_cols, max_num_blocks, BLOCK_SIZE):
                offset = i + tl.arange(0, BLOCK_SIZE)
                tl.store(dst_row_ptr + offset, 0, mask=offset < max_num_blocks)
        return
    # A row count wider than the table would copy past the end of both rows.
    #
    # Clamp UNCONDITIONALLY and record conditionally. Doing the clamp inside
    # the `if` rebound an int32 name (num_blocks, loaded from num_blocks_ptr)
    # to int64 (max_num_blocks is `stride`, loaded from block_table_strides),
    # and Triton requires a name to keep its type across a branch:
    #   "initial value for `num_blocks` is of type int32[], but the then block
    #    redefines it as int64[]"
    # That killed an early boot in warmup, at the first real gather. The
    # explicit .to(tl.int32) pins the type rather than relying on whatever the
    # operands promote to.
    if (num_blocks < 0) or (num_blocks > max_num_blocks):
        tl.atomic_add(guard_ctr, 1)
        tl.atomic_max(guard_ctr + 1, (batch_idx).to(tl.int64) + _GUARD_BIAS)
        tl.atomic_max(guard_ctr + 2, (num_blocks).to(tl.int64) + _GUARD_BIAS)
    num_blocks = tl.minimum(
        tl.maximum(num_blocks, 0), max_num_blocks
    ).to(tl.int32)

    src_block_table_ptr = _load_ptr(src_block_table_ptrs + group_id, tl.int32)
    src_row_ptr = src_block_table_ptr + req_idx * stride

    # Leading entries no query of this step can attend: null them (see
    # BlockTables.gather_block_tables).
    num_null = 0
    if MASK_SLIDING_WINDOW:
        reach = tl.load(sliding_window_reach_ptr + group_id)
        first_pos = tl.load(num_computed_tokens_ptr + req_idx)
        block_size = tl.load(block_sizes_ptr + group_id)
        num_null = tl.where(
            reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0
        )

    for i in tl.range(0, num_blocks, BLOCK_SIZE):
        offset = i + tl.arange(0, BLOCK_SIZE)
        block_ids = tl.load(
            src_row_ptr + offset,
            mask=(offset >= num_null) & (offset < num_blocks),
            other=0,
        )
        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)

    # Zero stale tail [num_blocks, prev_end)
    # left by an earlier longer request in this batch slot.
    if TRACK_INPUT_HW:
        prev_num_blocks = tl.load(hw_ptr)
        prev_end = tl.minimum(
            tl.maximum(prev_num_blocks, 0), max_num_blocks
        ).to(tl.int32)
        for i in tl.range(num_blocks, prev_end, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < prev_end)
        tl.store(hw_ptr, num_blocks)
    else:
        for i in tl.range(num_blocks, max_num_blocks, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < max_num_blocks)


@triton.jit
def _gather_ring_row(
    src_block_table_ptrs,
    group_id,
    req_idx,
    batch_idx,
    width,  # the row stride, which is the ring width
    dst_row_ptr,
    num_blocks,  # logical columns of the request (may exceed width)
    guard_ctr,
    ring_guard_ctr,  # SITE_BT_RING_OVERRUN: an always-fatal site
    num_computed_tokens_ptr,
    sliding_window_reach_ptr,
    block_sizes_ptr,
    MASK_SLIDING_WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Ring column c holds the newest logical column l < num_blocks with
    # l % width == c. A full-width row holds the same id at column l and the
    # gather nulls it below num_null; ring column c is nulled when its l is.
    if num_blocks < 0:
        tl.atomic_add(guard_ctr, 1)
        tl.atomic_max(guard_ctr + 1, (batch_idx).to(tl.int64) + _GUARD_BIAS)
        tl.atomic_max(guard_ctr + 2, (num_blocks).to(tl.int64) + _GUARD_BIAS)
    logical_end = tl.maximum(num_blocks, 0).to(tl.int64)
    num_cols = tl.minimum(logical_end, width)
    num_null = logical_end * 0
    if MASK_SLIDING_WINDOW:
        reach = tl.load(sliding_window_reach_ptr + group_id)
        first_pos = tl.load(num_computed_tokens_ptr + req_idx)
        block_size = tl.load(block_sizes_ptr + group_id)
        num_null = tl.where(
            reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0
        ).to(tl.int64)
        # Columns [num_null, logical_end) are readable this step: the ring
        # must still hold every one of them.
        if num_null < logical_end - width:
            tl.atomic_add(ring_guard_ctr, 1)
            tl.atomic_max(ring_guard_ctr + 1, (batch_idx).to(tl.int64) + _GUARD_BIAS)
            tl.atomic_max(ring_guard_ctr + 2, logical_end - num_null + _GUARD_BIAS)
    else:
        # No mask, so no way to tell which columns are readable: only a row
        # that never wrapped is known to be intact.
        if logical_end > width:
            tl.atomic_add(ring_guard_ctr, 1)
            tl.atomic_max(ring_guard_ctr + 1, (batch_idx).to(tl.int64) + _GUARD_BIAS)
            tl.atomic_max(ring_guard_ctr + 2, logical_end + _GUARD_BIAS)
    src_row_ptr = (
        _load_ptr(src_block_table_ptrs + group_id, tl.int32) + req_idx * width
    )
    for i in tl.range(0, num_cols, BLOCK_SIZE):
        offset = i + tl.arange(0, BLOCK_SIZE)
        logical = offset + (logical_end - 1 - offset) // width * width
        block_ids = tl.load(
            src_row_ptr + offset,
            mask=(logical >= num_null) & (offset < num_cols),
            other=0,
        )
        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_cols)


@triton.jit
def _compute_slot_mappings_kernel(
    max_num_tokens,
    idx_mapping,  # [num_reqs]
    query_start_loc,  # [num_reqs + 1]
    pos,  # [num_tokens]
    block_table_ptrs,  # [num_kv_cache_groups]
    block_table_strides,  # [num_kv_cache_groups]
    bt_num_rows,  # bounds-guard instrumentation: rows in the persistent block tables
    guard_ctr,  # bounds-guard instrumentation: persistent int64[3]
    block_sizes,  # [num_kv_cache_groups]
    slot_mapping_enabled,  # [num_kv_cache_groups]
    dcp_sharded,  # [num_kv_cache_groups]
    ring_ptr,  # [num_kv_cache_groups] bool
    slot_mappings_ptr,  # [num_kv_cache_groups, max_num_tokens]
    slot_mappings_stride,
    cp_rank,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    # kv cache group id
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)
    slot_mapping_ptr = slot_mappings_ptr + group_id * slot_mappings_stride

    if batch_idx == tl.num_programs(1) - 1:
        # Pad remaining slots to -1. This is needed for CUDA graphs.
        # Start from actual token count (not padded) to cover the gap
        # between actual tokens and padded tokens that can contain stale
        # valid slot IDs from previous chunks during chunked prefill.
        actual_num_tokens = tl.load(query_start_loc + batch_idx)
        for i in range(actual_num_tokens, max_num_tokens, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < max_num_tokens)
        return

    block_table_ptr = _load_ptr(block_table_ptrs + group_id, tl.int32)
    block_table_stride = tl.load(block_table_strides + group_id)
    kv_block_size = tl.load(block_sizes + group_id)
    mapping_enabled = tl.load(slot_mapping_enabled + group_id)
    is_ring = tl.load(ring_ptr + group_id)
    if CP_SIZE != 1:
        sharded = tl.load(dcp_sharded + group_id)

    req_state_idx = tl.load(idx_mapping + batch_idx)
    # idx_mapping == -1 marks a dummy (or CUDA-graph padding) request that owns
    # no blocks: never read its block-table row and emit PAD for its tokens.
    is_real_req = req_state_idx >= 0
    # Bounds-guard instrumentation: req_state_idx indexes the persistent block table
    # before any bound is applied. An invalid row writes PAD_ID for this
    # request rather than reading an arbitrary row. -1 is the dummy/padding
    # sentinel above (handled by is_real_req), so it is not counted as a fault.
    if (req_state_idx < -1) or (req_state_idx >= bt_num_rows):
        tl.atomic_add(guard_ctr, 1)
        tl.atomic_max(guard_ctr + 1, (batch_idx).to(tl.int64) + _GUARD_BIAS)
        tl.atomic_max(guard_ctr + 2, (req_state_idx).to(tl.int64) + _GUARD_BIAS)
        bad_start = tl.load(query_start_loc + batch_idx)
        bad_end = tl.load(query_start_loc + batch_idx + 1)
        for i in range(bad_start, bad_end, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < bad_end)
        return

    start_idx = tl.load(query_start_loc + batch_idx)
    end_idx = tl.load(query_start_loc + batch_idx + 1)
    for i in range(start_idx, end_idx, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        positions = tl.load(pos + offset, mask=offset < end_idx, other=0)

        if CP_SIZE == 1:
            # Common case: Context parallelism is not used.
            local_positions = positions
            is_local = True
        else:
            # Context parallelism is used.
            virtual_block_size = kv_block_size * CP_SIZE
            virtual_block_indices = positions // virtual_block_size
            virtual_block_offsets = positions % virtual_block_size
            is_local = virtual_block_offsets // CP_INTERLEAVE % CP_SIZE == cp_rank
            rounds = virtual_block_offsets // (CP_INTERLEAVE * CP_SIZE)
            remainder = virtual_block_offsets % CP_INTERLEAVE
            local_offsets = rounds * CP_INTERLEAVE + remainder
            local_positions = virtual_block_indices * kv_block_size + local_offsets
            local_positions = tl.where(sharded, local_positions, positions)
            is_local = ~sharded | is_local

        block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)

        if is_ring:  # uniform per program: only ring groups pay for the modulo
            block_indices = block_indices % block_table_stride
        block_offsets = local_positions % kv_block_size
        block_numbers = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + block_indices,
            mask=is_local & is_real_req,
            other=0,
        )
        slot_ids = block_numbers * kv_block_size + block_offsets
        if CP_SIZE != 1:
            slot_ids = tl.where(is_local, slot_ids, PAD_ID)

        slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offset, slot_ids, mask=offset < end_idx)
