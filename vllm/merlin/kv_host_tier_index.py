# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Incremental scheduler indexes for the host-RAM KV tier (INKSWARM24).

All four indexes share one authoritative semantic mutation bus
(``TierIndexHub``) driven synchronously from ``BlockPool``, ``BlockTierState``,
``UnitTable``, ``WriteBack`` and ``SingleTypeKVCacheManager``:

1. **Dirty reach index** (``FreeQueueDirtyTree`` + dense ``_walker_dirty``):
   an order-statistics chunked B-tree over the GPU free queue answering the
   ``dup_first`` reach widening in O(log F) and per-block ``_dirty`` in O(1).
2. **Shared-prefix admission lookup index** (``AdmissionPrefixIndex`` +
   ``SparseGroupLayout``): interned 64-hash prefix chunks, exact GPU/host probe
   cache with reverse group-key invalidation, chunked bitmask / first-miss
   summaries for FA / SW / Mamba finders, and sparse group layouts.
3. **Lane-1 eligibility bitmap** (``Lane1BitmapIndex``): per-request FA
   chunked 64-bit bitmaps with reverse physical-block subscriptions and capped
   single-pass extraction. No observational ``plan_cost`` counter participates.
4. **Committed-row subtotals** (``CommittedRowsIndex``): incremental per-unit
   host-row and pending-GPU-row multiplicity counters summed over active units.

Each index preserves exact reference semantics (same victims, same order, same
counters). Under ``MERLIN_KV_TIER_STEPCOST_PARITY=1``, every decision
cross-checks against its full-scan reference and raises ``AssertionError`` on
any divergence.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, cast

from vllm.utils.gc_utils import gc_untrack
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_group_id,
    make_block_hash_with_group_id,
)

if TYPE_CHECKING:
    from vllm.merlin.kv_host_tier_copyq import CopyQueue
    from vllm.merlin.kv_host_tier_units import RestoreUnit, UnitTable
    from vllm.merlin.kv_host_tier_writeback import WriteBack
    from vllm.merlin.kv_tier_lookup import PrefixHitPlan, PrefixSource
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
    from vllm.v1.core.kv_tier_state import BlockTierState


# ---------------------------------------------------------------------------
# Sparse group layout for PrefixHitPlan.groups
# ---------------------------------------------------------------------------


class SparseGroupLayout:
    """Immutable sequence of ``PrefixSource | None`` storing only present slots.

    Eliminates O(prefix_len) dense null padding for sliding-window and
    recurrent/Mamba groups while supporting ``len``, indexing, slicing,
    iteration and equality with plain tuples.
    """

    __slots__ = ("_len", "items", "sources", "has_host", "_by_idx")

    def __init__(
        self,
        length: int,
        items: tuple[tuple[int, Any], ...],
        has_host: bool | None = None,
    ) -> None:
        self._len = length
        self.items = items
        self.sources = tuple(s for _, s in items)
        if has_host is None:
            from vllm.merlin.kv_tier_lookup import Tier

            has_host = any(s.tier is Tier.HOST for s in self.sources)
        self.has_host = has_host
        self._by_idx: dict[int, Any] | None = None

    def _map(self) -> dict[int, Any]:
        m = self._by_idx
        if m is None:
            m = self._by_idx = dict(self.items)
        return m

    def __len__(self) -> int:
        return self._len

    def __bool__(self) -> bool:
        return self._len > 0

    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._len)
            m = self._map()
            return tuple(m.get(i) for i in range(start, stop, step))
        if idx < 0:
            idx += self._len
        if idx < 0 or idx >= self._len:
            raise IndexError("SparseGroupLayout index out of range")
        return self._map().get(idx)

    def __iter__(self) -> Iterator[Any]:
        pos = 0
        for idx, src in self.items:
            while pos < idx:
                yield None
                pos += 1
            yield src
            pos = idx + 1
        while pos < self._len:
            yield None
            pos += 1

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SparseGroupLayout):
            return self._len == other._len and self.items == other.items
        if isinstance(other, tuple):
            if self._len != len(other):
                return False
            m = self._map()
            for i, val in enumerate(other):
                if m.get(i) != val:
                    return False
            return True
        return NotImplemented

    def __repr__(self) -> str:
        return f"SparseGroupLayout(len={self._len}, present={len(self.items)})"


# ---------------------------------------------------------------------------
# Priority 1: Chunked order-statistics B-tree over the GPU free queue
# ---------------------------------------------------------------------------

_LEAF_TARGET = 128
_LEAF_MAX = 256
_LEAF_MIN = 32
_INT_MAX = 64
_INT_MIN = 8


class _Leaf:
    __slots__ = ("ids", "dirty", "parent")
    is_leaf = True

    def __init__(
        self, ids: list[int], dirty: int, parent: _Internal | None
    ) -> None:
        self.ids = ids
        self.dirty = dirty
        self.parent = parent

    @property
    def size(self) -> int:
        return len(self.ids)


class _Internal:
    __slots__ = ("children", "size", "dirty", "parent")
    is_leaf = False

    def __init__(
        self,
        children: list[_Leaf | _Internal],
        size: int,
        dirty: int,
        parent: _Internal | None,
    ) -> None:
        self.children = children
        self.size = size
        self.dirty = dirty
        self.parent = parent


class FreeQueueDirtyTree:
    """Order-statistics B-tree mirroring ``FreeKVCacheBlockQueue`` order.

    Invariant (holds at every instant, even before lazy dirty flushes):
    in-order traversal equals the linked list exactly, ``_leaf_of[bid]``
    points to the leaf containing ``bid`` (or None if not queued), and every
    node's ``dirty`` equals ``sum(walker_dirty[bid])`` over its descendants.
    """

    def __init__(self, num_blocks: int, walker_dirty: bytearray) -> None:
        self._walker_dirty = walker_dirty
        self._leaf_of: list[_Leaf | None] = [None] * num_blocks
        self._root: _Leaf | _Internal = _Leaf([], 0, None)

    @property
    def total_size(self) -> int:
        return self._root.size

    @property
    def total_dirty(self) -> int:
        return self._root.dirty

    def rebuild_from_queue(self, queue: FreeKVCacheBlockQueue) -> None:
        leaf_of = self._leaf_of
        for i in range(len(leaf_of)):
            leaf_of[i] = None
        wd = self._walker_dirty
        ids: list[int] = []
        cur = queue.fake_free_list_head.next_free_block
        tail = queue.fake_free_list_tail
        while cur is not None and cur is not tail:
            ids.append(cur.block_id)
            cur = cur.next_free_block
        if not ids:
            self._root = _Leaf([], 0, None)
            return
        leaves: list[_Leaf | _Internal] = []
        for off in range(0, len(ids), _LEAF_TARGET):
            chunk = ids[off : off + _LEAF_TARGET]
            d = 0
            leaf = _Leaf(chunk, 0, None)
            for bid in chunk:
                leaf_of[bid] = leaf
                d += wd[bid]
            leaf.dirty = d
            leaves.append(leaf)
        nodes: list[_Leaf | _Internal] = leaves
        step = _INT_MAX // 2
        while len(nodes) > 1:
            nxt: list[_Leaf | _Internal] = []
            for off in range(0, len(nodes), step):
                ch = nodes[off : off + step]
                sz = 0
                dr = 0
                parent = _Internal(ch, 0, 0, None)
                for c in ch:
                    c.parent = parent
                    sz += c.size
                    dr += c.dirty
                parent.size = sz
                parent.dirty = dr
                nxt.append(parent)
            nodes = nxt
        self._root = nodes[0]

    def set_dirty(self, bid: int, new_val: int) -> None:
        """Adjust subtree dirty counts after ``_walker_dirty[bid]`` flipped."""
        leaf = self._leaf_of[bid]
        if leaf is None:
            return
        delta = 1 if new_val else -1
        leaf.dirty += delta
        p = leaf.parent
        while p is not None:
            p.dirty += delta
            p = p.parent

    def reach(self, base: int, credits: int) -> int:
        """Exact closed-form ``dup_first`` widening reach for ``base > 0, credits > 0``."""
        if base <= 0 or credits <= 0:
            return base
        root = self._root
        total_dirty = root.dirty
        total_clean = root.size - total_dirty
        if total_clean >= base:
            p = self._select_clean(base)
            cap = base + credits
            return cap if cap < p else p
        return base + (credits if credits < total_dirty else total_dirty)

    def _select_clean(self, target: int) -> int:
        """1-based queue position of the ``target``-th clean block."""
        node: _Leaf | _Internal = self._root
        pos = 0
        rem = target
        while not node.is_leaf:
            inode = cast(_Internal, node)
            for c in inode.children:
                cc = c.size - c.dirty
                if rem <= cc:
                    node = c
                    break
                rem -= cc
                pos += c.size
        leaf = cast(_Leaf, node)
        wd = self._walker_dirty
        for bid in leaf.ids:
            pos += 1
            if not wd[bid]:
                rem -= 1
                if rem == 0:
                    return pos
        raise AssertionError("FreeQueueDirtyTree._select_clean fell off leaf")

    def first_dirty_pos(self, limit: int | None = None) -> int | None:
        """0-based queue position of the first dirty block in ``[0, limit)``
        (or the whole queue when ``limit is None``), or ``None`` if none
        exists. Runs in O(log F)."""
        root = self._root
        if root.dirty == 0 or (limit is not None and limit <= 0):
            return None
        node: _Leaf | _Internal = root
        pos = 0
        while not node.is_leaf:
            inode = cast(_Internal, node)
            for c in inode.children:
                if limit is not None and pos >= limit:
                    return None
                if c.dirty > 0:
                    node = c
                    break
                pos += c.size
            else:
                return None
        leaf = cast(_Leaf, node)
        wd = self._walker_dirty
        ids = leaf.ids
        end = len(ids) if limit is None else min(len(ids), limit - pos)
        for i in range(end):
            if wd[ids[i]]:
                return pos + i
        return None

    def iter_dirty_in_prefix(self, limit: int) -> Iterator[int]:
        """Yield ``block_id`` of every dirty block at 0-based queue position
        in ``[0, limit)``, in exact free-queue order, skipping clean subtrees
        in O(log F + k)."""
        if limit <= 0 or self._root.dirty == 0:
            return
        wd = self._walker_dirty
        stack: list[tuple[_Leaf | _Internal, int]] = [(self._root, 0)]
        while stack:
            node, base = stack.pop()
            if base >= limit or node.dirty == 0:
                continue
            if node.is_leaf:
                ids = cast(_Leaf, node).ids
                end = limit - base
                if end >= len(ids):
                    for bid in ids:
                        if wd[bid]:
                            yield bid
                else:
                    for i in range(end):
                        bid = ids[i]
                        if wd[bid]:
                            yield bid
            else:
                children = cast(_Internal, node).children
                off = base
                to_push: list[tuple[_Leaf | _Internal, int]] = []
                for c in children:
                    if off >= limit:
                        break
                    if c.dirty > 0:
                        to_push.append((c, off))
                    off += c.size
                for item in reversed(to_push):
                    stack.append(item)

    def iter_dirty_positions_in_prefix(
        self, limit: int, start: int = 0
    ) -> Iterator[tuple[int, int]]:
        """Yield ``(pos, block_id)`` of every dirty block with
        ``start <= pos < limit`` in exact free-queue order, skipping clean
        and out-of-range subtrees in O(log F + k)."""
        if start < 0:
            start = 0
        if limit <= start or self._root.dirty == 0 or start >= self._root.size:
            return
        wd = self._walker_dirty
        stack: list[tuple[_Leaf | _Internal, int]] = [(self._root, 0)]
        while stack:
            node, base = stack.pop()
            if base >= limit or node.dirty == 0:
                continue
            end_pos = base + node.size
            if end_pos <= start:
                continue
            if node.is_leaf:
                ids = cast(_Leaf, node).ids
                lo = start - base if start > base else 0
                hi = limit - base if limit < end_pos else len(ids)
                for i in range(lo, hi):
                    bid = ids[i]
                    if wd[bid]:
                        yield base + i, bid
            else:
                children = cast(_Internal, node).children
                off = base
                to_push: list[tuple[_Leaf | _Internal, int]] = []
                for c in children:
                    if off >= limit:
                        break
                    c_end = off + c.size
                    if c_end > start and c.dirty > 0:
                        to_push.append((c, off))
                    off = c_end
                for item in reversed(to_push):
                    stack.append(item)

    def _leaf_offset(self, leaf: _Leaf) -> int:
        """0-based starting queue position of ``leaf``."""
        pos = 0
        node: _Leaf | _Internal = leaf
        parent = node.parent
        while parent is not None:
            for c in parent.children:
                if c is node:
                    break
                pos += c.size
            node = parent
            parent = node.parent
        return pos

    def prefix_limit_excluding(self, n: int, exclude: Collection[int]) -> int:
        """Return ``L`` such that ``[0, L)`` contains exactly ``n`` queue
        entries not in ``exclude`` (or ``total_size`` if fewer than ``n``
        non-excluded entries exist)."""
        if n <= 0:
            return 0
        total = self._root.size
        if not exclude:
            return n if n < total else total
        leaf_of = self._leaf_of
        n_blocks = len(leaf_of)
        by_leaf: dict[_Leaf, list[int]] = {}
        for bid in exclude:
            if 0 <= bid < n_blocks:
                lf = leaf_of[bid]
                if lf is not None:
                    by_leaf.setdefault(lf, []).append(bid)
        if not by_leaf:
            return n if n < total else total
        excl_positions: list[int] = []
        for lf, bids in by_leaf.items():
            base = self._leaf_offset(lf)
            if len(bids) == 1:
                excl_positions.append(base + lf.ids.index(bids[0]))
            else:
                bset = set(bids)
                for i, bid in enumerate(lf.ids):
                    if bid in bset:
                        excl_positions.append(base + i)
        excl_positions.sort()
        limit = n
        for p in excl_positions:
            if p < limit:
                limit += 1
            else:
                break
        return limit if limit < total else total

    # -- internal tree helpers ------------------------------------------------
    def _first_leaf(self) -> _Leaf:
        node: _Leaf | _Internal = self._root
        while not node.is_leaf:
            node = cast(_Internal, node).children[0]
        return cast(_Leaf, node)

    def _last_leaf(self) -> _Leaf:
        node: _Leaf | _Internal = self._root
        while not node.is_leaf:
            node = cast(_Internal, node).children[-1]
        return cast(_Leaf, node)

    @staticmethod
    def _propagate(p: _Internal | None, d_size: int, d_dirty: int) -> None:
        while p is not None:
            p.size += d_size
            p.dirty += d_dirty
            p = p.parent

    def _make_leaves(self, new_ids: list[int]) -> list[_Leaf]:
        wd = self._walker_dirty
        leaf_of = self._leaf_of
        out: list[_Leaf] = []
        for off in range(0, len(new_ids), _LEAF_TARGET):
            chunk = new_ids[off : off + _LEAF_TARGET]
            leaf = _Leaf(chunk, 0, None)
            d = 0
            for bid in chunk:
                leaf_of[bid] = leaf
                d += wd[bid]
            leaf.dirty = d
            out.append(leaf)
        return out

    def _split_internal(self, node: _Internal) -> None:
        """Split an overfull internal node (total size/dirty of parent unchanged)."""
        step = _INT_MAX // 2
        while len(node.children) > _INT_MAX:
            all_ch = node.children
            first_ch = all_ch[:step]
            node.children = first_ch
            sz = 0
            dr = 0
            for c in first_ch:
                sz += c.size
                dr += c.dirty
            node.size = sz
            node.dirty = dr
            siblings: list[_Internal] = []
            for off in range(step, len(all_ch), step):
                ch = all_ch[off : off + step]
                sib = _Internal(ch, 0, 0, node.parent)
                ssz = 0
                sdr = 0
                for c in ch:
                    c.parent = sib
                    ssz += c.size
                    sdr += c.dirty
                sib.size = ssz
                sib.dirty = sdr
                siblings.append(sib)
            parent = node.parent
            if parent is None:
                kids: list[_Leaf | _Internal] = [node, *siblings]
                tot_sz = sum(k.size for k in kids)
                tot_dr = sum(k.dirty for k in kids)
                new_root = _Internal(kids, tot_sz, tot_dr, None)
                for k in kids:
                    k.parent = new_root
                self._root = new_root
                node = new_root
            else:
                idx = parent.children.index(node)
                parent.children[idx + 1 : idx + 1] = siblings
                node = parent

    def _splice_siblings(
        self,
        anchor: _Leaf,
        extra: list[_Leaf],
        *,
        after: bool,
        add_totals: bool,
    ) -> None:
        """Insert ``extra`` leaves adjacent to ``anchor``."""
        if not extra:
            return
        parent = anchor.parent
        if parent is None:
            kids: list[_Leaf | _Internal] = (
                [anchor, *extra] if after else [*extra, anchor]
            )
            tot_sz = sum(k.size for k in kids)
            tot_dr = sum(k.dirty for k in kids)
            root = _Internal(kids, tot_sz, tot_dr, None)
            for k in kids:
                k.parent = root
            self._root = root
            if len(root.children) > _INT_MAX:
                self._split_internal(root)
            return
        if add_totals:
            d_sz = sum(l.size for l in extra)
            d_dr = sum(l.dirty for l in extra)
            self._propagate(parent, d_sz, d_dr)
        for l in extra:
            l.parent = parent
        idx = parent.children.index(anchor)
        pos = idx + 1 if after else idx
        parent.children[pos:pos] = extra
        if len(parent.children) > _INT_MAX:
            self._split_internal(parent)

    def _split_leaf(self, leaf: _Leaf) -> None:
        """Split an overfull leaf whose totals were already propagated."""
        ids = leaf.ids
        wd = self._walker_dirty
        leaf_of = self._leaf_of
        first = ids[:_LEAF_TARGET]
        leaf.ids = first
        d0 = 0
        for bid in first:
            leaf_of[bid] = leaf
            d0 += wd[bid]
        leaf.dirty = d0
        extra = self._make_leaves(ids[_LEAF_TARGET:])
        self._splice_siblings(leaf, extra, after=True, add_totals=False)

    def _unlink_node(self, node: _Leaf | _Internal) -> None:
        """Remove an empty node (size == 0, dirty == 0 already propagated)."""
        parent = node.parent
        if parent is None:
            if not node.is_leaf:
                self._root = _Leaf([], 0, None)
            return
        parent.children.remove(node)
        node.parent = None
        if not parent.children:
            self._unlink_node(parent)
        elif parent is self._root and len(parent.children) == 1:
            only = parent.children[0]
            only.parent = None
            self._root = only
        elif len(parent.children) < _INT_MIN:
            self._maybe_merge_internal(parent)

    def _maybe_merge_leaf(self, leaf: _Leaf) -> None:
        parent = leaf.parent
        if parent is None:
            return
        ch = parent.children
        idx = ch.index(leaf)
        leaf_of = self._leaf_of
        if idx + 1 < len(ch):
            right = cast(_Leaf, ch[idx + 1])
            if len(leaf.ids) + len(right.ids) <= _LEAF_MAX:
                for bid in right.ids:
                    leaf_of[bid] = leaf
                leaf.ids.extend(right.ids)
                leaf.dirty += right.dirty
                del ch[idx + 1]
                right.parent = None
                self._post_child_drop(parent)
                return
        if idx > 0:
            left = cast(_Leaf, ch[idx - 1])
            if len(left.ids) + len(leaf.ids) <= _LEAF_MAX:
                for bid in leaf.ids:
                    leaf_of[bid] = left
                left.ids.extend(leaf.ids)
                left.dirty += leaf.dirty
                del ch[idx]
                leaf.parent = None
                self._post_child_drop(parent)

    def _maybe_merge_internal(self, node: _Internal) -> None:
        parent = node.parent
        if parent is None:
            return
        ch = parent.children
        idx = ch.index(node)
        if idx + 1 < len(ch):
            right = cast(_Internal, ch[idx + 1])
            if len(node.children) + len(right.children) <= _INT_MAX:
                for c in right.children:
                    c.parent = node
                node.children.extend(right.children)
                node.size += right.size
                node.dirty += right.dirty
                del ch[idx + 1]
                right.parent = None
                self._post_child_drop(parent)
                return
        if idx > 0:
            left = cast(_Internal, ch[idx - 1])
            if len(left.children) + len(node.children) <= _INT_MAX:
                for c in node.children:
                    c.parent = left
                left.children.extend(node.children)
                left.size += node.size
                left.dirty += node.dirty
                del ch[idx]
                node.parent = None
                self._post_child_drop(parent)

    def _post_child_drop(self, parent: _Internal) -> None:
        if parent is self._root and len(parent.children) == 1:
            only = parent.children[0]
            only.parent = None
            self._root = only
        elif len(parent.children) < _INT_MIN:
            self._maybe_merge_internal(parent)

    # -- FreeKVCacheBlockQueue splice hooks -----------------------------------
    def on_popleft(self, block: KVCacheBlock) -> None:
        bid = block.block_id
        leaf = self._leaf_of[bid]
        if leaf is None:
            return
        self._leaf_of[bid] = None
        if leaf.ids and leaf.ids[0] == bid:
            del leaf.ids[0]
        else:
            leaf.ids.remove(bid)
        d = self._walker_dirty[bid]
        leaf.dirty -= d
        self._propagate(leaf.parent, -1, -d)
        if not leaf.ids:
            self._unlink_node(leaf)
        elif len(leaf.ids) < _LEAF_MIN:
            self._maybe_merge_leaf(leaf)

    def on_popleft_n(self, blocks: Sequence[KVCacheBlock]) -> None:
        rem = len(blocks)
        if rem == 0:
            return
        if rem == 1:
            self.on_popleft(blocks[0])
            return
        leaf_of = self._leaf_of
        wd = self._walker_dirty
        while rem > 0:
            leaf = self._first_leaf()
            n = len(leaf.ids)
            if n == 0:
                break
            if rem >= n:
                d = leaf.dirty
                for bid in leaf.ids:
                    leaf_of[bid] = None
                leaf.ids.clear()
                leaf.dirty = 0
                self._propagate(leaf.parent, -n, -d)
                self._unlink_node(leaf)
                rem -= n
            else:
                d = 0
                for i in range(rem):
                    bid = leaf.ids[i]
                    leaf_of[bid] = None
                    d += wd[bid]
                del leaf.ids[:rem]
                leaf.dirty -= d
                self._propagate(leaf.parent, -rem, -d)
                if len(leaf.ids) < _LEAF_MIN:
                    self._maybe_merge_leaf(leaf)
                rem = 0

    def on_remove(self, block: KVCacheBlock) -> None:
        bid = block.block_id
        leaf = self._leaf_of[bid]
        if leaf is None:
            return
        self._leaf_of[bid] = None
        leaf.ids.remove(bid)
        d = self._walker_dirty[bid]
        leaf.dirty -= d
        self._propagate(leaf.parent, -1, -d)
        if not leaf.ids:
            self._unlink_node(leaf)
        elif len(leaf.ids) < _LEAF_MIN:
            self._maybe_merge_leaf(leaf)

    def on_append(self, block: KVCacheBlock) -> None:
        bid = block.block_id
        leaf = self._last_leaf()
        d = self._walker_dirty[bid]
        leaf.ids.append(bid)
        self._leaf_of[bid] = leaf
        leaf.dirty += d
        self._propagate(leaf.parent, 1, d)
        if len(leaf.ids) > _LEAF_MAX:
            self._split_leaf(leaf)

    def on_append_n(self, blocks: Sequence[KVCacheBlock]) -> None:
        if not blocks:
            return
        new_ids = [b.block_id for b in blocks]
        leaf = self._last_leaf()
        wd = self._walker_dirty
        leaf_of = self._leaf_of
        if len(leaf.ids) + len(new_ids) <= _LEAF_MAX:
            d = 0
            for bid in new_ids:
                leaf_of[bid] = leaf
                d += wd[bid]
            leaf.ids.extend(new_ids)
            leaf.dirty += d
            self._propagate(leaf.parent, len(new_ids), d)
            return
        if not leaf.ids:
            first = new_ids[:_LEAF_TARGET]
            d0 = 0
            for bid in first:
                leaf_of[bid] = leaf
                d0 += wd[bid]
            leaf.ids = first
            leaf.dirty = d0
            self._propagate(leaf.parent, len(first), d0)
            extra = self._make_leaves(new_ids[_LEAF_TARGET:])
            self._splice_siblings(leaf, extra, after=True, add_totals=True)
        else:
            extra = self._make_leaves(new_ids)
            self._splice_siblings(leaf, extra, after=True, add_totals=True)

    def on_prepend_n(self, blocks: Sequence[KVCacheBlock]) -> None:
        if not blocks:
            return
        new_ids = [b.block_id for b in blocks]
        leaf = self._first_leaf()
        wd = self._walker_dirty
        leaf_of = self._leaf_of
        if len(leaf.ids) + len(new_ids) <= _LEAF_MAX:
            d = 0
            for bid in new_ids:
                leaf_of[bid] = leaf
                d += wd[bid]
            leaf.ids[0:0] = new_ids
            leaf.dirty += d
            self._propagate(leaf.parent, len(new_ids), d)
            return
        if not leaf.ids:
            first = new_ids[:_LEAF_TARGET]
            d0 = 0
            for bid in first:
                leaf_of[bid] = leaf
                d0 += wd[bid]
            leaf.ids = first
            leaf.dirty = d0
            self._propagate(leaf.parent, len(first), d0)
            extra = self._make_leaves(new_ids[_LEAF_TARGET:])
            self._splice_siblings(leaf, extra, after=True, add_totals=True)
        else:
            extra = self._make_leaves(new_ids)
            self._splice_siblings(leaf, extra, after=False, add_totals=True)

    def on_insert_before(
        self, target: KVCacheBlock | None, blocks: Sequence[KVCacheBlock]
    ) -> None:
        if not blocks:
            return
        if target is None:
            self.on_append_n(blocks)
            return
        tbid = target.block_id
        leaf = self._leaf_of[tbid]
        if leaf is None:
            self.on_append_n(blocks)
            return
        idx = leaf.ids.index(tbid)
        new_ids = [b.block_id for b in blocks]
        wd = self._walker_dirty
        leaf_of = self._leaf_of
        d = 0
        for bid in new_ids:
            leaf_of[bid] = leaf
            d += wd[bid]
        leaf.ids[idx:idx] = new_ids
        leaf.dirty += d
        self._propagate(leaf.parent, len(new_ids), d)
        if len(leaf.ids) > _LEAF_MAX:
            self._split_leaf(leaf)

    # -- parity verification --------------------------------------------------
    def verify(self, queue: FreeKVCacheBlockQueue) -> None:
        """Assert exact structural and aggregate parity with ``queue``."""
        wd = self._walker_dirty
        leaf_of = self._leaf_of
        order: list[int] = []

        def walk(node: _Leaf | _Internal, parent: _Internal | None) -> tuple[int, int]:
            if node.parent is not parent:
                raise AssertionError("FreeQueueDirtyTree parent mismatch")
            if node.is_leaf:
                leaf = cast(_Leaf, node)
                d = 0
                for bid in leaf.ids:
                    if leaf_of[bid] is not leaf:
                        raise AssertionError(f"FreeQueueDirtyTree handle mismatch {bid}")
                    d += wd[bid]
                    order.append(bid)
                if leaf.dirty != d:
                    raise AssertionError(
                        f"FreeQueueDirtyTree leaf dirty {leaf.dirty} != {d}"
                    )
                return len(leaf.ids), d
            inode = cast(_Internal, node)
            sz = 0
            dr = 0
            for c in inode.children:
                csz, cdr = walk(c, inode)
                sz += csz
                dr += cdr
            if inode.size != sz or inode.dirty != dr:
                raise AssertionError(
                    f"FreeQueueDirtyTree internal ({inode.size},{inode.dirty}) != ({sz},{dr})"
                )
            return sz, dr

        tot_sz, _ = walk(self._root, None)
        want = [b.block_id for b in queue.get_all_free_blocks()]
        if order != want:
            raise AssertionError(
                f"FreeQueueDirtyTree order diverged: len {len(order)} vs {len(want)}"
            )
        present = sum(1 for x in leaf_of if x is not None)
        if present != tot_sz:
            raise AssertionError(
                f"FreeQueueDirtyTree handle count {present} != {tot_sz}"
            )


# ---------------------------------------------------------------------------
# Priority 2: Shared-prefix admission lookup index
# ---------------------------------------------------------------------------

_PREFIX_CHUNK = 64
_MAX_EXACT_RECORDS = 131072
_MAX_PREFIX_CHUNKS = 8192


class _ExactRec:
    __slots__ = ("gpu_src", "gpu_blocked", "host_src", "host_probed", "host_blocked")

    def __init__(
        self,
        gpu_src: PrefixSource | None,
        gpu_blocked: bool,
        host_src: PrefixSource | None = None,
        host_probed: bool = False,
        host_blocked: bool = False,
    ) -> None:
        self.gpu_src = gpu_src
        self.gpu_blocked = gpu_blocked
        self.host_src = host_src
        self.host_probed = host_probed
        self.host_blocked = host_blocked


class _FASummary:
    __slots__ = ("sources", "first_miss", "first_blocked", "gkeys")

    def __init__(
        self,
        sources: list[Any],
        first_miss: int,
        first_blocked: int,
        gkeys: list[BlockHashWithGroupId],
    ) -> None:
        self.sources = sources
        self.first_miss = first_miss
        self.first_blocked = first_blocked
        self.gkeys = gkeys


class _MaskSummary:
    __slots__ = ("hit_mask", "blocked_mask", "probed_mask", "sources")

    def __init__(self) -> None:
        self.hit_mask = 0
        self.blocked_mask = 0
        self.probed_mask = 0
        self.sources: dict[int, Any] = {}


class _PrefixChunk:
    __slots__ = (
        "cid",
        "parent",
        "offset",
        "hashes",
        "children",
        "fa_sums",
        "mask_sums",
    )

    def __init__(
        self,
        cid: int,
        parent: _PrefixChunk | None,
        offset: int,
        hashes: tuple[BlockHash, ...],
    ) -> None:
        self.cid = cid
        self.parent = parent
        self.offset = offset
        self.hashes = hashes
        self.children: dict[tuple[BlockHash, ...], _PrefixChunk] = {}
        # (gid, use_staged, need_host) -> _FASummary
        self.fa_sums: dict[tuple[int, bool, bool], _FASummary] = {}
        # (gid, use_staged, need_host) -> _MaskSummary
        self.mask_sums: dict[tuple[int, bool, bool], _MaskSummary] = {}


class _IndexedView:
    """Drop-in ``_UnionView`` backed by ``AdmissionPrefixIndex`` exact probes."""

    def __init__(
        self,
        index: AdmissionPrefixIndex,
        coordinator: KVCacheCoordinator,
        host_pool: BlockPool | None,
        hashes: tuple[BlockHash, ...],
        version: Any,
        use_staged: bool,
        union: _IndexedView | None = None,
    ) -> None:
        from vllm.merlin.kv_tier_lookup import _NULL

        self.null_block = _NULL
        self.index = index
        self.coordinator = coordinator
        self.host_pool = host_pool
        self.hashes = hashes
        self.hash_block_size = coordinator.block_pool.hash_block_size
        self.version = version
        self.use_staged = use_staged
        self._indices: dict[BlockHash, int] | None = None
        self.used: list[PrefixSource] = []
        self.blocked = False
        self.bound: int | None = None
        self.union = union
        self.need_host = host_pool is not None

    @property
    def indices(self) -> dict[BlockHash, int]:
        ind = self._indices
        if ind is None:
            ind = self._indices = {key: i for i, key in enumerate(self.hashes)}
        return ind

    def _exact(self, gid: int, idx: int) -> PrefixSource | None:
        src, blk = self.index.get_exact(
            gid,
            idx,
            self.hashes[idx],
            self.coordinator.single_type_managers[gid],
            need_host=self.need_host,
            use_staged=self.use_staged,
            version=self.version,
        )
        if blk:
            self.blocked = True
        return src

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[PrefixSource] | None:
        from vllm.merlin.kv_tier_lookup import Tier
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )

        index = self.indices[block_hash]
        result = []
        for gid in kv_cache_group_ids:
            source = self._exact(gid, index)
            manager = self.coordinator.single_type_managers[gid]
            if isinstance(manager, FullAttentionManager) and (
                source is None or source.tier is Tier.HOST
            ):
                size = manager.block_size
                end = (index + 1) * self.hash_block_size
                top = min(
                    ((end - 1) // size + 1) * size // self.hash_block_size,
                    len(self.hashes),
                )
                for later in range(top - 1, index, -1):
                    later_source = self._exact(gid, later)
                    if later_source is not None:
                        if source is None or later_source.tier is Tier.GPU:
                            source = later_source
                        if source.tier is Tier.GPU:
                            break
            if (
                isinstance(manager, SlidingWindowManager)
                and source is not None
                and source.tier is Tier.HOST
                and self.bound is not None
            ):
                size = manager.block_size
                page_start = index * self.hash_block_size // size * size
                lowest = max(
                    page_start // self.hash_block_size,
                    -(-self.bound // self.hash_block_size) - 1,
                )
                for earlier in range(index - 1, lowest - 1, -1):
                    gpu, gblk = self.index.get_exact(
                        gid,
                        earlier,
                        self.hashes[earlier],
                        manager,
                        need_host=False,
                        use_staged=self.use_staged,
                        version=self.version,
                    )
                    if gblk:
                        self.blocked = True
                    if gpu is not None and gpu.tier is Tier.GPU:
                        source = gpu
                        break
            if source is None:
                return None
            result.append(source)
        self.used.extend(result)
        return result


class AdmissionPrefixIndex:
    """Shared prefix chunks, exact-probe cache and per-group search summaries."""

    def __init__(
        self,
        gpu_pool: BlockPool,
        host_pool: BlockPool | None,
        tier: BlockTierState,
        units: UnitTable | None,
    ) -> None:
        self.gpu_pool = gpu_pool
        self.host_pool = host_pool
        self.tier = tier
        self.units = units
        self._epoch = -1
        self._next_cid = 1
        # Root chunks keyed by first chunk hash tuple.
        self._roots: dict[tuple[BlockHash, ...], _PrefixChunk] = {}
        self._num_chunks = 0
        # Exact-probe caches split by use_staged.
        self._exact_staged: dict[tuple[BlockHashWithGroupId, int], _ExactRec] = {}
        self._exact_raw: dict[tuple[BlockHashWithGroupId, int], _ExactRec] = {}
        # Reverse index: group_key -> list of (use_staged, idx) in exact cache.
        self._rec_by_gkey: dict[BlockHashWithGroupId, list[tuple[bool, int]]] = {}
        # Reverse index: group_key -> list of (chunk, skey) for _FASummary.
        self._fa_by_gkey: dict[
            BlockHashWithGroupId, list[tuple[_PrefixChunk, tuple[int, bool, bool]]]
        ] = {}
        # Reverse index: group_key -> list of (chunk, skey, bit_j) for _MaskSummary.
        self._mask_by_gkey: dict[
            BlockHashWithGroupId,
            list[tuple[_PrefixChunk, tuple[int, bool, bool], int]],
        ] = {}
        # Tracked per-manager same-step exclusion sets.
        self._tracked_pub: dict[int, set[int]] = {}
        self._tracked_cached: dict[int, set[Any]] = {}
        # Observational counters (never affect correctness).
        self.exact_hits = 0
        self.exact_misses = 0
        self.chunk_skips = 0

    def clear(self) -> None:
        self._roots.clear()
        self._num_chunks = 0
        self._exact_staged.clear()
        self._exact_raw.clear()
        self._rec_by_gkey.clear()
        self._fa_by_gkey.clear()
        self._mask_by_gkey.clear()
        self._tracked_pub.clear()
        self._tracked_cached.clear()

    def on_forget(self, request_id: str) -> None:
        # Shared prefix chunks stay live under bounded cache cap.
        del request_id

    def invalidate_key(self, gkey: BlockHashWithGroupId) -> None:
        recs = self._rec_by_gkey.pop(gkey, None)
        if recs:
            st = self._exact_staged
            rw = self._exact_raw
            for use_staged, idx in recs:
                (st if use_staged else rw).pop((gkey, idx), None)
        fas = self._fa_by_gkey.pop(gkey, None)
        if fas:
            for chunk, skey in fas:
                chunk.fa_sums.pop(skey, None)
        msks = self._mask_by_gkey.pop(gkey, None)
        if msks:
            for chunk, skey, j in msks:
                ms = chunk.mask_sums.get(skey)
                if ms is not None:
                    inv = ~(1 << j)
                    ms.probed_mask &= inv
                    ms.hit_mask &= inv
                    ms.blocked_mask &= inv
                    ms.sources.pop(j, None)

    def invalidate_keys(self, gkeys: Iterable[BlockHashWithGroupId]) -> None:
        for k in gkeys:
            self.invalidate_key(k)

    def invalidate_gpu_block(self, bid: int) -> None:
        if not self._rec_by_gkey and not self._fa_by_gkey and not self._mask_by_gkey:
            return
        block = self.gpu_pool.blocks[bid]
        key = block.block_hash
        if key is not None:
            self.invalidate_key(key)
        aliases = self.gpu_pool.cached_block_hashes_by_block.get(bid)
        if aliases:
            for k in aliases:
                self.invalidate_key(k)

    def invalidate_host_block(self, block: KVCacheBlock) -> None:
        if not self._rec_by_gkey and not self._fa_by_gkey and not self._mask_by_gkey:
            return
        if self.host_pool is None:
            return
        key = block.block_hash
        if key is not None:
            self.invalidate_key(key)
        aliases = self.host_pool.cached_block_hashes_by_block.get(block.block_id)
        if aliases:
            for k in aliases:
                self.invalidate_key(k)

    def on_step_pub_block(self, block: KVCacheBlock) -> None:
        self.invalidate_gpu_block(block.block_id)

    def on_step_pub_cleared(self, block_ids: Iterable[int]) -> None:
        for bid in block_ids:
            self.invalidate_gpu_block(bid)

    def on_step_cached_hash(self, key: BlockHashWithGroupId) -> None:
        self.invalidate_key(key)
        for b in self.gpu_pool.cached_block_hash_to_block.get_blocks(key):
            self.invalidate_gpu_block(b.block_id)

    def on_step_cached_cleared(self, keys: Iterable[BlockHashWithGroupId]) -> None:
        for k in keys:
            self.on_step_cached_hash(k)

    def sync_managers(self, coordinator: KVCacheCoordinator, epoch: int) -> None:
        if epoch != self._epoch:
            self.clear()
            self._epoch = epoch
        tracked_pub = self._tracked_pub
        tracked_cached = self._tracked_cached
        for gid, m in enumerate(coordinator.single_type_managers):
            cur_pub = m.published_block_ids_this_step
            prev_pub = tracked_pub.get(gid)
            if cur_pub:
                if prev_pub is None:
                    for bid in cur_pub:
                        self.invalidate_gpu_block(bid)
                    tracked_pub[gid] = set(cur_pub)
                elif cur_pub != prev_pub:
                    for bid in cur_pub ^ prev_pub:
                        self.invalidate_gpu_block(bid)
                    tracked_pub[gid] = set(cur_pub)
            elif prev_pub:
                for bid in prev_pub:
                    self.invalidate_gpu_block(bid)
                tracked_pub[gid] = set()
            cur_cb = getattr(m, "cached_blocks_this_step", None)
            if cur_cb is not None:
                prev_cb = tracked_cached.get(gid)
                if cur_cb:
                    if prev_cb is None:
                        for k in cur_cb:
                            self.on_step_cached_hash(k)
                        tracked_cached[gid] = set(cur_cb)
                    elif cur_cb != prev_cb:
                        for k in cur_cb ^ prev_cb:
                            self.on_step_cached_hash(k)
                        tracked_cached[gid] = set(cur_cb)
                elif prev_cb:
                    for k in prev_cb:
                        self.on_step_cached_hash(k)
                    tracked_cached[gid] = set()

    def _intern_chunks(self, hashes: tuple[BlockHash, ...]) -> list[_PrefixChunk]:
        if self._num_chunks >= _MAX_PREFIX_CHUNKS:
            self._roots.clear()
            self._fa_by_gkey.clear()
            self._mask_by_gkey.clear()
            self._num_chunks = 0
        out: list[_PrefixChunk] = []
        n = len(hashes)
        parent: _PrefixChunk | None = None
        for off in range(0, n, _PREFIX_CHUNK):
            seg = hashes[off : off + _PREFIX_CHUNK]
            if parent is None:
                node = self._roots.get(seg)
                if node is None:
                    node = _PrefixChunk(self._next_cid, None, 0, seg)
                    self._next_cid += 1
                    self._roots[seg] = node
                    self._num_chunks += 1
            else:
                node = parent.children.get(seg)
                if node is None:
                    node = _PrefixChunk(self._next_cid, parent, off, seg)
                    self._next_cid += 1
                    parent.children[seg] = node
                    self._num_chunks += 1
            out.append(node)
            parent = node
        return out

    def get_exact(
        self,
        gid: int,
        idx: int,
        key: BlockHash,
        manager: Any,
        *,
        need_host: bool,
        use_staged: bool,
        version: Any,
    ) -> tuple[PrefixSource | None, bool]:
        from vllm.merlin.kv_tier_lookup import PrefixSource, Tier, tier_version

        if manager.block_pool is not self.gpu_pool:
            return self._exact_uncached(
                gid, idx, key, manager, need_host, version
            )
        gkey = make_block_hash_with_group_id(key, gid)
        records = self._exact_staged if use_staged else self._exact_raw
        ck = (gkey, idx)
        rec = records.get(ck)
        hbs = self.gpu_pool.hash_block_size
        end = (idx + 1) * hbs
        size = manager.block_size
        if rec is None:
            self.exact_misses += 1
            if len(self._exact_staged) + len(self._exact_raw) >= _MAX_EXACT_RECORDS:
                self._exact_staged.clear()
                self._exact_raw.clear()
                self._rec_by_gkey.clear()
            gpu_src = None
            gpu_blocked = False
            pub = manager.published_block_ids_this_step
            cbts = getattr(manager, "cached_blocks_this_step", ())
            for block in self.gpu_pool.cached_block_hash_to_block.get_blocks(gkey):
                if block.block_id in pub or block.block_hash in cbts:
                    gpu_blocked = True
                    continue
                stamp = tier_version(self.gpu_pool, block, gid, key)
                if stamp is None or block.is_null or block.block_hash is None:
                    gpu_blocked = True
                    continue
                if (
                    block.block_hash_num_tokens is not None
                    and block.block_hash_num_tokens < end
                ):
                    continue
                gpu_src = PrefixSource(
                    Tier.GPU,
                    self.gpu_pool,
                    block,
                    gid,
                    key,
                    block.block_hash,
                    stamp,
                    (end - 1) // size * size,
                    end,
                )
                break
            rec = _ExactRec(gpu_src, gpu_blocked)
            records[ck] = rec
            self._rec_by_gkey.setdefault(gkey, []).append((use_staged, idx))
        else:
            self.exact_hits += 1
        if not need_host:
            return rec.gpu_src, rec.gpu_blocked
        if rec.gpu_src is not None:
            return rec.gpu_src, rec.gpu_blocked
        if not rec.host_probed and self.host_pool is not None:
            host_src = None
            host_blocked = False
            units = self.units
            for block in self.host_pool.cached_block_hash_to_block.get_blocks(gkey):
                if use_staged and units is not None and units.is_staged(block):
                    host_blocked = True
                    continue
                stamp = tier_version(self.host_pool, block, gid, key)
                if stamp is None or block.is_null or block.block_hash is None:
                    host_blocked = True
                    continue
                if (
                    block.block_hash_num_tokens is not None
                    and block.block_hash_num_tokens < end
                ):
                    continue
                host_src = PrefixSource(
                    Tier.HOST,
                    self.host_pool,
                    block,
                    gid,
                    key,
                    block.block_hash,
                    stamp,
                    (end - 1) // size * size,
                    end,
                )
                break
            rec.host_src = host_src
            rec.host_blocked = host_blocked
            rec.host_probed = True
        return rec.host_src, rec.gpu_blocked or rec.host_blocked

    def _exact_uncached(
        self,
        gid: int,
        idx: int,
        key: BlockHash,
        manager: Any,
        need_host: bool,
        version: Any,
    ) -> tuple[PrefixSource | None, bool]:
        from vllm.merlin.kv_tier_lookup import PrefixSource, Tier

        hbs = self.gpu_pool.hash_block_size
        end = (idx + 1) * hbs
        size = manager.block_size
        gkey = make_block_hash_with_group_id(key, gid)
        pools = [(Tier.GPU, manager.block_pool)]
        if need_host and self.host_pool is not None:
            pools.append((Tier.HOST, self.host_pool))
        blocked = False
        pub = manager.published_block_ids_this_step
        cbts = getattr(manager, "cached_blocks_this_step", ())
        for tier, pool in pools:
            for block in pool.cached_block_hash_to_block.get_blocks(gkey):
                if tier is Tier.GPU and (
                    block.block_id in pub or block.block_hash in cbts
                ):
                    blocked = True
                    continue
                stamp = version(pool, block, gid, key)
                if stamp is None or block.is_null or block.block_hash is None:
                    blocked = True
                    continue
                if (
                    block.block_hash_num_tokens is not None
                    and block.block_hash_num_tokens < end
                ):
                    continue
                return (
                    PrefixSource(
                        tier,
                        pool,
                        block,
                        gid,
                        key,
                        block.block_hash,
                        stamp,
                        (end - 1) // size * size,
                        end,
                    ),
                    blocked,
                )
        return None, blocked

    # -- fast per-group indexed finders ---------------------------------------
    def _fa_find(
        self,
        chunks: list[_PrefixChunk],
        hashes: tuple[BlockHash, ...],
        gid: int,
        manager: Any,
        max_length: int,
        alignment: int,
        view: _IndexedView,
    ) -> tuple[tuple[Any, ...], int]:
        """Exact indexed ``FullAttentionManager.find_longest_cache_hit``."""
        from vllm.merlin.kv_tier_lookup import Tier

        block_size = manager.group_block_size
        hbs = self.gpu_pool.hash_block_size
        scale = block_size // hbs
        fine_grained = alignment < block_size and block_size % alignment == 0
        max_pages = min(max_length // block_size, len(hashes) // scale)
        computed: list[Any] = []
        need_host = view.need_host
        use_staged = view.use_staged
        skey = (gid, use_staged, need_host)
        pages_done = 0

        # Phase 1: full pages via chunked _FASummary.
        for chunk in chunks:
            if pages_done >= max_pages:
                break
            n_chunk_pages = len(chunk.hashes) // scale
            if n_chunk_pages == 0:
                break
            need_here = min(n_chunk_pages, max_pages - pages_done)
            summary = chunk.fa_sums.get(skey)
            if summary is None:
                srcs: list[Any] = []
                first_miss = n_chunk_pages
                first_blk = n_chunk_pages
                gkeys: list[BlockHashWithGroupId] = []
                for p in range(n_chunk_pages):
                    j = (p + 1) * scale - 1
                    h = chunk.hashes[j]
                    gkeys.append(make_block_hash_with_group_id(h, gid))
                    src, blk = self.get_exact(
                        gid,
                        chunk.offset + j,
                        h,
                        manager,
                        need_host=need_host,
                        use_staged=use_staged,
                        version=view.version,
                    )
                    if blk and first_blk == n_chunk_pages:
                        first_blk = p
                    if src is None:
                        first_miss = p
                        break
                    srcs.append(src)
                summary = _FASummary(srcs, first_miss, first_blk, gkeys)
                chunk.fa_sums[skey] = summary
                fa_by = self._fa_by_gkey
                for gk in gkeys:
                    fa_by.setdefault(gk, []).append((chunk, skey))
            else:
                self.chunk_skips += 1
            if summary.first_miss >= need_here:
                if summary.first_blocked < need_here:
                    view.blocked = True
                if need_here == len(summary.sources):
                    computed.extend(summary.sources)
                else:
                    computed.extend(summary.sources[:need_here])
                pages_done += need_here
            else:
                # Stopped at first_miss (the miss probe itself ran).
                if summary.first_blocked <= summary.first_miss:
                    view.blocked = True
                if summary.first_miss:
                    computed.extend(summary.sources[: summary.first_miss])
                pages_done += summary.first_miss
                break

        hit_length = len(computed) * block_size
        # Phase 2 (fine-grained only): at most scale - 1 partial probes.
        if fine_grained:
            first_partial = len(computed) * scale
            max_partial = min(
                first_partial + scale - 1,
                max_length // alignment,
                len(hashes),
            )
            for fine_idx in range(max_partial - 1, first_partial - 1, -1):
                source = view._exact(gid, fine_idx)
                if source is None or source.tier is Tier.HOST:
                    end = (fine_idx + 1) * hbs
                    top = min(
                        ((end - 1) // block_size + 1) * block_size // hbs,
                        len(hashes),
                    )
                    for later in range(top - 1, fine_idx, -1):
                        later_src = view._exact(gid, later)
                        if later_src is not None:
                            if source is None or later_src.tier is Tier.GPU:
                                source = later_src
                            if source.tier is Tier.GPU:
                                break
                if source is not None:
                    computed.append(source)
                    view.used.append(source)
                    hit_length = (fine_idx + 1) * alignment
                    break

        hit_length -= hit_length % alignment
        num_blocks = cdiv(hit_length, block_size)
        if num_blocks < len(computed):
            view.used.extend(computed[num_blocks:])
            del computed[num_blocks:]
        return tuple(computed), hit_length

    def _mask_probe_bit(
        self,
        chunk: _PrefixChunk,
        ms: _MaskSummary,
        skey: tuple[int, bool, bool],
        gid: int,
        j: int,
        manager: Any,
        view: _IndexedView,
    ) -> tuple[Any, bool]:
        bit = 1 << j
        if ms.probed_mask & bit:
            return ms.sources.get(j), bool(ms.blocked_mask & bit)
        h = chunk.hashes[j]
        src, blk = self.get_exact(
            gid,
            chunk.offset + j,
            h,
            manager,
            need_host=view.need_host,
            use_staged=view.use_staged,
            version=view.version,
        )
        ms.probed_mask |= bit
        if src is not None:
            ms.hit_mask |= bit
            ms.sources[j] = src
        if blk:
            ms.blocked_mask |= bit
        gkey = make_block_hash_with_group_id(h, gid)
        self._mask_by_gkey.setdefault(gkey, []).append((chunk, skey, j))
        return src, blk

    def _mamba_find(
        self,
        chunks: list[_PrefixChunk],
        hashes: tuple[BlockHash, ...],
        gid: int,
        manager: Any,
        max_length: int,
        alignment: int,
        view: _IndexedView,
    ) -> tuple[SparseGroupLayout | tuple[Any, ...], int]:
        """Exact indexed ``MambaManager.find_longest_cache_hit``."""
        block_size = manager.group_block_size
        hbs = self.gpu_pool.hash_block_size
        scale = block_size // hbs
        skey = (gid, view.use_staged, view.need_host)
        if alignment < block_size and block_size % alignment == 0:
            max_units = min(max_length // alignment, len(hashes))
            if max_units <= 0:
                return (), 0
            top_idx = max_units - 1
            ci = top_idx // _PREFIX_CHUNK
            while ci >= 0:
                chunk = chunks[ci]
                ms = chunk.mask_sums.get(skey)
                if ms is None:
                    ms = chunk.mask_sums[skey] = _MaskSummary()
                hi = min(top_idx - chunk.offset, len(chunk.hashes) - 1)
                rmask = (1 << (hi + 1)) - 1
                if (ms.probed_mask & rmask) == rmask:
                    self.chunk_skips += 1
                    hits = ms.hit_mask & rmask
                    if not hits:
                        if ms.blocked_mask & rmask:
                            view.blocked = True
                        ci -= 1
                        continue
                    best_j = hits.bit_length() - 1
                    pmask = rmask ^ ((1 << best_j) - 1)
                    if ms.blocked_mask & pmask:
                        view.blocked = True
                    src = ms.sources[best_j]
                    view.used.append(src)
                    fine_idx = chunk.offset + best_j
                    bidx = fine_idx // scale
                    return (
                        SparseGroupLayout(bidx + 1, ((bidx, src),)),
                        (fine_idx + 1) * alignment,
                    )
                for j in range(hi, -1, -1):
                    src, blk = self._mask_probe_bit(
                        chunk, ms, skey, gid, j, manager, view
                    )
                    if blk:
                        view.blocked = True
                    if src is not None:
                        view.used.append(src)
                        fine_idx = chunk.offset + j
                        bidx = fine_idx // scale
                        return (
                            SparseGroupLayout(bidx + 1, ((bidx, src),)),
                            (fine_idx + 1) * alignment,
                        )
                ci -= 1
            return (), 0
        # Block-aligned Mamba mode.
        max_blocks = min(max_length // block_size, len(hashes) // scale)
        if max_blocks <= 0:
            return (), 0
        for i in range(max_blocks - 1, -1, -1):
            idx = (i + 1) * scale - 1
            ci = idx // _PREFIX_CHUNK
            chunk = chunks[ci]
            ms = chunk.mask_sums.get(skey)
            if ms is None:
                ms = chunk.mask_sums[skey] = _MaskSummary()
            j = idx - chunk.offset
            src, blk = self._mask_probe_bit(
                chunk, ms, skey, gid, j, manager, view
            )
            if blk:
                view.blocked = True
            if src is not None:
                view.used.append(src)
                if (
                    block_size != alignment
                    and ((i + 1) * block_size) % alignment != 0
                ):
                    continue
                return (
                    SparseGroupLayout(i + 1, ((i, src),)),
                    (i + 1) * block_size,
                )
        return (), 0

    def _sw_gpu_prefer(
        self,
        gid: int,
        idx: int,
        source: Any,
        hashes: tuple[BlockHash, ...],
        manager: Any,
        view: _IndexedView,
    ) -> Any:
        from vllm.merlin.kv_tier_lookup import Tier

        if source.tier is Tier.HOST and view.bound is not None:
            hbs = self.gpu_pool.hash_block_size
            size = manager.block_size
            page_start = idx * hbs // size * size
            lowest = max(page_start // hbs, -(-view.bound // hbs) - 1)
            for earlier in range(idx - 1, lowest - 1, -1):
                gpu, gblk = self.get_exact(
                    gid,
                    earlier,
                    hashes[earlier],
                    manager,
                    need_host=False,
                    use_staged=view.use_staged,
                    version=view.version,
                )
                if gblk:
                    view.blocked = True
                if gpu is not None and gpu.tier is Tier.GPU:
                    return gpu
        return source

    def _sw_find_fine(
        self,
        chunks: list[_PrefixChunk],
        hashes: tuple[BlockHash, ...],
        gid: int,
        manager: Any,
        max_length: int,
        alignment: int,
        view: _IndexedView,
    ) -> tuple[SparseGroupLayout | tuple[Any, ...], int]:
        """Exact indexed ``SlidingWindowManager._find_fine_grained_hit``."""
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

        block_size = manager.group_block_size
        scale = block_size // alignment
        num_retained = SlidingWindowManager.sliding_window_reach(
            manager.manager_config
        )
        skey = (gid, view.use_staged, view.need_host)
        full_blocks: dict[int, Any] = {}

        def cached_full(bidx: int) -> Any:
            if bidx not in full_blocks:
                idx = (bidx + 1) * scale - 1
                chunk = chunks[idx // _PREFIX_CHUNK]
                ms = chunk.mask_sums.get(skey)
                if ms is None:
                    ms = chunk.mask_sums[skey] = _MaskSummary()
                j = idx - chunk.offset
                src, blk = self._mask_probe_bit(
                    chunk, ms, skey, gid, j, manager, view
                )
                if blk:
                    view.blocked = True
                if src is not None:
                    src = self._sw_gpu_prefer(
                        gid, idx, src, hashes, manager, view
                    )
                    view.used.append(src)
                full_blocks[bidx] = src
            return full_blocks[bidx]

        units = min(max_length // alignment, len(hashes))
        while units > 0:
            tail_idx = (units - 1) // scale
            lo_idx = tail_idx * scale
            top_idx = min((tail_idx + 1) * scale, len(hashes)) - 1
            ci = top_idx // _PREFIX_CHUNK
            chunk = chunks[ci]
            ms = chunk.mask_sums.get(skey)
            if ms is None:
                ms = chunk.mask_sums[skey] = _MaskSummary()
            # Whole-chunk skip when [0 .. top_idx - offset] is fully probed
            # with zero hits.
            c_hi = top_idx - chunk.offset
            c_rmask = (1 << (c_hi + 1)) - 1
            if (ms.probed_mask & c_rmask) == c_rmask and not (ms.hit_mask & c_rmask):
                self.chunk_skips += 1
                if ms.blocked_mask & c_rmask:
                    view.blocked = True
                units = chunk.offset
                continue
            keyed_units = 0
            cached_tail = None
            for idx in range(top_idx, lo_idx - 1, -1):
                c2 = chunks[idx // _PREFIX_CHUNK]
                ms2 = c2.mask_sums.get(skey)
                if ms2 is None:
                    ms2 = c2.mask_sums[skey] = _MaskSummary()
                src, blk = self._mask_probe_bit(
                    c2, ms2, skey, gid, idx - c2.offset, manager, view
                )
                if blk:
                    view.blocked = True
                if src is not None:
                    cached_tail = self._sw_gpu_prefer(
                        gid, idx, src, hashes, manager, view
                    )
                    view.used.append(cached_tail)
                    keyed_units = idx + 1
                    break
            if cached_tail is None:
                units = lo_idx
                continue
            if keyed_units < units:
                units = keyed_units
            hit_length = units * alignment
            if hit_length <= 0:
                break
            first_idx = max(0, hit_length - num_retained) // block_size
            ok = True
            for i in range(first_idx, tail_idx):
                if cached_full(i) is None:
                    ok = False
                    break
            if ok:
                num_blocks = cdiv(hit_length, block_size)
                items = [
                    (i, full_blocks[i])
                    for i in range(first_idx, tail_idx)
                    if i < num_blocks
                ]
                if tail_idx < num_blocks:
                    items.append((tail_idx, cached_tail))
                return SparseGroupLayout(num_blocks, tuple(items)), hit_length
            units = lo_idx
        return (), 0

    def _resolve_indexed(
        self,
        coordinator: KVCacheCoordinator,
        view: _IndexedView,
        chunks: list[_PrefixChunk],
        max_length: int,
        num_request_tokens: int,
        has_dups: bool,
    ) -> tuple[tuple[Any, ...], int, int, tuple[Any, ...]]:
        from vllm.merlin.kv_tier_lookup import (
            MAX_SW_DESCENTS,
            _sources,
            _sparse_tuple,
            _sw_retained_layout,
            closure_alignment,
        )
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            MambaManager,
            SlidingWindowManager,
        )

        managers = coordinator.single_type_managers
        hbs = view.hash_block_size
        alignment = (
            hbs
            if coordinator.enable_partial_hash_hits
            else coordinator.scheduler_block_size
        )
        active = [
            gid
            for gid, manager in enumerate(managers)
            if manager.prefix_cacheable(manager.manager_config)
        ]
        active.sort(
            key=lambda gid: not isinstance(managers[gid], FullAttentionManager)
        )
        cap = min(max(0, max_length), len(view.hashes) * hbs)
        closure = closure_alignment(coordinator, alignment)
        chunk_sz = coordinator.block_pool.prefill_chunk_size
        if chunk_sz:
            if chunk_sz % closure:
                raise ValueError("prefill chunk does not close restore dependencies")
            closure = chunk_sz
        cap -= cap % closure
        longest = 0
        groups: list[Any] = [()] * len(managers)
        if not active:
            cap = 0
        while cap > 0:
            lengths: list[int] = []
            dependencies: list[Any] = []
            run = cap
            for gid in active:
                if run <= 0:
                    groups[gid] = ()
                    lengths.append(0)
                    continue
                manager = managers[gid]
                mtype = type(manager)
                can_fast = (
                    not has_dups
                    and manager.dcp_world_size == 1
                    and manager.block_pool is self.gpu_pool
                )
                bound = run
                descents = 0
                group_res: Any = ()
                length = 0
                while True:
                    view.used = []
                    view.bound = min(bound, len(view.hashes) * hbs)
                    bsize = manager.group_block_size
                    scale = bsize // hbs if bsize >= hbs and bsize % hbs == 0 else 0
                    if (
                        can_fast
                        and mtype is FullAttentionManager
                        and scale > 0
                        and _PREFIX_CHUNK % scale == 0
                        and (alignment >= bsize or alignment == hbs)
                    ):
                        group_res, length = self._fa_find(
                            chunks, view.hashes, gid, manager, view.bound,
                            alignment, view,
                        )
                        break
                    if (
                        can_fast
                        and mtype is MambaManager
                        and scale > 0
                        and (alignment >= bsize or alignment == hbs)
                    ):
                        group_res, length = self._mamba_find(
                            chunks, view.hashes, gid, manager, view.bound,
                            alignment, view,
                        )
                        break
                    if (
                        can_fast
                        and mtype is SlidingWindowManager
                        and alignment < bsize
                        and bsize % alignment == 0
                        and hbs == alignment
                        and scale > 0
                        and _PREFIX_CHUNK % scale == 0
                    ):
                        group_res, length = self._sw_find_fine(
                            chunks, view.hashes, gid, manager, view.bound,
                            alignment, view,
                        )
                        break
                    blocks, length = manager.find_longest_cache_hit(
                        block_hashes=view.hashes,
                        max_length=view.bound,
                        kv_cache_group_ids=[gid],
                        block_pool=cast("BlockPool", view),
                        block_size=bsize,
                        manager_config=manager.manager_config,
                        alignment_tokens=alignment,
                        dcp_world_size=manager.dcp_world_size,
                        num_request_tokens=num_request_tokens,
                    )
                    if not 0 <= length <= bound:
                        raise ValueError(
                            "group finder exceeded the candidate boundary"
                        )
                    if not length:
                        group_res = ()
                        break
                    layout = _sw_retained_layout(
                        view, manager, gid, length, alignment, blocks[0]
                    )
                    if not isinstance(layout, int):
                        group_res = _sparse_tuple(layout)
                        break
                    bound = min(length - alignment, layout)
                    descents += 1
                    if bound <= 0 or descents > MAX_SW_DESCENTS:
                        group_res, length = (), 0
                        break
                groups[gid] = group_res
                lengths.append(length)
                dependencies.extend(view.used)
                longest = max(longest, length)
                run = min(run, length - length % closure)
            next_cap = min(lengths)
            next_cap -= next_cap % closure
            if next_cap == cap:
                data: set = set()
                for group in groups:
                    data.update(_sources(group))
                proofs = tuple(
                    dict.fromkeys(s for s in dependencies if s not in data)
                )
                return tuple(groups), cap, longest, proofs
            cap = next_cap
        return tuple(() for _ in managers), 0, longest, ()

    def resolve(
        self,
        coordinator: KVCacheCoordinator,
        hashes: tuple[BlockHash, ...],
        max_length: int,
        host_pool: BlockPool | None,
        version: Any,
        epoch: int,
        num_request_tokens: int,
        *,
        use_staged: bool,
    ) -> PrefixHitPlan:
        from vllm.merlin.kv_tier_lookup import PrefixHitPlan, Tier, _sources

        self.sync_managers(coordinator, epoch)
        chunks = self._intern_chunks(hashes)
        has_dups = len(set(hashes)) != len(hashes)
        if host_pool is None:
            gpu_view = _IndexedView(
                self, coordinator, None, hashes, version, use_staged
            )
            groups, boundary, longest, proofs = self._resolve_indexed(
                coordinator, gpu_view, chunks, max_length,
                num_request_tokens, has_dups,
            )
            gpu_boundary = boundary
            provisional = gpu_view.blocked
        else:
            view = _IndexedView(
                self, coordinator, host_pool, hashes, version, use_staged
            )
            groups, boundary, longest, proofs = self._resolve_indexed(
                coordinator, view, chunks, max_length,
                num_request_tokens, has_dups,
            )
            provisional = view.blocked
            has_host = any(
                g.has_host
                if isinstance(g, SparseGroupLayout)
                else any(s.tier is Tier.HOST for s in _sources(g))
                for g in groups
            ) or any(s.tier is Tier.HOST for s in proofs)
            if not has_host:
                gpu_boundary = boundary
            else:
                gpu_view = _IndexedView(
                    self, coordinator, None, hashes, version, use_staged,
                    union=view,
                )
                _, gpu_boundary, _, _ = self._resolve_indexed(
                    coordinator, gpu_view, chunks, boundary,
                    num_request_tokens, has_dups,
                )
                provisional = provisional or gpu_view.blocked
        return PrefixHitPlan(
            epoch,
            boundary,
            gpu_boundary,
            longest if longest > boundary else 0,
            groups,
            tuple(m.block_size for m in coordinator.single_type_managers),
            tuple(m.block_pool for m in coordinator.single_type_managers),
            proofs,
            hashes,
            max_length,
            provisional,
        )


def _src_key(s: Any) -> Any:
    if s is None:
        return None
    return (
        s.tier,
        id(s.pool),
        s.block.block_id,
        s.group_id,
        s.key,
        s.primary,
        s.version,
        s.coverage_start,
        s.coverage_end,
    )


def assert_plan_parity(got: PrefixHitPlan, ref: PrefixHitPlan) -> None:
    """Assert full structural equality between indexed and reference plans."""
    if (
        got.epoch != ref.epoch
        or got.boundary != ref.boundary
        or got.gpu_boundary != ref.gpu_boundary
        or got.shared_prefix_boundary != ref.shared_prefix_boundary
        or got.provisional != ref.provisional
    ):
        raise AssertionError(
            f"admission index scalar parity: got=({got.boundary},{got.gpu_boundary},"
            f"{got.shared_prefix_boundary},{got.provisional}) vs "
            f"ref=({ref.boundary},{ref.gpu_boundary},"
            f"{ref.shared_prefix_boundary},{ref.provisional})"
        )
    if len(got.groups) != len(ref.groups):
        raise AssertionError("admission index group count diverged")
    for gid, (gg, rg) in enumerate(zip(got.groups, ref.groups)):
        if len(gg) != len(rg):
            raise AssertionError(
                f"admission index group {gid} len {len(gg)} != {len(rg)}"
            )
        for idx, (gs, rs) in enumerate(zip(gg, rg)):
            if _src_key(gs) != _src_key(rs):
                raise AssertionError(
                    f"admission index group {gid}[{idx}] diverged: "
                    f"{_src_key(gs)} != {_src_key(rs)}"
                )
    gp = [_src_key(s) for s in got.proof_sources]
    rp = [_src_key(s) for s in ref.proof_sources]
    if gp != rp:
        raise AssertionError(f"admission index proofs diverged: {gp} != {rp}")
    gs = [
        (s.group_id, s.block_index, _src_key(s.source), s.valid_tokens, s.private_tail)
        for s in got.slots
    ]
    rs = [
        (s.group_id, s.block_index, _src_key(s.source), s.valid_tokens, s.private_tail)
        for s in ref.slots
    ]
    if gs != rs:
        raise AssertionError("admission index slots diverged")


# ---------------------------------------------------------------------------
# Priority 3: Incremental lane-1 eligibility bitmap with reverse subscriptions
# ---------------------------------------------------------------------------


class _ReqBitmap:
    __slots__ = ("table_id", "blocks", "chunks", "slot")

    def __init__(self, table_id: int, slot: int = 0) -> None:
        self.table_id = table_id
        self.blocks: list[int] = gc_untrack([])
        self.chunks: list[int] = gc_untrack([])
        # Subscription code base (``Lane1BitmapIndex._subs``): slot << 32.
        self.slot = slot


# A position subscription is the int ``(slot << 32) | pos``: no
# ``(bitmap, pos)`` tuple per GPU block per request table for the cyclic GC
# to track and rescan (~52k of them post-fill in the INKSWARM24 repro).
_POS_BITS = 32
_POS_MASK = (1 << _POS_BITS) - 1


def _int_set() -> set:
    """A set that only ever holds ints: hidden from the cyclic GC (it can
    never be part of a reference cycle; sets do not re-track on insert)."""
    return gc_untrack(set())


class Lane1BitmapIndex:
    """Per-(request, FA group) chunked 64-bit eligibility bitmap.

    Tracks the persistent lane-1 predicate (non-null, hashed, unitless,
    ``tier.is_dirty`` and ``tier.is_ready``) via reverse subscriptions from
    physical GPU block id to ``(bitmap, pos)``. Never reads ``plan_cost``.
    """

    def __init__(self, lane1_elig: bytearray) -> None:
        self._elig = lane1_elig
        # (request_id, gid) -> _ReqBitmap
        self._tables: dict[tuple[str, int], _ReqBitmap] = {}
        # GPU block_id -> set of subscription codes (slot << 32 | pos)
        self._subs: dict[int, set[int]] = {}
        # subscription slot -> _ReqBitmap (live tables only)
        self._slots: dict[int, _ReqBitmap] = {}
        self._next_slot = 1
        # request_id -> set of gids tracked for fast cleanup
        self._req_gids: dict[str, set[int]] = {}

    def reset(self) -> None:
        self._tables.clear()
        self._subs.clear()
        self._slots.clear()
        self._req_gids.clear()

    def _unsub_all(self, bm: _ReqBitmap) -> None:
        subs = self._subs
        base = bm.slot << _POS_BITS
        for pos, bid in enumerate(bm.blocks):
            if bid:
                s = subs.get(bid)
                if s is not None:
                    s.discard(base | pos)
                    if not s:
                        del subs[bid]
        bm.blocks.clear()
        bm.chunks.clear()
        if self._slots.get(bm.slot) is bm:
            del self._slots[bm.slot]

    def _set_pos(self, bm: _ReqBitmap, pos: int, bid: int) -> None:
        cidx = pos >> 6
        while len(bm.chunks) <= cidx:
            bm.chunks.append(0)
        if bid:
            s = self._subs.get(bid)
            if s is None:
                s = self._subs[bid] = _int_set()
            s.add((bm.slot << _POS_BITS) | pos)
            if self._elig[bid]:
                bm.chunks[cidx] |= 1 << (pos & 63)
            else:
                bm.chunks[cidx] &= ~(1 << (pos & 63))
        else:
            bm.chunks[cidx] &= ~(1 << (pos & 63))

    def _sync_table(
        self, rid: str, gid: int, req_blocks: Sequence[KVCacheBlock]
    ) -> _ReqBitmap:
        key = (rid, gid)
        tid = id(req_blocks)
        bm = self._tables.get(key)
        if bm is not None and bm.table_id != tid:
            self._unsub_all(bm)
            bm = None
        if bm is None:
            bm = _ReqBitmap(tid, self._next_slot)
            self._slots[self._next_slot] = bm
            self._next_slot += 1
            self._tables[key] = bm
            self._req_gids.setdefault(rid, set()).add(gid)
            old_len = 0
        else:
            old_len = len(bm.blocks)
        cur_len = len(req_blocks)
        if cur_len > old_len:
            for pos in range(old_len, cur_len):
                b = req_blocks[pos]
                bid = 0 if b.is_null else b.block_id
                bm.blocks.append(bid)
                self._set_pos(bm, pos, bid)
        elif cur_len < old_len:
            subs = self._subs
            base = bm.slot << _POS_BITS
            for pos in range(cur_len, old_len):
                old_bid = bm.blocks[pos]
                if old_bid:
                    s = subs.get(old_bid)
                    if s is not None:
                        s.discard(base | pos)
                        if not s:
                            del subs[old_bid]
                bm.chunks[pos >> 6] &= ~(1 << (pos & 63))
            del bm.blocks[cur_len:]
            keep_c = (cur_len + 63) >> 6
            if len(bm.chunks) > keep_c:
                del bm.chunks[keep_c:]
        return bm

    # -- mutation hooks -------------------------------------------------------
    def on_elig_changed(self, bid: int, new_val: int) -> None:
        s = self._subs.get(bid)
        if not s:
            return
        slots = self._slots
        if new_val:
            for code in s:
                pos = code & _POS_MASK
                slots[code >> _POS_BITS].chunks[pos >> 6] |= 1 << (pos & 63)
        else:
            for code in s:
                pos = code & _POS_MASK
                slots[code >> _POS_BITS].chunks[pos >> 6] &= ~(1 << (pos & 63))

    def on_table_extended(
        self, gid: int, rid: str, req_blocks: Sequence[KVCacheBlock], old_len: int
    ) -> None:
        del old_len
        self._sync_table(rid, gid, req_blocks)

    def on_table_replaced(
        self,
        gid: int,
        rid: str,
        pos: int,
        old_block: KVCacheBlock,
        new_block: KVCacheBlock,
    ) -> None:
        del old_block
        bm = self._tables.get((rid, gid))
        if bm is None or pos >= len(bm.blocks):
            return
        prev_bid = bm.blocks[pos]
        new_bid = 0 if new_block.is_null else new_block.block_id
        if prev_bid == new_bid:
            return
        if prev_bid:
            s = self._subs.get(prev_bid)
            if s is not None:
                s.discard((bm.slot << _POS_BITS) | pos)
                if not s:
                    del self._subs[prev_bid]
        bm.blocks[pos] = new_bid
        self._set_pos(bm, pos, new_bid)

    def on_table_freed(self, gid: int, rid: str) -> None:
        bm = self._tables.pop((rid, gid), None)
        if bm is not None:
            self._unsub_all(bm)
        gids = self._req_gids.get(rid)
        if gids is not None:
            gids.discard(gid)
            if not gids:
                del self._req_gids[rid]

    def on_request_gone(self, rid: str) -> None:
        gids = self._req_gids.pop(rid, None)
        if not gids:
            return
        for gid in gids:
            bm = self._tables.pop((rid, gid), None)
            if bm is not None:
                self._unsub_all(bm)

    def rebuild_bitmaps(self) -> None:
        elig = self._elig
        for bm in self._tables.values():
            chunks = [0] * ((len(bm.blocks) + 63) >> 6)
            for pos, bid in enumerate(bm.blocks):
                if bid and elig[bid]:
                    chunks[pos >> 6] |= 1 << (pos & 63)
            bm.chunks = chunks

    # -- capped single-pass extraction ----------------------------------------
    def extract_offers(
        self,
        copyq: CopyQueue,
        step: int,
        running: Sequence[Any],
        coord: Any,
        fa: tuple[int, ...],
        cap: int,
        busy: set[int],
    ) -> list[Any]:
        from vllm.merlin.kv_host_tier_iface import CopyLane, CopyOffer

        n = len(running)
        start = copyq._running_cursor % n
        out: list[Any] = []
        tier = copyq.wb.tier
        gen = tier.generation
        rb = max(0, int(getattr(copyq.wb, "row_bytes", 0) or 0))
        page_sizes = [copyq._page_size(coord, g) for g in fa]
        for i in range(n):
            if cap <= 0:
                break
            req = running[(start + i) % n]
            rid = req.request_id
            groups = coord.get_blocks(rid)
            computed = int(getattr(req, "num_computed_tokens", 0) or 0)
            picked: list[KVCacheBlock] = []
            seen: set[int] = set()
            over_cap = False
            for g, psize in zip(fa, page_sizes):
                if g >= len(groups):
                    continue
                grp = groups[g]
                bm = self._sync_table(rid, g, grp)
                full = min(len(grp), computed // psize)
                if full <= 0:
                    continue
                n_chunks = (full + 63) >> 6
                rem_bits = full & 63
                chunks = bm.chunks
                for c in range(n_chunks):
                    word = chunks[c]
                    if not word:
                        continue
                    if c == n_chunks - 1 and rem_bits:
                        word &= (1 << rem_bits) - 1
                    base = c << 6
                    while word:
                        lsb = word & -word
                        bit = lsb.bit_length() - 1
                        word ^= lsb
                        b = grp[base | bit]
                        bid = b.block_id
                        if bid in seen or bid in busy:
                            continue
                        seen.add(bid)
                        if len(picked) >= cap:
                            over_cap = True
                            break
                        picked.append(b)
                    if over_cap:
                        break
                if over_cap:
                    break
            if not picked:
                continue
            if over_cap:
                # Preserve exact offer-ID consumption of the reference
                # over-cap re-build path.
                next(copyq._ids)
            offer = CopyOffer(
                offer_id=next(copyq._ids),
                lane=CopyLane.RUNNING,
                step=step,
                blocks=tuple(picked),
                generations=tuple(gen[b.block_id] for b in picked),
                keys=tuple(b.block_hash for b in picked),
                request_id=rid,
                uid=None,
                yield_rank=None,
                bytes_per_rank=len(picked) * rb,
                txn_atomic=False,
            )
            cap -= offer.rows
            out.append(offer)
            busy.update(b.block_id for b in offer.blocks)
        copyq._running_cursor = start + 1
        return out

    def verify_tables(
        self, running: Sequence[Any], coord: Any, fa: tuple[int, ...]
    ) -> None:
        elig = self._elig
        for req in running:
            rid = req.request_id
            groups = coord.get_blocks(rid)
            for g in fa:
                if g >= len(groups):
                    continue
                grp = groups[g]
                bm = self._tables.get((rid, g))
                if bm is None:
                    continue
                want_ids = [0 if b.is_null else b.block_id for b in grp]
                if bm.blocks != want_ids:
                    raise AssertionError(
                        f"lane1 bitmap table diverged for ({rid}, {g})"
                    )
                for pos, bid in enumerate(bm.blocks):
                    bit = bool(bm.chunks[pos >> 6] & (1 << (pos & 63)))
                    want = bool(bid and elig[bid])
                    if bit != want:
                        raise AssertionError(
                            f"lane1 bitmap bit diverged ({rid},{g})[{pos}] bid={bid}: {bit} != {want}"
                        )


# ---------------------------------------------------------------------------
# Priority 4: Incremental committed-row subtotals
# ---------------------------------------------------------------------------


class _UnitSubtotal:
    __slots__ = (
        "uid",
        "keys",
        "key_host",
        "host_mult",
        "host_count",
        "key_gpu",
        "gpu_mult",
        "pending_gpu",
        "pending_gpu_count",
    )

    def __init__(self, uid: int, keys: tuple[BlockHashWithGroupId, ...]) -> None:
        self.uid = uid
        self.keys = keys
        self.key_host: dict[BlockHashWithGroupId, int | None] = {}
        self.host_mult: dict[int, int] = {}
        self.host_count = 0
        self.key_gpu: dict[BlockHashWithGroupId, int | None] = {}
        self.gpu_mult: dict[int, int] = {}
        self.pending_gpu: set[int] = _int_set()
        self.pending_gpu_count = 0


class CommittedRowsIndex:
    """Per-unit incremental host-row and pending-GPU-row subtotals."""

    def __init__(
        self,
        wb: WriteBack,
        units: UnitTable,
        walker_dirty: bytearray,
    ) -> None:
        self.wb = wb
        self.units = units
        self._wd = walker_dirty
        self._subtotals: dict[int, _UnitSubtotal] = {}
        self._by_key: dict[BlockHashWithGroupId, set[int]] = {}
        self._by_gpu: dict[int, set[int]] = {}

    def clear(self) -> None:
        self._subtotals.clear()
        self._by_key.clear()
        self._by_gpu.clear()

    def _host_bid(self, key: BlockHashWithGroupId) -> int | None:
        return self.units.host_pool.cached_block_hash_to_block._cache.get(key)

    def _gpu_bid(self, key: BlockHashWithGroupId) -> int | None:
        cache = self.units.gpu_pool.cached_block_hash_to_block
        bid = cache._cache.get(key)
        if bid is None:
            return None
        tier = self.units.gpu_pool.tier
        if tier is None:
            return bid
        live = tier._live_ids
        blocks = self.units.gpu_pool.blocks
        if bid not in live or blocks[bid].ref_cnt == 0:
            return bid
        dups = cache._dup_ids.get(key)
        if dups is not None:
            for t in dups:
                if t not in live or blocks[t].ref_cnt == 0:
                    return t
        return bid

    def _is_pending(self, bid: int) -> bool:
        return bid in self.wb.in_flight or bool(self._wd[bid])

    def _track(self, unit: RestoreUnit) -> _UnitSubtotal:
        uid = unit.uid
        keys = tuple(self.units.ordered(unit))
        st = _UnitSubtotal(uid, keys)
        by_key = self._by_key
        by_gpu = self._by_gpu
        for k in keys:
            s = by_key.get(k)
            if s is None:
                s = by_key[k] = _int_set()
            s.add(uid)
            hb = self._host_bid(k)
            st.key_host[k] = hb
            if hb is not None:
                cnt = st.host_mult.get(hb, 0)
                if cnt == 0:
                    st.host_count += 1
                st.host_mult[hb] = cnt + 1
            gb = self._gpu_bid(k)
            st.key_gpu[k] = gb
            if gb is not None:
                cnt = st.gpu_mult.get(gb, 0)
                if cnt == 0:
                    s = by_gpu.get(gb)
                    if s is None:
                        s = by_gpu[gb] = _int_set()
                    s.add(uid)
                    if self._is_pending(gb):
                        st.pending_gpu.add(gb)
                        st.pending_gpu_count += 1
                st.gpu_mult[gb] = cnt + 1
        self._subtotals[uid] = st
        return st

    def drop_unit(self, uid: int) -> None:
        st = self._subtotals.pop(uid, None)
        if st is None:
            return
        by_key = self._by_key
        for k in st.keys:
            s = by_key.get(k)
            if s is not None:
                s.discard(uid)
                if not s:
                    del by_key[k]
        by_gpu = self._by_gpu
        for gb in st.gpu_mult:
            s = by_gpu.get(gb)
            if s is not None:
                s.discard(uid)
                if not s:
                    del by_gpu[gb]

    def on_host_keys_changed(self, keys: Iterable[BlockHashWithGroupId]) -> None:
        if not self._subtotals:
            return
        by_key = self._by_key
        subs = self._subtotals
        for k in keys:
            uids = by_key.get(k)
            if not uids:
                continue
            new_h = self._host_bid(k)
            for uid in uids:
                st = subs[uid]
                old_h = st.key_host[k]
                if old_h == new_h:
                    continue
                if old_h is not None:
                    c = st.host_mult[old_h] - 1
                    if c == 0:
                        del st.host_mult[old_h]
                        st.host_count -= 1
                    else:
                        st.host_mult[old_h] = c
                if new_h is not None:
                    c = st.host_mult.get(new_h, 0)
                    if c == 0:
                        st.host_count += 1
                    st.host_mult[new_h] = c + 1
                st.key_host[k] = new_h

    def on_gpu_keys_changed(self, keys: Iterable[BlockHashWithGroupId]) -> None:
        if not self._subtotals:
            return
        by_key = self._by_key
        by_gpu = self._by_gpu
        subs = self._subtotals
        for k in keys:
            uids = by_key.get(k)
            if not uids:
                continue
            new_g = self._gpu_bid(k)
            for uid in uids:
                st = subs[uid]
                old_g = st.key_gpu[k]
                if old_g == new_g:
                    continue
                if old_g is not None:
                    c = st.gpu_mult[old_g] - 1
                    if c == 0:
                        del st.gpu_mult[old_g]
                        gs = by_gpu.get(old_g)
                        if gs is not None:
                            gs.discard(uid)
                            if not gs:
                                del by_gpu[old_g]
                        if old_g in st.pending_gpu:
                            st.pending_gpu.discard(old_g)
                            st.pending_gpu_count -= 1
                    else:
                        st.gpu_mult[old_g] = c
                if new_g is not None:
                    c = st.gpu_mult.get(new_g, 0)
                    if c == 0:
                        s = by_gpu.get(new_g)
                        if s is None:
                            s = by_gpu[new_g] = _int_set()
                        s.add(uid)
                        if self._is_pending(new_g):
                            st.pending_gpu.add(new_g)
                            st.pending_gpu_count += 1
                    st.gpu_mult[new_g] = c + 1
                st.key_gpu[k] = new_g

    def on_gpu_pending_maybe_changed(self, bid: int) -> None:
        uids = self._by_gpu.get(bid)
        if not uids:
            return
        now = self._is_pending(bid)
        subs = self._subtotals
        if now:
            for uid in uids:
                st = subs[uid]
                if bid not in st.pending_gpu:
                    st.pending_gpu.add(bid)
                    st.pending_gpu_count += 1
        else:
            for uid in uids:
                st = subs[uid]
                if bid in st.pending_gpu:
                    st.pending_gpu.discard(bid)
                    st.pending_gpu_count -= 1

    def subtotal(self, unit: RestoreUnit) -> int:
        st = self._subtotals.get(unit.uid)
        if st is None:
            st = self._track(unit)
        return st.host_count + st.pending_gpu_count

    def total(self, active: dict[int, RestoreUnit]) -> int:
        if len(self._subtotals) > len(active) + 64:
            for uid in [u for u in self._subtotals if u not in active]:
                self.drop_unit(uid)
        tot = 0
        for unit in active.values():
            tot += self.subtotal(unit)
        return tot

    def verify_against_ref(
        self, active: dict[int, RestoreUnit], got_total: int
    ) -> None:
        wb = self.wb
        units = self.units
        ref_total = 0
        for uid, u in active.items():
            want_h = len({b.block_id for b in units.host_members(u)})
            want_g = sum(
                1
                for m in units.gpu_members(u)
                if m.block_id in wb.in_flight or wb._dirty_ref(m)
            )
            st = self._subtotals[uid]
            if st.host_count != want_h or st.pending_gpu_count != want_g:
                raise AssertionError(
                    f"committed subtotal parity uid={uid}: "
                    f"got=({st.host_count},{st.pending_gpu_count}) != "
                    f"ref=({want_h},{want_g})"
                )
            ref_total += want_h + want_g
        if got_total != ref_total:
            raise AssertionError(
                f"committed total parity: got={got_total} != ref={ref_total}"
            )


# ---------------------------------------------------------------------------
# Shared semantic mutation bus: TierIndexHub
# ---------------------------------------------------------------------------


def _admission_index_on() -> bool:
    """``MERLIN_KV_TIER_ADMISSION_INDEX`` (default off): build the shared-prefix
    admission index (``AdmissionPrefixIndex``) at hub construction."""
    try:
        from vllm.merlin.envs import read_registered

        return bool(read_registered("MERLIN_KV_TIER_ADMISSION_INDEX"))
    except Exception:
        return False


class TierIndexHub:
    """Authoritative semantic mutation bus and predicate cache for all indexes."""

    def __init__(
        self,
        gpu_pool: BlockPool,
        host_pool: BlockPool | None,
        tier: BlockTierState,
        units: UnitTable | None,
    ) -> None:
        self.gpu_pool = gpu_pool
        self.host_pool = host_pool
        self.tier = tier
        self.units = units
        self.wb: WriteBack | None = None

        n = gpu_pool.num_gpu_blocks
        self._walker_dirty = bytearray(n)
        self._lane1_elig = bytearray(n)

        self._queue_hooked = hasattr(gpu_pool.free_block_queue, "_index")
        self.free_tree = FreeQueueDirtyTree(n, self._walker_dirty)
        if self._queue_hooked:
            gpu_pool.free_block_queue._index = self.free_tree
            self.free_tree.rebuild_from_queue(gpu_pool.free_block_queue)

        # The shared-prefix admission index is opt-in
        # (``MERLIN_KV_TIER_ADMISSION_INDEX``): no step gain was
        # measured in the INKSWARM24 repro and it carried most of the index
        # module's allocations. Off, ``find_longest_union_hit`` runs its
        # reference finder and no admission cache is kept or invalidated.
        self.admission: AdmissionPrefixIndex | None = (
            AdmissionPrefixIndex(gpu_pool, host_pool, tier, units)
            if _admission_index_on()
            else None
        )
        self.lane1: Lane1BitmapIndex | None = Lane1BitmapIndex(self._lane1_elig)
        self.committed: CommittedRowsIndex | None = None

        # ready_step -> list of (bid, gen) waiting for acked_step to pass.
        self._ready_buckets: dict[int, list[tuple[int, int]]] = {}
        self._last_acked_step = tier.acked_step
        self._last_twin_shadow = tier.twin_shadow
        self._last_retains_fn = tier.retains_fn
        self._retains_tracked = self._check_retains_tracked()

        # Coalesced pending mutation sets.
        self._need_rebuild = True
        self._has_pending = True
        # Moves on every flush that applies anything (and every rebuild): a
        # lazy walk over ``free_tree`` (stage 5 dirty victims) restarts when
        # it moved, since a flush can mark dirty a subtree it skipped clean.
        self.dirty_seq = 0
        self._pending_blocks: set[int] = set()
        self._pending_twin_blocks: set[int] = set()
        self._pending_keys: set[BlockHashWithGroupId] = set()
        self._pending_c_gpu_keys: set[BlockHashWithGroupId] = set()
        self._pending_c_host_keys: set[BlockHashWithGroupId] = set()

    def _check_retains_tracked(self) -> bool:
        fn = self.tier.retains_fn
        if fn is None:
            return True
        if self.units is None:
            return False
        return (
            getattr(fn, "__self__", None) is self.units
            and getattr(fn, "__func__", None) is type(self.units).retains
        )

    @property
    def active(self) -> bool:
        if self.tier.retains_fn is not self._last_retains_fn:
            self._last_retains_fn = self.tier.retains_fn
            self._retains_tracked = self._check_retains_tracked()
            self._need_rebuild = True
            self._has_pending = True
        return self._retains_tracked

    def bind_writeback(self, wb: WriteBack) -> None:
        self.wb = wb
        if self.units is not None:
            self.committed = CommittedRowsIndex(
                wb, self.units, self._walker_dirty
            )
        self._need_rebuild = True
        self._has_pending = True

    # -- pure predicate evaluation (side-effect free) -------------------------
    def _retains_pure(self, block: KVCacheBlock, key: BlockHashWithGroupId) -> bool:
        units = self.units
        if units is None:
            return True
        from vllm.merlin.kv_host_tier_units import GroupKind

        if units._kind.get(get_group_id(key)) is not GroupKind.SLIDING:
            return True
        ku = units._key_units
        if ku.get(key):
            return True
        aliases = self.gpu_pool.cached_block_hashes_by_block.get(block.block_id)
        return bool(aliases) and any(ku.get(k) for k in aliases)

    def _host_holds_foreign_pure(
        self, block: KVCacheBlock, key: BlockHashWithGroupId, cid: int | None
    ) -> bool:
        host = self.host_pool
        if host is None:
            return False
        index = host.cached_block_hash_to_block
        src = self.tier.host_src
        aliases = self.gpu_pool.cached_block_hashes_by_block.get(block.block_id, ())
        for k in (key, *aliases):
            copies = index.get_blocks(k)
            if copies and (
                cid is None or not any(src.get(h.block_id) == cid for h in copies)
            ):
                return True
        return False

    def _host_backs_pure(
        self, block: KVCacheBlock, key: BlockHashWithGroupId, cid: int | None
    ) -> bool:
        host = self.host_pool
        if host is None:
            return False
        index = host.cached_block_hash_to_block
        src = self.tier.host_src
        aliases = self.gpu_pool.cached_block_hashes_by_block.get(block.block_id, ())
        for k in (key, *aliases):
            copies = index.get_blocks(k)
            if not copies:
                return False
            if cid is None:
                return False
            for h in copies:
                if src.get(h.block_id) == cid:
                    break
            else:
                return False
        return True

    def _shadowed_twin_pure(
        self,
        block: KVCacheBlock,
        key: BlockHashWithGroupId,
        stamp: Any,
        cid: int | None,
    ) -> bool:
        tier = self.tier
        if not tier.twin_shadow or cid is None or stamp is None:
            return False
        if stamp.ready_step > tier.acked_step:
            return False
        gpu = self.gpu_pool.cached_block_hash_to_block
        # Algebraic fast path: primary key has no duplicate twin -> False.
        if key not in gpu._dup_ids:
            return False
        aliases = self.gpu_pool.cached_block_hashes_by_block.get(block.block_id, ())
        canon_of = None
        for k in (key, *aliases):
            canon = None
            for twin in gpu.get_blocks(k):
                if (
                    not twin.is_null
                    and tier.is_content_ready(twin)
                    and not tier.is_frontier(twin)
                ):
                    canon = twin
                    break
            if canon is None or canon is block:
                return False
            if canon_of is None:
                canon_of = canon
            elif canon is not canon_of:
                return False
        return True

    def _eval_block(self, bid: int) -> tuple[int, int]:
        """Return ``(walker_dirty, lane1_elig)`` for GPU block ``bid``."""
        block = self.gpu_pool.blocks[bid]
        tier = self.tier
        if block.is_null or bid in tier._demoting:
            return 0, 0
        key = block.block_hash
        if key is None:
            return 0, 0
        elig_groups = tier.eligible_group_ids
        if elig_groups is not None and get_group_id(key) not in elig_groups:
            return 0, 0
        stamp = tier._stamp[bid]
        if stamp is not None and stamp.gen != tier.generation[bid]:
            stamp = None
        if (
            stamp is not None
            and (stamp.producer, stamp.produced_step) in tier._masked
        ):
            return 0, 0
        cid = None if stamp is None or not stamp.cid else stamp.cid
        if (
            tier.retains_fn is not None
            and not self._retains_pure(block, key)
            and not self._host_holds_foreign_pure(block, key, cid)
        ):
            return 0, 0
        if self._host_backs_pure(block, key, cid):
            return 0, 0
        # BlockState.DIRTY confirmed.
        wd = 0 if self._shadowed_twin_pure(block, key, stamp, cid) else 1
        # Lane-1 eligibility: non-null, hashed, unitless, is_dirty, is_ready.
        l1 = 0
        if (
            stamp is not None
            and stamp.ready_step <= tier.acked_step
            and not (bid in tier._live_ids and block.ref_cnt > 0)
            and (self.units is None or not self.units.has_unit(block))
        ):
            l1 = 1
        return wd, l1

    # -- coalesced flush & queries --------------------------------------------
    def _rebuild_all(self) -> None:
        self.dirty_seq += 1
        tier = self.tier
        self._last_acked_step = tier.acked_step
        self._last_twin_shadow = tier.twin_shadow
        self._last_retains_fn = tier.retains_fn
        self._retains_tracked = self._check_retains_tracked()
        self._ready_buckets.clear()
        wd = self._walker_dirty
        l1 = self._lane1_elig
        gen = tier.generation
        acked = tier.acked_step
        stamps = tier._stamp
        for bid in range(len(wd)):
            st = stamps[bid]
            if st is not None and st.gen == gen[bid] and st.ready_step > acked:
                self._ready_buckets.setdefault(st.ready_step, []).append(
                    (bid, st.gen)
                )
            w, e = self._eval_block(bid)
            wd[bid] = w
            l1[bid] = e
        if self._queue_hooked:
            self.free_tree.rebuild_from_queue(self.gpu_pool.free_block_queue)
        if self.lane1 is not None:
            self.lane1.rebuild_bitmaps()
        if self.committed is not None:
            self.committed.clear()
        self._pending_blocks.clear()
        self._pending_twin_blocks.clear()
        self._pending_keys.clear()
        self._pending_c_gpu_keys.clear()
        self._pending_c_host_keys.clear()
        self._need_rebuild = False
        self._has_pending = False

    def _drain_ready_buckets(self, new_acked: int) -> None:
        if not self._ready_buckets:
            return
        gen = self.tier.generation
        due = [rs for rs in self._ready_buckets if rs <= new_acked]
        for rs in due:
            for bid, g in self._ready_buckets.pop(rs):
                if gen[bid] == g:
                    self._pending_twin_blocks.add(bid)
                    if self.admission is not None:
                        self.admission.invalidate_gpu_block(bid)

    def flush(self) -> None:
        tier = self.tier
        if (
            tier.twin_shadow != self._last_twin_shadow
            or tier.retains_fn is not self._last_retains_fn
        ):
            self._need_rebuild = True
            self._has_pending = True
        if tier.acked_step != self._last_acked_step:
            if tier.acked_step < self._last_acked_step:
                self._need_rebuild = True
            else:
                self._drain_ready_buckets(tier.acked_step)
            self._last_acked_step = tier.acked_step
            self._has_pending = True
        if not self._has_pending:
            return
        self.dirty_seq += 1
        if self._need_rebuild:
            self._rebuild_all()
            return
        pblocks = self._pending_blocks
        ptwin = self._pending_twin_blocks
        pkeys = self._pending_keys
        gpu_blocks = self.gpu_pool.blocks
        gpu_aliases = self.gpu_pool.cached_block_hashes_by_block
        gpu_map = self.gpu_pool.cached_block_hash_to_block
        if ptwin:
            for bid in ptwin:
                pblocks.add(bid)
                b = gpu_blocks[bid]
                if b.block_hash is not None:
                    pkeys.add(b.block_hash)
                als = gpu_aliases.get(bid)
                if als:
                    pkeys.update(als)
            ptwin.clear()
        if pkeys:
            for k in pkeys:
                for b in gpu_map.get_blocks(k):
                    pblocks.add(b.block_id)
            pkeys.clear()
        committed = self.committed
        if committed is not None:
            if self._pending_c_host_keys:
                committed.on_host_keys_changed(self._pending_c_host_keys)
                self._pending_c_host_keys.clear()
            if self._pending_c_gpu_keys:
                committed.on_gpu_keys_changed(self._pending_c_gpu_keys)
                self._pending_c_gpu_keys.clear()
        else:
            self._pending_c_host_keys.clear()
            self._pending_c_gpu_keys.clear()
        if pblocks:
            wd = self._walker_dirty
            l1 = self._lane1_elig
            ft = self.free_tree if self._queue_hooked else None
            lane1 = self.lane1
            for bid in pblocks:
                new_w, new_e = self._eval_block(bid)
                if new_w != wd[bid]:
                    wd[bid] = new_w
                    if ft is not None:
                        ft.set_dirty(bid, new_w)
                    if committed is not None:
                        committed.on_gpu_pending_maybe_changed(bid)
                if new_e != l1[bid]:
                    l1[bid] = new_e
                    if lane1 is not None:
                        lane1.on_elig_changed(bid, new_e)
            pblocks.clear()
        self._has_pending = False

    def is_walker_dirty(self, block: KVCacheBlock) -> bool:
        if self._has_pending or self.tier.acked_step != self._last_acked_step:
            self.flush()
        return bool(self._walker_dirty[block.block_id])

    def free_queue_reach(self, base: int, credits: int) -> int | None:
        if not self._queue_hooked:
            return None
        self.flush()
        return self.free_tree.reach(base, credits)

    def free_queue_first_dirty_pos(
        self, limit: int | None = None
    ) -> int | None:
        if not self._queue_hooked:
            return None
        self.flush()
        return self.free_tree.first_dirty_pos(limit)

    # -- authoritative mutation hooks -----------------------------------------
    def on_pool_key_added(
        self, pool: BlockPool, block: KVCacheBlock, key: BlockHashWithGroupId
    ) -> None:
        self._pending_keys.add(key)
        if pool is self.gpu_pool:
            self._pending_blocks.add(block.block_id)
            self._pending_c_gpu_keys.add(key)
        else:
            self._pending_c_host_keys.add(key)
        self._has_pending = True
        if self.admission is not None:
            self.admission.invalidate_key(key)

    def on_pool_keys_removed(
        self,
        pool: BlockPool,
        block: KVCacheBlock,
        removed: Sequence[BlockHashWithGroupId],
    ) -> None:
        if pool is self.gpu_pool:
            self._pending_blocks.add(block.block_id)
            if removed:
                self._pending_keys.update(removed)
                self._pending_c_gpu_keys.update(removed)
                if self.admission is not None:
                    self.admission.invalidate_keys(removed)
        elif removed:
            self._pending_keys.update(removed)
            self._pending_c_host_keys.update(removed)
            if self.admission is not None:
                self.admission.invalidate_keys(removed)
        self._has_pending = True

    def on_pool_reset(self, pool: BlockPool) -> None:
        self._need_rebuild = True
        self._has_pending = True
        if self.admission is not None:
            self.admission.clear()
        if self.committed is not None:
            self.committed.clear()
        if pool is self.gpu_pool and self._queue_hooked:
            self.free_tree.rebuild_from_queue(self.gpu_pool.free_block_queue)

    def on_gpu_frontier_ref_changed(self, block: KVCacheBlock) -> None:
        bid = block.block_id
        self._pending_twin_blocks.add(bid)
        if block.block_hash is not None:
            self._pending_c_gpu_keys.add(block.block_hash)
        als = self.gpu_pool.cached_block_hashes_by_block.get(bid)
        if als:
            self._pending_c_gpu_keys.update(als)
        self._has_pending = True

    def on_acked_step(self, new_acked: int) -> None:
        if new_acked > self._last_acked_step:
            self._drain_ready_buckets(new_acked)
            self._last_acked_step = new_acked
            self._has_pending = True

    def on_masked(self, bids: Sequence[int]) -> None:
        for bid in bids:
            self._pending_twin_blocks.add(bid)
            if self.admission is not None:
                self.admission.invalidate_gpu_block(bid)
        if bids:
            self._has_pending = True

    def on_stamp_changed(self, bid: int, stamp: Any) -> None:
        if stamp.ready_step > self.tier.acked_step:
            self._ready_buckets.setdefault(stamp.ready_step, []).append(
                (bid, stamp.gen)
            )
        self._pending_twin_blocks.add(bid)
        self._has_pending = True
        if self.admission is not None:
            self.admission.invalidate_gpu_block(bid)

    def on_stamp_dropped(self, bid: int) -> None:
        self._pending_twin_blocks.add(bid)
        self._has_pending = True
        if self.admission is not None:
            self.admission.invalidate_gpu_block(bid)

    def on_block_gen_bumped(self, bid: int) -> None:
        self._pending_blocks.add(bid)
        self._has_pending = True

    def on_demote_changed(self, bids: Iterable[int]) -> None:
        self._pending_blocks.update(bids)
        self._has_pending = True

    def on_host_src_changed(self, host_bid: int) -> None:
        if self.host_pool is None:
            return
        block = self.host_pool.blocks[host_bid]
        if block.block_hash is not None:
            self._pending_keys.add(block.block_hash)
            self._has_pending = True
        als = self.host_pool.cached_block_hashes_by_block.get(host_bid)
        if als:
            self._pending_keys.update(als)
            self._has_pending = True

    def on_host_keys_removed(
        self, block: KVCacheBlock, contested: Iterable[BlockHashWithGroupId]
    ) -> None:
        keys = tuple(contested)
        if keys:
            self._pending_keys.update(keys)
            self._pending_c_host_keys.update(keys)
            self._has_pending = True
            if self.admission is not None:
                self.admission.invalidate_keys(keys)
        if self.admission is not None:
            self.admission.invalidate_host_block(block)

    def on_live_ids_changed(self, diff_bids: Iterable[int]) -> None:
        gpu_blocks = self.gpu_pool.blocks
        gpu_aliases = self.gpu_pool.cached_block_hashes_by_block
        for bid in diff_bids:
            self._pending_twin_blocks.add(bid)
            b = gpu_blocks[bid]
            if b.block_hash is not None:
                self._pending_c_gpu_keys.add(b.block_hash)
            als = gpu_aliases.get(bid)
            if als:
                self._pending_c_gpu_keys.update(als)
        self._has_pending = True

    def on_tier_reset(self) -> None:
        self._need_rebuild = True
        self._has_pending = True
        self._ready_buckets.clear()
        if self.admission is not None:
            self.admission.clear()
        if self.committed is not None:
            self.committed.clear()

    def on_key_unit_presence(
        self, key: BlockHashWithGroupId, has_unit: bool
    ) -> None:
        del has_unit
        self._pending_keys.add(key)
        self._has_pending = True
        if self.host_pool is not None:
            for h in self.host_pool.cached_block_hash_to_block.get_blocks(key):
                if self.admission is not None:
                    self.admission.invalidate_host_block(h)

    def on_unit_dropped(self, uid: int) -> None:
        if self.committed is not None:
            self.committed.drop_unit(uid)

    def on_host_visible_changed(self, blocks: Iterable[KVCacheBlock]) -> None:
        for b in blocks:
            if self.admission is not None:
                self.admission.invalidate_host_block(b)

    def on_units_reset(self) -> None:
        self._need_rebuild = True
        self._has_pending = True
        if self.admission is not None:
            self.admission.clear()
        if self.committed is not None:
            self.committed.clear()

    def on_inflight_changed(self, bids: Iterable[int]) -> None:
        if self.committed is not None:
            for bid in bids:
                self.committed.on_gpu_pending_maybe_changed(bid)

    def on_writeback_reset(self) -> None:
        if self.committed is not None:
            self.committed.clear()
        if self.lane1 is not None:
            self.lane1.reset()

    # -- SingleTypeKVCacheManager hooks ---------------------------------------
    def on_fa_table_extended(
        self, gid: int, rid: str, req_blocks: Sequence[KVCacheBlock], old_len: int
    ) -> None:
        if self.lane1 is not None:
            self.lane1.on_table_extended(gid, rid, req_blocks, old_len)

    def on_fa_table_replaced(
        self,
        gid: int,
        rid: str,
        pos: int,
        old_block: KVCacheBlock,
        new_block: KVCacheBlock,
    ) -> None:
        if self.lane1 is not None:
            self.lane1.on_table_replaced(gid, rid, pos, old_block, new_block)

    def on_fa_table_freed(self, gid: int, rid: str) -> None:
        if self.lane1 is not None:
            self.lane1.on_table_freed(gid, rid)

    def on_step_pub_block(self, block: KVCacheBlock) -> None:
        if self.admission is not None:
            self.admission.on_step_pub_block(block)

    def on_step_pub_cleared(self, block_ids: Iterable[int]) -> None:
        if self.admission is not None:
            self.admission.on_step_pub_cleared(block_ids)

    def on_step_cached_hash(self, key: BlockHashWithGroupId) -> None:
        if self.admission is not None:
            self.admission.on_step_cached_hash(key)

    def on_step_cached_cleared(self, keys: Iterable[BlockHashWithGroupId]) -> None:
        if self.admission is not None:
            self.admission.on_step_cached_cleared(keys)


def attach_index_hub(
    gpu_pool: BlockPool,
    host_pool: BlockPool | None,
    tier: BlockTierState,
    units: UnitTable | None,
) -> TierIndexHub:
    """Create and attach a ``TierIndexHub`` to pools, tier state and units."""
    hub = TierIndexHub(gpu_pool, host_pool, tier, units)
    tier._index_hub = hub
    gpu_pool._tier_observer = hub
    if host_pool is not None:
        host_pool._tier_observer = hub
    if units is not None:
        units._index_hub = hub
    return hub


__all__ = [
    "AdmissionPrefixIndex",
    "CommittedRowsIndex",
    "FreeQueueDirtyTree",
    "Lane1BitmapIndex",
    "SparseGroupLayout",
    "TierIndexHub",
    "assert_plan_parity",
    "attach_index_hub",
]
