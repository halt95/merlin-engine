# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NVMe KV tier card KVD-7: GDN endpoint compaction on disk.

A GDN (recurrent) page occupies a padded slot in the arena: the pool pads the
mamba page up to the attention page (2.25 MiB with the QSA indexer), while the
state itself (SSM + conv + RecoverSSM record) is ``MambaSpec.state_content_size_bytes``
(1.20 MiB). KVD-1 stores every arena tensor slice whole. This module stores
only the state prefix of the slices a ``CompactSpec`` names, and puts the
padding back as zeros on read.

Lossless contract. The decoded STATE is bitwise equal to what was written: the
stored extent is ``used`` rounded UP to 4 KiB (so reads and writes stay O_DIRECT
aligned), which never cuts into the state. What is dropped is the padding past
that extent, which the model never reads (the states are packed from byte 0 of
the page; mooncake's layout code relies on the same ``content_bytes`` rule).
Two knobs make the padding question observable instead of assumed:
  * ``audit_tail``: count rows whose dropped padding was not all zero (the arena
    can hold stale bytes of a previous owner of that block id);
  * ``strict``: such a row is stored WHOLE in the plain store, so the decoded row
    is bitwise equal to the source across its full length (compaction is then
    only taken when it is lossless over every byte).

Layout of the two stores. A key of a group that the spec names goes to a compact
``DiskRowStore`` (own namespace dir: the plain namespace fields plus the compact
layout digest, so a changed spec can never read old rows). Every other key goes
to the plain store, unchanged (the plain namespace is NOT altered, so a cache
written with compaction off is still read with it on). ``CompactRowStore`` has
the ``DiskRowStore`` interface, so the serial path and the fused restore use it as a
drop-in. Sub-switch: ``MERLIN_KV_DISK_TIER__COMPACT`` (default off).

Imports only stdlib and the store module (no torch at import).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from vllm.merlin import kv_disk_tier_store as kds

COMPACT_ENV = "MERLIN_KV_DISK_TIER__COMPACT"
COMPACT_STRICT_ENV = "MERLIN_KV_DISK_TIER__COMPACT_STRICT"
COMPACT_AUDIT_ENV = "MERLIN_KV_DISK_TIER__COMPACT_AUDIT"
COMPACT_FORMAT = 1
RowKey = kds.RowKey


def _strict_switch(name: str, environ: Mapping[str, str]) -> bool:
    raw = environ.get(name)
    if raw is None or raw == "":
        return False
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    return raw == "1"


def compact_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Sub-switch. Needs the disk tier on; a bad value or a missing tier is a boot error."""
    env = os.environ if environ is None else environ
    on = _strict_switch(COMPACT_ENV, env)
    if on:
        gib = env.get("MERLIN_KV_DISK_TIER_GIB", "0")
        if not (gib.isascii() and gib.isdigit()) or int(gib) <= 0:
            raise ValueError(f"{COMPACT_ENV}=1 requires MERLIN_KV_DISK_TIER_GIB > 0")
    return on


def compact_strict(environ: Mapping[str, str] | None = None) -> bool:
    return _strict_switch(COMPACT_STRICT_ENV, os.environ if environ is None else environ)


def compact_audit(environ: Mapping[str, str] | None = None) -> bool:
    return _strict_switch(COMPACT_AUDIT_ENV, os.environ if environ is None else environ)


def stored_extent(used: int, full: int) -> int:
    """Bytes of a tensor slice that are stored: ``used`` rounded up to 4 KiB, never past the slice."""
    if used <= 0:
        raise ValueError(f"used bytes must be positive, got {used}")
    return min(int(full), kds._round_up(int(used)))


@dataclass(frozen=True)
class CompactSpec:
    """``gid -> per-tensor used bytes`` (None = store that tensor whole).

    Build it from the GDN groups' ``MambaSpec.state_content_size_bytes``; the
    tuple has one entry per arena tensor, in ``RowLayout`` order."""

    used: Mapping[int, tuple[int | None, ...]]

    def __post_init__(self) -> None:
        norm: dict[int, tuple[int | None, ...]] = {}
        for gid, per in self.used.items():
            t = tuple(None if u is None else int(u) for u in per)
            if any(u is not None and u <= 0 for u in t):
                raise ValueError(f"group {gid}: used bytes must be positive or None")
            if all(u is None for u in t):
                continue
            norm[int(gid)] = t
        object.__setattr__(self, "used", norm)

    @property
    def gids(self) -> frozenset[int]:
        return frozenset(self.used)

    def extents(self, gid: int, layout: kds.RowLayout) -> tuple[int, ...]:
        """Stored bytes per tensor of a row of ``gid`` (the slice length where it is not compacted)."""
        per = self.used[gid]
        lens = layout.lens
        if len(per) != len(lens):
            raise ValueError(f"group {gid}: spec has {len(per)} tensors, layout {len(lens)}")
        out = []
        for u, n in zip(per, lens):
            if u is not None and u > n:
                raise ValueError(f"group {gid}: used {u} exceeds tensor slice {n}")
            out.append(n if u is None else stored_extent(u, n))
        return tuple(out)

    def compact_layout(self, gid: int, layout: kds.RowLayout) -> kds.RowLayout:
        ext = self.extents(gid, layout)
        return kds.RowLayout(tuple((n, "uint8", (e,), e) for (n, _, _, _), e in zip(layout.tensors, ext)))

    def saved_file_bytes(self, gid: int, layout: kds.RowLayout) -> int:
        """Bytes one compacted row of ``gid`` saves on disk (file size, header included)."""
        if gid not in self.used:
            return 0
        return layout.file_bytes - self.compact_layout(gid, layout).file_bytes

    def row_file_bytes(self, gid: int, layout: kds.RowLayout) -> int:
        """On-disk bytes of a row of ``gid`` (the figure the spill budget should take)."""
        if gid not in self.used:
            return layout.file_bytes
        return self.compact_layout(gid, layout).file_bytes

    @property
    def digest(self) -> str:
        body = json.dumps({str(g): list(self.used[g]) for g in sorted(self.used)}, sort_keys=True)
        return hashlib.sha256(f"{COMPACT_FORMAT}:{body}".encode()).hexdigest()[:32]


def compact_spec_from_groups(groups: Mapping[int, tuple[int, Iterable[str]]],
                             tensor_layers: Mapping[str, Iterable[str]],
                             layout: kds.RowLayout) -> CompactSpec:
    """Build the spec from the engine's own numbers (what ``collect_ns_fields`` has at hand).

    ``groups``: ``gid -> (state_content_size_bytes, layer names)`` for every GDN/mamba group
    (``MambaSpec.state_content_size_bytes``). ``tensor_layers``: arena tensor name -> the layers
    that share it (``KVCacheTensor.layers``). For a row of group g, the slice of an arena tensor
    that one of g's layers lives in is that layer's page: only its state prefix is kept. Slices of
    tensors none of g's layers use are left whole (conservative: not the card's saving).
    Raises when a state is larger than its slice (the page layout is not what this assumes)."""
    names = [t[0] for t in layout.tensors]
    lens = layout.lens
    used: dict[int, tuple[int | None, ...]] = {}
    for gid, (state_bytes, layer_names) in groups.items():
        layers = set(layer_names)
        per: list[int | None] = []
        for n, ln in zip(names, lens):
            if layers & set(tensor_layers.get(n, ())):
                if state_bytes > ln:
                    raise ValueError(f"group {gid}: state {state_bytes} B exceeds arena tensor {n} slice {ln} B")
                per.append(int(state_bytes))
            else:
                per.append(None)
        used[int(gid)] = tuple(per)
    return CompactSpec(used)


def _is_zero(view: memoryview) -> bool:
    if len(view) == 0:
        return True
    try:
        import torch

        return not bool(torch.frombuffer(view, dtype=torch.uint8).any())
    except Exception:  # noqa: BLE001 - torch absent or a read-only buffer: bytes path
        return not any(bytes(view))


def _zero_fill(view: memoryview) -> None:
    n = len(view)
    if n:
        ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(view)), 0, n)


class _Part:
    __slots__ = ("txn", "kind", "expect", "got", "ok", "failed", "nbytes", "seconds", "row_ms")

    def __init__(self, txn: int, kind: str, expect: int) -> None:
        self.txn, self.kind, self.expect, self.got = txn, kind, expect, 0
        self.ok: list[RowKey] = []
        self.failed: dict[RowKey, str] = {}
        self.nbytes = 0
        self.seconds = 0.0
        self.row_ms: list[float] = []


class CompactRowStore:
    """``DiskRowStore`` interface over a plain store plus one compact store per distinct compact layout."""

    def __init__(self, root: str, ns_fields: Mapping[str, object], rank: int, layout: kds.RowLayout,
                 spec: CompactSpec, *, strict: bool = False, audit_tail: bool | None = None,
                 **store_kw: Any) -> None:
        self.root, self.rank, self.layout, self.spec = root, int(rank), layout, spec
        self.strict = bool(strict)
        self.audit_tail = self.strict if audit_tail is None else bool(audit_tail)
        self.mode = store_kw.get("mode", "rw")
        self.persist = store_kw.get("persist", True)
        self.plain = kds.DiskRowStore(root, ns_fields, rank, layout, **store_kw)
        self.ns16, self.ns_dir = self.plain.ns16, self.plain.ns_dir
        self._ext: dict[int, tuple[int, ...]] = {g: spec.extents(g, layout) for g in spec.gids}
        self._cl: dict[int, str] = {}  # gid -> compact layout digest
        self._cstores: dict[str, kds.DiskRowStore] = {}
        for g in sorted(spec.gids):
            cl = spec.compact_layout(g, layout)
            if cl.digest not in self._cstores:
                f = dict(ns_fields)
                f["gdn_compact_format"] = COMPACT_FORMAT
                f["gdn_compact_layout"] = cl.digest
                self._cstores[cl.digest] = kds.DiskRowStore(root, f, rank, cl, **store_kw)
            self._cl[g] = cl.digest
        self._lock = threading.Lock()
        self._in_compact: set[RowKey] = set()
        self._in_plain: set[RowKey] = set()
        self._parts: dict[tuple[str, int], _Part] = {}
        self._ready: list[kds.TxnResult] = []  # results of txns that needed no I/O (all deduped / empty)
        self._tails: dict[int, dict[RowKey, list[tuple[memoryview, int]]]] = {}
        self._stats = {k: 0 for k in ("compact_rows_written", "compact_rows_read", "compact_bytes_saved",
                                      "compact_fallback_rows", "tail_nonzero_rows", "tail_checked_rows",
                                      "dedupe_cross")}

    # -- helpers
    def _stores(self) -> list[kds.DiskRowStore]:
        return [self.plain, *self._cstores.values()]

    @property
    def direct(self) -> bool:
        return self.plain.direct and all(s.direct for s in self._cstores.values())

    def row_path(self, key: RowKey) -> str:
        k = kds._norm_key(key)
        with self._lock:
            if k in self._in_compact:
                return self._cstores[self._cl[k[0]]].row_path(k)
        return self.plain.row_path(k)

    # -- open
    def open(self) -> kds.RankOpenReport:
        reps = [(s, s.open()) for s in self._stores()]
        present: set[RowKey] = set()
        tmp = bad = nbytes = 0
        statuses = []
        reasons = []
        for s, r in reps:
            statuses.append(r.status)
            if r.reason:
                reasons.append(f"{'plain' if s is self.plain else 'compact'}:{r.reason}")
            present |= r.present_keys
            nbytes += r.bytes
            tmp += r.tmp_deleted
            bad += r.bad_rows_deleted
            with self._lock:
                if s is self.plain:
                    self._in_plain |= r.present_keys
                else:
                    self._in_compact |= r.present_keys
        if "refused" in statuses:
            status = "refused"
        elif all(x == "new" for x in statuses):
            status = "new"
        else:
            status = "accepted"
        rep0 = reps[0][1]
        return kds.RankOpenReport(rep0.ns16, status, "; ".join(reasons), present, nbytes,
                                  all(r.direct for _, r in reps), tmp, bad)

    # -- writes
    def submit_write(self, txn: int, items: Sequence[tuple[RowKey, list[memoryview]]]) -> None:
        plain_items: list = []
        comp_items: dict[str, list] = {}
        pre_ok: list[RowKey] = []
        for key, bufs in items:
            k = kds._norm_key(key)
            gid = k[0]
            views = [kds._as_bytes_view(b) for b in bufs]
            with self._lock:
                held = k in self._in_compact or k in self._in_plain
                where_plain = k in self._in_plain
            if held and (gid in self.spec.used):
                # Content addressed: an existing row of this key (either store) is the same row.
                with self._lock:
                    self._stats["dedupe_cross"] += 1
                pre_ok.append(k)
                continue
            if gid not in self.spec.used or where_plain:
                plain_items.append((k, views))
                continue
            ext = self._ext[gid]
            if self.audit_tail:
                dirty = False
                for v, e in zip(views, ext):
                    if len(v) > e and not _is_zero(v[e:]):
                        dirty = True
                        break
                with self._lock:
                    self._stats["tail_checked_rows"] += 1
                    if dirty:
                        self._stats["tail_nonzero_rows"] += 1
                if dirty and self.strict:
                    with self._lock:
                        self._stats["compact_fallback_rows"] += 1
                    plain_items.append((k, views))
                    continue
            comp_items.setdefault(self._cl[gid], []).append((k, [v[:e] for v, e in zip(views, ext)]))
        expect = (1 if plain_items else 0) + len(comp_items)
        part = _Part(int(txn), "write", expect)
        part.ok.extend(pre_ok)
        with self._lock:
            if ("write", part.txn) in self._parts:
                raise ValueError(f"write txn {txn} already in flight")
            self._parts[("write", part.txn)] = part
            if expect == 0:
                self._ready.append(self._finish_part_locked(part))
                return
        try:
            if plain_items:
                self.plain.submit_write(txn, plain_items)
            for dg, its in comp_items.items():
                self._cstores[dg].submit_write(txn, its)
        except Exception:
            with self._lock:
                self._parts.pop(("write", part.txn), None)
            raise

    # -- reads
    def submit_read(self, txn: int, items: Sequence[tuple[RowKey, list[memoryview]]]) -> None:
        plain_items: list = []
        comp_items: dict[str, list] = {}
        tails: dict[RowKey, list[tuple[memoryview, int]]] = {}
        for key, bufs in items:
            k = kds._norm_key(key)
            views = [kds._as_bytes_view(b) for b in bufs]
            with self._lock:
                compact = k in self._in_compact
            if not compact:
                plain_items.append((k, views))
                continue
            ext = self._ext[k[0]]
            comp_items.setdefault(self._cl[k[0]], []).append((k, [v[:e] for v, e in zip(views, ext)]))
            tails[k] = [(v[e:], e) for v, e in zip(views, ext) if len(v) > e]
        expect = (1 if plain_items else 0) + len(comp_items)
        part = _Part(int(txn), "read", expect)
        with self._lock:
            if ("read", part.txn) in self._parts:
                raise ValueError(f"read txn {txn} already in flight")
            self._parts[("read", part.txn)] = part
            if tails:
                self._tails[part.txn] = tails
            if expect == 0:
                self._ready.append(self._finish_part_locked(part))
                return
        try:
            if plain_items:
                self.plain.submit_read(txn, plain_items)
            for dg, its in comp_items.items():
                self._cstores[dg].submit_read(txn, its)
        except Exception:
            with self._lock:
                self._parts.pop(("read", part.txn), None)
                self._tails.pop(part.txn, None)
            raise

    # -- give up
    def cancel(self, kind: str, txn: int) -> bool:
        """See ``DiskRowStore.cancel``: each store ends its part, ``poll()`` joins them as ever."""
        return any([s.cancel(kind, txn) for s in self._stores()])

    def take_late(self) -> list[tuple[str, int, RowKey, str]]:
        out = []
        for s in self._stores():
            for kind, txn, k, why in s.take_late():
                if kind == "write" and not why:  # it is on disk after all: a delete must find its store
                    with self._lock:
                        (self._in_plain if s is self.plain else self._in_compact).add(k)
                out.append((kind, txn, k, why))
        return out

    # -- delete
    def queue_delete(self, keys: Iterable[RowKey]) -> None:
        """See ``DiskRowStore.queue_delete``. The row is unknown here from now on, so a later write
        of it goes to its store (which knows what became of the delete) and is no duplicate."""
        plain_k, comp_k = [], {}
        with self._lock:
            for key in keys:
                k = kds._norm_key(key)
                if k in self._in_compact:
                    comp_k.setdefault(self._cl[k[0]], []).append(k)
                    self._in_compact.discard(k)
                else:
                    plain_k.append(k)
                    self._in_plain.discard(k)
        if plain_k:
            self.plain.queue_delete(plain_k)
        for dg, ks in comp_k.items():
            self._cstores[dg].queue_delete(ks)

    def run_deletes(self) -> None:
        for s in self._stores():
            s.run_deletes()

    def delete(self, keys: Iterable[RowKey]) -> None:
        self.queue_delete(keys)
        self.run_deletes()

    # -- poll
    def _finish_part_locked(self, part: _Part) -> kds.TxnResult:
        self._parts.pop((part.kind, part.txn), None)
        return kds.TxnResult(part.txn, part.kind, part.ok, part.failed, part.nbytes, part.seconds, part.row_ms)

    def poll(self) -> list[kds.TxnResult]:
        with self._lock:
            done, self._ready = self._ready, []
        for s in self._stores():
            for r in s.poll():
                is_compact = s is not self.plain
                with self._lock:
                    part = self._parts.get((r.kind, r.txn))
                    if part is None:
                        done.append(r)  # not ours (should not happen); pass through
                        continue
                    part.got += 1
                    part.ok.extend(r.ok_keys)
                    part.failed.update(r.failed_keys)
                    part.nbytes += r.bytes
                    part.seconds = max(part.seconds, r.seconds)
                    part.row_ms.extend(r.row_ms)
                    if is_compact:
                        if r.kind == "write":
                            self._in_compact.update(r.ok_keys)
                            for k in r.ok_keys:
                                self._stats["compact_rows_written"] += 1
                                self._stats["compact_bytes_saved"] += self.spec.saved_file_bytes(k[0], self.layout)
                        else:
                            self._stats["compact_rows_read"] += len(r.ok_keys)
                    elif r.kind == "write":
                        self._in_plain.update(r.ok_keys)
                    if part.got < part.expect:
                        continue
                    tails = self._tails.pop(part.txn, None) if part.kind == "read" else None
                    res = self._finish_part_locked(part)
                if tails:
                    for k in res.ok_keys:
                        for tv, _ in tails.get(k, ()):
                            _zero_fill(tv)
                done.append(res)
        return done

    def wait_idle(self, timeout: float | None = None) -> bool:
        return all(s.wait_idle(timeout) for s in self._stores())

    def stats(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in self._stores():
            for k, v in s.stats().items():
                out[k] = out.get(k, 0) + v
        with self._lock:
            out.update(self._stats)
        out["direct"] = 1 if self.direct else 0
        return out

    def close(self, wipe: bool = False, *, until: float | None = None) -> bool:
        end = time.monotonic() + kds.CLOSE_WAIT_S if until is None else until
        return all([s.close(wipe, until=end) for s in self._stores()])
