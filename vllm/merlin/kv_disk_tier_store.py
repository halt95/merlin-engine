# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Merlin NVMe KV tier, card KVD-1: on-disk row store and unit index.

A pure library: nothing in the engine imports it yet (cards KVD-2+ wire it).
Design: sections 2.1-2.4 and 4 of the NVMe KV tier design (KVD-1).

Layout under ``<kv-disk-dir>``::

    merlin-kv/<model_slug>-<ns16>/
      NAMESPACE.json                      # canonical namespace fields (0600), checked on open
      units/<hh>/<unit_id_hex>.unit       # CBOR manifest, written only after every rank's rows are durable
      r<rank>/LAYOUT.json                 # per-rank tensor layout + digest
      r<rank>/g<gid>/<hh>/<hash_hex>.row  # 4 KiB header + payload (each tensor slice padded to 4 KiB)
    merlin-kv/<model_slug>-<ns16>.lock    # held by the one server that writes there (``NamespaceLock``)

``DiskRowStore`` is the worker side (one per rank, owns the row files, does
O_DIRECT ``preadv``/``pwritev`` on its own read and write threads).
``DiskUnitIndex`` is the scheduler side (manifests, refcounts, whole-unit LRU
under a per-rank byte bound, the daily write budget). It never touches row
files: rows to delete are returned for the workers.

Import-light on purpose: stdlib + blake3 at import; torch only inside
``aligned_empty``/``row_iov``; cbor2 only inside the index. Never imports CUDA.

CPU-only storage benchmark::

    python -m vllm.merlin.kv_disk_tier_store bench --dir D --row-mib 24 --rows 200 \\
        --ranks 1,2 --threads 1,2,4 --write [--sustain-s 300] [--sustain-max-gib 150]

prints one ``KVDBENCH`` line per (ranks, threads) (burst figures) and, with
``--write``, one ``KVDBENCH-SUSTAIN`` line per ranks value: sustained writes
beyond any SLC cache (DRAM-less drives can collapse), steady-state GB/s next
to the burst GB/s.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import json
import logging
import mmap
import os
import queue
import shutil
import stat
import struct
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import blake3

if TYPE_CHECKING:
    import torch

FORMAT_VERSION = 1
HEADER_BYTES = 4096
ALIGN = 4096
NS_REQUIRED = ("format_version", "engine_version", "engine_git_sha", "model_config_sha256",
               "weights_index_sha256", "quant_config_sha256", "kv_scales_sha256", "drafter_identity",
               "kv_cache_dtype", "block_size", "hash_block_size", "hash_algo", "none_hash_hex",
               "kv_groups", "tp_size", "pp_size", "recoverssm", "mamba_cache_mode", "mamba_ssm_dtype",
               "spec_tokens", "device_capability")
RowKey = tuple[int, bytes]  # (group_id, block_hash bytes) == BlockHashWithGroupId's parts
# Read failures that say the row on disk is gone or wrong. Every other reason (a timeout, a failed
# upload, a closing store) says nothing about the file.
ROW_LOST = frozenset({"verify", "short", "missing", "header"})
# What a read of an open row returns when the drive or the filesystem cannot give its bytes back.
MEDIA_ERRNOS = frozenset({errno.EIO, errno.ENODATA, errno.EBADMSG,
                          getattr(errno, "EUCLEAN", errno.EIO)})
# Rows of a cancelled txn: never started (the buffer was not touched and never will be), or inside a
# system call that nothing can stop: the buffer stays in use until ``take_late`` names the row.
ROW_CANCELLED, ROW_BUSY = "cancelled", "busy"
CLOSE_WAIT_S = 5.0  # close() waits this long in all for the I/O threads

MAGIC = b"MKVROW01"
MANIFEST_VERSION = 1
TOP_DIR = "merlin-kv"
NAMESPACE_FILE = "NAMESPACE.json"
LAYOUT_FILE = "LAYOUT.json"
UNITS_DIR = "units"
ROW_SUFFIX = ".row"
UNIT_SUFFIX = ".unit"
TMP_MARK = ".tmp"
LOCK_SUFFIX = ".lock"  # <root>/merlin-kv/<namespace>.lock, beside the folder
# The namespace fields that a compact store (kv_disk_tier_compact) adds to those of its plain store.
COMPACT_NS_FIELDS = ("gdn_compact_format", "gdn_compact_layout")
BOOT_PROBE_SALT = "bootprobe"  # ``ns_salt`` of the short-lived folder that --kv-disk-probe writes
NS_SALT_ENV = "MERLIN_KV_DISK_TIER__NS_SALT"
RESERVE_ENV = "MERLIN_KV_DISK_TIER__RESERVE_GIB"
DEFAULT_RESERVE_GIB = 16.0
GIB = 1 << 30
DAY_S = 86400.0
BUDGET_FILE = "WRITE-BUDGET.json"  # in <root>/merlin-kv/: bytes written today (UTC), shared by every namespace under the dir
BUDGET_VERSION = 1
BUDGET_FLUSH_S = 5.0  # the budget file is rewritten at most this often ...
BUDGET_FLUSH_BYTES = 256 << 20  # ... or once this much has been spent since the last write

logger = logging.getLogger(__name__)  # plain logging: this module must import without torch or vllm.logger
MAX_HASH_BYTES = 64

# Row header: fixed part, then a table of (offset_in_ALIGN_units u32, len u32) per tensor.
_HDR = struct.Struct("<8sIIQ32s32sIIIH2x64s32s40s")
_TABLE_OFF = 256
_ENT = struct.Struct("<II")
MAX_TENSORS = (HEADER_BYTES - _TABLE_OFF) // _ENT.size
# Filesystems whose "O_DIRECT" is still host memory (page cache in the LXC memory cgroup).
_MEMORY_FS = frozenset({"tmpfs", "ramfs", "devtmpfs", "hugetlbfs"})
_ZEROS = bytes(ALIGN)

assert _HDR.size <= _TABLE_OFF


def _round_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def _b3() -> Any:
    return blake3.blake3(max_threads=blake3.blake3.AUTO)


# --------------------------------------------------------------------------- namespace / layout


def _canon(obj: Any) -> Any:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return bytes(obj).hex()
    if isinstance(obj, Mapping):
        return {str(k): _canon(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_canon(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_canon(x) for x in obj), key=lambda v: json.dumps(v, sort_keys=True))
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    return str(obj)


def canonical_ns_fields(fields: Mapping[str, object]) -> dict[str, Any]:
    """Canonical (JSON-ready) namespace fields. Every NS_REQUIRED field must be
    present and not None, else KeyError(<field>). Extra fields (``model_slug``,
    ``ns_salt``) are hashed too."""
    for name in NS_REQUIRED:
        if name not in fields or fields[name] is None:
            raise KeyError(name)
    return _canon(dict(fields))


def _canon_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def namespace_digest(fields: Mapping[str, object]) -> str:
    """blake3-256 hex over canonical JSON (sorted keys) of the namespace fields."""
    return blake3.blake3(_canon_json(canonical_ns_fields(fields)).encode()).hexdigest()


def with_env_salt(fields: Mapping[str, object], environ: Mapping[str, str] | None = None) -> dict[str, object]:
    """Fields plus ``ns_salt`` from MERLIN_KV_DISK_TIER__NS_SALT when set (test knob)."""
    env = os.environ if environ is None else environ
    out = dict(fields)
    salt = env.get(NS_SALT_ENV)
    if salt:
        out["ns_salt"] = salt
    return out


def _slug(fields: Mapping[str, object]) -> str:
    raw = str(fields.get("model_slug") or "model")
    s = "".join(c if (c.isalnum() or c in "._-") else "_" for c in raw).strip("._") or "model"
    return s[:48]


def namespace_dir(root: str, ns_fields: Mapping[str, object]) -> str:
    """``<root>/merlin-kv/<model_slug>-<ns16>``."""
    return os.path.join(root, TOP_DIR, f"{_slug(ns_fields)}-{namespace_digest(ns_fields)[:16]}")


def layout_digest(tensors: Sequence[tuple[str, str, tuple[int, ...], int]]) -> str:
    """blake3-256 hex over (name, dtype, shape[1:], stride_bytes) per tensor, in order."""
    rows = [[str(n), str(d), [int(x) for x in s], int(b)] for (n, d, s, b) in tensors]
    return blake3.blake3(_canon_json(rows).encode()).hexdigest()


def split_block_hash_with_group_id(key: bytes) -> RowKey:
    """``BlockHashWithGroupId`` (hash + 4-byte big-endian group id) -> RowKey."""
    return int.from_bytes(key[-4:], "big", signed=False), bytes(key[:-4])


def unit_id_for(ordered_keys: Sequence[RowKey]) -> str:
    """unit_id = blake3 hex of the ordered key list."""
    h = blake3.blake3()
    for k in ordered_keys:
        gid, bh = _norm_key(k)
        h.update(struct.pack(">IH", gid, len(bh)))
        h.update(bh)
    return h.hexdigest()


def _norm_key(key: Any) -> RowKey:
    try:
        gid, bh = key
    except (TypeError, ValueError):
        raise ValueError(f"RowKey must be (group_id, block_hash bytes): {key!r}") from None
    gid = int(gid)
    bh = bytes(bh)
    if not 0 <= gid < 2**32 or not 1 <= len(bh) <= MAX_HASH_BYTES:
        raise ValueError(f"bad RowKey: gid={gid} hash_len={len(bh)}")
    return gid, bh


@dataclass(frozen=True)
class RowLayout:
    """Per-rank row layout: (name, dtype, shape[1:], stride_bytes) per arena tensor."""

    tensors: tuple[tuple[str, str, tuple[int, ...], int], ...]

    def __post_init__(self) -> None:
        norm = tuple((str(n), str(d), tuple(int(x) for x in s), int(b)) for (n, d, s, b) in self.tensors)
        if not norm:
            raise ValueError("RowLayout needs at least one tensor")
        if len(norm) > MAX_TENSORS:
            raise ValueError(f"RowLayout has {len(norm)} tensors; the 4 KiB header holds {MAX_TENSORS}")
        for n, _, _, b in norm:
            if not 0 < b < 2**32:
                raise ValueError(f"tensor {n}: stride_bytes {b} out of range")
        object.__setattr__(self, "tensors", norm)

    @property
    def payload_bytes(self) -> int:
        return sum(_round_up(b) for (_, _, _, b) in self.tensors)

    @property
    def aligned(self) -> bool:
        return all(b % ALIGN == 0 for (_, _, _, b) in self.tensors)

    @property
    def file_bytes(self) -> int:
        return HEADER_BYTES + self.payload_bytes

    @property
    def lens(self) -> tuple[int, ...]:
        return tuple(b for (_, _, _, b) in self.tensors)

    @property
    def offsets(self) -> tuple[int, ...]:
        """Payload-relative offset of each tensor slice (each a multiple of ALIGN)."""
        out, off = [], 0
        for (_, _, _, b) in self.tensors:
            out.append(off)
            off += _round_up(b)
        return tuple(out)

    @property
    def digest(self) -> str:
        return layout_digest(self.tensors)

    @classmethod
    def from_tensors(cls, named: Sequence[tuple[str, "torch.Tensor"]]) -> "RowLayout":
        return cls(tuple((n, str(t.dtype).replace("torch.", ""), tuple(t.shape[1:]),
                          int(t.stride(0)) * t.element_size()) for n, t in named))


# --------------------------------------------------------------------------- buffers


def aligned_empty(nbytes: int) -> "torch.Tensor":
    """int8 CPU tensor whose data_ptr() % ALIGN == 0 (over-allocate + aligned view)."""
    import torch

    raw = torch.empty(int(nbytes) + ALIGN, dtype=torch.int8, device="cpu")
    off = (-raw.data_ptr()) % ALIGN
    return raw[off:off + int(nbytes)]


def row_iov(tensors: Sequence["torch.Tensor"], row_id: int) -> list[memoryview]:
    """Writable byte views of ``t[row_id]`` for each arena tensor, no copy.

    The views alias the tensors' memory: the caller keeps the arena alive.
    Each row must be dense (stride(0) * element_size == row bytes)."""
    out = []
    for t in tensors:
        if t.device.type != "cpu":
            raise ValueError("row_iov needs CPU tensors")
        if not 0 <= row_id < t.shape[0]:
            raise IndexError(f"row {row_id} out of range for {tuple(t.shape)}")
        row = t[row_id]
        es = t.element_size()
        stride_b = int(t.stride(0)) * es
        if not row.is_contiguous() or row.numel() * es != stride_b:
            raise ValueError(f"row_iov: row of tensor {tuple(t.shape)} is not dense (stride {stride_b} B)")
        addr = row.data_ptr()
        out.append(memoryview((ctypes.c_char * stride_b).from_address(addr)).cast("B"))
    return out


def _aligned_buf(nbytes: int) -> memoryview:
    """Anonymous mmap: page aligned, so ALIGN aligned. No torch."""
    return memoryview(mmap.mmap(-1, _round_up(max(int(nbytes), 1)))).cast("B")[:int(nbytes)]


def _buf_addr(mv: memoryview) -> int | None:
    try:
        return ctypes.addressof(ctypes.c_char.from_buffer(mv))
    except (TypeError, ValueError, BufferError):
        return None  # read-only or exotic buffer: treat as unaligned


def _as_bytes_view(b: Any) -> memoryview:
    mv = b if isinstance(b, memoryview) else memoryview(b)
    if not mv.contiguous:
        raise ValueError("row buffers must be contiguous")
    if mv.format != "B" or mv.ndim != 1:
        mv = mv.cast("B")
    return mv


def _xfer_all(fn: Callable[..., int], fd: int, iov: list[memoryview], offset: int) -> int:
    bufs = [b for b in iov if len(b)]
    done = 0
    while bufs:
        n = fn(fd, bufs, offset + done)
        if n <= 0:
            break
        done += n
        while bufs and n >= len(bufs[0]):
            n -= len(bufs[0])
            bufs.pop(0)
        if n:
            bufs[0] = bufs[0][n:]
    return done


# --------------------------------------------------------------------------- O_DIRECT probe


def _fs_type(path: str) -> str | None:
    try:
        st = os.stat(path)
        want = f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
        with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.split()
                if len(parts) > 2 and parts[2] == want and " - " in line:
                    return line.split(" - ", 1)[1].split()[0]
    except OSError:
        pass
    return None


def probe_o_direct(directory: str) -> bool:
    """True when ``directory`` takes real O_DIRECT I/O (4 KiB aligned write + read
    back). Memory filesystems (tmpfs/ramfs) are False even if the kernel accepts
    the flag: their "direct" I/O is still page cache in the memory cgroup."""
    if not hasattr(os, "O_DIRECT") or not os.path.isdir(directory):
        return False
    if _fs_type(directory) in _MEMORY_FS:
        return False
    path = os.path.join(directory, f".odirect-probe{TMP_MARK}.{os.getpid()}.{threading.get_ident()}")
    fd = -1
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_DIRECT | os.O_CLOEXEC, 0o600)
        buf = _aligned_buf(ALIGN)
        buf[:8] = b"MKVPROBE"
        if _xfer_all(os.pwritev, fd, [buf], 0) != ALIGN:
            return False
        back = _aligned_buf(ALIGN)
        return _xfer_all(os.preadv, fd, [back], 0) == ALIGN and bytes(back[:8]) == b"MKVPROBE"
    except OSError:
        return False
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(path)
        except OSError:
            pass


def _probe_read_direct(path: str) -> bool:
    """Read-only probe (ro mode never writes): O_DIRECT open + aligned read of an existing file."""
    if not hasattr(os, "O_DIRECT") or _fs_type(os.path.dirname(path) or ".") in _MEMORY_FS:
        return False
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        os.preadv(fd, [_aligned_buf(ALIGN)], 0)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- small file helpers


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_small_atomic(path: str, data: bytes) -> None:
    """tmp + fsync + rename + dir fsync, mode 0600. A failed write leaves no tmp file (a full disk stays usable)."""
    tmp = f"{path}{TMP_MARK}.{os.getpid()}.{threading.get_ident()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, 0o600)
    try:
        try:
            view = memoryview(data)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except OSError:
        _silent_unlink(tmp)
        raise
    _fsync_dir(os.path.dirname(path))


def _makedirs_durable(path: str, stop: str) -> None:
    """mkdir -p (0700); fsync the parent of every directory created here (``stop`` is informational)."""
    missing = []
    p = path
    while not os.path.isdir(p):
        missing.append(p)
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    for d in reversed(missing):
        try:
            os.mkdir(d, 0o700)
        except FileExistsError:
            continue
        _fsync_dir(os.path.dirname(d))


def _rmtree(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)


def folder_exposure(path: str) -> str:
    """Why another user could change the files in ``path``, "" when none can (or it does not exist)."""
    try:
        st = os.stat(path)
    except OSError:
        return ""
    why = []
    if st.st_uid not in (0, os.geteuid()):
        why.append(f"it belongs to uid {st.st_uid} and this server runs as uid {os.geteuid()}")
    if st.st_mode & 0o022:
        why.append(f"other users can write to it (mode {stat.S_IMODE(st.st_mode):04o})")
    return " and ".join(why)


def guarding_dir(ns_dir: str) -> str | None:
    """The namespace folder whose lock covers ``ns_dir``: itself, or for the folder of a compact store or
    of the boot probe the plain folder of the same server, which that server locks before it makes or
    opens any other. None: not a folder of this cache, or not finished by the server that is making it
    (nobody may delete it). Its own NAMESPACE.json says what it is; the folder's name must fit it."""
    try:
        fd = os.open(os.path.join(ns_dir, NAMESPACE_FILE),
                     os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        with open(fd, encoding="utf-8") as f:
            fields = json.load(f)["fields"]

        def name() -> str:  # no NS_REQUIRED here: an older build may have written fewer fields
            return f"{_slug(fields)}-{blake3.blake3(_canon_json(fields).encode()).hexdigest()[:16]}"

        if os.path.islink(ns_dir) or name() != os.path.basename(ns_dir):
            return None
        for k in COMPACT_NS_FIELDS:
            fields.pop(k, None)
        if fields.get("ns_salt") == BOOT_PROBE_SALT:
            del fields["ns_salt"]
        return os.path.join(os.path.dirname(ns_dir), name())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def remove_namespace(ns_dir: str) -> bool:
    """Delete a namespace folder whose lock the caller holds. True: it is gone. NAMESPACE.json goes last,
    so what an interrupted removal leaves is still known as this cache's and goes with the next one."""
    try:
        for name in os.listdir(ns_dir):
            if name != NAMESPACE_FILE:
                _silent_unlink(os.path.join(ns_dir, name))
        if os.listdir(ns_dir) == [NAMESPACE_FILE]:
            os.unlink(os.path.join(ns_dir, NAMESPACE_FILE))
        os.rmdir(ns_dir)
    except OSError:
        return False
    return True


class ReaderLock:
    """A read-only server's hold on a namespace folder: a shared ``flock`` on its NAMESPACE.json. It writes
    nothing (the folder may be mounted read-only) and does not keep the writing server out, only a prune,
    which asks for the same lock ``exclusive``."""

    def __init__(self, ns_dir: str) -> None:
        self.path = os.path.join(ns_dir, NAMESPACE_FILE)
        self._fd = -1

    def acquire(self, exclusive: bool = False) -> bool:
        """False: a prune is deleting the folder (``exclusive``: a server is reading it)."""
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return True  # no cache there: nothing to hold
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        except OSError:
            pass  # a filesystem without locks: NamespaceLock warns about it
        self._fd = fd
        return True

    def release(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


class NamespaceLock:
    """One server's claim on a namespace folder: ``flock`` on ``<namespace>.lock`` beside it.

    The lock is the open file, not its existence: the kernel drops it when the process ends, however it
    ends, so what a crashed server leaves blocks nobody. The file is outside the folder because a wipe or a
    prune removes the folder, and it is never deleted (a deleted lock file could be locked twice)."""

    def __init__(self, ns_dir: str) -> None:
        self.path = ns_dir.rstrip(os.sep) + LOCK_SUFFIX
        self._fd = -1

    def acquire(self) -> str | None:
        """None: held (again is a no-op). Else who holds it. OSError: the file cannot be made, or
        something else is in its place (a link, a pipe): never followed, never written to."""
        if self._fd >= 0:
            return None
        os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            raise OSError(errno.EINVAL, "not a regular file", self.path)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pid = os.pread(fd, 32, 0).decode("ascii", "replace").strip()
            os.close(fd)
            return f"pid {pid}" if pid.isdecimal() else "pid unknown"
        except OSError as e:
            logger.warning("KV disk tier: %s cannot be locked (%s); make sure no second server uses this "
                           "folder", self.path, e)
        self._fd = fd
        # The pid is only for the other server's message. A file of another user (root in a container
        # on a user's folder) or one with a second name is locked but keeps its content.
        if st.st_uid != os.geteuid() or st.st_nlink != 1:
            return None
        try:
            os.ftruncate(fd, 0)
            os.pwrite(fd, b"%d\n" % os.getpid(), 0)
        except OSError:
            pass
        return None

    def release(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


# --------------------------------------------------------------------------- worker side


@dataclass
class RankOpenReport:
    ns16: str
    status: str  # "accepted" | "new" | "refused"
    reason: str
    present_keys: set[RowKey]
    bytes: int
    direct: bool = False
    tmp_deleted: int = 0
    bad_rows_deleted: int = 0


@dataclass
class TxnResult:
    txn: int
    kind: str  # "write" | "read"
    ok_keys: list[RowKey]
    failed_keys: dict[RowKey, str]  # verify|short|missing|header|internal (reads), "io: <error>"|closed|cancelled|busy
    bytes: int
    seconds: float
    row_ms: list[float] = field(default_factory=list)


class _Row:
    """One row of a txn on its way through an I/O thread."""

    __slots__ = ("st", "key", "views", "state")
    QUEUED, ACTIVE, DONE, GIVEN_UP = range(4)  # GIVEN_UP: its txn was cancelled and has ended without it

    def __init__(self, st: "_Txn", key: RowKey, views: list[memoryview]) -> None:
        self.st, self.key, self.views, self.state = st, key, views, _Row.QUEUED


class _Txn:
    __slots__ = ("txn", "kind", "rows", "remaining", "ok", "failed", "nbytes", "t0", "row_ms")

    def __init__(self, txn: int, kind: str, items: Sequence[tuple[RowKey, list[memoryview]]]) -> None:
        self.txn, self.kind, self.remaining = txn, kind, len(items)
        self.rows = [_Row(self, k, v) for k, v in items]
        self.ok: list[RowKey] = []
        self.failed: dict[RowKey, str] = {}
        self.nbytes = 0
        self.t0 = time.perf_counter()
        self.row_ms: list[float] = []

    def result(self) -> TxnResult:
        return TxnResult(self.txn, self.kind, self.ok, self.failed, self.nbytes,
                         time.perf_counter() - self.t0, self.row_ms)


class DiskRowStore:
    """Worker-side row store for one rank. Thread-safe. Never imports CUDA.

    ``submit_write``/``submit_read`` are async; results come back once per txn
    from ``poll()``. Reads have priority: write threads yield while read rows
    are queued. ``mode="ro"`` never writes, renames or unlinks anything."""

    def __init__(self, root: str, ns_fields: Mapping[str, object], rank: int, layout: RowLayout, *,
                 read_threads: int = 2, write_threads: int = 1, verify: bool = True,
                 allow_buffered: bool = False, persist: bool = True, mode: str = "rw") -> None:
        if mode not in ("rw", "ro"):
            raise ValueError(f"mode must be rw or ro, got {mode!r}")
        if read_threads < 1 or (mode == "rw" and write_threads < 1):
            raise ValueError("need >= 1 read thread (and >= 1 write thread in rw)")
        self.root = root
        self.ns_fields = dict(ns_fields)
        self.ns_hex = namespace_digest(ns_fields)
        self.ns16 = self.ns_hex[:16]
        self.ns_dir = namespace_dir(root, ns_fields)
        self.rank = int(rank)
        self.rank_dir = os.path.join(self.ns_dir, f"r{self.rank}")
        self.layout = layout
        self.read_threads = int(read_threads)
        self.write_threads = int(write_threads) if mode == "rw" else 0
        self.verify = bool(verify)
        self.allow_buffered = bool(allow_buffered)
        self.persist = bool(persist)
        self.mode = mode
        self.direct = False
        self._ns_raw = bytes.fromhex(self.ns_hex)
        self._layout_raw = bytes.fromhex(layout.digest)
        self._engine_sha = str(ns_fields.get("engine_git_sha", "")).encode("ascii", "replace")[:40]
        self._lens = layout.lens
        self._offs = layout.offsets
        self._file_bytes = layout.file_bytes
        self._table = b"".join(_ENT.pack(o // ALIGN, n) for o, n in zip(self._offs, self._lens))
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._rq: queue.Queue = queue.Queue()
        self._wq: queue.Queue = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._txns: dict[tuple[str, int], _Txn] = {}
        self._done: list[TxnResult] = []
        self._late: list[tuple[str, int, RowKey, str]] = []  # see take_late
        self._reads_pending = 0
        self._del_queued: dict[RowKey, None] = {}  # deletes asked for and not started, oldest first
        self._deleting: set[RowKey] = set()  # an unlink is running
        self._opened = False
        self._refused = False
        self._closing = False
        self._dirs_ok: set[str] = set()
        self._tls = threading.local()
        self._said: set[tuple[str, type]] = set()  # unexpected errors already logged
        self._stats: dict[str, int] = {k: 0 for k in (
            "rows_written", "rows_read", "bytes_written", "bytes_read", "dedupe", "bounce", "write_fail",
            "read_fail_verify", "read_fail_short", "read_fail_missing", "read_fail_header", "deleted")}

    # -- paths
    def row_path(self, key: RowKey) -> str:
        gid, bh = _norm_key(key)
        hx = bh.hex()
        return os.path.join(self.rank_dir, f"g{gid}", hx[:2], hx + ROW_SUFFIX)

    # -- open / scan
    def open(self) -> RankOpenReport:
        if self._opened:
            raise RuntimeError("DiskRowStore.open() called twice")
        self._opened = True
        rw = self.mode == "rw"
        if rw:
            os.makedirs(os.path.join(self.root, TOP_DIR), mode=0o700, exist_ok=True)
            _makedirs_durable(self.ns_dir, os.path.join(self.root, TOP_DIR))
            if not self.persist:
                self._wipe_own()
            _makedirs_durable(self.rank_dir, self.ns_dir)
            self.direct = probe_o_direct(self.rank_dir)
            if not self.direct and not self.allow_buffered:
                raise RuntimeError(f"O_DIRECT unsupported at {self.rank_dir} "
                                   "(set MERLIN_KV_DISK_TIER__ALLOW_BUFFERED=1 to accept buffered I/O)")
        ns_path = os.path.join(self.ns_dir, NAMESPACE_FILE)
        lay_path = os.path.join(self.rank_dir, LAYOUT_FILE)
        if not rw:
            if not os.path.isfile(ns_path) or not os.path.isfile(lay_path):
                self._refused = False
                self.direct = False
                self._start_threads()
                return RankOpenReport(self.ns16, "new", "absent (ro: nothing created)", set(), 0)
            self.direct = _probe_read_direct(lay_path)
            if not self.direct and not self.allow_buffered:
                raise RuntimeError(f"O_DIRECT unsupported at {self.rank_dir} "
                                   "(set MERLIN_KV_DISK_TIER__ALLOW_BUFFERED=1 to accept buffered I/O)")
        # NAMESPACE.json
        want_ns = {"ns": self.ns_hex, "format_version": FORMAT_VERSION,
                   "fields": canonical_ns_fields(self.ns_fields)}
        reason = self._check_or_write_json(ns_path, want_ns, self._ns_diff)
        if reason:
            return self._refuse(reason)
        # LAYOUT.json
        want_lay = {"digest": self.layout.digest, "payload_bytes": self.layout.payload_bytes,
                    "tensors": [[n, d, list(s), b] for (n, d, s, b) in self.layout.tensors]}
        existed = os.path.isfile(lay_path)
        reason = self._check_or_write_json(lay_path, want_lay, lambda a, b: "layout")
        if reason:
            return self._refuse(reason)
        keys, nbytes, tmp_del, bad_del = self._scan()
        self._start_threads()
        return RankOpenReport(self.ns16, "accepted" if existed else "new", "", keys, nbytes,
                              self.direct, tmp_del, bad_del)

    @staticmethod
    def _ns_diff(have: Any, want: Mapping[str, Any]) -> str:
        if not isinstance(have, dict):
            return "NAMESPACE.json"
        hf, wf = have.get("fields"), want["fields"]
        if not isinstance(hf, dict):
            return "NAMESPACE.json"
        for k in sorted(set(hf) | set(wf)):
            if hf.get(k, None) != wf.get(k, None):
                return k
        return "ns" if have.get("ns") != want["ns"] else "format_version"

    def _check_or_write_json(self, path: str, want: Mapping[str, Any],
                             diff: Callable[[Any, Mapping[str, Any]], str]) -> str:
        """'' when the file matches (or was just written); else the refusal reason."""
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as f:
                    have = json.load(f)
            except (OSError, ValueError):
                return f"{os.path.basename(path)} unreadable"
            if _canon_json(have) == _canon_json(want):
                return ""
            return diff(have, want)
        if self.mode != "rw":
            return f"{os.path.basename(path)} absent"
        _write_small_atomic(path, (_canon_json(want) + "\n").encode())
        return ""

    def _refuse(self, reason: str) -> RankOpenReport:
        self._refused = True
        return RankOpenReport(self.ns16, "refused", reason, set(), 0, self.direct)

    def _scan(self) -> tuple[set[RowKey], int, int, int]:
        keys: set[RowKey] = set()
        nbytes = tmp_del = bad_del = 0
        rw = self.mode == "rw"
        if not os.path.isdir(self.rank_dir):
            return keys, 0, 0, 0
        for gname in os.listdir(self.rank_dir):
            gdir = os.path.join(self.rank_dir, gname)
            if not (gname.startswith("g") and gname[1:].isdigit() and os.path.isdir(gdir)):
                if TMP_MARK in gname and rw:
                    _silent_unlink(gdir)
                    tmp_del += 1
                continue
            gid = int(gname[1:])
            for hh in os.listdir(gdir):
                hdir = os.path.join(gdir, hh)
                if not os.path.isdir(hdir):
                    continue
                with os.scandir(hdir) as it:
                    for ent in it:
                        name = ent.name
                        if TMP_MARK in name:
                            if rw:
                                _silent_unlink(ent.path)
                                tmp_del += 1
                            continue
                        if not name.endswith(ROW_SUFFIX):
                            continue
                        try:
                            bh = bytes.fromhex(name[:-len(ROW_SUFFIX)])
                            key = _norm_key((gid, bh))
                            size = ent.stat().st_size
                        except (ValueError, OSError):
                            continue
                        if size != self._file_bytes:
                            if rw:
                                _silent_unlink(ent.path)
                                bad_del += 1
                            continue
                        keys.add(key)
                        nbytes += size
        return keys, nbytes, tmp_del, bad_del

    def _start_threads(self) -> None:
        for i in range(self.read_threads):
            t = threading.Thread(target=self._worker, args=(self._rq, "read"),
                                 name=f"kvdisk-r{self.rank}-read{i}", daemon=True)
            t.start()
            self._threads.append(t)
        for i in range(self.write_threads):
            t = threading.Thread(target=self._worker, args=(self._wq, "write"),
                                 name=f"kvdisk-r{self.rank}-write{i}", daemon=True)
            t.start()
            self._threads.append(t)

    # -- submit
    def _check_ready(self, writing: bool) -> None:
        if not self._opened or self._closing:
            raise RuntimeError("DiskRowStore is not open")
        if self._refused:
            raise RuntimeError(f"DiskRowStore namespace {self.ns16} was refused at open()")
        if writing and self.mode != "rw":
            raise RuntimeError("DiskRowStore is read-only (mode=ro)")

    def _prep(self, txn: int, kind: str, items: Sequence[tuple[RowKey, list]]) -> list[_Row]:
        prepped = []
        for key, bufs in items:
            k = _norm_key(key)
            views = [_as_bytes_view(b) for b in bufs]
            if len(views) != len(self._lens) or any(len(v) != n for v, n in zip(views, self._lens)):
                raise ValueError(f"row buffers {[len(v) for v in views]} do not match layout {list(self._lens)}")
            if kind == "read" and any(v.readonly for v in views):
                raise ValueError("read destinations must be writable")
            prepped.append((k, views))
        st = _Txn(int(txn), kind, prepped)
        with self._lock:
            if (kind, st.txn) in self._txns:
                raise ValueError(f"{kind} txn {txn} already in flight")
            if not prepped:
                self._done.append(TxnResult(st.txn, kind, [], {}, 0, 0.0))
                self._cv.notify_all()
                return []
            self._txns[(kind, st.txn)] = st
            if kind == "read":
                self._reads_pending += len(prepped)
            else:
                for k, _ in prepped:  # wanted again: the file, if it is still there, is this row
                    self._del_queued.pop(k, None)
        return st.rows

    def submit_write(self, txn: int, items: Sequence[tuple[RowKey, list[memoryview]]]) -> None:
        """Async: write rows (tmp + fdatasync + rename + dir fsync). Existing rows are skipped (dedupe)."""
        self._check_ready(writing=True)
        for row in self._prep(txn, "write", items):
            self._wq.put(row)

    def submit_read(self, txn: int, items: Sequence[tuple[RowKey, list[memoryview]]]) -> None:
        """Async: one wave; read + verify every row into its destination buffers.
        On a failed row the destination bytes are undefined (never publish them)."""
        self._check_ready(writing=False)
        for row in self._prep(txn, "read", items):
            self._rq.put(row)

    def cancel(self, kind: str, txn: int) -> bool:
        """Give up on a txn ("read" or "write"). Its result comes with the next ``poll()``, whatever the
        disk does: rows that no thread has started fail as ROW_CANCELLED, a row that a thread is busy
        with fails as ROW_BUSY and is named by ``take_late()`` once the thread is through with it.
        False: no such txn (its result is out already)."""
        with self._cv:
            st = self._txns.pop((kind, int(txn)), None)
            if st is None:
                return False
            for row in st.rows:
                if row.state == _Row.DONE:
                    continue
                st.failed[row.key] = ROW_BUSY if row.state == _Row.ACTIVE else ROW_CANCELLED
                row.state = _Row.GIVEN_UP
                if kind == "read":
                    self._reads_pending -= 1  # the writers do not wait for it
            self._done.append(st.result())
            self._cv.notify_all()
        return True

    def take_late(self) -> list[tuple[str, int, RowKey, str]]:
        """ROW_BUSY rows whose buffers are free since the last call: (kind, txn, key, "" or why it failed)."""
        with self._lock:
            out, self._late = self._late, []
        return out

    def queue_delete(self, keys: Iterable[RowKey]) -> None:
        """Ask for row files to be removed; ``run_deletes`` does it, on any thread. Call this on the
        thread that submits: a write of the same row submitted later takes the request back (the write
        then keeps the file as a duplicate), and one that is too late for that waits for the unlink.
        So a row whose write was reported ok is never removed by an older delete."""
        self._check_ready(writing=True)
        ks = [_norm_key(k) for k in keys]
        with self._lock:
            self._del_queued.update(dict.fromkeys(ks))

    def run_deletes(self) -> None:
        """Unlink what ``queue_delete`` asked for (missing files are ignored). ``close()`` ends it: rows
        left over belong to no unit, and the next open deletes them."""
        while True:
            with self._lock:
                k = next(iter(self._del_queued), None)
                if k is None or self._closing:
                    return
                del self._del_queued[k]
                self._deleting.add(k)
            gone = False
            try:
                gone = _silent_unlink(self.row_path(k))
            finally:
                with self._cv:
                    self._deleting.discard(k)
                    self._stats["deleted"] += gone
                    self._cv.notify_all()

    def delete(self, keys: Iterable[RowKey]) -> None:
        """Synchronous unlink of row files (missing files ignored)."""
        self.queue_delete(keys)
        self.run_deletes()

    def poll(self) -> list[TxnResult]:
        with self._lock:
            out, self._done = self._done, []
        return out

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until no txn is in flight (True) or the timeout passes (False)."""
        end = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while self._txns:
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._cv.wait(left)
        return True

    def _wait_done(self, timeout: float) -> None:
        with self._cv:
            if not self._done:
                self._cv.wait(timeout)

    def stats(self) -> dict[str, float]:
        with self._lock:
            out: dict[str, float] = dict(self._stats)
            out["inflight_txns"] = len(self._txns)
        out["direct"] = 1 if self.direct else 0
        return out

    def close(self, wipe: bool = False, *, until: float | None = None) -> bool:
        """Stop the threads (queued rows finish as failed 'closed'). Wipes this
        rank's rows (rank 0 also the manifests) when ``wipe`` or persist=False.

        False: a thread is still inside a system call at ``until`` (``time.monotonic``, default
        CLOSE_WAIT_S from now). It is left behind: the caller must keep the buffers of its rows
        allocated, and nothing is wiped (the disk does not answer; persist=False wipes at the next open)."""
        if self._closing:
            return True
        self._closing = True
        end = time.monotonic() + CLOSE_WAIT_S if until is None else until
        for t in self._threads:
            (self._rq if "read" in t.name else self._wq).put(None)
        with self._cv:
            self._cv.notify_all()
        for t in self._threads:
            t.join(max(0.0, end - time.monotonic()))
        stuck = [t.name for t in self._threads if t.is_alive()]
        self._threads.clear()
        with self._cv:
            while self._deleting and (left := end - time.monotonic()) > 0:
                self._cv.wait(left)
            if self._deleting:
                stuck.append("a delete")
        if stuck:
            logger.error("KV disk tier: %s did not return from the disk (%s); shutting down without it",
                         ", ".join(stuck), self.root)
            return False
        if (wipe or not self.persist) and self.mode == "rw" and self._opened and not self._refused:
            self._wipe_own()
            self._maybe_remove_ns_dir()
        return True

    def _wipe_own(self) -> None:
        _rmtree(self.rank_dir)
        if self.rank == 0:
            _rmtree(os.path.join(self.ns_dir, UNITS_DIR))

    def _maybe_remove_ns_dir(self) -> None:
        try:
            left = [n for n in os.listdir(self.ns_dir) if n.startswith("r") and n[1:].isdigit()]
            if not left and not os.path.isdir(os.path.join(self.ns_dir, UNITS_DIR)):
                _silent_unlink(os.path.join(self.ns_dir, NAMESPACE_FILE))
                os.rmdir(self.ns_dir)
        except OSError:
            pass

    # -- I/O threads
    def _tl(self) -> threading.local:
        tl = self._tls
        if not hasattr(tl, "hdr"):
            tl.hdr = _aligned_buf(HEADER_BYTES)
            tl.pad = memoryview(bytearray(ALIGN))
            tl.bounce = None
        return tl

    def _bounce(self) -> memoryview:
        tl = self._tl()
        if tl.bounce is None:
            tl.bounce = _aligned_buf(self._file_bytes)
        return tl.bounce

    def _direct_ok(self, views: list[memoryview]) -> bool:
        for v in views:
            if len(v) % ALIGN:
                return False
            a = _buf_addr(v)
            if a is None or a % ALIGN:
                return False
        return True

    def _worker(self, q: queue.Queue, kind: str) -> None:
        while True:
            row = q.get()
            if row is None:
                return
            t0 = time.perf_counter()
            try:
                if kind == "write":
                    with self._cv:
                        while self._reads_pending > 0 and not self._closing:
                            self._cv.wait(0.05)
                with self._lock:
                    if row.state == _Row.GIVEN_UP:
                        continue
                    row.state = _Row.ACTIVE
                if self._closing:
                    ok, reason, nbytes = False, "closed", 0
                else:
                    ok, reason, nbytes = (self._read_row if kind == "read" else self._write_row)(row.key, row.views)
            except Exception as e:  # noqa: BLE001 - the row fails; without its thread every later row would hang
                self._unexpected(kind, e)
                ok, reason, nbytes = False, "internal", 0
            self._finish(row, ok, reason, nbytes, time.perf_counter() - t0)

    def _unexpected(self, kind: str, e: Exception) -> None:
        """Log an error no row should run into, once per kind of error (a broken path fails every row)."""
        with self._lock:
            new = (kind, type(e)) not in self._said
            self._said.add((kind, type(e)))
        if new:
            logger.error("KV disk tier: rank %d: a row %s failed unexpectedly (%s: %s). The row is given up "
                         "and the cache goes on; the next errors of this kind are only counted",
                         self.rank, kind, type(e).__name__, e, exc_info=e)

    def _finish(self, row: _Row, ok: bool, reason: str, nbytes: int, dt: float) -> None:
        st = row.st
        with self._cv:
            if row.state == _Row.GIVEN_UP:
                self._late.append((st.kind, st.txn, row.key, reason))
                return
            row.state = _Row.DONE
            if ok:
                st.ok.append(row.key)
            else:
                st.failed[row.key] = reason
            st.nbytes += nbytes
            st.row_ms.append(dt * 1e3)
            st.remaining -= 1
            if st.kind == "read":
                self._reads_pending -= 1
            if st.remaining == 0:
                del self._txns[(st.kind, st.txn)]
                self._done.append(st.result())
            self._cv.notify_all()

    def _pack_header(self, buf: memoryview, key: RowKey, digest: bytes) -> None:
        gid, bh = key
        buf[:HEADER_BYTES] = _ZEROS
        _HDR.pack_into(buf, 0, MAGIC, FORMAT_VERSION, HEADER_BYTES, self.layout.payload_bytes, self._ns_raw,
                       self._layout_raw, self.rank, gid, len(self._lens), len(bh), bh, digest, self._engine_sha)
        buf[_TABLE_OFF:_TABLE_OFF + len(self._table)] = self._table

    def _check_header(self, hdr: memoryview, key: RowKey) -> tuple[str, bytes]:
        (magic, ver, hbytes, pbytes, ns, lay, rank, gid, nt, hlen, bh, digest, _sha) = _HDR.unpack_from(hdr, 0)
        if (magic != MAGIC or ver != FORMAT_VERSION or hbytes != HEADER_BYTES or ns != self._ns_raw
                or lay != self._layout_raw or rank != self.rank or nt != len(self._lens)
                or pbytes != self.layout.payload_bytes or (gid, bh[:hlen]) != key
                or bytes(hdr[_TABLE_OFF:_TABLE_OFF + len(self._table)]) != self._table):
            return "header", b""
        return "", digest

    def _write_row(self, key: RowKey, views: list[memoryview]) -> tuple[bool, str, int]:
        final = self.row_path(key)
        with self._cv:
            while key in self._deleting and not self._closing:
                self._cv.wait(0.05)
        if os.path.exists(final):
            with self._lock:
                self._stats["dedupe"] += 1
            return True, "", 0
        d = os.path.dirname(final)
        tmp = f"{final}{TMP_MARK}.{os.getpid()}.{threading.get_ident()}"
        fd = -1
        try:
            if d not in self._dirs_ok:
                _makedirs_durable(d, self.rank_dir)
                self._dirs_ok.add(d)
            h = _b3()
            for v in views:
                h.update(v)
            digest = h.digest()
            tl = self._tl()
            bounced = False
            if self.direct and self._direct_ok(views):
                self._pack_header(tl.hdr, key, digest)
                iov = [tl.hdr, *views]
            elif self.direct:
                b = self._bounce()
                self._pack_header(b, key, digest)
                for v, off, n in zip(views, self._offs, self._lens):
                    s = HEADER_BYTES + off
                    b[s:s + n] = v
                    pad = _round_up(n) - n
                    if pad:
                        b[s + n:s + n + pad] = _ZEROS[:pad]
                iov = [b]
                bounced = True
            else:
                self._pack_header(tl.hdr, key, digest)
                iov = [tl.hdr]
                for v, n in zip(views, self._lens):
                    iov.append(v)
                    pad = _round_up(n) - n
                    if pad:
                        iov.append(memoryview(_ZEROS)[:pad])
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | (os.O_DIRECT if self.direct else 0)
            fd = os.open(tmp, flags, 0o600)
            if _xfer_all(os.pwritev, fd, iov, 0) != self._file_bytes:
                raise OSError("short write")
            os.fdatasync(fd)
            if not self.direct:
                _fadvise_dontneed(fd)
            done, fd = fd, -1  # a failing close releases the descriptor too: never close it twice
            os.close(done)
            os.replace(tmp, final)
            _fsync_dir(d)
        except Exception as e:  # noqa: BLE001 - whatever it was: no open file and no tmp file stay behind
            if fd >= 0:
                os.close(fd)
            _silent_unlink(tmp)
            with self._lock:
                self._stats["write_fail"] += 1
            if isinstance(e, OSError):
                return False, f"io: {e.strerror or e}", 0
            self._unexpected("write", e)
            return False, f"{type(e).__name__}: {e}", 0
        with self._lock:
            self._stats["rows_written"] += 1
            self._stats["bytes_written"] += self._file_bytes
            if bounced:
                self._stats["bounce"] += 1
        return True, "", self._file_bytes

    def _read_row(self, key: RowKey, views: list[memoryview]) -> tuple[bool, str, int]:
        path = self.row_path(key)
        try:
            reason = self._read_row_inner(path, key, views)
        except Exception as e:  # noqa: BLE001 - says nothing about the file: it stays
            self._unexpected("read", e)
            reason = "internal"
        if not reason:
            with self._lock:
                self._stats["rows_read"] += 1
                self._stats["bytes_read"] += self._file_bytes
            return True, "", self._file_bytes
        with self._lock:
            self._stats["read_fail_" + reason] = self._stats.get("read_fail_" + reason, 0) + 1
        if reason in ("verify", "short", "header") and self.mode == "rw":
            _silent_unlink(path)  # a wrong row can never be adopted, and is not kept
        return False, reason, 0

    def _read_row_inner(self, path: str, key: RowKey, views: list[memoryview]) -> str:
        flags = os.O_RDONLY | os.O_CLOEXEC | (os.O_DIRECT if self.direct else 0)
        try:
            fd = os.open(path, flags)
        except (FileNotFoundError, NotADirectoryError):
            return "missing"  # any other error (no descriptor left, no memory, no permission) is not the file's
        try:
            size = os.fstat(fd).st_size
            if size < self._file_bytes:
                return "short"
            if size > self._file_bytes:
                return "header"
            tl = self._tl()
            bounced = False
            if self.direct and self._direct_ok(views):
                hdr = tl.hdr
                iov = [hdr, *views]
            elif self.direct:
                b = self._bounce()
                hdr = b[:HEADER_BYTES]
                iov = [b]
                bounced = True
            else:
                hdr = tl.hdr
                iov = [hdr]
                for v, n in zip(views, self._lens):
                    iov.append(v)
                    pad = _round_up(n) - n
                    if pad:
                        iov.append(tl.pad[:pad])  # padding is not hashed; scratch may be shared
            try:
                got = _xfer_all(os.preadv, fd, iov, 0)
            except OSError as e:
                if e.errno not in MEDIA_ERRNOS:
                    raise
                return "short"
            if not self.direct:
                _fadvise_dontneed(fd)
            if got < self._file_bytes:
                return "short"
            bad, digest = self._check_header(hdr, key)
            if bad:
                return bad
            if bounced:
                b = iov[0]
                srcs = [b[HEADER_BYTES + off:HEADER_BYTES + off + n] for off, n in zip(self._offs, self._lens)]
            else:
                srcs = views
            if self.verify:
                h = _b3()
                for s in srcs:
                    h.update(s)
                if h.digest() != digest:
                    return "verify"
            if bounced:
                for v, s in zip(views, srcs):
                    v[:] = s
                with self._lock:
                    self._stats["bounce"] += 1
            return ""
        finally:
            os.close(fd)


def _silent_unlink(path: str) -> bool:
    try:
        os.unlink(path)
        return True
    except IsADirectoryError:
        _rmtree(path)
        return True
    except OSError:
        return False


def _fadvise_dontneed(fd: int) -> None:
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except (OSError, AttributeError):
        pass


# --------------------------------------------------------------------------- free space


def default_reserve_bytes(environ: Mapping[str, str] | None = None) -> int:
    """Free space the tier never eats into: MERLIN_KV_DISK_TIER__RESERVE_GIB (default 16)."""
    env = os.environ if environ is None else environ
    raw = env.get(RESERVE_ENV)
    gib = DEFAULT_RESERVE_GIB if raw in (None, "") else float(raw)
    if gib < 0:
        raise ValueError(f"{RESERVE_ENV} must be >= 0, got {raw!r}")
    return int(gib * GIB)


def _existing_ancestor(path: str) -> str:
    p = os.path.abspath(path)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def dir_used_bytes(path: str) -> int:
    """Bytes of regular files under ``path`` (stat only, no symlinks followed)."""
    total = 0
    if not os.path.isdir(path):
        return 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if not os.path.islink(os.path.join(dirpath, name)):
                total += st.st_size
    return total


def free_bytes(path: str) -> int:
    st = os.statvfs(_existing_ancestor(path))
    return st.f_bavail * st.f_frsize


class NoSpaceError(RuntimeError):
    """The drive has no room for the cache that was asked for."""


def check_free_space(path: str, requested_bytes: int, *, reserve_bytes: int, already_used_bytes: int = 0) -> int:
    """Refuse (NoSpaceError) unless free + already cached - reserve >= requested.

    ``already_used_bytes`` is what this cache already holds under ``path`` (it is
    reused, so it counts towards the request). Returns the headroom in bytes."""
    free = free_bytes(path)
    avail = free + int(already_used_bytes) - int(reserve_bytes)
    if avail < int(requested_bytes):
        raise NoSpaceError(
            f"KV disk tier refused: {requested_bytes / GIB:.1f} GiB requested at {path}, but free "
            f"{free / GIB:.1f} GiB + already cached {already_used_bytes / GIB:.1f} GiB - reserve "
            f"{reserve_bytes / GIB:.1f} GiB = {avail / GIB:.1f} GiB (lower --kv-disk-cache, free space, "
            f"or set {RESERVE_ENV})")
    return avail - int(requested_bytes)


# --------------------------------------------------------------------------- scheduler side


@dataclass(frozen=True)
class UnitManifest:
    unit_id: str
    boundary: int
    boundary_key: RowKey
    order: tuple[RowKey, ...]
    endpoints: tuple[RowKey, ...]
    ranks: int
    bytes_per_rank: tuple[int, ...]
    created: float
    last_use: float
    # Engine-side unit description (KVD-3/4): every unit key with its row
    # index, flags and the primary row's hashed-token count. None for a
    # unit published without one (KVD-1 callers, the bench).
    meta: Mapping[str, Any] | None = None

    @property
    def rows(self) -> tuple[RowKey, ...]:
        """Every row of the unit (order then endpoints), de-duplicated."""
        return tuple(dict.fromkeys(self.order + self.endpoints))


@dataclass
class RebuildReport:
    kept: list[str]
    dropped: dict[str, str]  # unit_id (or file name) -> reason
    orphans_by_rank: list[list[RowKey]]
    used_bytes_per_rank: list[int]
    over_capacity: bool
    tmp_deleted: int = 0


@dataclass
class EvictResult:
    dropped: list[str]
    rows_to_delete: list[list[RowKey]]  # per rank
    fits: bool


class DiskUnitIndex:
    """Scheduler-side unit index. File I/O only under ``units/`` (manifests).

    Rows are shared between units (content-addressed): a row is referenced by
    every manifest that lists it, and is deleted (by its rank's worker) only
    when the last manifest using it is dropped. Capacity is in bytes per rank
    over distinct referenced rows; under PP the rank with the largest rows decides."""

    def __init__(self, ns_dir: str, ranks: int, capacity_bytes_per_rank: int | Sequence[int],
                 row_bytes_per_rank: Sequence[int], *, write_gib_per_day: float,
                 clock: Callable[[], float] = time.monotonic, read_only: bool = False,
                 reserve_bytes: int | None = None, check_free: bool = True,
                 budget_path: str | None = None, own_dirs: Iterable[str] = (),
                 wall_clock: Callable[[], float] = time.time) -> None:
        if ranks < 1 or len(row_bytes_per_rank) != ranks:
            raise ValueError(f"row_bytes_per_rank needs {ranks} entries")
        self.ns_dir = ns_dir
        self.units_dir = os.path.join(ns_dir, UNITS_DIR)
        self.ranks = int(ranks)
        cap = capacity_bytes_per_rank
        self.capacity = [int(cap)] * self.ranks if isinstance(cap, (int, float)) else [int(c) for c in cap]
        if len(self.capacity) != self.ranks:
            raise ValueError("capacity_bytes_per_rank length != ranks")
        self.row_bytes = [int(b) for b in row_bytes_per_rank]
        self.read_only = bool(read_only)
        self.reserve_bytes = default_reserve_bytes() if reserve_bytes is None else int(reserve_bytes)
        if check_free and not self.read_only:
            # All ranks share the directory: the bound is the sum over ranks. Rows and
            # manifests this namespace already holds are reused, so they count as available
            # (``own_dirs``: the workers' other store folders, with rows of the same units).
            check_free_space(ns_dir, sum(self.capacity), reserve_bytes=self.reserve_bytes,
                             already_used_bytes=sum(map(dir_used_bytes, {ns_dir, *own_dirs})))
        self._clock = clock
        # Daily write budget: bytes written in the current UTC day. With ``budget_path`` the
        # figure is kept in that file (atomic rewrite, at most every BUDGET_FLUSH_S or
        # BUDGET_FLUSH_BYTES) and loaded here, so a restart does not hand out a fresh day.
        self._bucket_cap = max(0.0, float(write_gib_per_day)) * GIB
        self._wall = wall_clock
        self._budget_path = None if read_only else budget_path
        self._day = self._utc_day()
        self._spent = 0.0
        self._reserved = 0.0  # held by spills in flight: counted against today, never persisted
        self._budget_dirty = 0.0  # bytes spent since the last file write
        self._budget_write_t = -1e18
        self._budget_warned = False
        if self._budget_path:
            self._budget_load()
        self._units: dict[str, UnitManifest] = {}
        self._lru: OrderedDict[str, None] = OrderedDict()
        self._use_seq: dict[str, int] = {}
        self._seq = 0
        self._by_boundary: dict[RowKey, set[str]] = {}
        self._row_units: dict[RowKey, set[str]] = {}
        self._pins: dict[str, int] = {}
        self._pending_deletes: list[RowKey] = []
        self._stats: dict[str, float] = {k: 0 for k in (
            "published", "evicted", "dropped_verify", "dropped_rebuild", "budget_skips",
            "budget_taken_bytes", "budget_reserved_bytes", "budget_refunded_bytes")}

    # -- manifest files
    def _unit_path(self, uid: str) -> str:
        return os.path.join(self.units_dir, uid[:2], uid + UNIT_SUFFIX)

    @staticmethod
    def _encode(m: UnitManifest) -> bytes:
        import cbor2

        body = cbor2.dumps({
            "v": MANIFEST_VERSION, "unit_id": m.unit_id, "boundary": m.boundary,
            "boundary_key": list(m.boundary_key), "order": [list(k) for k in m.order],
            "endpoints": [list(k) for k in m.endpoints], "ranks": m.ranks,
            "bytes_per_rank": list(m.bytes_per_rank), "created": m.created, "last_use": m.last_use,
            **({"meta": m.meta} if m.meta is not None else {}),
        }, canonical=True)
        return cbor2.dumps({"v": MANIFEST_VERSION, "body": body, "b3": blake3.blake3(body).digest()},
                           canonical=True)

    @staticmethod
    def _decode(data: bytes) -> UnitManifest:
        import cbor2

        outer = cbor2.loads(data)
        if not isinstance(outer, dict) or outer.get("v") != MANIFEST_VERSION:
            raise ValueError("manifest version")
        body = outer["body"]
        if blake3.blake3(body).digest() != outer["b3"]:
            raise ValueError("manifest checksum")
        d = cbor2.loads(body)
        keys = lambda seq: tuple(_norm_key(k) for k in seq)  # noqa: E731
        m = UnitManifest(str(d["unit_id"]), int(d["boundary"]), _norm_key(d["boundary_key"]),
                         keys(d["order"]), keys(d["endpoints"]), int(d["ranks"]),
                         tuple(int(x) for x in d["bytes_per_rank"]), float(d["created"]), float(d["last_use"]),
                         d.get("meta"))
        if unit_id_for(m.order) != m.unit_id:
            raise ValueError("unit_id mismatch")
        return m

    # -- in-memory registry
    def _register(self, m: UnitManifest) -> None:
        self._units[m.unit_id] = m
        self._touch(m.unit_id)
        self._by_boundary.setdefault(m.boundary_key, set()).add(m.unit_id)
        for k in m.rows:
            self._row_units.setdefault(k, set()).add(m.unit_id)

    def _touch(self, uid: str) -> None:
        self._seq += 1
        self._use_seq[uid] = self._seq
        self._lru[uid] = None
        self._lru.move_to_end(uid)

    def _drop_unit(self, uid: str, unlink: bool = True) -> list[RowKey]:
        m = self._units.pop(uid)
        self._lru.pop(uid, None)
        self._use_seq.pop(uid, None)
        self._pins.pop(uid, None)
        s = self._by_boundary.get(m.boundary_key)
        if s is not None:
            s.discard(uid)
            if not s:
                del self._by_boundary[m.boundary_key]
        if unlink and not self.read_only:
            _silent_unlink(self._unit_path(uid))
        freed = []
        for k in m.rows:
            users = self._row_units.get(k)
            if users is None:
                continue
            users.discard(uid)
            if not users:
                del self._row_units[k]
                freed.append(k)
        return freed

    def _used(self) -> list[int]:
        n = len(self._row_units)
        return [n * rb for rb in self.row_bytes]

    # -- API
    def rebuild(self, present_by_rank: Sequence[set[RowKey]]) -> RebuildReport:
        """Load every manifest; keep those whose rows every rank reports; drop the
        rest (unlinked in rw); list rows referenced by no kept manifest per rank."""
        if len(present_by_rank) != self.ranks:
            raise ValueError(f"present_by_rank needs {self.ranks} sets")
        present = [{_norm_key(k) for k in s} for s in present_by_rank]
        self._units.clear()
        self._lru.clear()
        self._use_seq.clear()
        self._by_boundary.clear()
        self._row_units.clear()
        self._pins.clear()
        kept: list[UnitManifest] = []
        dropped: dict[str, str] = {}
        tmp_deleted = 0
        if os.path.isdir(self.units_dir):
            for hh in sorted(os.listdir(self.units_dir)):
                hdir = os.path.join(self.units_dir, hh)
                if not os.path.isdir(hdir):
                    continue
                for name in sorted(os.listdir(hdir)):
                    path = os.path.join(hdir, name)
                    if TMP_MARK in name:
                        if not self.read_only and _silent_unlink(path):
                            tmp_deleted += 1
                        continue
                    if not name.endswith(UNIT_SUFFIX):
                        continue
                    uid = name[:-len(UNIT_SUFFIX)]
                    try:
                        with open(path, "rb") as f:
                            m = self._decode(f.read())
                        if m.unit_id != uid:
                            raise ValueError("file name")
                    except Exception as e:  # noqa: BLE001 - any unreadable manifest is dropped
                        dropped[uid] = f"corrupt: {e}"
                        if not self.read_only:
                            _silent_unlink(path)
                        continue
                    reason = ""
                    if m.ranks != self.ranks:
                        reason = f"ranks {m.ranks} != {self.ranks}"
                    else:
                        for r, p in enumerate(present):
                            if any(k not in p for k in m.rows):
                                reason = f"rows missing on rank {r}"
                                break
                    if reason:
                        dropped[uid] = reason
                        if not self.read_only:
                            _silent_unlink(path)
                        continue
                    kept.append(m)
        for m in sorted(kept, key=lambda m: (m.last_use, m.created, m.unit_id)):
            self._register(m)
        self._stats["dropped_rebuild"] += len(dropped)
        orphans = [sorted(p - self._row_units.keys()) for p in present]
        used = self._used()
        return RebuildReport([m.unit_id for m in kept], dropped, orphans, used,
                             any(u > c for u, c in zip(used, self.capacity)), tmp_deleted)

    def lookup(self, boundary_keys: Sequence[tuple[int, bytes]]) -> UnitManifest | None:
        """``boundary_keys`` in chain order (shallow -> deep, as request.block_hashes);
        scanned from the end, so the deepest stored unit wins. Does not touch LRU."""
        for bk in reversed(boundary_keys):
            ids = self._by_boundary.get(_norm_key(bk))
            if ids:
                return self._units[max(ids, key=lambda u: self._use_seq.get(u, 0))]
        return None

    def has_unit(self, ordered_keys: Sequence[RowKey]) -> bool:
        return unit_id_for(ordered_keys) in self._units

    def missing_rows(self, ordered_keys: Sequence[RowKey]) -> list[RowKey]:
        """Rows not yet referenced by any manifest (the rows a spill must write)."""
        return [k for k in dict.fromkeys(_norm_key(k) for k in ordered_keys) if k not in self._row_units]

    # -- daily write budget (persisted per UTC day)
    def _utc_day(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(self._wall()))

    def _budget_roll(self) -> None:
        """A new UTC day starts from zero. A clock that went backwards keeps the
        recorded day (never hands out a fresh budget for it)."""
        today = self._utc_day()
        if today > self._day:
            self._day, self._spent = today, 0.0
            self._budget_dirty = 1.0
            self._budget_flush(force=True)

    def _budget_load(self) -> None:
        path = self._budget_path
        assert path
        try:
            with open(path, "rb") as f:
                raw = f.read(1 << 16)
        except FileNotFoundError:
            if self._has_cache_data():
                # A cache without a budget record (written before the budget was kept, or the
                # file was removed): what was written today is unknown.
                self._spent = self._bucket_cap
                logger.warning(
                    "KV disk tier: no write-budget record at %s but the cache holds data; "
                    "assuming today's budget (%.0f GiB) is spent, writes resume at 00:00 UTC "
                    "(%s is rewritten from then on)", path, self._bucket_cap / GIB, BUDGET_FILE)
                self._budget_dirty = 1.0
            return
        except OSError as e:
            self._budget_unreadable(path, f"unreadable: {e}")
            return
        try:
            d = json.loads(raw)
            if not isinstance(d, dict) or d.get("v") != BUDGET_VERSION:
                raise ValueError("not a version-%d record" % BUDGET_VERSION)
            day, spent = d["day"], d["spent_bytes"]
            if not isinstance(day, str) or len(day) != 10:
                raise ValueError(f"bad day {day!r}")
            time.strptime(day, "%Y-%m-%d")
            if isinstance(spent, bool) or not isinstance(spent, (int, float)) or not 0 <= spent < 1e18:
                raise ValueError(f"bad spent_bytes {spent!r}")
        except (ValueError, KeyError, TypeError) as e:
            self._budget_unreadable(path, f"corrupt: {e}")
            return
        today = self._day
        if day >= today:  # same day (or the clock stepped back): keep what was spent
            self._day, self._spent = day, float(spent)
            logger.info("KV disk tier: write budget restored: %.2f of %.0f GiB spent on %s (UTC)",
                        self._spent / GIB, self._bucket_cap / GIB, day)
        else:
            logger.info("KV disk tier: write budget: new UTC day %s (last record %s: %.2f GiB)",
                        today, day, float(spent) / GIB)
            self._budget_dirty = 1.0

    def _budget_unreadable(self, path: str, why: str) -> None:
        self._spent = self._bucket_cap
        self._budget_dirty = 1.0
        logger.warning(
            "KV disk tier: write-budget record %s is %s; assuming today's budget (%.0f GiB) is "
            "spent, writes resume at 00:00 UTC (delete the file to start the day from zero)",
            path, why, self._bucket_cap / GIB)

    def _has_cache_data(self) -> bool:
        try:
            with os.scandir(self.units_dir) as it:
                return any(True for _ in it)
        except OSError:
            return False

    def _budget_flush(self, force: bool = False) -> None:
        """Rewrite the budget file when something was spent since the last write and
        the interval or the byte threshold allows (``force``: now). Never raises."""
        if not self._budget_path or self._budget_dirty <= 0:
            return
        now = self._clock()
        if not force and now - self._budget_write_t < BUDGET_FLUSH_S \
                and self._budget_dirty < BUDGET_FLUSH_BYTES:
            return
        body = json.dumps({"v": BUDGET_VERSION, "day": self._day, "spent_bytes": int(self._spent),
                           "cap_gib_per_day": self._bucket_cap / GIB}, sort_keys=True).encode()
        try:
            os.makedirs(os.path.dirname(self._budget_path), mode=0o700, exist_ok=True)
            _write_small_atomic(self._budget_path, body)
        except OSError as e:
            self._budget_write_t = now  # do not retry every spill
            if not self._budget_warned:
                self._budget_warned = True
                logger.warning("KV disk tier: cannot write the write-budget record %s (%s); the "
                               "budget is counted in memory only until it can", self._budget_path, e)
            return
        self._budget_write_t = now
        self._budget_dirty = 0.0

    def budget_flush(self) -> None:
        """Write the budget file now (shutdown, tests)."""
        self._budget_flush(force=True)

    def budget_tick(self) -> None:
        """Called every scheduler step: writes a pending tail once the interval passed."""
        self._budget_flush()

    def budget_take(self, nbytes: int) -> bool:
        """Daily budget: ``write_gib_per_day`` GiB per UTC day, summed over all ranks (one
        index per server). Refuses (taking nothing) what would exceed what is left today."""
        if self.read_only:
            return False
        self._budget_roll()
        if nbytes <= self._bucket_cap - self._spent - self._reserved:
            self._spent += nbytes
            self._budget_dirty += nbytes
            self._stats["budget_taken_bytes"] += nbytes
            self._budget_flush()
            return True
        self._stats["budget_skips"] += 1
        return False

    def budget_reserve(self, nbytes: int) -> bool:
        """Hold ``nbytes`` of today's budget for a spill about to be issued. Refuses (holding
        nothing) what would exceed what is left once spent and held bytes are counted. A hold
        is not a charge: ``budget_settle`` charges what the ranks wrote and frees the rest."""
        if self.read_only:
            return False
        self._budget_roll()
        if nbytes <= self._bucket_cap - self._spent - self._reserved:
            self._reserved += nbytes
            self._stats["budget_reserved_bytes"] += nbytes
            return True
        self._stats["budget_skips"] += 1
        return False

    def budget_settle(self, reserved: int, written: int) -> None:
        """A spill ended: free its hold and charge the bytes the ranks report written (0 for a
        spill that wrote nothing: a timeout, a closed store, an I/O failure before any row)."""
        self._reserved = max(0.0, self._reserved - reserved)
        written = max(0, int(written))
        if written:
            self._budget_roll()
            self._spent += written
            self._budget_dirty += written
            self._stats["budget_taken_bytes"] += written
            self._budget_flush()
        if reserved > written:
            self._stats["budget_refunded_bytes"] += reserved - written

    def budget_left(self) -> float:
        """Today's budget minus the bytes written (holds of spills in flight are not spent)."""
        if not self.read_only:
            self._budget_roll()
        return max(0.0, self._bucket_cap - self._spent)

    def publish(self, boundary: int, boundary_key: tuple[int, bytes], ordered_keys: Sequence[RowKey],
                endpoints: Sequence[RowKey], meta: Mapping[str, Any] | None = None) -> str:
        """Call only after every rank reported every row durable. Writes the
        manifest (tmp + fsync + rename + dir fsync) and refcounts its rows.
        Raises OSError when the manifest cannot be written: the unit is then
        neither on disk nor in the index."""
        if self.read_only:
            raise RuntimeError("DiskUnitIndex is read-only")
        order = tuple(_norm_key(k) for k in ordered_keys)
        if not order:
            raise ValueError("a unit needs at least one ordered key")
        uid = unit_id_for(order)
        if uid in self._units:
            self._touch(uid)
            return uid
        eps = tuple(_norm_key(k) for k in endpoints)
        nrows = len(dict.fromkeys(order + eps))
        now = time.time()
        m = UnitManifest(uid, int(boundary), _norm_key(boundary_key), order, eps, self.ranks,
                         tuple(nrows * rb for rb in self.row_bytes), now, now,
                         None if meta is None else dict(meta))
        path = self._unit_path(uid)
        body = self._encode(m)
        try:
            _makedirs_durable(os.path.dirname(path), self.ns_dir)
            _write_small_atomic(path, body)
        except OSError:
            _silent_unlink(path)  # renamed but not durable: the caller deletes the rows it lists
            raise
        self._register(m)
        self._stats["published"] += 1
        return uid

    def disk_free_ok(self, nbytes: int) -> bool:
        """Runtime guard for spills: True when writing ``nbytes`` more keeps the
        filesystem's free space above the reserve (others share the disk)."""
        return not self.read_only and free_bytes(self.ns_dir) - int(nbytes) >= self.reserve_bytes

    def use(self, unit_id: str) -> None:
        if unit_id in self._units:
            self._touch(unit_id)

    def pin(self, unit_id: str) -> None:
        """Protect a unit from eviction while a fill of it is in flight."""
        if unit_id in self._units:
            self._pins[unit_id] = self._pins.get(unit_id, 0) + 1

    def unpin(self, unit_id: str) -> None:
        n = self._pins.get(unit_id, 0) - 1
        if n > 0:
            self._pins[unit_id] = n
        else:
            self._pins.pop(unit_id, None)

    def evict_to_fit(self, need_bytes_per_rank: int | Sequence[int]) -> EvictResult:
        """Drop least-recently-used unpinned manifests until ``need`` more bytes fit
        on every rank. Returns the dropped ids and the rows (refcount 0) to delete."""
        need = ([int(need_bytes_per_rank)] * self.ranks if isinstance(need_bytes_per_rank, (int, float))
                else [int(x) for x in need_bytes_per_rank])

        def fits() -> bool:
            return all(u + n <= c for u, n, c in zip(self._used(), need, self.capacity))

        dropped: list[str] = []
        freed: list[RowKey] = []
        if not self.read_only:
            for uid in list(self._lru):
                if fits():
                    break
                if self._pins.get(uid):
                    continue
                freed.extend(self._drop_unit(uid))
                dropped.append(uid)
        self._stats["evicted"] += len(dropped)
        return EvictResult(dropped, [list(freed) for _ in range(self.ranks)], fits())

    def drop_rows(self, keys: Iterable[RowKey]) -> list[str]:
        """Verify-fail path: drop every manifest using any of ``keys``. Rows freed
        by that are queued for deletion (``take_row_deletes``)."""
        bad = {_norm_key(k) for k in keys}
        uids = sorted({u for k in bad for u in self._row_units.get(k, ())})
        for uid in uids:
            self._pending_deletes.extend(self._drop_unit(uid))
        self._stats["dropped_verify"] += len(uids)
        return uids

    def take_row_deletes(self) -> list[list[RowKey]]:
        """Rows freed by ``drop_rows`` since the last call, per rank."""
        out, self._pending_deletes = self._pending_deletes, []
        return [list(out) for _ in range(self.ranks)]

    def get(self, unit_id: str) -> UnitManifest | None:
        return self._units.get(unit_id)

    def row_in_use(self, key: RowKey) -> bool:
        """Whether any manifest references ``key`` (a delete must not run then)."""
        return _norm_key(key) in self._row_units

    def stats(self) -> dict[str, float]:
        used = self._used()
        out = dict(self._stats)
        out.update(units=len(self._units), rows=len(self._row_units), used_bytes=max(used),
                   capacity_bytes=min(self.capacity), budget_left_bytes=self.budget_left(), budget_spent_bytes=self._spent,
                   budget_held_bytes=self._reserved,
                   pinned=len(self._pins))
        return out


# --------------------------------------------------------------------------- storage benchmark (CPU only)


def _bench_ns(ranks: int, salt: str) -> dict[str, object]:
    f: dict[str, object] = {k: "bench" for k in NS_REQUIRED}
    f.update(format_version=FORMAT_VERSION, tp_size=ranks, pp_size=1, model_slug="kvdbench", ns_salt=salt)
    return f


def _bench_rank(rank: int, ranks: int, threads: int, rows: int, row_bytes: int, root: str, salt: str,
                allow_buffered: bool, barrier: Any, outq: Any, sustain_s: float = 0.0,
                sustain_bytes_rank: int = 0) -> None:
    """One rank. sustain_s == 0: burst write, read, verified read of ``rows`` rows.
    sustain_s > 0: sustained-write only, for sustain_s seconds (or sustain_bytes_rank),
    keeping at most ``rows`` rows on disk (oldest deleted), one write thread."""
    res: dict[str, Any] = {"rank": rank}
    store = None
    try:
        layout = RowLayout((("bench", "uint8", (row_bytes,), row_bytes),))
        store = DiskRowStore(root, _bench_ns(ranks, salt), rank, layout, read_threads=threads,
                             write_threads=threads, verify=True, allow_buffered=allow_buffered, persist=False)
        rep = store.open()
        res["direct"] = rep.direct
        fb = layout.file_bytes
        depth = max(2, 2 * threads)
        slots = [_aligned_buf(row_bytes) for _ in range(depth)]
        seed = os.urandom(min(row_bytes, 1 << 20))
        for s in slots:
            for off in range(0, row_bytes, len(seed)):
                n = min(len(seed), row_bytes - off)
                s[off:off + n] = seed[:n]
        keys = [(0, blake3.blake3(f"{salt}/{rank}/{i}".encode()).digest()) for i in range(rows)]

        def phase(kind: str) -> tuple[float, float, list[float]]:
            barrier.wait()
            t0 = time.monotonic()
            free = list(range(depth))
            busy: dict[int, int] = {}
            ms: list[float] = []
            i = 0
            while i < rows or busy:
                while i < rows and free:
                    j = free.pop()
                    if kind == "write":
                        slots[j][:32] = keys[i][1]  # unique content per row
                        store.submit_write(i, [(keys[i], [slots[j]])])
                    else:
                        store.submit_read(i, [(keys[i], [slots[j]])])
                    busy[i] = j
                    i += 1
                store._wait_done(0.05)
                for r in store.poll():
                    if r.failed_keys:
                        raise RuntimeError(f"{kind} row {r.txn} failed: {r.failed_keys}")
                    free.append(busy.pop(r.txn))
                    ms.extend(r.row_ms)
            return t0, time.monotonic(), ms

        def sustain() -> tuple[float, list[tuple[float, int]]]:
            barrier.wait()
            t0 = time.monotonic()
            end = t0 + sustain_s
            free = list(range(depth))
            busy: dict[int, tuple[int, RowKey]] = {}
            on_disk: list[RowKey] = []
            events: list[tuple[float, int]] = []
            i = submitted = 0
            while True:
                while free and time.monotonic() < end and submitted < sustain_bytes_rank:
                    j = free.pop()
                    k = (1, blake3.blake3(f"{salt}/{rank}/s{i}".encode()).digest())
                    slots[j][:32] = k[1]
                    store.submit_write(i, [(k, [slots[j]])])
                    busy[i] = (j, k)
                    i += 1
                    submitted += fb
                if not busy:
                    break
                store._wait_done(0.05)
                for r in store.poll():
                    if r.failed_keys:
                        raise RuntimeError(f"sustain row {r.txn} failed: {r.failed_keys}")
                    j, k = busy.pop(r.txn)
                    free.append(j)
                    events.append((time.monotonic(), fb))
                    on_disk.append(k)
                    if len(on_disk) > rows:  # bound the footprint; the device still sees new data
                        store.delete(on_disk[:len(on_disk) - rows])
                        del on_disk[:len(on_disk) - rows]
            return t0, events

        if sustain_s > 0:
            res["sustain"] = sustain()
        else:
            res["write"] = phase("write")
            store.verify = False
            res["read"] = phase("read")
            store.verify = True
            res["read_verify"] = phase("read")
            res["file_bytes"] = fb * rows
    except Exception as e:  # noqa: BLE001 - reported to the parent
        res["error"] = repr(e)
        try:
            barrier.abort()
        except Exception:  # noqa: BLE001
            pass
    finally:
        if store is not None:
            try:
                store.close(wipe=True)
            except Exception:  # noqa: BLE001
                pass
        outq.put(res)


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _run_ranks(ctx: Any, ranks: int, threads: int, a: argparse.Namespace, row_bytes: int, root: str,
               sustain_s: float = 0.0, sustain_bytes_rank: int = 0) -> list[dict[str, Any]]:
    salt = f"{os.getpid()}-{ranks}-{threads}-{sustain_s}-{time.time_ns()}"
    barrier = ctx.Barrier(ranks)
    outq = ctx.Queue()
    procs = [ctx.Process(target=_bench_rank, args=(r, ranks, threads, a.rows, row_bytes, root, salt,
                                                   a.allow_buffered, barrier, outq, sustain_s, sustain_bytes_rank))
             for r in range(ranks)]
    for p in procs:
        p.start()
    results = [outq.get() for _ in procs]
    for p in procs:
        p.join()
    return results


def sustain_rates(events: Sequence[tuple[float, int]], t0: float, burst_s: float = 10.0,
                  steady_s: float = 60.0, window_s: float = 30.0) -> dict[str, float]:
    """GB/s from (completion time, bytes) events: whole run, first ``burst_s``,
    last ``steady_s`` (steady state), and the worst ``window_s`` window. Windows
    shrink for short runs (burst/steady to 1/5 and 1/2 of the run, window to 1/5)."""
    ev = sorted(events)
    if not ev:
        return {k: float("nan") for k in ("burst", "sustained", "steady", "min_window", "seconds", "bytes")}
    t1 = ev[-1][0]
    dur = max(t1 - t0, 1e-9)
    burst_s = min(burst_s, dur / 5)
    steady_s = min(steady_s, dur / 2)
    window_s = min(window_s, dur / 5)

    def rate(a: float, b: float) -> float:
        return sum(n for t, n in ev if a < t <= b) / max(b - a, 1e-9) / 1e9

    wins = []
    w0 = t0
    while w0 + window_s <= t1 + 1e-9:
        wins.append(rate(w0, w0 + window_s))
        w0 += window_s
    total = sum(n for _, n in ev)
    return {"burst": rate(t0 - 1e-9, t0 + burst_s), "sustained": total / dur / 1e9,
            "steady": rate(t1 - steady_s, t1), "min_window": min(wins) if wins else float("nan"),
            "seconds": dur, "bytes": float(total)}


def bench_main(argv: Sequence[str]) -> int:
    import multiprocessing as mp

    ap = argparse.ArgumentParser(prog="python -m vllm.merlin.kv_disk_tier_store bench",
                                 description="O_DIRECT row read/write bench for the NVMe KV tier (CPU only).")
    ap.add_argument("--dir", required=True, help="directory on the device under test")
    ap.add_argument("--row-mib", type=float, default=24.0)
    ap.add_argument("--rows", type=int, default=200, help="rows per rank (also the sustained phase's footprint)")
    ap.add_argument("--ranks", default="2", help="comma list, e.g. 1,2")
    ap.add_argument("--threads", default="1,2,4", help="comma list; read and write threads per rank")
    ap.add_argument("--write", action="store_true",
                    help="report the timed burst write phase and run the sustained-write phase")
    ap.add_argument("--sustain-s", type=float, default=300.0,
                    help="sustained-write seconds per --ranks value (with --write; 0 = skip)")
    ap.add_argument("--sustain-max-gib", type=float, default=150.0,
                    help="cap on bytes written by one sustained run, all ranks (wear bound)")
    ap.add_argument("--reserve-gib", type=float, default=None,
                    help=f"free space never used (default ${RESERVE_ENV} or {DEFAULT_RESERVE_GIB:g})")
    ap.add_argument("--allow-buffered", action="store_true", help="run without O_DIRECT (numbers not valid)")
    a = ap.parse_args(list(argv))
    row_bytes = _round_up(int(a.row_mib * (1 << 20)))
    if a.rows < 1 or row_bytes < ALIGN:
        print("KVDBENCH refused: --rows >= 1 and --row-mib > 0", file=sys.stderr)
        return 2
    rank_list, thread_list = _ints(a.ranks), _ints(a.threads)
    reserve = default_reserve_bytes() if a.reserve_gib is None else int(a.reserve_gib * GIB)
    footprint = max(rank_list) * a.rows * (HEADER_BYTES + _round_up(row_bytes))
    try:
        check_free_space(a.dir, footprint, reserve_bytes=reserve)
    except RuntimeError as e:
        print(f"KVDBENCH refused: {e}", file=sys.stderr)
        return 2
    os.makedirs(a.dir, exist_ok=True)
    root = os.path.join(a.dir, f"kvdbench-{os.getpid()}")
    os.makedirs(root, mode=0o700, exist_ok=False)
    ctx = mp.get_context("spawn")
    rc = 0
    try:
        for ranks in rank_list:
            for threads in thread_list:
                results = _run_ranks(ctx, ranks, threads, a, row_bytes, root)
                errs = [r["error"] for r in results if "error" in r]
                if errs:
                    print(f"KVDBENCH ranks={ranks} threads={threads} error={errs[0]}", file=sys.stderr)
                    rc = 1
                    continue
                total = sum(r["file_bytes"] for r in results)

                def gbps(ph: str) -> float:
                    t0 = min(r[ph][0] for r in results)
                    t1 = max(r[ph][1] for r in results)
                    return total / max(t1 - t0, 1e-9) / 1e9

                ms = [x for r in results for x in r["read_verify"][2]]
                w = f"{gbps('write'):.3f}" if a.write else "na"
                direct = int(all(r.get("direct") for r in results))
                print(f"KVDBENCH ranks={ranks} threads={threads} write_GBps={w} read_GBps={gbps('read'):.3f} "
                      f"read_verify_GBps={gbps('read_verify'):.3f} p50_row_ms={_pct(ms, 0.5):.2f} "
                      f"p95_row_ms={_pct(ms, 0.95):.2f} row_mib={row_bytes / (1 << 20):g} rows={a.rows} "
                      f"direct={direct}", flush=True)
            if a.write and a.sustain_s > 0 and rc == 0:
                # Production write path: one write thread per rank, all ranks at once, beyond any SLC cache.
                cap_rank = int(a.sustain_max_gib * GIB / ranks)
                results = _run_ranks(ctx, ranks, 1, a, row_bytes, root, a.sustain_s, cap_rank)
                errs = [r["error"] for r in results if "error" in r]
                if errs:
                    print(f"KVDBENCH-SUSTAIN ranks={ranks} error={errs[0]}", file=sys.stderr)
                    rc = 1
                    continue
                t0 = min(r["sustain"][0] for r in results)
                ev = [e for r in results for e in r["sustain"][1]]
                sr = sustain_rates(ev, t0)
                direct = int(all(r.get("direct") for r in results))
                ratio = sr["steady"] / sr["burst"] if sr["burst"] > 0 else float("nan")
                print(f"KVDBENCH-SUSTAIN ranks={ranks} write_threads=1 sustain_s={sr['seconds']:.1f} "
                      f"written_GiB={sr['bytes'] / GIB:.2f} burst_write_GBps={sr['burst']:.3f} "
                      f"sustained_write_GBps={sr['sustained']:.3f} steady_write_GBps={sr['steady']:.3f} "
                      f"min_window_write_GBps={sr['min_window']:.3f} steady_over_burst={ratio:.2f} "
                      f"row_mib={row_bytes / (1 << 20):g} direct={direct}", flush=True)
    finally:
        _rmtree(root)
    return rc


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "bench":
        print("usage: python -m vllm.merlin.kv_disk_tier_store bench --dir D [--row-mib 24] [--rows 200] "
              "[--ranks 1,2] [--threads 1,2,4] [--write]", file=sys.stderr)
        return 2
    return bench_main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
