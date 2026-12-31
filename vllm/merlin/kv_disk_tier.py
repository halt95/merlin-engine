# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)

"""NVMe KV tier: an L3 under the host-RAM tier.

Switch: ``MERLIN_KV_DISK_TIER_GIB`` > 0 (GiB per rank), with the host-RAM
tier on (``MERLIN_KV_HOST_TIER_GIB`` > 0) and ``MERLIN_KV_DISK_TIER_DIR``.
Unset, nothing here is constructed: the scheduler manager and the worker keep
``disk_tier`` absent and the metadata fields stay empty.

The on-disk format, integrity checks, unit index and budget are in
``kv_disk_tier_store``. This module wires them into the tier:

* **Worker.** ``DiskTierWorker`` owns one ``DiskRowStore`` per rank
  over the host arena (the mmap arena is page aligned; a row slice is
  O_DIRECT-aligned when its stride is a 4 KiB multiple, else the store
  bounces). The namespace fields come from the scheduler in the first
  metadata (``disk_init``), so every rank and the scheduler agree on one
  namespace. I/O: ``disk_spill`` (host row -> file), ``disk_fill`` (file ->
  host row, one wave per unit), ``disk_delete``. Results go back per rank in
  ``SimpleCPUOffloadWorkerMetadata.disk_reports``.

* **Scheduler spill + L3 eviction.** ``DiskTierScheduler`` picks
  spill candidates from the host eviction order (``UnitTable.plan``, the
  next published units RAM would evict). A spilling unit holds a ref on each
  of its host rows (the RAM tier's lease rule: ``plan`` skips a unit with a
  leased exclusive row), so a row is never overwritten mid-write. Rows are
  content-addressed (the host block's primary key) and de-duplicated. A
  unit is published to the disk index only when every rank reported every
  row durable. Writes are paced by the daily budget and an adaptive limiter
  (§9: AIMD on per-row write latency, no hardcoded GB/s). A unit evicted
  from RAM with a disk copy counts ``host_evicted_to_disk``, not
  ``units_lost``.

* **Promote + persistence.** A waiting request whose hash chain hits
  a disk unit deeper than what GPU/RAM hold is held (``TierPlans.admit``
  returns "wait") while the unit's rows are read into reserved host rows.
  On the all-rank fill ack the rows are keyed and the unit is published as
  an ordinary host unit (``UnitTable.adopt_unit`` + ``publish_unit``); the
  unchanged restore path then restores it. After a failed fill the request
  proceeds cold/RAM; a row that is missing or wrong on disk drops its units; a fill past
  ``FILL_TIMEOUT_S`` lets the request proceed (the fill still lands). A fill that has
  not landed after ``SPILL_TIMEOUT_MIN_S`` is given up: its host rows are free again,
  except a row that a read has not come back from (the kernel may still write to it). At boot
  every rank scans its tree and the scheduler rebuilds the index from the
  manifests whose rows every rank holds; a changed namespace (model, pack,
  weights, KV scales, drafter, picture settings, engine, layout, salt, and every
  engine variable that ``ENV_NOT_IN_KEY`` does not name) is a new directory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import re
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.merlin import kv_disk_tier_compact as kdc
from vllm.merlin import kv_disk_tier_fused as kdf
from vllm.merlin import kv_disk_tier_store as kds
from vllm.merlin.kv_disk_metrics import INFO_LABELS, MetricName

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)

GIB = 1 << 30
MIB = 1 << 20
# A unit is spilled only with at least this many FA pages (writeback.py's
# TINY_FA_PAGES: smaller prefixes prefill faster than they restore).
TINY_FA_PAGES = 2
TIER_LOG_INTERVAL_S = 60.0
# Spill candidates are re-planned at most this often (a plan walks the units).
SPILL_INTERVAL_S = 0.25
# A spill or fill that is not through by then is given up (a hung thread or O_DIRECT stall must
# not pin host rows and the spill window for the rest of the boot). A row that a disk call has
# not come back from stays reserved: the write would store, the read overwrite, its next content.
SPILL_TIMEOUT_MIN_S = 300.0
# After a failed write (a full, read-only or failing disk) nothing is spilled for this long;
# each further failure doubles the pause up to the maximum, one good write ends it.
WRITE_RETRY_MIN_S = 5.0
WRITE_RETRY_MAX_S = 600.0
# After a prune: the drive may report the freed space a little later (xfs frees in the background).
PRUNE_SETTLE_S = 10.0
# Flags: bit 0 = recurrent endpoint.
FLAG_ENDPOINT = 1
META_VERSION = 1
BOOT_PROBE_MAX_BYTES = GIB
# A staged fused fill whose owner never produced a load transfer is read
# serially after this long (seconds), once the owner has no restore left.
FUSED_DISPATCH_GRACE_S = 2.0
# What the folder key reads of the weights (``_weights_identity``). Another value here is another key.
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
WEIGHT_SAMPLE_BYTES = 4096
WEIGHT_SAMPLE_EVERY = 16 * MIB
WEIGHT_ALIKE_MAX = 16
WEIGHT_READ_THREADS = 16
WEIGHT_HEADER_MAX = 100_000_000  # the safetensors format's own limit


def _now() -> float:
    return time.monotonic()


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class DiskTierConfig:
    gib_per_rank: int
    root: str
    persist: bool = True
    mode: str = "rw"
    # Total over all ranks, per day.
    write_gib_per_day: float = 200.0
    # 0 = auto (adaptive limiter only).
    write_rate_max_gbps: float = 0.0
    prune: bool = False
    boot_probe: bool = False
    verify: bool = True
    spill_window_gib: float = 2.0
    read_threads: int = 2
    write_threads: int = 1
    fill_timeout_s: float = 30.0
    # At start: how long reading the model's files for the folder key may take (0: as long as it takes).
    key_timeout_s: float = 30.0
    allow_buffered: bool = False
    # Fused restore and GDN endpoint compaction sub-switches,
    # both default off (nothing here changes with them off).
    fused: bool = False
    fused_chunk_rows: int = kdf.DEFAULT_CHUNK_ROWS
    fused_window: int = kdf.DEFAULT_WINDOW
    fused_min_rows: int = kdf.DEFAULT_MIN_ROWS
    compact: bool = False
    compact_strict: bool = False
    compact_audit: bool = False

    @classmethod
    def from_env(cls) -> DiskTierConfig | None:
        """None when the switch is off (only ``MERLIN_KV_DISK_TIER_GIB`` is
        read then). On, every knob is read and validated now (boot)."""
        from vllm.merlin.envs import read_registered as r

        gib = r("MERLIN_KV_DISK_TIER_GIB")
        if not gib:
            return None
        return cls(
            gib_per_rank=int(gib),
            root=str(r("MERLIN_KV_DISK_TIER_DIR")),
            persist=bool(r("MERLIN_KV_DISK_TIER__PERSIST")),
            mode=str(r("MERLIN_KV_DISK_TIER__MODE")),
            write_gib_per_day=float(r("MERLIN_KV_DISK_TIER__WRITE_GIB_PER_DAY")),
            write_rate_max_gbps=float(r("MERLIN_KV_DISK_TIER__WRITE_RATE_MAX_GBPS")),
            prune=bool(r("MERLIN_KV_DISK_TIER__PRUNE")),
            boot_probe=bool(r("MERLIN_KV_DISK_TIER__BOOT_PROBE")),
            verify=bool(r("MERLIN_KV_DISK_TIER__VERIFY")),
            spill_window_gib=float(r("MERLIN_KV_DISK_TIER__SPILL_WINDOW_GIB")),
            read_threads=int(r("MERLIN_KV_DISK_TIER__READ_THREADS")),
            write_threads=int(r("MERLIN_KV_DISK_TIER__WRITE_THREADS")),
            fill_timeout_s=float(r("MERLIN_KV_DISK_TIER__FILL_TIMEOUT_S")),
            key_timeout_s=float(r("MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S")),
            allow_buffered=bool(r("MERLIN_KV_DISK_TIER__ALLOW_BUFFERED")),
            fused=bool(r("MERLIN_KV_DISK_TIER__FUSED")),
            fused_chunk_rows=int(r("MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS")),
            fused_window=int(r("MERLIN_KV_DISK_TIER__FUSED_WINDOW")),
            fused_min_rows=int(r("MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS")),
            compact=bool(r("MERLIN_KV_DISK_TIER__COMPACT")),
            compact_strict=bool(r("MERLIN_KV_DISK_TIER__COMPACT_STRICT")),
            compact_audit=bool(r("MERLIN_KV_DISK_TIER__COMPACT_AUDIT")),
        )

    def fused_config(self) -> kdf.FusedConfig | None:
        """The fused restore's pipeline config, None with ``__FUSED`` off."""
        if not self.fused:
            return None
        return kdf.FusedConfig(self.fused_chunk_rows, self.fused_window, self.fused_min_rows,
                               max(self.fill_timeout_s, 1e-3))

    def worker_init(self, ns_fields: Mapping[str, object],
                    compact_info: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The ``disk_init`` payload every rank opens its store from.
        ``compact_info`` (``collect_compact_info``) rides along only
        with ``__COMPACT=1``; the worker builds the ``CompactSpec`` from it
        over its own arena layout."""
        out: dict[str, Any] = {
            "root": self.root, "ns_fields": dict(ns_fields), "persist": self.persist,
            "mode": self.mode, "verify": self.verify, "read_threads": self.read_threads,
            "write_threads": self.write_threads, "allow_buffered": self.allow_buffered,
            "boot_probe": self.boot_probe,
        }
        fc = self.fused_config()
        if fc is not None:
            out["fused"] = {"chunk_rows": fc.chunk_rows, "window": fc.window,
                            "min_rows": fc.min_rows, "timeout_s": fc.timeout_s}
        if self.compact:
            if not compact_info or not compact_info.get("groups"):
                raise RuntimeError(
                    "KV disk tier refused: MERLIN_KV_DISK_TIER__COMPACT=1 but this lane has "
                    "no recurrent (GDN) group to compact")
            out["compact"] = {"strict": self.compact_strict,
                              "audit": self.compact_audit or self.compact_strict,
                              **dict(compact_info)}
        return out


# --------------------------------------------------------------------------- namespace


def _within(seconds: float, fn: Callable[[], Any]) -> Any:
    """``fn()``, or TimeoutError when it takes longer (0: no limit). It runs in a daemon thread: a read
    that never comes back cannot be stopped, and it must hold neither the start nor the exit."""
    done: dict[str, Any] = {}

    def run() -> None:
        try:
            done["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - raised again below, in the caller's thread
            done["error"] = e

    t = threading.Thread(target=run, name="kv-disk-key", daemon=True)
    t.start()
    t.join(seconds or None)
    if "error" in done:
        raise done["error"]
    if "value" not in done:
        raise TimeoutError(f"reading the model's files took longer than {seconds:g} s "
                           "(MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S)")
    return done["value"]


def _map_threads(fn: Callable[[Any], bytes], parts: Sequence[Any], threads: int) -> list[bytes]:
    """``fn`` of every part, in order. Daemon threads, unlike those of an executor, which the exit of the
    process waits for."""
    out: list[Any] = [None] * len(parts)
    errors: list[Exception] = []
    todo = iter(range(len(parts)))
    lock = threading.Lock()

    def run() -> None:
        while not errors:
            with lock:
                i = next(todo, None)
            if i is None:
                return
            try:
                out[i] = fn(parts[i])
            except Exception as e:  # noqa: BLE001 - raised again below
                errors.append(e)

    pool = [threading.Thread(target=run, name="kv-disk-key", daemon=True) for _ in range(min(threads, len(parts)))]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    if errors:
        raise errors[0]
    return out


def _sha256_file(path: str) -> str | None:
    """None: there is no such file. One that is there and cannot be read raises: see ``maybe_create``."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except FileNotFoundError:
        return None


def _stable(obj: Any) -> Any:
    """``json.dumps`` default: the same configuration is the same text at every start. The text of a
    set changes from start to start, and so does the memory address in an object's ``str``."""
    if isinstance(obj, (set, frozenset)):
        return sorted(json.dumps(x, sort_keys=True, default=_stable) for x in obj)
    if isinstance(obj, Mapping):
        return dict(obj)
    text = str(obj)
    if not re.search(r"\bat 0x[0-9a-fA-F]+", text):
        return text
    state = getattr(obj, "__dict__", None)
    if state is not None and not callable(obj):
        return {"class": f"{type(obj).__module__}.{type(obj).__qualname__}", "state": dict(state)}
    # Two of these can differ without a sign of it: a cache too many is safe, a shared one is not.
    logger.warning("KV disk tier: %s in the model's configuration has no stable description; every start "
                   "gets a new cache folder", text)
    return text


def _sha256_json(obj: Any) -> str:
    try:
        text = json.dumps(obj, sort_keys=True, default=_stable, separators=(",", ":"))
    except (ValueError, RecursionError):  # an object that contains itself
        text = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _sha256_files(paths: Iterable[str]) -> str | None:
    h = hashlib.sha256()
    n = 0
    for p in sorted(paths):
        d = _sha256_file(p)
        if d is None:
            continue
        h.update(os.path.basename(p).encode() + b"\0" + d.encode() + b"\n")
        n += 1
    return h.hexdigest() if n else None


def _model_identity(model: str | None, hf_obj: Any, revision: Any = None) -> tuple[str, str]:
    """(config sha, weights index sha) of a model dir, else of its HF config and the revision of the repo."""
    if model and os.path.isdir(model):
        cfg = _sha256_file(os.path.join(model, "config.json"))
        idx = _sha256_file(os.path.join(model, "model.safetensors.index.json"))
        if idx is None:
            shards = [
                (n, os.path.getsize(os.path.join(model, n)))
                for n in sorted(os.listdir(model)) if n.endswith(".safetensors")
            ]
            idx = "shards:" + _sha256_json(shards) if shards else "none"
        if cfg is not None:
            return cfg, idx
    to_dict = getattr(hf_obj, "to_dict", None)
    body = to_dict() if callable(to_dict) else hf_obj
    # The commit the config came from: "main" moves, and another revision may differ in the weights only.
    rev = [str(r) for r in (revision, getattr(hf_obj, "_commit_hash", None)) if r]
    return "hf:" + _sha256_json(body), "id:" + _sha256_json([str(model), *rev] if rev else str(model))


_NUMBER_RE = re.compile(r"(?<=\.)\d+(?=\.|$)")


def _tensor_kind(name: str) -> str:
    """The name without its numbers after the first one, which is the layer: the experts of a layer are alike."""
    first = _NUMBER_RE.search(name)
    return name if first is None else name[:first.end()] + _NUMBER_RE.sub("#", name[first.end():])


def _read_at(fd: int, n: int, at: int, path: str) -> bytes:
    out = b""
    while len(out) < n:
        part = os.pread(fd, n - len(out), at + len(out))
        if not part:
            raise OSError(f"{path} is truncated")
        out += part
    return out


def _weight_samples(fd: int, size: int, path: str) -> tuple[bytes, list[tuple[int, int]]]:
    """The header of a weights file and the (offset, length) of each sample that the key reads."""
    head, spans = b"", [(0, size)]
    if path.endswith(".safetensors"):
        n = int.from_bytes(_read_at(fd, 8, 0, path), "little")
        start = 8 + n
        if start > size or n > WEIGHT_HEADER_MAX:
            raise OSError(f"{path} is truncated or not a safetensors file")
        head = _read_at(fd, n, 8, path)
        kinds: dict[str, list[tuple[int, int]]] = {}
        try:
            for name, t in json.loads(head).items():
                if name != "__metadata__":
                    lo, hi = t["data_offsets"]
                    if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo <= hi):
                        raise ValueError(name)
                    kinds.setdefault(_tensor_kind(name), []).append((start + lo, start + hi))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise OSError(f"{path} has no valid safetensors header") from e
        spans = []
        for alike in kinds.values():
            alike.sort()
            if alike[-1][1] > size:
                raise OSError(f"{path} is truncated")
            k = min(len(alike), WEIGHT_ALIKE_MAX)
            spans += [alike[i * len(alike) // k] for i in range(k)]
    samples = []
    for lo, hi in sorted(spans):
        parts = -(-(hi - lo) // WEIGHT_SAMPLE_EVERY)
        for i in range(parts):
            a, b = lo + (hi - lo) * i // parts, lo + (hi - lo) * (i + 1) // parts
            n = min(b - a, WEIGHT_SAMPLE_BYTES)
            samples.append((a + (b - a - n) // 2, n))
    return head, samples


def _index_names(model: str) -> set[str]:
    """The files that the model folder's own index names; none without an index. Raises OSError for an index that
    cannot be read and for a name that leaves the folder: what is behind it is not this model's."""
    path = os.path.join(model, "model.safetensors.index.json")
    try:
        with open(path, "rb") as f:
            names = set(map(str, json.load(f)["weight_map"].values()))
    except FileNotFoundError:
        return set()
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise OSError(f"{model}: model.safetensors.index.json is not a valid index") from e
    for name in sorted(names):
        if os.path.isabs(name) or os.path.normpath(name).split(os.sep)[0] == os.pardir:
            raise OSError(f"{path} names a file outside the model folder: {name[:200]!r}")
    return names


def _weights_identity(model: str | None) -> str:
    """The weights in a model folder: a pack that is built again in its folder can have the same config, the same
    index and the same file sizes.

    Of every weights file: name, size, time of its last change (of the file itself behind a link) and safetensors
    header, and of each tensor the middle 4 KiB of every 16 MiB (a tensor up to 4 KiB whole). Of more than 16 tensors
    of one kind in a layer (the experts) 16 are read, evenly spread: 200 GB take some 10,000 small reads.

    The time makes a copied or touched pack start with an empty cache, which costs a prefill; a pack taken for another
    one costs wrong replies. The samples are for tools that set the time back (cp -p, rsync -a, tar). What neither can
    see: a change that keeps time, names and shapes and touches no sample, such as a few rows of an embedding or one
    expert that is not among the 16. A change while the server loads the model is ``_check_files_unchanged``'s.

    Links are followed (a Hugging Face snapshot, a table shared by several packs). "none" for a repo name: its
    revision is in the key. Raises OSError for a file that cannot be read or is cut short."""
    if not model or not os.path.isdir(model):
        return "none"
    t0 = time.monotonic()
    present = {n for n in os.listdir(model)
               if n.endswith(WEIGHT_SUFFIXES) and not os.path.isdir(os.path.join(model, n))}
    names = present | _index_names(model)
    if not names:
        return "none"
    h = hashlib.sha256()
    count = nbytes = 0
    for name in sorted(names):
        path = os.path.join(model, name)
        if name not in present and not os.path.lexists(path):  # only the index names it: nobody loaded it
            h.update(_sha256_json([name, "missing"]).encode())
            continue
        with open(path, "rb", buffering=0) as f:
            fd = f.fileno()
            st = os.fstat(fd)
            size = st.st_size
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)  # no read-ahead around each sample
            head, samples = _weight_samples(fd, size, path)
            h.update(_sha256_json([name, size, st.st_mtime_ns, hashlib.sha256(head).hexdigest(),
                                   len(samples)]).encode())

            def digest(part: list[tuple[int, int]], fd: int = fd, path: str = path) -> bytes:
                d = hashlib.sha256()
                for at, n in part:
                    d.update(_read_at(fd, n, at, path))
                return d.digest()

            parts = [samples[i:i + 32] for i in range(0, len(samples), 32)]
            for d in _map_threads(digest, parts, WEIGHT_READ_THREADS):
                h.update(d)
        count += len(samples)
        nbytes += len(head) + sum(n for _, n in samples)
    logger.info("KV disk tier: the weights in %s are part of the cache folder's key: %d files with their times, "
                "%d samples, %.1f MiB read in %.2f s. A pack that is copied, touched or built again starts with "
                "an empty cache", model, len(names), count, nbytes / MIB, time.monotonic() - t0)
    return h.hexdigest()


# Model folder -> ``_files_state`` before the workers loaded it, or the error that reading it gave.
_before_load: dict[str, dict[str, tuple[int, int, int] | None] | Exception] = {}


def _files_state(model: str) -> dict[str, tuple[int, int, int] | None]:
    """Size, time of the last change of the content and of the last change at all of each weights and JSON
    file (None: only the index names it), without hidden ones such as merlin's own check mark. The last one can't be set back, as cp -p and tar do with the other."""
    names = {n for n in os.listdir(model) if n.endswith((*WEIGHT_SUFFIXES, ".json")) and not n.startswith(".")}
    names |= _index_names(model)
    out: dict[str, tuple[int, int, int] | None] = {}
    for name in sorted(names):
        try:
            st = os.stat(os.path.join(model, name))
            out[name] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        except FileNotFoundError:
            out[name] = None
    return out


def _model_folders(vllm_config: Any) -> list[str]:
    """The folders that the engine reads the model and the drafter from (none for a repo name)."""
    spec = getattr(vllm_config, "speculative_config", None)
    configs = (vllm_config.model_config, getattr(spec, "draft_model_config", None))
    models = [getattr(c, "model", None) for c in configs]
    return sorted({m for m in models if isinstance(m, str) and os.path.isdir(m)})


def note_files_before_load(vllm_config: Any) -> None:
    """Called before the workers load the model. ``_check_files_unchanged`` compares: the key describes the
    files that are there after the load, and the workers may have read others. Never raises."""
    from vllm.merlin.envs import read_registered

    _before_load.clear()

    def note() -> dict[str, Any]:
        found: dict[str, Any] = {}
        for model in _model_folders(vllm_config):
            try:
                found[model] = _files_state(model)
            except Exception as e:  # noqa: BLE001 - said when the key is made
                found[model] = e
        return found

    try:
        _before_load.update(_within(float(read_registered("MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S")), note))
    except Exception as e:  # noqa: BLE001
        _before_load[""] = e


def _check_files_unchanged() -> None:
    """Raises OSError when a file of the model or the drafter is another one than before the load, or when
    nobody can tell. Nothing noted: nothing to compare (an engine that was not started by EngineCore)."""
    noted = dict(_before_load)
    _before_load.clear()
    for model, before in noted.items():
        if isinstance(before, Exception):
            raise OSError(f"the files of {model or 'the model'} could not be read before the load: {before}")
        now = _files_state(model)
        changed = sorted(n for n in before.keys() | now.keys() if before.get(n) != now.get(n))
        if changed:
            raise OSError(f"{model}: {', '.join(changed[:3])}{' and more' if len(changed) > 3 else ''} changed while "
                          "the server was loading the model, so nobody knows which weights it runs")


def _config_overrides_identity(model_config: Any) -> str:
    """What makes the served config differ from the ``config.json`` the key hashes: ``hf_overrides``
    (with the launcher's ``--context`` YaRN recipe) and ``hf_config_path``. "none" without either.
    The same prompt has other KV under another rope, so each set of overrides is its own cache.

    The field is always present, also as "none": a folder written before it existed does not say
    whether its server had overrides, so no server may read it."""
    over = getattr(model_config, "hf_overrides", None)
    path = getattr(model_config, "hf_config_path", None)
    if path == getattr(model_config, "model", None):
        path = None
    if not over and not path:
        return "none"
    hf = getattr(model_config, "hf_config", None)
    return _sha256_json({
        # What a function changed shows only in the config it returned.
        "overrides": _model_identity(None, hf)[0] if callable(over) and hf is not None else over or {},
        "config_path": _model_identity(path, hf)[0] if path else "none",
    })


_SCALES_RE = re.compile(r"(kv_scales|kv_cache_scales|qsa_kv).*\.json$")


def _kv_scales_identity(model: str | None) -> str:
    if not model or not os.path.isdir(model):
        return "none"
    paths = [os.path.join(model, n) for n in os.listdir(model) if _SCALES_RE.search(n)]
    return _sha256_files(paths) or "none"


def _named_file_identity(path: Any) -> str:
    """The content of a file that a setting names ("none": it names none)."""
    path = str(path or "").strip()
    if not path:
        return "none"
    return _sha256_file(path) or f"unreadable:{os.path.basename(path)}"


def _qsa_scales_identity(environ: Mapping[str, str]) -> dict[str, str]:
    """The KV scales the engine APPLIES beyond the checkpoint's own scale files:
    the sidecar named by ``VLLM_QSA_KV_SCALES`` (the launcher's ``SCALES=``; unset: every QSA
    layer runs at 1.0), the one named by ``MERLIN_INKLING2_KV_SCALES`` (the launcher's ``KV_SCALES=``) and
    the ``MERLIN_QWEN4_QSA_V_HEADROOM`` switch (default on) that
    multiplies selected layers' V scale by 2 or 4 after it loads. The tier stores raw fp8
    bytes: a row written at one scale and read at another is wrong with its header intact."""
    raw = str(environ.get("MERLIN_QWEN4_QSA_V_HEADROOM", "") or "").strip()
    return {
        "qsa_kv_scales_file_sha256": _named_file_identity(environ.get("VLLM_QSA_KV_SCALES")),
        "inkling2_kv_scales_file_sha256": _named_file_identity(environ.get("MERLIN_INKLING2_KV_SCALES")),
        "qsa_v_headroom": "0" if raw == "0" else "1",
    }


def _quant_identity(model: str | None, hf_config: Any, model_config: Any) -> str:
    q = getattr(hf_config, "quantization_config", None)
    files = []
    if model and os.path.isdir(model):
        files = [
            os.path.join(model, n) for n in ("quantization_config.json", "hf_quant_config.json",
                                             "quant_config.json")
            if os.path.exists(os.path.join(model, n))
        ]
    return _sha256_json({
        "method": str(getattr(model_config, "quantization", None)),
        "config": q if q is not None else "none",
        "files": _sha256_files(files) or "none",
    })


# The engine variables that are NOT part of the folder's key, by reason. Every other one that vllm/envs.py or
# vllm/merlin/envs.py registers is, so a new switch counts until somebody names it here. Name one only if the bytes
# of a stored row and what they mean can't depend on it: an empty folder costs a prefill, a wrong hit a wrong reply.
ENV_NOT_IN_KEY: dict[str, tuple[str, ...]] = {
    "address, port, socket or key": (
        "VLLM_PORT", "VLLM_HOST_IP", "VLLM_LOOPBACK_IP", "VLLM_RPC_BASE_PATH", "VLLM_API_KEY",
        "VLLM_DP_MASTER_IP", "VLLM_DP_MASTER_PORT", "VLLM_NIXL_SIDE_CHANNEL_HOST", "VLLM_NIXL_SIDE_CHANNEL_PORT",
        "VLLM_EC_SIDE_CHANNEL_HOST", "VLLM_EC_SIDE_CHANNEL_PORT", "VLLM_P2P_SIDE_CHANNEL_HOST",
        "VLLM_P2P_SIDE_CHANNEL_PORT", "VLLM_MOONCAKE_BOOTSTRAP_PORT", "MOONCAKE_REQUESTER_LOCAL_HOSTNAME",
        "VLLM_RAY_DP_PLACEMENT_NODE_IPS", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY", "S3_ENDPOINT_URL",
    ),
    "a name or number that differs from start to start or from process to process": (
        "VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME", "VLLM_PROCESS_NAME_PREFIX", "VLLM_RAY_BUNDLE_INDICES",
        "CUDA_VISIBLE_DEVICES", "LOCAL_RANK", "VLLM_DP_RANK", "VLLM_DP_RANK_LOCAL",
        "VLLM_SYSTEM_START_DATE",  # goes into the prompt, whose tokens are in the hash
        "VLLM_MAX_AUDIO_PREPROCESS_WORKERS",  # from the number of CPUs
    ),
    # The launcher's topology selector sets the first one, and falls back to another value when it is late.
    "which card does what, and the way between them": ("VLLM_SKIP_P2P_CHECK", "VLLM_PLE_OFFLOAD_HOME_DEVICE"),
    "log, statistics or progress": (
        "VLLM_LOGGING_LEVEL", "VLLM_LOGGING_PREFIX", "VLLM_LOGGING_STREAM", "VLLM_LOGGING_CONFIG_PATH",
        "VLLM_LOGGING_COLOR", "VLLM_CONFIGURE_LOGGING", "VLLM_LOG_STATS_INTERVAL", "VLLM_LOG_BATCHSIZE_INTERVAL",
        "VLLM_LOG_MODEL_INSPECTION", "VLLM_DISABLE_LOG_LOGO", "VLLM_DEBUG_LOG_API_SERVER_RESPONSE",
        "VLLM_REQUEST_BODY_LOG_LEVEL", "VLLM_RINGBUFFER_WARNING_INTERVAL", "NO_COLOR", "FORCE_COLOR",
        "VLLM_NO_USAGE_STATS", "VLLM_DO_NOT_TRACK", "VLLM_USAGE_STATS_SERVER", "VLLM_USAGE_SOURCE",
    ),
    "where files of the engine lie": (
        "VLLM_CACHE_ROOT", "VLLM_CONFIG_ROOT", "VLLM_XLA_CACHE_PATH", "VLLM_ASSETS_CACHE", "VLLM_MEDIA_CACHE",
        "VLLM_DEBUG_DUMP_PATH", "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "LD_LIBRARY_PATH",
        "MERLIN_KV_HOST_TIER_LOCK_PATH",
    ),
    "size and pace of the KV caches in RAM and on the drive": (
        "MERLIN_KV_HOST_TIER_GIB", "MERLIN_KV_TIER_TWIN_SHADOW",  # the launcher sets the second from the first
        "MERLIN_KV_DISK_TIER_DIR", "MERLIN_KV_DISK_TIER_GIB", "MERLIN_KV_DISK_TIER__ALLOW_BUFFERED",
        "MERLIN_KV_DISK_TIER__BOOT_PROBE", "MERLIN_KV_DISK_TIER__FILL_TIMEOUT_S",
        "MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S", "MERLIN_KV_DISK_TIER__MODE", "MERLIN_KV_DISK_TIER__PERSIST",
        "MERLIN_KV_DISK_TIER__PRUNE", "MERLIN_KV_DISK_TIER__READ_THREADS", "MERLIN_KV_DISK_TIER__RESERVE_GIB",
        "MERLIN_KV_DISK_TIER__SPILL_WINDOW_GIB", "MERLIN_KV_DISK_TIER__VERIFY",
        "MERLIN_KV_DISK_TIER__WRITE_GIB_PER_DAY", "MERLIN_KV_DISK_TIER__WRITE_RATE_MAX_GBPS",
        "MERLIN_KV_DISK_TIER__WRITE_THREADS", "MERLIN_KV_DISK_TIER__FUSED",
        "MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS", "MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS",
        "MERLIN_KV_DISK_TIER__FUSED_WINDOW", "MERLIN_KV_DISK_TIER__COMPACT_AUDIT",
        "MERLIN_KV_DISK_TIER__COMPACT_STRICT",
        "MERLIN_KV_DISK_TIER__COMPACT",  # its folders have a key of their own (kds.COMPACT_NS_FIELDS)
    ),
    # A server with these on already keeps rows of both kinds in one cache: short steps, and all steps while a
    # session decodes, are neither widened nor split. The launcher drops them when the user sets another LPT or CHUNK.
    "how many prompt tokens a step takes, and whether a card pair shares its work": (
        "VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS", "MERLIN_QWEN4_HCSP_PREFILL", "MERLIN_QWEN4_HCSP_PREFILL_PP",
        "MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS",
    ),
    # The launcher sets these four by the number of seats. The head turns the drafter's last state into drafts. A start with
    # it split over four cards splits steps of up to 8 requests only, so its cache already holds rows from steps of both kinds.
    "how many seats the start has": (
        "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD",  # where the draft head runs: it reads the drafter's state and writes no KV
        "MERLIN_FOUR_CARD_DRAFT_GRAPHS",  # whether that head is inside the recorded draft step or follows it
        "MERLIN_FOUR_CARD_HEAD_PP_COMM",  # which communicator carries that head's exchange
        "MERLIN_PROMPT_STEPS_TO",  # steps before the server is ready, whose requests end there
    ),
    "in the key as a field of its own": (
        "VLLM_QSA_KV_SCALES", "MERLIN_INKLING2_KV_SCALES", "MERLIN_QWEN4_QSA_V_HEADROOM",
        "MERLIN_KV_DISK_TIER__NS_SALT", "VLLM_PP_LAYER_PARTITION",
    ),
}
_ENV_NOT_IN_KEY = frozenset(name for names in ENV_NOT_IN_KEY.values() for name in names)
# Read by the engine without being registered: these count too.
ENV_UNREGISTERED = (
    "FLASHINFER_SM8X_FP8_SMALLQ", "FLA_USE_FAST_OPS", "LAMPORT_RS_SCONV", "NEMOCHONK_GDP_FUSED_VERIFY",
    "NEMOCHONK_MTP_SKINNY_GEMM", "USE_DEFAULT_FLA_NORM",
    "VLLM_K3_SHARDED_MARKOV", "VLLM_KIMI_K3_DSA_LL64", "VLLM_MINIMAX_M3_MSA_CUTLASS_MIN_BATCH",
    "VLLM_MISTRAL_FUSED_AR_WIDE_MAX_TOKENS", "VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL",
    "VLLM_MISTRAL_GDN_VERIFY_GLUE", "VLLM_MISTRAL_ROUTED_MOE_OVERLAP", "VLLM_MISTRAL_SP_RESIDUAL",
    "VLLM_MISTRAL_SP_RESIDUAL_LOCAL_PROLOGUE",
    "VLLM_MISTRAL_SP_RESIDUAL_LOCAL_PROLOGUE_MIN_TOKENS", "VLLM_MISTRAL_SP_RESIDUAL_MIN_TOKENS", "VLLM_ML4_FUSIONS",
)


def _env_settings() -> dict[str, Any]:
    """Every engine variable that counts, as the engine reads it: unset and its default are one value."""
    from vllm import envs

    out: dict[str, Any] = {name: os.environ.get(name) for name in ENV_UNREGISTERED}
    for name, read in envs.environment_variables.items():
        if name in _ENV_NOT_IN_KEY:
            continue
        try:
            out[name] = read()
        except Exception:  # noqa: BLE001 - a value that the engine refuses where it needs it
            out[name] = ["refused", os.environ.get(name)]
    return out


# What the engine's compile cache hashes of each configuration goes into the key too, without the fields below.
CONFIG_PARTS = ("model", "cache", "parallel", "speculative", "attention", "kernel", "engram", "offload", "load",
                "device", "mamba", "diffusion", "additional")
# Whole configurations that stay out: requests at once and step sizes with the capture sizes that follow from them,
# logs, replies, connectors, and LoRA (its requests are neither written nor read).
CONFIG_PARTS_NOT_IN_KEY = (
    "scheduler", "compilation", "observability", "profiler", "structured_outputs", "reasoning", "watermark",
    "aux_output", "watchdog", "kv_transfer", "kv_events", "ec_transfer", "ec_events", "ec_manager", "weight_transfer",
    "lora", "logging",
    "quant",  # made from the model's: its quantisation settings are in "model"
)
CONFIG_NOT_IN_KEY: dict[str, tuple[str, ...]] = {
    # The path: its content counts (config, weights, JSON files). The rest is about sampling and replies.
    "model": ("model", "generation_config", "override_generation_config", "max_logprobs"),
    "cache": ("kv_offloading_size",),  # the size of the cache in RAM
    "multimodal": ("mm_encoder_fp8_scale_path",),  # its content counts
    # A digest of the files in Triton's cache folder, which the engine writes itself while it serves: with it
    # every start after a tuning had a new, empty folder. Which variant of a kernel is the fast one is no matter here.
    "kernel": ("triton_autotune_cache_identity",),
}
# The fields that the compile cache leaves out although rows depend on them.
CONFIG_ALSO_IN_KEY: dict[str, tuple[str, ...]] = {
    "cache": ("kv_sharing_fast_prefill", "swa_bounded_replay"),
    "speculative": ("quantization", "kv_cache_dtype", "draft_tensor_parallel_size", "index_share_for_mtp_iteration"),
    "multimodal": ("mm_processor_kwargs", "media_io_kwargs", "video_pruning_rate", "video_pruning_method"),
    "load": ("load_format", "model_loader_extra_config"),  # "dummy" is other weights
}


def _without_paths(text: Any) -> Any:
    """A Hugging Face config as JSON text without the folder it was read from."""
    try:
        body = json.loads(text)
    except (TypeError, ValueError):
        return text

    def strip(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "_name_or_path"}
        return [strip(v) for v in x] if isinstance(x, list) else x

    return strip(body)


def _config_factors(part: str, config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    read = getattr(config, "compile_factors", None)
    if callable(read):
        out = dict(read())
    elif isinstance(config, Mapping):
        out = dict(config)
    else:
        out = {f: getattr(config, f, None) for f in getattr(config, "__dataclass_fields__", ())}
    if isinstance(out.get("draft_model_config"), Mapping):
        out["draft_model_config"] = _model_factors(out["draft_model_config"])
    if part == "model":
        out = _model_factors(out)
        out["max_model_len"] = _context_length(config)
    for name in CONFIG_NOT_IN_KEY.get(part, ()):
        out.pop(name, None)
    for name in CONFIG_ALSO_IN_KEY.get(part, ()):
        out["+" + name] = getattr(config, name, None) or None  # an empty one is none
    return out


def _context_length(mc: Any) -> Any:
    """The length that was asked for. Left to the engine, it is what fits into the free memory at this start,
    and that is another number at the next one. It counts only where it changes the positions themselves."""
    length = getattr(mc, "max_model_len", None)
    if getattr(mc, "original_max_model_len", length) != -1 and not getattr(mc, "max_model_len_unset", False):
        return length
    kinds: set[Any] = set()

    def look(x: Any) -> None:
        if isinstance(x, Mapping):
            kinds.update(x[k] for k in ("rope_type", "type") if isinstance(x.get(k), str))
            for v in x.values():
                look(v)

    text = getattr(mc, "hf_text_config", None)
    look(getattr(text, "rope_parameters", None))
    look(getattr(text, "rope_scaling", None))
    return "auto" if kinds <= {"default", "mrope", "yarn", "linear", "llama3"} else ["auto", length]


def _model_factors(factors: Mapping[str, Any]) -> dict[str, Any]:
    return {k: _without_paths(v) if k in ("hf_config", "hf_text_config") else v
            for k, v in factors.items() if k not in CONFIG_NOT_IN_KEY["model"]}


def _settings_identity(vllm_config: Any) -> dict[str, str]:
    """Setting -> digest of its value, so that the next server can name the ones that changed (``_changed``)."""
    mc = vllm_config.model_config
    mm = getattr(mc, "multimodal_config", None)
    parts = {part: getattr(vllm_config, part + "_config", None) for part in CONFIG_PARTS}
    parts["multimodal"] = mm
    out = {f"{part}.{name.removeprefix('+')}": value
           for part, c in parts.items() for name, value in _config_factors(part, c).items()}
    out.update(_env_settings())
    return {name: _sha256_json(value)[:32] for name, value in out.items()}


def _changed(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    """The names in which the key of an older folder (its NAMESPACE.json) and this server's differ."""
    a, b = dict(old), dict(new)
    sa, sb = a.pop("settings", None), b.pop("settings", None)
    names = [k.removesuffix("_sha256") for k in b if k in a and a[k] != b[k]]
    if isinstance(sa, Mapping) and isinstance(sb, Mapping):
        names += [k for k in sorted({*sa, *sb}) if sa.get(k) != sb.get(k)]
    return names or ["the engine's version"]  # an older one, whose key had fewer fields


def _library_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in ("torch", "triton", "flashinfer-python", "transformers"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "none"
    return out


def _model_files_identity(model: str | None) -> str:
    """The JSON and Python files of a model folder: the picture, video and sound settings live there under several
    names, and none of them is in a prompt's hash. A repo name: the revision is in the key."""
    if not model or not os.path.isdir(model):
        return "none"
    return _sha256_files(os.path.join(model, n) for n in os.listdir(model)
                         if n.endswith((".json", ".py")) and not n.startswith(".")
                         and os.path.isfile(os.path.join(model, n))) or "none"


def _engine_git_sha() -> str:
    """The build's commit when the wheel carries one, else a digest of the
    tier's own sources (an engine change must start a new namespace)."""
    try:
        from vllm import _version  # type: ignore[attr-defined]

        for attr in ("__commit_id__", "commit_id"):
            v = getattr(_version, attr, None)
            if v:
                return str(v)
        m = re.search(r"g([0-9a-f]{7,40})", str(getattr(_version, "__version__", "")))
        if m:
            return m.group(1)
    except Exception:  # noqa: BLE001 - no generated version module in a source tree
        pass
    import vllm

    base = os.path.dirname(os.path.abspath(vllm.__file__))
    paths = []
    for sub in ("merlin", os.path.join("v1", "simple_kv_offload"), os.path.join("v1", "core")):
        d = os.path.join(base, sub)
        if os.path.isdir(d):
            paths += [os.path.join(d, n) for n in os.listdir(d) if n.endswith(".py")]
    return "src:" + (_sha256_files(paths) or "none")[:40]


def _group_desc(kv_cache_config: Any) -> list[list[Any]]:
    """Per group: [index, manager/spec kinds, layer names, block size, page bytes,
    sliding-window reach]. 0.35 ``KVCacheGroup`` carries ``kv_cache_specs`` (a dict),
    ``manager_config``, ``block_size`` and ``distinct_specs``; the 0.32 ``kv_cache_spec``
    attribute is gone (reading it left every group as NoneType / page -1)."""
    out = []
    for i, g in enumerate(getattr(kv_cache_config, "kv_cache_groups", ()) or ()):
        try:
            page = int(g.page_size_bytes)
        except Exception:  # noqa: BLE001 - a group double without specs
            page = -1
        try:
            mgr = g.manager_cls.__name__
        except Exception:  # noqa: BLE001
            mgr = type(getattr(g, "manager_config", None)).__name__
        specs = sorted({type(sp).__name__ for sp in (getattr(g, "distinct_specs", ()) or ())})
        try:
            reach = int(g.sliding_window_reach)
        except Exception:  # noqa: BLE001 - a manager without a window
            reach = 0
        out.append([
            i, "/".join([mgr, *specs]), list(getattr(g, "layer_names", ())),
            int(getattr(g, "block_size", 0) or 0), page, reach,
        ])
    return out


def _pp_split(hf: Any, pp: int) -> str:
    """Layers on each pipeline stage as the engine builds them ("" without PP): the text of
    VLLM_PP_LAYER_PARTITION as far as the layer count is not known here."""
    if pp <= 1:
        return ""
    from vllm import envs

    try:
        from vllm.distributed.utils import get_pp_indices

        text = hf.get_text_config() if hasattr(hf, "get_text_config") else hf
        if pattern := getattr(text, "hybrid_layer_pattern", None):  # NemoChonk splits by blocks
            from vllm.models.mistral.mistral_large5.pp_ep import block_kinds

            layers = len(block_kinds(pattern))
        else:
            layers = int(text.num_hidden_layers)
        stages = (get_pp_indices(layers, rank, pp) for rank in range(pp))
        return ",".join(str(end - start) for start, end in stages)
    except Exception:  # noqa: BLE001 - a config without a layer count, or a split the model will refuse
        return (envs.VLLM_PP_LAYER_PARTITION or "").replace(" ", "")


def _check_weights_are_in_the_folder(vllm_config: Any) -> None:
    """Raises OSError when the weights come from somewhere else than the model's folder or repo: from there they
    can be others tomorrow under the same name, and nothing here would see it."""
    spec = getattr(vllm_config, "speculative_config", None)
    for load in (getattr(vllm_config, "load_config", None), getattr(spec, "draft_load_config", None)):
        extra = getattr(load, "model_loader_extra_config", None)
        name = str(getattr(load, "load_format", "")).lower()
        # ipc_cache: a daemon keeps the weights of an earlier load, also after the folder has got others.
        if name in ("tensorizer", "ipc_cache", "modelexpress") or (
                isinstance(extra, Mapping) and "tensorizer_uri" in extra):
            raise OSError(f"they are loaded with {name}, not from the model's folder")
    for c in (vllm_config.model_config, getattr(spec, "draft_model_config", None)):
        source = getattr(c, "model_weights", None)
        if source and source != c.model:
            raise OSError(f"they are loaded from {source}, not from the model's folder")


def collect_ns_fields(vllm_config: Any, kv_cache_config: Any, hash_block_size: int,
                      *, environ: Mapping[str, str] | None = None) -> dict[str, object]:
    """Every ``kds.NS_REQUIRED`` field for this engine, plus ``model_slug``
    and the test salt (``MERLIN_KV_DISK_TIER__NS_SALT``). Built once on the
    scheduler side and sent to the workers, so all agree."""
    import vllm

    mc = vllm_config.model_config
    cc = vllm_config.cache_config
    pc = vllm_config.parallel_config
    sc = getattr(vllm_config, "speculative_config", None)
    model = getattr(mc, "model", None)
    hf = getattr(mc, "hf_config", None)
    cfg_sha, idx_sha = _model_identity(model, hf, getattr(mc, "revision", None))
    _check_weights_are_in_the_folder(vllm_config)
    weights = drafter_weights = _weights_identity(model)
    if sc is not None and getattr(sc, "method", None):
        dmc = getattr(sc, "draft_model_config", None)
        dcfg, didx = _model_identity(getattr(dmc, "model", None), getattr(dmc, "hf_config", None),
                                     getattr(dmc, "revision", None))
        drafter = f"{sc.method}:{dcfg}:{didx}"
        if getattr(dmc, "model", None) != model:
            drafter_weights = _weights_identity(getattr(dmc, "model", None))
        spec_tokens = int(getattr(sc, "num_speculative_tokens", 0) or 0)
    else:
        drafter, spec_tokens, drafter_weights = "none", 0, "none"
    try:
        from vllm.platforms import current_platform

        cap = current_platform.get_device_capability()
        capability = f"{cap.major}.{cap.minor}" if cap is not None else "unknown"
    except Exception:  # noqa: BLE001 - a CPU test double
        capability = "unknown"
    fields: dict[str, object] = {
        "format_version": kds.FORMAT_VERSION,
        "engine_version": str(getattr(vllm, "__version__", "unknown")),
        "engine_git_sha": _engine_git_sha(),
        "model_config_sha256": cfg_sha,
        "config_overrides_sha256": _config_overrides_identity(mc),
        "weights_index_sha256": idx_sha,
        # Always present, also as "none": a folder written before these two existed does not say whose KV it holds.
        "weights_sample_sha256": weights,
        "drafter_weights_sample_sha256": drafter_weights,
        "quant_config_sha256": _quant_identity(model, hf, mc),
        "kv_scales_sha256": _kv_scales_identity(model),
        "model_files_sha256": _model_files_identity(model),
        "drafter_files_sha256": _model_files_identity(getattr(getattr(sc, "draft_model_config", None), "model", None)),
        "library_versions": _library_versions(),
        "drafter_identity": drafter,
        "kv_cache_dtype": str(cc.cache_dtype),
        "kv_cache_layout": str(getattr(cc, "kv_cache_layout", None)),
        "block_size": int(cc.block_size),
        "hash_block_size": int(hash_block_size),
        "hash_algo": str(cc.prefix_caching_hash_algo),
        "kv_groups": _group_desc(kv_cache_config),
        "tp_size": int(pc.tensor_parallel_size),
        "pp_size": int(pc.pipeline_parallel_size),
        "pp_split": _pp_split(hf, int(pc.pipeline_parallel_size)),
        # How the positions of a block are dealt over the cards: rows of the same shape hold other tokens
        # under another setting.
        "dcp_size": int(getattr(pc, "decode_context_parallel_size", 1) or 1),
        "pcp_size": int(getattr(pc, "prefill_context_parallel_size", 1) or 1),
        "cp_interleave_size": int(getattr(pc, "cp_kv_cache_interleave_size", 1) or 1),
        "draft_dcp_size": int(getattr(sc, "draft_decode_context_parallel_size", 0) or 0),
        "recoverssm": bool(getattr(cc, "use_recoverssm", False)),
        "mamba_cache_mode": str(getattr(cc, "mamba_cache_mode", "none")),
        "mamba_ssm_dtype": str(getattr(cc, "mamba_ssm_cache_dtype", "auto")),
        "spec_tokens": spec_tokens,
        "device_capability": capability,
        "model_slug": os.path.basename(str(model).rstrip("/")) or "model",
    }
    # The stored compressed indexer keys were rounded by
    # one rotary or the other. Only when on, so that folders written with it off keep their name.
    if (os.environ if environ is None else environ).get("VLLM_MERLIN_QSA_ROPE_FP32") == "1":
        fields["qsa_rope_fp32"] = "1"
    # NONE_HASH is set by init_none_hash(), which the 0.35 EngineCore runs AFTER the
    # scheduler (and so this tier) is built. It is read lazily: here only when it is
    # already set; else ``DiskTierScheduler`` adds it at first use (never a refusal).
    nh = none_hash_hex()
    if nh is not None:
        fields["none_hash_hex"] = nh
    fields.update(_qsa_scales_identity(os.environ if environ is None else environ))
    fields["mm_encoder_scales_file_sha256"] = _named_file_identity(
        getattr(getattr(mc, "multimodal_config", None), "mm_encoder_fp8_scale_path", None))
    fields["settings"] = _settings_identity(vllm_config)
    _check_files_unchanged()  # last: a change while the key was read counts too
    return kds.with_env_salt(fields, environ)


def none_hash_hex() -> str | None:
    """Hex of ``kv_cache_utils.NONE_HASH`` in THIS process, or None while
    ``init_none_hash()`` has not run (it is an annotation-only global until then)."""
    from vllm.v1.core import kv_cache_utils

    nh = getattr(kv_cache_utils, "NONE_HASH", None)
    return None if nh is None else bytes(nh).hex()


def collect_compact_info(kv_cache_config: Any) -> dict[str, Any] | None:
    """What a worker needs to build the ``CompactSpec`` over its own
    arena layout. ``groups``: ``gid -> [MambaSpec.state_content_size_bytes,
    layer names]`` for every recurrent (GDN) group; ``tensor_layers``: layer
    name -> the layers that share its arena tensor. None: no such group."""
    from vllm.v1.kv_cache_interface import MambaSpec

    groups: dict[str, list[Any]] = {}
    for gid, g in enumerate(getattr(kv_cache_config, "kv_cache_groups", ()) or ()):
        specs = getattr(g, "kv_cache_specs", None) or {}
        rec = {name: sp for name, sp in specs.items() if isinstance(sp, MambaSpec)}
        if rec:
            sizes = {int(sp.state_content_size_bytes) for sp in rec.values()}
            # One state size per group; with two the compaction would have to
            # cut the larger one, so the smaller-state layers stay whole.
            groups[str(gid)] = [max(sizes), [n for n, sp in rec.items()
                                             if int(sp.state_content_size_bytes) == max(sizes)]]
    if not groups:
        return None
    tensor_layers: dict[str, list[str]] = {}
    for t in getattr(kv_cache_config, "kv_cache_tensors", ()) or ():
        layers = list(t.layers)
        for name in layers:
            tensor_layers[name] = layers
    return {"groups": groups, "tensor_layers": tensor_layers}


# --------------------------------------------------------------------------- keys


def row_key(key: bytes) -> kds.RowKey:
    """``BlockHashWithGroupId`` -> ``RowKey``."""
    return kds.split_block_hash_with_group_id(key)


def engine_key(rk: Sequence[Any]) -> bytes:
    """``RowKey`` -> ``BlockHashWithGroupId``."""
    from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

    return make_block_hash_with_group_id(BlockHash(bytes(rk[1])), int(rk[0]))


@dataclass
class UnitDesc:
    """A host unit as the disk stores it: distinct host rows by primary key
    (chain order), every unit key mapped onto its row."""

    rows: list[kds.RowKey]
    blocks: list[Any]
    keys: list[tuple[bytes, int, int]]  # (engine key, row index, flags)
    row_tokens: list[int]
    endpoints: list[kds.RowKey]
    boundary_key: kds.RowKey
    fa_pages: int

    def meta(self) -> dict[str, Any]:
        return {
            "v": META_VERSION,
            "keys": [[*row_key(k), ri, fl] for k, ri, fl in self.keys],
            "tok": list(self.row_tokens),
        }


def decode_meta(meta: Mapping[str, Any] | None) -> tuple[list[tuple[bytes, int, int]], list[int]] | None:
    if not meta or meta.get("v") != META_VERSION:
        return None
    keys = [(engine_key((g, h)), int(ri), int(fl)) for g, h, ri, fl in meta["keys"]]
    return keys, [int(t) for t in meta["tok"]]


def describe_unit(units: Any, unit: Any, fa_gid: int, full_gids: frozenset[int]) -> UnitDesc | None:
    """The disk shape of a published, host-complete unit; None when it has
    no chain order (a hand-built unit) or a member is missing on the host."""
    from vllm.v1.core.kv_cache_utils import get_group_id

    order = list(units.ordered(unit))
    if not unit.order or not order:
        return None
    rows: list[kds.RowKey] = []
    blocks: list[Any] = []
    toks: list[int] = []
    by_block: dict[int, int] = {}
    keys: list[tuple[bytes, int, int]] = []
    endpoints: list[kds.RowKey] = []
    boundary_key = None
    fa_pages = 0
    for key in order:
        blk = units._host_block(key)
        if blk is None or blk.block_hash is None:
            return None
        ri = by_block.get(blk.block_id)
        if ri is None:
            ri = by_block[blk.block_id] = len(rows)
            rows.append(row_key(blk.block_hash))
            blocks.append(blk)
            n = blk.block_hash_num_tokens
            toks.append(-1 if n is None else int(n))
        flags = FLAG_ENDPOINT if key in unit.endpoints else 0
        if flags:
            endpoints.append(rows[ri])
        keys.append((key, ri, flags))
        gid = get_group_id(key)
        if gid in full_gids and not flags:
            fa_pages += 1
        if gid == fa_gid and not flags:
            boundary_key = row_key(key)  # chain order: the last is deepest
    if boundary_key is None:
        return None
    return UnitDesc(rows, blocks, keys, toks, list(dict.fromkeys(endpoints)), boundary_key,
                    fa_pages)


# --------------------------------------------------------------------------- shutdown

_draining = False


_weights_changed = False  # this server's weights may be others than those the key describes


_WEIGHT_QUESTIONS = ("has_incomplete_weight_update", "compute_weight_checksums")  # these only read


def note_worker_call(method: Any) -> None:
    """The engine core calls ``method`` on the workers, or "sleep" for a sleep that drops the weights. One that can
    change the weights ends the cache's use for this run: its folder belongs to the weights of the start."""
    global _weights_changed
    if isinstance(method, str) and method in _WEIGHT_QUESTIONS:
        return
    if isinstance(method, str) and "weight" not in method and method not in ("sleep", "load_model", "apply_model"):
        return
    if not _weights_changed and os.environ.get("MERLIN_KV_DISK_TIER_GIB", "0").strip() not in ("", "0"):
        logger.warning("KV disk tier: off for the rest of this run, because %s can change the weights that the cache "
                       "belongs to. The next start uses the folder again",
                       method if isinstance(method, str) else "a function sent to the workers")
    _weights_changed = True


def stop_new_spills() -> None:
    """The engine has been asked to stop: start no more writes, so that the drain can end."""
    global _draining
    _draining = True


# --------------------------------------------------------------------------- spill limiter (§9)


class SpillLimiter:
    """Adaptive spill rate: a token bucket whose rate follows the drive.

    Per completed row write the latency per MiB enters an EWMA; the floor
    is the best EWMA seen (relaxing slowly). The rate grows 10 % per
    observation window while the EWMA stays under 1.5x the floor and halves
    when it climbs over 2x (an SLC-cache cliff is a latency step). The cap is
    ``write_rate_max`` (0 = none). No GB/s constant is assumed."""

    START_BPS = 1.0e9
    FLOOR_BPS = 32.0e6
    RATE_CEIL_BPS = 1.0e12  # a bound on the float, not a device figure (box 12-10 printed 1e41 GB/s)
    WINDOW_ROWS = 8

    def __init__(self, cap_gbps: float, burst_bytes: float, clock: Callable[[], float] = _now):
        self.cap = cap_gbps * 1e9 if cap_gbps > 0 else float("inf")
        self.rate = min(self.cap, self.START_BPS)
        self.burst = max(1.0, float(burst_bytes))
        self.tokens = self.burst
        self._clock = clock
        self._t = clock()
        self.ewma: float | None = None
        self.floor: float | None = None
        self.state = "start"
        self.cliffs = 0
        self._seen = 0

    def allowance(self) -> float:
        now = self._clock()
        self.tokens = min(self.burst, self.tokens + max(0.0, now - self._t) * self.rate)
        self._t = now
        return self.tokens

    def take(self, nbytes: float) -> None:
        self.allowance()
        self.tokens -= nbytes

    def observe(self, row_ms: Iterable[float], row_bytes: int) -> None:
        mib = max(row_bytes / MIB, 1e-6)
        for ms in row_ms:
            x = float(ms) / mib
            self.ewma = x if self.ewma is None else 0.75 * self.ewma + 0.25 * x
            self.floor = self.ewma if self.floor is None else min(self.floor * 1.002, self.ewma)
            self._seen += 1
            if self._seen % self.WINDOW_ROWS:
                continue
            if self.ewma > 2.0 * self.floor:
                if self.state != "backoff":
                    self.cliffs += 1
                self.rate = max(self.FLOOR_BPS, self.rate * 0.5)
                self.state = "backoff"
            elif self.ewma < 1.5 * self.floor:
                self.rate = min(self.cap, self.RATE_CEIL_BPS, self.rate * 1.1)
                self.state = "grow"
            else:
                self.state = "hold"


# --------------------------------------------------------------------------- scheduler side


@dataclass
class _Spill:
    txn: int
    uid: int
    desc: UnitDesc
    written: list[kds.RowKey]
    nbytes: int
    t0: float
    boundary: int
    acks: dict[int, tuple[list, dict]] = field(default_factory=dict)
    deadline: float = float("inf")
    held: int = 0  # write budget held at issue (settled in _spill_done)
    wbytes: dict[int, int] = field(default_factory=dict)  # rank -> bytes it reports written
    cancelled: bool = False
    busy: dict[kds.RowKey, set[int]] = field(default_factory=dict)  # as in _Fill
    busy_blocks: dict[kds.RowKey, list[Any]] = field(default_factory=dict)


@dataclass
class _Fill:
    txn: int
    manifest: kds.UnitManifest
    keys: list[tuple[bytes, int, int]]
    row_tokens: list[int]
    need: list[int]
    got: list[Any]
    present: list[tuple[int, Any]]
    epoch: int
    t0: float
    acks: dict[int, tuple[list, dict]] = field(default_factory=dict)
    done: bool = False
    # Fused restore. ``fused``: None (the serial fill), "pending" (rows
    # keyed and the unit staged, waiting for the owner's load transfer), "sent"
    # (the worker runs the chunked read + H2D). ``unit``: the staged unit;
    # ``aliased``: (key, host block) alias keys inserted onto rows that were
    # already resident, to undo on a failed fill.
    fused: str | None = None
    owner: str | None = None
    unit: Any = None
    aliased: list[tuple[bytes, Any]] = field(default_factory=list)
    deadline: float = float("inf")  # given up then (a fused fill in flight: by its runner)
    cancelled: bool = False
    # Rows whose host block a rank's disk read may still write to -> those ranks (kds.ROW_BUSY).
    busy: dict[kds.RowKey, set[int]] = field(default_factory=dict)
    busy_blocks: dict[kds.RowKey, list[Any]] = field(default_factory=dict)  # the blocks kept for them


@dataclass
class _ReqState:
    txn: int | None = None
    deadline: float = 0.0
    epoch: int = 0  # request.num_preemptions at the lookup: a re-admission looks up again


class DiskTierScheduler:
    """Scheduler half of the NVMe tier, owned by the SimpleCPUOffload manager
    (``manager.disk_tier``). See the module docstring."""

    @classmethod
    def maybe_create(cls, manager: Any, vllm_config: Any, kv_cache_config: Any,
                     hash_block_size: int) -> DiskTierScheduler | None:
        global _draining, _weights_changed
        _draining = _weights_changed = False
        cfg = DiskTierConfig.from_env()
        if cfg is None:
            return None
        if getattr(manager, "tier_runtime", None) is None:
            raise RuntimeError(
                "KV disk tier refused: MERLIN_KV_DISK_TIER_GIB needs the host-RAM KV tier "
                "(MERLIN_KV_HOST_TIER_GIB > 0) on this lane"
            )
        ns: dict[str, object] = {}
        off = ""
        try:
            ns = _within(cfg.key_timeout_s, lambda: collect_ns_fields(vllm_config, kv_cache_config, hash_block_size))
        except Exception as e:  # noqa: BLE001 - whatever is wrong with a file in the model's folder
            # Without the key nobody knows whose KV a folder holds: no folder is opened, the server starts without.
            what = str(e) if isinstance(e, OSError) else f"{type(e).__name__}: {e}"
            off = f"cannot tell which weights the cache would belong to: {what}"
        info = collect_compact_info(kv_cache_config) if cfg.compact else None
        if cfg.compact and info is None:
            raise RuntimeError(
                "KV disk tier refused: MERLIN_KV_DISK_TIER__COMPACT=1 but this lane has no "
                "recurrent (GDN) group to compact")
        return cls(cfg, manager, ns, vllm_config.parallel_config.world_size, hash_block_size,
                   compact_info=info, off=off)

    def __init__(self, cfg: DiskTierConfig, manager: Any, ns_fields: Mapping[str, object],
                 ranks: int, hash_block_size: int, *, clock: Callable[[], float] = _now,
                 compact_info: Mapping[str, Any] | None = None, off: str = "") -> None:
        self.cfg = cfg
        self.compact_info = dict(compact_info) if compact_info else None
        # Per-rank row bytes by group (a compacted GDN row is smaller).
        self.gid_bytes: list[dict[int, int]] = []
        self._fused_cfg: kdf.FusedConfig | None = cfg.fused_config()
        self._cstats: dict[int, dict[str, float]] = {}
        self._walk_step, self._walk_seen, self._step_rank = -1, set(), 0
        self.m = manager
        # The namespace needs NONE_HASH, which the 0.35 EngineCore sets (init_none_hash)
        # after this tier is built: resolved at first use (``_resolve_ns``), never refused
        # for being unset yet. Fields that already carry it resolve now.
        self._ns_base: dict[str, object] = dict(ns_fields)
        self._ns: tuple[dict[str, object], str, str] | None = None
        self._ns_waits = 0
        if not off:
            self._resolve_ns()
        self.ranks = int(ranks)
        self.hbs = int(hash_block_size)
        self.clock = clock
        self.state = "init"  # init -> live | refused
        self.reason = ""
        self.index: kds.DiskUnitIndex | None = None
        self.row_bytes: list[int] = []
        self._init_sent = False
        self._init: dict[int, dict] = {}
        self._init_by: float | None = None  # a request waits for the stores to open until then
        self._locks: dict[str, kds.NamespaceLock | kds.ReaderLock] = {}  # namespace folder -> our claim on it
        self._open_ranks: set[int] = set()  # refused: ranks whose store is open until they report it closed
        self._out_close = False  # refused: the workers have still to be told to close their stores
        self._others: list[tuple[str, int]] = []  # cache folders with another key: (name, bytes)
        self._own_dirs: set[str] = set()  # the workers' store folders (compact siblings), from their init reports
        self._txn = 0
        self._spills: dict[int, _Spill] = {}
        self._fills: dict[int, _Fill] = {}
        self._fill_by_unit: dict[str, int] = {}
        # Given-up transactions with a busy row, by (kind, txn): nothing of that kind is issued meanwhile.
        self._stuck: dict[tuple[str, int], _Spill | _Fill] = {}
        self._req: dict[str, _ReqState] = {}
        self._spilled: dict[int, str] = {}  # host unit uid -> disk unit id
        self._writing: Counter = Counter()  # rows an in-flight spill writes
        self._relied: Counter = Counter()  # rows an in-flight spill/fill needs
        self._new_rows = 0  # rows in flight not yet referenced by the index
        self._out_spill: dict[int, list] = {}
        self._out_fill: dict[int, list] = {}
        self._out_delete: list[tuple[int, kds.RowKey]] = []
        self._out_cancel: list[tuple[str, int]] = []
        self._deferred: set[kds.RowKey] = set()
        self._last_scan = -1e9
        # The last spill scan stopped with victims left that only need time (the in-flight
        # window, the rate bucket, the per-scan cap): has_pending_work() keeps stepping.
        self._spill_backlog = False
        self._write_retry_s = 0.0  # the current pause after failed writes; 0 = the last write was good
        self._write_off_until = -1e18
        self.c: Counter = Counter()
        # The bucket holds the whole in-flight window (per-rank window x ranks): a burst of one
        # rank's window would be smaller than a unit that the window itself admits.
        self.limiter = SpillLimiter(cfg.write_rate_max_gbps,
                                    cfg.spill_window_gib * GIB * max(1, self.ranks), clock)
        self._fill_ms: deque[float] = deque(maxlen=1024)
        self._read_gbps: deque[float] = deque(maxlen=1024)
        self._last_log = clock()
        self._logged: tuple | None = None
        self._hook_units: Any = None
        # Fused restore, option a: called once per finished
        # fill as listener(fill, ok, unit) after the rows were keyed and the
        # unit published (ok) or released (not ok). ``fill.got`` are the
        # host rows (row order ``fill.need``), ``fill.txn`` the I/O txn.
        self.fill_listeners: list[Callable[[_Fill, bool, Any], None]] = [self._fused_listener]
        self._full_gids: frozenset[int] = frozenset()
        self._fa_gid: int | None = None
        logger.info(
            "KV disk tier: on, dir=%s ns=%s cap=%d GiB/rank mode=%s persist=%s "
            "write_budget=%.0f GiB/day rate_max=%s spill_window=%.2f GiB fill_timeout=%.0f s "
            "(experimental, untested until gated)",
            cfg.root, self.ns16, cfg.gib_per_rank, cfg.mode, cfg.persist,
            cfg.write_gib_per_day,
            "auto" if cfg.write_rate_max_gbps <= 0 else f"{cfg.write_rate_max_gbps:.2f} GB/s",
            cfg.spill_window_gib, cfg.fill_timeout_s,
        )
        if off:
            self._init_sent = True  # the workers are never told to open a store
            self._refuse(off)

    # -- namespace (lazy NONE_HASH)
    def _resolve_ns(self) -> bool:
        """Fix the namespace once NONE_HASH is known; False while it is not set yet."""
        if self._ns is not None:
            return True
        fields = dict(self._ns_base)
        if fields.get("none_hash_hex") is None:
            nh = none_hash_hex()
            if nh is None:
                return False
            fields["none_hash_hex"] = nh
        digest = kds.namespace_digest(fields)[:16]
        self._ns = (fields, digest, kds.namespace_dir(self.cfg.root, fields))
        return True

    @property
    def ns_fields(self) -> dict[str, object]:
        return self._ns[0] if self._ns is not None else self._ns_base

    @property
    def ns16(self) -> str:
        return self._ns[1] if self._ns is not None else "pending"

    @property
    def ns_dir(self) -> str:
        if self._ns is None:
            raise RuntimeError("KV disk tier: namespace dir read before NONE_HASH was set")
        return self._ns[2]

    # -- plumbing
    def _units(self) -> Any:
        rt = getattr(self.m, "tier_runtime", None)
        units = getattr(rt, "units", None) if rt is not None else None
        if units is not None and units is not self._hook_units:
            self._hook_units = units
            units.disk_saved = self._saved
            from vllm.merlin.kv_host_tier_units import GroupKind

            full = [g.group_id for g in units.groups if g.kind is GroupKind.FULL]
            self._full_gids = frozenset(full)
            self._fa_gid = min(full) if full else None
        return units

    def _next_txn(self) -> int:
        self._txn += 1
        return self._txn

    def _row_total(self, gid: int) -> int:
        """On-disk bytes of one row of ``gid`` summed over the ranks (compaction:
        a compacted GDN row is smaller than the plain row)."""
        return sum(gb.get(int(gid), rb) for gb, rb in zip(self.gid_bytes, self.row_bytes)) \
            if self.gid_bytes else sum(self.row_bytes)

    def _saved(self, unit: Any) -> bool:
        """``UnitTable.disk_saved``: a complete disk copy of ``unit`` exists."""
        duid = self._spilled.get(unit.uid)
        ok = duid is not None and self.index is not None and self.index.get(duid) is not None
        if not ok and self.state == "live" and self.cfg.mode == "rw":
            self.c["spill_late"] += 1
        return ok

    # -- per step
    def build(self, meta: Any, step: int) -> None:
        """Fill this step's ``disk_*`` metadata fields."""
        if not self._init_sent:
            if not self._resolve_ns():
                # init_none_hash() has not run in this process yet: wait, no refusal.
                self._ns_waits += 1
                if self._ns_waits in (1, 100, 10000):
                    logger.warning(
                        "KV disk tier: waiting for NONE_HASH (init_none_hash has not run in this "
                        "process; %d step(s) so far); the worker init is deferred", self._ns_waits)
                self.maybe_log()
                return
            if self._ns_waits:
                logger.info("KV disk tier: NONE_HASH set after %d step(s); namespace=%s",
                            self._ns_waits, self.ns16)
            self._init_sent = True
            # Before any rank opens its store: opening deletes unfinished files (and wipes with persist=off).
            if self._claim(self.ns_dir):
                top = os.path.dirname(self.ns_dir)
                # A warning, not a refusal: a container that runs as root on a user's folder, and
                # filesystems without modes (exfat, ntfs3), look like this and are fine.
                if why := kds.folder_exposure(top):
                    logger.warning(
                        "KV disk tier: check who can write to %s: %s. Whoever can may delete the cache or "
                        "put a false one in its place, which gives wrong replies; mode 0700 and the "
                        "server's own user close it", top, why)
                meta.disk_init = self.cfg.worker_init(self.ns_fields, self.compact_info)
        elif self._out_close:
            self._out_close = False
            meta.disk_init = {"close": True}
        if self.state == "live":
            self._expire_spills()
            self._expire_fills()
            self._spill_scan(step)
            self._flush_deferred()
            self.index.budget_tick()
            if self._fused_cfg is not None:
                self._dispatch_fused(meta)
        if self._out_spill:
            meta.disk_spill, self._out_spill = self._out_spill, {}
        if self._out_fill:
            meta.disk_fill, self._out_fill = self._out_fill, {}
        if self._out_delete:
            meta.disk_delete, self._out_delete = self._out_delete, []
        if self._out_cancel:
            meta.disk_cancel, self._out_cancel = self._out_cancel, []
        self.maybe_log()

    def on_worker_meta(self, reports: Mapping[int, Mapping[str, Any]], step: int) -> None:
        """Per-rank reports from ``SimpleCPUOffloadWorkerMetadata.disk_reports``."""
        if not reports:
            return
        for rank, rep in reports.items():
            if "init" in rep:
                self._init[int(rank)] = rep["init"]
            if rep.get("closed"):
                self._open_ranks.discard(int(rank))
                if self.state == "refused" and not self._open_ranks:
                    self._unlock()
            if "cstats" in rep:
                self._cstats[int(rank)] = dict(rep["cstats"])
            if "probe" in rep:
                p = rep["probe"]
                logger.info("KV disk tier: boot probe rank=%s write_GBps=%.2f read_GBps=%.2f "
                            "bytes=%d (burst only)", rank, p.get("write_GBps", 0.0),
                            p.get("read_GBps", 0.0), p.get("bytes", 0))
            for txn, res in rep.get("w", {}).items():
                sp = self._spills.get(txn)
                if sp is not None:
                    sp.acks[int(rank)] = (res[0], res[1])
                    sp.wbytes[int(rank)] = int(res[2])
                    self._note_busy(sp, int(rank))
                    self.limiter.observe(res[4], max(self.row_bytes or [MIB]))
            for txn, res in rep.get("r", {}).items():
                f = self._fills.get(txn)
                if f is not None:
                    f.acks[int(rank)] = (res[0], res[1])
                    self._note_busy(f, int(rank))
                    if res[3] > 0:
                        self._read_gbps.append(res[2] / res[3] / 1e9)
            for kind, txn, k, why in rep.get("late", ()):
                self._row_idle(kind, txn, k, why, int(rank))
        if self.state == "init" and len(self._init) >= self.ranks:
            self._go_live()
        for txn in [t for t, s in self._spills.items() if len(s.acks) >= self.ranks]:
            self._spill_done(self._spills.pop(txn))
        for txn in [t for t, f in self._fills.items() if len(f.acks) >= self.ranks]:
            self._fill_done(self._fills.pop(txn), step)

    @staticmethod
    def _note_busy(op: _Spill | _Fill, rank: int) -> None:
        for k, why in (op.acks[rank][1] or {}).items():
            if why == kds.ROW_BUSY:
                op.busy.setdefault(k, set()).add(rank)

    def _hung(self, kind: str) -> bool:
        return any(k == kind for k, _ in self._stuck)

    def _release(self, kind: str, op: _Spill | _Fill, blocks: Iterable[tuple[kds.RowKey, Any]]) -> None:
        """``op`` has ended: free its host ``blocks`` (row, block), except those that a disk call still
        uses. They are not handed out again before the call has come back, however long it takes: a
        read could write to them, and a write would store whatever is in them under the old key."""
        free = []
        for k, b in blocks:
            (op.busy_blocks.setdefault(k, []) if op.busy.get(k) else free).append(b)
        self.m.cpu_block_pool.free_blocks(free)
        if op.busy_blocks:
            self._stuck[(kind, op.txn)] = op
            self.c[f"{kind}_stuck_rows"] += len(op.busy_blocks)
            logger.error(
                "KV disk tier: %d %s(s) at %s have not come back after %.0f s. Their host rows stay "
                "reserved until they do. The RAM cache serves on; no further %ss are sent to the disk",
                len(op.busy_blocks), kind, self.cfg.root, self.clock() - op.t0, kind)

    def _row_idle(self, kind: str, txn: int, key: kds.RowKey, why: str, rank: int) -> None:
        """``rank``'s disk call for a row of a given-up transaction has come back."""
        op = (self._fills if kind == "read" else self._spills).get(txn) or self._stuck.get((kind, txn))
        if op is None:
            return
        op.busy.get(key, set()).discard(rank)
        if why in kds.ROW_LOST and self.index is not None:
            self.index.drop_rows([key])
            self._take_index_deletes()
        if (kind, txn) not in self._stuck:
            return  # another rank has not answered yet: _release settles it
        if not op.busy.get(key) and key in op.busy_blocks:
            self.m.cpu_block_pool.free_blocks(op.busy_blocks.pop(key))
            if kind == "write":
                self._written(key)
        if not op.busy_blocks:
            del self._stuck[(kind, txn)]
            if not self._hung(kind):
                logger.info("KV disk tier: the %ss at %s that hung have come back", kind, self.cfg.root)

    # -- one writing server per namespace folder
    def _claim(self, ns_dir: str) -> bool:
        """Take the folder's lock (mode ro writes and deletes nothing: it only keeps a prune away). False:
        another running server has it, or the folder is not writable, and the tier is refused."""
        if ns_dir in self._locks:
            return True
        if self.cfg.mode != "rw":
            reader = kds.ReaderLock(ns_dir)
            for _ in range(20):  # a server that prunes looks at every folder for a moment
                if reader.acquire():
                    self._locks[ns_dir] = reader
                    return True
                time.sleep(0.05)
            self._refuse(f"another server's --kv-disk-cache-prune is deleting the cache folder {ns_dir}")
            return False
        lock = kds.NamespaceLock(ns_dir)
        try:
            owner = lock.acquire()
        except OSError as e:
            self._refuse(f"cannot create {lock.path}: {e}")
            return False
        if owner is not None:
            self._refuse(
                f"another running server ({owner}) uses the cache folder {ns_dir}; give each server its "
                "own --kv-disk-dir, or start this one with --kv-disk-mode ro")
            return False
        self._locks[ns_dir] = lock
        return True

    def close(self) -> None:
        """The engine shuts down (its workers have closed their stores): save the write budget
        and free the folder for the next server."""
        if self.index is not None:
            self.index.budget_flush()
        self._unlock()

    def _unlock(self) -> None:
        for lock in self._locks.values():
            lock.release()
        self._locks.clear()

    # -- boot (persistence)
    def _go_live(self) -> None:
        reps = [self._init.get(r, {}) for r in range(self.ranks)]
        refused = [(r, rep.get("reason", "")) for r, rep in enumerate(reps)
                   if rep.get("status") not in ("accepted", "new")]
        if refused:
            r, why = refused[0]
            self._refuse(f"rank {r}: {why or reps[r].get('status', 'no report')}")
            return
        self._own_dirs = {str(n) for rep in reps for n in (rep.get("own_dirs") or ())}
        # The compact stores' sibling folders: claimed so that another server's prune keeps them.
        if not all(self._claim(os.path.join(os.path.dirname(self.ns_dir), n)) for n in sorted(self._own_dirs)):
            return
        self.row_bytes = [int(rep["file_bytes"]) for rep in reps]
        self.gid_bytes = [{int(g): int(b) for g, b in (rep.get("row_bytes_by_gid") or {}).items()}
                          for rep in reps]
        if self._fused_cfg is not None:
            bad = [(r, rep.get("fused_off", "")) for r, rep in enumerate(reps) if not rep.get("fused")]
            if bad:
                self._fused_cfg = None
                self.c["fused_unavailable"] += 1
                logger.error(
                    "KV disk tier: MERLIN_KV_DISK_TIER__FUSED=1 but rank %d cannot run the fused "
                    "restore (%s); the serial fill is the only path for this boot", bad[0][0],
                    bad[0][1] or "no reason reported")
        ro = self.cfg.mode == "ro"
        # The daily write budget lives in the dir's top folder, beside the namespaces: it
        # counts the drive's wear, which a model or layout change does not reset. persist=off
        # wipes the cache units but keeps this record (it holds no KV), so a restart cannot
        # get around the wear cap.
        top = os.path.dirname(self.ns_dir)
        budget_path = os.path.join(top, kds.BUDGET_FILE)
        last = self._last_folder()  # before a prune deletes it
        # Before the space check: after an update the old build's folder may fill the drive.
        pruned, others = self._prune_other_namespaces()
        settled = time.monotonic() + (PRUNE_SETTLE_S if pruned else 0.0)
        try:
            while self.index is None:
                try:
                    self.index = kds.DiskUnitIndex(
                        self.ns_dir, self.ranks, self.cfg.gib_per_rank * GIB, self.row_bytes,
                        write_gib_per_day=self.cfg.write_gib_per_day, read_only=ro,
                        budget_path=None if ro else budget_path,
                        own_dirs=[os.path.join(top, n) for n in self._own_dirs],
                    )
                except kds.NoSpaceError as e:
                    if time.monotonic() < settled:
                        time.sleep(0.1)
                    elif others and not self.cfg.prune:
                        new = "" if last is None else f"This start needs a new folder, {self._because(last)}. "
                        raise kds.NoSpaceError(
                            f"{e}. {new}{others / GIB:.1f} GiB in {top} are caches of other models, settings or "
                            "engine builds, which this server never reads: start it with --kv-disk-cache-prune "
                            "to delete those that no running server uses") from None
                    else:
                        raise
            rr = self.index.rebuild([set(map(tuple, rep.get("present", ()))) for rep in reps])
        except Exception as e:  # noqa: BLE001 - every refusal is reported, never silent
            self._refuse(str(e))
            return
        orphans = 0
        if not ro:
            for r, keys in enumerate(rr.orphans_by_rank):
                orphans += len(keys)
                self._out_delete.extend((r, k) for k in keys)
            if rr.over_capacity:
                ev = self.index.evict_to_fit(0)
                for r, keys in enumerate(ev.rows_to_delete):
                    self._out_delete.extend((r, k) for k in keys)
        status = "accepted" if all(rep.get("status") == "accepted" for rep in reps) else "new"
        st = self.index.stats()
        self.state = "live"
        self._announce(status == "accepted", last, st)
        logger.info(
            "KV disk tier: namespace=%s %s units=%d rows=%d bytes=%.2f GiB/rank dropped=%d "
            "orphans=%d direct=%s aligned=%s bounce_rows=%s mode=%s persist=%s fused=%s compact=%s",
            self.ns16, status, int(st["units"]), int(st["rows"]), st["used_bytes"] / GIB,
            len(rr.dropped), orphans, all(rep.get("direct") for rep in reps),
            all(rep.get("aligned") for rep in reps),
            sum(int(rep.get("bounce", 0)) for rep in reps), self.cfg.mode, self.cfg.persist,
            "on" if self._fused_cfg is not None else "off",
            ("strict" if self.cfg.compact_strict else "on") if self.cfg.compact else "off",
        )
        if self.cfg.compact:
            for r, rep in enumerate(reps):
                logger.info("KV disk tier: rank %d compact namespace %s row_bytes_by_gid=%s plain=%d",
                            r, rep.get("compact_status", "?"), rep.get("row_bytes_by_gid"),
                            rep.get("file_bytes", 0))

    def _last_folder(self) -> tuple[str, Mapping[str, Any]] | None:
        """(name, key fields) of the folder that a server used last for this model with another key. One that can't be
        read, such as one another server is deleting, is named and passed over."""
        top, slug = os.path.dirname(self.ns_dir), self.ns_fields.get("model_slug")
        found: tuple[float, str, Mapping[str, Any]] | None = None
        try:
            names = os.listdir(top)
        except OSError as e:
            logger.warning("KV disk tier: the other cache folders in %s could not be read: %s", top, e)
            return None
        for name in names:
            path = os.path.join(top, name)
            try:
                if path == self.ns_dir or not os.path.isdir(path) or kds.guarding_dir(path) != path:
                    continue  # guarding_dir: a plain, finished folder of this cache
                with open(os.path.join(path, kds.NAMESPACE_FILE), encoding="utf-8") as f:
                    fields = json.load(f)["fields"]
                at = max(os.stat(p).st_mtime for p in (path, path + kds.LOCK_SUFFIX) if os.path.exists(p))
                if fields.get("model_slug") == slug and (found is None or at > found[0]):
                    found = at, name, fields
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                logger.warning("KV disk tier: the cache folder %s could not be read: %s: %s", path, type(e).__name__, e)
        return None if found is None else found[1:]

    def _because(self, last: tuple[str, Mapping[str, Any]]) -> str:
        names = _changed(last[1], kds.canonical_ns_fields(self.ns_fields))
        more = f" and {len(names) - 8} more" if len(names) > 8 else ""
        return f"because these settings are not those of {last[0]}: {', '.join(names[:8])}{more}"

    def _announce(self, again: bool, last: tuple[str, Mapping[str, Any]] | None, st: Mapping[str, float]) -> None:
        """One line at start: is this the cache of the server before, or an empty one, and why."""
        name = os.path.basename(self.ns_dir)
        if again:
            text = (f"the cache folder {name} is used again: {int(st['units'])} entries, "
                    f"{st['used_bytes'] / GIB:.2f} GiB per rank")
        elif last is None:
            text = f"the new, empty cache folder {name} is used: there is none for this model yet"
        else:
            text = f"a new, empty cache folder {name} is used, {self._because(last)}"
        if self._others:
            names = [n for n, _ in self._others if last is None or again or n != last[0]]
            more = f" ({', '.join(names[:5])}{' and more' if len(names) > 5 else ''})" if names else ""
            text += (f". Other cache folders in {os.path.dirname(self.ns_dir)}: {len(self._others)} with "
                     f"{sum(b for _, b in self._others) / GIB:.2f} GiB in all{more}. They are never read by this "
                     "server and do not count towards its size limit; you can delete those that no server uses, or "
                     "start with --kv-disk-cache-prune")
        logger.log(logging.WARNING if self._others or not (again or last is None) else logging.INFO,
                   "KV disk tier: %s", text)

    def _refuse(self, why: str) -> None:
        self.state, self.reason = "refused", why
        self.index = None
        logger.error(
            "KV disk tier: namespace=%s refused(%s) -- the NVMe tier is OFF for this boot; "
            "the host-RAM tier serves alone", self.ns16, why,
        )
        # The folder is free for another server, once no rank has it open any more (a rank's close
        # still deletes there with persist=off).
        self._open_ranks = {r for r, rep in self._init.items() if rep.get("status") in ("accepted", "new")}
        self._out_close = bool(self._open_ranks)
        if not self._open_ranks:
            self._unlock()

    def _prune_other_namespaces(self) -> tuple[int, int]:
        """Delete (``prune``) or note (``_announce``) the cache folders of other models, settings and
        builds. Returns the bytes deleted and the bytes that a prune could still delete, as far as this
        server can tell."""
        pruned = left = 0
        top = os.path.dirname(self.ns_dir)
        # The compact stores' own namespace folders are siblings of the plain one: theirs, not foreign.
        mine = {os.path.basename(self.ns_dir), *self._own_dirs}
        if self.cfg.boot_probe:  # rank 0 is writing there now
            mine.add(os.path.basename(kds.namespace_dir(
                self.cfg.root, {**self.ns_fields, "ns_salt": kds.BOOT_PROBE_SALT})))
        try:
            names = sorted(os.listdir(top))
        except OSError:
            return pruned, left
        for name in names:
            path = os.path.join(top, name)
            if name in mine or not os.path.isdir(path):
                continue
            size = kds.dir_used_bytes(path)
            guard = kds.guarding_dir(path)
            if guard is None:
                logger.warning(
                    "KV disk tier: %s (%.2f GiB) is not a finished cache folder of this engine; it is "
                    "never read and never deleted", path, size / GIB)
            elif self.cfg.prune and self.cfg.mode == "rw":
                # The guard first: a server that is starting holds it before it opens its other folders,
                # and must not find one of those locked by us.
                locks = [kds.NamespaceLock(d) for d in dict.fromkeys((guard, path)) if d not in self._locks]
                readers = [kds.ReaderLock(d) for d in dict.fromkeys((guard, path))]
                owner, gone = None, False
                try:
                    for lock in locks:
                        owner = lock.acquire()
                        if owner is not None:
                            break
                    else:
                        if all(r.acquire(exclusive=True) for r in readers):
                            gone = kds.remove_namespace(path)
                        else:
                            owner = "read-only"
                except OSError as e:
                    owner = str(e)
                finally:
                    for lock in (*readers, *locks):
                        lock.release()
                if owner is not None:
                    logger.warning("KV disk tier: namespace %s (%.2f GiB) not pruned: another running "
                                   "server uses it (%s)", name, size / GIB, owner)
                elif gone:
                    pruned += size
                    logger.info("KV disk tier: pruned namespace %s (%.2f GiB)", name, size / GIB)
                else:
                    logger.warning("KV disk tier: namespace %s could not be deleted completely, %.2f GiB "
                                   "are left", name, kds.dir_used_bytes(path) / GIB)
            else:
                left += size
                self._others.append((name, size))
        return pruned, left

    # -- deletes
    def _queue_delete(self, rank: int, keys: Iterable[kds.RowKey]) -> None:
        for k in keys:
            if self._writing[k] or self._relied[k]:
                self._deferred.add(k)
            else:
                self._out_delete.append((rank, k))

    def _flush_deferred(self) -> None:
        if not self._deferred or self.index is None:
            return
        for k in list(self._deferred):
            if self._writing[k] or self._relied[k]:
                continue
            self._deferred.discard(k)
            if not self.index.row_in_use(k):
                self._out_delete.append((-1, k))

    def _take_index_deletes(self) -> None:
        assert self.index is not None
        for r, keys in enumerate(self.index.take_row_deletes()):
            self._queue_delete(r, keys)

    # -- spill
    def _spill_scan(self, step: int) -> None:
        index = self.index
        units = self._units()
        if index is None or units is None or self._fa_gid is None:
            return
        rw = self.cfg.mode == "rw"
        if (_draining or _weights_changed) and rw:
            self._spill_backlog = False  # what is in flight finishes, no more
            return
        now = self.clock()
        if now - self._last_scan < SPILL_INTERVAL_S:
            return
        self._last_scan = now
        for gone in self._spilled.keys() - units.units.keys():  # unit ids are not given out twice
            del self._spilled[gone]
        if not rw:
            return
        if now < self._write_off_until:
            self._spill_backlog = False  # no reason to keep an idle engine stepping
            return
        if self._hung("write"):
            self._spill_backlog = False
            return
        window = self.cfg.spill_window_gib * GIB * self.ranks
        inflight = sum(s.nbytes for s in self._spills.values())
        self._spill_backlog = False
        if inflight >= window:
            self.c["spill_window_full"] += 1
            self._spill_backlog = True
            return
        pool_rows = int(getattr(self.m, "num_cpu_blocks", 0) or 0)
        if pool_rows <= 0:
            return
        plan = units.plan(pool_rows, step, displace_published=True, count=False)
        spilling = {s.uid for s in self._spills.values()}
        issued = 0
        for uid in plan.victims:
            if issued >= 4:
                self._spill_backlog = True
                break
            if now < self._write_off_until:
                break  # a publish of this scan failed
            # Written once for the life of the RAM unit, also when the disk has dropped it since: a disk
            # that holds fewer units than RAM would otherwise rewrite them in turn without end. So a
            # conversation dropped from a full disk is not written again while its copy in RAM lives.
            if uid in spilling or uid in self._spilled:
                continue
            unit = units.units.get(uid)
            if (unit is None or unit.adapter or uid not in units._published or units.is_superseded(uid)
                    or not units.is_host_complete(unit)):
                continue
            desc = describe_unit(units, unit, self._fa_gid, self._full_gids)
            if desc is None:
                self.c["spill_skip_shape"] += 1
                continue
            if desc.fa_pages < TINY_FA_PAGES:
                continue
            duid = kds.unit_id_for(desc.rows)
            if index.get(duid) is not None:
                self._spilled[uid] = duid
                self.c["spill_dedupe_units"] += 1
                continue
            # A unit larger than the disk never fits: on to the next, before anything can end the scan at it.
            if any(len(desc.rows) * rb > cap for rb, cap in zip(self.row_bytes, index.capacity)):
                self._spilled[uid] = duid  # not described again at every scan
                self.c["spill_skip_capacity"] += 1
                continue
            missing = index.missing_rows(desc.rows)
            if any(self._writing[k] for k in missing):
                continue  # another spill is writing a shared row; next scan
            nbytes = sum(self._row_total(k[0]) for k in missing)
            # A unit larger than the whole window (or the token bucket's burst) must still spill,
            # alone: waiting for room that can never exist stops every later victim too
            # (box 12-10: the 262K unit, ~3 GiB over 2 ranks, against a 2 GiB bucket, oldest in
            # RAM, held the spill queue until RAM evicted it, and took the seeded sessions with it).
            if inflight and inflight + nbytes > window:
                self.c["spill_kept_queue"] += 1
                self._spill_backlog = True
                break
            if nbytes and self.limiter.allowance() < min(nbytes, self.limiter.burst):
                self.c["spill_kept_rate"] += 1
                self._spill_backlog = True
                break
            try:
                room = not nbytes or index.disk_free_ok(nbytes)
            except OSError as e:
                self._write_failed(f"free space unreadable: {e}")
                break
            if not room:
                self.c["spill_skip_space"] += 1
                break
            need = [(self._new_rows + len(missing)) * rb for rb in self.row_bytes]
            # Both refusals come before the eviction: a unit that is not going to be written must not
            # cost the disk the ones it holds.
            if self._new_rows and any(n > cap for n, cap in zip(need, index.capacity)):
                self._spill_backlog = True  # it fits once the rows in flight are counted as written
                break
            if nbytes and not index.budget_reserve(nbytes):
                self.c["spill_skip_budget"] += 1
                break
            # Rows this unit shares with a unit the eviction drops are not in
            # ``missing`` (they were on disk when it was computed): hold them
            # BEFORE the eviction so ``_queue_delete`` defers them and the
            # publish below finds them still there.
            self._rely(desc.rows)
            ev = index.evict_to_fit(need)
            for r, keys in enumerate(ev.rows_to_delete):
                self._queue_delete(r, keys)
            self.c["disk_evicted_units"] += len(ev.dropped)
            if not ev.fits:
                self._unrely(desc.rows)
                if nbytes:
                    index.budget_settle(nbytes, 0)
                self.c["spill_skip_capacity"] += 1
                break
            self._issue_spill(uid, desc, missing, nbytes, step, relied=True, held=nbytes)
            inflight += nbytes
            issued += 1

    def has_pending_work(self) -> bool:
        """True while the engine must keep stepping for the disk tier: a spill or fill is
        in flight (its rank acks arrive only with a step's worker metadata, and its
        timeout runs only in a step) or the last spill scan left victims that only wait
        for the window or the rate bucket. Without it an idle engine froze the spill queue
        after the last request (box RS 12-10: the 900 s drain moved nothing). Budget, space
        and capacity stops are not pending work: they do not clear by stepping."""
        if self.state != "live":
            return self._out_close
        return bool(self._spills or self._fills or self._spill_backlog)

    def _rely(self, rows: Iterable[kds.RowKey]) -> None:
        for k in rows:
            self._relied[k] += 1

    def _unrely(self, rows: Iterable[kds.RowKey]) -> None:
        for k in rows:
            self._relied[k] -= 1
            if not self._relied[k]:
                del self._relied[k]

    def _issue_spill(self, uid: int, desc: UnitDesc, missing: list[kds.RowKey], nbytes: int,
                     step: int, *, relied: bool = False, held: int = 0) -> None:
        pool = self.m.cpu_block_pool
        pool.touch(desc.blocks)  # spill pin: plan skips leased rows
        txn = self._next_txn()
        unit = self._units().units.get(uid)
        now = self.clock()
        sp = _Spill(txn, uid, desc, list(missing), nbytes, now, int(unit.boundary),
                    deadline=now + self._io_limit_s(),
                    held=int(held))
        self._spills[txn] = sp
        if not relied:
            self._rely(desc.rows)
        for k in missing:
            self._writing[k] += 1
        self._new_rows += len(missing)
        if nbytes:
            self.limiter.take(nbytes)
        if not missing:
            # Every row is already on disk (shared prefix): publish now.
            sp.acks = {r: ([], {}) for r in range(self.ranks)}
            self._spill_done(self._spills.pop(txn))
            return
        pos = {k: i for i, k in enumerate(desc.rows)}
        self._out_spill[txn] = [(desc.blocks[pos[k]].block_id, k) for k in missing]

    def _expire_spills(self) -> None:
        """A spill not acked by every rank by its deadline is given up. The workers drop the rows they
        have not started and answer at once; it then ends like a write error. Its host rows are not
        free before that answer: a write still in the queue would store their next content."""
        now = self.clock()
        for txn, sp in self._spills.items():
            if sp.cancelled or now <= sp.deadline:
                continue
            sp.cancelled = True
            self._out_cancel.append(("write", txn))
            self.c["spill_timeout"] += 1
            logger.error("KV disk tier: spill txn=%d unit=%d timed out after %.0f s with %d/%d "
                         "rank ack(s); it is given up and what it wrote is deleted", txn, sp.uid,
                         now - sp.t0, len(sp.acks), self.ranks)

    def _expire_fills(self) -> None:
        """A fill that has not landed long after its request went on is given up: the workers drop
        the rows they have not started and answer at once, also when the disk never does."""
        now = self.clock()
        for txn, f in self._fills.items():
            if f.fused is None and not f.cancelled and now > f.deadline:
                f.cancelled = True
                self._out_cancel.append(("read", txn))

    def _io_limit_s(self) -> float:
        return max(SPILL_TIMEOUT_MIN_S, 10.0 * self.cfg.fill_timeout_s)

    def _written(self, k: kds.RowKey) -> None:
        self._writing[k] -= 1
        if not self._writing[k]:
            del self._writing[k]

    def _spill_done(self, sp: _Spill) -> None:
        self._release("write", sp, zip(sp.desc.rows, sp.desc.blocks))
        self._unrely(sp.desc.rows)
        for k in sp.written:
            if k not in sp.busy_blocks:  # else the delete below waits for it, too
                self._written(k)
        self._new_rows -= len(sp.written)
        failed = {k: why for _, (_, f) in sp.acks.items() for k, why in (f or {}).items()}
        index = self.index
        if index is not None:
            # The budget is charged for what the ranks wrote (a timed-out rank reported
            # nothing), never for what was only issued; the rest of the hold is freed.
            index.budget_settle(sp.held, sum(sp.wbytes.values()))
        if index is None or self.state != "live":
            return
        if _weights_changed:
            self._queue_delete(-1, [k for k in sp.written if not index.row_in_use(k)])
            return
        why = f"{len(failed)} row(s), {next(iter(failed.values()))}" if failed else ""
        if not failed:
            d = sp.desc
            try:
                duid = index.publish(sp.boundary, d.boundary_key, d.rows, d.endpoints, meta=d.meta())
            except Exception as e:  # noqa: BLE001 - runs on the scheduler step: a cache write never stops the engine
                why = f"unit manifest, {type(e).__name__}: {e}"
        if why:
            self._queue_delete(-1, [k for k in sp.written if not index.row_in_use(k)])
            self._write_failed(why)
            return
        if self._write_retry_s and self.clock() >= self._write_off_until:
            self._write_retry_s = 0.0
            logger.info("KV disk tier: writes to %s work again; spilling resumed", self.cfg.root)
        self._spilled[sp.uid] = duid
        self.c["spill_ok"] += 1
        self.c["bytes_w"] += sp.nbytes
        self.c["rows_w"] += len(sp.written)

    def _write_failed(self, why: str) -> None:
        """One spill could not be written. The unit is still in RAM and nothing was published, so no
        request is affected. Count it and pause the spills: without the pause the same unit is written
        again every scan, against a disk that is full or failing. One ERROR per pause, not per step."""
        self.c["spill_fail"] += 1
        now = self.clock()
        if now < self._write_off_until:
            return  # issued before the pause began: already reported
        self._write_retry_s = min(WRITE_RETRY_MAX_S, max(WRITE_RETRY_MIN_S, 2.0 * self._write_retry_s))
        self._write_off_until = now + self._write_retry_s
        logger.error(
            "KV disk tier: a write to %s failed (%s). Requests are not affected: the RAM cache serves on "
            "and what is on disk is still read. Nothing is written for %.0f s, then it is tried again "
            "(failed spills so far: %d)", self.cfg.root, why, self._write_retry_s, self.c["spill_fail"])

    # -- promote
    def hold(self, request: Request, step: int) -> bool:
        """True: keep ``request`` waiting this step (a disk fill for it is in
        flight). Called by ``TierPlans.admit`` before the plan resolves."""
        if self.state == "init" and self._resolve_ns():
            # The workers open their stores with the first step's metadata, and that is the step that
            # would admit the first request: it waits for them, or it never sees what is on disk.
            if self._init_by is None:
                self._init_by = self.clock() + self.cfg.fill_timeout_s
            return self.clock() < self._init_by
        if self.state != "live":
            return False
        rid = request.request_id
        st = self._req.get(rid)
        now = self.clock()
        if step != self._walk_step:
            self._walk_step, self._walk_seen = step, set()
        self._step_rank = len(self._walk_seen)
        self._walk_seen.add(rid)
        epoch = int(getattr(request, "num_preemptions", 0) or 0)
        if st is not None and st.epoch != epoch and (st.txn is None or st.txn not in self._fills):
            st = None  # preempted and re-admitted with no fill in flight: look up again
        if st is not None:
            if st.txn is None:
                return False
            f = self._fills.get(st.txn)
            if f is None:
                st.txn = None
                return False
            if f.fused and f.owner == rid:
                return False  # fused restore: admitted through the plan, never held
            if now > st.deadline:
                self.c["fill_timeout"] += 1
                st.txn = None
                return False
            return True
        st = self._req[rid] = _ReqState(epoch=epoch)
        m = self._lookup(request)
        if m is None:
            return False
        txn = self._fill_by_unit.get(m.unit_id)
        fuse = False
        if txn is None:
            fuse = self._fused_head(request, m)
            txn = self._issue_fill(m, step, defer=fuse)
            if txn is None:
                return False
            if fuse:
                fuse = self._stage_fused(self._fills[txn], rid)
        st.txn, st.deadline = txn, now + self.cfg.fill_timeout_s
        return not fuse

    def fill_for(self, request_id: str) -> _Fill | None:
        """The in-flight fill this request waits on, else None."""
        st = self._req.get(request_id)
        return self._fills.get(st.txn) if st is not None and st.txn is not None else None

    def _notify(self, f: _Fill, ok: bool, unit: Any) -> None:
        for fn in self.fill_listeners:
            fn(f, ok, unit)

    def forget(self, request_id: str) -> None:
        self._req.pop(request_id, None)

    def _lookup(self, request: Request) -> kds.UnitManifest | None:
        index, units = self.index, self._units()
        if index is None or units is None or self._fa_gid is None or not self.hbs:
            return None
        if _weights_changed:
            return None
        if self._hung("read"):
            self.c["lookup_skip_stuck"] += 1
            return None  # the disk does not answer: another fill would hang and hold rows too
        if getattr(request, "lora_request", None) is not None:
            # The hash of its blocks names the adapter by name and path: a new one in the same folder has the
            # same hash. ``_spill_scan`` writes nothing of theirs either.
            self.c["lookup_skip_lora"] += 1
            if self.c["lookup_skip_lora"] == 1:
                logger.warning("KV disk tier: requests with a LoRA adapter are neither written to the disk nor "
                               "restored from it")
            return None
        n = min(len(request.block_hashes), (request.num_tokens - 1) // self.hbs)
        if n <= 0:
            return None
        g = self._fa_gid
        keys = [(g, bytes(h)) for h in request.block_hashes[:n]]
        self.c["lookups"] += 1
        m = index.lookup(keys)
        if m is None:
            self.c["lookup_miss"] += 1
            return None
        self.c["lookup_hit"] += 1
        pos = m.boundary // self.hbs - 1
        if m.boundary % self.hbs or not 0 <= pos < n or keys[pos] != tuple(m.boundary_key):
            self.c["lookup_mismatch"] += 1
            return None
        if decode_meta(m.meta) is None:
            self.c["lookup_no_meta"] += 1
            return None
        keys_all = decode_meta(m.meta)[0]
        if all(units._present(k) for k, _, _ in keys_all):
            self.c["fill_skip_resident"] += 1
            return None
        return m

    def _issue_fill(self, m: kds.UnitManifest, step: int, defer: bool = False) -> int | None:
        units = self._units()
        pool = self.m.cpu_block_pool
        decoded = decode_meta(m.meta)
        if decoded is None:
            return None
        keys, toks = decoded
        rows = list(m.order)
        present, need = [], []
        for i, rk in enumerate(rows):
            blk = units._host_block(engine_key(rk))
            (present.append((i, blk)) if blk is not None else need.append(i))
        pool.touch([b for _, b in present])
        n = len(need)
        got: list[Any] = []
        if n:
            if units.idle_count(n) < n:
                plan = units.plan(n, step, displace_published=True)
                if plan.satisfied and not plan.empty:
                    units.apply(plan)
            if units.idle_count(n) < n:
                pool.free_blocks([b for _, b in present])
                self.c["fill_skip_room"] += 1
                return None
            front = units.front_rows(n)
            got = pool.get_new_blocks(len(front)) if front else []
            if len(got) < n:
                pool.free_blocks(got + [b for _, b in present])
                self.c["fill_skip_room"] += 1
                return None
        txn = self._next_txn()
        f = _Fill(txn, m, keys, toks, need, got, present, int(getattr(self.m, "cache_epoch", 0)),
                  self.clock(), deadline=self.clock() + self._io_limit_s())
        self.index.pin(m.unit_id)
        for k in rows:
            self._relied[k] += 1
        self._fills[txn] = f
        self._fill_by_unit[m.unit_id] = txn
        if not n:
            f.acks = {r: ([], {}) for r in range(self.ranks)}
            self._fill_done(self._fills.pop(txn), step)
            return None
        if not defer:  # the fused restore holds the read back until the owner's load transfer exists
            self._out_fill[txn] = self._fill_items(f)
        self.c["fill_issued"] += 1
        return txn

    @staticmethod
    def _fill_items(f: _Fill) -> list[tuple[int, kds.RowKey]]:
        rows = list(f.manifest.order)
        return [(f.got[j].block_id, rows[i]) for j, i in enumerate(f.need)]

    def _fill_done(self, f: _Fill, step: int) -> None:
        f.done = True
        m = f.manifest
        pool = self.m.cpu_block_pool
        units = self._units()
        self._fill_by_unit.pop(m.unit_id, None)
        rows = list(m.order)
        for k in rows:
            self._relied[k] -= 1
            if not self._relied[k]:
                del self._relied[k]
        index = self.index
        if index is not None:
            index.unpin(m.unit_id)
        failed: dict[kds.RowKey, str] = {}
        for _, (_, fk) in f.acks.items():
            for k, why in (fk or {}).items():
                if failed.get(k) not in kds.ROW_LOST:  # one rank's lost row outweighs the others' reasons
                    failed[k] = why
        held = [b for _, b in f.present]
        if failed or index is None or units is None or self.state != "live" or _weights_changed:
            if f.unit is not None:
                self._unstage(f)  # fused restore: keyed early, so the keys go before the rows are freed
            # never keyed: undefined bytes stay unseen
            self._release("read", f, ((rows[i], f.got[j]) for j, i in enumerate(f.need)))
            pool.free_blocks(held)
            if failed and index is not None:
                reasons = Counter(failed.values())
                self.c["verify_fail"] += reasons.get("verify", 0)
                self.c["fill_fail"] += 1
                # Only a lost row takes its units with it (several can share it). After a timeout or a
                # failed upload the files are as good as before, and the next request reads them.
                n = len(index.drop_rows(k for k, why in failed.items() if why in kds.ROW_LOST))
                self._take_index_deletes()
                logger.warning("KV disk tier: fill of unit %s failed (%s); %s, the request proceeds "
                               "from GPU/RAM or cold", m.unit_id[:16], dict(reasons),
                               f"{n} unit(s) with a lost row dropped" if n else "the unit stays on disk")
            self._notify(f, False, None)
            return
        if int(getattr(self.m, "cache_epoch", 0)) != f.epoch:
            if f.unit is not None:
                self._unstage(f)
            pool.free_blocks(f.got + held)
            self.c["fill_stale_epoch"] += 1
            self._notify(f, False, None)
            return
        if f.unit is not None:
            self._finish_staged(f, held, step)
            return
        by_row: dict[int, Any] = {i: b for i, b in f.present}
        newly, dups = [], []
        gpu_tier = getattr(getattr(self.m, "_gpu_block_pool", None), "tier", None)
        rt = self.m.tier_runtime
        for j, i in enumerate(f.need):
            blk = f.got[j]
            key = engine_key(rows[i])
            existing = units._host_block(key)
            if existing is not None:  # the same content landed by demotion meanwhile
                pool.touch([existing])
                held.append(existing)
                dups.append(blk)
                by_row[i] = existing
                continue
            ntok = f.row_tokens[i]
            pool._insert_block_hash(key, blk, num_tokens=None if ntok < 0 else ntok)
            if gpu_tier is not None:
                # A fresh content id: a GPU block restored from this row is
                # backed by it and by no other copy.
                gpu_tier.note_host_copy(blk.block_id, gpu_tier._mint())
            rt.on_registered(blk, False)
            by_row[i] = blk
            newly.append(blk)
        for key, ri, _ in f.keys:
            if units._host_block(key) is None:
                pool._insert_block_hash(key, by_row[ri], num_tokens=None)
        unit = units.adopt_unit(m.boundary, [k for k, _, _ in f.keys],
                                [k for k, _, fl in f.keys if fl & FLAG_ENDPOINT])
        pool.free_blocks(dups)
        pool.free_blocks(newly + held)
        ok = unit is not None and units.publish_unit(unit.uid, step)
        if newly:
            units.on_host_registered(newly)
        if not ok:
            self.c["fill_adopt_fail"] += 1
            self._notify(f, False, None)
            return
        self._spilled[unit.uid] = m.unit_id
        index.use(m.unit_id)
        ms = (self.clock() - f.t0) * 1e3
        self._fill_ms.append(ms)
        self.c["fill_ok"] += 1
        self.c["restored_units"] += 1
        self.c["restored_tokens"] += int(m.boundary)
        self.c["bytes_r"] += sum(self._row_total(rows[i][0]) for i in f.need)
        self._notify(f, True, unit)

    # -- fused restore (option a)
    #
    # A head-of-queue request is not held. Its fill's host rows are keyed and
    # the unit adopted at once, but not published: ``UnitTable.is_staged`` hides
    # them from every plan except the owner's (``visible_rows``). The owner is
    # admitted with GPU blocks through the unchanged plan; its single load
    # transfer (``next_batch`` returns the whole manifest for a fused owner) is
    # handed to the workers as ``disk_fused`` instead of a DMA, where the
    # chunked read + H2D runs and the load event completes only when every
    # chunk verified and every upload finished (``FusedRestoreRunner`` reports
    # a result only when quiescent). The unit is published to RAM on the
    # all-rank fill ack, as on the serial path; a failure un-keys the rows and
    # fails the load event, so the request recomputes. No GPU block is marked
    # computed before the load event completes.
    def _fused_head(self, request: Request, m: kds.UnitManifest) -> bool:
        cfg = self._fused_cfg
        if cfg is None:
            return False
        units = self._units()
        if units is not None and getattr(units, "_deferred_claims", None):
            # MERLIN_KV_TIER_DEFER_CLAIM: a claim deferred this pass is live
            # in the reference; materialize before reading it (exact rank).
            units.materialize_waiting_claims()
        claim = units._claimant.get(request.request_id) if units is not None else None
        if claim is not None:
            pos = units.waiting_rank(claim[0])
        else:
            # No queue claims (the host tier keeps them only with EVICT_WAITING_LAST or
            # the census): the scheduler walks the queue in order, so the Nth request
            # asked in one step is at rank N.
            pos = self._step_rank
            self.c["fused_rank_by_walk"] += 1
        return kdf.should_fuse(cfg, waiting_position=pos, n_rows=len(m.order))

    def _stage_fused(self, f: _Fill, rid: str) -> bool:
        """Key the fill's rows and adopt the (unpublished) unit. False: this
        fill takes the serial path (nothing is left keyed)."""
        cfg, units = self._fused_cfg, self._units()
        pool = self.m.cpu_block_pool
        rows = list(f.manifest.order)

        def serial() -> bool:
            self._out_fill[f.txn] = self._fill_items(f)
            self.c["fused_declined"] += 1
            return False

        if cfg is None or units is None or len(f.need) < cfg.min_rows:
            return serial()
        if any(units._host_block(engine_key(rows[i])) is not None for i in f.need):
            return serial()
        by_row: dict[int, Any] = {i: b for i, b in f.present}
        for j, i in enumerate(f.need):
            by_row[i] = f.got[j]
        gpu_tier = getattr(getattr(self.m, "_gpu_block_pool", None), "tier", None)
        rt = self.m.tier_runtime
        for j, i in enumerate(f.need):
            blk, ntok = f.got[j], f.row_tokens[i]
            pool._insert_block_hash(engine_key(rows[i]), blk, num_tokens=None if ntok < 0 else ntok)
            if gpu_tier is not None:
                gpu_tier.note_host_copy(blk.block_id, gpu_tier._mint())
            rt.on_registered(blk, False)
        for key, ri, _ in f.keys:
            if units._host_block(key) is None:
                pool._insert_block_hash(key, by_row[ri], num_tokens=None)
                f.aliased.append((key, by_row[ri]))
        unit = units.adopt_unit(f.manifest.boundary, [k for k, _, _ in f.keys],
                                [k for k, _, fl in f.keys if fl & FLAG_ENDPOINT])
        if unit is None or units.is_published(unit.uid) or any(
                units._host_block(engine_key(rows[i])) is not f.got[j] for j, i in enumerate(f.need)):
            f.unit = unit
            self._unstage(f)
            return serial()
        f.unit, f.owner, f.fused = unit, rid, "pending"
        self.c["fused_staged"] += 1
        return True

    def _unstage(self, f: _Fill) -> None:
        """Undo ``_stage_fused``: drop the unpublished unit and un-key every
        key it added. Idempotent (a failed load's invalidation may have done
        part of it already)."""
        pool, units = self.m.cpu_block_pool, self._units()
        unit, f.unit = f.unit, None
        if unit is not None and units is not None and unit.uid in units.units \
                and not units.is_published(unit.uid):
            units.discard_staged(unit)
        for key, blk in f.aliased:
            pool.cached_block_hash_to_block.pop(key, blk.block_id)
            sec = pool.cached_block_hashes_by_block.get(blk.block_id)
            if sec is not None:
                sec.discard(key)
                if not sec:
                    pool.cached_block_hashes_by_block.pop(blk.block_id, None)
            # A direct host un-key: the
            # incremental indexes re-derive this key (dirty, admission, rows).
            obs = getattr(pool, "_tier_observer", None)
            if obs is not None:
                obs.on_pool_keys_removed(pool, blk, (key,))
        f.aliased = []
        for blk in f.got:
            if blk.block_hash is not None:
                pool._maybe_evict_cached_block(blk)

    def _finish_staged(self, f: _Fill, held: list[Any], step: int) -> None:
        """The all-rank ack of a staged fill landed ok: release the fill's refs
        and publish the unit (its rows were keyed at stage time)."""
        m = f.manifest
        pool, units, index = self.m.cpu_block_pool, self._units(), self.index
        rows = list(m.order)
        unit = f.unit
        intact = unit.uid in units.units and all(
            units._host_block(engine_key(rows[i])) is f.got[j] for j, i in enumerate(f.need))
        if not intact:
            self._unstage(f)
            pool.free_blocks(f.got + held)
            self.c["fill_adopt_fail"] += 1
            self._notify(f, False, None)
            return
        pool.free_blocks(f.got + held)
        ok = units.publish_unit(unit.uid, step)
        if f.got:
            units.on_host_registered(f.got)
        if not ok:
            self._unstage(f)
            self.c["fill_adopt_fail"] += 1
            self._notify(f, False, None)
            return
        self._spilled[unit.uid] = m.unit_id
        index.use(m.unit_id)
        self._fill_ms.append((self.clock() - f.t0) * 1e3)
        self.c["fill_ok"] += 1
        self.c["restored_units"] += 1
        self.c["restored_tokens"] += int(m.boundary)
        self.c["bytes_r"] += sum(self._row_total(rows[i][0]) for i in f.need)
        self._notify(f, True, unit)

    def _fused_listener(self, f: _Fill, ok: bool, unit: Any) -> None:
        if f.owner is not None and f.fused == "sent":
            self.c["fused_ok" if ok else "fused_fail"] += 1

    def visible_rows(self, request_id: str) -> frozenset[int]:
        """Host row ids the owner's plan may see although the unit is not yet
        published (``TierPlans.version``)."""
        for f in self._fills.values():
            if f.owner == request_id and f.fused in ("pending", "sent") and f.unit is not None:
                return frozenset(b.block_id for b in f.got)
        return frozenset()

    def fused_owner(self, request_id: str) -> bool:
        """True while ``request_id``'s restore is a fused one: its plan load is
        issued whole (one transfer, one event) and never as credit batches."""
        return any(f.owner == request_id and f.fused in ("pending", "sent")
                   for f in self._fills.values())

    def _owner_busy(self, owner: str | None) -> bool:
        m = self.m
        plans = getattr(m, "tier_plans", None)
        return owner is not None and (
            owner in getattr(m, "_reqs_to_load", ())
            or owner in getattr(m, "_abandoned_reqs_to_load", ())
            or (plans is not None and owner in getattr(plans, "_pending", ())))

    def _dispatch_fused(self, meta: Any) -> None:
        """Hand each pending fused fill to the workers with the load transfer
        that carries its rows; or, with no owner left to load, to the serial
        read."""
        transfers = [t for t in meta.load_transfer_list() if t[0] >= 0]
        now = self.clock()
        for txn, f in list(self._fills.items()):
            if f.fused != "pending":
                continue
            got_ids = {b.block_id for b in f.got}
            hit = next((t for t in transfers if got_ids & set(t[2])), None)
            if hit is None:
                if not self._owner_busy(f.owner) and now - f.t0 > FUSED_DISPATCH_GRACE_S:
                    # The staged unit stays hidden; the serial ack publishes it.
                    f.fused, f.deadline = None, now + self._io_limit_s()
                    self._out_fill[txn] = self._fill_items(f)
                    self.c["fused_unclaimed"] += 1
                continue
            event, gpu, cpu = hit
            pos = dict(zip(cpu, gpu))
            rows = list(f.manifest.order)
            fill_rows = [(b.block_id, rows[i], pos.get(b.block_id, -1))
                         for b, i in zip(f.got, f.need)]
            resident = [(c, g) for c, g in zip(cpu, gpu) if c not in got_ids]
            meta.disk_fused[txn] = (event, f.manifest.unit_id, fill_rows, resident)
            f.fused = "sent"
            self.c["fused_issued"] += 1

    # -- census (§2.8)
    def stats(self) -> dict[str, float]:
        out: dict[str, float] = dict(self.c)
        st = self.index.stats() if self.index is not None else {}
        out.update(
            used_bytes=st.get("used_bytes", 0), capacity_bytes=st.get("capacity_bytes", 0),
            units=st.get("units", 0), rows=st.get("rows", 0),
            budget_left_bytes=st.get("budget_left_bytes", 0),
            spill_rate_bps=self.limiter.rate, spill_queue_bytes=sum(s.nbytes for s in self._spills.values()),
            spills_inflight=len(self._spills), fills_inflight=len(self._fills),
            cliffs=self.limiter.cliffs,
        )
        if self._hook_units is not None:
            out.update(self._hook_units.disk_counts)
        for cs in self._cstats.values():  # compaction counters, summed over the ranks
            for k, v in cs.items():
                out[k] = out.get(k, 0) + v
        return out

    def maybe_log(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_log < TIER_LOG_INTERVAL_S:
            return
        self._last_log = now
        s = self.stats()
        sig = tuple(sorted((k, v) for k, v in s.items() if k not in ("budget_left_bytes",)))
        if not force and sig == self._logged:
            return
        self._logged = sig

        def pct(xs: deque, q: float) -> float:
            if not xs:
                return 0.0
            ys = sorted(xs)
            return ys[min(len(ys) - 1, int(q * len(ys)))]

        logger.info(
            "KV disk tier: ns=%s state=%s used=%.2f/%.2f GiB units=%d rows=%d spills ok=%d "
            "late=%d skip_budget=%d fail=%d kept_queue=%d kept_rate=%d fills ok=%d verify_fail=%d "
            "timeout=%d restored_units=%d restored_tokens=%d evicted_to_disk=%d bytes_w=%d "
            "bytes_r=%d budget_left=%.2f GiB fill_ms p50/p95=%.0f/%.0f read_GBps p50=%.2f "
            "spill_rate=%.3f GB/s queue=%d B limiter=%s cliffs=%d "
            "lookups=%d hit=%d miss=%d mismatch=%d no_meta=%d skip_resident=%d fills_issued=%d "
            "skip_room=%d stale=%d adopt_fail=%d spill_window_full=%d skip_shape=%d skip_space=%d "
            "skip_capacity=%d disk_evicted_units=%d",
            self.ns16, self.state, s["used_bytes"] / GIB, s["capacity_bytes"] / GIB, s["units"],
            s["rows"], s.get("spill_ok", 0), s.get("spill_late", 0), s.get("spill_skip_budget", 0),
            s.get("spill_fail", 0), s.get("spill_kept_queue", 0), s.get("spill_kept_rate", 0),
            s.get("fill_ok", 0), s.get("verify_fail", 0), s.get("fill_timeout", 0),
            s.get("restored_units", 0), s.get("restored_tokens", 0),
            s.get("host_evicted_to_disk", 0), s.get("bytes_w", 0), s.get("bytes_r", 0),
            s["budget_left_bytes"] / GIB, pct(self._fill_ms, 0.5), pct(self._fill_ms, 0.95),
            pct(self._read_gbps, 0.5), self.limiter.rate / 1e9, s["spill_queue_bytes"],
            self.limiter.state, self.limiter.cliffs,
            s.get("lookups", 0), s.get("lookup_hit", 0), s.get("lookup_miss", 0),
            s.get("lookup_mismatch", 0), s.get("lookup_no_meta", 0), s.get("fill_skip_resident", 0),
            s.get("fill_issued", 0), s.get("fill_skip_room", 0), s.get("fill_stale_epoch", 0),
            s.get("fill_adopt_fail", 0), s.get("spill_window_full", 0), s.get("spill_skip_shape", 0),
            s.get("spill_skip_space", 0), s.get("spill_skip_capacity", 0), s.get("disk_evicted_units", 0),
        )
        if self._fused_cfg is not None or self.c.get("fused_unavailable"):
            logger.info(
                "KV disk tier: fused staged=%d issued=%d ok=%d fail=%d timeout_ops=%d declined=%d "
                "unclaimed=%d overlap_s=%.3f read_s=%.3f h2d_s=%.3f",
                s.get("fused_staged", 0), s.get("fused_issued", 0), s.get("fused_ok", 0),
                s.get("fused_fail", 0), s.get("fused_op_timeout", 0), s.get("fused_declined", 0),
                s.get("fused_unclaimed", 0), s.get("fused_overlap_s", 0.0), s.get("fused_read_s", 0.0),
                s.get("fused_h2d_s", 0.0))
        if self.cfg.compact:
            logger.info(
                "KV disk tier: compact rows_written=%d rows_read=%d bytes_saved=%d "
                "fallback_rows=%d tail_nonzero_rows=%d/%d (audit=%s strict=%s)",
                s.get("compact_rows_written", 0), s.get("compact_rows_read", 0),
                s.get("compact_bytes_saved", 0), s.get("compact_fallback_rows", 0),
                s.get("tail_nonzero_rows", 0), s.get("tail_checked_rows", 0),
                self.cfg.compact_audit or self.cfg.compact_strict, self.cfg.compact_strict)


# --------------------------------------------------------------------------- worker side


_KEPT_ARENAS: list[list[Any]] = []  # host arenas that a hung disk call still uses (DiskTierWorker.close)


class DiskTierWorker:
    """Worker half: one ``DiskRowStore`` per rank over the host
    arena. Opens on the first ``disk_init`` metadata; never touches CUDA."""

    def __init__(self, cpu_kv_caches: Mapping[str, Any], rank: int) -> None:
        self.rank = int(rank)
        self.tensors = list(cpu_kv_caches.values())
        self.layout = kds.RowLayout.from_tensors(list(cpu_kv_caches.items()))
        self.store: kds.DiskRowStore | None = None
        self.persist = True
        self._init_report: dict[str, Any] | None = None
        self._probe: dict[str, Any] | None = None
        self._dq: queue.Queue = queue.Queue()
        self._dthread: threading.Thread | None = None
        self._closed_txns: dict[str, dict[int, tuple]] = {"w": {}, "r": {}}
        # The fused restore runner (needs an H2D issuer from the copy backend).
        self._h2d: Callable[[Sequence[int], Sequence[int]], Any] | None = None
        self.fused: kdf.FusedWorkerHooks | None = None
        self._fused_event_of: dict[int, int] = {}  # txn -> load event
        self._fused_keys: dict[int, list[kds.RowKey]] = {}
        self._fused_loads: list[tuple[int, bool]] = []  # (load event, ok), taken by the connector
        self._pumped: dict[str, dict[int, tuple]] = {"w": {}, "r": {}}  # results taken by a pump
        self._late: list[tuple[str, int, kds.RowKey, str]] = []  # kds.DiskRowStore.take_late, for report()
        self._closed = False  # a refused tier's close is done, for report()
        self._cstats_sent: dict[str, float] = {}
        self._fs: dict[str, float] = {}  # fused op counters (cumulative), sent with the compact ones

    def attach_h2d(self, issue: Callable[[Sequence[int], Sequence[int]], Any]) -> None:
        """The connector gives the fused restore its upload (``BackendH2D``)."""
        self._h2d = issue

    def _build_store(self, init: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
        kw = dict(
            read_threads=int(init["read_threads"]), write_threads=int(init["write_threads"]),
            verify=bool(init["verify"]), allow_buffered=bool(init["allow_buffered"]),
            persist=self.persist, mode=str(init["mode"]),
        )
        comp = init.get("compact")
        if not comp:
            return kds.DiskRowStore(init["root"], init["ns_fields"], self.rank, self.layout, **kw), {}
        groups = {int(g): (int(v[0]), list(v[1])) for g, v in comp["groups"].items()}
        spec = kdc.compact_spec_from_groups(groups, comp["tensor_layers"], self.layout)
        if not spec.gids:
            raise ValueError("compact spec is empty: no recurrent group maps onto an arena tensor")
        store = kdc.CompactRowStore(init["root"], init["ns_fields"], self.rank, self.layout, spec,
                                    strict=bool(comp.get("strict")), audit_tail=bool(comp.get("audit")),
                                    **kw)
        return store, {g: spec.row_file_bytes(g, self.layout) for g in sorted(spec.gids)}

    def _open(self, init: Mapping[str, Any]) -> None:
        self.persist = bool(init["persist"])
        by_gid: dict[int, int] = {}
        try:
            store, by_gid = self._build_store(init)
            rep = store.open()
        except Exception as e:  # noqa: BLE001 - reported to the scheduler, which refuses loudly
            logger.error("KV disk tier: rank %d store refused: %s", self.rank, e)
            self._init_report = {"status": "refused", "reason": str(e), "present": [],
                                 "file_bytes": self.layout.file_bytes}
            return
        if rep.status == "refused":
            store.close()
            self._init_report = {"status": "refused", "reason": rep.reason, "present": [],
                                 "file_bytes": self.layout.file_bytes}
            return
        self.store = store
        fused_on, fused_off = False, ""
        fz = init.get("fused")
        if fz:
            if self._h2d is None:
                fused_off = "no H2D issuer (the copy backend is not the DMA backend)"
            else:
                try:
                    cfg = kdf.FusedConfig(int(fz["chunk_rows"]), int(fz["window"]),
                                          int(fz["min_rows"]), float(fz["timeout_s"]))
                    self.fused = kdf.FusedWorkerHooks(kdf.FusedRestoreRunner(
                        store, lambda row: kds.row_iov(self.tensors, int(row)), self._h2d, cfg))
                    fused_on = True
                except Exception as e:  # noqa: BLE001 - reported, never silent
                    fused_off = f"{type(e).__name__}: {e}"
            if not fused_on:
                logger.error("KV disk tier: rank %d fused restore unavailable: %s", self.rank, fused_off)
        self._init_report = {
            "status": rep.status, "reason": rep.reason, "ns16": rep.ns16,
            "present": sorted(rep.present_keys), "bytes": rep.bytes,
            "file_bytes": self.layout.file_bytes, "direct": rep.direct,
            "aligned": self.layout.aligned, "bounce": 0 if self.layout.aligned else 1,
            "fused": fused_on, "fused_off": fused_off,
            "row_bytes_by_gid": dict(by_gid),
            "compact_status": (f"{rep.status} gids={sorted(by_gid)}" if by_gid else ""),
            # Every namespace folder this rank's store lives in (the plain one, and with
            # __COMPACT=1 one per compact layout): the scheduler's prune must keep all of them.
            "own_dirs": sorted({os.path.basename(s.ns_dir) for s in
                                (store._stores() if hasattr(store, "_stores") else [store])}),
        }
        logger.info("KV disk tier: rank %d store %s ns=%s rows=%d direct=%s aligned=%s "
                    "row_bytes=%d", self.rank, rep.status, rep.ns16, len(rep.present_keys),
                    rep.direct, self.layout.aligned, self.layout.file_bytes)
        if init.get("boot_probe") and self.rank == 0 and str(init["mode"]) == "rw":
            threading.Thread(target=self._boot_probe, args=(init,), daemon=True,
                             name="kvdisk-probe").start()

    def _boot_probe(self, init: Mapping[str, Any]) -> None:
        """≤ 1 GiB burst write+read in the cache dir; never a sustained phase."""
        try:
            row = min(self.layout.payload_bytes, 64 * MIB)
            n = max(1, min(64, BOOT_PROBE_MAX_BYTES // max(row, 1)))
            ns = dict(init["ns_fields"], ns_salt=kds.BOOT_PROBE_SALT)
            st = kds.DiskRowStore(init["root"], ns, 0, kds.RowLayout((("p", "int8", (row,), row),)),
                                  allow_buffered=bool(init["allow_buffered"]), persist=False)
            st.open()
            buf = kds._aligned_buf(row)
            buf[:] = os.urandom(row)
            keys = [(0, i.to_bytes(8, "big")) for i in range(n)]
            t0 = time.perf_counter()
            st.submit_write(1, [(k, [buf]) for k in keys])
            st.wait_idle(120)
            tw = time.perf_counter() - t0
            st.poll()
            t0 = time.perf_counter()
            st.submit_read(2, [(k, [buf]) for k in keys])
            st.wait_idle(120)
            tr = time.perf_counter() - t0
            st.poll()
            st.close(wipe=True)
            self._probe = {"write_GBps": n * row / tw / 1e9, "read_GBps": n * row / tr / 1e9,
                           "bytes": n * row}
        except Exception as e:  # noqa: BLE001 - a probe never stops the tier
            logger.warning("KV disk tier: boot probe failed: %s", e)

    def _delete_loop(self) -> None:
        while self._dq.get() is not None:
            store = self.store
            if store is not None:
                try:
                    store.run_deletes()
                except Exception as e:  # noqa: BLE001
                    logger.warning("KV disk tier: delete failed: %s", e)

    def bind(self, meta: Any) -> None:
        init = getattr(meta, "disk_init", None)
        if init is not None and init.get("close"):  # the scheduler refused the tier: it frees the folder next
            self._closed = self.close()
        elif init is not None and self._init_report is None:
            self._open(init)
        store = self.store
        deletes = [k for r, k in getattr(meta, "disk_delete", ()) if r in (-1, self.rank)]
        if deletes and store is not None and store.mode == "rw":
            if self._dthread is None:
                self._dthread = threading.Thread(target=self._delete_loop, daemon=True,
                                                 name="kvdisk-delete")
                self._dthread.start()
            store.queue_delete(deletes)  # here, before this step's spills are submitted
            self._dq.put(True)
        for kind, txn in getattr(meta, "disk_cancel", ()):
            if store is not None:
                store.cancel(kind, txn)
        for txn, entry in (getattr(meta, "disk_fused", None) or {}).items():
            self._bind_fused(int(txn), entry)
        for kind, items_by_txn in (("w", getattr(meta, "disk_spill", {})),
                                   ("r", getattr(meta, "disk_fill", {}))):
            for txn, items in items_by_txn.items():
                if store is None:
                    self._closed_txns[kind][txn] = (
                        [], {tuple(k): "closed" for _, k in items}, 0, 0.0, [])
                    continue
                iov = [(tuple(k), kds.row_iov(self.tensors, int(row))) for row, k in items]
                if kind == "w":
                    store.submit_write(txn, iov)
                else:
                    store.submit_read(txn, iov)

    def _bind_fused(self, txn: int, entry: Sequence[Any]) -> None:
        event, rows = int(entry[0]), entry[2]
        keys = [(int(k[0]), bytes(k[1])) for _, k, _ in rows]
        self._fused_event_of[txn] = event
        self._fused_keys[txn] = keys
        if self.fused is None or self.store is None:
            self._fused_finish(kdf.FusedResult(txn, event, "failed", "fused restore unavailable",
                                               {k: "closed" for k in keys}))
            return
        try:
            self.fused.bind({txn: tuple(entry)})
        except Exception as e:  # noqa: BLE001 - a bad entry fails the op, not the engine
            self._fused_finish(kdf.FusedResult(txn, event, "failed", f"{type(e).__name__}: {e}",
                                               {k: "bind" for k in keys}))

    def fused_event_ids(self, meta: Any) -> set[int]:
        """The load events of this step's fused fills (completed by the op)."""
        return {int(v[0]) for v in (getattr(meta, "disk_fused", None) or {}).values()}

    def take_fused_loads(self) -> list[tuple[int, bool]]:
        # The worker's get_finished() calls this every step (and on the between-steps polls),
        # before build_connector_worker_meta() calls report(). The pump also takes the plain
        # spill and fill results off the store: they are kept for report(), never dropped
        # (box RS 12-10: every spill ack was dropped here, 0/2 rank acks, spills ok=0).
        self._pump_store()
        out, self._fused_loads = self._fused_loads, []
        return out

    def _fused_finish(self, res: kdf.FusedResult) -> None:
        keys = self._fused_keys.pop(res.txn, [])
        self._fused_event_of.pop(res.txn, None)
        ok = res.status == "ok"
        fs = self._fs
        for k, v in (("fused_ops", 1), (f"fused_op_{res.status}", 1), ("fused_rows", res.rows_total),
                     ("fused_bytes", res.bytes_read), ("fused_wall_s", res.wall_s),
                     ("fused_read_s", res.read_s), ("fused_h2d_s", res.h2d_s),
                     ("fused_overlap_s", res.overlap_s)):
            fs[k] = fs.get(k, 0) + v
        logger.info("KV disk tier: rank %d fused op txn=%d %s rows=%d bytes=%d wall=%.3fs read=%.3fs "
                    "h2d=%.3fs overlap=%.3fs overlap/min(read,h2d)=%.2f", self.rank, res.txn, res.status,
                    res.rows_total, res.bytes_read, res.wall_s, res.read_s, res.h2d_s, res.overlap_s,
                    res.overlap_s / min(res.read_s, res.h2d_s) if min(res.read_s, res.h2d_s) > 0 else 0.0)
        failed = {} if ok else (dict(res.failed_keys) or {k: res.status for k in keys})
        self._pumped["r"][res.txn] = (list(keys) if ok else [], failed, res.bytes_read, res.wall_s, [])
        self._fused_loads.append((res.event_idx, ok))
        if not ok:
            logger.warning("KV disk tier: rank %d fused restore txn %d %s (%s): the request recomputes",
                           self.rank, res.txn, res.status, res.reason)

    def _pump(self) -> list[Any]:
        """Advance the fused runner (it owns the store's poll while on);
        returns the non-fused store results."""
        if self.fused is None:
            return self.store.poll() if self.store is not None else []
        left, results = self.fused.step()
        for res in results:
            self._fused_finish(res)
        return left

    def _pump_store(self) -> None:
        """Pump and keep every non-fused store result in ``_pumped`` until report()
        sends it (whoever pumps first)."""
        if self.store is None:
            return
        for res in self._pump():
            rec = (res.ok_keys, res.failed_keys, res.bytes, res.seconds, res.row_ms)
            self._pumped["w" if res.kind == "write" else "r"][res.txn] = rec
        for kind, txn, k, why in self.store.take_late():
            owner = self.fused.runner.late_owner(txn) if self.fused is not None and kind == "read" else None
            self._late.append((kind, txn if owner is None else owner, k, why))

    def report(self) -> dict[str, Any] | None:
        out: dict[str, Any] = {}
        if self._init_report is not None and not self._init_report.get("_sent"):
            out["init"] = {k: v for k, v in self._init_report.items() if k != "_sent"}
            self._init_report["_sent"] = True
        if self._closed:
            out["closed"], self._closed = True, False
        if self._probe is not None:
            out["probe"], self._probe = self._probe, None
        w: dict[int, tuple] = dict(self._closed_txns["w"])
        r: dict[int, tuple] = dict(self._closed_txns["r"])
        self._closed_txns = {"w": {}, "r": {}}
        self._pump_store()
        for kind, d in (("w", w), ("r", r)):
            d.update(self._pumped[kind])
            self._pumped[kind] = {}
        cs = self._compact_stats()
        if cs:
            out["cstats"] = cs
        if w:
            out["w"] = w
        if r:
            out["r"] = r
        if self._late:
            out["late"], self._late = self._late, []
        return out or None

    def _compact_stats(self) -> dict[str, float] | None:
        """Compaction counters (cumulative), only when they changed."""
        store = self.store
        st = dict(self._fs)
        if store is not None and isinstance(store, kdc.CompactRowStore):
            st.update({k: v for k, v in store.stats().items()
                       if k.startswith(("compact_", "tail_"))})
        if not st:
            return None
        if st == self._cstats_sent:
            return None
        self._cstats_sent = dict(st)
        return st

    def close(self) -> bool:
        """False: a disk call has not come back, and may still change the folder."""
        done = True
        if self.fused is not None:
            try:
                for res in self.fused.shutdown():
                    logger.info("KV disk tier: rank %d fused restore txn %d ended at shutdown (%s)",
                                self.rank, res.txn, res.status)
            except Exception as e:  # noqa: BLE001 - teardown goes on
                logger.warning("KV disk tier: fused shutdown failed: %s", e)
            self.fused = None
        if self.store is not None:
            if not self.store.close(wipe=not self.persist):
                # The kernel may still write to a row of this arena: an engine that goes on in this
                # process must not get the memory back.
                _KEPT_ARENAS.append(self.tensors)
                done = False
            self.store = None
        if self._dthread is not None:
            self._dq.put(None)  # the store has ended its deletes, or has given up on the one that hangs
        return done


def merge_disk_reports(left: Mapping[int, Mapping[str, Any]],
                       right: Mapping[int, Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    """Union of per-rank reports (``aggregate``); one rank's kinds merged."""
    out: dict[int, dict[str, Any]] = {int(r): dict(v) for r, v in left.items()}
    for r, rep in right.items():
        into = out.setdefault(int(r), {})
        for kind, val in rep.items():
            if kind in ("w", "r") and kind in into:
                into[kind] = {**into[kind], **val}
            elif kind == "late" and kind in into:
                into[kind] = [*into[kind], *val]
            else:
                into[kind] = val
    return out


# --------------------------------------------------------------------------- Prometheus (§2.8)


# The names, the info labels and the quantile labels come from kv_disk_metrics, the one place that lists them.
PromName = MetricName

# (name, extra labels, gauge?, documentation)
_PROM_DEFS = (
    (PromName.USED_BYTES, [], True, "NVMe KV tier bytes in use per rank (max rank)."),
    (PromName.UNITS, [], True, "NVMe KV tier restore units on disk."),
    (PromName.BYTES_WRITTEN, [], False, "NVMe KV tier bytes written by spills (all ranks)."),
    (PromName.BYTES_READ, [], False, "NVMe KV tier bytes read by fills (all ranks)."),
    (PromName.SPILLS, ["outcome"], False,
     "NVMe KV tier spills by outcome: ok, late, skip_budget, fail."),
    (PromName.FILLS, ["outcome"], False,
     "NVMe KV tier fills by outcome: ok, verify_fail, fail, timeout."),
    (PromName.RESTORED_TOKENS, [], False, "Tokens restored from the NVMe KV tier."),
    # The stats payload carries counters and gauges only, so fill time is a p50/p95 gauge.
    (PromName.FILL_SECONDS, ["quantile"], True, "NVMe KV tier fill time, p50 / p95 (s)."),
    (PromName.WRITE_BUDGET_REMAINING, [], True, "NVMe KV tier daily write budget left (bytes)."),
    (PromName.SPILL_RATE, [], True, "NVMe KV tier adaptive spill rate (bytes/s)."),
    (PromName.SPILL_QUEUE_DEPTH, [], True, "NVMe KV tier units being spilled now."),
    (PromName.KEPT_IN_RAM, [], False,
     "NVMe KV tier units kept in RAM because the spill window was full or the rate limit said no."),
    (PromName.WRITE_LATENCY_STEP, [], True,
     "1 while the spill limiter sees a write-latency step (an SLC cache cliff)."),
    (PromName.INFO, list(INFO_LABELS), True, "NVMe KV tier configuration (value 1)."),
)

_COUNTER_SRC = {
    (PromName.BYTES_WRITTEN, ()): "bytes_w",
    (PromName.BYTES_READ, ()): "bytes_r",
    (PromName.SPILLS, ("ok",)): "spill_ok",
    (PromName.SPILLS, ("late",)): "spill_late",
    (PromName.SPILLS, ("skip_budget",)): "spill_skip_budget",
    (PromName.SPILLS, ("fail",)): "spill_fail",
    (PromName.FILLS, ("ok",)): "fill_ok",
    (PromName.FILLS, ("verify_fail",)): "verify_fail",
    (PromName.FILLS, ("fail",)): "fill_fail",
    (PromName.FILLS, ("timeout",)): "fill_timeout",
    (PromName.RESTORED_TOKENS, ()): "restored_tokens",
    (PromName.KEPT_IN_RAM, ()): "spill_kept_in_ram",
}


def register_prom(prom: Any) -> None:
    """Add the disk series to the host tier's Prometheus metrics (frontend
    process). Only with the switch on, so the scrape is unchanged off."""
    if DiskTierConfig.from_env() is None:
        return
    for name, labels, gauge, doc in _PROM_DEFS:
        kwargs = {"multiprocess_mode": "mostrecent"} if gauge else {}
        prom._defs[name] = (prom._gauge_cls if gauge else prom._counter_cls)(
            name=name, documentation=doc, labelnames=prom._labelnames + labels, **kwargs,
        )
        prom._num_label_values[name] = len(labels)


def _fill_stats(self: DiskTierScheduler, stats: Any) -> None:
    """Deltas of the counters and the current gauges into a stats payload."""
    s = self.stats()
    s["spill_kept_in_ram"] = s.get("spill_kept_queue", 0) + s.get("spill_kept_rate", 0)
    last = getattr(self, "_prom_last", {})
    for (name, labels), src in _COUNTER_SRC.items():
        delta = s.get(src, 0) - last.get(src, 0)
        if delta > 0:
            stats.increase_counter(name, delta, labels)
    self._prom_last = {src: s.get(src, 0) for src in _COUNTER_SRC.values()}
    stats.set_gauge(PromName.USED_BYTES, s["used_bytes"])
    stats.set_gauge(PromName.UNITS, s["units"])
    stats.set_gauge(PromName.WRITE_BUDGET_REMAINING, s["budget_left_bytes"])
    stats.set_gauge(PromName.SPILL_RATE, self.limiter.rate)
    stats.set_gauge(PromName.SPILL_QUEUE_DEPTH, s.get("spills_inflight", 0))
    stats.set_gauge(PromName.WRITE_LATENCY_STEP, 1 if self.limiter.state == "backoff" else 0)
    if self._fill_ms:
        ys = sorted(self._fill_ms)
        for q, lab in ((0.5, "0.5"), (0.95, "0.95")):
            stats.set_gauge(PromName.FILL_SECONDS, ys[min(len(ys) - 1, int(q * len(ys)))] / 1e3,
                            (lab,))
    stats.set_gauge(PromName.INFO, 1, (
        self.cfg.root, self.ns16, str(int(s["capacity_bytes"])), self.cfg.mode,
        f"{self.cfg.write_gib_per_day:g}"))


DiskTierScheduler.fill_stats = _fill_stats  # type: ignore[attr-defined]
