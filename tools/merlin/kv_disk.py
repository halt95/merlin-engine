# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""``merlin serve --kv-disk-cache``: the launcher side of the NVMe KV tier (KVD-5).

The disk tier is the third level under ``--kv-ram-cache`` (RAM tier -> NVMe): an opt-in, experimental cache of evicted
prefix KV blocks on a local NVMe drive. This module holds everything the launcher, ``merlin serve`` and ``merlin setup``
know about it: the flag grammar, the mapping of each flag onto the engine's ``MERLIN_KV_DISK_TIER*`` environment, the
refusals, the host preflight (free space, filesystem, device class, an O_DIRECT check that never needs mlock), the drive
detection and the optional quick probe of NVMe KV design section 9.

Rules kept here:
- With no ``MERLIN_KV_DISK_TIER*`` value set, ``validate_env`` returns None and nothing is printed or exported.
- Nothing is switched off silently: a refused combination raises KvDiskError with a fix line; a weaker-than-asked
  setting is a note.
- The engine reads the per-rank size (``MERLIN_KV_DISK_TIER_GIB``); the flag is per server, like ``--kv-ram-cache``.
  The daily write budget (a TOTAL across ranks, passed through unchanged) and the spill rate cap are per server (one index serves every rank).

Standard library only (the launcher imports it); ASCII output only.
"""

from __future__ import annotations

import argparse
import mmap
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ple_store as PS  # noqa: E402

GIB = 2**30
CACHE_SUBDIR = "merlin-kv"  # vllm.merlin.kv_disk_tier_store.TOP_DIR: everything the cache writes is under it
MIB = 2**20

# ---- the engine's knobs (NVKV-API.md, design 2.7 and 9) ----------------------------------------------------------------
PREFIX = "MERLIN_KV_DISK_TIER"
GIB_ENV = "MERLIN_KV_DISK_TIER_GIB"  # the switch: GiB per rank, >0 = on
DIR_ENV = "MERLIN_KV_DISK_TIER_DIR"  # required when on
PERSIST_ENV = "MERLIN_KV_DISK_TIER__PERSIST"
MODE_ENV = "MERLIN_KV_DISK_TIER__MODE"
WRITE_BUDGET_ENV = "MERLIN_KV_DISK_TIER__WRITE_GIB_PER_DAY"
WRITE_RATE_ENV = "MERLIN_KV_DISK_TIER__WRITE_RATE_MAX_GBPS"  # 0 = auto (adaptive limiter); GiB/s like every size here
PRUNE_ENV = "MERLIN_KV_DISK_TIER__PRUNE"
BOOT_PROBE_ENV = "MERLIN_KV_DISK_TIER__BOOT_PROBE"
# Launcher-only: consumed here, never exported to the engine.
ASSUME_NVME_ENV = "MERLIN_KV_DISK_TIER__ASSUME_NVME"
# Internal test and tuning knobs: validated and passed through, not documented to users.
INT_KNOBS = {  # name -> (minimum, what)
    "MERLIN_KV_DISK_TIER__SPILL_WINDOW_GIB": (1, "a whole number of GiB"),
    "MERLIN_KV_DISK_TIER__READ_THREADS": (1, "a whole number of threads"),
    "MERLIN_KV_DISK_TIER__WRITE_THREADS": (1, "a whole number of threads"),
    "MERLIN_KV_DISK_TIER__FILL_TIMEOUT_S": (1, "a whole number of seconds"),
    "MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S": (0, "a whole number of seconds"),  # 0: as long as it takes
    "MERLIN_KV_DISK_TIER__RESERVE_GIB": (0, "a whole number of GiB"),
    # KVD-6 fused restore tuning (env only; no flag).
    "MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS": (1, "a whole number of rows"),
    "MERLIN_KV_DISK_TIER__FUSED_WINDOW": (1, "a whole number of chunks"),
    "MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS": (1, "a whole number of rows"),
}
SWITCH_KNOBS = (PERSIST_ENV, PRUNE_ENV, BOOT_PROBE_ENV, ASSUME_NVME_ENV, "MERLIN_KV_DISK_TIER__VERIFY",
                "MERLIN_KV_DISK_TIER__ALLOW_BUFFERED",
                # KVD-6 / KVD-7 sub-switches (env only; no launcher flag until box-proven).
                "MERLIN_KV_DISK_TIER__FUSED", "MERLIN_KV_DISK_TIER__COMPACT",
                "MERLIN_KV_DISK_TIER__COMPACT_STRICT", "MERLIN_KV_DISK_TIER__COMPACT_AUDIT")
FREE_TEXT_KNOBS = ("MERLIN_KV_DISK_TIER__NS_SALT",)
KNOWN = (GIB_ENV, DIR_ENV, MODE_ENV, WRITE_BUDGET_ENV, WRITE_RATE_ENV, *SWITCH_KNOBS, *INT_KNOBS, *FREE_TEXT_KNOBS)
DEFAULT_WRITE_GIB_PER_DAY = 200  # the engine's default; shown in notes and docs only, never exported
DEFAULT_RESERVE_GIB = 10  # free space kept beyond the cache when the engine knob is not set
MODES = ("rw", "ro")

# 3.0.3.0 shipped the NVMe core (the flags and knobs above); fused restore (KVD-6) and GDN compaction (KVD-7) stay
# parked. They have no launcher flag, only these engine knobs. One constant per parked part; shipping it empties it (the engine keeps
# the same two in vllm/merlin/envs.py). Any non-blank value is refused, so nothing is dropped silently; only a 0/1 sub-switch given as
# "0" (off, what 3.0.3.1 does anyway) passes.
PARKED_FUSED = ("MERLIN_KV_DISK_TIER__FUSED", "MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS", "MERLIN_KV_DISK_TIER__FUSED_WINDOW",
                "MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS")
PARKED_COMPACT = ("MERLIN_KV_DISK_TIER__COMPACT", "MERLIN_KV_DISK_TIER__COMPACT_STRICT", "MERLIN_KV_DISK_TIER__COMPACT_AUDIT")
PARKED = "{name} (fused NVMe restore / GDN compaction) is not available yet."


def refuse_parked(environ: Mapping[str, str]) -> None:
    """Raise KvDiskError(PARKED) when a fused-restore or compaction knob is set (a sub-switch given as "0" passes)."""
    for name in (*PARKED_FUSED, *PARKED_COMPACT):
        raw = str(environ.get(name, "")).strip()
        if raw != "" and not (raw == "0" and name in SWITCH_KNOBS):
            raise KvDiskError(PARKED.format(name=name))


# Lanes where the disk tier is refused (the RAM tier under it is not qualified there, or the lane is gated).
REFUSED_MODELS = {
    "svl": "the KV RAM cache is not qualified on Super VL, so there is no RAM tier to put the disk cache under",
    "muse-glimmer": "the KV disk cache is not offered on Muse Glimmer: it has not been proven with this model yet",
    # The KV plugin on NemoChonk is the RAM level only
    "nemochonk": "the NVMe KV cache is refused on NemoChonk (it has the RAM cache only, "
                 "--kv-ram-cache)",
}
EXPERIMENTAL = "experimental, untested until gated"
DOC = "docs/features.md"
MEMORY_FS = ("tmpfs", "ramfs", "devtmpfs", "overlay", "aufs", "squashfs", "proc", "sysfs")
GOOD_FS = ("ext4", "xfs", "btrfs", "f2fs", "zfs", "ext3", "ntfs3", "exfat", "bcachefs")


class KvDiskError(ValueError):
    """A refusal: the message names what is wrong and the fix; nothing is started."""


# ---- sizes -------------------------------------------------------------------------------------------------------------
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*([kmgt]?)(?:i?b)?", re.I)
_UNIT = {"": GIB, "k": 2**10, "m": MIB, "g": GIB, "t": 2**40}


def parse_bytes(text: str, flag: str, hint: str) -> int:
    """``400g``, ``400G``, ``400gib``, ``1.5t`` or a plain ``400`` (GiB) as bytes."""
    m = _SIZE.fullmatch(str(text).strip())
    if not m:
        raise KvDiskError(f"{flag} {text!r}: {hint}")
    return int(round(float(m.group(1)) * _UNIT[m.group(2).lower()]))


def parse_cache_gib(text: str) -> int:
    """``--kv-disk-cache`` as whole GiB per server; 0 = off."""
    b = parse_bytes(text, "--kv-disk-cache", "give the NVMe KV cache's size per server in whole GiB, e.g. 400g, 1t or 400 (0 = off)")
    if b % GIB:
        raise KvDiskError(f"--kv-disk-cache {text!r}: give a whole number of GiB (e.g. 400g or 1t), not {b / GIB:g} GiB")
    return b // GIB


def parse_budget_gib(text: str) -> float:
    """``--kv-disk-write-budget`` as GiB written per day, per server (more than 0)."""
    b = parse_bytes(text, "--kv-disk-write-budget", "give the GiB the cache may write per day, e.g. 200g or 1t")
    if b <= 0:
        raise KvDiskError(f"--kv-disk-write-budget {text!r}: give more than 0 (--kv-disk-mode ro never writes)")
    return b / GIB


def parse_rate_gibps(text: str) -> float:
    """``--kv-disk-write-rate-max`` as GiB/s per server: ``SIZE/s`` (``350m/s``, ``1g/s``); ``auto`` or ``0`` = the adaptive limiter."""
    t = str(text).strip().lower()
    if t in ("auto", "0"):
        return 0.0
    if not t.endswith("/s"):
        raise KvDiskError(f"--kv-disk-write-rate-max {text!r}: give a rate as SIZE/s, e.g. 350m/s or 1g/s (auto or 0 = adaptive)")
    b = parse_bytes(t[:-2], "--kv-disk-write-rate-max", "give a rate as SIZE/s, e.g. 350m/s or 1g/s (auto or 0 = adaptive)")
    if b <= 0:
        return 0.0
    return b / GIB


def fmt_num(x: float) -> str:
    """A knob number without a trailing .0 and with at most six decimals."""
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s or "0"


# ---- the flags ---------------------------------------------------------------------------------------------------------
FLAG_ATTRS = ("kv_disk_cache", "kv_disk_dir", "kv_disk_persist", "kv_disk_mode", "kv_disk_write_budget",
              "kv_disk_write_rate_max", "kv_disk_cache_prune", "kv_disk_probe", "kv_disk_assume_nvme")


def add_flags(p: argparse.ArgumentParser) -> None:
    """The ``--kv-disk-*`` flags, the same on ``merlin serve`` and ``merlin setup``. All default to unset."""
    p.add_argument("--kv-disk-cache", metavar="SIZE", help=f"NVMe KV cache ({EXPERIMENTAL}): a disk level under --kv-ram-cache for prefix KV the "
                   "RAM cache evicts (restored instead of recomputed). SIZE = disk per server (400g, 1t or 400 = GiB; 0 = off), split over the "
                   f"ranks into {GIB_ENV}. Needs --kv-ram-cache and --kv-disk-dir on a local drive (NVMe recommended; SATA and rotating drives "
                   "warn and adapt; network and memory filesystems are refused). Flash-Next, 27B, Ornith 1.5, Hy4 Flash and Inkling 2 Mini; "
                   f"not Super VL (no RAM cache). See {DOC}")
    p.add_argument("--kv-disk-dir", metavar="PATH", help=f"the folder for the NVMe KV cache (an existing folder on a local drive, NVMe recommended; {DIR_ENV})")
    p.add_argument("--kv-disk-persist", choices=("on", "off"), help="keep the cache across restarts (default on; a changed model, "
                   "engine or layout starts a fresh namespace, never reuses a stale one)")
    p.add_argument("--kv-disk-mode", choices=MODES, help="rw (default) or ro: ro serves what is on disk and never writes")
    p.add_argument("--kv-disk-write-budget", metavar="SIZE", help="most the cache writes per day, the total across all ranks, passed to the engine "
                   "unchanged and not split per rank (default 200g; set it from the drive's TBW, see the docs)")
    p.add_argument("--kv-disk-write-rate-max", metavar="SIZE/s", help="cap on the spill write rate, per server, e.g. 350m/s (default auto: "
                   "the engine measures the drive and backs off when write latency climbs)")
    p.add_argument("--kv-disk-cache-prune", action="store_true", default=None, help="delete other namespaces in the cache folder at boot "
                   "(stale caches of other models or engine builds); off by default")
    p.add_argument("--kv-disk-probe", action="store_true", default=None, help="log a short (up to 1 GiB) burst write and read probe of the "
                   "cache folder at boot; never runs a sustained phase")
    p.add_argument("--kv-disk-assume-nvme", action="store_true", default=None, help="the cache folder is on NVMe although this host cannot "
                   "show it (a container or VM without /sys block devices); the O_DIRECT check still runs")


@dataclass
class Flags:
    size_gib: int | None = None
    dir: str | None = None
    persist: str | None = None
    mode: str | None = None
    budget_gib: float | None = None
    rate_gibps: float | None = None
    prune: bool = False
    probe: bool = False
    assume_nvme: bool = False

    def others(self) -> list[str]:
        """The flags given besides --kv-disk-cache, as spelt."""
        out = []
        for flag, val in (("--kv-disk-dir", self.dir), ("--kv-disk-persist", self.persist), ("--kv-disk-mode", self.mode),
                          ("--kv-disk-write-budget", self.budget_gib), ("--kv-disk-write-rate-max", self.rate_gibps),
                          ("--kv-disk-cache-prune", self.prune or None), ("--kv-disk-probe", self.probe or None),
                          ("--kv-disk-assume-nvme", self.assume_nvme or None)):
            if val is not None:
                out.append(flag)
        return out


def flags_from_args(args: argparse.Namespace) -> Flags | None:
    """The parsed ``--kv-disk-*`` flags, or None when none was given (the only path an ordinary launch takes)."""
    raw = {a: getattr(args, a, None) for a in FLAG_ATTRS}
    if all(v is None for v in raw.values()):
        return None
    f = Flags()
    if raw["kv_disk_cache"] is not None:
        f.size_gib = parse_cache_gib(raw["kv_disk_cache"])
    f.dir = os.path.abspath(os.path.expanduser(raw["kv_disk_dir"])) if raw["kv_disk_dir"] else raw["kv_disk_dir"]
    f.persist = raw["kv_disk_persist"]
    f.mode = raw["kv_disk_mode"]
    if raw["kv_disk_write_budget"] is not None:
        f.budget_gib = parse_budget_gib(raw["kv_disk_write_budget"])
    if raw["kv_disk_write_rate_max"] is not None:
        f.rate_gibps = parse_rate_gibps(raw["kv_disk_write_rate_max"])
    f.prune = bool(raw["kv_disk_cache_prune"])
    f.probe = bool(raw["kv_disk_probe"])
    f.assume_nvme = bool(raw["kv_disk_assume_nvme"])
    return f


def check_flags(f: Flags, model: str) -> None:
    """Refusals that need no layout: another flag without --kv-disk-cache SIZE, a lane that is refused."""
    if f.size_gib is None:
        raise KvDiskError(f"{', '.join(f.others())} needs --kv-disk-cache SIZE (e.g. --kv-disk-cache 400g --kv-disk-dir /mnt/nvme/kv) and "
                          "--kv-ram-cache SIZE. Nothing started.")
    if f.size_gib == 0:
        if f.others():
            raise KvDiskError(f"--kv-disk-cache 0 (off) with {', '.join(f.others())}: drop those flags, or give --kv-disk-cache SIZE. "
                              "Nothing started.")
        return
    if model in REFUSED_MODELS:
        raise KvDiskError(f"--kv-disk-cache: {REFUSED_MODELS[model]}. Drop --kv-disk-cache. Nothing started.")
    if not f.dir:
        raise KvDiskError("--kv-disk-cache needs --kv-disk-dir PATH, an existing folder on local NVMe (e.g. --kv-disk-dir /mnt/nvme/kv). "
                          "Nothing started.")


def env_from_flags(f: Flags, per_rank_gib: int) -> dict[str, str]:
    """The engine environment one server gets from the flags (``per_rank_gib`` = size / ranks, whole GiB)."""
    env = {GIB_ENV: str(per_rank_gib)}
    if per_rank_gib == 0:
        return env
    if f.dir:
        env[DIR_ENV] = f.dir
    if f.persist is not None:
        env[PERSIST_ENV] = "1" if f.persist == "on" else "0"
    if f.mode is not None:
        env[MODE_ENV] = f.mode
    if f.budget_gib is not None:
        env[WRITE_BUDGET_ENV] = fmt_num(f.budget_gib)
    if f.rate_gibps is not None:
        env[WRITE_RATE_ENV] = fmt_num(f.rate_gibps)
    if f.prune:
        env[PRUNE_ENV] = "1"
    if f.probe:
        env[BOOT_PROBE_ENV] = "1"
    if f.assume_nvme:
        env[ASSUME_NVME_ENV] = "1"
    return env


def per_rank(total_gib: int, ranks: int) -> int:
    """Whole GiB per rank, rounded down; refused below 1 GiB per rank."""
    per = total_gib // max(1, ranks)
    if per < 1:
        raise KvDiskError(f"--kv-disk-cache {total_gib}g is under 1 GiB per rank over {ranks} ranks: give at least {ranks}g. Nothing started.")
    return per


# ---- validation of the environment (the launcher's check; merlin serve runs the same one) -------------------------------
@dataclass
class Resolved:
    engine_env: dict[str, str]  # what the engine gets
    per_rank_gib: int
    ranks: int
    dir: str
    assume_nvme: bool
    reserve_gib: int
    notes: list[str] = field(default_factory=list)

    @property
    def total_gib(self) -> int:
        return self.per_rank_gib * self.ranks


def _knob_int(name: str, raw: str, minimum: int, what: str) -> str:
    if not (raw.isascii() and raw.isdigit()) or int(raw) < minimum:
        raise KvDiskError(f"{name}={raw!r} must be {what}{' (at least ' + str(minimum) + ')' if minimum else ''}")
    return str(int(raw))


def _positive_number(name: str, raw: str, allow_zero: bool) -> str:
    try:
        v = float(raw)
    except ValueError:
        v = float("nan")
    if not (v == v and v != float("inf")) or v < 0 or (v == 0 and not allow_zero):
        raise KvDiskError(f"{name}={raw!r} must be a number{'' if allow_zero else ' above 0'} (GiB{'/s' if allow_zero else ' per day'})")
    return fmt_num(v)


def validate_env(env: Mapping[str, str], *, model: str, ranks: int, ram_gib_per_rank: int) -> Resolved | None:
    """The ``MERLIN_KV_DISK_TIER*`` knobs of ``env`` as the engine will read them; None when none is set (nothing to do).

    Raises KvDiskError for a typo'd knob name, a value the engine would refuse, the disk tier without the RAM tier, a refused
    lane, or any knob set while the tier is off. ``ram_gib_per_rank`` is the RAM tier as the launcher resolved it (0 = off).
    """
    refuse_parked(env)  # fused restore and compaction are parked
    given = {k: str(v).strip() for k, v in env.items() if k.startswith(PREFIX) and str(v).strip() != ""}
    if not given:
        return None
    for k in given:
        if k not in KNOWN:
            raise KvDiskError(f"{k} is not a KV disk cache knob; known: {', '.join(sorted(KNOWN))}")
    raw = given.get(GIB_ENV, "0")
    if not (raw.isascii() and raw.isdigit()):
        raise KvDiskError(f"{GIB_ENV}={raw!r} must be a whole number of GiB per rank (0 = off)")
    gib = int(raw)
    if gib == 0:
        others = sorted(k for k in given if k != GIB_ENV)
        if others:
            raise KvDiskError(f"{', '.join(others)} set with the KV disk cache off: they need {GIB_ENV} > 0 "
                              "(merlin serve --kv-disk-cache SIZE --kv-disk-dir PATH). Unset them or turn the cache on")
        return None
    if model in REFUSED_MODELS:
        raise KvDiskError(f"{GIB_ENV}={gib}: {REFUSED_MODELS[model]}. Set it to 0 (off) or unset it")
    if ram_gib_per_rank <= 0:
        raise KvDiskError(f"{GIB_ENV}={gib}: the KV disk cache sits under the KV RAM cache and there is none "
                          "(merlin serve --kv-ram-cache SIZE, or MERLIN_KV_HOST_TIER_GIB > 0). Add the RAM cache, or set the disk cache to 0 (off)")
    d = given.get(DIR_ENV)
    if not d:
        raise KvDiskError(f"{GIB_ENV}={gib} needs {DIR_ENV}: an existing folder on local NVMe (merlin serve --kv-disk-dir PATH)")
    if not (PurePosixPath(d).is_absolute() or os.path.isabs(d)):
        raise KvDiskError(f"{DIR_ENV}={d!r} must be an absolute path")
    out: dict[str, str] = {GIB_ENV: str(gib), DIR_ENV: d}
    mode = given.get(MODE_ENV)
    if mode is not None:
        if mode not in MODES:
            raise KvDiskError(f"{MODE_ENV}={mode!r}: use rw or ro")
        out[MODE_ENV] = mode
    for k in SWITCH_KNOBS:
        if k in given:
            if given[k] not in ("0", "1"):
                raise KvDiskError(f"{k}={given[k]!r}: use 1 (on) or 0 (off)")
            out[k] = given[k]
    if WRITE_BUDGET_ENV in given:
        out[WRITE_BUDGET_ENV] = _positive_number(WRITE_BUDGET_ENV, given[WRITE_BUDGET_ENV], allow_zero=False)
    if WRITE_RATE_ENV in given:
        out[WRITE_RATE_ENV] = _positive_number(WRITE_RATE_ENV, given[WRITE_RATE_ENV], allow_zero=True)
    for k, (minimum, what) in INT_KNOBS.items():
        if k in given:
            out[k] = _knob_int(k, given[k], minimum, what)
    for k in FREE_TEXT_KNOBS:
        if k in given:
            out[k] = given[k]
    assume = out.pop(ASSUME_NVME_ENV, "0") == "1"  # launcher-only: reported in the notes, never exported
    reserve = int(out.get("MERLIN_KV_DISK_TIER__RESERVE_GIB", DEFAULT_RESERVE_GIB))
    res = Resolved(engine_env=out, per_rank_gib=gib, ranks=max(1, ranks), dir=d, assume_nvme=assume, reserve_gib=reserve)
    res.notes = _notes(res, ram_gib_per_rank)
    return res


def _notes(r: Resolved, ram_gib_per_rank: int) -> list[str]:
    e = r.engine_env
    budget = e.get(WRITE_BUDGET_ENV)
    rate = e.get(WRITE_RATE_ENV, "0")
    persist = "off" if e.get(PERSIST_ENV) == "0" else "on"
    mode = e.get(MODE_ENV, "rw")
    notes = [f"note: KV disk cache ({EXPERIMENTAL}): {r.per_rank_gib} GiB per rank x {r.ranks} ranks = {r.total_gib} GiB in {r.dir}; "
             f"persist {persist}, mode {mode}, write budget {budget or DEFAULT_WRITE_GIB_PER_DAY} GiB/day"
             f"{'' if budget else ' (default)'}, spill rate "
             f"{'cap ' + rate + ' GiB/s' if float(rate) > 0 else 'auto (adaptive)'}; see {DOC}"]
    if r.per_rank_gib < ram_gib_per_rank:
        notes.append(f"WARNING: the KV disk cache ({r.per_rank_gib} GiB per rank) is smaller than the KV RAM cache ({ram_gib_per_rank} GiB "
                     "per rank): it can hold less than RAM does, so it adds little; give --kv-disk-cache more than --kv-ram-cache")
    if e.get(PRUNE_ENV) == "1":
        notes.append("note: --kv-disk-cache-prune: other namespaces in the cache folder are deleted at boot")
    if e.get(BOOT_PROBE_ENV) == "1":
        notes.append("note: --kv-disk-probe: a burst write and read probe (up to 1 GiB) of the cache folder is logged at boot")
    if e.get(MODE_ENV) == "ro":
        notes.append("note: --kv-disk-mode ro: the cache is read only; nothing is spilled to disk")
    if e.get("MERLIN_KV_DISK_TIER__ALLOW_BUFFERED") == "1":
        notes.append("WARNING: MERLIN_KV_DISK_TIER__ALLOW_BUFFERED=1: buffered I/O is allowed (a test knob); page-cache reads hide the drive's speed")
    if r.assume_nvme:
        notes.append("WARNING: --kv-disk-assume-nvme: the cache folder is taken to be local NVMe without proof; the O_DIRECT check still runs")
    return notes


# ---- the host preflight ------------------------------------------------------------------------------------------------
@dataclass
class HostReport:
    failures: list[str] = field(default_factory=list)  # refusals, each with its fix
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def tree_bytes(path: str, limit_entries: int = 200_000) -> int:
    """Bytes already under ``path`` (an existing cache is part of its own budget); stops counting at ``limit_entries``."""
    total, seen = 0, 0
    stack = [path]
    while stack and seen < limit_entries:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for ent in it:
                    seen += 1
                    try:
                        if ent.is_dir(follow_symlinks=False):
                            stack.append(ent.path)
                        elif ent.is_file(follow_symlinks=False):
                            st = ent.stat(follow_symlinks=False)
                            total += st.st_blocks * 512 if hasattr(st, "st_blocks") else st.st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def cache_bytes(base: str) -> int:
    """Bytes of the caches kept under ``--kv-disk-dir``: the server's own and those of ``--instances N``. Anything else in a
    shared folder is not reused by the cache, so it must not count as room for it."""
    try:
        subs = [n for n in os.listdir(base) if re.fullmatch(r"instance-\d+", n)]
    except OSError:
        subs = []
    return sum(tree_bytes(os.path.join(base, *p, CACHE_SUBDIR)) for p in ((), *((n,) for n in subs)))


def odirect_check(directory: str) -> str | None:
    """None when ``directory`` takes real O_DIRECT I/O (a 4 KiB aligned write and read back), else the reason.

    Independent of mlock: the aligned buffer is an anonymous mmap (page aligned), never pinned, so a host with a low
    ``ulimit -l`` passes this check and fails only on the engine's own arena checks. The probe file is this check's own
    scratch and is removed.
    """
    flag = getattr(os, "O_DIRECT", None)
    if flag is None:
        return "this platform has no O_DIRECT"
    path = os.path.join(directory, f".kv-disk-odirect-check.{os.getpid()}")
    fd = -1
    buf = mmap.mmap(-1, 4096)
    try:
        buf.write(b"MKVCHECK" + b"\x5a" * 4088)
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | flag | getattr(os, "O_CLOEXEC", 0), 0o600)
        except OSError as e:
            return f"the folder does not accept an O_DIRECT file ({e.strerror or e})"
        if os.pwritev(fd, [buf], 0) != 4096:
            return "a 4 KiB O_DIRECT write came up short"
        back = mmap.mmap(-1, 4096)
        try:
            if os.preadv(fd, [back], 0) != 4096 or back[:8] != b"MKVCHECK":
                return "an O_DIRECT read did not return what was written"
        finally:
            back.close()
        return None
    except OSError as e:
        return f"O_DIRECT I/O failed ({e.strerror or e})"
    finally:
        buf.close()
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(path)
        except OSError:
            pass


@dataclass
class HostProbes:
    """The host reads of the preflight, replaceable in tests."""
    device_class: Callable[[str], str] = PS.device_class
    fs_type: Callable[[str], str | None] = PS._fs_type
    free_bytes: Callable[[str], int] = lambda p: shutil.disk_usage(p).free
    existing_bytes: Callable[[str], int] = cache_bytes
    odirect: Callable[[str], str | None] = odirect_check
    drives: Callable[[str], list["DriveInfo"]] = lambda p: detect_drives(p)


def host_check(r: Resolved, *, dry_run: bool = False, probes: HostProbes | None = None) -> HostReport:
    """The refusals that need the host: the folder, its filesystem and device, free space, an O_DIRECT check, a drive hint.

    ``dry_run`` skips the one check that writes (a 4 KiB probe file) and says so. Every FAIL line carries its fix.
    """
    pr = probes or HostProbes()
    rep = HostReport()
    d = r.dir
    if not os.path.isdir(d):
        rep.failures.append(f"{DIR_ENV}={d}: not an existing folder; create it on the NVMe drive first (mkdir -p {d}) or point "
                            "--kv-disk-dir at an existing one")
        return rep
    if not os.access(d, os.W_OK | os.X_OK):
        rep.failures.append(f"{d}: this user cannot write to it; fix the folder's owner or mode, or use another --kv-disk-dir")
        return rep
    real = os.path.realpath(d)
    fs = pr.fs_type(real)
    if fs in MEMORY_FS:
        rep.failures.append(f"{d} is on a {fs} filesystem, which is memory or a layer over it, not a drive; --kv-disk-dir must be on a "
                            "local NVMe drive (ext4 or xfs)")
        return rep
    cls = pr.device_class(real)
    if cls == "network":
        rep.failures.append(f"{d} is on {PS.NAMES.get(cls, cls)}: network latency and locking make restores slower than recomputing and "
                            "O_DIRECT unreliable; use a folder on a local drive (NVMe recommended), or drop --kv-disk-cache")
        return rep
    if cls == "unknown":
        if r.assume_nvme:
            rep.warnings.append(f"{d}: the storage type could not be read; taken as NVMe because of --kv-disk-assume-nvme")
        else:
            rep.warnings.append(f"{d}: the storage type could not be read (some containers and VMs hide it), so the drive class is unknown; "
                                "the O_DIRECT check below still runs and the spill rate adapts to the drive. If it is NVMe, "
                                "--kv-disk-assume-nvme records that")
    elif cls == "rotational":
        rep.warnings.append(f"{d} is on {PS.NAMES.get(cls, cls)}: restores may be slower than recomputing the prompt, and spills write at "
                            "a fraction of NVMe speed. The cache still starts; the spill rate adapts to the drive (no fixed rate is set) "
                            f"and units stay in RAM when spills fall behind. An NVMe drive is recommended ({DOC}, choosing a KV disk)")
    elif cls != "nvme":
        rep.warnings.append(f"{d} is on {PS.NAMES.get(cls, cls)}: it reads and writes slower than NVMe. The cache still starts; the spill "
                            "rate adapts to the drive (no fixed rate is set) and units stay in RAM when spills fall behind. "
                            f"NVMe with its own DRAM is recommended ({DOC}, choosing a KV disk)")
    if fs and fs not in GOOD_FS:
        rep.warnings.append(f"{d} is on a {fs} filesystem; the cache is tested on ext4 and xfs (the O_DIRECT check below decides)")
    need = r.total_gib * GIB
    have = pr.free_bytes(real)
    mine = pr.existing_bytes(real)  # a persisted cache already holds its own space
    short = need + r.reserve_gib * GIB - mine - have
    if short > 0:
        rep.failures.append(f"{d} has {have / GIB:.0f} GiB free"
                            f"{f' ({mine / GIB:.0f} GiB of it already this cache)' if mine else ''}; the {r.total_gib} GiB cache plus "
                            f"{r.reserve_gib} GiB spare needs {short / GIB:.0f} GiB more: free space, use a larger drive, or a smaller "
                            "--kv-disk-cache")
    elif r.engine_env.get(PRUNE_ENV) != "1" and (short := short + mine) > 0:
        # The engine counts only the folder of this start's settings, and nobody here knows which one that will be.
        rep.warnings.append(f"{d}: {mine / GIB:.0f} GiB are caches of earlier starts and {have / GIB:.0f} GiB are free. If the model, a "
                            "setting or the engine changed since, this start needs a new folder, lacks "
                            f"{short / GIB:.0f} GiB for it and runs without the disk cache (an ERROR in the log says so). "
                            "--kv-disk-cache-prune deletes the caches that no running server uses")
    if dry_run:
        rep.notes.append("--kv-disk-cache: the O_DIRECT write check is skipped in --dry-run (a real start runs it)")
    else:
        why = pr.odirect(real)
        if why:
            rep.failures.append(f"{d}: {why}; the cache reads and writes with O_DIRECT, so pick a local ext4 or xfs folder on NVMe, or "
                                "drop --kv-disk-cache")
    for dv in pr.drives(real):
        w = dv.warning()
        if w:
            rep.warnings.append(w)
    return rep


def instance_dir(base: str, i: int) -> str:
    """The folder of instance ``i`` of ``--instances N`` under the shared ``--kv-disk-dir``: one folder per server, because two
    engines on one folder take each other's rows for orphans (and ``--kv-disk-persist off`` wipes them)."""
    return os.path.join(base, f"instance-{i}")


def combined_space_failures(rs: list[Resolved], *, probes: HostProbes | None = None) -> list[str]:
    """The free-space refusals for several servers that share one drive: each server's own check passes, the sum may not.
    ``rs`` are the servers' resolved settings, one per server (servers on different folders are not summed)."""
    pr = probes or HostProbes()
    by_dir: dict[str, list[Resolved]] = {}
    for r in rs:
        if os.path.isdir(r.dir):
            by_dir.setdefault(os.path.realpath(r.dir), []).append(r)
    out: list[str] = []
    for real, group in by_dir.items():
        if len(group) < 2:
            continue
        need_gib = sum(r.total_gib for r in group)
        reserve = max(r.reserve_gib for r in group)
        have = pr.free_bytes(real)
        mine = pr.existing_bytes(real)
        short = need_gib * GIB + reserve * GIB - mine - have
        if short > 0:
            out.append(f"{real} has {have / GIB:.0f} GiB free{f' ({mine / GIB:.0f} GiB of it already these caches)' if mine else ''}; "
                       f"the {len(group)} servers' caches total {need_gib} GiB plus {reserve} GiB spare and need {short / GIB:.0f} GiB more: "
                       "free space, use a larger drive, or a smaller --kv-disk-cache (the size is per server)")
    return out


# ---- drive detection (design section 9) --------------------------------------------------------------------------------
# Model-name hints only: a name never proves DRAM-less or QLC, so the text says "looks like". The reliable signal is the
# Host Memory Buffer (nvme id-ctrl hmpre > 0): a drive that borrows host RAM has no DRAM of its own.
DRAMLESS_MODELS = (r"SN3000", r"WD Blue SN5[5-8]0", r"WD Green SN3[0-9]0", r"WD_BLACK SN770", r"SN750 SE", r"SNV[S123]", r"Crucial P[123]\b",
                   r"CT\d+P[123]", r"Samsung SSD 980 (?!PRO)\d")
QLC_MODELS = (r"Crucial P[123]\b", r"CT\d+P[123]", r"Rocket Q", r"\b66[05]p\b", r"MP600 ?Core")


@dataclass
class DriveInfo:
    disk: str
    model: str | None = None
    hmb: bool | None = None  # host memory buffer in use: True = DRAM-less, None = could not read
    dramless_hint: bool = False
    qlc_hint: bool = False

    @property
    def dramless(self) -> bool:
        return bool(self.hmb) or self.dramless_hint

    def klass(self) -> str:
        if self.dramless and self.qlc_hint:
            return "dram-less, qlc suspected"
        if self.dramless:
            return "dram-less suspected"
        if self.qlc_hint:
            return "qlc suspected"
        if self.hmb is False:
            return "has its own dram (no host memory buffer)"
        return "unknown"

    def warning(self) -> str | None:
        if not (self.dramless or self.qlc_hint):
            return None
        why = "it asks for a host memory buffer" if self.hmb else "its model name looks like one"
        return (f"{self.disk} ({self.model or 'model unreadable'}) looks DRAM-less or QLC ({why}): reads stay fast, but once the drive's SLC "
                "cache fills (tens of GiB) spills write at a fraction of the burst rate (0.35 GiB/s measured on one such drive); the engine "
                f"holds spills back and keeps units in RAM instead. DRAM-cached TLC is recommended ({DOC}, choosing a KV disk)")


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return None


def detect_drives(path: str, *, sys_dev_block: str = PS.SYS_DEV_BLOCK, sys_block: str = PS.SYS_BLOCK, sys_class_nvme: str = "/sys/class/nvme",
                  run: Callable[..., Any] = subprocess.run, which: Callable[[str], str | None] = shutil.which) -> list[DriveInfo]:
    """What the sysfs and (when present and permitted) nvme-cli say about the drives under ``path``. Never raises."""
    out: list[DriveInfo] = []
    try:
        st = os.stat(os.path.realpath(path))
        node = os.path.join(sys_dev_block, f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
        dev = os.path.basename(os.path.realpath(node, strict=True))
        disks = PS._leaf_disks(dev, sys_block)
    except (OSError, AttributeError, ValueError):
        return out
    for disk in disks:
        info = drive_info(disk, sys_block=sys_block, sys_class_nvme=sys_class_nvme, run=run, which=which)
        if info is not None:
            out.append(info)
    return out


def drive_info(disk: str, *, sys_block: str = PS.SYS_BLOCK, sys_class_nvme: str = "/sys/class/nvme",
               run: Callable[..., Any] = subprocess.run, which: Callable[[str], str | None] = shutil.which) -> DriveInfo | None:
    """One NVMe disk (``nvme0n1``): its model from sysfs, the name hints, and the host memory buffer from ``nvme id-ctrl`` when the
    tool is there and allowed. None for a disk that is not NVMe."""
    m = re.fullmatch(r"(nvme\d+)n\d+", disk)
    if not m:
        return None
    ctrl = m.group(1)
    model = _read(os.path.join(sys_class_nvme, ctrl, "model")) or _read(os.path.join(sys_block, disk, "device", "model"))
    info = DriveInfo(disk=disk, model=model)
    if model:
        info.dramless_hint = any(re.search(p, model, re.I) for p in DRAMLESS_MODELS)
        info.qlc_hint = any(re.search(p, model, re.I) for p in QLC_MODELS)
    exe = which("nvme")
    if exe:
        try:
            cp = run([exe, "id-ctrl", f"/dev/{ctrl}"], capture_output=True, text=True, timeout=5)
            hm = re.search(r"(?m)^hmpre\s*:\s*(\d+)", cp.stdout or "")
            if cp.returncode == 0 and hm:
                info.hmb = int(hm.group(1)) > 0
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return info


def quick_probe(directory: str, mib: int = 256, chunk_mib: int = 8) -> dict[str, float]:
    """A burst write then read of ``mib`` MiB (at most 1024) with O_DIRECT in ``directory``: GiB/s each way, and the write rate of the
    first and last quarter (a step down there is a cache cliff). Run on request only (``merlin kv-disk check --probe``); a burst
    says nothing about the sustained rate, which this never measures."""
    mib = max(chunk_mib, min(int(mib), 1024))
    n = max(4, mib // chunk_mib)
    path = os.path.join(directory, f".kv-disk-probe.{os.getpid()}")
    flag = getattr(os, "O_DIRECT", 0)
    buf = mmap.mmap(-1, chunk_mib * MIB)
    buf.write(os.urandom(chunk_mib * MIB))
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | flag | getattr(os, "O_CLOEXEC", 0), 0o600)
    try:
        stamps = [time.perf_counter()]
        for i in range(n):
            if os.pwritev(fd, [buf], i * chunk_mib * MIB) != chunk_mib * MIB:
                raise OSError("short O_DIRECT write")
            stamps.append(time.perf_counter())
        os.fsync(fd)
        t_write = max(stamps[-1] - stamps[0], 1e-9)
        t0 = time.perf_counter()
        for i in range(n):
            if os.preadv(fd, [buf], i * chunk_mib * MIB) != chunk_mib * MIB:
                raise OSError("short O_DIRECT read")
        t_read = max(time.perf_counter() - t0, 1e-9)
        q = max(1, n // 4)
        total = n * chunk_mib * MIB
        first = (q * chunk_mib * MIB) / GIB / max(stamps[q] - stamps[0], 1e-9)
        last = (q * chunk_mib * MIB) / GIB / max(stamps[n] - stamps[n - q], 1e-9)
        return {"mib": float(n * chunk_mib), "write_gibps": total / GIB / t_write, "read_gibps": total / GIB / t_read,
                "first_quarter_write_gibps": first, "last_quarter_write_gibps": last}
    finally:
        buf.close()
        os.close(fd)
        try:
            os.unlink(path)
        except OSError:
            pass


# ---- merlin kv-disk check ----------------------------------------------------------------------------------------------
def check_main(argv: list[str], out: Any = None, probes: HostProbes | None = None) -> int:
    """``merlin kv-disk check DIR [--size 400g] [--ranks N] [--probe [MIB]]``: the preflight on its own, for setup and by hand."""
    out = out or sys.stdout
    ap = argparse.ArgumentParser(prog="merlin kv-disk check", description="Check a folder as the NVMe KV cache folder (experimental).")
    ap.add_argument("dir", help="the folder (an existing folder on local NVMe)")
    ap.add_argument("--size", default="400g", metavar="SIZE", help="the cache size per server to check free space for (default 400g)")
    ap.add_argument("--ranks", type=int, default=1, help="ranks the size is split over (default 1)")
    ap.add_argument("--probe", nargs="?", const=256, type=int, metavar="MIB", help="also write and read this many MiB (default 256, at most "
                    "1024) with O_DIRECT and print the burst rates; never a sustained test")
    ap.add_argument("--assume-nvme", action="store_true", help="take the folder as NVMe when the host cannot show it")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        total = parse_cache_gib(a.size)
        if total < 1 or a.ranks < 1:
            raise KvDiskError("--size must be at least 1g and --ranks at least 1")
        r = Resolved(engine_env={}, per_rank_gib=total // a.ranks or 1, ranks=a.ranks, dir=a.dir, assume_nvme=a.assume_nvme,
                     reserve_gib=DEFAULT_RESERVE_GIB)
    except KvDiskError as e:
        print(f"merlin: {e}", file=sys.stderr)
        return 2
    rep = host_check(r, probes=probes)
    out.write(f"KV disk cache folder {a.dir} ({EXPERIMENTAL}):\n")
    for dv in (probes.drives(os.path.realpath(a.dir)) if probes else detect_drives(os.path.realpath(a.dir))):
        out.write(f"  drive {dv.disk}: {dv.model or 'model unreadable'}; {dv.klass()}\n")
    for w in rep.warnings:
        out.write(f"  WARN {w}\n")
    for f in rep.failures:
        out.write(f"  FAIL {f}\n")
    if a.probe is not None and not rep.failures:
        try:
            res = quick_probe(a.dir, a.probe)
        except OSError as e:
            out.write(f"  FAIL probe: {e.strerror or e}\n")
            return 1
        out.write(f"  probe ({res['mib']:.0f} MiB burst, O_DIRECT): write {res['write_gibps']:.2f} GiB/s "
                  f"(first quarter {res['first_quarter_write_gibps']:.2f}, last quarter {res['last_quarter_write_gibps']:.2f}), "
                  f"read {res['read_gibps']:.2f} GiB/s. A burst fits the drive's cache: it says nothing about the sustained rate\n")
    out.write("  result: " + ("REFUSED, see FAIL above\n" if rep.failures else "ok\n"))
    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(check_main(sys.argv[1:] if sys.argv[1:2] != ["check"] else sys.argv[2:]))
