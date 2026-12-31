# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Group-consistent tune cache for the FlashInfer PCIe IPC all-reduce.

FlashInfer (0.7.2.post1) persists the PCIe IPC all-reduce tuning in one JSON
file per TP group, written by rank 0 with rank 0's ``_metadata``. Each rank's
``AutoTuner.load_configs`` then compares that metadata with its own, including
``gpu`` = ``torch.cuda.get_device_name()`` (autotuner.py ``_collect_metadata``).
On a TP group that mixes card models (an RTX 3090 with an RTX 3090 Ti: same
arch and VRAM, so one layout) rank 0 accepts its own file and the other rank
rejects it, the per-rank table digests differ, and the workspace's joint check
fails ("every rank must build the workspace with identical arguments"): the
first boot works, every later boot fails.

The fix keeps the tuned choice and makes the load decision a group decision:

1. **The cache path names the group's hardware.** A homogeneous group keeps
   the existing path (so existing caches and the boot-2 reload are unchanged).
   A mixed group gets ``<stem>_mixed-<digest><suffix>``, where the digest
   covers every rank's device name, compute capability and SM count in group
   rank order: exactly the composition the tuning measured.
2. **One load decision for the group.** Before the workspace is built, every
   rank classifies the file against its own environment with FlashInfer's own
   metadata check; the verdicts are gathered over the CPU group. All accept:
   everyone loads. Any rank would reject (or cannot parse) the file: rank 0
   moves it aside and every rank tunes afresh. No group can again split into
   loaders and tuners.
3. **A mixed group's file is readable by every rank.** After tuning, rank 0
   sets ``_metadata.gpu`` to FlashInfer's wildcard ``"*"``. That field is the
   only per-rank one; the path (1) already pins the exact per-rank hardware,
   and every other metadata field (FlashInfer, CUDA, cuBLAS, cuDNN, CuTe-DSL
   versions) is still checked on load.

Lossless: a loaded configuration is the one measured on the same ordered card
composition and software stack; nothing is approximated. A per-boot re-tune
happens only when a file is unusable, and then once (the next save heals it).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from vllm.logger import init_logger

logger = init_logger(__name__)

METADATA_KEY = "_metadata"
WILDCARD = "*"
# (GitHub PR #20 by brandon-nuttall) - with
# MERLIN_PCIE_IPC_TUNE_BUS_IDS=1 (default 0) each rank's identity carries its
# PCI bus id, rank 0 stamps the group's ordered bus ids into the tune file, and
# a file whose stamp differs from this group's slot order is rejected (re-tuned)
# so a reordered group (AUTO_TOPO) never loads tactics tuned on other slots.
# Off: identities, paths, verdicts and saved files are exactly as before.
GROUP_BUS_IDS_KEY = "merlin_group_bus_ids"
BUS_IDS_ENV = "MERLIN_PCIE_IPC_TUNE_BUS_IDS"

ABSENT = "absent"
ACCEPT = "accept"
REJECT = "reject"

LOAD = "load"
TUNE = "tune"
DISCARD = "discard"


def bus_ids_enabled() -> bool:
    """MERLIN_PCIE_IPC_TUNE_BUS_IDS (strict 0/1, default 0)."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered(BUS_IDS_ENV))


def _hardware_identity(identity: dict[str, Any]) -> dict[str, Any]:
    """The fields that choose kernels, without the slot-specific bus id."""
    return {k: v for k, v in identity.items() if k != "pci_bus_id"}


def device_identity(device_index: int, bus_ids: bool | None = None) -> dict[str, Any]:
    """What about one card can change the tuned choice (and, with
    MERLIN_PCIE_IPC_TUNE_BUS_IDS=1, its PCIe slot)."""
    import torch

    props = torch.cuda.get_device_properties(device_index)
    ident: dict[str, Any] = {
        "name": torch.cuda.get_device_name(device_index),
        "cc": f"{props.major}.{props.minor}",
        "sms": int(props.multi_processor_count),
    }
    if bus_ids is None:
        bus_ids = bus_ids_enabled()
    bus_id = getattr(props, "pci_bus_id", None) if bus_ids else None
    if bus_id is not None:
        domain = int(getattr(props, "pci_domain_id", 0))
        device = int(getattr(props, "pci_device_id", 0))
        ident["pci_bus_id"] = f"{domain:04x}:{int(bus_id):02x}:{device:02x}"
    return ident


def is_mixed(identities: Sequence[dict[str, Any]]) -> bool:
    return len({json.dumps(_hardware_identity(i), sort_keys=True) for i in identities}) > 1


def group_digest(identities: Sequence[dict[str, Any]]) -> str:
    """Digest of the per-rank hardware identities in group rank order."""
    blob = json.dumps([_hardware_identity(i) for i in identities], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def group_bus_ids(identities: Sequence[dict[str, Any]]) -> list[str] | None:
    """Each rank's PCI bus id in group rank order; None unless every rank has one."""
    ids: list[str] = []
    for ident in identities:
        bus_id = ident.get("pci_bus_id") if isinstance(ident, dict) else None
        if not bus_id:
            return None
        ids.append(str(bus_id))
    return ids or None


def cache_path_for(base: Path, identities: Sequence[dict[str, Any]]) -> Path:
    """The existing path for a homogeneous group; a hardware-named one for a
    mixed group."""
    if not is_mixed(identities):
        return base
    return base.with_name(f"{base.stem}_mixed-{group_digest(identities)}{base.suffix}")


def _flashinfer_metadata_check() -> tuple[Callable[[], dict], Callable] | None:
    try:
        from flashinfer.autotuner.autotuner import (
            _classify_metadata_mismatches,
            _collect_metadata,
        )
    except ImportError:
        return None
    return _collect_metadata, _classify_metadata_mismatches


def local_verdict(
    path: Path,
    check: tuple[Callable[[], dict], Callable] | None = None,
    device_name: Callable[[], str] | None = None,
    expected_bus_ids: Sequence[str] | None = None,
) -> str:
    """How this rank's ``AutoTuner.load_configs`` would treat ``path``.

    ``expected_bus_ids`` (MERLIN_PCIE_IPC_TUNE_BUS_IDS=1 only): the file's
    ``merlin_group_bus_ids`` stamp must equal it, or the file is rejected.

    ``check`` is FlashInfer's ``(_collect_metadata, _classify_metadata_mismatches)``;
    without it (a FlashInfer that moved them) only the per-rank ``gpu`` field
    is compared, which is the field that differs inside one process group.
    """
    if not path.is_file():
        return ABSENT
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return REJECT
    if not isinstance(data, dict):
        return REJECT
    saved = data.get(METADATA_KEY)
    if expected_bus_ids is not None:
        if not isinstance(saved, dict) or saved.get(GROUP_BUS_IDS_KEY) != list(expected_bus_ids):
            return REJECT
        saved = {k: v for k, v in saved.items() if k != GROUP_BUS_IDS_KEY}
    elif saved is None:
        return ACCEPT  # FlashInfer loads a file without metadata unchecked
    if check is None:
        check = _flashinfer_metadata_check()
    if check is not None:
        collect, classify = check
        hard, soft = classify(saved, collect())
        return REJECT if (hard or soft) else ACCEPT
    if device_name is None:
        import torch

        def device_name() -> str:
            return torch.cuda.get_device_name(torch.cuda.current_device())

    gpu = saved.get("gpu") if isinstance(saved, dict) else None
    return ACCEPT if gpu in (WILDCARD, device_name()) else REJECT


def agree(verdicts: Sequence[str]) -> str:
    """The group's action from every rank's verdict."""
    if all(v == ACCEPT for v in verdicts):
        return LOAD
    if all(v == ABSENT for v in verdicts):
        return TUNE
    return DISCARD


def set_aside(path: Path, suffix: str = ".rejected") -> Path | None:
    """Move an unusable cache out of the way (one kept, for inspection)."""
    if not path.exists():
        return None
    dest = path.with_name(path.name + suffix)
    os.replace(path, dest)
    return dest


def stamp_metadata(
    path: Path,
    *,
    wildcard: bool = False,
    bus_ids: Sequence[str] | None = None,
) -> bool:
    """Atomically set ``_metadata.gpu`` to the wildcard and/or stamp the group's
    ordered PCI bus ids; True if the file changed."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    meta = data.get(METADATA_KEY) if isinstance(data, dict) else None
    if not isinstance(meta, dict):
        return False
    changed = False
    if wildcard and meta.get("gpu") != WILDCARD:
        meta["gpu"] = WILDCARD
        changed = True
    if bus_ids is not None and meta.get(GROUP_BUS_IDS_KEY) != list(bus_ids):
        meta[GROUP_BUS_IDS_KEY] = list(bus_ids)
        changed = True
    if not changed:
        return False
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    return True


def wildcard_gpu(path: Path) -> bool:
    """Set ``_metadata.gpu`` to the wildcard, atomically; True if changed."""
    return stamp_metadata(path, wildcard=True)


def prepare(
    base: Path,
    rank: int,
    identity: dict[str, Any],
    gather: Callable[[Any], list[Any]],
    barrier: Callable[[], None],
    check: tuple[Callable[[], dict], Callable] | None = None,
    pin: PinRequest | None = None,
) -> tuple[Path, str, bool]:
    """Collective, before the workspace is built. Returns ``(path, action,
    mixed)``; every rank gets the same three values.

    ``gather`` is an all-gather of one picklable object over the TP group's CPU
    group, in group rank order; ``barrier`` a barrier on it.

    ``pin`` (a :class:`PinRequest`) turns on the pinned tactic table: when its
    fingerprint matches the group exactly, rank 0 seeds the tune file with the
    pinned tactics before the load decision; ``mode="fresh"`` instead sets the
    existing file aside so the group tunes afresh. Without ``pin`` nothing
    changes (no extra collective, no log line).
    """
    identities = gather(identity)
    mixed = is_mixed(identities)
    path = cache_path_for(base, identities)
    # None unless every identity carries a
    # bus id, which device_identity() adds only with the switch on.
    bus_ids = group_bus_ids(identities)
    _PENDING_BUS_IDS[(rank, str(path))] = bus_ids

    decision: PinDecision | None = None
    installed = ""
    if pin is not None:
        decision = decide_pin(pin, identities, gather)
        if rank == 0:
            if decision.table is not None:
                installed = install_pinned(path, decision.table, bus_ids=bus_ids)
            elif decision.fresh:
                set_aside(path, SUPERSEDED_SUFFIX)
        barrier()
    try:
        verdict = local_verdict(path, check, expected_bus_ids=bus_ids)
    except Exception as e:  # noqa: BLE001 -- an unreadable file is a reject
        logger.warning("PCIe IPC tune cache %s: check failed (%s)", path, e)
        verdict = REJECT
    verdicts = gather(verdict)
    action = agree(verdicts)
    if action == DISCARD:
        if rank == 0:
            dest = set_aside(path)
            logger.warning(
                "PCIe IPC tune cache %s is not usable on every rank of this TP "
                "group (verdicts %s); moved to %s and re-tuning on every rank.",
                path,
                verdicts,
                dest,
            )
        barrier()
    if mixed and rank == 0:
        logger.info(
            "PCIe IPC all-reduce: mixed TP group (%s); tune cache %s.",
            ", ".join(i["name"] for i in identities),
            path,
        )
    if decision is not None and rank == 0:
        logger.info("%s", decision_line(decision, action, installed, path))
    return path, action, mixed


_PENDING_BUS_IDS: dict[tuple[int, str], list[str] | None] = {}


def finish(path: Path, rank: int, mixed: bool, barrier: Callable[[], None]) -> None:
    """Collective, after ``tune()`` (which saved on rank 0): make a mixed
    group's file loadable by every rank (and, with bus ids on, stamp them)."""
    bus_ids = _PENDING_BUS_IDS.pop((rank, str(path)), None)
    if rank == 0 and path.is_file() and (mixed or bus_ids is not None):
        stamp_metadata(path, wildcard=mixed, bus_ids=bus_ids)
    barrier()


# The tune file is keyed on what
# the all-reduce measures, not on the whole VllmConfig.
#
# The tuned choice depends only on the payloads (hidden width and extra widths,
# dtype, the capture-size batches) and on the group (world size, ranks). The
# software stack, the card model and the PCIe topology profile are checked by
# FlashInfer itself (``_metadata`` on load, the profile in every record key) and
# by the mixed-group naming above. Keying the directory on the whole VllmConfig
# hash gave every scheduler setting its own tune: chunk 2048 and chunk 4096 of
# one lane measured the same 13 shapes twice and kept two different noise draws
# (9 of 13 picks differed, 2026-11-29), so one decode ran slower than the other
# with nothing in the engine different but the tactics.
TUNE_KEY_VERSION = 1
TUNE_DIR = "pcie_ipc_allreduce"


def tune_key_fields(
    *,
    world_size: int,
    ranks: Sequence[int],
    hidden_dim: int,
    extra_widths: Sequence[int],
    dtype: Any,
    capture_sizes: Sequence[int],
) -> dict[str, Any]:
    """The fields the tune file is keyed on, normalised as ``setup`` uses them."""
    return {
        "v": TUNE_KEY_VERSION,
        "world_size": int(world_size),
        "ranks": [int(r) for r in ranks],
        "hidden_dim": int(hidden_dim),
        "extra_widths": [int(w) for w in extra_widths],
        "dtype": str(dtype),
        "batches": sorted({int(s) for s in capture_sizes if int(s) > 0}),
    }


def tune_key(**fields: Any) -> str:
    blob = json.dumps(tune_key_fields(**fields), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def tune_cache_path(root: Path, **fields: Any) -> Path:
    """``<root>/pcie_ipc_allreduce/<key>/pcie_ipc_allreduce_tp_<ranks>.json``.

    ``root`` is FlashInfer's autotune root, which already names the FlashInfer
    version and the arch. The directory is created."""
    ranks = "-".join(str(int(r)) for r in fields["ranks"])
    path = Path(root) / TUNE_DIR / tune_key(**fields)
    path.mkdir(parents=True, exist_ok=True)
    return path / f"pcie_ipc_allreduce_tp_{ranks}.json"


# A longer timed window per tactic.
#
# FlashInfer 0.7.2.post1 picks each shape's tactic by argmin over up to 48
# survivors, each timed ONCE: one CUDA-graph replay of TUNE_REPEAT (50)
# back-to-back launches, mean-reduced over the ranks (autotuner pure_profile,
# cuda_graph_profile_replays = 1). A decode all-reduce takes about 10-20 us, so a
# sample is a window of about 1 ms, and FlashInfer's tune() docstring says boost
# drift is larger than the differences it ranks unless clocks are pinned. Ours
# are not (3090 power is 220 W with no clock levers). Two tunes of identical
# shapes on one box picked different tactics for 9 of 13 entries. A window of
# 20 replays (1,000 launches) per tactic averages that jitter out. It is
# FlashInfer's documented knob, and the replay count is stored in each entry's
# provenance, so a file tuned with another count is re-measured once instead of
# being reused while tuning.
TUNE_PROFILE_REPLAYS = 20


def robust_tune_context(replays: int = TUNE_PROFILE_REPLAYS):
    """An outer ``autotune(False, cuda_graph_profile_replays=replays)``.

    It turns no tuning on and loads no file. The ``autotune(True)`` that
    ``PcieIpcAllReduceWorkspace.tune`` opens inherits the replay count. A
    FlashInfer without the parameter gets a no-op context (every rank alike)."""
    import contextlib
    import inspect

    try:
        from flashinfer.autotuner import autotune
    except ImportError:
        return contextlib.nullcontext()
    try:
        params = inspect.signature(autotune).parameters
    except (TypeError, ValueError):
        return contextlib.nullcontext()
    if "cuda_graph_profile_replays" not in params:
        return contextlib.nullcontext()
    return autotune(False, cuda_graph_profile_replays=int(replays))


# A pinned tactic table.
#
# The tuner is noisy by construction (eight fresh tunes of one lane on one box,
# 2026-11-29: 7 of 14 keys differed, the decode shapes 8 and 64 did not), and a
# longer timed window cannot settle near-ties without pinned clocks. So a lane
# ships its tactics: ``vllm/merlin/data/pcie_ipc_pinned_<lane>.json`` holds the
# majority tactic per shape across those tunes, tagged with the fingerprint the
# tunes carry (FlashInfer ``_metadata``, SM, world size, ranks, topology profile,
# hidden width, dtype, capture sizes).
#
# On a fresh install ``prepare`` seeds the tune file with the pinned table when
# the fingerprint matches EXACTLY, on every rank of the group; FlashInfer's own
# load then takes it (its metadata check, the profile in every record key and the
# per-rank load decision above all still apply) and ``tune()`` finds a complete
# cache and measures nothing. Any difference at all (a stack upgrade, another
# card model, another topology, other capture sizes) leaves the table unused and
# the group tunes as before. ``MERLIN_PCIE_IPC_TUNE=fresh`` sets the existing tune
# file aside and re-measures; the next boot at the default seeds the pinned table
# over whatever is there (the old file is kept once as ``.replaced``).
PINNED_ENV = "MERLIN_PCIE_IPC_TUNE"
MODE_PINNED = "pinned"
MODE_FRESH = "fresh"
MODES = (MODE_PINNED, MODE_FRESH)
PINNED_SCHEMA = 1
PINNED_GLOB = "pcie_ipc_pinned_*.json"
DATA_DIR = Path(__file__).resolve().parent / "data"
GENERATION_KEY = "_generation"
SUPERSEDED_SUFFIX = ".superseded"
REPLACED_SUFFIX = ".replaced"
_MAX_REASONS = 4


class PinRequest(NamedTuple):
    """What ``prepare`` needs to decide pinned vs tuned.

    ``fields`` is ``tune_key_fields(...)`` of this group; ``mode`` is the
    ``MERLIN_PCIE_IPC_TUNE`` value (``pinned`` or ``fresh``); ``topology`` returns
    FlashInfer's topology profile for the group (a collective, called on every
    rank alike, and only when the static fingerprint already matches);
    ``metadata`` returns this rank's FlashInfer ``_collect_metadata()`` (default:
    FlashInfer's own); ``tables`` overrides the shipped tables (tests); ``pack``
    is this rank's accepted tuning file (vllm/merlin/kernel_pins.py): its tables
    are tried first, and only when every rank accepted the same file."""

    fields: dict[str, Any]
    mode: str
    topology: Callable[[], str | None]
    metadata: Callable[[], dict[str, Any] | None] | None = None
    tables: Sequence[dict[str, Any]] | None = None
    pack: dict[str, Any] | None = None


class PinDecision(NamedTuple):
    mode: str
    table: dict[str, Any] | None  # the matching pinned table, or None (tune)
    reason: str

    @property
    def fresh(self) -> bool:
        return self.mode == MODE_FRESH


def _valid_table(t: Any) -> bool:
    if not isinstance(t, dict) or t.get("schema") != PINNED_SCHEMA:
        return False
    fp, tf = t.get("fingerprint"), t.get("tune_file")
    return (
        isinstance(t.get("lane"), str)
        and isinstance(fp, dict)
        and isinstance(fp.get("metadata"), dict)
        and isinstance(tf, dict)
        and isinstance(tf.get(METADATA_KEY), dict)
    )


def _valid_bus_id_list(val: Any) -> list[str] | None:
    if not isinstance(val, list) or not val:
        return None
    if not all(isinstance(x, str) and x for x in val):
        return None
    return list(val)


def _pinned_bus_ids(table: dict[str, Any]) -> list[str] | None:
    """Ordered PCI bus ids recorded on a pinned table, or None if absent/invalid."""
    if not isinstance(table, dict):
        return None
    fp = table.get("fingerprint")
    tf = table.get("tune_file")
    meta = tf.get(METADATA_KEY) if isinstance(tf, dict) else None
    found: list[list[str]] = []
    for raw in (
        fp.get("bus_ids") if isinstance(fp, dict) else None,
        fp.get(GROUP_BUS_IDS_KEY) if isinstance(fp, dict) else None,
        meta.get(GROUP_BUS_IDS_KEY) if isinstance(meta, dict) else None,
    ):
        if raw is None:
            continue
        parsed = _valid_bus_id_list(raw)
        if parsed is None:
            return None
        found.append(parsed)
    if not found:
        return None
    first = found[0]
    if any(other != first for other in found[1:]):
        return None
    return first


def load_pinned_tables(data_dir: Path | None = None) -> list[dict[str, Any]]:
    """The pinned tables shipped in ``vllm/merlin/data`` (unreadable or
    malformed ones are skipped with a warning: the lane then tunes)."""
    tables = []
    for f in sorted(Path(data_dir or DATA_DIR).glob(PINNED_GLOB)):
        try:
            t = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning("PCIe IPC pinned table %s is unreadable (%s); ignored.", f, e)
            continue
        if not _valid_table(t):
            logger.warning("PCIe IPC pinned table %s is malformed; ignored.", f)
            continue
        tables.append(t)
    return tables


def _live_metadata(pin: PinRequest) -> dict[str, Any] | None:
    try:
        if pin.metadata is not None:
            return pin.metadata()
        check = _flashinfer_metadata_check()
        return dict(check[0]()) if check is not None else None
    except Exception:  # noqa: BLE001 -- unknown stack: no pinned table
        return None


def fingerprint_mismatches(
    table: dict[str, Any],
    fields: dict[str, Any],
    identities: Sequence[dict[str, Any]],
    metadatas: Sequence[dict[str, Any] | None],
) -> list[str]:
    """Every way the group differs from the table's fingerprint, except the
    topology profile (resolved separately: it is a collective)."""
    fp = table["fingerprint"]
    out: list[str] = []

    def diff(name: str, pinned: Any, live: Any) -> None:
        if pinned != live:
            out.append(f"{name}: pinned={pinned!r} live={live!r}")

    diff("world_size", fp.get("world_size"), fields["world_size"])
    diff("ranks", list(fp.get("ranks", [])), list(fields["ranks"]))
    diff("hidden_dim", fp.get("hidden_dim"), fields["hidden_dim"])
    diff("extra_widths", list(fp.get("extra_widths", [])), list(fields["extra_widths"]))
    diff("dtype", fp.get("dtype"), fields["dtype"])
    diff("capture_sizes", list(fp.get("capture_sizes", [])), list(fields["batches"]))
    sms = sorted({i["cc"] for i in identities})
    diff("sm", fp.get("sm"), sms[0] if len(sms) == 1 else sms)
    pinned_meta = fp["metadata"]
    # every rank's card model (the identities of the existing mixed-group hook)
    names = sorted({i["name"] for i in identities})
    diff("gpu", pinned_meta.get("gpu"), names[0] if len(names) == 1 else names)
    # With the switch on, require the pinned
    # table to record the exact same ordered bus ids; off, live_bus_ids is None.
    live_bus_ids = group_bus_ids(identities)
    if live_bus_ids is not None:
        diff("bus_ids", _pinned_bus_ids(table), live_bus_ids)
    seen: set[str] = set()
    for meta in metadatas:
        key = json.dumps(meta, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        if meta is None:
            out.append("FlashInfer metadata unavailable on a rank")
            continue
        for k in sorted(set(pinned_meta) | set(meta)):
            if k == "gpu" and any(o.startswith("gpu:") for o in out):
                continue  # already reported from the identities
            diff(k, pinned_meta.get(k), meta.get(k))
    return out


def _summarise(reasons: Sequence[str]) -> str:
    shown = "; ".join(reasons[:_MAX_REASONS])
    more = len(reasons) - _MAX_REASONS
    return shown + (f"; +{more} more" if more > 0 else "")


def decide_pin(
    pin: PinRequest,
    identities: Sequence[dict[str, Any]],
    gather: Callable[[Any], list[Any]],
) -> PinDecision:
    """Collective: every rank returns the same decision.

    The facts each rank contributes are gathered first, so a rank whose
    environment differs cannot split the group into seeders and tuners."""
    if pin.mode not in MODES:
        raise ValueError(f"{PINNED_ENV} must be one of {MODES}, got {pin.mode!r}")
    fact = {"mode": pin.mode, "meta": _live_metadata(pin)}
    if pin.pack is not None:
        fact["pack"] = pin.pack["sha256"]
    facts = gather(fact)
    mode = MODE_FRESH if any(f["mode"] == MODE_FRESH for f in facts) else MODE_PINNED
    if mode == MODE_FRESH:
        return PinDecision(
            mode,
            None,
            f"{PINNED_ENV}=fresh: pinned table skipped, tune file set aside",
        )
    tables = list(pin.tables) if pin.tables is not None else load_pinned_tables()
    if pin.pack and all(f.get("pack") == pin.pack["sha256"] for f in facts):
        tables = [t for t in pin.pack["tactics"] if _valid_table(t)] + tables
    if not tables:
        return PinDecision(mode, None, "no pinned table shipped")
    metas = [f["meta"] for f in facts]
    scored = [
        (fingerprint_mismatches(t, pin.fields, identities, metas), t) for t in tables
    ]
    matching = [t for m, t in scored if not m]
    if not matching:
        mism, table = min(scored, key=lambda x: len(x[0]))
        return PinDecision(
            mode,
            None,
            f"fingerprint mismatch with {table['lane']}: {_summarise(mism)}",
        )
    table = matching[0]
    try:
        local_topology = pin.topology()
    except Exception:  # noqa: BLE001 -- unknown topology: no pinned table
        local_topology = None
    profiles = set(gather(local_topology))
    want = table["fingerprint"].get("topology")
    if profiles != {want}:
        live = sorted(profiles, key=str)
        live_str = live[0] if len(live) == 1 else live
        return PinDecision(
            mode,
            None,
            f"fingerprint mismatch with {table['lane']}: "
            f"topology: pinned={want!r} live={live_str!r}",
        )
    return PinDecision(mode, table, "fingerprint matched")


def _without_generation(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    return {k: v for k, v in data.items() if k != GENERATION_KEY}


def install_pinned(
    path: Path, table: dict[str, Any], bus_ids: Sequence[str] | None = None
) -> str:
    """Make ``path`` hold the pinned tune file, atomically; ``"unchanged"`` when
    it already does (FlashInfer's per-save ``_generation`` nonce is ignored).
    A file that differs is kept once as ``<name>.replaced``. Rank 0 only.
    With ``bus_ids`` (MERLIN_PCIE_IPC_TUNE_BUS_IDS=1), seeds and stamps only
    when the pinned table records the same ordered bus ids; otherwise returns
    ``"skipped"`` without modifying ``path``."""
    want = table["tune_file"]
    if bus_ids is not None:
        expected = list(bus_ids)
        if _pinned_bus_ids(table) != expected:
            return "skipped"
        if isinstance(want, dict) and isinstance(want.get(METADATA_KEY), dict):
            want = {**want, METADATA_KEY: {**want[METADATA_KEY], GROUP_BUS_IDS_KEY: expected}}
    try:
        with open(path, encoding="utf-8") as f:
            have = json.load(f)
    except (OSError, ValueError):
        have = None
    if _without_generation(have) == want:
        return "unchanged"
    set_aside(path, REPLACED_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(want, f, indent=2)
    os.replace(tmp, path)
    return "installed"


def decision_line(decision: PinDecision, action: str, installed: str, path: Path) -> str:
    """The one INFO line: pinned or tuned, and why."""
    table = decision.table
    if table is not None:
        shapes = sum(1 for k in table["tune_file"] if not k.startswith("_"))
        if action == LOAD:
            return (
                f"PCIe IPC all-reduce tactics: pinned ({table['lane']}, {shapes} "
                f"shapes; {decision.reason}; tune file {installed}: {path})"
            )
        return (
            f"PCIe IPC all-reduce tactics: tuned (the pinned table of {table['lane']} "
            f"matched the fingerprint but FlashInfer would not load it from {path}; "
            "measuring now)"
        )
    state = {
        LOAD: "reusing the existing tune file",
        TUNE: "no tune file, measuring now",
        DISCARD: "tune file unusable on some rank, measuring now",
    }.get(action, action)
    return f"PCIe IPC all-reduce tactics: tuned ({decision.reason}; {state}: {path})"
