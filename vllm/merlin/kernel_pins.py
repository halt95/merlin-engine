# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Pinned kernel tuning: a fresh install starts from recorded choices.

Two choices are made by timing on the user's machine, so two installs of the
same code end up with different kernels: Inductor's block size and warp count
per generated kernel (``*.best_config``), and FlashInfer's PCIe IPC all-reduce
tactics. A tuning file records both from one compile:

- ``inductor``: ``<2 chars>/<key>.best_config`` -> the record. Inductor's key
  hashes the generated kernel source and torch's own source, and the record
  carries a hash of the candidate list, so a record can only be taken by exactly
  the kernel it was measured for. A kernel without a record is tuned as usual,
  and ``report()`` says so after warm-up.
- ``tactics``: tables in the format of ``pcie_ipc_tune_cache``, which checks
  their fingerprint across the TP group.

``MERLIN_KERNEL_PINS=1`` (strict 0/1, default off) with
``MERLIN_KERNEL_PINS_FILE=<path>`` places the records in Inductor's cache dir
before anything compiles. The file's digest is then part of the compile key, so
a pinned compile never shares a directory with an unpinned one. The whole file
is refused, with one warning and normal tuning, when it is unreadable, altered,
or from another GPU model or architecture, torch, CUDA, Triton or engine version.

    python -m vllm.merlin.kernel_pins capture --cache-root DIR --profile ID --out FILE
    python -m vllm.merlin.kernel_pins verify --cache-root DIR --file FILE

Recording the file again on a final head (engine code that changes a generated
kernel changes its key, so the old record no longer applies to it):

1. Install the final head with ``release/install-env.sh``, as a user does. The
   recorded engine version must equal the installed one; an install built
   without ``VLLM_VERSION_OVERRIDE`` carries the commit in its version and the
   file is refused on any other commit.
2. Boot the row several times (five), each with its own empty
   ``VLLM_CACHE_ROOT`` and ``KERNEL_PINS=0``, and measure one-request and
   8-request decode in each.
3. Take the fastest compile and, on that GPU, run ``capture`` on its cache root
   with ``--profile <row> --out vllm/merlin/data/kernel_pins_<row>.json``. If it
   refuses with "two choices" (two cards tuned one kernel differently), take the
   next fastest.
4. Boot from another empty cache root with ``KERNEL_PINS=1``. After warm-up the
   log must read "Kernel pins: every tuned kernel has its recorded entry", and
   ``verify`` on that cache root must count only ``same``.
5. Commit the file. It is not part of the portable compile key. Any later engine
   change needs step 4 again, and steps 2 to 4 if the log line names a kernel.
"""

from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_NAME = "MERLIN_KERNEL_PINS"
FILE_ENV = "MERLIN_KERNEL_PINS_FILE"
SCHEMA = 1
SUFFIX = ".best_config"
_REL = re.compile(r"[A-Za-z0-9]{2}/[A-Za-z0-9]+\.best_config")
# Fields of a record that are not a choice.
_NOT_A_CHOICE = ("time_taken_ms", "triton_cache_hash")
# The Inductor cache dirs this process placed records in, for report().
_seeded: set[str] = set()


def _file() -> str:
    """The tuning file of this process, "" when the switch is off or unset."""
    import vllm.envs as envs

    return envs.MERLIN_KERNEL_PINS_FILE if envs.MERLIN_KERNEL_PINS else ""


def file_digest() -> str:
    """Compile factor while the switch is on: the file's bytes, or "none"."""
    try:
        return hashlib.sha256(Path(_file()).read_bytes()).hexdigest()
    except OSError:
        return "none"


def live_fingerprint() -> dict[str, Any]:
    import torch
    import triton
    from torch._inductor.codecache import torch_key
    from torch.utils._triton import triton_hash_with_backend

    import vllm

    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "gpu": gpu.name,
        "arch": f"{gpu.major}.{gpu.minor}",
        "sms": gpu.multi_processor_count,
        "torch": torch.__version__,
        "torch_source": torch_key().hex(),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "triton_source": triton_hash_with_backend(),
        "engine": vllm.__version__,
    }


def _body_digest(pack: dict[str, Any]) -> str:
    body = {k: v for k, v in pack.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def load(path: Path, live: dict[str, Any]) -> dict[str, Any]:
    """The checked tuning file; ValueError / OSError says why it is refused."""
    pack = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(pack, dict) or pack.get("schema") != SCHEMA:
        raise ValueError("unknown format")
    if pack.get("sha256") != _body_digest(pack):
        raise ValueError("checksum mismatch")
    saved = pack.get("fingerprint")
    if saved != live:
        saved = saved if isinstance(saved, dict) else {}
        diffs = [
            f"{k}: file={saved.get(k)!r} here={live.get(k)!r}"
            for k in sorted(set(saved) | set(live))
            if saved.get(k) != live.get(k)
        ]
        raise ValueError("; ".join(diffs))
    records = pack.get("inductor")
    if not isinstance(records, dict) or not isinstance(pack.get("tactics"), list):
        raise ValueError("missing records")
    for rel, record in records.items():
        if not _REL.fullmatch(rel) or not isinstance(record, dict):
            raise ValueError(f"invalid record {rel!r}")
    return pack


@functools.cache
def _load_once(path: str) -> dict[str, Any] | None:
    try:
        if not path:
            raise ValueError(f"{FILE_ENV} is not set")
        pack = load(Path(path), live_fingerprint())
    except Exception as e:  # noqa: BLE001 - never a reason not to start
        logger.warning(
            "Kernel pins: tuning file %s refused, kernels are tuned here: %s", path, e
        )
        return None
    logger.info(
        "Kernel pins: using %s (profile %s, %d kernels, %d all-reduce tables)",
        path, pack.get("profile"), len(pack["inductor"]), len(pack["tactics"]),
    )
    return pack


def active() -> dict[str, Any] | None:
    import vllm.envs as envs

    return _load_once(_file()) if envs.MERLIN_KERNEL_PINS else None


def _choice(record: Any) -> Any:
    if not isinstance(record, dict):
        return None
    return {k: v for k, v in record.items() if k not in _NOT_A_CHOICE}


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def seed(inductor_cache: str) -> None:
    """Place the records in ``inductor_cache``. A record already there stays:
    it is the one this directory's kernels run with."""
    pack = active()
    if pack is None:
        return
    _seeded.add(inductor_cache)
    placed = differ = 0
    for rel, record in pack["inductor"].items():
        path = Path(inductor_cache) / rel
        if path.exists():
            differ += _choice(_read(path)) != _choice(record)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as f:
            json.dump(record, f)
        os.replace(f.name, path)
        placed += 1
    logger.info(
        "Kernel pins: %d records placed, %d already in %s (%d with another choice)",
        placed, len(pack["inductor"]) - placed, inductor_cache, differ,
    )


def report() -> None:
    """After warm-up: say whether every kernel tuned in this process's cache
    dirs runs its recorded entry. A kernel Inductor first tunes later, while
    serving, is not seen. Never raises."""
    pack = active()
    if pack is None:
        return
    want = pack["inductor"]
    tuned: set[str] = set()
    unrecorded: set[str] = set()
    other: set[str] = set()
    for cache in _seeded:
        for path in Path(cache).glob(f"**/*{SUFFIX}"):
            rel = f"{path.parent.name}/{path.name}"
            tuned.add(rel)
            if rel not in want:
                unrecorded.add(rel)
            elif _choice(_read(path)) != _choice(want[rel]):
                other.add(rel)
    if not tuned:
        logger.warning(
            "Kernel pins: no tuned kernel found in this process's Inductor cache,"
            " the tuning file cannot be checked"
        )
    elif unrecorded or other:
        logger.warning(
            "Kernel pins: %d of %d tuned kernels have no recorded entry and %d run"
            " another choice than recorded. They were tuned on this machine, so"
            " this install can differ from others (first: %s)",
            len(unrecorded), len(tuned), len(other), min(unrecorded | other),
        )
    else:
        logger.info(
            "Kernel pins: every tuned kernel has its recorded entry (%d)", len(tuned)
        )


# --- capture / verify --------------------------------------------------------


def read_records(cache_root: Path) -> dict[str, Any]:
    """Every tuned record of the AOT compiles under ``cache_root``."""
    out: dict[str, Any] = {}
    aot = cache_root / "torch_compile_cache" / "torch_aot_compile"
    for path in sorted(aot.glob(f"*/inductor_cache/**/*{SUFFIX}")):
        rel = f"{path.parent.name}/{path.name}"
        record = json.loads(path.read_text(encoding="utf-8"))
        if rel in out and _choice(out[rel]) != _choice(record):
            raise ValueError(f"{rel} has two choices under {cache_root}")
        out[rel] = record
    return out


def read_tactics(cache_root: Path, profile: str, arch: str) -> list[dict[str, Any]]:
    """The all-reduce tune files as pinned tables. The group's fields are read
    back from the records and checked against the directory key."""
    from vllm.merlin import pcie_ipc_tune_cache as tc

    tables = []
    for path in sorted(cache_root.glob(f"**/{tc.TUNE_DIR}/*/pcie_ipc_allreduce_tp_*.json")):
        saved = tc._without_generation(json.loads(path.read_text(encoding="utf-8")))
        keys = [ast.literal_eval(k) for k in saved if not k.startswith("_")]
        if not keys:
            raise ValueError(f"{path} has no tactics")
        shapes = [k[2][0] for k in keys]
        widths = sorted({w for _, w in shapes}, reverse=True)
        contexts = {(k[3][1], k[3][2], k[3][5]) for k in keys}
        if len(contexts) != 1:
            raise ValueError(f"{path} mixes groups: {sorted(contexts)}")
        world_size, topology, dtype = contexts.pop()
        fields = dict(
            world_size=world_size,
            ranks=[int(r) for r in path.stem.rsplit("_", 1)[1].split("-")],
            hidden_dim=widths[0],
            extra_widths=widths[1:],
            dtype=dtype,
            capture_sizes=sorted({b for b, _ in shapes}),
        )
        if tc.tune_key(**fields) != path.parent.name:
            raise ValueError(f"{path}: the records do not reproduce its key")
        tables.append({
            "schema": tc.PINNED_SCHEMA,
            "lane": profile,
            "fingerprint": {
                "metadata": saved[tc.METADATA_KEY],
                "sm": arch,
                "topology": topology,
                **fields,
            },
            "tune_file": saved,
        })
    return tables


def build(cache_root: Path, profile: str, live: dict[str, Any]) -> dict[str, Any]:
    pack: dict[str, Any] = {
        "schema": SCHEMA,
        "profile": profile,
        "fingerprint": live,
        "inductor": read_records(cache_root),
        "tactics": read_tactics(cache_root, profile, live["arch"]),
    }
    if not pack["inductor"]:
        raise ValueError(f"no tuned kernels under {cache_root}")
    pack["sha256"] = _body_digest(pack)
    return pack


def compare(cache_root: Path, pack: dict[str, Any]) -> dict[str, int]:
    """How a compile's records relate to the file: a pinned install has only
    ``same``."""
    have, want = read_records(cache_root), pack["inductor"]
    same = sum(_choice(have.get(k)) == _choice(v) for k, v in want.items())
    missing = len(want.keys() - have.keys())
    return {
        "same": same,
        "different": len(want) - missing - same,
        "missing": missing,
        "own": len(have.keys() - want.keys()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Record or check pinned kernel tuning")
    sub = parser.add_subparsers(dest="action", required=True)
    cap = sub.add_parser("capture", help="needs the GPU the caches were tuned on")
    cap.add_argument("--profile", required=True)
    cap.add_argument("--out", type=Path, required=True)
    ver = sub.add_parser("verify", help="exit 1 unless every kernel runs its pin")
    ver.add_argument("--file", type=Path, required=True)
    for p in (cap, ver):
        p.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "capture":
        pack = build(args.cache_root, args.profile, live_fingerprint())
        args.out.write_text(json.dumps(pack, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{args.out}: {len(pack['inductor'])} kernels, {len(pack['tactics'])} tables")
        return 0
    counts = compare(args.cache_root, json.loads(args.file.read_text(encoding="utf-8")))
    print(json.dumps(counts))
    return int(any(v for k, v in counts.items() if k != "same"))


if __name__ == "__main__":
    raise SystemExit(main())
