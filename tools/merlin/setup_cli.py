# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The logic behind ``./setup.sh``: host checks, a few questions, the download plan, install, checkpoint, start.

    setup.sh [--yes] [--model M] [--models-dir D] [--host H] [--api-key K] [--port P] [--tp N] [--instances N]
             [--ple fp8|int6|bf16] [--kv-ram-cache SIZE] [--swarm | --no-swarm]
             [--kv-disk-cache SIZE --kv-disk-dir PATH [--kv-disk-persist on|off] [--kv-disk-mode rw|ro] [--kv-disk-write-budget SIZE]
              [--kv-disk-write-rate-max SIZE/s] [--kv-disk-cache-prune] [--kv-disk-probe] [--kv-disk-assume-nvme]]
             [--spec mtp|dflash2] [--engram fp8|bf16]
             [--ui | --no-ui] [--from-source] [--no-start] [--no-prebuild] [--dry-run] [--reconfigure] [--rehash] [--simulate SPEC]
    merlin pull <model> [--models-dir D] [--ple fp8|int6|bf16] [--spec mtp|dflash2] [--yes] [--dry-run] [--rehash]
                                                           (download + verify only; no GPU needed)

Answers live in ``.merlin/setup.json`` per model (a re-run asks nothing), the API key in ``.merlin/api-key`` (0600),
the install record in ``.merlin/state.json`` (wheel sha + lock hash + commit: a matching venv is reused), and a
verified checkpoint carries ``.merlin-verified.json`` (model, file list, sizes and mtimes: the full re-hash runs when
anything in that list changed, or with ``--rehash``). Standard library only; ``setup.sh`` runs it on the repo-local
Python 3.13 and the venv's ``hf`` does the (resumable) checkpoint download.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import ipaddress
import json
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fi_prebuild as FP  # noqa: E402
import hy41_lane as H41
import hy4_setup as H  # noqa: E402
import kv_disk as KD  # noqa: E402
import launch as L  # noqa: E402
import muse_setup as MS  # noqa: E402
import nemochonk_setup as NCS  # noqa: E402
import ple_pack as PP  # noqa: E402
import ple_store as PS  # noqa: E402
import preflight as pf  # noqa: E402
import registry as R  # noqa: E402
import serve_cli as S  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# The release dependency lock install-env.sh installs (release/install-env.sh REQ).
RELEASE_LOCK = "requirements-0.35.lock"
# Checkpoints the launcher serves that setup cannot install or verify yet: no checkpoint.sha256 in the engine (it is written
# when the checkpoint is staged for publication). `merlin serve <name> <dir>` still serves a local copy. None in this release.
SETUP_WITHHELD: dict[str, str] = {}
# The Qwen4-35B-A3B pack is installable like every other checkpoint: its two checksum lists ship (checkpoint.sha256 for the
# FP8 PLE default, checkpoint-bf16ple.sha256 for the BF16 opt-in), and release/download-sizes.json carries one entry per
# pack. A pack whose revision is not yet pinned (pending_publication) installs from a
# local copy only (--models-dir) and never downloads from a moving main; the copy is verified against its list.
# flash-next, swift1.5, swift1.5-huihui, 27b, 27b-thinkingcap, nemotron-super-vl, ornith1.5, inkling2-mini, qwen4-35b-a3b,
# qwen4-35b-a3b-abliterated (a clone of the Qwen4 pack, huihui-ai's model on the rotated W4A16 recipe; its Hub revision is pinned in release/download-sizes.json since the 2026-12-16 upload)
MODELS = [m for m in L.CHECKPOINTS if m not in SETUP_WITHHELD]
# The models setup offers: MODELS, then Hy4 Flash, which launch.py serves by its row
# (hy4_setup.py: its own row choice, host checks and verified pack download; merlin
# serve, doctor, verify and pull take it by name through serve_cli.CHECKPOINTS)
# The Qwen 4 pack is listed last (after Hy4 Flash) so the menu numbers of the shipped lanes stay as they were.
MENU_LAST = ("qwen4-35b-a3b", "qwen4-35b-a3b-abliterated", "qwen4-35b-a3b-thinkingcap")
CHOICES = [m for m in MODELS if m not in MENU_LAST] + [H.MODEL] + [m for m in MODELS if m in MENU_LAST]
CHOICES.append(NCS.MODEL)  # NemoChonk (nemochonk_setup.py): Mistral AI's checkpoint, last so every other menu number stays
CHOICES.append(MS.MODEL)  # Muse Glimmer (muse_setup.py), after it for the same reason
CHOICES.append(H41.CHECKPOINT)  # Hy4.1 Flash, last so every other menu number stays
LANES = {NCS.MODEL: NCS, MS.MODEL: MS}  # models whose questions, checks and downloads are their own module's
FAMILY = {k: v[0] for k, v in L.CHECKPOINTS.items()}
RECIPE = {k: v[1] for k, v in L.CHECKPOINTS.items()}
FAMILY_DIR = {k: Path(v[1]).name for k, v in L.CHECKPOINTS.items()}
# The model menu's titles: the model, its maker or fine-tuner and the cards it needs, in one short line
# (TITLE_MAX; the Hy4 Flash and NemoChonk titles too). PLE options, tested / untested rows and licence detail are in
# each model's README; the licence consent prompt is unchanged.
TITLE_MAX = 70
TITLE = {
    "flash-next": "Qwen3.8 Flash-Next W4A16 (the reference recipe)",
    "swift1.5": "Swift 1.5 Flash-Next W4A16 (UkisAI fine-tune)",
    "swift1.5-huihui": "Swift 1.5 Huihui Flash-Next W4A16 (abliterated)",
    "27b": "Qwen3.8 27B W4A16 (dense; 1, 2 or 4 cards)",
    "27b-thinkingcap": "ThinkingCap Qwen3.8 27B W4A16 (BottleCap AI; 1, 2 or 4 cards)",
    "nemotron-super-vl": "Nemotron 3.5 Super VL 120B-A12B W4A16 (4 cards)",
    "ornith1.5": "Ornith 1.5 122B-A10B W4A16 (4 x 24 GB; with or without P2P)",
    "inkling2-mini": "Inkling 2 Mini NVFP4/MXFP8 (Thinking Machines; 1, 2 or 4 cards)",
    "qwen4-35b-a3b": "Qwen4-35B-A3B W4A16 (official Qwen 4 MoE; 1 to 8 cards)",
    "qwen4-35b-a3b-abliterated": "Qwen4-35B-A3B abliterated W4A16 (huihui-ai; 1 to 8 cards)",
    "qwen4-35b-a3b-thinkingcap": "ThinkingCap Qwen4-35B-A3B W4A16 (BottleCap AI; 1 to 8 cards)",
}
WHEEL_RELEASE_URL = "https://github.com/halt95/merlin-engine/releases/download/merlin-v{version}/{wheel}"
SETUP_JSON = "setup.json"
STATE_JSON = "state.json"
SETUP_LOCK = "setup.lock"  # held for the whole engine install
KEY_FILE = "api-key"
VERIFIED_MARKER = L.VERIFIED_MARKER
MIN_GCC = 13  # a source build (--from-source): the native CUDA ops are C++20 (release/install-env.sh)
# The release wheel compiles nothing at install; serving JIT-compiles FlashInfer modules (nvcc with the host compiler,
# C++17 / C++20) and Triton's C launcher, which need GCC 11 or newer. 11 and 12 are a warning: untested.
MIN_GCC_WHEEL = 11
GCC_CANDIDATES = ("14", "13", "15")  # gcc-N / g++-N looked up on PATH when cc is older than MIN_GCC
# The release wheel's native libraries need at most GLIBC_2.34 (release/wheel.py's ELF audit); the dependency lock alone
# resolves on 2.31 (llguidance ships manylinux_2_31 only), the floor a --from-source build has.
MIN_GLIBC = pf.MIN_GLIBC  # doctor uses the same floors
MIN_GLIBC_SOURCE = pf.MIN_GLIBC_SOURCE
RAM_OTHER_WARN_GIB = 32.0  # 27B / Super VL / Ornith: no measured host-RAM floor; below this the load is unproven
APT = "sudo apt install"
NOP2P_TP1_WHY = ("P2P is off among these cards: the measured best aggregate without P2P is one single-card server per card "
                 "(measured on 4 x CMP 170HX: TP1 x 4 = 873 tok/s, TP2 x 2 = 523, TP4 = 371), so setup recommends "
                 "--tp 1 --instances {n}; `merlin serve` alone would start one TP1 server on GPU {g}. Each single-card "
                 "server takes images up to 4 MP (the multi-card layouts take 8 MP)")
INK_NOP2P_WHY = ("P2P is off among these {n} cards and Inkling 2 Mini's two- and four-card rows need it, so `merlin serve` "
                 "runs its one-card row on GPU {g}; one server per card (`--tp 1 --instances {n}`) is not measured for this model")


@dataclass(frozen=True)
class PleTable:
    """One of Flash-Next's PLE ("n-gram") embedding tables, held in host RAM (one copy per server)."""
    key: str  # the saved answer (setup.json ple_table); --ple fp8|int6|bf16 picks it
    dtype: str  # text_config.ple_embedding_dtype of a checkpoint carrying it
    gib: float  # the table alone in host RAM
    title: str


# FP8 is the default PLE table and nothing is asked; INT6 g32 is an opt-in flag (--ple int6), refused (int6_reason)
# unless the engine has its loader (ple_formats.py, booted by launch.py as PLE_OPT_IN_TABLES, not a test table) and
# the family's INT6 PLE pack is recorded (release/download-sizes.json ple_packs.int6 +
# models/flash-next/ple-int6-pack.sha256). There is no second checkpoint per model: setup lays the one pack over the
# user's verified FP8 checkpoint (ple_pack.py). No INT4. INT6 g32 is the route for
# smaller hosts. Where the table lives is separate: --ple-store ram|disk, asked after the Models folder.
PLE_TABLES = {
    "fp8": PleTable("fp8", "float8_e4m3fn", pf.FN_PLE_TABLE_GIB, "FP8 (the shipped table)"),
    "int6": PleTable("int6", "int6_g32", 38.74, "INT6 g32 (same quality and speed as FP8 in a side-by-side comparison)"),
    # Qwen 4's size (--ple bf16, served with PLE_TABLE=bf16): Qwen4-35B-A3B's BF16 table is twice its 19.07 GiB FP8 one.
    # Flash-Next's own BF16 table is 95.37 GiB: table_gib()
    "bf16": PleTable("bf16", "bfloat16", 38.14, "BF16 (the Qwen 4 BF16 PLE pack)"),
}
PLE_DEFAULT = "fp8"
# The members whose checksum lists carry the ten model-plefp8-* shards the pack replaces, byte for byte (the same sha256
# in each list; int6_reason re-checks it).
PLE_INT6_MODELS = ("flash-next", "swift1.5")
# Members whose FP8 PLE shards are the pack's but whose INT6 boot failed a quality gate: refused with the reason (Huihui's
# INT6 MTP acceptance was 3.253 against FP8's 3.399 on the qualification run, past the -0.10 bar; the pack is unchanged).
# One table, shared with the launcher, which refuses the same checkpoints.
PLE_INT6_UNQUALIFIED = L.PLE_INT6_UNQUALIFIED
PLE_BF16_MODELS = L.PLE_BF16_MODELS  # --ple bf16 lays the family's BF16 PLE pack over them
# The KV RAM cache = the KV host tier: off unless --kv-ram-cache SIZE, host RAM per server, which merlin serve splits
# evenly over the server's ranks (TP x PP) into this engine knob (GiB per rank). Setup never exports the knob itself.
KV_TIER_ENV = L.FN_KV_HOST_TIER
# The drafter: MTP by default; --spec dflash2 (or the one Drafter question, asked only on
# Flash-Next rows with a qualified DFlash2 geometry) downloads incoai's DFlash2 drafter and serves with it.
SPEC_DEFAULT = "mtp"


def dflash2_titles(row: dict[str, Any]) -> dict[str, str]:
    """The two answers of the Drafter question with the figures of the row this layout starts."""
    mtp, df2 = S.dflash2_fits(row)
    bigger = "bigger pool: " if row["capacity"]["pool_tokens"] > row["serve"]["dflash2"]["pool_tokens"] else ""
    speed = "1 stream +3 to +10 %, 8 agents -3 to -4 % vs MTP" if S.dflash2_measured(row) else "untested here, speed against MTP not measured"
    return {"mtp": f"MTP (recommended): {bigger}{mtp[0]}x131K or {mtp[1]}x262K",
            "dflash2": f"DFlash2: {speed}, {df2[0]}x131K or {df2[1]}x262K; downloads the drafter"}


# Qwen4-35B-A3B: the drafter's two tested 3090 rows, measured on both in the 3.0.3.0 bench
# (benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md). Both carry
# serve.default_spec = dflash2: it is the recommended choice there.
DFLASH2_TITLES_QWEN4 = {"mtp": "MTP: the K=3 head drafter (--spec mtp)",
                        "dflash2": "DFlash2 (recommended): RadixArk's block-8 drafter (K=7), the default on these rows, measured on both rows (one stream at 4K: +25.8 % on two RTX 3090, +25.1 % on four, over MTP); downloads the 754 MiB drafter"}


class SetupError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------
def gib(n: int | float | None) -> str:
    if n is None:
        return "size unknown"
    if n < 1 << 20:
        return f"{n / 1024:.0f} KiB"
    if n < 1 << 30:
        return f"{n / (1 << 20):.0f} MiB"
    return f"{n / (1 << 30):.1f} GiB"


WIDTH = 100  # the output width (a terminal narrower than this wraps at its own width)


def wrap(text: str, width: int, first: str = "", rest: str | None = None) -> list[str]:
    """``text`` wrapped to ``width`` after the prefix ``first``; continuation lines start with ``rest`` (default:
    spaces as wide as ``first``). Words never break, so URLs, paths and profile names stay whole; each line of a
    multi-line text keeps its own leading spaces under the hanging indent. ``width`` 0: no wrapping."""
    rest = " " * len(first) if rest is None else rest
    out: list[str] = []
    for i, line in enumerate(text.split("\n")):
        body = line.lstrip(" ")
        own = line[: len(line) - len(body)]
        lead, sub = (first, rest) if i == 0 else (rest + own, rest + own + ("  " if own else ""))
        if width <= 0:
            out.append((lead + body).rstrip())
            continue
        out += textwrap.wrap(body, max(width, len(lead) + 20), initial_indent=lead, subsequent_indent=sub,
                             break_long_words=False, break_on_hyphens=False) or [lead.rstrip()]
    return out


def shell_wrap(words: list[str], width: int, indent: str = "  ", cont: str = "      ") -> list[str]:
    """A shell command over several lines joined by `` \\`` continuations when it is wider than ``width``; a
    ``-flag`` stays with its value and no word is split (pasted back, it is the same command)."""
    units: list[str] = []
    for w in words:
        if units and units[-1].startswith("-") and " " not in units[-1] and not w.startswith("-"):
            units[-1] += " " + w
        else:
            units.append(w)
    lines, cur = [], ""
    for u in units:
        if cur and len(cur) + 1 + len(u) + 2 > width:
            lines.append(cur + " \\")
            cur = cont + u
        else:
            cur = (cur + " " + u) if cur else indent + u
    return lines + [cur]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def release_version(repo: Path = REPO) -> str:
    """The release the banner and the wheel download name (GitHub release tag ``merlin-v<version>``).

    ``MERLIN_RELEASE_VERSION`` overrides. Otherwise the release carried by the wheel this checkout accepts
    (``vllm-0.35.0+merlin<release>.<commit>``, release/merlin-wheel.sha256): the tag must be the one the wheel was
    uploaded to, and a changelog heading ("## Unreleased (3.0.3.0)" until the cut renames it) can lag behind it.
    A wheel name without a release (the old ``merlin.<commit>`` form) or no record falls back to the release line
    of docs/CHANGELOG.md (``## Merlin <version>``)."""
    env = os.environ.get("MERLIN_RELEASE_VERSION")
    if env:
        return env
    try:
        m = re.search(r"\+merlin(\d+(?:\.\d+){2,3})\.[0-9a-f]{10}-", wheel_record(repo)[1])
    except (OSError, SetupError):
        m = None
    if m:
        return m[1]
    for line in (repo / "docs" / "CHANGELOG.md").read_text(encoding="utf-8").splitlines():
        # Three or four parts (3.0.2, 3.0.2.1); a longer or dotted tail is no release line.
        m = re.match(r"^## Merlin (\d+(?:\.\d+){2,3})(?![\d.])", line)
        if m:
            return m[1]
    raise SetupError("docs/CHANGELOG.md names no `## Merlin <version>` release; set MERLIN_RELEASE_VERSION")


def wheel_record(repo: Path = REPO) -> tuple[str, str]:
    """(sha256, filename) from release/merlin-wheel.sha256."""
    text = (repo / "release" / "merlin-wheel.sha256").read_text(encoding="utf-8")
    m = re.search(r"(?m)^([0-9a-f]{64})\s+\*?(\S+\.whl)\s*$", text)
    if not m:
        raise SetupError("release/merlin-wheel.sha256 names no wheel")
    return m[1], m[2]


def wheel_urls(repo: Path = REPO) -> list[str]:
    """The release asset's URL and the forms GitHub may give a name with ``+`` (``%2B`` encoded, or ``.`` after an
    upload rename); MERLIN_WHEEL_URL replaces the first. The sha256 check applies to whichever answers."""
    _, wheel = wheel_record(repo)
    url = os.environ.get("MERLIN_WHEEL_URL") or WHEEL_RELEASE_URL.format(version=release_version(repo), wheel=wheel)
    base, _, name = url.rpartition("/")
    out = [url]
    for alt in (name.replace("+", "%2B"), name.replace("+", ".")):
        if alt != name and f"{base}/{alt}" not in out:
            out.append(f"{base}/{alt}")
    return out


def lock_hash(repo: Path = REPO) -> str:
    return sha256_file(repo / "release" / RELEASE_LOCK)


def sizes_table(repo: Path = REPO) -> dict[str, Any]:
    return json.loads((repo / "release" / "download-sizes.json").read_text(encoding="utf-8"))


def fn_family(model: str | None) -> bool:
    return bool(model) and FAMILY.get(model) == "flash-next"


def tier_family(model: str | None) -> bool:
    """The models --kv-ram-cache applies to: the Flash-Next family, the 27B and Ornith 1.5 (the last two
    untested until their qualification runs)."""
    return bool(model) and FAMILY.get(model) in S.KV_TIER_FAMILIES


def yarn_family(model: str | None) -> bool:
    """The models the setup context menu (native 262K, YaRN x1.5 / x2 / x4 sizes) describes: the swarm families except Inkling 2
    Mini and Muse Glimmer, which serve 1M natively and take --context rather than a YaRN menu."""
    return swarm_family(model) and model != NCS.MODEL and FAMILY.get(model) not in ("inkling2-mini", "muse-glimmer")


def swarm_family(model: str | None) -> bool:
    """The models --swarm applies to: the families that carry a swarm cap: Flash-Next, the 27B, Hy4 Flash and Inkling 2 Mini (whose
    TP2 / TP4 3090 caps are tested, accepted and experimental; every other Inkling row refuses --swarm while its cap is provisional)."""
    return model == NCS.MODEL or H41.is_hy4(model) or (bool(model) and FAMILY.get(model) in S.SWARM_FAMILIES)


def is_variant(ple: str | None) -> bool:
    """The INT6 table, the one PLE choice that is an overlay on every model that has it (overlay_kind: BF16 is one on
    Flash-Next only)."""
    return ple == "int6"


def overlay_kind(model: str | None, ple: str | None) -> str | None:
    """The PLE pack (ple_pack.PACKS key) ``--ple`` lays over ``model``'s FP8 checkpoint: "int6", or "bf16" on the
    Flash-Next / Swift1.5 checkpoints; None for FP8 and for a Qwen 4 BF16 pack, which is a
    separate pack with its own checksum list."""
    if not fn_family(model):
        return None
    return "int6" if is_variant(ple) else "bf16" if ple == "bf16" and model in PLE_BF16_MODELS else None


def marker_kind(marker: dict[str, Any] | None) -> str:
    """The PLE pack an overlay's marker names ("int6" when it names none or one this release does not know)."""
    k = (marker or {}).get("ple")
    return k if k in PP.PACKS else PP.PACK_KEY


def overlay_label(marker: dict[str, Any] | None) -> str:
    return marker_kind(marker).upper()


def table_gib(model: str | None, ple: str | None) -> float:
    """Host RAM of the table ``ple`` in PLE_TABLES' figures, with Flash-Next's own BF16 table (95.37 GiB, not Qwen 4's)."""
    return PP.PACKS["bf16"].gib if overlay_kind(model, ple) == "bf16" else PLE_TABLES[ple or PLE_DEFAULT].gib


def ck_entry(model: str, table: dict[str, Any]) -> dict[str, Any]:
    """The release/download-sizes.json entry of the model's checkpoint (the FP8 one: the INT6 table is a pack laid over
    it, never a checkpoint of its own)."""
    return table["checkpoints"][model]


def qwen4_model(model: str | None) -> bool:
    """A Qwen 4 Merlin pack (two packs, one per PLE table: FP8 default, BF16 opt-in)."""
    return model in L.QWEN4_CHECKPOINTS


def pack_variant(model: str | None, ple: str | None) -> str | None:
    """The pack variant ``--ple`` names for ``model``: "bf16" for a Qwen 4 pack's BF16 PLE pack, else None (the one pack)."""
    return "bf16" if qwen4_model(model) and ple == "bf16" else None


def variant_entry(model: str, table: dict[str, Any], ple: str | None = None) -> dict[str, Any]:
    """The release/download-sizes.json entry of the pack ``ple`` selects: the checkpoint's own, or for a Qwen 4 BF16 PLE pack its
    ``ple_variants.bf16`` entry (its own repository, revision and sizes)."""
    ck = ck_entry(model, table)
    if pack_variant(model, ple):
        v = (ck.get("ple_variants") or {}).get("bf16")
        if not isinstance(v, dict):
            raise SetupError(f"release/download-sizes.json has no ple_variants.bf16 entry for {model}", 2)
        return v
    return ck


def hf_repo(model: str, repo: Path = REPO, ple: str | None = None) -> str:
    return variant_entry(model, sizes_table(repo), ple)["repo"]


def checksum_list(model: str, repo: Path = REPO) -> Path:
    return repo / RECIPE[model] / "checkpoint.sha256"


def pack_checksum_list(model: str, repo: Path = REPO, ple: str | None = None) -> Path:
    """The checksum list of the pack ``ple`` selects: checkpoint.sha256, or a Qwen 4 BF16 PLE pack's own list."""
    return qwen4_bf16_list(model, repo) if pack_variant(model, ple) else checksum_list(model, repo)


QWEN4_BF16_LIST = "checkpoint-bf16ple.sha256"


def qwen4_bf16_list(model: str, repo: Path = REPO) -> Path:
    """the checksum list of a Qwen 4 pack's BF16 PLE variant (PLE_TABLE=bf16), next to the FP8
    default's checkpoint.sha256 (the Hy4 Engram pattern: one list per pack)."""
    return repo / RECIPE[model] / QWEN4_BF16_LIST


def pack_entry(table: dict[str, Any], kind: str = "int6") -> dict[str, Any] | None:
    """release/download-sizes.json ``ple_packs.<kind>``: the Flash-Next family's INT6 or BF16 PLE pack (None when not recorded)."""
    e = (table.get("ple_packs") or {}).get(kind)
    return e if isinstance(e, dict) else None


def pack_list(repo: Path = REPO, kind: str = "int6") -> Path:
    return repo / PP.PACKS[kind].list_path


def pack_pending(entry: dict[str, Any] | None) -> bool:
    """The pack has no Hub repository to download from: not recorded, marked pending_publication, or a placeholder name."""
    e = entry or {}
    return bool(e.get("pending_publication")) or "/" not in str(e.get("repo") or "")


def bf16_offered(repo: Path = REPO, table: dict[str, Any] | None = None) -> bool:
    """True when the family's BF16 PLE pack can be downloaded in this release: setup names --ple bf16 for Flash-Next only then."""
    try:
        lst = pack_list(repo, "bf16")
        return (not pack_pending(pack_entry(table or sizes_table(repo), "bf16")) and lst.is_file()
                and checksum_list_problem(lst) is None)
    except (OSError, ValueError, SetupError):
        return False


def bf16_reason(model: str | None, repo: Path = REPO, table: dict[str, Any] | None = None, pack: Path | None = None,
                served: bool = False) -> str | None:
    """why the BF16 table cannot be chosen for ``model`` here; None when it can. While the pack has
    no Hub repository, only a complete local copy in ``pack`` passes. ``served``: an overlay that exists (its base and pack
    are checked by overlay_reason), so where the pack came from does not matter."""
    if model not in PLE_BF16_MODELS:
        return f"the BF16 PLE pack does not cover {model} (it covers {', '.join(PLE_BF16_MODELS)})"
    lst = pack_list(repo, "bf16")
    if not lst.is_file() or checksum_list_problem(lst):
        return "the BF16 PLE table for Flash-Next is not part of this release"
    ref = fp8_ple_sums("flash-next", repo)
    if not ref or fp8_ple_sums(model, repo) != ref:
        return (f"{model}'s FP8 PLE shards ({PP.FP8_SHARD_PREFIX}* in {RECIPE[model]}/checkpoint.sha256) are not the ones the "
                "pack replaces, so the pack does not apply to it")
    if not served and pack_pending(pack_entry(table or sizes_table(repo), "bf16")) and (pack is None or checkpoint_missing(pack, lst)):
        return pack_not_published_msg(pack or Path("~/models") / PP.PACKS["bf16"].dirname, "bf16")
    return None


def overlay_table_reason(a: "Answers", repo: Path = REPO, table: dict[str, Any] | None = None) -> str | None:
    """Why the PLE pack these answers lay over the FP8 checkpoint cannot be used (int6_reason / bf16_reason)."""
    if overlay_kind(a.model, a.ple_table) == "bf16":
        return bf16_reason(a.model, repo, table, a.pack_dir())
    return int6_reason(a.model, repo, table)


def fp8_ple_sums(model: str, repo: Path = REPO) -> dict[str, str]:
    """The model-plefp8-* lines of a model's checksum list ({} without a list)."""
    lst = checksum_list(model, repo)
    return {n: h for n, h in parse_checksums(lst)[0].items() if n.startswith(PP.FP8_SHARD_PREFIX)} if lst.is_file() else {}


def int6_engine_reason(repo: Path = REPO) -> str | None:
    """Why this checkout cannot serve an INT6 g32 table (None when it can): the engine must carry the INT6 g32 loader, and its
    launcher boots the format only as an opt-in test table until it is promoted."""
    try:
        loader = (repo / "vllm" / "models" / "qwen4_exp" / "nvidia" / "ple_formats.py").read_text(encoding="utf-8")
    except OSError:
        loader = ""
    if "int6_g32" not in loader:
        return "this engine has no INT6 g32 PLE loader (the engine build is older than the INT6 table)"
    if "int6_g32" in getattr(L, "PLE_TEST_TABLES", {}):
        return "the launcher still treats int6_g32 as a test table (MERLIN_PLE_TEST_TABLE), not a shipped one"
    return None


def int6_reason(model: str | None, repo: Path = REPO, table: dict[str, Any] | None = None) -> str | None:
    """Why the INT6 g32 table cannot be chosen for ``model`` here; None when it can (the pack may still be pending
    publication: a local copy then serves)."""
    why = L.int6_unqualified_reason(model)
    if why:
        return why
    if model not in PLE_INT6_MODELS:
        return f"the INT6 g32 PLE pack does not cover {model} (it covers {', '.join(PLE_INT6_MODELS)})"
    why = int6_engine_reason(repo)
    if why:
        return why
    if pack_entry(table or sizes_table(repo)) is None or not pack_list(repo).is_file():
        return (f"the INT6 g32 PLE pack is not recorded in this release (release/download-sizes.json has no ple_packs.{PP.PACK_KEY} "
                f"entry or {PP.PACK_LIST} is missing)")
    problem = checksum_list_problem(pack_list(repo))
    if problem:
        return problem
    ref = fp8_ple_sums("flash-next", repo)
    if not ref or fp8_ple_sums(model, repo) != ref:
        return (f"{model}'s FP8 PLE shards ({PP.FP8_SHARD_PREFIX}* in {RECIPE[model]}/checkpoint.sha256) are not the ones the "
                "pack replaces, so the pack does not apply to it")
    return None


def int6_checkpoint_reason(ckpt_dir: Path, kind: str = "int6") -> str | None:
    """Why the checkpoint in ``ckpt_dir`` does not carry the INT6 g32 (or ``kind``'s) table (None when its config.json says it does)."""
    cfg = read_json(ckpt_dir / "config.json") or {}
    dtype = (cfg.get("text_config") or cfg).get("ple_embedding_dtype")
    if dtype != PLE_TABLES[kind].dtype:
        return f"{ckpt_dir} carries the {dtype or 'FP8'} PLE table, not {'INT6 g32' if kind == 'int6' else 'BF16'} (ple_embedding_dtype in its config.json)"
    return None


LIST_PLACEHOLDER = "REV_PENDING"  # the header word of a placeholder checksum list (a pack not built yet ships one with all-zero hashes; the Qwen4 abliterated lists are real hash lists)
CHECKSUM_LINE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")


def parse_checksums(path: Path) -> tuple[dict[str, str], str | None]:
    """{filename: sha256} and the Hugging Face revision the header names (None when it names none)."""
    sums: dict[str, str] = {}
    rev = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            m = re.search(r"revision ([0-9a-f]{40})", line)
            if m:
                rev = m[1]
            continue
        m = CHECKSUM_LINE.match(line)
        if m:
            sums[m[2]] = m[1].lower()
    return sums, rev


def checksum_list_problem(path: Path) -> str | None:
    """Why ``path`` cannot verify anything (None when every non-comment line parses and at least one does): an empty,
    truncated or LFS-stub list would otherwise hash nothing and still report the checkpoint as verified."""
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    bad = [l for l in lines if not CHECKSUM_LINE.match(l)]
    if bad:
        return f"{path} has {len(bad)} line(s) that are not '<sha256>  <file>' (first: {bad[0][:60]!r})"
    if not lines:
        return f"{path} lists no files"
    if any(l.startswith("#") and LIST_PLACEHOLDER in l for l in path.read_text(encoding="utf-8").splitlines()):
        return (f"{path} is a placeholder list ({LIST_PLACEHOLDER} in its header): the pack it names is not built yet, so "
                "nothing can verify against it (it is filled at publication)")
    return None


def pending_publication(model: str, repo: Path = REPO, table: dict[str, Any] | None = None, ple: str | None = None) -> bool:
    """True for a checkpoint whose Hugging Face repository is not public yet (release/download-sizes.json
    ``pending_publication``). The marker is only valid with no recorded revision: a pinned revision means it is published.
    ``ple`` selects a Qwen 4 pack (each has its own entry)."""
    ck = variant_entry(model, table or sizes_table(repo), ple)
    if not ck.get("pending_publication"):
        return False
    if ck.get("revision") or pinned_revision(model, repo, table, ple):
        raise SetupError(f"{model}: release/download-sizes.json marks it pending_publication but a revision is recorded")
    return True


def not_published_msg(model: str, ple: str | None = None) -> str:
    lst = QWEN4_BF16_LIST if pack_variant(model, ple) else "checkpoint.sha256"
    return (f"{model}{' (BF16 PLE pack)' if pack_variant(model, ple) else ''} is not on Hugging Face yet; pass --models-dir with a "
            f"folder that holds a local copy of the checkpoint (the files models/{FAMILY_DIR.get(model, model)}/{lst} lists)")


def pinned_revision(model: str, repo: Path = REPO, table: dict[str, Any] | None = None, ple: str | None = None) -> str | None:
    """The one revision a model is downloaded at: the checksum list's header, else release/download-sizes.json; both
    present and different is an inconsistency in the repository. None for a repository whose revision is not recorded
    yet (pending_publication): the plan then resolves it through the Hugging Face API or refuses."""
    path = pack_checksum_list(model, repo, ple)
    # A withheld lane can record its Hub pin before its release checksum manifest.
    _, rev = (None, None) if model in SETUP_WITHHELD and not path.is_file() else parse_checksums(path)
    table_rev = variant_entry(model, table or sizes_table(repo), ple).get("revision")
    if rev and table_rev and rev != table_rev:
        raise SetupError(f"{model}: {path.name} names revision {rev} but release/download-sizes.json {table_rev}")
    return rev or table_rev


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def write_json(path: Path, data: dict[str, Any], mode: int = 0o644) -> None:
    write_private(path, json.dumps(data, indent=1, sort_keys=True) + "\n", mode)


def write_private(path: Path, text: str, mode: int = 0o600) -> None:
    """Create the file with ``mode`` from the first byte (no world-readable window) under a 0700 .merlin."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.name == ".merlin":
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
    # a unique temp file per writer (mkstemp creates it 0600): concurrent writers never share an inode
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        try:
            os.fchmod(fd, mode)  # mkstemp's mode is 0600; the file is ours, so set exactly what was asked
        except (OSError, AttributeError):
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def which(name: str, env: dict[str, str] | None = None) -> str | None:
    return shutil.which(name, path=(env or os.environ).get("PATH"))


def tool_major(tool: str, run: Callable[[list[str]], str | None]) -> int | None:
    out = run([tool, "-dumpversion"])
    if not out:
        return None
    head = out.strip().split(".")[0]
    return int(head) if head.isdigit() else None


def default_runner(cmd: list[str]) -> str | None:
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return cp.stdout if cp.returncode == 0 else None


def nearest_existing(path: Path) -> Path:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def disk_free(path: Path) -> int | None:
    """Free bytes on the filesystem that holds ``path`` (its nearest existing parent)."""
    try:
        return shutil.disk_usage(nearest_existing(path)).free
    except OSError:
        return None


def disk_free_for(inv: pf.Inventory | None) -> Callable[[Path], int | None]:
    """The free-space reader for a plan on ``inv``: the simulated host's ``:disk=GIB``
    on every path, else the real filesystems (``disk_free``, looked up at call time)."""
    sim = inv.host.disk_free_bytes if inv is not None else None
    if sim is not None:
        return lambda path: sim
    return lambda path: disk_free(path)


def device_of(path: Path) -> Any:
    try:
        return os.stat(nearest_existing(path)).st_dev
    except OSError:
        return str(path)


def uv_cache_dir() -> Path:
    env = os.environ.get("UV_CACHE_DIR")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "uv"


# --------------------------------------------------------------------------------------------
# Arguments and saved answers (per model)
# --------------------------------------------------------------------------------------------
PER_MODEL = ("models_dir", "port", "tp", "instances", "ple_table", "ple_store", "kv_ram_cache_gib", "spec", "swarm", "context")


PICTURE_ANSWERS = ("vision", "max_pixels")  # Hy4's two, saved only when given


@dataclass
class Answers:
    model: str | None = None
    models_dir: str | None = None
    host: str = "127.0.0.1"
    api_key: str | None = None  # never saved in setup.json: .merlin/api-key (0600)
    ui: bool | None = None  # --ui / --no-ui; None = on for local use only
    port: int | None = None
    tp: int | None = None
    instances: int | None = None
    from_source: bool = False
    cc: str | None = None
    cxx: str | None = None
    ple_table: str | None = None  # Flash-Next family: fp8, int6 with --ple int6, bf16 with --ple bf16 (None elsewhere)
    ple_store: str | None = None  # Flash-Next family: ram, or disk with --ple-store disk (None elsewhere)
    ple_reask: bool = False  # A saved disk answer was dropped to RAM; the store question is asked again (never saved)
    kv_ram_cache_gib: int | None = None  # Flash-Next, 27B, Ornith: --kv-ram-cache, GiB per server, 0 = off (else None)
    kv_disk_argv: list[str] = field(default_factory=list)  # the --kv-disk-* flags of this run; never saved
    spec: str | None = None  # Flash-Next family: the drafter, mtp / dflash2 (None elsewhere: their MTP head)
    swarm: bool | None = None  # Flash-Next, 27B: --swarm, the row's tested high-concurrency cap (False = the default cap; else None)

    context: int | None = None  # tokens; None keeps the native/default context
    vision: bool | None = None  # Hy4: --vision / --no-vision; None = the row's default
    max_pixels: str | None = None  # Hy4: MAX_PIXELS as exported when setup ran
    kv_bytes: str | None = None  # Inkling 2 Mini --context over 262,144: the row's 1M KV pin (serve_plan sets it; never saved)
    # This run only, never saved: --reuse-from DIR, --no-reuse, whether --models-dir was given,
    # and the folder the target moved away from (it held the other PLE pack)
    ple_reuse_from: str | None = None
    ple_no_reuse: bool = False
    models_dir_given: bool = False
    ple_moved_from: str | None = None

    def base_dir(self) -> Path:
        """The FP8 checkpoint folder (--models-dir, else ~/models/<model>), with an overlay table too: the overlay is built
        beside it and the base is never written."""
        return Path(self.models_dir or default_dir(self.model)).expanduser()

    def checkpoint_dir(self) -> Path:
        """The folder merlin serve gets: the base checkpoint, or with --ple int6 / bf16 (Flash-Next) its overlay ``<base>-int6`` / ``<base>-bf16``."""
        kind = overlay_kind(self.model, self.ple_table)
        return PP.overlay_dir(self.base_dir(), kind) if kind else self.base_dir()

    def pack_dir(self) -> Path:
        return PP.pack_dir(self.base_dir(), kind=overlay_kind(self.model, self.ple_table) or "int6")


def default_dir(model: str | None) -> str:
    return f"~/models/{model}"


def reuse_flags_check(args: argparse.Namespace, model: str | None) -> None:
    """--reuse-from / --no-reuse belong to the Qwen 4 packs: refuse them for any other model, named, saved or picked."""
    if (getattr(args, "reuse_from", None) is not None or getattr(args, "no_reuse", False)) and model and not qwen4_model(model):
        raise SetupError(f"--reuse-from / --no-reuse apply to the Qwen 4 packs ({', '.join(sorted(L.QWEN4_CHECKPOINTS))}) only, "
                         f"not {model}", 2)


def normalize_fn(a: Answers) -> Answers:
    """The PLE table belongs to the Flash-Next family, the KV tier to it, the 27B and Ornith: FP8 and the tier off
    unless a flag (or a saved flag) says otherwise, never asked; nothing elsewhere."""
    if fn_family(a.model):
        a.ple_table = a.ple_table or PLE_DEFAULT
        a.ple_store = a.ple_store or "ram"
        a.spec = a.spec if a.spec in S.SPEC_CHOICES else SPEC_DEFAULT
    else:
        a.ple_table = a.ple_store = None
        a.spec = "off" if a.spec == "off" and H41.is_hy4(a.model) else None
    if H41.is_hy4(a.model):
        a.kv_ram_cache_gib = a.kv_ram_cache_gib or None  # off is None: hy4_main still takes an exported cache or --swarm's
    else:
        a.kv_ram_cache_gib = (a.kv_ram_cache_gib or 0) if tier_family(a.model) else None
    a.swarm = bool(a.swarm) if swarm_family(a.model) else None
    return a


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="setup.sh", description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Every option and the update / uninstall flow: docs/SETUP.md",
    )
    ap.add_argument("--yes", "-y", action="store_true", help="no questions: the recommended (or given) answers, downloads confirmed")
    ap.add_argument("--migrate-ask", action="store_true", help=argparse.SUPPRESS)  # merlin pull: --yes for downloads, the migration still asks
    ap.add_argument(
        "--model",
        choices=CHOICES,
        help="checkpoint to install and serve (hy4flash: 4 or 8 x 24 GB, the row "
        "follows the card count)",
    )
    ap.add_argument("--models-dir", metavar="DIR", help="checkpoint folder (default ~/models/<model>; an existing verified copy is reused). "
                    "With --ple int6 it is still the FP8 checkpoint: the INT6 overlay is DIR-int6 and the pack is shared beside it")
    ap.add_argument("--reuse-from", metavar="DIR", help="Qwen 4: the installed, verified pack of the other PLE table to build this one "
                    "from (identical files linked, only the differing ones downloaded; default: found by itself)")
    ap.add_argument("--no-reuse", action="store_true", help="Qwen 4: download the whole pack even when the other PLE table's pack is installed")
    ap.add_argument("--host", help="127.0.0.1 (this machine only, default) or 0.0.0.0 (network: needs --api-key or one is generated)")
    ap.add_argument("--api-key", metavar="KEY", help="bearer key the server requires (stored in .merlin/api-key, 0600)")
    ap.add_argument("--ui", action=argparse.BooleanOptionalAction, default=None,
                    help="the built-in chat page: on by default for this machine only (127.0.0.1), off for network access (saved)")
    ap.add_argument("--port", type=int, help="HTTP port (default: the model's, 8000 Flash-Next / Super VL, 8100 27B)")
    ap.add_argument("--tp", type=int, help="pick the layout with this tensor-parallel size")
    ap.add_argument("--instances", type=int, help="start N servers on N disjoint card sets")
    ap.add_argument("--ple", choices=list(PLE_TABLES), default=None,
                    help=f"Flash-Next: the PLE table in host RAM, fp8 ({PLE_TABLES['fp8'].gib} GiB, the default) or int6 "
                    f"(INT6 g32, {PLE_TABLES['int6'].gib} GiB): one pack for the family, downloaded once beside the FP8 checkpoint, "
                    "which stays untouched; the served folder is <checkpoint>-int6 (links + a generated config.json and index). "
                    + (f"bf16 ({PP.PACKS['bf16'].gib} GiB) works the same way, as <checkpoint>-bf16. " if bf16_offered() else "") +
                    "Qwen4 packs: fp8 (the default) or bf16, the BF16 PLE pack; with a verified pack installed the other folder is built "
                    "from it (hard links, only the differing files downloaded; see --reuse-from and --no-reuse)")
    ap.add_argument("--ple-store", choices=PS.STORES, default=None,
                    help="Flash-Next: where the PLE table lives, ram (the default) or disk (experimental: read from the checkpoint's own files, "
                    f"which frees the table's host RAM, but {PS.DISK_COST.replace('%', '%%')}). Asked after the models folder when it is on local NVMe. "
                    "hy4flash: the same for the Engram tables (PLE_STORE for launch.py; never asked, the default is ram)")
    ap.add_argument("--kv-ram-cache", metavar="SIZE", help="Flash-Next (experimental; with --spec dflash2 only on a Qwen 4 row qualified for it or on fn-quad-3090, at the qualified size or more), 27B (experimental), Ornith 1.5, Inkling 2 Mini and Hy4 Flash (untested): a host-RAM cache for prefix KV blocks the GPU pool "
                    "evicts (restored instead of recomputed; adds no context and does not change the session cap (--swarm does); host RAM; an optional NVMe level can sit under it (--kv-disk-cache); ~66K tokens/GiB on Flash-Next TP2xPP2; needs memlock: LimitMEMLOCK=infinity or ulimit -l unlimited). SIZE = "
                    "host RAM per server (24g, 24gib or 24 = GiB; 0 = off, the default), split over its TP x PP ranks (rounded down to whole GiB per rank)")
    KD.add_flags(ap)  # this run only, never saved
    ap.add_argument("--context", type=L.C.parse_size, metavar="SIZE",
                    help="tokens or binary k/m (512k = 524288); default native, auto-YaRN past native")
    ap.add_argument("--swarm", action=argparse.BooleanOptionalAction, default=None,
                    help="the row's tested high-concurrency cap instead of its default (experimental): the Flash-Next 4 x 3090 profiles 24 "
                    "sessions (default 8), the 27B 4 x 3090 (TP4) profiles 32 (default 24). Needs the KV RAM cache at the size that cap was "
                    "qualified at (the row's own size: 48g on Flash-Next 4 x 3090, 48g on the Qwen4-35B-A3B 2 x 3090 rows and 64g on its quad rows, 12g on Hy4 Flash): without --kv-ram-cache the cache is set to that size, a smaller one is refused. Asked once, "
                    "default no, on rows that have a swarm cap; --no-swarm turns a saved one off. An exported SEQS still wins over every cap")
    ap.add_argument("--swarm=24", dest="swarm", action="store_const", const=24,
                    default=argparse.SUPPRESS, help="Inkling: 24-session swarm cap (two or four RTX 3090)")
    ap.add_argument("--spec", choices=(*S.SPEC_CHOICES, "off"), help="Hy4 Flash and Hy4.1 Flash: off = serve without the drafter. Flash-Next: the drafter, mtp (default; bigger pool: 6 x 131K or "
                    f"3 x 262K) or dflash2 ({S.dflash2_why(strict=False).replace(chr(37), chr(37) * 2)}; downloads {S.DFLASH2_REPO}; Qwen4-35B-A3B: "
                    f"{S.QWEN4_DFLASH2_REPO}, the default on every row (--spec mtp keeps the MTP head), measured on the reference host; see models/qwen4-35b-a3b/README.md)")
    ap.add_argument("--engram", choices=list(H.ENGRAMS), default=None,
                    help=f"hy4flash: the Engram tables, fp8 (~{H.ENGRAM_FP8_GIB:.0f} GiB pinned in host RAM, the default) or "
                    f"bf16 (~{H.ENGRAM_BF16_GIB:.0f} GiB, ~{H.ram_need_gib(0, 'bf16'):.0f} GiB host RAM available): one pack each")
    ap.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None,
                    help="hy4flash / hy4.1flash on 4 x RTX 3090: take pictures (--vision) or text only (--no-vision); the same as "
                    "VISION=1 / 0 for launch.py. Saved, as is an exported MAX_PIXELS. Not with --swarm or the KV RAM cache")
    ap.add_argument("--from-source", action="store_true", help="compile the engine instead of taking the release wheel")
    ap.add_argument("--no-start", action="store_true", help="install and download, then stop before `merlin serve`")
    ap.add_argument("--no-prebuild", action="store_true", help="do not build the GPU kernels the first start needs in the background (the first start builds them itself)")
    ap.add_argument("--dry-run", action="store_true", help="print checks, answers, download plan and serve command; download and write nothing")
    ap.add_argument("--ask", "--reconfigure", dest="reconfigure", action="store_true",
                    help="ask every question, not only the model and the download (saved answers are the defaults)")
    ap.add_argument("--rehash", action="store_true", help="hash every checkpoint file again even when the verified marker is current")
    ap.add_argument("--simulate", metavar="SPEC", help="preflight's hardware spec (4x3090, 2x3090:ram=64, ...): implies --dry-run unless --no-start")
    ap.add_argument("--pull-only", action="store_true", help=argparse.SUPPRESS)  # merlin pull
    return ap


def _valid_host(h: Any) -> bool:
    """A bind address setup accepts, on the command line and in the saved file alike: ``localhost`` or an IPv4 / IPv6
    address (``ipaddress``: 192.0.2.10, 0.0.0.0, ::, ::1, fd00::5). The saved spelling is kept as given."""
    if not isinstance(h, str):
        return False
    if h == "localhost":
        return True
    try:
        ipaddress.ip_address(h)
    except ValueError:
        return False
    return True


def parse_args(argv: list[str]) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if type(args.swarm) is int:
        if args.model != "inkling2-mini":
            raise SetupError("--swarm=24 requires --model inkling2-mini", 2)
        args.swarm = True
    if args.simulate and not args.no_start:  # nothing ever starts on fabricated hardware; --no-start still installs
        args.dry_run = True
    if args.host is not None and not _valid_host(args.host):
        raise SetupError(f"--host {args.host!r}: give an IP address (127.0.0.1 or 0.0.0.0)", 2)
    if args.port is not None and not 1 <= args.port <= 65535:
        raise SetupError(f"--port {args.port}: 1..65535", 2)
    if args.context == 1:
        raise SetupError(f"--context 1: {ONE_TOKEN_CONTEXT}", 2)
    if args.tp is not None and args.tp < 1 or args.instances is not None and args.instances < 1:
        raise SetupError("--tp and --instances take whole numbers >= 1", 2)
    # The Engram pack is a Hy4 Flash choice only
    if args.model == H41.CHECKPOINT and args.engram not in (None, *H41.ENGRAMS):
        raise SetupError(f"--engram {args.engram}: {H41.TITLE} has FP8 Engram tables only", 2)
    if args.engram is not None and not H41.is_hy4(args.model):
        raise SetupError(f"--engram {args.engram}: applies to {H.MODEL} only (--model {H.MODEL}"
                         + (f", not {args.model})" if args.model else "; the model was not named)"), 2)
    bad_flags = hy4_flag_problem(args) if H41.is_hy4(args.model) else (
        LANES[args.model].flag_problem(args, NCS.kv_disk_flags(args)) if args.model in LANES else None)
    if bad_flags:
        raise SetupError(bad_flags, 2)
    args.ple_table = args.ple
    if args.reuse_from is not None and args.no_reuse:
        raise SetupError("--reuse-from and --no-reuse exclude each other", 2)
    if args.model and (args.reuse_from is not None or args.no_reuse) and not qwen4_model(args.model):
        raise SetupError(f"--reuse-from / --no-reuse apply to the Qwen 4 packs ({', '.join(sorted(L.QWEN4_CHECKPOINTS))}) only, "
                         f"not {args.model}", 2)
    try:
        args.kv_ram_cache_gib = None if args.kv_ram_cache is None else S.parse_kv_ram_cache(args.kv_ram_cache)
    except S.CliError as e:
        raise SetupError(str(e), 2) from None
    if args.model and not fn_family(args.model) and args.model != MS.MODEL and args.spec == "dflash2":
        raise SetupError(f"--spec dflash2: DFlash2 is only available for the Flash-Next family ({L.FN_FAMILY_NAMES}); "
                         f"{args.model} uses {L.own_drafter(args.model)}", 2)
    if args.model and not fn_family(args.model) and is_variant(args.ple):
        raise SetupError(f"--ple int6 applies to the Flash-Next family only, not {args.model}", 2)
    if args.model and args.ple == "bf16" and not qwen4_model(args.model) and args.model not in PLE_BF16_MODELS:
        raise SetupError(f"--ple bf16 applies to {', '.join(PLE_BF16_MODELS)} and the Qwen 4 packs "
                         f"({', '.join(sorted(L.QWEN4_CHECKPOINTS))}) only, not {args.model}", 2)
    if args.model and not fn_family(args.model) and not H41.is_hy4(args.model) and args.ple_store == "disk":
        raise SetupError(f"--ple-store disk applies to the Flash-Next family and {H.MODEL} only, not {args.model}", 2)
    try:
        KD.refuse_parked(os.environ)  # fused NVMe restore and GDN compaction knobs are parked
        kv_disk =KD.flags_from_args(args)
        if kv_disk is not None:
            KD.check_flags(kv_disk, S.CHECKPOINTS.get(args.model or "", ""))
            if kv_disk.size_gib and args.kv_ram_cache_gib == 0:
                raise KD.KvDiskError("--kv-disk-cache needs the KV RAM cache; --kv-ram-cache 0 turns it off")
    except KD.KvDiskError as e:
        raise SetupError(str(e).removesuffix(" Nothing started."), 2) from None
    no_tier = args.model and args.model not in (*H41.CHECKPOINTS, *LANES) and not tier_family(args.model)
    if no_tier and args.kv_ram_cache_gib:
        raise SetupError(f"--kv-ram-cache applies to the Flash-Next family, the 27B, Ornith 1.5, Inkling 2 Mini and "
                         f"Hy4 Flash only, not {args.model}", 2)
    if args.swarm:
        if args.model and args.model != MS.MODEL and not swarm_family(args.model):
            raise SetupError(f"--swarm applies to the Flash-Next family, the 27B, Hy4 Flash and Inkling 2 Mini only, not {args.model}", 2)
        if args.kv_ram_cache_gib == 0:
            raise SetupError("--swarm needs the KV RAM cache (it is sized for the swarm cap when --kv-ram-cache is not given); "
                             "--kv-ram-cache 0 turns it off", 2)
        if args.spec == "dflash2" and args.model != MS.MODEL and not _swarm_dflash2_model(args.model):
            raise SetupError("--swarm with --spec dflash2: qualified only on the Qwen4-35B-A3B rows and Flash-Next's fn-quad-3090; "
                             f"{args.model} serves --swarm with MTP (elsewhere the KV RAM cache --swarm needs is qualified with MTP only)", 2)
    return args


def _swarm_dflash2_model(model: str | None) -> bool:
    """True when a row of ``model`` (a Qwen 4 pack, or the Flash-Next checkpoint itself:
    serve.dflash2.swarm, GitHub #51) has been qualified for --swarm with --spec dflash2 (the row decides again, once the layout is
    known)."""
    if not fn_family(model):
        return False
    return any(L.swarm_dflash2_ok(p) for p in R.load_registry("flash-next")["profiles"]
               if (p.get("checkpoint") or "flash-next") == model)


def _valid_saved(saved: dict[str, Any] | None) -> dict[str, Any]:
    """The saved file with anything malformed dropped (a bad model name, port or block never raises later)."""
    if not saved:
        return {"models": {}}
    out: dict[str, Any] = {}
    if saved.get("model") in CHOICES:  # Hy4 Flash and NemoChonk are chosen in setup too: a restart serves the last one
        out["model"] = saved["model"]
    if _valid_host(saved.get("host")):
        out["host"] = saved["host"]
    for k in ("from_source", "ui"):
        if isinstance(saved.get(k), bool):
            out[k] = saved[k]
    for k in ("cc", "cxx"):
        if isinstance(saved.get(k), str) and saved[k]:
            out[k] = saved[k]
    models = saved.get("models")
    out["models"] = {}
    if isinstance(models, dict):
        for m, block in models.items():
            if m in CHOICES and isinstance(block, dict):
                b: dict[str, Any] = {}
                if isinstance(block.get("models_dir"), str) and block["models_dir"]:
                    b["models_dir"] = block["models_dir"]
                for k in ("port", "tp", "instances", "context"):
                    v = block.get(k)
                    if isinstance(v, int) and not isinstance(v, bool) and v >= (2 if k == "context" else 1) and (k != "port" or v <= 65535):
                        b[k] = v
                if m == MS.MODEL:  # its layout and swarm answers outlast another model
                    if isinstance(block.get("profile"), str):
                        b["profile"] = block["profile"]
                    if isinstance(block.get("muse_swarm"), bool):
                        b["muse_swarm"] = block["muse_swarm"]
                if fn_family(m) and isinstance(block.get("ple_table"), str) and block["ple_table"] in PLE_TABLES:
                    b["ple_table"] = block["ple_table"]
                if fn_family(m) and block.get("ple_store") in PS.STORES:
                    b["ple_store"] = block["ple_store"]
                if fn_family(m) and block.get("spec") in S.SPEC_CHOICES:
                    b["spec"] = block["spec"]
                if H41.is_hy4(m) and block.get("spec") == "off":  # their one drafter choice
                    b["spec"] = "off"
                v = block.get("kv_ram_cache_gib")
                if (tier_family(m) or H41.is_hy4(m)) and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    b["kv_ram_cache_gib"] = v
                if swarm_family(m) and isinstance(block.get("swarm"), bool):
                    b["swarm"] = block["swarm"]
                if H41.is_hy4(m):
                    if isinstance(block.get("vision"), bool):
                        b["vision"] = block["vision"]
                    if isinstance(block.get("max_pixels"), str) and block["max_pixels"].isascii() and block["max_pixels"].isdigit():
                        b["max_pixels"] = block["max_pixels"]
                out["models"][m] = b
    return out


def merge_answers(saved: dict[str, Any] | None, args: argparse.Namespace, key: str | None = None) -> Answers:
    """Saved answers for the chosen model (the saved model unless --model names another), then every flag given on the
    command line. The folder, port and layout belong to a model: another model starts from its own defaults."""
    s = _valid_saved(saved)
    model = args.model or s.get("model")
    block = s["models"].get(model, {}) if model else {}
    a = Answers(model=model, host=s.get("host", "127.0.0.1"), from_source=s.get("from_source", False), cc=s.get("cc"), cxx=s.get("cxx"), ui=s.get("ui"))
    a.api_key = key
    for k in (*PER_MODEL, *PICTURE_ANSWERS):
        setattr(a, k, block.get(k))
    if getattr(args, "vision", None) is not None:
        a.vision = args.vision
    for k in ("models_dir", "host", "api_key", "port", "tp", "instances", "ple_table", "ple_store", "kv_ram_cache_gib", "spec", "swarm", "context"):
        v = getattr(args, k)
        if v is not None:
            setattr(a, k, v)
    if args.from_source:
        a.from_source = True
    if getattr(args, "ui", None) is not None:
        a.ui = args.ui
    a.kv_disk_argv = kv_disk_argv(args)
    reuse_flags_check(args, model)
    a.ple_reuse_from = getattr(args, "reuse_from", None)
    a.ple_no_reuse = bool(getattr(args, "no_reuse", False))
    a.models_dir_given = getattr(args, "models_dir", None) is not None
    return normalize_fn(a)


def kv_disk_argv(args: argparse.Namespace) -> list[str]:
    """The ``--kv-disk-*`` flags of this run as ``merlin serve`` spells them (empty when none was given)."""
    out: list[str] = []
    for attr, flag in (("kv_disk_cache", "--kv-disk-cache"), ("kv_disk_dir", "--kv-disk-dir"), ("kv_disk_persist", "--kv-disk-persist"),
                       ("kv_disk_mode", "--kv-disk-mode"), ("kv_disk_write_budget", "--kv-disk-write-budget"),
                       ("kv_disk_write_rate_max", "--kv-disk-write-rate-max")):
        v = getattr(args, attr, None)
        if v is not None:
            out += [flag, str(v)]
    for attr, flag in (("kv_disk_cache_prune", "--kv-disk-cache-prune"), ("kv_disk_probe", "--kv-disk-probe"),
                       ("kv_disk_assume_nvme", "--kv-disk-assume-nvme")):
        if getattr(args, attr, None):
            out.append(flag)
    return out


def saved_block(a: Answers) -> dict[str, Any]:
    pictures = {k: getattr(a, k) for k in PICTURE_ANSWERS if getattr(a, k) is not None}
    return {**{k: getattr(a, k) for k in PER_MODEL}, **pictures}


def save_answers(path: Path, saved: dict[str, Any] | None, a: Answers) -> dict[str, Any]:
    s = _valid_saved(saved)
    s.update({"model": a.model, "host": a.host, "from_source": a.from_source})
    if a.ui is not None:
        s["ui"] = a.ui
    for k in ("cc", "cxx"):
        if getattr(a, k):
            s[k] = getattr(a, k)
        else:
            s.pop(k, None)
    s["models"][a.model] = saved_block(a)
    write_json(path, s, 0o600)
    return s


def answers_complete(a: Answers, saved: dict[str, Any] | None) -> bool:
    """A saved set exists for this model (folder, port, layout) and network access has its key."""
    s = _valid_saved(saved)
    return bool(a.model) and a.model in s["models"] and a.port is not None and (L.is_loopback(a.host) or bool(a.api_key))


def bad_saved_host(saved: dict[str, Any] | None, args: argparse.Namespace) -> str | None:
    """The saved host when it is not a valid address and this run gives no --host. ``merge_answers`` falls back to
    127.0.0.1 for it; setup must not then save that fallback silently over the user's network bind."""
    if args.host is not None or not saved or "host" not in saved or _valid_host(saved["host"]):
        return None
    return repr(saved["host"])


def read_key(path: Path) -> str | None:
    try:
        key = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return key or None


# --------------------------------------------------------------------------------------------
# Host checks
# --------------------------------------------------------------------------------------------
@dataclass
class Problem:
    level: str  # FAIL or WARN
    code: str
    text: str
    fix: str = ""


def find_gcc(run: Callable[[list[str]], str | None], env: dict[str, str] | None = None) -> tuple[str, str] | None:
    """A ``gcc-N`` / ``g++-N`` pair (N >= 13) on PATH, newest first."""
    for n in sorted(GCC_CANDIDATES, reverse=True):
        cc, cxx = f"gcc-{n}", f"g++-{n}"
        if which(cc, env) and which(cxx, env) and (tool_major(cc, run) or 0) >= MIN_GCC and (tool_major(cxx, run) or 0) >= MIN_GCC:
            return cc, cxx
    return None


GCC_FIX = (f"Ubuntu 24.04: `{APT} gcc-{MIN_GCC} g++-{MIN_GCC}`; Ubuntu 22.04: first `sudo add-apt-repository "
           f"ppa:ubuntu-toolchain-r/test`, then `{APT} gcc-{MIN_GCC} g++-{MIN_GCC}`; RHEL 9: `sudo dnf install "
           f"gcc-toolset-{MIN_GCC}-gcc gcc-toolset-{MIN_GCC}-gcc-c++`, then CC=/opt/rh/gcc-toolset-{MIN_GCC}/root/usr/bin/gcc "
           f"CXX=/opt/rh/gcc-toolset-{MIN_GCC}/root/usr/bin/g++ ./setup.sh; Debian 12 packages no GCC {MIN_GCC} (Debian 13 "
           f"ships GCC 14). Then run ./setup.sh again (it finds gcc-{MIN_GCC} on PATH and remembers it; "
           f"CC=gcc-{MIN_GCC} CXX=g++-{MIN_GCC} ./setup.sh names another pair)")


def gcc_problem(run: Callable[[list[str]], str | None], env: dict[str, str] | None = None,
                a: Answers | None = None) -> Problem | None:
    """The C/C++ compiler pair (release/install-env.sh checks CC / CXX, default cc / c++): GCC/G++ >= 13 for a source
    build; the release wheel needs >= 11 for serving's JIT (FlashInfer, Triton), with 11 and 12 a warning (untested).
    The pair comes from CC / CXX in the environment, else the saved answers, else cc / c++; when those are older than 13
    a ``gcc-N`` / ``g++-N`` pair on PATH is taken and remembered in the answers (so one fix lasts across re-runs)."""
    env = env or dict(os.environ)
    cc = env.get("CC") or (a.cc if a else None) or "cc"
    cxx = env.get("CXX") or (a.cxx if a else None) or "c++"
    source = bool(a and a.from_source)
    floor = MIN_GCC if source else MIN_GCC_WHEEL

    def problem(pair: tuple[str, str]) -> Problem | None:
        for t in pair:
            if which(t, env) is None:
                return Problem("FAIL", "compiler", f"{t} is missing (the install needs a C/C++ compiler >= GCC {floor})",
                               GCC_FIX)
            major = tool_major(t, run)
            if major is None:
                return Problem("FAIL", "compiler", f"cannot read the version of {t} (GCC/G++ >= {floor} required)", GCC_FIX)
            if major < floor:
                why = ("a source build of the engine's CUDA ops needs" if source else
                       "serving from the release wheel JIT-compiles FlashInfer and Triton code with it and needs")
                return Problem("FAIL", "compiler", f"{t} is GCC {major}; {why} GCC/G++ >= {floor}", GCC_FIX)
            if major < MIN_GCC:
                return Problem("WARN", "compiler",
                               f"{t} is GCC {major}: the release wheel needs no GCC {MIN_GCC} (only --from-source does), "
                               f"and the FlashInfer / Triton JIT accepts GCC {MIN_GCC_WHEEL} or newer, but serving is "
                               f"untested below GCC/G++ >= {MIN_GCC} (the reference host uses GCC 14)", GCC_FIX)
        return None

    p = problem((cc, cxx))
    if p is None:
        if a is not None and (env.get("CC") or env.get("CXX")):
            a.cc, a.cxx = cc, cxx  # an explicit pair is remembered
        return None
    if not (env.get("CC") or env.get("CXX")):
        found = find_gcc(run, env)
        if found:
            if a is not None:
                a.cc, a.cxx = found
            return None
    return p


glibc_version = pf.glibc_version


def glibc_problem(a: Answers | None = None, read: Callable[[], str | None] | None = None,
                  platform: str | None = None) -> Problem | None:
    """glibc >= 2.34 for the release wheel (>= 2.31 with --from-source), checked before any download: on an older
    glibc every other check passes and the engine fails at import, after the checkpoint download."""
    if not (platform or sys.platform).startswith("linux"):
        return None  # setup.sh refuses anything but Linux x86-64; a --simulate run elsewhere has no glibc to read
    source = bool(a and a.from_source)
    floor = MIN_GLIBC_SOURCE if source else MIN_GLIBC
    need = ".".join(map(str, floor))
    v = glibc_version(read)
    if v is None:
        return Problem("WARN", "glibc", f"could not read the glibc version (Merlin needs glibc {need} or newer)", "")
    if v < floor:
        what = ("the dependency lock needs it (llguidance's wheel is manylinux_2_31)" if source else
                "the release wheel's native libraries need GLIBC_2.34, so the engine would fail at import after "
                "the checkpoint download")
        where = "Ubuntu 20.04, Debian 11, RHEL 9" if source else "Ubuntu 22.04, Debian 12, RHEL 9"
        return Problem("FAIL", "glibc", f"glibc {v[0]}.{v[1]} is older than {need}: {what}",
                       f"a distribution with glibc {need} or newer ({where} or newer)")
    return None


def compiler_env(a: Answers, env: dict[str, str]) -> dict[str, str]:
    env = dict(env)
    if a.cc and not env.get("CC"):
        env["CC"] = a.cc
    if a.cxx and not env.get("CXX"):
        env["CXX"] = a.cxx
    return env


def git_problem(repo: Path, run: Callable[[list[str]], str | None], env: dict[str, str] | None = None,
                require_clean: bool = True) -> Problem | None:
    """git is there and ``repo`` is a checkout; with ``require_clean`` also that no tracked file is modified (the
    installer records the commit as the engine's source, so only a run that installs needs a clean tree)."""
    if which("git", env) is None:
        return Problem("FAIL", "git", "git is missing", f"{APT} git")
    dirty = run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"])
    if dirty is None:
        return Problem("FAIL", "git", f"{repo} is not a git checkout (a ZIP download?)",
                       "clone the repository with git (git clone ...) and run ./setup.sh inside it")
    if require_clean and dirty.strip():
        return Problem("FAIL", "git", "tracked files are modified; the installer records a clean commit as the engine's source",
                       f"commit or revert them (cd {repo} && git status)")
    return None


def source_moved(repo: Path, run: Callable[[list[str]], str | None], env: dict[str, str] | None,
                 planned: str | None) -> str | None:
    """Under the install lock, just before an install: why the source is no longer what the approved plan was made for, or
    None. HEAD must still be the planned commit (it is the one the install record names) and no tracked file may be
    modified; either can change while setup waits for the lock or for the confirmation."""
    now = head_commit(repo, run)
    if now != planned:
        return f"the checkout moved from {planned} to {now} while setup waited"
    problem = git_problem(repo, run, env)
    return problem.text if problem else None


def install_tool_problems(env: dict[str, str] | None = None) -> list[Problem]:
    """GNU ``patch`` and ``flock`` (util-linux): release/apply-flashinfer-patch.sh needs both, and it runs only after the
    dependencies are installed, so a minimal host would fail after several GB of downloads. Checked here, before any."""
    out = []
    if which("patch", env) is None:
        out.append(Problem("FAIL", "patch", "GNU patch is missing (the FlashInfer tile patch needs it)", f"{APT} patch"))
    if which("flock", env) is None:
        out.append(Problem("FAIL", "flock", "flock is missing (the FlashInfer tile patch needs it)", f"{APT} util-linux"))
    return out


def driver_problem(inv: pf.Inventory) -> Problem | None:
    fix = ("install the NVIDIA driver R580 or later (CUDA 13): Ubuntu `sudo apt install nvidia-driver-580-open` (or the "
           ".run installer from https://www.nvidia.com/drivers), reboot, run ./setup.sh again")
    if not inv.gpus:
        return Problem("FAIL", "gpu", "no NVIDIA GPU is visible (nvidia-smi is missing or lists none)", fix)
    d = inv.host.driver
    major = int(d.split(".")[0]) if d and d.split(".")[0].isdigit() else None
    if major is not None and major < pf.DRIVER_MIN_MAJOR:
        return Problem("FAIL", "driver", f"driver {d} is older than the {pf.DRIVER_MIN_MAJOR} series: CUDA 13 needs R580 or later", fix)
    return None


def source_build_problems(run: Callable[[list[str]], str | None], env: dict[str, str] | None = None) -> list[Problem]:
    out = []
    if which("cargo", env) is None:
        out.append(Problem("FAIL", "cargo", "--from-source needs cargo (Rust)", "curl https://sh.rustup.rs -sSf | sh   (per user, no sudo)"))
    if which("cmake", env) is None or which("ninja", env) is None:
        out.append(Problem("FAIL", "cmake", "--from-source needs cmake and ninja", f"{APT} cmake ninja-build"))
    return out


def ram_budget(inv: pf.Inventory, avail: Callable[[], int | None] | None = None) -> tuple[float | None, str]:
    """(GiB, what it is) a new server can have: host RAM (MemTotal, lowered to a cgroup memory.max), and on a probed
    host also what is free now (MemAvailable, capped by what the cgroup has left), whichever is smaller."""
    total = pf._gib(inv.host.ram_mib) if inv.host.ram_mib is not None else None
    if inv.source != "probe":
        return total, "host RAM"
    now = (avail or pf.mem_available_mib)()
    if now is not None and (total is None or pf._gib(now) < total):
        return pf._gib(now), "host memory available now (MemAvailable, capped by the cgroup)"
    return total, "host RAM (MemTotal or the cgroup memory.max)"


def ple_table_ram_gib(ple: str | None, model: str | None = None) -> float:
    """Host RAM of the PLE table ``model`` serves with ``ple``. Qwen4-35B-A3B has its own, smaller tables, the sizes
    merlin serve reads from the pack's config.json (19.07 GiB FP8, 38.15 GiB BF16); else Flash-Next's (PLE_TABLES)."""
    if qwen4_model(model):
        return L.QWEN4_BF16_PLE_GIB if ple == "bf16" else pf.QWEN4_PLE_TABLE_GIB
    return table_gib(model, ple)  # Flash-Next's BF16 table is not Qwen 4's


def fn_ram_need_gib(ple: str | None, tier_gib: int | None, sizes: list[int], store: str | None = None,
                    model: str | None = None) -> float:
    """Resident host RAM of Flash-Next servers with ``sizes`` workers each (TP x PP; one entry per --instances
    server): per server the measured floor with the FP8 table swapped for ``ple``'s (none under ``store`` disk, the full
    credit), plus the KV tier's arena of ``tier_gib`` per rank. The floor is preflight's (69 GiB at four
    workers, +2 GiB per worker above four). A Qwen4 ``model`` swaps in its own table, as merlin serve does: computed
    from Flash-Next's measured floor, about 40 GiB (FP8) or 59 GiB (BF16); no capped-host Qwen4 boot exists."""
    delta = (0.0 if store == "disk" else ple_table_ram_gib(ple, model)) - PLE_TABLES[PLE_DEFAULT].gib
    return sum(pf.ram_floor_gib(n, tier_gib or 0) + delta for n in sizes)  # the floor serve's gates use, tier included


def qwen4_ram_note(a: Answers) -> str:
    """Said with a Qwen4 RAM refusal: its own table size, and that the floor is computed, not measured."""
    key = a.ple_table or PLE_DEFAULT
    return (f"Qwen4's own {key.upper()} PLE table is {ple_table_ram_gib(key, a.model):.1f} GiB; the floor is computed from "
            "Flash-Next's measured one with that table, not measured for Qwen4")


def fn_ram_parts(ple: str | None, tier_gib: int | None, sizes: list[int], store: str | None = None, model: str | None = None) -> str:
    t = PLE_TABLES[ple or PLE_DEFAULT]
    per = f"{len(sizes)} servers x " if len(sizes) > 1 else ""
    q4 = qwen4_model(model)
    table = f"{t.key.upper()} PLE table on disk" if store == "disk" else f"{t.key.upper()} PLE table {ple_table_ram_gib(t.key, model):.1f} GiB"
    parts = f"{per}{table} + the rest of the server ~{fn_ram_need_gib(PLE_DEFAULT, 0, sizes) / len(sizes) - PLE_TABLES[PLE_DEFAULT].gib:.0f} GiB"
    if q4:
        parts += "; computed from Flash-Next's measured floor, not measured for Qwen4"
    if tier_gib:
        parts += f", KV host tier {tier_gib * sizes[0]} GiB per server ({tier_gib} GiB x {sizes[0]} ranks)"
    return parts


def max_kv_ram_cache_gib(ple: str | None, sizes: list[int], have: float | None, store: str | None = None,
                         model: str | None = None) -> int | None:
    """The largest --kv-ram-cache (GiB per server, a whole number of GiB per rank) that fits ``have`` beside the servers;
    None when RAM is unknown."""
    if have is None:
        return None
    per_rank = max(0, int((have - fn_ram_need_gib(ple, 0, sizes, store, model)) // max(1, sum(sizes))))
    return per_rank * (sizes[0] if sizes else 4)


def ram_problem(model: str, inv: pf.Inventory, cards: int, ple: str | None = None, tier_gib: int | None = None,
                sizes: list[int] | None = None, budget: tuple[float | None, str] | None = None,
                int6_why: str | None = "not checked", store: str | None = None, disk_why: str | None = "not checked") -> Problem | None:
    """The host-RAM check of the chosen flags (nothing is picked here). Flash-Next: the servers' resident need for the
    PLE table (FP8, or INT6 with --ple int6) and the KV tier (``tier_gib`` = GiB per rank, from --kv-ram-cache) against
    ``ram_budget`` (FAIL when it cannot fit, with what would); other models: a warning below 32 GiB."""
    if not fn_family(model):
        ram = inv.host.ram_mib
        tier = (tier_gib or 0) * sum(sizes or [cards])  # 27B / Ornith KV RAM cache, pinned, on an unmeasured floor
        if ram is None:
            return Problem("WARN", "ram", "host RAM unknown" + (f"; the KV RAM cache needs {tier} GiB of it" if tier else ""))
        if tier and pf._gib(ram) < tier:
            return Problem("FAIL", "ram", f"host RAM {pf._gib(ram):.0f} GiB is below the {tier} GiB the KV RAM cache pins",
                           "a smaller --kv-ram-cache, or --kv-ram-cache 0 (off)")
        if tier and pf._gib(ram) < RAM_OTHER_WARN_GIB + tier:
            return Problem("WARN", "ram", f"host RAM {pf._gib(ram):.0f} GiB: {model} is unmeasured below {RAM_OTHER_WARN_GIB:.0f} GiB "
                           f"plus the {tier} GiB KV RAM cache")
        if pf._gib(ram) < RAM_OTHER_WARN_GIB:
            return Problem("WARN", "ram", f"host RAM {pf._gib(ram):.0f} GiB: {model} is unmeasured below {RAM_OTHER_WARN_GIB:.0f} GiB")
        return None
    sizes = sizes or [cards]
    ple, tier_gib = ple or PLE_DEFAULT, tier_gib or 0
    have, what = budget or ram_budget(inv)
    q4 = qwen4_model(model)
    who = "Qwen4-35B-A3B" if q4 else "Flash-Next"
    if have is None:
        return Problem("WARN", "ram", f"host RAM unknown; {who} needs ~{fn_ram_need_gib(ple, tier_gib, sizes, store, model):.0f} GiB resident here")
    need = fn_ram_need_gib(ple, tier_gib, sizes, store, model)
    if have < need:
        fixes = []
        if tier_gib:
            top = max_kv_ram_cache_gib(ple, sizes, have, store, model)
            fixes.append(f"a smaller KV host tier (--kv-ram-cache {top}g or less)" if top else "the KV host tier off (--kv-ram-cache 0)")
        if ple == "fp8" and int6_why is None and have >= fn_ram_need_gib("int6", tier_gib, sizes, model=model):
            fixes.append(f"the INT6 g32 PLE table (--ple int6, ~{fn_ram_need_gib('int6', tier_gib, sizes, model=model):.0f} GiB)")
        if overlay_kind(model, ple) == "bf16" and store != "disk" and have >= fn_ram_need_gib("fp8", tier_gib, sizes):
            fixes.append(f"the FP8 PLE table (--ple fp8, the default, ~{fn_ram_need_gib('fp8', tier_gib, sizes):.0f} GiB)")
        if store != "disk" and disk_why is None and have >= fn_ram_need_gib(ple, tier_gib, sizes, "disk", model):
            fixes.append(f"the PLE table on NVMe, chosen explicitly with --ple-store disk (~{fn_ram_need_gib(ple, tier_gib, sizes, 'disk', model):.0f} GiB; {PS.DISK_COST})")
        fixes += ["add RAM (or raise the container's memory limit)", "choose 27b (--model 27b), which needs no PLE table"]
        return Problem("FAIL", "ram", f"{what} {have:.0f} GiB is below the ~{need:.0f} GiB {who} needs resident here "
                       f"({fn_ram_parts(ple, tier_gib, sizes, store, model)}): the load would be OOM-killed", "; or ".join(fixes))
    if store == "disk":  # the full credit, with a warning below floor + 16 GiB of page cache
        cache = table_gib(model, ple) if overlay_kind(model, ple) == "bf16" else PS.CACHE_WARN_GIB  # as launch.ple_cache_warn_gib
        if have < need + cache:
            return Problem("WARN", "ram", f"{what} {have:.0f} GiB leaves under {cache:g} GiB of page cache for the PLE table above the "
                           f"~{need:.0f} GiB {fn_ram_parts(ple, tier_gib, sizes, store, model)} need: decode and prefill slow down")
        return None
    if ple == PLE_DEFAULT and not tier_gib:
        if have < pf.RAM_WARN_GIB:
            return Problem("WARN", "ram", f"{what} {have:.0f} GiB is below the qualified {pf.RAM_WARN_GIB:.0f} GiB "
                           f"({'computed ' if q4 else ''}floor ~{need:.0f} GiB; the boot peak is unmeasured)")
        return None
    margin = pf.RAM_WARN_GIB - pf.RAM_FLOOR_GIB  # the qualified allocation's headroom over the FP8 floor
    if have < need + margin:
        return Problem("WARN", "ram", f"{what} {have:.0f} GiB holds the ~{need:.0f} GiB estimate for {fn_ram_parts(ple, tier_gib, sizes, model=model)}, "
                       f"but not the {margin:.0f} GiB headroom the qualified {pf.RAM_WARN_GIB:.0f} GiB gives the FP8 table: this "
                       "combination has no capped-container boot record yet (the boot peak is unmeasured)")
    return None


# --------------------------------------------------------------------------------------------
# Recommendation and layouts
# --------------------------------------------------------------------------------------------
def _choose(model: str, inv: pf.Inventory, tp: int | None = None) -> S.Choice | None:
    try:
        return S.choose(S._load(model), model, inv, None, tp)
    except (S.CliError, R.ProfileError):
        return None


# Inkling 2 Mini serves its native 1,048,576-token context by default on the two- and four-card rows (3090 and 48 GB Ada;
# 1M superseded the earlier 262K default: the rows' own pins now hold 1M with the image floor).
# MAXLEN=262144 before HOST= in the serve command is the optional override (the KV host tier no longer needs it: the ring
# block tables stay on with the tier); setup's final notes name both.
INK_1M_ROWS = ("inkling2-mini-tp2-3090", "inkling2-mini-tp4-3090", "inkling2-mini-tp2-48g-sm89", "inkling2-mini-tp4-48g-sm89")


def ink_1m_note(profile_id: str) -> str | None:
    if profile_id not in INK_1M_ROWS:
        return None
    return (f"{profile_id} serves 1,048,576 tokens by default; to serve 262,144 instead (optional) put "
            f"MAXLEN=262144 directly before HOST= in the serve command (models/inkling2-mini/README.md)")


# The hardware Inkling 2 Mini has rows for (a host with none of these, a 24 GB Ada card say, is refused).
INK_HARDWARE = ("Inkling 2 Mini runs on 1, 2 or 4 x RTX 3090 (testing) or 1, 2 or 4 x 48 GB Ada cards (sm_89, untested); "
                "models/inkling2-mini/README.md lists the rows")
INK_OVERRIDE_CONTEXT = 262144  # the most a row off INK_1M_ROWS serves, and the 1M rows' optional MAXLEN override


def ink_context_check(a: Answers, profile_id: str) -> None:
    """--context over 262,144 on Inkling 2 Mini: only the INK_1M_ROWS serve it (at their own pins, no KV_BYTES change);
    every other row is refused with the rows named."""
    if a.model != "inkling2-mini" or a.context is None or a.context <= INK_OVERRIDE_CONTEXT or profile_id in INK_1M_ROWS:
        return
    rows = " and ".join(INK_1M_ROWS)
    raise SetupError(f"--context {a.context:,} on {profile_id}: this row serves at most {INK_OVERRIDE_CONTEXT:,} tokens; "
                     f"the native 1M context is served by default on {rows} only (models/inkling2-mini/README.md)", 2)


# Qwen4-35B-A3B is 1M native (config.json max_position_embeddings 1,048,576): there is no YaRN step to offer, and no YaRN
# recipe has run above it. A row serves 1,048,576 where its pool fits it and 262,144 on the others.
QWEN4_NATIVE_CONTEXT = 1048576
QWEN4_CONTEXT_SIZES = (262144, 524288, QWEN4_NATIVE_CONTEXT)


def qwen4_context_check(a: Answers) -> None:
    """--context above Qwen4-35B-A3B's native 1,048,576: refused before anything downloads (no YaRN recipe exists for it)."""
    if not qwen4_model(a.model) or a.context is None or a.context <= QWEN4_NATIVE_CONTEXT:
        return
    raise SetupError(f"--context {a.context:,}: Qwen4-35B-A3B's native context is {QWEN4_NATIVE_CONTEXT:,} tokens and no YaRN "
                     f"recipe has run above it, so setup serves up to {QWEN4_NATIVE_CONTEXT:,} only", 2)


THINKINGCAP_LICENCE = ("ThinkingCap's weights are BottleCap AI's, under the PolyForm Small Business 1.0.0 licence plus their personal-use "
                       "permission (not Apache-2.0): models/thinkingcap/licenses/ and the Hugging Face card state the terms; "
                       "downloading them means accepting those terms.")


def recommend(inv: pf.Inventory) -> tuple[str | None, str]:
    """(model, why): Flash-Next when a Flash-Next layout fits the cards and the host has its qualified RAM; else 27B
    when a 27B layout fits; else Flash-Next under its RAM floor (an OOM is expected); else the first model with any
    layout; else None."""
    names = sorted({g.name.replace("NVIDIA ", "") for g in inv.gpus})
    cards = f"{len(inv.gpus)} x {' + '.join(names)}" if inv.gpus else "no GPU"
    ram = inv.host.ram_mib
    ram_s = f"{pf._gib(ram):.0f} GiB RAM" if ram is not None else "RAM unknown"
    # the card fit alone: preflight refuses Flash-Next under the RAM floor, which is the second question here
    fn = _choose("flash-next", replace(inv, host=replace(inv.host, ram_mib=int(pf.RAM_WARN_GIB * 1024))))
    if fn is not None and (ram is None or pf._gib(ram) >= pf.RAM_WARN_GIB):
        return "flash-next", (f"{cards}, P2P {fn.rep.effective_p2p}, {ram_s}: {fn.prof['id']} [{fn.rep.status}] fits"
                              + (" with the qualified RAM" if ram is not None else f" (check for >= {pf.RAM_WARN_GIB:.0f} GiB RAM)"))
    b27 = _choose("27b", inv)
    if b27 is not None:
        if fn is not None:
            why = f"{cards} fit Flash-Next ({fn.prof['id']}) but {ram_s} is below its qualified {pf.RAM_WARN_GIB:.0f} GiB"
        else:
            why = f"{cards} hold no Flash-Next layout (it needs 4 x 20 GB, 4 x 24 GB or 2 x 48 GB)"
        return "27b", f"{why}; 27B {b27.prof['id']} [{b27.rep.status}] fits, {ram_s}"
    if fn is not None:
        return "flash-next", (f"{cards} fit {fn.prof['id']} but {ram_s} is below the ~{pf.ram_floor_gib(len(fn.cards)):.0f} GiB "
                              "floor: expect an OOM; 27B does not fit either")
    for m in MODELS:
        if _choose(m, inv) is not None:
            return m, f"{cards}: only {m} has a layout here"
    return None, f"{cards}, {ram_s}: no Merlin layout fits (run `merlin doctor` for the report)"


@dataclass
class Layout:
    label: str  # "default", "--tp 2", "--instances 2", "--tp 1 --instances 4"
    tp: int | None
    instances: int | None
    text: str
    recommended: bool = False
    why: str = ""


def _profile_tp(p: dict[str, Any]) -> int | None:
    return (p.get("layout") or {}).get("tp", p["serve"].get("tensor_parallel"))


def layouts(model: str, inv: pf.Inventory, repo: Path = REPO) -> list[Layout]:
    """What this host offers for ``model``: serve's own pick first, then every other tensor-parallel size whose row
    resolves (``--tp`` takes the row's real TP, not its card count), then every ``--instances`` count that partitions.
    One option carries ``recommended``: serve's pick, except a single-card 27B pick on a multi-card class without P2P,
    where setup recommends ``--tp 1 --instances N`` over all idle cards (the measured aggregate advice; serve's own
    default is unchanged)."""
    out: list[Layout] = []
    seen: set[str] = set()
    try:
        d = S.resolve(model, None, None, inv, [], repo, {})
    except S.CliError:
        return out
    out.append(Layout("default", None, None, f"{d.profile_id} [{d.status}] on GPUs {','.join(map(str, d.cards))}", True,
                      "what merlin serve picks"))
    seen.add(d.profile_id)
    reg = S._load(model)
    tps = sorted({t for t in (_profile_tp(p) for p in S._profiles_for(model, reg)) if t})
    for tp in tps:
        try:
            p = S.resolve(model, None, None, inv, [], repo, {}, tp=tp)
        except S.CliError:
            continue
        if p.profile_id in seen:
            continue
        seen.add(p.profile_id)
        out.append(Layout(f"--tp {tp}", tp, None, f"{p.profile_id} [{p.status}] on GPUs {','.join(map(str, p.cards))}"))
    for n in range(2, len(inv.gpus) + 1):
        try:
            plans = S.plan_instances(model, None, None, inv, [], n, repo, {})
        except S.CliError:
            continue
        sets = " / ".join(",".join(map(str, p.cards)) for p in plans)
        ports = f"ports {plans[0].env.get('PORT')}-{plans[-1].env.get('PORT')}"
        tp1 = all(len(p.cards) == 1 for p in plans)
        out.append(Layout(f"--tp 1 --instances {n}" if tp1 else f"--instances {n}", 1 if tp1 else None, n,
                          f"{n} x {plans[0].profile_id} on GPUs {sets}, {ports}"))
    # the no-P2P single-card case: all idle cards of the class, each its own server
    if FAMILY[model] == "27b" and len(d.cards) == 1:
        first = next(g for g in inv.gpus if g.index == d.cards[0])
        cls = [g for g in inv.gpus if S._class_of(g) == S._class_of(first)]
        idle = S._idle(cls)
        if len(idle) > 1 and inv.p2p_among([g.index for g in idle]) != "on":
            pick = next((o for o in out if o.instances == len(idle) and o.tp == 1), None)
            if pick is not None:
                out[0].recommended, out[0].why = False, ""
                pick.recommended, pick.why = True, NOP2P_TP1_WHY.format(n=len(idle), g=d.cards[0])
    if model == "inkling2-mini" and len(d.cards) == 1:
        first = next(g for g in inv.gpus if g.index == d.cards[0])
        idle = S._idle([g for g in inv.gpus if S._class_of(g) == S._class_of(first)])
        if len(idle) > 1 and inv.p2p_among([g.index for g in idle]) != "on":
            out[0].why = INK_NOP2P_WHY.format(n=len(idle), g=d.cards[0])
    return out


def serve_plan(a: Answers, inv: pf.Inventory, repo: Path = REPO) -> list[S.Plan]:
    env = serve_env(a)
    if a.context is not None:
        env.pop("MAXLEN", None)  # explicit --context replaces the inherited limit
    if fn_family(a.model):  # the table the served folder will carry (an INT6 overlay may not be built yet)
        inv = replace(inv, ple_table_gib=0.0 if a.ple_store == "disk" else ple_table_ram_gib(a.ple_table, a.model))
    # the layout is resolved with the KV host tier off: ram_problem counts the tier (and the table) itself and names the
    # fixes, which serve's tier-aware RAM gates would otherwise pre-empt with a bare layout refusal
    env.pop(KV_TIER_ENV, None)
    for k in (*L.FN_KV_HOST_TIER_NEEDS_ON, *KD.KNOWN):  # refused with the tier off; serve checks them against the real size
        env.pop(k, None)

    def resolve() -> list[S.Plan]:
        if a.instances and a.instances > 1:
            return S.plan_instances(a.model, str(a.checkpoint_dir()), None, inv, [], a.instances, repo, env, tp=a.tp)
        return [S.resolve(a.model, str(a.checkpoint_dir()), None, inv, [], repo, env, tp=a.tp)]

    plans = resolve()
    ink_context_check(a, plans[0].profile_id)
    qwen4_context_check(a)
    # Setup may not have downloaded config.json.
    if a.context is not None:
        for plan in plans:
            if plan.vllm is not None:
                try:
                    flags = L._flag_values(plan.vllm.args + plan.vllm.extra)
                    if "--kv-cache-memory-bytes" in flags:  # a longer context can have a smaller pool: the one serve checks
                        flags["--kv-cache-memory-bytes"] = L.pin_at_context(plan.vllm, a.context, flags)
                    plan.notes.append(L.C.pool_note(plan.vllm, a.context, flags))
                except ValueError as e:
                    raise SetupError(str(e), 2) from None
                plan.notes.append(f"context: native {QWEN4_NATIVE_CONTEXT:,}, no YaRN" if qwen4_model(a.model)
                                  else "context: YaRN recipe resolves from config.json at serve time")
    return plans


def serve_env(a: Answers) -> dict[str, str]:
    env = compiler_env(a, dict(os.environ))
    env["HOST"] = a.host
    if a.port is not None:
        env["PORT"] = str(a.port)
    if a.api_key:
        env["VLLM_API_KEY"] = a.api_key
    if a.kv_bytes:
        env["KV_BYTES"] = a.kv_bytes
    if tier_family(a.model):  # the tier comes from the answers (serve's --kv-ram-cache), never from a stale export
        env.pop(KV_TIER_ENV, None)
        env.pop(L.SWARM_ENV, None)  # so does the swarm cap (serve's --swarm)
    if fn_family(a.model):
        env["PLE_STORE"] = a.ple_store or "ram"  # the answer, never a stale export
        env["SPEC"] = a.spec or SPEC_DEFAULT  # the resolved choice wins over an ambient SPEC (serve_plan resolves from this env)
        # the PLE table the answers name, never a stale export. Not on an official Qwen 4 folder, which goes by the flash-next
        # name too: no answer names its table, so the caller's PLE_TABLE is the only way to serve a BF16 one
        if qwen4_model(a.model) or (a.model in PLE_BF16_MODELS and not local_qwen4_kind(a.base_dir(), a.model)):
            env.pop(L.PLE_TABLE_ENV, None)
            if a.ple_table == "bf16":
                env[L.PLE_TABLE_ENV] = "bf16"
        if a.spec == "dflash2":
            # the copy setup downloaded and verified
            env["DFLASH2_MODEL"] = str(drafter_dir(a))
    env["MERLIN_HOME"] = str(REPO)
    return env


def doctor_argv(a: Answers, plans: list[S.Plan]) -> list[str]:
    """The doctor run setup prints before it starts the server. Under a --tp / --instances layout it names the row that
    layout launches (serve's own default pick may be another row); the default layout leaves the pick to doctor, which
    makes the same one."""
    # A Qwen 4 pack lives on the Flash-Next registry, and doctor's own pick over that registry is Flash-Next's, which does not
    # fit two 24 GB cards although the Qwen 4 rows do: name the row the install serves, so the checks judge the installed model.
    # The model is named too: under Flash-Next's name the RAM check asks for Flash-Next's table, about 69 GiB instead of 40.
    argv = ["doctor", "--model", a.model if qwen4_model(a.model) else FAMILY[a.model]]
    if ((a.tp or a.instances) or qwen4_model(a.model)) and plans:
        argv += ["--profile", plans[0].profile_id]
    return argv


def ui_argv(a: Any) -> list[str]:
    """``--ui`` when the server is for this machine only, or as the user said."""
    return ["--ui"] if (L.is_loopback(a.host) if a.ui is None else a.ui) else []


def serve_argv(a: Answers, repo: Path = REPO) -> list[str]:
    argv = [str(repo / "venv" / "bin" / "python"), str(repo / "merlin_cli.py"), "serve", a.model or "", str(a.checkpoint_dir()), *ui_argv(a)]
    if a.tp:
        argv += ["--tp", str(a.tp)]
    if a.instances and a.instances > 1:
        argv += ["--instances", str(a.instances)]
    if overlay_kind(a.model, a.ple_table):
        argv += ["--ple", a.ple_table]
    if fn_family(a.model) and a.ple_store == "disk":
        argv += ["--ple-store", "disk"]
    if tier_family(a.model) and a.kv_ram_cache_gib:
        argv += ["--kv-ram-cache", f"{a.kv_ram_cache_gib}g"]
    argv += a.kv_disk_argv
    if a.context is not None:
        argv += ["--context", str(a.context)]
    if swarm_family(a.model) and a.swarm:
        argv += ["--swarm"]
    if fn_family(a.model):
        argv += ["--spec", a.spec or SPEC_DEFAULT]
    return argv


def with_key(a: Any, repo: Path, words: list[str]) -> list[str]:
    """``words`` (HOST=, PORT= and what follows) with the API key read from its file, never printed. The path is absolute
    and the command stops when the file cannot be read or is empty: an empty VLLM_API_KEY is no key, so the server would
    answer everyone."""
    if not a.api_key:
        return words
    key_file = shlex.quote(str(repo / ".merlin" / KEY_FILE))
    return [f'MERLIN_KEY="$(cat {key_file})"', "&&", *words[:2], 'VLLM_API_KEY="${MERLIN_KEY:?is empty}"', *words[2:]]


def serve_words(a: Answers, repo: Path = REPO) -> list[str]:
    """The serve command's shell words (environment first; the key is read from its file, never printed)."""
    pre = [f"HOST={shlex.quote(str(a.host))}", f"PORT={a.port}"]
    if a.kv_bytes:
        pre.append(f"KV_BYTES={a.kv_bytes}")
    if fn_family(a.model) and a.spec == "dflash2":
        pre.append(f"DFLASH2_MODEL={shlex.quote(str(drafter_dir(a)))}")
    if qwen4_model(a.model) and a.ple_table == "bf16":
        pre.append(f"{L.PLE_TABLE_ENV}=bf16")
    return with_key(a, repo, pre + [shlex.quote(x) for x in serve_argv(a, repo)])


def default_port(model: str) -> int:
    return S._default_port(S._load(model))


def served_name(model: str) -> str:
    if H41.is_hy4(model):
        shape = H.registry(model)["launch"]
        return shape.get("checkpoints", {}).get(model, {}).get("served", shape["served"])
    if model in LANES:
        return LANES[model].served()
    reg = S._load(model)
    if FAMILY[model] == "flash-next":
        ck = reg.get("checkpoints", {}).get(model, {})
        return (ck.get("served_names") or reg["base"]["served_names"]).split()[0]
    if FAMILY[model] in ("svl", "ornith") or model == "inkling2-mini":
        return reg["launch"]["served"]
    return reg["launch"]["checkpoints"][model]["served"]


# --------------------------------------------------------------------------------------------
# Install state and the verified-checkpoint marker
# --------------------------------------------------------------------------------------------
def head_commit(repo: Path, run: Callable[[list[str]], str | None] = default_runner) -> str | None:
    out = run(["git", "-C", str(repo), "rev-parse", "HEAD"])
    return out.strip() if out else None


def install_state(repo: Path, from_source: bool, commit: str | None) -> dict[str, Any]:
    sha, name = wheel_record(repo)
    return {"wheel_sha": "source" if from_source else sha, "wheel": name, "lock_sha": lock_hash(repo), "commit": commit,
            "venv": str(repo / "venv")}


def venv_current(repo: Path, want: dict[str, Any], saved: dict[str, Any] | None) -> bool:
    """The recorded install matches this checkout (wheel sha, lock hash, commit) and the venv is still there."""
    if not saved:
        return False
    if any(saved.get(k) != want[k] for k in ("wheel_sha", "lock_sha", "commit", "venv")):
        return False
    venv = Path(want["venv"])
    return (venv / "bin" / "vllm").exists() and (venv / "bin" / "python").exists()


def marker_data(ckpt_dir: Path, model: str, sums: dict[str, str], list_sha: str,
                stats: dict[str, tuple[int, int]] | None = None) -> dict[str, Any]:
    """The verified marker. ``stats`` (name -> (size, mtime_ns)) must be taken before the files were hashed, so a file
    replaced during verification is never certified with its new size and mtime; without it the files are stat'ed now."""
    files = {}
    for name in sorted(sums):
        if stats is not None and name in stats:
            files[name] = list(stats[name])
        else:
            st = (ckpt_dir / name).stat()
            files[name] = [st.st_size, st.st_mtime_ns]
    return {"model": model, "list_sha256": list_sha, "files": files, "verified_at": int(time.time())}


def marker_ok(ckpt_dir: Path, model: str, sums: dict[str, str], list_sha: str) -> bool:
    """True when the marker records this model and checksum list and every file still has the recorded size and
    mtime. A trade-off for speed (a 115 GiB re-hash takes minutes): same-size, same-mtime corruption passes until
    ``--rehash``; a changed list, file set, size or mtime re-hashes."""
    m = read_json(ckpt_dir / VERIFIED_MARKER)
    files = m.get("files") if m else None
    if not m or m.get("model") != model or m.get("list_sha256") != list_sha or not isinstance(files, dict) or set(files) != set(sums):
        return False
    for name, rec in files.items():
        if not (isinstance(rec, (list, tuple)) and len(rec) == 2):
            return False  # a malformed record re-hashes
        size, mtime = rec
        try:
            st = (ckpt_dir / name).stat()
        except OSError:
            return False
        if st.st_size != size or st.st_mtime_ns != mtime:
            return False
    return True


class MarkerWriteError(OSError):
    """verify_checkpoint: every listed file hashed and matched, but the verified marker could not be written."""


def verify_checkpoint(ckpt_dir: Path, list_path: Path, say: Callable[[str], None] = print, model: str = "",
                      rehash: bool = False, trusted: Iterable[str] = ()) -> tuple[bool, list[str]]:
    """Hash every listed file (skipped when the marker is current, unless ``rehash``). (ok, missing-or-wrong files).
    ``trusted`` names files the caller hashed against this list itself just before (the migration's swapped-in files):
    they are checked present, not hashed again."""
    trusted = set(trusted)
    problem = checksum_list_problem(list_path)
    if problem:
        return False, [problem]
    sums, _ = parse_checksums(list_path)
    list_sha = sha256_file(list_path)
    if not rehash and marker_ok(ckpt_dir, model, sums, list_sha):
        say(f"checkpoint {ckpt_dir}: verified earlier ({len(sums)} files unchanged; --rehash hashes them again)")
        return True, []
    bad = []
    stats: dict[str, tuple[int, int]] = {}
    for i, (name, want) in enumerate(sorted(sums.items()), 1):
        p = ckpt_dir / name
        if not p.is_file():
            bad.append(f"{name}: missing")
            continue
        before = p.stat()  # stat before hashing; the marker records this, and the file is re-checked afterwards
        if name in trusted:
            stats[name] = (before.st_size, before.st_mtime_ns)
            continue
        say(f"  hashing {i}/{len(sums)} {name} ({gib(before.st_size)})")
        if sha256_file(p) != want:
            bad.append(f"{name}: sha256 differs")
            continue
        try:
            after = p.stat()
        except OSError:
            bad.append(f"{name}: changed while it was being verified")
            continue
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            bad.append(f"{name}: changed while it was being verified")
            continue
        stats[name] = (before.st_size, before.st_mtime_ns)
    if bad:
        try:
            (ckpt_dir / VERIFIED_MARKER).unlink()
        except OSError:
            pass
        return False, bad
    try:
        write_json(ckpt_dir / VERIFIED_MARKER, marker_data(ckpt_dir, model, sums, list_sha, stats))
    except OSError as e:
        if e.errno not in (errno.EROFS, errno.EACCES):
            # every file matched; only the marker failed. Still an OSError (merlin verify exits non-zero), but typed so a
            # caller can tell "verified, marker unwritten" from a read error during hashing.
            raise MarkerWriteError(e.errno, f"{ckpt_dir}: every file verified, but {VERIFIED_MARKER} could not be written "
                                   f"({e.strerror or e})") from e
        say(f"checkpoint {ckpt_dir}: verified, but {VERIFIED_MARKER} cannot be written there ({e.strerror}); later checks will rehash")
    return True, []


def checkpoint_missing(ckpt_dir: Path, list_path: Path) -> list[str]:
    sums, _ = parse_checksums(list_path)
    return [n for n in sums if not (ckpt_dir / n).is_file()]


# Files only the Merlin Qwen 4 pack carries (an upstream Qwen 4 folder has none): a folder holding any of them is a pack, to be
# verified against its list, whatever its config.json says.
QWEN4_PACK_ONLY = ("QUANT-NOTE.json", "qsa_kv_scales.json", "tokenizer-compat")


def qwen4_pack_variant(ckpt_dir: Path, model: str | None, repo: Path = REPO) -> str | None:
    """"fp8" or "bf16" when ``ckpt_dir``'s config.json is the one a shipped Qwen 4 pack list names (checkpoint.sha256 or
    checkpoint-bf16ple.sha256), else None."""
    cfg = Path(ckpt_dir) / "config.json"
    if not qwen4_model(model) or not cfg.is_file():
        return None
    digest = sha256_file(cfg)
    for variant, ple in (("fp8", None), ("bf16", "bf16")):
        lst = pack_checksum_list(model, repo, ple)
        if lst.is_file() and parse_checksums(lst)[0].get("config.json") == digest:
            return variant
    return None


def is_qwen4_pack(ckpt_dir: Path, model: str | None, repo: Path = REPO) -> bool:
    """A Merlin Qwen 4 pack folder (either PLE variant, complete or partial): its config.json is a shipped list's, or it holds a
    file only the pack carries. Everything else (an upstream Qwen 4 folder) has no list to verify against."""
    if not qwen4_model(model):
        return False
    return qwen4_pack_variant(ckpt_dir, model, repo) is not None or any((Path(ckpt_dir) / n).exists() for n in QWEN4_PACK_ONLY)


def local_qwen4_kind(ckpt_dir: Path, model: str | None, repo: Path = REPO) -> str | None:
    """"moe" / "dense" when ``ckpt_dir`` holds an official (upstream) Qwen 4 checkpoint (transformers
    PR 51678 names, launch.official_qwen4_kind) and ``model`` is flash-next, the recipe that serves it, or qwen4-35b-a3b.
    No release checksum list can name such a folder: setup takes it as a local copy, as is (nothing downloaded or hashed).
    A Merlin Qwen4-35B-A3B pack (either PLE variant) is not one: it is verified against its shipped list."""
    if model not in ("flash-next", *L.QWEN4_CHECKPOINTS):
        return None
    cfg = read_json(Path(ckpt_dir) / "config.json")
    if cfg is None or is_qwen4_pack(ckpt_dir, model, repo):
        return None
    # an earlier release's pack (either PLE variant, even a partial one holding none of QWEN4_PACK_ONLY) is migrated or
    # refused, never served as an upstream folder
    if any(previous_release_pack(model, ckpt_dir, p, repo) for p in (None, "bf16")):
        return None
    return L.official_qwen4_kind(cfg)


def local_qwen4_note(ckpt_dir: Path, kind: str) -> str:
    return (f"local official Qwen 4 {kind} checkpoint: no release checksum list names it, so setup neither downloads "
            f"nor verifies it (served as it is; see {L.QWEN4_DOC})")


def folder_conflict(ckpt_dir: Path, model: str, repo: Path = REPO, ple: str | None = None) -> str | None:
    """Why ``ckpt_dir`` must not receive the FP8 checkpoint of ``model``: it holds another checkpoint (its config.json
    or verified marker belongs to another model, or to no known revision) or an INT6 overlay. None when the folder is
    empty, missing, or this checkpoint's."""
    if not ckpt_dir.is_dir():
        return None
    if (ckpt_dir / PP.OVERLAY_MARKER).is_file():
        m = PP.read_overlay_marker(ckpt_dir)
        a_an = "an INT6" if marker_kind(m) == "int6" else f"a {overlay_label(m)}"
        base = f"; its FP8 checkpoint is {m['base']}" if m and isinstance(m.get("base"), str) else ""
        return f"holds {a_an} overlay (links over another folder), not a checkpoint{base}"
    key = model
    m = read_json(ckpt_dir / VERIFIED_MARKER)
    if m and m.get("model") and m["model"] != key:
        return f"holds a verified {m['model']} checkpoint"
    if previous_release_pack(model, ckpt_dir, ple, repo):
        return None  # an earlier release's pack of this model: migrated in place (migrate_pack)
    cfg = ckpt_dir / "config.json"
    if cfg.is_file() and local_qwen4_kind(ckpt_dir, model, repo):
        return None  # a local Qwen 4 copy is this recipe's to serve
    other = None if pack_variant(model, ple) else "bf16"
    if qwen4_model(model) and previous_release_pack(model, ckpt_dir, other, repo):
        # an earlier release's pack of the other PLE variant: --ple names the variant it migrates to
        theirs, mine = ("bf16", "fp8") if other else ("fp8", "bf16")
        return (f"holds the Merlin {previous_release_pack(model, ckpt_dir, other, repo)} {theirs.upper()} PLE pack of {model}, "
                f"not the {mine.upper()} one chosen (--ple {theirs} migrates it in place to this release; choose another "
                "folder for the other pack)")
    held = qwen4_pack_variant(ckpt_dir, model, repo)
    if held and ple in ("fp8", "bf16") and held != ple:
        return (f"holds the {held.upper()} PLE pack of {model}, not the {ple.upper()} one chosen "
                f"(--ple {held} serves it; choose another folder for the other pack)")
    if cfg.is_file():
        digest = sha256_file(cfg)
        lists = [(o, checksum_list(o, repo)) for o in MODELS]
        lists += [(o, qwen4_bf16_list(o, repo)) for o in MODELS if qwen4_model(o)]
        owners = [o for o, lst in lists if lst.is_file() and parse_checksums(lst)[0].get("config.json") == digest]
        if key in owners:
            return None
        if owners:
            return f"holds a {' / '.join(owners)} checkpoint (its config.json)"
        return "holds a checkpoint that is not this release's revision of any Merlin model (its config.json matches none)"
    return None


# --------------------------------------------------------------------------------------------
# In-place upgrade of an earlier release's pack
# --------------------------------------------------------------------------------------------
# An earlier Merlin release's pack of the same model (its checksum list ships in models/<model>/previous/<label>-<list>) is
# migrated in place: the files this release changed or lacks are fetched at the pinned revision into MIGRATE_TMP, verified,
# then swapped in; the earlier versions, and the files this release no longer ships, move (a rename on the same
# filesystem, no extra space) into .merlin-previous-<label>/. A rerun resumes. Any other folder keeps folder_conflict's refusal.
PREVIOUS_LISTS = "previous"
MIGRATE_TMP = ".merlin-migrate-tmp"
MIGRATE_STATE = "migrate.json"
MIGRATE_MARGIN = 1 << 30  # free space kept beyond the fetch (hf's partial files, metadata)


def previous_dir_name(label: str) -> str:
    return f".merlin-previous-{label}"


def previous_lists(model: str, ple: str | None = None, repo: Path = REPO) -> list[tuple[str, Path]]:
    """(label, list) of the earlier releases' checksum lists of ``model``'s pack ``ple`` selects, newest label first."""
    name = pack_checksum_list(model, repo, ple).name
    d = checksum_list(model, repo).parent / PREVIOUS_LISTS
    if not d.is_dir():
        return []
    # "*-checkpoint.sha256" never takes a "*-checkpoint-bf16ple.sha256" list (nor the reverse): the glob keeps variants apart
    out = [(p.name[: -len(name) - 1], p) for p in d.glob(f"*-{name}") if p.name[: -len(name) - 1]]
    # a total key: numeric parts compare as numbers, any other part as text after them ("3.0.2.5-rc1" vs "3.0.2.5" never
    # compares an int with a str)
    return sorted(out, key=lambda x: [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"[.]", x[0])],
                  reverse=True)


def _migrate_state(folder: Path) -> dict[str, Any] | None:
    return read_json(Path(folder) / MIGRATE_TMP / MIGRATE_STATE)


def previous_release_pack(model: str, folder: Path, ple: str | None = None, repo: Path = REPO) -> str | None:
    """The earlier release label (e.g. "3.0.2.5") when ``folder`` holds that release's pack of ``model`` (the one ``ple``
    selects), recognised by its config.json against the shipped previous lists, or a migration of it this tool started
    and did not finish; else None (nothing to migrate: an empty or current folder, another model's, an unknown one)."""
    folder = Path(folder)
    if model not in RECIPE or not folder.is_dir() or (folder / PP.OVERLAY_MARKER).is_file():
        return None
    m = read_json(folder / VERIFIED_MARKER)
    if m and m.get("model") and m["model"] != model:
        return None
    st = _migrate_state(folder)
    lists = previous_lists(model, ple, repo)
    if st and st.get("model") == model and (st.get("ple") or None) == (ple if pack_variant(model, ple) else None) \
            and any(lab == st.get("previous") for lab, _ in lists):
        return str(st["previous"])
    cfg = folder / "config.json"
    if not cfg.is_file():
        return None
    digest = sha256_file(cfg)
    for lab, lst in lists:
        if parse_checksums(lst)[0].get("config.json") == digest:
            return lab
    return None


@dataclass
class MigrationPlan:
    fetch: list[str]  # files fetched at the pinned revision (changed since the earlier release, or missing)
    stale: list[str]  # the earlier release's files this release does not ship (moved to the previous folder)
    keep: list[str]  # files already this release's (unchanged since the earlier one, or swapped in by an earlier run)
    fetch_bytes: int  # bytes to fetch (with sizes_known False, estimated from the earlier versions in the folder)
    previous: str  # the earlier release label
    revision: str  # the pinned revision fetched from
    sizes_known: bool = True
    moved_bytes: int = 0  # bytes of the earlier files moved into the previous folder (changed versions + stale)
    moved_files: int = 0
    pending_bytes: int = 0  # fetch bytes still to download (fetch_bytes less what MIGRATE_TMP already holds)
    pending_files: int = 0  # fetch files not yet whole in MIGRATE_TMP (by size; their hash is checked before the swap)


def _pack_file_sizes(model: str, revision: str, ple: str | None, repo: Path) -> dict[str, int] | None:
    info = hf_info(hf_repo(model, repo, ple), revision)
    return info.sizes if info else None


def migration_plan(model: str, folder: Path, ple: str | None = None, repo: Path = REPO,
                   sizes: dict[str, int] | None = None) -> MigrationPlan:
    """What migrating ``folder`` (an earlier release's pack, previous_release_pack) to this release's pinned pack does.
    From the lists alone (no file is hashed here; the swapped-in files are verified as they arrive and the whole folder
    after). ``sizes`` (name -> bytes of this release's files) defaults to the Hugging Face API at the pinned revision; without
    it (offline) the fetch size is estimated from the earlier versions' sizes in the folder and sizes_known is False."""
    folder = Path(folder)
    label = previous_release_pack(model, folder, ple, repo)
    if label is None:
        raise SetupError(f"{folder} does not hold an earlier release's {model} pack; nothing to migrate")
    lst = pack_checksum_list(model, repo, ple)
    new, _ = parse_checksums(lst)
    old, _ = parse_checksums(dict(previous_lists(model, ple, repo))[label])
    revision = pinned_revision(model, repo, None, ple)
    if not revision:
        raise SetupError(f"{model} has no pinned revision in this release; nothing to migrate to")
    prev = folder / previous_dir_name(label)
    tmp = folder / MIGRATE_TMP
    fetch, keep = [], []
    for name in sorted(new):
        dest = folder / name
        if dest.is_file() and dest.is_symlink():
            fetch.append(name)  # migrate_pack refuses symlinked packs before anything changes
        elif dest.is_file() and old.get(name) == new[name]:
            keep.append(name)  # unchanged since the earlier release
        elif dest.is_file() and ((prev / name).is_file() or name not in old) and sha256_file(dest) == new[name]:
            # swapped in by an earlier run (interrupted, or finished then rolled back by copying files back): only the
            # file's hash says it is this release's, journal or not (a stale prev/name from a copy-back roll-back must not
            # mark an old file as swapped). A name the earlier release never had has no prev/name: its hash alone decides.
            keep.append(name)
        else:
            fetch.append(name)
    stale = sorted(n for n in old if n not in new and (folder / n).is_file())
    if sizes is None:
        sizes = _pack_file_sizes(model, revision, ple, repo)
    known = sizes is not None and all(n in sizes for n in fetch)
    if known:
        fetch_bytes = sum(int(sizes[n]) for n in fetch)
    else:  # the rotated pack keeps every tensor's shape: the earlier versions' sizes are the estimate
        fetch_bytes = sum((folder / n).stat().st_size for n in fetch if (folder / n).is_file())
    have = sum((tmp / n).stat().st_size for n in fetch if (tmp / n).is_file())
    done = [n for n in fetch if (tmp / n).is_file() and (not known or (tmp / n).stat().st_size == int(sizes[n]))]
    moving = [folder / n for n in fetch if (folder / n).is_file()] + [folder / n for n in stale]
    return MigrationPlan(fetch, stale, keep, fetch_bytes, label, revision, known,
                         sum(p.stat().st_size for p in moving), len(moving), max(0, fetch_bytes - have),
                         len(fetch) - len(done))


def _hf_fetch(model: str, revision: str, ple: str | None, repo: Path, env: dict[str, str] | None,
              runner: Callable[..., int]) -> Callable[[str, Path], None]:
    """The default fetch: ``hf download <repo> <file> --revision <pin> --local-dir <dest>`` (the hf tool setup installs)."""
    env = dict(os.environ if env is None else env)
    hf: list[Path] = []

    def fetch(rel: str, dest: Path) -> None:
        if not hf:
            hf.append(hf_tool(repo, env, runner))
        rc = runner([str(hf[0]), "download", hf_repo(model, repo, ple), rel, "--revision", revision, "--local-dir", str(dest)],
                    env={**env, "HF_HUB_DISABLE_TELEMETRY": "1"})
        if rc != 0:
            raise SetupError(f"hf download {rel} failed (rc {rc}); run again: the migration resumes, files already fetched stay")
    return fetch


def migrate_pack(model: str, folder: Path, ple: str | None = None, *, yes: bool = False, dry_run: bool = False,
                 fetch: Callable[[str, Path], None] | None = None, repo: Path = REPO, say: Callable[[str], None] = print,
                 ask: Callable[[str], str] | None = None, sizes: dict[str, int] | None = None,
                 free: Callable[[Path], int | None] = disk_free, env: dict[str, str] | None = None,
                 runner: Callable[..., int] | None = None) -> int:
    """Migrate ``folder`` (previous_release_pack) in place to this release's pinned pack of ``model``; returns an exit
    code (0 done, or the plan shown under ``dry_run``; 1 refused, stopped or short of space). The plan is shown first and
    asked about unless ``yes``. Fetches go to MIGRATE_TMP and are each checked against this release's list before
    anything in the folder moves; config.json is swapped last, so until then the folder still reads as the earlier pack
    and a rerun resumes. Nothing is deleted: the earlier files end in .merlin-previous-<label>/."""
    folder = Path(folder)
    if dry_run:
        return _migrate_pack(model, folder, ple, yes, True, fetch, repo, say, ask, sizes, free, env, runner)
    with _download_lock(folder) as mine:  # the lock hf_download takes: one pull / setup per folder at a time
        if mine is False:
            say(f"FAIL lock: another ./setup.sh or merlin pull is downloading into or migrating {folder}; wait for it to "
                "finish, then run again. Nothing changed.")
            return 1
        if mine is not True:  # None: the lock file can't be created; never migrate without it
            say(f"FAIL lock: the migration lock {folder}/.cache/huggingface/download/.merlin-download.lock cannot be created "
                "(a read-only or full folder?); the migration runs only while it holds that lock. Make the folder writable "
                "and run again. Nothing changed.")
            return 1
        return _migrate_pack(model, folder, ple, yes, False, fetch, repo, say, ask, sizes, free, env, runner)


def _staging_problem(folder: Path, tmp: Path, prev: Path, model: str, ple: str | None, plan: "MigrationPlan") -> str | None:
    """Why the staging folder (MIGRATE_TMP) or the previous folder can't be used, or None: neither may be a symlink, and an
    existing MIGRATE_TMP is ours only when it is empty or holds this migration's journal (same model, pack, earlier release
    and pinned revision), so a rerun resumes and nothing foreign is written into or removed."""
    for d in (tmp, prev):
        if d.is_symlink():
            return f"{d} is a symbolic link; remove the link (or migrate a fresh folder) and run again"
        if d.exists() and not d.is_dir():
            return f"{d} exists and is not a folder; move it away and run again"
    if not tmp.is_dir():
        return None
    st = _migrate_state(folder)
    want = {"model": model, "ple": ple if pack_variant(model, ple) else None, "previous": plan.previous, "revision": plan.revision}
    if st is None:
        if any(tmp.iterdir()):
            return f"{tmp} exists and holds files this tool's migration journal does not account for; move it away and run again"
        return None
    if any(st.get(k) != v for k, v in want.items()):
        return (f"{tmp} holds another migration's journal ({st.get('model')} {st.get('previous')} -> "
                f"{str(st.get('revision'))[:7]}, this one pins {plan.revision[:7]}); move it away and run again")
    return None


def _clean_staging(tmp: Path, names: Iterable[str]) -> bool:
    """Remove only what the migration wrote in MIGRATE_TMP: its fetched files (normally already swapped out), its journal and
    hf download's own .cache metadata, then the folders left empty. True when anything else is left (it stays)."""
    for n in names:
        with contextlib.suppress(OSError):
            (tmp / n).unlink()
    with contextlib.suppress(OSError):
        (tmp / MIGRATE_STATE).unlink()
    hfc = tmp / ".cache" / "huggingface"
    if hfc.is_dir() and not hfc.is_symlink() and not (tmp / ".cache").is_symlink():
        shutil.rmtree(hfc, ignore_errors=True)
    dirs = sorted((p for p in tmp.rglob("*") if p.is_dir() and not p.is_symlink()), key=lambda p: len(p.parts), reverse=True)
    for d in [*dirs, tmp]:
        with contextlib.suppress(OSError):
            d.rmdir()  # empty folders only
    return tmp.exists()


def _symlinked_pack_files(folder: Path, names: Iterable[str]) -> list[str]:
    return sorted(n for n in names if (folder / n).is_symlink())


def _retired_pack_docs(folder: Path, new: dict[str, str]) -> list[str]:
    """The earlier revision's own checksum lists and README (no list names them) that this release's list doesn't:
    left in place, ``sha256sum -c checkpoint.sha256`` would check the folder against the earlier release."""
    return sorted(p.name for p in folder.iterdir() if p.is_file() and not p.is_symlink() and p.name not in new
                  and (p.name == "README.md" or (p.name.startswith("checkpoint") and p.name.endswith(".sha256"))))


def _migrate_move(src: Path, dst: Path) -> None:
    """``os.replace`` for the migration: an OSError (a read-only or busy file) becomes a SetupError saying the run resumes."""
    try:
        os.replace(src, dst)
    except OSError as e:
        raise SetupError(f"cannot move {src} to {dst} ({e.strerror or e}); close whatever uses it (or make it writable) and "
                         "run again: the migration resumes where it stopped") from e


def _keep_aside(src: Path, keep: Path) -> None:
    """Move ``src`` to ``keep``, or to ``keep``.<n> (the first free n) when ``keep`` is taken: nothing is overwritten."""
    try:
        keep.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SetupError(f"cannot create {keep.parent} ({e.strerror or e}); make the folder writable and run again: the "
                         "migration resumes where it stopped") from e
    dst, n = keep, 0
    while dst.exists() or dst.is_symlink():
        n += 1
        dst = keep.with_name(f"{keep.name}.{n}")
    _migrate_move(src, dst)


def _migrate_pack(model: str, folder: Path, ple: str | None, yes: bool, dry_run: bool,
                  fetch: Callable[[str, Path], None] | None, repo: Path, say: Callable[[str], None],
                  ask: Callable[[str], str] | None, sizes: dict[str, int] | None, free: Callable[[Path], int | None],
                  env: dict[str, str] | None, runner: Callable[..., int] | None) -> int:
    plan = migration_plan(model, folder, ple, repo, sizes)
    lst = pack_checksum_list(model, repo, ple)
    new, _ = parse_checksums(lst)
    prev, tmp = folder / previous_dir_name(plan.previous), folder / MIGRATE_TMP
    fetch_size = gib(plan.fetch_bytes) if plan.sizes_known else f"about {gib(plan.fetch_bytes)} (estimated: the Hugging Face API was not reachable)"
    say(f"pull: {folder} holds the Merlin {plan.previous} pack of {model}; this release pins {hf_repo(model, repo, ple)} @ "
        f"{plan.revision[:7]}. It is migrated in place:")
    if plan.pending_files < len(plan.fetch) or plan.pending_bytes < plan.fetch_bytes:  # a resumed run: what is left
        left = gib(plan.pending_bytes) if plan.sizes_known else f"about {gib(plan.pending_bytes)}"
        say(f"  fetch   {plan.pending_files} more files, {left} (of {len(plan.fetch)} files, {fetch_size}; the rest are in "
            f"{MIGRATE_TMP}/ from an earlier run), each verified, then swapped in")
    else:
        say(f"  fetch   {len(plan.fetch)} files, {fetch_size}, into {MIGRATE_TMP}/, each verified, then swapped in")
    say(f"  keep    {len(plan.keep)} files (the same in both releases)")
    say(f"  move    {plan.moved_files} files, {gib(plan.moved_bytes)} ({plan.moved_files - len(plan.stale)} "
        f"earlier versions of the fetched files and {len(plan.stale)} files this release no longer ships) into "
        f"{previous_dir_name(plan.previous)}/ (a rename: no extra space); nothing is deleted")
    say(f"  after   delete them with: rm -rf {shlex.quote(str(prev))}   (or move them back to roll back to {plan.previous})")
    need = plan.pending_bytes + MIGRATE_MARGIN
    have = free(folder)
    if have is not None and have < need:
        say(f"FAIL disk: {gib(have)} free on {folder}'s filesystem; the migration needs {gib(need)} "
            f"({gib(plan.pending_bytes)} to fetch + {gib(MIGRATE_MARGIN)} margin). Free space there and run again; nothing changed.")
        return 1
    old, _ = parse_checksums(dict(previous_lists(model, ple, repo))[plan.previous])
    links = _symlinked_pack_files(folder, set(new) | set(old))
    if links:
        say(f"FAIL symlinks: {folder} holds pack files that are symbolic links ({', '.join(links[:5])}"
            f"{', ...' if len(links) > 5 else ''}); moving them would leave links that point nowhere. Replace each link with "
            "the file it points to (or download into a fresh folder with --models-dir), then run again. Nothing changed.")
        return 1
    staging = _staging_problem(folder, tmp, prev, model, ple, plan)
    if staging:
        say(f"FAIL staging: {staging}. Nothing changed.")
        return 1
    if dry_run:
        say("Dry run: nothing fetched or moved.")
        return 0
    if not yes:
        if ask is None:
            say("pull: the migration needs a yes: run again with --yes, or answer its question in a terminal; nothing changed.")
            return 1
        reply = ask("Migrate this folder in place as above? (y/n) ").strip().lower() or "y"
        if reply not in ("y", "yes"):
            say("pull: stopped; nothing changed.")
            return 1
    if not tmp.is_dir():
        tmp.mkdir()  # exclusive: an existing one was accepted above only with this migration's own journal (or empty)
    write_json(tmp / MIGRATE_STATE, {"model": model, "ple": ple if pack_variant(model, ple) else None,
                                      "previous": plan.previous, "revision": plan.revision})
    get = fetch or _hf_fetch(model, plan.revision, ple, repo, env, runner or sh)
    clear_partial_downloads(tmp)  # an interrupted earlier fetch's *.incomplete leftovers (never resumed by hf, uncounted)
    for name in plan.fetch:
        t = tmp / name
        if t.is_file() and sha256_file(t) == new[name]:
            continue  # fetched and whole in an earlier run
        if t.exists():
            t.unlink()
        get(name, tmp)
        if not t.is_file() or sha256_file(t) != new[name]:
            with contextlib.suppress(OSError):
                t.unlink()
            raise SetupError(f"{name}: the fetched file does not match {lst.name}; run again (the migration resumes)")
    # every fetched file is whole: swap them in (config.json last), moving the earlier versions aside
    prev.mkdir(exist_ok=True)
    for extra in (VERIFIED_MARKER,):
        if (folder / extra).is_file():
            _keep_aside(folder / extra, prev / extra)

    swapped: set[str] = set()  # verified in tmp by this run, then renamed into place

    def swap(name: str) -> None:
        t, dest, keep = tmp / name, folder / name, prev / name
        if not t.is_file():
            return  # swapped in by an earlier run
        # the earlier release's copy moves aside (never overwritten: an earlier copy there, from a copy-back roll-back, gets
        # keep.<n>). A name the earlier release never had is not backed up: the previous folder holds only its files. Should
        # such a name hold something else than this release's file (the plan keeps it when it does), it is still set aside
        # rather than overwritten: nothing is deleted.
        if dest.is_file() and (name in old or sha256_file(dest) != new[name]):
            _keep_aside(dest, keep)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise SetupError(f"cannot create {dest.parent} ({e.strerror or e}); make the folder writable and run again: the "
                             "migration resumes where it stopped") from e
        _migrate_move(t, dest)
        swapped.add(name)
    for name in plan.fetch:
        if name != "config.json":
            swap(name)
    for name in plan.stale:
        _keep_aside(folder / name, prev / name)
    for name in _retired_pack_docs(folder, new):
        _keep_aside(folder / name, prev / name)
    if "config.json" in plan.fetch:
        swap("config.json")
    left = _clean_staging(tmp, plan.fetch)
    if left:
        say(f"NOTE {tmp} keeps content this migration did not write; it was left in place")
    # the swapped-in files were hashed in tmp moments ago (a rename keeps their bytes): only the kept ones are hashed here
    ok, bad = verify_checkpoint(folder, lst, say=say, model=model, rehash=True, trusted=swapped)
    if not ok:
        raise SetupError(f"checkpoint verification failed in {folder} after the migration:\n  " + "\n  ".join(bad)
                         + "\n  delete the listed files and run again (hf download fetches them anew)")
    say(f"pull: migrated {folder} to this release's pack ({len(new)} files verified); the {plan.previous} files are in "
        f"{prev} ({gib(plan.moved_bytes)}): rm -rf {shlex.quote(str(prev))} deletes them")
    return 0

# --------------------------------------------------------------------------------------------
# The INT6 PLE pack and the overlay
# --------------------------------------------------------------------------------------------
def overlay_sources(model: str, base: Path, pack: Path, repo: Path = REPO, kind: str = "int6") -> PP.Sources:
    lst, plst = checksum_list(model, repo), pack_list(repo, kind)
    return PP.Sources(model=model, base=base, pack=pack, base_files=sorted(parse_checksums(lst)[0]),
                      base_list_sha256=sha256_file(lst), pack_list_sha256=sha256_file(plst),
                      pack_files=sorted(parse_checksums(plst)[0]), kind=kind)


def pack_marker_ok(pack: Path, repo: Path = REPO, kind: str = "int6") -> bool:
    plst = pack_list(repo, kind)
    return plst.is_file() and marker_ok(pack, PP.PACKS[kind].marker_model, parse_checksums(plst)[0], sha256_file(plst))


def overlay_reason(model: str, out: Path, repo: Path = REPO, kind: str | None = None) -> str | None:
    """Why the PLE overlay ``out`` cannot be served as ``model`` (None when it can): not an overlay (of ``kind``, else the
    pack its marker names), built for another model, its base or pack not verified (current marker), or stale against them
    (ple_pack.overlay_problems)."""
    m = PP.read_overlay_marker(out)
    if m is None or (kind is not None and marker_kind(m) != kind):
        want = kind or "int6"
        a_an = "an INT6" if want == "int6" else f"a {want.upper()}"
        why = f"no {PP.OVERLAY_MARKER}" if m is None else f"it is the {overlay_label(m)} one"
        return f"{out} is not {a_an} overlay ({why}); setup builds one: ./setup.sh --model {model} --ple {want}"
    kind = marker_kind(m)
    if m.get("model") != model:
        return f"{out} is the {kind.upper()} overlay of {m.get('model')}, not {model}"
    base, pack = Path(str(m.get("base"))), Path(str(m.get("pack")))
    fix = f"merlin pull {model} --models-dir {shlex.quote(str(base))} --ple {kind} rebuilds it"
    lst = checksum_list(model, repo)
    if not marker_ok(base, model, parse_checksums(lst)[0], sha256_file(lst)):
        return f"its FP8 base {base} is not verified as {model} (no current marker); {fix}"
    if not pack_marker_ok(pack, repo, kind):
        return f"its {kind.upper()} pack {pack} is not verified (no current marker); {fix}"
    probs = PP.overlay_problems(out, overlay_sources(model, base, pack, repo, kind))
    if probs:
        return f"{out} is stale ({'; '.join(probs[:3])}); {fix}"
    return None


def pack_item(a: Answers, repo: Path, table: dict[str, Any], fetch: Callable[[str], bytes] | None,
              online: bool) -> tuple[Download, bool, int | None]:
    """The pack's plan line: (item, needs download, remaining bytes or None when unknown)."""
    kind = overlay_kind(a.model, a.ple_table) or "int6"
    d, e = a.pack_dir(), pack_entry(table, kind) or {}
    sums, rev = parse_checksums(pack_list(repo, kind))
    missing = [n for n in sums if not (d / n).is_file()]
    what = f"{kind.upper()} PLE pack (Flash-Next family)"
    if not missing:
        return Download(what, str(d), 0, "models", "present; verified before the overlay is built"), False, 0
    if pack_pending(e):
        return (Download(what, f"local copy only -> {d}", None, "models", pack_not_published_msg(d, kind)), True, None)
    rev = rev or e.get("revision")
    present = sum((d / n).stat().st_size for n in sums if (d / n).is_file())
    remaining = max(0, int(e.get("bytes") or 0) - present) if e.get("bytes") else None
    note = f"{e.get('files', len(sums))} files, {gib(e.get('bytes'))} in all, once for every family member using {d}"
    return Download(what, f"hf download {e['repo']} --revision {rev} -> {d}", remaining, "models", note), True, remaining


def pack_not_published_msg(d: Path, kind: str = "int6") -> str:
    p = PP.PACKS[kind]
    return (f"the {kind.upper()} PLE pack is not on Hugging Face yet; put a local copy (the files {p.list_path} lists) in {d} "
            f"({p.dir_env}=<folder> names another place)")


def pack_dir_conflict(d: Path, kind: str) -> str | None:
    """Why ``d`` must not receive the ``kind`` pack (a *_PACK_DIR naming a folder that is something else): an overlay, a
    folder verified as another model or pack, or the other pack's files. None when it is missing, empty or this pack's."""
    if (d / PP.OVERLAY_MARKER).is_file():
        return f"{d} holds a PLE overlay (links over another folder)"
    held = (read_json(d / VERIFIED_MARKER) or {}).get("model")
    if held and held != PP.PACKS[kind].marker_model:
        return f"{d} holds the verified {held}"
    other = [p.key for p in PP.PACKS.values() if p.key != kind and (d / p.manifest).is_file()]
    return f"{d} holds the {other[0].upper()} PLE pack" if other else None


def pull_pack(repo: Path, a: Answers, env: dict[str, str], table: dict[str, Any], rehash: bool = False,
              runner: Callable[..., int] | None = None) -> None:
    """--ple int6 / bf16 (Flash-Next): the pack into its shared folder (once), verified against models/flash-next/ple-<kind>-pack.sha256."""
    runner = runner or sh
    kind = overlay_kind(a.model, a.ple_table) or "int6"
    label = kind.upper()
    d, e, lst = a.pack_dir(), pack_entry(table, kind) or {}, pack_list(repo, kind)
    clash = pack_dir_conflict(d, kind)
    if clash:
        raise SetupError(f"{clash}, not the {label} PLE pack; nothing downloaded there. Choose another folder with "
                         f"{PP.PACKS[kind].dir_env}=<folder>")
    if checkpoint_missing(d, lst):
        if pack_pending(e):
            raise SetupError(pack_not_published_msg(d, kind))
        _, rev = parse_checksums(lst)
        rev = rev or e.get("revision")
        if not rev:
            raise SetupError(f"the {label} PLE pack has no pinned revision (record it in release/download-sizes.json); nothing downloaded")
        hf = hf_tool(repo, env, runner)
        d.mkdir(parents=True, exist_ok=True)
        rc = hf_download(hf, e["repo"], rev, d, env, runner)
        if rc != 0:
            raise SetupError(f"hf download of the {label} PLE pack failed (rc {rc}); run again: finished files stay, partial ones start over")
    ok, bad = verify_checkpoint(d, lst, model=PP.PACKS[kind].marker_model, rehash=rehash)
    if not ok:
        raise SetupError(f"{label} PLE pack verification failed in {d}:\n  " + "\n  ".join(bad)
                         + "\n  delete the listed files and run again")
    print(f"setup: {label} PLE pack verified in {d}", flush=True)


def build_int6_overlay(repo: Path, a: Answers) -> Path:
    """The overlay ``<base>-int6`` (``-bf16``) over the verified base and pack (built, rebuilt when stale, or kept when current)."""
    out, kind = a.checkpoint_dir(), overlay_kind(a.model, a.ple_table) or "int6"
    try:
        how = PP.build_overlay(out, overlay_sources(a.model, a.base_dir(), a.pack_dir(), repo, kind))
    except PP.PackError as e:
        raise SetupError(f"--ple {kind}: {e}; the FP8 checkpoint is unchanged") from None
    print(f"setup: {kind.upper()} overlay {how}: {out} (FP8 {a.base_dir()} + pack {a.pack_dir()})", flush=True)
    return out


# --------------------------------------------------------------------------------------------
# Download plan and disk
# --------------------------------------------------------------------------------------------
@dataclass
class Download:
    what: str
    source: str
    bytes: int | None  # None = unknown, 0 = nothing to fetch
    where: str  # "repo" or "models"
    note: str = ""
    work: bool = False  # nothing to download, but local work still to do (links or copies)


@dataclass
class DiskNeed:
    path: Path
    bytes: int
    what: str


@dataclass
class DownloadPlan:
    items: list[Download] = field(default_factory=list)
    need_install: bool = False
    need_checkpoint: bool = False
    revision: str | None = None  # the checkpoint revision hf download is pinned to
    disk: list[DiskNeed] = field(default_factory=list)

    def known_total(self) -> int:
        return sum(d.bytes or 0 for d in self.items)

    def unknown(self) -> int:
        return sum(1 for d in self.items if d.bytes is None)

    def pending(self) -> bool:
        return any(d.bytes is None or d.bytes > 0 or d.work for d in self.items)


@dataclass
class HfInfo:
    bytes: int
    files: int
    sha: str | None
    sizes: dict[str, int]


def hf_info(repo_id: str, revision: str | None, fetch: Callable[[str], bytes] | None = None, timeout: float = 10) -> HfInfo | None:
    """Sizes, file count and resolved commit of a Hugging Face repository (its API); None when unreachable or gated
    without HF_TOKEN."""
    url = f"https://huggingface.co/api/models/{repo_id}" + (f"/revision/{revision}" if revision else "") + "?blobs=true"
    try:
        if fetch is None:
            req = urllib.request.Request(url, headers={"User-Agent": "merlin-setup"})
            tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if tok:
                req.add_header("Authorization", f"Bearer {tok}")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        else:
            raw = fetch(url)
        d = json.loads(raw)
        sib = d.get("siblings") or []
        sizes = {s["rfilename"]: int((s.get("lfs") or {}).get("size") or s.get("size") or 0) for s in sib}
        total = sum(sizes.values())
        return HfInfo(total, len(sib), d.get("sha"), sizes) if total else None
    except Exception:  # noqa: BLE001 - any network / JSON failure means "use the table"
        return None


# --------------------------------------------------------------------------------------------
# Qwen 4: build one PLE pack from the other installed one (tools/merlin/ple_reuse.py)
# --------------------------------------------------------------------------------------------
def _ple_name(ple: str | None) -> str:
    return "BF16" if ple == "bf16" else "FP8"


def ple_reuse_move(a: Answers, repo: Path = REPO) -> str | None:
    """When the folder this run would fill holds the other PLE pack of the Qwen 4 model and --models-dir was not given on
    this command line, move the target to that pack's sibling (``<base>-ple-bf16`` / ``<base>``): a folder holds one pack.
    Returns the line to show (None: nothing moved). An explicit --models-dir keeps folder_conflict's refusal."""
    import ple_reuse as PR
    if not qwen4_model(a.model) or a.models_dir_given:
        return None
    base = a.base_dir()
    want = PR.norm(a.ple_table)
    theirs = PR.other(want)
    if not base.is_dir() or previous_release_pack(a.model, base, pack_variant(a.model, a.ple_table), repo):
        return None
    try:
        held = qwen4_pack_variant(base, a.model, repo) or (theirs if PR._verified_as(base, a.model, theirs, repo) else None)
    except (OSError, SetupError):
        return None
    if held != theirs:
        return None
    dst = PR.sibling_dir(base, want)
    a.ple_moved_from, a.models_dir = str(base), str(dst)
    return (f"{base} holds the {_ple_name(theirs)} PLE pack of {a.model}; the {_ple_name(want)} one goes to {dst} "
            "(--models-dir chooses another folder)")


def ple_reuse_candidates(a: Answers) -> list[Path]:
    """Where the other PLE pack may be installed: --reuse-from alone when given, else the folder the target moved from, the
    target's sibling and the default folder (and its sibling)."""
    import ple_reuse as PR
    if a.ple_reuse_from:
        return [Path(a.ple_reuse_from).expanduser()]
    theirs = PR.other(a.ple_table)
    dflt = Path(default_dir(a.model)).expanduser()
    out = [Path(a.ple_moved_from)] if a.ple_moved_from else []
    base = a.base_dir()
    out += [PR.sibling_dir(base, theirs)]
    for suf in PR.SIBLING_SUFFIX.values():  # a target moved from an un-suffixed folder: that folder, on a resumed run too
        if base.name.endswith(suf) and len(base.name) > len(suf):
            out.append(base.with_name(base.name[: -len(suf)]))
    out += [dflt, PR.sibling_dir(dflt, theirs)]
    return out


def ple_reuse_source(a: Answers, repo: Path = REPO) -> Path | None:
    """The installed, verified folder of the other PLE pack this run builds from (None: a full download)."""
    import ple_reuse as PR
    if not qwen4_model(a.model) or a.ple_no_reuse:
        return None
    return PR.find_source(a.model, PR.norm(a.ple_table), a.base_dir(), repo, ple_reuse_candidates(a))


def ple_reuse_problem(a: Answers, repo: Path = REPO) -> "Problem | None":
    """--reuse-from DIR that does not hold a verified pack of the other PLE table of this model."""
    import ple_reuse as PR
    if not a.ple_reuse_from or not qwen4_model(a.model) or ple_reuse_source(a, repo):
        return None
    theirs = _ple_name(PR.other(a.ple_table))
    return Problem("FAIL", "reuse", f"--reuse-from {a.ple_reuse_from}: not a verified {theirs} PLE pack of {a.model}",
                   f"name the folder of the installed {theirs} pack (verified by an earlier ./setup.sh or merlin pull), or drop --reuse-from")


def _reuse_item(model: str, ckpt_dir: Path, src: Path, repo: Path, table: dict[str, Any], fetch: Callable[[str], bytes] | None,
                online: bool, ple: str | None, what: str, sums: dict[str, str]) -> tuple[Download, bool, str | None, int | None]:
    """checkpoint_item's line for a pack built from the other installed one: links (no download) + the differing files."""
    import ple_reuse as PR
    ck = variant_entry(model, table, ple)
    rev = pinned_revision(model, repo, table, ple)
    pend = pending_publication(model, repo, table, ple)
    info = hf_info(ck["repo"], rev or ck.get("branch"), fetch) if online and not pend else None
    if rev is None and info is not None and info.sha:
        rev = info.sha
    p = PR.plan(model, PR.norm(ple), src, ckpt_dir, repo, sizes=info.sizes if info else None, table=table)
    lk, fe = PR.pending(p)
    if info is not None and all(n in info.sizes for n in fe):
        remaining = sum(info.sizes[n] for n in fe)
    else:
        have = sum((ckpt_dir / n).stat().st_size for n in p.fetch if (ckpt_dir / n).is_file())
        remaining = max(0, p.fetch_bytes - have) if fe else 0
    est = "" if p.sizes_known or info is not None else " (estimated)"
    blocked = PR.link_blocked(p)  # same filesystem but hard links refused (EPERM, FUSE, ...): apply copies those files too
    copies = p.cross_fs or blocked
    verb = "copied from another filesystem" if p.cross_fs else "copied (hard links are refused here)" if blocked else "linked"
    note = (f"PLE variant from {src}: {len(p.link)} files {verb} ({gib(p.link_bytes)}, no download), "
            f"{len(p.fetch)} files fetched ({gib(p.fetch_bytes)}{est})")
    if len(fe) < len(p.fetch):
        note += f"; {len(p.fetch) - len(fe)} of them already in {ckpt_dir}"
    note += f"; {src} is not changed; --no-reuse downloads the whole pack"
    rec = PR.src_record(src)
    disk = remaining + (sum(rec[n][0] for n in lk if n in rec) if copies else 0)  # copies still to make
    if fe and pend:
        return (Download(what, f"local copy only -> {ckpt_dir}", None, "models",
                         f"{note}. {not_published_msg(model, ple)}: the {len(fe)} differing files are needed there"),
                True, None, None)
    if not fe:  # nothing to download, but links (or copies) still to make: the plan shows them
        return Download(what, f"links -> {ckpt_dir}", 0, "models", note, work=bool(lk)), True, rev, disk
    cmd = f"hf download {ck['repo']} ({len(fe)} files)" + (f" --revision {rev}" if rev else " (no pinned revision yet)") + f" -> {ckpt_dir}"
    return Download(what, cmd, remaining, "models", note), True, rev, disk


def reuse_pull(repo: Path, a: Answers, env: dict[str, str], revision: str | None, src: Path, *,
               fetch: Callable[[str, Path], None] | None = None, runner: Callable[..., int] | None = None,
               say: Callable[[str], None] = print) -> None:
    """Build ``a.base_dir()`` from ``src`` (the other PLE pack, installed and verified): link the identical files, fetch the
    differing ones at the pinned revision (``fetch(rel, dest_dir)``; default one ``hf download`` per file). The caller then
    verifies the folder in full. Resumable: files already there are neither linked nor fetched again."""
    import ple_reuse as PR
    dst = a.base_dir()
    p = PR.plan(a.model, PR.norm(a.ple_table), src, dst, repo)
    PR.check(p)  # every refusal before the lock folder is created in dst
    # one run at a time in dst for the links and copies too (a second run must not take another's copy in progress)
    with _download_lock(dst) as mine:
        if mine is False:
            raise SetupError(f"another ./setup.sh is downloading into {dst}; wait for it to finish, then run ./setup.sh again", 1)
        _, fe = PR.pending(p)  # apply only adds links, so the files to fetch are the same before and after it
        no_rev = f"{a.model} has no pinned revision (record it in release/download-sizes.json when its Hugging Face " \
                 "repository is published); nothing downloaded"
        if fe and not revision and not pending_publication(a.model, repo, None, a.ple_table):
            raise SetupError(no_rev)  # before PR.apply: a refusal leaves no link behind
        PR.apply(p, say=say)
        if not fe:
            return
        if pending_publication(a.model, repo, None, a.ple_table):
            raise SetupError(f"{not_published_msg(a.model, a.ple_table)}: {len(fe)} files differ from the installed pack "
                             f"(first: {fe[0]}); the {len(p.link)} identical ones are linked in {dst} already")
        if not revision:
            raise SetupError(no_rev)
        if mine:
            clear_partial_downloads(dst)
        get = fetch or _hf_fetch(a.model, revision, pack_variant(a.model, a.ple_table), repo, env, runner or sh)
        say(f"setup: downloading the {len(fe)} files that differ from the installed pack into {dst}")
        try:
            for i, rel in enumerate(fe, 1):
                say(f"  fetch {i}/{len(fe)} {rel}")
                try:
                    get(rel, dst)
                except SetupError as e:
                    raise SetupError(f"download of {rel} failed ({e}); run again: linked and finished files stay", e.code) from None
                if not (dst / rel).is_file():
                    raise SetupError(f"download of {rel} left no file in {dst}; run again: linked and finished files stay")
        except BaseException:
            if mine:  # as hf_download: an interrupted file is never resumed, so its partial copy goes now (Ctrl+C too)
                clear_partial_downloads(dst)
            raise


def checkpoint_item(model: str, ckpt_dir: Path, repo: Path, table: dict[str, Any], fetch: Callable[[str], bytes] | None,
                    online: bool, ple: str | None = None, reuse: Path | None = None) -> tuple[Download, bool, str | None, int | None]:
    """The checkpoint's plan line: (item, needs download, pinned revision, remaining bytes or None when unknown). ``ple`` picks
    the Qwen 4 pack (fp8 default, bf16): each has its own checksum list and Hub entry. ``reuse``: the installed, verified
    folder of the other Qwen 4 PLE pack (ple_reuse_source) the missing files are linked from where identical."""
    what = f"checkpoint {model}" + (" (BF16 PLE pack)" if pack_variant(model, ple) else "")
    kind = local_qwen4_kind(ckpt_dir, model, repo)
    if model in SETUP_WITHHELD and not kind:
        raise SetupError(SETUP_WITHHELD[model], 2)
    if kind:  # an upstream Qwen 4 folder, which no list names
        return Download(what, str(ckpt_dir), 0, "models", local_qwen4_note(ckpt_dir, kind)), False, None, 0
    list_path = pack_checksum_list(model, repo, ple)
    ck = variant_entry(model, table, ple)
    sums, _ = parse_checksums(list_path)
    missing = [n for n in sums if not (ckpt_dir / n).is_file()] if ckpt_dir.is_dir() else list(sums)
    rev = pinned_revision(model, repo, table, ple)
    if ckpt_dir.is_dir() and previous_release_pack(model, ckpt_dir, ple, repo):
        # An earlier release's pack under this release's file names: every name is present, but
        # the changed files are fetched in place, so the plan, the disk check and the one confirmation carry their bytes
        try:
            mp = migration_plan(model, ckpt_dir, ple, repo, sizes=None if online else {})
        except SetupError:
            mp = None
        if mp is not None and mp.fetch:
            est = "" if mp.sizes_known else " (estimated: the Hugging Face API was not reachable)"
            note = (f"upgrade of the {mp.previous} pack in place: {len(mp.fetch)} changed files{est}; the replaced files move to "
                    f"{previous_dir_name(mp.previous)}/, nothing is deleted")
            cmd = f"hf download {ck['repo']} --revision {mp.revision} -> {ckpt_dir}"
            # the disk need carries the migration's own margin (_migrate_pack refuses below pending + MIGRATE_MARGIN), so the
            # pre-flight never passes a folder the migration then refuses; the item's bytes stay the fetch size
            return Download(what, cmd, mp.pending_bytes, "models", note), True, rev, mp.pending_bytes + MIGRATE_MARGIN
    if not missing:
        return Download(what, str(ckpt_dir), 0, "models", "present; verified before serving"), False, rev, 0
    if reuse is not None and qwen4_model(model):
        return _reuse_item(model, ckpt_dir, Path(reuse), repo, table, fetch, online, ple, what, sums)
    if pending_publication(model, repo, table, ple):
        return (Download(what, f"local copy only -> {ckpt_dir}", None, "models", not_published_msg(model, ple)),
                True, None, None)
    info = hf_info(ck["repo"], rev or ck.get("branch"), fetch) if online else None  # a branch pack never reads main
    if rev is None and info is not None and info.sha:
        rev = info.sha  # a repository without a recorded revision: pinned to the commit the API resolves now
    if info is not None:
        remaining: int | None = sum(info.sizes.get(n, 0) for n in missing)  # the listed files still to fetch
        n_bytes, n_files, src = info.bytes, info.files, "Hugging Face API"
    elif ck.get("bytes"):
        present = sum((ckpt_dir / n).stat().st_size for n in sums if (ckpt_dir / n).is_file()) if ckpt_dir.is_dir() else 0
        remaining = max(0, ck["bytes"] - present)
        n_bytes, n_files, src = ck["bytes"], ck.get("files"), "release/download-sizes.json"
    else:
        remaining, n_bytes, n_files, src = None, None, ck.get("files"), None
    if n_bytes is None:
        note = "size unknown (the Hugging Face API did not answer)"
    else:
        note = f"{n_files} files, {gib(n_bytes)} in all, size from {src}"
    if len(missing) < len(sums):
        note += f"; {len(missing)} of {len(sums)} listed files still missing in {ckpt_dir} (the download fetches them; finished files stay)"
    cmd = f"hf download {ck['repo']}" + (f" --revision {rev}" if rev else " (no pinned revision yet)") + f" -> {ckpt_dir}"
    return Download(what, cmd, remaining, "models", note), True, rev, remaining


def download_plan(a: Answers, repo: Path, state: dict[str, Any] | None, commit: str | None,
                  fetch: Callable[[str], bytes] | None = None, online: bool = True,
                  table: dict[str, Any] | None = None, engine: bool = True) -> DownloadPlan:
    """What a run fetches and the disk it needs (per path; ``disk_problems`` groups by filesystem). ``engine=False``
    plans the checkpoint only (merlin pull)."""
    table = table or sizes_table(repo)
    plan = DownloadPlan()
    if engine:
        engine_items(plan, a, repo, state, commit, table)
    reuse = ple_reuse_source(a, repo) if qwen4_model(a.model) else None
    item, need, rev, remaining = checkpoint_item(a.model, a.base_dir(), repo, table, fetch, online, a.ple_table, reuse)
    plan.items.append(item)
    plan.need_checkpoint, plan.revision = need, rev
    if need and remaining:
        plan.disk.append(DiskNeed(a.base_dir(), remaining, f"the rest of the {a.model} checkpoint"))
    kind = overlay_kind(a.model, a.ple_table)
    if kind and not overlay_table_reason(a, repo, table):
        item, need, remaining = pack_item(a, repo, table, fetch, online)
        plan.items.append(item)
        if need and remaining:
            plan.disk.append(DiskNeed(a.pack_dir(), remaining, f"the {kind.upper()} PLE pack"))
        plan.items.append(Download(f"{kind.upper()} overlay", f"links -> {a.checkpoint_dir()}", 0, "models",
                                   "links to the FP8 checkpoint and the pack + a generated config.json and index; the FP8 files are not changed"))
    if fn_family(a.model) and a.spec == "dflash2":
        d, ck = drafter_dir(a), dflash2_entry(table, a.model)
        if not dflash2_present(d, repo, a.model):
            plan.items.append(Download("drafter DFlash2", f"hf download {ck['repo']} --revision {ck['revision']} -> {d}", ck["bytes"],
                                       "models", f"{ck['files']} files; config.json and model.safetensors checked ({dflash2_list(a.model)})"))
            plan.disk.append(DiskNeed(d, ck["bytes"], "the DFlash2 drafter"))
        else:
            plan.items.append(Download("drafter DFlash2", str(d), 0, "models", "present; verified before serving"))
    return plan


def engine_items(
    plan: DownloadPlan,
    a: Answers,
    repo: Path,
    state: dict[str, Any] | None,
    commit: str | None,
    table: dict[str, Any],
) -> None:
    """The engine's part of a plan (wheel or source build, the locked packages, the
    venv's disk), when the recorded install does not match this checkout."""
    sha, wheel = wheel_record(repo)
    venv = repo / "venv"
    factor = table.get("venv_factor", 3)
    pk = table["packages"]
    if not venv_current(repo, install_state(repo, a.from_source, commit), state):
        plan.need_install = True
        if a.from_source:
            plan.items.append(Download("engine source build", "compiles csrc/ (about 1.5 h on 8 cores)", 0, "repo"))
        else:
            local = os.environ.get("MERLIN_WHEEL")
            cached = repo / ".merlin" / "downloads" / wheel
            if local and Path(local).is_file():
                plan.items.append(Download("engine wheel", f"MERLIN_WHEEL={local}", 0, "repo", "local file, no download"))
            elif cached.is_file() and sha256_file(cached) == sha:
                plan.items.append(Download("engine wheel", str(cached), 0, "repo", "already downloaded"))
            else:
                plan.items.append(Download("engine wheel", wheel_urls(repo)[0], table["wheel"]["bytes"], "repo"))
                plan.disk.append(DiskNeed(repo / ".merlin" / "downloads", table["wheel"]["bytes"], "the wheel download"))
        plan.items.append(Download(f"Python packages ({pk['count']} from release/{RELEASE_LOCK})", "PyPI via uv (cached after the first install)",
                                   pk["bytes"], "repo", f"about {gib(pk['bytes'] * factor)} installed"))
        plan.disk.append(DiskNeed(uv_cache_dir(), pk["bytes"], "uv's package cache (up to; less when it already holds them)"))
        plan.disk.append(DiskNeed(venv, pk["bytes"] * factor, "the new venv"))
        # the previous venv is moved aside into .merlin (a rename on the same filesystem: it already occupies its space),
        # so it adds a need only when .merlin is on another device and the move copies it there
        if venv.exists() and device_of(repo / ".merlin") != device_of(venv):
            plan.disk.append(DiskNeed(repo / ".merlin", pk["bytes"] * factor, "the previous venv, kept until the new one verifies"))


DFLASH2_LIST = "models/flash-next/dflash2.sha256"
# Qwen4-35B-A3B's drafter is RadixArk's own repository, pinned in its own list and sizes entry.
QWEN4_DFLASH2_LIST = "models/qwen4-35b-a3b/dflash2.sha256"


def dflash2_list(model: str | None = None) -> str:
    """The checksum list of the model's DFlash2 drafter (repo-relative)."""
    return QWEN4_DFLASH2_LIST if qwen4_model(model) else DFLASH2_LIST


def dflash2_entry(table: dict[str, Any], model: str | None = None) -> dict[str, Any]:
    """release/download-sizes.json's pinned DFlash2 drafter (repo, revision, files, bytes) for the model:
    ``drafters.dflash2`` (Flash-Next family) or ``drafters.dflash2_qwen4`` (Qwen4-35B-A3B)."""
    key = "dflash2_qwen4" if qwen4_model(model) else "dflash2"
    ck = (table.get("drafters") or {}).get(key)
    if not ck or not ck.get("revision"):
        raise SetupError(f"release/download-sizes.json has no pinned drafters.{key} entry; --spec dflash2 cannot download it")
    return ck


def drafter_dir(a: Answers) -> Path:
    """The DFlash2 drafter's folder for these answers: beside the checkpoint folder
    (--models-dir), after DFLASH2_MODEL and with an existing copy in the old ~/models
    location still found, as serve_cli.dflash2_location() orders them."""
    return S.dflash2_dir(base=a.base_dir(), model=a.model)


def dflash2_present(d: Path, repo: Path = REPO, model: str | None = None) -> bool:
    return d.is_dir() and not checkpoint_missing(d, repo / dflash2_list(model))


def pull_drafter(repo: Path, a: Answers, env: dict[str, str], table: dict[str, Any], rehash: bool = False,
                 runner: Callable[..., int] | None = None) -> None:
    """--spec dflash2: the drafter at its pinned revision, verified against its checksum list
    (models/flash-next/dflash2.sha256; Qwen4-35B-A3B: models/qwen4-35b-a3b/dflash2.sha256)."""
    if not (fn_family(a.model) and a.spec == "dflash2"):
        return
    runner = runner or sh
    d, ck, lst = drafter_dir(a), dflash2_entry(table, a.model), repo / dflash2_list(a.model)
    if checkpoint_missing(d, lst):
        hf = hf_tool(repo, env, runner)
        d.mkdir(parents=True, exist_ok=True)
        rc = hf_download(hf, ck["repo"], ck["revision"], d, env, runner)
        if rc != 0:
            raise SetupError(f"hf download of the DFlash2 drafter failed (rc {rc}); run again: finished files stay, partial ones start over")
    ok, bad = verify_checkpoint(d, lst, model="dflash2-drafter", rehash=rehash)
    if not ok:
        raise SetupError(f"DFlash2 drafter verification failed in {d}:\n  " + "\n  ".join(bad)
                         + "\n  delete the listed files and run again (hf download fetches them anew)")
    print(f"setup: DFlash2 drafter verified in {d}", flush=True)


def dflash2_row_ids(model: str | None) -> list[str]:
    """The rows the model's DFlash2 is offered on: serve.dflash2 on the Flash-Next family, serve.qwen4_dflash2 on Qwen4-35B-A3B
    (the two 3090 rows the drafter's geometry is sized for)."""
    reg = R.load_registry("flash-next")
    if qwen4_model(model):
        return [q["id"] for q in reg["profiles"] if (q.get("serve") or {}).get("qwen4_dflash2")]
    return L.dflash2_rows(reg)


def dflash2_default_row_ids(model: str | None) -> list[str]:
    """the rows whose default drafter is DFlash2 (serve.default_spec)."""
    if not qwen4_model(model):
        return []
    return [q["id"] for q in R.load_registry("flash-next")["profiles"]
            if q.get("checkpoint") == model and L.row_default_spec(q) == "dflash2"]


def default_spec_for(a: Answers, inv: pf.Inventory, repo: Path = REPO) -> str:
    """The drafter these answers get when --spec names none: dflash2 when every server row of the layout defaults to it
    (serve.default_spec; every Qwen4-35B-A3B row), else mtp. Pure apart from reading the layout."""
    rows = set(dflash2_default_row_ids(a.model))
    if not rows:
        return SPEC_DEFAULT
    try:
        plans = serve_plan(a, inv, repo)
    except (S.CliError, R.ProfileError):
        return SPEC_DEFAULT
    return "dflash2" if plans and all(p.profile_id in rows for p in plans) else SPEC_DEFAULT


def dflash2_layout_row(a: Answers, inv: pf.Inventory, repo: Path = REPO) -> dict[str, Any] | None:
    """The first server's profile on a Flash-Next-family layout whose every server row has a qualified DFlash2 geometry
    (serve.dflash2; Qwen4: serve.qwen4_dflash2), else None."""
    if not fn_family(a.model):
        return None
    try:
        plans = serve_plan(a, inv, repo)
    except (S.CliError, R.ProfileError):
        return None
    rows = set(dflash2_row_ids(a.model))
    if not plans or not all(p.profile_id in rows for p in plans):
        return None
    return R.get_profile(R.load_registry("flash-next"), plans[0].profile_id)


def dflash2_qualified(a: Answers, inv: pf.Inventory, repo: Path = REPO) -> bool:
    return dflash2_layout_row(a, inv, repo) is not None


MOUNTS = Path("/proc/mounts")
DISK_FSTYPES = ("ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs")


def roomier_folder(needs: list[DiskNeed], free: Callable[[Path], int | None], dev: Callable[[Path], Any]) -> Path | None:
    """A models folder on another disk this user can write, with room for the checkpoint, when moving the checkpoint there
    is all it takes: beside the repo or on a mounted local disk, the one with the most room. None when there is none."""
    ckpt = [n for n in needs if "checkpoint" in n.what]
    if not ckpt:
        return None
    if any(n.path.is_dir() and any(n.path.iterdir()) for n in ckpt):
        return None  # part of it is already there: another folder needs all of it, not only what is missing
    moved = sum(n.bytes for n in ckpt)
    if (free(needs[0].path) or 0) < sum(n.bytes for n in needs) - moved:
        return None  # the rest alone does not fit where it is
    try:
        lines = MOUNTS.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    mounts = [Path(w[1].replace("\\040", " ")) for w in (line.split() for line in lines) if len(w) > 2 and w[2] in DISK_FSTYPES]
    best: tuple[int, Path] | None = None
    for p in (REPO.parent, *mounts):
        try:
            if not p.is_dir() or str(p).startswith("/boot") or dev(p) == dev(needs[0].path) or not os.access(p, os.W_OK):
                continue
            have = free(p)
        except OSError:
            continue
        if have is not None and have >= moved and (best is None or have > best[0]):
            best = (have, p)
    return best[1] / "merlin-models" / ckpt[0].path.name if best else None


def disk_problems(plan: DownloadPlan, free: Callable[[Path], int | None] | None = None,
                  dev: Callable[[Path], Any] | None = None) -> list[Problem]:
    """One FAIL per filesystem whose free space is below everything the plan puts there."""
    free, dev = free or disk_free, dev or device_of  # looked up at call time (tests replace them)
    groups: dict[Any, list[DiskNeed]] = {}
    for n in plan.disk:
        groups.setdefault(dev(n.path), []).append(n)
    out = []
    for needs in groups.values():
        total = sum(n.bytes for n in needs)
        have = free(needs[0].path)
        if have is not None and have < total:
            parts = ", ".join(f"{n.what} {gib(n.bytes)}" for n in needs)
            where = sorted({str(nearest_existing(n.path)) for n in needs})
            other = roomier_folder(needs, free, dev)
            out.append(Problem("FAIL", "disk", f"the filesystem of {' and '.join(where)} has {gib(have)} free; the plan puts {gib(total)} there ({parts})",
                               "free the space" + (" or choose another models folder (--models-dir)" if any("checkpoint" in n.what for n in needs) else "")
                               + (f"; there is room here: --models-dir {shlex.quote(str(other))}" if other else "")))
    return out


def short_source(src: str) -> str:
    """A plan line's source as a reader needs it: the release or the repository and revision, not the full URL or
    command (``--dry-run`` and the command a run prints carry those)."""
    m = re.fullmatch(r"https://github\.com/([^/]+/[^/]+)/releases/download/([^/]+)/[^/]+", src)
    if m:
        return f"github.com/{m[1]} release {m[2]}"
    m = re.fullmatch(r"hf download (\S+) --revision ([0-9a-f]{7})[0-9a-f]* -> (.+)", src)
    if m:
        return f"Hugging Face {m[1]} @ {m[2]} -> {m[3]}"
    m = re.fullmatch(r"hf download (\S+) (\(no pinned revision yet\)) -> (.+)", src)
    if m:
        return f"Hugging Face {m[1]} {m[2]} -> {m[3]}"
    return src


def render_plan(plan: DownloadPlan, detail: bool = False, color: bool = False, width: int = WIDTH) -> str:
    """The download table: item and size, the source and note on dimmer lines below, a total under a rule.
    ``detail`` (--dry-run) adds the full URL / command under a shortened source."""
    if not plan.pending():
        return "Nothing to download: the engine and the checkpoint are in place.\n"

    def sgr(t: str, code: str) -> str:
        return f"\033[{code}m{t}\033[0m" if color and t else t

    sizes = [gib(d.bytes) if d.bytes else ("-" if d.bytes == 0 else "size unknown") for d in plan.items]
    total = gib(plan.known_total()) + (f" + {plan.unknown()} of unknown size" if plan.unknown() else "")
    iw = max(len(x) for x in [d.what for d in plan.items] + ["total"])
    sw = max(len(x) for x in sizes + [total])
    lines = [sgr("Downloads", "1")]
    for d, size in zip(plan.items, sizes):
        lines.append(f"  {d.what:<{iw}}  {size:>{sw}}")
        src = short_source(d.source)
        info = [src] + ([d.note] if d.note else [])
        joined = "; ".join(info)
        for part in [joined] if len(joined) + 4 <= width else info:
            lines += [sgr(x, "2") for x in wrap(part, width, "    ")]
        if detail and src != d.source:  # whole, on one line: a URL or command is copied, not read
            lines.append(sgr(f"    {d.source}", "2"))
    lines.append("  " + "-" * (iw + 2 + sw))
    lines.append(f"  {'total':<{iw}}  {total:>{sw}}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------------------------
def sh(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> int:
    print("+ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    return subprocess.call(cmd, env=env, cwd=cwd)


def fetch_wheel(urls: list[str], dest: Path, sha: str, runner: Callable[[list[str]], int] = sh) -> Path:
    """The first URL that answers, resumed into ``dest.part``, checked against ``sha`` (a mismatch is deleted)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha256_file(dest) == sha:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    rc = 1
    for url in urls:
        rc = runner(["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(part), url])
        if rc == 0:
            break
        print(f"setup: {url}: not available (rc {rc})" + ("; trying the next name" if url != urls[-1] else ""), flush=True)
    if rc != 0:
        raise SetupError("wheel download failed from every URL:\n  " + "\n  ".join(urls)
                         + "\n  MERLIN_WHEEL=<file> or MERLIN_WHEEL_URL=<url> override it")
    got = sha256_file(part)
    if got != sha:
        part.unlink()
        raise SetupError(f"downloaded wheel sha256 {got} differs from release/merlin-wheel.sha256 ({sha}); deleted, not installed")
    os.replace(part, dest)
    return dest


_LOCKS_HELD: set[str] = set()  # lock files this process holds (install_lock is re-entrant within one process)


def _try_lock(fd: int) -> bool:
    """An exclusive, non-blocking lock on ``fd``; False when another open file holds it. ``flock`` on Linux (the
    kernel drops it when the holder exits, however it exits); a byte lock elsewhere, so the contract is the same."""
    try:
        import fcntl
    except ImportError:  # not Linux: only the CPU tests get here
        import msvcrt
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextlib.contextmanager
def install_lock(merlin_dir: Path):
    """Hold ``.merlin/setup.lock`` exclusively, or fail fast: two overlapping installs would move each other's venv
    aside and delete each other's rollback copy. Re-entrant within one process."""
    path = merlin_dir / SETUP_LOCK
    key = str(path.resolve())
    if key in _LOCKS_HELD:
        yield
        return
    merlin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if not _try_lock(fd):
            holder = ""
            try:
                with open(path, encoding="utf-8") as f:
                    pid = f.read().strip()
                holder = f", held by pid {pid}" if pid.isdigit() else ""
            except OSError:
                pass
            raise SetupError(f"another ./setup.sh is installing the engine in this checkout ({path} is locked{holder}); "
                             "wait for it to finish, then run ./setup.sh again", 1)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        _LOCKS_HELD.add(key)
        try:
            yield
        finally:
            _LOCKS_HELD.discard(key)
    finally:
        os.close(fd)  # closing the descriptor releases the lock


# What an install writes into the checkout itself (the editable install extracts the wheel's products in place):
# install-env.sh's hashed set (every .so under vllm/, every file of these three trees but __pycache__ / .pyc), the
# Rust executable and _version.py, the three product provenance files and the two native records (the native check's,
# not hashed by the product check). A failed install restores exactly this set, presence and absence alike.
PRODUCT_TREES = ("triton_kernels", "vllm_flash_attn", "third_party")
PRODUCT_FILES = ("vllm/vllm-rs", "vllm/_version.py", ".build-products.sha256", ".build-products", ".build-source",
                 ".build-native", ".build-flashinfer.sha256")
PRODUCTS_MANIFEST = "manifest.json"


def product_paths(repo: Path) -> set[str]:
    """Repo-relative POSIX paths of the install's write set present now (files and symlinks, never directories)."""
    pkg = repo / "vllm"
    found: set[Path] = set()
    if pkg.is_dir():
        for pattern in ("*.so", "*.so.*"):
            found.update(p for p in pkg.rglob(pattern) if p.is_file() or p.is_symlink())
        for name in PRODUCT_TREES:
            if (pkg / name).is_dir():
                found.update(p for p in (pkg / name).rglob("*") if (p.is_file() or p.is_symlink())
                             and "__pycache__" not in p.parts and p.suffix != ".pyc")
    for rel in PRODUCT_FILES:
        if (repo / rel).is_file() or (repo / rel).is_symlink():
            found.add(repo / rel)
    return {p.relative_to(repo).as_posix() for p in found}


def snapshot_products(repo: Path, dest: Path) -> int:
    """Copy the write set into ``dest`` (bytes, mode, symlink targets) with a manifest of what was present; a path
    absent from the manifest is one the install added. Copies, never hardlinks or renames: extraction rewrites its
    targets in place, and a rename would take source-controlled third_party files out of the checkout."""
    dest.mkdir(parents=True, exist_ok=True)
    present: dict[str, dict[str, Any]] = {}
    for rel in sorted(product_paths(repo)):
        src = repo / rel
        if src.is_symlink():
            present[rel] = {"link": os.readlink(src)}
            continue
        copy = dest / "files" / rel
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, copy)
        present[rel] = {"mode": stat.S_IMODE(src.stat().st_mode)}
    write_json(dest / PRODUCTS_MANIFEST, {"present": present}, 0o600)
    return len(present)


class ProductRestoreError(OSError):
    """Some paths of the write set could not be put back. Every path was still tried; the text names each one that
    was not restored (with its error), each provenance or record file that was, and how many other files were."""

    def __init__(self, failed: list[str], restored: list[str]):
        self.failed, self.restored = failed, restored
        named = [r for r in restored if r in PRODUCT_FILES]
        others = len(restored) - len(named)
        done = ", ".join(named + ([f"{others} other product files"] if others else [])) or "nothing"
        super().__init__(f"not restored: {'; '.join(failed)}; restored: {done}")


def restore_products(repo: Path, snap: Path) -> None:
    """Put the checkout's write set back as ``snapshot_products`` found it: added paths removed first (which also
    frees their space), then the rest restored from the copy. One path failing does not stop the others; the copy in
    ``snap`` is never touched, and any failure raises ``ProductRestoreError`` naming the paths not restored."""
    manifest = read_json(snap / PRODUCTS_MANIFEST)
    if manifest is None or not isinstance(manifest.get("present"), dict):
        raise OSError(f"{snap / PRODUCTS_MANIFEST} is missing or unreadable")
    present: dict[str, dict[str, Any]] = manifest["present"]
    failed: list[str] = []
    restored: list[str] = []
    for rel in sorted(product_paths(repo) - set(present)):
        try:
            (repo / rel).unlink()
            restored.append(rel)
        except OSError as e:
            failed.append(f"{rel} (added by the install, could not be removed: {e})")
    for rel, entry in sorted(present.items()):
        target = repo / rel
        try:
            if target.is_symlink() or target.is_file():
                target.unlink()  # a fresh file, never a write through whatever the failed run left at that path
            target.parent.mkdir(parents=True, exist_ok=True)
            if "link" in entry:
                os.symlink(entry["link"], target)
            else:
                shutil.copy2(snap / "files" / rel, target)
                os.chmod(target, entry["mode"])
            restored.append(rel)
        except OSError as e:
            failed.append(f"{rel} ({e})")
    if failed:
        raise ProductRestoreError(failed, restored)


@contextlib.contextmanager
def servers_locked_out(merlin_dir: Path):
    """Hold ``.merlin/serve.lock`` exclusively for the install, or refuse at once: every server started from this
    checkout holds it shared for its life (launch.hold_serve_lock), and the install moves and deletes the venv it
    runs on. Taken before anything is fetched or copied, so a refused run has changed nothing; released when the
    install returns, so the server setup starts next can take it. A filesystem without ``flock`` gets a warning and
    the install goes on (it cannot be checked there). Re-entrant within one process (``_main`` takes it before it
    writes the answers, ``install_engine`` again inside)."""
    try:
        import fcntl
    except ImportError:  # not Linux: only the CPU tests get here
        yield
        return
    path = merlin_dir / L.SERVE_LOCK
    key = str(path.resolve())
    if key in _LOCKS_HELD:
        yield
        return
    merlin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SetupError(f"a server started from this checkout is running ({path} is held; `fuser -v {path}` "
                             "lists the processes): the install would move its venv. Stop it (Ctrl+C, or stop the "
                             "--instances PIDs), then run ./setup.sh again; nothing was changed", 1) from None
        except OSError as e:  # ENOLCK and friends (some NFS / overlay mounts)
            print(f"setup: warning: cannot check for a running server ({path}: {e}); make sure no server started "
                  "from this checkout is running", file=sys.stderr, flush=True)
        _LOCKS_HELD.add(key)
        try:
            yield
        finally:
            _LOCKS_HELD.discard(key)
    finally:
        os.close(fd)  # releases the exclusive hold


def check_native(repo: Path, env: dict[str, str], runner: Callable[..., int] = sh) -> None:
    """A venv that is current is not verified again: load its native libraries before a checkpoint download. A
    fresh install does this in install-env.sh --verify."""
    py, script = repo / "venv" / "bin" / "python", repo / "release" / "native_load.py"
    if not (py.is_file() and script.is_file()):
        return
    if runner([str(py), "-I", str(script)], env=env, cwd=repo) != 0:
        raise SetupError("the installed engine's native libraries do not load (named above); nothing was downloaded. "
                         f"Move {repo / 'venv'} aside and run ./setup.sh again to reinstall.", 1)


def install_engine(repo: Path, a: Answers, env: dict[str, str], runner: Callable[..., int] = sh) -> None:
    """install-env.sh into ``venv`` then ``--verify``, holding ``.merlin/setup.lock`` throughout. An existing venv is
    moved aside first (the editable install binds the venv to its path, so the new one must take that path), and the
    checkout's build products (``product_paths``: the editable install writes them into the checkout, and the old
    venv runs on them) are copied aside. Both come back when the install or the verify fails, and the restored
    products are checked with the launcher's own product check before setup says so. Success removes only this run's
    old venv and product copy; a ``venv-old-*`` an interrupted earlier run left is named, not deleted (it may be
    someone's only rollback copy). A server running from this checkout stops it first (``servers_locked_out``)."""
    with install_lock(repo / ".merlin"), servers_locked_out(repo / ".merlin"):
        _install_engine_locked(repo, a, env, runner)


def _install_engine_locked(repo: Path, a: Answers, env: dict[str, str], runner: Callable[..., int]) -> None:
    sha, wheel = wheel_record(repo)
    venv = repo / "venv"
    old_dir = repo / ".merlin"
    old = None
    # The native records (.build-native, .build-flashinfer.sha256) belong to the venv being replaced: they are in
    # PRODUCT_FILES, so the durable copy below holds them (or their absence) and a failed install puts them back with
    # the other products, never leaving the restored venv paired with the attempted build's provenance.
    stamp = time.strftime('%Y%m%d-%H%M%S')
    snap = None
    if venv.exists() or product_paths(repo):  # a first install over an already-built checkout is restored too
        old_dir.mkdir(parents=True, exist_ok=True)
        snap = Path(tempfile.mkdtemp(prefix=f"products-old-{stamp}-", dir=old_dir))
        try:
            n = snapshot_products(repo, snap)
        except OSError as e:  # nothing has changed yet: stop here rather than install without a way back
            shutil.rmtree(snap, ignore_errors=True)
            raise SetupError(f"could not copy the checkout's build products aside ({e}); nothing was installed: the "
                             "venv and the checkout's build products are as they were") from None
        print(f"setup: copied {n} build products aside -> {snap} (restored if the install fails, removed when it "
              "verifies)", flush=True)
    env = compiler_env(a, env)
    env.pop("MERLIN_WHEEL", None)
    t0 = time.time()
    try:
        if venv.exists():
            moving = old_dir / f"venv-old-{stamp}"
            print(f"setup: moving the working venv aside -> {moving} (restored if the install fails, removed when it verifies)", flush=True)
            old_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(venv), str(moving))
            old = moving
        if not a.from_source:
            local = os.environ.get("MERLIN_WHEEL")
            if local and Path(local).is_file():
                path = Path(local).resolve()  # install-env.sh runs from another cwd, so the path must be absolute
            else:
                path = fetch_wheel(wheel_urls(repo), repo / ".merlin" / "downloads" / wheel, sha)
            env["MERLIN_WHEEL"] = str(path)
        rc = runner(["bash", str(repo / "release" / "install-env.sh"), str(venv)], env=env, cwd=repo)
        if rc != 0:
            raise SetupError(f"release/install-env.sh failed (rc {rc})")
        env.pop("MERLIN_WHEEL", None)  # --verify refuses it (an install-only variable)
        rc = runner(["bash", str(repo / "release" / "install-env.sh"), "--verify", str(venv)], env=env, cwd=repo)
        if rc != 0:
            raise SetupError(f"release/install-env.sh --verify failed (rc {rc})")
    except BaseException as e:  # noqa: BLE001 - restore on any failure, Ctrl+C included
        try:
            msg = _roll_back(repo, venv, old, snap)
        except Exception as r:  # noqa: BLE001 - the install error stays the reported one
            kept = ", ".join(str(p) for p in (old, snap) if p is not None) or "none"
            msg = f"; the rollback itself failed ({r}); copies kept: {kept}"
        if isinstance(e, SetupError):
            raise SetupError(str(e) + msg, e.code) from e
        print(f"setup: install interrupted{msg}", file=sys.stderr, flush=True)
        raise
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)
    if snap is not None:
        shutil.rmtree(snap, ignore_errors=True)
    left = sorted(p.name for p in old_dir.glob("venv-old-*"))
    if left:
        print(f"setup: note: {', '.join(left)} in {old_dir} left by an earlier interrupted install; remove them once "
              "no rollback is needed", flush=True)
    print(f"setup: engine installed and verified in {time.time() - t0:.0f} s -> {venv}", flush=True)


def _roll_back(repo: Path, venv: Path, old: Path | None, snap: Path | None) -> str:
    """Undo a failed install: build products first, then the venv, then the launcher's product check on the restored
    products (when the checkout had verified ones before). Returns the text the error ends with. Each step runs on its
    own: one that fails is named there with the copy that is kept (the product copy too whenever the venv could not
    come back), the steps after it still run where they are safe, and nothing here replaces the original error."""
    parts: list[str] = []
    keep = False
    products_back = False
    verified_before = False
    if snap is not None:
        verified_before = ".build-products.sha256" in ((read_json(snap / PRODUCTS_MANIFEST) or {}).get("present") or {})
        try:
            restore_products(repo, snap)
            products_back = True
            parts.append("the previous build products are back in place")
        except Exception as e:  # noqa: BLE001 - a rollback step never replaces the install error
            keep = True
            parts.append(f"restoring the build products failed ({e}); the copy is kept at {snap}")
    venv_back = False
    if old is not None:
        try:  # the partial venv must be gone first: a move into a surviving directory would nest the old one inside it
            if venv.is_symlink() or venv.is_file():
                venv.unlink()
            elif venv.exists():
                shutil.rmtree(venv)
        except Exception as e:  # noqa: BLE001 - a rollback step never replaces the install error
            parts.append(f"removing the partial venv at {venv} failed ({e}); the previous venv is kept at {old}")
        else:
            try:
                shutil.move(str(old), str(venv))
                venv_back = True
                parts.append("the previous venv is back in place")
            except Exception as e:  # noqa: BLE001 - a rollback step never replaces the install error
                parts.append(f"moving the previous venv back failed ({e}); it is kept at {old}")
        if not venv_back and snap is not None and not keep:
            keep = True  # the two copies belong together: the old venv runs on these products
            parts.append(f"the previous build products are kept at {snap} too")
    else:
        parts.append(f"the partial venv is left at {venv} for diagnosis")
    if products_back and verified_before:
        try:
            L._verify_products(str(repo))
            parts.append("and the restored products pass the launcher's product check"
                         + (": the previous install is restored" if venv_back else ""))
        except Exception as e:  # noqa: BLE001 - LaunchError, or the check itself breaking: never the reported error
            if not keep:
                parts.append(f"but the launcher's product check fails on the restored products ({e}); the copy is "
                             f"kept at {snap}")
            else:
                parts.append(f"but the launcher's product check fails on the restored products ({e})")
            keep = True
    if snap is not None and not keep:
        shutil.rmtree(snap, ignore_errors=True)
    return "; " + ", ".join(parts)


def hf_tool(repo: Path, env: dict[str, str], runner: Callable[..., int] = sh) -> Path:
    """The ``hf`` CLI: the engine venv's, else a small ``.merlin/hf`` environment with the lock's huggingface-hub (so
    ``merlin pull`` works on a host that only downloads)."""
    hf = repo / "venv" / "bin" / "hf"
    if hf.exists():
        return hf
    hf = repo / ".merlin" / "hf" / "bin" / "hf"
    if hf.exists():
        return hf
    if which("uv", env) is None:
        raise SetupError("no `hf` (install the engine first, or run through ./setup.sh so uv is on PATH)")
    pins = {}
    for line in (repo / "release" / RELEASE_LOCK).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==([^\s\\;]+)", line)
        if m:
            pins[m[1]] = m[2]
    cons = repo / ".merlin" / "constraints.txt"
    write_private(cons, "".join(f"{k}=={v}\n" for k, v in sorted(pins.items())), 0o644)
    venv = repo / ".merlin" / "hf"
    if runner(["uv", "venv", "--python", "3.13", str(venv)], env=env) != 0:
        raise SetupError("uv venv for the hf tool failed")
    if runner(["uv", "pip", "install", "--python", str(venv / "bin" / "python"), "--only-binary", ":all:", "-c", str(cons),
               f"huggingface-hub=={pins['huggingface-hub']}"], env=env) != 0:
        raise SetupError("installing huggingface-hub for the hf tool failed")
    return hf


def clear_partial_downloads(dest: Path) -> int:
    """Delete the ``*.incomplete`` files an interrupted ``hf download --local-dir dest`` left under
    ``dest/.cache/huggingface/download``; returns how many. huggingface-hub 1.x writes each attempt to a name of its
    own and never resumes an earlier one, so a leftover is dead weight that the next run neither reuses nor removes."""
    cache, n, size = dest / ".cache" / "huggingface" / "download", 0, 0
    leftovers = sorted(cache.rglob("*.incomplete")) if cache.is_dir() else []
    for f in leftovers:
        try:
            st = f.stat()
            f.unlink()
        except OSError:
            continue
        n, size = n + 1, size + st.st_size
    if n:
        print(f"setup: removed {n} partial download{'s' if n != 1 else ''} ({gib(size)}) left in {cache} by an "
              "interrupted run; hf download starts those files again", flush=True)
    return n


def hf_download(hf: Path, repo_id: str, revision: str, dest: Path, env: dict[str, str],
                runner: Callable[..., int] = sh) -> int:
    """``hf download repo_id --revision revision --local-dir dest``, with the partial files of an interrupted earlier
    attempt removed before it and, if it fails, after it. ``.merlin-download.lock`` in hf's cache folder serializes
    downloads into one folder for the whole download and its cleanup, so no setup can delete another's partial files:
    a second one fails fast. Where the lock can't be created (a read-only cache folder) nothing is cleaned."""
    with _download_lock(dest) as mine:
        if mine is False:
            raise SetupError(f"another ./setup.sh is downloading into {dest}; wait for it to finish, then run ./setup.sh again", 1)
        if mine:
            clear_partial_downloads(dest)
        rc = runner([str(hf), "download", repo_id, "--revision", revision, "--local-dir", str(dest)],
                    env={**env, "HF_HUB_DISABLE_TELEMETRY": "1"})
        if mine and rc != 0:
            clear_partial_downloads(dest)
        return rc


@contextlib.contextmanager
def _download_lock(dest: Path):
    """``.merlin-download.lock`` in ``dest``'s hf cache folder, held for the block: yields True (held), False (another
    process holds it) or None (it can't be created, e.g. a read-only folder: the caller goes on without it)."""
    cache = Path(dest) / ".cache" / "huggingface" / "download"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        fd = os.open(cache / ".merlin-download.lock", os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        yield None
        return
    try:
        yield _try_lock(fd)
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def _migrate_default(ui: "Asker") -> str:
    """The migration question's default: yes at a terminal, no when the answers are piped (or absent: EOF takes it)."""
    try:
        return "y" if ui.inp.isatty() else "n"
    except (AttributeError, ValueError):
        return "n"


def pull_checkpoint(repo: Path, a: Answers, env: dict[str, str], revision: str | None, rehash: bool = False,
                    runner: Callable[..., int] = sh, ui: "Asker | None" = None) -> None:
    """The FP8 checkpoint (downloaded or reused, verified); with --ple int6 (or bf16 on Flash-Next) then the pack and the overlay over both."""
    if a.model in SETUP_WITHHELD and not local_qwen4_kind(a.base_dir(), a.model):
        raise SetupError(SETUP_WITHHELD[a.model], 2)
    ckpt_dir = a.base_dir()
    kind_ = overlay_kind(a.model, a.ple_table)
    int6 = kind_ is not None  # an overlay table: INT6, or BF16 on Flash-Next
    why = overlay_table_reason(a, repo) if int6 else None
    if why:
        raise SetupError(f"{a.model} with the {a.ple_table} PLE table: {why}; nothing downloaded")
    if int6 and PP.overlay_conflict(a.checkpoint_dir(), kind_):
        raise SetupError(f"{PP.overlay_conflict(a.checkpoint_dir(), kind_)}; nothing downloaded. Choose another folder (--models-dir) or remove it.")
    kind = local_qwen4_kind(ckpt_dir, a.model, repo)
    if kind:  # an upstream Qwen 4 folder, which no list names
        if int6:
            raise SetupError(f"--ple {kind_} is built from the release's Flash-Next checkpoint, not a Qwen 4 one ({ckpt_dir}); "
                             "use --ple fp8 (the default)")
        print(f"setup: {ckpt_dir}: {local_qwen4_note(ckpt_dir, kind)}", flush=True)
        return
    list_path = pack_checksum_list(a.model, repo, a.ple_table)
    if not int6 and previous_release_pack(a.model, ckpt_dir, a.ple_table, repo):
        # An earlier release's pack of this model: shown, asked (unless --yes), migrated in place
        # without a ui (a caller that can't ask) nothing migrates: migrate_pack refuses without a yes or a question
        rc = migrate_pack(a.model, ckpt_dir, a.ple_table, yes=bool(ui and ui.yes), repo=repo,
                          say=ui.say if ui else print,
                          ask=(lambda q: ui.ask(q.strip(), _migrate_default(ui), ["y", "n", "yes", "no"])) if ui else None,
                          env=env, runner=runner)
        if rc:
            raise SetupError(f"{ckpt_dir}: the in-place migration did not run; nothing changed there", rc)
        return
    conflict = folder_conflict(ckpt_dir, a.model, repo, a.ple_table)
    if conflict:
        raise SetupError(f"{ckpt_dir} {conflict}; nothing downloaded there. Choose another folder (--models-dir) or remove it.")
    sums, _ = parse_checksums(list_path)
    src = ple_reuse_source(a, repo) if checkpoint_missing(ckpt_dir, list_path) and not int6 else None
    if src is not None:  # the other PLE pack is installed: link, fetch the rest, verify
        reuse_pull(repo, a, env, revision, src, runner=runner, say=ui.say if ui else print)
    elif checkpoint_missing(ckpt_dir, list_path):
        if pending_publication(a.model, repo, None, a.ple_table):
            raise SetupError(not_published_msg(a.model, a.ple_table))
        if not revision:
            raise SetupError(f"{a.model} has no pinned revision (record it in release/download-sizes.json when its Hugging Face "
                             "repository is published); nothing downloaded")
        hf = hf_tool(repo, env, runner)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        rc = hf_download(hf, hf_repo(a.model, repo, a.ple_table), revision, ckpt_dir, env, runner)
        if rc != 0:
            raise SetupError(f"hf download failed (rc {rc}); run again: finished files stay, partial ones start over")
    ok, bad = verify_checkpoint(ckpt_dir, list_path, model=a.model, rehash=rehash)
    if not ok:
        raise SetupError(f"checkpoint verification failed in {ckpt_dir}:\n  " + "\n  ".join(bad)
                         + "\n  delete the listed files and run again (hf download fetches them anew)")
    print(f"setup: checkpoint verified: {len(sums)} files in {ckpt_dir}", flush=True)
    if int6:
        pull_pack(repo, a, env, sizes_table(repo), rehash, runner)
        build_int6_overlay(repo, a)


# --------------------------------------------------------------------------------------------
# Questions
# --------------------------------------------------------------------------------------------
class Asker:
    def __init__(self, yes: bool, inp: Any = None, out: Any = None, every: bool = True):
        self.yes = yes
        self.every = every  # False: only the model and the download are questions (--ask brings the others back)
        self._yes_given = yes
        self.inp = inp or sys.stdin
        self.out = out or sys.stdout
        try:
            tty = bool(self.out.isatty())
        except (AttributeError, ValueError):
            tty = False
        # bold / dim only on a terminal, never in a pipe or a log; NO_COLOR (any value) and TERM=dumb turn it off
        self.color = tty and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        # tables and commands fit WIDTH (or a narrower terminal); messages wrap only on a terminal: in a pipe or a log
        # each stays one line (grep finds it whole)
        self.width = max(60, min(WIDTH, shutil.get_terminal_size((WIDTH, 24)).columns)) if tty else WIDTH
        self.prose = self.width if tty else 0
        self._blank = True  # the last line written was blank (or nothing is written yet): gap() adds none

    @property
    def brief(self) -> bool:
        """A normal setup: the model and the download are asked, the rest takes the recommended answer."""
        return not self._yes_given and not self.every

    @contextlib.contextmanager
    def recommended(self) -> Iterator[None]:
        """The questions inside take their recommended answer, as under --yes, unless every question is wanted."""
        was = self.yes
        self.yes = was or not self.every
        try:
            yield
        finally:
            self.yes = was

    def say(self, text: str = "") -> None:
        self.out.write(text + "\n")
        self.out.flush()
        self._blank = text == "" or text.endswith("\n")

    def style(self, text: str, code: str = "1") -> str:
        """Bold (1) or dim (2) on a terminal; the text unchanged otherwise."""
        return f"\033[{code}m{text}\033[0m" if self.color and text else text

    def gap(self) -> None:
        """One blank line, unless the last line already is one."""
        if not self._blank:
            self.say()

    def section(self, title: str, hint: str = "") -> None:
        self.gap()
        self.say(self.style(title) + (f"  {hint}" if hint else ""))

    def para(self, text: str, first: str = "", rest: str | None = None, code: str = "", head: bool = False) -> None:
        """``text`` wrapped to the width with a hanging indent; ``code`` styles every line, ``head`` bolds the
        prefix word of the first line."""
        lines = wrap(text, self.prose, first, rest)
        word = first.strip()
        for i, line in enumerate(lines):
            if head and i == 0 and word and line.startswith(word):
                self.say(self.style(word) + line[len(word):])
            else:
                self.say(self.style(line, code) if code else line)

    def row(self, key: str, value: str, width: int = 12, code: str = "") -> None:
        """A key / value row (``key`` padded to ``width``), the value wrapped under itself."""
        self.para(value, f"{key:<{width}} ", None, code)

    def note(self, level: str, text: str, fix: str = "") -> None:
        """FAIL / WARN / NOTE: the level, the text wrapped under itself, the fix one step further in."""
        self.para(text, f"{level} ", " " * (len(level) + 1), head=True)
        if fix:
            self.para(f"fix: {fix}", " " * (len(level) + 1), " " * (len(level) + 6))

    def ask(self, prompt: str, default: str, choices: list[str] | None = None) -> str:
        if self.yes:
            return default
        tty = getattr(self.inp, "isatty", lambda: False)()
        self.gap()
        while True:
            self.out.write(f"{prompt} [{default}]: ")
            self.out.flush()
            self._blank = False
            line = self.inp.readline()
            if not line and tty:  # Ctrl-D: the user wants out, as with Ctrl-C
                self.out.write("\n")
                raise KeyboardInterrupt
            if not line:  # piped answers have run out: the default
                self.out.write(default + "\n")
                return default
            v = line.strip() or default
            if choices and v.isascii() and v.isdigit() and len(v) < 6 and 1 <= int(v) <= len(choices):
                v = choices[int(v) - 1]
            if not tty:  # piped answers: show what was taken, as a terminal would
                self.out.write(v + "\n")
            if not choices or v in choices:
                return v
            self.say(f"  choose one of: {', '.join(choices)}")


def layout_label(a: Answers) -> str:
    if a.tp and a.instances and a.instances > 1:
        return f"--tp {a.tp} --instances {a.instances}"
    if a.tp:
        return f"--tp {a.tp}"
    if a.instances and a.instances > 1:
        return f"--instances {a.instances}"
    return "default layout"


def ask_questions(a: Answers, inv: pf.Inventory, ui: Asker, args: argparse.Namespace, repo: Path, table: dict[str, Any],
                  saved: dict[str, Any] | None, key_path: Path, only: set[str] | None = None) -> Answers:
    """Ask every question whose flag is unset; ``only`` limits it to those names (review_answers re-asks one)."""
    def want(name: str) -> bool:
        return only is None or name in only

    if want("model"):
        a = _ask_model(a, inv, ui, args, table, saved)
        if a.model in (*H41.CHECKPOINTS, *LANES):
            return a
    with ui.recommended():
        if want("layout"):
            a = _ask_layout(a, inv, ui, args, repo)
        a = normalize_fn(a)  # the PLE table and the KV tier are flags only (--ple, --kv-ram-cache): never asked
        if want("drafter"):
            a = _ask_spec(a, inv, ui, args, repo)
        if want("swarm"):
            a = _ask_swarm(a, inv, ui, args, repo)
        if want("folder") and args.models_dir is None:
            a.models_dir = ui.ask("Models folder (an existing download is reused)", a.models_dir or default_dir(a.model))
        if want("folder") and not ui.yes:  # --yes: the folder is in the answers block below
            ui.say(f"  checkpoint -> {a.checkpoint_dir()}")
        if want("folder"):
            a = _ask_ple_store(a, inv, ui, args, repo)
        if want("access"):
            a = _ask_access(a, ui, args, key_path)
        if want("port") and args.port is None:
            a.port = _read_port(ui, str(a.port or free_port(default_port(a.model), a, inv, ui, args)))
        if want("context"):
            a = _ask_context(a, inv, ui, args, repo)
        if ui.yes:
            answers_block(a, inv, ui, "Answers", BRIEF_HINT if ui.brief else "", repo=repo)
    return a


def ple_store_reason(a: Answers) -> str | None:
    """Why setup does not offer NVMe for the table these answers read; None when it does. INT6 reads the pack, which
    MERLIN_PLE_PACK_DIR can put on another disk, whether or not the overlay is built yet. The Qwen 4 BF16 table is read
    from its own pack folder, the checkpoint folder."""
    return PS.offer_reason(a.pack_dir() if overlay_kind(a.model, a.ple_table) else a.checkpoint_dir())


def ple_disk_refusal(a: Answers, inv: pf.Inventory, repo: Path) -> str | None:
    """The launcher's own refusal of this answers' PLE table on the disk store, or None. Setup keeps no text of its own for it
    (the Qwen 4 BF16 table on NVMe is the launcher's rule): it builds the same plan the launcher builds, RAM store first (a
    refusal there is not the store's), then the disk store."""
    if not (qwen4_model(a.model) and a.ple_table == "bf16"):
        return None
    try:
        serve_plan(replace(a, ple_store="ram"), inv, repo)
    except (S.CliError, R.ProfileError, SetupError):
        return None  # not the store's refusal
    try:
        serve_plan(replace(a, ple_store="disk"), inv, repo)
    except (S.CliError, R.ProfileError, SetupError) as e:
        return str(e).removesuffix(" Nothing started.")
    return None


def ple_disk_fix(a: Answers, inv: pf.Inventory, repo: Path) -> str | None:
    """The layout refused these flags with the table in RAM: the explicit NVMe choice when the same flags plan with it
    (named, never picked), else None."""
    if not fn_family(a.model) or a.ple_store == "disk" or ple_store_reason(a) is not None:
        return None
    try:
        serve_plan(replace(a, ple_store="disk"), inv, repo)
    except (S.CliError, R.ProfileError, SetupError):
        return None
    return f"the PLE table on NVMe, chosen explicitly with --ple-store disk ({PS.DISK_COST})"


def reconcile_ple_store(a: Answers, args: argparse.Namespace, ui: Asker) -> Answers:
    """RAM is the default and NVMe only an explicit choice of this run (--ple-store disk, or the answer to the question).
    A disk answer saved by an earlier setup is not kept: it falls back to RAM with one line under --yes and in a normal setup,
    and is asked again only with --ask."""
    if fn_family(a.model) and args.ple_store is None and a.ple_store == "disk":
        a.ple_store, a.ple_reask = "ram", True
        if ui.yes or ui.brief:
            ui.say("  PLE store: RAM; an NVMe answer saved by an earlier setup is not kept (--ple-store disk chooses NVMe)")
    return a


def _ask_ple_store(a: Answers, inv: pf.Inventory, ui: Asker, args: argparse.Namespace, repo: Path) -> Answers:
    """The PLE store question: Flash-Next family only, after the folder (the answer depends on where the table is); NVMe
    only (``merlin serve`` warns and runs elsewhere); never with --ple-store; never under --yes (RAM). Enter means RAM."""
    if not fn_family(a.model) or args.ple_store is not None:
        return a
    why = ple_store_reason(a) or ple_disk_refusal(a, inv, repo)
    if why is not None:
        if not ui.yes:
            ui.say(f"  PLE store: RAM; {why}")
        a.ple_store = "ram"
        return a
    if ui.yes:
        return a
    t = PLE_TABLES[a.ple_table or PLE_DEFAULT]
    ui.section("PLE table", "(Enter = RAM)")
    if a.ple_reask:
        ui.para("An earlier setup saved NVMe; RAM is the default, so it is asked again.", "  ")
    gib = 19.07 if a.model in L.QWEN4_CHECKPOINTS and t.key == "fp8" else table_gib(a.model, t.key)  # Qwen4-35B-A3B's own table, not Flash-Next's 47.68
    ui.para(f"RAM holds the table in host memory (~{gib:.1f} GiB). NVMe (experimental) reads its rows from the model files and frees "
            f"that memory, at a cost: {PS.DISK_COST}.", "  ")
    answer = ui.ask("PLE table: RAM or NVMe? (ram/nvme)", "ram", ["ram", "nvme"])
    a.ple_store = "disk" if answer == "nvme" else "ram"
    return a


def _ask_context(a: Answers, inv: pf.Inventory, ui: Asker, args: argparse.Namespace, repo: Path) -> Answers:
    if args.context is not None or ui.yes or not yarn_family(a.model):
        return a
    ui.section("Context", "(Enter = native; pool fit checked before download)")
    plans: list[S.Plan] = []
    try:
        plans = serve_plan(replace(a, context=None), inv, repo)
        profile = plans[0].profile_id
    except (S.CliError, SetupError):
        profile = ""  # the normal pre-download report explains a layout refusal
    if qwen4_model(a.model):
        _say_qwen4_context(a, plans, ui)
        return _read_context(a, ui)
    ui.say("  native: 262K (262,144), no YaRN")
    for size, factor in ((393216, 1.5), (524288, 2.0), (1048576, 4.0)):
        label = L.C.qualification(a.model, profile, a.spec or "mtp", factor)
        ui.say(f"  {size}: YaRN {factor:g}, {label}")
    ui.say("  1M needs a pool that fits it; of the Flash-Next 4x3090 profiles, fn-quad-3090 has one.")
    return _read_context(a, ui)


ONE_TOKEN_CONTEXT = "a context of 1 token holds no prompt and no reply; give at least 2"


BRIEF_HINT = "(recommended answers; ./setup.sh --ask asks each one)"


def free_port(port: int, a: Any, inv: pf.Inventory, ui: Asker, args: argparse.Namespace) -> int:
    """For the first setup of this checkout: ``port``, or the next one up when another program holds it (every port of
    --instances N). --port, a saved port, --yes, --simulate and an existing install are never moved (a second model
    takes the first one's place on the cards); the start reports a busy port."""
    if args.yes or inv.source != "probe" or (REPO / ".merlin" / SETUP_JSON).is_file():
        return port
    n = a.instances or 1
    try:
        for p in range(port, min(port + 20, 65537 - n)):
            if all(L.port_free(a.host, p + i) for i in range(n)):
                if p != port:
                    ui.note("NOTE", f"port {port} is in use by another program, so the server gets port {p} (--port picks another)")
                return p
    except (L.LaunchError, OSError):
        pass  # an address this machine cannot bind: the start says so
    return port


def fits_instead(model: str | None, inv: pf.Inventory) -> str:
    """The command for the recommended model when it is another one and is expected to run, else ""."""
    rec, why = recommend(inv)
    return f"./setup.sh --model {rec} fits this PC" if rec and rec != model and "expect an OOM" not in why else ""


def proceed_question(plan: DownloadPlan) -> str:
    total = plan.known_total()
    size = f", {'at least ' if plan.unknown() else ''}{gib(total)} in total" if total else ""
    return f"Proceed with the downloads above{size}? (y/n)"


def _read_port(ui: Asker, default: str) -> int:
    while True:  # a typo asks again; piped answers that have run out give the default
        p = ui.ask("Port", default)
        if p.isascii() and p.isdigit() and len(p) <= 5 and 1 <= int(p) <= 65535:
            return int(p)
        ui.say(f"  port {p!r}: 1..65535")


def _read_context(a: Answers, ui: Asker) -> Answers:
    default = str(a.context) if a.context else "native"
    while True:  # as the port
        value = ui.ask("Context (native, tokens, or binary k/m)", default)
        try:
            context = None if value == "native" else L.C.parse_size(value)
        except ValueError as e:
            ui.say(f"  {e}")
            continue
        if context == 1:
            ui.say(f"  {ONE_TOKEN_CONTEXT}")
            continue
        a.context = context
        return a


def qwen4_served_length(plan: S.Plan) -> int:
    """The context length the selected Qwen 4 row serves with no --context: its --max-model-len (1,048,576 where the row's pool
    fits it, 262,144 on the others)."""
    flags = L._flag_values(plan.vllm.args + plan.vllm.extra)
    return int(L.C.vllm_size(flags["--max-model-len"]))


def _say_qwen4_context(a: Answers, plans: list[S.Plan], ui: Asker) -> None:
    """The Context menu of a Qwen 4 pack: native is the selected row's served length, nothing is YaRN (the model is 1M native;
    nothing above 1,048,576 is offered), and each size is checked against the row's replay capacity (the registry's KV pool at
    the resolved pin) the way the pre-download plan check does."""
    plan = plans[0].vllm if plans and plans[0].vllm is not None else None
    served = qwen4_served_length(plans[0]) if plan is not None else QWEN4_NATIVE_CONTEXT
    if served == QWEN4_NATIVE_CONTEXT:
        ui.say(f"  native: 1M ({served:,}), no YaRN; this row serves it")
    else:
        ui.say(f"  native: {served // 1024}K ({served:,}), no YaRN; this row serves it")
        ui.say(f"  The model is 1M ({QWEN4_NATIVE_CONTEXT:,}) native: a longer size needs a pool that fits it")
    pool = None
    if plan is not None:
        try:
            pool = L.C.resolved_pool(plan, L._flag_values(plan.args + plan.extra))
        except ValueError:
            pool = None
    fits: dict[int, int] = {}  # the registry's engine fits (fit_131k / fit_262k / fit_1m) of the drafter this row serves
    if plan is not None:
        prof = plan.profile or {}
        d2 = ((prof.get("serve") or {}).get("qwen4_dflash2") or {}) if plan.caller_env.get("SPEC") == "dflash2" else {}
        cap = prof.get("capacity") or {}
        for key, length in (("fit_131k", 131072), ("fit_262k", 262144), ("fit_1m", 1048576)):
            v = d2.get(key) if d2.get(key) is not None else cap.get(key)
            if isinstance(v, int):
                fits[length] = v
    for size in QWEN4_CONTEXT_SIZES:
        if size == served:
            continue
        if pool is None:
            fit = "pool fit checked before download"
        elif size > pool:
            fit = f"does not fit this row's pool (~{pool:,} tokens)"
        else:
            n = fits.get(size)
            n = pool // size if n is None else n  # the row's engine fit (registry fit_*), else the pool alone
            fit = f"fits this row's pool (~{pool:,} tokens, {n} full-context session{'s' if n != 1 else ''})"
        ui.say(f"  {size}: no YaRN, {fit}")
    ui.say(f"  Nothing above {QWEN4_NATIVE_CONTEXT:,} is offered: no YaRN recipe has run on Qwen4-35B-A3B.")


def _ask_spec(a: Answers, inv: pf.Inventory, ui: Asker, args: argparse.Namespace, repo: Path) -> Answers:
    """The one Drafter question: Flash-Next rows with a qualified DFlash2 geometry only, never under --yes or with
    --spec; elsewhere MTP (the only drafter there)."""
    if not fn_family(a.model) or args.spec is not None:
        return a
    row = dflash2_layout_row(a, inv, repo)
    qualified = row is not None
    # On a row whose default is DFlash2 the default is DFlash2 whatever a
    # saved answer says (an earlier run saved the then-default mtp); --spec mtp keeps the MTP head
    default = default_spec_for(a, inv, repo) if qualified else SPEC_DEFAULT
    if ui.yes or not qualified:
        a.spec = "dflash2" if qualified and (a.spec == "dflash2" or default == "dflash2") else SPEC_DEFAULT  # a saved DFlash2 answer stays where it can run
        return a
    ui.section("Drafter", "(Enter = recommended)")
    titles = DFLASH2_TITLES_QWEN4 if qwen4_model(a.model) else dflash2_titles(row)
    for i, k in enumerate(S.SPEC_CHOICES, 1):
        first = f"  {i}) {k:<8} "
        ui.para(titles[k], first, " " * len(first))
    a.spec = ui.ask("Drafter", default if default == "dflash2" else (a.spec or SPEC_DEFAULT), list(S.SPEC_CHOICES))
    return a


def swarm_row(a: Answers, inv: pf.Inventory, repo: Path = REPO) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """(profile, swarm cap block) when every server this layout starts is a row that has a qualified swarm cap, else None."""
    if not swarm_family(a.model):
        return None
    try:
        plans = serve_plan(a, inv, repo)
    except (S.CliError, R.ProfileError):
        return None
    profs = [p.vllm.profile for p in plans if p.vllm is not None]
    if not profs or len(profs) != len(plans) or not all(L.swarm_gate(pr) for pr in profs):
        return None
    return profs[0], L.swarm_gate(profs[0])


def _ask_swarm(a: Answers, inv: pf.Inventory, ui: Asker, args: argparse.Namespace, repo: Path) -> Answers:
    """The one Swarm question: asked only on rows that have a swarm cap (beside DFlash2 only where a run covered
    both: the Qwen 4 rows that carry a tested serve.qwen4_dflash2.swarm), never under --yes or with --swarm / --no-swarm / an explicit --kv-ram-cache 0; default no. When the questions run
    (first run, --reconfigure) a saved swarm answer stays where its row has a cap and is reset to no where it has none; a
    saved set that skips the questions reaches the plan check instead, which refuses a swarm answer on a row without a cap
    (fails closed: nothing starts at a cap the user did not choose)."""
    if not swarm_family(a.model) or args.swarm is not None or args.kv_ram_cache_gib == 0:
        return a  # a flag decided it, or --kv-ram-cache 0 turned the cache (which the swarm cap needs) off on purpose
    row = swarm_row(a, inv, repo)
    # DFlash2 is the default drafter on the Qwen 4 rows; a row a qualification run has covered
    # for --swarm with --spec dflash2 keeps the question, any other row beside DFlash2 stays off
    if row is None or (a.spec == "dflash2" and not L.swarm_dflash2_ok(row[0])):
        a.swarm = False
        return a
    if ui.yes:
        return a
    prof, gate = row
    cap, need, ranks = int(gate["max_num_seqs"]), int(gate["min_gib_per_rank"]), int(prof["match"]["cards"])
    ui.section("Swarm", "(experimental)")
    ui.para(f"Up to {cap} sessions at once instead of {prof['serve']['max_num_seqs']}. Needs the KV RAM cache at {need * ranks}g of host "
            f"RAM per server ({need} GiB per rank over {ranks} ranks), which setup sets for you unless --kv-ram-cache says more.", "  ")
    a.swarm = ui.ask("Swarm mode? (y/n)", "y" if a.swarm else "n", ["y", "n", "yes", "no"]) in ("y", "yes")
    return a


def _spec_hint(spec: str | None, row: dict[str, Any] | None) -> str:
    """What the other drafter of the row offers; nothing where it has none."""
    if row is None:
        return ""
    mtp, df2 = S.dflash2_fits(row)
    if spec != "dflash2":
        return f"--spec dflash2 for faster decode ({df2[1]}x262K)" if S.dflash2_measured(row) else f"--spec dflash2 (untested here, {df2[1]}x262K)"
    if row["capacity"]["pool_tokens"] > row["serve"]["dflash2"]["pool_tokens"]:
        return f"--spec mtp for the bigger pool ({mtp[0]}x131K)"
    return "--spec mtp for the MTP head"


def flag_rows(a: Answers, inv: pf.Inventory, repo: Path = REPO) -> list[tuple[str, str, str]]:
    """The Flash-Next answers set by flags (or the Drafter question): (name, value, the flag that changes it); for the
    27B and Ornith 1.5 only the KV RAM cache, and only when it is on (untested)."""
    context_rows = [("Context", f"{a.context:,} tokens", "--context SIZE")] if a.context else []
    swarm_rows = context_rows + [("Swarm", "on (experimental)", "--no-swarm for the default session cap")] if swarm_family(a.model) and a.swarm else context_rows
    if not fn_family(a.model):
        rows = []
        if tier_family(a.model) and a.kv_ram_cache_gib:
            label = {"ornith": "untested ⚫ on Ornith 1.5", "inkling2-mini": "untested ⚫ on Inkling 2 Mini"}.get(
                FAMILY[a.model], "experimental")  # 27B
            rows.append(("KV RAM cache", f"{a.kv_ram_cache_gib}g per server ({label})", "--kv-ram-cache 0 to turn it off"))
        return rows + swarm_rows
    spec = "DFlash2" if a.spec == "dflash2" else "MTP"
    if qwen4_model(a.model):  # Qwen4's MTP pool is the smaller one (card section 6): no pool hint, only the drafter
        spec_hint = ("--spec mtp for the MTP head (K=3, no drafter download)" if a.spec == "dflash2"
                     else "--spec dflash2 for faster decode (the default)" if dflash2_qualified(a, inv, repo) else "")
    else:
        spec_hint = _spec_hint(a.spec, dflash2_layout_row(a, inv, repo))
    if a.kv_ram_cache_gib:
        row = swarm_row(a, inv, repo)
        tested = S.kv_ram_cache_tested_gib(row[0], int(row[0]["match"]["cards"])) if row else S.KV_RAM_CACHE_TESTED_GIB
        cache = f"{a.kv_ram_cache_gib}g per server" + (f" (untested \u26ab above {tested}g)"
                                                      if S.kv_ram_cache_untested(a.kv_ram_cache_gib, tested) else " (experimental)")
        cache_hint = "--kv-ram-cache 0 to turn it off"
    elif a.swarm:
        cache, cache_hint = "sized by --swarm", "--kv-ram-cache SIZE to set another size"
    else:
        # The cache is qualified with MTP only: no hint to turn it on beside DFlash2, except a Qwen 4 row a qualification run
        # covered, which names its qualified size
        hint = "--kv-ram-cache 24g to keep evicted prefixes in RAM"
        if a.spec == "dflash2":
            row = swarm_row(a, inv, repo)
            hint = (f"--kv-ram-cache {L.dflash2_tier_min_gib(row[0]) * int(row[0]['match']['cards'])}g or more to keep evicted prefixes in RAM"
                    if row and fn_family(a.model) and L.dflash2_tier_min_gib(row[0]) is not None else "")
        cache, cache_hint = "off", hint
    ple = "INT6 g32" if is_variant(a.ple_table) else "BF16" if a.ple_table == "bf16" else "FP8"
    store = ("NVMe (experimental)", "--ple-store ram") if a.ple_store == "disk" else ("RAM", "--ple-store disk")
    return [("Drafter", spec, spec_hint), ("KV RAM cache", cache, cache_hint), *swarm_rows,
            ("PLE table", ple, "--ple fp8 for the FP8 table" if is_variant(a.ple_table) or a.ple_table == "bf16" else
             f"--ple bf16 for the BF16 table (~{table_gib(a.model, 'bf16'):.0f} GiB of host RAM)" if a.model in PLE_BF16_MODELS and bf16_offered(repo)
             else ""),
            ("PLE store", *store)]


def say_flag_rows(a: Answers, inv: pf.Inventory, ui: Asker, repo: Path = REPO) -> None:
    rows = flag_rows(a, inv, repo)
    if not rows:
        return
    vw = max(len(v) for _, v, _ in rows)
    for k, v, hint in rows:
        ui.row(f"  {k}", f"{v:<{vw}}  {hint}".rstrip(), 14)


def answers_block(a: Answers, inv: pf.Inventory, ui: Asker, title: str, hint: str = "", repo: Path = REPO) -> None:
    """The answers as aligned rows (the --yes summary and a saved re-run); for Flash-Next also the drafter, KV RAM
    cache and PLE table rows with the flag that changes each."""
    access = access_label(a.host)
    ui.section(title, hint)
    rows = [("model", a.model), ("layout", layout_label(a))]
    rows += [("folder", str(a.checkpoint_dir())), ("access", access + (", API key" if a.api_key else "")), ("port", str(a.port))]
    for k, v in rows:
        if ui.brief and v == "default layout":
            continue  # says nothing
        ui.row(f"  {k}", v or "", 14 if fn_family(a.model) else 9)
    say_flag_rows(a, inv, ui, repo)


def _ask_model(a: Answers, inv: pf.Inventory, ui: Asker, args: argparse.Namespace, table: dict[str, Any],
               saved: dict[str, Any] | None) -> Answers:
    rec, why = recommend(inv)
    menus = not ui.yes and args.model is None
    if menus:
        ui.section("Model", "(Enter = recommended)")
        sizes = {m: gib(table["checkpoints"][m].get("bytes")) if table["checkpoints"][m].get("bytes") else "" for m in MODELS}
        sizes[H.MODEL] = gib(H.PACK_BYTES)
        sizes[H41.CHECKPOINT] = gib(H.pack_bytes(model=H41.CHECKPOINT)) if H.pack_bytes(model=H41.CHECKPOINT) else ""
        for m in LANES:
            sizes[m] = gib(table["checkpoints"].get(m, {}).get("bytes"))
        titles = {**TITLE, H.MODEL: H.TITLE, H41.CHECKPOINT: H.TITLE.replace("Hy4 Flash", H41.TITLE), **{m: lane.TITLE for m, lane in LANES.items()}}
        nw, sw = max(map(len, CHOICES)), max(map(len, sizes.values()))
        iw = len(f"{len(CHOICES)})")
        for i, m in enumerate(CHOICES, 1):
            first = f"  {f'{i})':>{iw}} {m:<{nw}}  {sizes[m]:>{sw}}  "
            tag = "  (recommended)" if m == rec else ""
            ui.para(titles[m] + tag, first, " " * len(first))
        ui.para(f"why {rec}: {why}" if rec else f"no recommendation: {why}", " " * (iw + 3), code="2")
    else:
        ui.gap()
        if args.model is None or args.model == rec:  # --model names another model: no advice for a model not installed
            ui.row("Recommended", f"{rec} - {why}" if rec else f"none - {why}")
    if args.model is None:
        before = a.model
        a.model = ui.ask("Model", a.model or rec or "27b", CHOICES)
        reuse_flags_check(args, a.model)  # a model picked here is held to the same flags as one named or saved
        if a.model != before:  # another model: its own saved block, or its defaults (never the other model's folder)
            block = _valid_saved(saved)["models"].get(a.model, {})
            for k in PER_MODEL:  # a flag given on the command line stays, and is reapplied (normalize_fn cleared it before a model was known)
                v = getattr(args, k)
                setattr(a, k, block.get(k) if v is None else v)
            a = reconcile_ple_store(a, args, ui)  # the new block's saved NVMe answer is not kept either
            a.vision = block.get("vision") if args.vision is None else args.vision
            a.max_pixels = block.get("max_pixels")
    else:
        ui.row("Model", f"{a.model} (--model)")
    if a.model in (*H41.CHECKPOINTS, *LANES):  # its row, checks and questions are hy4_main's / nemochonk_setup's
        return a
    if _choose(a.model, inv) is None:
        ui.note("NOTE", f"no {a.model} layout fits this hardware ("
                + (f"merlin list {a.model} shows its rows)" if qwen4_model(a.model) else f"merlin doctor --model {a.model} explains)"))
    return a


def _ask_layout(a: Answers, inv: pf.Inventory, ui: Asker, args: argparse.Namespace, repo: Path) -> Answers:
    opts = layouts(a.model, inv, repo)
    if opts and args.tp is None and args.instances is None:
        labels = [o.label for o in opts]
        rec_opt = next(o for o in opts if o.recommended)
        if ui.yes:
            if not ui.brief:  # a normal setup: the answers block names the layout, the serve command its row
                ui.row("Layout", f"{rec_opt.label}: {rec_opt.text} ({rec_opt.why}"
                       + (f"; {len(opts) - 1} other option(s) with --reconfigure)" if len(opts) > 1 else ")"))
        else:
            ui.section("Layout", "(Enter = recommended)")
            lw, iw = max(len(o.label) for o in opts), len(f"{len(opts)})")
            for i, o in enumerate(opts, 1):
                first = f"  {f'{i})':>{iw}} {o.label:<{lw}}  "
                ui.para(o.text + ("  (recommended)" if o.recommended else ""), first, " " * len(first))
            ui.para(f"why {rec_opt.label}: {rec_opt.why}", " " * (iw + 3), code="2")
        cur = layout_label(a) if (a.tp or a.instances) else rec_opt.label  # a saved layout stays the default; else the recommendation
        pick = ui.ask("Layout", cur if cur in labels else rec_opt.label, labels)
        chosen = next(o for o in opts if o.label == pick)
        a.tp, a.instances = chosen.tp, chosen.instances
    elif args.tp is not None or args.instances is not None:
        ui.row("Layout", f"{layout_label(a)} (flags)")
    # the selector's measured note; a normal setup prints it once, under the serve command
    notes = [] if ui.brief else [n for n in layout_notes(a, inv, repo) if n.startswith("P2P is off")]
    if notes:  # every note repeats under the serve command
        ui.gap()
    for note in notes:
        ui.note("NOTE", note)
    return a


def access_kind(host: Any) -> str:
    """The Access answer a saved bind stands for: ``local`` for 127.0.0.1 (and ``localhost``, which setup saves as
    127.0.0.1), ``network`` for 0.0.0.0, ``keep`` for any other valid address (::1, ::, a specific interface): the two
    first choices write exactly 127.0.0.1 and 0.0.0.0, so any other bind is offered as its own choice and a re-asked
    question never changes it. A malformed value is ``network``, as before: it is never offered to be kept."""
    if host in ("127.0.0.1", "localhost"):
        return "local"
    if host == "0.0.0.0" or not _valid_host(host):
        return "network"
    return "keep"


def access_label(host: str) -> str:
    """The access row of the answers: local for a loopback bind, network for a wildcard, else the one address."""
    if L.is_loopback(host):
        return f"local ({host})"
    return f"network ({host})" if L.is_wildcard(host) else f"this address only ({host})"


def _keep_text(host: str) -> str:
    if L.is_loopback(host):
        return f"this machine only ({host}, the saved address)"
    if L.is_wildcard(host):
        return f"every host that can reach this machine ({host}, the saved address), an API key is required"
    return f"the saved address {host} only, an API key is required"


def _ask_access(a: Answers, ui: Asker, args: argparse.Namespace, key_path: Path, ask: bool = True) -> Answers:
    """``ask`` False (a saved set is reused): the saved address stays, its key is still made when it has none."""
    if args.host is None and (ask or not a.host):
        cur = access_kind(a.host)
        keep = a.host if cur == "keep" else None
        if not ui.yes:
            ui.section("Access")
            ui.say("  1) local    this machine only (127.0.0.1)")
            ui.para("every host that can reach this machine (0.0.0.0), an API key is required", "  2) network  ")
            if keep:
                ui.para(_keep_text(keep), "  3) keep     ")
        pick = ui.ask("Access", cur, ["local", "network"] + (["keep"] if keep else []))
        a.host = {"local": "127.0.0.1", "network": "0.0.0.0"}.get(pick, keep)
    if not L.is_loopback(a.host) and not a.api_key:
        a.api_key = secrets.token_urlsafe(32)
        ui.gap()
        ui.para(f"API key, shown this once (kept in {key_path}, mode 0600):", "  ")
        ui.say("      " + ui.style(a.api_key))
        ui.para("Clients send `Authorization: Bearer <key>`; `cat` that file prints it again.", "  ")
    if L.is_loopback(a.host) and not args.api_key:
        a.api_key = None
    return a


REVIEW_ITEMS = ("model", "layout", "folder", "access", "port")


def review_answers(a: Answers, inv: pf.Inventory, ui: Asker, args: argparse.Namespace, repo: Path, table: dict[str, Any],
                   saved: dict[str, Any] | None, key_path: Path) -> Answers:
    """After the questions and before any check or download: list the answers and re-ask any one of them, as often as
    wanted, until Enter. Answers given by flags are shown but not offered. Another model asks its own layout, folder
    and port again (they belong to the model)."""
    flagged = {"model": args.model is not None, "layout": args.tp is not None or args.instances is not None,
               "folder": args.models_dir is not None, "access": args.host is not None, "port": args.port is not None}
    while True:
        values = {"model": a.model, "layout": layout_label(a), "folder": str(a.checkpoint_dir()),
                  "access": access_label(a.host) + ("" if L.is_loopback(a.host) else ", API key"),
                  "port": str(a.port or default_port(a.model))}
        open_ = [k for k in REVIEW_ITEMS if not flagged[k]]
        if not open_:
            return a
        ui.section("Your answers", "(nothing is downloaded or saved yet)")
        for i, k in enumerate(open_, 1):
            ui.say(f"  {i}) {k:<7} {values[k]}")
        for k in REVIEW_ITEMS:
            if flagged[k]:
                ui.say(f"     {k:<7} {values[k]} (flag)")
        say_flag_rows(a, inv, ui, repo)
        pick = ui.ask(f"Change an answer? (Enter = no, or 1-{len(open_)})", "no", open_ + ["no", "n"])
        if pick in ("no", "n"):
            return a
        before = a.model
        a = ask_questions(a, inv, ui, args, repo, table, saved, key_path, only={pick})
        if a.model in (*H41.CHECKPOINTS, *LANES):  # hy4_main / nemochonk_setup ask their own folder, access and port
            return a
        if pick == "model" and a.model != before:
            a = ask_questions(a, inv, ui, args, repo, table, saved, key_path, only={"layout", "drafter", "swarm", "context", "folder", "port"})
        elif pick == "layout":
            a = ask_questions(a, inv, ui, args, repo, table, saved, key_path, only={"drafter", "swarm", "context"})  # the row may have changed


def kv_ram_cache_per_rank(a: Answers, sizes: list[int], rows: list[str] | None = None) -> int:
    """--kv-ram-cache as the engine's GiB per rank over ``sizes`` (TP x PP of each server), rounded down; 0 when off or
    below one 262K restore unit on the ``rows`` (profile ids) the layout starts (ple_tier_problems refuses that)."""
    if not tier_family(a.model) or not a.kv_ram_cache_gib:
        return 0
    try:
        return S.kv_ram_cache_per_rank(a.kv_ram_cache_gib, sizes, restore_unit_minimum(a.model, rows, sizes, spec=a.spec))
    except S.CliError:
        return 0


def restore_unit_minimum(model: str | None, rows: list[str] | None, sizes: list[int],
                         spec: str | None = None) -> int | None:
    """GiB per rank one 262K restore unit needs on every row (profile id) the layout starts, on the KV dtype serve will
    use (an exported KV_DTYPE=fp8 swaps in the row's FP8 capacity, as serve_plan does); None (serve's 4 GiB per server
    rule) when the rows are not known."""
    family = S.CHECKPOINTS.get(model or "")
    if not rows or not family:
        return None
    try:
        reg = R.with_kv_dtype(R.for_checkpoint(R.load_registry(family), model), os.environ.get("KV_DTYPE"))
        return max(R.restore_unit_min_gib_per_rank(family, R.get_profile(reg, pid), n, spec=spec)
                   for pid, n in zip(rows, sizes))
    except (R.ProfileError, OSError, ValueError):
        return None


def dflash2_tier_rows(model: str | None, rows: list[str] | None) -> list[dict[str, Any]]:
    """the profiles of ``rows`` (the layout's server rows) when the model is a Flash-Next family
    pack and every one has been qualified for DFlash2 with the KV RAM cache (L.dflash2_tier_min_gib: a Qwen 4 row, or the
    Flash-Next row with a serve.dflash2.swarm block, GitHub #51); [] otherwise (the cache stays MTP-only)."""
    if not rows or not fn_family(model):
        return []
    by_id = {q["id"]: q for q in R.load_registry("flash-next")["profiles"]}
    profs = [by_id.get(r) for r in rows]
    return [] if any(q is None or L.dflash2_tier_min_gib(q) is None for q in profs) else profs  # type: ignore[arg-type]


DFLASH2_TIER_FIX = "--kv-ram-cache 0 (off; it also drops a saved size), or --spec mtp (the default)"


def dflash2_tier_text(a: Answers, args: argparse.Namespace | None = None) -> str:
    """Why a KV RAM cache with --spec dflash2 is refused: the cache is qualified with MTP only, and
    merlin serve refuses the pair, so setup says so before anything downloads."""
    saved = " (saved)" if args is None or getattr(args, "kv_ram_cache_gib", None) is None else ""
    return (f"--kv-ram-cache {a.kv_ram_cache_gib}g{saved} with --spec dflash2: the KV RAM cache is qualified with MTP "
            "only; merlin serve refuses the pair")


def ple_tier_problems(a: Answers, args: argparse.Namespace, repo: Path, table: dict[str, Any], sizes: list[int],
                      rows: list[str] | None = None) -> list[Problem]:
    """--ple int6 / --kv-ram-cache (given now or saved) refused before anything downloads: INT6 where this build cannot serve
    it (int6_reason), a tier too small for one 262K restore unit over ``sizes`` (TP x PP of each server), and
    --ple int6 on a model outside the Flash-Next family, or --kv-ram-cache on one outside the Flash-Next, 27B and Ornith
    families."""
    out = []
    if not fn_family(a.model):
        if is_variant(args.ple) or (args.kv_ram_cache_gib and not tier_family(a.model)):
            flag = "--ple int6" if is_variant(args.ple) else "--kv-ram-cache"
            out.append(Problem("FAIL", "ple", f"{flag} does not apply to {a.model}",
                               "drop the flag, or choose " + " / ".join(PLE_INT6_MODELS if is_variant(args.ple)
                                                                         else ("flash-next", "swift1.5", "swift1.5-huihui"))))
            return out
        if a.kv_ram_cache_gib:
            try:
                S.kv_ram_cache_per_rank(a.kv_ram_cache_gib, sizes, restore_unit_minimum(a.model, rows, sizes, spec=a.spec))
            except S.CliError as e:
                out.append(Problem("FAIL", "kv-tier", str(e).removesuffix(" Nothing started."),
                                   "give a larger size, or --kv-ram-cache 0 (off)"))
        return out
    if is_variant(a.ple_table):
        why = int6_reason(a.model, repo, table)
        if why:
            out.append(Problem("FAIL", "ple", f"--ple int6: the INT6 g32 PLE table cannot be served here: {why}",
                               "--ple fp8 (the default; it also drops a saved int6)"))
    if a.ple_table == "bf16" and not qwen4_model(a.model):
        why = bf16_reason(a.model, repo, table, a.pack_dir())
        if why:
            out.append(Problem("FAIL", "ple", f"--ple bf16: {why}", "--ple fp8 (the default; it also drops a saved bf16)"))
    qualified = dflash2_row_ids(a.model)
    if a.spec == "dflash2" and not all(r in qualified for r in rows or []):
        out.append(Problem("FAIL", "spec", f"--spec dflash2: {', '.join(rows or [])} has no qualified DFlash2 geometry (its KV pin "
                           f"is the MTP one); DFlash2 rows: {', '.join(qualified)}", "--spec mtp (the default) on this hardware"))
    if a.spec == "dflash2" and a.kv_ram_cache_gib:
        # A Qwen 4 row a qualification run covered takes the cache with DFlash2 at the size it
        # was qualified with or more; every other row keeps the refusal
        q4rows = dflash2_tier_rows(a.model, rows)
        if not q4rows:
            out.append(Problem("FAIL", "kv-tier", dflash2_tier_text(a, args), DFLASH2_TIER_FIX))
        elif len(set(sizes)) == 1:
            for pr in q4rows:
                if a.kv_ram_cache_gib // sizes[0] < L.dflash2_tier_min_gib(pr):
                    need = L.dflash2_tier_min_gib(pr)
                    out.append(Problem("FAIL", "kv-tier", L.dflash2_tier_refusal(pr, a.kv_ram_cache_gib // sizes[0]),
                                       f"--kv-ram-cache {need * sizes[0]}g or more, --kv-ram-cache 0 (off), or --spec mtp"))
                    break
    if a.kv_ram_cache_gib:
        try:
            S.kv_ram_cache_per_rank(a.kv_ram_cache_gib, sizes, restore_unit_minimum(a.model, rows, sizes, spec=a.spec))
        except S.CliError as e:
            out.append(Problem("FAIL", "kv-tier", str(e).removesuffix(" Nothing started."),
                               "give a larger size, or --kv-ram-cache 0 (off)"))
    return out


def kv_disk_problems(a: Answers, args: argparse.Namespace, sizes: list[int]) -> list[Problem]:
    """``--kv-disk-cache`` (this run's flags) refused before anything downloads: no KV RAM cache
    under it, a refused lane, or a folder that is not local NVMe with room and a working O_DIRECT. Never offered unasked: the NVMe
    KV cache is experimental and stays a flag."""
    try:
        f = KD.flags_from_args(args)
    except KD.KvDiskError as e:
        return [Problem("FAIL", "kv-disk", str(e), "")]
    if f is None or not f.size_gib:
        return []
    model = S.CHECKPOINTS.get(a.model or "", "")
    if not a.kv_ram_cache_gib:
        return [Problem("FAIL", "kv-disk", "--kv-disk-cache sits under the KV RAM cache and there is none", "add --kv-ram-cache SIZE, or drop --kv-disk-cache")]
    out: list[Problem] = []
    try:
        per = KD.per_rank(f.size_gib, sizes[0])
        res = KD.validate_env({**{k: v for k, v in os.environ.items() if k.startswith(KD.PREFIX)}, **KD.env_from_flags(f, per)},
                              model=model, ranks=sizes[0], ram_gib_per_rank=max(1, a.kv_ram_cache_gib // sizes[0]))
        assert res is not None
    except KD.KvDiskError as e:
        return [Problem("FAIL", "kv-disk", str(e).removesuffix(" Nothing started."), "")]
    rep = KD.host_check(res, dry_run=bool(getattr(args, "dry_run", False)))
    out += [Problem("FAIL", "kv-disk", why, "a folder on a local NVMe drive (--kv-disk-dir), or drop --kv-disk-cache") for why in rep.failures]
    out += [Problem("WARN", "kv-disk", why) for why in rep.warnings]
    return out


def cache_explicitly_off(args: argparse.Namespace | None) -> bool:
    """--kv-ram-cache 0 was given on this command line: an explicit cache-off, which is not the same as no cache given (the
    answers carry 0 for both, so the difference lives in the flag)."""
    return args is not None and getattr(args, "kv_ram_cache_gib", None) == 0


def effective_answers(a: Answers, plans: list[S.Plan], sizes: list[int], args: argparse.Namespace | None = None) -> Answers:
    """The answers as merlin serve will run them: --swarm without --kv-ram-cache gets the KV RAM cache sized for the cap
    (never when the cache was explicitly turned off: swarm_problems refuses that pair)."""
    if not a.swarm or a.kv_ram_cache_gib or len(set(sizes)) != 1 or cache_explicitly_off(args):
        return a
    gates = [L.swarm_gate(p.vllm.profile) for p in plans if p.vllm is not None]
    if not gates or not all(gates):
        return a
    return replace(a, kv_ram_cache_gib=int(gates[0]["min_gib_per_rank"]) * sizes[0])


SWARM_RAM_FIX = "--no-swarm (the default session cap needs no KV RAM cache); or add RAM (or raise the container's memory limit)"


def swarm_problems(a: Answers, plans: list[S.Plan], sizes: list[int], args: argparse.Namespace | None = None) -> list[Problem]:
    """--swarm refused before anything downloads, after the saved answers, the flags and the questions are merged: an explicit
    ``--kv-ram-cache 0`` beside swarm mode (a saved answer, --swarm or the question: the user is not silently given a 48g
    cache, nor silently dropped to the default cap), a row with no swarm cap (naming the rows that have one), DFlash2 (whose
    cache is refused), or a --kv-ram-cache under the size the cap was qualified with (never raised)."""
    if not a.swarm:
        return []
    profs = [p.vllm.profile for p in plans if p.vllm is not None]
    if cache_explicitly_off(args):
        src = "--swarm" if getattr(args, "swarm", None) else "your saved answer"
        # the size the row's cap was qualified at (min_gib_per_rank x ranks: 48g / 64g on the Qwen4 2 x / quad 3090 rows,
        # 48g on Flash-Next, 12g on Hy4 Flash), not one generic figure
        gate = L.swarm_gate(profs[0]) if profs else None
        size = f"{int(gate['min_gib_per_rank']) * sizes[0]}g" if gate and sizes else "the row's qualified size"
        return [Problem("FAIL", "swarm", f"--kv-ram-cache 0 turns the KV RAM cache off, but swarm mode is on ({src}) and its session cap "
                        f"needs the cache (qualified at {size}); nothing is changed for you",
                        "--no-swarm to keep the cache off at the default session cap, or leave out --kv-ram-cache 0 "
                        f"(the cache is then sized for the swarm cap) or give --kv-ram-cache {size} or more")]
    for pr in profs:
        if not L.swarm_gate(pr):
            return [Problem("FAIL", "swarm", L.swarm_not_qualified(pr["id"]), "--no-swarm (the default session cap), or a layout whose row has a swarm cap")]
    out = []
    if a.spec == "dflash2":
        # A Qwen 4 row a qualification run has covered takes both
        for pr in profs:
            if not L.swarm_dflash2_ok(pr):
                out.append(Problem("FAIL", "swarm", L.swarm_dflash2_refusal(pr).replace("--swarm (SWARM=1) with SPEC=dflash2 (--spec dflash2)", "--swarm with --spec dflash2", 1),
                                   "--no-swarm, or --spec mtp (the default)"))
                break
    if a.kv_ram_cache_gib and profs and len(set(sizes)) == 1:
        need = int(L.swarm_gate(profs[0])["min_gib_per_rank"])
        if a.kv_ram_cache_gib // sizes[0] < need:
            out.append(Problem("FAIL", "swarm", L.swarm_cache_refusal(profs[0], a.kv_ram_cache_gib // sizes[0]),
                               f"--kv-ram-cache {need * sizes[0]}g or more, or --no-swarm"))
    return out


def layout_notes(a: Answers, inv: pf.Inventory, repo: Path) -> list[str]:
    try:
        plans = serve_plan(a, inv, repo)
    except S.CliError as e:
        return [f"{a.model} cannot be served on this hardware: {e}"]
    return [n for p in plans for n in p.notes if not n.startswith("no checkpoint directory")]


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def host_report(inv: pf.Inventory, ui: Asker) -> None:
    names: dict[str, int] = {}
    for g in inv.gpus:
        names[g.name] = names.get(g.name, 0) + 1
    cards = ", ".join(f"{n} x {k} ({pf._gib(next(g.vram_mib for g in inv.gpus if g.name == k)):.0f} GB)" for k, n in names.items()) or "none"
    ram = f"{pf._gib(inv.host.ram_mib):.0f} GiB" if inv.host.ram_mib else "unknown"
    ui.row("  host", f"GPUs {cards}, P2P {inv.p2p}, driver {inv.host.driver or 'unknown'}, RAM {ram}", 10)
    if inv.source != "probe":
        ui.row("  source", inv.source, 10)


def report_problems(problems: list[Problem], ui: Asker) -> bool:
    """Print; True when a FAIL is among them."""
    if problems:
        ui.gap()
    for p in problems:
        ui.note(p.level, f"{p.code}: {p.text}", p.fix)
    return any(p.level == "FAIL" for p in problems)


def prebuild_row(ui: Asker, args: argparse.Namespace, repo: Path, env: dict[str, str], inv: pf.Inventory,
                 plans: list[S.Plan] | list[L.Plan]) -> None:
    """One line of the summary: the GPU kernels the first start needs are built while the model downloads."""
    if args.simulate:
        return
    if getattr(args, "no_prebuild", False):
        ui.row("GPU kernels", f"not prebuilt (--no-prebuild); {FP.INSTEAD}", 12)
        return
    names, archs, why = FP.choose(repo, env, inv, plans)
    ui.row("GPU kernels", FP.summary_line(names, archs, why), 12)


def start_prebuild(args: argparse.Namespace, repo: Path, env: dict[str, str], inv: pf.Inventory,
                   plans: list[S.Plan] | list[L.Plan], ui: Asker) -> FP.Prebuild | None:
    """Start the FlashInfer prebuild in the background once the venv is ready. Never raises, never blocks."""
    if getattr(args, "no_prebuild", False) or args.simulate:
        return None
    return FP.start(repo, env, inv, plans, ui.say)


def main(argv: list[str] | None = None, inp: Any = None, out: Any = None, run: Callable[[list[str]], str | None] = default_runner) -> int:
    try:  # keep our lines in order with the subprocesses' output when stdout is a pipe or a log
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    try:
        return _main(list(sys.argv[1:] if argv is None else argv), inp, out, run)
    except SetupError as e:
        print(f"setup: {e}", file=sys.stderr)
        return e.code
    except OSError as e:  # a full disk, a folder this user cannot write, a file that went away
        print(f"setup: {os_error_text(e)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nsetup: interrupted; ./setup.sh again continues (finished downloads stay)", file=sys.stderr)
        return 130


def os_error_text(e: OSError) -> str:
    """One line for a file or system error: what failed and where, and for a full disk what to do."""
    text = f"{e.filename}: {e.strerror}" if e.filename and e.strerror else str(e) or type(e).__name__
    if e.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
        text += ". The disk is full: free space, then run the same command again (finished downloads stay)"
    return text


def host_inventory(spec: str | None) -> pf.Inventory:
    """The cards setup plans for: ``--simulate``'s or this machine's. A bad description, or a CUDA_VISIBLE_DEVICES / GPUS
    that is no list of indices, is refused in one line, as merlin doctor and merlin serve do."""
    try:
        inv = pf.simulate(spec) if spec else pf.probe()
        S._gpu_selection(pf.selection_env(inv.source == "probe"))
    except (ValueError, S.CliError) as e:
        raise SetupError((str(e).splitlines() or [type(e).__name__])[0], 2) from None
    return inv


def _main(argv: list[str], inp: Any, out: Any, run: Callable[[list[str]], str | None]) -> int:
    args = parse_args(argv)
    repo = REPO
    merlin_dir = repo / ".merlin"
    key_path = merlin_dir / KEY_FILE
    ui = Asker(args.yes, inp, out, every=args.reconfigure)
    table = sizes_table(repo)
    saved = read_json(merlin_dir / SETUP_JSON)
    a = merge_answers(saved, args, args.api_key or read_key(key_path))
    if args.model or not args.reconfigure:  # a menu choice is checked after the questions
        spec_off_check(args, a.model)
    if args.pull_only and H41.is_hy4(a.model):
        return hy4_pull_main(args, a, repo, ui)
    if args.pull_only and a.model in LANES and args.model == a.model:
        return LANES[a.model].pull_main(sys.modules[__name__], args, a, repo, table, ui)
    if args.pull_only:
        return pull_main(args, a, repo, table, ui)
    bad_host = bad_saved_host(saved, args)
    if bad_host and ui.yes:
        raise SetupError(f"{merlin_dir / SETUP_JSON} has host {bad_host}, which is not an IP address; give --host "
                         "(127.0.0.1 for this machine only, 0.0.0.0 for the network, or the address to bind)", 2)
    ui.every = ui.every or bool(bad_host)  # a broken saved address: the bind is asked, never picked
    inv = host_inventory(args.simulate)
    ui.say(ui.style(f"Merlin {release_version(repo)} setup") + " (by Halt95)")
    ui.row("  repo", str(repo), 10)
    host_report(inv, ui)
    busy = [str(g.index) for g in inv.gpus if (g.mem_used_mib or 0) > pf.BUSY_MIB]
    if busy:
        ui.note("WARN", f"GPU {', '.join(busy)}: more than 1 GiB is already in use. Before the server starts, stop the "
                        "program that uses it (nvidia-smi names it)")

    # Host checks that cost no download.
    env = dict(os.environ)
    problems = [p for p in (git_problem(repo, run, env, require_clean=False), glibc_problem(a), gcc_problem(run, env, a), driver_problem(inv)) if p]
    problems += install_tool_problems(env)
    if a.from_source:
        problems += source_build_problems(run, env)
    if report_problems(problems, ui):
        ui.gap()
        ui.say("setup: fix the FAIL lines above and run ./setup.sh again; nothing was downloaded.")
        return 1
    if a.cc and not os.environ.get("CC"):
        ui.row("  compiler", f"{a.cc} / {a.cxx} (remembered in .merlin/setup.json)", 10)

    resume = not args.reconfigure and not bad_host  # a bare ./setup.sh serves the model saved last
    if args.vision is not None and a.model and (args.model == a.model or resume):
        _vision_flag_applies(a.model)
    if H41.is_hy4(a.model) and (args.model == a.model or resume):
        return hy4_main(args, a, inv, ui, repo, table, key_path, run, env)
    if a.model in LANES and (args.model == a.model or resume):
        return LANES[a.model].setup_main(sys.modules[__name__], args, a, inv, ui, repo, table, key_path, run, env)
    a = reconcile_ple_store(a, args, ui)  # a saved NVMe answer is never kept
    # Questions (a complete saved set for this model is reused unless --reconfigure).
    asked = False
    if bad_host:
        ui.gap()
        ui.note("WARN", f"the saved host {bad_host} in {merlin_dir / SETUP_JSON} is not an IP address; the questions "
                        "come again so the bind is chosen, not replaced by 127.0.0.1 unasked")
    if a.host == "localhost":  # a name is not exempt from the key; the literal address it stands for is
        a.host = "127.0.0.1"
        ui.gap()
        ui.note("NOTE", "host localhost is saved as 127.0.0.1: only the literal loopback addresses 127.0.0.1 and ::1 "
                        "serve without an API key")
    if bad_host or not answers_complete(a, saved) or args.reconfigure:
        a = ask_questions(a, inv, ui, args, repo, table, saved, key_path)
        spec_off_check(args, a.model)
        if args.vision is not None:
            _vision_flag_applies(a.model)
        if H41.is_hy4(a.model):  # chosen from the menu
            return hy4_main(args, a, inv, ui, repo, table, key_path, run, env)
        if a.model in LANES:
            return LANES[a.model].setup_main(sys.modules[__name__], args, a, inv, ui, repo, table, key_path, run, env)
        if not ui.yes and ui.every:
            a = review_answers(a, inv, ui, args, repo, table, saved, key_path)
            spec_off_check(args, a.model)
            if H41.is_hy4(a.model):  # changed to it in the review
                return hy4_main(args, a, inv, ui, repo, table, key_path, run, env)
            if a.model in LANES:
                return LANES[a.model].setup_main(sys.modules[__name__], args, a, inv, ui, repo, table, key_path, run, env)
        asked = True
    else:
        answers_block(a, inv, ui, "Saved answers", "(from .merlin/setup.json; --reconfigure asks again)", repo)
    if a.port is None:
        a.port = default_port(a.model)
    moved = ple_reuse_move(a, repo)  # a folder holds one PLE pack
    if moved:
        ui.note("NOTE", moved)

    # Model-specific checks and the plan.
    try:
        plans = serve_plan(a, inv, repo)
    except S.CliError as e:
        refusal = ple_disk_refusal(a, inv, repo) if a.ple_store == "disk" else None
        if refusal:  # the launcher's own refusal of the BF16 table on the disk store, said as what it is
            report_problems([Problem("FAIL", "ple", refusal, "--ple-store ram (the default) with --ple bf16, or --ple fp8 with --ple-store disk")], ui)
            return 3
        fix = ("--spec mtp (the default) on this hardware" if fn_family(a.model) and a.spec == "dflash2"
               else INK_HARDWARE if a.model == "inkling2-mini"
               else "./setup.sh --reconfigure picks a layout for the hardware found now")
        disk_fix = ple_disk_fix(a, inv, repo)
        ram_short = " (" + qwen4_ram_note(a) + ")" if qwen4_model(a.model) and "resident floor" in str(e) else ""
        other = fits_instead(a.model, inv)
        report_problems([Problem("FAIL", "layout", f"{a.model} with {layout_label(a)} does not fit this host: {e}{ram_short}",
                                 "; or ".join(x for x in (other, fix, disk_fix) if x))], ui)
        return 3
    cards = len(plans[0].cards)
    sizes = [len(p.cards) for p in plans]  # one table and one tier arena per server
    a_run = effective_answers(a, plans, sizes, args)  # --swarm without --kv-ram-cache: the cache sized for the cap
    swarm_probs = swarm_problems(a, plans, sizes, args)
    flag_problems = ple_tier_problems(a, args, repo, table, sizes, [p.profile_id for p in plans]) + swarm_probs
    flag_problems += kv_disk_problems(a, args, sizes)
    per_rank = kv_ram_cache_per_rank(a_run, sizes, [p.profile_id for p in plans])
    ram = ram_problem(a.model, inv, cards, a.ple_table, per_rank, sizes,
                      int6_why=int6_reason(a.model, repo, table) if fn_family(a.model) else None,
                      store=a.ple_store, disk_why=ple_store_reason(a) if fn_family(a.model) else None)
    if ram is not None and ram.level == "FAIL" and a.swarm and not a.kv_ram_cache_gib:
        ram = replace(ram, fix=SWARM_RAM_FIX)  # the cache is the one --swarm sized: a smaller one would not serve the swarm cap
    # which session cap applies and why (default / --swarm), as the launcher says it at boot
    cap_said = [] if plans[0].vllm is None or any(p.code == "swarm" for p in swarm_probs) else \
        L.cap_report(plans[0].vllm.profile, bool(a.swarm), "", per_rank, spec=a.spec)[1]
    more = ([ram] if ram else []) + flag_problems + [Problem("WARN", "swarm", n.removeprefix("WARNING: ")) for n in cap_said
                                                      if n.startswith("WARNING: ")]
    for w in dict.fromkeys(w for p in plans for w in p.warnings):  # once each: instances repeat their row's warnings
        # Setup already reports its RAM check; preflight also carries it in the serve plan.
        if ram is not None and w.startswith("ram: "):
            continue
        more.append(Problem("WARN", *w.split(": ", 1)) if ": " in w else Problem("WARN", "serve", w))
    reuse_why = ple_reuse_problem(a, repo)
    if reuse_why:
        more.append(reuse_why)
    conflict = folder_conflict(a.base_dir(), a.model, repo, a.ple_table)
    if conflict:
        more.append(Problem("FAIL", "folder", f"{a.base_dir()} {conflict}; nothing is downloaded over another checkpoint",
                            "choose another folder (--models-dir, or --reconfigure) or remove that one"))
    kind = overlay_kind(a.model, a.ple_table)
    if kind and PP.overlay_conflict(a.checkpoint_dir(), kind):
        more.append(Problem("FAIL", "folder", f"--ple {kind}: {PP.overlay_conflict(a.checkpoint_dir(), kind)}",
                            "move that folder away, or choose another FP8 checkpoint folder (--models-dir)"))
    commit = head_commit(repo, run)
    state = read_json(merlin_dir / STATE_JSON)
    plan = download_plan(a, repo, state, commit, table=table)
    dirty = git_problem(repo, run, env) if plan.need_install else None  # a modified tracked file blocks only a run that
    if dirty:  # records the commit (an install), not a restart
        more.append(dirty)
    more += disk_problems(plan, disk_free_for(inv))
    failed = report_problems(more, ui)
    ui.gap()
    ui.say(render_plan(plan, args.dry_run, ui.color, ui.width).rstrip("\n"))
    prebuild_row(ui, args, repo, compiler_env(a, dict(os.environ)), inv, plans)
    ui.section("Serve")
    for line in shell_wrap(serve_words(a, repo), ui.width):
        ui.say(line)
    notes = [n for p in plans for n in p.notes]
    if tier_family(a.model) and a_run.kv_ram_cache_gib and per_rank:
        notes.append(S.kv_ram_cache_text(a_run.kv_ram_cache_gib, per_rank, sizes[0], len(sizes)))
        if a.swarm and not a.kv_ram_cache_gib and plans[0].vllm is not None and L.swarm_gate(plans[0].vllm.profile):
            gate = L.swarm_gate(plans[0].vllm.profile)
            notes.append(S.swarm_cache_set_text(a_run.kv_ram_cache_gib, int(gate["min_gib_per_rank"]), sizes[0], int(gate["max_num_seqs"])))
        tested = S.kv_ram_cache_tested_gib(plans[0].vllm.profile if plans[0].vllm is not None else None, sizes[0])
        if S.kv_ram_cache_untested(a_run.kv_ram_cache_gib, tested):
            notes.append(S.kv_ram_cache_untested(a_run.kv_ram_cache_gib, tested))
        if FAMILY[a.model] in S.KV_TIER_UNTESTED:
            notes.append(S.KV_TIER_UNTESTED[FAMILY[a.model]])
    notes += [n.removeprefix("note: ") for n in cap_said if n.startswith("note: ")]
    if a.model == "inkling2-mini" and plans and ink_1m_note(plans[0].profile_id):
        notes.append(ink_1m_note(plans[0].profile_id))
    if fn_family(a.model) and a.spec == "dflash2":
        where = S.dflash2_location(a.base_dir(), model=a.model)[1]
        notes.append(f"--spec dflash2: drafter {S.dflash2_repo(a.model)} -> {drafter_dir(a)} "
                     f"({where}); {S.dflash2_why(model=a.model, row=plans[0].vllm.profile if plans and plans[0].vllm is not None else None)}")
    if notes:
        ui.gap()
    for n in notes:
        ui.note("NOTE", n)
    if failed:
        ui.gap()
        ui.say("setup: fix the FAIL lines above and run ./setup.sh again; nothing was downloaded.")
        return 1
    if a.model == "27b-thinkingcap":
        ui.gap()
        ui.para(f"Licence: {THINKINGCAP_LICENCE}", "", " " * 9)
    if args.dry_run:
        if previous_release_pack(a.model, a.base_dir(), a.ple_table, repo):  # its plan
            ui.gap()
            if migrate_pack(a.model, a.base_dir(), a.ple_table, dry_run=True, repo=repo, say=ui.say,
                            free=disk_free_for(inv)):
                return 1
        ui.gap()
        ui.say("Dry run: nothing downloaded, nothing installed, nothing written, nothing started.")
        return 0
    # Confirmation: once, after the questions; a saved re-run asks nothing (--yes neither).
    if asked and plan.pending() and ui.ask(proceed_question(plan), "y", ["y", "n", "yes", "no"]) in ("n", "no"):
        ui.say("setup: stopped; nothing downloaded and nothing saved.")
        return 1
    # An install takes its locks (another ./setup.sh, a running server) before the answers or the key are written, so
    # a refusal leaves them as they were; install_engine re-enters both. The install record is written under the same
    # lock as the venv it describes.
    with contextlib.ExitStack() as locks:
        if plan.need_install:
            locks.enter_context(install_lock(merlin_dir))
            locks.enter_context(servers_locked_out(merlin_dir))
            moved = source_moved(repo, run, env, commit)  # the plan was made before the lock and the confirmation
            if moved:
                raise SetupError(f"{moved}; nothing was installed. Run ./setup.sh again.", 1)
        if a.api_key and (asked or args.api_key):
            write_private(key_path, a.api_key + "\n", 0o600)
        save_answers(merlin_dir / SETUP_JSON, saved, a)

        # Install, checkpoint, state.
        env["PATH"] = f"{merlin_dir / 'bin'}:{env.get('PATH', '')}"
        if plan.need_install:
            install_engine(repo, a, env)
            write_json(merlin_dir / STATE_JSON, {**install_state(repo, a.from_source, commit), "installed_at": int(time.time())})
        else:
            ui.gap()
            ui.para("Engine: venv is current (wheel + lock + commit unchanged since the last install); nothing to install.")
            if plan.pending():
                check_native(repo, env)
    # The migration's plan, question and --yes come from this ui
    mui = Asker(False, ui.inp, ui.out) if getattr(args, "migrate_ask", False) else ui
    prebuild = start_prebuild(args, repo, compiler_env(a, dict(os.environ)), inv, plans, ui)  # beside the downloads
    with FP.guard(prebuild):  # an error or Ctrl+C before the server takes over: only this build's own processes stop
        pull_checkpoint(repo, a, env, plan.revision, args.rehash, ui=mui)
        pull_drafter(repo, a, env, table, args.rehash)
        if args.no_start:
            FP.finish(prebuild, ui.say)  # no server to start: the modules are ready when setup ends
            ui.gap()
            ui.say("Done. Start it with ./setup.sh")
            return 0
        FP.handoff(prebuild, ui.say)  # the server does not wait for the build: it loads weights while the modules build

        # Doctor, endpoint, start.
        ui.say("")
        doctor = doctor_argv(a, plans)
        ui.say(ui.style(f"merlin {' '.join(doctor)}"))
        S.main(doctor, out)
        print_endpoint(a, ui, key_path)
        sys.stdout.flush()
        os.execvpe(serve_argv(a, repo)[0], serve_argv(a, repo), serve_env(a))
    return 0  # pragma: no cover


# --------------------------------------------------------------------------------------
# Hy4 Flash (hy4_setup.py): served by launch.py --profile <row>, the row from the card
# count
# --------------------------------------------------------------------------------------
HY4_NOT_FLAGS = (
    ("tp", "--tp"),
    ("instances", "--instances"),
    ("ple", "--ple"),
    ("spec", "--spec"),
    ("context", "--context"),
)


def _hy4_model(model: str) -> dict[str, str]:
    """hy4_setup's ``model`` argument, named only for the checkpoint that is not its default."""
    return {} if model == H.MODEL else {"model": model}


def spec_off_check(args: argparse.Namespace, model: str | None) -> None:
    """``--spec off`` is Hy4 Flash's and Hy4.1 Flash's: refuse it for any other model."""
    if args.spec == "off" and model and not H41.is_hy4(model):
        raise SetupError(f"--spec off applies to Hy4 Flash and Hy4.1 Flash only, not {model}", 2)


def hy4_flag_problem(args: argparse.Namespace) -> str | None:
    """The flags that do not apply to Hy4 Flash (its row is picked from the card count
    and served as it is)."""
    given = [flag for k, flag in HY4_NOT_FLAGS
             if getattr(args, k, None) is not None and not (k == "spec" and args.spec == "off")]
    if not given:
        return None
    model = args.model if H41.is_hy4(args.model) else H.MODEL
    return (
        f"{', '.join(given)}: not for {model}, whose row follows the card count "
        f"({H.supported_text(H.registry(model))}) and is served as the profile has it; --models-dir, "
        f"--host, --api-key, --port, {'' if model == H41.CHECKPOINT else '--engram, '}--ple-store and --kv-ram-cache apply "
        "(--swarm serves 16 sessions on the 4 x 3090 TP2 x PP2 row, untested; the TP4 and "
        "8 x 3090 rows refuse it while their swarm caps are provisional)"
    )


def _vision_flag_applies(model: str) -> None:
    """--vision / --no-vision are Hy4's."""
    if not H41.is_hy4(model):
        raise SetupError(f"--vision / --no-vision: for hy4flash and hy4.1flash only, not {model} (its pictures follow its "
                         "row; see its model page)", 2)


HY4_VISION_QUESTION = ("Pictures: yes or no? More experts then sit in host RAM: text is up to 15 % slower with "
                       "eight requests at once. (y/n)")


def hy4_pictures(
    a: Answers, args: argparse.Namespace, ui: Asker, prof: dict[str, Any], env: dict[str, str], tier: int
) -> None:
    """settle a.vision and a.max_pixels: --vision, else an exported VISION, else the saved
    answer, else (first run and --reconfigure) the question. None leaves the row's default. Refuses what the launcher would."""
    serve = prof["serve"]
    exported = (env.get(L.HY4_VISION_ENV) or "").strip()
    if args.vision is None and exported:
        if exported not in ("0", "1"):
            raise SetupError(f"{L.HY4_VISION_ENV} must be 1 (pictures on) or 0 (text only), got {exported[:40]!r}", 2)
        a.vision = exported == "1"
    in_the_way = "--swarm" if a.swarm else "the KV RAM cache (--kv-ram-cache)" if tier else ""
    if "vision" not in serve:
        if a.vision:
            raise SetupError(f"pictures: {prof['id']} takes text only (the 4 x RTX 3090 row takes pictures); run with "
                             "--no-vision", 2)
    elif (not ui.yes and args.vision is None and not exported and not in_the_way
          and (a.vision is None or args.reconfigure)):
        default = serve["vision"] if a.vision is None else a.vision
        a.vision = ui.ask(HY4_VISION_QUESTION, "y" if default else "n", ["y", "n", "yes", "no"]) in ("y", "yes")
    if a.vision and in_the_way:
        raise SetupError(f"pictures don't go together with {in_the_way}: run with --no-vision, or without "
                         f"{'--swarm (--no-swarm)' if a.swarm else 'the cache (--kv-ram-cache 0)'}", 2)
    pixels = (env.get("MAX_PIXELS") or "").strip()
    if pixels:
        fits = pixels.isascii() and pixels.isdigit() and len(pixels) <= 10 and L.HY4_MIN_MAX_PIXELS <= int(pixels) <= L.HY4_MAX_PIXELS
        if not fits and (a.vision or serve.get("vision") and a.vision is None):
            raise SetupError(f"MAX_PIXELS must be {L.HY4_MIN_MAX_PIXELS} to {L.HY4_MAX_PIXELS} pixels (got {pixels[:40]!r})", 2)
        if fits:
            a.max_pixels = pixels


def hy4_picture_env(a: Answers) -> dict[str, str]:
    """what the answers tell launch.py."""
    out = {} if a.vision is None else {L.HY4_VISION_ENV: "1" if a.vision else "0"}
    if a.max_pixels:
        out["MAX_PIXELS"] = a.max_pixels
    return out


def hy4_words(
    a: Answers, repo: Path, profile_id: str, tier_per_rank: int, engram: str = H.ENGRAM_DEFAULT,
    store: str = "ram", knobs: dict[str, str] | None = None,
) -> list[str]:
    """The launcher command's shell words (environment first; the key is read from its
    file, never printed)."""
    pre = [f"HOST={shlex.quote(str(a.host))}", f"PORT={a.port}", f"{L.HY4_ENGRAM_ENV}={engram}"]
    pre.append(f"{PS.STORE_ENV}={store}")  # always the answer: a stale export never wins
    if tier_per_rank:
        pre.append(f"{L.FN_KV_HOST_TIER}={tier_per_rank}")
    if a.swarm:
        pre.append(f"{L.SWARM_ENV}=1")
    pre += [f"{k}={v}" for k, v in hy4_picture_env(a).items()]
    pre += [f"{k}={shlex.quote(v)}" for k, v in (knobs or {}).items()]
    argv = [*H.launcher_argv(repo, profile_id, a.base_dir()), *ui_argv(a)]
    return with_key(a, repo, pre + [shlex.quote(x) for x in argv])


def hy4_main(
    args: argparse.Namespace,
    a: Answers,
    inv: pf.Inventory,
    ui: Asker,
    repo: Path,
    table: dict[str, Any],
    key_path: Path,
    run: Callable[[list[str]], str | None],
    env: dict[str, str],
) -> int:
    """./setup.sh for Hy4 Flash: the row for these cards (refused otherwise), host RAM /
    memlock / disk, the engine install, the verified pack download, then launch.py
    --profile <row>. The model and its answers are saved, and the API key is, as for every
    model: a bare ./setup.sh serves Hy4 Flash again."""
    bad = hy4_flag_problem(args)
    if bad:
        raise SetupError(bad, 2)
    # Resolve exported knobs before launcher_environ strips row knobs.
    try:
        L._hy4_validate_kv_tier(env)
    except L.LaunchError as e:
        raise SetupError(str(e), e.code) from None
    # the flag, else an exported SWARM, else the saved answer: a bare ./setup.sh keeps --swarm
    a.swarm = bool(a.swarm)
    chosen: dict[str, Any] = {}  # what is saved where an export counts for this run only
    if args.swarm is None and (env.get(L.SWARM_ENV) or "").strip():
        chosen["swarm"], a.swarm = a.swarm, L.swarm_requested(env)
    if args.vision is None and (env.get(L.HY4_VISION_ENV) or "").strip():  # hy4_pictures takes it below
        chosen["vision"] = a.vision
    merlin_dir = repo / ".merlin"
    model = a.model if H41.is_hy4(a.model) else H.MODEL  # the version asked for or saved
    if model == H41.CHECKPOINT and getattr(args, "engram", None) not in (None, *H41.ENGRAMS):
        raise SetupError(f"--engram {args.engram}: {H41.TITLE} has FP8 Engram tables only", 2)
    title = H41.title(model)
    reg = H.registry(model)
    a.model = model
    with ui.recommended():
        if args.models_dir is None and not ui.yes:
            a.models_dir = ui.ask(
                "Models folder (an existing verified download is reused)",
                a.models_dir or default_dir(a.model),
            )
        a = _ask_access(a, ui, args, key_path)
        if args.port is None:
            a.port = _read_port(ui, str(a.port or free_port(int(reg["launch"]["port"]), a, inv, ui, args)))
    a.port = a.port or int(reg["launch"]["port"])
    dest = a.base_dir()
    # The pack: FP8 Engram tables unless --engram bf16
    engram = getattr(args, "engram", None) or H.ENGRAM_DEFAULT
    # --ple-store disk maps the Engram tables from the pack's
    # files instead of pinning them (launch.py PLE_STORE); never asked, the default is ram
    store = getattr(args, "ple_store", None) or "ram"
    hf_repo, hf_revision = H.hub_source(engram, model)
    pack = H.pack_bytes(engram, model)

    ui.gap()
    ui.row("Model", f"{model} - {H.TITLE.replace('Hy4 Flash', title)}")
    ui.row("Engram", f"{engram.upper()} tables (--engram {engram}"
           + (", the default)" if engram == H.ENGRAM_DEFAULT else ")")
           + ("; on disk (--ple-store disk, experimental)" if store == "disk" else ""))
    choice = H.select_row(inv, reg)
    if choice.profile is None:
        report_problems([Problem("FAIL", "row", choice.why, fits_instead(model, inv))], ui)
        ui.gap()
        ui.say(f"setup: {title} does not run on this hardware; nothing was downloaded.")
        return 3
    prof = choice.profile
    n_ranks = H.ranks(prof)
    ui.row("Row", choice.why)
    ui.row("Folder", str(dest))
    key_note = " (API key in .merlin/api-key)" if a.api_key else ""
    ui.row("Access", f"{a.host}:{a.port}" + key_note)
    venv_python = repo / "venv" / "bin" / "python"
    lock = repo / "release" / RELEASE_LOCK
    ui.row("CUDA", H.nvrtc_text(lock, venv_python, run, inv.source == "probe"))

    problems: list[Problem] = []
    # GiB per server, split over the row's ranks (whole GiB per rank)
    tier_total = args.kv_ram_cache_gib
    if tier_total is None and not (env.get(L.FN_KV_HOST_TIER) or "").strip():  # an exported size goes before the saved one
        tier_total = a.kv_ram_cache_gib
    tier_env = {L.SWARM_ENV: "1" if a.swarm else "0"}
    if tier_total is not None:
        tier_env[L.FN_KV_HOST_TIER] = str(tier_total // n_ranks)
    elif (env.get(L.FN_KV_HOST_TIER) or "").strip():
        tier_env[L.FN_KV_HOST_TIER] = env[L.FN_KV_HOST_TIER]
    try:
        if a.swarm:
            L._swarm_prepare(prof, tier_env)
    except L.LaunchError as e:
        raise SetupError(str(e), e.code) from None
    per_rank = int((tier_env.get(L.FN_KV_HOST_TIER) or "0").strip() or "0")
    tier_total = tier_total if tier_total is not None else per_rank * n_ranks
    if tier_total and not per_rank:
        problems.append(
            Problem(
                "FAIL",
                "kv-ram-cache",
                f"--kv-ram-cache {tier_total}g is under 1 GiB per rank over the "
                f"{n_ranks} ranks of {prof['id']}",
                "a larger --kv-ram-cache, or 0 (off)",
            )
        )
    with ui.recommended():  # pictures: --vision / --no-vision; the row below says which it is
        hy4_pictures(a, args, ui, prof, env, per_rank)
    pictures_on = prof["serve"].get("vision") is True if a.vision is None else a.vision
    ui.row("Pictures", L.hy4_pictures_line(prof["serve"], pictures_on).removeprefix("pictures: "))
    if ui.brief and not ((read_json(merlin_dir / SETUP_JSON) or {}).get("models") or {}).get(model):
        ui.say("  " + BRIEF_HINT)
    have, what = ram_budget(inv)
    checks = (
        H.ram_check(have, what, per_rank * n_ranks, len(inv.gpus), engram, store, H41.title(model)),
        H.memlock_check(*H.memlock_limit(inv), per_rank, engram, store),
        H.store_check(dest, store),
    )
    for c in checks:
        if c:
            other = fits_instead(model, inv) if c[:2] == ("FAIL", "ram") else ""
            problems.append(Problem(*c[:3], "; or ".join(x for x in (other, c[3]) if x)))
    conflict = H.folder_conflict(dest, model)
    if conflict:
        problems.append(
            Problem(
                "FAIL",
                "folder",
                f"{dest} {conflict}; nothing is downloaded over another checkpoint",
                "choose another folder (--models-dir)",
            )
        )
    if hf_repo:
        verified = H.marker_current(dest, hf_repo, hf_revision, engram, model)
    else:
        verified = H.marker_current(dest, engram=engram, model=model)
    # a marker an earlier release wrote counts only when it stamped this release's list
    verified = verified and H.marker_matches_list(dest, engram, **_hy4_model(model))
    # Before publishing there is no list: a folder that holds the pack is served unverified
    local = model == H41.CHECKPOINT and hf_repo is None and not conflict and H.local_pack(dest, model)
    if local:
        problems.append(Problem("WARN", "checkpoint", f"{dest} is used as it is: there is no checksum list for the "
                                f"{title} pack yet, so nothing is verified", ""))
    commit = head_commit(repo, run)
    plan = DownloadPlan()
    engine_items(plan, a, repo, read_json(merlin_dir / STATE_JSON), commit, table)
    remaining = max(0, pack - H.present_bytes(dest))
    check_note = (
        "every LFS file checked against the sha256 and size the hub states "
        "(X-Linked-Etag / X-Linked-Size on a no-redirect HEAD); a shard without them "
        "is refused"
    )
    what_ck = f"checkpoint {model}"
    if verified:
        plan.items.append(
            Download(what_ck, str(dest), 0, "models", "present and verified")
        )
    elif local:
        plan.items.append(Download(what_ck, str(dest), 0, "models", "local folder, not verified"))
    elif hf_repo is None:
        plan.items.append(
            Download(
                what_ck,
                "not published yet" + ("" if model == H41.CHECKPOINT else " (its repository is named at release)"),
                remaining,
                "models",
                check_note,
            )
        )
        if not args.dry_run:
            problems.append(
                Problem(
                    "FAIL",
                    "checkpoint",
                    H41.UNPUBLISHED if model == H41.CHECKPOINT else
                    f"the Hy4 Flash {engram.upper()} Engram pack is not published yet: "
                    "this setup names no "
                    f"repository to download it from, and {dest} holds no copy it "
                    "verified",
                    "a release that names the pack's repository",
                )
            )
    else:
        if hf_revision:
            rev = f" --revision {hf_revision}"
        else:
            rev = " (no pinned revision yet)"
        src = f"hub {hf_repo}{rev} -> {dest}"
        plan.items.append(Download(what_ck, src, remaining, "models", check_note))
        plan.need_checkpoint = True
    if not verified and not local and remaining:
        plan.disk.append(
            DiskNeed(dest, remaining, f"the rest of the {model} checkpoint")
        )
    dirty = git_problem(repo, run, env) if plan.need_install else None
    if dirty:
        problems.append(dirty)
    problems += disk_problems(plan, disk_free_for(inv))

    lenv = H.launch_env(a.host, a.port, a.api_key, per_rank, engram, store)
    if a.swarm:
        lenv[L.SWARM_ENV] = "1"
    # The drafter: --spec off (saved; --reconfigure turns it back on) is the launcher's DFLY=0,
    # and Hy4.1's SPEC_K (1 to 7, default 3) reaches the start
    if args.reconfigure and args.spec is None:
        a.spec = None
    knobs = {"DFLY": "0"} if a.spec == "off" else {}
    if model == H41.CHECKPOINT and (env.get("SPEC_K") or "").strip():
        knobs["SPEC_K"] = env["SPEC_K"].strip()
    if a.spec == "off":
        ui.row("Drafter", "off (--spec off; ./setup.sh --reconfigure turns it back on)")
    lenv.update(hy4_picture_env(a))
    run_env = H.launcher_environ({**lenv, **knobs, "MERLIN_HOME": str(repo)}, env)
    lplan = None
    try:
        lplan = H.launcher_plan(repo, prof["id"], dest, run_env)
    except L.LaunchError as e:
        why = str(e).strip() or "the launcher refused the row"
        problems.append(Problem("FAIL", "launch", why, ""))
    failed = report_problems(problems, ui)
    ui.gap()
    ui.say(render_plan(plan, args.dry_run, ui.color, ui.width).rstrip("\n"))
    prebuild_row(ui, args, repo, run_env, inv, [lplan] if lplan else [])
    ui.section("Serve", f"(launch.py --profile; merlin serve {model} starts the same row)")
    for line in shell_wrap(hy4_words(a, repo, prof["id"], per_rank, engram, store, knobs), ui.width):
        ui.say(line)
    notes: list[str] = []
    if lplan is not None:
        ui.section(
            "Launcher plan",
            "(launch.py resolves this from the row; nothing here is setup's own)",
        )
        for line in shell_wrap([shlex.quote(x) for x in (*lplan.argv(), *ui_argv(a))], ui.width):
            ui.say(line)
        levels = ("note", "warning", "WARNING")
        notes += [
            n.split(": ", 1)[1] if n.split(": ", 1)[0] in levels and ": " in n else n
            for n in lplan.notes
        ]
    notes += H.serve_hints(lplan is not None and H.dfly_on(lplan), engram, store, model, off=a.spec == "off")
    if local:
        notes.append(f"the {title} pack is not published yet; {dest} is served as it is, not verified")
    elif hf_repo is None and not verified and model == H41.CHECKPOINT:
        notes.append(H41.UNPUBLISHED)
    elif hf_repo is None and not verified:
        notes.append(
            "the pack's Hugging Face repository is named at release; until then setup "
            f"checks this host and plans the {gib(pack)} download, and serves "
            "only a copy it verified earlier"
        )
    ui.gap()
    for n in notes:
        ui.note("NOTE", n)
    if failed:
        ui.gap()
        ui.say(
            "setup: fix the FAIL lines above and run ./setup.sh again; nothing was "
            "downloaded."
        )
        return 1
    if args.dry_run:
        ui.gap()
        ui.say(
            "Dry run: nothing downloaded, nothing installed, nothing written, nothing "
            "started."
        )
        return 0
    yes_no = ["y", "n", "yes", "no"]
    ask = proceed_question(plan)
    if not ui.yes and plan.pending() and ui.ask(ask, "y", yes_no) in ("n", "no"):
        ui.say("setup: stopped; nothing downloaded and nothing saved.")
        return 1
    with contextlib.ExitStack() as locks:
        if plan.need_install:
            locks.enter_context(install_lock(merlin_dir))
            locks.enter_context(servers_locked_out(merlin_dir))
            moved = source_moved(repo, run, env, commit)
            if moved:
                raise SetupError(
                    f"{moved}; nothing was installed. Run ./setup.sh again.", 1
                )
        if a.api_key and (not L.is_loopback(a.host) or args.api_key):  # an explicit key is kept, as for every model
            write_private(key_path, a.api_key + "\n", 0o600)
        if not bad_saved_host(read_json(merlin_dir / SETUP_JSON), args):  # the model and its answers, as every model saves them
            save_answers(merlin_dir / SETUP_JSON, read_json(merlin_dir / SETUP_JSON), replace(a, **chosen))
        env["PATH"] = f"{merlin_dir / 'bin'}:{env.get('PATH', '')}"
        if plan.need_install:
            install_engine(repo, a, env)
            record = install_state(repo, a.from_source, commit)
            write_json(
                merlin_dir / STATE_JSON, {**record, "installed_at": int(time.time())}
            )
        else:
            ui.gap()
            ui.para(
                "Engine: venv is current (wheel + lock + commit unchanged since the "
                "last install); nothing to install."
            )
            if plan.pending():
                check_native(repo, env)
    prebuild = start_prebuild(args, repo, run_env, inv, [lplan] if lplan else [], ui)
    try:
        if not local and (not verified or args.rehash):
            if hf_repo is None:
                raise SetupError(
                    f"{dest}: the Hy4 Flash {engram.upper()} Engram pack is not published "
                    "yet; nothing to verify against",
                    1,
                )
            ui.section("Checkpoint", f"{hf_repo} -> {dest}")
            try:
                H.pull(dest, hf_repo, hf_revision, rehash=args.rehash, say=ui.say, engram=engram, **_hy4_model(model))
            except (H.HubError, OSError) as e:
                raise SetupError(
                    f"{model} download: {e}; finished files stay, ./setup.sh again "
                    "continues",
                    1,
                ) from None
        if a.vision and (dest / "config.json").is_file():  # the pack as it is now on disk
            from hy4_vision import validate_pack

            try:
                validate_pack(dest)
            except ValueError as e:
                raise SetupError(f"pictures: {e} ({dest}); ./setup.sh --no-vision serves this pack with text only", 1) from None
        if args.no_start:
            FP.finish(prebuild, ui.say)  # no server to start: the modules are ready when setup ends
        else:
            FP.handoff(prebuild, ui.say)  # the server loads its weights while the modules build
    except BaseException:
        FP.stop(prebuild)  # an error or Ctrl+C before the server takes over: only this build's own processes stop
        raise
    if args.no_start:
        ui.gap()
        ui.say("Done. Start it with:")
        for line in shell_wrap(hy4_words(a, repo, prof["id"], per_rank, engram, store, knobs), ui.width):
            ui.say(line)
        return 0
    print_endpoint(a, ui, key_path)
    sys.stdout.flush()
    argv = [*H.launcher_argv(repo, prof["id"], dest), *ui_argv(a)]
    os.execvpe(argv[0], argv, run_env)
    return 0  # pragma: no cover


def hy4_pull_main(args: argparse.Namespace, a: Answers, repo: Path, ui: Asker) -> int:
    """``merlin pull hy4flash [--models-dir D] [--engram fp8|bf16] [--rehash] [--dry-run]``: the verified Hy4 Flash pack
    only (hy4_setup.pull: every LFS file against the sha256 and size the hub states, the revision pinned in
    hy4_setup). No GPU, host-RAM or engine check and no serving choice; ./setup.sh --model hy4flash adds those."""
    bad = hy4_flag_problem(args)
    if bad:
        raise SetupError(bad, 2)
    model = a.model if H41.is_hy4(a.model) else H.MODEL
    engram = getattr(args, "engram", None) or H.ENGRAM_DEFAULT
    if model == H41.CHECKPOINT and engram not in H41.ENGRAMS:
        raise SetupError(f"--engram {engram}: {H41.TITLE} has FP8 Engram tables only", 2)
    hf_repo, hf_revision = H.hub_source(engram, model)
    dest = a.base_dir()
    ui.say(ui.style(f"Merlin {release_version(repo)} pull") + f": {model} ({engram.upper()} Engram pack) -> {dest}")
    conflict = H.folder_conflict(dest, model)
    if conflict:
        report_problems([Problem("FAIL", "folder", f"{dest} {conflict}; nothing is downloaded over another checkpoint",
                                 "choose another folder (--models-dir)")], ui)
        return 1
    if hf_repo is None:
        report_problems([Problem("FAIL", "checkpoint", H41.UNPUBLISHED if model == H41.CHECKPOINT else
                                 f"the Hy4 Flash {engram.upper()} Engram pack is not published yet: "
                                 "this release names no repository to download it from",
                                 "a release that names the pack's repository")], ui)
        return 1
    verified = H.marker_current(dest, hf_repo, hf_revision, engram, model) and H.marker_matches_list(dest, engram, **_hy4_model(model))
    remaining = 0 if verified else max(0, H.pack_bytes(engram, model) - H.present_bytes(dest))
    plan = DownloadPlan()
    src = f"hub {hf_repo} --revision {hf_revision} -> {dest}" if hf_revision else f"hub {hf_repo} (no pinned revision) -> {dest}"
    plan.items.append(Download(f"checkpoint {model}", src if not verified else str(dest), remaining, "models",
                               "present and verified" if verified else
                               "every LFS file checked against the sha256 and size the hub states; a shard without them is refused"))
    if remaining:
        plan.disk.append(DiskNeed(dest, remaining, f"the rest of the {model} checkpoint"))
    failed = report_problems(disk_problems(plan), ui)
    ui.gap()
    ui.say(render_plan(plan, args.dry_run, ui.color, ui.width).rstrip("\n"))
    if failed:
        return 1
    if args.dry_run:
        ui.gap()
        ui.say("Dry run: nothing downloaded.")
        return 0
    if not ui.yes and plan.pending() and ui.ask("Proceed with the download above? (y/n)", "y", ["y", "n", "yes", "no"]) in ("n", "no"):
        ui.say("pull: stopped; nothing downloaded.")
        return 1
    try:
        H.pull(dest, hf_repo, hf_revision, rehash=args.rehash, say=ui.say, engram=engram, **_hy4_model(model))
    except (H.HubError, OSError) as e:
        raise SetupError(f"{model} download: {e}; finished files stay, merlin pull {model} again resumes", 1) from None
    ui.gap()
    ui.say("Done.")
    return 0


def pull_main(args: argparse.Namespace, a: Answers, repo: Path, table: dict[str, Any], ui: Asker) -> int:
    """``merlin pull <model> [--models-dir D] [--spec mtp|dflash2]``: the checkpoint and the drafter (Qwen4-35B-A3B: DFlash2,
    its default, unless --spec mtp; elsewhere only with --spec dflash2). No GPU, driver or compiler check, no serving choice;
    the folder is this model's unless --models-dir names another."""
    if not a.model:
        raise SetupError("merlin pull needs a model name", 2)
    # Merlin pull has no hardware to read, and every Qwen4-35B-A3B
    # row serves DFlash2 by default (merlin serve refuses them without the drafter): it fetches the 754 MiB drafter beside the
    # checkpoint unless --spec mtp says the MTP head is wanted (a saved answer of an earlier release does not say so).
    if qwen4_model(a.model) and args.spec is None and dflash2_default_row_ids(a.model):
        a.spec = "dflash2"
    moved = ple_reuse_move(a, repo)  # a folder holds one PLE pack
    ckpt_dir = a.checkpoint_dir()
    ui.say(ui.style(f"Merlin {release_version(repo)} pull") + f": {a.model} -> {ckpt_dir}")
    if moved:
        ui.note("NOTE", moved)
    conflict = folder_conflict(a.base_dir(), a.model, repo, a.ple_table)
    reuse_why = ple_reuse_problem(a, repo)
    if conflict or reuse_why:
        report_problems(([Problem("FAIL", "folder", f"{a.base_dir()} {conflict}",
                                  "choose another folder (--models-dir) or remove that one")] if conflict else [])
                        + ([reuse_why] if reuse_why else []), ui)
        return 1
    kind = overlay_kind(a.model, a.ple_table)
    if kind:
        why = overlay_table_reason(a, repo, table) or PP.overlay_conflict(ckpt_dir, kind)
        if why:
            report_problems([Problem("FAIL", "ple", f"--ple {kind}: {why}", "--ple fp8 (the default)")], ui)
            return 1
    plan = download_plan(a, repo, None, None, table=table, engine=False)
    failed = report_problems(disk_problems(plan), ui)
    ui.gap()
    ui.say(render_plan(plan, args.dry_run, ui.color, ui.width).rstrip("\n"))
    if failed:
        return 1
    if a.model == "27b-thinkingcap":
        ui.gap()
        ui.para(f"Licence: {THINKINGCAP_LICENCE}", "", " " * 9)
    if args.dry_run:
        if previous_release_pack(a.model, a.base_dir(), a.ple_table, repo):  # its plan
            ui.gap()
            # merlin pull probes no hardware: a --simulate ...:disk=N spec still sets the migration's disk line
            sim = host_inventory(args.simulate) if getattr(args, "simulate", None) else None
            if migrate_pack(a.model, a.base_dir(), a.ple_table, dry_run=True, repo=repo, say=ui.say,
                            free=disk_free_for(sim)):
                return 1
        ui.gap()
        ui.say("Dry run: nothing downloaded.")
        return 0
    if not ui.yes and plan.pending() and ui.ask("Proceed with the download above? (y/n)", "y", ["y", "n", "yes", "no"]) in ("n", "no"):
        ui.say("pull: stopped; nothing downloaded.")
        return 1
    env = dict(os.environ)
    env["PATH"] = f"{repo / '.merlin' / 'bin'}:{env.get('PATH', '')}"
    # The migration's plan, question and --yes come from this ui
    mui = Asker(False, ui.inp, ui.out) if getattr(args, "migrate_ask", False) else ui
    pull_checkpoint(repo, a, env, plan.revision, args.rehash, ui=mui)
    pull_drafter(repo, a, env, table, args.rehash)
    ui.gap()
    ui.say("Done.")
    return 0


def print_endpoint(a: Answers, ui: Asker, key_path: Path) -> None:
    host = "127.0.0.1" if a.host in ("0.0.0.0", "::") else a.host
    if ":" in host and not host.startswith("["):  # an IPv6 literal goes in brackets in a URL (as the launcher's banner)
        host = f"[{host}]"
    auth = ["-H", f'"Authorization: Bearer $(cat {shlex.quote(str(key_path))})"'] if a.api_key else []
    n = a.instances if a.instances and a.instances > 1 else 1
    ports = ", ".join(str(a.port + i) for i in range(n))
    body = json.dumps({"model": served_name(a.model), "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 32})
    ui.gap()
    if ui_argv(a):
        ssh = os.environ.get("SSH_CONNECTION", "").split()
        opens = "; on a desktop it opens by itself" if L.is_loopback(a.host) and n == 1 and not ssh else ""  # as launch.open_chat_page
        ui.para(f"http://{host}:{a.port}/chat  (open it in a browser once the log says `Ready`{opens})", "Chat page ", head=True)
        if len(ssh) == 4 and L.is_loopback(a.host):
            door = "" if ssh[3] == "22" else f"-p {ssh[3]} "
            ui.para(f"You are connected over SSH: run `ssh {door}-L {a.port}:{host}:{a.port} {os.environ.get('USER', '<user>')}@{ssh[2]}` "
                    "on your own computer, then open the address there.", " " * 10)
    ui.para(f"http://{host}:{a.port}/v1  (OpenAI-compatible; /v1/messages for /v1/messages clients)"
            + (f"; instances on ports {ports}" if n > 1 else ""), "Endpoint  ", head=True)
    # The chat page's address is printed here, under Endpoint (every model's setup ends in this function)
    if a.host in ("0.0.0.0", "::"):
        ui.para(f"reachable from the network on every address of this machine, port {a.port}; the API key is in {key_path} (0600)",
                " " * 10)
    ui.section("Test", "(once the log says `Application startup complete`)")
    # quoted: zsh reads an unquoted [::1] as a glob; an IPv4 or hostname URL prints as before (shlex adds nothing)
    for line in shell_wrap(["curl", "-s", shlex.quote(f"http://{host}:{a.port}/v1/chat/completions"), "-H", "'Content-Type: application/json'",
                            *auth, "-d", shlex.quote(body)], ui.width):
        ui.say(line)
    ui.gap()
    if n > 1:
        ui.para(f"--instances {n}: the servers run in the foreground (own process groups), logs merlin-<profile>-<port>.log in the "
                "current directory; Ctrl+C stops all instances.")
    else:
        ui.say("Ctrl+C stops the server; ./setup.sh starts it again without questions.")
    ui.say("")


if __name__ == "__main__":
    R.safe_stdio()
    sys.exit(main())
