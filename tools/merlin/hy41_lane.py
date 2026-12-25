# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4.1 Flash (``hy4.1flash``): the second checkpoint of the hy4flash family.

The family (engine code, registry file, rows' layouts and settings) is Hy4 Flash's. What differs per
checkpoint is here: which pack is in a folder, the drafter's name and draft range, the expert list
and the pack's address (models/hy4.1flash/pack.json). Standard library only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FAMILY = "hy4flash"  # the registry key, and the 4.0 checkpoint's name
BASE = "hy4flash"
CHECKPOINT = "hy4.1flash"
CHECKPOINTS = (BASE, CHECKPOINT)
ROW_PREFIX = "hy4.1flash-"
TITLE = "Hy4.1 Flash"
FOLDER = "Hy4.1-flash-W4A16-Merlin"
DFLY_K_RANGE = (1, 7)  # DFly2.1 drafts in blocks of 8 (4.0 keeps the engine's 1 to 16)
ENGRAMS = ("fp8",)  # no BF16 table pack for 4.1
PACK_FILE = "models/hy4.1flash/pack.json"  # repository, revision, bytes and every file's sha256, filled after publishing


def drafter(checkpoint: str | None) -> str:
    return "DFly2.1" if checkpoint == CHECKPOINT else "DFly2"


def title(checkpoint: str | None) -> str:
    return TITLE if checkpoint == CHECKPOINT else "Hy4 Flash"


def is_hy4(name: str | None) -> bool:
    """True for either checkpoint of the family."""
    return name in CHECKPOINTS


def of_row(profile: dict[str, Any]) -> str:
    """The checkpoint a hy4flash registry row serves."""
    return profile.get("checkpoint") or BASE


def pack_version(cfg: dict[str, Any] | None) -> str | None:
    """Which checkpoint a config.json belongs to, by its drafter settings: a name of CHECKPOINTS,
    "unknown" for drafter settings that are neither, None when it has none (or is unreadable)."""
    if not isinstance(cfg, dict):
        return None
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}

    def get(key):
        value = cfg.get(f"dfly_{key}")
        return text.get(f"dfly_{key}") if value is None else value

    block, logit, hidden = get("block_size"), get("enable_logit_correction"), get("enable_hidden_correction")
    if block is None and logit is None and hidden is None:
        return None
    if block == 8 and logit is True and hidden is not True:
        return CHECKPOINT
    if block in (None, 6) and hidden is True and logit is not True:  # our published 4.0 packs name no block size
        return BASE
    return "unknown"


def pack_problem(cfg: dict[str, Any] | None, checkpoint: str, ckpt: str) -> str | None:
    """Why the folder ``ckpt`` (its config ``cfg``) must not be served as ``checkpoint``, or None."""
    if cfg is None:
        return None  # not downloaded yet: nothing to judge
    have = pack_version(cfg)
    if have is None:
        if checkpoint != CHECKPOINT:
            return None
        return (f"{ckpt}: config.json has no drafter settings, so it cannot be told that this is a {TITLE} pack; "
                "nothing started")
    if have == "unknown":
        return (f"{ckpt}: config.json's drafter settings are neither Hy4 Flash's (hidden correction, "
                f"dfly_block_size 6 or unset) nor {TITLE}'s (8 with logit correction); nothing started")
    if have != checkpoint:
        return f"{ckpt} is a {title(have)} pack, not {title(checkpoint)}: serve it with merlin serve {have} {ckpt}"
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    if checkpoint == CHECKPOINT and True in (cfg.get("dfly_has_own_lm_head"), text.get("dfly_has_own_lm_head")):
        return (f"{ckpt} is Tencent's own INT4 folder (its drafter has an LM head of its own), which Merlin does not serve "
                f"as it is: convert it (tools/merlin/hy41_testpack.py) or use our pack {FOLDER}")
    return None


def expert_list(path: str) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # the engine's own check names what is wrong with it
    return data if isinstance(data, dict) else None


def expert_list_problem(path: str, checkpoint: str) -> str | None:
    """Why the expert list ``path`` must not be served with ``checkpoint``, or None."""
    data = expert_list(path)
    if data is None:
        return None
    name = str((data.get("checkpoint") or {}).get("name") or "")
    other = BASE if checkpoint == CHECKPOINT else CHECKPOINT
    mark = "Hy4-flash" if other == BASE else "Hy4.1"
    if name.startswith(mark):
        return (f"MERLIN_COLD_EXPERTS: {path} was made for {title(other)}, not {title(checkpoint)}; unset "
                "MERLIN_COLD_EXPERTS for this row's own list, or give one counted for this pack")
    return None


def pack(repo: Path) -> dict[str, Any]:
    """The published pack's address and file list; an empty or unfinished file reads as not published."""
    try:
        data = json.loads((Path(repo) / PACK_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    out = {"repo": data.get("repo"), "revision": data.get("revision"), "bytes": data.get("bytes"),
           "files": data.get("files")}
    out["published"] = bool(out["repo"] and out["revision"] and isinstance(out["bytes"], int) and out["bytes"] > 0
                            and isinstance(out["files"], dict) and "config.json" in out["files"])
    return out


UNPUBLISHED = (f"the {TITLE} pack is not published yet, and there is no checksum list for it: give a folder that "
               "already holds the pack (--models-dir)")
