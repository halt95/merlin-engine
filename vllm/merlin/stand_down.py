# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The one way to say that a switch somebody set does not run.

A feature that cannot run (wrong card, layout, checkpoint or value) leaves the
stock path in place. ``stand_down`` says so once per switch and reason: at
WARNING when the switch is set in the environment (the user or the launcher
asked for it), at INFO when it is only a default nobody asked for. The line
names the switch, the reason and what runs instead.

Not for a feature that serves some calls and leaves others to the stock path
by design (a decode kernel on a prefill chunk): that is not a stand-down, and a
default start must not warn about it.

Reasons are short fixed strings; shapes and other per-call values go into
``detail``, so a reason is logged once however often it is hit. Host Python
only: safe during CUDA graph capture, not inside a traced (compiled) forward.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

logger = logging.getLogger(__name__)

_SEEN: set[tuple[str, str]] = set()
_OFF = frozenset({"", "0", "off"})


def asked(word: str) -> bool:
    """True when the environment sets ``word`` to anything but an off value.
    ``word`` may name one part of a switch: ``"NAME (which part)"``."""
    return os.environ.get(word.split(" ", 1)[0], "").strip().lower() not in _OFF


def _speaks_for_the_engine() -> bool:
    """One process per TP group warns. The PLE offload worker never does: it
    builds a one-rank copy of the model that serves nothing, so what stands
    down there says nothing about the engine."""
    # Looked up, not imported: switches are read while modules still load.
    info = getattr(sys.modules.get("vllm.logger"), "_vllm_process_info", None)
    if info is not None and info[1] == os.getpid() and info[0].startswith("PleOffload"):
        return False
    group = getattr(sys.modules.get("vllm.distributed.parallel_state"), "_TP", None)
    return group is None or getattr(group, "rank_in_group", 0) == 0


def stand_down(
    log: Any,
    word: str,
    reason: str,
    instead: str,
    *,
    detail: str = "",
    was_asked: bool | None = None,
) -> bool:
    """Log once that ``word`` does not run because of ``reason`` and that
    ``instead`` runs. True if this call logged. ``was_asked`` overrides the
    environment check for a feature that is asked for some other way."""
    key = (word, reason)
    if key in _SEEN:
        return False
    _SEEN.add(key)
    if was_asked is None:
        was_asked = asked(word)
    emit = log.warning if was_asked and _speaks_for_the_engine() else log.info
    emit(
        "%s %s: %s%s. Instead: %s.",
        word,
        "is set but does not run" if was_asked else "does not run",
        reason,
        f" ({detail})" if detail else "",
        instead,
    )
    return True


def switch_on(word: str) -> bool:
    """A registered 0/1 switch for code that must go on with a value the strict
    parser refuses: off, as before, but said out loud."""
    try:
        from vllm.merlin.envs import read_registered

        return bool(read_registered(word))
    except Exception as exc:
        raw = os.environ.get(word)
        stand_down(
            logger, word, f"the value {raw!r} is refused", "the path for 0",
            detail=str(exc), was_asked=True,
        )
        return False


def debug_switch_on(word: str) -> bool:
    """A debug switch without a registered getter: on for exactly ``1``."""
    raw = os.environ.get(word, "")
    if raw not in ("", "0", "1"):
        stand_down(
            logger, word, f"the value {raw!r} is refused", "the path for 0",
            detail='it must be "0" or "1"', was_asked=True,
        )
    return raw == "1"


def reset() -> None:
    """Forget what was logged (unit tests)."""
    _SEEN.clear()
