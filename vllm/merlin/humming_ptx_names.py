# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Some of Humming's matrix products under a second name in the GPU code.

NVRTC's assembler schedules a kernel in another way when its entry name contains
``cutlass``: other instructions and registers from the same source. On sm_86 that made
the kernels in ``NAMED`` faster at every row count they serve, with the same bits; others
got slower or stayed the same. So the name belongs to single kernels, and it has to be
measured again for another Humming, another CUDA or another card.

In the whole model little of it is left: on two RTX 3090 Muse Glimmer's steps were 0.2 %
shorter with one request at 4K and 0.6 % with eight, where equal starts differ by 0.8 %
(2026-12-28). So it stays off.

``MERLIN_HUMMING_PTX_NAMES=1`` turns it on (default 0). Off, nothing of Humming is touched.
On, ``install`` wraps ``HummingKernel.prepare``: a listed kernel's source gets one line in
front and the requested name follows it. Both are part of Humming's own cache key, so a
renamed kernel compiles once into a folder of its own and every other folder stays valid.
Humming compiles a layer's kernels while the weights load, so none is left for a request.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)
SWITCH = "MERLIN_HUMMING_PTX_NAMES"
VERSION = "0.1.20"
COMPILER = "nvrtc+13.0"  # as Humming names it in its cache key
NAME, NEW_NAME = "humming", "cutlass_humming"  # Humming finds a kernel by "humming" in its name
_INCLUDE = "#include <humming/kernel/humming.cuh>"
_MARK = "_merlin_ptx_names"

#: digest of name expression and source -> (output width, input width, block), Muse Glimmer.
#: Shapes, padding, warps, data types, scales and every mode stand in the source, so the
#: digest fits the measured kernel alone; on an RTX 3090 it doesn't depend on the clock.
NAMED: dict[str, tuple[int, int, tuple[int, int, int]]] = {
    "4b0139023f4898af8089": (101120, 6656, (16, 256, 64)),  # output head
    "e1efac86de6b8e82538f": (19968, 6656, (16, 256, 64)),  # MLP, gate and up
    "3651085fa8f18f77fb4a": (19968, 6656, (32, 256, 64)),
    "41f252fee2c4a03004a6": (19968, 6656, (48, 256, 64)),
    "8806edfc2a8d55feacda": (6656, 9984, (48, 128, 128)),  # MLP, down
}
_seen: set[tuple[int, int]] = set()  # widths of this process's products
_renamed: set[str] = set()


def key(code: str, expr: str) -> str:
    """What ``NAMED`` tells a Humming kernel by."""
    return hashlib.sha256(f"{expr}\0{code}".encode()).hexdigest()[:20]


def renamed(code: str, expr: str) -> tuple[str, str] | None:
    """Source and name expression under the second name; None if they look unfamiliar."""
    if code.count(_INCLUDE) != 1 or not expr.startswith(f"{NAME}<"):
        return None
    return f"#define {NAME} {NEW_NAME}\n{code}", NEW_NAME + expr[len(NAME) :]


@functools.lru_cache(maxsize=1)
def _measured_compiler(compiler: Any) -> bool:
    """Is it the compiler the names were measured with? Asked for listed kernels only."""
    found = compiler.signature()
    if found != COMPILER:
        logger.warning(
            "%s: measured with %s, here is %s; every kernel keeps its name.",
            SWITCH, COMPILER, found,
        )
    return found == COMPILER


def _wrap(original: Any) -> Any:
    @functools.wraps(original)
    def prepare(self: Any) -> Any:
        widths = re.match(rf"{NAME}<\s*MmaOpClass,\s*Shape<\d+, (\d+), (\d+)>", self.kernel_expr)
        if widths:
            _seen.add((int(widths[1]), int(widths[2])))
        found = key(self.code, self.kernel_expr)
        if found in NAMED and _measured_compiler(self._get_compiler()):
            new = renamed(self.code, self.kernel_expr)
            if new is not None:
                self.code, self.kernel_expr = new
                _renamed.add(found)
        return original(self)

    setattr(prepare, _MARK, True)
    return prepare


def install() -> bool:
    """Before Humming builds its first kernel (vllm/utils/humming.py); True when in place."""
    from vllm import envs

    if not envs.MERLIN_HUMMING_PTX_NAMES:
        return False
    from importlib.metadata import version

    found = version("humming-kernels")
    if found != VERSION:
        logger.warning(
            "%s: measured with humming-kernels %s, here is %s; every kernel keeps its name.",
            SWITCH, VERSION, found,
        )
        return False
    from humming.kernel.humming import HummingKernel

    if not getattr(HummingKernel.prepare, _MARK, False):
        HummingKernel.prepare = _wrap(HummingKernel.prepare)
    return True


def report() -> None:
    """One line per worker once Muse's weights are loaded; a warning if a listed kernel of
    a product this card runs kept its name (no output head on the first pipeline stage)."""
    from vllm import envs

    if not envs.MERLIN_HUMMING_PTX_NAMES:
        return
    due = {k for k, (n, wide, _) in NAMED.items() if (n, wide) in _seen}
    names = ", ".join("%d x %d block %d" % (*NAMED[k][:2], NAMED[k][2][0]) for k in NAMED if k in _renamed)
    text = "%s: %d of %d listed kernels renamed on this card: %s"
    log = logger.info if due and due == _renamed else logger.warning
    log(text, SWITCH, len(_renamed), len(due) or len(NAMED), names or "none")
