# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""What a start is doing and roughly how long it still takes, in plain words, for the launcher's side process.

The step comes from the engine: ``vllm/merlin/start_progress.py`` appends a number to the file named in
``_MERLIN_START_PROGRESS`` when it logs a line that begins a step. The times are the measured ones below, so they are
right for the tested cards and rough elsewhere; a step that takes longer than its time says no remaining time at all.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ENV = "_MERLIN_START_PROGRESS"
STEPS = ("reading the model's settings", "loading the model onto the cards", "preparing the model for your cards",
         "tuning it for your cards", "last checks")

# Seconds per step on RTX 3090 cards, read from start logs of 2026-12-21 to 2026-12-24:
# the first start (nothing compiled yet) and a later one. Matched by the start of the profile's name, first hit wins.
# The first step includes 13 s before the engine's first log line. The third runs from the first card's "Model loading
# took" to the size of the KV cache: torch.compile and the model's first run. Hy4 has no torch.compile, but tunes its
# kernels there: 107 to 112 s in three starts of 2026-12-24, 13 to 15 s in three others that found them tuned.
TIMES = (
    ("muse-glimmer-quad", (88, 15, 79, 336, 21), (58, 7, 17, 12, 19)),
    ("muse-glimmer", (82, 21, 101, 207, 18), (59, 13, 14, 10, 20)),
    ("fn-qwen4", (68, 20, 106, 241, 5), (45, 23, 8, 27, 4)),
    ("fn-quad", (80, 75, 161, 96, 12), (58, 58, 18, 7, 12)),
    ("nemochonk", (71, 16, 50, 89, 10), (45, 16, 11, 7, 11)),
    ("hy4", (50, 72, 107, 22, 6), (49, 71, 15, 13, 6)),  # Hy4 Flash and Hy4.1 Flash
    ("", (75, 30, 90, 180, 12), (50, 25, 15, 15, 12)),  # any other model: about the middle of the ones above
)


def minutes(seconds: float) -> str:
    n = max(1, round(seconds / 60))
    return "about a minute" if n == 1 else f"about {n} minutes"


class Progress:
    def __init__(self, profile: str, file: Path, marker: Path) -> None:
        self.file, self.marker = file, marker
        self.first = not marker.exists()
        _, first, later = next(t for t in TIMES if profile.startswith(t[0]))
        self.times, self.later = first if self.first else later, later
        self.step, self.since = 1, 0.0

    def opening(self) -> str:
        """The line before the engine's own output begins."""
        if self.first:
            return (f"merlin: first start of this model: {minutes(sum(self.times))}, because it is compiled and tuned for "
                    f"your cards. Later starts take {minutes(sum(self.later))}.")
        return f"merlin: starting the model: {minutes(sum(self.times))}."

    def advance(self, elapsed: float) -> bool:
        """Read the engine's steps; True when a new one began."""
        try:
            step = max((int(x) for x in self.file.read_text(encoding="ascii").split()), default=1)
        except (OSError, ValueError):
            return False
        if not self.step < step <= len(STEPS):
            return False
        self.step, self.since = step, elapsed
        return True

    def text(self, elapsed: float) -> str:
        used = elapsed - self.since
        mine = self.times[self.step - 1]
        if self.step == 1 and used > 3 * mine:  # no step arrived: an engine without these notes, or its log is turned down
            return "loading, compiling and tuning the model"
        left = mine - used + sum(self.times[self.step:])
        when = f", {minutes(left)} left" if used <= mine else ", still working"
        return f"step {self.step} of {len(STEPS)}: {STEPS[self.step - 1]}{when}"

    def close(self, ready: bool) -> None:
        """The start is over: remember that it worked (the next one is a later start) and stop the engine's notes."""
        try:
            if ready:
                self.marker.parent.mkdir(parents=True, exist_ok=True)
                self.marker.touch()
            self.file.unlink(missing_ok=True)
        except OSError:
            pass


def begin(plan: Any) -> Progress | None:
    """Prepare the file and name it to the engine through ``plan.env``. None (the plain waiting line) on any problem."""
    try:
        name = str(plan.profile.get("id") or plan.model)
        folder = Path(plan.repo) / ".merlin"
        file = folder / f"start-{os.getpid()}.progress"
        folder.mkdir(parents=True, exist_ok=True)
        file.write_text("", encoding="ascii")
        # In the compile cache itself, so it goes when that cache is deleted; the engine wheel's checksum is in the name
        # because an update compiles again.
        wheel = Path(plan.repo) / "release" / "merlin-wheel.sha256"
        engine = wheel.read_text(encoding="ascii")[:12] if wheel.is_file() else "own-build"
        marker = Path(plan.env.get("VLLM_CACHE_ROOT") or plan.cache_root) / "merlin-started" / f"{name}-{engine}"
        progress = Progress(name, file, marker)
        plan.env[ENV] = str(file)
        return progress
    except Exception:  # noqa: BLE001 - never stops a start
        return None
