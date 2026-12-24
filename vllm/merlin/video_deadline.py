# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""An end for reading one video clip.

OpenCV decodes every frame up to the last one it was asked for, however few are
kept. A few megabytes can hold hours of that, and a header can claim frames the
file doesn't have: the reading thread is then busy for as long, and closing the
connection doesn't free it. ``bounded`` wraps an opened clip so that the next
frame after ``MERLIN_VIDEO_DECODE_TIMEOUT`` seconds raises; the request fails
with that message and the thread is free again. 0 (the default) returns the
clip as it is.
"""

from __future__ import annotations

import time
from typing import Any

import vllm.envs as envs


# A jump decodes everything from the last key frame to its target in one call, which no deadline can end; a clip can
# have a single key frame. The reader jumps to the end only to check the header's frame count and does without when
# told no, so clips above this many frames (10 minutes at 60 per second) are taken at their header's word.
SEEK_FRAMES = 36_000
_POS_AVI_RATIO, _FRAME_COUNT = 2, 7  # cv2.CAP_PROP_POS_AVI_RATIO, cv2.CAP_PROP_FRAME_COUNT


class _BoundedCapture:
    """An opened ``cv2.VideoCapture`` whose ``grab``, ``read`` and ``set`` end at a deadline."""

    def __init__(self, cap: Any, seconds: int) -> None:
        self._cap = cap
        self._seconds = seconds
        self._missing = 0
        self._end = time.monotonic() + seconds

    def _check(self) -> None:
        if time.monotonic() > self._end:
            self._cap.release()
            raise ValueError(
                f"Reading this video took longer than {self._seconds} seconds "
                "(MERLIN_VIDEO_DECODE_TIMEOUT). Send a shorter or smaller clip."
            )

    def grab(self) -> bool:
        self._check()
        ok = self._cap.grab()
        self._missing = 0 if ok else self._missing + 1
        if self._missing > SEEK_FRAMES:  # the header claims far more frames than the file has
            self._cap.release()
            raise ValueError("This video ends long before the number of frames its header claims.")
        return ok

    def read(self, *args: Any) -> Any:
        self._check()
        return self._cap.read(*args)

    def set(self, prop: int, value: float) -> bool:
        self._check()
        if prop == _POS_AVI_RATIO and self._cap.get(_FRAME_COUNT) > SEEK_FRAMES:
            return False
        return self._cap.set(prop, value)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cap, name)


def bounded(cap: Any) -> Any:
    """``cap``, ending ``MERLIN_VIDEO_DECODE_TIMEOUT`` seconds from now; unchanged when that is 0."""
    seconds = envs.MERLIN_VIDEO_DECODE_TIMEOUT
    return _BoundedCapture(cap, seconds) if seconds else cap
