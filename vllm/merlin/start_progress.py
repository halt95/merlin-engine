# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Tell the launcher how far a start is: the log lines the engine prints anyway, as step numbers in a small file.

``merlin serve`` replaces itself with the engine and leaves a side process that prints until the server is ready. That
process cannot read the engine's output, so it names a file in ``_MERLIN_START_PROGRESS``; every engine process then
appends the number of each step it logs. The side process removes the file when the server is ready (or gone), and this
stops at the next log line. Without the variable nothing is installed. The step texts and times are the launcher's
(``tools/merlin/start_progress.py``)."""

import logging
import os

ENV = "_MERLIN_START_PROGRESS"
# (text of a line the engine already logs, step it begins); step 1 is everything before the first of them
MARKS = (
    ("Loading model from scratch", 2),
    ("Model loading took", 3),
    ("KV cache size: ", 4),
    ("init engine (profile", 5),
)


def install() -> None:
    """A filter on vLLM's own log handler (it passes every record): one more handler would switch the colours off."""
    path = os.environ.get(ENV)
    handlers = logging.getLogger("vllm").handlers
    if not path or not handlers:
        return
    handler = handlers[0]

    def note(record: logging.LogRecord) -> bool:
        try:
            step = next((n for text, n in MARKS if text in str(record.msg)), None)
            if step is not None:
                # Never created here: the launcher removes the file when the start is over.
                fd = os.open(path, os.O_WRONLY | os.O_APPEND)
                try:
                    os.write(fd, f"{step}\n".encode())
                finally:
                    os.close(fd)
            elif not os.path.exists(path):
                handler.removeFilter(note)
        except Exception:  # noqa: BLE001 - a progress line never disturbs the engine
            handler.removeFilter(note)
        return True

    handler.addFilter(note)
