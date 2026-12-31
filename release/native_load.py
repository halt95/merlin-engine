#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Load each of the engine's required native libraries, one child process per library.

  <venv>/bin/python -I release/native_load.py

``import vllm`` loads none of them, so without this a damaged or unloadable library is first seen when the engine
starts, after the checkpoint download. A child per library because a truncated file kills the interpreter with SIGBUS
and raises nothing. On a host with no NVIDIA driver (no ``nvidia-smi``: a driver-less image build) the libraries cannot
be loaded; that is printed as SKIPPED and is not a pass.
"""

import runpy
import shutil
import signal
import subprocess
import sys
from pathlib import Path

TIMEOUT_S = 300  # a child only imports torch and one library
# torch first, as the engine does: it brings the CUDA runtime the libraries link
CHILD = "import importlib, sys, torch; importlib.import_module(sys.argv[1])"


def modules() -> list[str]:
    """The import names of release/wheel.py's REQUIRED libraries."""
    required = runpy.run_path(str(Path(__file__).with_name("wheel.py")))["REQUIRED"]
    return [name.split(".", 1)[0].replace("/", ".") for name in required]


def failure(module: str) -> str | None:
    """Why ``module`` does not load in a fresh interpreter, or None when it does."""
    try:
        done = subprocess.run([sys.executable, "-I", "-c", CHILD, module], capture_output=True, text=True,
                              errors="replace", timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return f"no result after {TIMEOUT_S} s"
    if done.returncode == 0:
        return None
    if done.returncode < 0:
        try:
            name = signal.Signals(-done.returncode).name
        except ValueError:
            name = f"signal {-done.returncode}"
        return f"the interpreter was killed by {name} (a truncated or damaged file does this)"
    last = done.stderr.strip().splitlines()
    return last[-1] if last else f"exit code {done.returncode}"


def main() -> int:
    names = modules()
    if not shutil.which("nvidia-smi"):
        print(f"NATIVE LOAD SKIPPED: no NVIDIA driver on this host (nvidia-smi not found); {len(names)} native "
              "libraries were NOT loaded", flush=True)
        return 0
    bad = 0
    for module in names:
        why = failure(module)
        if why is not None:
            bad += 1
            print(f"native library {module} does not load: {why}", file=sys.stderr, flush=True)
    if bad:
        return 1
    print(f"NATIVE LOAD OK: {len(names)} libraries, each in its own process", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
