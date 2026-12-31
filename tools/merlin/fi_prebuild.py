# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Setup's side of the FlashInfer prebuild: which modules, which card architecture, the server's environment, the
background process, the wait and the clean stop. The build itself is ``release/prebuild-flashinfer.py`` (run with the
venv's Python); the module table and its reasons live there.

Nothing here may break setup: ``start`` returns None on any problem (saying one plain line when the user would
want to know), ``finish``, ``handoff`` and ``stop`` never raise. A module that is missing is built by the first start,
as before.

The server does not wait for the build (``handoff``): the engine loads its weights while the modules build. FlashInfer
keeps one file lock per module, held for the whole build; an engine that reaches a module still building waits on that
lock and then loads the finished library (its own ninja run has nothing left to do), and a build that finds the engine
holding the lock waits, then sees the library and skips it (``release/prebuild-flashinfer.py``, ``build_one``).
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

LOG = "prebuild.log"  # under .merlin: the build's own output
INSTEAD = "the first start will build them instead"
# Disk the finished modules take under the FlashInfer cache (measured: see the changelog line) with room to build in.
MIN_FREE_BYTES = 2 * 1024**3
STOP_WAIT_S = 45  # the build's own stop takes up to ~20 s (its compilers get a grace period)
NICE = 10  # the compilers yield the CPU to setup's own hashing and to the engine that starts beside them

_script: Any = None


SCRIPT = Path(__file__).resolve().parents[2] / "release" / "prebuild-flashinfer.py"  # this checkout's own


def script_path(repo: Path | None = None) -> Path:
    return SCRIPT


def load_script(repo: Path | None = None) -> Any:
    """The release script as a module (its module table, arch choice and job count; it imports nothing heavy)."""
    global _script
    if _script is None:
        spec = importlib.util.spec_from_file_location("merlin_prebuild_flashinfer", SCRIPT)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        sys.modules[spec.name] = mod  # a dataclass looks its module up here
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        _script = mod
    return _script


def plan_env(p: Any) -> dict[str, str]:
    """The engine's environment in a serve plan (its launcher plan's) or in a launcher plan itself (Hy4 Flash)."""
    return getattr(getattr(p, "vllm", None), "env", None) or getattr(p, "env", None) or {}


def uses_ipc(plans: list[Any]) -> bool:
    """The launch uses FlashInfer's PCIe IPC all-reduce (P2P on, two or more cards): the plan's environment says so."""
    return any(str(plan_env(p).get("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "")) == "1" for p in plans or [])


def server_env(plans: list[Any]) -> dict[str, str]:
    """What the launcher sets for the engine beyond the caller's environment: the cache folder, the cards and vLLM's
    and Merlin's switches. The model table must be filled with exactly these."""
    env = next((e for p in plans or [] if (e := plan_env(p))), {})
    return {k: v for k, v in env.items() if k.startswith(("VLLM_", "MERLIN_")) or k in ("CUDA_VISIBLE_DEVICES", "PYTHONPATH")}


def card_archs(inv: Any, plans: list[Any]) -> list[str | None]:
    """The ``sm_NN`` of the cards the launch will use (the plans' cards, else every card of the inventory): FlashInfer
    reads the architectures of the visible cards, and the visible cards are those."""
    gpus = {g.index: g for g in getattr(inv, "gpus", [])}
    wanted = sorted({c for p in plans or [] for c in getattr(p, "cards", [])})
    chosen = [gpus[c] for c in wanted if c in gpus] or list(gpus.values())
    return [g.arch for g in chosen]


def prebuild_env(base: dict[str, str], venv: Path) -> dict[str, str]:
    """The environment the server's launcher gives the engine, as far as a FlashInfer build can see it: the caller's own
    (HOME, XDG_*, FLASHINFER_*, CC, CXX, TMPDIR and the rest, unchanged) with the launcher's CUDA_HOME default and PATH
    from its own function. LaunchError when the caller's CUDA_HOME is not a CUDA 13 toolkit (the server refuses too)."""
    import launch as L

    env = dict(base)
    L._toolchain(SimpleNamespace(env=env, venv=str(venv)), False)
    return env


@dataclass
class Prebuild:
    names: list[str]
    archs: list[str]  # "8.6": what the engine will read from the visible cards
    env: dict[str, str]
    python: Path
    script: Path
    log: Path
    jobs: int
    cache_dir: Path | None = None
    proc: subprocess.Popen | None = None
    t0: float = 0.0
    fh: Any = None
    done: bool = False
    handed_off: bool = False  # the server was started beside the build: the build's own parent watch ends it
    notes: list[str] = field(default_factory=list)


def choose(repo: Path, base_env: dict[str, str], inv: Any, plans: list[Any]) -> tuple[list[str], list[str], str | None]:
    """(module names, architectures, plain reason there is nothing to build): from the plans and the inventory only,
    so a dry run says the same before anything is installed."""
    try:
        s = load_script(repo)
    except Exception as e:  # noqa: BLE001 - a broken script never stops setup
        return [], [], f"cannot read {script_path(repo).name} ({type(e).__name__})"
    archs, why = s.arch_list(card_archs(inv, plans))
    if "FLASHINFER_CUDA_ARCH_LIST" in base_env:  # the caller's own value is the one the engine uses
        archs, why = [], None
    elif why:
        return [], [], why
    muse = any(getattr(getattr(p, "vllm", None), "model", None) == "muse-glimmer" for p in plans or [])
    return [m.name for m in s.modules_for(uses_ipc(plans), muse)], archs, None


def venv_dir(repo: Path, env: dict[str, str]) -> Path:
    """The venv the server runs from: the caller's own VENV (as the launcher reads it), else the checkout's venv."""
    raw = env.get("VENV") or ""
    return Path(raw) if raw and os.path.isabs(raw) else Path(os.getcwd(), raw) if raw else repo / "venv"


def plan_prebuild(repo: Path, base_env: dict[str, str], inv: Any, plans: list[Any]) -> tuple[Prebuild | None, str | None]:
    """What would be built, without starting anything. The second value is the plain reason when nothing can be."""
    names, archs, why = choose(repo, base_env, inv, plans)
    if why:
        return None, why
    venv = venv_dir(repo, base_env)
    py = venv / "bin" / "python"
    if not py.is_file():
        return None, None  # no installed engine to build with (nothing to say: setup says what it does about that)
    try:
        env = {**prebuild_env(base_env, venv), **server_env(plans)}
    except Exception as e:  # noqa: BLE001 - LaunchError: the same refusal the server would give
        return None, str(e).strip().splitlines()[0][:160] if str(e).strip() else "the CUDA toolkit is not usable"
    return Prebuild(names=names, archs=archs, env=env, python=py, script=script_path(repo),
                    log=repo / ".merlin" / LOG, jobs=0), None


def free_bytes(path: Path) -> int | None:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def summary_line(names: list[str], archs: list[str], why: str | None = None) -> str:
    """The one line of setup's summary."""
    if why or not names:
        return f"not prebuilt ({why or 'nothing to build'}); {INSTEAD}"
    arch = " ".join("sm_" + a.replace(".", "") for a in archs) if archs else "the cards' architecture"
    return (f"{len(names)} modules for {arch} are built in the background while the model downloads and the server starts, "
            "so the first start does not build them (--no-prebuild skips)")


def start(repo: Path, base_env: dict[str, str], inv: Any, plans: list[Any], say: Callable[[str], None],
          runner: Callable[..., Any] = subprocess.Popen) -> Prebuild | None:
    """Start the build in the background; None (with one plain line when it matters) if it cannot be. Never raises."""
    try:
        pb, why = plan_prebuild(repo, base_env, inv, plans)
        if pb is None:
            if why:
                say(f"setup: GPU kernels not prebuilt ({why}); {INSTEAD}.")
            return None
        free = free_bytes(Path(pb.env.get("FLASHINFER_WORKSPACE_BASE") or Path.home()))
        if free is not None and free < MIN_FREE_BYTES:
            say(f"setup: GPU kernels not prebuilt (under {MIN_FREE_BYTES >> 30} GiB free for the kernel cache); {INSTEAD}.")
            return None
        pb.log.parent.mkdir(parents=True, exist_ok=True)
        pb.fh = open(pb.log, "w", encoding="utf-8")
        # The model table first: it takes half a minute, and the server needs it in its first seconds.
        first = [load_script(repo).MODEL_INFO] if pb.env.get("VLLM_CACHE_ROOT") else []
        cmd = [str(pb.python), "-I", str(pb.script), "--modules", ",".join(first + pb.names), "--parent-pid", str(os.getpid()),
               "--nice", str(NICE)]
        for a in pb.archs:
            cmd += ["--arch", a]
        pb.t0 = time.monotonic()
        pb.proc = runner(cmd, env=pb.env, stdin=subprocess.DEVNULL, stdout=pb.fh, stderr=subprocess.STDOUT,
                         start_new_session=True)  # its own session: Ctrl+C reaches setup, which stops it in order
        say(f"setup: building {len(pb.names)} GPU kernel modules in the background (log {pb.log})")
        return pb
    except Exception as e:  # noqa: BLE001
        say(f"setup: GPU kernels not prebuilt ({type(e).__name__}: {e}); {INSTEAD}.")
        return None


def progress(pb: Prebuild) -> tuple[int, int]:
    """(modules finished, modules) from the build's log."""
    try:
        text = pb.log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, len(pb.names)
    ended = {line.split()[1] for line in text.splitlines() if line.startswith(("OK ", "FAIL "))}
    return len(ended & set(pb.names)), len(pb.names)


def finish(pb: Prebuild | None, say: Callable[[str], None], sleep: Callable[[float], None] = time.sleep) -> bool:
    """Wait for the build (setup with no server to start); one line while waiting, one line at the end. True when every
    module is ready."""
    if pb is None or pb.proc is None or pb.done:
        return False
    try:
        if pb.proc.poll() is None:
            done, total = progress(pb)
            say(f"setup: waiting for the GPU kernel build ({done} of {total} modules done)" if done < total else
                "setup: finishing the last preparation for the first start")
            while pb.proc.poll() is None:
                sleep(0.5)
        rc = pb.proc.returncode
        pb.done = True
        mins, secs = divmod(int(time.monotonic() - pb.t0), 60)
        if rc == 0:
            say(f"setup: GPU kernels ready ({len(pb.names)} modules, {mins}m{secs:02d}s from start)")
            return True
        say(f"setup: the GPU kernel build did not finish; {INSTEAD} (details: {pb.log}).")
        return False
    except Exception as e:  # noqa: BLE001
        say(f"setup: the GPU kernel build did not finish ({type(e).__name__}); {INSTEAD}.")
        return False
    finally:
        _close(pb)


def handoff(pb: Prebuild | None, say: Callable[[str], None]) -> bool:
    """The server starts now and the build goes on beside it: True while it is still running, with one plain line.
    A build that has ended already is reported as ``finish`` would (ready, or the first start builds the rest). The
    build was started in its own session with the parent watch of ``--parent-pid``: setup becomes the server by exec
    (same process number), so the build lives as long as the server and ends within a second of its end; nothing here
    stops it. Never raises."""
    if pb is None or pb.proc is None or pb.done:
        return False
    try:
        if pb.proc.poll() is not None:
            return finish(pb, say)
        pb.handed_off = True
        say("setup: building GPU modules in the background; the first start uses them as they finish")
        _close(pb)  # setup's copy of the log; the build keeps its own
        return True
    except Exception:  # noqa: BLE001
        return False


@contextlib.contextmanager
def guard(pb: Prebuild | None):
    """Whatever stops setup before the server takes over (an error, Ctrl+C) stops this build's own processes first."""
    try:
        yield
    except BaseException:
        stop(pb)
        raise


def stop(pb: Prebuild | None, wait_s: float = STOP_WAIT_S) -> None:
    """Stop the build and the compilers under it, only those. Never raises."""
    if pb is None or pb.proc is None:
        return
    try:
        if pb.proc.poll() is None:
            try:
                os.kill(pb.proc.pid, signal.SIGTERM)  # its own handler stops its module builds, then exits
            except OSError:
                pass
            t_end = time.monotonic() + wait_s
            while pb.proc.poll() is None and time.monotonic() < t_end:
                time.sleep(0.2)
            if pb.proc.poll() is None:
                try:
                    os.killpg(pb.proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    pb.proc.wait(5)
                except Exception:  # noqa: BLE001
                    pass
        pb.done = True
    except Exception:  # noqa: BLE001
        pass
    finally:
        _close(pb)


def _close(pb: Prebuild) -> None:
    try:
        if pb.fh is not None:
            pb.fh.close()
            pb.fh = None
    except OSError:
        pass
