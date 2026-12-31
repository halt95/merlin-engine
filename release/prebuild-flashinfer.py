#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Build the FlashInfer GPU modules the first server start needs, ahead of that start.

The first start of a Qwen4-35B-A3B server on two RTX 3090 cards, with an empty cache, built four FlashInfer modules
one after the other inside engine start-up: topk 204 s, sampling 90 s, pcie_ipc_comm 10 s, trtllm_utils 15 to 27 s.
Later starts load them from the cache. This script builds them earlier (setup runs it beside the model download), with
nvcc on the CPU: no GPU and no CUDA context are used.

It uses FlashInfer's own generator functions and its own build step (``JitSpec.build``), so the module names, build
files, flags and cache folder are the ones the engine computes at run time; nothing is copied and no FlashInfer source
is changed. ``model_info`` is the one entry that is not a FlashInfer module: vLLM's own table of model properties, which
the first start otherwise fills by importing the model twice in processes of their own (22 to 31 s). If
anything differs from what the server will have, the server simply builds that module itself. Run it with the Python of
the installed venv, in the environment ``merlin serve`` will have (setup passes it):

    <venv>/bin/python -I release/prebuild-flashinfer.py --arch 8.6 [--modules topk,sampling] [--jobs N] [--dry-run]

Every module is built by one process of its own, so modules build side by side; one shared job pool (the make
jobserver that ninja 1.13 speaks) keeps the compiler jobs of all of them at ``--jobs`` in total. A module that is
already built is skipped (``ninja -n`` has no work). FlashInfer's own per-module lock (``JitSpec.lock_path``, taken by
``build_and_load`` before it builds or loads) is held from the start of a module's build to its end, so a server that
starts meanwhile waits for the module and then finds it built; a server that holds the lock first makes this build wait,
then skip the module. Every ninja output is written when its step finishes; a stopped build leaves nothing the next ninja
run would trust, and removes a half-written library only while it can take the module's lock (a server building it is
left alone). Exit code: 0 all modules ready, 1 at least one failed, 130 stopped.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

# The cards FlashInfer's sm8x kernels and the release's first-start logs cover: sm_80, sm_86, sm_89.
ARCHS = {"sm_80": "8.0", "sm_86": "8.6", "sm_89": "8.9"}
# Peak resident memory of one compiler job (nvcc with cicc, ptxas and the host compiler under it): 1.8 GiB measured
# building topk for sm_86 (the largest module; sampling 0.9 GiB), taken at 2.5 GiB for headroom. The job count below
# keeps the sum of these under half of the free memory. Each module's own Python process adds about 0.8 GiB.
JOB_RAM_BYTES = 5 * 1024**3 // 2
RAM_SHARE = 0.5  # the share of the free memory the compiler jobs may use


@dataclass(frozen=True)
class Module:
    name: str  # FlashInfer's module name = its cache folder name
    generator: str  # "<flashinfer module>:<function>": FlashInfer's own
    when: str  # "always", "ipc": the launch uses the PCIe IPC all-reduce (VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1), "muse"
    why: str  # where it was seen built at first start
    args: tuple = ()  # the generator's arguments; a name of a torch dtype stands for that dtype


def _muse_attention(sliding_window: bool) -> tuple:
    """FA2, BF16 queries and outputs, FP8 KV, 128-wide heads, no RoPE inside, no soft cap: Muse's two kinds of layer."""
    return ("fa2", "bfloat16", "float8_e4m3fn", "bfloat16", "int32", 128, 128, 0, sliding_window, False, False)


# One table. Order = heaviest first, so the long builds start first. Evidence: the first-start logs of the Qwen4-35B-A3B
# rows on 2 x RTX 3090 (3.0.3.0 and 3.0.3.1, default DFlash2 start), and 17 older first-start logs of other lanes (every
# one with FlashInfer JIT builds shows sampling; the ones with 2 or 4 cards also pcie_ipc_comm and trtllm_utils; one-card
# lanes show sampling only; four Hy4 Flash logs of 11-26 and 11-27 with P2P show sampling, pcie_ipc_comm and
# trtllm_utils). A lane that is not in these logs gets the two "always" modules and nothing else.
MODULES = (
    Module("topk", "flashinfer.jit.topk:gen_topk_module", "always",
           "built on the first start of both Qwen4-35B-A3B rows (204 s, the longest); the other lanes' older logs predate it"),
    Module("sampling", "flashinfer.jit.sampling:gen_sampling_module", "always",
           "built on the first start in every log read, every lane (90 s)"),
    Module("muse_attention", "flashinfer.jit.attention.modules:_gen_batch_prefill_primary_module", "muse",
           "built on every first start of Muse Glimmer, two and four cards (22 s)", _muse_attention(False)),
    Module("muse_attention_window", "flashinfer.jit.attention.modules:_gen_batch_prefill_primary_module", "muse",
           "built on every first start of Muse Glimmer, two and four cards (22 s)", _muse_attention(True)),
    Module("pcie_ipc_comm", "flashinfer.jit.comm:gen_pcie_ipc_comm_module", "ipc",
           "built on the first start of every 2- and 4-card log (the PCIe IPC all-reduce); never in a one-card log (10 s)"),
    Module("trtllm_utils", "flashinfer.jit.tllm_utils:gen_trtllm_utils_module", "ipc",
           "built by the all-reduce autotune on every log that builds pcie_ipc_comm (15 to 27 s)"),
)
BY_NAME = {m.name: m for m in MODULES}
MODEL_INFO = "model_info"  # not a FlashInfer module: see fill_model_info
MODEL_INFO_S = 300  # it takes about half a minute; without a limit one hanging import would hold setup --no-start forever


def modules_for(ipc: bool, muse: bool = False) -> list[Module]:
    """The modules a launch needs: the "always" ones, the PCIe IPC ones when the launch uses that all-reduce, and the
    attention modules of Muse Glimmer when that is the model."""
    return [m for m in MODULES if m.when == "always" or (m.when == "ipc" and ipc) or (m.when == "muse" and muse)]


def arch_list(inventory_archs: list[str | None]) -> tuple[list[str], str | None]:
    """FlashInfer architecture values ("8.6") for the cards' ``sm_86`` names, sorted, once each; the second value is
    why there is none (a card of another architecture, or an unreadable one: FlashInfer then builds for it itself)."""
    found: list[str] = []
    for arch in inventory_archs:
        if arch not in ARCHS:
            return [], f"a card is {arch or 'of unknown architecture'}; this build covers sm_80, sm_86 and sm_89"
        if ARCHS[arch] not in found:
            found.append(ARCHS[arch])
    if not found:
        return [], "no card found"
    return sorted(found), None


def auto_jobs(cores: int | None = None, free_bytes: int | None = None) -> int:
    """Compiler jobs in total: one core stays free, and the jobs' measured peak memory stays under RAM_SHARE of the free
    memory (the lower of /proc/meminfo's and the container's limit)."""
    cores = cores or len(os.sched_getaffinity(0)) or 1
    free = free_bytes if free_bytes is not None else free_memory()
    by_ram = int(free * RAM_SHARE // JOB_RAM_BYTES) if free is not None else 1
    return max(1, min(cores - 1, by_ram))


def jobserver_ok() -> bool:
    """ninja 1.13 and later (the one the release lock installs) takes its compiler jobs from a make jobserver."""
    try:
        out = subprocess.run(["ninja", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        major, minor = (int(x) for x in out.split(".")[:2])
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return (major, minor) >= (1, 13)


def free_memory() -> int | None:
    """Available memory in bytes: MemAvailable, capped by the cgroup limit less its use; None when unreadable."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            kb = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))
        free = kb * 1024
    except (OSError, StopIteration, ValueError, IndexError):
        return None
    for lim, used in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                      ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            limit = int(Path(lim).read_text().strip())
            free = min(free, max(0, limit - int(Path(used).read_text().strip())))
        except (OSError, ValueError):
            continue
    return free


# ---------------------------------------------------------------------------------------------------------------------
# one module (--one): runs in its own process
# ---------------------------------------------------------------------------------------------------------------------
def fill_model_info() -> int:
    """vLLM's own function (``fill_model_info_cache``) in the server's environment: it writes one small file per model
    class under VLLM_CACHE_ROOT, each with the checksum of the model's code, so a start with other code does not use it.
    Best effort: what is missing afterwards is read by the first start, as before."""
    t0 = time.monotonic()
    code = "from vllm.model_executor.models.registry import ModelRegistry; ModelRegistry.fill_model_info_cache()"
    # No card is visible to it: it reads properties of classes, and an import that opened a card would take memory there
    # while the server measures it. Safe path: a checkout in the folder setup was called in is not the installed engine.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONSAFEPATH": "1"}
    p = subprocess.Popen([sys.executable, "-c", code], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         start_new_session=True)
    try:
        p.wait(MODEL_INFO_S)
    except subprocess.TimeoutExpired:
        _signal_group(p.pid, signal.SIGKILL)  # with the process it started itself
        p.wait()
    print(f"RESULT built {time.monotonic() - t0:.1f}", flush=True)
    return 0


def spec_of(name: str) -> object:
    """FlashInfer's own build description of a module, from its generator."""
    import importlib

    m = BY_NAME[name]
    module, func = m.generator.split(":")
    args = m.args
    if args:
        import torch

        args = tuple(getattr(torch, a, a) if isinstance(a, str) else a for a in args)
    return getattr(importlib.import_module(module), func)(*args)


def build_one(name: str) -> int:
    """FlashInfer's generator for ``name``, its lock, ``ninja -n``, then its own ``build``. Prints ``SO <path>`` and
    ``LOCK <path>`` first and ``RESULT present`` or ``RESULT built <seconds>`` last; an error exits 1 with its text on
    stderr."""
    if name == MODEL_INFO:
        return fill_model_info()
    from filelock import FileLock

    spec = spec_of(name)
    so = spec.jit_library_path
    print(f"SO {so}", flush=True)
    print(f"LOCK {spec.lock_path}", flush=True)
    t0 = time.monotonic()
    with FileLock(spec.lock_path, thread_local=False):  # the lock the engine takes for this module
        spec.write_ninja()
        if so.is_file():
            check = subprocess.run(["ninja", "-n", "-C", str(spec.build_dir), "-f", str(spec.ninja_path)],
                                   capture_output=True, text=True)
            if check.returncode == 0 and "no work to do" in check.stdout:
                print("RESULT present", flush=True)
                return 0
        spec.build(verbose=False, need_lock=False)  # the lock is held here
    if not so.is_file():
        print(f"error: the build finished without {so}", file=sys.stderr)
        return 1
    print(f"RESULT built {time.monotonic() - t0:.1f}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# all modules
# ---------------------------------------------------------------------------------------------------------------------
class Orchestrator:
    def __init__(self, names: list[str], jobs: int, script: Path, say=print) -> None:
        self.names, self.jobs, self.script, self.say = names, jobs, script, say
        self.procs: dict[str, subprocess.Popen] = {}
        self.sofiles: dict[str, str] = {}
        self.lockfiles: dict[str, str] = {}
        self.results: dict[str, str] = {}
        self.started: dict[str, float] = {}
        self.stopping = threading.Event()
        self.turns = threading.Semaphore(max(1, jobs))  # every module has one job of its own: no more modules than jobs

    def _worker(self, name: str, env: dict[str, str]) -> None:
        self.started[name] = time.time()
        p = subprocess.Popen([sys.executable, "-I", str(self.script), "--one", name], env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        self.procs[name] = p
        out_lines: list[str] = []

        def read_out() -> None:
            for line in p.stdout:  # type: ignore[union-attr]
                out_lines.append(line.rstrip("\n"))
                if line.startswith("SO "):
                    self.sofiles[name] = line[3:].strip()
                elif line.startswith("LOCK "):
                    self.lockfiles[name] = line[5:].strip()

        reader = threading.Thread(target=read_out, daemon=True)
        reader.start()
        err = p.stderr.read()  # type: ignore[union-attr]
        rc = p.wait()
        reader.join(5)
        result = next((x for x in reversed(out_lines) if x.startswith("RESULT ")), "")
        secs = time.time() - self.started[name]
        if self.stopping.is_set():
            self.results[name] = "stopped"
        elif rc == 0 and result.startswith("RESULT present"):
            self.results[name] = "present"
            self.say(f"OK {name} already built")
        elif rc == 0 and result.startswith("RESULT built"):
            self.results[name] = "built"
            self.say(f"OK {name} built in {secs:.0f} s")
        else:
            tail = [x for x in err.strip().splitlines() if x.strip()][-6:]
            self.results[name] = "failed"
            self.say(f"FAIL {name} (rc {rc}): " + " | ".join(tail)[-400:])

    def run(self) -> int:
        shared = jobserver_ok()
        self.say(f"START {len(self.names)} modules {','.join(self.names)}; {self.jobs} compiler jobs"
                 + ("" if shared else " (one module at a time: this ninja has no job pool)"))
        if shared:
            with tempfile.TemporaryDirectory(prefix="merlin-fi-jobs-") as tmp:
                fifo = os.path.join(tmp, "jobserver")
                os.mkfifo(fifo, 0o600)
                keep = os.open(fifo, os.O_RDWR)  # open for the whole run: the pool never reads end-of-file
                try:
                    ninjas = len(set(self.names) - {MODEL_INFO})
                    os.write(keep, b"+" * max(0, self.jobs - ninjas))  # each ninja has one job of its own
                    env = dict(os.environ)
                    env.pop("MAX_JOBS", None)  # ninja's -j would override the shared pool; it never changes a build file
                    env["MAKEFLAGS"] = f" -j{self.jobs} --jobserver-auth=fifo:{fifo}"
                    self._run_all(env, parallel=True)
                finally:
                    os.close(keep)
        else:
            env = dict(os.environ)
            env["MAX_JOBS"] = str(self.jobs)
            env.pop("MAKEFLAGS", None)
            self._run_all(env, parallel=False)
        if self.stopping.is_set():
            self.say("STOPPED")
            return 130
        failed = [n for n in self.names if self.results.get(n) not in ("built", "present")]
        self.say(f"RESULT {'FAILED ' + ','.join(failed) if failed else 'ready'}")
        return 1 if failed else 0

    def _run_all(self, env: dict[str, str], parallel: bool) -> None:
        if parallel:
            threads = [threading.Thread(target=self._take_turn, args=(n, env), daemon=True) for n in self.names]
            for t in threads:
                t.start()
            while any(t.is_alive() for t in threads):
                for t in threads:
                    t.join(0.5)
                if self.stopping.is_set():
                    break
            for t in threads:
                t.join(30 if self.stopping.is_set() else None)
            return
        for n in self.names:
            if self.stopping.is_set():
                break
            self._worker(n, env)

    def _take_turn(self, name: str, env: dict[str, str]) -> None:
        with self.turns:
            if not self.stopping.is_set():
                self._worker(name, env)

    def stop(self) -> None:
        """Stop every module build: SIGTERM to its process group (ninja stops its compilers and removes the output it was
        writing), then SIGKILL to what is left of this tree after a grace period; half-linked libraries are removed."""
        self.stopping.set()
        tree = _tree_with_start_times()  # taken first: a worker that ends leaves its compilers to the system
        for p in list(self.procs.values()):
            if p.poll() is None:
                _signal_group(p.pid, signal.SIGTERM)
        deadline = time.time() + 15
        while time.time() < deadline and any(p.poll() is None for p in self.procs.values()):
            time.sleep(0.2)
        tree.update(_tree_with_start_times())
        for pid, started in tree.items():
            if _start_time(pid) == started:  # the same process, not a later one with a reused number
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        for name, so in self.sofiles.items():
            if self.results.get(name) not in ("built", "present"):
                self._discard_unfinished(name, so)

    def _discard_unfinished(self, name: str, so: str) -> None:
        """Remove a library this run started writing and did not finish, but only while no one else is building the
        module: a server that took the lock after this build's worker ended is building it (or has built it) itself,
        and its library is not ours to remove. With the lock held, a library ninja has nothing left to do for is whole."""
        lock = self.lockfiles.get(name)
        try:
            if not lock or os.stat(so).st_mtime < self.started.get(name, 0):
                return
            from filelock import FileLock, Timeout

            try:
                with FileLock(lock, thread_local=False, timeout=0):
                    build_dir = os.path.dirname(so)
                    try:
                        check = subprocess.run(["ninja", "-n", "-C", build_dir, "-f", os.path.join(build_dir, "build.ninja")],
                                               capture_output=True, text=True, timeout=60)
                        whole = check.returncode == 0 and "no work to do" in check.stdout
                    except (OSError, subprocess.SubprocessError):
                        whole = False
                    if not whole:
                        os.unlink(so)  # written by this run and not finished
            except Timeout:
                return  # the server holds the module's lock
        except (OSError, ImportError, subprocess.SubprocessError):
            pass


def _signal_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except OSError:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def _descendants(root: int) -> list[int]:
    """Every process under ``root`` (children of children included), read from /proc; root itself is not in it."""
    kids: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="ascii", errors="replace") as f:
                text = f.read()
            ppid = int(text.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(entry))
    out, todo = [], [root]
    while todo:
        for child in kids.get(todo.pop(), []):
            out.append(child)
            todo.append(child)
    return out


def _start_time(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            return int(f.read().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _tree_with_start_times() -> dict[int, int | None]:
    return {pid: _start_time(pid) for pid in _descendants(os.getpid())}


def dry_run(names: list[str], jobs: int) -> int:
    """What would be built and where, from FlashInfer's own specs; builds nothing."""
    from flashinfer.jit import env as jit_env

    print(f"FlashInfer cache {jit_env.FLASHINFER_JIT_DIR}; {len(names)} modules; {jobs} compiler jobs")
    for name in names:
        if name == MODEL_INFO:
            print(f"  {name}: would fill what is missing")
            continue
        spec = spec_of(name)
        print(f"  {name}: {'built' if spec.jit_library_path.is_file() else 'would build'}  ({BY_NAME[name].why})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--modules", default="", help="comma list (default: every module of the table)")
    ap.add_argument("--arch", action="append", default=[], help="8.0, 8.6 or 8.9; repeat for mixed cards")
    ap.add_argument("--jobs", type=int, default=0, help="compiler jobs in total (default: from cores and free memory)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be built; build nothing")
    ap.add_argument("--parent-pid", type=int, default=0, help="stop when this process is gone (setup passes its own)")
    ap.add_argument("--nice", type=int, default=0, help="lower the priority of this build and its compilers by N (setup passes 10)")
    ap.add_argument("--one", metavar="MODULE", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.nice > 0:
        try:
            os.nice(args.nice)  # every compiler below inherits it
        except OSError:
            pass
    if args.arch and "FLASHINFER_CUDA_ARCH_LIST" not in os.environ:  # a value of the caller's own is what the engine uses
        os.environ["FLASHINFER_CUDA_ARCH_LIST"] = " ".join(sorted(args.arch))
    if args.one:
        return build_one(args.one)
    names = [n for n in (args.modules.split(",") if args.modules else [m.name for m in MODULES]) if n]
    unknown = [n for n in names if n not in BY_NAME and n != MODEL_INFO]
    if unknown:
        print(f"error: unknown module {', '.join(unknown)}; the table has {', '.join(BY_NAME)}", file=sys.stderr)
        return 2
    jobs = args.jobs if args.jobs > 0 else auto_jobs()
    if args.dry_run:
        return dry_run(names, jobs)
    if "FLASHINFER_CUDA_ARCH_LIST" not in os.environ:
        print("error: no architecture: give --arch 8.6 (or FLASHINFER_CUDA_ARCH_LIST)", file=sys.stderr)
        return 2
    orch = Orchestrator(names, jobs, Path(__file__).resolve(), print)
    sys.stdout.reconfigure(line_buffering=True)

    def stop(*_: object) -> None:
        orch.stopping.set()

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    if args.parent_pid:
        def watch() -> None:
            while not orch.stopping.is_set():
                if os.getppid() != args.parent_pid:
                    orch.stopping.set()
                time.sleep(1)

        threading.Thread(target=watch, daemon=True).start()
    box: list[int] = []
    runner = threading.Thread(target=lambda: box.append(orch.run()), daemon=True)
    runner.start()
    while runner.is_alive():
        runner.join(0.3)
        if orch.stopping.is_set():
            orch.stop()
            runner.join(40)
            break
    return box[0] if box else 130


if __name__ == "__main__":
    sys.exit(main())
