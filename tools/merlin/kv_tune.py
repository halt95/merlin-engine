# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""``merlin tune``: find a larger KV size for this PC and check that it still leaves 524 MiB free on every card.

    merlin tune [model] [the options of merlin serve]
    merlin tune --reset [model]

It starts ``merlin serve``, sends long texts and large pictures, reads nvidia-smi all the way, then proves the new size
with a second start on an empty compile cache (three starts at most). The result is saved in ``.merlin/tuned.json``; the
launcher reads it (:func:`at_launch`) only while the model files, profile, settings, cards, driver and engine are the same
and no KV_BYTES was given. Stdlib only.
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import random
import shutil
import signal
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

FLOOR_MIB = 524  # least (memory.total - memory.used) on every card
# Two starts of the same size don't end at the same reading: 138 MiB is the largest loss in 33 pairs of equal starts (NemoChonk with
# --swarm; Muse Glimmer on four cards 98; read on 2026-12-29). A new size has to leave that much more, and is worked out for a little above.
PROOF_MIB = FLOOR_MIB + 138
AIM_MIB = 680
TUNED = "tuned.json"
FACTS_ENV = "MERLIN_TUNE_FACTS"  # set by tune: the launcher writes what it is about to start into this file
KV_FLAG = "--kv-cache-memory-bytes"
FALLBACK_BLOCK = 16 << 20  # profiles that record no KV block size; the engine rounds down to its own blocks anyway
MIN_KV = 1 << 30
BUSY_MIB = 2048  # a card using more than this before the start is busy with something else
MIN_SAMPLES = 10  # readings per card during the requests, or the start proves nothing
PIXELS = 8 << 20  # the largest picture of a profile that names no other limit
READY_S = 2 * 3600
STOP_S = 15 * 60
# these change where the server listens, not what it needs on a card
_NOT_SETTINGS = ("--host", "--port", "--api-key", "--served-model-name", "--ssl-keyfile", "--ssl-certfile", "--ui", KV_FLAG)
KEY_FORMAT = 3  # raise it when the key means something else: every saved size then has to be tuned again
# The saved size is for one environment of the engine: every variable the launcher set or changed, and of the others those with
# one of these beginnings. What is left out came with the login shell or the service and differs between two starts.
_ENGINE_ENV = ("VLLM_", "MERLIN_", "NEMOCHONK_", "INKLING_", "PLE_", "PYTORCH_", "TORCH", "CUDA_", "CUBLAS_", "NVIDIA_", "NCCL_", "UCX_",
               "TRITON_", "FLASHINFER_", "HF_", "TRANSFORMERS_", "RAY_", "LMCACHE_", "MOONCAKE_", "NIXL_", "OMP_", "MKL_", "MALLOC_",
               "LD_PRELOAD")
# Paths, ports, names, logs and card numbers (the cards are in the key by name), and the KV size itself. A name that is not here
# counts, so a new one means "tune again" and never the size of another start.
_NOT_IN_KEY = frozenset((
    "PATH", "PYTHONPATH", "VIRTUAL_ENV", "CACHE_ROOT", "VLLM_CACHE_ROOT", "VLLM_ASSETS_CACHE", "TRITON_CACHE_DIR", "TRITON_HOME",
    "FLASHINFER_WORKSPACE_BASE", "TORCHINDUCTOR_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE", "HF_TOKEN", "HOST", "PORT", "VLLM_PORT", "MASTER_PORT",
    "VLLM_API_KEY", "VLLM_LOGGING_LEVEL", "MERLIN_MODEL_TITLE", FACTS_ENV, "GPUS", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
    "KV_BYTES", "KV_BYTES_AUTO", "KV_BYTES_DERIVED",
    # Setup, the recipes and a service set these, a plain merlin serve doesn't: where things are, and two choices that count
    # elsewhere: PLE_STORE=disk as the launcher's VLLM_E2_PLE_STORE, the drafter (SPEC) in the engine's arguments.
    "MERLIN_HOME", "MERLIN_LOG_DIR", "MERLIN_CHECKPOINT_DIR", "CUDA_HOME", "PLE_STORE", "SPEC"))
# every URL here is 127.0.0.1: the server's own, often self-signed, certificate is not checked
_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))


class TuneError(Exception):
    pass


# -- what the launcher knows --------------------------------------------------------------------------------------------


def smi() -> list[dict[str, Any]]:
    """One reading of every card."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,driver_version",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30, check=True).stdout
    rows = []
    for line in out.strip().splitlines():
        index, uuid, name, total, used, driver = (c.strip() for c in line.split(","))
        rows.append({"index": int(index), "uuid": uuid, "name": name, "total": int(total), "used": int(used), "driver": driver})
    return rows


def flag(args: list[str], name: str) -> str | None:
    """The last value of ``name`` in a vllm argument list, in any spelling vllm accepts."""
    import launch as L

    return L._last_flag(args, name)


def _settings(args: list[str]) -> list[str]:
    out, skip = [], False
    for a in args:
        if a.startswith("-") and not a[1:2].isdigit():  # a flag, short or long; what follows belongs to it
            name, equals, _ = a.partition("=")
            skip = name in _NOT_SETTINGS
            if skip:
                skip = not equals and name != "--ui"  # these have no value behind them
                continue
        if not skip:
            out.append(a)
    return out


def _environment(env: dict[str, str], caller: dict[str, str]) -> dict[str, str]:
    """The part of a start's environment that the saved size depends on."""
    return {k: v for k, v in env.items()
            if k not in _NOT_IN_KEY and (k.startswith(_ENGINE_ENV) or caller.get(k) != v)}


def _pack_id(folder: str) -> str:
    """The model files by config and by the names and sizes of the weight files (no shard is read)."""
    root = Path(folder)
    h = hashlib.sha256((root / "config.json").read_bytes() if (root / "config.json").is_file() else b"")
    for f in sorted(root.glob("*.safetensors")):
        h.update(f"{f.name}:{f.stat().st_size};".encode())
    return h.hexdigest()[:16]


def _engine_id(tree: str) -> str:
    version = Path(tree) / "vllm" / "_version.py"
    text = version.read_text(encoding="utf-8") if version.is_file() else ""
    try:
        head = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = ""
    return hashlib.sha256((head + text).encode()).hexdigest()[:16]


def _block_bytes(plan: Any) -> int:
    import preflight as pf

    profile, args = plan.profile, [*plan.args, *plan.extra]
    srv = profile["serve"]
    if plan.model == "muse-glimmer":
        import muse_rows as M

        lay = profile["layout"]
        return max(M.block_bytes(tuple(lay.get("partition") or (M.LAYERS,)), int(lay["tp"])))
    if plan.model == "hy4flash":
        return pf.R.HY4_KV_BLOCK_BYTES
    if plan.model == "nemochonk":
        import nemochonk_gpus as NC

        geometry = NC.pin_geometry(profile)
        if geometry:
            return geometry[1]
    try:
        drafter = json.loads(flag(plan.args, "--speculative-config") or "{}").get("method")
    except ValueError:
        drafter = None
    if drafter == "dflash":  # the engine's name for DFlash2; the rest of the line names the user's folder
        own = srv.get("dflash2") or srv.get("qwen4_dflash2") or {}
        if own.get("kv_block_bytes"):
            return own["kv_block_bytes"]
        if own.get("kv_blocks") and own["kv_cache_memory"] % own["kv_blocks"] == 0:
            return own["kv_cache_memory"] // own["kv_blocks"]
        return FALLBACK_BLOCK
    return pf.kv_block_bytes(profile) or FALLBACK_BLOCK


def _picture_pixels(plan: Any, args: list[str]) -> int:
    """The largest picture this start accepts, 0 for a text-only one."""
    try:
        images = json.loads(flag(args, "--limit-mm-per-prompt") or "{}").get("image", 0)
    except ValueError:
        images = 0
    if not images or "--language-model-only" in args:
        return 0
    kwargs = json.loads(flag(args, "--mm-processor-kwargs") or "{}")
    pixels = kwargs.get("max_pixels") or (kwargs.get("size") or {}).get("longest_edge")
    if not pixels and plan.model == "hy4flash":
        import launch as L

        pixels = L.HY4_MAX_PIXELS
    return int(pixels or plan.env.get("VLLM_MAX_IMAGE_PIXELS") or plan.profile["serve"].get("image_max_pixels") or PIXELS)


def facts(plan: Any, rows: list[dict[str, Any]], caller: dict[str, str] | None = None) -> dict[str, Any]:
    """What this start is, for tune and for the saved result's key. ``caller``: the environment the launcher was started with."""
    import launch as L

    args = [*plan.args, *plan.extra]
    wanted = [t.strip() for t in (plan.env.get("CUDA_VISIBLE_DEVICES") or plan.env.get("GPUS") or "").split(",") if t.strip()]
    cards = [r for r in rows if not wanted or str(r["index"]) in wanted or any(r["uuid"].startswith(t) for t in wanted)]
    kv = flag(args, KV_FLAG)
    base = int(kv) if kv and kv.isdigit() else None
    settings = json.dumps([_settings(args), _environment(plan.env, caller or {})], sort_keys=True)
    key = {"format": KEY_FORMAT, "checkpoint": plan.checkpoint, "model_files": _pack_id(plan.ckpt), "profile": plan.profile["id"],
           "cards": sorted(f"{r['name']} {r['total']} MiB" for r in cards), "driver": cards[0]["driver"] if cards else "",
           "engine": _engine_id(plan.tree or str(plan.repo)), "p2p": plan.p2p_mode,
           "settings": hashlib.sha256(settings.encode()).hexdigest()[:16],
           "usual_kv_bytes": base}
    host, port = L.effective_host_port(plan.args, plan.extra)
    return {"base": base, "block": _block_bytes(plan) if base else None, "cards": [r["index"] for r in cards], "key": key,
            "port": port, "port_free": L.port_free(host, port), "scheme": L._ready_scheme(args),
            "seqs": int(flag(args, "--max-num-seqs") or 1), "pixels": _picture_pixels(plan, args)}


def _key_id(key: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]


def read_saved(repo: Path) -> dict[str, Any]:
    try:
        entries = json.loads((repo / ".merlin" / TUNED).read_text(encoding="utf-8"))["entries"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return entries if isinstance(entries, dict) else {}


def write_saved(repo: Path, entries: dict[str, Any]) -> None:
    path = repo / ".merlin" / TUNED
    if not entries:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(mode=0o700, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"entries": entries}, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def at_launch(plan: Any, environ: dict[str, str], rebuild: Callable[[dict[str, str]], Any],
              read_cards: Callable[[], list[dict[str, Any]]] = smi) -> Any:
    """The launcher's one call: report the start to a running tune, or apply the saved size. Never stops a start."""
    plan.env.pop(FACTS_ENV, None)
    try:
        report = environ.get(FACTS_ENV)
        if report:
            tmp = Path(report + ".tmp")
            try:
                found = facts(plan, read_cards(), environ)
            except Exception as e:  # noqa: BLE001 - tune stops with this instead of waiting for a report that never comes
                found = {"error": f"{type(e).__name__}: {e}"}
            tmp.write_text(json.dumps(found), encoding="utf-8")
            os.replace(tmp, report)
            return plan
        own = (environ.get("KV_BYTES") or "").strip()
        if (own and own != environ.get("KV_BYTES_AUTO")) or flag(plan.extra, KV_FLAG):
            return plan  # the user's size wins
        saved = read_saved(plan.repo)
        now = facts(plan, read_cards(), environ) if saved else None
        entry = saved.get(_key_id(now["key"])) if now and now["base"] else None
        if not entry:
            if any(v.get("key", {}).get("checkpoint") == plan.checkpoint for v in saved.values()):
                plan.notes.append("note: merlin tune's saved size is for other settings, hardware or versions; not used "
                                  "(run merlin tune again)")
            return plan
        tuned = rebuild({**environ, "KV_BYTES": str(int(entry["kv_bytes"]))})
        tuned.env.pop(FACTS_ENV, None)
        tuned.notes.append(f"note: KV size {int(entry['kv_bytes']):,} bytes from merlin tune (usual: {now['base']:,}); "
                           "merlin tune --reset goes back")
        return tuned
    except Exception as e:  # noqa: BLE001 - a saved size or a report must never keep the server from starting
        plan.notes.append(f"note: merlin tune: not applied ({type(e).__name__}: {e})")
        return plan


# -- one start ----------------------------------------------------------------------------------------------------------


class Sampler(threading.Thread):
    """The lowest free memory (total - used) of every card until :meth:`stop`."""

    def __init__(self, read: Callable[[], list[dict[str, Any]]], every: float = 0.1):
        super().__init__(daemon=True)
        self.read, self.every = read, every
        self.low: dict[int, int] = {}
        self.loaded: dict[int, int] = {}  # readings per card while the requests ran
        self.under_load = False
        self._done = threading.Event()

    def sample(self) -> None:
        try:
            rows = self.read()
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        for r in rows:
            i, free = r["index"], r["total"] - r["used"]
            self.low[i] = min(free, self.low.get(i, free))
            if self.under_load:
                self.loaded[i] = self.loaded.get(i, 0) + 1

    def run(self) -> None:
        while not self._done.wait(self.every):
            self.sample()

    def stop(self) -> None:
        self._done.set()
        self.join(60)


def _http(url: str, key: str | None, body: dict[str, Any] | None = None, timeout: float = 1800) -> bytes:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), headers)
    with _OPENER.open(req, timeout=timeout) as r:
        return r.read()


def png(pixels: int, seed: int) -> str:
    """A data URL of a square picture of at most ``pixels`` pixels, its own colours per seed."""
    side = max(32, int(pixels**0.5) // 32 * 32)
    colour = random.Random(seed)
    rows = [b"\0" + bytes(colour.randrange(256) for _ in range(3)) * side for _ in range(2)]
    z = zlib.compressobj(1)
    data = b"".join(z.compress(rows[(y // 64) % 2]) for y in range(side)) + z.flush()

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    head = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    return "data:image/png;base64," + base64.b64encode(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", data) + chunk(b"IEND", b"")).decode()


def send_load(base: str, key: str | None, seqs: int, pixels: int) -> None:
    """Long texts at the full number of requests, then pictures and texts together. Raises when a request fails."""
    model = json.loads(_http(f"{base}/v1/models", key, timeout=60))["data"][0]
    context = model.get("max_model_len") or 262144
    words = min(32000, max(512, 1_000_000 // seqs), context // 2)
    vocabulary = "the river stone green house seven light paper cloud engine music garden window table road".split()

    def ask(seed: int, picture: bool) -> None:
        text = " ".join(random.Random(seed).choices(vocabulary, k=64 if picture else words))
        content: Any = text + "\nSum this up."
        if picture:
            content = [{"type": "image_url", "image_url": {"url": png(pixels, seed)}}, {"type": "text", "text": "What is this?"}]
        reply = _http(f"{base}/v1/chat/completions", key,
                      {"model": model["id"], "messages": [{"role": "user", "content": content}], "max_tokens": 64})
        if not json.loads(reply).get("choices"):
            raise TuneError("a request came back without an answer")

    pool = ThreadPoolExecutor(max_workers=2 * seqs)
    try:
        list(pool.map(lambda i: ask(i, False), range(seqs)))
        if pixels:
            list(pool.map(lambda i: ask(seqs + i, i % 2 == 0), range(2 * seqs)))
    finally:  # Ctrl+C or a failed request: do not wait for the others, the server is stopped next
        pool.shutdown(wait=False, cancel_futures=True)


def stop_server(proc: subprocess.Popen, say: Callable[[str], None]) -> None:
    """SIGTERM to the ``merlin serve`` this tune started (it stops its own workers); never a kill."""
    if proc.poll() is None:
        say("  stopping the server; this can take a minute")
        proc.terminate()
    try:
        proc.wait(timeout=STOP_S)
    except subprocess.TimeoutExpired:
        raise TuneError(f"the server with process ID {proc.pid} is still shutting down; wait for it to end, then run tune again")


def _last_line(log: Path) -> str:
    """The server's last words: its log's last line, the launcher's note about restarting aside."""
    import launch as L

    lines = [t.strip() for t in log.read_text(encoding="utf-8", errors="replace").splitlines()]
    return next((t[:500].rstrip(".") for t in reversed(lines) if t and L.REFUSAL_NOTE not in t), "no output")


def one_start(argv: list[str], env: dict[str, str], work: Path, log: Path, say: Callable[[str], None],
              read_cards: Callable[[], list[dict[str, Any]]] = smi, ready_s: float = READY_S) -> dict[str, Any]:
    """Start the server, load it, stop it: ``{"facts", "low" (lowest free MiB of its cards, or None), "error"}``."""
    report = work / f"{log.stem}.json"
    report.unlink(missing_ok=True)
    sampler = Sampler(read_cards)
    before = {r["index"]: r["used"] for r in read_cards()}
    info, error = None, None
    with open(log, "wb") as out:
        proc = subprocess.Popen(argv, env={**env, FACTS_ENV: str(report)}, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            sampler.start()
            deadline = time.monotonic() + ready_s
            while True:
                if info is None and report.is_file():
                    info = json.loads(report.read_text(encoding="utf-8"))
                    if info.get("error"):
                        raise TuneError(f"this setup could not be read: {info['error']}")
                    if not info["port_free"]:  # or the answers would come from the server already there
                        raise TuneError(f"port {info['port']} is in use: stop the server that runs there, then run tune again")
                    busy = [i for i in info["cards"] if before.get(i, 0) > BUSY_MIB]
                    if busy:
                        raise TuneError(f"graphics card {busy[0]} is already in use ({before[busy[0]]:,} MiB): close the "
                                        "programs that use it, then run tune again")
                if proc.poll() is not None:
                    raise TuneError(f"the server stopped while starting: {_last_line(log)}")
                if time.monotonic() > deadline:
                    raise TuneError("the server was not ready in time")
                if info is not None:
                    base = f"{info['scheme']}://127.0.0.1:{info['port']}"
                    try:
                        _http(f"{base}/health", None, timeout=5)
                        break
                    except (OSError, http.client.HTTPException):
                        pass
                time.sleep(1)
            say("  the server is ready; sending texts" + (" and pictures" if info["pixels"] else ""))
            sampler.under_load = True
            send_load(base, env.get("VLLM_API_KEY") or flag(argv, "--api-key"), info["seqs"], info["pixels"])
            sampler.sample()
            if proc.poll() is not None:
                raise TuneError("the server stopped under load")
            if min((sampler.loaded.get(i, 0) for i in info["cards"]), default=0) < MIN_SAMPLES:
                raise TuneError("the memory of the cards could not be read often enough")
        except (TuneError, OSError, ValueError, KeyError, IndexError, http.client.HTTPException) as e:
            error = f"{str(e) or type(e).__name__} (server log: {log})"
        finally:
            sampler.stop()
            stop_server(proc, say)
    low = min((sampler.low[i] for i in info.get("cards", ()) if i in sampler.low), default=None) if info else None
    for _ in range(180):  # the next start needs the memory back
        if all(r["used"] <= before.get(r["index"], 0) + 512 for r in read_cards()):
            break
        time.sleep(1)
    return {"facts": info, "low": low, "error": error}


# -- the search ---------------------------------------------------------------------------------------------------------


def _shift(size: int, low: int, block: int) -> int:
    """``size`` moved by what was free above (or missing below) AIM_MIB, in whole blocks, rounded down."""
    return size + ((low - AIM_MIB) << 20) // block * block


def search(start: Callable[[int | None, bool], dict[str, Any]], say: Callable[[str], None]) -> tuple[int | None, dict[str, Any], str]:
    """At most three starts. ``(proven size or None, the first start, what to tell the user)``."""
    first = start(None, False)
    keep = "Keeping the usual KV size."
    if first["error"]:
        return None, first, f"{first['error']}. {keep}"
    base, block = first["facts"]["base"], first["facts"]["block"]
    if not base:
        return None, first, "This setup has no fixed KV size to tune."
    say(f"  lowest free memory: {first['low']:,} MiB")
    fits = first["low"] >= FLOOR_MIB  # then the usual size is never made smaller
    size = _shift(base, first["low"], block)
    if size == base or (fits and size < base):
        return None, first, "The usual KV size is already the best one for this PC."
    for _ in range(2):
        if size < MIN_KV or size == base or (fits and size < base):
            break
        say(f"Checking {size / 2**30:.2f} GiB with an empty compile cache ...")
        run = start(size, True)
        if not run["error"] and run["facts"]["base"] != size:
            return None, first, f"This setup does not take another KV size. {keep}"
        if not run["error"] and run["low"] >= PROOF_MIB:
            return size, first, (f"Room for conversations: {size / 2**30:.2f} GiB per card instead of {base / 2**30:.2f} GiB, "
                                 f"lowest free memory {run['low']:,} MiB.")
        say(f"  that did not hold: {run['error'] or str(run['low']) + ' MiB free, ' + str(PROOF_MIB) + ' needed'}")
        if run["low"] is not None and run["low"] < PROOF_MIB:
            size = _shift(size, run["low"], block)
        else:  # no reading to go by: half of the change back
            size -= max(1, abs(size - base) // 2 // block) * block
    warn = "" if fits else f" Note: it leaves only {first['low']:,} MiB free on a card here."
    return None, first, f"No other size held. {keep}{warn}"


# -- the command --------------------------------------------------------------------------------------------------------


def serve_command(repo: Path, words: list[str], environ: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """The ``merlin serve`` to tune: the words given, or for a bare model name what ./setup.sh saved for it."""
    env = dict(environ)
    cut = words.index("--") if "--" in words else len(words)
    words, extra = words[:cut], words[cut:]
    named = bool(words) and not words[0].startswith("-")
    if not named or len(words) == 1 or words[1].startswith("-"):  # no model folder: take what ./setup.sh saved
        import setup_cli as SC

        saved = SC.read_json(repo / ".merlin" / SC.SETUP_JSON) or {}
        model = words[0] if named else saved.get("model")
        options = words[1:] if named else words
        if not model:
            raise TuneError("say which model: merlin tune <model> <model folder> (or run ./setup.sh first)")
        words = [model]
        block = (saved.get("models") or {}).get(model)
        if block:
            try:
                a = SC.merge_answers(saved, SC.parse_args(["--model", model]), SC.read_key(repo / ".merlin" / SC.KEY_FILE))
            except SC.SetupError as e:
                raise TuneError(str(e))
            a.instances = None  # one server: the others are the same
            # setup's saved profile (Muse's layout) goes before its --tp, unless the user names a layout now
            profile = block.get("profile")
            if any(o.split("=", 1)[0] in ("--profile", "--tp") for o in options):
                profile = None
            if profile or any(o.split("=", 1)[0] == "--profile" for o in options):
                a.tp = None
            env = SC.serve_env(a)
            words = SC.serve_argv(a, repo)[3:]
            if profile:
                words += ["--profile", str(profile)]
            if SC.H41.is_hy4(model):  # Hy4's saved answers reach the launcher as environment variables
                env.update(SC.hy4_picture_env(a))
                if a.spec == "off":
                    env["DFLY"] = "0"
                if a.kv_ram_cache_gib and not (env.get(SC.L.FN_KV_HOST_TIER) or "").strip():  # an export goes first, as in setup
                    words += ["--kv-ram-cache", f"{a.kv_ram_cache_gib}g"]
            if block.get("muse_swarm") and "--swarm" not in words:  # Muse's own saved answers
                words.append("--swarm")
            if block.get("muse_kv_ram_cache") and "--kv-ram-cache" not in words:
                words += ["--kv-ram-cache", f"{block['muse_kv_ram_cache']}g"]
        words += options
    import launch as L

    given = L._flag_values([*words, *extra])
    if (env.get("KV_BYTES") or "").strip() or KV_FLAG in given:
        raise TuneError("you set the KV size yourself (KV_BYTES or " + KV_FLAG + "); remove it to tune")
    if "--instances" in given:
        raise TuneError("tune one server: leave out --instances (the result applies to every instance like it)")
    env.pop("KV_BYTES_AUTO", None)
    env["HOST"] = "127.0.0.1"  # nobody else needs to reach a server that is only being measured
    words += [*(extra or ["--"]), "--host", "127.0.0.1"]  # last, so it wins over a --host given above
    venv = repo / "venv" / "bin" / "python"
    return [str(venv) if venv.is_file() else sys.executable, str(repo / "tools" / "merlin" / "serve_cli.py"), "serve", *words], env


def reset(repo: Path, model: str | None, say: Callable[[str], None]) -> int:
    saved = read_saved(repo)
    keep = {k: v for k, v in saved.items() if model and v.get("key", {}).get("checkpoint") != model}
    write_saved(repo, keep)
    say("Removed: the usual KV size applies again." if len(keep) < len(saved) else "Nothing was saved.")
    return 0


def main(argv: list[str], repo: Path, out: Any = None, read_cards: Callable[[], list[dict[str, Any]]] = smi) -> int:
    out = out or sys.stdout

    def say(text: str) -> None:
        print(text, file=out, flush=True)

    if argv[:1] in (["-h"], ["--help"]):
        say(__doc__.split("\n\n", 1)[0] + "\n\n    merlin tune [model] [the options of merlin serve]\n    merlin tune --reset [model]")
        return 0
    if "--reset" in argv:
        rest = [a for a in argv if a != "--reset"]
        return reset(repo, rest[0] if rest else None, say)

    def interrupt(signum, _frame):
        raise KeyboardInterrupt

    previous = {s: signal.signal(s, interrupt) for s in
                (getattr(signal, n, None) for n in ("SIGTERM", "SIGHUP")) if s is not None
                and threading.current_thread() is threading.main_thread()}
    work = None
    try:
        command, env = serve_command(repo, argv, dict(os.environ))
        logs = repo / ".merlin"
        logs.mkdir(mode=0o700, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="tune-", dir=logs))  # only this folder is removed afterwards
        starts: list[Path] = []

        def start(size: int | None, empty_cache: bool) -> dict[str, Any]:
            log = logs / f"tune-{len(starts) + 1}.log"
            starts.append(log)
            extra = {}
            if size is not None:
                extra["KV_BYTES"] = str(size)
            if empty_cache:
                cache = work / f"cache-{len(starts)}"
                cache.mkdir()
                extra.update(CACHE_ROOT=str(cache), VLLM_CACHE_ROOT=str(cache), TRITON_CACHE_DIR=str(cache / "triton"),
                             FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer"))
            say(f"Start {len(starts)} (at most 3): this takes several minutes. Server log: {log}")
            return one_start(command, {**env, **extra}, work, log, say, read_cards)

        size, first, message = search(start, say)
        info = first["facts"]
        if not first["error"] and info and info.get("base"):
            saved = read_saved(repo)
            saved.pop(_key_id(info["key"]), None)
            if size is not None:
                saved[_key_id(info["key"])] = {"kv_bytes": size, "key": info["key"]}
            write_saved(repo, saved)
        say(message)
        if size is not None:
            say("Starts with the same settings use it from now on. merlin tune --reset goes back.")
        return 1 if first["error"] else 0
    except (TuneError, OSError, ValueError, subprocess.SubprocessError) as e:
        print(f"merlin tune: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("merlin tune: stopped; nothing was saved", file=sys.stderr)
        return 130
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        for s, handler in previous.items():
            signal.signal(s, handler)
