#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Offline FP8 KV scale calibration for Inkling 2: per-layer K and V scales with provenance.

Nothing here is imported by the engine. The harness boots a stock ``vllm serve`` with a small worker-side hook injected
through ``PYTHONPATH`` (a generated ``sitecustomize.py``), drives real-text traffic at depth, then max-merges the per-rank
dumps into a sidecar the engine loads with ``KV_SCALES=<file>`` (``MERLIN_INKLING2_KV_SCALES``):

* the worker hook wraps ``Inkling2Attention._attention`` (to know the KV cache and loop pass) and the module's
  ``attention_prologue`` (the Triton launch that runs the K/V short convs, clips K, RMS-norms V and writes the cache). The
  calibration boot keeps the KV cache in BF16, so after each prologue the rows just written ARE the pre-quantisation K and V
  (BF16 rounding is 2^-8 relative, far inside the margin). The hook keeps a GPU-side running absmax per KV cache name;
* ``--enforce-eager`` and ``--no-enable-prefix-caching`` are mandatory: the collector reads tensors per step (a graph would
  freeze it) and every prompt must pass the whole stack;
* the boot never carries a sidecar (the engine knob is dropped from its environment), and drafting is off.

Subcommands::

    inkling2_kv_calibrate.py serve   --model DIR --dump-dir EMPTY_DIR --tp 2 [--max-model-len N] [-- extra vllm args]
    inkling2_kv_calibrate.py traffic --corpus PATH... [--depths 2048,8192,...] [--mark FILE] [--summary FILE]
    inkling2_kv_calibrate.py merge   DUMP_DIR OUT.json --model DIR [--tp N] [--margin 1.10] [--traffic FILE] [--after FILE]

``extra`` is the row's own flags (``merlin serve --dry-run`` prints them); ``serve`` strips the ones a calibration boot must
own (KV dtype, speculative config, compilation config, KV byte pin, prefix caching) and replaces them. ``serve`` replaces
itself with ``vllm serve``: run it under ``setsid``, SIGTERM the group after ``traffic``, then ``merge``. The output is one
json: the layer scales, their absmax, the margin, and the provenance (checkpoint fingerprint, TP, depth reached, corpus hash)
the engine and launcher check before using it. TP1, TP2 and TP4 each get their own run; the scale of a layer is the max over
every KV head, so the sidecar is valid at any TP, and the engine warns (does not refuse) when TP differs.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

DIR_ENV = "INKLING_KV_CALIBRATE_DIR"  # not a fork-family name: the engine registry never sees it
TOOL = "tools/inkling2_kv_calibrate.py"
ATTN_MODULE = "vllm.models.inkling2.nvidia.attention"
DUMP_EVERY = 2000  # prologue launches between periodic dumps
DUMP_SECONDS = 2.0
SOURCE = "calib_source.json"  # serve writes it into the dump dir; merge turns it into the sidecar's provenance
DEFAULT_DEPTHS = (2048, 8192, 32768, 131072, 262144)
CORPUS_EXTS = (".md", ".txt", ".rst", ".py", ".c", ".h", ".cc", ".cpp", ".cu", ".sh", ".toml", ".yaml", ".yml")
# Flags a calibration boot owns: stripped from the row's own flags (with their value) before ours go in.
OWNED_FLAGS = (
    "--kv-cache-dtype", "--speculative-config", "--compilation-config", "--kv-cache-memory-bytes",
    "--enable-prefix-caching", "--no-enable-prefix-caching", "--enforce-eager",
    "--max-model-len", "--max-num-seqs", "--max-num-batched-tokens", "--port", "--host", "--served-model-name",
    "--tensor-parallel-size", "--pipeline-parallel-size", "--shutdown-timeout",
)
_SWITCHES = frozenset({"--no-enable-prefix-caching", "--enforce-eager"})  # take no value
_ONOFF = frozenset({"on", "off", "true", "false", "1", "0"})  # the row writes `--enable-prefix-caching on`


def _scales_module():
    path = Path(__file__).resolve().parents[1] / "vllm/merlin/inkling2_kv_scales.py"
    name = "inkling2_kv_scales"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- worker hook
class _PostImport(importlib.abc.MetaPathFinder):
    """Run ``fn(module)`` right after ``name`` finishes importing."""

    def __init__(self, name, fn):
        self.name, self.fn, self._busy = name, fn, False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name or self._busy:
            return None
        self._busy = True
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            self._busy = False
        if spec is None or spec.loader is None:
            return None
        loader, fn = spec.loader, self.fn
        orig = loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            fn(module)

        loader.exec_module = exec_module
        return spec


def _after_import(name, fn):
    mod = sys.modules.get(name)
    if mod is not None:
        fn(mod)
    else:
        sys.meta_path.insert(0, _PostImport(name, fn))


class _Collector:
    """GPU-side running absmax of the BF16 K and V rows each prologue launch wrote, per KV cache name."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.state = {}  # name -> [k_absmax tensor, v_absmax tensor, tokens]
        self.calls = 0
        self.last_dump = time.monotonic()
        self.ident = None

    def identity(self):
        if self.ident is not None:
            return self.ident
        try:
            from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

            self.ident = (get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size())
        except Exception:
            return None  # the groups do not exist yet: retry on the next dump
        return self.ident

    def dump(self):
        ident = self.identity()
        if not self.state or ident is None:
            return
        out = {
            "rank": ident[0],
            "world": ident[1],
            "layers": {
                n: {"k_absmax": float(s[0].item()), "v_absmax": float(s[1].item()), "tokens": s[2]}
                for n, s in self.state.items()
            },
        }
        path = self.out_dir / f"ink_kv_absmax_rank{ident[0]}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
        tmp.replace(path)
        self.last_dump = time.monotonic()

    def observe(self, name, key_cache, value_cache, slots):
        import torch

        if key_cache.element_size() != 2 or value_cache.element_size() != 2:
            raise RuntimeError(
                f"{name}: the calibration boot must keep the KV cache in 16 bit (got {key_cache.dtype}): "
                "serve it with --kv-cache-dtype bfloat16, which `serve` does")
        valid = slots >= 0
        s = slots[valid].long()
        if s.numel() == 0:
            return
        page = key_cache.shape[1]
        blk, n = s // page, s % page
        k = key_cache[blk, n].detach().abs().amax().float()
        v = value_cache[blk, n].detach().abs().amax().float()
        st = self.state.get(name)
        if st is None:
            if not self.state:
                import atexit

                atexit.register(self.dump)
            self.state[name] = [k, v, int(s.numel())]
        else:
            torch.maximum(st[0], k, out=st[0])
            torch.maximum(st[1], v, out=st[1])
            st[2] += int(s.numel())
        self.calls += 1
        if self.calls % DUMP_EVERY == 0 or time.monotonic() - self.last_dump > DUMP_SECONDS:
            self.dump()


def _hook_attention(collector):
    def patch(mod):
        import inspect

        cls = mod.Inkling2Attention
        orig_attention = cls._attention
        orig_prologue = mod.attention_prologue
        sig = inspect.signature(orig_prologue)
        attention_sig = inspect.signature(orig_attention)
        stack = []

        def attention(self, *args, **kwargs):
            bound = attention_sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            stack.append(self._pass_cache(bound.arguments.get("pass_idx", 0))[0])
            try:
                return orig_attention(self, *args, **kwargs)
            finally:
                stack.pop()

        def prologue(*args, **kwargs):
            result = orig_prologue(*args, **kwargs)
            a = sig.bind(*args, **kwargs).arguments
            if not stack:
                raise RuntimeError("attention_prologue ran outside Inkling2Attention._attention: cache name unknown")
            collector.observe(stack[-1], a["key_cache"], a["value_cache"], a["kv_slot_mapping"])
            return result

        cls._attention = attention
        mod.attention_prologue = prologue

    return patch


def install_worker_hook():
    """Called from the generated sitecustomize in every Python process."""
    out = os.environ.get(DIR_ENV, "").strip()
    if not out:
        return
    _after_import(ATTN_MODULE, _hook_attention(_Collector(out)))


# ---------------------------------------------------------------------- serve
def strip_owned_flags(extra: list[str]) -> list[str]:
    """``extra`` without the flags a calibration boot owns, in the ``--flag value`` and ``--flag=value`` forms.
    ``--enforce-eager`` and ``--no-enable-prefix-caching`` take no value; ``--enable-prefix-caching`` takes one only
    when it is on/off/true/false/1/0 (the row writes ``--enable-prefix-caching on``)."""
    out, i = [], 0
    while i < len(extra):
        a = extra[i]
        flag = a.split("=", 1)[0]
        if flag in OWNED_FLAGS:
            if "=" in a or flag in _SWITCHES:
                i += 1
            elif flag == "--enable-prefix-caching":
                i += 2 if i + 1 < len(extra) and extra[i + 1].lower() in _ONOFF else 1
            else:
                i += 2
            continue
        out.append(a)
        i += 1
    return out


def serve_command(a, extra: list[str]) -> list[str]:
    return [
        a.vllm, "serve", a.model,
        "--served-model-name", a.name,
        "--host", "127.0.0.1", "--port", str(a.port),
        "--tensor-parallel-size", str(a.tp), "--pipeline-parallel-size", "1",
        "--dtype", "bfloat16", "--quantization", "inkling2",
        "--max-model-len", str(a.max_model_len), "--max-num-seqs", "4",
        "--max-num-batched-tokens", "2048", "--kv-cache-dtype", "bfloat16",
        "--enforce-eager", "--no-enable-prefix-caching", "--shutdown-timeout", "60",
        *(["--enable-expert-parallel"] if a.tp > 1 else []),
        *strip_owned_flags(extra),
    ]


def write_source(dump: Path, model: str, tp: int, max_model_len: int, extra: list[str]) -> dict:
    """What the dumps were calibrated on: the checkpoint's fingerprint and the boot's shape."""
    sc = _scales_module()
    src = {
        "model": str(Path(model).resolve()),
        "checkpoint": sc.checkpoint_fingerprint(model),
        "tp": tp,
        "max_model_len": max_model_len,
        "kv_dtype_during_capture": "bfloat16",
        "stripped_flags": sorted({x.split("=", 1)[0] for x in extra if x.split("=", 1)[0] in OWNED_FLAGS}),
    }
    (dump / SOURCE).write_text(json.dumps(src, indent=1), encoding="utf-8")
    return src


def cmd_serve(a, extra):
    dump = Path(a.dump_dir)
    if not dump.is_dir() or any(dump.iterdir()):
        sys.exit(f"--dump-dir must be an existing EMPTY dir: {dump}")
    write_source(dump, a.model, a.tp, a.max_model_len, extra)
    hookdir = Path(tempfile.mkdtemp(prefix="ink-kv-calib-hook-"))
    (hookdir / "sitecustomize.py").write_text(
        "import importlib.util as u\n"
        f"s = u.spec_from_file_location('inkling2_kv_calibrate', {str(Path(__file__).resolve())!r})\n"
        "m = u.module_from_spec(s); s.loader.exec_module(m); m.install_worker_hook()\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env[DIR_ENV] = str(dump.resolve())
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(hookdir), env.get("PYTHONPATH", "")) if p)
    env.pop("MERLIN_INKLING2_KV_SCALES", None)  # a calibration boot never carries a sidecar
    cmd = serve_command(a, extra)
    print("INK-KV-CALIBRATE serve:", " ".join(cmd), flush=True)
    os.execvpe(cmd[0], cmd, env)


# -------------------------------------------------------------------- traffic
def load_corpus(paths, exts=CORPUS_EXTS):
    """Real text from files and directories: (text, sha256 of the text's bytes, file count). Sorted, deterministic."""
    files = []
    for p in map(Path, paths):
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in exts)
        else:
            raise SystemExit(f"--corpus {p}: no such file or directory")
    parts, used = [], 0
    for f in files:
        try:
            t = f.read_text(encoding="utf-8", errors="strict").strip()
        except (OSError, UnicodeError):
            continue
        if len(t) >= 200:
            parts.append(t)
            used += 1
    text = "\n\n".join(parts)
    if not text:
        raise SystemExit("--corpus: no readable text files")
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest(), used


class Windows:
    """Disjoint windows of the corpus, each sized from the running chars-per-token estimate."""

    def __init__(self, text: str, ratio: float, allow_cycle: bool = False):
        self.text, self.ratio, self.cursor, self.wraps, self.allow_cycle = text, ratio, 0, 0, allow_cycle

    def take(self, tokens: int) -> str:
        n = max(1, int(tokens * self.ratio))
        if n > len(self.text) and not self.allow_cycle:
            raise SystemExit(f"corpus holds {len(self.text):,} chars; a {tokens:,}-token prompt needs ~{n:,}: "
                             "give --corpus more text (repeated text is not real depth; --allow-cycle overrides)")
        if self.cursor + n > len(self.text):
            self.cursor, self.wraps = 0, self.wraps + 1
        chunk = self.text[self.cursor:self.cursor + n]
        if len(chunk) < n:  # only reachable with allow_cycle
            chunk = (self.text * (n // max(len(self.text), 1) + 1))[:n]
        self.cursor += n
        return chunk

    def observe(self, chars: int, prompt_tokens: int):
        if prompt_tokens > 64:
            self.ratio = chars / prompt_tokens


def cmd_traffic(a, _extra):
    import base64
    import io
    import random
    import urllib.request

    depths = sorted({int(x) for x in a.depths.split(",") if x.strip()})
    if not depths or depths[0] < 256:
        sys.exit("--depths: whole token counts >= 256")
    text, corpus_sha, nfiles = load_corpus(a.corpus)
    win = Windows(text, a.ratio, a.allow_cycle)
    base = f"http://127.0.0.1:{a.port}/v1"
    image_files = sorted(f for f in Path(a.images_from).iterdir()
                         if f.suffix.lower() in (".png", ".jpg", ".jpeg")) if a.images_from else []

    def post(path, body):
        req = urllib.request.Request(f"{base}/{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        d = json.load(urllib.request.urlopen(req, timeout=7200))
        return d, time.perf_counter() - t0

    reached = []

    def completion(tokens, max_tokens=64):
        prompt = win.take(tokens)
        d, dt = post("completions", {"model": a.model_name, "prompt": prompt, "max_tokens": max_tokens,
                                     "temperature": 0.0, "ignore_eos": True})
        n = d["usage"]["prompt_tokens"]
        win.observe(len(prompt), n)
        print(f"  text: {n} prompt tok (asked {tokens}), {dt:.1f}s", flush=True)
        return n

    def chat(tokens, image=None):
        content = [{"type": "text", "text": "Summarise the following material.\n\n" + win.take(tokens)}]
        if image is not None:
            content.insert(0, {"type": "image_url", "image_url": {"url": image}})
        d, dt = post("chat/completions", {"model": a.model_name, "max_tokens": 64, "temperature": 0.0,
                                          "messages": [{"role": "user", "content": content}]})
        print(f"  chat{' +image' if image else ''}: {d['usage']['prompt_tokens']} prompt tok, {dt:.1f}s", flush=True)

    def image_uri(i):
        if image_files:
            f = image_files[i % len(image_files)]
            mime = "image/png" if f.suffix.lower() == ".png" else "image/jpeg"
            return f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode()
        from PIL import Image

        img = Image.new("RGB", (896, 896))
        px, r = img.load(), random.Random(7 + i)
        for y in range(0, 896, 8):
            for x in range(0, 896, 8):
                c = (r.randrange(256), r.randrange(256), r.randrange(256))
                for dy in range(8):
                    for dx in range(8):
                        px[x + dx, y + dy] = c
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    if a.images and not image_files:
        try:
            import PIL  # noqa: F401
        except ImportError:
            sys.exit("Pillow is required (or --images-from DIR, or --text-only): refusing to calibrate without the image branch")
    for t in depths[:-1]:
        print(f"[{t}]", flush=True)
        reached.append(completion(t))
    print("[chat]", flush=True)
    chat(2000)
    for i in range(0 if a.text_only else a.images):
        print(f"[image {i}]", flush=True)
        chat(2000 + 6000 * (i % 2), image_uri(i))
    print(f"[{depths[-1]}]", flush=True)
    reached.append(completion(depths[-1]))
    deepest = max(reached)
    floor = a.min_depth or int(0.9 * depths[-1])
    if deepest < floor:
        sys.exit(f"deepest arm reached only {deepest} prompt tokens (< {floor}): fix --ratio / --depths")
    # Flush: dumps persist on a call count or a 2 s tick, both checked on the next prologue launch. The mark is written
    # BEFORE the flush (= the deepest request is done), so `merge --after` proves a dump landed after the last real
    # traffic; a post-flush mark could only be beaten by an exit dump, which a SIGTERM'd worker never writes.
    if a.mark:
        Path(a.mark).write_text(str(time.time()), encoding="utf-8")
    print("[flush]", flush=True)
    time.sleep(DUMP_SECONDS + 1)
    for _ in range(12):
        completion(200, max_tokens=64)
    if a.summary:
        Path(a.summary).write_text(json.dumps({
            "depths_requested": depths, "prompt_tokens_reached": reached, "deepest_prompt_tokens": deepest,
            "corpus_sha256": corpus_sha, "corpus_files": nfiles, "corpus_chars": len(text),
            "corpus_wraps": win.wraps, "images": 0 if a.text_only else a.images,
            "images_source": a.images_from or ("synthetic" if not a.text_only and a.images else None),
            "tool": TOOL,
        }, indent=1), encoding="utf-8")
    print("TRAFFIC DONE", flush=True)


# ---------------------------------------------------------------------- merge
def merge_dumps(d_dir: Path, tp: int, after: float | None = None):
    """Max-merge the per-rank dumps: ({name: (k_absmax, v_absmax)}, {name: min tokens}, [warnings]). Dies on any
    structural problem: a rank missing, unfinished temp files, a dump that predates the traffic, layer sets that differ."""
    def die(s):
        sys.exit("FAIL: " + s)

    files = sorted(d_dir.glob("ink_kv_absmax_rank*.json"))
    want = {f"ink_kv_absmax_rank{r}.json" for r in range(tp)}
    have = {f.name for f in files}
    if have != want:
        die(f"dump files {sorted(have)} != expected {sorted(want)} (a rank missing, or a TP that is not the boot's)")
    stray = sorted(x.name for x in d_dir.iterdir() if x.name.endswith(".tmp"))
    if stray:
        die(f"unfinished dump temp files present: {stray}")
    merged, tokens, warnings, names0 = {}, {}, [], None
    for f in files:
        if after is not None and os.path.getmtime(f) <= after:
            die(f"{f.name} is not newer than the traffic mark (flush not persisted)")
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("world") != tp:
            die(f"{f.name}: dumped by a TP{d.get('world')} boot, merging as TP{tp}")
        layers = d.get("layers")
        if not layers:
            die(f"empty dump {f.name}")
        names = set(layers)
        if names0 is None:
            names0 = names
        elif names != names0:
            die(f"{f.name}: layer set differs from the other rank(s): {sorted(names ^ names0)[:4]}")
        for name, st in layers.items():
            k, v, n = float(st["k_absmax"]), float(st["v_absmax"]), int(st["tokens"])
            if not (math.isfinite(k) and math.isfinite(v) and k > 0 and v > 0):
                die(f"non-finite or non-positive absmax on {name} in {f.name}")
            if n <= 0:
                die(f"{name} saw no tokens in {f.name}")
            z = merged.setdefault(name, [0.0, 0.0])
            z[0], z[1] = max(z[0], k), max(z[1], v)
            tokens[name] = min(tokens.get(name, n), n)
            if n != tokens[name]:
                warnings.append(f"{name}: ranks saw different token counts ({n} vs {tokens[name]})")
    return {n: tuple(z) for n, z in merged.items()}, tokens, sorted(set(warnings))


def cmd_merge(a, _extra):
    sc = _scales_module()
    d_dir, out = Path(a.dump_dir), Path(a.out)
    src_file = d_dir / SOURCE
    if not src_file.is_file():
        sys.exit(f"FAIL: no {SOURCE} in {d_dir}: not a dump directory `serve` made")
    source = json.loads(src_file.read_text(encoding="utf-8"))
    tp = a.tp or source["tp"]
    if tp != source["tp"]:
        sys.exit(f"FAIL: --tp {tp} but the boot was TP{source['tp']}")
    fingerprint = sc.checkpoint_fingerprint(a.model)
    if fingerprint != source["checkpoint"]:
        sys.exit(f"FAIL: {a.model} changed since the calibration boot (fingerprint differs): the dumps do not describe it")
    mark = float(Path(a.after).read_text(encoding="utf-8").strip()) if a.after else None
    absmax, tokens, warnings = merge_dumps(d_dir, tp, mark)
    traffic = json.loads(Path(a.traffic).read_text(encoding="utf-8")) if a.traffic else {}
    if a.min_depth and traffic.get("deepest_prompt_tokens", 0) < a.min_depth:
        sys.exit(f"FAIL: traffic reached {traffic.get('deepest_prompt_tokens')} tokens < --min-depth {a.min_depth}")
    calibration = {
        "tool": TOOL,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tp": tp,
        "max_model_len": source["max_model_len"],
        "kv_dtype_during_capture": source["kv_dtype_during_capture"],
        "ranks": tp,
        "layers": len(absmax),
        "min_tokens_per_layer": min(tokens.values()),
        "traffic": traffic or None,
    }
    doc = sc.build_sidecar(absmax, a.margin, {**fingerprint, "path": str(Path(a.model).resolve()),
                                              "name": Path(a.model).name}, calibration)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    back = sc.load_sidecar(out)  # what the engine will read
    sc.check_provenance(back, a.model, "fp8_e4m3", tp)
    ks = sorted(s[0] for s in back.scales.values())
    vs = sorted(s[1] for s in back.scales.values())
    for w in warnings:
        print("WARN", w)
    print(f"PASS merged {tp} rank dump(s), {len(back.scales)} KV caches, margin {a.margin}: {out}")
    print(f"  k_scale min/median/max {ks[0]:.5g} / {ks[len(ks) // 2]:.5g} / {ks[-1]:.5g}")
    print(f"  v_scale min/median/max {vs[0]:.5g} / {vs[len(vs) // 2]:.5g} / {vs[-1]:.5g}")
    print(f"  deepest prompt {traffic.get('deepest_prompt_tokens', 'unrecorded')} tokens; "
          f"min tokens per layer {calibration['min_tokens_per_layer']}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--model", required=True)
    s.add_argument("--dump-dir", required=True)
    s.add_argument("--name", default="ink-kv-calib")
    s.add_argument("--port", type=int, default=8172)
    s.add_argument("--tp", type=int, required=True, choices=(1, 2, 4))
    s.add_argument("--max-model-len", type=int, default=262144)
    s.add_argument("--vllm", default="vllm")
    s.set_defaults(fn=cmd_serve)
    t = sub.add_parser("traffic")
    t.add_argument("--port", type=int, default=8172)
    t.add_argument("--model-name", default="ink-kv-calib")
    t.add_argument("--corpus", nargs="+", required=True, help="real text: files and/or directories (md, txt, py, ...)")
    t.add_argument("--depths", default=",".join(map(str, DEFAULT_DEPTHS)), help="prompt token depths, comma separated")
    t.add_argument("--min-depth", type=int, default=0, help="fail unless the deepest arm reaches this (default 90%% of the last depth)")
    t.add_argument("--ratio", type=float, default=3.6, help="initial chars per token; re-estimated after every request")
    t.add_argument("--allow-cycle", action="store_true", help="let a short corpus repeat (not real depth)")
    t.add_argument("--images", type=int, default=2)
    t.add_argument("--images-from", help="directory of real png/jpg images (default: synthetic mosaics)")
    t.add_argument("--text-only", action="store_true")
    t.add_argument("--mark", help="write the epoch time after the deepest request (before the flush) here, for `merge --after`")
    t.add_argument("--summary", help="write the traffic summary here, for `merge --traffic`")
    t.set_defaults(fn=cmd_traffic)
    m = sub.add_parser("merge")
    m.add_argument("dump_dir")
    m.add_argument("out")
    m.add_argument("--model", required=True)
    m.add_argument("--tp", type=int, default=0, help="default: the boot's TP from the dump directory")
    m.add_argument("--margin", type=float, default=1.10)
    m.add_argument("--traffic")
    m.add_argument("--min-depth", type=int, default=0)
    m.add_argument("--after")
    m.set_defaults(fn=cmd_merge)
    a = ap.parse_args(argv)
    a.fn(a, extra)


if __name__ == "__main__":
    main()
