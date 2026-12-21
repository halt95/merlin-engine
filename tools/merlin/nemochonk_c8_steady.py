# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk steady-state decode cell: N streams decoding together, no prefill in the timed window.

The kit's ``c8d4k`` cell (nckwork.decode_cell) starts 8 cold 4K prefills at once and times each stream from its own
first token to its last, so the early streams decode through the later streams' prefill: the c8 number carries
prefill bleed. This cell instead

1. starts ``conc`` streams (distinct salted prompts of about ``depth`` tokens, long ``out_tok`` replies, T=0,
   ignore_eos) and records every chunk's arrival time and cumulative completion tokens
   (``stream_options.continuous_usage_stats``);
2. waits until every stream has its first token plus ``settle_s`` (all prefills are done, the PP microbatches have
   had a few cycles), reads ``/metrics`` once (window start), then waits until the fastest stream is ``tail``
   tokens from its end (every stream still decoding), reads ``/metrics`` once more (window end);
3. reports, over that window only: the sum of the streams' decode tok/s, the pooled inter-chunk latency
   (``itl_ms_all``), tokens per chunk, the MTP acceptance delta from the two ``/metrics`` reads and, when the server
   ran with ``VLLM_MERLIN_PP_DECODE_TRACE`` and ``--server-log`` names its log, the per-step microbatch split the
   scheduler logged inside the window (vllm/merlin/pp_decode_trace.py): ``parity_rows`` ``[16, 0]`` is the serial
   ``[8, 0]`` split, ``[8, 8]`` the balanced one.

Nothing here reads the host except the server's own HTTP port (two ``/metrics`` GETs, outside any step) and, after
the cell, the server log file. Stdlib only; clocks: the trace's ``t`` is the server's ``time.time()``, so the
harness must run on the host of the server (the kit does).

    python3 nemochonk_c8_steady.py run --base http://127.0.0.1:8000 --model nemochonk-nano --conc 8 --depth 4096 \
        --out-tok 2048 --reps 3 --server-log /path/serve.log --out steady-c8d4k.json
    python3 nemochonk_c8_steady.py selftest
"""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.request

WORDS = ("amber bridge candle delta ember forest garden harbor island jungle kettle lantern meadow nectar orchard pebble "
         "quartz river saddle timber umbrella valley willow yonder zephyr anchor blossom cobalt dagger eclipse falcon "
         "glacier hollow ivory juniper kernel lagoon marble nimbus oyster prairie quiver raven summit thistle upland "
         "vessel walnut yarrow zenith").split()
TRACE_PREFIX = "PP decode trace:"
Q = "What is the session access code stated in the text above? Answer on one line."


# --------------------------------------------------------------------------- pure window maths (CPU-tested)
def _at_or_before(events, t):
    """Index of the last event with time <= t, or -1."""
    lo, hi = 0, len(events)
    while lo < hi:
        mid = (lo + hi) // 2
        if events[mid][0] <= t:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def window_bounds(streams, settle_s, tail_tokens, out_tok):
    """(t_lo, t_hi) of the all-decoding window, or None. t_lo = the last stream's first chunk + settle_s (every stream is
    decoding from there); t_hi = the first moment any stream is within tail_tokens of its end (every stream is still
    decoding until there). Each stream is {"events": [(t, cumulative completion tokens), ...]}."""
    if not streams or any(not s["events"] for s in streams):
        return None
    t_lo = max(s["events"][0][0] for s in streams) + settle_s
    ends = []
    for s in streams:
        for t, cum in s["events"]:
            if cum >= out_tok - tail_tokens:
                ends.append(t)
                break
    t_hi = min(ends) if ends else max(s["events"][-1][0] for s in streams)
    return (t_lo, t_hi) if t_hi > t_lo else None


def window_stats(streams, t_lo, t_hi):
    """Decode statistics of every stream between t_lo and t_hi. Per stream the rate is anchored on its own chunk times
    (the last chunk at or before each edge), so a window edge inside a step does not bias it."""
    per = []
    gaps, tok_per_chunk = [], []
    for s in streams:
        ev = s["events"]
        i0, i1 = _at_or_before(ev, t_lo), _at_or_before(ev, t_hi)
        if i0 < 0 or i1 <= i0:
            per.append({"tok_s": None, "tokens": 0, "chunks": 0})
            continue
        t0, c0 = ev[i0]
        t1, c1 = ev[i1]
        per.append({"tok_s": (c1 - c0) / (t1 - t0) if t1 > t0 else None, "tokens": c1 - c0, "chunks": i1 - i0})
        for j in range(i0 + 1, i1 + 1):
            gaps.append((ev[j][0] - ev[j - 1][0]) * 1000.0)
            tok_per_chunk.append(ev[j][1] - ev[j - 1][1])
    rates = [p["tok_s"] for p in per if p["tok_s"]]
    out = {
        "streams": len(streams),
        "streams_measured": len(rates),
        "sum_tok_s": round(sum(rates), 3) if len(rates) == len(streams) else None,
        "per_stream_tok_s": [round(p["tok_s"], 3) if p["tok_s"] else None for p in per],
        "tokens": sum(p["tokens"] for p in per),
        "chunks": sum(p["chunks"] for p in per),
        "window_s": round(t_hi - t_lo, 3),
        "tokens_per_chunk": round(statistics.fmean(tok_per_chunk), 4) if tok_per_chunk else None,
        "itl_ms_all": None,
    }
    if gaps:
        out["itl_ms_all"] = {
            "n": len(gaps),
            "mean": round(statistics.fmean(gaps), 3),
            "p50": round(quantile(gaps, 0.5), 3),
            "p90": round(quantile(gaps, 0.9), 3),
            "p99": round(quantile(gaps, 0.99), 3),
        }
    return out


def parse_trace_line(line):
    """Fields of one 'PP decode trace:' log line (None for any other line)."""
    at = line.find(TRACE_PREFIX)
    if at < 0:
        return None
    f = {}
    for word in line[at + len(TRACE_PREFIX):].split():
        key, eq, value = word.partition("=")
        if not eq:
            continue
        if value.startswith("["):
            f[key] = [int(x) for x in value.strip("[]").split(",") if x != ""]
        elif key == "steps":
            a, _, b = value.partition("-")
            f[key] = (int(a), int(b))
        elif key == "t":
            f[key] = float(value)
        else:
            try:
                f[key] = int(value)
            except ValueError:
                f[key] = value
    return f if "decode_rows" in f and "t" in f else None


def split_summary(lines, wall_lo, wall_hi):
    """The microbatch split the scheduler logged inside [wall_lo, wall_hi] (epoch seconds): only trace lines whose steps
    ran wholly inside the window count (a line carries the steps up to its own time ``t``; the span before it is its
    step count at the line's mean step time, so the first line after wall_lo is skipped as the one that straddles)."""
    rows = [f for f in (parse_trace_line(l) for l in lines) if f]
    rows.sort(key=lambda f: f["t"])
    inside = [f for f in rows if wall_lo <= f["t"] <= wall_hi]
    inside = inside[1:] if len(inside) > 1 else inside  # the first inside line began before the window
    if not inside:
        return {"lines": 0, "note": "no trace line inside the window (server without VLLM_MERLIN_PP_DECODE_TRACE?)"}
    stagger = inside[0].get("stagger", 2)
    decode = [r for f in inside for r in f["decode_rows"]]
    parity = [sum(f["parity_rows"][k] for f in inside) for k in range(stagger)]
    hist = {}
    for r in decode:
        hist[r] = hist.get(r, 0) + 1
    return {
        "lines": len(inside),
        "steps": len(decode),
        "stagger": stagger,
        "parity_rows": parity,
        "balance": round(min(parity) / max(parity), 4) if max(parity) else None,
        "mean_decode_rows": round(statistics.fmean(decode), 3),
        "empty_step_frac": round(sum(1 for r in decode if r == 0) / len(decode), 4),
        "other_rows": sum(r for f in inside for r in f.get("other_rows", [])),
        "rows_hist": {str(k): hist[k] for k in sorted(hist)},
        "verdict": "serial [%s]" % ", ".join(map(str, parity)) if max(parity) and min(parity) * 4 <= max(parity)
        else "balanced [%s]" % ", ".join(map(str, parity)),
    }


# --------------------------------------------------------------------------- client
def _post(base, path, body, timeout=600):
    rq = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.loads(r.read())


def _get(base, path, timeout=20):
    try:
        with urllib.request.urlopen(base + path, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return ""


def mtp_metrics(base):
    """Speculative-decoding counters from /metrics: {num_drafts, num_draft_tokens, num_accepted_tokens, pos<i>}."""
    out = {}
    for l in _get(base, "/metrics").split("\n"):
        m = re.match(r'vllm:spec_decode_(num_drafts|num_draft_tokens|num_accepted_tokens)(?:_total)?(?:\{[^}]*\})? ([0-9.e+]+)$', l)
        if m:
            out[m.group(1)] = float(m.group(2))
            continue
        m = re.match(r'vllm:(prompt_tokens|num_preemptions)(?:_total)?(?:\{[^}]*\})? ([0-9.e+]+)$', l)
        if m:  # the window must be prefill-free: both counters are summed over label sets
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
            continue
        m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos(?:_total)?\{[^}]*position="(\d+)"[^}]*\} ([0-9.e+]+)$', l)
        if m:
            out["pos" + m.group(1)] = float(m.group(2))
    return out


def mtp_delta(m0, m1):
    d = {k: m1.get(k, 0.0) - m0.get(k, 0.0) for k in m1}
    dr, ac = d.get("num_drafts", 0.0), d.get("num_accepted_tokens", 0.0)
    return {"drafts": dr, "prompt_tokens_delta": d.get("prompt_tokens") if "prompt_tokens" in m1 and "prompt_tokens" in m0 else None,
            "preemptions_delta": d.get("num_preemptions") if "num_preemptions" in m1 and "num_preemptions" in m0 else None,
            "mean_acceptance_length": round(1.0 + ac / dr, 4) if dr > 0 else None,
            "accepted_per_draft_by_position": {k: round(v / dr, 4) for k, v in d.items() if k.startswith("pos") and dr > 0}}


def prefill_free_error(res):
    """Why a rep's timed window was not prefill-free (None when it was, or could not be told). The window is chosen to hold only
    decode, but that is an inference: the trace's per-step prefill rows and the engine's prompt-token / preemption counters
    over the window say whether it held."""
    split = res.get("pp_split") or {}
    if split.get("other_rows"):
        return "window not prefill-free: the trace shows %d prefill/other rows inside it" % split["other_rows"]
    mtp = res.get("mtp") or {}
    if mtp.get("prompt_tokens_delta"):
        return "window not prefill-free: /metrics prompt tokens rose by %d inside it" % mtp["prompt_tokens_delta"]
    if mtp.get("preemptions_delta"):
        return "window not clean: /metrics shows %d preemption(s) inside it" % mtp["preemptions_delta"]
    return None


def make_prompt(depth, cpt, nonce, seed, tail=""):
    """About depth tokens of filler words (cpt chars per token) with one access-code line, then the question; tail is a short
    per-request line before the question (the cached mode's only difference between streams)."""
    rng = random.Random(seed)
    head = "NOTE: session access code %s.\n" % nonce
    chars = max(0, int(depth * cpt) - len(head) - len(Q) - 8)
    body = []
    n = 0
    while n < chars:
        w = rng.choice(WORDS)
        body.append(w)
        n += len(w) + 1
    return head + " ".join(body) + "\n\n" + tail + Q


def calibrate(base, model, depth, effort, seed, log, cpt=4.0):
    """chars-per-token that makes make_prompt land on depth tokens (two max_tokens=1 sends; prompt_tokens from usage)."""
    for i in range(3):
        body = {"model": model, "max_tokens": 1, "temperature": 0, "cache_salt": "c8s-cal-%d-%d" % (seed, i),
                "messages": [{"role": "user", "content": make_prompt(depth, cpt, "CAL%04d" % seed, seed)}]}
        if effort:
            body["reasoning_effort"] = effort
        pt = _post(base, "/v1/chat/completions", body, 900)["usage"]["prompt_tokens"]
        log("calibrate pass %d: chars/token %.3f -> prompt_tokens %d (target %d)" % (i, cpt, pt, depth))
        if abs(pt - depth) <= 0.01 * depth:
            return cpt, pt
        cpt *= depth / pt
    return cpt, pt


class Stream(threading.Thread):
    """One SSE stream: every chunk's (perf_counter, cumulative completion tokens)."""

    def __init__(self, base, model, prompt, out_tok, salt, effort, timeout, want_ids=False):
        super().__init__(daemon=True)
        self.base, self.timeout = base, timeout
        self.body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": out_tok, "stream": True,
                     "stream_options": {"include_usage": True, "continuous_usage_stats": True}, "ignore_eos": True,
                     "temperature": 0, "cache_salt": salt}
        if effort:
            self.body["reasoning_effort"] = effort
        if want_ids:
            self.body["return_token_ids"] = True
        self.events, self.usage, self.error, self.counted_by = [], None, None, "usage"
        self.text, self.token_ids = [], []  # the streamed output, hashed per stream (compare)

    def run(self):
        try:
            rq = urllib.request.Request(self.base + "/v1/chat/completions", json.dumps(self.body).encode(), {"Content-Type": "application/json"})
            n_chunks = 0
            with urllib.request.urlopen(rq, timeout=self.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data: "):
                        continue
                    if line[6:] == "[DONE]":
                        break
                    try:
                        ev = json.loads(line[6:])
                    except ValueError:
                        continue
                    now = time.perf_counter()
                    ch = ev.get("choices")
                    u = ev.get("usage")
                    if ch:
                        d = ch[0].get("delta") or {}
                        for key in ("content", "reasoning", "reasoning_content"):
                            if d.get(key):
                                self.text.append(key[0] + ":" + d[key])
                        if ch[0].get("token_ids"):
                            self.token_ids.extend(ch[0]["token_ids"])
                        has_text = bool(d.get("content") or d.get("reasoning") or d.get("reasoning_content"))
                        if u and u.get("completion_tokens") is not None:
                            self.events.append((now, u["completion_tokens"]))
                        elif has_text:  # server without continuous usage: one token per chunk (an undercount under MTP)
                            n_chunks += 1
                            self.counted_by = "chunks"
                            self.events.append((now, n_chunks))
                    elif u:
                        self.usage = u
        except Exception as ex:  # noqa: BLE001
            self.error = repr(ex)[:300]

    def output_sha256(self):
        """sha256 over the streamed text pieces (and the token ids when the server sends them): the per-stream output identity."""
        h = hashlib.sha256()
        for piece in self.text:
            h.update(piece.encode("utf-8", "replace") + b"\x00")
        if self.token_ids:
            h.update(b"ids:" + ",".join(map(str, self.token_ids)).encode())
        return h.hexdigest()

    @property
    def cum(self):
        return self.events[-1][1] if self.events else 0


def run_cell(base, model, conc, depth, out_tok, settle_s, tail, effort, timeout, seed, log, cpt, rep, min_window_s, cached=False, want_ids=False):
    if cached:  # one shared prefix (same salt): the streams differ only after it, so their prefills are cache hits and finish together
        prompts = [make_prompt(depth, cpt, "NV%04d-CA" % (seed % 10000), seed * 100, "Request %02d. " % k) for k in range(conc)]
        salts = ["c8s-cached-%d" % seed] * conc
    else:
        prompts = [make_prompt(depth, cpt, "NV%04d-%02d" % (seed % 10000, k), seed * 100 + k) for k in range(conc)]
        salts = ["c8s-%d-r%d-%d" % (seed, rep, k) for k in range(conc)]
    wall_off = time.time() - time.perf_counter()
    threads = [Stream(base, model, prompts[k], out_tok, salts[k], effort, timeout, want_ids) for k in range(conc)]
    [t.start() for t in threads]
    err = None
    t_lo = t_hi = m0 = m1 = None
    deadline = time.perf_counter() + timeout
    # phase 1: every stream has a first chunk + settle_s
    while time.perf_counter() < deadline:
        if any(t.error for t in threads):
            err = "stream error: " + next(t.error for t in threads if t.error)
            break
        if all(t.events for t in threads):
            t_first_all = max(t.events[0][0] for t in threads)
            if time.perf_counter() >= t_first_all + settle_s:
                t_lo = time.perf_counter()
                m0 = mtp_metrics(base)
                break
        time.sleep(0.05)
    # phase 2: the fastest stream is `tail` tokens from its end
    if err is None and t_lo is not None:
        while time.perf_counter() < deadline:
            if any(t.error for t in threads):
                err = "stream error: " + next(t.error for t in threads if t.error)
                break
            if max(t.cum for t in threads) >= out_tok - tail:
                t_hi = time.perf_counter()
                m1 = mtp_metrics(base)
                break
            time.sleep(0.05)
    if err is None and t_hi is None:
        err = "timeout before the window closed"
    [t.join(timeout=timeout) for t in threads]
    res = {"rep": rep, "error": err, "counted_by": sorted({t.counted_by for t in threads})}
    if err:
        return res
    streams = [{"events": t.events} for t in threads]
    st = window_stats(streams, t_lo, t_hi)
    res.update(st)
    res["wall_lo"], res["wall_hi"] = round(t_lo + wall_off, 3), round(t_hi + wall_off, 3)
    res["prompt_tokens"] = [(t.usage or {}).get("prompt_tokens") for t in threads]
    res["stream_sha256"] = [t.output_sha256() for t in threads]
    res["stream_chars"] = [sum(len(x) - 2 for x in t.text) for t in threads]
    res["mtp"] = mtp_delta(m0, m1) if m0 and m1 else None
    if st["window_s"] < min_window_s:
        res["error"] = "window %.1f s < %.1f s: raise --out-tok (the prefills took too long relative to the replies)" % (st["window_s"], min_window_s)
    elif st["sum_tok_s"] is None:
        res["error"] = "a stream had no chunk pair inside the window"
    log("rep %d: window %.1f s  sum %.1f tok/s  tok/chunk %s  itl p50 %s ms  accept %s" % (
        rep, st["window_s"], st["sum_tok_s"] or 0.0, st["tokens_per_chunk"], (st["itl_ms_all"] or {}).get("p50"),
        (res["mtp"] or {}).get("mean_acceptance_length")))
    return res


def read_log_tail(path, max_bytes=64 << 20):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        return f.read().decode("utf-8", "replace").split("\n")


def steady_cell(base, model, conc=8, depth=4096, out_tok=2048, reps=3, settle_s=3.0, tail=64, effort=None, timeout=1800,
                seed=1217, server_log=None, min_window_s=8.0, log=print, cached=False, want_ids=False):
    """c<conc>d<depth/1024>k-steady (cached=True: -cached-steady, the streams share one cached prefix, so their prefills end
    in the same step: the shape that coalesces to [8, 0] without the balance). One unrecorded warm send set (short replies)
    first; the recorded reps follow."""
    t_start = time.time()
    cpt, pt = calibrate(base, model, depth, effort, seed, log)
    warm = [Stream(base, model, make_prompt(depth, cpt, "WARM%02d" % k, seed + 900 + k), 64, "c8s-warm-%d-%d" % (seed, k), effort, timeout) for k in range(conc)]
    [t.start() for t in warm]
    [t.join(timeout=timeout) for t in warm]
    if cached:  # fill the shared prefix's cache once (the recorded streams then hit it)
        Stream(base, model, make_prompt(depth, cpt, "NV%04d-CA" % (seed % 10000), seed * 100, "Request 99. "), 1, "c8s-cached-%d" % seed, effort, timeout).run()
    out_reps = [run_cell(base, model, conc, depth, out_tok, settle_s, tail, effort, timeout, seed, log, cpt, r, min_window_s, cached, want_ids) for r in range(reps)]
    if server_log:
        try:
            lines = read_log_tail(server_log)
            for r in out_reps:
                if r.get("wall_lo"):
                    r["pp_split"] = split_summary(lines, r["wall_lo"], r["wall_hi"])
        except OSError as ex:
            for r in out_reps:
                r["pp_split"] = {"lines": 0, "note": "server log unreadable: %r" % ex}
    for r in out_reps:  # the window must hold decode only: fail the rep otherwise (the trace and /metrics say)
        why = None if r.get("error") else prefill_free_error(r)
        if why:
            r["error"] = why
    good = [r for r in out_reps if not r.get("error")]

    def med(key, sub=None):
        xs = [(r[key] if sub is None else (r[key] or {}).get(sub)) for r in good]
        xs = [x for x in xs if x is not None]
        return round(statistics.median(xs), 3) if xs else None

    return {
        "cell": "c%dd%s-%ssteady" % (conc, "%dk" % (depth // 1024) if depth % 1024 == 0 else str(depth), "cached-" if cached else ""), "conc": conc, "depth": depth, "out_tok": out_tok,
        "chars_per_token": round(cpt, 4), "calibrated_prompt_tokens": pt, "settle_s": settle_s, "tail_tokens": tail,
        "median_sum_tok_s": med("sum_tok_s"), "median_itl_ms_all_p50": med("itl_ms_all", "p50"),
        "median_tokens_per_chunk": med("tokens_per_chunk"),
        "median_mean_acceptance_length": round(statistics.median([r["mtp"]["mean_acceptance_length"] for r in good if r.get("mtp") and r["mtp"].get("mean_acceptance_length")]), 4)
        if any(r.get("mtp") and r["mtp"].get("mean_acceptance_length") for r in good) else None,
        "reps": out_reps, "wall_s": round(time.time() - t_start, 1),
        "error": None if len(good) == len(out_reps) and good else
        next((r["error"] for r in out_reps if r.get("error")), "no rep produced a window"),
    }


def compare_cells(a, b):
    """Stream by stream, rep by rep: do two cells (JSON from ``run``) carry the same output? Streams pair by index (the same prompt
    and cache salt in both arms at the same seed). Reports identical / differing / unpaired counts and the first differing
    (rep, stream) pairs."""
    pairs = diff = unpaired = 0
    first = []
    for ra, rb in zip(a.get("reps", []), b.get("reps", [])):
        ha, hb = ra.get("stream_sha256") or [], rb.get("stream_sha256") or []
        for k in range(max(len(ha), len(hb))):
            if k >= len(ha) or k >= len(hb) or not ha[k] or not hb[k]:
                unpaired += 1
                continue
            pairs += 1
            if ha[k] != hb[k]:
                diff += 1
                if len(first) < 8:
                    first.append({"rep": ra.get("rep"), "stream": k})
    unpaired += abs(len(a.get("reps", [])) - len(b.get("reps", []))) * max(a.get("conc", 0), b.get("conc", 0))
    return {"pairs": pairs, "identical": pairs - diff, "different": diff, "unpaired": unpaired, "first_different": first,
            "same_output": bool(pairs) and diff == 0 and unpaired == 0}


# --------------------------------------------------------------------------- selftest
def _synthetic(conc, start_stagger, step_s, tok_per_step, out_tok):
    """conc streams, stream k's first chunk at k * start_stagger, then one chunk every step_s carrying tok_per_step tokens."""
    streams = []
    for k in range(conc):
        t, cum, ev = 100.0 + k * start_stagger, 0, []
        while cum < out_tok:
            cum = min(out_tok, cum + tok_per_step)
            ev.append((t, cum))
            t += step_s
        streams.append({"events": ev})
    return streams


def selftest():
    s = _synthetic(8, 1.0, 0.05, 2, 400)
    lo_hi = window_bounds(s, 2.0, 16, 400)
    assert lo_hi is not None
    t_lo, t_hi = lo_hi
    assert abs(t_lo - (107.0 + 2.0)) < 1e-9, t_lo  # the last stream starts at 107
    st = window_stats(s, t_lo, t_hi)
    assert st["streams_measured"] == 8 and abs(st["sum_tok_s"] - 8 * 40.0) < 1.0, st
    assert abs(st["tokens_per_chunk"] - 2.0) < 1e-9 and abs(st["itl_ms_all"]["p50"] - 50.0) < 1e-6, st
    # a stream that is still prefilling at t_lo has no chunk inside: None, not a wrong figure
    late = _synthetic(2, 50.0, 0.05, 2, 400)
    assert window_stats(late, 100.0, 105.0)["sum_tok_s"] is None
    line = "INFO 12-18 [x] PP decode trace: t=500.00 steps=11-14 stagger=2 decode_rows=[8,0,8,0] other_rows=[0,0,0,0] tokens=[32,0,32,0] parity_rows=[0,16]"
    f = parse_trace_line(line)
    assert f["steps"] == (11, 14) and f["decode_rows"] == [8, 0, 8, 0] and f["parity_rows"] == [0, 16], f
    assert parse_trace_line("INFO unrelated") is None
    lines = [line.replace("t=500.00", "t=%.2f" % (500 + i)) for i in range(5)]
    sp = split_summary(lines, 500.5, 504.5)
    assert sp["parity_rows"] == [0, 48] and sp["verdict"].startswith("serial") and sp["empty_step_frac"] == 0.5, sp
    bal = [line.replace("[8,0,8,0]", "[4,4,4,4]").replace("[0,16]", "[8,8]").replace("t=500.00", "t=%.2f" % (500 + i)) for i in range(5)]
    assert split_summary(bal, 500.5, 504.5)["verdict"].startswith("balanced")
    p = make_prompt(4096, 4.0, "NV0001-00", 5)
    assert p.startswith("NOTE: session access code NV0001-00.") and p != make_prompt(4096, 4.0, "NV0001-01", 6) and abs(len(p) - 4096 * 4) < 40
    m = mtp_delta({"num_drafts": 1.0}, {"num_drafts": 11.0, "num_accepted_tokens": 14.0, "pos0": 9.0})
    assert m["mean_acceptance_length"] == 2.4
    print("nemochonk_c8_steady selftest ok")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    c = sub.add_parser("compare", help="compare per-stream output hashes of cell JSONs against the first: A1 A2 B1 ...")
    c.add_argument("files", nargs="+")
    r = sub.add_parser("run")
    r.add_argument("--base", default="http://127.0.0.1:8000")
    r.add_argument("--model", required=True)
    r.add_argument("--conc", type=int, default=8)
    r.add_argument("--depth", type=int, default=None,
                   help="prompt tokens (default 4096; 3700 with --cached: the prefix hit lands on the 3584 Mamba boundary, so each "
                        "stream recomputes ~120-150 tokens and all 8 fit one 4096-token chunk)")
    r.add_argument("--token-ids", action="store_true", help="send return_token_ids and hash the ids as well as the text")
    r.add_argument("--out-tok", type=int, default=2048)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--settle", type=float, default=3.0)
    r.add_argument("--tail", type=int, default=64)
    r.add_argument("--effort", default=None)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--seed", type=int, default=1217)
    r.add_argument("--min-window", type=float, default=8.0)
    r.add_argument("--server-log", default=None)
    r.add_argument("--cached", action="store_true", help="streams share one cached prefix: prefills end together (the [8, 0] shape)")
    r.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    if a.cmd == "compare":
        cells = []
        for path in a.files:
            with open(path) as f:
                cells.append(json.load(f))
        out = [{"file": a.files[i], "vs": a.files[0], **compare_cells(cells[0], cells[i])} for i in range(1, len(cells))]
        print(json.dumps(out, indent=1))
        return 0 if out and all(o["same_output"] for o in out) else 1
    if a.depth is None:
        a.depth = 3700 if a.cached else 4096
    res = steady_cell(a.base, a.model, a.conc, a.depth, a.out_tok, a.reps, a.settle, a.tail, a.effort, a.timeout, a.seed,
                      a.server_log, a.min_window, lambda m: print(time.strftime("%H:%M:%S"), m, flush=True), a.cached, a.token_ids)
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 1 if res.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
