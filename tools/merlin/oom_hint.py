# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Capacity summary and the next qualified lower rung after a confirmed out-of-memory failure.

Print-only. ``merlin serve`` never retries, never restarts and never edits a pin: on a failed launch whose server log
shows a CUDA / torch out-of-memory error, it prints what the failed row asked for and, when the registry holds one,
the next TESTED row on the same hardware class with a lower per-card KV pin. The rung is read from the registry
rows, never computed: no row, no hint. The pin compared is the one of the mode the failed start ran (the drafter,
``SPEC``, and ``--swarm``), not always the MTP pin: a Qwen4 row serves DFlash2 by default and keeps its DFlash2 pin
in its own geometry block. Standard library only.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable

TAIL_BYTES = 512 * 1024  # the last part of the log is where an OOM that ended a start shows

# What a confirmed OOM looks like in a server log. vLLM's own INFO line "If OOM'ed ..." and the profiler's
# "out of memory" prose in notes do not match: only an error class or the CUDA runtime's message does.
_OOM_RE = re.compile(
    r"(?:torch(?:\.cuda)?\.)?OutOfMemoryError"
    r"|CUDA out of memory"
    r"|CUDA error: out of memory"
    r"|cudaErrorMemoryAllocation"
)

GRAPH_ESTIMATE_ENV = "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"


def read_tail(path: str | os.PathLike[str], start: int = 0, limit: int = TAIL_BYTES) -> str:
    """The text appended to ``path`` after byte ``start`` (at most the last ``limit`` bytes); '' when unreadable."""
    try:
        with open(path, "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size <= start:
                return ""
            fh.seek(max(start, size - limit))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def confirmed_oom(text: str) -> str | None:
    """The last log line carrying an out-of-memory error (trimmed), or None when the log shows none."""
    hit = None
    for line in text.splitlines():
        if _OOM_RE.search(line):
            hit = line.strip()
    return hit[:200] if hit else None


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def run_mode(profile: dict[str, Any], env: dict[str, str]) -> tuple[str, bool]:
    """(drafter, swarm) of the failed start: the exported ``SPEC``, else the row's ``serve.default_spec`` (DFlash2 on
    every Qwen4-35B-A3B row), else MTP; ``SWARM=1`` is ``--swarm``."""
    spec = (env.get("SPEC") or "").strip() or ((profile.get("serve") or {}).get("default_spec") or "mtp")
    return spec, (env.get("SWARM") or "").strip() == "1"


def geometry(profile: dict[str, Any], spec: str = "mtp", swarm: bool = False, strict: bool = False) -> dict[str, Any] | None:
    """The KV sizing a row records for one mode: ``pin`` (bytes per card), ``status`` (the qualification of that mode),
    and the blocks / pool / fits / seats when the registry has them. DFlash2 reads ``serve.qwen4_dflash2`` (or
    ``serve.dflash2``), ``--swarm`` the swarm block of the mode; any other drafter reads the row's own pin. With
    ``strict`` a row that has no block for the mode returns None (it cannot serve that mode); without it the row's own
    pin stands in, as for a failed row that the launcher already accepted."""
    srv = profile.get("serve") or {}
    cap = profile.get("capacity") or {}
    geo = (srv.get("qwen4_dflash2") or srv.get("dflash2")) if spec == "dflash2" else None
    if isinstance(geo, dict):
        g: dict[str, Any] = {
            "pin": _int(geo.get("kv_cache_memory")), "status": geo.get("status"), "kv_blocks": geo.get("kv_blocks"),
            "pool_tokens": geo.get("pool_tokens"), "fit_262k": geo.get("fit_262k"),
            "max_num_seqs": geo.get("max_num_seqs") or srv.get("max_num_seqs"),
        }
        if swarm:
            sw = geo.get("swarm")
            if not isinstance(sw, dict):
                return None if strict else g
            g = {"pin": _int(sw.get("kv_cache_memory")), "status": sw.get("status"),
                 "max_num_seqs": (srv.get("kv_tier_seqs") or {}).get("max_num_seqs")}
        return g
    if strict and spec == "dflash2":
        return None
    g = {
        "pin": _int(srv.get("kv_cache_memory")), "status": profile.get("status"), "kv_blocks": cap.get("kv_blocks"),
        "pool_tokens": cap.get("pool_tokens"), "fit_131k": cap.get("fit_131k"), "fit_262k": cap.get("fit_262k"),
        "fit_1m": cap.get("fit_1m"), "max_num_seqs": srv.get("max_num_seqs"),
    }
    if swarm:
        gate = srv.get("kv_tier_seqs")
        if not isinstance(gate, dict) or not _int(gate.get("kv_cache_memory")):
            return None if strict else g
        g = {"pin": _int(gate.get("kv_cache_memory")), "status": gate.get("status"), "max_num_seqs": gate.get("max_num_seqs")}
    return g


def _pin(profile: dict[str, Any], spec: str = "mtp", swarm: bool = False) -> int | None:
    g = geometry(profile, spec, swarm)
    return g["pin"] if g else None


def asked_pin(profile: dict[str, Any], env: dict[str, str]) -> int | None:
    """Bytes per card the failed start asked for: ``KV_BYTES`` when the launch carried one (the caller's, or the one
    preflight lowered for these cards), else the row's pin for the mode that ran."""
    kv = (env.get("KV_BYTES") or "").strip()
    if kv:
        return _int(int(kv)) if kv.isdigit() else None  # "auto" has no number to compare
    spec, swarm = run_mode(profile, env)
    return _pin(profile, spec, swarm)


def _p2p_compatible(cand: str | None, failed: str | None, actual: str | None = None) -> bool:
    """Whether ``cand`` (a row's P2P class) can serve where ``failed`` ran. A row qualified for any P2P mode serves
    anywhere. A row that is P2P-on or P2P-off only needs the same class as the failed row; when the failed row is
    itself unrestricted ("any"), the candidate must match what the cards actually have (``actual``, "on" / "off"), and
    when that is unknown only an unrestricted candidate qualifies."""
    if cand == "any":
        return True
    if failed == "any":
        return actual in ("on", "off") and cand == actual
    return cand == failed


def lower_rungs(profile: dict[str, Any], profiles: list[dict[str, Any]], env: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Registry rows that are a lower memory rung of ``profile`` for the mode it ran, highest pin first.

    A rung is a row of the same checkpoint with status ``tested`` (never untested / testing / provisional) whose block for
    the same mode (DFlash2 geometry, swarm block) is also tested, the same GPU architecture, VRAM class and card count,
    a P2P class that works on the actual cards, and a whole-byte KV pin for that mode below what the failed start asked
    for. A failed row without a numeric pin (an auto-sized row) has no rung: there is nothing to compare."""
    env = env or {}
    spec, swarm = run_mode(profile, env)
    pin = asked_pin(profile, env)
    if pin is None:
        return []
    m = profile.get("match") or {}
    actual_p2p = (env.get("P2P") or "").strip() or None
    out = []
    for p in profiles:
        if p.get("id") == profile.get("id") or p.get("status") != "tested":
            continue
        if p.get("checkpoint") != profile.get("checkpoint"):
            continue
        pm = p.get("match") or {}
        if (pm.get("arch") != m.get("arch") or pm.get("vram_gib") != m.get("vram_gib")
                or pm.get("cards") != m.get("cards") or not _p2p_compatible(pm.get("p2p"), m.get("p2p"), actual_p2p)):
            continue
        g = geometry(p, spec, swarm, strict=True)
        if g is None or g["pin"] is None or g.get("status") != "tested" or g["pin"] >= pin:
            continue
        out.append((g["pin"], p))
    return [p for _q, p in sorted(out, key=lambda t: -t[0])]


def _gib(n: int | float) -> str:
    return f"{n / (1 << 30):.2f} GiB"


def _layout_text(profile: dict[str, Any]) -> str:
    lay = profile.get("layout") or {}
    if not lay:
        return "layout not recorded"
    return "TP%s x PP%s%s" % (lay.get("tp", "?"), lay.get("pp", "?"), " + EP" if lay.get("ep") else "")


def _mode_text(spec: str, swarm: bool) -> str:
    return f"drafter {spec}" + (", --swarm" if swarm else "")


def summary_lines(
    profile: dict[str, Any],
    cards: list[int],
    env: dict[str, str],
    mem_available_mib: int | None,
    evidence: str,
) -> list[str]:
    """The capacity summary of the failed start: what the row asked for, from the registry row's block for the mode it ran."""
    spec, swarm = run_mode(profile, env)
    g = geometry(profile, spec, swarm) or {}
    lines = [f"merlin: out of memory confirmed in the server log ({evidence})"]
    pin = asked_pin(profile, env)
    lines.append(
        f"merlin:   row {profile.get('id')} [{profile.get('status')}], {_layout_text(profile)} on GPUs "
        f"{','.join(map(str, cards)) or '?'}, {_mode_text(spec, swarm)}"
    )
    kv = f"KV pin {pin:,} B ({_gib(pin)}) per card" if pin else "KV pool auto-sized (no registry pin)"
    if pin and g.get("pin") and pin != g["pin"]:
        # a KV_BYTES override or the pin preflight lowered for these cards: the registry's blocks and pool are not this pin's
        kv += f" (the row's registry pin for this mode: {g['pin']:,} B)"
    else:
        if g.get("kv_blocks"):
            kv += f", {g['kv_blocks']} whole blocks"
        if g.get("pool_tokens"):
            kv += f", engine pool {g['pool_tokens']:,} tokens"
    lines.append(f"merlin:   {kv}")
    fits = [f"{g[k]} x {lab}" for k, lab in (("fit_131k", "131K"), ("fit_262k", "262K"), ("fit_1m", "1M")) if g.get(k)]
    seats = g.get("max_num_seqs")
    ctx = (profile.get("serve") or {}).get("max_model_len")
    row = ", ".join(x for x in (
        f"{seats} seats" if seats else "", f"max model len {ctx:,}" if ctx else "",
        ("fits " + " / ".join(fits)) if fits and not (pin and g.get("pin") and pin != g["pin"]) else "") if x)
    if row:
        lines.append(f"merlin:   {row}")
    est = env.get(GRAPH_ESTIMATE_ENV)
    if est is not None:
        lines.append(f"merlin:   CUDA-graph memory estimate: {'off' if est == '0' else 'on'} ({GRAPH_ESTIMATE_ENV}={est})")
    if mem_available_mib is not None:
        lines.append(f"merlin:   host RAM available now: {mem_available_mib / 1024:.1f} GiB")
    return lines


def hint_lines(
    profile: dict[str, Any],
    profiles: list[dict[str, Any]],
    cmd_for: Callable[[str], str],
    env: dict[str, str] | None = None,
) -> list[str]:
    """The next qualified lower rung, or the plain statement that the registry has none. Nothing is started."""
    env = env or {}
    rungs = lower_rungs(profile, profiles, env)
    spec, swarm = run_mode(profile, env)
    pin = asked_pin(profile, env)
    if not rungs:
        return ["merlin: no tested lower memory rung for this row and hardware class in the registry; nothing suggested"]
    r = rungs[0]
    g = geometry(r, spec, swarm, strict=True) or {}
    rp = g.get("pin")
    seats = g.get("max_num_seqs")
    return [
        f"merlin: next qualified lower rung: {r['id']} [tested], KV pin {_gib(rp)} per card"
        + (f" (this row: {_gib(pin)})" if pin else "") + (f", {seats} seats" if seats else "") + f", {_mode_text(spec, swarm)}",
        f"merlin:   try: {cmd_for(r['id'])}",
    ]


def report_lines(
    profile: dict[str, Any],
    profiles: list[dict[str, Any]],
    cards: list[int],
    env: dict[str, str],
    log_text: str,
    mem_available_mib: int | None,
    cmd_for: Callable[[str], str],
) -> list[str]:
    """Everything printed after a failed start, or [] when the log does not confirm an out-of-memory error."""
    evidence = confirmed_oom(log_text)
    if evidence is None:
        return []
    return [
        *summary_lines(profile, cards, env, mem_available_mib, evidence),
        *hint_lines(profile, profiles, cmd_for, env),
        "merlin: nothing was retried or restarted; run the suggested command yourself if you want that rung",
    ]


def stdio_log(fds: tuple[int, ...] = (2, 1)) -> tuple[Path, int] | None:
    """The regular file this process's stderr (else stdout) is redirected to, with its size now, or None.

    Only a file can be read back to confirm an out-of-memory error without changing the child's stdio; a terminal
    or a pipe cannot (the error is on screen, no hint is printed for it)."""
    import stat
    for fd in fds:
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                continue
            # the /proc link reopens the file even when it was unlinked (a test harness's capture file, a rotated log)
            if not os.path.exists(f"/proc/self/fd/{fd}"):
                continue
            return Path(f"/proc/self/fd/{fd}"), os.fstat(fd).st_size
        except OSError:
            continue
    return None
