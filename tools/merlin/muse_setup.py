# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer 1.5 30B in ``./setup.sh``, ``merlin pull`` and ``merlin verify``.

Setup downloads the Merlin pack at the revision in release/download-sizes.json (``checkpoints.muse-glimmer``) and Meta's
DFlash2 drafter (``drafters.dflash2_muse``) into the folder beside it, hashes every file against models/muse-glimmer/ and
writes the standard verified marker. A complete local copy (``--models-dir``) is hashed and used as it is. While the pack's
``revision`` is still a placeholder only a local copy works. The row is the one ``merlin serve muse-glimmer`` picks (serve_cli.resolve); where the cards have two layouts setup asks.

setup_cli passes itself in (``sc``) so this module needs no import of it. Standard library only."""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Callable

import kv_disk as KD
import launch as L
import muse_rows as M
import nemochonk_setup as NCS
import packcheck
import ple_pack as PP
import preflight as pf
import registry as R

MODEL = "muse-glimmer"
PACK = packcheck.MUSE_PACK_NAME
TITLE = "Muse Glimmer 1.5 30B (Meta; 1 x 32, 2 x 20, 3 x 16 or 4 x 12 GB+)"
LIST_NAME = "checkpoint.sha256"
DRAFTER_LIST_NAME = "dflash2.sha256"
DRAFTER_DIRNAME = "muse-glimmer-1.5-30b-assistant"
DRAFTER_FILES = ("config.json", "model.safetensors")
CONTEXTS = (524288, 262144, 131072)  # offered below the row's own length
IMAGE_NOTE = "Images are scaled to at most 4,096 tokens, about 3.2 megapixels. Video is on by default (one clip per request, at most 16 pictures, no sound)."
LICENCE = ("Muse Glimmer 1.5 and its drafter are Meta's, under Apache-2.0 with Meta's usage policy (USAGE_POLICY.md in "
           "the downloaded folder). Downloading the weights means accepting those terms.")
# Flags that do not apply: DFlash2 is the drafter, there is no PLE table, one server per host
NOT_FLAGS = (("instances", "--instances"), ("ple", "--ple"), ("ple_store", "--ple-store"), ("engram", "--engram"),
             ("reuse_from", "--reuse-from"))


def checksum_list(repo: Path | None = None, name: str = LIST_NAME) -> Path:
    return Path(repo or R.REPO_ROOT) / "models" / MODEL / name


def registry() -> dict[str, Any]:
    return R.load_registry(MODEL)


def served() -> str:
    return registry()["launch"]["served"]


def kv_disk_flags(args: argparse.Namespace) -> list[str]:
    return NCS.kv_disk_flags(args)


def flag_problem(args: argparse.Namespace, kv_disk: bool | list[str] = False) -> str | None:
    if kv_disk:
        return f"{'--kv-disk-cache' if kv_disk is True else ', '.join(kv_disk)}: {KD.REFUSED_MODELS[MODEL]}. Drop it"
    if not (L.MUSE_KV_RAM_CACHE or L.MUSE_KV_RAM_CACHE_ROWS):  # else setup_main refuses on a row without them
        early = [f for k, f in (("swarm", "--swarm"), ("kv_ram_cache_gib", "--kv-ram-cache")) if getattr(args, k, None)]
        if early:
            return f"{', '.join(early)}: {L.MUSE_NOT_YET}. Drop it"
    if getattr(args, "swarm", None) and not (L.MUSE_KV_RAM_CACHE or L.MUSE_SWARM_ROWS):
        return f"--swarm: {L.muse_swarm_not_yet()}. Drop it"
    given = [flag for k, flag in NOT_FLAGS if getattr(args, k, None) not in (None, False)]
    if getattr(args, "no_reuse", False):
        given.append("--no-reuse")
    if getattr(args, "spec", None) not in (None, "dflash2"):
        given.append(f"--spec {args.spec}")
    if not given:
        return None
    ram = "--swarm, " if L.MUSE_KV_RAM_CACHE or L.MUSE_SWARM_ROWS else ""
    ram += "--kv-ram-cache, " if L.MUSE_KV_RAM_CACHE or L.MUSE_KV_RAM_CACHE_ROWS else ""
    return (f"{', '.join(given)}: not for Muse Glimmer. --models-dir, --tp, --context, {ram}--host, --api-key and --port apply")


# -- files ----------------------------------------------------------------------------------------------------------

def drafter_dir(base: str | os.PathLike[str] | None = None, environ: dict[str, str] | None = None) -> Path:
    """DFLASH2_MODEL, else the drafter's folder beside the checkpoint folder, else the one in ~/models."""
    env = os.environ if environ is None else environ
    if env.get("DFLASH2_MODEL"):
        return Path(env["DFLASH2_MODEL"]).expanduser()
    home = Path(env.get("HOME") or os.path.expanduser("~")) / "models" / DRAFTER_DIRNAME
    if not base:
        return home
    beside = Path(os.path.abspath(os.path.expanduser(str(base)))).parent / DRAFTER_DIRNAME
    return home if drafter_missing(beside) and not drafter_missing(home) else beside


def drafter_missing(d: Path) -> list[str]:
    return [f for f in DRAFTER_FILES if not (d / f).is_file()]


def verified(sc: Any, dest: Path, repo: Path) -> bool:
    """A folder this release verified (the standard marker for this list, every file at its recorded size and mtime)."""
    lst = checksum_list(repo)
    if not lst.is_file() or sc.checksum_list_problem(lst):
        return False
    sums, _ = sc.parse_checksums(lst)
    return sc.marker_ok(dest, MODEL, sums, sc.sha256_file(lst))


def folder_conflict(sc: Any, dest: Path) -> str | None:
    """Why ``dest`` cannot be Muse Glimmer's folder: another model's verified checkpoint, or another model's config."""
    m = sc.read_json(dest / L.VERIFIED_MARKER)
    if m and m.get("model") and m["model"] != MODEL:
        return f"holds a verified {m['model']} checkpoint"
    if (dest / PP.OVERLAY_MARKER).is_file():
        return "holds an INT6 overlay (links over another folder), not a checkpoint"
    cfg = sc.read_json(dest / "config.json")
    if cfg and cfg.get("model_type") != "muse_glimmer":
        return f"holds a {cfg.get('model_type') or 'different'} checkpoint"
    return None


def verify(sc: Any, dest: Path, repo: Path, say: Callable[[str], None] = print) -> tuple[bool, list[str], int]:
    """``merlin verify <dir> --checkpoint muse-glimmer``: rehash every listed file and write the marker."""
    conflict = folder_conflict(sc, dest)
    if conflict:
        return False, [f"{dest} {conflict}, not Muse Glimmer"], 0
    lst = checksum_list(repo)
    if not lst.is_file():
        return False, [f"{lst} is missing from this release"], 0
    ok, bad = sc.verify_checkpoint(dest, lst, say=say, model=MODEL, rehash=True)
    if stray := L.muse_drafter_stray(drafter_dir(dest)):
        ok, bad = False, [*bad, stray]
    return ok, bad, len(sc.parse_checksums(lst)[0])


def drafter_entry(table: dict[str, Any]) -> dict[str, Any]:
    e = (table.get("drafters") or {}).get("dflash2_muse")
    if not isinstance(e, dict) or not e.get("repo") or not e.get("revision"):
        raise ValueError("release/download-sizes.json has no pinned drafters.dflash2_muse entry (repo, revision)")
    return e


def entry(table: dict[str, Any]) -> dict[str, Any]:
    """The pack's download: repo, revision ("" while the file has the placeholder), files and bytes."""
    e = (table.get("checkpoints") or {}).get(MODEL)
    if not isinstance(e, dict) or not e.get("repo"):
        raise ValueError(f"release/download-sizes.json has no checkpoints.{MODEL} entry")
    rev = str(e.get("revision") or "")
    return {**e, "revision": rev if re.fullmatch(r"[0-9a-f]{40}", rev) else ""}


def no_download(sc: Any, dest: Path, missing: list[str]) -> str:
    """Why the pack can't be had: nothing to download, and no complete copy in ``dest``."""
    return (f"the download of the Muse Glimmer pack {PACK} is not available yet, and {dest} is not a complete copy of it "
            f"({len(missing)} file(s) missing, first {missing[0]}); give your copy with --models-dir")


def drafter_verified(sc: Any, d: Path, repo: Path) -> bool:
    lst = checksum_list(repo, DRAFTER_LIST_NAME)
    sums, _ = sc.parse_checksums(lst)
    return not drafter_missing(d) and sc.marker_ok(d, MODEL, sums, sc.sha256_file(lst))


def plan_items(sc: Any, dest: Path, repo: Path, table: dict[str, Any], env: dict[str, str]) -> tuple[Any, list[str]]:
    """(download plan of the checkpoint and the drafter, what stops it)."""
    plan, stop = sc.DownloadPlan(), []
    names = set(sc.parse_checksums(checksum_list(repo))[0])
    have, missing, ck = verified(sc, dest, repo), sc.checkpoint_missing(dest, checksum_list(repo)), entry(table)
    fetch = max(1, int(ck.get("bytes") or 0) - NCS.present_bytes(dest, names | {"README.md"})) if missing and ck.get("revision") else 0
    plan.items.append(sc.Download(
        f"checkpoint {MODEL}", f"hub {ck['repo']} --revision {ck['revision']} -> {dest}" if fetch else str(dest), fetch, "models",
        "present and verified" if have else
        f"{'' if fetch else 'your copy, '}every file hashed against models/{MODEL}/{LIST_NAME} ({len(names)} files)"))
    if fetch:
        plan.disk.append(sc.DiskNeed(dest, fetch, "the Muse Glimmer checkpoint"))
    elif missing:
        stop.append(no_download(sc, dest, missing))
    e, d = drafter_entry(table), drafter_dir(dest, env)
    if stray := L.muse_drafter_stray(d):
        stop.append(stray)
    done = drafter_verified(sc, d, repo)
    size = 0 if done or not drafter_missing(d) else max(0, int(e.get("bytes") or 0) - NCS.present_bytes(d))
    plan.items.append(sc.Download("drafter dflash2", f"hub {e['repo']} --revision {e['revision']} -> {d}" if size else str(d),
                                  size, "models", "present and verified" if done else
                                  f"hashed against models/{MODEL}/{DRAFTER_LIST_NAME}"))
    plan.need_checkpoint = not have or not done
    if size:
        plan.disk.append(sc.DiskNeed(d, size, "the DFlash2 drafter"))
    return plan, stop


def pull(sc: Any, repo: Path, dest: Path, table: dict[str, Any], env: dict[str, str], rehash: bool = False,
         say: Callable[[str], None] = print, runner: Callable[..., int] | None = None) -> None:
    """Download (when missing) and verify the pack in ``dest``, then the drafter beside it."""
    runner = runner or sc.sh
    conflict = folder_conflict(sc, dest)
    if conflict:
        raise sc.SetupError(f"{dest} {conflict}. Choose another folder (--models-dir).")
    lst = checksum_list(repo)

    def fetch(e: dict[str, Any], into: Path) -> None:
        hf = sc.hf_tool(repo, env, runner)
        into.mkdir(parents=True, exist_ok=True)
        say(f"  hf download {e['repo']} --revision {e['revision']} -> {into}")
        rc = sc.hf_download(hf, e["repo"], e["revision"], into, env, runner)
        if rc != 0:
            raise sc.SetupError(f"hf download failed (rc {rc}); run again: finished files stay, partial ones start over")

    missing = sc.checkpoint_missing(dest, lst)
    if missing:
        if not entry(table).get("revision"):
            raise sc.SetupError(no_download(sc, dest, missing))
        fetch(entry(table), dest)
    ok, bad = sc.verify_checkpoint(dest, lst, say=say, model=MODEL, rehash=rehash)
    if not ok:
        raise sc.SetupError(f"{dest} is not the pack {PACK} (every file is hashed):\n  " + "\n  ".join(bad)
                            + "\n  delete the listed files and run again")
    e, d = drafter_entry(table), drafter_dir(dest, env)
    if drafter_missing(d):
        fetch(e, d)
    if stray := L.muse_drafter_stray(d):
        raise sc.SetupError(stray)
    ok, bad = sc.verify_checkpoint(d, checksum_list(repo, DRAFTER_LIST_NAME), say=say, model=MODEL, rehash=rehash)
    if not ok:
        raise sc.SetupError(f"drafter verification failed in {d}:\n  " + "\n  ".join(bad)
                            + "\n  delete the listed files and run again (hf download fetches them anew)")
    say(f"setup: checkpoint and drafter verified: {dest} and {d}")


# -- the row ----------------------------------------------------------------------------------------------------------

def _resolve(sc: Any, inv: pf.Inventory, dest: Path, repo: Path, env: dict[str, str], profile: str | None = None,
             tp: int | None = None, context: int | None = None) -> Any:
    extra = ["--max-model-len", str(context)] if context else []
    return sc.S.resolve(MODEL, str(dest), profile, inv, extra, repo, NCS.plan_env(env), tp=tp)


def _profile(pid: str) -> dict[str, Any]:
    return R.get_profile(registry(), pid)


def layout_name(prof: dict[str, Any]) -> str:
    tp, pp = int(prof["layout"]["tp"]), int(prof["layout"].get("pp", 1))
    return f"TP{tp}xPP{pp}" if pp > 1 else f"TP{tp}"


def layout_rows(sc: Any, inv: pf.Inventory, dest: Path, repo: Path, env: dict[str, str], first: str) -> list[dict[str, Any]]:
    """The rows that use as many cards as the picked one and also start on these cards, one per layout; the picked first."""
    picked = _profile(first)
    out, seen = [picked], {layout_name(picked)}
    for p in registry()["profiles"]:
        if p["match"]["cards"] != picked["match"]["cards"] or layout_name(p) in seen:
            continue
        try:
            _resolve(sc, inv, dest, repo, env, profile=p["id"])
        except (sc.S.CliError, L.LaunchError):
            continue
        out.append(p)
        seen.add(layout_name(p))
    return out


def longest_context(prof: dict[str, Any]) -> tuple[int, tuple[Any, ...], int]:
    """(the row's own length, the block arguments, the blocks of its pool)."""
    srv, lay = prof["serve"], prof["layout"]
    how = (int(lay["tp"]), int(lay.get("pp", 1)), True, int(srv["max_num_batched_tokens"]), int(srv.get("spec_k", M.SPEC_K)))
    row = max(M.block_bytes(tuple(lay.get("partition") or (M.LAYERS,)), int(lay["tp"]), True))
    return int(srv["max_model_len"]), how, int(srv["kv_cache_memory"]) // row


def context_lines(prof: dict[str, Any]) -> list[str]:
    native, how, blocks = longest_context(prof)
    lines = []
    for size in (native, *(c for c in CONTEXTS if c < native)):
        fit = blocks * size // M.request_blocks(size, *how) // size
        name = "native" if size == native else str(size)
        lines.append(f"  {name}: {size:,} tokens; the KV pool holds {fit} request(s) of this length (calculated)")
    return lines


def ram_check(have: float | None, what: str, prof: dict[str, Any], cache: int = 0) -> tuple[str, str, str, str] | None:
    tables = M.host_table_bytes(int(prof["layout"]["tp"]), int(prof["layout"].get("pp", 1))) / (1 << 30)
    if have is None:
        return ("WARN", "ram", f"host RAM unknown; Muse Glimmer keeps {tables:.1f} GiB of embedding tables in it", "")
    if have < tables:
        return ("FAIL", "ram", f"{what} {have:.0f} GiB cannot hold Muse Glimmer's {tables:.1f} GiB of embedding tables",
                "add RAM (or raise the container's memory limit)")
    if have < tables + cache:
        return ("FAIL", "ram", f"{what} {have:.0f} GiB cannot hold the {cache} GiB KV RAM cache beside Muse Glimmer's "
                f"{tables:.1f} GiB of embedding tables", "add RAM, or take a smaller cache or no --swarm")
    read = M.HOST_RAM_READ.get((int(prof["layout"]["tp"]), int(prof["layout"].get("pp", 1))))
    if read is not None and have < read + cache:
        return ("WARN", "ram", f"{what} {have:.0f} GiB is probably too little: a running server took {read} GiB on this layout"
                + (f", and the KV RAM cache takes {cache} GiB more" if cache else ""), "")
    return None


# -- setup ----------------------------------------------------------------------------------------------------------

def serve_argv(a: Any, repo: Path, flags: list[str]) -> list[str]:
    import setup_cli as sc

    return [str(repo / "venv" / "bin" / "python"), str(repo / "merlin_cli.py"), "serve", MODEL, str(a.base_dir()), *sc.ui_argv(a), *flags]


def serve_words(a: Any, repo: Path, flags: list[str]) -> list[str]:
    import setup_cli as sc

    return sc.with_key(a, repo, [f"HOST={shlex.quote(str(a.host))}", f"PORT={a.port}", *(shlex.quote(x) for x in serve_argv(a, repo, flags))])


def _ask_port(sc: Any, a: Any, inv: pf.Inventory, ui: Any, args: argparse.Namespace, ask: bool) -> None:
    default = a.port or sc.free_port(int(registry()["launch"]["port"]), a, inv, ui, args)
    if args.port is None and ask:
        p = ui.ask("Port", str(default))
        if not (p.isascii() and p.isdigit() and len(p) <= 5 and 1 <= int(p) <= 65535):
            raise sc.SetupError(f"port {p!r}: 1..65535", 2)
        a.port = int(p)
    a.port = a.port or default


def setup_main(sc: Any, args: argparse.Namespace, a: Any, inv: pf.Inventory, ui: Any, repo: Path,
               table: dict[str, Any], key_path: Path, run: Callable[[list[str]], str | None], env: dict[str, str]) -> int:
    """./setup.sh for Muse Glimmer: the row merlin serve picks for these cards (refused otherwise), the layout and the
    context, host RAM and disk, the engine install, the verified pack and drafter, then ``merlin serve muse-glimmer``."""
    bad = flag_problem(args, kv_disk_flags(args))
    if bad:
        raise sc.SetupError(bad, 2)
    merlin_dir = repo / ".merlin"
    a.model = MODEL
    block = ((sc.read_json(merlin_dir / sc.SETUP_JSON) or {}).get("models") or {}).get(MODEL) or {}
    if args.kv_ram_cache_gib is None and not args.reconfigure and not args.swarm and block.get("muse_kv_ram_cache"):
        args.kv_ram_cache_gib = int(block["muse_kv_ram_cache"])  # a restart keeps the size given at setup; --swarm sizes its own
    first = not ui.yes and (args.reconfigure or not block)  # a saved set is reused, as for every model
    ask = first and ui.every  # else only the download is asked: the rest takes the recommended answer
    if args.models_dir is None and ask:
        a.models_dir = ui.ask("Models folder (an existing verified download is reused)", a.models_dir or sc.default_dir(MODEL))
    a.models_dir = a.models_dir or sc.default_dir(MODEL)
    bad_host = sc.bad_saved_host(sc.read_json(merlin_dir / sc.SETUP_JSON), args)
    with ui.recommended():  # a first setup takes "local" without asking, also over a saved "localhost"
        a = sc._ask_access(a, ui, args, key_path, first or bool(bad_host))
    _ask_port(sc, a, inv, ui, args, ask)
    dest = a.base_dir()
    context = args.context if args.context is not None else block.get("context")
    a.context = None

    ui.gap()
    ui.row("Model", f"{MODEL} - {TITLE}")
    tp = args.tp
    saved_row = block.get("profile") if tp is None and not args.reconfigure else None
    try:
        try:
            plan_s = _resolve(sc, inv, dest, repo, env, profile=saved_row, tp=tp)
        except (sc.S.CliError, L.LaunchError):
            if not saved_row:  # the cards changed: pick again
                raise
            saved_row, plan_s = None, _resolve(sc, inv, dest, repo, env)
    except (sc.S.CliError, L.LaunchError) as e:
        sc.report_problems([sc.Problem("FAIL", "row", str(e).strip() or "no row fits", sc.fits_instead(MODEL, inv))], ui)
        ui.gap()
        ui.say("setup: Muse Glimmer has no row for this hardware; nothing was downloaded.")
        return 3
    prof = _profile(plan_s.profile_id)
    if tp is None and not saved_row and ask:
        rows = layout_rows(sc, inv, dest, repo, env, prof["id"])
        if len(rows) > 1:
            names = [layout_name(p) for p in rows]
            ui.section("Layout", "(Enter = recommended)")
            for i, p in enumerate(rows, 1):
                ui.say(f"  {i}) {layout_name(p)}  {p['id']}" + ("  (recommended)" if i == 1 else ""))
            pick = ui.ask("Layout", names[0], names)
            prof = rows[names.index(pick)]
    if args.kv_ram_cache_gib and not L.muse_kv_ram_cache(prof["id"]):
        raise sc.SetupError(f"--kv-ram-cache: {L.MUSE_NOT_YET}. Drop it", 2)
    gate = L.swarm_gate(prof)
    swarm = args.swarm if args.swarm is not None else bool(block.get("muse_swarm"))
    if args.swarm and not gate:
        why = f"{prof['id']} has no swarm cap" if L.muse_swarm(prof["id"]) else L.muse_swarm_not_yet()
        raise sc.SetupError(f"--swarm: {why}; drop --swarm", 2)
    swarm = bool(swarm and gate) and args.kv_ram_cache_gib != 0
    if gate and ask and args.swarm is None and args.kv_ram_cache_gib != 0:
        need, ranks = int(gate["min_gib_per_rank"]), NCS.ranks(prof)
        ui.section("Swarm", "(experimental)" if L.swarm_tested(prof) else "(experimental, untested)")
        ui.para(f"Up to {gate['max_num_seqs']} sessions at once instead of {prof['serve']['max_num_seqs']}. Needs the KV RAM "
                f"cache at {need * ranks}g of host RAM ({need} GiB per rank over {ranks} ranks).", "  ")
        swarm = ui.ask("Swarm mode? (y/n)", "n", ["y", "n", "yes", "no"]) in ("y", "yes")
    if args.context is None and ask:
        ui.section("Context", "(Enter = native)")
        for line in context_lines(prof):
            ui.say(line)
        value = ui.ask("Context (native, tokens, or binary k/m)", str(context) if context else "native")
        try:
            context = None if value == "native" else L.C.parse_size(value)
        except ValueError as e:
            raise sc.SetupError(str(e), 2) from None
    try:
        plan_s = _resolve(sc, inv, dest, repo, env, profile=prof["id"], context=context)
    except (sc.S.CliError, L.LaunchError) as e:
        raise sc.SetupError(str(e).strip(), 2) from None

    n_ranks = NCS.ranks(prof)
    tier_total = args.kv_ram_cache_gib or 0
    flags = ["--profile", prof["id"]]
    if context:
        flags += ["--context", str(context)]
    if swarm:
        flags.append("--swarm")
    if tier_total:
        flags += ["--kv-ram-cache", f"{tier_total}g"]
    as_tested = all(sc.S._tested_name(prof, g) for g in inv.gpus if g.index in plan_s.cards)
    label = R.label_text(registry(), prof) if as_tested else "untested on these cards"
    ui.row("Row", f"{prof['id']} ({layout_name(prof)}) [{label}]")
    ui.row("Folder", str(dest))
    ui.row("Access", f"{a.host}:{a.port}" + (" (API key in .merlin/api-key)" if a.api_key else ""))
    if ui.brief and first:
        ui.say("  " + sc.BRIEF_HINT)

    have_ram, what = sc.ram_budget(inv)
    problems: list[Any] = []
    cache = tier_total or (int(gate["min_gib_per_rank"]) * n_ranks if swarm else 0)
    check = ram_check(have_ram, what, prof, cache)
    if check:
        problems.append(sc.Problem(*check))
    if swarm and tier_total and tier_total // n_ranks < int(gate["min_gib_per_rank"]):
        need = int(gate["min_gib_per_rank"]) * n_ranks
        problems.append(sc.Problem("FAIL", "kv-ram-cache", f"--swarm needs the KV RAM cache at {need}g or more, not "
                                   f"{tier_total}g", f"--kv-ram-cache {need}g, or leave it out"))
    if tier_total and tier_total // n_ranks < R.restore_unit_min_gib_per_rank(MODEL, prof, n_ranks):
        problems.append(sc.Problem("FAIL", "kv-ram-cache", f"--kv-ram-cache {tier_total}g is too small for one session on "
                                   f"the {n_ranks} cards of {prof['id']}", "a larger --kv-ram-cache, or 0 (off)"))
    plan, stop = plan_items(sc, dest, repo, table, env)
    conflict = folder_conflict(sc, dest)
    if conflict:
        problems.append(sc.Problem("FAIL", "folder", f"{dest} {conflict}", "choose another folder (--models-dir)"))
    else:
        problems += [sc.Problem("FAIL", "folder", s, "") for s in stop]
    commit = sc.head_commit(repo, run)
    sc.engine_items(plan, a, repo, sc.read_json(merlin_dir / sc.STATE_JSON), commit, table)
    dirty = sc.git_problem(repo, run, env) if plan.need_install else None
    if dirty:
        problems.append(dirty)
    problems += sc.disk_problems(plan, sc.disk_free_for(inv))
    failed = sc.report_problems(problems, ui)
    ui.gap()
    ui.say(sc.render_plan(plan, args.dry_run, ui.color, ui.width).rstrip("\n"))
    run_env = sc.compiler_env(a, dict(env))
    run_env.update(HOST=a.host, PORT=str(a.port), MERLIN_HOME=str(repo))
    if a.api_key:
        run_env["VLLM_API_KEY"] = a.api_key
    run_env.pop(L.FN_KV_HOST_TIER, None)  # the size comes from --kv-ram-cache, never a stale export
    sc.prebuild_row(ui, args, repo, run_env, inv, [plan_s])
    ui.section("Serve", f"(merlin serve {MODEL})")
    for line in sc.shell_wrap(serve_words(a, repo, flags), ui.width):
        ui.say(line)
    ui.gap()
    for n in [n.removeprefix("note: ") for n in plan_s.notes] + [IMAGE_NOTE]:
        ui.note("NOTE", n)
    if failed:
        ui.gap()
        ui.say("setup: fix the FAIL lines above and run ./setup.sh again; nothing was downloaded.")
        return 1
    ui.gap()
    ui.para(f"Licence: {LICENCE}", "", " " * 9)
    if args.dry_run:
        ui.gap()
        ui.say("Dry run: nothing downloaded, nothing installed, nothing written, nothing started.")
        return 0
    if first and plan.pending() and ui.ask(sc.proceed_question(plan), "y",
                                         ["y", "n", "yes", "no"]) in ("n", "no"):
        ui.say("setup: stopped; nothing downloaded and nothing saved.")
        return 1
    with contextlib.ExitStack() as locks:
        if plan.need_install:
            locks.enter_context(sc.install_lock(merlin_dir))
            locks.enter_context(sc.servers_locked_out(merlin_dir))
            moved = sc.source_moved(repo, run, env, commit)
            if moved:
                raise sc.SetupError(f"{moved}; nothing was installed. Run ./setup.sh again.", 1)
        if a.api_key and (not L.is_loopback(a.host) or args.api_key):
            sc.write_private(key_path, a.api_key + "\n", 0o600)
        saved = sc.read_json(merlin_dir / sc.SETUP_JSON)
        if not sc.bad_saved_host(saved, args):
            a.context = context
            written = sc.save_answers(merlin_dir / sc.SETUP_JSON, saved, a)
            written["models"][MODEL].update(profile=prof["id"], muse_swarm=swarm, muse_kv_ram_cache=tier_total,
                                            **({"context": context} if context else {}))
            sc.write_json(merlin_dir / sc.SETUP_JSON, written, 0o600)
        env["PATH"] = f"{merlin_dir / 'bin'}:{env.get('PATH', '')}"
        if plan.need_install:
            sc.install_engine(repo, a, env)
            record = sc.install_state(repo, a.from_source, commit)
            sc.write_json(merlin_dir / sc.STATE_JSON, {**record, "installed_at": int(time.time())})
        else:
            ui.gap()
            ui.para("Engine: venv is current (wheel + lock + commit unchanged since the last install); nothing to install.")
    prebuild = sc.start_prebuild(args, repo, run_env, inv, [plan_s], ui)
    try:
        ui.section("Checkpoint", str(dest))
        pull(sc, repo, dest, table, env, rehash=args.rehash, say=ui.say)
        if args.no_start:
            sc.FP.finish(prebuild, ui.say)
        else:
            sc.FP.handoff(prebuild, ui.say)
    except BaseException:
        sc.FP.stop(prebuild)
        raise
    if args.no_start:
        ui.gap()
        ui.say("Done. Start it with:")
        for line in sc.shell_wrap(serve_words(a, repo, flags), ui.width):
            ui.say(line)
        return 0
    sc.print_endpoint(a, ui, key_path)
    sys.stdout.flush()
    argv = serve_argv(a, repo, flags)
    os.execvpe(argv[0], argv, run_env)
    return 0  # pragma: no cover


def pull_main(sc: Any, args: argparse.Namespace, a: Any, repo: Path, table: dict[str, Any], ui: Any) -> int:
    """``merlin pull muse-glimmer --models-dir D [--rehash] [--dry-run]``: the pack and the drafter, downloaded and verified."""
    bad = flag_problem(args, kv_disk_flags(args))
    if bad:
        raise sc.SetupError(bad, 2)
    a.model = MODEL
    a.models_dir = a.models_dir or sc.default_dir(MODEL)
    dest = a.base_dir()
    ui.say(ui.style(f"Merlin {sc.release_version(repo)} pull") + f": {MODEL} -> {dest}")
    plan, stop = plan_items(sc, dest, repo, table, dict(os.environ))
    conflict = folder_conflict(sc, dest)
    problems = [sc.Problem("FAIL", "folder", f"{dest} {conflict}" if conflict else s, "") for s in ([conflict] if conflict else stop)]
    failed = sc.report_problems(problems + sc.disk_problems(plan), ui)
    ui.gap()
    ui.say(sc.render_plan(plan, args.dry_run, ui.color, ui.width).rstrip("\n"))
    if failed:
        return 1
    ui.gap()
    ui.para(f"Licence: {LICENCE}", "", " " * 9)
    if args.dry_run:
        ui.gap()
        ui.say("Dry run: nothing downloaded.")
        return 0
    env = dict(os.environ)
    env["PATH"] = f"{repo / '.merlin' / 'bin'}:{env.get('PATH', '')}"
    pull(sc, repo, dest, table, env, rehash=args.rehash, say=ui.say)
    ui.gap()
    ui.say("Done.")
    return 0
