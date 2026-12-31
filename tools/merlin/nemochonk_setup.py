# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk Nano 95B-A7B in ``./setup.sh``, ``merlin pull`` and ``merlin verify``.

NemoChonk is Mistral AI's checkpoint, not a Merlin pack: setup downloads the Mistral-format
folder of ``mistralai/NemoChonk-Nano-95B-A7B-Preview`` at the pinned revision (release/download-sizes.json
``checkpoints.nemochonk``) with the ``hf`` tool and the per-folder download lock every model uses, hashes
every file against models/nemochonk/checkpoint.sha256 and writes the standard verified marker
(setup_cli.verify_checkpoint). The row is the one ``merlin serve nemochonk`` picks (serve_cli.resolve);
the host-RAM need is the lane's own (nemochonk_lane.host_ram_need_gib). The server is ``merlin serve
nemochonk <folder>``. The model and its answers are saved in .merlin/setup.json as for every model, so a bare ./setup.sh serves it again.

setup_cli passes itself in (``sc``) so this module needs no import of it. Standard library only."""

from __future__ import annotations

import argparse
import contextlib
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Callable

import launch as L
import nemochonk_lane as NC
import ple_pack as PP
import preflight as pf
import registry as R

MODEL = NC.MODEL  # "nemochonk": the checkpoint name and the registry key are one
TITLE = "NemoChonk Nano 95B-A7B (Mistral AI; 4 x 24 GB)"
LIST_NAME = "checkpoint.sha256"
LICENCE_URL = ("https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/"
               "734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md")
LICENCE = ("NemoChonk's weights are Mistral AI's, under the Mistral 5 Ecosystem Open-Weight License (a modified MIT "
           "licence, not Apache-2.0): a Model-as-a-Service business, or a licensee with more than USD 1 billion revenue "
           "in 12 months, needs a separate commercial licence from Mistral. Read it first: " + LICENCE_URL
           + " (also LICENSE.md in the downloaded folder). Downloading the weights means accepting those terms.")
# Flags that do not apply: the row is the one merlin serve picks for these cards, served as its profile has it
NOT_FLAGS = (("tp", "--tp"), ("instances", "--instances"), ("ple", "--ple"), ("ple_store", "--ple-store"),
             ("spec", "--spec"), ("context", "--context"), ("engram", "--engram"),
             ("reuse_from", "--reuse-from"))


def checksum_list(repo: Path | None = None) -> Path:
    return Path(repo or R.REPO_ROOT) / "models" / MODEL / LIST_NAME


def registry() -> dict[str, Any]:
    return R.load_registry(MODEL)


def served() -> str:
    return registry()["launch"]["served"]


def entry(table: dict[str, Any]) -> dict[str, Any]:
    """release/download-sizes.json ``checkpoints.nemochonk``."""
    e = (table.get("checkpoints") or {}).get(MODEL)
    if not isinstance(e, dict) or not e.get("repo") or not e.get("revision"):
        raise ValueError(f"release/download-sizes.json has no pinned {MODEL} entry (repo, revision)")
    return e


def source(sc: Any, table: dict[str, Any], repo: Path) -> tuple[str, str]:
    """(Hub repository, revision): the table's pin, which the checksum list's header must name too."""
    e = entry(table)
    lst = checksum_list(repo)
    problem = sc.checksum_list_problem(lst) if lst.is_file() else f"{lst} is missing from this release"
    if problem:
        raise sc.SetupError(f"{MODEL} cannot be verified: {problem}", 1)
    _, rev = sc.parse_checksums(lst)
    if rev != e["revision"]:
        raise sc.SetupError(f"models/{MODEL}/{LIST_NAME} names revision {str(rev)[:10]} but release/download-sizes.json "
                            f"pins {e['revision'][:10]}: the list and the pin disagree", 1)
    return e["repo"], e["revision"]


def kv_disk_flags(args: argparse.Namespace) -> list[str]:
    """The ``--kv-disk-*`` flags this run gave, spelled as given (each one, not just --kv-disk-cache)."""
    out = []
    for attr in ("kv_disk_cache", "kv_disk_dir", "kv_disk_persist", "kv_disk_mode", "kv_disk_write_budget",
                 "kv_disk_write_rate_max", "kv_disk_cache_prune", "kv_disk_probe", "kv_disk_assume_nvme"):
        if getattr(args, attr, None) not in (None, False):
            out.append("--" + attr.replace("_", "-"))
    return out


def flag_problem(args: argparse.Namespace, kv_disk: bool | list[str] = False) -> str | None:
    """``kv_disk``: the --kv-disk-* flags given (a list, as kv_disk_flags makes it); True names --kv-disk-cache."""
    given = [flag for k, flag in NOT_FLAGS if getattr(args, k, None) not in (None, False)]
    if getattr(args, "no_reuse", False):
        given.append("--no-reuse")
    if kv_disk:
        given += ["--kv-disk-cache"] if kv_disk is True else list(kv_disk)
    if not given:
        return None
    return (f"{', '.join(given)}: not for {MODEL}, whose row is the one `merlin serve {MODEL}` picks for these cards "
            "and is served as its profile has it; --models-dir, --host, --api-key, --port and --kv-ram-cache "
            f"(experimental, {NC.KV_TIER_ROW} only) apply")


def verified(sc: Any, dest: Path, repo: Path) -> bool:
    """A folder this release verified (the standard marker for this list, every file at its recorded size and mtime)."""
    lst = checksum_list(repo)
    if not lst.is_file() or sc.checksum_list_problem(lst):
        return False
    sums, _ = sc.parse_checksums(lst)
    return sc.marker_ok(dest, MODEL, sums, sc.sha256_file(lst))


def folder_conflict(sc: Any, dest: Path) -> str | None:
    """Why ``dest`` must not receive NemoChonk: another model's verified checkpoint, an INT6 overlay, or a
    Hugging Face-format checkpoint (config.json: NemoChonk's folder is Mistral-format, params.json + tekken.json)."""
    m = sc.read_json(dest / L.VERIFIED_MARKER)
    if m and m.get("model") and m["model"] != MODEL:
        return f"holds a verified {m['model']} checkpoint"
    if (dest / PP.OVERLAY_MARKER).is_file():
        return "holds an INT6 overlay (links over another folder), not a checkpoint"
    if (dest / "config.json").is_file():
        return ("holds a checkpoint with a config.json, which NemoChonk's Mistral-format folder (params.json + "
                "tekken.json) has none of")
    return None


def present_bytes(dest: Path, names: set[str] | None = None) -> int:
    """Bytes of finished checkpoint files already in ``dest`` (``names``: the files to count; the hf cache and the
    marker are never counted), for the disk check and the plan."""
    if not dest.is_dir():
        return 0
    total = 0
    for p in dest.iterdir():
        try:
            if p.is_file() and p.name != L.VERIFIED_MARKER and (names is None or p.name in names):
                total += p.stat().st_size
        except OSError:
            pass
    return total


def remaining_bytes(sc: Any, dest: Path, table: dict[str, Any], repo: Path) -> int:
    if verified(sc, dest, repo):
        return 0
    names = set(sc.parse_checksums(checksum_list(repo))[0]) | {"README.md", ".gitattributes"}
    return max(0, int(entry(table).get("bytes") or 0) - present_bytes(dest, names))


def ranks(profile: dict[str, Any]) -> int:
    lay = profile["layout"]
    return int(lay["tp"]) * int(lay.get("pp", 1))


def plan_env(env: dict[str, str]) -> dict[str, str]:
    """The environment the row is resolved in: the KV RAM cache off (the RAM check counts it), as setup does for every
    model."""
    out = dict(env)
    for k in (L.FN_KV_HOST_TIER, *L.FN_KV_HOST_TIER_NEEDS_ON):
        out.pop(k, None)
    return out


def select_row(sc: Any, inv: pf.Inventory, dest: Path, repo: Path, env: dict[str, str]) -> tuple[Any, dict[str, Any] | None, str]:
    """(serve plan, profile, why): the row ``merlin serve nemochonk`` picks for these cards, or (None, None, its refusal)."""
    S = sc.S
    try:
        plan = S.resolve(MODEL, str(dest), None, inv, [], repo, plan_env(env))
    except (S.CliError, L.LaunchError) as e:
        why = str(e).strip() or "no row fits"
        return None, None, (f"{why}\n  NemoChonk's rows need 3, 4 or 8 cards of 24 or 48 GB (tested: the four-card "
                            "TP2 x PP2 + EP row on RTX 3090 with P2P on or off; every other row is untested)")
    reg = registry()
    prof = next(p for p in reg["profiles"] if p["id"] == plan.profile_id)
    gpus = inv.gpus
    head = f"{len(gpus)} x {gpus[0].name}" if gpus else "no GPU"
    why = f"{head}: {prof['id']} [{R.label_text(reg, prof)}]"
    if prof.get("status") == "untested":
        why += " - untested on hardware (its KV pin is a calculated one)"
    return plan, prof, why


def ram_check(have: float | None, what: str, prof: dict[str, Any], tier_per_rank: int) -> tuple[str, str, str, str] | None:
    need = NC.host_ram_need_gib(prof, tier_per_rank)
    parts = NC.host_ram_text(prof, tier_per_rank) if tier_per_rank else (
        f"the measured engine footprint {NC.ENGINE_PROCS_GIB:g} GiB on {NC.PP2TP2_ROW}" if NC.ENGINE_PROCS_GIB is not None
        else f"{int(prof['layout']['pp']) * NC.HOST_EMBED_GIB_PER_STAGE:g} GiB of pinned host embedding shards")
    if have is None:
        return ("WARN", "ram", f"host RAM unknown; NemoChonk needs ~{need:.1f} GiB available ({parts})", "")
    if have < need:
        fix = "add RAM (or raise the container's memory limit)"
        if tier_per_rank:
            fix = "--kv-ram-cache 0 (the KV RAM cache off), or " + fix
        return ("FAIL", "ram", f"{what} {have:.0f} GiB is below the ~{need:.1f} GiB NemoChonk needs ({parts}): the load "
                "would be OOM-killed", fix)
    if prof["id"] != NC.PP2TP2_ROW:
        return ("WARN", "ram", f"{what} {have:.0f} GiB holds the ~{need:.1f} GiB measured on {NC.PP2TP2_ROW}; "
                f"{prof['id']}'s need is unmeasured", "")
    return None


def tier_check(prof: dict[str, Any], tier_total: int, n_ranks: int) -> tuple[str, str, str, str] | None:
    if not tier_total:
        return None
    if prof["id"] != NC.KV_TIER_ROW:
        return ("FAIL", "kv-ram-cache", f"--kv-ram-cache {tier_total}g: the NemoChonk KV RAM cache runs on {NC.KV_TIER_ROW} "
                f"only, and these cards get {prof['id']}", "--kv-ram-cache 0 (off, the default)")
    if tier_total // n_ranks < 1:
        return ("FAIL", "kv-ram-cache", f"--kv-ram-cache {tier_total}g is under 1 GiB per rank over the {n_ranks} ranks "
                f"of {prof['id']}", "a larger --kv-ram-cache, or 0 (off)")
    return None


def serve_argv(a: Any, repo: Path, tier_total: int) -> list[str]:
    import setup_cli as sc

    argv = [str(repo / "venv" / "bin" / "python"), str(repo / "merlin_cli.py"), "serve", MODEL, str(a.base_dir()), *sc.ui_argv(a)]
    if tier_total:
        argv += ["--kv-ram-cache", f"{tier_total}g"]
    if getattr(a, "swarm", False):
        argv.append("--swarm")
    return argv


def serve_words(a: Any, repo: Path, tier_total: int) -> list[str]:
    """The serve command's shell words (environment first; the key is read from its file, never printed)."""
    import setup_cli as sc

    return sc.with_key(a, repo, [f"HOST={shlex.quote(str(a.host))}", f"PORT={a.port}", *(shlex.quote(x) for x in serve_argv(a, repo, tier_total))])


def serve_environ(sc: Any, a: Any, repo: Path, env: dict[str, str]) -> dict[str, str]:
    out = sc.compiler_env(a, dict(env))
    out["HOST"] = a.host
    out["PORT"] = str(a.port)
    if a.api_key:
        out["VLLM_API_KEY"] = a.api_key
    out.pop(L.FN_KV_HOST_TIER, None)  # the size comes from --kv-ram-cache, never a stale export
    out["MERLIN_HOME"] = str(repo)
    return out


def checkpoint_item(sc: Any, dest: Path, table: dict[str, Any], repo: Path, is_verified: bool) -> Any:
    hf_repo, rev = source(sc, table, repo)
    lst = checksum_list(repo)
    note = f"every file hashed against models/{MODEL}/{LIST_NAME} ({len(sc.parse_checksums(lst)[0])} files)"
    if is_verified:
        return sc.Download(f"checkpoint {MODEL}", str(dest), 0, "models", "present and verified")
    return sc.Download(f"checkpoint {MODEL}", f"hub {hf_repo} --revision {rev} -> {dest}",
                       remaining_bytes(sc, dest, table, repo), "models", note)


def pull(sc: Any, repo: Path, dest: Path, table: dict[str, Any], env: dict[str, str], rehash: bool = False,
         say: Callable[[str], None] = print, runner: Callable[..., int] | None = None) -> None:
    """Download (when not verified) and verify ``dest``: ``hf download <repo> --revision <pin>`` under the folder's
    download lock (finished files stay; an interrupted run continues with the rest), then every listed file hashed
    against models/nemochonk/checkpoint.sha256 and the verified marker written."""
    runner = runner or sc.sh
    conflict = folder_conflict(sc, dest)
    if conflict:
        raise sc.SetupError(f"{dest} {conflict}; nothing downloaded there. Choose another folder (--models-dir) or remove it.")
    hf_repo, rev = source(sc, table, repo)
    lst = checksum_list(repo)
    sums, _ = sc.parse_checksums(lst)
    if sc.checkpoint_missing(dest, lst):  # files present: hashed below (a verified, unchanged folder is not rehashed)
        hf = sc.hf_tool(repo, env, runner)
        dest.mkdir(parents=True, exist_ok=True)
        say(f"  hf download {hf_repo} --revision {rev} -> {dest}")
        rc = sc.hf_download(hf, hf_repo, rev, dest, env, runner)
        if rc != 0:
            raise sc.SetupError(f"hf download failed (rc {rc}); run again: finished files stay, partial ones start over")
    ok, bad = sc.verify_checkpoint(dest, lst, say=say, model=MODEL, rehash=rehash)
    if not ok:
        raise sc.SetupError(f"checkpoint verification failed in {dest}:\n  " + "\n  ".join(bad)
                            + "\n  delete the listed files and run again (hf download fetches them anew)")
    say(f"setup: checkpoint verified: {len(sums)} files in {dest}")


def verify(sc: Any, dest: Path, repo: Path, say: Callable[[str], None] = print) -> tuple[bool, list[str], int]:
    """``merlin verify <dir> --checkpoint nemochonk``: rehash every listed file and write the marker."""
    conflict = folder_conflict(sc, dest)
    if conflict:
        return False, [f"{dest} {conflict}, not NemoChonk"], 0
    lst = checksum_list(repo)
    if not lst.is_file():
        return False, [f"{lst} is missing from this release"], 0
    ok, bad = sc.verify_checkpoint(dest, lst, say=say, model=MODEL, rehash=True)
    return ok, bad, len(sc.parse_checksums(lst)[0])


def _ask_port(sc: Any, a: Any, inv: pf.Inventory, ui: Any, args: argparse.Namespace) -> None:
    default = a.port or sc.free_port(int(registry()["launch"]["port"]), a, inv, ui, args)
    if args.port is None and not ui.yes:
        p = ui.ask("Port", str(default))
        if not (p.isascii() and p.isdigit() and len(p) <= 5 and 1 <= int(p) <= 65535):
            raise sc.SetupError(f"port {p!r}: 1..65535", 2)
        a.port = int(p)
    a.port = a.port or default


def setup_main(sc: Any, args: argparse.Namespace, a: Any, inv: pf.Inventory, ui: Any, repo: Path,
               table: dict[str, Any], key_path: Path, run: Callable[[list[str]], str | None], env: dict[str, str]) -> int:
    """./setup.sh for NemoChonk: the row merlin serve picks for these cards (refused otherwise), host RAM and disk, the
    licence, the engine install, the verified download, then ``merlin serve nemochonk <folder>``."""
    bad = flag_problem(args)
    if bad:
        raise sc.SetupError(bad, 2)
    merlin_dir = repo / ".merlin"
    a.model = MODEL
    with ui.recommended():
        if args.models_dir is None and not ui.yes:
            a.models_dir = ui.ask("Models folder (an existing verified download is reused)", a.models_dir or sc.default_dir(MODEL))
        a = sc._ask_access(a, ui, args, key_path)
        _ask_port(sc, a, inv, ui, args)
    dest = a.base_dir()
    hf_repo, rev = source(sc, table, repo)

    ui.gap()
    ui.row("Model", f"{MODEL} - {TITLE}")
    plan_s, prof, why = select_row(sc, inv, dest, repo, env)
    if prof is None:
        sc.report_problems([sc.Problem("FAIL", "row", why, sc.fits_instead(MODEL, inv))], ui)
        ui.gap()
        ui.say("setup: NemoChonk has no row for this hardware; nothing was downloaded.")
        return 3
    n_ranks = ranks(prof)
    ui.row("Row", why)
    ui.row("Folder", str(dest))
    ui.row("Access", f"{a.host}:{a.port}" + (" (API key in .merlin/api-key)" if a.api_key else ""))
    if ui.brief and not ((sc.read_json(merlin_dir / sc.SETUP_JSON) or {}).get("models") or {}).get(MODEL):
        ui.say("  " + sc.BRIEF_HINT)

    a.swarm = bool(a.swarm) and args.kv_ram_cache_gib != 0  # the flag or the saved answer; --kv-ram-cache 0 turns it off
    gate = L.swarm_gate(prof) if a.swarm else None
    if a.swarm and not gate:
        raise sc.SetupError(L.swarm_not_qualified(prof["id"]), 2)
    swarm_gib = int(gate["min_gib_per_rank"]) * n_ranks if gate else 0  # the cache the swarm cap comes with
    tier_total = args.kv_ram_cache_gib if args.kv_ram_cache_gib is not None else swarm_gib
    problems: list[Any] = []
    if tier_total < swarm_gib:
        problems.append(sc.Problem("FAIL", "swarm", L.swarm_cache_refusal(prof, tier_total // n_ranks), f"--kv-ram-cache {swarm_gib}g"))
    have, what = sc.ram_budget(inv)
    for c in (tier_check(prof, tier_total, n_ranks), ram_check(have, what, prof, tier_total // n_ranks)):
        if c:
            problems.append(sc.Problem(*c))
    conflict = folder_conflict(sc, dest)
    if conflict:
        problems.append(sc.Problem("FAIL", "folder", f"{dest} {conflict}; nothing is downloaded over another checkpoint",
                                   "choose another folder (--models-dir)"))
    is_verified = not conflict and verified(sc, dest, repo)
    commit = sc.head_commit(repo, run)
    plan = sc.DownloadPlan()
    sc.engine_items(plan, a, repo, sc.read_json(merlin_dir / sc.STATE_JSON), commit, table)
    item = checkpoint_item(sc, dest, table, repo, is_verified)
    plan.items.append(item)
    if not is_verified:
        plan.need_checkpoint = True
        plan.revision = rev
        if item.bytes:
            plan.disk.append(sc.DiskNeed(dest, item.bytes, f"the rest of the {MODEL} checkpoint"))
    dirty = sc.git_problem(repo, run, env) if plan.need_install else None
    if dirty:
        problems.append(dirty)
    problems += sc.disk_problems(plan, sc.disk_free_for(inv))
    failed = sc.report_problems(problems, ui)
    ui.gap()
    ui.say(sc.render_plan(plan, args.dry_run, ui.color, ui.width).rstrip("\n"))
    run_env = serve_environ(sc, a, repo, env)
    sc.prebuild_row(ui, args, repo, run_env, inv, [plan_s])
    ui.section("Serve", f"(merlin serve {MODEL} picks the same row)")
    for line in sc.shell_wrap(serve_words(a, repo, tier_total), ui.width):
        ui.say(line)
    notes = [n.removeprefix("note: ") for n in plan_s.notes]
    notes.append(NC.TESTED_NOTICE)
    if gate:
        notes.append(f"--swarm: {gate['max_num_seqs']} requests at once instead of {prof['serve']['max_num_seqs']}, experimental")
    if tier_total:
        notes.append(f"--kv-ram-cache {tier_total}g: the NemoChonk KV RAM cache is experimental (RAM level only, DCP=2 on "
                     f"{NC.KV_TIER_ROW})")
    ui.gap()
    for n in notes:
        ui.note("NOTE", n)
    if failed:
        ui.gap()
        ui.say("setup: fix the FAIL lines above and run ./setup.sh again; nothing was downloaded.")
        return 1
    if not is_verified:
        ui.gap()
        ui.para(f"Licence: {LICENCE}", "", " " * 9)
    if args.dry_run:
        ui.gap()
        ui.say("Dry run: nothing downloaded, nothing installed, nothing written, nothing started.")
        return 0
    if not ui.yes and plan.pending() and ui.ask(sc.proceed_question(plan), "y",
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
        if a.api_key and (not L.is_loopback(a.host) or args.api_key):  # an explicit key is kept, as setup_cli keeps it
            sc.write_private(key_path, a.api_key + "\n", 0o600)
        saved = sc.read_json(merlin_dir / sc.SETUP_JSON)
        if not sc.bad_saved_host(saved, args):  # the model and its answers, as every model saves them
            sc.save_answers(merlin_dir / sc.SETUP_JSON, saved, a)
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
        ui.section("Checkpoint", f"{hf_repo} -> {dest}")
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
        for line in sc.shell_wrap(serve_words(a, repo, tier_total), ui.width):
            ui.say(line)
        return 0
    sc.print_endpoint(a, ui, key_path)
    sys.stdout.flush()
    argv = serve_argv(a, repo, tier_total)
    os.execvpe(argv[0], argv, run_env)
    return 0  # pragma: no cover


def pull_main(sc: Any, args: argparse.Namespace, a: Any, repo: Path, table: dict[str, Any], ui: Any) -> int:
    """``merlin pull nemochonk [--models-dir D] [--rehash] [--dry-run]``: the verified checkpoint only. No GPU, host-RAM
    or engine check and no serving choice; ./setup.sh --model nemochonk adds those."""
    bad = flag_problem(args)
    if bad:
        raise sc.SetupError(bad, 2)
    a.model = MODEL
    dest = a.base_dir()
    ui.say(ui.style(f"Merlin {sc.release_version(repo)} pull") + f": {MODEL} -> {dest}")
    conflict = folder_conflict(sc, dest)
    if conflict:
        sc.report_problems([sc.Problem("FAIL", "folder", f"{dest} {conflict}; nothing is downloaded over another checkpoint",
                                       "choose another folder (--models-dir)")], ui)
        return 1
    is_verified = verified(sc, dest, repo)
    plan = sc.DownloadPlan()
    item = checkpoint_item(sc, dest, table, repo, is_verified)
    plan.items.append(item)
    if not is_verified and item.bytes:
        plan.disk.append(sc.DiskNeed(dest, item.bytes, f"the rest of the {MODEL} checkpoint"))
    failed = sc.report_problems(sc.disk_problems(plan), ui)
    ui.gap()
    ui.say(sc.render_plan(plan, args.dry_run, ui.color, ui.width).rstrip("\n"))
    if failed:
        return 1
    if not is_verified:
        ui.gap()
        ui.para(f"Licence: {LICENCE}", "", " " * 9)
    if args.dry_run:
        ui.gap()
        ui.say("Dry run: nothing downloaded.")
        return 0
    if not ui.yes and plan.pending() and ui.ask("Proceed with the download above? (y/n)", "y",
                                                 ["y", "n", "yes", "no"]) in ("n", "no"):
        ui.say("pull: stopped; nothing downloaded.")
        return 1
    env = dict(os.environ)
    env["PATH"] = f"{repo / '.merlin' / 'bin'}:{env.get('PATH', '')}"
    pull(sc, repo, dest, table, env, rehash=args.rehash, say=ui.say)
    ui.gap()
    ui.say("Done.")
    return 0
