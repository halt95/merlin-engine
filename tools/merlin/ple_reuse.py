"""Qwen 4 PLE variant reuse.

A Qwen 4 Merlin pack ships twice, once per PLE table (FP8 default on ``main``, BF16 on the ``ple-bf16`` branch); most of
the files are byte-identical in both. With one variant installed and verified, the other one's folder is built from it:
every file whose name and sha256 are equal in both shipped checksum lists is hard-linked (copied across filesystems:
still no download), only the files that differ are fetched at the pinned revision, and the new folder is then verified
in full against its own list. Both directions work the same way. The installed folder is never written.

Pure functions plus one apply step; no network here (setup_cli fetches the ``fetch`` names).
"""
from __future__ import annotations

import errno
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import setup_cli as SC

VARIANTS = ("fp8", "bf16")
SIBLING_SUFFIX = {"bf16": "-ple-bf16", "fp8": "-ple-fp8"}
LINK_TMP = ".merlin-link-tmp"  # a copy in progress (cross-filesystem): renamed into place when whole
# os.link errors that mean "this filesystem pair cannot hard-link": copy instead (still no download)
# (EPERM: fs.protected_hardlinks with another owner, WSL2 DrvFS; EINVAL / ENOSYS: FUSE, SMB)
NO_LINK = {errno.EXDEV, errno.EMLINK, errno.EPERM, errno.EINVAL, getattr(errno, "ENOSYS", -1),
           getattr(errno, "ENOTSUP", -1), getattr(errno, "EOPNOTSUPP", -1)}


class ReuseError(SC.SetupError):
    """A reuse that must not run (a conflicting target folder, a foreign file in the way)."""


@dataclass(frozen=True)
class ReusePlan:
    src: Path                 # the installed, verified other-variant folder
    dst: Path                 # the folder being built
    link: tuple[str, ...]     # file names hard-linked (or copied, see cross_fs) from src
    fetch: tuple[str, ...]    # file names to download into dst
    link_bytes: int
    fetch_bytes: int
    cross_fs: bool            # src and dst on different filesystems: link -> copy (still no download)
    model: str = ""
    want_ple: str = "fp8"
    repo: Path | None = None
    sizes_known: bool = True  # False: fetch_bytes is an estimate (no Hub sizes and no table size)


def norm(ple: str | None) -> str:
    """"fp8" or "bf16" (None, "fp8" and anything that is not "bf16" are the FP8 default)."""
    return "bf16" if ple == "bf16" else "fp8"


def other(ple: str | None) -> str:
    return "fp8" if norm(ple) == "bf16" else "bf16"


def _sc_ple(ple: str | None) -> str | None:
    """setup_cli's spelling: "bf16" selects the BF16 pack, None the FP8 one."""
    return "bf16" if norm(ple) == "bf16" else None


def list_for(model: str, ple: str | None, repo: Path) -> Path:
    return SC.pack_checksum_list(model, repo, _sc_ple(ple))


def sibling_dir(folder: Path, want_ple: str | None) -> Path:
    """The default folder of the ``want_ple`` pack beside ``folder`` (which holds the other one): BF16 -> ``<base>-ple-bf16``;
    FP8 -> ``<base>`` when ``folder`` is a ``-ple-bf16`` one, else ``<base>-ple-fp8``."""
    folder = Path(folder)
    name = folder.name
    for suf in SIBLING_SUFFIX.values():
        if name.endswith(suf) and len(name) > len(suf):
            name = name[: -len(suf)]
            break
    if norm(want_ple) == "fp8" and folder.name.endswith(SIBLING_SUFFIX["bf16"]):
        return folder.with_name(name)
    return folder.with_name(name + SIBLING_SUFFIX[norm(want_ple)])


def src_record(src: Path) -> dict[str, tuple[int, int]]:
    """{name: (size, mtime_ns)} the installed folder's verified marker recorded when it was hashed ({} without one)."""
    m = SC.read_json(Path(src) / SC.VERIFIED_MARKER) or {}
    files = m.get("files")
    out: dict[str, tuple[int, int]] = {}
    if isinstance(files, dict):
        for n, rec in files.items():
            if isinstance(rec, (list, tuple)) and len(rec) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in rec):
                out[n] = (int(rec[0]), int(rec[1]))
    return out


def _verified_as(folder: Path, model: str, ple: str | None, repo: Path) -> bool:
    """``folder`` holds the ``ple`` pack of ``model`` and its verified marker names this model, that pack's list and its
    full file set; it is no INT6 overlay (per-file size and mtime are plan's check: one changed file costs one fetch, not a full download)."""
    folder = Path(folder)
    if not folder.is_dir() or (folder / SC.PP.OVERLAY_MARKER).is_file():
        return False
    lst = list_for(model, ple, repo)
    if not lst.is_file() or SC.checksum_list_problem(lst):
        return False
    # the marker is the proof: verify_checkpoint writes it only after every file of that list hashed equal (config.json
    # included), so no file is hashed here
    m = SC.read_json(folder / SC.VERIFIED_MARKER)
    if not m or m.get("model") != model or m.get("list_sha256") != SC.sha256_file(lst):
        return False
    files = m.get("files")
    return isinstance(files, dict) and set(files) == set(SC.parse_checksums(lst)[0])


def _same(a: Path, b: Path) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return str(a) == str(b)


def find_source(model: str, want_ple: str, dst: Path, repo: Path, candidates: Iterable[Path]) -> Path | None:
    """A verified folder holding the OTHER PLE variant of ``model`` (verified marker + its list), or None.
    Candidates: the saved install's checkpoint folder, the default ~/models/<model> folder, --reuse-from DIR."""
    if not SC.qwen4_model(model):
        return None
    seen: list[Path] = []
    for c in candidates:
        if c is None:
            continue
        c = Path(c).expanduser()
        if _same(c, dst) or any(_same(c, s) for s in seen):
            continue
        seen.append(c)
        try:
            if _verified_as(c, model, other(want_ple), repo):
                return c
        except (OSError, SC.SetupError):
            continue
    return None


def plan(model: str, want_ple: str, src: Path, dst: Path, repo: Path, *, sizes: Mapping[str, int] | None = None,
         table: dict[str, Any] | None = None) -> ReusePlan:
    """From the two shipped checksum lists (pack_checksum_list for each variant). A file is linked only if its name and
    sha256 are equal in both lists AND the src file's size matches the list (sha re-check happens in the final verify).
    Everything else in the wanted list is fetched. Files of src not in the wanted list are ignored.

    "Matches the list": src's verified marker records each listed file's size and mtime when it was hashed (src_record);
    a src file whose size or mtime differs from that record is fetched. ``sizes`` ({name: bytes} of the WANTED pack, the Hub
    API) makes fetch_bytes exact; without it fetch_bytes is the wanted pack's table size less link_bytes (the linked files
    are the same bytes in both packs), else an estimate from src's same-named files (sizes_known False)."""
    src, dst, want = Path(src), Path(dst), norm(want_ple)
    wanted, _ = SC.parse_checksums(list_for(model, want, repo))
    have, _ = SC.parse_checksums(list_for(model, other(want), repo))
    rec = src_record(src)
    link, fetch, link_bytes = [], [], 0
    for name in sorted(wanted):
        p = src / name
        ok = have.get(name) == wanted[name] and name in rec
        if ok:
            try:
                st = p.lstat()
                ok = p.is_file() and not p.is_symlink() and (st.st_size, st.st_mtime_ns) == rec[name]
            except OSError:
                ok = False
        if ok:
            link.append(name)
            link_bytes += rec[name][0]
        else:
            fetch.append(name)
    known = True
    if sizes is not None and all(n in sizes for n in fetch):
        fetch_bytes = sum(int(sizes[n]) for n in fetch)
    else:
        total = None
        try:
            total = SC.variant_entry(model, table or SC.sizes_table(repo), _sc_ple(want)).get("bytes")
        except (OSError, ValueError, KeyError, SC.SetupError):
            total = None
        if isinstance(total, int) and total > 0:
            fetch_bytes = max(0, total - link_bytes)
        else:
            known = False
            fetch_bytes = 0
            for n in fetch:
                try:
                    fetch_bytes += (src / n).stat().st_size
                except OSError:
                    pass
    cross = SC.device_of(src) != SC.device_of(dst)
    return ReusePlan(src, dst, tuple(link), tuple(fetch), link_bytes, fetch_bytes, cross, model, want, Path(repo), known)


def pending(p: ReusePlan) -> tuple[list[str], list[str]]:
    """(link names not yet in dst, fetch names not yet in dst): what a (resumed) run still does."""
    dst = Path(p.dst)
    return ([n for n in p.link if not (dst / n).is_file()], [n for n in p.fetch if not (dst / n).is_file()])


def link_blocked(p: ReusePlan) -> bool:
    """True when a hard link from src into dst's filesystem is refused here (EPERM from fs.protected_hardlinks or WSL2
    DrvFS, EINVAL / ENOSYS from FUSE or SMB, ...): apply then copies, and the plan must budget those copies. Probes with one
    transient link beside dst (its nearest existing folder), removed at once; any other error counts as "links work"."""
    if p.cross_fs:
        return False
    todo = pending(p)[0]
    if not todo:
        return False
    probe = SC.nearest_existing(Path(p.dst)) / f".merlin-link-probe-{os.getpid()}"
    try:
        os.link(Path(p.src) / todo[0], probe)
    except OSError as e:
        return e.errno in NO_LINK
    try:
        probe.unlink()
    except OSError:
        pass
    return False


def _check_copy_space(p: ReusePlan, names: Iterable[str], why: str) -> None:
    """Refuse before a copy that will not fit in dst's filesystem (a copy a hard link was meant to save)."""
    src, dst = Path(p.src), Path(p.dst)
    need = 0
    for n in names:
        try:
            need += (src / n).stat().st_size
        except OSError:
            pass
    try:
        free = shutil.disk_usage(SC.nearest_existing(dst)).free
    except OSError:
        return
    if need > free:
        raise ReuseError(f"{why}: copying the remaining files from {src} needs {SC.gib(need)} but {dst} has {SC.gib(free)} free. "
                         "Free that space, or choose a folder on the same filesystem as the installed pack (links need none); "
                         "nothing more was written there, and ./setup.sh again continues")


def _copy(s: Path, d: Path) -> None:
    tmp = d.with_name(d.name + LINK_TMP)
    try:
        shutil.copyfile(s, tmp)
        os.replace(tmp, d)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def check(p: ReusePlan) -> None:
    """apply's refusals, writing nothing: dst is src or inside it, holds another model or variant (folder_conflict rules) or
    an earlier release's pack, or a file in the way that is not src's."""
    src, dst = Path(p.src), Path(p.dst)
    if _same(src, dst):
        raise ReuseError(f"{dst} is the installed folder itself; the other PLE pack needs a folder of its own")
    try:
        dst.resolve().relative_to(src.resolve())
        inside = True
    except ValueError:
        inside = False
    if inside:
        raise ReuseError(f"{dst} is inside the installed folder {src}; choose a folder beside it")
    if p.model:
        repo = Path(p.repo) if p.repo else SC.REPO
        # the variant spelled out ("fp8" / "bf16"): folder_conflict's other-variant rule needs it in both directions
        conflict = SC.folder_conflict(dst, p.model, repo, norm(p.want_ple))
        if conflict:
            raise ReuseError(f"{dst} {conflict}; nothing linked there")
        if dst.is_dir() and SC.previous_release_pack(p.model, dst, _sc_ple(p.want_ple), repo):
            raise ReuseError(f"{dst} holds an earlier release's pack; nothing linked there (setup upgrades it in place instead)")
    # every file in the way is checked before anything is written
    blocked = []
    for name in p.link:
        d = dst / name
        if d.is_symlink() or (d.exists() and not d.is_file()):
            blocked.append(name)
        elif d.is_file() and not os.path.samefile(src / name, d) and d.stat().st_size != (src / name).stat().st_size:
            blocked.append(name)
    if blocked:
        raise ReuseError(f"{dst} already holds {len(blocked)} file(s) that are not the installed pack's (first: {blocked[0]}); "
                         "nothing linked. Remove them, or choose another folder")


def apply(p: ReusePlan, *, say: Callable[[str], None] = print) -> None:
    """Creates dst, links (os.link; on EXDEV or cross_fs: copy with a temp name + rename) every p.link file that is not
    already present and identical; never writes, moves or deletes anything in src; resumable (skips done files);
    refuses if dst exists and holds another model or variant (folder_conflict rules). Leaves no half-written file."""
    check(p)
    src, dst = Path(p.src), Path(p.dst)
    dst.mkdir(parents=True, exist_ok=True)
    linked = copied = skipped = 0
    space_checked = False
    if p.cross_fs:
        _check_copy_space(p, pending(p)[0], "the pack is on another filesystem")
        space_checked = True
    for name in p.link:
        s, d = src / name, dst / name
        stale = d.with_name(d.name + LINK_TMP)
        if stale.is_file() and not stale.is_symlink():
            stale.unlink()  # an interrupted copy of ours: never a whole file
        if d.is_file():
            skipped += 1  # linked or copied by an earlier run (a same-size foreign file is the final verify's to catch)
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        if not p.cross_fs:
            try:
                os.link(s, d)
                linked += 1
                continue
            except OSError as e:
                if e.errno not in NO_LINK:
                    raise
                if not space_checked:  # hard links are refused here: the rest is copied, so it must fit first
                    _check_copy_space(p, [n for n in pending(p)[0]], f"hard links are refused ({os.strerror(e.errno)})")
                    space_checked = True
        _copy(s, d)
        copied += 1
    gb = SC.gib(p.link_bytes)
    parts = [f"{linked} linked"] + ([f"{copied} copied ({'another filesystem' if p.cross_fs else 'hard links refused here'})"] if copied else []) + \
            ([f"{skipped} already there"] if skipped else [])
    say(f"setup: {len(p.link)} files ({gb}) taken from {src}: {', '.join(parts)}; nothing changed there")
