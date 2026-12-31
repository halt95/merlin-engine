# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Compile-cache key that names code by content instead of by folder.

The VllmBackend key lists every traced file as (absolute path, content hash), so
the same code in another folder recompiles. ``MERLIN_PORTABLE_COMPILE_KEY=1``
(strict 0/1, default off, on-only compile factor) changes three things:

1. A traced file is named from its top-level package down
   (``vllm/models/x.py``). A file that cannot be read keeps its absolute path.
2. The key gains ``tree_digest()``: every file of the installed ``vllm``
   package (name and bytes, compiled libraries included), the name and version
   of every installed distribution, and the Python version.
3. ``CUDA_HOME``, which the launcher points into each install's own venv, is
   named by the toolkit's content (``cuda_home_factor()``). The package versions
   of (2) would cover the venv's toolkit, but not a system one. A toolkit that
   is missing or not fully readable keeps its path. A large library counts with
   its size and both ends (``_library_digest``), a linked folder once.

(2) is what makes (1) safe. Dynamo only reports the files it inlines; graph
passes, custom-op registration and code generation shape the artifact without
being traced. The absolute path kept two trees apart by accident; the digest
keeps them apart by content, so a different ``vllm`` file always means a
different key. The AOT key never listed paths or untraced files, so it gains the
same digest through the environment factors.

Not covered (nor by the stock key): a third-party package edited in place
without a version change and not traced, and untraced files of a folder that is
linked into the ``vllm`` package. torch is covered by Inductor's own source hash.
"""

from __future__ import annotations

import functools
import hashlib
import os
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_NAME = "MERLIN_PORTABLE_COMPILE_KEY"


def enabled() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_PORTABLE_COMPILE_KEY)


def logical_path(path: Path) -> str:
    """``path`` from its top-level package down, in posix form."""
    root = path.parent
    while (root / "__init__.py").is_file() and root != root.parent:
        root = root.parent
    return path.relative_to(root).as_posix()


def name_by_content(code_factors: list[dict[str, str]]) -> list[dict[str, str]]:
    """The traced-file factors without their folder, in an order that does not
    depend on it. Entries without a content hash keep their path."""
    if not enabled():
        return code_factors
    named = [
        {**e, "path": logical_path(Path(e["path"]))} if "hash" in e else e
        for e in code_factors
    ]
    return sorted(named, key=lambda e: (e["path"], e.get("hash", "")))


def _file_digest(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _skip(rel: str) -> bool:
    # Bytecode is derived. A tuning file is keyed by MERLIN_KERNEL_PINS itself.
    return "__pycache__/" in rel or rel.startswith("merlin/data/kernel_pins_")


def digest_tree(package: Path) -> str:
    files = {p.relative_to(package).as_posix(): p for p in package.rglob("*")}
    total = hashlib.sha256()
    for rel in sorted(files):
        if _skip(rel) or not files[rel].is_file():
            continue
        total.update(f"{rel}\0{_file_digest(files[rel])}\n".encode())
    return total.hexdigest()


# The compiler, headers and libraries of a CUDA toolkit. A system install also
# has documentation, samples and profilers beside them.
_TOOLKIT_DIRS = ("bin", "nvvm", "include", "lib", "lib64")
# Nine tenths of the locked toolkit's 2 GB are libraries, and a system toolkit
# adds static ones. Every worker reads them at each start, so not in full.
_LIBRARY_DIRS = ("lib", "lib64")
_WHOLE_LIBRARY_BYTES = 16 << 20
_LIBRARY_END_BYTES = 1 << 20


def _library_digest(path: str) -> str:
    """The bytes of a library; of a large one its size, first and last MiB (ELF
    headers and section table, an archive's index): enough to tell two builds
    apart, blind to a patch in the middle."""
    size = os.path.getsize(path)
    if size <= _WHOLE_LIBRARY_BYTES:
        return _file_digest(path)
    digest = hashlib.sha256(f"{size}\0".encode())
    with open(path, "rb") as f:
        digest.update(f.read(_LIBRARY_END_BYTES))
        f.seek(-_LIBRARY_END_BYTES, os.SEEK_END)
        digest.update(f.read())
    return digest.hexdigest()


def digest_toolkit(home: str) -> str:
    """Names and content of a toolkit's files, links followed. A folder reached
    again through a link (``lib64`` is often a link to ``lib``; a link to a
    parent would never end) counts as the name it was first read under. OSError
    when any of it is missing or unreadable."""

    def fail(error: OSError) -> None:
        raise error

    for part in ("bin/nvcc", "nvvm"):  # /usr is no toolkit folder
        os.stat(os.path.join(home, part))
    seen: dict[str, str] = {}
    first = {os.path.realpath(home): "."}
    lines = []
    for part in _TOOLKIT_DIRS:
        top = os.path.join(home, part)
        if not os.path.lexists(top):
            continue
        digest = _library_digest if part in _LIBRARY_DIRS else _file_digest
        for folder, folders, names in os.walk(top, onerror=fail, followlinks=True):
            here = Path(folder).relative_to(home).as_posix()
            real = os.path.realpath(folder)
            if real in first:
                lines.append(f"{here}/\0{first[real]}/\n")
                folders.clear()
                continue
            first[real] = here
            # Sorted: the first name must not depend on the folder's order on disk.
            folders[:] = sorted(d for d in folders if d != "__pycache__")
            for name in names:
                real = os.path.realpath(os.path.join(folder, name))
                if real not in seen:
                    seen[real] = digest(real)
                lines.append(f"{here}/{name}\0{seen[real]}\n")
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


@functools.cache
def _toolkit_factor(home: str) -> str:
    start = time.monotonic()
    try:
        factor = f"sha256:{digest_toolkit(home)}"
        logger.info(
            "Portable compile key: the CUDA toolkit %s is keyed by its content "
            "(read in %.1f s)", home, time.monotonic() - start,
        )
        return factor
    except OSError as e:
        logger.warning(
            "Portable compile key: the CUDA toolkit %s is keyed by its folder, "
            "so another folder recompiles: %s", home, e,
        )
        return home


def cuda_home_factor(home: str | None) -> str | None:
    """The ``CUDA_HOME`` compile factor. Unset, it names the toolkit the JIT
    compilers would find (the order of vllm/utils/flashinfer.py)."""
    if not home:
        nvcc = shutil.which("nvcc")
        found = os.environ.get("CUDA_PATH") or (
            os.path.dirname(os.path.dirname(nvcc)) if nvcc else "/usr/local/cuda"
        )
        if not os.path.isdir(found):
            return home
        home = found
    return _toolkit_factor(home)


@functools.cache
def tree_digest() -> str:
    """Digest of the running install; an unreadable file raises (no key is
    better than a wrong one)."""
    dists = sorted(
        {f"{(d.name or '').lower()}=={d.version}" for d in metadata.distributions()}
    )
    package = digest_tree(Path(__file__).resolve().parents[1])
    blob = "\n".join([package, sys.version, *dists])
    return hashlib.sha256(blob.encode()).hexdigest()
