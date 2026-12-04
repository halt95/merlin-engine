# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
'''CMA-aware /proc/meminfo parser and available-memory helper.

Linux's si_mem_available() includes free Contiguous Memory Allocator pages
(CmaFree) inside MemAvailable. CMA pages can only back movable allocations:
pinned/locked host allocations (mlock, cudaHostAllocMapped) cannot use them
and DMA drivers can reclaim them at any time. Opt-in subtraction
(MERLIN_HOST_MEM_SUBTRACT_CMA=1; default off so shipped host-KV fit numbers
stay unchanged) yields the usable non-CMA headroom shared by kv_host_tier
sizing and PLE page-cache warm-up.
'''

from __future__ import annotations

import os
from collections.abc import Callable, Mapping

SUBTRACT_CMA_ENV = "MERLIN_HOST_MEM_SUBTRACT_CMA"


def subtract_cma_enabled(environ: Mapping[str, str] | None = None) -> bool:
    '''Return True when CmaFree subtraction is enabled (default off).'''
    env = os.environ if environ is None else environ
    raw = env.get(SUBTRACT_CMA_ENV)
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f'{SUBTRACT_CMA_ENV} must be exactly "0" or "1" (or unset), got {raw!r}'
    )


def read_text(path: str) -> str | None:
    '''Read a kernel text file, returning None on OSError.'''
    try:
        with open(path, encoding="utf-8", errors="surrogateescape") as f:
            return f.read()
    except OSError:
        return None


def parse_meminfo_bytes(text: str) -> dict[str, int]:
    '''Parse byte-valued entries (kB or B) from /proc/meminfo text.'''
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        parts = rest.split()
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        unit = parts[1]
        if unit == "kB":
            out[key.strip()] = int(parts[0]) * 1024
        elif unit == "B":
            out[key.strip()] = int(parts[0])
    return out


def cma_free_bytes(
    read: Callable[[str], str | None] = read_text,
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    '''Return CmaFree in bytes from /proc/meminfo, or 0 when absent/disabled.'''
    if not subtract_cma_enabled(environ):
        return 0
    text = read("/proc/meminfo")
    if not text:
        return 0
    return parse_meminfo_bytes(text).get("CmaFree", 0)


def subtract_cma_free(
    available_bytes: int,
    cma_free: int,
    source: str = "MemAvailable",
) -> tuple[int, str]:
    '''Subtract CmaFree from an available-memory reading, clamping at zero.'''
    avail = max(0, int(available_bytes))
    cma = max(0, int(cma_free))
    if cma > 0:
        return max(0, avail - cma), f"{source} - CmaFree"
    return avail, source


def meminfo_available(
    read: Callable[[str], str | None] = read_text,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[int, int, str] | None:
    '''Return (total_bytes, usable_available_bytes, source) from /proc/meminfo.'''
    text = read("/proc/meminfo")
    if not text:
        return None
    fields = parse_meminfo_bytes(text)
    if "MemTotal" not in fields or "MemAvailable" not in fields:
        return None
    cma = fields.get("CmaFree", 0) if subtract_cma_enabled(environ) else 0
    avail, source = subtract_cma_free(fields["MemAvailable"], cma, "MemAvailable")
    return fields["MemTotal"], avail, source


__all__ = [
    "SUBTRACT_CMA_ENV",
    "cma_free_bytes",
    "meminfo_available",
    "parse_meminfo_bytes",
    "read_text",
    "subtract_cma_enabled",
    "subtract_cma_free",
]
