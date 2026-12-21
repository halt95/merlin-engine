# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""CUDA-free guard and cached device-capability shim for the PLE offload child.

The host-mapped pull offload process must never create a CUDA context, yet
third-party imports (notably FlashInfer's ``CompilationContext()``) query
``torch.cuda.get_device_capability(device)`` during model discovery. When the
parent GPU worker passes its compute capability across launch, the guard
answers ``torch.cuda.get_device_capability`` from that cached tuple without
touching CUDA. Any blocked CUDA initialization attempt (lazy init, stream
construction, ``Tensor.pin_memory``, or an uncached capability query) still
raises ``RuntimeError``. Its call stack is logged once per (hook, first
non-torch caller ``file:line``), for at most ``MAX_LOGGED_SITES_PER_HOOK``
distinct sites per hook per process; repeats and sites past the cap are only
counted, and ``log_guard_suppression_summary`` logs the counts once. A new
failing call site therefore still gets its own stack trace while a probe loop
cannot flood the log.
"""

import os
import sys
import threading
import traceback
from typing import Any, NoReturn

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_UNSET: Any = object()
_CACHED_DEVICE_CAPABILITY: tuple[int, int] | None = None

# Distinct call sites whose stack trace is logged per hook, per process.
MAX_LOGGED_SITES_PER_HOOK = 8

# Process-wide log-once state (survives a guard reinstall: "per process").
_LOG_LOCK = threading.Lock()
_LOGGED_SITES: dict[str, set[str]] = {}
_SUPPRESSED: dict[str, int] = {}

_THIS_FILE = os.path.normcase(__file__)
_TORCH_DIR = os.path.normcase(os.path.dirname(torch.__file__)) + os.sep


def _reset_guard_log_state() -> None:
    """Forget logged sites and suppressed counts (tests only)."""
    with _LOG_LOCK:
        _LOGGED_SITES.clear()
        _SUPPRESSED.clear()


def _caller_site(frame: Any) -> str:
    """``file:line`` of the first frame outside this module and torch.

    Torch's own wrappers (``get_device_capability`` -> ``get_device_properties``
    -> ``_lazy_init``) are skipped so distinct third-party callers stay
    distinct. Falls back to the immediate frame.
    """
    first = None
    depth = 0
    while frame is not None and depth < 64:
        filename = frame.f_code.co_filename
        site = f"{filename}:{frame.f_lineno}"
        if first is None:
            first = site
        norm = os.path.normcase(filename)
        if norm != _THIS_FILE and not norm.startswith(_TORCH_DIR):
            return site
        frame = frame.f_back
        depth += 1
    return first or "<unknown>"


def log_guard_suppression_summary() -> None:
    """Log, once, how many guard log lines were suppressed per hook."""
    with _LOG_LOCK:
        counts = {hook: n for hook, n in _SUPPRESSED.items() if n}
    if counts:
        logger.info(
            "PLE offload CUDA guard: suppressed %d repeat or over-cap log "
            "lines (%s); every blocked call still raised RuntimeError",
            sum(counts.values()),
            ", ".join(f"{hook}={n}" for hook, n in sorted(counts.items())),
        )


def _normalize_capability(
    capability: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if capability is None:
        return None
    if (
        isinstance(capability, tuple)
        and len(capability) == 2
        and isinstance(capability[0], int)
        and isinstance(capability[1], int)
        and not isinstance(capability[0], bool)
        and not isinstance(capability[1], bool)
        and capability[0] > 0
        and capability[1] >= 0
    ):
        return (int(capability[0]), int(capability[1]))
    raise ValueError(f"Invalid cached CUDA device capability: {capability!r}")


def set_cached_device_capability(capability: tuple[int, int] | None) -> None:
    """Store the parent-supplied compute capability for this child process."""
    global _CACHED_DEVICE_CAPABILITY
    _CACHED_DEVICE_CAPABILITY = _normalize_capability(capability)


def get_cached_device_capability() -> tuple[int, int] | None:
    """Return the currently cached compute capability, if any."""
    return _CACHED_DEVICE_CAPABILITY


def query_parent_device_capability_and_reason(
    home_device: str | None = None,
) -> tuple[tuple[int, int] | None, str | None]:
    """Read the parent GPU's compute capability without creating a CUDA context.

    Prefers ``current_platform.get_device_capability()`` (NVML-backed on CUDA
    Linux, so stateless). Falls back to ``torch.cuda.get_device_capability()``
    only when CUDA is already initialized in the calling process. Returns
    ``(capability, None)``, or ``(None, reason)`` (reason carries the exception
    text) when no capability can be read, e.g. on CPU-only hosts.
    """
    device_id = 0
    raw_home = (
        os.environ.get("VLLM_PLE_OFFLOAD_HOME_DEVICE", "")
        if home_device is None
        else home_device
    ).strip()
    if raw_home:
        try:
            parsed = int(raw_home)
        except ValueError:
            parsed = 0
        if parsed >= 0:
            device_id = parsed

    reasons: list[str] = []
    try:
        from vllm.platforms import current_platform

        cap = (
            current_platform.get_device_capability(device_id)
            if device_id
            else current_platform.get_device_capability()
        )
        if cap is not None:
            return _normalize_capability((int(cap[0]), int(cap[1]))), None
        reasons.append("platform reported no device capability")
    except Exception as exc:
        reasons.append(f"platform query failed: {type(exc).__name__}: {exc}")

    try:
        if torch.cuda.is_initialized():
            major, minor = (
                torch.cuda.get_device_capability(device_id)
                if device_id
                else torch.cuda.get_device_capability()
            )
            return _normalize_capability((int(major), int(minor))), None
        reasons.append("torch.cuda is not initialized in the parent")
    except Exception as exc:
        reasons.append(f"torch.cuda query failed: {type(exc).__name__}: {exc}")

    return None, "; ".join(reasons)


def query_parent_device_capability(
    home_device: str | None = None,
) -> tuple[int, int] | None:
    """Like ``query_parent_device_capability_and_reason`` without the reason."""
    return query_parent_device_capability_and_reason(home_device)[0]


def cuda_guard_installed() -> bool:
    """Whether this process is a PLE offload child: CUDA is blocked and no GPU kernel will run here."""
    return getattr(torch.cuda._lazy_init, "__module__", None) == __name__


def install_cuda_guard(
    cached_capability: tuple[int, int] | None = _UNSET,
) -> None:
    """Install the PLE offload CUDA guard in the current process.

    Patches ``torch.cuda._lazy_init``, ``torch.cuda.Stream.__new__``,
    ``torch.Tensor.pin_memory`` and ``torch.cuda.get_device_capability``.

    - When ``cached_capability`` (or the module cache set by
      ``set_cached_device_capability``) is present,
      ``torch.cuda.get_device_capability`` returns that ``(major, minor)``
      tuple directly without calling into CUDA or logging.
    - Every blocked CUDA entry point raises ``RuntimeError``. Its traceback
      is logged once per (hook, caller site), at most
      ``MAX_LOGGED_SITES_PER_HOOK`` sites per hook per process; the rest are
      counted for ``log_guard_suppression_summary``.
    """
    if torch.cuda.is_initialized():
        # Fail closed: a context that already exists would stay on a
        # stage-0 card for the whole run.
        raise RuntimeError(
            "CUDA is already initialized in the PLE offload process before its "
            "guard; the host-mapped pull offload must stay CUDA-free"
        )

    resolved_capability = (
        _CACHED_DEVICE_CAPABILITY
        if cached_capability is _UNSET
        else _normalize_capability(cached_capability)
    )

    def _refuse(what: str) -> NoReturn:
        site = _caller_site(sys._getframe(1))
        slot = 0
        with _LOG_LOCK:
            sites = _LOGGED_SITES.setdefault(what, set())
            if site not in sites and len(sites) < MAX_LOGGED_SITES_PER_HOOK:
                sites.add(site)
                slot = len(sites)
            else:
                _SUPPRESSED[what] = _SUPPRESSED.get(what, 0) + 1
        if slot:
            stack = "".join(traceback.format_stack(limit=12)[:-2])
            logger.info(
                "PLE offload CUDA guard: blocked a CUDA initialization attempt "
                "(%s; the caller must fall back to CPU or fail; call site %s, "
                "site %d of %d logged for this hook; repeats and further "
                "sites are counted, not logged); call site:\n%s",
                what,
                site,
                slot,
                MAX_LOGGED_SITES_PER_HOOK,
                stack,
            )
        raise RuntimeError(
            f"CUDA is disabled in the PLE offload process (host-mapped pull): {what}"
        )

    def _blocked_lazy_init() -> None:
        _refuse("torch.cuda lazy init")

    def _blocked_stream(cls: Any, *args: Any, **kwargs: Any) -> Any:
        _refuse("torch.cuda.Stream construction")

    def _blocked_pin_memory(self: Any, *args: Any, **kwargs: Any) -> Any:
        _refuse("Tensor.pin_memory")

    def _guarded_get_device_capability(device: Any = None) -> tuple[int, int]:
        if resolved_capability is not None:
            return resolved_capability
        _refuse("torch.cuda.get_device_capability")

    torch.cuda._lazy_init = _blocked_lazy_init  # type: ignore[assignment]
    torch.cuda.Stream.__new__ = staticmethod(  # type: ignore[assignment]
        _blocked_stream
    )
    torch.Tensor.pin_memory = _blocked_pin_memory  # type: ignore[assignment]
    torch.cuda.get_device_capability = (  # type: ignore[assignment]
        _guarded_get_device_capability
    )

    if resolved_capability is not None:
        logger.info(
            "PLE offload CUDA guard installed (torch CUDA lazy init, stream "
            "construction and pin_memory raise; get_device_capability cached=%s)",
            resolved_capability,
        )
    else:
        logger.info(
            "PLE offload CUDA guard installed (torch CUDA lazy init, stream "
            "construction, pin_memory and get_device_capability raise)"
        )
