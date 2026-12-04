# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
'''Exact-size cudaHostAllocMapped UVA host allocator and glibc malloc_trim.

PyTorch's CUDACachingHostAllocator rounds every pin_memory=True allocation up
to the next power of two (for example, a 1.184 GiB embedding or cold-expert
shard locks a 2.0 GiB host slab). Allocating directly with cudaHostAllocMapped
locks only the exact tensor byte count and verifies the mapped device pointer
with cudaHostGetDevicePointer; wrapping the pointer via __array_interface__ +
torch.from_numpy + weakref.finalize keeps a standard PyTorch UntypedStorage
whose lifecycle calls cudaFreeHost automatically once the host tensor and all
UVA views are released.

Bytes copied into the mapped host buffer and exposed through
get_accelerator_view_from_cpu_tensor are bit-identical to PyTorch's pinned
allocator. The destination layout is chosen per caller (``layout=``) to match
what that caller allocated in base: ``torch.empty_like`` (preserve_format,
including the permuted strides it infers for a non-dense slice), a contiguous
``torch.empty`` (cold experts), or ``src.to("cpu").pin_memory()`` (UVA
offloader, host embeddings).
Opt-in knob: MERLIN_PINNED_UVA_EXACT=1 enables exact allocation and
malloc_trim(0); unset or 0 (default) keeps stock PyTorch pinned allocation
and skips malloc_trim(0).
'''

from __future__ import annotations

import ctypes
import logging
import math
import os
import sys
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

EXACT_ENV = "MERLIN_PINNED_UVA_EXACT"
CUDA_HOST_ALLOC_MAPPED = 0x02

#: Destination layouts, each the one a base call site allocated.
LAYOUT_LIKE = "like"  # torch.empty_like(src, ...): device_loading_context
LAYOUT_CONTIGUOUS = "contiguous"  # torch.empty(src.shape, ...): cold experts
LAYOUT_PIN_MEMORY = "pin_memory"  # src.to("cpu").pin_memory(): UVA offloader, host embeds
LAYOUTS = (LAYOUT_LIKE, LAYOUT_CONTIGUOUS, LAYOUT_PIN_MEMORY)

_LOCK = threading.Lock()
_STATS: dict[str, int] = {
    "exact_alloc_calls": 0,
    "exact_alloc_bytes": 0,
    "exact_live_allocs": 0,
    "exact_live_bytes": 0,
    "fallback_alloc_calls": 0,
    "free_failures": 0,
    "trim_calls": 0,
    "trim_released": 0,
}

_RUNTIME: _CudaHostRuntime | None = None
_RUNTIME_PROBED = False
_FALLBACK_WARNED = False
_LIBC_TRIM: Any = None
_LIBC_PROBED = False


def exact_enabled(environ: Mapping[str, str] | None = None) -> bool:
    '''Return True when exact cudaHostAllocMapped + malloc_trim is on (default off).'''
    env = os.environ if environ is None else environ
    raw = env.get(EXACT_ENV)
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f'{EXACT_ENV} must be exactly "0" or "1" (or unset), got {raw!r}'
    )


def stats() -> dict[str, int]:
    '''Return a snapshot of allocator and malloc_trim counters.'''
    with _LOCK:
        return dict(_STATS)


def live_bytes() -> int:
    '''Exact bytes currently pinned via cudaHostAllocMapped in this process.'''
    with _LOCK:
        return _STATS["exact_live_bytes"]


def reset_stats() -> None:
    '''Reset diagnostic counters (preserves live byte/alloc gauges).'''
    with _LOCK:
        _STATS["exact_alloc_calls"] = 0
        _STATS["exact_alloc_bytes"] = 0
        _STATS["fallback_alloc_calls"] = 0
        _STATS["free_failures"] = 0
        _STATS["trim_calls"] = 0
        _STATS["trim_released"] = 0


def _host_headroom_note() -> str:
    '''Best-effort cgroup/CMA-aware host headroom text for allocation errors.'''
    try:
        from vllm.merlin.kv_host_tier import host_memory

        _, available, source = host_memory()
        return f" (host available {available / float(1 << 30):.2f} GiB via {source})"
    except Exception:
        return ""


class _CudaHostRuntime:
    '''Minimal ctypes binding to libcudart host-mapped allocation calls.'''

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._host_alloc = lib.cudaHostAlloc
        self._host_alloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        self._host_alloc.restype = ctypes.c_int

        self._free_host = lib.cudaFreeHost
        self._free_host.argtypes = [ctypes.c_void_p]
        self._free_host.restype = ctypes.c_int

        self._get_dev_ptr = lib.cudaHostGetDevicePointer
        self._get_dev_ptr.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        self._get_dev_ptr.restype = ctypes.c_int

        self._err_str = lib.cudaGetErrorString
        self._err_str.argtypes = [ctypes.c_int]
        self._err_str.restype = ctypes.c_char_p

        self._get_last_err = lib.cudaGetLastError
        self._get_last_err.argtypes = []
        self._get_last_err.restype = ctypes.c_int

    def _error_text(self, code: int) -> str:
        try:
            raw = self._err_str(code)
            if raw:
                return f"{raw.decode('utf-8', 'replace')} (code={code})"
        except Exception:
            pass
        return f"code={code}"

    def host_alloc_mapped(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p(0)
        rc = self._host_alloc(ctypes.byref(ptr), nbytes, CUDA_HOST_ALLOC_MAPPED)
        if rc != 0 or not ptr.value:
            self._get_last_err()
            note = _host_headroom_note()
            raise RuntimeError(
                f"cudaHostAllocMapped({nbytes} B / {nbytes / float(1 << 30):.3f} GiB) "
                f"failed: {self._error_text(rc)}{note}"
            )
        return int(ptr.value)

    def host_get_device_pointer(self, host_ptr: int) -> int:
        dev_ptr = ctypes.c_void_p(0)
        rc = self._get_dev_ptr(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), 0)
        if rc != 0 or not dev_ptr.value:
            self._get_last_err()
            raise RuntimeError(
                f"cudaHostGetDevicePointer({host_ptr:#x}) failed: {self._error_text(rc)}"
            )
        return int(dev_ptr.value)

    def free_host(self, host_ptr: int) -> bool:
        if not host_ptr:
            return True
        rc = self._free_host(ctypes.c_void_p(host_ptr))
        if rc != 0:
            self._get_last_err()
            logger.warning(
                "pinned_uva: cudaFreeHost(%#x) failed: %s",
                host_ptr,
                self._error_text(rc),
            )
            return False
        return True


def _load_cudart_library() -> ctypes.CDLL | None:
    '''Resolve the already-loaded libcudart shared object in this process.'''
    so_path: str | None = None
    try:
        from vllm.utils.system_utils import find_loaded_library

        so_path = find_loaded_library("libcudart")
    except Exception:
        so_path = None
    if not so_path:
        so_path = os.environ.get("VLLM_CUDART_SO_PATH") or None
    if so_path:
        try:
            return ctypes.CDLL(so_path)
        except OSError:
            return None
    for candidate in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


def _get_runtime() -> _CudaHostRuntime | None:
    global _RUNTIME, _RUNTIME_PROBED
    if _RUNTIME_PROBED:
        return _RUNTIME
    with _LOCK:
        if _RUNTIME_PROBED:
            return _RUNTIME
        lib = _load_cudart_library()
        if lib is not None:
            try:
                _RUNTIME = _CudaHostRuntime(lib)
            except AttributeError:
                _RUNTIME = None
        _RUNTIME_PROBED = True
        return _RUNTIME


class _PinnedHostBlock:
    '''Ownership token for one exact-size cudaHostAllocMapped buffer.'''

    def __init__(self, host_ptr: int, device_ptr: int, nbytes: int) -> None:
        self.host_ptr = host_ptr
        self.device_ptr = device_ptr
        self.nbytes = nbytes

    @property
    def __array_interface__(self) -> dict[str, Any]:
        return {
            "shape": (self.nbytes,),
            "typestr": "|u1",
            "data": (self.host_ptr, False),
            "version": 3,
        }


def _free_unpublished(rt: Any, host_ptr: int, nbytes: int) -> None:
    '''Free a block whose allocation failed after cudaHostAlloc, keeping a failed
    free visible: the leaked bytes stay in the live gauges (as the finalizer
    does) and count in ``free_failures`` instead of vanishing.'''
    freed = False
    try:
        freed = rt.free_host(host_ptr) is not False
    except Exception:
        logger.warning("pinned_uva: cudaFreeHost(%#x) raised during rollback", host_ptr)
    if not freed:
        with _LOCK:
            _STATS["free_failures"] += 1
            _STATS["exact_live_allocs"] += 1
            _STATS["exact_live_bytes"] += nbytes


def _finalize_block(rt: Any, host_ptr: int, nbytes: int) -> None:
    freed = False
    try:
        res = rt.free_host(host_ptr)
        freed = res is not False
    except Exception:
        logger.warning("pinned_uva: cudaFreeHost(%#x) raised in finalizer", host_ptr)
    with _LOCK:
        if freed:
            _STATS["exact_live_allocs"] = max(0, _STATS["exact_live_allocs"] - 1)
            _STATS["exact_live_bytes"] = max(0, _STATS["exact_live_bytes"] - nbytes)
        else:
            _STATS["free_failures"] += 1


def _fallback_pin_memory() -> bool:
    '''Safe pin_memory flag for stock fallback (respects WSL2 guard and CPU hosts).'''
    if not torch.cuda.is_available():
        return False
    try:
        from vllm.utils.platform_utils import is_pin_memory_available

        return bool(is_pin_memory_available())
    except Exception:
        return False


def _is_cuda_pin_supported() -> bool:
    '''Check CUDA platform and WSL2 pinned-memory guard.'''
    if not torch.cuda.is_available():
        return False
    try:
        from vllm.platforms import current_platform
        from vllm.utils.platform_utils import is_pin_memory_available

        return bool(current_platform.is_cuda() and is_pin_memory_available())
    except Exception:
        return False


def _record_fallback() -> None:
    with _LOCK:
        _STATS["fallback_alloc_calls"] += 1


def _empty_host_tensor(
    dims: tuple[int, ...],
    stride_tuple: tuple[int, ...] | None,
    dtype: torch.dtype,
    *,
    pin_memory: bool = False,
) -> torch.Tensor:
    if stride_tuple is not None:
        return torch.empty_strided(
            dims, stride_tuple, dtype=dtype, device="cpu", pin_memory=pin_memory
        )
    return torch.empty(dims, dtype=dtype, device="cpu", pin_memory=pin_memory)


def alloc_pinned_host_tensor(
    shape: Sequence[int],
    dtype: torch.dtype,
    *,
    strides: Sequence[int] | None = None,
    pin_memory: bool = True,
    runtime: Any = None,
    environ: Mapping[str, str] | None = None,
) -> torch.Tensor:
    '''Allocate an exact-size cudaHostAllocMapped CPU tensor with shape/dtype.

    When ``strides`` is provided, preserves dense non-canonical strides (such
    as column-major ``weight.t()`` or degenerate singleton-dimension strides)
    on both the exact and fallback paths. Falls back to stock PyTorch
    allocation when pin_memory is False, MERLIN_PINNED_UVA_EXACT is unset or 0
    (default), the platform is not CUDA, the WSL2 pinned-memory guard
    disables pinning, or libcudart is unavailable.
    '''
    global _FALLBACK_WARNED
    dims = tuple(int(d) for d in shape)
    stride_tuple = None if strides is None else tuple(int(s) for s in strides)
    numel = math.prod(dims)
    if stride_tuple is not None:
        if len(stride_tuple) != len(dims):
            raise ValueError(
                f"pinned_uva: strides length {len(stride_tuple)} != shape length {len(dims)}"
            )
        if any(s < 0 for s in stride_tuple):
            raise ValueError(
                f"pinned_uva: negative stride not supported: {stride_tuple}"
            )
        if numel > 0:
            required_elems = 1 + sum(
                (d - 1) * s for d, s in zip(dims, stride_tuple)
            )
            if required_elems > numel:
                raise ValueError(
                    f"pinned_uva: non-dense strides {stride_tuple} for shape {dims} "
                    f"require {required_elems} elements (> {numel})"
                )
    elem_size = torch.empty((), dtype=dtype).element_size()
    nbytes = numel * elem_size
    if nbytes == 0:
        return _empty_host_tensor(dims, stride_tuple, dtype, pin_memory=False)
    if not pin_memory:
        _record_fallback()
        return _empty_host_tensor(dims, stride_tuple, dtype, pin_memory=False)
    if not exact_enabled(environ):
        _record_fallback()
        return _empty_host_tensor(
            dims, stride_tuple, dtype, pin_memory=_fallback_pin_memory()
        )

    rt = runtime
    if rt is None:
        if not _is_cuda_pin_supported():
            _record_fallback()
            return _empty_host_tensor(
                dims, stride_tuple, dtype, pin_memory=_fallback_pin_memory()
            )
        if not torch.cuda.is_initialized():
            torch.cuda.init()
        rt = _get_runtime()
        if rt is None:
            if not _FALLBACK_WARNED:
                _FALLBACK_WARNED = True
                logger.warning(
                    "pinned_uva: libcudart unavailable; falling back to PyTorch "
                    "pinned host allocator (power-of-two slab rounding)"
                )
            _record_fallback()
            return _empty_host_tensor(dims, stride_tuple, dtype, pin_memory=True)

    host_ptr = rt.host_alloc_mapped(nbytes)
    try:
        device_ptr = rt.host_get_device_pointer(host_ptr)
        block = _PinnedHostBlock(host_ptr, device_ptr, nbytes)
        arr = np.asarray(block)
        if arr.base is not block:
            raise RuntimeError("pinned_uva: numpy view did not retain ownership block")
        base_t = torch.from_numpy(arr).view(dtype)
        tensor = (
            base_t.as_strided(dims, stride_tuple)
            if stride_tuple is not None
            else base_t.view(dims)
        )
        if runtime is None and not tensor.is_pinned():
            raise RuntimeError(
                "pinned_uva: cudaHostAllocMapped buffer was not recognized as "
                "pinned by PyTorch"
            )
    except BaseException:
        _free_unpublished(rt, host_ptr, nbytes)
        raise

    with _LOCK:
        _STATS["exact_alloc_calls"] += 1
        _STATS["exact_alloc_bytes"] += nbytes
        _STATS["exact_live_allocs"] += 1
        _STATS["exact_live_bytes"] += nbytes
    fin = weakref.finalize(block, _finalize_block, rt, host_ptr, nbytes)
    fin.atexit = False
    tensor._merlin_pinned_uva_exact = True  # type: ignore[attr-defined]
    return tensor


def _host_strides(src: torch.Tensor, layout: str) -> tuple[bool, tuple[int, ...] | None]:
    '''(exact_ok, strides) of the host copy a base call site would have made.

    ``strides`` None means a contiguous destination. ``exact_ok`` False means
    base made a non-dense pinned copy (``pin_memory`` of a sliced or expanded
    CPU tensor keeps those strides and its whole storage extent), which an
    exact-size block cannot reproduce; the caller then runs the base copy.
    '''
    if layout == LAYOUT_CONTIGUOUS:
        return True, None
    # torch.empty_like(preserve_format) on the meta device picks the same strides
    # as on cpu: src's own when it is non-overlapping and dense, else the dense
    # strides that keep src's dimension order (an (8, 4) slice with strides
    # (1, 16) gets (1, 8)).
    like = tuple(torch.empty_like(src, device="meta").stride())
    if layout == LAYOUT_LIKE:
        return True, like
    if layout == LAYOUT_PIN_MEMORY:
        # src.to("cpu") copies a non-CPU tensor with empty_like semantics and
        # returns a CPU tensor as is; pin_memory() then keeps those strides.
        if src.device.type != "cpu":
            return True, like
        from vllm.utils.torch_utils import is_non_overlapping_and_dense

        if is_non_overlapping_and_dense(src):
            return True, tuple(src.stride())
        return False, None
    raise ValueError(f"pinned_uva: unknown layout {layout!r} (expected one of {LAYOUTS})")


def copy_to_pinned_host(
    src: torch.Tensor,
    *,
    layout: str = LAYOUT_LIKE,
    pin_memory: bool = True,
    runtime: Any = None,
    environ: Mapping[str, str] | None = None,
) -> torch.Tensor:
    '''Copy src into an exact-size cudaHostAllocMapped CPU tensor.

    ``layout`` is the destination layout the base call site allocated (see the
    LAYOUT_* constants). With the knob off the caller keeps its own base
    expression; this function is only reached with the knob on, and falls back
    to the base copy only for a layout an exact block cannot reproduce.
    '''
    exact_ok, strides = _host_strides(src, layout)
    if not exact_ok:
        _record_fallback()
        host = src.to(device="cpu")
        return host.pin_memory() if pin_memory else host
    host = alloc_pinned_host_tensor(
        src.shape,
        src.dtype,
        strides=strides,
        pin_memory=pin_memory,
        runtime=runtime,
        environ=environ,
    )
    if host.numel() > 0:
        host.copy_(src)
    return host


def copy_to_uva(
    src: torch.Tensor,
    *,
    layout: str = LAYOUT_LIKE,
    pin_memory: bool = True,
    runtime: Any = None,
    environ: Mapping[str, str] | None = None,
    view_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    '''Copy src into exact pinned host memory and return (uva_view, host_tensor).'''
    host = copy_to_pinned_host(
        src, layout=layout, pin_memory=pin_memory, runtime=runtime, environ=environ
    )
    if view_fn is None:
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        view_fn = get_accelerator_view_from_cpu_tensor
    uva = view_fn(host)
    if getattr(host, "_merlin_pinned_uva_exact", False):
        uva._merlin_pinned_uva_exact = True  # type: ignore[attr-defined]
    return uva, host


def to_uva_view(
    src: torch.Tensor,
    *,
    layout: str = LAYOUT_LIKE,
    pin_memory: bool = True,
    runtime: Any = None,
    environ: Mapping[str, str] | None = None,
    view_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    '''Copy src into exact pinned host memory and return its UVA accelerator view.'''
    uva, _ = copy_to_uva(
        src,
        layout=layout,
        pin_memory=pin_memory,
        runtime=runtime,
        environ=environ,
        view_fn=view_fn,
    )
    return uva


def _get_malloc_trim() -> Any:
    global _LIBC_TRIM, _LIBC_PROBED
    if _LIBC_PROBED:
        return _LIBC_TRIM
    with _LOCK:
        if _LIBC_PROBED:
            return _LIBC_TRIM
        if sys.platform.startswith("linux"):
            try:
                libc = ctypes.CDLL(None)
                fn = libc.malloc_trim
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _LIBC_TRIM = fn
            except (OSError, AttributeError):
                _LIBC_TRIM = None
        _LIBC_PROBED = True
        return _LIBC_TRIM


def trim_host_heap(
    *,
    environ: Mapping[str, str] | None = None,
    libc: Any = None,
) -> bool:
    '''Return freed glibc heap arenas to the OS via malloc_trim(0) after load.

    Returns True when glibc reports pages were released, False when unavailable,
    disabled (MERLIN_PINNED_UVA_EXACT unset or 0), or nothing was released.
    Never raises.
    '''
    if not exact_enabled(environ):
        return False
    fn = getattr(libc, "malloc_trim", None) if libc is not None else _get_malloc_trim()
    if fn is None:
        return False
    try:
        released = int(fn(0)) != 0
    except Exception:
        return False
    with _LOCK:
        _STATS["trim_calls"] += 1
        if released:
            _STATS["trim_released"] += 1
    return released


__all__ = [
    "CUDA_HOST_ALLOC_MAPPED",
    "EXACT_ENV",
    "LAYOUTS",
    "LAYOUT_CONTIGUOUS",
    "LAYOUT_LIKE",
    "LAYOUT_PIN_MEMORY",
    "alloc_pinned_host_tensor",
    "copy_to_pinned_host",
    "copy_to_uva",
    "exact_enabled",
    "live_bytes",
    "reset_stats",
    "stats",
    "to_uva_view",
    "trim_host_heap",
]
