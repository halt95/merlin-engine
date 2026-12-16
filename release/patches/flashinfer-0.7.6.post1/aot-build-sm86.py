#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Prebuild the patched FlashInfer 0.7.6.post1 sm_86 FP8 batch-prefill modules on a CPU-only host.

The build host has no GPU, so this builds the JIT modules ahead of time with the target
architecture forced (FLASHINFER_CUDA_ARCH_LIST=8.6): nvcc only, no device and no
CUDA driver needed. The output is FlashInfer's own JIT cache layout, which the
serving host loads unchanged when it is copied to (or mounted at) the same
FLASHINFER_WORKSPACE_BASE:

    <workspace>/.cache/flashinfer/0.7.6.post1/86/cached_ops/<module>/<module>.so
    <workspace>/.cache/flashinfer/0.7.6.post1/86/generated/<module>/...

It is not flashinfer-jit-cache (the release refuses that package: its prebuilt
kernels are the stock sources). Run it with the venv Python of a release install
whose FlashInfer tree is exactly one patch state:

    # 0001 only (the default release install, URI suffix _sm8x076v1)
    release/apply-flashinfer-patch.sh <venv>
    <venv>/bin/python -I release/patches/flashinfer-0.7.6.post1/aot-build-sm86.py \\
        --expect v1 --workspace /srv/fi-aot/v1
    # 0001 + 0002 (the opt-in workload series, URI suffix _sm8x076v2)
    <venv2>/bin/python -I release/apply-flashinfer-workload-patch.py
    <venv2>/bin/python -I release/patches/flashinfer-0.7.6.post1/aot-build-sm86.py \\
        --expect v2 --workspace /srv/fi-aot/v2

Modules (E4M3 KV, head_dim 256, the served q/o dtype, int32 indices, no RoPE,
no sliding window, no soft cap, no fp16 QK reduction; FA2 backend), each built
for the patch state the venv carries:

- the FA2 primary module the tensor-core decode / verify wrapper loads
  (get_batch_prefill_module: equal-stride paged kernels, URI suffix
  ``_kv_stride_equal``);
- its lazily loaded independent-stride paged module
  (``_paged_kv_stride_independent``);
- the public full module (runtime stride dispatch, no surface suffix).

Every module instantiates CTA_TILE_Q 16, 32, 64 and 128 at head_dim 256 (the
jinja loop of patch 0001): the 32-row tile and the stock tiles are one artifact,
and FLASHINFER_SM8X_FP8_SMALLQ=cta32 selects the tile at run time. The driver
checks the generated paged-kernel sources carry all four instantiations.

Writes <workspace>/merlin-fi-aot-manifest.json (module names, .so sha256, the
files under each module's build and generated directories, nvcc release, patch
state) and prints one ``AOT OK <module>`` line per module. Fails closed on a
tree that is not exactly the expected patch state, on a CUDA_HOME whose nvcc is
not CUDA 13.0 (the release target: torch cu130, NVRTC 13.0; a system CUDA 13.3
toolkit is refused), or on a module name or instantiation mismatch.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

VERSION = "0.7.6.post1"
ARCH_LIST = "8.6"
ARCH_DIR = "86"
SUFFIX = {"v1": "_sm8x076v1", "v2": "_sm8x076v2"}
# (generator name in flashinfer.jit.attention.modules, URI surface suffix)
GENERATORS = (
    ("_gen_batch_prefill_primary_module", "_kv_stride_equal"),
    ("_gen_batch_prefill_independent_paged_module", "_paged_kv_stride_independent"),
    ("gen_batch_prefill_module", ""),
)
CTA_TILES = (16, 32, 64, 128)
RELEASE = Path(__file__).resolve().parents[2]


def expected_name(dtype_q: str, state: str, surface: str) -> str:
    return (
        f"batch_prefill_with_kv_cache_dtype_q_{dtype_q}_dtype_kv_e4m3_"
        f"dtype_o_{dtype_q}_dtype_idx_i32_head_dim_qk_256_head_dim_vo_256_"
        "posenc_0_use_swa_False_use_logits_cap_False_f16qk_False"
        f"{SUFFIX[state]}{surface}"
    )


def load_workload_installer():
    """The release's authenticated sha256 tables (apply-flashinfer-workload-patch.py)."""
    path = RELEASE / "apply-flashinfer-workload-patch.py"
    spec = importlib.util.spec_from_file_location("_merlin_fi_workload", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nvcc_release(cuda_home: Path) -> str:
    out = subprocess.run(
        [str(cuda_home / "bin" / "nvcc"), "--version"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    match = re.search(r"release (\d+\.\d+)", out)
    if match is None:
        raise RuntimeError(f"cannot read the nvcc release from {cuda_home}/bin/nvcc")
    return match.group(1)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files_under(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def cudart_link_dir(cuda_home: Path, workspace: Path) -> Path:
    """A private dir holding libcudart.so -> the toolkit's versioned runtime.

    FlashInfer links with ``-L$cuda_home/lib64 -lcudart``; the cu13 wheels ship
    only ``lib/libcudart.so.13`` (no lib64/, no unversioned .so). The link lives
    under the build cache and goes on LIBRARY_PATH for this build only; the
    venv is not touched. A link-time file only, never on the loader path.
    """
    found = sorted((cuda_home / "lib").glob("libcudart.so.[0-9]*"))
    if not found:
        raise SystemExit(f"no libcudart.so.<N> under {cuda_home}/lib")
    target = found[0].resolve()
    link_dir = workspace / ".cache" / "merlin-link"
    link_dir.mkdir(parents=True, exist_ok=True)
    link = link_dir / "libcudart.so"
    if link.is_symlink() or link.exists():
        if link.resolve() == target:
            return link_dir
        link.unlink()
    link.symlink_to(target)
    return link_dir


def check_cta_tiles(generated: Path, name: str) -> None:
    text = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in generated.rglob("*paged*.cu")
    )
    if not text:
        raise RuntimeError(f"{name}: no generated paged-kernel sources under {generated}")
    found = {int(t) for t in re.findall(r"/\*CTA_TILE_Q=\*/(\d+)", text)}
    missing = sorted(set(CTA_TILES) - found)
    if missing:
        raise RuntimeError(f"{name}: CTA_TILE_Q {missing} not instantiated (found {sorted(found)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--expect", choices=("v1", "v2"), required=True,
                        help="patch state the venv's FlashInfer tree must carry")
    parser.add_argument("--workspace", type=Path, required=True,
                        help="FLASHINFER_WORKSPACE_BASE for the built cache")
    parser.add_argument("--dtype-q", choices=("bf16", "f16"), default="bf16",
                        help="query/output dtype (served lanes: bf16)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if sys.prefix == sys.base_prefix:
        raise SystemExit("run with the release venv's Python")
    purelib = Path(__import__("sysconfig").get_path("purelib")).resolve()
    cuda_home = Path(os.environ.get("CUDA_HOME") or purelib / "nvidia" / "cu13")
    release = nvcc_release(cuda_home)
    if release != "13.0":
        raise SystemExit(
            f"CUDA_HOME={cuda_home} has nvcc {release}; the release target is CUDA 13.0 "
            "(torch cu130, NVRTC 13.0): use the locked toolkit at <venv>/nvidia/cu13"
        )

    # Everything FlashInfer reads at import time is fixed before the import.
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_HOME"] = str(cuda_home)
    os.environ["FLASHINFER_CUDA_ARCH_LIST"] = ARCH_LIST
    os.environ["FLASHINFER_WORKSPACE_BASE"] = str(workspace)
    os.environ["MAX_JOBS"] = str(args.jobs)
    os.environ.pop("FLASHINFER_DISABLE_JIT", None)
    os.environ["PATH"] = f"{cuda_home / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    link_dir = cudart_link_dir(cuda_home, workspace)
    os.environ["LIBRARY_PATH"] = os.pathsep.join(
        p for p in (str(link_dir), os.environ.get("LIBRARY_PATH", "")) if p
    )

    installer = load_workload_installer()
    _, package = installer.check_target()  # version, origin, no flashinfer-jit-cache
    state = installer.tree_state(package)
    if state != args.expect:
        raise SystemExit(
            f"FlashInfer tree is {state or 'edited or mixed'}, expected {args.expect}; "
            "install the matching patch state first"
        )

    import torch  # noqa: F401  (CPU torch is enough: nothing touches a device)
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.attention import modules

    dtype_q = torch.bfloat16 if args.dtype_q == "bf16" else torch.float16
    cache = workspace / ".cache" / "flashinfer" / VERSION / ARCH_DIR
    if jit_env.FLASHINFER_JIT_DIR != cache / "cached_ops":
        raise SystemExit(f"FlashInfer JIT dir is {jit_env.FLASHINFER_JIT_DIR}, want {cache}/cached_ops")

    manifest = {
        "flashinfer_version": VERSION,
        "patch_state": state,
        "uri_suffix": SUFFIX[state],
        "cuda_arch_list": ARCH_LIST,
        "nvcc_release": release,
        "cuda_home": str(cuda_home),
        "cudart_link": str((link_dir / "libcudart.so").resolve()),
        "workspace": str(workspace),
        "modules": [],
    }
    for generator, surface in GENERATORS:
        spec = getattr(modules, generator)(
            "fa2", dtype_q, torch.float8_e4m3fn, dtype_q, torch.int32,
            256, 256, 0, False, False, False,
        )
        want = expected_name(args.dtype_q, state, surface)
        if spec.name != want:
            raise SystemExit(f"{generator}: module name {spec.name}, want {want}")
        spec.build(verbose=args.verbose, need_lock=True)
        so = spec.jit_library_path
        if not so.is_file():
            raise SystemExit(f"{spec.name}: build finished without {so}")
        generated = jit_env.FLASHINFER_GEN_SRC_DIR / spec.name
        check_cta_tiles(generated, spec.name)
        manifest["modules"].append(
            {
                "name": spec.name,
                "generator": generator,
                "so": str(so.relative_to(workspace)),
                "so_sha256": sha256(so),
                "build_files": files_under(spec.build_dir),
                "generated_files": files_under(generated),
            }
        )
        print(f"AOT OK {spec.name}")
    out = workspace / "merlin-fi-aot-manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {out}")


if __name__ == "__main__":
    main()
