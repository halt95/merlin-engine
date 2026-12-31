# Merlin 3.0.3.4 install and release tooling

Merlin 3.0.3.4 builds this checkout on **vLLM 0.35.0**. All recipes under
[`models/`](../models/README.md) share one environment installer and dependency
lock. Engine bundles and per-model engine patch series are historical artifacts.

**The installer and the dependency lock are integrated.**
[`requirements-0.35.lock`](requirements-0.35.lock) holds the exact versions of the
qualified environment with artifact SHA-256 hashes; the closure resolves on
CPython 3.13 / Linux x86_64 with glibc 2.31 or newer (llguidance 1.7.6 ships its x86_64 wheel
only as manylinux_2_31; every other locked wheel needs glibc 2.28 or older). The lock alone needs 2.31; the release engine
wheel's compiled libraries need glibc 2.34, so running Merlin from the wheel needs 2.34 or newer. Install with `--require-hashes`.

| Files | Current behavior |
|---|---|
| [`install-env.sh`](install-env.sh), [`native_load.py`](native_load.py), [`install-0.35.md`](install-0.35.md) | Creates a Python 3.13 venv with uv, installs the hash lock and the FlashInfer tile patch, and installs this checkout with the engine from the release wheel (`MERLIN_WHEEL`) or built for sm_80, sm_86 and sm_89. Checks versions and hashes. `--verify` checks an existing install; both load each native library in its own process (`native_load.py`, skipped where there is no NVIDIA driver); `--check` adds a tile check from a server log. |
| [`requirements-0.35.lock`](requirements-0.35.lock) | Exact pins with SHA-256 hashes (torch 2.14.0, triton 3.8.0, FlashInfer 0.7.6.post1, Transformers 5.20.2 and others) for CPython 3.13 / Linux x86_64. Excludes vllm itself and flashinfer-jit-cache. |
| [`build-wheel.sh`](build-wheel.sh), [`wheel.py`](wheel.py), `merlin-wheel.sha256` | Builds the engine wheel for sm_80, sm_86 and sm_89 from a clean checkout. `merlin-wheel.sha256` names the one wheel a checkout accepts; `install-env.sh` refuses any other. |
| [`apply-flashinfer-patch.sh`](apply-flashinfer-patch.sh), [`check-tile-proof.sh`](check-tile-proof.sh), [`patches/flashinfer-0.7.6.post1/`](patches/flashinfer-0.7.6.post1/README.md) | The FlashInfer 0.7.6.post1 small-query FP8 verify tile. Off after install; launchers select it with `FLASHINFER_SM8X_FP8_SMALLQ=cta32`. The checker confirms every TP rank selected it. |
| [`apply-flashinfer-workload-patch.py`](apply-flashinfer-workload-patch.py) | Opt-in, 27B only, default off: with `MERLIN_FLASHINFER_WORKLOAD_TILE=1`, `install-env.sh` applies FlashInfer patch 0002 (workload-aware tile) after 0001; see the [patch notes](patches/flashinfer-0.7.6.post1/README.md) |

Use Linux x86_64, uv and Git (a clean checkout; a shallow clone is fine for installing and for building
the wheel, which is named after the checkout's commit).
**Installing the release wheel** (`MERLIN_WHEEL`) compiles no native code and needs **GCC/G++ 11 or newer** on the host: serving
JIT-compiles FlashInfer and Triton code with it. GCC 11 and 12 are accepted with a warning (untested; the reference host uses GCC 14).
**A source build** (no `MERLIN_WHEEL`) also needs Python 3.13 headers, Cargo/Rust as selected by `rust-toolchain.toml`, CMake and ninja,
and **GCC/G++ >=13 and C++20** for the native CUDA ops, as enforced by this checkout's
`CMakeLists.txt`; use a host compiler supported by the selected CUDA toolkit.
The [container](../container/README.md) selects GCC/G++ 14. These requirements
apply to sm_80, sm_86 and sm_89; native SASS coverage remains kernel-specific.
The lock pins the CUDA CRT, nvcc, nvJitLink and NVVM wheels to **13.0.88** (CCCL 13.0.85),
matching torch's CUDA 13.0 build.
Other CUDA 13.x drivers (R580 or later) are expected to work through CUDA minor-version compatibility.
See the [installation requirements](install-0.35.md).

The lock is complete: 224 exact pins with SHA-256 hashes, resolved with uv, and
a dry-run `--require-hashes` install resolves. From the repository root:

```bash
curl -fLO https://github.com/halt95/merlin-engine/releases/download/merlin-v3.0.3.4/vllm-0.35.0+merlin3.0.3.4.ab53b6ca2c-cp313-cp313-linux_x86_64.whl
MERLIN_WHEEL="$PWD/vllm-0.35.0+merlin3.0.3.4.ab53b6ca2c-cp313-cp313-linux_x86_64.whl"   bash release/install-env.sh "$PWD/venv"
bash release/install-env.sh --verify "$PWD/venv"
```

Without `MERLIN_WHEEL` the installer compiles the engine (about 1.5 hours on 8 cores).
`release/build-wheel.sh` builds the wheel itself.

Every model family's launcher checks the selected checkout's installed native-source
identity and recorded FlashInfer patch targets. A checkout with no `.build-source`
is refused until `./setup.sh` records the build; older installs without
`.build-native` recover native IDs from the saved source commit when it is
available. The checker uses the current launcher's helper even with an older
checkout. Python-only updates preserve native IDs and keep starting.

For dirty native inputs, the refusal lists the files: commit or remove those
inputs before running `./setup.sh`. Setup alone cannot clear an untracked file.
Source builds can leave untracked files such as a regenerated `rust/Cargo.lock`
or other files under the native source directories; these remain checked rather
than being silently ignored. For Git ownership refusals with container
`--user`, use the checkout owner's UID, or explicitly trust that checkout with
Git's `safe.directory` setting, then retry. The refusal includes Git's error.

For a deliberately unverified install, including a hand-copied or relocated checkout
without Git metadata, verified source-build leftovers, or restricted Git access,
set `MERLIN_SKIP_NATIVE_CHECK=1` in the environment used to launch Merlin
(for example, `MERLIN_SKIP_NATIVE_CHECK=1 merlin serve ...`). Only the exact value
`1` bypasses native-source and FlashInfer provenance checks, with a warning on
every start: stale native code may fail or serve incorrectly. Build-product
checksum checks remain enabled. Unset the variable after repairing provenance
or rebuilding in a usable Git checkout.

The container image is not yet qualified. See [install-0.35.md](install-0.35.md) for the full procedure.

Checkpoint checksum lists live at `models/<model>/checkpoint.sha256`. Run
`sha256sum -c /path/to/checkout/models/<model>/checkpoint.sha256` inside the
downloaded checkpoint directory. Historical engine bundles, combined diffs,
per-model pin sets and package manifests remain at their original release tags.
