# Merlin 3.0.2.5 install and release tooling

Merlin 3.0.2.5 builds this checkout on **vLLM 0.33.0**. All recipes under
[`models/`](../models/README.md) share one environment installer and dependency
lock. Engine bundles and per-model engine patch series are historical artifacts.

**The installer and the dependency lock are integrated.**
[`requirements-0.33.lock`](requirements-0.33.lock) holds the exact versions of the
qualified environment with artifact SHA-256 hashes; the closure resolves on
CPython 3.13 / Linux x86_64 with glibc 2.31 or newer (llguidance 1.7.6 ships its x86_64 wheel
only as manylinux_2_31; every other locked wheel needs glibc 2.28 or older). The lock alone needs 2.31; the release engine
wheel's compiled libraries need glibc 2.34, so running Merlin from the wheel needs 2.34 or newer. Install with `--require-hashes`.

| Files | Current behavior |
|---|---|
| [`install-env.sh`](install-env.sh), [`install-0.33.md`](install-0.33.md) | Creates a new Python 3.13 venv with uv, installs the single hash lock, applies the FlashInfer tile patch and installs this checkout editable with no dependency resolution or build isolation, taking the compiled engine from the release wheel (`MERLIN_WHEEL`) or building it for sm_80, sm_86 and sm_89. Verifies the checkout's commit and tree identity, source/import identity, dependency versions and native product hashes. Creates CUDA library links and the launcher build-product markers. `--verify` checks an existing install; `--check` adds live tile selection proof from a server log. |
| [`requirements-0.33.lock`](requirements-0.33.lock) | Exact serving, CUDA toolkit and build-tool pins, including torch 2.14.0, triton 3.8.0, FlashInfer 0.7.2.post1, humming-kernels 0.1.19, Pillow 13.0.0, Transformers 5.20.2 and instanttensor 0.2.2. Every package carries artifact SHA-256 hashes; the closure resolves on CPython 3.13 / Linux x86_64. Excludes vllm itself and flashinfer-jit-cache. |
| [`build-wheel.sh`](build-wheel.sh), [`wheel.py`](wheel.py), `merlin-wheel.sha256` | The engine wheel: one native build for sm_80, sm_86 and sm_89 from a clean HEAD against the release lock, with build-host paths mapped out and audited (`wheel.py audit`). The 3.0.2.5 wheel (`vllm-0.33.0+merlin3.0.2.5.ed77c70e36`) is a repack of the native build made at commit ed77c70e36 (glibc 2.34 floor): its compiled CUDA libraries are that build's, byte for byte, no native source (csrc, setup.py, CMake, Rust) differs between that commit and the release commit, and the Python files and `licenses/` are the release commit's. `merlin-wheel.sha256` names the one wheel a checkout accepts; `install-env.sh` refuses any other wheel, and one whose commit's native sources differ from the checkout's. |
| [`apply-flashinfer-patch.sh`](apply-flashinfer-patch.sh), [`check-tile-proof.sh`](check-tile-proof.sh), [`patches/flashinfer-0.7.2.post1/`](patches/flashinfer-0.7.2.post1/README.md) | Version-specific 0.7.2.post1 small-query FP8 verify tile (a port of the 0.7.0.post1 series, kept under `patches/flashinfer-0.7.0.post1/` for history). Checks pristine/patched hashes, serializes idempotent application and uses JIT suffix `_sm8x_smallq_072_v1`. Installation leaves the knob off; launchers select it with `FLASHINFER_SM8X_FP8_SMALLQ=cta32`. The proof checker requires a current-boot selection line for every TP rank after a completed MTP request; it does not prove numerical correctness. |
| [`apply-flashinfer-workload-patch.py`](apply-flashinfer-workload-patch.py) | Opt-in, 27B only, default off: with `MERLIN_FLASHINFER_WORKLOAD_TILE=1`, `install-env.sh` applies FlashInfer patch 0002 (workload-aware tile) after 0001; see the [patch notes](patches/flashinfer-0.7.2.post1/README.md) |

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
Reference host: NVIDIA driver 610.43.02 (reports CUDA 13.3). The release lock selects a matched CUDA 13.0 toolkit (nvcc, crt, nvvm, nvJitLink 13.0.88, cccl 13.0.85, runtime 13.0.96, the pair torch 2.14.0 cu130 ships with); the 3.0.0 release wheel was served on it by every recipe (2026-10-20); the 3.0.2 wheel was served on it on 2026-11-04 by Flash-Next, Qwen3.8-27B (1, 2 and 4 GPUs), Nemotron 3.5 Super VL and Ornith 1.5, each with a 262K request. Other CUDA 13.x drivers (R580 or later) are expected to work through CUDA minor-version compatibility, but are untested.
See the [installation requirements](install-0.33.md).

The lock is complete: 223 exact pins with SHA-256 hashes, resolved with uv, and
a dry-run `--require-hashes` install resolves. From the repository root:

```bash
curl -LO https://github.com/halt95/merlin-engine/releases/download/merlin-v3.0.2.5/vllm-0.33.0+merlin3.0.2.5.ed77c70e36-cp313-cp313-linux_x86_64.whl
MERLIN_WHEEL="$PWD/vllm-0.33.0+merlin3.0.2.5.ed77c70e36-cp313-cp313-linux_x86_64.whl"   bash release/install-env.sh "$PWD/venv"
bash release/install-env.sh --verify "$PWD/venv"
```

Without `MERLIN_WHEEL` the installer compiles the engine (about 1.5 hours on 8 cores).
`release/build-wheel.sh` builds the wheel itself.

Every model family's launcher checks the selected TREE's installed native-source
identity and recorded FlashInfer patch targets. A tree with no `.build-source`
is refused until `./setup.sh` records the build; older installs without
`.build-native` recover native IDs from the saved source commit when it is
available. The checker uses the current launcher's helper even with an older
TREE. Python-only updates preserve native IDs and keep starting.

For dirty native inputs, the refusal lists the files: commit or remove those
inputs before running `./setup.sh`. Setup alone cannot clear an untracked file.
Source builds can leave untracked files such as a regenerated `rust/Cargo.lock`
or other files under the native source directories; these remain checked rather
than being silently ignored. For Git ownership refusals with container
`--user`, use the checkout owner's UID, or explicitly trust that checkout with
Git's `safe.directory` setting, then retry. The refusal includes Git's error.

For a deliberately unverified install, including a hand-copied or relocated TREE
without Git metadata, verified source-build leftovers, or restricted Git access,
set `MERLIN_SKIP_NATIVE_CHECK=1` in the environment used to launch Merlin
(for example, `MERLIN_SKIP_NATIVE_CHECK=1 merlin serve ...`). Only the exact value
`1` bypasses native-source and FlashInfer provenance checks, with a warning on
every start: stale native code may fail or serve incorrectly. Build-product
checksum checks remain enabled. Unset the variable after repairing provenance
or rebuilding in a usable Git checkout.

A fresh install from the 3.0.0 release wheel on the 0.32 lock was verified on the reference host and on
a second host with 4× RTX 4090 (2026-10-20); a fresh install from the 3.0.2.1 release wheel on this lock passed on the reference host (2026-11-12: install, verify and identity checks); a fresh install from the 3.0.2.2 release wheel on this lock passed on a 4× RTX 3090 host (2026-11-21: clean clone of tag `merlin-v3.0.2.2`, setup with no Hugging Face token, ENVIRONMENT VERIFIED, boot and requests OK);
a fresh install from the 3.0.2.3 release wheel on this lock passed on a CPU-only host (2026-11-28: the release wheel installed on the CPU-only build host, `--verify` printed ENVIRONMENT VERIFIED, and `ldd` and import checks on Ubuntu 22.04 (glibc 2.35) passed; no GPU, no model boot);
a fresh install from the 3.0.2.5 release wheel passed on 2 x RTX 3090 (2026-12-07: `--verify` passed, `merlin pull` verified the checkpoint and the DFlash2 drafter, a bare `merlin serve` was ready in 676 s with its cold kernel compile, serving 10 seats, a 4,096 chunk, DFlash2 and a 1,596,516-token pool; chat, streaming, tool calls and the `--spec mtp` opt-out OK); a fresh install from the 3.0.2.4 release wheel on this lock was tested on 2026-12-04 on 4x RTX 3090 (Ubuntu, `env -i`, fresh HOME, no Hugging Face token): Qwen4-35B-A3B on 2x RTX 3090 (setup, verify (92 files), serve (ready in 6 min 22 s, 1M context), chat OK) and Inkling 2 Mini on 4x RTX 3090 (setup, verify (12 files), serve (ready in 3 min 43 s), chat OK), with the models from local copies (`--models-dir`) matching the pinned checksums and the wheel from a local file (`MERLIN_WHEEL`);
the container image is not yet qualified. A tile
hash check or import check does not replace a successful model request and the
separate live tile proof. See [install-0.33.md](install-0.33.md) for the full
procedure.

Checkpoint checksum lists live at `models/<model>/checkpoint.sha256`. Run
`sha256sum -c /path/to/checkout/models/<model>/checkpoint.sha256` inside the
downloaded checkpoint directory. Historical engine bundles, combined diffs,
per-model pin sets and package manifests remain at their original release tags.
