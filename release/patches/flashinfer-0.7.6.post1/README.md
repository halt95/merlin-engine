# FlashInfer 0.7.6.post1: sm_86 FP8 small-q verify tile

This directory ports the 0.7.4 series in `../flashinfer-0.7.4/` to `flashinfer-python==0.7.6.post1`
(wheel SHA-256 `f5b75b707a27f4efd876ea3557d82411110d376acca1d0239355553b7d6c3608`), the version vLLM
v0.35.0 pins (`requirements/cuda.txt`, vllm#71868), for the Merlin 3.0.3.2 engine.

| Patch | SHA-256 | Touches |
|---|---|---|
| [0001-sm8x-fp8-smallq-verify-tile-076.patch](0001-sm8x-fp8-smallq-verify-tile-076.patch) | `dbe2681127bd7cff8925c846329470492c15bbc1ec5c5076587c6b50b7825396` | 5 files |
| [0002-workload-smallq-plan-mode-076.patch](0002-workload-smallq-plan-mode-076.patch) | `a0e416b06edccad9de90b06b96cc7b9a8da53e9e3177bf4eaa4765e7760c2e31` | 6 files, on top of 0001 |

Both apply to the 0.7.6.post1 wheel's package directory with GNU patch `-p1 --fuzz=0` and no offsets,
and reverse cleanly to the pristine wheel (checked against the PyPI wheel).

## Dropped patches

None. 0.7.6.post1 does not carry the fix of either patch: between 0.7.4 and 0.7.6.post1 the touched files
changed only for Windows portability (see below), and `batch_prefill.cu`, `batch_prefill_jit_binding.cu` and
`prefill.cuh` are byte-identical to 0.7.4 (same pristine sha256). No CTA_TILE_Q 32 instantiation at head_dim
256, no FP8 2x2 small-q layout and no small-q plan mode exist upstream.

## What moved (0.7.4 -> 0.7.6.post1, touched files only)

- **`batch_prefill_paged_kernel_inst.jinja`.** The `cta_tile_q` list moved out of the `for` line into
  `{% set cta_tiles = ... %}`, with a new `instantiate_all_cta_tiles` branch (true on Windows only, where MSVC
  needs all four tiles). 0001's jinja hunk is re-written on the `set` line: same rule as before (add 32 when
  head_dim_qk = head_dim_vo = 256), the Windows branch unchanged.
- **`jit/attention/modules.py`.** 0.7.6 adds `_WINDOWS_URI_TOKENS` / `_uri()` (identity on Linux) and wraps every
  URI in `_uri(...)`; it also passes `instantiate_all_cta_tiles` to the two paged-kernel templates. 0001's suffix
  hunk is unchanged in content but now anchored at line 471 (0.7.4: 434). With the old line number GNU patch lands
  the hunk on the identical tail of `get_single_prefill_uri` (line 411), which would tag the wrong module: the
  port pins the exact line. The suffix is now `_sm8x076v1` (0001) and `_sm8x076v2` (0001+0002), so no module
  built from the 0.7.0, 0.7.2 or 0.7.4 sources is reused.
- **`scheduler.cuh`.** Windows casts (`#ifdef _WIN32` around `vec_size`, `(int64_t)1L`, unsigned `max`) shift
  0001's hunks 2-13 and 0002's hunks by 12 lines; content unchanged.
- **`decode.py`, `prefill.py`.** Large upstream changes elsewhere, none in the plan call sites 0002 touches:
  the FA2 `plan` / `workspace_size` bindings still take 21 / 19 arguments (the C++ binding sources are
  unchanged), the tensor-core decode paths still pass `fixed_uniform_q_len = True`, and the call-site layout is
  the same (decode: `module.workspace_size(*args)`, two tensor-core `plan(*args)` calls; prefill: the two
  `SimpleNamespace(plan=..., workspace_size=...)` returns). 0002 applies with offsets only; its arity comment
  now names 0.7.6.post1.

Hunk counts are unchanged: 0001 32 hunks, 0002 25 hunks.

## File hashes (for the installers)

`release/apply-flashinfer-patch.sh` (five 0001 files), `release/apply-flashinfer-workload-patch.py` (all eight),
`release/install-env.sh` (the v1 verify) and `release/check-tile-proof.sh` pin 0.7.6.post1 with these values:

| File (package-relative) | pristine 0.7.6.post1 | after 0001 (v1) | after 0001+0002 (v2) |
|---|---|---|---|
| `data/csrc/batch_prefill.cu` | `17721dcc167508162ab7abfd258709a3a399a3c1b8e58998625e7b20e17cd8f9` | `f6d410970940692cc0cedd7def50b1748abe8a6d6e41a62bd65bd3dadd2dfc1e` | `a7af1b83434c26917c708616137f6991b3146897131718e6dc7cf7f04c4b6c95` |
| `data/csrc/batch_prefill_paged_kernel_inst.jinja` | `e75cd7f367e95c4a8a208b35766c31491c6c0e60e36c2037ad4acccbb005e7c1` | `3fbbcab540c6be8db45aeb68fa3d0229e69025e506653e50fa2b7b71ea2a601d` | same as v1 |
| `data/csrc/batch_prefill_jit_binding.cu` | `fe6aab9226ae6ca4dc346e9d4b80bbd510ff10ad755edf5799841722ebd047a0` | same as pristine | `1f56e8b6f7547ab648bbf399a1b526ef1d30dc920aaf8eb2d4e0303d8cd08133` |
| `data/include/flashinfer/attention/prefill.cuh` | `30b27d0b237ee155e25990b11893d5a5b026c86e7f02cf476d6ab5c621d22f72` | `c3388c516cc6321089842c12049518921e3c336bfc6c7522b5749faf37c4dab4` | same as v1 |
| `data/include/flashinfer/attention/scheduler.cuh` | `8e276a004d1c0615e0956c77544ced8aa4f7f1be33dd93bea537f3f8c43ff328` | `664da8d68913333bb174395b08e7826f7de15207a8a38ff5bc9388478eeb1eb2` | `f40b9b0ae82ec3b5dd5c4b80f3d46aeb4d570ff9a024fdb89ccd12bf260743f5` |
| `jit/attention/modules.py` | `d55b5005b722a94bc666d11b0baf7b7f89c72c89abd25e90125b3cae4d778937` | `e841e0d5b1017f15c45bc85bf7048f381a5a3ede4a40602ddd581da10362773d` | `aa0b00b442e06d18ad262db31a1724db8a8e12f6ed3c373f4d02bc67815c0259` |
| `decode.py` | `965fbf3addd75e1adfc7fec72a42ee3d8c723c15354f64b962e3a9f13892e28a` | same as pristine | `72393b6604f31e3b030bd79b0ca73f6aa70ad54baf474004acce6ef09eeb4266` |
| `prefill.py` | `c6e5c12f8b9ef3586b9c19a365a856d2845ba0faccf00c134d2b67c07a8d9b96` | same as pristine | `b1082e6dce75b651bd65e87929be01d15f682094cc515eb70848ce35d0e9126b` |

The device-code files `batch_prefill.cu` and `prefill.cuh` hash the same as the 0.7.4 port in all three states.

## Default off

Unchanged from 0.7.4: installing 0001 leaves the tile off (only `FLASHINFER_SM8X_FP8_SMALLQ=cta32` enables it),
and 0002 is opt-in (`MERLIN_FLASHINFER_WORKLOAD_TILE=1`, engine knob default 0); with the knob unset the plan mode
stays -1, the legacy path.

## NAME_MAX and cudart (re-checked for 0.7.6.post1)

- Object names are still `<module>_<source stem>.cuda.o` on Linux (`jit/cpp_ext.py`; the new `_uri()` shortening
  and `ninja_path` escaping are Windows-only). `_sm8x076v1/v2` is as long as `_sm8x074v1/v2`, so the longest name,
  the paged-only independent-stride module's `..._paged_kv_stride_independent_batch_prefill_paged_kernel_mask_N.cuda.o`,
  stays 248 bytes with the bf16 names (246 f16), under ext4's 255.
- 0.7.6.post1 still links Linux modules with `-L$cuda_home/lib64 -L$cuda_home/lib64/stubs -lcudart`, so
  `aot-build-sm86.py` keeps its private `libcudart.so` -> `lib/libcudart.so.13` link on `LIBRARY_PATH`. The JIT
  cache path is now `<workspace>/.cache/flashinfer/0.7.6.post1/86/` (the version directory follows
  `flashinfer.__version__`; Linux layout otherwise unchanged).

## CPU-only AOT build

[`aot-build-sm86.py`](aot-build-sm86.py) is the 0.7.4 driver with the version, suffixes and paths moved to
0.7.6.post1; usage, expected modules and manifest are as in `../flashinfer-0.7.4/README.md`, with `_sm8x076v1` /
`_sm8x076v2` as the URI suffixes and `.cache/flashinfer/0.7.6.post1/86/` as the cache directory.

## Not yet run

GPU work: the sm_86 kernel validation and `release/check-tile-proof.sh` on a reference host, the knob-off stock check,
and the 27B ITL / GSM8K cards on this port. The 0.7.4 and 0.7.2.post1 figures do not carry over.
