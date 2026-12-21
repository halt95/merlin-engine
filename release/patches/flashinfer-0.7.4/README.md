> **Kept for history, not used by this release.** This is the 0.7.4 series. The release installer refuses this wheel pin. The current series is under [`../flashinfer-0.7.6.post1/`](../flashinfer-0.7.6.post1/README.md), which still points here for the build notes.

# FlashInfer 0.7.4: sm_86 FP8 small-q verify tile

This directory ports the 0.7.2.post1 series in `../flashinfer-0.7.2.post1/` to
`flashinfer-python==0.7.4` (wheel SHA-256
`a051a62e09a2738e8b0de47a1944fd2f0f3eff01b728b662141ea660cb09dd32`), the version vLLM main pins,
for the Merlin engine.

| Patch | SHA-256 | Touches |
|---|---|---|
| [0001-sm8x-fp8-smallq-verify-tile-074.patch](0001-sm8x-fp8-smallq-verify-tile-074.patch) | `b4bbacc63baa1209a58df26b16fbc0616deabfa8de488fb13b4ea2c3108a7696` | 5 files |
| [0002-workload-smallq-plan-mode-074.patch](0002-workload-smallq-plan-mode-074.patch) | `3919b7403bfb46fceaae77773f952257181cf81b512f81f3d2b71ecedff2a370` | 6 files, on top of 0001 |

Both apply to the 0.7.4 wheel's package directory with GNU patch `-p1 --fuzz=0` and no offsets,
and reverse cleanly (checked against the PyPI wheel; nothing was built).

## What moved

Upstream changes between 0.7.2.post1 and 0.7.4 in the touched files, and what the port does:

- **`fixed_uniform_q_len` (new planner argument).** `PrefillSplitQOKVIndptr`, `PrefillPlanImpl`,
  `PrefillPlan`, `PrefillPlanWorkspaceSize` and the FA2 `BatchPrefillWithKVCachePlan` /
  `WorkspaceSize` bindings take a new `bool fixed_uniform_q_len` after `uniform_q_len`. 0001's
  `kv_dtype_tag` and 0002's `smallq_mode` / `sm8x_smallq_mode` stay the last arguments, after it.
  The FA2 plan and workspace calls now have **21 and 19** arguments (0.7.2.post1: 20 and 18), so
  0002's `_sm8x_smallq_plan_adapter` arities move to 21 / 19. The new planner rule (no KV split
  past the split budget when `fixed_uniform_q_len`) runs after the tile override, so it counts the
  CTA32 tiles.
- **Decode wrapper.** 0.7.4 passes `uniform_q_len = q_len_per_req` (no longer 0 for q_len 1) and
  `fixed_uniform_q_len = True` on the tensor-core plan paths. 0002's `_sm8x_smallq_plan_kwargs`
  is re-placed on the two plan calls (`plan()` and `fast_decode_plan`) and the workspace call;
  the planner still takes the tile only for q_len 4 or 5.
- **Kernel traits.** 0.7.4 adds the e4m3-Q MMA path (`USE_FP8_MMA`), FP8 token-head scales
  (`USE_TOKEN_HEAD_SF`) and a host-forced repack disable (`FORCE_DISABLE_REPACK`, folded into
  `USE_KV_REPACK`). The 2x2 helpers assume the BF16-Q repack path, so the traits flag
  `kFp8SmallQ2x2` also requires `USE_KV_REPACK && !USE_TOKEN_HEAD_SF && !USE_FP8_MMA`, and the
  paged dispatcher's flag excludes an e4m3 query and token-head scales. For every instantiation
  the 0.7.2.post1 flag selected these extra terms are true, so the tile's kernels are the same.
- **Paged dispatcher occupancy.** 0.7.4 adds the token-head-scale smem terms around
  `num_ctas_per_sm`; 0001's one-CTA rule for the 2x2 layout is re-placed there (paged dispatcher
  only, as before).
- **Kernel instantiation template.** The `cta_tile_q` loop line is unchanged; only the template
  argument list below it gained `use_token_head_sf`, which broke the hunk context.
- **JIT URI.** The batch-prefill URI gained `_token_head_sf`; the Merlin suffix follows it and is
  now `_sm8x074v1` (0001) and `_sm8x074v2` (0001+0002), so no module built from
  the 0.7.0 or 0.7.2 sources is reused.

## Hunks

- 0001: 32 hunks (0.7.2.post1 numbering). Applied unchanged (offsets only): prefill.cuh hunks 2-14 and scheduler.cuh
  hunks 1, 2, 4-7. Re-written: batch_prefill.cu 1-2, the jinja hunk, prefill.cuh 1 and 15 (plus
  the dispatcher flag guard in hunk 14), scheduler.cuh 3 and 8-13, modules.py 1.
- 0002: 25 hunks (0.7.2.post1 numbering). Applied unchanged (offsets only): scheduler.cuh 1, 2, 4; prefill.py 1-3 (then
  the arities edited); decode.py 2-3. Re-written: batch_prefill.cu 1-4, batch_prefill_jit_binding.cu
  1-2, scheduler.cuh 3 and 5-10, decode.py 1, 4, 5, modules.py 1.

## File hashes (for the installers)

`release/apply-flashinfer-patch.sh`, `release/apply-flashinfer-workload-patch.py` and
`release/check-tile-proof.sh` pin 0.7.4 with these values (version, wheel hash, patch paths, marker);
`release/install-env.sh` still checks the 0.33 lock and moves with the hashed 0.35 lock:

| File (package-relative) | pristine 0.7.4 | after 0001 (v1) | after 0001+0002 (v2) |
|---|---|---|---|
| `data/csrc/batch_prefill.cu` | `17721dcc167508162ab7abfd258709a3a399a3c1b8e58998625e7b20e17cd8f9` | `f6d410970940692cc0cedd7def50b1748abe8a6d6e41a62bd65bd3dadd2dfc1e` | `a7af1b83434c26917c708616137f6991b3146897131718e6dc7cf7f04c4b6c95` |
| `data/csrc/batch_prefill_paged_kernel_inst.jinja` | `ec0b92c137872ade7ddf282c2658696578310a6225274602601297685766931e` | `94fcd05a4c6567f12da4bda9963b25d6b75aeb1cd5073251c164076551b2b634` | same as v1 |
| `data/csrc/batch_prefill_jit_binding.cu` | `fe6aab9226ae6ca4dc346e9d4b80bbd510ff10ad755edf5799841722ebd047a0` | same as pristine | `1f56e8b6f7547ab648bbf399a1b526ef1d30dc920aaf8eb2d4e0303d8cd08133` |
| `data/include/flashinfer/attention/prefill.cuh` | `30b27d0b237ee155e25990b11893d5a5b026c86e7f02cf476d6ab5c621d22f72` | `c3388c516cc6321089842c12049518921e3c336bfc6c7522b5749faf37c4dab4` | same as v1 |
| `data/include/flashinfer/attention/scheduler.cuh` | `3c4207fcb75b7569efcb72bc6aa70c00b6d6f3f0939e0b11c3401988d12dc35d` | `26a54874c7b1a5068818d7bdad88c5ad5ae7d9f6e39e13488c7ab11d11690eb7` | `f66181378180eb53b6a2572a0c678743f47206d274e3acd7642012a03d456d6b` |
| `jit/attention/modules.py` | `3d9654947a612675cf76c40c3ca90973ef0790d7eebe473b0eec28e77c002441` | `afcb48239cedc419e6f22d4f001883e974cc61938ae2799d6dea9889b9b8700b` | `618afe132400bc29d9a4a542c2abdf66df170f910543e7bdc5cc27723493f1e3` |
| `decode.py` | `38fecaeff6eef57b2ea48fb8fe0bc06069970999c2edf34b1487ca0fc35edae3` | same as pristine | `1bcd6cd998f3abbfec8ec1c787271b34c22739b3c36cc72e0afee3499821c5de` |
| `prefill.py` | `7dd28922ca85177d03294543d9ef44493627c99c5b4e4b4b49ad3a3bdfcf1c39` | same as pristine | `184184dfb92948600848e102a8a713a3b8846af78600492f4086a3b45eb5aa67` |

## Default off

Unchanged from 0.7.2.post1: installing 0001 leaves the tile off (only
`FLASHINFER_SM8X_FP8_SMALLQ=cta32` enables it), and 0002 is opt-in with the engine knob default 0;
with the knob unset the plan mode stays -1, the legacy path.

## Not yet run

Nothing was compiled or run. A GPU run must: JIT-build the patched FA2 batch-prefill
modules for sm_86 (E4M3 KV, head_dim 256, CTA_TILE_Q 32 and the stock tiles), with and without
0002; run `release/check-tile-proof.sh` once it is re-pinned; check the knob-off path is stock
(no proof line, stock URI suffix only); and re-run the kernel validation and the 27B ITL / GSM8K
cards on this port. The 0.7.2.post1 figures do not carry over.

## CPU-only AOT build

[`aot-build-sm86.py`](aot-build-sm86.py) prebuilds the patched modules on a host without a GPU: nvcc only, with
`FLASHINFER_CUDA_ARCH_LIST=8.6`, the locked CUDA 13.0 toolkit (`<venv>/nvidia/cu13`; a 13.3 system nvcc is
refused, see `release/requirements-0.35.in`) and FlashInfer's own JIT cache layout under `--workspace`, which the
serving host loads when it runs with the same `FLASHINFER_WORKSPACE_BASE`. Run it once per patch state, each from a
venv whose tree hashes as that state (it reuses the sha256 tables of `release/apply-flashinfer-workload-patch.py`):

| Run | Install | Command | URI suffix |
|---|---|---|---|
| without 0002 | `release/apply-flashinfer-patch.sh <venv>` (v1) | `<venv>/bin/python -I release/patches/flashinfer-0.7.4/aot-build-sm86.py --expect v1 --workspace <dir>/v1` | `_sm8x074v1` |
| with 0002 | `<venv>/bin/python -I release/apply-flashinfer-workload-patch.py` (v2) | `<venv>/bin/python -I release/patches/flashinfer-0.7.4/aot-build-sm86.py --expect v2 --workspace <dir>/v2` | `_sm8x074v2` |

Expected modules per run (bf16 query and output, E4M3 KV, int32 indices, head_dim 256, FA2; `<S>` is the URI
suffix of the run; `--dtype-q f16` gives the `f16` names):

- `batch_prefill_with_kv_cache_dtype_q_bf16_dtype_kv_e4m3_dtype_o_bf16_dtype_idx_i32_head_dim_qk_256_head_dim_vo_256_posenc_0_use_swa_False_use_logits_cap_False_f16qk_False<S>_kv_stride_equal`
  (the primary module the tensor-core decode / verify wrapper loads);
- `..._f16qk_False<S>_paged_kv_stride_independent` (its lazily loaded independent-stride paged module);
- `..._f16qk_False<S>` (the public full module).

CTA_TILE_Q 32 and the stock tiles (16, 64, 128) are instantiated in the same artifact at head_dim 256 by 0001's
jinja loop; `FLASHINFER_SM8X_FP8_SMALLQ=cta32` selects the tile at run time. The driver checks all four
instantiations in the generated paged-kernel sources.

Expected files per module, under `<workspace>/.cache/flashinfer/0.7.4/86/`:

- `cached_ops/<module>/<module>.so`, `cached_ops/<module>/build.ninja` and one `.cuda.o` per source below;
- `generated/<module>/`: `batch_prefill_paged_kernel_mask_{0,1,2,3}.cu`, `batch_prefill_config.inc` and
  `batch_prefill_paged.cuh`; for the two full modules also `batch_prefill_ragged_kernel_mask_{0,1,2,3}.cu`,
  `batch_prefill.cu` and `batch_prefill_jit_binding.cu`; for the paged-only module `batch_prefill_paged.cu` and
  `batch_prefill_paged_jit_binding.cu`.

The driver prints `AOT OK <module>` per module and writes `<workspace>/merlin-fi-aot-manifest.json` (patch state,
nvcc release, each module's `.so` sha256 and its exact build and generated file lists). Desk-written; not run yet.

FlashInfer links with `-L$cuda_home/lib64 -lcudart`, and the cu13 wheels ship only `lib/libcudart.so.13` (no
`lib64/`, no unversioned `.so`). The driver therefore makes `<workspace>/.cache/merlin-link/libcudart.so` -> that
`.so.13` and puts the directory on `LIBRARY_PATH` for the build; the venv is not touched. A venv installed by
`release/install-env.sh` already has the `lib64` and unversioned links, which the serving host's runtime JIT uses.

Object names are `<module>_<source stem>.cuda.o` and must fit ext4's 255-byte NAME_MAX. The longest is the
paged-only independent-stride module's `..._paged_kv_stride_independent_batch_prefill_paged_kernel_mask_N.cuda.o`:
248 bytes with the bf16 names (246 f16); the 19-character suffix this port first used made it 257.
