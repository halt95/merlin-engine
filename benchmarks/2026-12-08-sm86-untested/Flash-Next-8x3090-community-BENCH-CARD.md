# Community report (not measured by the maintainers): Qwen3.8-Flash-Next on 8 × RTX 3090 (`sm_86`)

**Merlin version tested: 3.0.3.0 (vLLM 0.35.0).** In 3.0.3.1 the KV pins of these two rows were rounded down to whole KV blocks, with no change to any pool or fit.

> **Provenance.** Community report from [brandon-nuttall](https://github.com/brandon-nuttall). The maintainers did not measure these figures and have no eight-card host, so both rows stay **untested / community-validated** in the registry. The registry does not adopt the `testing` status or the row env words the contributor suggested (`VLLM_MERLIN_PP_DECODE_BALANCE`, no draft-head kernel). It adopts the partitions and the 2,048 chunk the contributor measured, and the engine replay reproduces the two pools exactly.
>
> **Setup.** Run on **Merlin `3.0.3.0`** (`vLLM 0.35.0`, `upstream/main` `67208f3d`, `torch 2.14.0+cu130`, `CUDA 13.0`), keeping the **shipped BF16 draft head** (`target.lm_head` weight-sharing intact; `VLLM_MERLIN_DRAFT_HEAD_KERNEL` unset) and `225 W` per-card power limits. The contributor suggested `testing` (`P2P=on`) for the two **untested** 8-card `sm_86` profiles below; the registry rows stay untested:
> - `fn-octo-3090-tp4pp2` (`TP4xPP2+EP`, `partition=[27, 21]`, `chunk=2048`)
> - `fn-octo-3090-tp2pp4` (`TP2xPP4+EP`, `partition=[13, 12, 12, 11]`, `chunk=2048`)
>
> Hardware: `7 × NVIDIA GeForce RTX 3090` (`24,576 MiB`) + `1 × NVIDIA GeForce RTX 3090 Ti` (`24,564 MiB`), `P2P=on`, PCIe Gen4 x8, `225 W`. The already-`tested` reference rows (`fn-quad-3090`, `fn-swift1.5-quad-3090`, `fn-swift1.5-huihui-quad-3090`, `fn-qwen4-35b-*`) and `fn-quad-20g-sm86` were not changed by these runs.

## 1. Profile & Capacity Summary (Merlin `3.0.3.0` / `vLLM 0.35.0`, `67208f3d`)

| Profile | Layout & `upstream/main` Keys | Mamba Groups (`3.0.3.0` blocks/262K) | `3.0.3.0` Measured Pool (`262K / 131K`) | `3.0.3.0` `min_free` (`speed` / `8 MP`) | `3.0.3.0` `3 x 262K` (`0` Preempt) | Status |
|---|---|---|---|---|---|---|
| `fn-octo-3090-tp4pp2` | `TP4xPP2+EP`, `partition=[27, 21]`, `chunk=2048`, `VLLM_MERLIN_PP_DECODE_BALANCE=1` | `4` (PLE separate; `76` blk/req) | **`2,728,367`** (`10.41x`; `10 / 17`, `792` blk) | **`865.0 MiB`** (`GPU 1`) / **`881.0 MiB`** (`GPU 4`) | **PASS** (`30.34%` peak KV, `105.25s`) | untested in the registry (`testing` suggested for `P2P=on`) |
| `fn-octo-3090-tp2pp4` | `TP2xPP4+EP`, `partition=[13, 12, 12, 11]`, `chunk=2048`, `VLLM_MERLIN_PP_DECODE_BALANCE=0` | `3` (PLE folded on Stage 0; `73` blk/req) | **`4,592,906`** (`17.52x`; `17 / 30`) | **`1,105.0 MiB`** (`GPU 3`) / **`1,105.0 MiB`** (`GPU 3`) | **PASS** (`27.83%` peak KV, `70.94s`) | untested in the registry (`testing` suggested for `P2P=on`) |

## 2. Merlin `3.0.3.0` (`67208f3d`) GPU Verification Matrix

| Profile | `3.0.3.0` Boot Pool (tokens) | Cold Prefill `4K / 32K / 100K / 262K` (`tok/s`) & `262K` TTFT | `c=1` Decode `4K / 32K / 131K` (`off` / `medium`, `ms/step`) | Concurrency `c=8` (`off` / `med`) & `c=16` / `c=20` (`ov/agg`, `gap`) | `fn_acceptance.py` (`7/7`, `3×262K`, `8 MP`, `T6`) | `check-jit` (Stock `67208f3d`) |
|---|---|---|---|---|---|---|
| `fn-octo-3090-tp4pp2` | **`2,728,367`** (`10.41×`) | `5,714.2 / 7,735.3 / 7,826.1 / 7,527.0` (`33.70s`) | `off`: `182.0 / 179.8 / 166.2` (`14.01–14.76ms`); **`med`**: **`236.9 / 224.6 / 238.3`** (`14.16–14.46ms`) | `c=8`: `915.6/663.5 @ 22.90ms` (`med` **`1,072.3/1,034.0`**); `c=16`: `1,352.9/1,109.8 @ 31.69ms`; `c=20`: **`1,417.1/1,160.0 @ 35.74ms`** | **`all_pass=True`**: `7/7`, `3×262K` `0` pre (`30.34%`), `8 MP` `881.0 MiB` (`2.88s`), `T6` `8/8` + `131K PASS` (`16.09s`) | **`0`** during `fn_acceptance` *(85 cold `splitk`/conv hits during `speed_bench`)* |
| `fn-octo-3090-tp2pp4` | **`4,592,906`** (`17.52×`) | **`6,560.7 / 11,759.9 / 12,412.6 / 12,013.3`** (`20.68s`) | `off`: `146.7 / 139.3 / 151.3` (`17.11–17.37ms`); **`med`**: `194.9 / 190.5 / 195.3` (`17.21–17.65ms`) | `c=8`: `741.7/601.4 @ 28.68ms` (`med` `835.8/795.8 @ 30.22ms`); `c=16`: `948.8/811.3 @ 42.97ms`; `c=20`: `1,090.5/818.6 @ 46.04ms` | **`all_pass=True`**: `7/7`, `3×262K` `0` pre (`27.83%`), **`8 MP` `1,105.0 MiB`** (`2.81s`), `T6` `8/8` + `131K PASS` (`9.79s`) | `16` `_qsa_sparse_paged_gqa_splitk_kernel` hits during sweep (`0` post-acc) |

## 3. Historical Reference: Merlin `3.0.2.5` Measured Baseline (`2026-12-08`, `8993711`)

Measured on `7 x RTX 3090 + 1 x RTX 3090 Ti` (`P2P=on`, `225 W`, `vllm-0.33.0+merlin3.0.2.5`, shipped BF16 draft head):

| Profile (`3.0.2.5`) | `3.0.2.5` Pool (`262K / 131K`) | Standalone `3.0.2.5` (`AB c1`, `ms/step` / `AB c8` `ov/agg`, `min_free`) | Opt-In `0`-JIT Suite (`benchmarks/suite` `4K / 131K / 262K`, `262K` cold prefill, `3x262K`, `8 MP`, `kl_ppl_gate`) |
|---|---|---|---|
| `fn-octo-3090-tp4pp2` | `2,879,943` (`10 / 19`, `72` blk/262K) | `211.25` (`14.05 ms`) / `893.4 / 803.3`, `827.0 MiB` free (`+252 MiB` vs `[25, 23]`) | `207.2 / 226.1 / 227.9` (`off`: `158.0 / 157.7 / 190.1`), `7,452 tok/s` (`35.1 s`), `23/23 + 10/10`, `3x262K 0 pre (44.12%)`, `843.0 MiB`, `0.000000` KL / `0` flips |
| `fn-octo-3090-tp2pp4` | `4,789,745` (`17 / 32`, `70` blk/262K) | `174.49` (`16.93 ms`) / `712.5 / 650.5` (`c16` `1,250.7 ov`), `1,137.0 MiB` free (`+244 MiB` vs `[12..12]`) | `179.5 / 193.6 / 186.8` (`off`: `131.8 / 129.6 / 141.1`), `12,319 tok/s` (`21.3 s`), `23/23 + 10/10`, `3x262K 0 pre (26.04%)`, `1,127.0 MiB`, `0.000000` KL / `0` flips |
