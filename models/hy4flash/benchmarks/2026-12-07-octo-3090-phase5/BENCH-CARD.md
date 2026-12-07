# Hy4 Flash — community bench card, 2026-12-07: 8 x RTX 3090 (Phase 5 kernels & collectives)

> **Provenance.** Community contribution, not maintainer reference-host measurements.
> Host hardware: `1 x AMD EPYC 7532` (32 C / 64 T, single socket, 1 NUMA node, 4 PCIe root complexes), `499 GiB` DDR4 RAM, Ubuntu kernel `7.0.0-44-generic`.
> GPUs: `7 x NVIDIA GeForce RTX 3090` (GA102 PCI `10de:2204`, `24,576 MiB`) + `1 x NVIDIA GeForce RTX 3090 Ti` (GA102 PCI `10de:2203`, `24,564 MiB`), persistent `225 W` cap per GPU, PCIe Gen4 x8 active links, `32,768 MiB` BAR1, no NVLink, all-pairs P2P `OK` (`nvidia-smi topo -p2p r`), `AUTO_TOPO=1` order `0,1,7,8,3,4,5,6` (`PP0 = [GPU 0, GPU 1, GPU 7, GPU 8]` multi-root `NODE`, `PP1 = [GPU 3 (RTX 3090 Ti), GPU 4, GPU 5, GPU 6]` single `PHB` switch).
> Host kernel stack: patched NVIDIA `595.91.07` open kernel modules with P2P; `gpu_unlock` host kernel module loaded.
> Engine: Merlin **3.0.2.4** (`vLLM 0.33.0`, `5f3bd84` + PR train `#20`–`#24` + Phase 5 optimization follow-up commits), row **`hy4flash-octo-3090`** (`TP4 x PP2 + EP4`, `DCP2`, partition `[21, 21]`, `DFly2 K=3` pure BF16 with `use_local_argmax_reduction=true`, `fp8_ds_mla` KV pinned at `8,200,000,000 B`, `CHUNK=4096`, `LPT=512`, `max_model_len=1,048,576`, `max_num_seqs=8`, text-only, `ENGRAM=fp8`).
> Checkpoint: [halt95/Hy4-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin), pinned revision `45a685b169f418b0f8e22867fc631ab68d107610` (`157` files, FP8 Engram tables).
>
> **Scope separation (git-tracked Phase 5 code vs host-local IPC cache & PR #34 warmup dependency):**
> - **Git-tracked Phase 5 additions (`pr/7` + `pr/8` + `pr/9`):**
>   1. `MERLIN_HY4_TARGET_ARGMAX=1` (pure-BF16 vocab-parallel greedy argmax eliminating target `[M, 131K]` logits AllGather).
>   2. Hybrid `MERLIN_HY4_PREFILL_ATTN=1` (with `MERLIN_HY4_SPARSE_PREFILL=1`: runs cuBLAS SWA + DSA dense-prefix GEMM, skips `dsa_prefill_union`, and dispatches compacted sparse prefill for rows `> 64`).
>   3. Bounded grid-stride `_paged_mqa_skip_oob` scorer (`vllm/merlin/hy4_kernels.py` + `compressed_indexer.py`: hoists query decode once per CTA and skips OOB `-inf` stores when `_SELECT_FUSED=1` masks `[0, max_col)`).
>   4. High-occupancy `4w/b16` balanced non-power-of-two sparse/SWA decode (`vllm/merlin/hy4_kernels.py`: `hi_occ` at `t >= 8` sparse / `t >= 12` SWA with `PAD_SPLITS` runtime `SPLITS`, preserving the exact power-of-2 span formula when `SPLITS` is a power of two).
>   5. Extended `sm_86` `hy4_bf16_gemm` routes (`H=8` `TP4+DCP2` `q_absorb`/`o_proj_absorb` BMM and `M=24, 32` `BM=32` linear tiles, 66/112 active strict-bar `>= 5%` routes).
> - **Host-local FlashInfer PCIe IPC autotune cache (`EXP-511`):** Live `exp509..exp529b` measurements also benefited from re-tuning the host's local FlashInfer PCIe IPC workspace cache on `PP0` (`0,1,7,8`) and `PP1` (`3,4,5,6`); that cache lives outside git in the user cache directory.
> - **Zero-JIT dependency (`#34` `warmup.py`):** When `MERLIN_HY4_TARGET_ARGMAX=1` is active, greedy `/v1/chat/completions` clients that request `logprobs` bypass the target-argmax fast path and compile `_resample_kernel` on first use unless `vllm/v1/worker/gpu/warmup.py` from PR `#34` (`greedy=True, logprobs=0`) is applied. Both regimes are reported transparently below: **`exp529_w3_champ_full`** (full `4K..1M` matrix prior to the pow2 split-preservation fix, `0` runtime Triton loads during `speed_bench`) and **`exp529b`** (final code with pow2 split preservation + PR `#34` `warmup.py`, `kl_ppl_gate` `7/7 PASS` + `0` `WARNING` runtime Triton loads across both `kl_ppl_gate` and `speed_bench`).

---

## 1. Phase 5 Baseline & End-to-End Speed Progression (`055de37` -> Phase 5)

Measured quiet on the identical host with `AUTO_TOPO=1` (`0,1,7,8,3,4,5,6`), `KV=8.20 GB` (`3,147,661` tokens = `3.00x 1M`):

### 1.1 Single-stream decode (`c=1`)

| Run ID | `4K` `no_think` tok/s (`ms/step`) | `4K` `high` tok/s (`ms/step`) | `32K` `no_think` tok/s (`ms/step`) | `32K` `high` tok/s (`ms/step`) | `131K` `no_think` tok/s (`ms/step`) |
|---|---:|---:|---:|---:|---:|
| **`exp500_base`** *(Phase 5 start: `055de37` + `AUTO_TOPO=1`)* | 120.8 (18.513) | — | 103.0 (18.754) | 153.4 (18.895) | 101.8 (20.043) |
| **`exp529_w3_champ_full`** *(pre-pow2 fix, full matrix)* | **126.3** (18.186) | **136.9** (18.258) | 116.8 (18.501) | 140.0 (**18.402**) | **116.5** (19.544) |
| **`exp529b_fast`** *(final pow2-preserved + `#34` `warmup.py`)* | 120.9 (**18.183**) | — | **117.3** (**18.428**) | **167.1** (18.609, `acc 3.12`) | 116.1 (**19.445**) |

*(Step latency delta vs `exp500_base`: `4K -1.8%`, `32K -1.7%`, `131K -3.0%`. Vs stock `3.0.2.3` `EXP-001`: `131K` step time `26.57 -> 19.45 ms`, `-26.8%`.)*

### 1.2 Cold prefill & warm prefix reuse

| Mode | Depth | `exp500_base` (`tok/s` / TTFT) | `exp529_w3_champ_full` (`tok/s` / TTFT) | `exp529b_fast` (`tok/s` / TTFT) | Delta vs `exp500_base` |
|---|---|---:|---:|---:|---:|
| Cold prefill | `4K` | 2,223.6 (`1.968 s`, `4,377` tok) | 2,537.9 (`1.722 s`, `4,371` tok) | **2,725.9** (`1.648 s`, `4,493` tok) | **`+14.1% .. +22.6%`** |
| Cold prefill | `32K` | 4,097.1 (`8.905 s`, `36,483` tok) | 4,387.1 (`7.672 s`, `33,656` tok) | **4,416.0** (`8.048 s`, `35,542` tok) | **`+7.1% .. +7.8%`** |
| Cold prefill | `100K` | 4,141.3 (`27.311 s`, `113,103` tok) | **4,466.5** (`24.030 s`, `107,332` tok) | 4,424.4 (`24.258 s`, `107,329` tok) | **`+6.8% .. +7.9%`** |
| Cold prefill | `262K` | *(3,685.7 in `EXP-401-PROD`)* | **3,956.7** (`73.413 s`, `290,475` tok) | — | **`+7.4%` vs `EXP-401-PROD`** |
| Warm follow-up | `32K+512` | `0.729 s` (`35,840/37,084` hit) | `0.817 s` (`32,768/34,296` hit) | **0.710 s** (`34,816/36,133` hit) | `-2.6%` (`exp529b`) |
| Warm follow-up | `100K+512` | `1.243 s` (`112,128/113,694` hit) | `1.153 s` (`106,496/107,943` hit) | **1.147 s** (`106,496/107,936` hit) | **`-7.7%` TTFT** |

### 1.3 Multi-agent concurrency (`c=2..8`, `~16K` prompts)

| Concurrency | Effort | Run ID | Cold prefill agg (`tok/s`) | Pure overlap decode (`tok/s`) | Agg decode (`tok/s`) | Median step gap (ms) | `P95` ITL (ms) | `DFly2` accept len |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| `c=2` | `no_think` | `exp529_w3_champ_full` | 3,875.5 | 212.7 | 218.7 | 22.94 | 24.34 | 2.54 |
| `c=4` | `no_think` | `exp500_base` | 4,165.7 | 369.1 | 338.0 | 27.02 | 27.87 | 2.55 |
| `c=4` | `no_think` | `exp529_w3_champ_full` | 4,449.2 | **408.9** | **401.6** | **25.75** | **26.97** | 2.74 |
| `c=4` | `no_think` | `exp529b_fast` | **4,510.6** | 389.5 | 371.2 | 26.05 | 26.98 | 2.57 |
| `c=6` | `no_think` | `exp529_w3_champ_full` | 4,617.5 | 514.3 | 499.7 | 28.88 | 30.55 | 2.58 |
| `c=8` | `no_think` | `exp500_base` | 4,349.8 | 552.5 | 517.7 | 34.53 | — | — |
| `c=8` | `no_think` | `exp529_w3_champ_full` | 4,754.5 | 624.3 | 562.6 | 31.57 | 32.55 | 2.45 |
| `c=8` | `no_think` | **`exp529b_fast`** | **4,761.9** | **662.4** (**`+19.9%`**) | **625.0** (**`+20.7%`**) | **31.32** (**`-9.3%`**) | 33.03 | 2.53 |
| `c=8` | `high` | `exp529_w3_champ_full` | 4,779.7 | 599.4 | 579.5 | 33.01 | 33.72 | 2.46 |

---

## 2. Long-Context Needles (`131K` to `1M`, `exp529_w3_champ_full`)

Single-occurrence synthetic needles (`temperature=0`, `reasoning_effort="no_think"`, fresh uncached salt per prompt):

| Target depth | Prompt tokens | Cached tokens | TTFT (s) | Prefill `tok/s` | Decode `tok/s` | Retrieved? |
|---|---:|---:|---:|---:|---:|---|
| `131K` | 116,521 | 0 | 26.91 | 4,330.5 | — | `PASS` (`OMEGA-7492-SIGMA`; `exp529b_fast`: `108,604` tok in `24.91 s` = `4,359.6 tok/s`, `PASS`) |
| `512K` | 533,932 | 0 | **162.56** | **3,284.6** | 311.4 | `PASS` (`SIGMA-512K-3819`) |
| `768K` | 801,362 | 0 | **291.35** | **2,750.6** | 828.2 | `PASS` (`DELTA-768K-6402`) |
| **`1M`** | **973,310** | **0** | **392.08** | **2,482.4** | 437.5 | **`PASS`** (`OMEGA-1M-9147`) |

---

## 3. Boot, Memory Floor, Runtime Triton Hygiene & Quality Gate (`kl_ppl_gate`)

- **Boot & KV pool (`exp529_w3_champ_full` / `exp529b`):** `GPU KV cache size: 3,147,661 tokens, Maximum concurrency for 1,048,576 tokens per request: 3.00x`; startup `4m05s` (`133.87 s` init engine) in `exp529_w3_champ_full` and `4m37s` (`164.74 s` init engine with PR `#34` `logprobs=0` warmup) in `exp529b`. All 8 ranks warmed prefill-attention (`2` sigs), indexer (`1` sig including `_paged_mqa_skip_oob`), and prefill+decode (`2` sigs + `PAD_SPLITS`/`hi_occ`) kernels at boot.
- **Runtime Triton Hygiene:**
  - `exp529_w3_champ_full` (all `speed_bench --mode full --include-262k --include-long-needles` requests): **`0` runtime Triton loads**. *(During the subsequent `kl_ppl_gate` probe with `logprobs=True` prior to staging PR `#34`, PP1 compiled `_resample_kernel` `4` times — once per rank.)*
  - `exp529b` (with PR `#34`'s `vllm/v1/worker/gpu/warmup.py` `logprobs=0` pass staged): **`0` `WARNING.*Triton kernel load after warm-up`** across BOTH full `kl_ppl_gate` (`logprobs=True` + `prompt_logprobs`) AND `exp529b_fast`.
- **200 ms `nvidia-smi` Free VRAM Floor (target `>= 524 MiB`):**
  - `exp529_w3_champ_full` (`2,613` samples across `4K..1M` needles & `c=1..8`): **`min_free = 1,525.0 MiB`** (`GPU 4/5`, peak used `22,602 MiB`; `PP0 >= 2,177.0 MiB`).
  - `exp529b_fast` (`399` samples after `kl_ppl_gate` on same boot with `#34` `warmup.py`): **`min_free = 1,277.0 MiB`** (`GPU 4/5`, peak used `22,850 MiB`; `PP0 >= 1,997.0 MiB`).
- **`kl_ppl_gate.py --profile moe-nonbitwise` (`exp529b_kl_gate.json` vs unpatched `3.0.2.4` `main` baseline `kl_baseline_3024_asst.json`):**
  - **Verdict:** **`PASS (7/7 checks)`** (`delta_ppl_pct=True`, `prefill_kl=True`, `prefill_top1=True`, `decode_kl=True`, `decode_top1=True`, `ar_kl=True`, `high_conf_flips=True`).
  - **`overall ΔPPL`:** **`+0.00323%`** (`1.08209` -> `1.082125`, limit `<= 0.15%`).
  - **`Part A` Prefill (`2,369` positions across 19 prompts incl. `4K/32K/131K`):** `mean_kl = 0.009842` (`<= 0.020`), `top1_match = 0.97932` (`>= 0.96`).
  - **`Part B` Continuous `M=1` Decode (`4K/32K/131K`):** `mean_kl = 0.023774` (`<= 0.030`), `top1_match = 0.95238` (`40/42` aligned, `>= 0.90`; `32K` exact `24/24` with `mean_kl = 0.016818`, `131K` aligned `15/24` with `mean_kl = 0.021036`).
  - **`Part C` Deterministic Greedy AR (`8` prompts):** `mean_kl = 0.001597` (`<= 0.005`), `top1_match = 0.98810`, `4/8` exact, **`0` high-confidence flips (`margin > 1.00`)**.
  - *(Note: prior to the pow2 split-preservation fix in `hy4_kernels.py`, `exp529_w3_champ_full` failed Part B `M=1` decode with `decode_mean_kl = 0.032785` and `decode_top1_match = 0.875`; preserving pow2 `span` boundaries restored bitwise pow2 splits at `t=4` and resolved `kl_ppl_gate` to `PASS`.)*

---

## 4. Microbenchmark Highlights (`sm_86` RTX 3090, Standalone Parity)

- **Bounded Skip-OOB Paged MQA (`_paged_mqa_skip_oob`, `exp525_paged_mqa_sweep.json`):** `4K` `+80.8..91.3%` (`24.3 -> 4.66 us` `t=4`, `185.0 -> 16.18 us` `t=32`), `16K` `+68.8..77.9%`, `32K` `+63.1..67.8%`, `131K` `+45.2..47.1%` (`106.0 -> 56.11 us` `t=4`, `408.8 -> 223.9 us` `t=16`); strictly `torch.equal` parity across `NaN`/`inf`/`1e9` OOB poisons and both `mask_topk` and `radix` selectors.
- **High-Occupancy Balanced Non-Pow2 Sparse/SWA Decode (`4w/b16` `hi_occ`, `exp521_sparse_decode_sweep.json`):** Projected 42-layer decode attention `-19.8%` (`t=12`: `2.88 -> 2.31 ms`), `-27.9%` (`t=16`: `3.43 -> 2.47 ms`), **`-39.2%` (`t=24`: `5.60 -> 3.40 ms`)**, **`-38.0%` (`t=32`: `6.53 -> 4.04 ms`)**.
- **`sm_86` `hy4_bf16_gemm` (`BM=32` + `H=8` BMM, `exp522_bf16_gemm_sweep.json`):** Promoted 66/112 active strict-bar `>= 5%` routes across `M=4..32`, including `q_absorb_tp4_dcp2 (8, M, 512, 192): 1` (`+33.2..38.8%`), `o_proj_tp4_dcp2 (8, M, 256, 512): 4` (`+7.3..28.2%`), and `M=24, 32` linear tiles (`+17..79%`).
- **EP4 Marlin W4A16 Mid-Batch Sweep (`exp523_marlin_sweep.json`):** Verified native `bm=8, g=64x128x3` already sits within `~1%` of optimal at `m=2..8` on uniform routing (`bm=16` regresses `-22.6%`); no extra EP4 rule added.
- **Unit & CUDA Parity Tests:** `16 passed in 112.82s` across `test_hy4_kernels_decode.py`, `test_hy4_kernels_prefill.py`, and `test_hy4_bf16_gemm.py` on `RTX 3090`.

---

## 5. 4-Card Non-Regression Smoke (`hy4flash-quad-3090`, `exp529_quad_nonreg`)

Measured with `hy4flash-quad-3090` (`TP2 x PP2 + EP2, DCP2`, `609,398` pool, `GPUS=3,4,5,6` placing `RTX 3090 Ti` on `GPU 3`, active Phase 5 overlay, `0` runtime Triton loads):
- **Speed (`speed_bench --mode fast`):** `T1` cold prefill `1,733.9` (`4K`) / `2,004.7` (`32K`) / `1,948.1` (`100K`) `tok/s` (`+4.8%` vs `qual_3024_hy4_quad_base` `1,913.0 tok/s` at `32K`); `T2` warm `1.379 s` (`32K+512`) / `1.850 s` (`100K+512`); `T3 c=1` `27.74` (`4K nt`) / `26.56` (`32K nt`) / `27.96` (`32K high`) / `27.05` (`131K nt`) `ms/step`; `T4` `c=4` `233.7 ov / 222.2 agg tok/s` (`40.47 ms` gap vs `43.75 ms` `base` and `41.53 ms` `cum15`) and `c=8` `398.5 ov / 363.9 agg tok/s` (`50.08 ms` gap).
- **Sanity & Headroom:** `8/8` coherent, `131K` needle `PASS`, `0` runtime Triton loads. `T5` `min_free = 432.0 MiB` on `GPU 3` (`RTX 3090 Ti`, `24,564 MiB` total / `450 MiB` driver reservation) and `503.0 MiB` on `GPU 5/6` under `100K` + `c=8` + `131K` needle with staged `#34` warmup (on the same `GPUS=3,4,5,6` subset, unpatched `3.0.2.4` `main` `qual_3024_hy4_quad_base` measures `458.0 MiB` on `GPU 3` and `519.0 MiB` on `GPU 5/6` under `qual_smoke` up to `32K`/`c=4`).
