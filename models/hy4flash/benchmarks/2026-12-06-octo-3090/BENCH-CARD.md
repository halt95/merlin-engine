# Hy4 Flash — community bench card, 2026-12-06: 8 x RTX 3090 (octo P2P)

> **Provenance.** Community contribution, not maintainer reference-host measurements.
> Host hardware: `1 x AMD EPYC 7532` (32 C / 64 T, single socket, 1 NUMA node, 4 PCIe root complexes), `499 GiB` DDR4 RAM, Ubuntu kernel `7.0.0-44-generic`.
> GPUs: `7 x NVIDIA GeForce RTX 3090` (GA102 PCI `10de:2204`, `24,576 MiB`, vBIOS `94.02.42.80.AD`, `94.02.42.00.F1`, `94.02.32.00.02`, `94.02.4B.00.0B`) + `1 x NVIDIA GeForce RTX 3090 Ti` (GA102 PCI `10de:2203`, `24,564 MiB`, vBIOS `94.02.A0.00.01`), persistent `225 W` cap per GPU, PCIe Gen4 x8 active links (`~12.3 GB/s` unidirectional P2P), `32,768 MiB` BAR1, no NVLink, all-pairs P2P `OK` (`nvidia-smi topo -p2p r`), `PHB`/`NODE` multi-root-complex topology; the `2026-12-05` quiet and `2026-12-06` live acceptance boots ran in input PCIe order `CUDA_VISIBLE_DEVICES=0,1,3,4,5,6,7,8` (`PP0 = [GPU 0, GPU 1, GPU 3 (RTX 3090 Ti), GPU 4]`, `PP1 = [GPU 5, GPU 6, GPU 7, GPU 8]`), prior to wiring `_topology(plan)` into `host_phase()` for `hy4flash` in PR `#20` (where `AUTO_TOPO=1` selects `0,1,7,8,3,4,5,6` to place the pure-`PHB` 4-GPU clique + `RTX 3090 Ti` on `PP1`).
> Host kernel stack: patched NVIDIA `595.91.07` open kernel modules with P2P; `gpu_unlock` host kernel module loaded.
> Engine: Merlin **3.0.2.4** (`vLLM 0.33.0`, upstream base `5f3bd84` + PR train `#20`–`#24`), row **`hy4flash-octo-3090`** (`TP4 x PP2 + EP4`, `DCP2`, partition `[21, 21]`, `DFly2 K=3` with `use_local_argmax_reduction=true`, `fp8_ds_mla` KV pinned at `8,200,000,000 B`, `CHUNK=4096`, `LPT=512`, `max_model_len=1,048,576`, `max_num_seqs=8`, text-only, `ENGRAM=fp8` `~60.2 GiB` pinned host RAM).
> Checkpoint: [halt95/Hy4-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin), pinned revision `45a685b169f418b0f8e22867fc631ab68d107610` (`157` files, FP8 Engram tables).
>
> **Session separation (read timings with this):**
> - **Quiet-host runs (`2026-12-05`, 0 co-tenants):** Boot/KV-pool capture, `EXP-401-PROD` speed/latency/long-needle soak, `0`-JIT log check, and `kl_ppl_gate` + 4-way empirical controls were measured on an idle, clean container boot (`2026-12-05`). Comparison rows (`EXP-001` stock `3.0.2.3` and standalone unpatched `3.0.2.4` `main`) were also measured quiet (`2026-12-04`).
> - **Live co-tenant acceptance gates (`2026-12-06`):** The 5-of-5 text/thinking/tool/streaming smoke, `3 x 262K` simultaneous KV residency check, and true `1,046,011`-token `1M` acceptance needle ran sequentially against the uninterrupted endpoint while serving live traffic (`4–8` concurrent requests running, `0–6` waiting). Following the `2026-12-06T09:20:35Z` reboot with `AUTO_TOPO=1`, a follow-up live `262K c=1` decode probe (`262,142` tokens alongside `4–7` concurrent requests) and `merlin doctor` (`STATUS FULL-MODEL RUNS PASSED`, exit `0`) completed cleanly.

---

## 1. Single-stream decode (`c=1`, quiet host, `2026-12-05`)

Client-timed single-stream SSE decode (`temperature=0`, `256` output tokens per send, fresh uncached prompt) across `reasoning_effort="no_think"` and `"high"`:

| Prompt class | Prompt tokens | Effort | Decode `tok/s` | `ms/tok` | `ms/step` | Median ITL (ms) | P95 ITL (ms) | `DFly2` accept len (tok/step) | Cold TTFT (s) | Prefill `tok/s` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4K` | `4,265` | `no_think` | **117.41** | 8.517 | **18.562** | 18.559 | 18.884 | 2.197 | 2.037 | 2,093.6 |
| `4K` | `4,376` | `high` | **155.35** | 6.437 | **18.653** | 18.670 | 19.031 | 2.898 | 2.007 | 2,180.3 |
| `32K` | `35,551` | `no_think` | **126.28** | 7.919 | **18.872** | 18.970 | 19.385 | 2.393 | 8.841 | 4,021.0 |
| `32K` | `35,542` | `high` | **163.54** | 6.115 | **19.016** | 19.178 | 19.616 | 3.110 | 8.815 | 4,032.0 |
| `131K` | `140,976` | `no_think` | **101.07** | 9.894 | **20.024** | 20.487 | 20.928 | 2.024 | 35.002 | 4,027.6 |

### Live Co-Tenant `262K` Single-Stream Probe (`2026-12-06T10:30Z`, `AUTO_TOPO=1`)

Measured uncached (`262,142` prompt tokens, `cached_tokens=0`) on the `2026-12-06T09:20:35Z` `AUTO_TOPO=1` boot while serving `4 -> 7` concurrent live client requests:
- **Decode & Prefill:** **`66.15 tok/s`** (`15.118 ms/tok` client ITL, `44.009 ms` median step gap), cold TTFT **`90.997 s`** (`2,880.8 tok/s` shared prefill). *(Server-wide Prometheus draft counters are shared across active co-tenants and are omitted here.)*
- **Residency & Margin:** `preemptions_delta = 0.0`; `200 ms` free VRAM floor **`897.0 MiB`** (`GPU 4/5` on `PP1`; `PP0` `[0,1,7,8]` `1,889–1,953 MiB` free, `PP1` `[3,4,5,6]` `897–961 MiB` free).

### Side-by-Side Comparison vs Stock `3.0.2.3` (`EXP-001`) & Unpatched `3.0.2.4` `main`
- **vs Stock `3.0.2.3` (`EXP-001`, quiet `2026-12-04`, same `225 W` hardware, `8.25 GB` pin):**
  - `4K no_think`: `90.7 tok/s (25.80 ms/step)` -> **`117.4 tok/s (18.56 ms/step)`** (**`+29.4%` tok/s / `-28.1%` step time**).
  - `4K high`: `101.7 tok/s (25.84 ms/step)` -> **`155.3 tok/s (18.65 ms/step)`** (**`+52.7%` tok/s / `-27.8%` step time**).
  - `32K no_think`: `79.1 tok/s (26.00 ms/step)` -> **`126.3 tok/s (18.87 ms/step)`** (**`+59.7%` tok/s / `-27.4%` step time**).
  - `32K high`: `103.2 tok/s (26.01 ms/step)` -> **`163.5 tok/s (19.02 ms/step)`** (**`+58.5%` tok/s / `-26.9%` step time**).
  - `131K no_think`: `75.0 tok/s (26.57 ms/step)` -> **`101.1 tok/s (20.02 ms/step)`** (**`+34.8%` tok/s / `-24.6%` step time**).
- **vs Standalone Unpatched `3.0.2.4` `main` (`qual_3024_hy4_octo_base`, `4K/16K` `no_think`, `128` tok):** `86.6 (24.06 ms)` / `84.8 tok/s (24.15 ms)` on `main` vs `110.7 (18.22 ms)` / `108.9 tok/s (18.51 ms)` on `cum15_default` (**`-23.4%..-24.3%` step time**).

---

## 2. Cold prefill & warm prefix reuse (quiet host, `2026-12-05`)

Single salted request (`16` output tokens, `reasoning_effort="no_think"`) for cold depths, plus `+512`-token follow-ups on cached prefixes:

| Mode | Depth | Prompt tokens | Cached tokens | TTFT (s) | Cold / Uncached prefill `tok/s` | Stock `3.0.2.3` (`EXP-001`) | Delta vs `3.0.2.3` |
|---|---|---:|---:|---:|---:|---:|---:|
| Cold prefill | `4K` | `4,491` | `0` | **2.010** | **2,234.6** | `1,726.9 tok/s` (`2.379 s`) | **`+29.4%`** |
| Cold prefill | `32K` | `36,489` | `0` | **8.963** | **4,070.9** | `2,876.8 tok/s` (`11.198 s`) | **`+41.5%`** |
| Cold prefill | `100K` | `113,105` | `0` | **27.283** | **4,145.7** | `2,687.6 tok/s` (`37.006 s`) | **`+54.3%`** |
| Cold prefill | `262K` | `298,043` | `0` | **80.865** | **3,685.7** | `2,081.8 tok/s` (`125.949 s`) | **`+77.0%`** |
| Warm follow-up | `32K+512` | `37,126` | `35,840` (`96.54%`) | **0.834** | 1,541.8 *(1,286 uncached)* | `1.198 s` | **`-30.4%` TTFT** |
| Warm follow-up | `100K+512` | `113,729` | `112,128` (`98.59%`) | **1.328** | 1,205.8 *(1,601 uncached)* | `1.421 s` | **`-6.5%` TTFT** |

---

## 3. Multi-agent concurrency (`c=2..8`, `~16K` prompts, quiet host, `2026-12-05`)

Distinct ~`16K`-context requests with shared system/archive prefix (`~95%` warm prefix cache hit on decode overlap step) launched simultaneously:

| Concurrency | Effort | Cold prefill agg (`tok/s`) | Pure overlap decode (`tok/s`) | Agg decode (`tok/s`) | Median step gap (ms) | Mean req decode (`tok/s`) | `DFly2` accept len | Stock `3.0.2.3` comparison |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `c=2` | `no_think` | 3,536.0 | 207.2 | 201.5 | 23.15 | 81.7 | 2.474 | — |
| `c=4` | `no_think` | 4,093.9 | **359.1** | **345.9** | **27.05** | 78.2 | 2.544 | `173.4 agg @ 47.92 ms` (**`+99.5%` / `-43.6%` gap**) |
| `c=6` | `no_think` | 4,291.7 | 466.1 | 438.2 | 32.21 | 69.9 | 2.569 | — |
| `c=8` | `no_think` | 4,283.9 | **564.5** | **516.6** | **35.08** | 66.6 | 2.515 | `307.3 agg` *(warm nsys)* (**`+68.1%` agg / `+83.7%` ov**) |
| `c=8` | `high` | 4,307.7 | 539.9 | 527.9 | 36.37 | 65.5 | 2.446 | — |

---

## 4. Long-context needles (`131K` to true `1,046K` `1M`)

Single-occurrence synthetic engineering-log needles (`temperature=0`, `reasoning_effort="no_think"`, fresh uncached salt per request):

| Target depth | Regime / Host state | Prompt tokens | Cached tokens | TTFT / Wall (s) | Prefill `tok/s` | Expected & retrieved? | `preemptions_delta` |
|---|---|---:|---:|---:|---:|---|---:|
| `131K` | Quiet (`2026-12-05`) | `111,243` | `0` | **27.52** | **4,042.4** | `PASS` (`OMEGA-7492-SIGMA`) | `0` |
| `512K` | Quiet (`2026-12-05`) | `511,412` | `0` | **164.22** | **3,114.1** | `PASS` (`SIGMA-512K-3819`, decode `193.2 tok/s`) | `0` |
| `768K` | Quiet (`2026-12-05`) | `767,582` | `0` | **289.19** | **2,654.2** | `PASS` (`DELTA-768K-6402`, decode `216.5 tok/s`) | `0` |
| `932K` | Quiet (`2026-12-05`) | `932,290` | `0` | **387.94** | **2,403.2** | `PASS` (`OMEGA-1M-9147`, decode `210.3 tok/s`) | `0` |
| **`1M` (`1,046K`)** | **Live co-tenant (`2026-12-06`, `7–8` running + `1–6` waiting)** | **`1,046,011`** | **`0`** | **738.50** *(738.51 wall)* | **1,416.4** *(shared)* | **`PASS`** (`HY4-1M-ACCEPT-9421`) | **`0`** |

*(For comparison, quiet `993,820`-token `1M` prefill on Gate `G1` before Phase 2/3 prefill kernels took `990.62 s` = `1,003.2 tok/s`; Phase 3 tiled/compacted prefill cut quiet `932K` prefill by `2.40x` in tok/s.)*

---

## 5. Boot, KV pool, topology & memory floor (measured)

- **Boot & Engine Initialization (`2026-12-05`):** Container startup to `merlin: Ready` took **`237 s`** (`3m57s`; `init engine` = `132.00 s` across profile, KV cache creation, CUDA graph capture, and boot-time kernel warmup).
- **Logged KV Pool at Exact Pin (`8,200,000,000 B` = `7.64 GiB/rank`):**
  - Engine log: `GPU KV cache size: 3,147,661 tokens, Maximum concurrency for 1,048,576 tokens per request: 3.00x`.
  - Exact block arithmetic: `8,200,000,000 // 251,904 = 32,552` blocks; `10,844` blocks per `1,048,576`-token request yields `3 x 1M`, `10 x 262K`, or `17 x 131K` resident capacity. *(The earlier `10.8 GB` registry estimate exceeded free `24 GB` VRAM on `PP1` because `PP1` also carries `21` MoE layers, `lm_head`, DFly2 weights, on-device `embed_tokens`, and CUDA graphs.)*
- **Topology Placement Observed (`EXP-401-PROD`, `2026-12-06` Live Acceptance, & `AUTO_TOPO=1` Reboot):** The `2026-12-05` quiet soak and initial `2026-12-06` live acceptance runs executed in physical PCIe input order `CUDA_VISIBLE_DEVICES=0,1,3,4,5,6,7,8` (`PP0 = [GPU 0, GPU 1, GPU 3 (RTX 3090 Ti), GPU 4]`, `PP1 = [GPU 5, GPU 6, GPU 7, GPU 8]`) before PR `#20` wired `_topology(plan)` into `host_phase()`. On the live `2026-12-06T09:20:35Z` boot with PR `#20` + `AUTO_TOPO=1`, `host_phase()` logged `topo: reordered CUDA_VISIBLE_DEVICES 0,1,3,4,5,6,7,8 -> 0,1,7,8,3,4,5,6 (TP=4 PP=2 DCP=2)`, `GPU KV cache size: 3,147,661 tokens`, and `started in 3m59s`, placing the single pure-`PHB` 4-GPU clique plus `RTX 3090 Ti` on `PP1 = [3,4,5,6]` and `PP0 = [0,1,7,8]`.
- **`merlin doctor` Validation (`2026-12-06`):** `merlin doctor --model hy4flash --profile hy4flash-octo-3090 --gpus 0,1,3,4,5,6,7,8` exited `0` (`STATUS FULL-MODEL RUNS PASSED`, `BAR1 32768 MiB`, `gpu_unlock: loaded`).
- **Runtime Triton Hygiene:** All 8 workers warmed both stock and sparse/SWA prefill + indexer kernels during boot (`Warmed Hy4 prefill kernels at boot: 2 signature(s)`), logging **`0` `Triton kernel load after warm-up` hits** across both the `2026-12-05` quiet soak and the `2026-12-06` live acceptance suite.
- **200 ms `nvidia-smi` Free VRAM Floor (minimum floor target `>= 524 MiB`):**
  - Quiet `EXP-401-PROD` (`2,669` samples incl. `512K`/`768K`/`932K` needles): **`min_free = 1,545.0 MiB`** (`GPU 6` & `GPU 7` on `PP1`; `PP0` minimum `2,177.0 MiB` on `GPU 3`).
  - Live Co-Tenant Acceptance (`3,754` samples incl. `3 x 262K` + `1,046,011` `1M` needle + `4–8` concurrent client requests): **`min_free = 1,537.0 MiB`** (`GPU 6` & `GPU 7`, peak used `22,590 MiB`; `PP0` peak used `21,868–21,944 MiB`, `min_free = 2,171–2,259 MiB`).
  - Live Co-Tenant `262K c=1` Probe on `AUTO_TOPO=1` (`09:20:35Z` boot, `4–7` concurrent client requests): **`min_free = 897.0 MiB`** (`GPU 4/5` on `PP1`, range `897–961 MiB`; `PP0` `[0,1,7,8]` `1,889–1,953 MiB` free).

| Stage | GPU Tier | Quiet Peak Used (MiB) | Quiet Min Free (MiB) | Live Acceptance Peak Used (MiB) | Live Acceptance Min Free (MiB) |
|---|---|---:|---:|---:|---:|
| `PP0` | GPU 0 (`RTX 3090`, `24,576`) | 21,892 | 2,235 | 21,900 | 2,227 |
| `PP0` | GPU 1 (`RTX 3090`, `24,576`) | 21,924 | 2,203 | 21,932 | 2,195 |
| `PP0` | GPU 3 (`RTX 3090 Ti`, `24,564`) | 21,938 | 2,177 | 21,944 | 2,171 |
| `PP0` | GPU 4 (`RTX 3090`, `24,576`) | 21,860 | 2,267 | 21,868 | 2,259 |
| `PP1` | GPU 5 (`RTX 3090`, `24,576`) | 22,550 | 1,577 | 22,558 | 1,569 |
| `PP1` | GPU 6 (`RTX 3090`, `24,576`) | 22,582 | **1,545** | 22,590 | **1,537** |
| `PP1` | GPU 7 (`RTX 3090`, `24,576`) | 22,582 | **1,545** | 22,590 | **1,537** |
| `PP1` | GPU 8 (`RTX 3090`, `24,576`) | 22,518 | 1,609 | 22,526 | 1,601 |

---

## 6. Row acceptance gates & Logit Quality (`kl_ppl_gate`)

### Live Acceptance Gates (`2026-12-06`, alongside `4–8` live client requests)
| Gate | Result | Details |
|---|---|---|
| Boot at `8.20 GB` KV pin (`3.00x 1M`) | **PASS** | `3,147,661` tokens logged at boot (`32,552` blocks); `0` runtime Triton loads; `237 s` boot |
| `5/5` Text-Only `hy_v4` Smoke (`high` / `no_think` / tools / stream) | **PASS (`5/5`)** | (1) `reasoning_effort="high"`: `10063` with `50` reasoning tokens (`175` chars); (2) `no_think`: `"OK"`, `finish_reason="stop"`, `0` reasoning; (3) Non-streamed tool call: `get_weather("Berlin")`, `finish_reason="tool_calls"`; (4) Streamed tool call: `get_weather("Tokyo")`, `finish_reason="tool_calls"`; (5) Streamed chat stop: `1..5`, `finish_reason="stop"`, `14` completion tokens |
| `3 x 262K` Concurrent Residency (`260,000` tok x `3`) | **PASS (`3/3`)** | All `3` concurrent salted prompts (`HY4-RESID-1A/2B/3C`) answered exact in `328.03 s` wall (`peak_kv = 45.84%`, `preemptions_delta = 0`); immediate cached re-sends hit **`259,072 / 260,000` (`99.64%`)** on all `3` |
| True `1M`-Context Needle (`1,046,011` prompt tok) | **PASS** | `cached_tokens = 0`, `HY4-1M-ACCEPT-9421` found (`finish_reason="stop"`), `738.50 s` TTFT under `7–8` concurrent co-tenants (`preemptions_delta = 0`) |
| VRAM Safety Floor (`>= 524 MiB`) | **PASS** | `1,545 MiB` free (quiet soak, `2,669` samples) / `1,537 MiB` free (live acceptance, `3,754` samples) |

### Logit Quality & 4-Way Empirical Controls (`kl_ppl_gate`, quiet `2026-12-05`)
Compared against unpatched `Merlin 3.0.2.4` `main` using `Hy4-Flash`'s assistant chat template (`eval_start=29` across `16` domain prompts + `4K / 32K / 131K` prefills, `24`-step `M=1` `/v1/chat/completions` rollouts at `4K / 32K / 131K`, and `8` deterministic greedy AR prompts):

| Build Arm (vs Unpatched `3.0.2.4` `main`) | `ΔPPL` (All 19) | `4K / 32K / 131K ΔPPL` | Prefill KL / Top-1 (`2,369` pos) | `M=1` Decode KL / Top-1 (`61` probes) | AR KL / Top-1 (`8` prompts) | High-Conf Flips (`>1.00`) |
|---|---:|---|---:|---:|---:|---:|
| **`CTRL_latent_ipc_only`** *(upstream `MERLIN_LATENT_IPC=1` only)* | `+0.00000%` | `0.000 / 0.000 / 0.000%` | `0.000000` / `100.00%` | `0.004858` / `98.04%` (`2/3` exact) | `0.001081` / `99.50%` (`6/8` exact) | `0` |
| **`CTRL_sparse_prefill_only`** *(PR 2 `SPARSE_PREFILL=1` only)* | `+0.00554%` | `-0.0322 / +0.0114 / +0.0088%` | `0.009433` / `97.76%` | `0.022412` / `98.31%` (`2/3` exact) | `0.000000` / `100.00%` (`8/8` exact) | `0` |
| **Full `#20`–`#24` (`hy4flash-octo-3090` defaults)** | **`+0.00157%`** | **`-0.0322 / +0.0126 / +0.0094%`** | **`0.009372` / `97.72%`** | **`0.016627` / `96.72%`** | **`0.001143` / `99.16%`** (`5/8` exact) | **`0`** |

- Quiet `EXP-401-PROD` greedy sanity suite: **`8/8` coherent** (`arith`, `code`, `sys`, `json`, `logic`, `sql`, `math_think`, `debug_think`).

---

## 7. Cross-model, 4-card & cross-arch regression summary

Before promoting `hy4flash-octo-3090`, all code PRs (`#20`–`#23`) and the full cumulative stack (`#20`–`#24`) were regression-checked against unpatched `Merlin 3.0.2.4` `main`:
- **Cross-model (`Qwen3.8-Flash-Next`):** `4 x RTX 3090` (`fn-quad-3090`: `4/4` coherent, `32K` pf `6,606 -> 6,688 tok/s`, `c=1 4K` `18.85 -> 17.62 ms/step`) and `8 x RTX 3090` (`fn-octo-3090-tp4pp2`: `4/4` coherent, `32K` pf `6,681 -> 6,724 tok/s`, `c=1 4K` `14.40 -> 14.21 ms/step`). Zero diffs in `flash-next.json`.
- **4-card `Hy4-Flash` (`hy4flash-quad-3090`, `sm_86`, `TP2xPP2+EP2`):** `4/4` coherent, `32K` pf `1,913 -> 2,399 tok/s` (`+25.4%` with PR 2) / `2,096 tok/s` (`cum15`), `c=1 4K` `28.18 -> 27.15 ms/step`. Zero diffs in `hy4flash-quad-3090`.
- **Cross-architecture non-`sm_86` (`p2p=off` cloud hosts):**
  - `4 x L40S 48 GB` (`sm_89`): `4/4` coherent, `32K` pf `5,005 -> 6,671 tok/s` (`+33.3%`), `c=1` `28.08 -> 25.96 ms/step`, `c=4` overlap `250.9 -> 283.9 tok/s`, `min_free 2,112 -> 2,362 MiB`; `hy4_bf16_gemm` verified strictly `INERT`.
  - `4 x A100-SXM4` (`sm_80`): `4/4` coherent, `32K` pf `280.9 -> 732.3 tok/s` (`2.61x`), `c=1` `44.16 -> 32.92 ms/step`, `c=4` overlap `90.7 -> 152.3 tok/s`, `min_free 4,225 -> 4,137 MiB`; `hy4_bf16_gemm` verified strictly `INERT`.
- **Unit & CUDA Parity Tests:** `pytest` across PR 1–5 (`34 passed, 6 subtests passed in 13.41s`; isolated PR 2 kernel GPU parity `15 passed in 111.53s`); CPU unit suite + preflight/registry checks clean on `5f3bd84`.

---

## 8. Coverage of this card

| Figure | Status |
|---|---|
| `c=1` decode (`4K`, `32K`, `131K` `no_think` & `4K`, `32K` `high`) | Measured quiet `2026-12-05` (`EXP-401-PROD`) |
| Cold prefill (`4K`, `32K`, `100K`, `262K`) & warm prefix (`32K+512`, `100K+512`) | Measured quiet `2026-12-05` (`EXP-401-PROD`) |
| Multi-agent concurrency (`c=2, 4, 6, 8` `no_think` & `c=8` `high`) | Measured quiet `2026-12-05` (`EXP-401-PROD`) |
| Native needles (`131K`, `512K`, `768K`, `932K` quiet; `1,046,011` `1M` live) | Measured (`2026-12-05` quiet & `2026-12-06` live) |
| Boot (`237 s` quiet / `3m59s` w/ `AUTO_TOPO=1`), logged KV pool (`3,147,661`), `0` runtime Triton loads, VRAM floor, `merlin doctor` (`PASSED`) | Measured (`2026-12-05` quiet & `2026-12-06` live) |
| `5/5` text/thinking/tool/streaming smoke + `262K c=1` probe (`66.15 tok/s`) + `3 x 262K` residency (`99.64%` cache hit, `0` preemptions) | Measured `2026-12-06` (live co-tenant) |
| Calibrated `kl_ppl_gate` (`ΔPPL`, Prefill/Decode/AR KL, `0` flips `>1.00`) + 4-way controls | Measured quiet `2026-12-05` |
| Cross-model (`Qwen3.8-Flash-Next`), 4-card (`hy4flash-quad-3090`), `sm_89`/`sm_80` regression runs | Measured (`2026-12-04` / `2026-12-05`) |
| `benchmarks/suite` (`ocr_text.png` embedded in every send), `8 MP` images | Not applicable (`Hy4-Flash` serves text only) |
| 3-send `exact 262K` cached ladder, `12 x 262K` + `5 x 131K` text needle panel, `GSM8K-200`, `kv_tier_seqs` / `--swarm` | Not run on this row |
| `4 x` / `8 x 48 GB` Ada rows (`hy4flash-4x48g-tp2pp2-sm89`, `hy4flash-8x48g-tp4pp2-sm89`) full-model cards | Not run on octo; 4-card `sm_89` PR regression ran separately at `p2p=off` |
