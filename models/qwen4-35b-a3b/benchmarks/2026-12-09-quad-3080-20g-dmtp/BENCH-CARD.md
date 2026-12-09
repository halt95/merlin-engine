# Qwen4-35B-A3B — community opt-in DMTP bench card, 2026-12-09: 4 x & 2 x RTX 3080 20 GB

> **Provenance.** Community contribution by [brandon-nuttall](https://github.com/brandon-nuttall), not maintainer measurements.
> Host: AMD EPYC 7282 (16 C / 32 T), 123 GiB RAM, Ubuntu 26.04.1, kernel 7.0.0-43-generic.
> GPUs: `4 x` (`TP2 x PP2 + EP`) and `2 x` (`TP2 x PP1 + EP`) modded RTX 3080 20 GB (GA102, PCI ID `10de:2206`), `225 W` cap, PCIe Gen4 x16, no NVLink, all-pairs P2P `OK` (`nvidia-smi topo -p2p r`, driver 615.71.09 open kernel modules + dynamic-BAR1 P2P).
> Engine: Merlin **3.0.2.5** (vLLM `0.33.0`) on `upstream/main` (`8993711`) with opt-in `--spec dmtp` (`SPEC=dmtp`) and pure-BF16 DFlash2 step-time optimizations.
> Base checkpoint: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) (`max_model_len` `1,048,576`, FP8 `fp8_e4m3` target KV from `qsa_kv_scales.json`).
> Draft checkpoint (opt-in BF16 only): [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp), revision `dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe` (strictly BF16 draft weights, shared `target.embed_tokens` and `target.lm_head`, host-UVA `candidate_selector` codebooks; zero draft-head quantization).
> All runs below were executed on an isolated quiet server (`$0.00` cloud spend).

---

## 1. Official Quiet `benchmarks/suite --all --effort high` (`4 x RTX 3080 20 GB`, `fn-qwen4-35b-quad-20g-sm86`)

Measured on `4 x RTX 3080 20 GB` (`TP2 x PP2 + EP`, `partition=[21, 19]`, `KV=9,395,240,960 B` / `8.75 GiB`, `chunk=4096`, `MERLIN_DMTP_L4_SWA=8192`, `MERLIN_FA2_TRITON_SPLITKV=1`, `MERLIN_DFLASH_SM86_LINEAR=1`, `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=1`, `QSA=256`, `NCCL_BUFFSIZE=8388608`, `NCCL_MAX_NCHANNELS=8`, `P2P=on`, `WARM=1`, `MERLIN_PREFILL_JIT_WARMUP=1`). Boot to ready: `148 s`; KV pool: **`2,452,852` tokens (`2.34 x 1M`)** (`1,999,337` tokens / `512` blocks at exact `MERLIN_DMTP_L4_SWA=0`); invalid sends: **`0`**.

### Single-stream decode ladder (`3` cold sends/cell, `T=0`, median)

| prompt tokens | thinking | DMTP decode tok/s | ITL ms | tok/ev | TTFT s | 3.0.2.5 DFlash2 baseline tok/s | Delta vs 3.0.2.5 DFlash2 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,058 | on | **293.7** | 14.73 | 4.24 | 0.61 | 271.7 | **+8.1%** |
| 130,398 | on | **261.9** | 15.42 | 3.93 | 12.33 | 240.3 | **+9.0%** |
| 4,116 | off | **168.0** | 14.68 | 2.45 | 0.63 | 159.4 | **+5.4%** |
| 130,456 | off | **166.8** | 15.51 | 2.53 | 12.38 | 153.9 | **+8.4%** |

### Exact `262K` (`261,888` prompt tokens, `128` tokens out, `3` sends)

| prompt tokens | thinking | DMTP median tok/s | range | ITL ms | tok/ev | cold TTFT s | exact | 3.0.2.5 DFlash2 tok/s |
|---:|---|---:|---|---:|---:|---:|---|---:|
| 261,888 | on | **254.6** | 218.0–271.3 | 16.19 | 3.88 | 27.0 | yes | 234.2 (**+8.7%**) |
| 261,888 | off | **180.6** | 165.9–198.6 | 15.98 | 2.78 | 26.5 | yes | 165.0 (**+9.5%**) |

### Cold prefill, TTFT & Needle panel

- **Cold prefill:** `10,169` tok = **`8,790 tok/s`** (`1.16 s`); `101,857` tok = **`10,511 tok/s`** (`9.69 s`); `261,888` tok = **`9,705 tok/s`** (`26.98 s`).
- **Median cold TTFT (`3` sends):** `4,056` tok = `0.62 s` (`6,577 tok/s`); `130,396` tok = `12.56 s` (`10,384 tok/s`).
- **Needle panel (`55%` depth, image in prompt, thinking off):** **`23/23 @ 262K`** (`100%`, `85.7–100.0%` CI) + **`10/10 @ 131K`** (`100%`, `72.2–100.0%` CI), **`0` invalid sends**.
- **Runtime Triton JIT (`check-jit`):** `0` DMTP/DFlash/attention/MoE compiles (`2` pre-existing `_topk_log_softmax_kernel` hits on first suite `logprobs=True` request; `0` hits across acceptance/KL/stochastic/multiturn runs).

---

## 2. `4/4` Acceptance, Logit Equivalence, Stochastic & KV-RAM Cache (`4 x RTX 3080 20 GB`)

| Gate | Result | Details |
|---|---|---|
| **Qwen4 Smoke (`7 of 7`)** | **PASS (`7/7`)** | Thinking high (`41` rtok, `"**10063**"`), thinking off bool (`OK`, `0` rtok), thinking off effort (`42`, `0` rtok), tool non-stream/stream (`get_weather`), streamed stop, OCR image (`"Q-8842-XK"`) |
| **Concurrent `3 x 262K` Resident** | **PASS (`0` pre)** | `259,470 / 259,496 / 259,496` tokens, all HTTP 200 & needle found, `77.245 s` wall, `39.12%` peak KV |
| **`1M` Context Needle** | **PASS (`0` pre)** | `1,044,568` prompt tokens, `"OMEGA-1M-9147"` found, `149.772 s` TTFT (`6,974.4 tok/s`) |
| **Real `8 MP` Image Floor (`>= 524 MiB`)** | **PASS (`1,037.0 MiB`)** | `4096x2048` + `4992x1664`: `1,003.0 MiB` (`speed_bench` card set) / `1,037.0 MiB` (`accept`, `3.473 s`, `"8472"`), `GPU 2/3 >= 524 MiB`, `GPU 0/1 = 3,569.0 MiB`, `0` runtime JIT |
| **Matched `kl_ppl_gate` vs `DFlash2` (`CHUNK=4096, QSA=256`)** | **PASS (`7/7` moe-nonbitwise)** | `delta_ppl_pct = +0.00019%`, `prefill_mean_kl = 0.000077` (`top1 = 0.99916`), `decode_mean_kl = 0.018871` (`top1 = 0.94737`), **`ar_mean_kl = 0.000000` (`8/8` exact)**, `0` high-confidence flips; `22/22` (`100%`) `T=0` greedy match vs DFlash2 golden |
| **Stochastic `T>0` & QSA KV Rollback** | **PASS** | `T=0.6` (`nll=0.19127`, `768` tok, `max_rep=0.0753`, up to `5.278` tok/draft), `T=1.0` (`nll=0.42824`, `768` tok), multi-turn rollback (`3` turns, `0.0` rep, `mean_accept=2.7075`) |
| **Multi-Turn Prefix-Cache Reuse** | **PASS** | `32K` (`32,051 -> 32,359`): turn 2 **`99.17%`**, turn 3 **`99.29%`**; `100K` (`102,452 -> 102,760`): turn 2 **`99.74%`**, turn 3 **`99.77%`** |
| **DMTP + `--kv-ram-cache` (`12 GiB/rank`, `VERIFY_RESTORE=1`)** | **PASS** | Standalone (`L4_SWA=8192`): `tokens_hit=85,568`, `73` loaded blocks, `5` restored requests, `4/4` exact + needle, `T=0.7` `rep=0.0`, **`292/292 KV verify equal=True (0 False)`**; `SEQS=16` `--swarm` (`L4_SWA=0`): `w1=16/16`, `w2=16/16`, **`tokens_hit=336,704` (`175` blocks, `16` reqs)**, `load_failed=0`, `unit_lost=0`, **`700/700 KV verify equal=True (0 False)`**, `0` DMTP JITs |

---

## 3. Why `DMTP` Stays Opt-In (`DFlash2` w/ `PR 1b` Remains Default)

Both pure-BF16 step-time improvements (`MERLIN_FA2_TRITON_SPLITKV`, `MERLIN_DFLASH_SM86_LINEAR`, `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD`) and `DMTP` were evaluated head-to-head on identical `4 x RTX 3080 20 GB` hardware:

- **Where `DMTP` wins:** Higher single-stream acceptance (`+8.1%` to `+9.5%` single-stream `benchmarks/suite` decode vs 3.0.2.5 DFlash2; `+22.63%` `40/40/20` hardware step-rate vs unbounded `L4_SWA=0` DMTP via `L4_SWA=8192` + Stage-2 grouped kernels + `FOUR_CARD_DRAFT_HEAD`, cutting `c=1` step time from `14.48 ms` to `14.03 ms` `-445 us/step`).
- **Where `DFlash2` (`PR 1b`) keeps default status:** Under multi-agent load (`c=2..8`) on `20 GB` cards, DMTP's extra draft weights + layer-4 KV reduce the GPU pool (`2.45M` vs `3.55M` tokens) and DMTP executes two serial draft head passes (`T1` + `T2..T7`), so optimized `DFlash2` (`PR 1b`) remains faster on controlled `draft_accept_ab` (`c=1`: `274.09 tok/s @ 12.405 ms/step` vs DMTP `238.60 @ 14.032 ms`; `T4 c=8_off`: `1,008.7 / 944.9` `22.39 ms` gap vs DMTP `822.2 / 774.0` `30.33 ms` gap; `40/40/20`: `-10.47% comp_tps / -13.74% comp_hw`). Per project policy, `--spec dmtp` (`SPEC=dmtp`) is therefore **opt-in on qualified `4 x 20 GB` (`fn-qwen4-35b-quad-20g-sm86`)** while `DFlash2` stays default.

---

## 4. Hardware-Scoped `2 x RTX 3080 20 GB` Findings & Cross-Model Non-Regression

- **`2 x RTX 3080 20 GB` (`fn-qwen4-35b-2x20g-sm86`, experimental `KV_BYTES=4.00 GiB`, `L4_SWA=8192`, `0` default `serve.qwen4_dmtp` pin):** `517,971`-token GPU KV (`1.98 x 262K`); `benchmarks/suite` Decode ON **`289.8 / 235.7 / 245.0 tok/s`** (`4K/130K/262K`), **`23/23 @ 262K` + `10/10 @ 131K`**, `8 MP` `665–959 MiB` free, `kl_ppl_gate` `7/7` (`ar_kl=0.0`), `32K/100K` multi-turn `99.12–99.78%`, `--kv-ram-cache` `146/146 equal=True`. **Hardware-scoped:** concurrent `3 x 262K` (~`778K` active tokens) exceeded `517,971` GPU KV and triggered `1` host-tier preemption (`--kv-ram-cache 12g`, `3/3` needles HTTP 200), so `fn-qwen4-35b-2x20g-sm86` intentionally carries **no** default `serve.qwen4_dmtp` pin (`KV_BYTES=<bytes>` required explicitly).
- **Cross-Model Non-Regression (`0` unintended DMTP/DFlash/opt activations):**
  - `SPEC=mtp` (`2 x 20 GB`): `4/4` coherent, `0` runtime JIT.
  - `Qwen3.8-27B` (`27b-tp2-sm86-20g`): **`4/4` EXACT SHA-256 match vs stock**, `min_free = 1,705.0 MiB` exact.
  - `Qwen3.8-Flash-Next` (`fn-quad-20g-sm86`, `4 x 20 GB`): **`4/4` EXACT SHA-256 match vs stock**, `min_free = 679.0 MiB` exact, `c1 16K = 130.7 tok/s`, `c4 = 361.5 / 356.7 tok/s`.
