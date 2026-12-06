# Qwen4-35B-A3B — bench card, 2026-12-06: 2 x RTX 3080 20 GB (PHB P2P)

> **Provenance.** Quiet zero-override `merlin serve qwen4-35b-a3b` run on 2 x RTX 3080 20 GB (GA102, `10de:2206`, `225 W` cap, PCIe Gen4 x16 PHB, P2P `OK` via `nvidia-smi topo -p2p r`, FlashInfer PCIe IPC + PyNCCL all-reduce).
> Engine: Merlin 3.0.2.4 base plus PRs #20–#24 and the Qwen4 RTX 3080 PR train (`pr-q4/1..5`).
> Served on row **`fn-qwen4-35b-2x20g-sm86`** (TP2 + EP, `8` seats, `CHUNK=2048`, `MTP K=2`, `draft_head=int4`, `VLLM_MERLIN_DRAFT_MOE_QUANT=int4`, `MERLIN_PREFILL_JIT_WARMUP=1`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`, `VLLM_E2_QSA_LOGITS_GRANULE_MB=64`, `MERLIN_MARLIN_MOE_CFG` `bits=4` EP2 rules, `WARM=1`, FP8 KV from `qsa_kv_scales.json`, `max_model_len=262,144`, host-RAM KV tier OFF).
> **Note on the KV pin.** The full single-stream `benchmarks/suite` run (Sections 1–5) executed at the earlier `5,494,538,240 B` (`786,432`-token) pin with `invalid_sends = 0` and `1,209.0 MiB` minimum free VRAM; concurrent `3 x 262K` residency hit `1` preemption at `100.0 %` pool on that pin (leaving zero spare block for Mamba-align / null-block overhead). Raising `kv_cache_memory` to **`5,897,191,424 B`** (`5.49 GiB`, `846,350` tokens / `227` blocks, `3.23 x 262K`) passed `3 x 262K` concurrency with **`0` preemptions** (`96.9 %` peak KV), `7/7` smoke, and `8 MP` image (`813.0 MiB` min free >= `524 MiB`), with `0` post-ready JIT compiles.
> Checkpoint: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) (FP8 PLE table).
> Thinking on: effort `high` sent with every thinking-on request (`17` of `17` responses carried reasoning). Thinking off: `enable_thinking=false` (`0` of `42` responses carried reasoning). Invalid sends in `benchmarks/suite`: `0`.

## 1. Single-stream decode ladder

T=0, a needle prompt at depth with the image, every send a cold prefill (`cache_salt`); thinking on `<= 256` tokens, thinking off = the answer-plus-summary task (natural stop, `<= 1,024` tokens); `3` sends per cell, each cell the median of the valid sends. `tok/s = tokens after the first streamed event / time from the first to the last event`.

| prompt tokens | thinking | decode tok/s | ITL ms | tokens/event | TTFT s | valid | completion tokens |
|---|---|---|---|---|---|---|---|
| 4,058 | on | 214.6 | 11.81 | 2.49 | 0.70 | 3/3 | 235-255 |
| 130,398 | on | 216.0 | 12.14 | 2.55 | 21.79 | 3/3 | 160-232 |
| 4,116 | off | 171.1 | 11.72 | 2.00 | 0.75 | 3/3 | 359-469 |
| 130,456 | off | 174.7 | 12.13 | 2.10 | 21.87 | 3/3 | 333-454 |

## 2. Exact 262K

Exactly `261,888` prompt tokens with a `128`-token output cap, both thinking modes, one stream, `3` sends with one `cache_salt` (send 1 cold); each send uses a different prompt text. Decode, ITL and tokens per event are the median of the sends; TTFT is send 1's.

| prompt tokens | thinking | tok/s (median) | sends, tok/s | ITL ms | tokens/event | cold TTFT s | exact |
|---|---|---|---|---|---|---|---|
| 261,888 | on | 249.3 | 240.1-255.5 | 12.31 | 2.91 | 46.9 | yes |
| 261,888 | off | 201.4 | 201.4-228.8 | 12.14 | 2.37 | 46.9 | yes |

Thinking on: tokens served from the prefix cache per send: `0, 0, 139,200`.
Thinking off: tokens served from the prefix cache per send: `0, 0, 139,200`.

## 3. Cold prefill

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,169 | 6,127 tok/s | 1.66 |
| 101,857 | 6,074 tok/s | 16.77 |
| 261,888 | 5,584 tok/s | 46.90 |

One cold send per depth (`8` tokens out at `10K` and `100K`). The `262K` row is the cold thinking-on send of section 2.

## 4. Time to first token

`3` cold sends per depth, `8` tokens out, thinking on: the median time from the request to the first streamed token event, and the prompt tokens per second of that interval.

| prompt tokens | TTFT s | prefill tok/s | valid |
|---|---|---|---|
| 4,056 | 0.70 | 5,817 | 3/3 |
| 130,396 | 21.91 | 5,952 | 3/3 |

## 5. Needle panel

Single-occurrence needles (the code appears once in the prompt, `55 %` into the haystack), an image in the prompt, thinking off, greedy, a fresh `cache_salt` per request, sent one at a time. Exact = the `ANSWER1` line equals the code.

| depth | planned | completed-valid | completion yield | exact pass (of valid) | Wilson 95 % CI | legacy pass | incomplete/invalid | prompt tokens (min-max) |
|---|---|---|---|---|---|---|---|---|
| 262,144 | 23 | 23 | 100 % | 23 | 85.7-100.0 % | 23 | 0 | 258,606-258,606 |
| 131,072 | 10 | 10 | 100 % | 10 | 72.2-100.0 % | 10 | 0 | 130,653-130,653 |

Invalid sends in this run: `0`.

## 6. Boot, KV pool, memory and compile hygiene (measured)

| figure | measured at `5,897,191,424 B` pin | measured at `5,494,538,240 B` suite pin |
|---|---|---|
| Boot to ready (`WARM=1`, warm page cache) | **188 s** | **185 s** |
| KV pool read at boot | **846,350 tokens** (`227` blocks; `3.23 x 262K` / `6 x 131K`) | `786,432` tokens (`211` blocks; `3.00 x 262K`) |
| KV pin (`kv_cache_memory`) | `5,897,191,424 B` (`5.49 GiB`) | `5,494,538,240 B` (`5.12 GiB`) |
| GPU memory after boot (`nvidia-smi` `used`) | `18,559 / 18,559 MiB` (`1,547 / 1,547 MiB` free) | `—` |
| GPU memory peak / min free (`200 ms` polling) | `19,293 / 19,293 MiB` used; **`813.0 MiB` min free** (`>= 524 MiB`) | `18,897 / 18,897 MiB` used; `1,209.0 MiB` min free |
| Bounds-guard drain & post-ready compiles | `FINAL DRAIN: no fatal-site hits`; **`0` post-ready JIT compiles** | `FINAL DRAIN: no fatal-site hits`; `0` prefill/decode/vision compiles (`1` `sample_tokens` `_topk_log_softmax_kernel` on `logprobs=True`) |

## 7. Row acceptance & logit quality gates (all met)

| gate | result (`5,897,191,424 B` shipped pin) |
|---|---|
| Boot at `5,897,191,424 B` with pool matching capacity figure | **met**: `846,350` tokens (`3.23 x 262K`) |
| `3 x 262K` concurrent resident sessions | **met**: `3 x 259,470` prompt tokens concurrent (`cached_tokens=0`), `3/3` HTTP `200`, `3/3` needles found, `145.703 s` wall, peak KV `96.9 %`, **`0` preemptions** |
| Qwen 4 smoke (`7 of 7`) | **met**: `7 of 7` (effort `high` reasoning `41` toks -> `10063`, `enable_thinking=false` `0` rtok, `reasoning_effort="off"` `0` rtok, non-stream + stream `get_weather` `tool_calls`, streamed `stop`, image OCR `Q-8842-XK`) |
| `8 MP` (`3200x2560`) vision smoke & memory floor | **met**: `PASS` in `3.869 s` (`8,046` prompt tokens, `"8472"`), **`813.0 MiB`** min free VRAM on GPUs 0–1 (`>= 524 MiB`) |
| Calibrated logit / perplexity quality gate vs stock `3.0.2.4` (`ASST_PREFIX`, `--include-131k`, `5.12 GiB` soak) | **met on perplexity/prefill/AR (`0` flips)**: `dPPL = -0.0075 %` (`<= 0.15 %`), `prefill_kl = 0.016565` (`<= 0.020`), `prefill_top1 = 0.9642` (`>= 0.96`), `ar_kl = 0.006135` (`<= 0.0106`), `4/8` exact, `0` high-confidence flips (`> 1.00`); `dec_m1_kl = 0.124674` (`0/3` Part B low-margin ties `<= 0.50` logit diff; note even unmodified `3.0.2.4` `2x` vs `4x` shows `0/3` `0.8571` `top1` tie sensitivity at `0.25` tie margins) |

## 8. Stock baseline context & comparison

Read against quiet stock `3.0.2.4` on the same `2 x RTX 3080 20 GB` (`GPUS=0,1`) hardware (note: stock `3.0.2.4` failed both the `131K` needle with `18` runtime JITs and `8 MP` vision with `OOM` at `37.0 MiB` free under its `6.30 GB` KV pin):
- **Matched stock speed (`2 x RTX 3080 20 GB`, `40/40/20` composite across `4K/32K/131K` decode, `c=2..8` concurrency, and `4K–262K` prefill):**
  - Stock quiet `3.0.2.4`: `c=1` `139.4 / 163.4`, `148.3 / 169.5`, `142.7 / 164.3` tok/s (`14.41–14.72 ms/step`); `c=4` `528.0 ov / 439.4 agg`; `c=8` `769.3 ov / 758.9 agg`; cold prefill `4,837 / 5,396 / 5,264 / 4,879` tok/s.
  - Optimized (`pr-q4/1..5`, `5.12 GiB` soak): **`+20.87 %` throughput / `+26.62 %` hardware step-rate** (`+19.08 %` cold prefill, `0` runtime JIT hits).
  - Optimized quiet `benchmarks/suite` (`2 x RTX 3080 20 GB`): `4K/131K` on **`214.6 / 216.0` tok/s**, off **`171.1 / 174.7` tok/s**, `exact262` **`249.3` on / `201.4` off**, cold prefill `6,127` (`10K`) / `6,074` (`102K`) / `5,584` (`262K`), **`33/33` (100 %) needles**, and **`3 x 262K` resident (`0` preemptions) + `8 MP` (`813.0 MiB` free >= `524 MiB`) PASS** on the `5,897,191,424 B` pin.
