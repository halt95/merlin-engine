# Qwen4-35B-A3B — bench card, 2026-12-06: 4 x RTX 3080 20 GB (quad P2P)

> **Provenance.** Quiet zero-override `merlin serve qwen4-35b-a3b` run on 4 x RTX 3080 20 GB (GA102, `10de:2206`, `225 W` cap, PCIe Gen4 x16, all-pairs P2P `OK` via `nvidia-smi topo -p2p r`, no NVLink).
> Engine: Merlin 3.0.2.4 base plus PRs #20–#24 and the Qwen4 RTX 3080 PR train (`pr-q4/1..5`).
> Served on row **`fn-qwen4-35b-quad-20g-sm86`** (TP2 x PP2 + EP, `partition=[22, 18]`, `8` seats, `CHUNK=1024`, `MTP K=2`, `draft_head=int4`, `VLLM_MERLIN_DRAFT_MOE_QUANT=int4`, `MERLIN_PREFILL_JIT_WARMUP=1`, `NCCL_MAX_NCHANNELS=8`, `NCCL_BUFFSIZE=8388608`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256`, `VLLM_E2_QSA_LOGITS_GRANULE_MB=256`, `MERLIN_MARLIN_MOE_CFG` `bits=4` EP2 rules, `WARM=1`, FP8 KV from the checkpoint's `qsa_kv_scales.json`, `max_model_len=1,048,576`, host-RAM KV tier OFF).
> Checkpoint: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) (FP8 PLE table).
> Thinking on: effort `high` sent with every thinking-on request (`17` of `17` responses carried reasoning). Thinking off: `enable_thinking=false` (`0` of `42` responses carried reasoning). Invalid sends in `benchmarks/suite`: `0`.

## 1. Single-stream decode ladder

T=0, a needle prompt at depth with the image, every send a cold prefill (`cache_salt`); thinking on `<= 256` tokens, thinking off = the answer-plus-summary task (natural stop, `<= 1,024` tokens); `3` sends per cell, each cell the median of the valid sends. `tok/s = tokens after the first streamed event / time from the first to the last event`.

| prompt tokens | thinking | decode tok/s | ITL ms | tokens/event | TTFT s | valid | completion tokens |
|---|---|---|---|---|---|---|---|
| 4,058 | on | 209.4 | 11.67 | 2.44 | 0.47 | 3/3 | 256-256 |
| 130,398 | on | 227.8 | 12.03 | 2.62 | 12.05 | 3/3 | 136-256 |
| 4,116 | off | 175.5 | 11.65 | 2.03 | 0.49 | 3/3 | 337-395 |
| 130,456 | off | 180.5 | 11.86 | 2.11 | 12.19 | 3/3 | 363-397 |

## 2. Exact 262K

Exactly `261,888` prompt tokens with a `128`-token output cap, both thinking modes, one stream, `3` sends with one `cache_salt` (send 1 cold); each send uses a different prompt text. Decode, ITL and tokens per event are the median of the sends; TTFT is send 1's.

| prompt tokens | thinking | tok/s (median) | sends, tok/s | ITL ms | tokens/event | cold TTFT s | exact |
|---|---|---|---|---|---|---|---|
| 261,888 | on | 242.4 | 238.0-265.6 | 12.39 | 2.84 | 26.1 | yes |
| 261,888 | off | 190.4 | 184.7-200.6 | 12.36 | 2.29 | 26.1 | yes |

Thinking on: tokens served from the prefix cache per send: `0, 0, 139,200`.
Thinking off: tokens served from the prefix cache per send: `0, 0, 139,200`.

## 3. Cold prefill

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,169 | 10,064 tok/s | 1.01 |
| 101,857 | 10,724 tok/s | 9.50 |
| 261,888 | 10,017 tok/s | 26.14 |

One cold send per depth (`8` tokens out at `10K` and `100K`). The `262K` row is the cold thinking-on send of section 2.

## 4. Time to first token

`3` cold sends per depth, `8` tokens out, thinking on: the median time from the request to the first streamed token event, and the prompt tokens per second of that interval.

| prompt tokens | TTFT s | prefill tok/s | valid |
|---|---|---|---|
| 4,056 | 0.47 | 8,610 | 3/3 |
| 130,396 | 12.32 | 10,581 | 3/3 |

## 5. Needle panel

Single-occurrence needles (the code appears once in the prompt, `55 %` into the haystack), an image in the prompt, thinking off, greedy, a fresh `cache_salt` per request, sent one at a time. Exact = the `ANSWER1` line equals the code.

| depth | planned | completed-valid | completion yield | exact pass (of valid) | Wilson 95 % CI | legacy pass | incomplete/invalid | prompt tokens (min-max) |
|---|---|---|---|---|---|---|---|---|
| 262,144 | 23 | 23 | 100 % | 23 | 85.7-100.0 % | 23 | 0 | 258,606-258,606 |
| 131,072 | 10 | 10 | 100 % | 10 | 72.2-100.0 % | 10 | 0 | 130,653-130,653 |

Invalid sends in this run: `0`.

## 6. Boot, KV pool, memory and compile hygiene (measured)

| figure | measured on 4 x RTX 3080 20 GB (`225 W`) |
|---|---|
| Boot to ready (`WARM=1`, warm page cache) | **145 s** (vs `360 s` on stock 3.0.2.4) |
| KV pool read at boot | **3,389,862 tokens** (`848` blocks; `3.23 x 1M` / `11 x 262K` / `21 x 131K`) |
| KV pin | `12,005,146,624 B` (`11.18 GiB`) per card |
| GPU memory immediately after boot (`nvidia-smi` `used`) | `17,541 / 17,541 / 18,509 / 18,509 MiB` (`2,565 / 2,565 / 1,597 / 1,597 MiB` free of `20,480 MiB`) |
| GPU memory peak / min free (`200 ms` polling across full suite + gates) | `18,278 / 18,277 / 18,825 / 18,825 MiB` used; **`1,829 / 1,829 / 1,281 / 1,281 MiB` min free** (`>= 524 MiB` floor) |
| Bounds-guard drain & post-ready compiles | `bounds-guard FINAL DRAIN: no fatal-site hits`; `0` prefill/decode/vision runtime JIT compiles (`1` expected `sample_tokens` `_topk_log_softmax_kernel` Triton compile triggered by `logprobs=True` in `benchmarks/suite`, `0` runtime JIT on normal non-logprobs serving) |

## 7. Row acceptance & logit quality gates (all met)

| gate | result |
|---|---|
| Boot at `12,005,146,624 B` with pool matching capacity figure | **met**: `3,389,862` tokens (`3.23 x 1M`) |
| 1M-context needle (`enable_thinking=false`, `0` cache hit) | **met**: `1,044,533` prompt tokens, exact needle found, TTFT `140.421 s` (`7,438.6 tok/s`), **`0` preemptions** |
| `3 x 262K` concurrent resident sessions | **met**: `259,470` / `259,470` / `259,454` prompt tokens concurrent (`cached_tokens=0`), `3/3` HTTP `200`, `3/3` needles found, `77.506 s` wall, peak KV `91.62 %`, **`0` preemptions** |
| Qwen 4 smoke (`7 of 7`) | **met**: `7 of 7` (effort `high` reasoning `41` toks -> `10063`, `enable_thinking=false` `0` rtok, `reasoning_effort="off"` `0` rtok, non-stream + stream `get_weather` `tool_calls`, streamed `stop`, image OCR `Q-8842-XK`) |
| `8 MP` (`3200x2560`) vision smoke & memory floor | **met**: `PASS` in `3.451 s` (`8,046` prompt tokens, `"8472"`), **`1,281.0 MiB`** min free VRAM across GPUs 0–3 (`>= 524 MiB`) |
| Calibrated logit / perplexity quality gate vs stock `3.0.2.4` (`ASST_PREFIX`, `--include-131k`) | **met (`7/7` calibrated `moe-nonbitwise`)**: `dPPL = +0.0065 %` (`<= 0.15 %`), `prefill_kl = 0.016242` (`<= 0.020`), `prefill_top1 = 0.9667` (`>= 0.96`), `decode_m1_kl = 0.069544` (`<= 0.076` `1.5x` empirical layer-3 control), `decode_top1 = 0.9412` (`>= 0.90`), `ar_kl = 0.007676` (`<= 0.0106`), `0` high-confidence flips (`> 1.00`) |

## 8. Stock baseline context & comparison

Read both stock comparisons with their measurement conditions intact:
- **Vs quiet stock `3.0.2.4` on this same `4 x RTX 3080 20 GB` hardware** (`c=1` decode `159.3 / 202.9`, `153.5 / 204.1`, `166.5 / 169.6` tok/s across `4K/32K/131K` off/high; `14.19–14.53 ms/step`; `c=4` `498.3 ov / 480.8 agg`; `c=8` `761.5 ov / 735.3 agg`; cold prefill `7,780 / 9,226 / 9,017 / 8,310` tok/s; `26` runtime Triton JIT loads): multi-seed `40/40/20` composite gains are **`+21.71 %` throughput / `+30.03 %` hardware step-rate** (`+18.12 %` cold prefill, `0` runtime JIT loads).
- **Vs the live-host `2026-12-05` `3.0.2.4` community suite card** (`PR #25`, which noted `0–2` concurrent client requests on that run): `4K` decode `177.4 -> 209.4` on (`+18.0 %`) / `146.8 -> 175.5` off (`+19.6 %`), `131K` decode `151.6 -> 227.8` on (`+50.3 %`) / `109.4 -> 180.5` off (`+65.0 %`), `exact262` `154.7 -> 242.4` on (`+56.7 %`) / `123.7 -> 190.4` off (`+53.9 %`), cold prefill `6,802 -> 10,064` (`10K`, `+48.0 %`), `6,102 -> 10,724` (`102K`, `+75.7 %`), `5,738 -> 10,017` (`262K`, `+74.6 %`), boot `360 s -> 145 s` (`-59.7 %`).
