# Qwen4-35B-A3B — bench card, 2026-12-06: 1 x NVIDIA A100-PCIE-40GB (sm_80)

> **Provenance.** Cloud-hosted full qualification run of `merlin serve qwen4-35b-a3b` on `1 x NVIDIA A100-PCIE-40GB` (`40,960 MiB`, `sm_80`, ECC-enabled 40 GB PCIe). Status under Merlin's row classification is **`🟡 testing`** (full-model cloud run passed; kernel parity qualification still to run).
> Engine: Merlin `3.0.2.4` (`5f3bd84`) plus PR `#26` (`pr-q4/1-generic`) and PR `#31` (`pr-q4/5b-community-profiles`).
> Served on row **`fn-qwen4-35b-sm80-40g-x1`** (TP1 x PP1, `8` seats, `CHUNK=2048`, `MTP K=3`, `draft_head=int4`, `VLLM_MERLIN_DRAFT_MOE_QUANT=int4`, `MERLIN_PREFILL_JIT_WARMUP=1`, `WARM=0`, calibrated KV pin `15,346,958,336 B` / `14.29 GiB`, FP8 KV from the checkpoint's `qsa_kv_scales.json`, `max_model_len=1,048,576`).
> Checkpoint: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) (FP8 PLE table).
> Thinking on: effort `high` sent with every thinking-on request (`17` of `17` responses carried reasoning). Thinking off: `enable_thinking=false` (`0` of `42` responses carried reasoning). Invalid sends in `benchmarks/suite`: `0`.

## 1. Single-stream decode ladder

T=0, a needle prompt at depth with the image, every send a cold prefill (`cache_salt`); thinking on `<= 256` tokens, thinking off = the answer-plus-summary task (natural stop, `<= 1,024` tokens); `3` sends per cell, each cell the median of the valid sends. `tok/s = tokens after the first streamed event / time from the first to the last event`.

| prompt tokens | thinking | decode tok/s | ITL ms | tokens/event | TTFT s | valid | completion tokens |
|---|---|---|---|---|---|---|---|
| 4,058 | on | 201.8 | 12.47 | 2.48 | 0.49 | 3/3 | 190-236 |
| 130,398 | on | 209.6 | 12.92 | 2.64 | 15.32 | 3/3 | 137-238 |
| 4,116 | off | 164.9 | 12.37 | 2.03 | 0.53 | 3/3 | 363-441 |
| 130,456 | off | 179.7 | 12.88 | 2.28 | 15.35 | 3/3 | 379-477 |

## 2. Exact 262K

Exactly `261,888` prompt tokens with a `128`-token output cap, both thinking modes, one stream, `3` sends with one `cache_salt` (send 1 cold); each send uses a different prompt text. Decode, ITL and tokens per event are the median of the sends; TTFT is send 1's.

| prompt tokens | thinking | tok/s (median) | sends, tok/s | ITL ms | tokens/event | cold TTFT s | exact |
|---|---|---|---|---|---|---|---|
| 261,888 | on | 227.7 | 226.2-244.3 | 13.24 | 2.84 | 32.6 | yes |
| 261,888 | off | 184.1 | 172.0-211.8 | 13.20 | 2.33 | 32.3 | yes |

Thinking on: tokens served from the prefix cache per send: `0, 0, 139,200`.
Thinking off: tokens served from the prefix cache per send: `0, 0, 139,200`.

## 3. Cold prefill

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,169 | 8,528 tok/s | 1.19 |
| 101,857 | 8,532 tok/s | 11.94 |
| 261,888 | 8,043 tok/s | 32.56 |

One cold send per depth (`8` tokens out at `10K` and `100K`). The `262K` row is the cold thinking-on send of section 2.

## 4. Time to first token

`3` cold sends per depth, `8` tokens out, thinking on: the median time from the request to the first streamed token event, and the prompt tokens per second of that interval.

| prompt tokens | TTFT s | prefill tok/s | valid |
|---|---|---|---|
| 4,056 | 0.49 | 8,217 | 3/3 |
| 130,396 | 15.41 | 8,460 | 3/3 |

## 5. Needle panel

Single-occurrence needles (the code appears once in the prompt, `55 %` into the haystack), an image in the prompt, thinking off, greedy, a fresh `cache_salt` per request, sent one at a time. Exact = the `ANSWER1` line equals the code.

| depth | planned | completed-valid | completion yield | exact pass (of valid) | Wilson 95 % CI | legacy pass | incomplete/invalid | prompt tokens (min-max) |
|---|---|---|---|---|---|---|---|---|
| 262,144 | 23 | 23 | 100 % | 23 | 85.7-100.0 % | 23 | 0 | 258,606-258,606 |
| 131,072 | 10 | 10 | 100 % | 10 | 72.2-100.0 % | 10 | 0 | 130,653-130,653 |

Invalid sends in this run: `0`.

## 6. Boot, KV pool, memory and compile hygiene (measured)

| figure | measured on `1 x NVIDIA A100-PCIE-40GB` (`40,960 MiB`) |
|---|---|
| Boot to ready (`WARM=0`, warm page cache) | **145 s** |
| KV pool read at boot | **1,248,685 tokens** (`313` blocks; `1.19 x 1M` / `4 x 262K` / `7 x 131K` separate fits) |
| Calibrated KV pin | `15,346,958,336 B` (`14.29 GiB`; calibrated in `0.25 GiB` steps from initial `15.04 GiB` estimate, which left `222.0 MiB` free under `8 MP`) |
| Draft INT4 savings logged at boot | `draft_lm_head_quant`: `250.1 MiB` (target keeps BF16); `draft_moe_quant`: `1,536.0 MiB -> 396.0 MiB` (`saved 1,140.0 MiB`) |
| GPU memory immediately after boot (`nvidia-smi` `used`) | `38,525 MiB` (`1,946 MiB` free of `40,960 MiB`) |
| GPU memory peak / min free (`8 MP` + suite acceptance) | `39,777.0 MiB` peak used; **`694.0 MiB` min free** (`>= 524 MiB` floor; `696.0 MiB` min free on initial `8 MP` calibration step) |
| Bounds-guard drain & post-ready compiles | `bounds-guard FINAL DRAIN: no fatal-site hits`; `0` prefill/decode/vision runtime JIT compiles (`1` expected `sample_tokens` Triton compile triggered by `logprobs=True` in `benchmarks/suite`, `0` errors across `17,271` steps) |

## 7. Row acceptance gates (`4/4` met)

| gate | result |
|---|---|
| Boot at `15,346,958,336 B` with pool matching capacity figure | **met**: `1,248,685` tokens (`313` blocks, `1.19 x 1M`) |
| 1M-context needle (`enable_thinking=false`, `0` cache hit) | **met**: `1,044,568` prompt tokens, exact needle found (`OMEGA-1M-9147`), TTFT `169.038 s` (`6,179.5 tok/s`), **`0` preemptions** |
| `3 x 262K` concurrent resident sessions | **met**: `259,474` / `259,470` / `259,470` prompt tokens concurrent (`cached_tokens=0`), `3/3` HTTP `200`, `3/3` needles found, `101.932 s` wall, peak KV `99.68 %`, **`0` preemptions** |
| Qwen 4 smoke (`7 of 7`) | **met**: `7 of 7` (effort `high` reasoning `41` toks -> `10063`, `enable_thinking=false` `0` rtok -> `OK`, `reasoning_effort="off"` `0` rtok -> `42`, Berlin non-stream + Tokyo stream `get_weather` `tool_calls`, streamed `stop`, image OCR `Q-8842-XK`) |
| `8 MP` (`3200x2560`) vision smoke & memory floor | **met**: `PASS` in `2.458 s` (`8,046` prompt tokens, `"8472"`), **`694.0 MiB`** min free VRAM (`>= 524 MiB`) |

## 8. Stock baseline comparison (`3.0.2.4` vs PR `#26` + `#31` smoke)

Controlled cloud smoke on `1 x NVIDIA A100-PCIE-40GB` (`sm_80`, capped at `14 GB` KV pin, `SEQS=8`, `CHUNK=2048`, `warm=0`) comparing stock `3.0.2.4` against `MERLIN_PREFILL_JIT_WARMUP=1` + `draft_head=int4` + `VLLM_MERLIN_DRAFT_MOE_QUANT=int4`:
- Cold prefill: `5,944 / 7,798 -> 8,090 / 8,883 tok/s` (**`+36.1 % / +13.9 %`**)
- `c=1` decode step latency: `14.04 / 13.89 -> 12.59 / 12.40 ms` (**`-10.3 % / -10.7 %`**)
- `c=4` concurrent throughput: `502.1 -> 544.4 ov tok/s` (**`+8.4 %`**, step gap `18.54 -> 16.67 ms`)
- Free VRAM & runtime JIT: **`+1,186 MiB`** min free (`2,961 MiB` on `14 GB` pin), **`10 -> 0`** runtime JIT hits (non-`logprobs` serving).
