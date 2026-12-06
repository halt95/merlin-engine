# Qwen4-35B-A3B — bench card, 2026-12-06: 4 x NVIDIA L40S 48 GB (sm_89, P2P on)

> **Provenance.** Cloud-hosted full qualification run of `merlin serve qwen4-35b-a3b` on `4 x NVIDIA L40S` (`49,140 MiB` reported per card, `sm_89`, all-pairs P2P `OK`, `P2P=on`). Status under Merlin's row classification is **`🟡 testing`** (full-model cloud run passed with `P2P=on`; `P2P=off` untested; kernel parity qualification still to run).
> Engine: Merlin `3.0.2.4` (`5f3bd84`) plus PR `#26` (`pr-q4/1-generic`) and PR `#31` (`pr-q4/5b-community-profiles`).
> Served on row **`fn-qwen4-35b-4x48g-tp2pp2-sm89`** (TP2 x PP2 + EP, `partition=[21, 19]`, `32` seats, `CHUNK=2048`, `MTP K=3`, `draft_head=int4`, `VLLM_MERLIN_DRAFT_MOE_QUANT=int4`, `MERLIN_PREFILL_JIT_WARMUP=1`, `WARM=0`, `max_model_len=1,048,576`, FP8 KV from the checkpoint's `qsa_kv_scales.json`).
> Shipped KV pin: **`38,117,834,752 B` (`35.50 GiB`)** with `pin_vram_gib=44` (giving `>= 1,095 MiB` free headroom even on ECC-on `46,068 MiB` L40S hosts). Full single-stream `benchmarks/suite` (`sections 1–5`) ran at `36.00 GiB` (`38,654,705,664 B`), and then full `4/4` acceptance (`7/7` smoke, `3 x 262K`, `1M` needle, `8 MP` image) re-ran and passed at the shipped `35.50 GiB` pin.
> Checkpoint: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) (FP8 PLE table).
> Thinking on: effort `high` sent with every thinking-on request (`17` of `17` responses carried reasoning). Thinking off: `enable_thinking=false` (`0` of `42` responses carried reasoning). Invalid sends in `benchmarks/suite`: `0`.

## 1. Single-stream decode ladder (`36.00 GiB` KV pin)

T=0, a needle prompt at depth with the image, every send a cold prefill (`cache_salt`); thinking on `<= 256` tokens, thinking off = the answer-plus-summary task (natural stop, `<= 1,024` tokens); `3` sends per cell, each cell the median of the valid sends. `tok/s = tokens after the first streamed event / time from the first to the last event`.

| prompt tokens | thinking | decode tok/s | ITL ms | tokens/event | TTFT s | valid | completion tokens |
|---|---|---|---|---|---|---|---|
| 4,058 | on | 226.4 | 11.34 | 2.55 | 0.24 | 3/3 | 180-256 |
| 130,398 | on | 242.2 | 11.71 | 2.78 | 5.12 | 3/3 | 185-239 |
| 4,116 | off | 177.6 | 11.29 | 1.98 | 0.26 | 3/3 | 396-426 |
| 130,456 | off | 191.9 | 11.56 | 2.19 | 5.06 | 3/3 | 317-520 |

## 2. Exact 262K (`36.00 GiB` KV pin)

Exactly `261,888` prompt tokens with a `128`-token output cap, both thinking modes, one stream, `3` sends with one `cache_salt` (send 1 cold); each send uses a different prompt text. Decode, ITL and tokens per event are the median of the sends; TTFT is send 1's.

| prompt tokens | thinking | tok/s (median) | sends, tok/s | ITL ms | tokens/event | cold TTFT s | exact |
|---|---|---|---|---|---|---|---|
| 261,888 | on | 277.1 | 258.0-286.0 | 11.94 | 3.12 | 10.7 | yes |
| 261,888 | off | 223.1 | 219.2-224.4 | 11.88 | 2.51 | 10.6 | yes |

Thinking on: tokens served from the prefix cache per send: `0, 0, 139,200`.
Thinking off: tokens served from the prefix cache per send: `0, 0, 139,200`.

## 3. Cold prefill (`36.00 GiB` KV pin)

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,169 | 20,314 tok/s | 0.50 |
| 101,857 | 25,786 tok/s | 3.95 |
| 261,888 | 24,388 tok/s | 10.74 |

One cold send per depth (`8` tokens out at `10K` and `100K`). The `262K` row is the cold thinking-on send of section 2.

## 4. Time to first token (`36.00 GiB` KV pin)

`3` cold sends per depth, `8` tokens out, thinking on: the median time from the request to the first streamed token event, and the prompt tokens per second of that interval.

| prompt tokens | TTFT s | prefill tok/s | valid |
|---|---|---|---|
| 4,056 | 0.25 | 16,479 | 3/3 |
| 130,396 | 5.06 | 25,768 | 3/3 |

## 5. Needle panel (`36.00 GiB` KV pin)

Single-occurrence needles (the code appears once in the prompt, `55 %` into the haystack), an image in the prompt, thinking off, greedy, a fresh `cache_salt` per request, sent one at a time. Exact = the `ANSWER1` line equals the code.

| depth | planned | completed-valid | completion yield | exact pass (of valid) | Wilson 95 % CI | legacy pass | incomplete/invalid | prompt tokens (min-max) |
|---|---|---|---|---|---|---|---|---|
| 262,144 | 23 | 23 | 100 % | 23 | 85.7-100.0 % | 23 | 0 | 258,606-258,606 |
| 131,072 | 10 | 10 | 100 % | 10 | 72.2-100.0 % | 10 | 0 | 130,653-130,653 |

Invalid sends in this run: `0`.

## 6. Boot, KV pool, memory and compile hygiene (measured)

| figure | shipped `35.50 GiB` pin | `36.00 GiB` suite run |
|---|---|---|
| KV pin (`pin_vram_gib=44`) | **`38,117,834,752 B` (`35.50 GiB`)** | `38,654,705,664 B` (`36.00 GiB`) |
| KV pool read at boot | **`10,769,916` tokens** (`2,692` blocks; `10.27 x 1M` / `37 x 262K` / `68 x 131K`) | `10,921,999` tokens (`10.42 x 1M`) |
| Boot to ready (`WARM=0`, warm page cache) | `131 s` (re-pin log start to HTTP ready) | `135 s` |
| GPU memory post-boot `used` (GPUs 0,1 / 2,3) | — | `40,353 / 40,353 / 44,963 / 44,963 MiB` |
| GPU memory peak / min free (`8 MP`) | **`40,637 / 40,637 / 44,973 / 44,973 MiB`** (`3,590.0 MiB` min free on `49,140 MiB`; **`1,095 MiB >= 524 MiB` free vs ECC-on `46,068 MiB`**) | `41,605 / 41,605 / 45,759 / 45,759 MiB` (`2,804.0 MiB` min free on `49,140 MiB`; `309 MiB` vs ECC-on `46,068 MiB`) |
| Draft INT4 savings on PP1 shard | `draft_lm_head_quant`: `125.0 MiB`; `draft_moe_quant`: `768.0 -> 198.0 MiB` (`saved 570.0 MiB`) | same |
| Bounds-guard drain & post-ready compiles | `bounds-guard FINAL DRAIN: no fatal-site hits`; **`0`** runtime JIT compiles across full `4/4` acceptance (`errors=0`) | `bounds-guard FINAL DRAIN: no fatal-site hits`; `0` prefill/decode/vision runtime JIT (`1` expected `sample_tokens` Triton compile from `logprobs=True` in suite) |

## 7. Row acceptance gates (`4/4` met on both `35.50 GiB` shipped pin and `36.00 GiB`)

| gate | shipped `35.50 GiB` pin | `36.00 GiB` pin |
|---|---|---|
| Boot with pool matching capacity figure | **met**: `10,769,916` tokens (`10.27 x 1M`) | **met**: `10,921,999` tokens (`10.42 x 1M`) |
| 1M-context needle (`enable_thinking=false`, `0` cache hit) | **met**: `1,044,537` tok, exact (`OMEGA-1M-9147`), TTFT `56.781 s` (`18,395.8 tok/s`), **`0` preemptions** | **met**: `1,044,568` tok, TTFT `57.087 s` (`18,298.0 tok/s`), `0` preemptions |
| `3 x 262K` concurrent resident sessions | **met**: `259,496 / 259,470 / 259,480` tok (`cached_tokens=0`), `3/3` HTTP `200`, `3/3` needles found, `32.097 s` wall, peak KV `8.14 %`, **`0` preemptions** | **met**: `259,496 / 259,454 / 259,470` tok, `32.445 s` wall, peak KV `30.74 %`, `0` preemptions |
| Qwen 4 smoke (`7 of 7`) | **met**: `7 of 7` (`10063` with `41` rtok, `OK`, `42`, Berlin non-stream + Tokyo stream `get_weather`, streamed `stop`, OCR `Q-8842-XK`) | **met**: `7 of 7` |
| `8 MP` (`3200x2560`) vision smoke & memory floor | **met**: `PASS` in `1.504 s` (`8,046` tok, `"8472"`), **`3,590.0 MiB` min free** (`1,095 MiB` vs ECC-on `46,068 MiB`) | **met**: `PASS` in `1.503 s`, `2,804.0 MiB` min free on `49,140 MiB` |

## 8. Stock baseline comparison (`3.0.2.4` vs PR `#26` + `#31` smoke)

Controlled cloud smoke on `4 x NVIDIA L40S` (`sm_89`, `P2P=on`, `SEQS=32`, `CHUNK=2048`, `warm=0`) comparing stock `3.0.2.4` against `MERLIN_PREFILL_JIT_WARMUP=1` + `draft_head=int4` + `VLLM_MERLIN_DRAFT_MOE_QUANT=int4`:
- Cold prefill: `9,321 / 15,333 -> 13,929 / 24,276 tok/s` (**`+49.4 % / +58.3 %`**)
- `c=1` decode step latency: `12.09 / 11.95 -> 11.16 / 11.15 ms` (**`-7.7 % / -6.7 %`**)
- `c=4` step gap: `16.70 -> 15.00 ms`
- Free VRAM & runtime JIT: **`+284 MiB`** min free on PP1 shard, **`24 -> 0`** runtime JIT hits (non-`logprobs` serving).
