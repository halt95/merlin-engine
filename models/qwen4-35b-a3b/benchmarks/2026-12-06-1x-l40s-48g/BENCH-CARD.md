# Qwen4-35B-A3B — bench card, 2026-12-06: 1 x NVIDIA L40S 48 GB (sm_89)

> **Provenance.** Cloud-hosted full qualification run of `merlin serve qwen4-35b-a3b` on `1 x NVIDIA L40S` (`49,140 MiB` reported, `sm_89`). Status under Merlin's row classification is **`🟡 testing`** (full-model cloud run passed; kernel parity qualification still to run).
> Engine: Merlin `3.0.2.4` (`5f3bd84`) plus PR `#26` (`pr-q4/1-generic`) and PR `#31` (`pr-q4/5b-community-profiles`).
> Served on row **`fn-qwen4-35b-1x48g-sm89`** (TP1 x PP1, `8` seats, `CHUNK=2048`, `MTP K=3`, `draft_head=int4`, `VLLM_MERLIN_DRAFT_MOE_QUANT=int4`, `MERLIN_PREFILL_JIT_WARMUP=1`, `WARM=0`, KV pin `20,984,102,912 B` / `19.54 GiB` with `pin_vram_gib=44`, FP8 KV from the checkpoint's `qsa_kv_scales.json`, `max_model_len=1,048,576`).
> Checkpoint: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) (FP8 PLE table).
> Thinking on: effort `high` sent with every thinking-on request (`17` of `17` responses carried reasoning). Thinking off: `enable_thinking=false` (`0` of `42` responses carried reasoning). Invalid sends in `benchmarks/suite`: `0`.

## 1. Single-stream decode ladder

T=0, a needle prompt at depth with the image, every send a cold prefill (`cache_salt`); thinking on `<= 256` tokens, thinking off = the answer-plus-summary task (natural stop, `<= 1,024` tokens); `3` sends per cell, each cell the median of the valid sends. `tok/s = tokens after the first streamed event / time from the first to the last event`.

| prompt tokens | thinking | decode tok/s | ITL ms | tokens/event | TTFT s | valid | completion tokens |
|---|---|---|---|---|---|---|---|
| 4,058 | on | 188.0 | 14.25 | 2.64 | 0.36 | 3/3 | 222-256 |
| 130,398 | on | 196.1 | 14.51 | 2.75 | 9.04 | 3/3 | 179-256 |
| 4,116 | off | 149.2 | 14.15 | 2.09 | 0.41 | 3/3 | 356-412 |
| 130,456 | off | 154.5 | 14.55 | 2.22 | 8.97 | 3/3 | 339-454 |

## 2. Exact 262K

Exactly `261,888` prompt tokens with a `128`-token output cap, both thinking modes, one stream, `3` sends with one `cache_salt` (send 1 cold); each send uses a different prompt text. Decode, ITL and tokens per event are the median of the sends; TTFT is send 1's.

| prompt tokens | thinking | tok/s (median) | sends, tok/s | ITL ms | tokens/event | cold TTFT s | exact |
|---|---|---|---|---|---|---|---|
| 261,888 | on | 215.0 | 207.4-217.4 | 14.75 | 3.05 | 19.0 | yes |
| 261,888 | off | 172.4 | 158.2-179.6 | 14.54 | 2.42 | 18.9 | yes |

Thinking on: tokens served from the prefix cache per send: `0, 0, 139,200`.
Thinking off: tokens served from the prefix cache per send: `0, 0, 139,200`.

## 3. Cold prefill

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,169 | 13,422 tok/s | 0.76 |
| 101,857 | 14,653 tok/s | 6.95 |
| 261,888 | 13,766 tok/s | 19.02 |

One cold send per depth (`8` tokens out at `10K` and `100K`). The `262K` row is the cold thinking-on send of section 2.

## 4. Time to first token

`3` cold sends per depth, `8` tokens out, thinking on: the median time from the request to the first streamed token event, and the prompt tokens per second of that interval.

| prompt tokens | TTFT s | prefill tok/s | valid |
|---|---|---|---|
| 4,056 | 0.35 | 11,479 | 3/3 |
| 130,396 | 9.00 | 14,484 | 3/3 |

## 5. Needle panel

Single-occurrence needles (the code appears once in the prompt, `55 %` into the haystack), an image in the prompt, thinking off, greedy, a fresh `cache_salt` per request, sent one at a time. Exact = the `ANSWER1` line equals the code.

| depth | planned | completed-valid | completion yield | exact pass (of valid) | Wilson 95 % CI | legacy pass | incomplete/invalid | prompt tokens (min-max) |
|---|---|---|---|---|---|---|---|---|
| 262,144 | 23 | 23 | 100 % | 23 | 85.7-100.0 % | 23 | 0 | 258,606-258,606 |
| 131,072 | 10 | 10 | 100 % | 10 | 72.2-100.0 % | 10 | 0 | 130,653-130,653 |

Invalid sends in this run: `0`.

## 6. Boot, KV pool, memory and compile hygiene (measured)

| figure | measured on `1 x NVIDIA L40S` (`49,140 MiB` reported) |
|---|---|
| Boot to ready (`WARM=0`, cold container page cache) | **336 s** |
| KV pool read at boot | **1,708,938 tokens** (`428` blocks; `1.63 x 1M` / `6 x 262K` / `10 x 131K` separate fits) |
| KV pin (`pin_vram_gib=44`) | `20,984,102,912 B` (`19.54 GiB`) |
| Draft INT4 savings logged at boot | `draft_lm_head_quant`: `250.1 MiB` (target keeps BF16); `draft_moe_quant`: `1,536.0 MiB -> 396.0 MiB` (`saved 1,140.0 MiB`) |
| GPU memory immediately after boot (`nvidia-smi` `used`) | `43,901 MiB` (`4,662 MiB` free of `49,140 MiB`) |
| GPU memory peak / min free (`8 MP` + suite acceptance) | `45,153.0 MiB` peak used (**`3,410.0 MiB` min free** on `49,140 MiB`; still leaves **`915 MiB >= 524 MiB`** headroom on ECC-on `46,068 MiB` L40S) |
| Bounds-guard drain & post-ready compiles | `bounds-guard FINAL DRAIN: no fatal-site hits`; `0` prefill/decode/vision runtime JIT compiles (`1` expected `sample_tokens` Triton compile triggered by `logprobs=True` in `benchmarks/suite`, `0` errors across `17,149` steps) |

## 7. Row acceptance gates

| gate | result |
|---|---|
| Boot at `20,984,102,912 B` with pool matching capacity figure | **met**: `1,708,938` tokens (`428` blocks, `1.63 x 1M`) |
| 1M-context needle (`enable_thinking=false`, `0` cache hit) | **met**: `1,044,568` prompt tokens, exact needle found (`OMEGA-1M-9147`), TTFT `102.982 s` (`10,143.2 tok/s`), **`0` preemptions** |
| `3 x 262K` concurrent resident sessions | **met**: `259,470` / `259,496` / `259,454` prompt tokens concurrent (`cached_tokens=0`), `3/3` HTTP `200`, `3/3` needles found, `59.801 s` wall, peak KV `99.3 %`, **`0` preemptions** |
| Qwen 4 smoke (`6 of 7` on default script; streaming parser verified) | **transparent note**: cases `1_think_high` (`41` rtok -> `10063`), `2_think_off_bool` (`OK`), `3_think_off_effort` (`42`), `4_tool_nonstream` (`Berlin`), `6_stream_chat_stop`, and `7_image_ocr` (`Q-8842-XK`) passed; `5_tool_stream` (`"Call the get_weather tool for Tokyo right now."` with `enable_thinking=false`) emitted identical greedy plain text in both `stream=true` and `stream=false`, whereas `Berlin` non-thinking, `Tokyo` thinking-on, and an alternate `Tokyo` non-thinking prompt (`"What is the current weather in Tokyo? Call get_weather."`) all streamed clean `finish_reason="tool_calls"` deltas for `get_weather` (proving zero streaming tool-parser regression) |
| `8 MP` (`3200x2560`) vision smoke & memory floor | **met**: `PASS` in `1.891 s` (`8,046` prompt tokens, `"8472"`), peak `45,153.0 MiB` (`3,410.0 MiB` min free on `49,140 MiB`; `915 MiB` headroom on ECC-on `46,068 MiB`) |

## 8. Stock baseline comparison (`3.0.2.4` vs PR `#26` + `#31` smoke)

Controlled cloud smoke on `1 x NVIDIA L40S` (`sm_89`, capped at `16 GB` KV pin, `SEQS=8`, `CHUNK=2048`, `warm=0`) comparing stock `3.0.2.4` against `MERLIN_PREFILL_JIT_WARMUP=1` + `draft_head=int4` + `VLLM_MERLIN_DRAFT_MOE_QUANT=int4`:
- Cold prefill: `7,158 / 9,520 -> 11,197 / 13,858 tok/s` (**`+56.4 % / +45.6 %`**)
- `c=1` decode: `134.2 -> 168.3 tok/s` (**`+25.5 %`**, step `16.60 -> 13.47 ms`)
- `c=4` concurrent throughput: `432.0 -> 545.8 ov tok/s` (**`+26.4 %`**, step gap `21.33 -> 17.68 ms`)
- Free VRAM & runtime JIT: **`+1,176 MiB`** min free (`9,162 MiB` on `16 GB` pin), **`10 -> 0`** runtime JIT hits (non-`logprobs` serving).
