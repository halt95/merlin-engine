# Qwen3.8-27B — Merlin 3.0.3.4 bench card, 2026-12-30

> Measured 2026-12-31 (UTC) on 2 × and 4 × RTX 3090.
> **Provenance.** Maintainer measurements on the reference host: 4 x RTX 3090 at 220 W with P2P enabled (aikitoria's open-gpu-kernel-modules P2P driver) and Zagitta's gpu-unlock, PCIe Gen4, no NVLink, driver 610.43.02. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.3.4 on vLLM 0.35.0. Two cards measured 2026-12-31 (UTC), four cards measured 2026-12-31 (UTC). Rows the runs did not measure keep an older figure, marked `kept` with its card and date. Cells are medians unless the row says otherwise.
>
> Checkpoint: [halt95/Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin). The previous-release columns are the [2026-11-12 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md) (two cards, 3.0.2.1) and the [2026-11-21 card](../2026-11-21/Qwen3.8-27B-BENCH-CARD.md) (four cards, 3.0.2.2). At 100K tokens and more their tok/s and tokens per event were read too high: up to 3.0.2.5 the server decoded the whole prompt again after the first token, and several steps reached the client as one. Compare those lengths by the time per step (ITL).
> Two cards: TP2 on GPUs 0 and 2, `27b-tp2-3090` as shipped, with P2P; thinking-on effort `medium` (the server default); start-ups 348 s, 98 s; KV pool 817,926 tokens.
> Four cards: TP4, `27b-tp4-3090` as shipped, with P2P; thinking-on effort `medium`; start-ups 228 s, 96 s; KV pool 1,989,326 tokens.
> One card: not run for this card; its tables keep the figures of the [3.0.2.1 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md), measured 2026-11-10 and 2026-11-11.
> MTP K=4, FP8 KV. [Model page](../../models/qwen38-27b/README.md).

## 1. Single-stream decode ladder

Same frozen ladder driver as the 3.0.2.1 card: T=0, a needle prompt at depth with one small picture, every send a cold prefill, ≤ 256 tokens with thinking on and the no-think answer-plus-summary task with thinking off (natural stop, ≤ 1,024 tokens); 3 sends per cell, each cell the median of the valid sends. tok/s = tokens after the first streamed event / time from the first to the last event. With MTP, read the median event interval (ITL) together with tokens per event.

### Four cards (TP4)

| prompt tokens | thinking | 3.0.3.4 tok/s | 3.0.2.2 tok/s | change | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|---|---|
| 4,046 | on | 312.6 | 315.5 | −1 % | 12.73 | 4.06 | 0.98 | 3/3 |
| 32,566 | on | 314.9 | - | - | 13.27 | 4.20 | 8.67 | 3/3 |
| 130,386 | on | 289.6 | 296.3 | −2 % | 15.07 | 4.34 | 45.99 | 3/3 |
| 4,105 | off | 216.8 | 219.2 | −1 % | 12.65 | 2.75 | 1.06 | 3/3 |
| 32,625 | off | 208.9 | - | - | 13.36 | 2.80 | 8.72 | 3/3 |
| 130,445 | off | 180.8 | 193.7 | −7 % | 15.10 | 2.83 | 45.95 | 3/3 |

### Two cards (TP2, GPUs 0 and 2)

| prompt tokens | thinking | 3.0.3.4 tok/s | 3.0.2.1 tok/s | change | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|---|---|
| 4,046 | on | 245.0 | 248.4 | −1 % | 16.61 | 4.06 | 1.69 | 3/3 |
| 32,566 | on | 232.5 | - | - | 18.22 | 4.20 | 14.76 | 3/3 |
| 130,386 | on | 186.1 | 196.7 | −5 % | 22.84 | 4.20 | 83.86 | 3/3 |
| 4,105 | off | 171.3 | 165.5 | +4 % | 16.62 | 2.85 | 1.73 | 3/3 |
| 32,625 | off | 156.3 | - | - | 18.14 | 2.85 | 14.90 | 3/3 |
| 130,445 | off | 126.5 | 133.4 | −5 % | 22.52 | 2.95 | 84.09 | 3/3 |

### One card (TP1), kept from the [3.0.2.1 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md) (measured 2026-11-10 and 2026-11-11)

| prompt tokens | thinking | 3.0.2.1 tok/s | 3.0.2 tok/s | change | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|---|---|
| 4,046 | on | 130.7 | 130.9 | 0 % | 32.41 | 4.13 | 3.27 | 3/3 |
| 32,566 | on | 123.5 | - | - | 35.53 | 4.27 | 28.57 | 3/3 |
| 130,386 | on | 101.6 | 99.7 | +2 % | 42.02 | 4.27 | 159.68 | 3/3 |
| 259,557 | on | 80.8 | - | - | 54.17 | 4.27 | 438.42 | 3/3 |
| 4,105 | off | 82.4 | 82.1 | 0 % | 32.37 | 2.66 | 3.33 | 3/3 |
| 32,625 | off | 80.7 | - | - | 34.52 | 2.82 | 28.38 | 3/3 |
| 130,445 | off | 67.5 | 66.7 | +1 % | 42.76 | 2.89 | 159.77 | 3/3 |
| 259,616 | off | 49.7 | - | - | 55.04 | 2.69 | 438.54 | 3/3 |

![Qwen3.8-27B · Merlin 3.0.3.4 over context depth: cold prefill, single-stream decode and decode step time; two and four cards measured on 3.0.3.4](qwen38-27b-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Exact 262K

Exactly 261,888 prompt tokens with a 128-token output cap, both thinking modes, one stream, 3 sends with one cache salt, sends 1 and 2 cold, send 3 with about 142,000 tokens from the cache; each send uses a different prompt text. Decode, ITL and tokens per event are the median of the 3 sends; TTFT is send 1's. The sends column gives the range of the three sends. With speculative decoding (MTP), the number of tokens produced per decode step depends on the text being generated, so over 128 tokens the rate varies from send to send with the text.

### Four cards (TP4)

| prompt tokens | thinking | 3.0.3.4 tok/s (median) | 3.0.3.4 sends, tok/s | 3.0.2.2 tok/s | change | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|---|---|
| 261,888 | on | 237.9 | 235.2–243.8 | 267.2 | −11 % | 17.30 | 4.00 | 124.9 |
| 261,888 | off | 156.3 | 138.2–167.1 | 189.8 | −18 % | 17.30 | 2.67 | 122.7 |

### Two cards (TP2, GPUs 0 and 2)

| prompt tokens | thinking | 3.0.3.4 tok/s (median) | 3.0.3.4 sends, tok/s | 3.0.2.1 tok/s | change | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|---|---|
| 261,888 | on | 141.1 | 141.0–141.5 | 159.9 | −12 % | 29.52 | 4.00 | 233.2 |
| 261,888 | off | 103.1 | 94.6–113.3 | 105.1 | −2 % | 28.84 | 2.91 | 232.6 |

### One card (TP1), kept from the [3.0.2.1 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md) (measured 2026-11-10 and 2026-11-11)

| prompt tokens | thinking | 3.0.2.1 tok/s (median) | 3.0.2.1 sends, tok/s | 3.0.2 tok/s | change | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|---|---|
| 261,888 | on | 74.9 | 74.4–77.7 | 76.8 | −2 % | 54.39 | 3.76 | 446.2 |
| 261,888 | off | 54.5 | 51.7–55.5 | 53.8 | +1 % | 53.58 | 2.84 | 445.3 |

## 3. Cold prefill

One cold send per depth (8 tokens out at 10K and 100K). The 262K row is the cold thinking-on send of table 2: prompt tokens / time to first token.

### Four cards (TP4)

| prompt tokens | 3.0.3.4 prefill | 3.0.2.2 prefill | change | TTFT s |
|---|---|---|---|---|
| 10,157 | 3,903 tok/s | 3,903 tok/s | 0 % | 2.60 |
| 101,845 | 3,042 tok/s | 3,023 tok/s | +1 % | 33.48 |
| 261,888 | 2,098 tok/s | 2,118 tok/s | −1 % | 124.9 |

### Two cards (TP2, GPUs 0 and 2)

| prompt tokens | 3.0.3.4 prefill | 3.0.2.1 prefill | change | TTFT s |
|---|---|---|---|---|
| 10,157 | 2,329 tok/s | 2,345 tok/s | −1 % | 4.36 |
| 101,845 | 1,691 tok/s | 1,687 tok/s | 0 % | 60.24 |
| 261,888 | 1,123 tok/s | 1,117 tok/s | +1 % | 233.2 |

### One card (TP1), kept from the [3.0.2.1 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md) (measured 2026-11-10 and 2026-11-11)

| prompt tokens | 3.0.2.1 prefill | 3.0.2 prefill | change | TTFT s |
|---|---|---|---|---|
| 10,157 | 1,234 tok/s | 1,219 tok/s | +1 % | 8.23 |
| 101,845 | 891 tok/s | 884 tok/s | +1 % | 114.33 |
| 261,888 | 587 tok/s | 586 tok/s | 0 % | 446.2 |

## 4. Agents at once

Eight 16K conversations, then eight simultaneous 512-token follow-ups, temperature 0. Thinking on is reasoning effort medium (the server default), each request setting medium. A 512-token follow-up may end inside the reasoning, and reasoning tokens count, so these totals measure decoded tokens, not finished answers. Total tok/s = tokens decoded while all eight stream / that overlap window. Each row is one run of 8, every reply ended without an error, with thinking on at the 512-token limit; a window under 5 s is short, so read that total loosely.

### Four cards (TP4)

| thinking | 3.0.3.4 total tok/s | 3.0.2.2 total tok/s | change | overlap window s |
|---|---|---|---|---|
| on | 951 | 1,012 | −6 % | 3.63 (short) |
| off | 936 | 857 | +9 % | 4.0 (short) |

### Two cards (TP2, GPUs 0 and 2)

| thinking | 3.0.3.4 total tok/s | 3.0.2.1 total tok/s | change | overlap window s |
|---|---|---|---|---|
| on | 723 | 740 | −2 % | 4.56 (short) |
| off | 665 | 677 | −2 % | 5.69 |

### One card (TP1), kept from the [3.0.2.1 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md)

One card's pool (271,506 tokens) holds one 262K conversation or two 131K ones, and its layout admits two sequences at most, so it has no 8-agent row.

## 5. GSM8K-200

200 problems, 5-shot, temperature 0; the 3.0.1 card's set and method.

### Four cards (TP4)

| thinking | right | cut at the limit |
|---|---|---|
| off, at most 512 tokens | 194/200 | 5 |

### Two cards (TP2, GPUs 0 and 2)

| thinking | right | cut at the limit |
|---|---|---|
| on, at most 8,192 tokens | 198/200 | 0 |
| off, at most 512 tokens | 198/200 | 3 |

### Earlier figures

The [3.0.2.1 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md), measured 2026-11-11, thinking off: one card 194/200, two cards 194/200, four cards 195/200; thinking on, four cards 198/200. One card has not been run again.

## 6. Coverage of this card

| figure | status on 3.0.3.4 |
|---|---|
| Decode ladder, exact 262K, cold prefill, 8 agents thinking on and off, two cards | Measured 2026-12-31 |
| GSM8K-200, two cards | Measured 2026-12-31: thinking on, at most 8,192 tokens: 198/200, 0 cut; thinking off, at most 512 tokens: 198/200, 3 cut |
| Sessions held at once, two cards (KV pool 817,926 tokens) | Measured 2026-12-31: 3 x 256K: needles found 3/3, lowest re-sent prompt from cache 100.0 %, all held at once yes; 6 x 128K: needles found 6/6, lowest re-sent prompt from cache 99.99 %, all held at once yes; peak KV pool use 100.0 %, preemptions 0 |
| 8 MP images, two cards | Measured 2026-12-31, thinking off: 4096x2048: read right 3 of 3, first token 5.1 s; 4992x1664: read right 2 of 3, first token 5.0 s; lowest free room 878 MiB (total minus used, floor 524) |
| Needles in prompts of their own, two cards | Measured 2026-12-31, thinking off, cold: 258,616 tokens: 2 of 2 found. The needles of the sessions are in the row above |
| Real-text decode, two cards | Measured 2026-12-31: 32,062 tokens: 178.2 tok/s at 3.26 tokens per event, needle 3/3; 131,065 tokens: 144.3 tok/s at 3.28 tokens per event, needle 3/3; 258,229 tokens: 107.6 tok/s at 3.07 tokens per event, needle 3/3. Source code as the prompt, thinking off, medians of 3 prompts |
| KV pool and lowest free room, two cards | Measured 2026-12-31: pool 817,926 tokens; lowest free room on any card 878 MiB (total minus used, floor 524) |
| Decode ladder, exact 262K, cold prefill, 8 agents thinking on and off, four cards | Measured 2026-12-31 |
| GSM8K-200, four cards | Measured 2026-12-31: thinking off, at most 512 tokens: 194/200, 5 cut |
| Needles in prompts of their own, four cards | Measured 2026-12-31, thinking off, cold: 130,663 tokens: 3 of 3 found; 258,616 tokens: 3 of 3 found |
| KV pool and lowest free room, four cards | Measured 2026-12-31: pool 1,989,326 tokens; lowest free room on any card 1,298 MiB (total minus used, floor 524) |
| Sessions held at once, 8 MP images and GSM8K-200 with thinking on, four cards | Not run for this card; sessions and images last on the [3.0.0 card](../2026-10-20/Qwen3.8-27B-BENCH-CARD.md), GSM8K 198/200 on the [3.0.2.1 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md) |
| Every row of the one-card layout | Kept from the [3.0.2.1 card](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md), not run for this card: measured 2026-11-10 and 2026-11-11 |

Other CPU load on the host: not recorded on these rows.
