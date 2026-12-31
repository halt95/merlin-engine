# ThinkingCap — Merlin 3.0.3.4 bench card, 2026-12-30

> Measured 2026-12-31 (UTC) on 2 × and 4 × RTX 3090.
> **Provenance.** Maintainer measurements on the reference host: 4 x RTX 3090 at 220 W with P2P enabled (aikitoria's open-gpu-kernel-modules P2P driver) and Zagitta's gpu-unlock, PCIe Gen4, no NVLink, driver 610.43.02. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.3.4 on vLLM 0.35.0. Two cards measured 2026-12-31 (UTC), four cards measured 2026-12-31 (UTC). Cells are medians unless the row says otherwise.
>
> Checkpoint: [halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin). The previous-release columns are the [2026-11-12 card](../2026-11-12/ThinkingCap-BENCH-CARD.md) (two cards, 3.0.2.1) and the [2026-11-21 card](../2026-11-21/ThinkingCap-BENCH-CARD.md) (four cards, 3.0.2.2). At 100K tokens and more their tok/s and tokens per event were read too high: up to 3.0.2.5 the server decoded the whole prompt again after the first token, and several steps reached the client as one. Compare those lengths by the time per step (ITL).
> Two cards: TP2 on GPUs 0 and 2, `27b-tp2-3090` as shipped, with P2P; thinking-on effort `medium` (the server default); start-ups 358 s, 98 s; KV pool 817,926 tokens.
> Four cards: TP4, `27b-tp4-3090` as shipped, with P2P; thinking-on effort `medium`; start-ups 224 s, 94 s; KV pool 1,989,326 tokens.
> MTP K=4, FP8 KV. [Model page](../../models/thinkingcap/README.md).

## 1. Single-stream decode ladder

Same frozen ladder driver as the 3.0.2.1 card: T=0, a needle prompt at depth with one small picture, every send a cold prefill, ≤ 256 tokens with thinking on and the no-think answer-plus-summary task with thinking off (natural stop, ≤ 1,024 tokens); 3 sends per cell, each cell the median of the valid sends. tok/s = tokens after the first streamed event / time from the first to the last event. With MTP, read the median event interval (ITL) together with tokens per event.

### Four cards (TP4)

| prompt tokens | thinking | 3.0.3.4 tok/s | 3.0.2.2 tok/s | change | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|---|---|
| 4,046 | on | 309.9 | 287.2 | +8 % | 12.69 | 4.05 | 0.97 | 3/3 |
| 32,566 | on | 277.4 | 290.8 | −5 % | 13.36 | 3.65 | 8.66 | 3/3 |
| 130,386 | on | 255.0 | 277.0 | −8 % | 15.04 | 3.78 | 46.07 | 3/3 |
| 4,105 | off | 229.8 | 222.0 | +4 % | 12.63 | 2.92 | 1.05 | 3/3 |
| 32,625 | off | 205.3 | 210.3 | −2 % | 13.40 | 2.76 | 8.70 | 3/3 |
| 130,445 | off | 171.0 | 184.8 | −7 % | 15.12 | 2.68 | 46.05 | 3/3 |

### Two cards (TP2, GPUs 0 and 2)

| prompt tokens | thinking | 3.0.3.4 tok/s | 3.0.2.1 tok/s | change | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|---|---|
| 4,046 | on | 244.9 | 244.0 | 0 % | 16.54 | 3.98 | 1.73 | 3/3 |
| 32,566 | on | 207.1 | 209.8 | −1 % | 18.22 | 3.72 | 14.84 | 3/3 |
| 130,386 | on | 169.4 | 179.1 | −5 % | 22.77 | 3.75 | 84.34 | 3/3 |
| 4,105 | off | 177.4 | 175.5 | +1 % | 16.69 | 2.97 | 1.74 | 3/3 |
| 32,625 | off | 154.8 | 160.8 | −4 % | 18.32 | 2.84 | 14.95 | 3/3 |
| 130,445 | off | 116.8 | 122.1 | −4 % | 22.72 | 2.70 | 83.49 | 3/3 |

![ThinkingCap · Merlin 3.0.3.4 over context depth: cold prefill and single-stream decode; two and four cards measured on 3.0.3.4](thinkingcap-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Exact 262K

Exactly 261,888 prompt tokens with a 128-token output cap, both thinking modes, one stream, 3 sends with one cache salt, sends 1 and 2 cold, send 3 with about 142,000 tokens from the cache; each send uses a different prompt text. Decode, ITL and tokens per event are the median of the 3 sends; TTFT is send 1's. The sends column gives the range of the three sends. With speculative decoding (MTP), the number of tokens produced per decode step depends on the text being generated, so over 128 tokens the rate varies from send to send with the text.

### Four cards (TP4)

| prompt tokens | thinking | 3.0.3.4 tok/s (median) | 3.0.3.4 sends, tok/s | 3.0.2.2 tok/s | change | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|---|---|
| 261,888 | on | 216.1 | 209.6–221.2 | 274.2 | −21 % | 17.37 | 3.66 | 126.1 |
| 261,888 | off | 149.4 | 143.4–150.7 | 170.8 | −13 % | 17.32 | 2.56 | 123.0 |

### Two cards (TP2, GPUs 0 and 2)

| prompt tokens | thinking | 3.0.3.4 tok/s (median) | 3.0.3.4 sends, tok/s | 3.0.2.1 tok/s | change | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|---|---|
| 261,888 | on | 144.0 | 137.5–144.4 | 163.3 | −12 % | 29.20 | 4.07 | 232.7 |
| 261,888 | off | 96.4 | 92.8–96.4 | 101.2 | −5 % | 28.75 | 2.72 | 232.3 |

## 3. Cold prefill

One cold send per depth (8 tokens out at 10K and 100K). The 262K row is the cold thinking-on send of table 2: prompt tokens / time to first token.

### Four cards (TP4)

| prompt tokens | 3.0.3.4 prefill | 3.0.2.2 prefill | change | TTFT s |
|---|---|---|---|---|
| 10,157 | 3,907 tok/s | 3,900 tok/s | 0 % | 2.60 |
| 101,845 | 3,038 tok/s | 3,025 tok/s | 0 % | 33.52 |
| 261,888 | 2,076 tok/s | 2,118 tok/s | −2 % | 126.1 |

### Two cards (TP2, GPUs 0 and 2)

| prompt tokens | 3.0.3.4 prefill | 3.0.2.1 prefill | change | TTFT s |
|---|---|---|---|---|
| 10,157 | 2,338 tok/s | 2,332 tok/s | 0 % | 4.34 |
| 101,845 | 1,708 tok/s | 1,679 tok/s | +2 % | 59.63 |
| 261,888 | 1,125 tok/s | 1,116 tok/s | +1 % | 232.7 |

## 4. Agents at once

Eight 16K conversations, then eight simultaneous 512-token follow-ups, temperature 0. Thinking on is reasoning effort medium (the server default), each request setting medium. A 512-token follow-up may end inside the reasoning, and reasoning tokens count, so these totals measure decoded tokens, not finished answers. Total tok/s = tokens decoded while all eight stream / that overlap window. Each row is one run of 8, every reply ended without an error, with thinking on at the 512-token limit; a window under 5 s is short, so read that total loosely.

### Four cards (TP4)

| thinking | 3.0.3.4 total tok/s | 3.0.2.2 total tok/s | change | overlap window s |
|---|---|---|---|---|
| on | 997 | 997 | 0 % | 3.42 (short) |
| off | 905 | 875 | +3 % | 4.21 (short) |

### Two cards (TP2, GPUs 0 and 2)

| thinking | 3.0.3.4 total tok/s | 3.0.2.1 total tok/s | change | overlap window s |
|---|---|---|---|---|
| on | 719 | 731 | −2 % | 4.82 (short) |
| off | 651 | 663 | −2 % | 5.74 |

## 5. GSM8K-200

200 problems, 5-shot, temperature 0; the 3.0.1 card's set and method.

### Four cards (TP4)

| thinking | right | cut at the limit |
|---|---|---|
| off, at most 512 tokens | 193/200 | 4 |

### Two cards (TP2, GPUs 0 and 2)

| thinking | right | cut at the limit |
|---|---|---|
| on, at most 8,192 tokens | 197/200 | 0 |
| off, at most 512 tokens | 193/200 | 4 |

### Earlier figures

The [3.0.2.1 card](../2026-11-12/ThinkingCap-BENCH-CARD.md), measured 2026-11-11, thinking off: two cards 195/200, four cards 193/200; thinking on, four cards 196/200. The [3.0.2.2 card](../2026-11-21/ThinkingCap-BENCH-CARD.md), measured 2026-11-21, four cards: thinking on 197/200, thinking off 194/200.

## 6. Coverage of this card

| figure | status on 3.0.3.4 |
|---|---|
| Decode ladder, exact 262K, cold prefill, 8 agents thinking on and off, two cards | Measured 2026-12-31 |
| GSM8K-200, two cards | Measured 2026-12-31: thinking on, at most 8,192 tokens: 197/200, 0 cut; thinking off, at most 512 tokens: 193/200, 4 cut |
| Sessions held at once, two cards (KV pool 817,926 tokens) | Measured 2026-12-31: 3 x 256K: needles found 3/3, lowest re-sent prompt from cache 100.0 %, all held at once yes; 6 x 128K: needles found 6/6, lowest re-sent prompt from cache 99.99 %, all held at once yes; peak KV pool use 100.0 %, preemptions 0 |
| 8 MP images, two cards | Measured 2026-12-31, thinking off: 4096x2048: read right 3 of 3, first token 5.1 s; 4992x1664: read right 1 of 3, first token 5.0 s; lowest free room 878 MiB (total minus used, floor 524) |
| Needles in prompts of their own, two cards | Measured 2026-12-31, thinking off, cold: 258,616 tokens: 2 of 2 found. The needles of the sessions are in the row above |
| Real-text decode, two cards | Measured 2026-12-31: 32,062 tokens: 173.0 tok/s at 3.16 tokens per event, needle 3/3; 131,065 tokens: 147.2 tok/s at 3.35 tokens per event, needle 3/3; 258,229 tokens: 109.0 tok/s at 3.10 tokens per event, needle 3/3. Source code as the prompt, thinking off, medians of 3 prompts |
| KV pool and lowest free room, two cards | Measured 2026-12-31: pool 817,926 tokens; lowest free room on any card 878 MiB (total minus used, floor 524) |
| Decode ladder, exact 262K, cold prefill, 8 agents thinking on and off, four cards | Measured 2026-12-31 |
| GSM8K-200, four cards | Measured 2026-12-31: thinking off, at most 512 tokens: 193/200, 4 cut |
| Needles in prompts of their own, four cards | Measured 2026-12-31, thinking off, cold: 130,663 tokens: 2 of 3 found; 258,616 tokens: 3 of 3 found |
| KV pool and lowest free room, four cards | Measured 2026-12-31: pool 1,989,326 tokens; lowest free room on any card 1,298 MiB (total minus used, floor 524) |
| Sessions held at once, 8 MP images and GSM8K-200 with thinking on, four cards | Not run for this card; sessions and images last on the [3.0.0 card](../2026-10-20/ThinkingCap-BENCH-CARD.md), GSM8K 197/200 on the [3.0.2.2 card](../2026-11-21/ThinkingCap-BENCH-CARD.md) |

Other CPU load on the host: not recorded on these rows.
