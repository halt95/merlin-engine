# Nemotron 3.5 Super VL — Merlin 3.0.3.4 bench card

> Measured 2026-12-30 to 2026-12-31 (UTC) on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 × PP2 + EP, MTP with 3 drafts per step, FP8 KV, thinking on (this template has no effort levels), 9 seats, 1,024-token prefill chunks, 1,048,576-token context. The pack is [halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise.  [Model page](../../models/nemotron-super-vl/README.md).

## 1. Single-stream decode

Temperature 0, thinking on unless the row says off. 4K to 130K: needle prompts of 4,269, 34,147 and 136,625 tokens (thinking off: 4,328, 34,206 and 136,684), each with one small picture; up to 256 tokens out with thinking on and 1,024 with thinking off, the reply may end earlier. Median with the range of 3 sends, every send cold. 6 of these replies with thinking off didn't end by themselves or missed the answer's form; they count, as on the last card. 262K: exactly 261,888 prompt tokens, 128 tokens out, 3 sends with one beginning; prompt tokens taken from the cache per send, thinking on: 0, 0, 131,520; thinking off: 0, 0, 131,520. The needle ladder's own deepest step, not in the table, gave 167.9 tok/s at 262,839 tokens with thinking on (3 sends) and 132.9 at 262,898 with thinking off (2 sends; a third reply ended after 168 tokens and doesn't count). Step ms is the median inter-token interval; with drafts one step can give several tokens.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) | tokens per step |
|---|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 177.8 | 177.0 to 182.5 | 20.22 | 3.56 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 177.8 | 172.8 to 180.2 | 20.51 | 3.61 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 176.2 | 162.4 to 176.6 | 20.95 | 3.66 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 144.9 | 144.9 to 148.6 | 21.29 | 3.05 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K, thinking off | 151.0 | 148.0 to 157.3 | 20.22 | 3.06 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K, thinking off | 160.3 | 149.2 to 165.6 | 20.48 | 3.28 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K, thinking off | 139.2 | 138.8 to 144.9 | 20.92 | 2.88 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K, thinking off | 145.5 | 135.1 to 148.8 | 21.29 | 3.05 |

![Nemotron 3.5 Super VL, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](super-vl-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Agents at once

Streams at 16K: conversations of about 16K tokens each about source code, then follow-ups at the same moment, 512 tokens out; tokens decoded while all streams run / that time window, one run. With thinking on, the 512 tokens can end inside the thinking, so the totals count decoded tokens, not finished answers. Per stream = tok/s divided by the number of streams. Time window: 6.4 s (8), 4.8 s (2, thinking off), 5.8 s (4, thinking off) and 6.8 s (8, thinking off). The same runs with thinking on also gave: 2 streams 203.4 tok/s (window 4.9 s) and 4 streams 365.7 tok/s (window 5.2 s).

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K | 603.0 | one run | 75.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 16K, thinking off | 194.9 | one run | 97.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4 streams at 16K, thinking off | 331.3 | one run | 82.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K, thinking off | 571.6 | one run | 71.5 |

## 3. Needles and long prefill

Cold cache; prefill = prompt tokens / first-token time. The found column is the separate needle test (the prompts of the sessions held at once with the needle at 15 to 85 %), not the timed run. 10K (10,671 tokens) and 100K (106,725) are one send each, thinking on, 8 tokens out; 131K (136,625) is the median of section 1's 3 sends, 262K (261,888) its first send.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10K | - | 2.142 | 4,982 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 100K | - | 20.76 | 5,141 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 9 of 9 | 27.58 | 4,953 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 5 of 5 | 61.48 | 4,260 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 6.180 | 5,525 |

## 4. Quality

GSM8K-200, greedy, thinking on, MTP, at most 8,192 tokens, 1 cut at the limit: 196 of 200 (98.0 %).

GSM8K-200, greedy, thinking off, at most 512 tokens, 0 cut at the limit: 195 of 200 (97.5 %).

Needles: 131K 9 of 9, 262K 5 of 5.

## 5. KV pool

Tokens of FP8 KV cache at 1,048,576-token context, read at start-up, at the shipped seats.

| layout | pool, MTP |
|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1,856,367 |

## 6. 8 MP images and the memory floor

Generated 8 MP images, 3 sends per size, median, 5 of 6 numbers read right; lowest free room per card (total minus used, every 100 ms, all cards) over the image window.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.503 (4,096 × 2,048); 1.446 (4,992 × 1,664) | 1,126 | pass |

## 7. Sessions held at once

Needle prompts sent at once, then each once more: when every prompt comes from the cache, the pool held all sessions together. Thinking off. Highest pool use 100.0 %, 0 preemptions.

| sessions | needles found | re-sent prompts served from cache (lowest) | all held at once |
|---|---|---|---|
| 5 x 262K | 5 of 5 | 99.98 % | yes |
| 9 x 131K | 9 of 9 | 99.96 % | yes |

## 8. Real-text decode

Source code as the prompt, thinking off, up to 512 tokens out, then a follow-up question about a detail in it; median of 3 prompts per depth. Prompt tokens, and follow-ups answered right: 32,032 (3 of 3), 131,071 (3 of 3) and 258,214 (3 of 3).

| prompt tokens | decode tok/s | first token s | prefill tok/s | follow-up first token s | follow-up from cache | tokens per step |
|---|---|---|---|---|---|---|
| 32K | 148.3 | 6.491 | 4,935 | 0.335 | 98.2 % | 3.01 |
| 131K | 142.3 | 29.38 | 4,462 | 0.448 | 99.9 % | 2.94 |
| 258K | 135.5 | 67.23 | 3,841 | 0.949 | 99.8 % | 2.86 |

## 9. Other layouts

- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) ([model README](../../models/nemotron-super-vl/README.md)).
