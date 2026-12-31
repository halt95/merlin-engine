# Ornith 1.5 — Merlin 3.0.3.4 bench card

> Measured 2026-12-31 (UTC) on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 × PP2 + EP, MTP with 3 drafts per step, FP8 KV, thinking on (this template has no effort levels), 8 seats, 1,024-token prefill chunks, 262,144-token context. The pack is [halt95/Ornith-1.5-122B-A10B-W4A16-Merlin](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise.  [Model page](../../models/ornith1.5/README.md).

## 1. Single-stream decode

Temperature 0, thinking on unless the row says off. 4K to 130K: needle prompts of 4,046, 32,566 and 130,386 tokens (thinking off: 4,105, 32,625 and 130,445), each with one small picture; up to 256 tokens out with thinking on and 1,024 with thinking off, the reply may end earlier. Median with the range of 3 sends, every send cold. 262K: exactly 261,888 prompt tokens, 128 tokens out, 3 sends with one beginning; prompt tokens taken from the cache per send, thinking on: 0, 0, 138,240; thinking off: 0, 0, 138,240. Step ms is the median inter-token interval; with drafts one step can give several tokens.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) | tokens per step |
|---|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 170.6 | 163.5 to 174.9 | 16.40 | 2.78 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 153.9 | 147.2 to 156.7 | 17.01 | 2.59 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 129.2 | 128.4 to 134.3 | 18.30 | 2.34 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 118.6 | 110.7 to 121.2 | 19.88 | 2.33 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K, thinking off | 125.1 | 121.5 to 138.3 | 16.45 | 2.05 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K, thinking off | 119.4 | 118.4 to 120.8 | 17.04 | 2.03 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K, thinking off | 111.7 | 110.9 to 112.3 | 18.25 | 2.04 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K, thinking off | 101.9 | 97.6 to 105.3 | 19.82 | 2.00 |

![Ornith 1.5, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](ornith-1.5-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Agents at once

Streams at 16K: conversations of about 16K tokens each about source code, then follow-ups at the same moment, 512 tokens out; tokens decoded while all streams run / that time window, one run. With thinking on, the 512 tokens can end inside the thinking, so the totals count decoded tokens, not finished answers. Per stream = tok/s divided by the number of streams. Time window: 7.0 s (8), 5.7 s (2, thinking off), 6.7 s (4, thinking off) and 7.0 s (8, thinking off). The same runs with thinking on also gave: 2 streams 239.1 tok/s (window 4.2 s) and 4 streams 337.8 tok/s (window 5.9 s).

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K | 553.1 | one run | 69.1 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 16K, thinking off | 177.6 | one run | 88.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4 streams at 16K, thinking off | 293.6 | one run | 73.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K, thinking off | 516.3 | one run | 64.5 |

## 3. Needles and long prefill

Cold cache; prefill = prompt tokens / first-token time. The found column is the separate needle test (thinking off, a picture in each prompt; 131K: six own prompts with the needle at 10, 50 and 90 % of the text; 262K: two own prompts at 10 and 50 % and the three prompts of the sessions held at once), not the timed run. 10K and 100K are one send each, thinking on, 8 tokens out; 131K is the median of section 1's 3 sends, 262K its first send.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10K | - | 1.558 | 6,519 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 100K | - | 24.43 | 4,169 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 6 of 6 | 35.75 | 3,648 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 5 of 5 | 112.89 | 2,320 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 5.192 | 6,272 |

## 4. Quality

GSM8K-200, greedy, thinking on, MTP, at most 8,192 tokens, 0 cut at the limit: 195 of 200 (97.5 %).

GSM8K-200, greedy, thinking off, at most 512 tokens, 0 cut at the limit: 193 of 200 (96.5 %).

Needles: 131K 6 of 6, 262K 5 of 5.

## 5. KV pool

Tokens of FP8 KV cache at 262K context, read at start-up, at the shipped seats.

| layout | pool, MTP |
|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 853,953 |

## 6. 8 MP images and the memory floor

Generated 8 MP images, 3 sends per size, median, every number read right; lowest free room per card (total minus used, every 100 ms, all cards) over the image window.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.944 (4,096 × 2,048); 2.905 (4,992 × 1,664) | 1,514 | pass |

## 7. Sessions held at once

Needle prompts sent at once, then each once more: when every prompt comes from the cache, the pool held all sessions together. Thinking off.

| sessions | needles found | re-sent prompts served from cache (lowest) | all held at once |
|---|---|---|---|
| 3 x 262K | 3 of 3 | 99.98 % | yes |

## 8. Other layouts

- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Ornith-1.5-122B-A10B-W4A16-Merlin](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin) ([model README](../../models/ornith1.5/README.md)).
