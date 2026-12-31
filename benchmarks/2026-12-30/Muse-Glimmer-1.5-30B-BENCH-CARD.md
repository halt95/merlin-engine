# Muse Glimmer 1.5 30B — Merlin 3.0.3.4 bench card

> Measured 2026-12-30 (UTC) on 2 × and 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 and TP2 × PP2, DFlash2 with up to 15 drafts per step, FP8 KV, effort `medium`, 8 seats, 2,048-token prefill chunks, 1,048,576-token context. The pack is [halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise. The chat template writes the current date into every prompt, so the texts aren't the same as on the last card. [Model page](../../models/muse-glimmer/README.md).

## 1. Single-stream decode

Thinking on, up to 256 tokens out (a natural end of reply can come earlier), median with the range, 3 sends per cell. The 130K, 262K and 1M rows are the decode ladder: a needle prompt at depth, a cold prefill on every send; at 1M three cold prompts, each followed by two replies to other questions on the same text from the cache, and all of them count. Step ms is the median inter-token interval; under DFlash2 one step can emit several tokens. The 4K and 32K sends aren't forced cold. Prompt tokens taken from the cache per send: 4K: 0 to 2,112 of 3,834; 32K: 2,048 to 17,856 of 32,520.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2) | 4K | 308.4 | 286.3 to 337.7 | 19.03 |
| 2 × RTX 3090 (TP2) | 32K | 289.3 | 265.2 to 294.0 | 19.91 |
| 2 × RTX 3090 (TP2) | 130K | 351.6 | 330.4 to 384.1 | 21.75 |
| 2 × RTX 3090 (TP2) | 262K | 291.1 | 283.6 to 318.2 | 25.11 |
| 2 × RTX 3090 (TP2) | 1M | 220.4 | 130.1 to 286.2 | 41.44 |
| 4 × RTX 3090 (TP2 × PP2) | 4K | 353.6 | 307.2 to 353.9 | 18.31 |
| 4 × RTX 3090 (TP2 × PP2) | 32K | 303.0 | 274.9 to 317.9 | 18.89 |
| 4 × RTX 3090 (TP2 × PP2) | 130K | 345.7 | 320.3 to 373.6 | 20.22 |
| 4 × RTX 3090 (TP2 × PP2) | 262K | 359.2 | 353.2 to 383.2 | 22.17 |
| 4 × RTX 3090 (TP2 × PP2) | 1M | 267.6 | 179.8 to 341.7 | 35.23 |

Short coding prompts (up to 1,024 tokens out, 3 sends; Muse has no level with thinking off, so effort `medium`): 8 agents = total tokens / wall time.

| layout | DFlash2, 1 agent tok/s | DFlash2, 8 agents tok/s |
|---|---|---|
| 2 × RTX 3090 (TP2) | 185.9 | 827.5 |
| 4 × RTX 3090 (TP2 × PP2) | 181.1 | 787.3 |

![Muse Glimmer 1.5 30B, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](muse-glimmer-1.5-30b-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (DFlash2)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 (TP2) | 5.175 | 3.122 |
| 4 × RTX 3090 (TP2 × PP2) | 5.252 | 4.551 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams; 8 streams is also the shipped seat count. Coding agents: 4K target, effort `medium`; with 10 agents two wait for a seat. The 8-coding-agent rows are SUM (the agents' own decode rates added up); the 10-coding-agent rows are AGG (total tokens / wall time); the 2-streams-at-32K rows are SUM. The 8 streams get one text, a number per stream. Prompt tokens taken from the cache per stream: 2,048 to 2,112 of 3,836. 8 coding agents: 2,048 to 2,112 of 3,855; 10 coding agents: 2,048 to 2,112 of 3,855 (prompt reading is inside this row's time); 2 streams at 32K: 17,856 of 32,522.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2) | 8 streams | 872.9 | 871.7 to 887.4 | 109.1 |
| 2 × RTX 3090 (TP2) | 8 coding agents (4K in), SUM | 819.0 | 813.5 to 824.4 | 102.4 |
| 2 × RTX 3090 (TP2) | 10 coding agents, AGG | 471.0 | 470.0 to 472.0 | 47.1 |
| 2 × RTX 3090 (TP2) | 2 streams at 32K, SUM | 332.7 | 320.1 to 365.6 | 166.4 |
| 4 × RTX 3090 (TP2 × PP2) | 8 streams | 990.4 | 965.2 to 1,009.0 | 123.8 |
| 4 × RTX 3090 (TP2 × PP2) | 8 coding agents (4K in), SUM | 749.6 | 738.2 to 760.9 | 93.7 |
| 4 × RTX 3090 (TP2 × PP2) | 10 coding agents, AGG | 482.3 | 481.4 to 483.2 | 48.2 |
| 4 × RTX 3090 (TP2 × PP2) | 2 streams at 32K, SUM | 384.7 | 376.5 to 459.5 | 192.4 |

## 4. Needles and long prefill

Timing workload: cold cache; prefill = prompt tokens / first-token time. The found column is the three-position retrieval test (three needle positions by two repetitions, so 6 of 6 means all six were found), not the timed run; at 1M it is ten needles, at 10, 30, 50, 70 and 90 % of a text, asked after the timed replies on it. The first tokens are the decode ladder of section 1, at 1M of the cold prompts only.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2) | 131K | 6 of 6 | 45.79 | 2,849 |
| 2 × RTX 3090 (TP2) | 262K | 6 of 6 | 114.7 | 2,263 |
| 2 × RTX 3090 (TP2) | 1M | 10 of 10 | 1,013.1 | 1,020 |
| 4 × RTX 3090 (TP2 × PP2) | 131K | 6 of 6 | 25.57 | 5,102 |
| 4 × RTX 3090 (TP2 × PP2) | 262K | 6 of 6 | 63.54 | 4,086 |
| 4 × RTX 3090 (TP2 × PP2) | 1M | 10 of 10 | 553.9 | 1,867 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 2 × RTX 3090 (TP2) | 9.174 | 3,543 |
| 4 × RTX 3090 (TP2 × PP2) | 5.314 | 6,117 |

## 5. Quality

GSM8K-300, greedy, effort `medium`, DFlash2, 2 × RTX 3090: 294 of 300 (98.0 %).

Divergence from the BF16 model (24 held-out texts, 87,132 tokens, teacher-forced, 2 × RTX 3090, without the drafter): KL divergence 0.0305 (a lower bound, from the top 20 tokens), top-1 agreement 94.0 %.

KLD measured for 3.0.3.2; the pack hasn't changed since.

Needles on 2 ×: 131K 6 of 6, 262K 6 of 6, 1M 10 of 10. On the quad: 131K 6 of 6, 262K 6 of 6, 1M 10 of 10.

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up, at the shipped 8-seat pins.

| layout | pool, DFlash2 |
|---|---|
| 2 × RTX 3090 (TP2) | 2,360,018 |
| 4 × RTX 3090 (TP2 × PP2) | 7,860,528 |

## 7. 8 MP images and the memory floor

Generated 8 MP images with a number to read; lowest free room per card (total minus used) over the image window. On two cards the number was read right in 7 of 9 sends at 4,096 × 2,048 and 5 of 9 at 4,992 × 1,664, on four cards in 3 of 3 sends at 4,096 × 2,048 and 1 of 3 at 4,992 × 1,664; every picture is scaled to about 3.2 megapixels.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 2 × RTX 3090 (TP2) | 2.190 (4,096 × 2,048); 2.213 (4,992 × 1,664) | 1,470 | pass |
| 4 × RTX 3090 (TP2 × PP2) | 1.989 (4,096 × 2,048); 2.001 (4,992 × 1,664) | 1,248 | pass |

## 8. Other layouts

- 4 × RTX 3090 as TP4: opt-in, untested.
- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin) ([model README](../../models/muse-glimmer/README.md)).
