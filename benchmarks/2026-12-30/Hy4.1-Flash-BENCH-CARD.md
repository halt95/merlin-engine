# Hy4.1 Flash — Merlin 3.0.3.4 bench card

> Measured 2026-12-29 (UTC) on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 × PP2 + EP, DFly2.1 with 3 drafts per step, FP8 KV, effort `high`, 8 seats, 1,024-token prefill chunks, 262,144-token context, images off (the default). The pack is [halt95/Hy4.1-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4.1-flash-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise. [Model page](../../models/hy4.1flash/README.md).

## 1. Single-stream decode

Thinking on unless the row says off. 4K, 32K and 130K: needle prompts of 3,839, 32,357 and 130,175 tokens, up to 256 tokens out (thinking off: up to 1,024); the reply may end earlier. Median with the range of 3 sends, every send cold. 262K: exactly 261,888 prompt tokens, 128 tokens out, 3 sends; 2 are cold, the last took 142,336 tokens from the cache. Step ms is the median inter-token interval; under DFly2.1 one step can give several tokens.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 135.9 | 134.5 to 138.8 | 22.23 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 124.2 | 121.7 to 131.7 | 23.02 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 115.4 | 115.2 to 123.3 | 24.56 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 117.1 | 110.4 to 124.6 | 26.36 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K, thinking off | 93.5 | 88.8 to 95.0 | 22.28 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K, thinking off | 93.8 | 89.2 to 94.1 | 22.90 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K, thinking off | 83.4 | 83.2 to 84.1 | 24.33 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K, thinking off | 76.1 | 74.5 to 77.0 | 25.96 |

Short coding prompts, thinking on, up to 1,024 tokens out: total tokens / wall time, median of 3 sends; 1 agent: one prompt, sent three times; 8 agents: 8 different prompts.

| layout | DFly2.1, 1 agent tok/s | DFly2.1, 8 agents tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 103.2 | 366.7 |

![Hy4.1 Flash, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](hy4.1-flash-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (DFly2.1)

Thinking on, 4K prompt; accepted draft tokens per draft step. One stream: section 1's 4K row; 8 streams: the 8-stream row of section 3.

| layout | 1 stream | 8 streams |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.01 | 2.15 |

## 3. Agents at once

4K prompts, thinking on, unless the row says otherwise. Streams: the streams' own decode rates added up, median and range of 3 rounds; 8 streams is also the shipped seat count. Coding agents: effort `high`; with 10 agents two wait for a seat. SUM: the agents' own decode rates added up; AGG: total tokens / wall time. Streams at 16K: conversations of about 16K tokens each, then follow-ups at the same moment, 512 tokens out; tokens decoded while all of them stream / that time, one run. Requests sent at once (streams and coding agents) have the same text and differ only in one access code, a little past the middle. Prompt tokens taken from the cache: 1,536 of 3,707 per stream; 8 coding agents 1,536, 10 coding agents 1,536 (prompt reading is inside this row's time), 2 streams at 32K 1,536 to 17,408 of 32,393.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 404.4 | 403.6 to 421.0 | 50.6 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 coding agents (4K in), SUM | 411.5 | 409.4 to 413.6 | 51.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, AGG | 282.4 | 281.7 to 283.1 | 28.2 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 151.2 | 145.2 to 155.2 | 75.6 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K | 439.4 | one run | 54.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 16K, thinking off | 168.1 | one run | 84.0 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4 streams at 16K, thinking off | 272.1 | one run | 68.0 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K, thinking off | 445.2 | one run | 55.7 |

## 4. Needles and long prefill

Cold cache; prefill = prompt tokens / first-token time. The found column is the separate needle test (needles at 10, 50 and 90 % of the prompt), not the timed run; seven of the twelve at 262K ran on 2026-12-30 on a later build of 3.0.3.4 than the other five. 4K and 131K: median of section 1's 3 sends; 10K and 100K: one send; 262K: median of the cold sends.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | - | 1.090 | 3,521 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10K | - | 2.571 | 3,870 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 100K | - | 24.71 | 4,113 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 5 of 5 | 31.68 | 4,109 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 12 of 12 | 65.37 | 4,006 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 7.927 | 4,082 |

## 5. Quality

GSM8K-200, greedy, thinking off, DFly2.1, at most 512 tokens: 197 of 200 (98.5 %).

How far the pack moves from the BF16 model: 38 fixed texts that are not in the calibration data (Python, C++, SQL and other code, English and Chinese prose, chat, maths, tool JSON and agent logs), 95,639 tokens, seven of the texts 12,289 tokens long. Both models read the same text, and at every position their next-token probabilities are compared. This tests the weights alone, without the engine, the drafter and the FP8 KV cache.

| Against the BF16 model | KL divergence, all texts | 31 shorter texts (9,623 tokens) | 7 long texts (86,016 tokens) | Same first choice |
|---|---:|---:|---:|---:|
| This pack | 0.234 | 0.100 | 0.248 | 88.2 % |
| Tencent's INT4 release | 0.246 | 0.114 | 0.261 | 87.9 % |
| The BF16 model itself, embedding table moved by one BF16 rounding step | 0.134 | 0.054 | 0.143 | 92.5 % |

KL divergence is the mean per token in nats, from the 20 most likely tokens, so a lower bound; lower is closer. The last row is the scale of this test: this model reacts strongly to tiny changes, most of all in long texts. Nine tenths of the tokens are in the long texts, so they set the total. KL figures from tests with other texts can't be compared with these.

Measured for 3.0.3.3; the pack hasn't changed since.

Needles: 131K 5 of 5, 262K 12 of 12.

## 6. KV pool

Tokens of FP8 KV cache at 262K context, read at start-up, at the shipped 8 seats. With images off, the lowest free room was 930 MiB per card after the start and 590 MiB under load (total minus used).

| layout | pool, DFly2.1 |
|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 609,398 |

## 7. 8 MP images and the memory floor

Generated 8 MP images with a number to read, 3 sends per size, median; lowest free room per card (total minus used) over the image window. Images are off by default; this row is a start with `VISION=1`. 2 of the 6 sends had the number right, 4 were still thinking at the 4,096-token limit. In a separate picture test 38 of 42 pictures were read right.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4.871 (4,096 × 2,048); 4.743 (4,992 × 1,664) | 736 | pass |

## 8. Real-text decode

Source code as the prompt (the public vLLM source, v0.33.0), thinking off, up to 512 tokens out, then a follow-up question on the same text; median of 3 prompts per depth. With thinking on, the same source code at 32K gave 107.5 and 102.2 tok/s (two sends, up to 1,024 tokens out).

| prompt tokens | decode tok/s | first token s | prefill tok/s | follow-up first token s | follow-up from cache | tokens per step |
|---|---|---|---|---|---|---|
| 32K | 117.0 | 8.750 | 3,656 | 0.53 | 97.6 % | 2.75 |
| 131K | 106.4 | 35.85 | 3,657 | 0.80 | 99.5 % | 2.59 |
| 258K | 105.6 | 72.31 | 3,565 | 1.18 | 99.7 % | 2.71 |

## 9. Other layouts

- The layout is the same as on the [3.0.3.3 card](../2026-12-24/Hy4.1-Flash-BENCH-CARD.md), which left the EP (expert parallelism) out of its name.
- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Hy4.1-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4.1-flash-W4A16-Merlin) ([model README](../../models/hy4.1flash/README.md)).
