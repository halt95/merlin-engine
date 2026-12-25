# Hy4.1 Flash — Merlin 3.0.3.3 bench card

> Measured 2026-12-24 (UTC) on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: DFly2.1 with 3 drafts per step, FP8 KV, effort `high`, 8 seats, 1,024-token prefill chunks, images off (the default). The pack is [halt95/Hy4.1-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4.1-flash-W4A16-Merlin), made from [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) (Tencent Hy License 1.0; 4-bit routed experts, FP8 attention projections and Engram tables, FP8 KV). Cells are medians. All cells come from the release engine, except the KL divergence, which is measured on the weights alone. New lane in 3.0.3.3, so there is no earlier card. [Model page](../../models/hy4.1flash/README.md).

## 1. Single-stream decode

Thinking on unless the row says off, up to 256 tokens out (thinking off: up to 1,024; a natural end of reply can come earlier), median with the range, 3 sends per cell. The 4K, 32K and 130K rows are the decode ladder: a needle prompt at depth, a cold prefill on every send. The 262K rows are 261,888 prompt tokens with 128 tokens out; the first two sends are cold, the third took 142,336 tokens from the cache. Step ms is the median inter-token interval; under DFly2.1 one step can emit several tokens.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 4K | 133.2 | 131.9 to 135.5 | 22.66 |
| 4 × RTX 3090 (TP2 × PP2) | 32K | 119.6 | 119.1 to 129.1 | 23.42 |
| 4 × RTX 3090 (TP2 × PP2) | 130K | 114.1 | 111.5 to 118.3 | 25.05 |
| 4 × RTX 3090 (TP2 × PP2) | 262K | 113.5 | 108.6 to 115.5 | 26.76 |
| 4 × RTX 3090 (TP2 × PP2) | 4K, thinking off | 93.9 | 91.1 to 94.5 | 22.78 |
| 4 × RTX 3090 (TP2 × PP2) | 32K, thinking off | 88.1 | 86.5 to 91.7 | 23.23 |
| 4 × RTX 3090 (TP2 × PP2) | 130K, thinking off | 84.1 | 80.7 to 88.7 | 24.93 |
| 4 × RTX 3090 (TP2 × PP2) | 262K, thinking off | 73.6 | 72.8 to 83.2 | 26.47 |

Source code as the prompt (the public vLLM source, v0.33.0), thinking off, up to 512 tokens out, median of 3 prompts; then a follow-up question on the same text:

| layout | prompt | decode tok/s | first token s | follow-up, first token s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 32K | 119.7 | 9.03 | 0.56 |
| 4 × RTX 3090 (TP2 × PP2) | 131K | 108.2 | 36.90 | 0.80 |
| 4 × RTX 3090 (TP2 × PP2) | 258K | 103.3 | 74.47 | 1.26 |

With thinking on, the same source code at 32K gave 102.0 and 94.5 tok/s (two sends, median of three runs each, up to 1,024 tokens out, temperature 0.6, top_p 0.95, top_k 20, seed 1234, and `min_p` 0.1, the server's default).

Short coding prompts (up to 1,024 tokens out, 3 sends, thinking on): total tokens / wall time.

| layout | DFly2.1, 1 agent tok/s | DFly2.1, 8 agents tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 97.2 | 353.1 |

![Hy4.1 Flash, Merlin 3.0.3.3, four RTX 3090: cold prefill and single-stream decode](hy4.1-flash-merlin-3.0.3.3-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (DFly2.1)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 2.01 | 2.20 |

## 3. Agents at once

4K prompts, thinking on, unless the row says otherwise. Streams: total tok/s across streams, 3 rounds; 8 streams is also the shipped seat count. Coding agents: 4K target, effort `high`; with 10 agents two wait for a seat. The 8-coding-agent row is SUM (the agents' own decode rates added up); the 10-coding-agent row is AGG (total tokens / wall time); the 2-streams-at-32K row is SUM. Streams at 16K: conversations of about 16K tokens each, then simultaneous 512-token follow-ups, tokens decoded while all streams run / that time, one round; the text is the public vLLM source code (v0.33.0), earlier cards used other text, so don't set these rows beside theirs.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 8 streams | 395.5 | 383.3 to 401.5 | 49.4 |
| 4 × RTX 3090 (TP2 × PP2) | 8 coding agents (4K in), SUM | 396.9 | 395.0 to 398.8 | 49.6 |
| 4 × RTX 3090 (TP2 × PP2) | 10 coding agents, AGG | 276.8 | 275.0 to 278.6 | 27.7 |
| 4 × RTX 3090 (TP2 × PP2) | 2 streams at 32K, SUM | 149.7 | 144.0 to 150.1 | 74.9 |
| 4 × RTX 3090 (TP2 × PP2) | 8 streams at 16K | 404.2 | - | 50.5 |
| 4 × RTX 3090 (TP2 × PP2) | 2 streams at 16K, thinking off | 167.6 | - | 83.8 |
| 4 × RTX 3090 (TP2 × PP2) | 4 streams at 16K, thinking off | 277.2 | - | 69.3 |
| 4 × RTX 3090 (TP2 × PP2) | 8 streams at 16K, thinking off | 427.9 | - | 53.5 |

## 4. Needles and long prefill

Timing workload: cold cache; prefill = prompt tokens / first-token time. The found column is the three-position retrieval test (needles at 10, 50 and 90 % of the prompt, five prompts at 131K and twelve at 262K), not the timed run. The 4K and 32K first-token times come from the runs of section 1.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 4K | - | 1.085 | 3,538 |
| 4 × RTX 3090 (TP2 × PP2) | 10K | - | 2.593 | 3,837 |
| 4 × RTX 3090 (TP2 × PP2) | 100K | - | 24.90 | 4,082 |
| 4 × RTX 3090 (TP2 × PP2) | 131K | 5/5 | 32.31 | 4,029 |
| 4 × RTX 3090 (TP2 × PP2) | 262K | 12/12 | 66.04 | 3,966 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 7.862 | 4,115 |

## 5. Quality

GSM8K-200, greedy, thinking off, DFly2.1: 198 of 200 (99.0 %) on 4 × RTX 3090.

How far the pack moves from the BF16 model: 38 fixed texts that are not in the calibration data (Python, C++, SQL and other code, English and Chinese prose, chat, maths, tool JSON and agent logs), 95,639 tokens, seven of the texts 12,289 tokens long. Both models read the same text, and at every position their next-token probabilities are compared. This tests the weights alone, without the engine, the drafter and the FP8 KV cache.

| Against the BF16 model | KL divergence, all texts | 31 shorter texts (9,623 tokens) | 7 long texts (86,016 tokens) | Same first choice |
|---|---:|---:|---:|---:|
| This pack | 0.234 | 0.100 | 0.248 | 88.2 % |
| Tencent's INT4 release | 0.246 | 0.114 | 0.261 | 87.9 % |
| The BF16 model itself, embedding table moved by one BF16 rounding step | 0.134 | 0.054 | 0.143 | 92.5 % |

KL divergence is the mean per token in nats, from the 20 most likely tokens, so a lower bound; lower is closer. The last row is the scale of this test: this model reacts strongly to tiny changes, most of all in long texts. Nine tenths of the tokens are in the long texts, so they set the total. KL figures from tests with other texts can't be compared with these.

Needles on the quad: 131K 5/5, 262K 12/12.

## 6. KV pool

Tokens of FP8 KV cache at 262K context, read at start-up, at the shipped 8-seat pin.

| layout | pool, DFly2.1 |
|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 609,398 |

## 7. 8 MP images and the memory floor

Generated 8 MP images with a number to read; lowest free room per card (total minus used) over the image window. Images are off by default; this row is a start with `VISION=1`.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2) | 4.944 (4,096 × 2,048); 4.863 (4,992 × 1,664) | 722 | pass |

Four of the six sends were still thinking at the 4,096-token limit; the two that finished, one per size, had the number right. In a separate picture test 38 of 42 pictures were read right; the four misread ones show large block digits at 4 and 8 megapixels. With images off, the lowest free room was 924 MiB after the start and 590 MiB under load (needles at 131K and 262K).

## 8. Other layouts

- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Hy4.1-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4.1-flash-W4A16-Merlin) ([model README](../../models/hy4.1flash/README.md)).
