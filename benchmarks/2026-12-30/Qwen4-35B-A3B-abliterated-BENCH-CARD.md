# Qwen4-35B-A3B-abliterated — Merlin 3.0.3.4 bench card

> Measured 2026-12-30 to 2026-12-31 (UTC) on 2 × and 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 + EP and TP2 × PP2 + EP, DFlash2 with up to 7 drafts per step, FP8 KV, effort `high`, 24 seats, 4,096-token prefill chunks, 1,048,576-token context, whole-block KV pins. The pack is [halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise. The two-card rows, the four-card rows and those with MTP on four cards ran on three builds of 3.0.3.4. [Model page](../../models/qwen4-35b-a3b-abliterated/README.md).

## 1. Single-stream decode

Thinking on, up to 256 tokens out (a natural end of reply can come earlier), median with the range, 12 different prompts at 4K, 12 at 32K, 3 deeper, one send each. The 130K, 262K and 1M rows are the decode ladder: a needle prompt at depth, a cold prefill on every send. Step ms is the median inter-token interval; under DFlash2 one step can emit several tokens. The 4K and 32K sends aren't forced cold. Prompt tokens taken from the cache per send: 4K: none of 3,710; 32K: 16,384 of 32,375.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 4K | 271.1 | 219.7 to 329.8 | 11.16 |
| 2 × RTX 3090 (TP2 + EP) | 32K | 237.3 | 209.7 to 269.4 | 11.26 |
| 2 × RTX 3090 (TP2 + EP) | 130K | 307.8 | 278.9 to 317.7 | 11.88 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 280.4 | 268.1 to 317.5 | 12.29 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 243.5 | 241.4 to 244.4 | 13.26 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 277.9 | 239.5 to 312.7 | 10.25 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 272.0 | 238.1 to 301.8 | 10.35 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 329.7 | 284.8 to 356.2 | 11.02 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 311.5 | 271.8 to 345.3 | 11.40 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 247.6 | 236.3 to 301.4 | 12.20 |

Short coding prompts (thinking off, up to 1,024 tokens out, 3 sends): total tokens / wall time. With one agent it is a single prompt, so the figure follows how many drafted tokens that one reply accepts: on 2 × 3.51 tokens per step at 11.0 ms per step with DFlash2 and 3.41 at 11.4 ms with MTP, on 4 × 4.05 at 10.2 ms and 3.15 at 11.0 ms. The same prompt gave 3.51 to 4.74 tokens per step in different starts, so don't compare releases by the one-agent figure.

| layout | DFlash2, 1 agent tok/s | DFlash2, 8 agents tok/s | MTP, 1 agent tok/s | MTP, 8 agents tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 317.5 | 1,396.6 | 299.5 | 1,210.5 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 394.9 | 1,683.5 | 284.2 | 1,179.1 |

![Qwen4-35B-A3B-abliterated, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](qwen4-35b-a3b-abliterated-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (DFlash2)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 2.050 | 2.046 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.792 | 1.922 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams. 24 concurrent: 24 requests at 4K at once (the shipped seat count), the mean of three rounds. Coding agents: 4K target, thinking off. The 8-coding-agent rows are SUM (the agents' own decode rates added up); the 10-coding-agent rows are AGG (total tokens / wall time); the 2-streams-at-32K rows are SUM. The 8 streams get one text, a number per stream. Prompt tokens taken from the cache per stream: none of 3,713. 8 coding agents: none of 3,712; 10 coding agents: none of 3,712 (prompt reading is inside this row's time); 2 streams at 32K: 16,384 of 32,378.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 8 streams | 1,031.6 | 993.1 to 1,120.8 | 128.9 |
| 2 × RTX 3090 (TP2 + EP) | 24 concurrent (4K) | 1,015.4 | 1,001.1 to 1,045.7 | 42.3 |
| 2 × RTX 3090 (TP2 + EP) | 8 coding agents (4K in), SUM | 1,012.6 | 972.6 to 1,052.5 | 126.6 |
| 2 × RTX 3090 (TP2 + EP) | 10 coding agents, AGG | 745.2 | 742.0 to 748.3 | 74.5 |
| 2 × RTX 3090 (TP2 + EP) | 2 streams at 32K, SUM | 433.8 | 415.4 to 446.2 | 216.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 1,125.7 | 1,041.1 to 1,146.8 | 140.7 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 24 concurrent (4K) | 1,462.7 | 1,452.7 to 1,470.5 | 60.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 coding agents (4K in), SUM | 1,137.9 | 1,133.6 to 1,142.1 | 142.2 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, AGG | 894.8 | 894.8 to 894.9 | 89.5 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 456.5 | 444.1 to 473.9 | 228.2 |

## 4. Needles and long prefill

Timing workload: cold cache; prefill = prompt tokens / first-token time. The found column is the separate three-position retrieval test (three needle positions by two repetitions, so 6 of 6 means all six were found), not the timed run. The 2 × 131K and 1M first tokens are the decode ladder of section 1 (130,398 and 1,033,799 tokens with a picture, every send cold, median of three), 262K is the cold request of the 24-seat run (258,655 tokens). On the last card the 1M first token came from a separate run with a prompt of about 1,040,000 tokens without a picture. On 4 × the 1M first token is from the decode ladder of section 1 as well (1,033,799 tokens).

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 131K | 6 of 6 | 13.510 | 9,652 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 6 of 6 | 27.864 | 9,283 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 6 of 6 | 129.2 | 8,002 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 6 of 6 | 7.643 | 17,098 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 6 of 6 | 15.439 | 16,753 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 6 of 6 | 70.5 | 14,654 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 3.180 | 10,181 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.949 | 16,614 |

## 5. Quality

GSM8K-300, greedy, effort `high`, DFlash2, 2 × RTX 3090, 0 cut at the limit: 296 of 300 (98.7 %).

Divergence from the pack's own BF16 source (Huihui's model); the pack hasn't changed since it was measured. KL divergence depends strongly on the texts: hard-to-predict text gives several times higher values with the same pack. Compare only figures from the same texts.

**Chat, code, reasoning and tool texts** (164 texts, only the answers are scored; 95 % range in brackets):

| 2026-12-13 | KL divergence | top-1 agreement | perplexity against BF16 |
|---|---|---|---|
| this pack | 0.044 (0.035 to 0.054) | 94.9 % | +2.6 % |
| BF16 against itself (12 of these texts) | 0.016 (0.009 to 0.025) | 97.1 % | -0.7 % |

The second row is the scale of this test: the BF16 model with two requests at a time against one. Each model wrote the answers of its own set, so the cards of the Qwen4 packs aren't strictly comparable here.

**Long, hard texts** (216 texts up to 131K, the last 1,024 tokens of each are scored: chat, code, tool calls, maths, JSON and SQL, bill texts), measured 2026-12-16:

| texts | KL divergence | top-1 agreement | perplexity against BF16 |
|---|---|---|---|
| 72 at about 3,000 tokens | 0.2608 | 87.70 % | -0.13 % |
| 72 at 32K | 0.2032 | 89.22 % | +3.37 % |
| 72 at 131K | 0.1855 | 90.28 % | +1.52 % |
| all 216 | 0.2165 | 89.07 % | +1.57 % |

These are the same texts for Qwen4-35B-A3B and its abliterated pack, each against its own source. Over all 216: Qwen4-35B-A3B 0.2162, abliterated 0.2165. BF16 against itself wasn't measured on them.

GSM8K over 600 problems, from the 3.0.3.0 card: 584 against 586 for the BF16 source.

Needles on 2 ×: 131K, 262K and 1M 6 of 6. With the BF16 PLE table: 18 of 18. On 4 ×: 131K, 262K and 1M 6 of 6. GSM8K-100 on 4 × RTX 3090: 98 of 100, 0 cut at the limit.

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up, at the shipped 24-seat pins.

| layout | pool, DFlash2 | pool, MTP |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 1,477,361 | 1,436,351 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 5,043,151 | 4,510,855 |

## 7. 8 MP images and the memory floor

Real 8 MP images; lowest free room per card (total minus used) over the image window. On 4 ×: measured on 2026-12-31 on Qwen4-35B-A3B, which has the same layout, KV pin and settings, with pictures of rising size up to 8 MP, alone and beside seven running replies, with the memory setting that 3.0.3.4 turns on there for DFlash2 (PyTorch joins freed blocks); the first-token times are from the run before it, and step times are the same with and without it.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 2.490 (4,096 × 2,048); 2.368 (4,992 × 1,664) | 1,302 | pass |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.430 (4,096 × 2,048); 2.196 (4,992 × 1,664) | 1,066 | pass |

## 8. The BF16 PLE build

The BF16 PLE build is the same rotated pack with the BF16 PLE table (`--ple bf16`, branch `ple-bf16`).

| check | FP8 PLE (default) | BF16 PLE |
|---|---|---|
| GSM8K-300 | 296 of 300 | 294 of 300 |
| Needles on 2 ×: 131K, 262K and 1M | 6 of 6 each | 6 of 6 each |
| Lowest free room on 2 ×: at boot / with an 8 MP image | 2,064 / 1,306 MiB | 1,640 / 1,326 MiB |
| Decode on 2 ×, 4K: one stream / 8 streams at once (medians of 12 requests / 6 rounds) | 271.1 / 1,031.6 tok/s | 268.4 / 1,018.1 tok/s |
| Needles on 4 ×: 131K, 262K and 1M | 6 of 6, 6 of 6 and 6 of 6 | 6 of 6, 5 of 6 and 6 of 6 |
| Lowest free room on 4 ×: at boot / with an 8 MP image | 1,344 / 1,066 MiB | 1,036 / 810 MiB (without that setting) |
| Decode on 4 ×: one stream at 4K and 32K / 8 streams at 4K (medians of 12, 12 and 6) | 277.9 and 272.0 / 1,125.7 tok/s | 277.6 and 263.7 / 1,092.5 tok/s |
| Download size and host RAM | about 42.3 GiB and 19 GiB | about 61.4 GiB and 38 GiB |

## 9. MTP (`--spec mtp`)

Same pack, `--spec mtp` in place of DFlash2. Each cell is a median of repeated requests on one server boot.

| layout | 4K tok/s | 32K tok/s | 8 streams, 4K tok/s | cold first token 32K s | cold first token 131K s |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 206.3 | 237.9 | 668.0 | 4.114 | 17.194 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 219.3 | 225.0 | 713.7 | 2.630 | 10.207 |

## 10. Other layouts

- 4 × RTX 3090 as TP4 (expert parallelism off): opt-in, tested on 3.0.3.0 at 24 seats.
- 1 × RTX 3090: refused by the launcher.
- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin) and the drafter `RadixArk/Qwen4-35B-A3B-Dflash2` ([model README](../../models/qwen4-35b-a3b-abliterated/README.md)).
