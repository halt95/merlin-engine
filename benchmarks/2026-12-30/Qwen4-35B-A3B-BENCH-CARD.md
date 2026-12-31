# Qwen4-35B-A3B — Merlin 3.0.3.4 bench card

> Measured 2026-12-30 to 2026-12-31 (UTC) on 2 × and 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 + EP and TP2 × PP2 + EP, DFlash2 with up to 7 drafts per step, FP8 KV, effort `high`, 24 seats, 4,096-token prefill chunks, 1,048,576-token context, whole-block KV pins. The pack is [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise. The two-card rows, the four-card rows and those with MTP on four cards ran on three builds of 3.0.3.4. [Model page](../../models/qwen4-35b-a3b/README.md).

## 1. Single-stream decode

Thinking on, up to 256 tokens out (a natural end of reply can come earlier), median with the range, 12 different prompts at 4K, 12 at 32K, 3 deeper, one send each. The 130K, 262K and 1M rows are the decode ladder: a needle prompt at depth, a cold prefill on every send. Step ms is the median inter-token interval; under DFlash2 one step can emit several tokens. In a direct comparison on 2 × RTX 3090 the 12 prompts of the 4K row gave 254.4 tok/s with 3.0.3.4 and 268.9 with 3.0.3.0, 280 other prompts 1.7 % more tokens per second with 3.0.3.4 (2026-12-30, each version on its own pair of cards). The 4K and 32K sends aren't forced cold. Prompt tokens taken from the cache per send: 4K: none of 3,710; 32K: 16,384 of 32,375.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 4K | 262.5 | 223.9 to 299.6 | 11.03 |
| 2 × RTX 3090 (TP2 + EP) | 32K | 281.0 | 246.4 to 309.3 | 11.17 |
| 2 × RTX 3090 (TP2 + EP) | 130K | 263.3 | 260.9 to 271.9 | 11.74 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 260.2 | 255.2 to 269.5 | 12.13 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 270.2 | 242.1 to 272.4 | 13.11 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 320.1 | 249.5 to 342.5 | 10.30 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 300.1 | 264.5 to 317.9 | 10.34 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 277.2 | 268.7 to 340.8 | 10.98 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 275.1 | 261.5 to 281.5 | 11.40 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 274.2 | 235.9 to 290.8 | 12.18 |

Short coding prompts (thinking off, up to 1,024 tokens out, 3 sends): total tokens / wall time. With one agent it is a single prompt, so the figure follows how many drafted tokens that one reply accepts: on 2 × 4.66 tokens per step at 11.0 ms per step with DFlash2 and 3.15 at 11.2 ms with MTP.

| layout | DFlash2, 1 agent tok/s | DFlash2, 8 agents tok/s | MTP, 1 agent tok/s | MTP, 8 agents tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 421.9 | 1,445.7 | 279.9 | 1,252.5 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 358.9 | 1,587.9 | 278.2 | 1,164.6 |

![Qwen4-35B-A3B, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](qwen4-35b-a3b-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (DFlash2)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 1.883 | 2.116 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.267 | 2.261 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams. 24 concurrent: 24 requests at 4K at once (the shipped seat count), the mean of three rounds. Coding agents: 4K target, thinking off. The 8-coding-agent rows are SUM (the agents' own decode rates added up); the 10-coding-agent rows are AGG (total tokens / wall time); the 2-streams-at-32K rows are SUM. The 8 streams get one text, a number per stream. Prompt tokens taken from the cache per stream: none of 3,713. 8 coding agents: none of 3,712; 10 coding agents: none of 3,712 (prompt reading is inside this row's time); 2 streams at 32K: 16,384 of 32,378.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 8 streams | 1,074.5 | 1,029.9 to 1,135.4 | 134.3 |
| 2 × RTX 3090 (TP2 + EP) | 24 concurrent (4K) | 1,081.0 | 1,066.1 to 1,088.9 | 45.0 |
| 2 × RTX 3090 (TP2 + EP) | 8 coding agents (4K in), SUM | 1,185.2 | 1,166.3 to 1,204.2 | 148.2 |
| 2 × RTX 3090 (TP2 + EP) | 10 coding agents, AGG | 813.9 | 799.8 to 828.0 | 81.4 |
| 2 × RTX 3090 (TP2 + EP) | 2 streams at 32K, SUM | 485.1 | 467.5 to 502.1 | 242.5 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 1,230.9 | 1,190.8 to 1,260.5 | 153.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 24 concurrent (4K) | 1,513.5 | 1,502.6 to 1,523.8 | 63.1 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 coding agents (4K in), SUM | 1,249.5 | 1,227.9 to 1,271.0 | 156.2 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, AGG | 949.4 | 948.6 to 950.3 | 94.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 532.6 | 515.2 to 574.5 | 266.3 |

## 4. Needles and long prefill

Timing workload: cold cache; prefill = prompt tokens / first-token time. The found column is the separate three-position retrieval test (three needle positions by two repetitions, so 6 of 6 means all six were found), not the timed run. The 2 × 131K and 1M first tokens are the decode ladder of section 1 (130,398 and 1,033,799 tokens with a picture, every send cold, median of three), 262K is the cold request of the 24-seat run (258,655 tokens). On the last card the 1M first token came from a separate run with a prompt of about 1,040,000 tokens without a picture. On 4 × the 1M first token is from the decode ladder of section 1 as well (1,033,799 tokens).

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 131K | 6 of 6 | 13.231 | 9,855 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 6 of 6 | 27.077 | 9,553 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 6 of 6 | 127.5 | 8,106 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 6 of 6 | 7.594 | 17,209 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 5 of 6 | 15.457 | 16,734 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 5 of 6 | 70.6 | 14,653 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 3.092 | 10,473 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.946 | 16,641 |

## 5. Quality

GSM8K-300, greedy, effort `high`, DFlash2, 2 × RTX 3090, 0 cut at the limit: 294 of 300 (98.0 %).

Divergence from the pack's own BF16 source (Qwen4-35B-A3B); the pack hasn't changed since it was measured. KL divergence depends strongly on the texts: hard-to-predict text gives several times higher values with the same pack. Compare only figures from the same texts.

**Chat, code, reasoning and tool texts** (164 texts, only the answers are scored; 95 % range in brackets):

| 2026-12-12 | KL divergence | top-1 agreement | perplexity against BF16 |
|---|---|---|---|
| this pack | 0.046 (0.037 to 0.056) | 95.0 % | +2.9 % |
| BF16 against itself (12 of these texts) | 0.020 (0.010 to 0.032) | 96.0 % | +0.2 % |

The second row is the scale of this test: the BF16 model with two requests at a time against one. Each model wrote the answers of its own set, so the cards of the Qwen4 packs aren't strictly comparable here.

**Long, hard texts** (216 texts up to 131K, the last 1,024 tokens of each are scored: chat, code, tool calls, maths, JSON and SQL, bill texts), measured 2026-12-16:

| texts | KL divergence | top-1 agreement | perplexity against BF16 |
|---|---|---|---|
| 72 at about 3,000 tokens | 0.2569 | 87.75 % | +0.48 % |
| 72 at 32K | 0.2063 | 89.29 % | +2.28 % |
| 72 at 131K | 0.1853 | 90.46 % | -0.08 % |
| all 216 | 0.2162 | 89.17 % | +0.89 % |

These are the same texts for Qwen4-35B-A3B and its abliterated pack, each against its own source. Over all 216: Qwen4-35B-A3B 0.2162, abliterated 0.2165. BF16 against itself wasn't measured on them.

Needles on 2 ×: 131K, 262K and 1M 6 of 6. With the BF16 PLE table: 17 of 18 (at 1M one reply began a tool call instead and ran out of the 32 tokens). On 4 ×: 131K 6 of 6, 262K 5 of 6, 1M 5 of 6. The prompts ask for a "secret passphrase", and the model refuses some of them. The two prompts missed on 4 × with the FP8 table were found on 3.0.3.0, and on 3.0.3.4 with 3.0.3.3's settings. On 30 further prompts of 262K and 1M tokens, 3.0.3.4 and the same code with 3.0.3.3's settings each found 23 (2026-12-30). GSM8K-100 on 4 × RTX 3090: 98 of 100, 0 cut at the limit.

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up, at the shipped 24-seat pins.

| layout | pool, DFlash2 | pool, MTP |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 1,477,361 | 1,436,351 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 5,043,151 | 4,510,855 |

## 7. 8 MP images and the memory floor

Real 8 MP images; lowest free room per card (total minus used) over the image window. On 4 ×: measured on 2026-12-31 with pictures of rising size up to 8 MP, alone and beside seven running replies, with the memory setting that 3.0.3.4 turns on there for DFlash2 (PyTorch joins freed blocks); the first-token times are from the run before it, and step times are the same with and without it.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 2.505 (4,096 × 2,048); 2.285 (4,992 × 1,664) | 1,302 | pass |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.394 (4,096 × 2,048); 2.200 (4,992 × 1,664) | 1,066 | pass |

## 8. The BF16 PLE build

The BF16 PLE build is the same rotated pack with the BF16 PLE table (`--ple bf16`, branch `ple-bf16`).

| check | FP8 PLE (default) | BF16 PLE |
|---|---|---|
| GSM8K-300 | 294 of 300 | 295 of 300 |
| Needles on 2 ×: 131K, 262K and 1M | 6 of 6 each | 6 of 6, 6 of 6 and 5 of 6 |
| Lowest free room on 2 ×: at boot / with an 8 MP image | 2,064 / 1,306 MiB | 1,640 / 1,260 MiB |
| Decode on 2 ×, 4K: one stream / 8 streams at once (medians of 12 requests / 6 rounds) | 262.5 / 1,074.5 tok/s | 263.3 / 1,073.9 tok/s |
| Decode on 2 ×, 32K, one stream (medians of 12 requests) | 281.0 tok/s | 275.6 tok/s |
| Needles on 4 ×: 131K, 262K and 1M | 6 of 6, 5 of 6 and 5 of 6 | 6 of 6, 6 of 6 and 5 of 6 |
| Lowest free room on 4 ×: at boot / with an 8 MP image | 1,344 / 1,066 MiB | 984 / 810 MiB (without that setting) |
| Decode on 4 ×: one stream at 4K and 32K / 8 streams at 4K (medians of 12, 12 and 6) | 320.1 and 300.1 / 1,230.9 tok/s | 304.9 and 301.4 / 1,185.4 tok/s |
| Download size and host RAM | about 42.3 GiB and 19 GiB | about 61.4 GiB and 38 GiB |

## 9. MTP (`--spec mtp`)

Same pack, `--spec mtp` in place of DFlash2. Each cell is a median of repeated requests on one server boot.

| layout | 4K tok/s | 32K tok/s | 8 streams, 4K tok/s | cold first token 32K s | cold first token 131K s |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 230.1 | 248.5 | 690.5 | 3.993 | 16.794 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 245.0 | 246.4 | 742.8 | 2.584 | 10.383 |

## 10. Other layouts

- 4 × RTX 3090 as TP4 (expert parallelism off): opt-in, tested on 3.0.3.0 at 24 seats.
- 1 × RTX 3090: refused by the launcher.
- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) and the drafter `RadixArk/Qwen4-35B-A3B-Dflash2` ([model README](../../models/qwen4-35b-a3b/README.md)).
