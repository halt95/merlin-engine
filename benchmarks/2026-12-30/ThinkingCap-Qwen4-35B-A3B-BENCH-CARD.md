# ThinkingCap-Qwen4-35B-A3B — Merlin 3.0.3.4 bench card

> Measured 2026-12-30 to 2026-12-31 (UTC) on 2 × and 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 + EP and TP2 × PP2 + EP, DFlash2 with up to 7 drafts per step, FP8 KV, effort `high`, 24 seats, 4,096-token prefill chunks, 1,048,576-token context, whole-block KV pins. The pack is [halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise. The rows ran on four builds of 3.0.3.4. This pack's margin for large V values, which counts in very long prompts, was in the build of the four-card needles and MTP rows and in one of the two for two cards; it doesn't change the work per step. [Model page](../../models/qwen4-35b-a3b-thinkingcap/README.md).

## 1. Single-stream decode

Thinking on, up to 256 tokens out (a natural end of reply can come earlier), median with the range, 12 different prompts at 4K, 12 at 32K, 3 deeper, one send each. The 130K, 262K and 1M rows are the decode ladder: a needle prompt at depth, a cold prefill on every send. Step ms is the median inter-token interval; under DFlash2 one step can emit several tokens. The 4K and 32K sends aren't forced cold. Prompt tokens taken from the cache per send: 4K: none of 3,710; 32K: 16,384 of 32,375.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 4K | 237.1 | 212.2 to 272.3 | 11.00 |
| 2 × RTX 3090 (TP2 + EP) | 32K | 221.2 | 201.5 to 289.9 | 11.13 |
| 2 × RTX 3090 (TP2 + EP) | 130K | 275.2 | 271.7 to 278.8 | 11.77 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 275.8 | 258.8 to 307.2 | 12.24 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 248.7 | 240.1 to 252.6 | 13.21 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 252.0 | 229.6 to 299.2 | 10.22 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 257.2 | 209.8 to 291.7 | 10.32 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 272.4 | 262.2 to 273.2 | 10.99 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 284.6 | 267.2 to 285.2 | 11.46 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 282.3 | 246.3 to 289.4 | 12.15 |

Short coding prompts (thinking off, up to 1,024 tokens out, 3 sends): total tokens / wall time. With one agent it is a single prompt, so the figure follows how many drafted tokens that one reply accepts: on 2 × 3.51 tokens per step at 10.9 ms per step with DFlash2 and 3.29 at 11.2 ms with MTP, on 4 × 4.18 at 10.2 ms and 3.04 at 11.0 ms.

| layout | DFlash2, 1 agent tok/s | DFlash2, 8 agents tok/s | MTP, 1 agent tok/s | MTP, 8 agents tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 321.3 | 1,468.0 | 291.9 | 1,244.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 406.7 | 1,611.2 | 275.4 | 1,163.3 |

![ThinkingCap-Qwen4-35B-A3B, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](thinkingcap-qwen4-35b-a3b-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (DFlash2)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 1.616 | 1.660 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.621 | 1.729 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams. 24 concurrent: 24 requests at 4K at once (the shipped seat count), the mean of three rounds. Coding agents: 4K target, thinking off. The 8-coding-agent rows are SUM (the agents' own decode rates added up); the 10-coding-agent rows are AGG (total tokens / wall time); the 2-streams-at-32K rows are SUM. On 2 × they are six sends of one repeated text; two runs on 3.0.3.1 gave 437.9 and 394.8 tok/s. The 8 streams get one text, a number per stream. Prompt tokens taken from the cache per stream: none of 3,713. 8 coding agents: none of 3,712; 10 coding agents: none of 3,712 (prompt reading is inside this row's time); 2 streams at 32K: 16,384 of 32,378.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 8 streams | 907.2 | 893.2 to 939.4 | 113.4 |
| 2 × RTX 3090 (TP2 + EP) | 24 concurrent (4K) | 987.3 | 984.2 to 994.4 | 41.1 |
| 2 × RTX 3090 (TP2 + EP) | 8 coding agents (4K in), SUM | 1,173.8 | 1,119.2 to 1,228.4 | 146.7 |
| 2 × RTX 3090 (TP2 + EP) | 10 coding agents, AGG | 844.0 | 840.9 to 847.1 | 84.4 |
| 2 × RTX 3090 (TP2 + EP) | 2 streams at 32K, SUM | 373.4 | 373.0 to 375.5 | 186.7 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 1,022.6 | 993.1 to 1,095.9 | 127.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 24 concurrent (4K) | 1,353.6 | 1,351.1 to 1,357.6 | 56.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 coding agents (4K in), SUM | 1,262.6 | 1,178.0 to 1,347.3 | 157.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, AGG | 964.6 | 955.6 to 973.6 | 96.5 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 458.1 | 432.0 to 458.4 | 229.1 |

## 4. Needles and long prefill

Timing workload: cold cache; prefill = prompt tokens / first-token time. The found column is the separate three-position retrieval test (three needle positions by two repetitions, so 6 of 6 means all six were found), not the timed run. The 2 × 131K and 1M first tokens are the decode ladder of section 1 (130,398 and 1,033,799 tokens with a picture, every send cold, median of three), 262K is the cold request of the 24-seat run (258,655 tokens). On the last card the 1M first token on 2 × came from a separate run with a prompt of about 1,040,000 tokens without a picture. On 4 × the 1M first token is from the decode ladder of section 1 as well (1,033,799 tokens).

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 131K | 6 of 6 | 13.480 | 9,673 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 6 of 6 | 27.106 | 9,542 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 6 of 6 | 128.7 | 8,032 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 6 of 6 | 7.625 | 17,140 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 6 of 6 | 15.436 | 16,756 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 6 of 6 | 70.5 | 14,664 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 3.093 | 10,470 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.946 | 16,635 |

## 5. Quality

GSM8K-300, greedy, effort `high`, DFlash2, 2 × RTX 3090, 0 cut at the limit: 293 of 300 (97.7 %).

Needles on 2 ×: 131K, 262K and 1M 6 of 6. With the BF16 PLE table: 17 of 18 (at 1M one reply began a tool call instead and ran out of the 32 tokens). On 4 ×: 131K, 262K and 1M 6 of 6. GSM8K-100 on 4 × RTX 3090: 98 of 100, 0 cut at the limit.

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
| 2 × RTX 3090 (TP2 + EP) | 2.523 (4,096 × 2,048); 2.327 (4,992 × 1,664) | 1,308 | pass |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.371 (4,096 × 2,048); 2.205 (4,992 × 1,664) | 1,066 | pass |

## 8. The BF16 PLE build

The BF16 PLE build is the same rotated pack with the BF16 PLE table (`--ple bf16`, branch `ple-bf16`).

| check | FP8 PLE (default) | BF16 PLE |
|---|---|---|
| GSM8K-300 | 293 of 300 | 295 of 300 |
| GSM8K-100 on 2 × with MTP, effort `high` | 98 of 100 | 98 of 100 |
| Lowest free room on 2 × with MTP: at boot / with an 8 MP image | 1,680 / 796 MiB | 1,662 / 798 MiB |
| Needles on 2 ×: 131K, 262K and 1M | 6 of 6 each | 6 of 6, 6 of 6 and 5 of 6 |
| Lowest free room on 2 ×: at boot / with an 8 MP image | 2,064 / 1,306 MiB | 2,070 / 1,262 MiB |
| Decode on 2 ×, 4K: one stream / 8 streams at once (medians of 12 requests / 6 rounds) | 237.1 / 907.2 tok/s | 244.0 / 926.7 tok/s |
| Decode on 2 ×, 32K, one stream (medians of 12 requests) | 221.2 tok/s | 229.3 tok/s |
| Download size and host RAM | about 42.3 GiB and 19 GiB | about 61.4 GiB and 38 GiB |

## 9. MTP (`--spec mtp`)

Same pack, `--spec mtp` in place of DFlash2. Each cell is a median of repeated requests on one server boot.

| layout | 4K tok/s | 32K tok/s | 8 streams, 4K tok/s | cold first token 32K s | cold first token 131K s |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 214.8 | 226.4 | 634.6 | 3.995 | 16.802 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 219.0 | 215.8 | 682.6 | 2.620 | 10.332 |

## 10. Other layouts

- 4 × RTX 3090 as TP4 (expert parallelism off): opt-in, untested.
- 1 × RTX 3090: refused by the launcher.
- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin) and the drafter `RadixArk/Qwen4-35B-A3B-Dflash2` ([model README](../../models/qwen4-35b-a3b-thinkingcap/README.md)).
