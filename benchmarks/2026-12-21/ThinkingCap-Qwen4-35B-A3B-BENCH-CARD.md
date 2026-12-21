# ThinkingCap-Qwen4-35B-A3B — Merlin 3.0.3.1 bench card

> Measured 2026-12-21 on 2 × and 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: DFlash2, FP8 KV, effort `high`, 24 seats, whole-block KV pins, 4,096-token prefill chunks. The pack is the rotated pack of [`bottlecapai/ThinkingCap-Qwen4-35B-A3B`](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B) (Apache-2.0; GPTQ W4A16 after a Hadamard rotation, FP8 PLE table, FP8 KV scales calibrated on ThinkingCap). Cells are release-build medians. The default pack has its own card: [Qwen4-35B-A3B](../2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md). [Model page](../../models/qwen4-35b-a3b-thinkingcap/README.md).

## 1. Single-stream decode

Thinking on, up to 256 tokens out (a natural end of reply can come earlier), median with the range, 3 sends per cell. The 130K, 262K and 1M rows are the decode ladder: a needle prompt at depth, a cold prefill on every send. Step ms is the median inter-token interval; under DFlash2 one step can emit several tokens.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 4K | 241.7 | 232.6 to 249.3 | 11.33 |
| 2 × RTX 3090 (TP2 + EP) | 32K | 201.0 | 185.7 to 207.0 | 11.23 |
| 2 × RTX 3090 (TP2 + EP) | 130K | 283.1 | 258.9 to 284.8 | 12.18 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 249.9 | 232.8 to 250.0 | 12.63 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 273.9 | 249.0 to 277.5 | 13.49 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 253.4 | 247.5 to 263.1 | 10.47 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 243.2 | 226.9 to 264.6 | 10.58 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 270.3 | 265.2 to 273.9 | 11.24 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 295.9 | 266.5 to 302.9 | 11.72 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 284.9 | 229.5 to 291.7 | 12.53 |

Short coding prompts (thinking off, up to 1,024 tokens out, 3 sends): 8 agents = total tokens / wall time.

| layout | DFlash2, 1 agent tok/s | DFlash2, 8 agents tok/s | MTP, 1 agent tok/s | MTP, 8 agents tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 345.9 | 1,431.6 | 286.4 | 1,235.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 412.1 | 1,651.9 | 294.6 | 1,162.5 |

![ThinkingCap-Qwen4-35B-A3B, Merlin 3.0.3.1, two and four RTX 3090: cold prefill and single-stream decode](thinkingcap-qwen4-35b-a3b-merlin-3.0.3.1-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (DFlash2)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 1.743 | 1.677 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.692 | 1.764 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams. 24 concurrent: 24 requests at 4K at once (the shipped seat count). Coding agents: 4K target, thinking off. The 8-coding-agent rows are SUM (the agents' own decode rates added up); the 10-coding-agent rows are AGG (total tokens / wall time); the 2-streams-at-32K rows are SUM.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 8 streams | 881.0 | 874.1 to 925.9 | 110.1 |
| 2 × RTX 3090 (TP2 + EP) | 24 concurrent (4K) | 991.8 | 983.2 to 1,000.8 | 41.3 |
| 2 × RTX 3090 (TP2 + EP) | 8 coding agents (4K in), SUM | 1,172.9 | 1,133.3 to 1,212.4 | 146.6 |
| 2 × RTX 3090 (TP2 + EP) | 10 coding agents, AGG | 826.2 | 805.9 to 846.5 | 82.6 |
| 2 × RTX 3090 (TP2 + EP) | 2 streams at 32K, SUM | 437.9 | 375.3 to 468.3 | 219.0 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 1,012.2 | 999.1 to 1,056.1 | 126.5 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 24 concurrent (4K) | 1,338.9 | 1,331.1 to 1,349.9 | 55.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 coding agents (4K in), SUM | 1,193.5 | 1,160.7 to 1,226.3 | 149.2 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, AGG | 996.3 | 988.5 to 1,004.2 | 99.6 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 451.2 | 430.9 to 477.7 | 225.6 |

## 4. Needles and long prefill

Timing workload: cold cache; prefill = prompt tokens / first-token time. The found column is the separate three-position retrieval test (three needle positions by two repetitions, so 6 of 6 means all six were found), not the timed run. The 4 × 131K, 262K and 1M first tokens are the decode ladder of section 1 (prefill rounded).

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 131K | 6 of 6 | 13.547 | 9,647 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 6 of 6 | 28.27 | 9,148 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 6 of 6 | 141.2 | about 7,320 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 6 of 6 | 8.0 | about 16,300 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 6 of 6 | 16.5 | about 15,700 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 5 of 6 | 79.5 | about 13,000 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 3.141 | 10,309 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.034 | 15,920 |

## 5. Quality

GSM8K-300, greedy, effort `high`, DFlash2: 294 of 300 (98.0 %) for the rotated pack with FP8 PLE on 2 × RTX 3090.

Long-context divergence from the BF16 model (72 contexts each, teacher-forced):

| context | KL divergence | top-1 agreement |
|---|---|---|
| 32K | 0.2101 | 89.13 % |
| 131K | 0.1891 | 90.26 % |

Needles on 2 ×: 131K, 262K and 1M 6 of 6. On the quad: 131K and 262K 6 of 6; 1M 5 of 6 (one prompt answered with a tool call instead of the passphrase).

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up, at the shipped 24-seat pins.

| layout | pool, DFlash2 | pool, MTP |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 1,477,361 | 1,436,351 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4,644,803 | 4,510,855 |

## 7. 8 MP images and the memory floor

Real 8 MP images; lowest free room per card (total minus used) over the image window.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 2.436 (4,096 × 2,048); 2.331 (4,992 × 1,664) | 806 | pass |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.442 (4,096 × 2,048, MTP) | 1,010 | pass |

## 8. The BF16 PLE build

The BF16 PLE build is the same rotated pack with the BF16 PLE table (`--ple bf16`, branch `ple-bf16`).

| check | FP8 PLE (default) | BF16 PLE |
|---|---|---|
| GSM8K-300 | 294 of 300 | 294 of 300 |
| GSM8K-100 on 2 × with MTP, effort `high` | 99 of 100 | 99 of 100 |
| Needles on 2 ×: 131K, 262K and 1M | 6 of 6 each | 6 of 6 each |
| Lowest free room on 2 × with MTP: at boot / with an 8 MP image | 1,602 / 666 MiB | 1,594 / 656 MiB |
| Needles on 4 ×: 131K, 262K and 1M | 6 of 6, 6 of 6 and 5 of 6 | 6 of 6 each |
| Decode on 2 ×, 4K: one stream / 8 streams at once | 241.7 / 881.0 tok/s | 255.5 / 882.0 tok/s |
| Download size and host RAM | about 42.3 GiB and 19 GiB | about 61.4 GiB and 38 GiB |

## 9. MTP (`--spec mtp`)

Same pack, `--spec mtp` in place of DFlash2. Each cell is a median of repeated requests on one server boot.

| layout | 4K tok/s | 32K tok/s | 8 streams, 4K tok/s | cold first token 32K s | cold first token 131K s |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 208.5 | 218.0 | 651.4 | 4.115 | 17.521 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 220.4 | 222.6 | 675.0 | 2.698 | 9.929 |

## 10. Other layouts

- 4 × RTX 3090 as TP4 (expert parallelism off): opt-in, untested.
- 1 × RTX 3090: refused by the launcher.

Pack: [halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin) and the drafter `RadixArk/Qwen4-35B-A3B-Dflash2` ([model README](../../models/qwen4-35b-a3b-thinkingcap/README.md)). The default pack's card: [Qwen4-35B-A3B, 3.0.3.0](../2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md).
