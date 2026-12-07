# Qwen4-35B-A3B — Merlin 3.0.2.5 bench card

> Measured on 2 × and 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.33.0) at the shipped defaults: DFlash2, FP8 KV, effort `high`, 4,096-token prefill chunks. The "3.0.2.4 re-run" columns are the 3.0.2.4 build (MTP) measured the same way in this session; the published [3.0.2.4 card](../2026-12-04/Qwen4-35B-A3B-BENCH-CARD.md) used other runs.

## 1. Single-stream decode

Thinking on, 256 tokens out, median with the range.

| layout | prompt | decode tok/s | 3.0.2.4 re-run | min to max |
|---|---|---|---|---|
| 2 × RTX 3090 | 4K | 274.8 | 173.2 | 212.6 to 282.1 |
| 2 × RTX 3090 | 32K | 256.8 | 175.0 | 226.7 to 267.3 |
| 2 × RTX 3090 | 130K | 247.9 | 185.4 | 239.5 to 265.1 |
| 2 × RTX 3090 | 262K | ~229 | — | 214 to 244 |
| 2 × RTX 3090 | 1M | ~270 | — | 248 to 284 |
| 4 × RTX 3090 | 4K | 280.5 | 191.4 | 263.0 to 281.6 |
| 4 × RTX 3090 | 32K | 273.6 | 185.5 | 255.4 to 299.7 |
| 4 × RTX 3090 | 130K | 263.8 | 199.0 | 254.9 to 272.3 |
| 4 × RTX 3090 | 262K | ~248 | — | 231 to 264 |
| 4 × RTX 3090 | 1M | ~272 | — | 271 to 274 |

![Qwen4-35B-A3B · Merlin 3.0.2.5, two and four RTX 3090: cold prefill and single-stream decode, 4K to 1M](qwen4-35b-a3b-merlin-3.0.2.5-ctx-pp-tg-itl.png)

## 2. Draft acceptance (DFlash2)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 | 2.10 | 2.39 |
| 4 × RTX 3090 | 2.25 | 2.37 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams. Coding agents: 4,096 in, 1,024 out, thinking off, total tokens / wall time.

| layout | load | tok/s | 3.0.2.4 re-run | min to max | per stream |
|---|---|---|---|---|---|
| 2 × RTX 3090 | 8 streams | 1,096.9 | 564.3 | 1,023.1 to 1,140.2 | 137.1 |
| 2 × RTX 3090 | 8 coding agents (4K in) | 1,059.2 | 770.8 | 1,039.0 to 1,083.6 | 132.4 |
| 2 × RTX 3090 | 10 coding agents | 765.0 | 477.5 | 760.4 to 774.6 | 76.5 |
| 2 × RTX 3090 | 2 streams at 32K | 450.4 | 293.1 | 418.7 to 495.4 | 225.2 |
| 4 × RTX 3090 | 8 streams | 1,182.4 | 658.7 | 1,148.6 to 1,243.6 | 147.8 |
| 4 × RTX 3090 | 10 coding agents | 700.3 | 550.0 | 691.0 to 707.0 | 70.0 |
| 4 × RTX 3090 | 2 streams at 32K | 336.5 | 268.1 | 298.2 to 354.7 | 168.3 |

Short coding prompts (~65 tokens in, 1,024 out, 2 × RTX 3090): 1 agent ~360 tok/s, 8 agents ~1,350-1,400 tok/s.

## 4. Needles and long prefill

Needle at depth 0.5, cold cache; prefill = prompt tokens / first-token time.

| layout | prompt tokens | found | first token s | 3.0.2.4 re-run first token s | prefill tok/s |
|---|---|---|---|---|---|
| 2 × RTX 3090 | 130K | — | 16.4 | — | ~7,920 |
| 2 × RTX 3090 | 262K | yes ×2 | 35.1 | 40.7 | 7,455 |
| 2 × RTX 3090 | 1M | yes | 196 to 201 | 219.2 | 5,209 to 5,342 |
| 4 × RTX 3090 | 130K | — | 8.8 to 9.0 | — | ~14,600 |
| 4 × RTX 3090 | 262K | — | 18.2 | — | 14,366 |
| 4 × RTX 3090 | 1M | yes ×2 | 104 | 117.5 | 10,067 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 2 × RTX 3090 | 3.60 | 9,004 |
| 4 × RTX 3090 | 2.15 | 15,040 |

## 5. Quality

GSM8K-100, greedy, effort `high`: 2 × RTX 3090 scored 99 and 99; 4 × RTX 3090 scored 98, 98, 98 and 99. Greedy text can differ from 3.0.2.4.

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up.

| layout | pool, tokens | 3.0.2.4 re-run |
|---|---|---|
| 2 × RTX 3090 | 1,596,516 | 1,564,859 |
| 4 × RTX 3090 | 4,893,354 | 4,602,528 |

## 7. 8 MP images and the memory floor

Real 8 MP images; lowest free room per card (total minus used) over the image window.

| layout | 8 MP image TTFT s | lowest free room, MiB | 3.0.2.4 re-run | floor (≥ 524) |
|---|---|---|---|---|
| 2 × RTX 3090 | 2.68 | 692 | 550 | pass |
| 4 × RTX 3090 | 2.49 | 904 | — | pass |

## 8. Other layouts

- 4 × RTX 3090 as TP4 (expert parallelism off): opt-in, tested.
- 1 × RTX 3090: refused by the launcher.

Pack: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) and the drafter `RadixArk/Qwen4-35B-A3B-Dflash2` ([model README](../../models/qwen4-35b-a3b/README.md)). Earlier card: [3.0.2.4](../2026-12-04/Qwen4-35B-A3B-BENCH-CARD.md).

Sources: measured on the 3.0.2.5 release build at 220 W, 2 × RTX 3090 on 2026-12-07 and 4 × RTX 3090 on 2026-12-06 (cold 32K prefill and GSM8K-100 from the 2026-12-06 runs; 1M and 2 × 262K needles on 2026-12-07). 262K, 1M and 130K: chat endpoint, natural replies, 2026-12-07. 3.0.2.4 re-run: the 3.0.2.4 build measured the same way.
