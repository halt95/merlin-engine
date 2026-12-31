# NemoChonk Nano 95B-A7B — Merlin 3.0.3.1 bench card

> Measured 2026-12-21 on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 × PP2 + EP, DCP2, W8A16 trunk, MTP K=3, FP8 KV, FP32 recurrent state, vision tower resident, 1,048,576-token context, 8 seats, thinking on (no effort field is sent, so the chat template's default `high` applies). The model is [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), served from Mistral's own checkpoint (Merlin publishes no pack for it). New lane in 3.0.3.1, so there is no earlier card. Release build. Each section's method line says how its cells are taken: medians in section 1, a mean of 8 rounds for the streams in section 3. Other GPUs and layouts: [hardware matrix](../../docs/merlin/hardware-matrix.md). [Model page](../../models/nemochonk/README.md).

## 1. Single-stream decode

Thinking on. 4K: up to 256 tokens out, median of 16 prompts. 32K to 262K: a cold prompt on every send, median of 3 sends; 1M: one send. Step ms: at 4K the tokens per step divided by the median tok/s, so it moves a little with the text; from 32K on the decode time divided by the counted steps, median of the sends.

| layout | prompt | decode tok/s | step ms | tokens per step |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 170.0 | 14.98 | 2.55 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 212.4 | 14.12 | 3.01 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 166.3 | 15.03 | 2.52 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 161.9 | 15.59 | 2.55 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 127.5 | 18.69 | 2.39 |

![NemoChonk Nano 95B-A7B, Merlin 3.0.3.1: cold prefill and single-stream decode by context depth, 4 × RTX 3090](nemochonk-nano-95b-a7b-merlin-3.0.3.1-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (MTP K=3)

Thinking on, 4K prompt; tokens per decode step (the target token plus the accepted draft tokens; MTP drafts 3 per step).

| layout | 1 stream | 8 streams |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.55 | 2.53 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams, mean of 8 rounds, no prefix-cache hits. 16 streams: 16 requests at once on a 16-seat start (sum of the streams' decode rates, median of 3 rounds). Per stream = tok/s divided by the number of streams or agents. Coding agents: SUM (the agents' own decode rates added up).

| layout | load | tok/s | per stream |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 632.4 | 79.1 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 16 streams | 781.5 | 48.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 coding agents, SUM | 691.1 | 86.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, SUM | 870.9 | 87.1 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 238.6 | 119.3 |

## 4. Needles and long prefill

Cold cache; prefill = prompt tokens / first-token time. The found column is the three-position retrieval test (three needle positions by two sends, so 6 of 6 means all six were found), not the timed run.

| layout | prompt | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 6 of 6 | 14.525 | 9,020 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 6 of 6 | 33.06 | 7,925 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 6 of 6 | 255.46 | 4,072 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 3.765 | 8,700 |

Prefill slows at very long prompts (the 1M cell is one send); this is a known limit of 3.0.3.1.

## 5. Quality

GSM8K-300, greedy, served effort: 294 of 300.

Needles: 131K, 262K and 1M 6 of 6.

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up, at the shipped pin.

| layout | pool | pool, MTP off |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 3,166,840 | 4,551,236 |

## 7. 8 MP images and the memory floor

Real 8 MP images; lowest free room per card (total minus used) over the image window. Image checks: 4 of 5; one reply was empty, with the right answer only in the thinking (corrected on 2026-12-30; the card said 5 of 5). Two 262K prompts at once followed by an image: both needles found, image served.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.405 (4,096 × 2,048); 1.154 (4,992 × 1,664) | 746 | pass |

## 8. Other layouts

- 4 × RTX 3090 with P2P off (`nemochonk-pp2tp2-3090-nop2p`): 4K one stream 132.6 tok/s, 8 streams 438.8; decode 162.1 tok/s at 32K and 146.2 at 262K; first token 5.82 s at 32K and 45.99 s at 262K; KV pool 3,821,320 tokens; lowest free room 728 MiB.
- 3 × RTX 3090 (`nemochonk-sm86-24g-x3-tp1pp3`) and every profile for other GPUs: untested.

## 9. MTP off

Same row with `SPEC=none`, 4K prompts, thinking on.

| layout | 1 stream tok/s | step ms | 8 streams tok/s |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 108.3 | 9.23 | 481.5 |
