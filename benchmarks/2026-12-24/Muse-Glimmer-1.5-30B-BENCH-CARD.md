# Muse Glimmer 1.5 30B — Merlin 3.0.3.2 bench card

> Measured 2026-12-23 and 2026-12-24 (UTC) on 2 × and 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: DFlash2, FP8 KV, effort `medium`, 8 seats, 2,048-token prefill chunks. The pack is the [rotated 4-bit pack](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin) of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0; 4-bit MLP, attention and output head, INT8 activations in the MLP, attention and output head, FP8 KV). Cells are medians. The two-card cells at 262K and 1M, the cold first tokens, the 10 coding agents and the picture times come from the build before the last fix to image memory; repeats at 32K, 130K and with pictures on the release engine agree within 0.6 % per step and 1.6 % to the first token. All other cells come from the release engine, before a last change to how replies are split into thinking and answer. New lane in 3.0.3.2, so there is no earlier card. [Model page](../../models/muse-glimmer/README.md).

## 1. Single-stream decode

Thinking on, up to 256 tokens out (a natural end of reply can come earlier), median with the range, 3 sends per cell. The 130K, 262K and 1M rows are the decode ladder: a needle prompt at depth, a cold prefill on every send. Step ms is the median inter-token interval; under DFlash2 one step can emit several tokens.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2) | 4K | 303.3 | 277.9 to 321.0 | 19.07 |
| 2 × RTX 3090 (TP2) | 32K | 254.5 | 222.2 to 265.1 | 19.92 |
| 2 × RTX 3090 (TP2) | 130K | 348.5 | 290.9 to 349.2 | 22.04 |
| 2 × RTX 3090 (TP2) | 262K | 247.1 | 246.7 to 338.2 | 24.96 |
| 2 × RTX 3090 (TP2) | 1M | 246.2 | 214.9 to 262.5 | 41.82 |
| 4 × RTX 3090 (TP2 × PP2) | 4K | 314.4 | 307.4 to 331.1 | 20.03 |
| 4 × RTX 3090 (TP2 × PP2) | 32K | 254.7 | 247.8 to 289.2 | 20.75 |
| 4 × RTX 3090 (TP2 × PP2) | 130K | 363.2 | 363.0 to 374.3 | 21.98 |
| 4 × RTX 3090 (TP2 × PP2) | 262K | 318.5 | 309.0 to 321.0 | 23.97 |
| 4 × RTX 3090 (TP2 × PP2) | 1M | 283.7 | 223.5 to 312.5 | 37.31 |

Short coding prompts (up to 1,024 tokens out, 3 sends; Muse has no level with thinking off, so effort `medium`): 8 agents = total tokens / wall time.

| layout | DFlash2, 1 agent tok/s | DFlash2, 8 agents tok/s |
|---|---|---|
| 2 × RTX 3090 (TP2) | 189.7 | 847.1 |
| 4 × RTX 3090 (TP2 × PP2) | 153.9 | 730.9 |

![Muse Glimmer 1.5 30B, Merlin 3.0.3.2, two and four RTX 3090: cold prefill and single-stream decode](muse-glimmer-1.5-30b-merlin-3.0.3.2-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (DFlash2)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 (TP2) | 4.977 | 3.277 |
| 4 × RTX 3090 (TP2 × PP2) | 5.471 | 4.663 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams; 8 streams is also the shipped seat count. Coding agents: 4K target, effort `medium`; with 10 agents two wait for a seat. The 8-coding-agent rows are SUM (the agents' own decode rates added up); the 10-coding-agent rows are AGG (total tokens / wall time); the 2-streams-at-32K rows are SUM.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2) | 8 streams | 886.6 | 883.6 to 888.5 | 110.8 |
| 2 × RTX 3090 (TP2) | 8 coding agents (4K in), SUM | 821.2 | 815.7 to 826.7 | 102.7 |
| 2 × RTX 3090 (TP2) | 10 coding agents, AGG | 478.6 | 473.5 to 483.7 | 47.9 |
| 2 × RTX 3090 (TP2) | 2 streams at 32K, SUM | 327.1 | 307.0 to 371.2 | 163.5 |
| 4 × RTX 3090 (TP2 × PP2) | 8 streams | 975.0 | 969.5 to 1,021.9 | 121.9 |
| 4 × RTX 3090 (TP2 × PP2) | 8 coding agents (4K in), SUM | 749.9 | 744.8 to 754.9 | 93.7 |
| 4 × RTX 3090 (TP2 × PP2) | 10 coding agents, AGG | 473.0 | 465.5 to 480.4 | 47.3 |
| 4 × RTX 3090 (TP2 × PP2) | 2 streams at 32K, SUM | 313.7 | 280.9 to 320.6 | 156.8 |

## 4. Needles and long prefill

Timing workload: cold cache; prefill = prompt tokens / first-token time. The found column is the three-position retrieval test (three needle positions by two repetitions, so 6 of 6 means all six were found), not the timed run; at 1M its questions follow the timed replies on the same texts. The first tokens are the decode ladder of section 1.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2) | 131K | 6 of 6 | 45.92 | 2,841 |
| 2 × RTX 3090 (TP2) | 262K | 6 of 6 | 114.9 | 2,260 |
| 2 × RTX 3090 (TP2) | 1M | 6 of 6 | 1,016.0 | 1,018 |
| 4 × RTX 3090 (TP2 × PP2) | 131K | 6 of 6 | 25.73 | 5,070 |
| 4 × RTX 3090 (TP2 × PP2) | 262K | 6 of 6 | 63.98 | 4,058 |
| 4 × RTX 3090 (TP2 × PP2) | 1M | 6 of 6 | 558.1 | 1,852 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 2 × RTX 3090 (TP2) | 9.195 | 3,535 |
| 4 × RTX 3090 (TP2 × PP2) | 5.328 | 6,101 |

## 5. Quality

GSM8K-300, greedy, effort `medium`, DFlash2: 295 of 300 (98.3 %) on 2 × RTX 3090.

Divergence from the BF16 model (24 held-out texts, 87,132 tokens, teacher-forced, 2 × RTX 3090, without the drafter): KL divergence 0.0305 (a lower bound, from the top 20 tokens), top-1 agreement 94.0 %.

Needles on 2 ×: 131K, 262K and 1M 6 of 6. On the quad: 131K, 262K and 1M 6 of 6.

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up, at the shipped 8-seat pins.

| layout | pool, DFlash2 |
|---|---|
| 2 × RTX 3090 (TP2) | 2,360,018 |
| 4 × RTX 3090 (TP2 × PP2) | 7,860,528 |

## 7. 8 MP images and the memory floor

Generated 8 MP images with a number to read; lowest free room per card (total minus used) over the image window. Two cards: the first token comes from the build before the last fix, the free room from the release build.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 2 × RTX 3090 (TP2) | 2.197 (4,096 × 2,048); 2.189 (4,992 × 1,664) | 850 | pass |
| 4 × RTX 3090 (TP2 × PP2) | 1.997 (4,096 × 2,048); 1.983 (4,992 × 1,664) | 730 | pass |

On two cards the number was read right in 8 of 9 sends at 4,096 × 2,048 and 3 of 9 at 4,992 × 1,664, on four cards in 3 of 3 and 1 of 3; every picture is scaled to about 3.2 megapixels.

## 8. Other layouts

- 4 × RTX 3090 as TP4: opt-in, not on this card.
- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin) and Meta's DFlash2 drafter ([model README](../../models/muse-glimmer/README.md)).
