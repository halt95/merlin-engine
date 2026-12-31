# NemoChonk Nano 95B-A7B — Merlin 3.0.3.4 bench card

> Measured 2026-12-29 and 2026-12-30 (UTC) on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 × PP2 + EP, MTP with 3 drafts per step, FP8 KV, effort `high` (the template's default), 8 seats, 4,096-token prefill chunks, 1,048,576-token context, DCP2, W8A16 trunk, FP32 recurrent state, vision tower resident. The pack is [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), served from Mistral's own checkpoint (Merlin publishes no pack for it). Cells are medians from the release build unless a line says otherwise. [Model page](../../models/nemochonk/README.md).

## 1. Single-stream decode

Thinking on at effort `high`: no effort is sent, so the template's default applies. 4K: median of 16 prompts, up to 256 tokens out. 32K, 130K and 262K: prompts of 32,789, 131,128 and 262,239 tokens, a cold prompt on every send, 256 tokens out, median with the range of 3 sends. 1M: about 1,040,000 tokens, 256 tokens out, median of 3 sends, all cold; the 3.0.3.1 card gave the first of its three sends, 127.5 tok/s, so the two rows can't be compared. Step ms: at 4K the tokens per step divided by the median tok/s, so it moves a little with the text; from 32K on the decode time divided by the counted steps, median of the sends.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) | tokens per step |
|---|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 167.9 | 146.0 to 206.3 | 15.13 | 2.54 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 214.3 | 214.2 to 214.3 | 14.17 | 3.05 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 166.0 | 165.9 to 166.3 | 15.06 | 2.52 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 161.6 | 161.6 to 161.6 | 15.63 | 2.55 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 142.0 | 126.9 to 143.4 | 18.72 | 2.68 |

![NemoChonk Nano 95B-A7B, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](nemochonk-nano-95b-a7b-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Draft acceptance (MTP)

Thinking on, 4K prompt; tokens per decode step (the target token plus the accepted draft tokens; MTP drafts 3 per step).

| layout | 1 stream | 8 streams |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.54 | 2.55 |

## 3. Agents at once

4K prompts, thinking on. 8 streams: total tok/s across streams, mean and range of 8 rounds. 16 streams: 16 requests at once on a start with 16 seats, the streams' own decode rates added up, median of 3 rounds. Coding agents and 2 streams at 32K: SUM, the agents' own decode rates added up, median of 2 rounds (2 streams: 3 rounds). Streams and coding agents: every request has a prompt of its own and every send a cache salt of its own, so no prompt tokens can come from the cache (from the way they are sent, not a reading).

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 638.0 | 618.3 to 652.4 | 79.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 16 streams | 788.6 | 782.9 to 791.5 | 49.3 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 coding agents (4K in), SUM | 689.5 | 688.3 to 690.8 | 86.2 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, SUM | 896.6 | 895.0 to 898.2 | 89.7 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 240.2 | 238.6 to 240.2 | 120.1 |

## 4. Needles and long prefill

Cold cache; prefill = prompt tokens / first-token time, median of section 1's 3 sends. The found column is the separate needle test (three positions by two sends), not the timed run. Prefill slows at very long prompts; this is a known limit.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 6 of 6 | 13.25 | 9,898 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 6 of 6 | 28.59 | 9,171 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 6 of 6 | 178.91 | 5,813 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 3.625 | 9,044 |

## 5. Quality

GSM8K-300, greedy, effort `high` (the template's default), MTP, 0 cut at the limit: 296 of 300 (98.7 %).

Needles: 131K 6 of 6, 262K 6 of 6, 1M 6 of 6.

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up, at the shipped pin.

| layout | pool, MTP | pool, MTP off |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 3,393,797 | 3,866,537 |

## 7. 8 MP images and the memory floor

Real 8 MP images, one send per size; lowest free room per card (total minus used) over the start and all its work. Image checks: 4 of 5 in this card's run; the fifth reply was empty, with the right answer only in the thinking. Asked three more times on the release version (2026-12-30), it was answered right each time. Two 262K prompts at once followed by an image: both needles found, image served.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.342 (4,096 × 2,048); 1.122 (4,992 × 1,664) | 1222 | pass |

## 8. Without a drafter

Same row with `SPEC=none`, 4K prompts, thinking on: one stream, median of 16 prompts; 8 streams, mean of 8 rounds.

| layout | 1 stream tok/s | step ms | 8 streams tok/s |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 108.3 | 9.24 | 479.9 |

## 9. Other layouts

- 4 × RTX 3090 with P2P off (`nemochonk-pp2tp2-3090-nop2p`), 3.0.3.1, 2026-12-21: 4K one stream 132.6 tok/s, 8 streams 438.8; decode 162.1 tok/s at 32K and 146.2 at 262K; first token 5.82 s at 32K and 45.99 s at 262K; KV pool 3,821,320 tokens; lowest free room 728 MiB.
- 3 × RTX 3090 (`nemochonk-sm86-24g-x3-tp1pp3`) and every profile for other GPUs: untested.

[Model README](../../models/nemochonk/README.md).
