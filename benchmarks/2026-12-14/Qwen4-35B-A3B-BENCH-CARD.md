# Qwen4-35B-A3B — Merlin 3.0.3.0 bench card

> Measured 2026-12-14 to 2026-12-15 on 2 × and 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: DFlash2, FP8 KV, effort `high`, 24 seats, whole-block KV pins, 4,096-token prefill chunks. The pack is the rotated pack (GPTQ W4A16 after a Hadamard rotation, Qwen's 2026-12-07 MTP head, FP8 PLE table). Cells are release-build medians, except † cells (pre-release build, not repeated), the previous-pack columns (the 12-07 MTP-head pack without the rotation; not re-measured), the pooled A/B (section 10) and the long-context scoring (section 5), which ran on earlier trees. One-stream cells move by several percent with the prompt set; parity rests on the pooled A/B. The 3.0.2.5 card is [here](../2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md).

## 1. Single-stream decode

Thinking on, up to 256 tokens out (a natural end of reply can come earlier), median with the range.

| layout | prompt | decode tok/s | previous pack, 2026-12-14 (pre-release build) | min to max | step ms (median inter-token) |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 4K | 271.3 (n=12) | 254.6 | 253.8 to 304.4 | 11.36 |
| 2 × RTX 3090 (TP2 + EP) | 32K | 263.1 (n=12, 4 boots) | 258.7 | 247.1 to 305.7 | 11.53 |
| 2 × RTX 3090 (TP2 + EP) | 130K | 217.2 (n=3) | — | 215.1 to 237.0 | 12.19 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 242.8 (n=3) | — | 236.0 to 280.4 | 12.62 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 249.6 (n=3) | — | 245.2 to 250.5 | 13.54 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 284.2 (n=6) | 271.4 (earlier tree) | 274.4 to 298.0 | 10.53 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 302.2 (n=6) | 282.6 (earlier tree) | 281.7 to 328.7 | 10.62 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 257.2 (n=3) | — | 236.8 to 259.5 | 11.29 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 272.6 (n=3) | — | 270.0 to 287.2 | 11.71 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 239.2 (n=3) | — | 230.4 to 271.0 | 12.56 |

Cells: 2 × 4K and 32K twelve requests each (32K over four server boots), quad six each. The 130K, 262K and 1M rows are the standard decode ladder: a needle prompt at depth, a cold prefill on every send, thinking on (effort `high`, image on), 3 sends per depth, median of the sends (DFlash2). A fixed-length check (256 tokens forced, 6 prompts) varies with the prompt set because draft acceptance follows the text, at a matching step time. Step ms is the median inter-token interval pooled over the cell's requests (ladder rows: the median of the three sends' medians, which run 7 %, 11 % and 19 % above the 4K median at 130K, 262K and 1M on both layouts); under DFlash2 one step can emit several tokens.

![Qwen4-35B-A3B · Merlin 3.0.3.0, two and four RTX 3090: cold prefill and single-stream decode](qwen4-35b-a3b-merlin-3.0.3.0-ctx-pp-tg-itl.png)

## 2. Draft acceptance (DFlash2)

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 2.171 | 2.191 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.016 | 2.236 |

Each cell pools the two server boots of the layout's 4K one-stream and 8-stream runs of sections 1 and 3 (the one-stream request set is the same on both boots and reads the same count).

Tokens per step on the 2 × same-day A/B (DFlash2, 8 streams at 4K, 24 fixed texts): 3.186 on the rotated pack against 3.335 on the previous pack (-4.5 %), at an unchanged step time. At one stream the DFlash2 draft acceptance rate on the rotated pack reads 0.2238 (2 ×, 4K; a rate, not the per-step count of the table above).

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams. 24 concurrent: 24 requests at 4K at once (the shipped seat count). Coding agents: 4K target, 3,712 prompt tokens, 1,024 output tokens, thinking off. The 8-coding-agent rows are SUM (the agents' own decode rates added up); the 10-coding-agent rows are AGG (total tokens / wall time, the 3.0.2.5 card's coding-agent metric); the 2-streams-at-32K rows are SUM.

| layout | load | tok/s | previous pack | min to max | per stream |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 8 streams | 1,060.4 | 1,063.9 (2026-12-14) | 980.4 to 1,095.4 | 132.6 |
| 2 × RTX 3090 (TP2 + EP) | 24 concurrent (4K) | 1,073.7 | not measured for this release | 1,058.1 to 1,092.6 | 44.7 |
| 2 × RTX 3090 (TP2 + EP) | 8 coding agents (4K in), SUM | 1,166.9 | — | 1,144.8 to 1,188.9 | 145.9 |
| 2 × RTX 3090 (TP2 + EP) | 10 coding agents, AGG | 774.7 | — | 754.5 to 795.0 | 77.5 |
| 2 × RTX 3090 (TP2 + EP) | 2 streams at 32K, SUM | 474.8 | — | 454.2 to 504.7 | 237.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 1,192.4 | 1,232.7 (earlier tree) | 1,160.3 to 1,234.5 | 149.1 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 24 concurrent (4K) | 1,481.2 | not measured for this release | 1,451.2 to 1,507.3 | 61.7 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, AGG | 952.3 | — | 943.3 to 961.3 | 95.2 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 516.3 | — | 498.6 to 546.5 | 258.2 |

Short coding prompts (~65 tokens in, 1,024 out, 2 × RTX 3090): 1 agent 432.1 tok/s, 8 agents 1,380.2 tok/s (the short coding prompts on the release tree, one boot, median of three sends; 1 agent: one prompt, sent three times; 8 agents: 8 different prompts, total tokens / wall time).

Release-build runs of 2026-12-15 at the 24-seat defaults (DFlash2). Coding agents: 4K target, 3,712 prompt tokens, 1,024 output tokens (forced), thinking off, two runs each; per stream is the value divided by the agents. The 2 × 8 coding agents read 1,166.9 tok/s SUM and 765.9 AGG; 10 coding agents are AGG, and a 2 × boot with 10 seats instead of 24 read 727.0 (702.5 to 751.5). 2 streams at 32K: two concurrent cold 32,378-token prompts, 256 tokens out, three repeats, median SUM; median cold first token over the six observations (two streams in each of the three repeats) 3.571 s on 2 × (3.564 to 3.581) and 2.249 s on the quad (2.231 to 2.255).

The 24-concurrent rows are the 24-seat run of each layout (DFlash2, three runs of 24 concurrent requests, one boot; 2 ×: 1,073.7 tok/s, inter-token p50 48.7 ms; quad: 1,481.2 tok/s, p50 36.8 ms); the previous pack has no reading there. MTP: 2 × 1,138.4 tok/s (47.4 per stream), quad 1,375.0 (57.3 per stream, p50 31.0 ms).

## 4. Needles and long prefill

Timing workload: a needle prompt at depth 0.5, cold cache; prefill = prompt tokens / first-token time. The found column is the separate three-position retrieval test (three needle positions by two repetitions, so 6 of 6 means all six were found), not the timed run.

| layout | prompt tokens | found | first token s | previous pack first token s | prefill tok/s |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 131K | 6 of 6 | 14.853 | 14.729 (2026-12-14) | 8,799 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 6 of 6 | 30.794 | — | 8,399 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 6 of 6 | 149.454 | — | 6,957 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 6 of 6 | 8.072 | 8.04 (earlier tree) | 16,190 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 6 of 6 | 16.597 | — | 15,585 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | FP8 PLE 6 of 6; BF16 PLE 5 of 6 | 79.759 | — | 13,037 |

Needles on 2 ×: 131K, 262K and 1M 6 of 6 with the FP8 and BF16 PLE table; quad: 131K and 262K 6 of 6 with both, 1M 6 of 6 with FP8 PLE and 5 of 6 with BF16 PLE (one 1M prompt, 50 % depth, answered with a tool call; the FP8 PLE pack answers it correctly). These are the pack-comparison needle check (1M at 1,040,000 tokens), not the timed runs. Timed 262K first token: the cold 262K request of each layout's 24-seat boot-fit run. Timed 1M first token: a separate fixed-length 1M single-stream run (1,039,786 prompt tokens, median of three, DFlash2, FP8 PLE).

Cold 32K prompt:

| layout | first token s | previous pack first token s | prefill tok/s |
|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 3.447 | 3.418 (2026-12-14) | 9,394 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.056 | 2.04 (earlier tree) | 15,748 |

## 5. Quality

GSM8K-100, greedy, effort `high`, DFlash2: 2 × RTX 3090 scored 98 and 97 on the final tuned tree (bar 98 ± 2); 4 × RTX 3090 scored 98 on the release-bench build. GSM8K-300: 295 of 300 (98.3 %) for the rotated pack with FP8 PLE on 2 × RTX 3090, DFlash2. Greedy text can differ from 3.0.2.5.

Long-context divergence from the BF16 model (paired arms on one box, rotated pack against the previous pack; 12 contexts at 32K, 8 at 131K):

| context | KL divergence, previous pack | KL divergence, rotated pack | top-1 agreement, previous pack | top-1 agreement, rotated pack |
|---|---|---|---|---|
| 32K | 0.27104 | 0.22559 (x0.832) | 85.00 % | 86.78 % |
| 131K | 0.17253 | 0.14837 (x0.860) | 87.09 % | 88.46 % |

Needles on 2 ×: 131K, 262K and 1M 6 of 6, with the FP8 PLE table and with the BF16 PLE table. On the quad: 131K and 262K 6 of 6 on both packs; 1M 6 of 6 with the FP8 PLE table and 5 of 6 with the BF16 PLE table (one prompt answered with a tool call instead of the passphrase).

## 6. KV pool

Tokens of FP8 KV cache at 1M context, read at start-up, at the shipped 24-seat pins.

| layout | pool, DFlash2 | pool, MTP | 3.0.2.5 card |
|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 1,477,361 | 1,436,351 | 1,596,516 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4,644,803 | 4,510,855 | 4,893,354 |

The 3.0.2.5 card pools are at its own pins (10 seats on two cards, 8 on four); 24 seats take part of that memory for decode rows and graphs.

## 7. 8 MP images and the memory floor

Real 8 MP images; lowest free room per card (total minus used) over the image window.

| layout | 8 MP image TTFT s | lowest free room, MiB | previous pack, MiB | floor (≥ 524) |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 2.723 (4,096 × 2,048); 2.398 (4,992 × 1,664) | 624 | 542 | pass |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.504 (4,096 × 2,048); 2.226 (4,992 × 1,664) | 714 | 716 | pass |

The floors are the image-window minimum of the 24-seat run of each layout; the TTFT cells are the two cold 8 MP requests of the same runs (8,224 and 8,144 prompt tokens, DFlash2, FP8 PLE).

## 8. Other layouts

- 4 × RTX 3090 as TP4 (expert parallelism off): opt-in, tested at 24 seats.
- 1 × RTX 3090: refused by the launcher.

## 9. MTP (`--spec mtp`)

Same pack, same tree, `--spec mtp` in place of DFlash2. Each cell is a median of repeated requests on one server boot on the release build; the † cells are the 2026-12-14 readings (two or more boots). Previous pack = the 2026-12-14 pre-release build, 2 × only.

| layout | 4K tok/s | 32K tok/s | 8 streams, 4K tok/s | cold first token 32K s | cold first token 131K s |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 215.7 | 243.2† | 682.2 | 4.131 | 17.959† |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 227.1 | 253.2† | 726.5 | 2.659 | 10.010† |

† Measured on 2026-12-14 on the pre-release build; not repeated on the release build.

Against the previous pack, 2 ×, on the 2026-12-14 pre-release build (†): 32K +8.6 % and cold first token +0.9 % at 131K; the 4K, 8-stream and 32K-first-token comparisons were not measured for this release. The quad has no arm on that build (the previous pack read 232.8 / 248.0 / 744.2 tok/s and 2.42 s / 9.85 s on an earlier tree).

## 10. Pooled A/B against the previous pack

Same tree for both arms (an earlier tree than the release build), ABBA server boots; 2 × RTX 3090. B / A is the rotated pack over the previous pack; the bound is the 95 % lower bound.

| drafter | load | prompts | B / A | lower bound |
|---|---|---|---|---|
| DFlash2 | 1 stream | 150 | +0.66 % | -1.51 % |
| DFlash2 | 8 streams | 64 | +3.1 % pooled, +3.7 % median of boot medians | +0.49 % and +0.93 % |
| MTP | 1 stream (tuned kernels) | 150 | -0.64 % | -2.25 % |

The MTP one-stream difference is text: the rotated pack writes different text, which the MTP head predicts slightly less well (tokens per step -0.62 % on identical text with either kernel set); the step time is level (-0.07 %) after the rotation kernels were tuned for the MTP step size.

## 11. The BF16 PLE build

The BF16 PLE build is the same rotated pack with the BF16 PLE table (`--ple bf16`, branch `ple-bf16`), as on the abliterated lane.

| check | FP8 PLE (default) | BF16 PLE |
|---|---|---|
| 2 × decode, 4K and 32K | 271.3 and 263.1 | 252.3 (4K); 239.0 (32K, n=3; 226.2 to 250.0) |
| 2 × 8 streams, 4K | 1,060.4 | 1,016.9 |
| 4 × decode 4K, 32K and 8 streams | 284.2, 302.2 and 1,192.4 | 252.8, 303.0 (n=3; 292.2 to 332.7) and 1,176.8 |
| GSM8K-300 | 295 of 300 | 293 of 300 |
| install, smoke and memory floor | 540 MiB (2 ×, client-window floor) | boot floor 1,794 MiB, client-window floor 526 MiB (≥ 524: pass); install test on the release bundle and wheel (Ubuntu 22.04): verify, serve and smoke pass with no errors, GSM8K-300 294 of 300; install floor 962 MiB |

The BF16-PLE cells are one boot (three requests per cell). The FP8 column's decode cells are the release-bench figures; in the same setup the FP8 pack reads 277.7 (4K) and 986.1 (8 streams), the like-for-like comparison (client-window floor 540 MiB there, against 624 MiB in the 24-seat run of section 7). GSM8K-300: greedy, effort `high`, DFlash2, 2 ×; FP8 PLE 98.3 %, BF16 PLE 97.7 %.

Pack: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) and the drafter `RadixArk/Qwen4-35B-A3B-Dflash2` ([model README](../../models/qwen4-35b-a3b/README.md)). Earlier card: [3.0.2.5](../2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md). The abliterated lane has [its own card](Qwen4-35B-A3B-abliterated-BENCH-CARD.md).

Sources: 3.0.3.0, 2026-12-14 and 2026-12-15, 220 W, 2 × and 4 × RTX 3090, one server boot per cell unless stated (the 2 × 32K decode cell pools four boots): the same-day 2 × DFlash2 A/B, the MTP A/B, the 150-prompt one-stream bars, the quad DFlash2 and MTP re-bench at the shipped pin, the seat checks (24 concurrent requests, memory floors, GSM8K-100 98 on the quad, 98 and 97 on 2 ×), the long-context KL divergence and needles, the KV pools and the BF16-PLE readings. The 3.0.2.5 pool column is from the [3.0.2.5 card](../2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md).
