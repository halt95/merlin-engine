# Qwen4-35B-A3B-abliterated: Merlin 3.0.3.0 bench card

> The rotated pack of [`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated`](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated), served as a clone of the Qwen4-35B-A3B lane (same rows and pins, FP8 PLE by default with a BF16 PLE option, DFlash2 by default with MTP as the opt-out). Setup, release build and † conventions are those of the [default card](Qwen4-35B-A3B-BENCH-CARD.md) (2 × and 4 × RTX 3090, 220 W, P2P, vLLM 0.35.0, 2026-12-14 to 2026-12-15); † cells ran on the pre-release build and were not repeated. The "default pack, same session" columns are the default pack run beside the Huihui cells (one boot, three requests per cell), so five of them differ from the default card: 2 × 4K 277.7 (card 271.3), 4 × 4K 283.9 (284.2), 8 streams 986.1 (1,060.4) and 1,153.2 (1,192.4), 2 × 32K first token 3.436 s (3.447 s). The DFlash2 drafter was trained on the base model, so it accepts less on this fine-tune and decode is slower than on the default lane. [Model page](../../models/qwen4-35b-a3b-abliterated/README.md).

## 1. Single-stream decode

Thinking on, up to 256 tokens out, median. short-coding c1 is single-stream decode with one short coding prompt, sent three times (about 65 tokens in, 1,024 out, thinking off, median); the 4K row uses a 4K prompt.

| layout | prompt | decode tok/s | default pack, same session | min to max | step ms (median inter-token) |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | short-coding c1 | 368.9 | 432.1 | 368.4 to 369.1 | 11.31 |
| 2 × RTX 3090 (TP2 + EP) | 4K | 274.2 | 277.7 | 252.1 to 274.4 | 11.45 |
| 2 × RTX 3090 (TP2 + EP) | 32K | 248.0† (n=3) | — | 223.5 to 278.7† | — |
| 2 × RTX 3090 (TP2 + EP) | 130K | 307.9 (n=3) | — | 230.4 to 324.7 | 12.25 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 252.6 (n=3) | — | 244.5 to 253.3 | 12.78 |
| 2 × RTX 3090 (TP2 + EP) | 1M | 253.6 (n=3) | — | 204.6 to 255.6 | 13.66 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | short-coding c1 | 428.3 | 462.9 | 427.5 to 428.5 | 10.44 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 268.1 | 283.9 | 265.5 to 271.4 | 10.53 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 246.2 | 302.2 | 233.4 to 299.9 | 10.63 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 285.2 (n=3) | — | 254.1 to 336.3 | 11.28 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 273.3 (n=3) | — | 268.5 to 325.9 | 11.77 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 240.9 (n=3) | — | 230.4 to 255.3 | 12.52 |

The Huihui-against-default gap comes from the same-day ABBA A/B on one pair of cards (A/A 0.1 %): -3.7 % at one stream and -4.6 % at eight, driven by draft acceptance (section 2). Single boots move several percent. The 4 × 32K default-pack cell is the default card's release re-run, and the 2 × 32K cell (†) has no step reading. Ladder rows and step ms are defined on the [default card](Qwen4-35B-A3B-BENCH-CARD.md#1-single-stream-decode); the sends of one cell can differ widely (quad 130K: 254.1 to 336.3).

## 2. Draft acceptance (DFlash2) and the drafter choice

Thinking on, 4K prompt; accepted draft tokens per draft step.

| layout | 1 stream | 8 streams |
|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 2.060 | 1.887 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1.856 | 1.939 |

Where the gap to the default pack comes from (2 × RTX 3090, DFlash2, the ABBA A/B named under section 1):

| load | draft acceptance rate, default pack to Huihui | tokens per step | step time | tok/s |
|---|---|---|---|---|
| 1 stream, 4K | 0.2238 to 0.2132 | -2.9 % | about +0.8 % | -3.7 % |
| 8 streams, 4K | -7.2 % (rate) | -4.5 % | about equal | -4.6 % |

The gap is draft acceptance on Huihui's own text (a different model), not step time.

DFlash2 is the shipped default; `--spec mtp` selects the pack's MTP head. Tokens per step are those of the short-coding c1 cell. short-coding c8 (wall) reads 1,453.6 (2 ×) and 1,555.5 (4 ×) with DFlash2, 1,225.3 and 1,197.8 with MTP; default pack 1,380.2 and 1,642.8, 1,222.9 and 1,168.7.

| layout | DFlash2 short-coding c1 | MTP short-coding c1 | tokens per step (DFlash2 / MTP) | MTP at c8d4k |
|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 368.9 | 289.4 | 4.12 / 3.32 | 654.2 (-30.5 % against DFlash2's 941.1) |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 428.3 | 302.5 | 4.38 / 3.28 | 724.9 (-31.8 % against DFlash2's 1,062.5) |

MTP (`--spec mtp`), fixed-prompt cells on the release build, one boot each (medians of three requests; cold first token two requests; the default pack's MTP cells are in section 9 of its card):

| layout | 4K tok/s | 32K tok/s | 8 streams, 4K tok/s | cold first token 32K s | cold first token 131K s |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 209.4 | not measured for this release | 654.2 | 4.246 | not measured for this release |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 209.0 | 231.3 | 724.9 | 2.560 | 10.017 |

## 3. Agents at once

4K prompts, thinking on. Streams: total tok/s across streams. Coding agents: 4K target, 3,712 prompt tokens, 1,024 output tokens, thinking off ([method](Qwen4-35B-A3B-BENCH-CARD.md#3-agents-at-once)). 8 coding agents are SUM (the agents' decode rates added), 10 coding agents AGG (total tokens / wall time), 2 streams at 32K SUM.

| layout | load | tok/s | default pack, same session | min to max | per stream |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 8 streams | 941.1 | 986.1 | 917.3 to 969.4 | 117.6 |
| 2 × RTX 3090 (TP2 + EP) | 24 concurrent (4K) | 1,057.1† | 1,073.7 | — | 44.0 |
| 2 × RTX 3090 (TP2 + EP) | 8 coding agents (4K in), SUM | 1,026.3 | 1,166.9 | 1,014.6 to 1,038.0 | 128.3 |
| 2 × RTX 3090 (TP2 + EP) | 10 coding agents, AGG | 743.2 | 774.7 | 739.4 to 746.9 | 74.3 |
| 2 × RTX 3090 (TP2 + EP) | 2 streams at 32K, SUM | 406.7 | 474.8 | 403.7 to 410.2 | 203.3 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams | 1,062.5 | 1,153.2 | 1,053.0 to 1,160.7 | 132.8 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 24 concurrent (4K) | 1,431.4 | 1,481.2 | 1,408.7 to 1,450.7 | 59.6 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10 coding agents, AGG | 886.1 | 952.3 | 886.0 to 886.2 | 88.6 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 32K, SUM | 451.4 | 516.3 | 422.8 to 480.0 | 225.7 |

The 8-stream cells are card runs on the release tree (three requests, one boot); the coding-agent and 2-stream rows are release-build runs of 2026-12-15 at the 24-seat defaults. The 2 × 8 coding agents read 1,026.3 tok/s SUM and 711.5 AGG (default pack 1,166.9 and 765.9); a 2 × boot with 10 seats read 714.2 AGG (default pack 727.0). 2 streams at 32K: median cold first token over six observations (two streams in each of three repeats) 3.727 s on 2 × and 2.253 s on the quad (default pack 3.571 s and 2.249 s). The 2 × 24-concurrent cell (1,057.1†) is the 24-seat run (three runs of 24 concurrent requests) on the pre-release build; its release repeat was void because another job shared the cards. The default pack's 2 × MTP run at 24 concurrent reads 1,138.4 tok/s (47.4 per stream).

Swarm check, not a card cell (32 coding-edit seats on a development build, not the shipped 24-seat pins), Huihui against the default pack's own checks: 2 × 32 of 32 streams, 86.2 tok/s per stream, 2,767.4 aggregate, 5.200 tokens per step (default pack 86.1, 2,750.3, 5.187); quad 127.6 per stream, 4,085 aggregate, 5.183 tokens per step (default pack 110.2, 3,533, 5.190).

## 4. Needles, long prefill and the memory floor

Timing workload: a needle prompt at depth 0.5, cold cache; prefill = prompt tokens / first-token time. Separate retrieval test (the found column): needle at 261,888 and 1,040,000 tokens, three positions by two repetitions. The 32K and 131K cells are card runs (two cold requests); the 262K cells are the cold 258,655-token request of each layout's 24-seat boot-fit run; the 1M cells are a separate fixed-length single-stream run (1,039,786 tokens, median of three, DFlash2, FP8 PLE). On 2 ×, 1M found 5 of 6 with the FP8-PLE pack and 6 of 6 with the BF16-PLE pack; the other retrieval cells (262K on both layouts, 1M on the quad) are 6 of 6; no retrieval test was run at 32K or 131K.

| layout | prompt | found | first token s | prefill tok/s | default pack first token s |
|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 32K cold | — | 3.561 | 9,093 | 3.436 |
| 2 × RTX 3090 (TP2 + EP) | 131K | — | 15.290 | 8,547 | 14.853 |
| 2 × RTX 3090 (TP2 + EP) | 262K | 6 of 6 | 31.852 | 8,121 | 30.794 |
| 2 × RTX 3090 (TP2 + EP) | 1M | FP8 PLE 5 of 6; BF16 PLE 6 of 6 | 154.160 | 6,745 | 149.454 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K cold | — | 2.056 | 15,750 | 2.056 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | — | 8.090 | 16,154 | 8.072 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 6 of 6 (FP8 PLE and BF16 PLE) | 16.737 | 15,454 | 16.597 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 1M | 6 of 6 (FP8 PLE and BF16 PLE) | 79.844 | 13,023 | 79.759 |

The 2 × 1M miss with the FP8 PLE table: one of the six 1M prompts is answered with a tool-call text instead of the passphrase. It is deterministic (the same prompt misses on every run), and the BF16 PLE table answers it correctly.

Real 8 MP images; lowest free room per card (total minus used) over the image window, floor ≥ 524 MiB.

| layout | 8 MP image TTFT s | lowest free room over the 24-seat run, MiB | default pack, MiB | floor (≥ 524) | boot floor, 24-seat run, MiB (default pack) | dedicated image run, MiB (default pack) |
|---|---|---|---|---|---|---|
| 2 × RTX 3090 (TP2 + EP) | 2.742 (4,096 × 2,048); 2.488 (4,992 × 1,664) | 638 | 624 | pass | 1,856 (1,842) | 714 (714) |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.610 (4,096 × 2,048); 2.224 (4,992 × 1,664) | 714 | 714 | pass | 1,932 (1,932) | 864 (870) |

First-token cells: a dedicated cold 8 MP image run per layout (8,224 and 8,144 prompt tokens, DFlash2, FP8 PLE). "Lowest free room" is the image-window minimum of the 24-seat run for both lanes; the boot floor is the minimum of the same run's boot window; the last column is the dedicated image run.

## 5. Quality

Scored against the pack's own BF16 source (Huihui's model), on the build's generated corpus, on the build's scoring engine (earlier tree, not repeated on 3.0.3.0):

| check | Huihui rotated pack | default rotated pack (build set) |
|---|---|---|
| KL divergence to the BF16 source | 0.04422 (95 % interval 0.0351 to 0.0542; p95 0.2025, p99 0.7599) | 0.04617 |
| top-1 agreement | 94.93 % | 95.01 % |
| perplexity against the BF16 source | +2.58 % | — |
| GSM8K-100 | 97 of 100 | 98 and 97 on the final tuned tree (2 ×, DFlash2) |

Gate on the release tree against the Huihui BF16 reference:

| check | reference | FP8-PLE pack | BF16-PLE variant |
|---|---|---|---|
| GSM8K, problems 0 to 299 | 295 of 300 (98.3 %) | 290 of 300 (96.7 %) | 296 of 300 (98.7 %) |
| GSM8K, problems 300 to 599 | 291 of 300 (97.0 %) | 294 of 300 (98.0 %) | 291 of 300 (97.0 %) |
| GSM8K, n=600 pooled | 586 of 600 (97.7 %) | 584 of 600 (97.3 %) | 587 of 600 (97.8 %) |

Each set was scored for the reference, the FP8-PLE pack and the BF16-PLE variant. Pooled over 600 problems the FP8-PLE pack is 0.3 points below the reference (6 problems solved only by the reference, 4 only by the pack), inside the 1.5-point gate; the BF16-PLE variant is 0.2 points above (5 and 6; exact McNemar p = 1.0).

Logit drift against the reference on the release tree (4 ×; 48 prompts with 33,893 positions and 256 prompts with 359,016): mean absolute log-probability difference 0.2095 and 0.3564 with the FP8-PLE pack (BF16-PLE 0.2081 and 0.3555); greedy-token agreement 90.7 % and 87.1 % (BF16-PLE 90.7 % and 87.2 %); largest single difference 13.2 and 24.2 (BF16-PLE 10.8 and 21.3).

## 6. KV pool and the install check

The lane carries the default lane's KV pins; the pool read at start-up on the Huihui pack is the same: 1,477,361 (2 ×) and 4,644,803 (4 ×) tokens with DFlash2, 1,436,351 and 4,510,855 with MTP.

Install on the release candidate (2 × RTX 3090, row `fn-qwen4-35b-abliterated-2x3090`, release bundle and wheel on Ubuntu 22.04): verify, serve and smoke pass with no errors, GSM8K-300 291 of 300; install floor 958 MiB. Only this row went through the install test. The 2 ×, quad and quad TP4 rows are labelled tested (the quad and TP4 rows by identity with the default lane, and each passed its own 24-seat boot-fit, memory-floor and clean-run checks); the other rows are untested.

## 7. Other layouts

- 4 × RTX 3090 as TP4 (expert parallelism off): opt-in, as on the default lane; checked on the release build with DFlash2 and 24 seats (one boot): boot fit, memory floors and clean-run checks pass (KV pool 2,412,894 tokens, boot floor 1,536 MiB, image-window floor 766 MiB, one-stream decode 293.8 tok/s and 8 streams 1,017.4 tok/s, all read at the earlier 620-block pin; the shipped 625-block pin holds 2,432,384 tokens).
- 1 × RTX 3090: refused by the launcher.

## 8. The BF16 PLE build

The BF16 PLE build is the Huihui rotated pack with the BF16 PLE table (`--ple bf16`, branch `ple-bf16`), as on the default lane.

| check | FP8 PLE (default) | BF16 PLE |
|---|---|---|
| 2 × decode, 4K | 274.2 | 256.5 |
| 2 × 8 streams, 4K | 941.1 | 940.5 |
| GSM8K-300 | 294 of 300 | 294 of 300 |
| GSM8K, quality gate, n=600 pooled (reference 586) | 584 of 600 | 587 of 600 |
| install, smoke and memory floor | 540 MiB (2 ×, client-window floor) | boot floor 1,794 MiB, client-window floor 526 MiB (≥ 524: pass); install test on the release bundle and wheel (Ubuntu 22.04): verify, serve and smoke pass with no errors, GSM8K-300 293 of 300; install floor 962 MiB |

The BF16-PLE cells are one boot (the first attempt was void because the pack was refused at setup); the FP8 column is the FP8-PLE pack in the same setup, so its floors differ from section 4. GSM8K-300 differs by a few problems between the bench run (294 and 294), the first gate set (FP8 PLE 290, BF16 PLE 296, reference 295) and the install test (291 and 293), which score the same 300 problems; the second gate set (problems 300 to 599) reads 294 and 291 against 291.

Pack: `halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin` ([model README](../../models/qwen4-35b-a3b-abliterated/README.md)); drafter `RadixArk/Qwen4-35B-A3B-Dflash2`. Default lane: [Qwen4-35B-A3B](Qwen4-35B-A3B-BENCH-CARD.md).

Sources: 3.0.3.0 release build, 2026-12-14 and 2026-12-15, one boot per row unless stated: the 2 × Huihui against default-pack ABBA A/B (0 void), the build scoring, the Huihui DFlash2 and MTP card runs, the coding-agent, 2-stream and swarm runs, the 24-seat boot fit, the 8 MP image run, the BF16-PLE boot, the needle test and the 4 × reference gate; the default-pack figures are from the [default card](Qwen4-35B-A3B-BENCH-CARD.md).
