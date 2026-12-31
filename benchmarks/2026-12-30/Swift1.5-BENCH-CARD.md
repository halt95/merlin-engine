# Swift1.5 — Merlin 3.0.3.4 bench card

> Measured 2026-12-31 (UTC) on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 × PP2 + EP, MTP with 3 drafts per step, FP8 KV, effort `medium`, 8 seats, 1,024-token prefill chunks (2,048 while nobody decodes), 262,144-token context. The pack is [halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise.  [Model page](../../models/swift1.5/README.md).

## 1. Single-stream decode

Thinking on unless the row says off. 4K to 200K: needle prompts of 4,046, 32,566, 130,386 and 198,972 tokens (thinking off: 4,105, 32,625, 130,445 and 199,031), each with one small picture; up to 256 tokens out with thinking on and 1,024 with thinking off, the reply may end earlier. Median with the range of 3 sends, every send cold. 262K: exactly 261,888 prompt tokens, 128 tokens out, 3 sends with one beginning; prompt tokens taken from the cache per send, thinking on: 0, 0, 0; thinking off: 0, 0, 0. Step ms is the median inter-token interval; with drafts one step can give several tokens. Over 6 sends, with a second set of three on the same start: thinking on 181.8 tok/s, 177.3 to 196.0; thinking off 148.4 tok/s, 141.2 to 158.8.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) | tokens per step |
|---|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 195.0 | 190.4 to 208.1 | 16.03 | 3.07 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 193.6 | 191.3 to 205.9 | 16.05 | 3.08 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 193.7 | 181.7 to 207.4 | 16.29 | 3.14 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 200K | 200.9 | 184.4 to 206.2 | 16.43 | 3.27 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 177.6 | 177.3 to 186.7 | 16.64 | 2.91 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K, thinking off | 148.7 | 146.3 to 149.1 | 15.97 | 2.37 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K, thinking off | 146.2 | 146.0 to 152.3 | 16.04 | 2.35 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K, thinking off | 143.7 | 142.1 to 145.9 | 16.31 | 2.35 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 200K, thinking off | 146.9 | 143.9 to 147.1 | 16.52 | 2.42 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K, thinking off | 149.9 | 141.3 to 152.5 | 16.64 | 2.46 |

![Swift1.5, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](swift1.5-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Agents at once

Streams at 16K: conversations of about 16K tokens each about source code, then follow-ups at the same moment, 512 tokens out; tokens decoded while all streams run / that time window, one run. Per stream = tok/s divided by the number of streams. Time window: 5.4 s (8), 3.5 s (2, thinking off), 4.5 s (4, thinking off) and 5.8 s (8, thinking off).

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K | 689.7 | one run | 86.2 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 16K, thinking off | 284.2 | one run | 142.1 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4 streams at 16K, thinking off | 447.5 | one run | 111.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K, thinking off | 649.0 | one run | 81.1 |

## 3. Needles and long prefill

Cold cache; prefill = prompt tokens / first-token time. The found column is the separate needle test (own prompts with the needle at 10, 50 and 90 % of the text), not the timed run. 10K and 100K are one send each, thinking on, 8 tokens out; 131K is the median of section 1's 3 sends, 262K its first send.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10K | - | 1.416 | 7,175 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 100K | - | 11.87 | 8,582 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 10 of 10 | 14.95 | 8,719 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 23 of 23 | 30.49 | 8,588 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 3.850 | 8,459 |

## 4. Quality

GSM8K-200, greedy, effort `medium`, MTP, at most 8,192 tokens, 0 cut at the limit: 199 of 200 (99.5 %).

GSM8K-200, greedy, thinking off, at most 512 tokens, 1 cut at the limit: 198 of 200 (99.0 %).

Needles: 131K 10 of 10, 262K 23 of 23.

GSM8K, all 1,319 questions, thinking off, at most 512 tokens: 1,273 of 1,319, 8 cut at the limit.

32K prompts with a needle, each with a follow-up question for it: 7 of 9 answered. The other 2 replies are refusals ("I cannot provide the passphrase"), none names a wrong one.

## 5. KV pool

Tokens of FP8 KV cache at 262K context, read at start-up, at the shipped seats. With `--spec dflash2`: 850,443 tokens, 3.24 prompts of 262K; one 8 MP image: answered, lowest free memory 904 MiB; one 8 MP image during a cold 131K prompt: answered, lowest free memory 640 MiB; one needle at 262K: 1/1 at 261,577 prompt tokens. Decode speed with DFlash2 isn't measured on this card.

| layout | pool, MTP |
|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 980,346 |

## 6. 8 MP images and the memory floor

Generated 8 MP images, 3 sends per size, median, 5 of 6 numbers read right; lowest free room per card (total minus used, every 100 ms, all cards) over the image window. Several at once: two 8 MP images at once (two requests): 2 of 2 right, at least 690 MiB free; four 8 MP images in one prompt: 1 of 1 right, at least 690 MiB free.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.830 (4,096 × 2,048); 2.809 (4,992 × 1,664) | 690 | pass |

## 7. Sessions held at once

Needle prompts sent at once, then each once more: when every prompt comes from the cache, the pool held all sessions together. Thinking off. Highest pool use 100.0 %, 0 preemptions.

| sessions | needles found | re-sent prompts served from cache (lowest) | all held at once |
|---|---|---|---|
| 3 x 262K | 3 of 3 | 99.98 % | yes |
| 6 x 131K | 6 of 6 | 99.96 % | yes |

## 8. Real-text decode

Source code as the prompt, thinking off, up to 512 tokens out, then a follow-up question about a detail in it; median of 3 prompts per depth. Prompt tokens, and follow-ups answered right: 32,062 (2 of 3), 131,065 (1 of 3) and 258,307 (3 of 3). The question asks for a passphrase in the text; the other 3 replies are refusals (3 × "I cannot provide the passphrase."), none names a wrong one.

| prompt tokens | decode tok/s | first token s | prefill tok/s | follow-up first token s | follow-up from cache | tokens per step |
|---|---|---|---|---|---|---|
| 32K | 165.3 | 3.855 | 8,300 | 0.307 | 98.1 % | 2.61 |
| 131K | 158.3 | 15.40 | 8,506 | 0.554 | 99.6 % | 2.56 |
| 258K | 164.3 | 30.87 | 8,369 | 0.875 | 99.8 % | 2.70 |

## 9. Other layouts

- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) ([model README](../../models/swift1.5/README.md)).
