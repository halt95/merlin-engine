# Swift1.5-Huihui — Merlin 3.0.3.4 bench card

> Measured 2026-12-31 (UTC) on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 × PP2 + EP, MTP with 3 drafts per step, FP8 KV, effort `medium`, 8 seats, 1,024-token prefill chunks (2,048 while nobody decodes), 262,144-token context. The pack is [halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise.  [Model page](../../models/swift1.5-huihui/README.md).

## 1. Single-stream decode

Thinking on unless the row says off. 4K to 200K: needle prompts of 4,046, 32,566, 130,386 and 198,972 tokens (thinking off: 4,105, 32,625, 130,445 and 199,031), each with one small picture; up to 256 tokens out with thinking on and 1,024 with thinking off, the reply may end earlier. Median with the range of 3 sends, every send cold. 262K: exactly 261,888 prompt tokens, 128 tokens out, 3 sends with one beginning; prompt tokens taken from the cache per send, thinking on: 0, 0, 0; thinking off: 0, 0, 0. Step ms is the median inter-token interval; with drafts one step can give several tokens. Over 6 sends, with a second set of three on the same start: thinking on 191.0 tok/s, 181.9 to 196.2; thinking off 141.4 tok/s, 138.9 to 146.8.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) | tokens per step |
|---|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 193.6 | 193.1 to 210.2 | 15.99 | 3.06 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 203.3 | 198.1 to 203.6 | 16.06 | 3.24 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 205.2 | 197.0 to 208.0 | 16.30 | 3.32 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 200K | 206.5 | 201.0 to 206.6 | 16.49 | 3.37 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 191.0 | 181.9 to 196.2 | 16.57 | 3.12 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K, thinking off | 144.0 | 139.9 to 146.6 | 15.98 | 2.29 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K, thinking off | 144.0 | 138.3 to 147.4 | 16.05 | 2.30 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K, thinking off | 144.4 | 140.4 to 148.9 | 16.33 | 2.36 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 200K, thinking off | 131.7 | 130.9 to 137.8 | 16.49 | 2.17 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K, thinking off | 144.0 | 139.0 to 146.8 | 16.61 | 2.37 |

![Swift1.5-Huihui, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](swift1.5-huihui-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Agents at once

Streams at 16K: conversations of about 16K tokens each about source code, then follow-ups at the same moment, 512 tokens out; tokens decoded while all streams run / that time window, one run. Per stream = tok/s divided by the number of streams. Time window: 5.0 s (8) and 4.3 s (4, thinking off). No figure for 2 and 8 streams with thinking off: some replies ended by themselves after 22 to 33 tokens, so all streams ran together for less than 0.2 s.

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K | 768.2 | one run | 96.0 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4 streams at 16K, thinking off | 446.7 | one run | 111.7 |

## 3. Needles and long prefill

Cold cache; prefill = prompt tokens / first-token time. The found column is the separate needle test (own prompts with the needle at 10, 50 and 90 % of the text), not the timed run. 10K and 100K are one send each, thinking on, 8 tokens out; 131K is the median of section 1's 3 sends, 262K its first send.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10K | - | 1.413 | 7,190 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 100K | - | 11.66 | 8,732 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 10 of 10 | 14.88 | 8,762 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 23 of 23 | 30.02 | 8,725 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 3.828 | 8,507 |

## 4. Quality

GSM8K-200, greedy, effort `medium`, MTP, at most 8,192 tokens, 0 cut at the limit: 199 of 200 (99.5 %).

GSM8K-200, greedy, thinking off, at most 512 tokens, 3 cut at the limit: 197 of 200 (98.5 %).

Needles: 131K 10 of 10, 262K 23 of 23.

GSM8K, all 1,319 questions, thinking off, at most 512 tokens: 1,274 of 1,319, 13 cut at the limit.

32K prompts with a needle, each with a follow-up question for it: 9 of 9 answered.

## 5. KV pool

Tokens of FP8 KV cache at 262K context, read at start-up, at the shipped seats. With `--spec dflash2`: 850,443 tokens, 3.24 prompts of 262K; one 8 MP image: answered, lowest free memory 904 MiB; one 8 MP image during a cold 131K prompt: answered, lowest free memory 640 MiB; one needle at 262K: 1/1 at 261,577 prompt tokens. Decode speed with DFlash2 isn't measured on this card.

| layout | pool, MTP |
|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 980,346 |

## 6. 8 MP images and the memory floor

Generated 8 MP images, 3 sends per size, median, 5 of 6 numbers read right; lowest free room per card (total minus used, every 100 ms, all cards) over the image window. Several at once: two 8 MP images at once (two requests): 2 of 2 right, at least 690 MiB free; four 8 MP images in one prompt: 1 of 1 right, at least 690 MiB free.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.785 (4,096 × 2,048); 2.794 (4,992 × 1,664) | 690 | pass |

## 7. Sessions held at once

Needle prompts sent at once, then each once more: when every prompt comes from the cache, the pool held all sessions together. Thinking off. Highest pool use 100.0 %, 0 preemptions.

| sessions | needles found | re-sent prompts served from cache (lowest) | all held at once |
|---|---|---|---|
| 3 x 262K | 3 of 3 | 99.98 % | yes |
| 6 x 131K | 6 of 6 | 99.96 % | yes |

## 8. Real-text decode

Source code as the prompt, thinking off, up to 512 tokens out, then a follow-up question about a detail in it; median of 3 prompts per depth. Prompt tokens, and follow-ups answered right: 32,062 (3 of 3), 131,065 (3 of 3) and 258,307 (3 of 3).

| prompt tokens | decode tok/s | first token s | prefill tok/s | follow-up first token s | follow-up from cache | tokens per step |
|---|---|---|---|---|---|---|
| 32K | 164.2 | 3.842 | 8,345 | 0.317 | 98.1 % | 2.59 |
| 131K | 169.9 | 15.44 | 8,490 | 0.546 | 99.6 % | 2.74 |
| 258K | 160.8 | 30.80 | 8,388 | 0.887 | 99.8 % | 2.63 |

## 9. Other layouts

- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).

Pack: [halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin) ([model README](../../models/swift1.5-huihui/README.md)).
