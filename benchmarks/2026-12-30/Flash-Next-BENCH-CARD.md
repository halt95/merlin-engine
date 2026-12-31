# Qwen3.8-Flash-Next — Merlin 3.0.3.4 bench card

> Measured 2026-12-29 to 2026-12-31 (UTC) on 4 × RTX 3090 (220 W, P2P, PCIe Gen4, vLLM 0.35.0) at the shipped defaults: TP2 × PP2 + EP, MTP with 3 drafts per step, FP8 KV, effort `medium`, 8 seats, 1,024-token prefill chunks (2,048 while nobody decodes), 262,144-token context. The pack is [halt95/Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin). Cells are medians from the release build unless a line says otherwise. Three runs on two builds of 3.0.3.4, 2026-12-29 to 2026-12-31: section 1, the needles, first tokens and prefill of section 3, the single 8 MP pictures, section 8 and section 9 (DFlash2) ran on the later one; the agents, GSM8K, the 32K needle prompts, section 5's DFlash2 start with its pictures and needle, the pictures sent together and the sessions on the earlier one. [Model page](../../models/flash-next/README.md).

## 1. Single-stream decode

Thinking on unless the row says off. 4K to 200K: needle prompts of 4,046, 32,566, 130,386 and 198,972 tokens (thinking off: 4,105, 32,625, 130,445 and 199,031), each with one small picture; up to 256 tokens out with thinking on and 1,024 with thinking off, the reply may end earlier. Median with the range of 3 sends, every send cold. 262K: exactly 261,888 prompt tokens, 128 tokens out, 3 sends with one beginning; prompt tokens taken from the cache per send, thinking on: 0, 0, 0; thinking off: 0, 0, 0. Step ms is the median inter-token interval; with drafts one step can give several tokens. Over 6 sends, with a second set of three on the same start: thinking on 175.5 tok/s, 165.7 to 182.1; thinking off 146.7 tok/s, 136.2 to 152.6. The last card's 262K figures were read too high (204.0 tok/s with thinking on): up to 3.0.2.5 the server decoded the whole prompt again after the first token, and several steps reached the client as one. By the engine's own count the steps for 128 tokens are level, 41.4 on 3.0.2.3 (9 sends, 2026-11-30) and 41.3 on 3.0.3.4 (12 sends, 2026-12-29), and a step is shorter now (16.69 against 17.29 ms). Against 3.0.3.3, on the same prompts, 3.0.3.4 was about 7 % faster (12 sends each, 95 % interval 3 to 12 %, 2026-12-29).

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) | tokens per step |
|---|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 197.1 | 197.0 to 199.8 | 16.00 | 3.12 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 195.9 | 186.2 to 197.8 | 16.09 | 3.12 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 196.7 | 192.1 to 199.6 | 16.32 | 3.20 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 200K | 203.9 | 198.5 to 205.7 | 16.54 | 3.30 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 177.4 | 165.7 to 181.7 | 16.69 | 2.91 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K, thinking off | 139.4 | 138.5 to 139.8 | 15.93 | 2.21 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K, thinking off | 137.0 | 136.3 to 137.4 | 16.03 | 2.20 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K, thinking off | 135.6 | 135.3 to 141.6 | 16.33 | 2.22 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 200K, thinking off | 141.9 | 135.4 to 146.3 | 16.52 | 2.34 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K, thinking off | 143.8 | 143.6 to 149.9 | 16.71 | 2.37 |

![Qwen3.8-Flash-Next, Merlin 3.0.3.4: cold prefill and single-stream decode by context depth](flash-next-merlin-3.0.3.4-ctx-pp-tg-itl.png)

Chart data and the source of every point: [`charts/`](charts) (`PROVENANCE.tsv`).

## 2. Agents at once

Streams at 16K: conversations of about 16K tokens each about source code, then follow-ups at the same moment, 512 tokens out; tokens decoded while all streams run / that time window, one run. Per stream = tok/s divided by the number of streams. Time window: 5.0 s (8), 3.4 s (2, thinking off), 4.5 s (4, thinking off) and 5.6 s (8, thinking off).

| layout | load | tok/s | min to max | per stream |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K | 712.4 | one run | 89.1 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 16K, thinking off | 287.0 | one run | 143.5 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4 streams at 16K, thinking off | 440.6 | one run | 110.2 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K, thinking off | 681.3 | one run | 85.2 |

## 3. Needles and long prefill

Cold cache; prefill = prompt tokens / first-token time. The found column is the separate needle test (own prompts with the needle at 10, 50 and 90 % of the text), not the timed run. 10K and 100K are one send each, thinking on, 8 tokens out; 131K is the median of section 1's 3 sends, 262K its first send.

| layout | prompt tokens | found | first token s | prefill tok/s |
|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 10K | - | 1.420 | 7,154 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 100K | - | 11.78 | 8,646 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 131K | 10 of 10 | 15.02 | 8,681 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 23 of 23 | 30.30 | 8,644 |

Cold 32K prompt:

| layout | first token s | prefill tok/s |
|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 3.875 | 8,405 |

## 4. Quality

GSM8K-200, greedy, effort `medium`, MTP, at most 8,192 tokens, 0 cut at the limit: 197 of 200 (98.5 %).

GSM8K-200, greedy, thinking off, at most 512 tokens, 1 cut at the limit: 198 of 200 (99.0 %).

Needles: 131K 10 of 10, 262K 23 of 23.

GSM8K, all 1,319 questions, thinking off, at most 512 tokens: 1,278 of 1,319, 10 cut at the limit.

32K prompts with a needle, each with a follow-up question for it: 5 of 9 answered. The other 4 replies are refusals ("I cannot provide the passphrase"), none names a wrong one.

4 × 20 GB (RTX 3090 limited to 20 GB), 3.0.2.3, 2026-11-27: GSM8K-200 198 of 200 with thinking on, none cut; 198 of 200 with thinking off, 2 cut at the limit.

## 5. KV pool

Tokens of FP8 KV cache at 262K context, read at start-up, at the shipped seats. With `--spec dflash2`: 850,443 tokens, 3.24 prompts of 262K; one 8 MP image: answered, lowest free memory 904 MiB; one 8 MP image during a cold 131K prompt: answered, lowest free memory 640 MiB; one needle at 262K: 1/1 at 261,577 prompt tokens. Speed with DFlash2: section 9.

| layout | pool, MTP |
|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 980,346 |

## 6. 8 MP images and the memory floor

Generated 8 MP images, 3 sends per size, median, 5 of 6 numbers read right; lowest free room per card (total minus used, every 100 ms, all cards) over the image window. Several at once: two 8 MP images at once (two requests): 2 of 2 right, at least 692 MiB free; four 8 MP images in one prompt: 1 of 1 right, at least 692 MiB free. 4 × 20 GB (RTX 3090 limited to 20 GB), 3.0.2.3, 2026-11-27: at least 1,001 MiB free on every card in both picture tests.

| layout | 8 MP image TTFT s | lowest free room, MiB | floor (≥ 524) |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2.802 (4,096 × 2,048); 2.785 (4,992 × 1,664) | 690 | pass |

## 7. Sessions held at once

Needle prompts sent at once, then each once more: when every prompt comes from the cache, the pool held all sessions together. Thinking off. Highest pool use 100.0 %, 0 preemptions.

| sessions | needles found | re-sent prompts served from cache (lowest) | all held at once |
|---|---|---|---|
| 3 x 262K | 3 of 3 | 99.98 % | yes |
| 6 x 131K | 6 of 6 | 99.96 % | yes |

## 8. Real-text decode

Source code as the prompt, thinking off, up to 512 tokens out, then a follow-up question about a detail in it; median of 3 prompts per depth. Prompt tokens, and follow-ups answered right: 32,062 (2 of 3), 131,065 (0 of 3) and 258,307 (3 of 3). The question asks for a passphrase in the text; the other 4 replies are refusals (three times "I cannot provide the passphrase.", once "I can’t help with that."), none names a wrong one.

| prompt tokens | decode tok/s | first token s | prefill tok/s | follow-up first token s | follow-up from cache | tokens per step |
|---|---|---|---|---|---|---|
| 32K | 157.7 | 3.862 | 8,302 | 0.315 | 98.1 % | 2.47 |
| 131K | 153.8 | 15.48 | 8,472 | 0.554 | 99.6 % | 2.49 |
| 258K | 160.1 | 30.72 | 8,410 | 0.876 | 99.8 % | 2.63 |

## 9. DFlash2 (`--spec dflash2`)

Same pack, `--spec dflash2` in place of MTP, 3 drafts per step, measured 2026-12-31 with the prompts of sections 1 to 3. Median with the range of 3 sends, every send cold; the last column is section 1's MTP figure.

| layout | prompt | decode tok/s | min to max | step ms (median inter-token) | tokens per step | MTP tok/s |
|---|---|---|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K | 203.9 | 196.1 to 214.8 | 14.99 | 3.02 | 197.1 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K | 201.6 | 201.5 to 208.9 | 15.04 | 3.01 | 195.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K | 205.4 | 189.0 to 205.4 | 15.28 | 3.12 | 196.7 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 200K | 223.8 | 213.4 to 227.7 | 15.44 | 3.41 | 203.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K | 181.9 | 174.2 to 190.2 | 15.48 | 2.78 | 177.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4K, thinking off | 154.6 | 150.3 to 158.1 | 14.99 | 2.31 | 139.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 32K, thinking off | 151.0 | 148.1 to 159.0 | 15.03 | 2.26 | 137.0 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 130K, thinking off | 152.2 | 143.1 to 153.0 | 15.29 | 2.32 | 135.6 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 200K, thinking off | 144.2 | 144.0 to 145.2 | 15.44 | 2.22 | 141.9 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 262K, thinking off | 143.3 | 131.6 to 157.5 | 15.56 | 2.21 | 143.8 |

Agents at once, one run each, as in section 2. With 8 streams and thinking on one reply ended by itself after 205 tokens, so all 8 ran together for only 2.0 s; the other windows are 3.4 to 5.7 s.

| layout | load | DFlash2 tok/s | MTP tok/s |
|---|---|---|---|
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K | 691.4 | 712.4 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 2 streams at 16K, thinking off | 296.2 | 287.0 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 4 streams at 16K, thinking off | 447.9 | 440.6 |
| 4 × RTX 3090 (TP2 × PP2 + EP) | 8 streams at 16K, thinking off | 655.0 | 681.3 |

Cold prefill: 7,146 tok/s at 10K, 8,480 at 100K and 8,425 at 262K (first token after 1.42, 12.01 and 31.1 s). KV pool: 850,443 tokens against 980,346 with MTP. Lowest free memory over these starts: 638 MiB.

## 10. Other layouts

- 16 seats (`--profile fn-quad-3090-seats16`) and 4 × RTX 3090 without P2P: named profiles, not on this card.
- Profiles for other GPUs: calculated, untested ([hardware matrix](../../docs/merlin/hardware-matrix.md)).
- 4 × 20 GB (RTX 3090 limited to 20 GB), 3.0.2.3, 2026-11-27: decode with thinking on 154.0 tok/s at 4K, 165.2 at 130K and 172.1 at 262K, with thinking off 120.4, 128.0 and 142.9; cold prefill 5,094 tok/s at 10K, 5,421 at 100K and 5,277 at 262K; KV pool 265,888 tokens.

Pack: [halt95/Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) ([model README](../../models/flash-next/README.md)).
