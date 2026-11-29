# Qwen3.8-Flash-Next — Merlin 3.0.2.3 bench card, 2026-11-27

> **Provenance.** Maintainer measurements on the reference host: 4 x RTX 3090 at 220 W with P2P enabled (aikitoria's open-gpu-kernel-modules P2P driver) and Zagitta's gpu-unlock, PCIe Gen4, no NVLink, driver 610.43.02. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.2.3 on vLLM 0.33.0 (release wheel `0.33.0+merlin3.0.2.3.9c24ea31fe`), measured on 2026-11-27 (UTC) on a tree that carries this release's engine code; the only later non-comment engine changes are to the Inkling 2 Mini lane and to the Flash-Next launcher, which now drops the four-card draft-head switches when `--spec` is not `mtp` (under MTP, the default, the launcher's output is unchanged; the DFlash2 rows below were run with those two switches set to 0, the environment a `--spec dflash2` boot gets from this release). No CUDA, C++ or Rust file differs.
> Served by `merlin serve` with the shipped defaults, one fresh boot per row group. Measured 2026-11-27 (UTC). Decode comparisons use medians; cold prefill is one request per depth and each 8-agent figure is one overlap run.
> What this card covers: both rows, re-measured on this release: the 4 x 24 GB decode ladder, exact 262K, cold prefill, thinking-on 8 agents, sessions held at once, 8 MP images, needle panel and real-text decode; the 4 x 20 GB decode ladder, exact 262K, cold prefill, 8 MP images and GSM8K-200; and the opt-in DFlash2 boot. The thinking-off 8-agent row, the 24 GB GSM8K-200 and the quality panel were not re-run and keep their [3.0.2.1 card](../2026-11-12/Flash-Next-BENCH-CARD.md) figures (section 8).
>
> Checkpoint: [halt95/Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin). The 3.0.2.1 column on the 24 GB rows is the [2026-11-12 card](../2026-11-12/Flash-Next-BENCH-CARD.md); the 3.0.2.2 column on the 20 GB rows is the [2026-11-21 card](../2026-11-21/Flash-Next-BENCH-CARD.md) (the 24 GB row was spot-checked on 3.0.2.2 and kept its 3.0.2.1 figures).
> Layout: TP2 × PP2 + EP on four cards (`fn-quad-3090`), MTP K=3 probabilistic, FP8 KV; thinking-on effort `medium` (the server default); boot 166 s (the ladder boot); KV pool 924,993 tokens.
> 20 GB row: `fn-quad-20g-sm86` on 4 x RTX 3090 emulating 20 GB cards (4,096 MiB held back per card), cold experts on layers 11, 12, 19, 20 and 37 (the default); boot 170 s (the ladder boot); KV pool 265,888 tokens (1.01× at 262K). Not measured on real 20 GB cards.

## 1. Single-stream decode ladder

Same frozen ladder driver as the 3.0.2.1 card: T=0, a needle prompt at depth, every send a cold prefill, ≤ 256 tokens
with thinking on and the no-think answer-plus-summary task with thinking off (natural stop, ≤ 1,024 tokens); 3 sends
per cell, each cell the median of the valid sends. tok/s = tokens after the first streamed event / time from the first
to the last event. With MTP, read the median event interval (ITL) together with tokens per event.

| prompt tokens | thinking | 3.0.2.3 tok/s | 3.0.2.1 tok/s | change | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|---|---|
| 4,046 | on | 177.6 | 174.0 | +2 % | 17.19 | 3.02 | 0.68 | 3/3 |
| 130,386 | on | 196.5 | 188.3 | +4 % | 17.24 | 3.28 | 18.48 | 3/3 |
| 4,105 | off | 130.1 | 127.5 | +2 % | 17.10 | 2.25 | 0.72 | 3/3 |
| 130,445 | off | 140.6 | 132.9 | +6 % | 17.17 | 2.39 | 18.57 | 3/3 |

Sends, tok/s: 4,046 on 195.9, 177.6, 175.8; 130,386 on 178.1, 196.5, 197.2; 4,105 off 135.5, 125.3, 130.1; 130,445 off
140.6, 137.5, 143.5. At 4K thinking on the sends were 175.8–195.9 tok/s, at the same tokens per event as on 3.0.2.1 (3.02)
and a median event interval of 17.19 against 17.59 ms; at 131K thinking on the first send read 178.1 and the other two
196.5 and 197.2.

![Qwen3.8-Flash-Next · Merlin 3.0.2.3 over context depth, 4 × 24 GB: cold prefill, single-stream decode and decode step time](../../models/flash-next/benchmarks/merlin-3.0.2.3/flashnext-merlin-3.0.2.3-ctx-pp-tg-itl.png)

### 4 x 20 GB (emulated)

The 20 GB figures are not comparable with the 24 GB table above; their comparison column is the 3.0.2.2 card.

| prompt tokens | thinking | 3.0.2.3 tok/s | 3.0.2.2 tok/s | change | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|---|---|
| 4,046 | on | 154.0 | 153.2 | +1 % | 19.52 | 3.02 | 0.90 | 3/3 |
| 130,386 | on | 165.2 | 159.2 | +4 % | 20.12 | 3.28 | 24.09 | 3/3 |
| 4,105 | off | 120.4 | 119.3 | +1 % | 18.73 | 2.25 | 0.94 | 3/3 |
| 130,445 | off | 128.0 | 125.6 | +2 % | 18.82 | 2.39 | 24.10 | 3/3 |

Sends, tok/s: 4,046 on 165.7, 154.0, 151.6; 130,386 on 151.6, 165.2, 167.4; 4,105 off 122.5, 114.7, 120.4; 130,445 off
128.0, 125.1, 130.0.

## 2. Exact 262K

Exactly 261,888 prompt tokens with a 128-token output cap, both thinking modes, one stream, 3 sends with one cache salt
(send 1 cold); each send uses a different prompt text. Decode, ITL and tokens per event are the median of the 3 sends;
TTFT is send 1's. The sends column gives the range of the three sends.

With speculative decoding (MTP), the number of tokens produced per decode step depends on the text being generated, so
over 128 tokens the rate varies from send to send with the text; the range is given beside each median.

| prompt tokens | thinking | 3.0.2.3 tok/s (median) | 3.0.2.3 sends, tok/s | 3.0.2.1 tok/s | change | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|---|---|
| 261,888 | on | 204.0 | 199.4–208.6 | 191.8 | +6 % | 17.29 | 3.37 | 38.4 |
| 261,888 | off | 151.1 | 150.4–159.4 | 143.6 | +5 % | 17.66 | 2.56 | 38.3 |

In this run send 2 was served cold as well. Thinking on: send 3 reused 135,168 tokens; thinking off: send 3 reused 135,168 tokens, as on the 3.0.2.1 card.

Spread over 6 sends (the three above plus three more on the same boot, each set with its own cold salt): thinking on
199.1 tok/s (187.6–208.6; the second set's median 196.4), thinking off 150.8 tok/s (143.4–169.7; the second set's median
146.4), +4 % and +5 % against the 3.0.2.1 medians. Against 3.0.2.1 the median event interval is 17.29 against 18.30 ms
thinking on and 17.66 against 18.31 ms off, with 3.37 against 3.28 and 2.56 against 2.51 tokens per event; the 128-token
rate moves with the tokens produced per step, which depend on the text sent.

### 4 x 20 GB (emulated)

| prompt tokens | thinking | 3.0.2.3 tok/s (median) | 3.0.2.3 sends, tok/s | 3.0.2.2 tok/s | change | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|---|---|
| 261,888 | on | 172.1 | 167.6–183.2 | 170.8 | +1 % | 19.83 | 3.28 | 49.6 |
| 261,888 | off | 142.9 | 135.4–154.6 | 138.6 | +3 % | 19.11 | 2.61 | 49.6 |

No send reused the prefix in either thinking mode. The 20 GB row ran the 262K row once (3 sends, no repeat set).

## 3. Cold prefill

| prompt tokens | 3.0.2.3 prefill | 3.0.2.1 prefill | change | TTFT s |
|---|---|---|---|---|
| 10,157 | 6,605 tok/s | 6,666 tok/s | −1 % | 1.54 |
| 101,845 | 7,013 tok/s | 7,036 tok/s | 0 % | 14.52 |
| 261,888 | 6,818 tok/s | 6,839 tok/s | 0 % | 38.4 |

### 4 x 20 GB (emulated)

| prompt tokens | 3.0.2.3 prefill | 3.0.2.2 prefill | change | TTFT s |
|---|---|---|---|---|
| 10,157 | 5,094 tok/s | 4,639 tok/s | +10 % | 1.99 |
| 101,845 | 5,421 tok/s | 4,932 tok/s | +10 % | 18.79 |
| 261,888 | 5,277 tok/s | 4,838 tok/s | +9 % | 49.6 |

One cold send per depth (8 tokens out at 10K and 100K). The 262K row is the cold thinking-on send of table 2:
prompt tokens / time to first token. Changes are computed from the printed figures of the 3.0.2.2 card.

## 4. Agents at once

Eight 16K conversations, then eight simultaneous 512-token follow-ups, temperature 0. Thinking on is reasoning effort
medium (the server default), each request setting medium. A 512-token follow-up may end inside the reasoning, and
reasoning tokens count, so these totals measure decoded tokens, not finished answers. Total tok/s = tokens decoded
while all eight stream / that overlap window. Each row is one run of 8; a window under 5 s is short, so read that
total loosely, as on the 3.0.2.1 card.

| layout | thinking | 3.0.2.3 total tok/s | 3.0.2.1 tok/s | change | overlap window s |
|---|---|---|---|---|---|
| Four cards | on | 606 | 640 | −5 % | 6.06 |
| Four cards | off | not re-run | 641 (2026-11-11, previous build) | - | - |

The thinking-on figure is one run of eight on the card's boot, 8/8 replies finished (3.0.2.1: overlap window 5.83 s). The
3.0.2.1 card measured the same row at 624 to 697 tok/s over its repeat runs on other boots; this run's 606 is below that
range and was not repeated on this boot, so the difference is not resolved. The thinking-off figure is the 3.0.2.1 card's,
carried (section 8).

The 4 x 20 GB row has no 8-agent figure: its 265,888-token pool held six of the eight 16K follow-ups on this run (two lost
their cached prefix and had to prefill again, TTFT 20.8 and 17.2 s), so the "all eight streaming" window cannot be
measured.

## 5. GSM8K and the Flash-Next quality panel

GSM8K-200 (the 3.0.1 card's set and method: 200 problems, 5-shot, temperature 0), 4 x 20 GB row (emulated, 265,888-token
pool): thinking off **198/200**, 2 cut at the 512-token limit; thinking on at effort medium (8,192-token cap) **198/200**,
none cut. The 24 GB row was not re-run: its 3.0.2.1 figures are 197/200 thinking on and 198/200 thinking off. The quality
panel (the full GSM8K test set, 1,319 problems, and the nine 32K needle prompts) was not re-run either: the
[3.0.2.1 card](../2026-11-12/Flash-Next-BENCH-CARD.md) section 5 panel stands (section 8).

## 6. Sessions, images, needles and real-text decode (4 x 24 GB)

Thinking off, temperature 0 unless stated; the served default is thinking on at effort `medium`.

**Sessions held at once** (KV pool 924,993 tokens). Each stage sends N needle prompts of the stated length at once (each
a distinct haystack, greedy), then re-sends the same N prompts one by one: every prompt still served from the prefix
cache means the KV pool held all N sessions together.

| sessions | needles found | re-sent prompts served from cache (lowest) | all held at once |
|---|---|---|---|
| 3 × 256K | 3/3 | 99.95 % | yes |
| 6 × 128K | 6/6 | 99.91 % | yes |

Peak KV pool use during the test 99.6 %; preemptions 0.0.

**Images** (a 4096 × 2048 PNG, 8.4 MP, with two solid halves; the model names both colours, graded on its answer;
with four images, those of the last one):

| case | answer correct | prompt tokens | lowest free memory on any card (total minus used) |
|---|---|---|---|
| one 8 MP image | 1/1 | 8,250 | 982 MiB |
| two 8 MP requests at once | 2/2 | 8,250 / 8,250 | 982 MiB |
| four 8 MP images in one prompt | 1/1 | 32,842 | 982 MiB |

The lowest free room counted as total minus used, sampled every 100 ms on all four cards over the three image rows, was
982 MiB on cards 0 and 1 and 1,344 MiB on cards 2 and 3, against the 524 MiB floor: pass.

**Needle panel** (single-occurrence needles at varied positions, an image in the prompt, thinking off, greedy, cold
cache): 10/10 at 131K, 23/23 at 262K found exactly.

**Real-text decode** (one conversation: a natural-text prompt, 512 tokens out, then a follow-up turn; median of the
prompts per depth)

| prompt tokens | decode tok/s | TTFT s | prefill tok/s | follow-up TTFT s | follow-up cache reuse | tokens/step |
|---|---|---|---|---|---|---|
| 32,062 | 153.92 | 4.688 | 6,825.7 | 0.325 | 97.9 % | 2.681 |
| 131,065 | 161.37 | 19.429 | 6,750.1 | 0.782 | 99.5 % | 2.738 |
| 258,307 | 154.97 | 39.763 | 6,497.9 | 1.081 | 99.8 % | 2.591 |

On the 4 x 20 GB row the 8 MP image rows read a lowest total-minus-used of 1,033 MiB on cards 0 and 1 and 1,001 MiB on
cards 2 and 3 over its two 8 MP image rows, against the 524 MiB floor: pass.

## 7. DFlash2 (opt-in, `--spec dflash2`)

One boot of `merlin serve flash-next --spec dflash2` as shipped (no KV byte override), on 4 x 24 GB, with the 8 MP image
rows, the 262K needle and the total-minus-used memory floor. Decode speed was not measured in this release.

| lane | verdict | KV pool | concurrent 262K | KV pin | prefill runs | served effort | 8 MP images, lowest total minus used | 262K needle |
|---|---|---|---|---|---|---|---|---|
| Flash-Next | pass | 815,203 tokens | 3.11× | 3,630,000,000 B | on | medium | 1,476 / 1,476 / 914 / 914 MiB over the boot, image rows 1/1 and 1/1 | 1/1 |

The 524 MiB floor holds on every card. The rows ran with `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=0` and
`VLLM_MERLIN_DRAFT_HEAD_KERNEL=0`, which is exactly what a `--spec dflash2` boot on `fn-quad-3090` sets from this release
(the four-card draft-head switches apply under MTP only). The same rows on the build before that launcher change, without
those two switches, did not boot the Flash-Next lane (no KV pool line); that is the failure this release fixes.

## 8. Coverage of this card

| figure | status on 3.0.2.3 |
|---|---|
| Decode ladder, exact 262K, cold prefill, 4 x 24 GB | Measured 2026-11-27 |
| 8 agents, thinking on, 4 x 24 GB | Measured 2026-11-27 (one run of eight) |
| 8 agents, thinking off, 4 x 24 GB | Not re-run; carried from the [3.0.2.1 card](../2026-11-12/Flash-Next-BENCH-CARD.md) (641, previous build) |
| Decode ladder, exact 262K, cold prefill, 4 x 20 GB | Measured 2026-11-27 |
| 8 agents, 4 x 20 GB | Not applicable: the pool held six of the eight follow-ups on this run |
| Sessions held at once, 8 MP images, needle panel, real-text decode, 4 x 24 GB | Measured 2026-11-27 |
| 8 MP images, 4 x 20 GB | Measured 2026-11-27 (floor 1,001 MiB lowest) |
| GSM8K-200, 4 x 20 GB, both thinking modes | Measured 2026-11-27 |
| GSM8K-200, 4 x 24 GB, both thinking modes | Not re-run; carried from the 3.0.2.1 card (197 on, 198 off) |
| Full GSM8K and the 32K needle quality panel | Not re-run; see the 3.0.2.1 card section 5 |
| DFlash2 boot, pool, 262K concurrency, 8 MP floor | Measured 2026-11-27 (decode speed not measured) |

Other CPU load on the host: not recorded on these rows.
