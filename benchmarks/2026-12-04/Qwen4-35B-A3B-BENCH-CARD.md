# Qwen4-35B-A3B — Merlin 3.0.2.4 bench card, 2026-12-04

> **Provenance.** Maintainer measurements on the reference host: four RTX 3090 (row `fn-qwen4-35b-quad-3090`, TP2 × PP2 + EP) and two RTX 3090 (row `fn-qwen4-35b-2x3090`, TP2) at 220 W with P2P enabled (aikitoria's open-gpu-kernel-modules P2P driver) and Zagitta's gpu-unlock, PCIe Gen4, no NVLink. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.2.4 on vLLM 0.33.0 (release wheel `0.33.0+merlin3.0.2.4.a322f0ac20`), measured on 2026-12-04 (UTC) on trees of the 3.0.2.4 line taken before the final release commit, one tree per run group. No CUDA, C++ or Rust file differs between any measured tree and the release. The later non-native changes (the Qwen4 launcher rows, the parser and template routes, the BF16 n-gram table on disk, documentation, and one MTP comment) were not audited line by line against each run for this card.
> Served with the shipped defaults of each row: reasoning effort `high`, MTP K=3 with a BF16 draft head, FP8 KV with the checkpoint's own `qsa_kv_scales.json`, the FP8 n-gram (PLE) table, text and images up to 8 MP. One fresh boot per run group; the groups are named in the table headings below. Every figure is a **single run** (one boot, three sends where a cell says three), there is no run-to-run band yet, and where a cell has three sends they are listed.
> Pack: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) at its pinned revision (the FP8 n-gram table on `main`, the BF16 table on the `ple-bf16` branch), see the [model README](../../models/qwen4-35b-a3b/README.md). This is the first bench card of the lane, so there is no earlier column. It is not a full ladder: 262K decode, 16K and 136K prefill, thinking-off throughput rows, the 16K-conversation agent test, GSM8K thinking-off, sessions held at once and real-text decode were not run (section 9).
> The tensor-parallel-4 arms of the same speed run produced wrong output (their tokens diverged from the TP2 × PP2 row at the first token) and are excluded from this card: Merlin refuses tensor parallel above 2 for Qwen4 in this release, and the tested four-card row is TP2 × PP2.

## 1. Single-stream decode

Driver: the maintainer speed driver, thinking on at the served effort `high`, a needle prompt at depth, every send a cold prefill, 256 tokens out; 3 sends per cell, each cell the median of the 3 (the sends are listed in the order run). tok/s = tokens after the first streamed event / time from the first to the last event. With speculative decoding the number of tokens produced per decode step depends on the text being generated, so the sends of one cell differ by up to about 50 % (the 128K quad cell ran 163.6 to 246.8 tok/s); read the median together with the sends. The 4K prompts are 3,716 tokens and the 128K prompts 130,682 tokens.

| layout | MTP | prompt tokens | decode tok/s (median) | sends, tok/s | TTFT s |
|---|---|---|---|---|---|
| 4 × RTX 3090 | on | 3,716 | 192.6 | 199.5, 176.4, 192.6 | 0.37 |
| 4 × RTX 3090 | on | 130,682 | 180.6 | 180.6, 246.8, 163.6 | 6.04 |
| 4 × RTX 3090 | off | 3,716 | 127.9 | 127.9, 129.0, 127.6 | 0.35 |
| 4 × RTX 3090 | off | 130,682 | 128.3 | 129.6, 128.3, 127.4 | 5.41 |
| 2 × RTX 3090 | on | 3,716 | 178.3 | 179.6, 166.4, 178.3 | 0.56 |
| 2 × RTX 3090 | on | 130,682 | 161.4 | 168.2, 161.4, 156.6 | 10.42 |
| 2 × RTX 3090 | off | 3,716 | 119.0 | 119.3, 119.0, 118.8 | 0.50 |
| 2 × RTX 3090 | off | 130,682 | 119.3 | 119.3, 118.0, 119.3 | 9.74 |

MTP gain from the medians: four cards +50.6 % at 4K and +40.7 % at 128K; two cards +49.9 % at 4K and +35.2 % at 128K. The MTP-on and MTP-off streams are not token-identical on this model (the first divergence was at token 181, 1 and 3 on the three test prompts of the four-card pair), so the gain is a throughput ratio between two serving configurations, not a bitwise comparison. The two-card MTP-on streams matched the four-card streams on one of three test prompts and diverged at token 151 and token 3 on the others; a layout change reorders reductions, and the model's top-8-of-256 router has tiny margins (see the [Qwen4 page](../../docs/merlin/qwen4.md#quality)).

A second two-card boot of the same row (the 1M needle run, section 4) read 180.3, 237.6 and 234.6 tok/s on the same 4K prompt, median 234.6, and a third (host-table A/B, section 8) 180.3, 166.0 and 177.9. The three boots have the same shipped settings; the 4K figure of the two-card row is therefore anywhere from 166 to 238 tok/s on single sends, and the 178.3 median of table 1 is the one taken with the other cells of that table.

## 2. Draft acceptance (MTP, K=3)

Thinking on, 4K prompt, 256 tokens out per stream, counted from the engine's speculative-decoding metrics over that boot's sends (the counters cover more than one stream, so 439 accepted draft tokens exceeds one 256-token answer; the number of sends was not recorded); thinking off is the same prompt with thinking off. "Accepted per draft token" is accepted draft tokens divided by draft tokens.

| layout | thinking | drafts | draft tokens | accepted | accepted per draft token | accepted per draft step |
|---|---|---|---|---|---|---|
| 4 × RTX 3090 | on | 330 | 990 | 439 | 0.44 | 1.33 |
| 4 × RTX 3090 | off | 108 | 324 | 149 | 0.46 | 1.38 |
| 2 × RTX 3090 | on | 341 | 1,023 | 429 | 0.42 | 1.26 |
| 2 × RTX 3090 | off | 119 | 357 | 137 | 0.38 | 1.15 |

Per draft position on the four-card row (two other boots, 4K, thinking on): 0.72, 0.33, 0.11 and 0.78, 0.34, 0.10 for positions 1, 2 and 3. At 128K the same two boots read 0.61 and 0.36 accepted per draft token, which is the spread to expect from one stream of 256 tokens.

A trial of the opt-in four-card draft head and draft-head kernel (measured; both stay off after the trial) on the quad row read 137.2 tok/s at 4K against 175.4 for the mean of two default boots (−21.8 %, the two default boots differing by 1.3 %); tokens were identical. At 128K the same trial read 136.9 against 209.7, but the two default boots there differ by 51.5 %, so no 128K figure is claimed. The switches stay off.

## 3. Agents at once

Eight simultaneous streams, each a 3,719-token prompt and 256 tokens out, thinking on at effort `high`, three runs; total tok/s = tokens decoded by all eight / wall time of the run, prefill included. The 16K-conversation test of the other cards was not run.

| layout | total tok/s (median of 3) | runs | median per-stream decode tok/s |
|---|---|---|---|
| 4 × RTX 3090 | 396.0 | 281.9, 396.0, 406.4 | 78.5 |

The two-card row was not run at 8 streams.

## 4. Needles and long prefill

One needle prompt per row, text only, single-occurrence needle, 64 tokens out, fresh cache salt. The prefill rate is prompt tokens / time to first token. Pools in the first column are those read at the boot of that run.

| layout | prompt tokens | found | first token s | prefill tok/s | KV pool at that boot, tokens |
|---|---|---|---|---|---|
| 2 × RTX 3090 | 261,800 | yes | 40.7 | 6.4k | 1,628,894 |
| 2 × RTX 3090 | 1,048,304 | yes | 219.2 | 4.8k | 1,628,894 |
| 4 × RTX 3090 | 1,048,304 | yes | 117.5 | 8.9k | 4,602,528 |
| 4 × RTX 3090 (second boot) | 1,048,304 | yes | 121.1 | 8.7k | 5,477,511 |

The 1M prompts are the native context of the checkpoint (1,048,576 tokens) less the answer room. The second four-card needle ran on the boot of the FP8 KV scale calibration (section 6), a calibration result, not a separate quality run; the 117.5 s figure is the 1M quality boot (pool 4,602,528), and the 219.2 s two-card figure was read at the first pin (pool 1,628,894), before the 8 MP re-pin. On the BF16-table pack with `--ple-store disk` (section 8) a 260,000-token needle was found with first token 42.1 s and 6.2k tok/s on two cards.

## 5. Quality

GSM8K-300, paired questions, effort high, four RTX 3090, **294 / 300 for the pack against 293 / 300 for the BF16 reference** on the same 300 question ids. Paired difference +0.33 points (95 % interval −1.00 to +1.67 points, paired percentile over 10,000 resamples), McNemar exact two-sided p = 1.00; the pack was right and the reference wrong on 3, the reference right and the pack wrong on 2, both right on 291, both wrong on 4. No answer was cut by the token cap on either side. **This is parity, not a claim of lossless**: the pack used 12.3 % more completion tokens than BF16 on those questions (91,621 against 81,616). One run. MMLU was not run.

The harness's teacher-forced check against the BF16 reference (48 sequences, 33,893 positions) read **greedy agreement 0.9022 and mean |d| 0.2163 on the four-card row, 0.9023 and 0.2172 on the two-card row**, against the bars of 0.932 and 0.0556 that the harness carries; both bars were missed on both rows. We publish the reading as it is. The bars come from the Flash-Next quality work and KLD alone is not the bar for this model (its router has tiny margins; see the [Qwen4 page](../../docs/merlin/qwen4.md#quality)), which is why the paired GSM8K above is the quality figure of the card. Smoke on both rows: 7 of 7 (thinking on, thinking off by keyword and by effort, tool call, streamed tool call, streamed chat, one image).

## 6. KV pool, host tier and FP8 KV scales

KV pool read at boot, tokens, FP8 KV, as measured by each run (the cells differ with the context and the MTP setting each boot asked for, and the rows were re-pinned during the day; each run's own read is given):

| layout | pool, tokens | boot of |
|---|---|---|
| 4 × RTX 3090 | 4,306,651 | 262K context, MTP on (speed, host-tier and acceptance runs) |
| 4 × RTX 3090 | 4,845,919 | 262K context, MTP off |
| 4 × RTX 3090 | 4,602,528 | 1M context (quality run) |
| 4 × RTX 3090 | 5,477,511 | 1M context, the FP8 KV scale calibration boot |
| 2 × RTX 3090 | 1,524,180 | 262K context, MTP on |
| 2 × RTX 3090 | 1,677,721 | 262K context, MTP off |
| 2 × RTX 3090 | 1,628,894 | 1M context, first pin |
| 2 × RTX 3090 | 1,564,859 | 1M context, after the 8 MP re-pin (read at boot; section 7) |

By division the 4,306,651-token pool holds 16 × 262K or 4 × 1M, not both at once; sessions held at once were not run.

**Host tier restore** (four cards, 262K context): a 131,072-token prompt was re-sent after 3,000,000 tokens of other prompts (46 prompts) had filled the GPU pool; 131,008 of its 131,072 tokens came back from the host tier. The restored answer's tokens were identical to the same boot's own cold run and to a boot without the tier (128 token ids compared); wall time 0.9 s restored against 11.2 s cold. One run.

**FP8 KV scale calibration** (four cards, 1M context): the calibration over prompts up to 255K tokens completed and wrote its scale file; the 1M calibration did not (the flush of its per-rank files was not persisted), so no drift between the two calibrations was computed and the shipped scales stay the checkpoint's own.

## 7. 8 MP images and the memory floor

Two RTX 3090 (TP2) after the 8 MP re-pin: the 24 GB two-card rows pin 0.375 GiB less KV per card, which is the 1,564,859-token pool of section 6 (read at boot). At the first pin an 8 MP image ran out of memory (see the [Qwen4 page](../../docs/merlin/qwen4.md)). Served cap 8,388,608 pixels. Every answer checked was correct.

| request | prompt tokens | TTFT s | answer |
|---|---|---|---|
| image, 8 MP | 8,235 | 2.93 | correct |
| image panorama | 8,155 | 2.80 | correct |
| two images at once | 8,256 | 2.35 | correct (both) |
| 240,018-token fill, then image | 248,223 | 3.70 (fill 38.8 s) | correct |
| image while a 240,018-token prompt is in flight | 8,235 | 0.69 | correct |

Lowest free room per card counted as total minus used (the unit of the 524 MiB floor), sampled by nvidia-smi at 100 ms over the depth and image windows: **550 MiB on both cards, pass (≥ 524)**. The other unit (`memory.free`) reads 99 MiB and is never judged. Quad-row image figures were not run; the four-card smoke includes one image.

## 8. Host n-gram table on disk (`--ple-store disk`, experimental)

Two RTX 3090, 4K decode, three sends each, thinking on at effort `high`, the table held in RAM (default) against read from the checkpoint's files. The table is about 19 GiB (FP8) and 38 GiB (BF16); whole-server host RAM was not measured.

| table | in RAM, tok/s | sends | on disk, tok/s | sends | disk against RAM |
|---|---|---|---|---|---|
| FP8 (default pack) | 177.9 | 180.3, 166.0, 177.9 | 177.5 | 177.5, 165.4, 177.5 | −0.2 % |
| BF16 (`ple-bf16` branch) | 173.9 | three sends (not listed) | 155.1 | three sends (not listed) | −10.8 % |

TTFT was 0.56 to 0.61 s on every FP8 send. The BF16 pair is the run on the tree that ships (173.9 against 155.1 tok/s); two other BF16 A/B runs on other trees (one before, one after) read the same within a few tok/s. In the log of the later one, which was the reverted variant (it carried a pre-READY warm that was later reverted; its pair read 173.8 and 154.6 tok/s), the BF16 table on disk showed only 57.1 % resident in the page cache after the warm-up (287.7 s) and 29.6 % about two minutes later: the kernel evicted it, and first reads were slower. The disk option is slower than RAM when the page cache is busy, and the BF16 table is the one that shows it. The BF16-table disk boot passed the 7-row smoke and found a 260,000-token needle (section 4). Boot warm-up was long (287.7 s on that later boot, the reverted variant).

## 9. Coverage of this card

| figure | status on 3.0.2.4 |
|---|---|
| Decode at 4K and 128K, MTP on and off, 4 × and 2 × RTX 3090 | Measured 2026-12-04 (single run, three sends) |
| Draft acceptance, K=3 | Measured 2026-12-04 (single run) |
| 8 streams at 4K, 4 × RTX 3090 | Measured 2026-12-04 (three runs of eight) |
| 262K needle on two cards; 1M needle on four and two cards | Measured 2026-12-04 (single runs) |
| GSM8K-300 paired against BF16, four cards | Measured 2026-12-04 (one run each side) |
| Host tier restore, four cards | Measured 2026-12-04 (one run) |
| 8 MP images and the 524 MiB floor, two cards | Measured 2026-12-04 (after the re-pin; floor 550 MiB) |
| `--ple-store disk`, FP8 and BF16 tables, two cards | Measured 2026-12-04 (single runs) |
| Tensor parallel 4 | Not offered: refused in this release, wrong output on the reference host |
| One RTX 3090 | Refused by the launcher (a dry run on one 3090 plans no boot: no usable profile) |
| 262K single-stream decode, 16K and 136K prefill, thinking-off throughput rows | Not run (the thinking-off acceptance pass in section 2 was run) |
| 16K-conversation agent test, 8 agents on two cards | Not run |
| Sessions held at once, real-text decode, 8 MP images on the quad row | Not run |
| GSM8K thinking-off, MMLU, a quality panel beyond GSM8K-300 | Not run |
| DFlash2 | Not run for the numbers above (opt-in with `--spec dflash2` on the two tested rows; MTP is the default). A separate run on two RTX 3090 (2026-12-04, one run) read +26.7 % decode against MTP, and its quality row: paired GSM8K-100 at effort high, greedy, MTP 99 of 100 and DFlash2 98 of 100 (they differ on one question, so the two are equal); real 8 MP images (4096 x 2048 and 4992 x 1664) were served on DFlash2 with the GPU memory floor at 1,092 MiB or more (bar 524 MiB); the DFlash2 KV pin 9,592,158,720 B gives a 1,602,540-token pool (MTP pin: 1,564,859). On four RTX 3090 it works and its speed gain is not established. See the [Qwen4 page](../../docs/merlin/qwen4.md#dflash2-default-on-the-two-tested-rows) |
| `--swarm`, every other row | `--swarm` is tested on two RTX 3090 (`fn-qwen4-35b-2x3090`, 16 seats: one run, 16 seats for 12 rounds plus a concurrent 524,288-token session, 1,137 requests, 0 failures, GPU memory floor at least 2.0 GiB, text only, no image sent; a second run (2026-12-05: 1,124 requests, 0 failed) with real 8 MP images sent mid-soak at 16 seats held the floor at 1,584 MiB or more) and on four RTX 3090 with P2P (`fn-qwen4-35b-quad-3090`, 24 seats: one run, 24 seats for 12 rounds plus a concurrent 1M-token session, 1,724 requests, 0 failures, GPU memory floor at least 1.3 GiB, text only, no image sent; figures on the [Qwen4 page](../../docs/merlin/qwen4.md#rows)); four RTX 3090 without P2P (`-nop2p`) is untested ⚫ (expected to work; the same swarm settings passed on the P2P quad row); every other row untested; see the [hardware matrix](../../docs/merlin/hardware-matrix.md) |

Other CPU load on the host: not recorded on these rows.
