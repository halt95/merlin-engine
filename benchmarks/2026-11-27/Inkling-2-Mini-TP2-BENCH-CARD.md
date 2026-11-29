# Inkling 2 Mini, two RTX 3090 (TP2) — Merlin 3.0.2.3 bench card, 2026-11-27

> **Provenance.** Maintainer measurements on the reference host: two of its four RTX 3090 (cards 0 and 1) at 220 W with P2P enabled (aikitoria's open-gpu-kernel-modules P2P driver) and Zagitta's gpu-unlock, PCIe Gen4, no NVLink, driver 610.43.02. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.2.3 on vLLM 0.33.0 (release wheel `0.33.0+merlin3.0.2.3.9c24ea31fe`), measured on 2026-11-27 (UTC) on a tree that carries this release's engine code, including this release's launcher (`merlin serve` and the profile registry). The [one-card card](Inkling-2-Mini-BENCH-CARD.md) booted through the earlier card tree: its serving code is the same, and the two trees differ only in the launcher changes of this release (the 48 GB Ada rows and the registry checks) and in comments, docstrings, log strings and profile notes. No CUDA, C++ or Rust file differs.
> Served by `merlin serve` with the shipped defaults, one fresh boot per section group. Decode comparisons use medians; cold prefill is one request per depth.
> Model: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), pinned commit `ed40e7da625f594fc9c4990f5f66be24873c22d7`; Apache-2.0 with the upstream Model Acceptable Use Policy, see the [model README](../../models/inkling2-mini/README.md).
> Layout: `inkling2-mini-tp2-3090` as shipped (`merlin serve inkling2-mini --profile inkling2-mini-tp2-3090`): two cards, tensor parallel 2 with expert parallel, DSpark speculative decoding K=7, FP8 E4M3 KV, BF16 activations, the vision tower resident, `max_num_seqs` 8, context 262,144 tokens, P2P on. Served default thinking effort `medium`.
> **Which figures come from which run.** The row's KV pin is 12,100,000,000 B per card, the shipped value. The card ran twice. The first run was booted at an earlier pin of 8,000,000,000 B per card (pool 695,589 tokens, boot 70 s); the pin was then raised because that run left about 4.6 GiB free per card at idle. The first run gives the decode ladder, the exact 262K row, cold prefill, 8 agents and the thinking-on rows. The second run, at the shipped pin (pool 1,052,074 tokens, boot 71 s), gives the real-text cells, the sessions held at once and the fits, the images, GSM8K-200 and the needle panel; a verify boot at the shipped pin gives the peak-memory floor. Each table says which run it is. Decode does not depend on the pin: the real-text cells ran at both pins and agree within 1 % at all three depths.
> **Which figures use the shipped settings.** The two runs above were measured before the release's later row changes on this lane: a long-prefill threshold of 512 tokens, the PCIe all-reduce (now on by default on this row) and up to four images per prompt (this card's tree served one). The release build re-measured the rows with those settings on: the real-text cells, the images (one, two at once and four in one prompt), GSM8K-200 and the needle panel; their paragraphs say "release build". The decode ladder, the exact 262K row, cold prefill and the eight agents were re-measured on one further boot with the shipped settings (a ladder-only run); the first run's figures at the 8e9 pin, without the threshold and the all-reduce, stay beside them. The row serves 262,144 tokens by default; the checkpoint's native 1,048,576-token context is an opt-in at a lower pin, measured in section 8.

## Thinking off is not available on this model

Inkling 2 Mini always reasons. Every request that asked for thinking off, in the three request forms this run's probe
tried (reasoning effort none with the template switch off, the template switch off alone, and reasoning effort none
alone; all three came back reasoned; the one-card card's separate probe tried seven forms, with the same result) and in
every ladder and real-text request, was observed on by the server (reasoning in 18 of 18 real-text replies), and each
thinking-off ladder send carried 500–860 reasoning tokens before its content. `reasoning_effort` 0.0 is the minimum.
**Every thinking-off row on this card is NA**; the thinking-off GSM8K-200 is NA too. Every figure below is at the served
default effort `medium`.

## 1. Single-stream decode ladder

Frozen ladder driver: T=0, a needle prompt at depth, every send a cold prefill, ≤ 256 tokens; 3 sends per cell, each
cell the median of the valid sends. tok/s = tokens after the first streamed event / time from the first to the last event.
With speculative decoding, read the median event interval (ITL) together with tokens per event. Run at the 8e9 pin
(first run).

| prompt tokens | thinking | 3.0.2.3 tok/s | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|
| 4,163 | on | 277.4 | 17.61 | 4.80 | 0.80 | 3/3 |
| 136,515 | on | 198.6 | 20.68 | 4.00 | 40.00 | 3/3 |
| 4,220 | off | NA | NA | NA | NA | NA |
| 136,572 | off | NA | NA | NA | NA | NA |

NA: Inkling 2 Mini always reasons; `reasoning_effort` 0.0 is the minimum. Sends, tok/s: 4,163 on 277.4, 297.9, 277.3;
136,515 on 193.3, 198.6, 198.9. The decode rate moves with the text the model happens to produce (tokens per event).

The ladder ran once, at 8e9. Decode at the shipped pin is read from the real-text cells, which ran at both pins and agree
(section 6).
On the release build, with the shipped settings (PCIe all-reduce on, long-prefill threshold 512, shipped 12.1e9 pin; one fresh boot, 3 sends per cell, same driver):

| prompt tokens | thinking | tok/s | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|
| 4,163 | on | 294.3 | 16.69 | 4.80 | 0.80 | 3/3 |
| 136,515 | on | 205.1 | 19.74 | 4.00 | 40.21 | 3/3 |
| 4,220 | off | NA | NA | NA | NA | NA |
| 136,572 | off | NA | NA | NA | NA | NA |

Sends, tok/s: 4,163 on 294.3, 315.8, 294.1; 136,515 on 202.7, 208.2, 205.1. The first run read 277.4 and 198.6 (6 % and 3 % lower, at a different pin and without the all-reduce and the threshold; decode does not depend on the pin).

## 2. Exact 262K

Exactly 261,888 prompt tokens with a 128-token output cap, one stream, 3 sends with one cache salt (send 1 cold); each
send uses a different prompt text. Decode, ITL and tokens per event are the median of the 3 sends; TTFT is send 1's.
With speculative decoding the rate over 128 tokens varies from send to send with the text; the range is given beside
the median. Run at the 8e9 pin (first run).

| prompt tokens | thinking | 3.0.2.3 tok/s (median) | 3.0.2.3 sends, tok/s | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|
| 261,888 | on | 128.7 | 124.8–152.0 | 23.80 | 3.12 | 106.9 |
| 261,888 | off | NA | NA | NA | NA | NA |

Sends, tok/s: 128.7, 124.8, 152.0. Send 3 reused 138,496 tokens. Thinking off: NA, as above.

On the release build, with the shipped settings (one fresh boot, shipped pin):

| prompt tokens | thinking | tok/s (median) | sends, tok/s | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|
| 261,888 | on | 137.1 | 136.3–174.4 | 22.90 | 3.20 | 107.2 |
| 261,888 | off | NA | NA | NA | NA | NA |

Sends, tok/s: 136.3, 137.1, 174.4; send 3 reused 138,496 tokens. This cell is one boot against one boot and no gain or loss is claimed for it. The median decode rate reads below a boot of the same tree without the all-reduce (150.4 tok/s), but that is acceptance noise: tokens per event fell from 3.66 to 3.20 (the three sends read 3.28, 3.76 and 3.66 without, 3.20, 3.20 and 3.88 with), while the median interval between events improved from 23.89 to 22.90 ms (4.1 %), and the best single send of either boot is a send with the all-reduce on (174.4 tok/s).

## 3. Cold prefill

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,565 | 5,497 tok/s | 1.92 |
| 106,617 | 3,733 tok/s | 28.56 |
| 261,888 | 2,450 tok/s | 106.9 |

One cold send per depth (8 tokens out at 10K and 100K). The 262K row is the cold thinking-on send of table 2: prompt tokens / time to first token. Run at the 8e9 pin (first run).

On the release build, with the shipped settings (shipped pin):

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,565 | 5,484 tok/s | 1.93 |
| 106,617 | 3,729 tok/s | 28.59 |
| 261,888 | 2,442 tok/s | 107.2 |

Same prompts and method as the first run; the prefill figures agree with it within 1 %.

## 4. Agents at once

Eight 16K conversations, then eight simultaneous 512-token follow-ups, temperature 0, thinking on at the served effort
`medium`. A 512-token follow-up may end inside the reasoning, and reasoning tokens count, so these totals measure decoded
tokens, not finished answers. Total tok/s = tokens decoded while all eight stream / that overlap window.

| layout | thinking | total tok/s | overlap window s |
|---|---|---|---|
| Two cards | on | 770 | 4.45 |
| Two cards | off | NA | NA |

One run of eight on the ladder boot (8e9 pin), 8/8 replies finished. A window under 5 s is short, so read that total
loosely. The thinking-off 8-agent row is NA (the model always reasons). On the release build, with the shipped settings (shipped pin, one run of eight, 8/8 replies finished): **838 tok/s** total over a 4.49 s overlap window; the window is short, so read it loosely.

## 5. GSM8K-200

The 3.0.1 card's set and method (200 problems, 5-shot, temperature 0). Thinking on at the served effort `medium`,
8,192-token cap, 8 requests at a time: **194/200** at the shipped 12.1e9 pin (second run), none cut at the cap, no reply
without an extracted answer, mean 606.6 completion tokens, longest 7,819, 183 s. The first run, at 8e9, read 193/200
(mean 552.3 completion tokens, longest 5,810, 168 s). On the release build with the shipped settings (PCIe all-reduce on, long-prefill threshold 512, same pin): **194/200**, 2 cut at the cap, 2 without an extracted answer, mean 644.2 completion tokens, longest 8,192, 180 s: the all-reduce did not move accuracy (194 before it). Thinking off: NA.

## 6. Real-text decode, sessions, images and needles

Temperature 0 unless stated. The real-text cells and the needle panel send the thinking-off request form; the server
observed thinking on in every reply (see the note above), so read them as decode at the served effort, not as thinking-off
figures.

**Real-text decode** (one conversation: a natural-text prompt, 512 tokens out, then a follow-up turn; median of 3
prompts per depth). First run, 8e9 pin:

| prompt tokens | decode tok/s | TTFT s | prefill tok/s | follow-up TTFT s | follow-up cache reuse | ms/token | tokens/step |
|---|---|---|---|---|---|---|---|
| 32,047 | 216.2 | 6.23 | 5,145.9 | 0.24 | 99.3 % | 4.63 | 3.89 |
| 130,890 | 198.0 | 38.25 | 3,422.1 | 0.71 | 99.8 % | 5.05 | 4.03 |
| 257,764 | 158.9 | 105.91 | 2,433.7 | 1.38 | 99.9 % | 6.29 | 3.77 |

Decode cells: 512 tokens out; the model reasons first, so every send ends at the budget inside its reasoning, and these cells measure speed only. Retrieval is the needle panel below: 262K 12/12, 131K 5/5.

The decode rate depends on the text: the three prompts read 216.2, 178.9 and 250.5 tok/s at 32K, 138.1, 198.0 and 204.9
at 131K, and 139.0, 158.9 and 175.0 at 258K.

The same cells at the shipped 12.1e9 pin (second run):

| prompt tokens | decode tok/s | TTFT s | prefill tok/s | follow-up TTFT s | follow-up cache reuse | ms/token | tokens/step |
|---|---|---|---|---|---|---|---|
| 32,047 | 217.1 | 6.22 | 5,153.5 | 0.24 | 99.3 % | 4.61 | 3.89 |
| 130,890 | 196.4 | 38.25 | 3,422.2 | 0.70 | 99.8 % | 5.09 | 4.03 |
| 257,764 | 160.2 | 105.83 | 2,435.7 | 1.37 | 99.9 % | 6.24 | 3.77 |

Decode cells: 512 tokens out; the model reasons first, so every send ends at the budget inside its reasoning, and these cells measure speed only. Retrieval is the needle panel below: 262K 12/12, 131K 5/5.

The three prompts read 217.1, 179.8 and 251.5 tok/s at 32K, 138.5, 196.4 and 205.5 at 131K, and 136.4, 160.2 and 180.0
at 258K. The two runs agree: 217.1 against 216.2, 196.4 against 198.0 and 160.2 against 158.9 tok/s, all inside the spread
of the three prompts, so the pin sets the pool and not the decode rate. Reasoning was observed on in 18 of 18 replies.

The same cells on the release build, with the shipped settings (PCIe all-reduce on, long-prefill threshold 512, shipped pin):

| prompt tokens | decode tok/s | TTFT s | prefill tok/s | follow-up TTFT s | follow-up cache reuse | ms/token | tokens/step |
|---|---|---|---|---|---|---|---|
| 32,047 | 228.7 | 6.27 | 5,111.2 | 0.24 | 99.3 % | 4.37 | 3.89 |
| 130,890 | 205.4 | 38.19 | 3,427.8 | 0.70 | 99.8 % | 4.87 | 4.03 |
| 257,764 | 170.7 | 105.88 | 2,434.4 | 1.35 | 99.9 % | 5.86 | 3.77 |

Decode cells: 512 tokens out; the model reasons first, so every send ends at the budget inside its reasoning, and these cells measure speed only. Retrieval is the needle panel below: 262K 12/12, 131K 5/5.

The three prompts read 228.7, 189.3 and 265.1 tok/s at 32K, 145.0, 205.4 and 215.4 at 131K, and 144.5, 170.7 and 187.6 at 258K. The medians are 5.3 %, 4.6 % and 6.6 % above the cells without the all-reduce (217.1, 196.4, 160.2), which fits the 5.6 to 6 % decode gain of the all-reduce A/B on this row (4K and 32K); prefill is unchanged within 1 %. Reasoning was observed on in 18 of 18 replies.

**Sessions held at once.** At the shipped 12.1e9 pin the engine read back a pool of **1,052,074 tokens** at boot (about 4.0
requests of 262,144 tokens). Three 262K sessions (261,622 prompt tokens each) held at once, all three needles found (3/3),
re-sent prompts 99.91 % served from the prefix cache, 316 s wall at 2,481 tok/s aggregate prefill; six 131K sessions held,
6/6 found, 99.81–99.82 % cached, 223 s at 3,512 tok/s. Both plans need 786,432 tokens and fitted. The release build's boots with the shipped settings read back the same pool (1,052,074 tokens). In whole requests the
pool holds 8 of 131,072 tokens, 4 of 262,144 and 1 of 1,048,576 (the opt-in context, section 8). At the first run's 8e9 pin
(pool 695,589 tokens) two 262K sessions held (2/2, 99.91 % cached) and five 131K sessions (5/5, 99.81–99.82 %); a third 262K
or sixth 131K session did not fit that pool.

**Images** (a 4096 × 2048 PNG, 8.4 MP, two solid halves; the model names both colours, graded on its answer; 5,367 prompt
tokens): at the shipped pin (second run) one 8 MP image 1/1 and two 8 MP requests at once 2/2. Lowest free room counted as
total minus used, sampled every 100 ms on both cards over the image rows: **776 MiB** on both cards, against the 524 MiB
floor: pass. The first run (8e9 pin) read 1/1 and 2/2 with 4,686 MiB of room: the higher pin spends the difference on KV.
Four images in one prompt were NA on the card's first two runs, whose tree served one image per prompt (`--limit-mm-per-prompt image:1`; the server refused the request with that reason). The shipped row now serves up to four images per prompt, and the release build measured it: one 8 MP image 1/1, two at once 2/2 and four 8 MP images in one prompt (21,298 prompt tokens) 1/1, each naming both colours, with the PCIe all-reduce on. Lowest room, total minus used, over the one-, two- and four-image windows (100 ms sampling): **738 MiB** on both cards, against the 524 MiB floor: pass. Images up to 8 MP (8,388,608 px) are served by default on this row.

**Needle panel** (one needle in the prompt with a 163-token image, greedy, fresh cache salt per request; second run,
shipped pin): 262K 12/12 found (258,620 prompt tokens, Wilson 95 % interval 75.7–100 %), 131K 5/5 (130,668 prompt tokens,
56.6–100 %). The panel sends the thinking-off request form and the server observed thinking on in all 17 replies. The
first run's panel did not run (a defect in the card's driver arguments, fixed for the second run). On the release build (PCIe all-reduce on, long-prefill threshold 512, same prompts): 262K 12/12 found (75.7–100 %), 131K 5/5 (56.6–100 %); the server observed thinking on in all 17 replies.

**Thinking on, one stream** (32K prompt, temperature 0.6, top_p 0.95, top_k 20, 1,024-token cap): 186.6 and 205.9 tok/s
on two sends (first run), 186.6 and 206.0 tok/s (second run) and 197.1 and 217.4 tok/s (release build); every send ran to the 1,024-token cap and was cut by it.

## 7. Memory

First run, 8e9 pin: lowest free memory on either card across the ladder, exact-262K and agents rows (nvidia-smi / NVML
`free`, boot phases included): 4,687 MiB, in the ladder window; 5,058 MiB at the lowest boot phase (KV allocation).
Second run, 12.1e9 pin: the lowest room on either card over the image windows, judged as total minus used (the unit the
floor is defined in; `free` reads lower by the reserved gap), is 776 MiB, against 524 MiB. A verify boot at the shipped pin
on the host's other two cards read the peak-memory floor over an exact 262K prefill, two concurrent 8 MP images and eight
16K agents sampled at 100 ms: **842 MiB** at its lowest (the eight-agent phase), against the 524 MiB floor: pass. The
row's headroom above the floor is about 0.2 GiB on the image rows (the measured image floor is 738 MiB): a higher pin, or the 1M opt-in at the shipped pin
(section 8), would break it. With the shipped PCIe all-reduce on (its communicator takes 76 MiB per card at start), the lowest room over the release build's image windows is 738 MiB, against 524 MiB (section 6). Over the release build's ladder boot (warm-up, ladder, exact 262K and eight agents, the all-reduce on) the lowest memory.free on either card was 739 MiB. The memory.free reading is the lower-reading unit (it sits 451 MiB below total minus used on this host, the unit the floor is defined in), so the 524 MiB floor is cleared in either unit.

## 8. 1M context (opt-in)

The checkpoint's native context is 1,048,576 tokens. This row serves 262,144 by default, and 1M is an opt-in at a lower
KV pin: `MAXLEN=1048576 KV_BYTES=11350000000 merlin serve inkling2-mini --profile inkling2-mini-tp2-3090`. The reason is
memory: the 1M-sized draft RoPE table and 1M-sized block tables take 692 MiB more per card than the 262,144 setup at the
shipped pin, which breaks the 524 MiB image floor, so the KV pin comes down to 11.35e9 B per card.

Measured on the same two-card layout with the PCIe all-reduce and a long-prefill threshold of 512 on (the settings the row now ships), one fresh boot:

| figure | value |
|---|---|
| KV pin | 11,350,000,000 B per card |
| pool read back at boot | 1,075,286 tokens (about 1.03 requests of 1,048,576) |
| one 1,048,304-token prompt: needle found, held resident | yes |
| cold TTFT | 1,151 s |
| decode | 58.9 tok/s |
| lowest room on either card, total minus used: idle / one image / four images / the 1M request | 1,698 / 854 / 854 / 854 MiB, against the 524 MiB floor: pass |
| one 8 MP image | answered correctly |
| four 8 MP images in one prompt | the request was invalid (the reply budget was spent in reasoning); memory held at 854 MiB |

One 1M request fits; a second does not (the pool holds 1.03). The pool in tokens is larger at this lower 1M pin than at the served pin (1,075,286 against 1,052,074) because the engine counts per-request fixed overhead against the context length, which a 1M request amortises; the physical blocks are fewer.

## 9. Coverage of this card

| figure | status on 3.0.2.3 |
|---|---|
| Decode ladder thinking on, cold prefill 10K, 100K and 262K | Measured 2026-11-27 (8e9 pin, without the all-reduce and the threshold) and on the release build with the shipped settings (294.3 and 205.1 tok/s at 4K and 136K; prefill 5,484 and 3,729 tok/s at 10K and 100K) |
| Decode ladder thinking off | NA: Inkling 2 Mini always reasons; `reasoning_effort` 0.0 is the minimum |
| Exact 262K, thinking on | Measured 2026-11-27 (8e9 pin, without the all-reduce and the threshold) and on the release build (137.1 tok/s, one boot; no gain claimed) |
| Exact 262K, thinking off | NA |
| 8 agents, thinking on | Measured 2026-11-27 (8e9 pin, without the all-reduce and the threshold) and on the release build (838 tok/s) |
| 8 agents, thinking off | NA |
| Real-text decode at 32K, 131K and 258K | Measured 2026-11-27 (both pins) and on the release build with the shipped settings (228.7, 205.4 and 170.7 tok/s) |
| Sessions held at once, fits | Measured 2026-11-27 (shipped 12.1e9 pin: 3 × 262K and 6 × 131K held, pool 1,052,074) |
| 8 MP images, one and two at once | Measured 2026-11-27 (both pins) and on the release build (floor 738 MiB) |
| Four images in one prompt | Measured on the release build (1/1, floor 738 MiB); NA on the first two runs' tree (one image per prompt) |
| Image needle panel | Measured 2026-11-27 (shipped pin) and on the release build (262K 12/12, 131K 5/5) |
| GSM8K-200, thinking on | Measured 2026-11-27 (194/200 at the shipped pin) and on the release build (194/200) |
| GSM8K-200, thinking off | NA: Inkling 2 Mini always reasons |
| Peak-memory floor at the shipped pin | Measured 2026-11-27 (842 MiB, bar 524) |
| 1M context (opt-in, lower pin) | Measured 2026-11-28 (section 8): one 1M request |
| PCIe all-reduce as a shipped default | On by default on this row (with the 512-token long-prefill threshold). The quality panel passed: GSM8K-200 194/200 (194 without it), needles all found (262K 12/12, 131K 5/5), images correct, floor 738 MiB. `MERLIN_INKLING2_PCIE_IPC_AR=0` opts out. Output is value-identical to NCCL at TP2 (same sums; the sign of an exact-zero sum can differ). Speed against NCCL in the A/B: decode +5.6 to 6 % at 4K and 32K. |
| Host-expert Inkling rows | Not measured; no claim |

Other CPU load on the host: not recorded on these rows.
