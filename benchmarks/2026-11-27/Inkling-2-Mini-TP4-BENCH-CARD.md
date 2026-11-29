# Inkling 2 Mini, four RTX 3090 (TP4) — Merlin 3.0.2.3 bench card, 2026-11-27

> **Provenance.** Maintainer measurements on the reference host: all four RTX 3090 (cards 0 to 3) at 220 W with P2P enabled (aikitoria's open-gpu-kernel-modules P2P driver) and Zagitta's gpu-unlock, PCIe Gen4, no NVLink, driver 610.43.02. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.2.3 on vLLM 0.33.0 (release wheel `0.33.0+merlin3.0.2.3.9c24ea31fe`), measured on 2026-11-27 (UTC) on a tree that carries this release's engine code, including this release's launcher (`merlin serve` and the profile registry). The [one-card card](Inkling-2-Mini-BENCH-CARD.md) booted through the earlier card tree: its serving code is the same, and the two trees differ only in the launcher changes of this release (the 48 GB Ada rows and the registry checks) and in comments, docstrings, log strings and profile notes. No CUDA, C++ or Rust file differs.
> Served by `merlin serve` with the shipped defaults, one fresh boot per section group. Decode comparisons use medians; cold prefill is one request per depth.
> Model: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), pinned commit `ed40e7da625f594fc9c4990f5f66be24873c22d7`; Apache-2.0 with the upstream Model Acceptable Use Policy, see the [model README](../../models/inkling2-mini/README.md).
> Layout: `inkling2-mini-tp4-3090` as shipped (`merlin serve inkling2-mini --profile inkling2-mini-tp4-3090`): four cards, tensor parallel 4 with expert parallel, DSpark speculative decoding K=7, FP8 E4M3 KV, BF16 activations, the vision tower resident, `max_num_seqs` 8, context 262,144 tokens, P2P on. Served default thinking effort `medium`.
> **Which figures come from which pin.** The row's KV pin is 16,000,000,000 B per card, the shipped value. The card ran at an earlier pin of 11,000,000,000 B per card (pool 1,889,215 tokens, boot 70 s) and left about 6 GiB of room per card in the image windows, so the pin was raised. The 11e9 run gives the decode ladder, the exact 262K row, cold prefill, 8 agents, the real-text cells, the images, GSM8K-200, the needle panel and the first sessions row. A second boot at the shipped 16e9 pin (pool 2,747,953 tokens) gives the pool, the fits, the sessions held at once and the peak-memory floor. Each table says which run it is. On the two-card card decode did not move with the pin; here the first run measured decode and prefill at 11e9, and the release build re-measured them at the shipped pin (next paragraph).
> **Which figures use the shipped settings.** The two runs above were measured before the release's later row changes on this lane: a long-prefill threshold of 512 tokens, the PCIe all-reduce (now on by default on this row) and up to four images per prompt (this card's tree served one). The release build re-measured the quality rows with the shipped settings on (PCIe all-reduce, long-prefill threshold 512, chunk 2,048): GSM8K-200, the needle panel and the images (one, two at once and four in one prompt); their paragraphs say "release build". The decode ladder, the exact 262K row, cold prefill and the eight agents were re-measured on one further boot with the shipped settings (a ladder-only run), and the real-text cells in the quality run; the first run's figures at the 11e9 pin, without the threshold and the all-reduce, stay beside them. The row serves 262,144 tokens by default; the checkpoint's native 1,048,576-token context is an opt-in at a lower pin, measured in section 8.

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
With speculative decoding, read the median event interval (ITL) together with tokens per event. Run at the 11e9 pin.

| prompt tokens | thinking | 3.0.2.3 tok/s | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|
| 4,163 | on | 295.5 | 16.59 | 4.79 | 1.06 | 3/3 |
| 136,515 | on | 232.9 | 18.03 | 4.21 | 42.83 | 3/3 |
| 4,220 | off | NA | NA | NA | NA | NA |
| 136,572 | off | NA | NA | NA | NA | NA |

NA: Inkling 2 Mini always reasons; `reasoning_effort` 0.0 is the minimum. Sends, tok/s: 4,163 on 295.5, 300.2, 287.8;
136,515 on 234.1, 232.9, 221.8. The decode rate moves with the text the model happens to produce (tokens per event).

On the release build, with the shipped settings (PCIe all-reduce on, long-prefill threshold 512, chunk 2,048, shipped 16e9 pin; one fresh boot, 3 sends per cell, same driver):

| prompt tokens | thinking | tok/s | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|
| 4,163 | on | 366.5 | 13.91 | 4.98 | 0.57 | 3/3 |
| 136,515 | on | 283.1 | 15.44 | 4.41 | 27.33 | 3/3 |
| 4,220 | off | NA | NA | NA | NA | NA |
| 136,572 | off | NA | NA | NA | NA | NA |

Sends, tok/s: 4,163 on 375.0, 363.4, 366.5; 136,515 on 263.3, 300.6, 283.1. The first run read 295.5 and 232.9 (at the 11e9 pin and without the all-reduce and the threshold).

## 2. Exact 262K

Exactly 261,888 prompt tokens with a 128-token output cap, one stream, 3 sends with one cache salt (send 1 cold); each
send uses a different prompt text. Decode, ITL and tokens per event are the median of the 3 sends; TTFT is send 1's.
With speculative decoding the rate over 128 tokens varies from send to send with the text; the range is given beside
the median. Run at the 11e9 pin.

| prompt tokens | thinking | 3.0.2.3 tok/s (median) | 3.0.2.3 sends, tok/s | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|
| 261,888 | on | 170.6 | 168.2–172.2 | 19.35 | 3.37 | 102.1 |
| 261,888 | off | NA | NA | NA | NA | NA |

Sends, tok/s: 168.2, 170.6, 172.2. Send 3 reused 138,496 tokens. Thinking off: NA, as above.

On the release build, with the shipped settings (one fresh boot, shipped pin):

| prompt tokens | thinking | tok/s (median) | sends, tok/s | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|
| 261,888 | on | 192.7 | 187.6–220.5 | 17.04 | 3.37 | 72.8 |
| 261,888 | off | NA | NA | NA | NA | NA |

Sends, tok/s: 220.5, 187.6, 192.7; send 3 reused 138,496 tokens.

## 3. Cold prefill

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,565 | 3,985 tok/s | 2.65 |
| 106,617 | 3,345 tok/s | 31.87 |
| 261,888 | 2,565 tok/s | 102.1 |

One cold send per depth (8 tokens out at 10K and 100K). The 262K row is the cold thinking-on send of table 2: prompt tokens / time to first token. Run at the 11e9 pin.

On the release build, with the shipped settings (shipped pin):

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,565 | 7,673 tok/s | 1.38 |
| 106,617 | 5,426 tok/s | 19.65 |
| 261,888 | 3,599 tok/s | 72.8 |

## 4. Agents at once

Eight 16K conversations, then eight simultaneous 512-token follow-ups, temperature 0, thinking on at the served effort
`medium`. A 512-token follow-up may end inside the reasoning, and reasoning tokens count, so these totals measure decoded
tokens, not finished answers. Total tok/s = tokens decoded while all eight stream / that overlap window.

| layout | thinking | total tok/s | overlap window s |
|---|---|---|---|
| Four cards | on | 591 | 6.00 |
| Four cards | off | NA | NA |

One run of eight on the ladder boot (11e9 pin). The thinking-off 8-agent row is NA (the model always reasons). On the release build, with the shipped settings (shipped pin, one run of eight, 8/8 replies finished): **1,153 tok/s** total over a 2.73 s overlap window; the window is short, so read it loosely.

## 5. GSM8K-200

The 3.0.1 card's set and method (200 problems, 5-shot, temperature 0). Thinking on at the served effort `medium`,
8,192-token cap, 8 requests at a time: **193/200** (11e9 pin), none cut at the cap, no reply without an extracted answer,
mean 630.9 completion tokens, longest 5,647, 272 s. On the release build with the shipped settings (PCIe all-reduce on, long-prefill threshold 512, chunk 2,048, shipped pin): **194/200**, 2 cut at the cap, 2 without an extracted answer, mean 578.8 completion tokens, longest 8,192, 142 s: the all-reduce did not lower accuracy (193 before it). Thinking off: NA.

## 6. Real-text decode, sessions, images and needles

Temperature 0 unless stated. The real-text cells and the needle panel send the thinking-off request form; the server
observed thinking on in every reply (see the note above), so read them as decode at the served effort, not as thinking-off
figures.

**Real-text decode** (one conversation: a natural-text prompt, 512 tokens out, then a follow-up turn; median of 3
prompts per depth; 11e9 pin):

| prompt tokens | decode tok/s | TTFT s | prefill tok/s | follow-up TTFT s | follow-up cache reuse | ms/token | tokens/step |
|---|---|---|---|---|---|---|---|
| 32,047 | 240.6 | 8.25 | 3,885.1 | 0.30 | 99.3 % | 4.16 | 3.84 |
| 131,073 | 247.2 | 40.51 | 3,235.4 | 0.91 | 99.9 % | 4.05 | 4.19 |
| 258,104 | 207.9 | 100.16 | 2,576.9 | 1.75 | 99.9 % | 4.81 | 3.94 |

Decode cells: 512 tokens out; the model reasons first, so every send ends at the budget inside its reasoning, and these cells measure speed only. Retrieval is the needle panel below: 262K 12/12, 131K 5/5.

The decode rate depends on the text: the three prompts read 240.6, 200.2 and 254.4 tok/s at 32K, 166.5, 256.1 and 247.2
at 131K, and 158.3, 214.3 and 207.9 at 258K.

The same cells on the release build, with the shipped settings (PCIe all-reduce on, long-prefill threshold 512, chunk 2,048, shipped 16e9 pin):

| prompt tokens | decode tok/s | TTFT s | prefill tok/s | follow-up TTFT s | follow-up cache reuse | ms/token | tokens/step |
|---|---|---|---|---|---|---|---|
| 32,047 | 273.8 | 4.41 | 7,269.0 | 0.28 | 99.3 % | 3.65 | 3.84 |
| 131,073 | 286.3 | 26.00 | 5,040.9 | 0.90 | 99.9 % | 3.49 | 4.26 |
| 258,104 | 234.3 | 71.63 | 3,603.5 | 1.74 | 99.9 % | 4.27 | 3.98 |

Decode cells: 512 tokens out; the model reasons first, so every send ends at the budget inside its reasoning, and these cells measure speed only. Retrieval is the needle panel below: 262K 12/12, 131K 5/5.

The three prompts read 273.8, 250.5 and 290.0 tok/s at 32K, 196.6, 294.3 and 286.3 at 131K, and 173.4, 279.9 and 234.3 at 258K; reasoning was observed on in 18 of 18 replies.

**Sessions held at once.** 11e9 run (pool 1,889,215 tokens): three 262K sessions held at
once, 3/3 needles found, re-sent prompts 99.91 % served from the prefix cache, 304 s at 2,584 tok/s aggregate prefill;
six 131K sessions held, 6/6 found, 99.81–99.82 % cached, 241 s at 3,245 tok/s. At the shipped 16e9 pin the engine read
back a pool of **2,747,953 tokens**, and the same two plans held again: 3/3 and 99.91 % cached in 302 s (2,596 tok/s), 6/6
and 99.81–99.82 % cached in 240 s (3,261 tok/s). Both plans need 786,432 tokens and fitted at both pins. The release build's boots with the shipped settings read back the same pool (2,747,953 tokens). In whole requests
the shipped pool holds 20 of 131,072 tokens, 10 of 262,144 and 2 of 1,048,576 (the opt-in context, section 8).

**Images** (a 4096 × 2048 PNG, 8.4 MP, two solid halves; the model names both colours, graded on its answer; 5,367 prompt
tokens; 11e9 pin): one 8 MP image 1/1, two 8 MP requests at once 2/2. Lowest free room counted as total minus used,
sampled every 100 ms on all four cards over the image rows: 6,110 MiB on every card, against the 524 MiB floor: pass. Four images in one prompt were NA on the card's first two runs, whose tree served one image per prompt (`--limit-mm-per-prompt image:1`; the server refused the request with that reason). The shipped row now serves up to four images per prompt, and the release build measured it with the PCIe all-reduce on: one 8 MP image, two at once and four 8 MP images in one prompt were all answered correctly, and the lowest room, total minus used, over the image windows was **1,062 MiB**, against the 524 MiB floor: pass. Images up to 8 MP (8,388,608 px) are served by default on this row.

**Needle panel** (one needle in the prompt with a 163-token image, greedy, fresh cache salt per request; 11e9 pin): 262K
12/12 found (258,620 prompt tokens, Wilson 95 % interval 75.7–100 %), 131K 5/5 (130,668 prompt tokens, 56.6–100 %). The
panel sends the thinking-off request form and the server observed thinking on in all 17 replies. On the release build (PCIe all-reduce on, long-prefill threshold 512, chunk 2,048): 262K 12/12 found (258,620 prompt tokens, Wilson 95 % interval 75.7–100 %) and 131K 5/5 (130,668 prompt tokens, 56.6–100 %). A 4,096-token chunk was tried and not shipped.

**Thinking on, one stream** (32K prompt, temperature 0.6, top_p 0.95, top_k 20, 1,024-token cap; 11e9 pin): 186.2 and 201.2 tok/s on two sends (11e9 pin) and 239.5 and 257.0 tok/s (release build, shipped settings); every send ran to the 1,024-token cap and was cut by it.

## 7. Memory

11e9 pin: the lowest room on any card over the image windows, judged as total minus used (the unit the floor is defined
in; `free` reads lower by the reserved gap), is 6,110 MiB, against the 524 MiB floor. At the shipped 16e9 pin a verify boot
read the peak-memory floor over an exact 262K prefill, two concurrent 8 MP images and eight 16K agents sampled at 100 ms
on all four cards: **1,586 MiB** at its lowest (the eight-agent phase), against the 524 MiB floor: pass. The shipped pin
therefore leaves about 1 GiB above the floor per card; raising it further, or the 1M opt-in at the shipped pin
(section 8), would spend that room. With the shipped PCIe all-reduce on, the lowest room over the release build's image windows is 1,062 MiB, against 524 MiB (section 6). Over the release build's ladder boot (warm-up, ladder, exact 262K and eight agents, the all-reduce on) the lowest memory.free on any card was 1,207 MiB. The memory.free reading is the lower-reading unit (it sits 451 MiB below total minus used on this host, the unit the floor is defined in), so the 524 MiB floor is cleared in either unit.

## 8. 1M context (opt-in)

The checkpoint's native context is 1,048,576 tokens. This row serves 262,144 by default, and 1M is an opt-in at a lower
KV pin: `MAXLEN=1048576 KV_BYTES=14950000000 merlin serve inkling2-mini --profile inkling2-mini-tp4-3090`. The reason is
memory: the 1M-sized draft RoPE table and 1M-sized block tables take 980 MiB more per card than the 262,144 setup at the
shipped pin, which would break the image floor, so the KV pin comes down to 14.95e9 B per card.

Measured on the same four-card layout with the PCIe all-reduce and a long-prefill threshold of 512 on, one fresh boot, at the shipped settings (chunk 2,048, four images per prompt, 1,048,576-token context, KV pin 14.95e9 B per card).

| figure | value |
|---|---|
| KV pin | 14,950,000,000 B per card |
| pool read back at boot | 2,823,073 tokens (2.69 requests of 1,048,576) |
| one 1M request: needle found, held resident | yes |
| cold TTFT, one request | 769 s |
| decode, one request | 63.2 tok/s |
| two 1M requests at once: both needles found, both resident | yes |
| re-sent 1M prompt: cached fraction / TTFT | 0.9998 / 6.3 s |
| fresh second 1M prompt: TTFT / decode | 788 s / 141.5 tok/s |
| lowest room on any card, total minus used | 1,276 MiB (cards 1 and 2, sampled every 100 ms over the one-image, four-image, one-1M and two-1M phases), against the 524 MiB floor: pass |
| one 8 MP image / four 8 MP images in one prompt | both answered correctly (the four-image prompt is 21,300 tokens) |

Two 1M requests fit; a third does not (the pool holds 2.69). Decode at 1M varies with the draft acceptance: 63.2 and 141.5 tok/s on two fresh 1M sends (no gain is claimed). The pool in tokens is larger at this lower 1M pin than at the served pin (2,823,073 against 2,747,953) because the engine counts per-request fixed overhead against the context length, which a 1M request amortises; the physical blocks are fewer.

## 9. Coverage of this card

| figure | status on 3.0.2.3 |
|---|---|
| Decode ladder thinking on, cold prefill 10K, 100K and 262K | Measured 2026-11-27 (11e9 pin, without the all-reduce and the threshold) and on the release build with the shipped settings (366.5 and 283.1 tok/s at 4K and 136K; prefill 7,673 and 5,426 tok/s at 10K and 100K) |
| Decode ladder thinking off | NA: Inkling 2 Mini always reasons; `reasoning_effort` 0.0 is the minimum |
| Exact 262K, thinking on | Measured 2026-11-27 (11e9 pin, without the all-reduce and the threshold) and on the release build (192.7 tok/s) |
| Exact 262K, thinking off | NA |
| 8 agents, thinking on | Measured 2026-11-27 (11e9 pin, without the all-reduce and the threshold) and on the release build (1,153 tok/s) |
| 8 agents, thinking off | NA |
| Real-text decode at 32K, 131K and 258K | Measured 2026-11-27 (11e9 pin, without the all-reduce and the threshold) and on the release build (273.8, 286.3 and 234.3 tok/s) |
| Sessions held at once, fits | Measured 2026-11-27 (both pins; shipped 16e9 pin: 3 × 262K and 6 × 131K held, pool 2,747,953) |
| 8 MP images, one and two at once | Measured 2026-11-27 (11e9 pin) and on the release build (floor 1,062 MiB) |
| Four images in one prompt | Measured on the release build (answered correctly, floor 1,062 MiB); NA on the first two runs' tree (one image per prompt) |
| Image needle panel | Measured 2026-11-27 (11e9 pin) and on the release build (262K 12/12, 131K 5/5) |
| GSM8K-200, thinking on | Measured 2026-11-27 (193/200 at the 11e9 pin) and on the release build (194/200) |
| GSM8K-200, thinking off | NA: Inkling 2 Mini always reasons |
| Peak-memory floor at the shipped pin | Measured 2026-11-27 (1,586 MiB, bar 524) |
| 1M context (opt-in, lower pin) | Measured 2026-11-28 (section 8): two 1M requests, at the shipped settings |
| PCIe all-reduce as a shipped default | On by default on this row (with the 512-token long-prefill threshold; the chunk stays 2,048). The quality panel passed: GSM8K-200 194/200 (193 without it), needles all found (262K 12/12, 131K 5/5), images correct, floor 1,062 MiB. `MERLIN_INKLING2_PCIE_IPC_AR=0` opts out. TP4 output is not bit-identical to NCCL (the reduction order differs). Speed against NCCL in the A/B: decode +10 % at 4K and +20 % at 32K, eight-agent aggregate +90 %. |
| Host-expert Inkling rows | Not measured; no claim |

Other CPU load on the host: not recorded on these rows.
