# Hy4 Flash — Merlin 3.0.2.3 bench card, 2026-11-27

> **Provenance.** Maintainer measurements on the reference host: 4 x RTX 3090 at 220 W with P2P enabled (aikitoria's open-gpu-kernel-modules P2P driver) and Zagitta's gpu-unlock, PCIe Gen4, no NVLink, driver 610.43.02. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.2.3 on vLLM 0.33.0 (release wheel `0.33.0+merlin3.0.2.3.9c24ea31fe`), measured on 2026-11-27 (UTC) on a tree that carries this release's engine code; the later non-comment engine changes are to the Inkling 2 Mini lane, to the Flash-Next launcher's handling of `--spec` other than `mtp`, and, for Hy4 Flash, the router/down overlap fix (opt-in, not on by default), the logging of its stand-down, and decode switches on the eight-card and 48 GB Ada rows, which this card did not run. None of them changes what the measured four-card row serves. No CUDA, C++ or Rust file differs.
> Served by `./setup.sh --model hy4flash` (the launcher `tools/merlin/launch.py --profile hy4flash-quad-3090`; `merlin serve` does not list this lane) with the shipped defaults, a fresh boot per section group (four boots). Measured 2026-11-27 (UTC). Decode comparisons use medians; cold prefill is one request per depth and each 8-agent figure is one overlap run.
> Checkpoint: [halt95/Hy4-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin). This is the first bench card of the lane; the 3.0.2.2 column is the Hy4 Flash table in the [3.0.2.2 changelog](../../docs/CHANGELOG.md#measured-on-merlin-3022), measured with its own driver (not the frozen ladder), so it is a reference and not a like-for-like comparison (section 1).
> Layout: `hy4flash-quad-3090` (`tools/merlin/launch.py`; TP2 × PP2 × DCP2, DFly2 K=3, FP8 KV `fp8_ds_mla`, sixteen decode switches of this release on by default (the eight in the changelog Highlights plus eight more listed under Engine); text only, vision off); served default thinking effort `high`; boot 401–497 s over the four boots; KV pool 609,398 tokens on every boot (2.32× at 262K); max_num_seqs 8. The router/down overlap is opt-in and not part of the layout: the boots of this card had `MERLIN_HY4_ROUTER_DOWN_OVERLAP=1` set, but it stood down silently on every layer because the BF16 GEMM wrapper was installed first (a bug fixed later in 3.0.2.3), so the figures on this card were measured without the overlap, which is the behaviour the row ships.
> Runs: the ladder, cold prefill, exact 262K and the thinking-on 8-agent row on one boot; the sessions, and the real-text cells with GSM8K-200, each on their own boot; the thinking-off agents, the needle panel and the thinking-on rows on a later boot of the same build.

## 1. Single-stream decode ladder

Frozen ladder driver: T=0, a needle prompt at depth, every send a cold prefill, ≤ 256 tokens with thinking on and the
no-think answer-plus-summary task with thinking off (natural stop, ≤ 1,024 tokens); 3 sends per cell, each cell the
median of the valid sends. tok/s = tokens after the first streamed event / time from the first to the last event. With
speculative decoding, read the median event interval (ITL) together with tokens per event. Thinking on is the served
default effort (`high`; no override is sent).

| prompt tokens | thinking | 3.0.2.3 tok/s | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|
| 3,839 | on | 111.9 | 27.01 | 3.02 | 2.32 | 3/3 |
| 130,175 | on | 102.7 | 28.45 | 2.84 | 75.52 | 3/3 |
| 3,897 | off | 77.7 | 26.68 | 2.08 | 2.40 | 3/3 |
| 130,233 | off | 78.5 | 28.08 | 2.20 | 76.33 | 3/3 |

Sends, tok/s: 3,839 on 111.9, 110.4, 112.6; 130,175 on 104.4, 99.1, 102.7; 3,897 off 77.7, 73.8, 78.0; 130,233 off 78.5,
77.7, 78.8.

![Hy4 Flash · Merlin 3.0.2.3 over context depth, 4 × 24 GB: cold prefill, single-stream decode and decode step time](hy4flash-merlin-3.0.2.3-ctx-pp-tg-itl.png)

3.0.2.2 reference (changelog table; its own driver, thinking on at effort high, median of 3 sends): 75.7 tok/s at 4K (K=3),
67.1 at a 130,816-token prompt (K=5) and 89.3 at exact 262K (K=5). The figures differ in driver, prompt text and, at 128K
and 262K, in the K of the speculative draft, and no run was made here that separates the causes; the release changelog
lists the Hy4 Flash decode changes that landed after 3.0.2.2.

## 2. Exact 262K

Exactly 261,888 prompt tokens with a 128-token output cap, both thinking modes, one stream, 3 sends with one cache salt
(send 1 cold); each send uses a different prompt text. Decode, ITL and tokens per event are the median of the 3 sends;
TTFT is send 1's. The sends column gives the range of the three sends. With speculative decoding the number of tokens
produced per decode step depends on the text being generated, so over 128 tokens the rate varies from send to send.

| prompt tokens | thinking | 3.0.2.3 tok/s (median) | 3.0.2.3 sends, tok/s | ITL ms | tokens/event | cold TTFT s |
|---|---|---|---|---|---|---|
| 261,888 | on | 108.8 | 106.7–112.4 | 29.65 | 3.12 | 177.1 |
| 261,888 | off | 79.3 | 75.8–86.2 | 29.19 | 2.29 | 175.4 |

Thinking on: send 3 reused 141,824 tokens; thinking off: send 3 reused 141,824 tokens.

3.0.2.2 reference: 89.3 tok/s (K=5, sends 77.6–89.7), cold TTFT 189.3 s.

## 3. Cold prefill

| prompt tokens | prefill | 3.0.2.2 prefill | TTFT s |
|---|---|---|---|
| 9,948 | 1,816 tok/s | 1,672 tok/s (10,240 tokens) | 5.48 |
| 101,634 | 1,749 tok/s | 1,608 tok/s (102,400 tokens) | 58.10 |
| 261,888 | 1,478 tok/s | 1,384 tok/s (K=5 boot) | 177.1 |

One cold send per depth (8 tokens out at 10K and 100K). The 262K row is the cold thinking-on send of table 2: prompt
tokens / time to first token.

## 4. Agents at once

Eight 16K conversations, then eight simultaneous 512-token follow-ups, temperature 0. Thinking on is the served default
effort `high` (no override is sent). A 512-token follow-up may end inside the reasoning, and reasoning tokens count, so
these totals measure decoded tokens, not finished answers. Total tok/s = tokens decoded while all eight stream / that
overlap window. Each row is one run of 8.

| layout | thinking | 3.0.2.3 total tok/s | overlap window s |
|---|---|---|---|
| Four cards | on | 254 | 15.13 |

8/8 replies finished. The same row with thinking off, at 2, 4 and 8 agents (distinct 16K prompts, cold prefill at once,
then the simultaneous 512-token follow-ups):

| agents | total tok/s | overlap window s | cold makespan s |
|---|---|---|---|
| 2 | 127.9 | 7.6 | 18.6 |
| 4 | 189.2 | 9.9 | 36.0 |
| 8 | 247.5 | 15.0 | 71.6 |

## 5. GSM8K-200

The 3.0.1 card's set and method (200 problems, 5-shot, temperature 0, 512 tokens). Thinking off: **197/200** (98.5 %, 95 % interval 95.7–99.5 %), 200 of 200 completed, none cut. Thinking on: not run.

## 6. Real-text decode, sessions and needles

Thinking off, temperature 0 unless stated.

**Real-text decode** (one conversation: a natural-text prompt, 512 tokens out, then a follow-up turn; median of 3 prompts
per depth):

| prompt tokens | decode tok/s | TTFT s | prefill tok/s | follow-up TTFT s | follow-up cache reuse | ms/token | tokens/step | needle |
|---|---|---|---|---|---|---|---|---|
| 31,994 | 86.2 | 17.67 | 1,810.2 | 1.39 | 96.0 % | 11.61 | 2.42 | 3/3 |
| 131,126 | 83.1 | 80.04 | 1,638.2 | 1.94 | 99.1 % | 12.03 | 2.38 | 3/3 |
| 258,126 | 80.1 | 179.36 | 1,439.1 | 2.75 | 99.5 % | 12.49 | 2.39 | 3/3 |

A second boot (the sessions run) read 86.5, 83.4 and 80.4 tok/s on the same three depths.

**Sessions held at once** (KV pool 609,398 tokens; N needle prompts sent at once, then re-sent one by one; every prompt
still served from the prefix cache means the pool held all N):

| sessions | needles found | re-sent prompts served from cache (lowest) | all held at once |
|---|---|---|---|
| 2 × 262K | 2/2 | 99.61 % | yes |
| 4 × 131K | 4/4 | 99.22 % | yes |

**Needle panel** (text only: the row has no vision; single-occurrence needle, nonce once, greedy, fresh cache salt per
request): 12/12 at 262K (prompts of 258,608 tokens), 5/5 at 131K (130,655 tokens), every send completed and checked for
length and position.

**Thinking on at the served effort `high`** (one stream, 32K prompt, temperature 0.6, top_p 0.95, top_k 20, 1,024-token
cap): 76.1 and 79.3 tok/s on two sends; both replies reasoned (observed on by the server) and were cut by the cap.

## 7. Memory floor

Lowest free room per card counted as total minus used (the unit of the 524 MiB floor), sampled by nvidia-smi at 100 ms.
The row serves text only, so 524 MiB is the 8 MP image floor of the vision rows and is judged here over the post-capture
and the warm-up request windows only; the other windows are information.

| window | lowest total minus used, cards 0 / 1 / 2 / 3, MiB | status |
|---|---|---|
| after CUDA graph capture | 713 / 713 / 755 / 755 | pass (≥ 524) |
| warm-up request (8,255-token prompt) | 624 / 624 / 652 / 652 | pass (≥ 524) |
| boot warm-up phase | 529 / 529 / 501 / 501 | information |
| whole boot (lowest of its phases; cards 2 and 3 read it in the post-load phase) | 529 / 529 / 371 / 371 | information |
| 131K cold-prefill trough, ladder | 464 / 464 / 484 / 484 | information |
| 8 agents window | 588 / 588 / 592 / 592 | information |
| exact 262K window | 588 / 588 / 592 / 592 | information |

## 8. Coverage of this card

| figure | status on 3.0.2.3 |
|---|---|
| Decode ladder, exact 262K, cold prefill, 8 agents thinking on | Measured 2026-11-27 |
| 2 / 4 / 8 agents, thinking off | Measured 2026-11-27 |
| Real-text decode, sessions (2 × 262K, 4 × 131K), text needle panel, GSM8K-200 | Measured 2026-11-27 |
| GSM8K-200, thinking on | Not run |
| 8 MP images, image needle panel | Not applicable: the row is text only (vision off) |
| 1M context | Not run |
| 8-card row (`hy4flash-octo-3090`) | Untested on hardware; its pool is an estimate |
| Quality | No quality panel beyond GSM8K-200 |

Other CPU load on the host: not recorded on these rows.
