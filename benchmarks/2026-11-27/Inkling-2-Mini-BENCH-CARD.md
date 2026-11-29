# Inkling 2 Mini, one RTX 3090 — Merlin 3.0.2.3 bench card, 2026-11-27

> **Provenance.** Maintainer measurements on the reference host: one RTX 3090 (card 0) at 220 W with Zagitta's gpu-unlock, PCIe Gen4, driver 610.43.02. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.2.3 on vLLM 0.33.0 (release wheel `0.33.0+merlin3.0.2.3.9c24ea31fe`), measured on 2026-11-27 (UTC) on a tree that carries this release's engine code; the only later changes are to comments, docstrings, log strings and profile notes. No CUDA, C++ or Rust file differs.
> Served by `merlin serve` with the shipped defaults, one fresh boot per section group (ladder, sessions and images, the remaining rows). Measured 2026-11-27 (UTC). Decode comparisons use medians; cold prefill is one request per depth.
> Model: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), pinned commit `ed40e7da625f594fc9c4990f5f66be24873c22d7`; Apache-2.0 with the upstream Model Acceptable Use Policy, see the [model README](../../models/inkling2-mini/README.md).
> Layout: `inkling2-mini-tp1-spec-3090` as shipped (`merlin serve inkling2-mini --profile inkling2-mini-tp1-spec-3090`): one card, DSpark speculative decoding K=7, FP8 E4M3 KV, BF16 activations, the vision tower resident, `max_num_seqs` 1, no KV override. The context is fitted from the engine: 138,880 tokens per request, KV pool 138,982 tokens (the KV pin is the 8 MP guard budget, 3,193,176,064 B). **There is no 262K row on one card**: the pool does not hold 262,144 tokens. Served default thinking effort `medium`; boot 301 s on the first boot of the ladder run, 65–66 s on the later boots.
> Runs: the ladder, a first pass of the real-text cells and the 131K image needle panel on one run; sessions, images, GSM8K-200 and the thinking-on rows on a second; the published 32K and 131K real-text cells on a third.

## Thinking off is not available on this model

Inkling 2 Mini always reasons. Every request that asked for thinking off, in the seven request forms a separate probe
tried (reasoning effort none, minimal and low, thinking switched off through the template switch, both together, and two
further variants; all seven came back reasoned) and in every ladder, real-text and needle request, was observed on by
the server (reasoning in 12 of 12 cell replies and 5 of 5 needle replies), and each thinking-off ladder send carried
500–860 reasoning tokens before its content. `reasoning_effort` 0.0 is the minimum. **Every thinking-off row on this
card is NA**; the thinking-off GSM8K-200 is NA too. Every figure below is at the served default effort `medium`.

## 1. Single-stream decode ladder

Frozen ladder driver: T=0, a needle prompt at depth, every send a cold prefill, ≤ 256 tokens; 3 sends per cell, each
cell the median of the valid sends. tok/s = tokens after the first streamed event / time from the first to the last event.
With speculative decoding, read the median event interval (ITL) together with tokens per event. The deepest prompt is the
deepest the one-card context holds.

| prompt tokens | thinking | 3.0.2.3 tok/s | ITL ms | tokens/event | TTFT s | valid |
|---|---|---|---|---|---|---|
| 4,163 | on | 198.0 | 24.31 | 4.73 | 1.49 | 3/3 |
| 136,515 | on | 144.1 | 30.93 | 4.31 | 81.72 | 3/3 |
| 4,220 | off | NA | NA | NA | NA | NA |
| 136,572 | off | NA | NA | NA | NA | NA |

NA: Inkling 2 Mini always reasons; `reasoning_effort` 0.0 is the minimum. Sends, tok/s: 4,163 on 198.0, 191.2, 206.2;
136,515 on 139.0, 145.8, 144.1.

![Inkling 2 Mini · Merlin 3.0.2.3 over context depth, one RTX 3090: cold prefill, single-stream decode and decode step time](../../models/inkling2-mini/benchmarks/merlin-3.0.2.3/inkling2-mini-merlin-3.0.2.3-ctx-pp-tg-itl.png)

## 2. Exact 262K

Not on this card. The one-card pool is 138,982 tokens and the engine fits the context to 138,880 tokens per request, so
no 261,888-token prompt can run; no 262K claim is made for this row.

## 3. Cold prefill

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,565 | 2,866 tok/s | 3.69 |
| 106,617 | 1,877 tok/s | 56.79 |

One cold send per depth (8 tokens out). There is no 262K prefill row.

## 4. Agents at once

Not applicable: the row serves one request at a time (`max_num_seqs` 1), so there is no 8-agent row.

## 5. GSM8K-200

The 3.0.1 card's set and method (200 problems, 5-shot, temperature 0). Thinking on at the served effort `medium`, 8,192-token cap: **193/200**, 2 cut at the cap and 2 replies with no answer extracted; mean 596.5 completion tokens, one request at a time (861 s). Thinking off: NA.

## 6. Real-text decode, sessions, images and needles

Temperature 0 unless stated. The real-text cells and the needle panel send the thinking-off request form; the server
observed thinking on in every reply (see the note above), so read them as decode at the served effort, not as thinking-off
figures.

**Real-text decode** (one conversation: a natural-text prompt, 512 tokens out, then a follow-up turn; median of 3
prompts per depth; both depths from a rerun of the cells on a fresh boot, because the first pass flagged the 131K cell
as noisy, a coefficient of variation of 17 % over its 3 prompts; the rerun flags the same cell the same way):

| prompt tokens | decode tok/s | TTFT s | prefill tok/s | follow-up TTFT s | follow-up cache reuse | ms/token | tokens/step |
|---|---|---|---|---|---|---|---|
| 32,036 | 152.8 | 12.76 | 2,508.1 | 0.21 | 99.3 % | 6.54 | 3.96 |
| 130,890 | 138.0 | 79.47 | 1,649.4 | 0.62 | 99.9 % | 7.25 | 4.20 |

Decode cells: 512 tokens out; the model reasons first, so every send ends at the budget inside its reasoning, and these cells measure speed only. Retrieval is the image needle panel below: 131K 5/5 (no 262K panel on one card).

The decode rate depends on the text: the three prompts at 131K read 100.3, 142.3 and 138.0 tok/s (the median is 138.0),
and the three at 32K read 165.5, 129.0 and 152.8. Two other boots read 153.4 and 137.3 tok/s (an earlier run of the sessions rows) and
153.6 and 137.1 tok/s (an earlier run of the card-gap rows) at the two depths.

**Sessions held at once** (KV pool 138,982 tokens): one 131K session held, its needle found (1/1), the re-sent prompt
served 99.82 % from the prefix cache. Two or more 131K sessions do not fit this pool.

**Images** (a 4096 × 2048 PNG, 8.4 MP, two solid halves; the model names both colours, graded on its answer; 5,367 prompt
tokens): one 8 MP image 1/1, two 8 MP requests at once 2/2. Lowest free room counted as total minus used, sampled every
100 ms on the card over the image rows: 762 MiB, against the 524 MiB floor: pass. Images up to 8 MP (8,388,608 px) are
served by default on this row.

**Image needle panel** (one needle in the prompt with an image, greedy, fresh cache salt per request): 5/5 at 131K
(130,648 prompt tokens). The prompt length was computed by formula: the server's tokenizer count does not expand the image
part, so the length and position of the needle at 131K were not validated on the real multimodal message. No 262K panel.

**Thinking on, one stream** (32K prompt, temperature 0.6, top_p 0.95, top_k 20, 1,024-token cap): 158.2 and 138.8 tok/s
on two sends; both reasoned for the full cap (1,022 reasoning tokens) and were cut by it.

## 7. Memory

Lowest free memory on the card across the ladder run (nvidia-smi / NVML `free`, boot phases included): 1,169 MiB, in the
ladder window; 1,362 MiB after warm-up at boot. Row verdict: fits. The 8 MP image floor (total minus used) is in
section 5.

## 8. Coverage of this card

| figure | status on 3.0.2.3 |
|---|---|
| Decode ladder thinking on, cold prefill 10K and 106K | Measured 2026-11-27 |
| Decode ladder thinking off | NA: Inkling 2 Mini always reasons; `reasoning_effort` 0.0 is the minimum |
| Exact 262K, 262K prefill, 262K needle panel | Not applicable: the one-card pool is 138,982 tokens (no 262K on one card) |
| 8 agents | Not applicable: `max_num_seqs` 1 |
| Real-text decode at 32K and 131K | Measured 2026-11-27 (rerun of both cells; the request asks for thinking off, the model reasons) |
| 1 × 131K session, 8 MP images, 131K image needle panel | Measured 2026-11-27 (the needle length is formula-only) |
| GSM8K-200, thinking on | Measured 2026-11-27 (193/200) |
| GSM8K-200, thinking off | NA: Inkling 2 Mini always reasons |
| Four-card and host-expert Inkling rows | Not measured; no claim |
| 1M context | Not run |

Other CPU load on the host: not recorded on these rows.
