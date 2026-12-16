# Qwen4-35B-A3B on Merlin

Qwen's 35B mixture-of-experts model (`Qwen/Qwen4-35B-A3B`, Apache-2.0), quantised to INT4 experts, served on two or four RTX 3090s
with the DFlash2 drafter, a native 1M-token context and 8 MP images.

- **Hardware:** 2× or 4× RTX 3090 with P2P (`nvidia-smi topo -p2p r` must show `OK`). Only the two quad no-P2P rows run without it (`fn-qwen4-35b-quad-3090-nop2p` at 24 seats, `-nop2p-pp4` at 32); two cards without P2P have no profile. On the 24-seat row `--swarm` runs with DFlash2 as tested (its DFlash2 swarm pin was checked on 2026-12-15 on the release build without P2P: 32 seats, 8 MP image floor 2,506 MiB against the 524 MiB bar, 32 of 32 streams decoded) and `--kv-ram-cache` runs with DFlash2 too; the PP4 row has no swarm cap, so `--swarm` is refused there under either drafter, and it refuses `--kv-ram-cache` under DFlash2. Other cards: [hardware matrix](hardware-matrix.md).
- **2× RTX 3090 (Merlin 3.0.3.0, default rotated pack):** DFlash2 271.3 tok/s one stream at a 4K prompt and 1,060.4 tok/s at 8 streams (4K prompts); with `--spec mtp` 215.7 and 682.2. KV pool at the shipped pins 1,477,361 tokens (DFlash2) and 1,436,351 (MTP). First-token times and the previous-pack comparison: [bench card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md).
- **4× RTX 3090 (Merlin 3.0.3.0, default rotated pack):** DFlash2 284.2 tok/s one stream at a 4K prompt, 1,192.4 tok/s at 8 streams and 1,481.2 tok/s with 24 requests at once; with `--spec mtp` 227.1 and 726.5. KV pool at the shipped pins 4,644,803 tokens (DFlash2) and 4,510,855 (MTP).
- Figures are medians of repeated requests on the release build at the shipped defaults (24 seats, whole-block KV pins); one-stream figures move several percent from run to run. The 3.0.2.5 card on the same layouts read 275 / 281 tok/s one stream and 1,097 / 1,182 at 8 streams (2× / 4×). Full table: [changelog](../CHANGELOG.md#3030-release-bench).
- **Abliterated:** `qwen4-35b-a3b-abliterated` (huihui-ai's model on the same rotated recipe) mirrors this lane by identity ([page](../../models/qwen4-35b-a3b-abliterated/README.md)); on 2× RTX 3090 with DFlash2: 274.2 tok/s one stream and 941.1 at 8 streams (the default pack's own figures are on its card); a same-day ABBA A/B against the default pack, run back to back on the same cards, reads -3.7 % and -4.6 %.
- **Links:** [pack](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) · [abliterated pack](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin) · [bench card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md) · [abliterated bench card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-abliterated-BENCH-CARD.md) · [options](qwen4-options.md) · [hardware matrix](hardware-matrix.md)

## Install

```bash
./setup.sh --model qwen4-35b-a3b        # installs, downloads, verifies, serves
```

Step by step:

```bash
venv/bin/merlin pull qwen4-35b-a3b --models-dir "$HOME/models/qwen4-35b-a3b"
venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b"
```

`merlin pull` downloads, verifies and stamps the pack; for other copies run `venv/bin/merlin verify <dir> --checkpoint qwen4-35b-a3b`.
Options and errors: [how to serve](../how-to-serve.md).

## The pack

The default pack is Merlin's own (original) rotated-GPTQ W4A16 recipe, built on published methods (GPTQ, YAQA, and the QuaRot and SpinQuant Hadamard rotation): routed experts INT4 (uint4b8, group size 128, symmetric, static groups), solved by sequential GPTQ with a YAQA-Lite curvature, after an expert-internal Hadamard rotation (a 2048-wide block on the gate/up input, a 128-wide block on the SwiGLU output, serving up to TP 4). Attention, GDN, the shared expert, `lm_head`, the MTP head (Qwen's 2026-12-07 head) and the vision tower stay BF16; KV is FP8 with the pack's own scales.

- **The engine serves the rotation itself.** The pack's `config.json` carries a `quantization_config.merlin_moe_rotation` record. `merlin serve` refuses a pack it cannot serve (exit 78: tensor parallel above the record's `tp_max` of 4, or an unsupported record), and the engine refuses to start if any routed-expert layer is not rotated. The rotation runs on the Marlin MoE path in FP32 (`MERLIN_MOE_ROT_BACKEND=auto`).
- **Quality** against the previous pack, long-context KLD against the BF16 model: x0.83 at 32K tokens (0.27104 to 0.22559) and x0.86 at 131K (0.17253 to 0.14837), top-1 agreement 85.00 % to 86.78 % at 32K and 87.09 % to 88.46 % at 131K; the 131K, 262K and 1M needles pass 6 of 6 on 2× and 4× with the FP8 PLE table (the quad BF16-PLE build misses one of six at 1M). On the build set (164 rows, 64,947 answer positions) KLD 0.0462 and top-1 95.01 % against 0.0488 and 94.63 % for plain GPTQ.
- **Speed** against the previous pack, same tree, paired ABBA A/B ([card section 10](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md#10-pooled-ab-against-the-previous-pack)): 2× DFlash2 one stream +0.66 % over 150 prompts (95 % lower bound -1.51 %), 8 streams +3.1 % pooled and +3.7 % as the median of boot medians over 64 prompts; `--spec mtp` one stream -0.64 % (lower bound -2.25 %), at a level step time (-0.07 %). Single cells are medians of a few prompts and move several percent with the text (per prompt at 4K -12.3 % to +29.6 % over 6 prompts), so parity rests on the pooled A/B.
- **Previous pack:** `837652da19ca08c076e4a3e83402cffa3fbc29ff` (2026-12-04, the 12-04 MTP head) stays on the Hub as a revision of `main` for rollback.
- **Upgrading from 3.0.2.5:** `merlin pull qwen4-35b-a3b` on the old folder fetches only the 45 changed files (23.1 GiB) and moves the stale ones aside; see [Upgrading Qwen4-35B-A3B from 3.0.2.5](../SETUP.md#upgrading-qwen4-35b-a3b-from-3025).

The abliterated lane has its own pack ([page](../../models/qwen4-35b-a3b-abliterated/README.md)), built the same way, with the same two PLE builds and the same sizes as below.

| Variant | Download | Host RAM used | Select |
|---|---|---|---|
| FP8 PLE table (default) | 42.3 GiB, branch `main` | about 20 GiB | nothing |
| BF16 PLE table | 61.4 GiB, branch `ple-bf16` | about 39 GiB | `--ple bf16` (pull), `PLE_TABLE=bf16` (serve) |

Setup asks for 69 GiB (FP8) or about 88 GiB (BF16) of free host RAM; the abliterated lane's FP8 pack is also 42.3 GiB. Sizes are the checksum list's payload.

The BF16 PLE build is the same rotated pack with the BF16 PLE table in place of the FP8 table, on both lanes (their PLE tables are byte-identical). 2× RTX 3090, DFlash2, one boot, against the FP8-PLE pack in the same setup:

| lane | one stream 4K | 8 streams | GSM8K-300 |
|---|---|---|---|
| Qwen4-35B-A3B, BF16 / FP8 PLE | 252.3 / 277.7 | 1,016.9 / 986.1 | 293 / 295 |
| abliterated, BF16 / FP8 PLE | 256.5 / 274.2 | 940.5 / 941.1 | 294 / 294 |

On 4×, Qwen4-35B-A3B BF16 PLE reads 252.8 at 4K, 303.0 at 32K and 1,176.8 at 8 streams. It is less tested than the default build (one boot per cell). Cards: [Qwen4-35B-A3B](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md#11-the-bf16-ple-build), [abliterated](../../benchmarks/2026-12-14/Qwen4-35B-A3B-abliterated-BENCH-CARD.md#8-the-bf16-ple-build).

## Profiles

| Profile | GPUs | Layout | Status |
|---|---|---|---|
| `fn-qwen4-35b-2x3090` | 2× RTX 3090, P2P | TP2, 24 concurrent requests, DFlash2 | 🟢 tested at 24 seats (boot fit, free-memory floor, a 262K request, 24 concurrent requests; DFlash2 and MTP) |
| `fn-qwen4-35b-quad-3090` | 4× RTX 3090, P2P | TP2×PP2, 24 concurrent requests, DFlash2 | 🟢 tested at 24 seats, same checks; 24 concurrent 4K requests decoded 1,481 tok/s in total (DFlash2) |
| `fn-qwen4-35b-quad-3090-tp4` | 4× RTX 3090, P2P | TP4, DFlash2 or MTP, 24 concurrent requests, opt-in (`--tp 4`) | 🟢 tested at 24 seats, same checks |

- KV pins at 24 seats (bytes per card, whole KV blocks; checked on the reference 4x RTX 3090 host on 2026-12-13, and the 2× DFlash2 and 2× MTP pins again on the release tree on 2026-12-14; the pool is what the engine reports at boot): quad DFlash2 15,061,745,664 (pool 4,644,803 tokens), quad MTP 16,151,740,416 (4,510,855), 2× DFlash2 8,965,324,800 (1,477,361), 2× MTP 9,446,621,184 (1,436,351), TP4 DFlash2 14,745,600,000 (625 blocks, pool 2,432,384), TP4 MTP 15,389,687,808 (2,342,479). The TP4 DFlash2 pin was checked on the release build on 2026-12-15 (boot fit, image free-memory floor 610 MiB, one, eight and 24 concurrent streams and GSM8K-100 98 of 100), and the TP4 MTP pin held at 538 MiB. `--swarm` (32 seats) on the 2× row uses the 2× DFlash2 pin and a pool of 1,482,874 tokens. `--swarm` (32 seats) on the quad uses its own DFlash2 swarm pin, 14,118,027,264 (1,122 blocks, pool 4,386,021 tokens), checked at 32 seats on 2026-12-14 on the rotated pack and the abliterated pack (32 of 32 concurrent requests served; image free-memory floors of 2,276 and 2,280 MiB against the 524 MiB bar). The 32-seat MTP tier is untested and keeps its earlier pins: quad 15,146,680,320 (1,070 blocks, pool 4,229,916 tokens) and 2× 8,304,721,920 (320 blocks, pool 1,262,248). The two quad no-P2P rows are different layouts. The TP2×PP2 row (`-nop2p`, 24 seats) keeps its earlier pins on purpose (DFlash2 14,256,439,296, pool 4,396,251; MTP 15,217,459,200, the earlier pin rounded down to whole blocks); its DFlash2 swarm (pin 14,118,027,264) was checked on the release build without P2P on 2026-12-15 (32 seats, 8 MP image floor 2,506 MiB against the 524 MiB bar, 32 of 32 streams decoded), and `--spec mtp --swarm` is accepted there (untested). The TP1×PP4 row (`-nop2p-pp4`, 32 seats) has its own pins (DFlash2 14,029,946,880, pool 2,575,179; MTP 15,348,006,912) and no swarm cap: it refuses `--swarm`.
- Every Qwen4 profile (these and the other sizes in the [hardware matrix](hardware-matrix.md)) serves DFlash2 by default with a 4,096-token prefill chunk (1,024 under `--swarm` and under `--spec mtp`; an exported `CHUNK` wins). The 2x, quad and TP4 3090 profiles are the tested ones, and the abliterated rows carry the same statuses; the others carry an untested DFlash2 geometry sized from them (pin, blocks and pool from the engine replay, not a boot). `--spec mtp` selects the MTP head on any of them.
- `merlin serve` picks the profile for your cards; `--profile <id>` names another; `merlin list qwen4-35b-a3b` shows all.
- Two RTX 3090s without P2P have no profile; no single 20 or 24 GB card fits.
- To preview a no-P2P row on a host with P2P on, set `P2P=off` (for example `P2P=off merlin serve qwen4-35b-a3b --profile fn-qwen4-35b-quad-3090-nop2p --dry-run`); otherwise the launcher refuses that row. `--tp 2` on a four-card host selects the quad TP2×PP2 row on all four cards; to serve on two cards, set `CUDA_VISIBLE_DEVICES` (for example `CUDA_VISIBLE_DEVICES=0,1`).
- The default for four RTX 3090 stays TP2×PP2; the TP4 profile is an opt-in single-stream layout. Reference-host run of 2026-12-11 (4× RTX 3090, DFlash2, at the earlier session cap, against TP2×PP2): one stream at 4K 287.6 tok/s on TP4 against 236.2 (+21.7 %); 32K +7.0 %; eight streams at 4K -0.6 %; GSM8K equal; a 262K request fits. The TP4 pool is smaller (2,432,384 against 4,644,803 tokens at the 24-seat pins), so keep the default for many long contexts.
- TP4 with expert parallelism has no row; passing `--enable-expert-parallel` at TP4 is refused. Tensor parallel above 4 is refused on every row, with or without expert parallelism: expert parallelism does not lift the TP4 ceiling (the 8-card rows ship as TP2 x PP4).

## Options

Every Qwen4 flag and environment variable, with defaults and measurements, is on the [options page](qwen4-options.md). The ones you will use:

- `--spec mtp`: the MTP head instead of DFlash2 (no drafter download); DFlash2 is the default on every Qwen4 profile.
- `SEQS` (concurrent requests): 24 on the 2x, quad, quad no-P2P and TP4 3090 rows, 32 on `-nop2p-pp4`; `CHUNK` 4,096 under DFlash2, 1,024 under `--swarm` or `--spec mtp`.
- `--swarm`: 32 concurrent requests on the 2×, quad P2P and quad no-P2P (24-seat) rows.
- `--kv-ram-cache SIZE` (experimental): at least 48g on 2×, 64g on 4× with DFlash2.
- `--ple-store disk` (experimental): PLE table on local NVMe, less host RAM.

The DFlash2 drafter is RadixArk's (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GB on the Hub, Apache-2.0); setup and `merlin pull` download it beside the checkpoint, and Merlin does not redistribute it.

## Reasoning effort

Levels: `xhigh`, `high` (default), `low`, `off`. Set `"reasoning_effort"` per request; `"reasoning_effort": "off"` turns thinking off.

## Tokenizer and image processor

Merlin never runs the repository's custom code: it uses the tokenizer-compat tokenizer and chat template shipped with the weights, and stock transformers image and video processors.

A plain `vllm serve <pack> --tensor-parallel-size 2` needs no Merlin flag: the engine logs one line and serves the pack's own `tokenizer-compat/` tokenizer. With no `--max-model-len`, a native 1M context that does not fit the KV memory is capped to the largest length that fits and a WARNING names the cap; `/v1/models` reports it. An explicit `--max-model-len` is never changed and still errors if it does not fit.

## Quality

GSM8K-100, greedy, Merlin 3.0.3.0: 98 and 97 on 2× RTX 3090, 98 on 4×; GSM8K-300: 295 of 300 on 2× ([bench card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md#5-quality)).

## Known limits

- DFlash2, suffix lookup and the 4,096 chunk can change greedy tokens.
- Chat requests without tools keep tool-call markup as literal text; `stop_token_ids` takes at most 128 ids per request (vLLM 0.35).
- Without `merlin pull qwen4-35b-a3b` the drafter is missing and the DFlash2 profiles refuse to start.
- The 24-seat caps were checked on the 2x, quad and TP4 rows and the 32-seat `--swarm` cap (DFlash2) on the 2x (2026-12-13), quad (2026-12-14) and quad no-P2P (2026-12-15) rows. The 32-seat MTP tier is untested; the geometry of rows on hardware not run here are labelled untested.
- Refused with a message: tensor parallel above 4 (the 8-card TP2 x PP4 rows ship, untested), above 2 with expert parallelism, and two cards without P2P (no profile).
- Abliterated on 2 x RTX 3090, 1M needle: 5 of 6 with the default FP8 PLE table (one prompt is answered with a tool call, deterministically), 6 of 6 with `--ple bf16`.
- Switches not part of a release gate: `MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK` (slower on RTX 3090), `MERLIN_QWEN4_DFLASH_ADAPTIVE_W` (refused above `CHUNK=2048`), `MERLIN_QWEN4_SPARSE_VERIFY_LOGITS`.

## Licence

Base model [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) is Apache-2.0; the pack is a quantised derivative under the same licence (texts in [`models/qwen4-35b-a3b/licenses/`](../../models/qwen4-35b-a3b/licenses/)).
