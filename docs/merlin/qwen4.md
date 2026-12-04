# Qwen4-35B-A3B on Merlin

**Status: the four-RTX-3090 row (`fn-qwen4-35b-quad-3090`) and the two-RTX-3090 row (`fn-qwen4-35b-2x3090`) are tested on the reference host (2026-12-04); every other row is untested. The four-RTX-3090 pool was read at boot (4,306,651 tokens at the 262K speed boot, 4,602,528 at the 1M quality boot; it varies by boot) and the two-RTX-3090 pool was read at boot in the 8 MP image run (1,564,859 tokens), one run each; every other pool is an estimate. Both tested rows need working P2P between the cards (`nvidia-smi topo -p2p r`): there is no two-RTX-3090 row without P2P, and four RTX 3090 without P2P use the untested `fn-qwen4-35b-quad-3090-nop2p` row.**
Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, Apache-2.0, pinned revision `c06f0c19d9`) came out on 2026-12-03. The engine side
(config classes, parsers, template, tokenizer and image-processor routes, launcher rows, checksum lists) is in 3.0.2.4. The
quantised pack is on Hugging Face as one repository, `halt95/Qwen4-35B-A3B-W4A16-Merlin` (the FP8 PLE pack on `main`, the BF16 PLE pack on the `ple-bf16` branch): setup and `merlin pull` download it at the pinned revision and verify it against the shipped checksum list. Nothing on this page is a measured
result unless it says so; the measured results are in the quality section and the table at the end, and in the [3.0.2.4 bench card](../../benchmarks/2026-12-04/Qwen4-35B-A3B-BENCH-CARD.md) (single runs).

## What the model is

- `Qwen4MoeForConditionalGeneration`, model type `qwen4_moe`: 40 layers, hidden size 2048, 256 experts with top-8 routing
  (expert size 512, plus a shared expert of 512), 16 query and 2 KV heads, head size 256.
- Linear attention (GDN) layers with an indexed full-attention layer every fourth layer (QSA indexer, head size 128), a PLE
  n-gram table on layer 2 (about 20B parameters), one MTP layer (about 2B), a vision tower, 1M-token native context. BF16
  weights are 113.6 GB.
- Merlin serves it with the same engine code path as Flash-Next (both are Qwen4Exp-architecture models, `vllm/models/qwen4_exp`), not the Qwen3.5 one. A dense `qwen4` variant exists in the same code
  (see `docs/merlin/qwen4exp-dense.md` and [the 27B day-one sequence](qwen4-27b-day-one.md)); this page covers the MoE
  checkpoint.

## The pack

The pack is quantised with the same Intel AutoRound recipe as our other packs: the **routed experts are INT4** (group size 128,
symmetric, AutoRound), and the GDN projections, attention, shared expert, `lm_head`, MTP head and vision tower stay **BF16**.
KV is FP8 (FP8 KV is always on, as on every lane). The weights that sit on the GPU come to about 23 GiB (11.7 GiB per card on two RTX 3090, measured at load); the embedding table
and the PLE table live in host RAM.

It ships two variants of the PLE n-gram table, like the Hy4 FP8 and BF16 Engram packs:

| Variant | PLE table | Host RAM for the table | How |
|---|---|---|---|
| **FP8 (default)** | FP8 | about 19 GiB for the table (about 20 GiB with the token embedding) | nothing to set; `models/qwen4-35b-a3b/checkpoint.sha256` |
| BF16 (opt-in) | BF16 | about 38 GiB for the table (about 39 GiB with the token embedding) | `PLE_TABLE=bf16` on `merlin serve`, `merlin verify --ple bf16`; `models/qwen4-35b-a3b/checkpoint-bf16ple.sha256` |

The table and the embeddings are host-resident in both variants. `--ple-store disk` (`PLE_STORE=disk`) is an experimental
option that reads the table from local NVMe instead of holding it in host RAM, for both variants: with the FP8 table on two
RTX 3090 it freed about 19 GiB of host RAM and the smoke passed. Single-stream decode at 4K read
177.9 tok/s with the table in RAM and 177.5 tok/s on disk (same tree, three runs each, within noise). Under load the page cache
can evict parts of the table, which costs decode speed; use local NVMe. The BF16 table on disk needs about 38 GiB of free page cache to
stay warm, and the launcher warns below that. The BF16 table on disk works (run on 2 x RTX 3090: smoke and a 260,000-token needle), but decode was about 11 % slower than with the table in RAM (155.1 against 173.9 tok/s, one stream, 4K) on a host whose page cache was busy with other model files, because the kernel kept evicting parts of the 38 GiB table; with the FP8 table on disk there is no measurable cost.
The launcher refuses a BF16 pack served without `PLE_TABLE=bf16` and the FP8 pack
served with it, and says which to change. The whole-server host RAM need has not been measured as a whole; the table and the token embedding together are about 20 GiB with the FP8 table and about 39 GiB with the BF16 table. Setup's host-RAM gate for one 2-card or 4-card server with the table in RAM and the KV host tier off is 69 GiB of available memory with the FP8 table and about 88 GiB with the BF16 table (the 69 GiB Flash-Next floor plus the 19 GiB the BF16 table adds); that is a setup threshold, separate from the table-plus-embedding figures above and from the unmeasured whole-server peak.

The checksum lists ship with the engine, and `qwen4-35b-a3b` is a normal choice for `./setup.sh --model qwen4-35b-a3b` and
`merlin pull qwen4-35b-a3b` (`--ple bf16` for the BF16 PLE pack). The pack is on Hugging Face as
one repository, `halt95/Qwen4-35B-A3B-W4A16-Merlin` (the FP8 PLE pack on `main`, 92 files and 42.28 GiB; the BF16 PLE pack on the `ple-bf16`
branch, 91 files and 61.36 GiB; laid out as the Hy4 Flash Engram packs are), and `release/download-sizes.json` pins each at its
commit, so setup and `merlin pull` download the pack for the chosen PLE table. Point `--models-dir` at a folder that holds a local copy instead: it is verified
against `checkpoint.sha256` (FP8 PLE) or `checkpoint-bf16ple.sha256` (BF16 PLE) and stamped, a folder holding the other
variant is refused with the flag that fits it, and `merlin serve qwen4-35b-a3b` with that folder serves it.

Check P2P first: both tested rows need it (`nvidia-smi topo -p2p r` shows `OK` between the cards). Two flows, both from the `merlin-v3.0.2.4` checkout:

```bash
# 1. combined: setup installs the engine, downloads, verifies and serves
./setup.sh --model qwen4-35b-a3b                  # --ple bf16 for the BF16 table (with its own --models-dir to keep both packs)

# 2. step by step, after installing the engine (Manual install under Quick start in the README)
venv/bin/merlin pull qwen4-35b-a3b --models-dir "$HOME/models/qwen4-35b-a3b"
venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b"        # picks the row from the cards

# the BF16 table: its own folder (--ple bf16 on pull and verify; serve takes PLE_TABLE, not --ple)
venv/bin/merlin pull qwen4-35b-a3b --ple bf16 --models-dir "$HOME/models/qwen4-35b-a3b-bf16"
PLE_TABLE=bf16 venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b-bf16"
```

`--ple bf16` also defaults to `~/models/qwen4-35b-a3b`, so give the BF16 pack its own `--models-dir` to keep both packs. `merlin pull` verifies the download and writes the verification stamp, so a pulled folder needs no further `merlin verify`. For a local copy of the pack that did not come from `merlin pull`, verify it once (a rehash; it also silences the "checkpoint shards are unverified" note that every serve prints until a stamp exists):

```bash
venv/bin/merlin verify "$HOME/models/qwen4-35b-a3b" --checkpoint qwen4-35b-a3b             # FP8 PLE list
venv/bin/merlin verify "$HOME/models/qwen4-35b-a3b-bf16" --checkpoint qwen4-35b-a3b --ple bf16  # BF16 PLE list
```

A local official Qwen 4 folder (the original BF16 checkpoint, which carries none of the pack's own files) also works as it is:
setup and `merlin pull` take it without a release checksum list, download and hash nothing, and `merlin serve` says it is unverified. That route is for tiny-model
and config checks; the BF16 checkpoint does not fit four 24 GB cards.

## Rows

There are 60 rows (`fn-qwen4-35b-*` in `tools/merlin/profiles/flash-next.json`): one per hardware class, plus every
supported GPU class (RTX 3080 20 GB / A4500, 3090 / A10 / A5000, A6000 / A40, 4000 Ada, 4090 / L4, 4080 32 GB, L40S / 6000 Ada,
A30, CMP 170HX, A100 40 / 80 GB) at 1, 2, 3, 4 and 8 cards wherever the engine replay fits the pack: three cards are PP3, eight
cards TP2xPP4+EP, two cards TP2 (or PP2 on the larger cards). They are sized for Qwen4's own shapes (40 layers, GDN, 2 KV heads, the FP8 PLE table
in host RAM) and re-pinned from the engine's own KV replay.

- **Four RTX 3090 (`fn-qwen4-35b-quad-3090`, TP2xPP2+EP):** the reference row. The KV pool varies by boot: 4,306,651 tokens at the 262K speed boot and 4,602,528 at the 1M quality boot (the 1M needle ran on that boot), one run each; a third boot, the FP8 KV scale calibration, read 5,477,511. The row serves a 1,048,576-token context with a default scheduler cap of 8 requests at once; by division the 4,306,651-token pool would hold about 16 x 262K or 4 x 1M (estimated KV fits, not both at once; every row's fits are separate in the same way, and the session counts were not run). `fn-qwen4-35b-quad-3090-seats16` is the named, untested opt-in row with a cap of 16 at 262K
  context. No-P2P (`-nop2p`, TP2xPP2, which auto-pick takes on four RTX 3090 without P2P, and `-nop2p-pp4`, TP1xPP4, by `--profile`), octo, 20, 24, 32 and 48 GB, A100 and the other sm_80 rows follow the Flash-Next
  classes; the [hardware matrix](hardware-matrix.md) lists every one with its layout, seats and pool.
- **Two cards:** `fn-qwen4-35b-2x3090` (also 2 x 20 GB, 2 x 24 GB and 2 x 32 GB, and 2 x 40 / 48 / 64 / 80 GB), TP2 or PP2. The two-RTX-3090 row needs P2P: there is no two-card RTX 3090 row without it (a two-card host without P2P is refused).
- **One card:** 32 GB, 40 GB, 48 GB (sm_86 and sm_89), 64 GB and 80 GB rows. **There is no one-card 20 or 24 GB row**: the
  GPU-resident weights are about 23 GiB, and the pool, the activation overhead and the free-memory floor do not fit beside
  them (a refusal test asserts it for the five 20 and 24 GB cells).
- **Three and eight cards:** a PP3 row (one card per stage) and a TP2xPP4+EP row for each class from 20 GB up.
- **Auto-pick:** it prefers a tested row, so a three-RTX-3090 host with P2P uses the tested two-card row and an eight-RTX-3090 host the
  tested four-card row (single-stream decode at 4K with MTP on: 192.6 tok/s on the four-card TP2xPP2 row, 178.3 on the two-card TP2 row; see the table below);
  pass `--profile` to use a PP3 or octo row.
- **Four cards:** the tested row is TP2 x PP2; the untested no-P2P alternatives include TP1 x PP4 (`-nop2p-pp4`). There is no Qwen4 row at tensor parallel 4 (see Known limits).
- Every row serves images up to the **8 MP** default (`IMG_CAP_PX` overrides it); no Qwen 4 row has a 4 MP cap (the 2 x 24 GB two-card rows pin 0.375 GiB less KV per card to leave room for the 8 MP image peak).
- Context is the native **1,048,576 tokens** where the engine's fit allows it; a pool-only boot sets the real pin
  (adjust `KV_BYTES` in 0.25 GiB steps). Pools are marked `~` in the matrix: estimates, not measurements (the quad row's and the 2 x RTX 3090 row's are the pools read at boot).
- The quad-3090 row is **tested** on four RTX 3090 at 220 W with P2P: boot, a 7 of 7 smoke, paired GSM8K and a 1M-token needle all passed on the reference host (see Quality). The two-card row `fn-qwen4-35b-2x3090` is **tested** on two RTX 3090 (TP2): it booted with the 1,628,894-token pool its estimate gave and found 262K and 1M needles; an 8 MP image then ran out of memory at that pin, so the 24 GB two-card rows now pin 0.375 GiB less per card (a pool of 1,564,859 tokens read at boot in the 8 MP image run, one run; still 5 x 262K and 1 x 1M). Every other row is **untested**.
- The Flash-Next speed settings carry over (MTP K=3 with a BF16 draft head, restore points every 16,384 tokens, the QSA and
  indexer flags, the host PLE fast path, the full-and-piecewise CUDA-graph ladder). The four-card draft head and the
  draft-head kernel stay off: a trial of both on the quad row read 137.2 tok/s at 4K against 175.4 for the default (-21.8 %), so the switches stay off (see the bench card). FP8 KV scales are the checkpoint's own
  `qsa_kv_scales.json` (calibrate with `SCALES=`; Flash-Next's scales are refused for it).

What the launcher does for a Qwen 4 checkpoint:

- identifies it as Qwen4-35B-A3B (tested on Qwen 4 weights on the four- and two-RTX-3090 rows only) and serves the checkpoint's own chat template and generation
  config when it ships one;
- drops expert parallelism for a dense Qwen 4 (the MoE checkpoint keeps it) and turns MTP on only when the checkpoint has an
  MTP head and `mtp.*` weights;
- passes `--reasoning-parser qwen4 --tool-call-parser qwen4`;
- serves Merlin's Qwen 4 template (`models/flash-next/templates/qwen4-chat.jinja`) when a checkpoint ships none.

`--swarm` is accepted on `fn-qwen4-35b-2x3090` (16 seats, KV RAM cache at 12 GiB per rank or more = 24g on two ranks, its own swarm KV pin of 8,849,981,440 B per card; tested (one run on 2 x RTX 3090, 2026-12-04: 16 seats for 12 rounds plus a concurrent 524,288-token session, 1,137 requests, 0 failures, 0 preemptions, GPU memory floor at least 2.0 GiB against the 524 MiB bar; the KV RAM cache served 3,328 restores)), on `fn-qwen4-35b-quad-3090` and `fn-qwen4-35b-quad-3090-nop2p` (24 seats, KV RAM cache at 12 GiB per rank or more; tested (one run on 4 x RTX 3090: 24 seats for 12 rounds plus a concurrent 1M-token session, 1,724 requests, 0 failures, GPU memory floor at least 1.3 GiB) on the P2P row, untested ⚫ (expected to work; the same swarm settings passed on the P2P quad row) on `-nop2p`) and refused on every other Qwen4 row. The run used `--swarm --kv-ram-cache 48g` (12 GiB per rank); the KV RAM cache took no host-tier hits in it, so this run did not exercise a host-tier restore. The two-card swarm run used `--swarm --kv-ram-cache 24g` (12 GiB per rank) and its KV RAM cache served 3,328 restores, the first host-tier restores seen on Qwen 4 (a small number, one run). The KV host tier (`--kv-ram-cache`) is otherwise not qualified on Qwen 4.

## DFlash2 (opt-in)

An opt-in drafter on the two tested rows, `fn-qwen4-35b-quad-3090` (TP2xPP2+EP) and `fn-qwen4-35b-2x3090` (TP2+EP): RadixArk's block-8 drafter
`RadixArk/Qwen4-35B-A3B-Dflash2` (0.79 GB BF16, K=7, taps the attention input of layers 20, 24, 28, 32 and 36). MTP (K=3) stays the default on both rows; DFlash2 is opt-in with `--spec dflash2`. It was measured on both rows, one run each: steady on two RTX 3090, not established on four.

- **Start it.** `./setup.sh --model qwen4-35b-a3b --spec dflash2` (or `merlin pull qwen4-35b-a3b --spec dflash2`) downloads the drafter at its pinned revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` into `qwen4-35b-a3b-dflash2` beside the checkpoint folder (790 MB, `config.json` and `model.safetensors` checked against `models/qwen4-35b-a3b/dflash2.sha256`), and
  `merlin serve qwen4-35b-a3b <checkpoint folder> --spec dflash2` starts it (`DFLASH2_MODEL` names another copy). Setup and serve refuse it on every other Qwen4 row, and `--swarm` with it. `SPEC=dflash2 DFLASH2_MODEL=<folder> python tools/merlin/launch.py ...` still works. The launcher checks the drafter's `config.json` against the target. `DFLASH2_K=<n>` sets another draft width for an A/B arm.
- **Licence and credit.** The drafter is RadixArk's work. RadixArk publishes the drafter without a licence (no licence field in its model card and no licence file at the pinned revision, read anonymously on 2026-12-04); Merlin does not redistribute it, setup fetches it from RadixArk's own repository, and the target model Qwen4-35B-A3B is Apache-2.0.
- **Row geometry.** The KV pin is the MTP pin less 600,000,000 B for the drafter: quad 15,700,113,920 B (1,247 blocks, 4,930,285 tokens, 16 x 262K; engine replay, pool not read at boot), two-card 9,592,158,720 B (406 blocks, 1,602,540 tokens, as the replay gave and as the 2026-12-04 quality run read, 5 x 262K; booted in 500 s). Target KV stays FP8; the drafter's KV is BF16.
- **Speed against MTP (one run, two RTX 3090, one stream, 4K, reasoning on):** DFlash2 K=7 225.0 tok/s, MTP K=3 177.6 tok/s on the same tree, +26.7 %. Output identical to MTP at temperature 0 (3 of 3 prompts, 256 tokens).
- **Draft acceptance:** 1.92 tokens accepted per draft against 1.27 for MTP, on mixed reasoning text. The publisher's 4.4 is measured on code.
- **Four RTX 3090 (`fn-qwen4-35b-quad-3090`).** On four RTX 3090 (TP2xPP2) it works (boot, a smoke with an image); its speed gain on four cards is not established (single-stream decode on that row is too noisy to call a gain), and output identity against MTP on four cards is not measured. Use `--spec dflash2` on two RTX 3090 (+26.7 %, steady).
- **Quality and memory (two RTX 3090, one run, 2026-12-04, effort high, greedy).** Paired GSM8K-100: MTP 99 of 100, DFlash2 98 of 100; they differ on one question, so the two are equal. The 8 MP image smoke passed on DFlash2 with the GPU free memory never below 1,904 MiB (bar 524 MiB). The KV pin 9,592,158,720 B gives a 1,602,540-token pool (MTP pin: 1,564,859).
- **Known limits.** Not run on DFlash2: output identity against MTP on four cards, eight streams and 32K. Every figure is one run.

## Reasoning effort

Qwen4 has four effort levels: **xhigh**, **high**, **low** and **off**. There is no medium. Qwen's own default is high, and
Merlin serves **high** by default on Qwen4 lanes. That supersedes the Qwen3.8 "medium" rule for Qwen4 lanes only;
every Qwen3.8 lane still defaults to medium.

Per request, send `reasoning_effort` at the top level (`off` is accepted by Qwen 4 only; every other model refuses it and
takes `none`), or `chat_template_kwargs: {"reasoning_effort": "low"}`. With the qwen4 parsers,
`thinking: false`, `enable_thinking: false` and `reasoning_effort` set to `off` or `none` turn thinking off before the
template renders, so a checkpoint template whose effort list has no `off` still renders it. The two toggles read one
truthiness in the template and in the response parser (`thinking: 0` is off in both). Effort is a quality setting:
Merlin never uses it as a speed lever.

## Tokenizer and image processor

The checkpoint's reference tokenizer is a tiktoken one that needs the repository's custom code (remote code), and its
processor config names a custom `Qwen4VLProcessor` the same way. **Merlin never runs the repo's custom code.** It loads the
tokenizer-compat HF tokenizer and the Jinja chat template that ship beside the weights (token ids match the native tokenizer
on every non-control token), and it builds the image and video processor from the checkpoint's own
`preprocessor_config.json` and `video_preprocessor_config.json` with the stock transformers classes (a Qwen3-VL processor
over the compat tokenizer). Upstream vLLM's native Qwen 4 renderer (`--tokenizer-mode qwen4`, the checkpoint's own Python
chat encoder) is not ported; the Jinja template stands in for it. If a checkpoint ships only the native encoder and no Jinja
template, Merlin's template is used instead.

## Quality

The pack's quality against the BF16 checkpoint is judged by paired GSM8K on the reference host, and the result is **GSM8K-300 parity**,
not a claim of lossless. On four RTX 3090 (effort high) the pack scored 294 of 300 (98.0 %) against 293 of 300 (97.67 %) for
the BF16 reference, on the same 300 paired questions. The pack used 12.3 % more completion tokens than BF16 on those
questions (91,621 against 81,616). KLD alone is not the bar for this
model: its top-8-of-256 router has tiny margins, so even unchanged BF16 weights with a different expert kernel read a KL of
about 0.078 against the reference implementation. Flash-Next's KLD bars do not carry over, and the pack's excess over that
floor is what is compared.

## Known limits

- Every row except the four- and two-RTX-3090 rows is untested on real weights. The four-RTX-3090 pool (4,306,651 tokens at the 262K speed boot; 4,602,528 at the 1M quality boot) and the two-RTX-3090 pool (1,564,859 tokens, after the 8 MP re-pin) were read at boot; every other pool and every session count is an estimate.
- The sm_80 rows use an FP8 KV path that has not yet run on sm_80 hardware.
- The 1M needle (a 1,048,304-token prompt) was run once on four and once on two RTX 3090; `--swarm` (24 seats) has been run once on the P2P four-card row and not on the no-P2P row, and the KV host tier has had one restore run on it.
- The BF16 PLE variant is an opt-in with its own checksum list and host RAM need (about 38 GiB for the table, about 39 GiB with the token embedding); it has had
  less testing than the FP8 default.
- Dense Qwen4Exp layers are CUDA-only; ROCm refuses them at config time.
- Tensor parallel above 2 is refused for Qwen4 in this release (wrong output was found on the reference host); the tested 4-card row is TP2 x PP2 (the untested no-P2P PP4 rows are TP1 x PP4).
- **Not in 3.0.2.4:** any Qwen4 row at tensor parallel 4. DFlash2 is an opt-in on the two tested rows, measured on both rows (one run each; the four-card speed gain is not established); see [DFlash2 (opt-in)](#dflash2-opt-in).
- The 3-card and 8-card rows are picked only with `--profile`; the speed figures on this page are single runs at 4K, 128K and the needle prompts (262K decode was not measured).
- The Hugging Face packs are pinned by commit; a local copy given with `--models-dir` is verified against the same lists and not downloaded again.

## Numbers

| What | Value |
|---|---|
| KV pool, tokens (4 x RTX 3090, FP8 KV) | 4,306,651 tokens read at the 262K speed boot (one run; 16.4 x 262K by division); 4,602,528 at the 1M quality boot (4.4 x 1M); 5,477,511 at the FP8 KV scale calibration boot |
| Sessions at 262K / 131K | estimated KV fits: 16 / 29 (separate fits; not run); the default scheduler cap is 8 requests at once (16 on the opt-in `fn-qwen4-35b-quad-3090-seats16` row, 262K, untested) |
| Decode at 128K, one stream, effort high, MTP on (single run) | 180.6 tok/s on 4 x RTX 3090; 161.4 tok/s on 2 x RTX 3090 (262K not measured) |
| Decode at 4K, one stream, effort high, MTP on (same-run readings on the reference host, single run; MTP adds about +50 % at 4K on the quad) | 192.6 tok/s on 4 x RTX 3090 (TP2xPP2); 178.3 tok/s on 2 x RTX 3090 (TP2) |
| Decode at 4K, one stream, effort high, MTP off (single run) | 127.9 tok/s on 4 x RTX 3090 |
| 8 streams at 4K, effort high, total throughput (single run) | 396 tok/s on 4 x RTX 3090 |
| GSM8K, 300 problems, effort high, paired | 294 / 300 for the pack, 293 / 300 for the BF16 reference (4 x RTX 3090) |
| 1M-token needle, 4 x RTX 3090 (one run) | found; prompt 1,048,304 tokens, time to first token 117.5 s, prefill 8.9k tok/s (the 1M quality boot, pool 4,602,528; a second needle on the calibration boot read 121.1 s) |
| `--swarm`, 24 seats, 12 rounds, 4 x RTX 3090 with P2P (one run, 2026-12-04, KV RAM cache 48g, with a 1,040,000-token session running at the same time) | 1,724 requests, 0 failed, 0 preemptions; total throughput 496-827 tok/s per agent round on tool loops and 289-553 tok/s on repo-fix rounds; time to first token about 1.1-1.4 s; KV pool 4,298,361 tokens; prefix-cache hit rate 87.9 %; GPU free-memory floor never below 1,322 MiB against the 524 MiB bar (sampled every 20 ms); the concurrent 1,040,000-token needle was found, time to first token 233.1 s; no host-tier hits |
| `--swarm`, 16 seats, 12 rounds, 2 x RTX 3090 (one run, 2026-12-04, KV RAM cache 24g, with a 524,288-token session running at the same time) | 1,137 requests, 0 failed, 0 preemptions; total throughput 563-617 tok/s per agent round on tool loops (one round 286) and 229-384 tok/s on repo-fix rounds; time to first token about 1.5-1.8 s; KV pool 1,360,747 tokens (swarm pin 8,849,981,440 B); prefix-cache hit rate 87.8 %; GPU free-memory floor never below 2,006 MiB against the 524 MiB bar, sampled every 20 ms; the 524,288-token needle was found, time to first token 164.4 s; the KV RAM cache served 3,328 restores |
| 262K needle, 2 x RTX 3090 (one run) | found; time to first token 40.7 s, prefill 6.4k tok/s |
| 1M-token needle, 2 x RTX 3090 (one run) | found; prompt 1,048,304 tokens, time to first token 219.2 s, prefill 4.8k tok/s (at the first pin, pool 1,628,894, before the 8 MP re-pin) |
| KV pool, 2 x RTX 3090 | 1,628,894 tokens at the first pin (matched the registry estimate); the lowered pin gives 1,564,859 tokens read at boot (8 MP image run, one run) |
| Prefill and time to first token, 16K / 136K | not measured in this release (262K and 1M are in the needle rows above) |
| Host RAM need (whole server) | not measured as a whole; the FP8 n-gram table and token embedding take about 20 GiB (39 GiB with the BF16 table); Setup's RAM gate with the table in RAM and the KV host tier off is 69 GiB (FP8) / about 88 GiB (BF16); `--ple-store disk` with the FP8 table (measured on 2 x RTX 3090: frees ~19 GiB, 177.5 vs 177.9 tok/s) |
| Real-weights boot and smoke (4 x RTX 3090; the 2 x RTX 3090 row booted with no remote code at effort high) | booted, smoke 7 of 7; 8 MP images on 2 x RTX 3090 after the re-pin: lowest free room 550 MiB against the 524 MiB floor |
| Draft acceptance with MTP (3 draft tokens, 4K, thinking on, 4 x RTX 3090) | 0.44 accepted per draft token, 1.33 tokens accepted per draft step (single run; the counters cover more than one 256-token stream and the number of sends was not recorded) |
