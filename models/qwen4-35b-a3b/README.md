# Qwen4-35B-A3B · Merlin (4 x and 2 x RTX 3090 rows tested; others untested)

Qwen4-35B-A3B (official Qwen 4 MoE: 40 layers, 256 experts top-8, PLE on one layer, MTP one
layer), with its own profiles `fn-qwen4-35b-*` in `tools/merlin/profiles/flash-next.json`: one per hardware
row, plus every supported GPU class at 1, 2, 3, 4 and 8 cards where the pack fits (60 rows; 3 cards are PP3, 8 cards TP2xPP4+EP).
Each is sized by the engine replay on Qwen 4's shapes. Only two rows are tested: `fn-qwen4-35b-quad-3090` (4 x RTX 3090,
TP2xPP2) and `fn-qwen4-35b-2x3090` (2 x RTX 3090, TP2); every other one is untested until it is run on hardware. Both tested rows need working P2P between the cards (`nvidia-smi topo -p2p r`): two RTX 3090 without P2P have no Qwen4 row, and four RTX 3090 without P2P use the untested `fn-qwen4-35b-quad-3090-nop2p` row (TP2xPP2; `fn-qwen4-35b-quad-3090-nop2p-pp4` is TP1xPP4, by `--profile`). One 20 or 24 GB card has no
row: the ~23 GiB GPU body leaves no room for KV. The [hardware matrix](../../docs/merlin/hardware-matrix.md) lists every row.

## Install and serve

Check P2P first: both tested rows need it (`nvidia-smi topo -p2p r` shows `OK` between the cards). Two flows, from the `merlin-v3.0.2.4` checkout:

```bash
# 1. combined: setup installs the engine, downloads, verifies and serves
./setup.sh --model qwen4-35b-a3b                      # --ple bf16 for the BF16 n-gram pack (with its own --models-dir to keep both packs)

# 2. step by step, after installing the engine (Manual install under Quick start in the root README)
venv/bin/merlin pull qwen4-35b-a3b --models-dir "$HOME/models/qwen4-35b-a3b"       # download, verify, write the verification stamp
venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b"                   # picks the row from the cards

# the BF16 n-gram variant: its own folder; --ple bf16 on pull and verify, PLE_TABLE=bf16 on serve (serve has no --ple bf16)
venv/bin/merlin pull qwen4-35b-a3b --ple bf16 --models-dir "$HOME/models/qwen4-35b-a3b-bf16"
PLE_TABLE=bf16 venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b-bf16"

# a named row: here 3 x RTX 3090 (8 x RTX 3090: fn-qwen4-35b-octo-3090-tp2pp4)
venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b" --profile fn-qwen4-35b-3x24g-pp3-sm86
```

`--ple bf16` also defaults to `~/models/qwen4-35b-a3b`; pass `--models-dir ~/models/qwen4-35b-a3b-bf16` to keep both packs. `merlin pull` verifies the pack and writes the stamp, so a pulled folder needs no `merlin verify`. For a local copy that did not come from `merlin pull`, run `venv/bin/merlin verify "$HOME/models/qwen4-35b-a3b" --checkpoint qwen4-35b-a3b` once (add `--ple bf16` for the BF16 pack): it rehashes against the shipped list and silences the "checkpoint shards are unverified" note that every serve prints until a stamp exists.

- `serve.sh`: shim for `merlin serve qwen4-35b-a3b` (`tools/merlin/serve_cli.py`); `bash models/qwen4-35b-a3b/serve.sh <folder> [--tp 2 | --dry-run | ...]`.
- **Row pick:** `merlin serve` prefers the tested rows, so a 3-card host with P2P gets the 2-card row and an 8-card host the 4-card row; `--profile`
  runs a 3-card (PP3) or 8-card row. The row names are in the [hardware matrix](../../docs/merlin/hardware-matrix.md).
- **Reasoning effort** defaults to **high** (levels xhigh, high, low, off; no medium). `reasoning_effort: "off"` or `thinking: 0` turns thinking off.
  The chat template and tokenizer are the checkpoint's own (`tokenizer-compat/`), never remote code.
- **Images:** up to 8 MP on every row. **Context:** the native 1,048,576 tokens where the fit allows.
- FP8 KV scales: the checkpoint's own `qsa_kv_scales.json` (Flash-Next's scales are refused for Qwen 4).

## The pack

One repository, `halt95/Qwen4-35B-A3B-W4A16-Merlin`, pinned by commit: the FP8 n-gram (PLE) table on `main` (revision `837652da19`, 92 files, 42.3 GiB)
and the BF16 table on the `ple-bf16` branch (revision `f8ae824d6c`, 91 files, 61.4 GiB). Setup and `merlin pull` download it and verify it against the
shipped list (`checkpoint.sha256`, `checkpoint-bf16ple.sha256`); a local copy (`--models-dir`) is verified the same way.
Recipe: Intel AutoRound, routed experts INT4 (g128, symmetric); GDN, attention, shared expert, MTP head and vision BF16; FP8 KV.

Host RAM: the n-gram table plus the token embedding take about 20 GiB with the FP8 table and about 39 GiB with the BF16 opt-in (the table alone is about 19 / 38 GiB);
the whole-server need is not measured. Setup's host-RAM gate for one 2-card or 4-card server with the table in RAM and the KV host tier off is 69 GiB of available memory (FP8) or about 88 GiB (BF16: the 69 GiB floor plus the 19 GiB the BF16 table adds); that is a setup threshold, not a measured peak. `--ple-store disk` (experimental, local NVMe) frees host RAM. With the FP8 table it freed about 19 GiB at no measurable decode cost: single-stream decode at 4K on
2 x RTX 3090 read 177.9 tok/s in RAM and 177.5 tok/s on disk (three runs each, within noise). The BF16 table (`PLE_TABLE=bf16`) also works from disk (opt-in): the smoke test and a 260,000-token needle passed on 2 x RTX 3090, but decode was about 11 % slower than from RAM (155.1 against 173.9 tok/s, one stream, 4K) on a host whose page cache was busy. The BF16 table on disk needs about 38 GiB of free page cache to stay warm, and the launcher warns below that. Under load the page cache can evict parts of either table, which costs decode speed.

## Measured (3.0.2.4, single runs, effort high; details on [the Qwen4 page](../../docs/merlin/qwen4.md#numbers) and in the [bench card](../../benchmarks/2026-12-04/Qwen4-35B-A3B-BENCH-CARD.md))

- Decode at 4K with MTP on: 192.6 tok/s on 4 x RTX 3090 (TP2xPP2) and 178.3 tok/s on 2 x RTX 3090 (TP2); MTP off 127.9 tok/s on 4 x RTX 3090 (MTP adds about +50 %).
- Decode at 128K: 180.6 tok/s (4 x), 161.4 tok/s (2 x). 8 streams at 4K: 396 tok/s (4 x).
- 1M-token needle on 4 x RTX 3090: time to first token 117.5 s (prefill 8.9k tok/s). On 2 x RTX 3090: 262K 40.7 s, 1M 219.2 s.
- KV pool, read at boot (one run each): 4 x RTX 3090 4,306,651 tokens at the 262K speed boot and 4,602,528 at the 1M quality boot (the 1M needle above ran on that boot; it varies by boot); 2 x RTX 3090 1,564,859 tokens after the 8 MP re-pin (the 219.2 s needle ran at the earlier 1,628,894-token pin). The default scheduler cap is 8 requests at once on the quad row; its 16 x 262K is an estimated KV fit, and `fn-qwen4-35b-quad-3090-seats16` is the untested opt-in 16-request row.
- Quality: GSM8K-300 paired, 294 / 300 for the pack against 293 / 300 for the BF16 model: parity, not lossless; the pack used 12.3 % more completion tokens.

## Known limits

- Tensor parallel above 2 is refused for Qwen4 in this release (wrong output was found on the reference host); the tested 4-card row is TP2 x PP2 (the untested no-P2P PP4 rows are TP1 x PP4).
- Not in 3.0.2.4: any Qwen4 row at tensor parallel 4.
- `--swarm` is accepted on `fn-qwen4-35b-2x3090` (16 seats, KV RAM cache at 12 GiB per rank or more = 24g on two ranks, its own swarm KV pin of 8,849,981,440 B per card; tested (one run on 2 x RTX 3090, 2026-12-04: 16 seats for 12 rounds plus a concurrent 524,288-token session, 1,137 requests, 0 failures, 0 preemptions, GPU memory floor at least 2.0 GiB against the 524 MiB bar; the KV RAM cache served 3,328 restores)), on `fn-qwen4-35b-quad-3090` and `fn-qwen4-35b-quad-3090-nop2p` (24 seats, KV RAM cache at 12 GiB per rank or more; tested (one run on 4 x RTX 3090: 24 seats for 12 rounds plus a concurrent 1M-token session, 1,724 requests, 0 failures, GPU memory floor at least 1.3 GiB) on the P2P row, untested ⚫ (expected to work; the same swarm settings passed on the P2P quad row) on `-nop2p`) and refused on every other Qwen4 row.
- DFlash2 (opt-in, `--spec dflash2` with RadixArk's `Qwen4-35B-A3B-Dflash2` drafter, K=7) is available on `fn-qwen4-35b-quad-3090` and `fn-qwen4-35b-2x3090`; MTP stays the default. `./setup.sh --model qwen4-35b-a3b --spec dflash2` (or `merlin pull qwen4-35b-a3b --spec dflash2`) fetches the drafter at its pinned revision into `qwen4-35b-a3b-dflash2` beside the checkpoint folder, and `merlin serve qwen4-35b-a3b <checkpoint folder> --spec dflash2` starts it. On two RTX 3090 (one run, 2026-12-04, one stream, 4K, reasoning on) DFlash2 K=7 decodes 225.0 tok/s against 177.6 tok/s for MTP K=3 on the same tree (+26.7 %), with output identical to MTP at temperature 0 (3 of 3 prompts, 256 tokens) and 1.92 tokens accepted per draft against 1.27 for MTP on mixed reasoning text (the publisher's 4.4 is measured on code). On four RTX 3090 (TP2xPP2) it works (boot, a smoke with an image); its speed gain on four cards is not established (single-stream decode on that row is too noisy to call a gain), and output identity against MTP on four cards is not measured. Use `--spec dflash2` on two RTX 3090 (+26.7 %, steady). Quality and memory on two RTX 3090 (one run, 2026-12-04, effort high, greedy): paired GSM8K-100 gave 99 of 100 for MTP and 98 of 100 for DFlash2 (they differ on one question, so the two are equal); an 8 MP image smoke passed on DFlash2 with the GPU free memory never below 1,904 MiB (bar 524 MiB); the KV pin 9,592,158,720 B gives a 1,602,540-token pool (MTP: 1,564,859). RadixArk publishes the drafter without a licence (no licence field in its model card and no licence file at the pinned revision, read anonymously on 2026-12-04); Merlin does not redistribute it, setup fetches it from RadixArk's own repository, and the target model Qwen4-35B-A3B is Apache-2.0. See the [DFlash2 section](../../docs/merlin/qwen4.md#dflash2-opt-in) for the pinned revision.
- Every row except the two tested ones is untested; every pool except the 4 x and 2 x RTX 3090 ones (read at boot, one run each) is an estimate; the speed figures are single runs at 4K and 128K (262K decode was not measured).

## Licence

The base model, [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), is under the **Apache License 2.0**
(its model card at the pinned revision `c06f0c19d9` declares `license: apache-2.0`, and the repository's `LICENSE` file is the
Apache-2.0 text). The pack `halt95/Qwen4-35B-A3B-W4A16-Merlin` is a quantised derivative of it and carries the same licence. The
licence text and a notice are in [`licenses/`](licenses/). The engine is Apache-2.0 (see the root [LICENSE](../../LICENSE)).
