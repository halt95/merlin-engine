# Hy4 Flash on 4 or 8 RTX 3090 (and 48 GB Ada)

Hy4 Flash is Tencent's mixture-of-experts model: 220B parameters in total (64B of them Engram n-gram embeddings) with 12B
active per token, a 42-layer backbone with sparse (IndexPool) and sliding-window attention, and a built-in DFly2 drafter.
Merlin serves a W4A16 build of it (text only, vision off) behind one OpenAI-compatible endpoint, with FP8 `fp8_ds_mla`
KV cache, DFly2 speculative decoding, expert parallelism and its Engram tables in pinned host RAM.

> **Status: testing** on four RTX 3090s (`hy4flash-quad-3090`: full-model runs passed on the reference host, kernel parity
> qualification pending). The eight-card 3090 row and the four- and eight-card 48 GB Ada rows are untested ⚫: a profile
> ships, no run by us yet, and their KV pools are estimates. The lane is a `tools/merlin/launch.py` lane, not a `merlin serve`
> checkpoint: `merlin serve` does not list it.

Checkpoint: [halt95/Hy4-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin), made from
[tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash).

## Run it

```bash
./setup.sh --model hy4flash                 # checks the host, downloads and verifies the pack, picks the row, starts the server
./setup.sh --model hy4flash --engram bf16   # the BF16 Engram pack instead of FP8 (untested on hardware)
```

Setup picks the row from the cards it finds: four RTX 3090 with P2P take `hy4flash-quad-3090`, eight with P2P take
`hy4flash-octo-3090`, and four or eight 48 GB Ada cards take the `-48g` rows below; one or two cards are refused (the model
needs four). Its own flags are `--engram fp8|bf16`, `--models-dir`, `--host`, `--api-key`, `--port`, `--kv-ram-cache` and
`--yes`; the layout is the row's, so `--tp`, `--instances`, `--spec`, `--ple` and `--context` are refused. The server
answers as `hy4flash` on port 8000 (the first boot compiles kernels; the boots of the bench card took 401 to 497 s). By hand, the same row starts with
`venv/bin/python tools/merlin/launch.py --profile hy4flash-quad-3090 -- ~/models/hy4flash`.

Host needs: about 142 GiB of disk for the FP8 Engram pack (about 200 GiB with the BF16 one); host RAM with the FP8 tables is
60 GiB pinned and 140 GiB available before the start (BF16: 118 GiB pinned, 198 GiB available). Setup sizes the RAM, locked
memory and disk checks for the pack you chose and prints each failure with its fix before anything is downloaded.

## Rows

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `hy4flash-quad-3090` | 4 x RTX 3090 24 GB with P2P, TP2 x PP2 + EP, DCP2, fp8_ds_mla KV (609,398-token pool measured) | 🟡 testing | 2 |
| `hy4flash-octo-3090` | 8 x RTX 3090 24 GB with P2P, TP4 x PP2 + EP, DCP2 | ⚫ untested | ~13 |
| `hy4flash-4x48g-tp2pp2-sm89` | 4 x 48 GB sm_89 (RTX 6000 Ada, L40S, RTX 4090 48 GB), TP2 x PP2 + EP, DCP2 | ⚫ untested | ~30 |
| `hy4flash-8x48g-tp4pp2-sm89` | 8 x 48 GB sm_89, TP4 x PP2 + EP, DCP2 | ⚫ untested | ~46 |
| `hy4flash-quad-3090-tp4` | Diagnostic, named only: 4 x RTX 3090 24 GB, TP4 (no PP) + EP4, DCP4; no pool figure | ⚫ untested | – |

The profiles are in [`tools/merlin/profiles/hy4flash.json`](../../tools/merlin/profiles/hy4flash.json). The four-card row
turns on sixteen decode switches by default in 3.0.2.3 (`NAME=0` turns one off; the list is in the
[CHANGELOG](../../docs/CHANGELOG.md#highlights)).

The 262K-session column is the number of 262K requests that fit in the pool. For the eight-card row it is about 13, not 16, although the estimated pool of 4,196,751 tokens is 16.0 x 262,144: every request also holds 648 sliding-window blocks whatever its length, so a 262K request takes about 3,164 of the 42,872 blocks (a 1M request takes 10,712, which gives 4 x 1M). All of these are estimates until the first eight-card boot.

## Measured (3.0.2.3, `hy4flash-quad-3090`)

From the [3.0.2.3 bench card](../../benchmarks/2026-11-27/Hy4-Flash-BENCH-CARD.md), one stream, thinking on at the served
effort `high`, DFly2 K=3: decode 112 / 103 / 109 tok/s at 4K / 130K / 262K, a 609,398-token KV pool (2.32 times 262K),
cold prefill 1,478 tok/s at 262K (177.1 s to the first token), 254 tok/s for 8 agents, GSM8K-200 197 with thinking off.
The card has the method, the ranges, the needle panel and the memory floor.

## Using it

- Thinking: the served default effort is `high`. The template takes only `high` and `no_think`; send
  `"chat_template_kwargs": {"reasoning_effort": "no_think"}` to turn thinking off for a request.
- Text only: the lane serves no images.
- Context: 262,144 tokens on the four-card 3090 row and the 48 GB rows; the eight-card 3090 row is set to 1,048,576 (untested).
- Known limits and the measured costs are under [Known limits](../../docs/CHANGELOG.md#known-limits) in the CHANGELOG.

## Licence

The model is under the **Tencent Hy License, Version 1.0**, which is derived from Apache-2.0 and adds commercial terms for
large Model-as-a-Service businesses (Section 10: a separate licence from Tencent above US$50 million of annual gross revenue
or 100 million monthly active users; internal use is outside it). It applies to the checkpoint above as a derivative work. The
licence text and a notice are in [`licenses/`](licenses/); read the licence before you offer the model to others. The
engine is Apache-2.0 (see the root [LICENSE](../../LICENSE)).
