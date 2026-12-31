# Hy4 Flash · Merlin 3.0.3.4

Tencent Hy4 Flash (220B MoE), W4A16 on 4× RTX 3090. **Status: testing.**

```bash
./setup.sh --model hy4flash        # checks the host, downloads and verifies the pack, picks the row, serves on :8000
```

Headline numbers, 4× RTX 3090 (`hy4flash-quad-3090`), from Merlin 3.0.2.3. They haven't been measured again since; 3.0.3.4 runs this lane with other kernel settings:

- 112 tok/s one stream, 254 tok/s 8 at once, 262K context ([bench card](../../benchmarks/2026-11-27/Hy4-Flash-BENCH-CARD.md), 3.0.2.3; thinking on)
- Thinking off on the same card: 77.7 / 78.5 / 79.3 tok/s at about 4K / 130K / 262K; real-text decode 86.5 / 83.4 / 80.4 tok/s at 32K / 131K / 258K
- KV pool: 609,398 tokens (2 × 262K or 4 × 131K)
- GSM8K-100: 98 with the 3.0.2.5 kernels

Links: [Hugging Face](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) (from [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash))

## Rows

Setup picks the row from your cards. One to three cards are refused.

| Profile | Hardware | Status | 262K sessions |
|---|---|---|---|
| `hy4flash-quad-3090` | 4 x RTX 3090, P2P, TP2 x PP2 + EP | testing | 2 |
| `hy4flash-octo-3090`, `hy4flash-4x48g-tp2pp2-sm89`, `hy4flash-8x48g-tp4pp2-sm89` | 8 x RTX 3090; 4 or 8 x 48 GB Ada | profiles only | - |

Measured by the community on 3.0.3.0, not by us ([GitHub PR #47](https://github.com/halt95/merlin-engine/pull/47), brandon-nuttall, 2026-12-17, with more switches on than these profiles set): `hy4flash-octo-3090` on 8 x 24 GB sm_86 at an 8.20 GB KV pin, and on 3 x RTX 3090 + 1 x RTX 3090 Ti the named rows `hy4flash-quad-3090-1m` (1M context) and `hy4flash-quad-3090-nop2p` (P2P off). The `hy4flash-octo-3090` pin is now 8.20 GB; the earlier 10.8 GB is reported to run out of memory at start.

## Serve it

```bash
venv/bin/merlin pull hy4flash --models-dir ~/models/hy4flash    # download and verify (--engram bf16 for the BF16 pack)
venv/bin/merlin verify ~/models/hy4flash                        # re-hash against the checksum list
venv/bin/merlin doctor --model hy4flash                         # host checks for the row these cards take
venv/bin/merlin serve hy4flash ~/models/hy4flash                # same rows as setup
```

## Options

| Option | Effect |
|---|---|
| `--engram fp8\|bf16` | Engram pack (FP8 default, BF16 optional) |
| `--models-dir`, `--host`, `--api-key`, `--port`, `--kv-ram-cache`, `--yes` | setup flags |
| `--profile ID` | Name a row from [`hy4flash.json`](../../tools/merlin/profiles/hy4flash.json) |
| `--instances N` | N servers on separate cards (140 GiB RAM each); eight cards needed |
| `--vision`, `--no-vision` | Setup: pictures on or off (4 x 3090 profile only), saved; an exported `MAX_PIXELS` is saved too |
| `--swarm` | Experimental: 16 concurrent requests instead of 8 (quad 3090 row only) |
| `--spec off` | Serve without the drafter |
| `--ple-store disk` | Map Engram tables from the pack instead of pinning them |
| `MERLIN_HY4_OCC_KERNELS=0` | Turns off the high-occupancy sparse decode kernels and balanced split counts (GitHub #40). On by default on four RTX 3090 with P2P, off with `--swarm` |

Layout flags (`--tp`, `--ple`, `--context`) are fixed by the row; `--spec` takes only `off`.

## Host needs

| | FP8 Engram pack | BF16 Engram pack |
|---|---|---|
| Disk | ~142 GiB | ~200 GiB |
| RAM pinned / available before start | 60 / 140 GiB | 118 / 198 GiB |

`merlin doctor` fails a host below the need; `PLE_STORE=disk` needs only the processes' RAM. First boot compiles kernels (~7 min).

## Using it

- Sampling: Merlin sets `min_p` 0.1 beside Tencent's temperature 0.9 and top_p 1, because without a cut-off single Chinese words turn up in English text; with it they are rare. `"min_p": 0` in a request, or `GENERATION_OVERRIDE=none` at the start, goes back to Tencent's.
- Thinking: default effort `high`; send `"chat_template_kwargs": {"reasoning_effort": "no_think"}` to turn it off per request.
- Pictures: off by default. `VISION=1` (or `./setup.sh --model hy4flash --vision`) switches them on for the `hy4flash-quad-3090` profile: up to 8 megapixels, PNG, JPEG or WebP. Text is then slower (about 4 % with one request, 3 to 12 % with eight at once, measured on Hy4.1 Flash). Not with `--swarm` or the KV RAM cache. Large solid block digits can be misread. A request can't raise this limit: a `max_pixels` above it gets an error. [More](../../docs/how-to-serve.md#pictures-on-hy4-flash-and-hy41-flash).
- Known limits and changes by release: [CHANGELOG](../../docs/CHANGELOG.md). Other cards and the 48 GB Ada rows: [hardware](../../docs/merlin/hardware-matrix.md).

## Licence

Tencent Hy License 1.0 (text in [`licenses/`](licenses)). Engine: Apache-2.0 ([LICENSE](../../LICENSE)).
