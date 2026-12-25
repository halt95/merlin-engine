# Hy4.1 Flash · Merlin 3.0.3.3

Tencent Hy4.1 Flash (220B MoE, text, and images as an option), W4A16 on 4× RTX 3090. **Status: testing.**

```bash
./setup.sh --model hy4.1flash        # checks the host, downloads and verifies the pack, picks the row, serves on :8000
```

Headline numbers, 4× RTX 3090 (`hy4.1flash-quad-3090`):

- 133.2 tok/s one stream, 404.2 tok/s 8 at once (eight 16K conversations), 262K context ([bench card](../../benchmarks/2026-12-24/Hy4.1-Flash-BENCH-CARD.md); thinking on)
- One stream at about 130K / 262K: 114.1 / 113.5 tok/s
- Thinking off on the same card: 93.9 / 84.1 / 73.6 tok/s at about 4K / 130K / 262K; source code as the prompt 119.7 / 108.2 / 103.3 tok/s at 32K / 131K / 258K
- KV pool: 609,398 tokens (2 × 262K or 4 × 131K)
- GSM8K-200: 198, thinking off

Links: [Hugging Face](https://huggingface.co/halt95/Hy4.1-flash-W4A16-Merlin) (from [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash))

## Rows

Setup picks the row from your cards. One to three cards are refused.

| Profile | Hardware | Status | 262K sessions |
|---|---|---|---|
| `hy4.1flash-quad-3090` | 4 x RTX 3090, P2P, TP2 x PP2 + EP | testing | 2 |
| `hy4.1flash-quad-3090-nop2p` | 4 x RTX 3090 without P2P (NVIDIA's own driver), the same layout | untested | - |
| `hy4.1flash-octo-3090`, `hy4.1flash-4x48g-tp2pp2-sm89`, `hy4.1flash-8x48g-tp4pp2-sm89` | 8 x RTX 3090; 4 or 8 x 48 GB Ada | profiles only | - |

## Serve it

```bash
venv/bin/merlin pull hy4.1flash --models-dir ~/models/hy4.1flash    # download and verify
venv/bin/merlin verify ~/models/hy4.1flash                          # re-hash against the checksum list
venv/bin/merlin doctor --model hy4.1flash                           # host checks for the row these cards take
venv/bin/merlin serve hy4.1flash ~/models/hy4.1flash                # same rows as setup
```

## Options

| Option | Effect |
|---|---|
| `--models-dir`, `--host`, `--api-key`, `--port`, `--kv-ram-cache`, `--yes` | setup flags |
| `--spec off` | Serve without the drafter |
| `SPEC_K=1..7` | Drafts per step (default 3) |
| `--vision`, `--no-vision` | Setup: images on or off (four-card RTX 3090 profile with P2P only), saved |
| `--profile ID` | Name a row from [`hy4flash.json`](../../tools/merlin/profiles/hy4flash.json) |
| `--instances N` | N servers on separate cards (140 GiB RAM each); eight cards needed |
| `--swarm` | Experimental: 16 concurrent requests instead of 8 (quad 3090 row with P2P only), with a 12g KV RAM cache and a smaller KV pool: about 542,000 tokens, by calculation 2 × 262K or 3 × 131K |
| `--ple-store disk` | Map Engram tables from the pack instead of pinning them |

Layout flags (`--tp`, `--ple`, `--context`) are fixed by the row; `--spec` takes only `off`.

## Host needs

| | FP8 Engram pack |
|---|---|
| Disk | ~142 GiB |
| RAM pinned / in use / available before start | 60 / about 90 / 140 GiB |

`merlin doctor` fails a host below the need; `PLE_STORE=disk` needs only the processes' RAM. First boot compiles kernels (about 6 minutes from a fast NVMe disk, about 10 from a disk that reads 0.5 GB/s).

Calibration: 296 text rows (1,011,210 tokens). 253 come from the pool built from public datasets that our Qwen4 and Muse Glimmer packs use (chat, code, tool calling, maths, JSON output, news summaries); most of them carry earlier dialogue turns from those datasets, and the last reply in each is written by the BF16 Qwen4-35B-A3B model. The other 43 are prompts written for this purpose, Chinese text and conversations with tool results, answered by Hy4.1 Flash. Rendered with Hy4.1 Flash's chat template, without pictures.

## Using it

- Sampling: Merlin sets `min_p` 0.1 beside Tencent's temperature 0.9 and top_p 1, because without a cut-off single Chinese words turn up in English text; with it they are rare. `"min_p": 0` in a request, or `GENERATION_OVERRIDE=none` at the start, goes back to Tencent's.
- Thinking: default effort `high`; send `"chat_template_kwargs": {"reasoning_effort": "no_think"}` to turn it off per request.
- Drafts: DFly2.1, Tencent's five-layer drafter, on by default.
- Images: off by default. `VISION=1` (or `./setup.sh --model hy4.1flash --vision`) switches them on for the four-card RTX 3090 profile: up to 8 megapixels, PNG, JPEG or WebP. Text is then slower (about 4 % with one request, about 10 % with eight at once). Not with `--swarm` or the KV RAM cache. Large solid block digits can be misread. A request can ask for somewhat more than 8 megapixels per picture through `mm_processor_kwargs`; memory was measured with 8. [More](../../docs/how-to-serve.md#pictures-on-hy4-flash-and-hy41-flash).
- Hy4 Flash and Hy4.1 Flash are separate models with separate packs; each has its own `--model` name.
- Known limits and changes by release: [CHANGELOG](../../docs/CHANGELOG.md). Other cards and the 48 GB Ada rows: [hardware](../../docs/merlin/hardware-matrix.md).

## Licence

Tencent Hy License 1.0 (text in [`licenses/`](licenses)). Engine: Apache-2.0 ([LICENSE](../../LICENSE)).
