# Hy4 Flash · Merlin 3.0.2.5

Tencent Hy4 Flash (220B MoE, text only), W4A16 on 4x RTX 3090. **Status: testing.**

```bash
./setup.sh --model hy4flash        # checks the host, downloads and verifies the pack, picks the row, serves on :8000
```

Headline numbers, 4 x RTX 3090 (`hy4flash-quad-3090`), Merlin 3.0.2.5:

- One-stream decode step: 24.4 ms
- 8 streams: 36.1 tok/s per stream
- Prefill at 32K: ~3,000 tok/s
- GSM8K: 99/100

Links: [Hugging Face](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) (from [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash)) · [bench card](../../benchmarks/2026-12-04/Hy4-Flash-BENCH-CARD.md) · [3.0.2.5 kernel A/B](../../benchmarks/2026-12-06/README.md)

## Rows

Setup picks the row from your cards. One to three cards are refused.

| Profile | Hardware | Status | 262K sessions |
|---|---|---|---|
| `hy4flash-quad-3090` | 4 x RTX 3090, P2P, TP2 x PP2 + EP | testing | 2 |
| `hy4flash-octo-3090`, `-48g` rows | 8 x RTX 3090; 4 or 8 x 48 GB Ada | profiles only | - |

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
| `--swarm` | Experimental: 16 seats instead of 8 (quad 3090 row only) |
| `--ple-store disk` | Map Engram tables from the pack instead of pinning them |

Layout flags (`--tp`, `--spec`, `--ple`, `--context`) are fixed by the row.

## Host needs

| | FP8 Engram pack | BF16 Engram pack |
|---|---|---|
| Disk | ~142 GiB | ~200 GiB |
| RAM pinned / available before start | 60 / 140 GiB | 118 / 198 GiB |

`merlin doctor` fails a host below the need; `PLE_STORE=disk` needs only the processes' RAM. First boot compiles kernels (~7 min).

## Using it

- Thinking: default effort `high`; send `"chat_template_kwargs": {"reasoning_effort": "no_think"}` to turn it off per request.
- Text only: no images.
- Known limits: [CHANGELOG](../../docs/CHANGELOG.md#known-limits).

## Licence

Tencent Hy License 1.0 (text in [`licenses/`](licenses/)). Engine: Apache-2.0 ([LICENSE](../../LICENSE)).
