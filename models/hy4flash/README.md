# Hy4 Flash · Merlin 3.0.3.0

Tencent Hy4 Flash (220B MoE, text only), W4A16 on 4× RTX 3090. **Status: testing.**

```bash
./setup.sh --model hy4flash        # checks the host, downloads and verifies the pack, picks the row, serves on :8000
```

Headline numbers, 4× RTX 3090 (`hy4flash-quad-3090`):

- 112 tok/s one stream, 254 tok/s 8 at once, 262K context ([bench card](../../benchmarks/2026-11-27/Hy4-Flash-BENCH-CARD.md), 3.0.2.3; thinking on)
- Thinking off on the same card: 77.7 / 78.5 / 79.3 tok/s at about 4K / 130K / 262K; real-text decode 86.5 / 83.4 / 80.4 tok/s at 32K / 131K / 258K
- GSM8K-100: 98 with the 3.0.2.5 kernels ([kernel A/B](../../benchmarks/2026-12-06/README.md))
- 8× / 4× RTX 3090 (24 GB `sm_86`, 225 W) 3.0.3.0 profile qualification (`hy4flash-octo-3090`, `-quad-3090-1m`, `-quad-3090-nop2p`): [sm_86 3090 bench card](benchmarks/2026-12-08-sm86-3090/BENCH-CARD.md)

Links: [Hugging Face](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) (from [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash))

## Rows

Setup picks the row from your cards. One to three cards are refused.

| Profile | Hardware | Status | 262K / 1M sessions |
|---|---|---|---|
| `hy4flash-quad-3090` | 4 x RTX 3090, P2P, TP2 x PP2 + EP | testing | 2 / - |
| `hy4flash-quad-3090-1m` | 4 x RTX 3090, P2P, TP2 x PP2 + EP (two-pool 1M opt-in) | testing | 3 / 1 |
| `hy4flash-quad-3090-nop2p` | 4 x RTX 3090, no P2P, TP2 x PP2 + EP | testing | 2 / - |
| `hy4flash-octo-3090` | 8 x RTX 3090, P2P, TP4 x PP2 + EP | testing | 10 / 3 |
| `hy4flash-quad-3090-seats16`, `hy4flash-4x48g-tp2pp2-sm89`, `hy4flash-8x48g-tp4pp2-sm89` | 4 x RTX 3090 (16 seats); 4 or 8 x 48 GB Ada | untested | - |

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
| `--swarm` | Experimental: 16 concurrent requests instead of 8 (quad 3090 row only) |
| `--ple-store disk` | Map Engram tables from the pack instead of pinning them |
| `MERLIN_HY4_OCC_KERNELS=1` | Opt-in, off by default: high-occupancy sparse decode kernels and balanced split counts (GitHub #40) |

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
- Known limits: [3.0.3.0 known limits](../../docs/CHANGELOG.md#known-limits-in-3030), [3.0.2.4 known limits](../../docs/CHANGELOG.md#known-limits).

## Licence

Tencent Hy License 1.0 (text in [`licenses/`](licenses/)). Engine: Apache-2.0 ([LICENSE](../../LICENSE)).
