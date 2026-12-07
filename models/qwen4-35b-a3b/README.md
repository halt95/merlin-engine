# Qwen4-35B-A3B · Merlin 3.0.2.5

Official Qwen 4 MoE, W4A16 pack, FP8 KV, 1M context, 8 MP images.
Tested on 2 x and 4 x RTX 3090 with P2P (`nvidia-smi topo -p2p r`).

```bash
./setup.sh --model qwen4-35b-a3b        # installs, downloads, verifies, serves
```

Headline numbers, 2 x RTX 3090 (`fn-qwen4-35b-2x3090`, DFlash2 default), Merlin 3.0.2.5:

- One stream at 4K: ~275 tok/s; 8 streams at 4K: ~1,097 tok/s
- 10 coding agents: ~765 tok/s
- First token for a 32K prompt: 3.6 s
- GSM8K: 99/100

Links: [Hugging Face](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) · [3.0.2.5 bench card](../../benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md) · [Qwen4 page](../../docs/merlin/qwen4.md) · [hardware matrix](../../docs/merlin/hardware-matrix.md)

## Rows

| Row | Hardware | Status |
|---|---|---|
| `fn-qwen4-35b-2x3090` | 2 x RTX 3090, TP2 | tested, default |
| `fn-qwen4-35b-quad-3090` | 4 x RTX 3090, TP2xPP2 | tested, default |
| `fn-qwen4-35b-quad-3090-tp4` | 4 x RTX 3090, TP4 | tested, opt-in |

`merlin serve` picks the row for your cards. `merlin list qwen4-35b-a3b` shows all profiles.

## Step by step

```bash
venv/bin/merlin pull qwen4-35b-a3b --models-dir "$HOME/models/qwen4-35b-a3b"
venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b"
```

`merlin pull` downloads, verifies and stamps the pack; for other copies run `venv/bin/merlin verify <dir> --checkpoint qwen4-35b-a3b`.

## Options

| Option | Effect |
|---|---|
| `--ple bf16` (setup, pull, verify) | BF16 table pack (61.4 GiB vs 42.3 GiB) |
| `PLE_TABLE=bf16` | Same, on `merlin serve` (serve has no `--ple bf16`) |
| `--ple-store disk` | Experimental: n-gram table on local NVMe, frees about 19 GiB host RAM |
| `--spec mtp` | Opt out of DFlash2, use MTP |
| `--profile <id>` | Named row |
| `--tp 4` | TP4, expert parallelism off (opt-in) |
| `--swarm` | 16 seats on the 2-card row, 24 on the 4-card row |

Reasoning effort defaults to high (xhigh, high, low, off); `thinking: 0` turns it off.

## Known limits

- TP4 (`--tp 4`, expert parallelism off) is opt-in, tested on 4 x RTX 3090; TP4 with expert parallelism, and TP above 4, are refused.
- `--swarm` is refused on other Qwen4 rows.
- DFlash2 is the default on the two tested rows; `merlin pull` downloads the drafter.

## Licence

Base model [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) is Apache-2.0; the pack is a quantised derivative under the same licence (texts in [`licenses/`](licenses/)). The engine is Apache-2.0 ([LICENSE](../../LICENSE)).
