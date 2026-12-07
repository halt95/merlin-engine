# Qwen4-35B-A3B on Merlin

Qwen's 35B mixture-of-experts model (`Qwen/Qwen4-35B-A3B`, Apache-2.0), quantised to INT4 experts, served on two or four RTX 3090s
with the DFlash2 drafter, a native 1M-token context and 8 MP images.

- **Hardware:** 2× or 4× RTX 3090 with P2P (`nvidia-smi topo -p2p r` must show `OK`). Other cards: [hardware matrix](hardware-matrix.md).
- **2× RTX 3090:** 275 tok/s one stream, 1,097 tok/s at 8 streams (4K prompts); 32K first token 3.6 s.
- **4× RTX 3090:** 281 tok/s one stream, 1,182 tok/s at 8 streams (4K prompts); 32K first token 2.15 s.
- **Links:** [pack](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) · [bench card](../../benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md) · [hardware matrix](hardware-matrix.md)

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

Intel AutoRound recipe: routed experts INT4; attention, GDN, shared expert, `lm_head`, MTP head and vision tower BF16; KV FP8.

| Variant | Download | Host RAM used | Select |
|---|---|---|---|
| FP8 PLE table (default) | 42.3 GiB, branch `main` | about 20 GiB | nothing |
| BF16 PLE table | 61.4 GiB, branch `ple-bf16` | about 39 GiB | `--ple bf16` (pull), `PLE_TABLE=bf16` (serve) |

Setup asks for 69 GiB (FP8) or about 88 GiB (BF16) of free host RAM.

## Profiles

| Profile | GPUs | Layout | Status |
|---|---|---|---|
| `fn-qwen4-35b-2x3090` | 2× RTX 3090, P2P | TP2, 10 concurrent requests, DFlash2 | 🟢 tested |
| `fn-qwen4-35b-quad-3090` | 4× RTX 3090, P2P | TP2×PP2, 8 concurrent requests, DFlash2 | 🟢 tested |
| `fn-qwen4-35b-quad-3090-tp4` | 4× RTX 3090, P2P | TP4, MTP, opt-in (`--tp 4`) | 🟢 tested |

- `merlin serve` picks the profile for your cards; `--profile <id>` names another; `merlin list qwen4-35b-a3b` shows all.
- Two RTX 3090s without P2P have no profile; no single 20 or 24 GB card fits.
- TP4 with expert parallelism, and TP above 4, are refused.

## Options

| Option | Default | Effect |
|---|---|---|
| `--spec mtp` | off | use the MTP head instead of DFlash2 (no drafter download) |
| `MERLIN_QWEN4_SUFFIX_DRAFT` | on | also drafts from the request's own text |
| `MERLIN_QWEN4_SUFFIX_WIDE` | off | wider suffix drafts; changes tokens |
| `MERLIN_QWEN4_DFLASH_ADAPTIVE_W` | off | adaptive verify width; needs `CHUNK=2048` |
| `SEQS` | 10 (2×), 8 (4×) | concurrent requests |
| `CHUNK` | 4,096 | prefill chunk, tokens |
| `--swarm` | off | 16 concurrent requests on 2×, 24 on 4× |
| `--ple-store disk` | off | experimental: table on local NVMe, less host RAM |

The DFlash2 drafter is RadixArk's (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GB); setup and `merlin pull` download it beside the checkpoint.
It has no stated licence; Merlin does not redistribute it.

## Reasoning effort

Levels: `xhigh`, `high` (default), `low`, `off`. Set `"reasoning_effort"` per request; `"reasoning_effort": "off"` turns thinking off.

## Tokenizer and image processor

Merlin never runs the repository's custom code: it uses the tokenizer-compat tokenizer and Jinja chat template shipped with
the weights, and stock transformers image and video processors built from the checkpoint's configs.

## Quality

GSM8K-100, greedy: 99 and 99 on 2× RTX 3090; 98, 98, 98 and 99 on 4× ([bench card](../../benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md)).

## Known limits

- DFlash2, suffix lookup and the 4,096 chunk can change greedy tokens.
- Without `merlin pull qwen4-35b-a3b` the drafter is missing and the DFlash2 profiles refuse to start.

## Licence

Base model [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) is Apache-2.0; the pack is a quantised derivative under the same licence (texts in [`models/qwen4-35b-a3b/licenses/`](../../models/qwen4-35b-a3b/licenses/)).
