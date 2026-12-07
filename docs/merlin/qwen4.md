# Qwen4-35B-A3B on Merlin

Qwen's 35B mixture-of-experts model (`Qwen/Qwen4-35B-A3B`, Apache-2.0), quantised to INT4 experts, served on two or four RTX 3090s
with the DFlash2 drafter, a native 1M-token context and 8 MP images.

- **Hardware:** 2× or 4× RTX 3090 with P2P (`nvidia-smi topo -p2p r` must show `OK`). Other cards: [hardware matrix](hardware-matrix.md).
- **Install and serve:** `./setup.sh --model qwen4-35b-a3b`
- **2× RTX 3090:** ~275 tok/s one stream, ~1,097 tok/s at 8 streams, ~765 tok/s for 10 coding agents (4K prompts); 32K first token 3.6 s.
- **4× RTX 3090 (3.0.2.5):** the 4,096-token chunk gives +15 % one stream and +39 % at 8 streams over the 1,024 chunk; GSM8K equal.
- **Links:** [pack](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) · [bench card](../../benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md) · [hardware matrix](hardware-matrix.md)

## Install

```bash
./setup.sh --model qwen4-35b-a3b
```

Step by step, options and errors: [how to serve](../how-to-serve.md).

## The pack

Intel AutoRound recipe: routed experts INT4; attention, GDN, shared expert, `lm_head`, MTP head and vision tower BF16; KV FP8.

| Variant | Download | Host RAM | Select |
|---|---|---|---|
| FP8 PLE table (default) | 42.3 GiB, branch `main` | about 20 GiB | nothing |
| BF16 PLE table | 61.4 GiB, branch `ple-bf16` | about 39 GiB | `--ple bf16` (pull), `PLE_TABLE=bf16` (serve) |

Setup checks for 69 GiB (FP8) or about 88 GiB (BF16) of available host RAM.

## Rows

| Row | GPUs | Layout | Status |
|---|---|---|---|
| `fn-qwen4-35b-quad-3090` | 4× RTX 3090, P2P | TP2×PP2, 8 seats, DFlash2 | 🟢 tested |
| `fn-qwen4-35b-2x3090` | 2× RTX 3090, P2P | TP2, 10 seats, DFlash2 | 🟢 tested |
| `fn-qwen4-35b-quad-3090-tp4` | 4× RTX 3090, P2P | TP4, MTP, opt-in (`--tp 4`) | 🟢 tested |

- The row is picked from your cards; `--profile <id>` names another.
- Two RTX 3090s without P2P have no row; no single 20 or 24 GB card fits.
- TP4 (`--tp 4`, expert parallelism off) is opt-in, tested on 4× RTX 3090; TP4 with expert parallelism, and TP above 4, are refused.

## DFlash2 (default on the two tested rows)

RadixArk's block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GB, K=7). Setup and `merlin pull` download it beside the checkpoint.

| Option | Default | Effect |
|---|---|---|
| `--spec mtp` | off | use the MTP head instead (no drafter download) |
| `MERLIN_QWEN4_SUFFIX_DRAFT` | on | drafts from the request's own text (+50 % code edits) |
| `MERLIN_QWEN4_SUFFIX_WIDE` | off | wider suffix drafts; changes tokens |
| `MERLIN_QWEN4_DFLASH_ADAPTIVE_W` | off | adaptive verify width; needs `CHUNK=2048` |
| `SEQS`, `CHUNK` | 10 / 8 seats, 4,096 | seats and prefill chunk |
| `--swarm` | off | 16 seats on two cards, 24 on four (experimental) |

The drafter has no stated licence; Merlin does not redistribute it.

## Reasoning effort

Levels: `xhigh`, `high` (default), `low`, `off`. Set `reasoning_effort` per request; `thinking: false` also turns thinking off.

## Tokenizer and image processor

Merlin never runs the repository's custom code: it uses the tokenizer-compat tokenizer and Jinja chat template shipped with
the weights, and stock transformers image and video processors built from the checkpoint's configs.

## Quality

GSM8K-300, paired on 4× RTX 3090: 294/300 for the pack against 293/300 for the BF16 model (parity, not a lossless claim).

## Known limits

- DFlash2, suffix lookup and the 4,096 chunk can change greedy tokens; GSM8K was equal each time.
