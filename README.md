<!-- Modified by the Merlin project; see NOTICE. -->
<div align="center">

<img src="docs/images/merlin-hero.svg" alt="Merlin: open models at up to 1M context on consumer GPUs" width="100%">

[![vLLM](https://img.shields.io/badge/based_on-vLLM_0.35.0-30A2FF)](https://github.com/vllm-project/vllm/tree/v0.35.0)
[![GPUs](https://img.shields.io/badge/GPUs-Ampere_·_Ada-76B900?logo=nvidia&logoColor=white)](#hardware)
[![Context](https://img.shields.io/badge/context-262K%E2%80%931M-ffb000)](#models)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-lightgrey)](LICENSE)
[![Support](https://img.shields.io/badge/support-Ko--fi-FF5E5B?logo=kofi&logoColor=white)](https://ko-fi.com/halt95)
[![Discord](https://img.shields.io/badge/discord-join_the_community-5865F2?logo=discord&logoColor=white)](https://discord.gg/jVDYAwdGzt)

**[Quick start](#quick-start) · [Models](#models) · [Features](#features) · [Performance](#performance) · [Hardware](#hardware) · [How to serve](docs/how-to-serve.md) · [Changelog](docs/CHANGELOG.md)**

</div>

<br>

Merlin is a serving engine for open models on NVIDIA Ampere and Ada GPUs, at native context windows with large KV pools.
Qwen4-35B-A3B, Flash-Next, Qwen3.8-27B, Nemotron 3.5 Super VL, Ornith 1.5, Hy4 Flash and Inkling 2 Mini run behind one
OpenAI-compatible API, with vision, reasoning and tool calling. It is built on [vLLM](https://github.com/vllm-project/vllm),
with Merlin's own stack on top: its quantisation recipes and checkpoints, MTP and DFlash2 speculative decoding, KV caches in
host RAM, a launcher with measured per-GPU profiles, and the kernels and fixes behind them. Install: `./setup.sh` (it starts
the server); afterwards `venv/bin/merlin serve <model> <model-folder>`.

**New in [3.0.3.0](docs/CHANGELOG.md#merlin-3030)** (released 2026-12-15, published 2026-12-16; vLLM 0.35.0):

- Qwen4-35B-A3B: DFlash2 on every row, 24 concurrent requests by default on the tested 2x and quad P2P rows (32 with `--swarm`; the quad no-P2P PP4 row defaults to 32), and a new default pack: Merlin's own rotated-GPTQ W4A16 recipe with Qwen's 2026-12-07 MTP head (long-context KLD x0.83 to x0.86 of the previous pack).
- The abliterated Qwen4 lane (Huihui's model on the rotated pack).
- A script guard on by default: no stray CJK text in English requests (it masks CJK, Hiragana, Katakana and Hangul tokens in thinking and answers; `MERLIN_SCRIPT_GUARD=off` turns it off, `merlin_script: "off"` in `vllm_xargs` for one request, see the [options table](docs/CHANGELOG.md#3030-new-flags-and-environment-variables)).
- DFlash2 `--swarm` for Flash-Next on four RTX 3090 (opt-in); a KV RAM cache on Qwen4 DFlash2; an experimental NVMe KV cache.

## Quick start

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh
```

Setup checks your GPUs, suggests a model, shows each download and its size, then serves on `127.0.0.1:8000`
(8100 for the 27B and ThinkingCap). Nothing is installed system-wide; run it again to restart.
Pick a model with `./setup.sh --model <name>` (names [below](#models)).
More in [How to serve](docs/how-to-serve.md).

Manual install and wheel pins: [Setup](docs/SETUP.md).

## Models

| Model | Size | GPUs | `--model` | Page |
|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) | 35B-A3B MoE | 2 / 4 | `qwen4-35b-a3b` | [page](docs/merlin/qwen4.md) |
| [Qwen4-35B-A3B-abliterated](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin) | 35B-A3B MoE | 2 / 4 | `qwen4-35b-a3b-abliterated` | [page](models/qwen4-35b-a3b-abliterated/README.md) |
| [Flash-Next](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `flash-next` | [page](models/flash-next/README.md) |
| [Swift1.5](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `swift1.5` | [page](models/swift1.5/README.md) |
| [Swift1.5-Huihui](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `swift1.5-huihui` | [page](models/swift1.5-huihui/README.md) |
| [Hy4 Flash](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) | 220B-A12B MoE | 4 | `hy4flash` | [page](models/hy4flash/README.md) |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | MoE | 1 / 2 / 4 | `inkling2-mini` | [page](models/inkling2-mini/README.md) |
| [Qwen3.8-27B](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin) | 27B dense | 1 / 2 / 4 | `27b` | [page](models/qwen38-27b/README.md) |
| [ThinkingCap](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin) | 27B dense | 2 / 4 | `27b-thinkingcap` | [page](models/thinkingcap/README.md) |
| [Nemotron 3.5 Super VL](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) | 120B-A12B MoE | 4 | `nemotron-super-vl` | [page](models/nemotron-super-vl/README.md) |
| [Ornith 1.5](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin) | 122B-A10B MoE | 4 | `ornith1.5` | [page](models/ornith1.5/README.md) |

<sub>GPUs: RTX 3090 count. Other cards: see [Hardware](#hardware).</sub>

**Qwen4-35B family** (Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated; Merlin 3.0.3.0, DFlash2, 24 concurrent requests by default on the tested 2x and quad P2P rows)
- 4× RTX 3090: 284 / 268 tok/s one stream, 1,192 / 1,063 tok/s 8 at once, 1,481 / 1,431 tok/s with 24 at once, 4,644,803-token KV pool, 1M context.
- 2× RTX 3090: 271 / 274 tok/s one stream, 1,060 / 941 tok/s 8 at once, 1,074 / 1,057† tok/s with 24 at once, 1,477,361-token KV pool, 1M context.
- Plain `vllm serve` with tensor parallelism 2 warns and reports the fitted limit through `/v1/models`; an explicit `--max-model-len` is honoured.
- † The abliterated two-card 24-at-once cell was measured on the pre-release build and not repeated on the release build. The separate one-stream cells above are not a like-for-like comparison of the two packs: the paired back-to-back A/B reads the abliterated pack at -3.7 % at one stream and -4.6 % at 8 at once ([CHANGELOG](docs/CHANGELOG.md#3030-highlights)).
- [Page](docs/merlin/qwen4.md) · bench cards (3.0.3.0): [Qwen4-35B-A3B](benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md) · [Qwen4-35B-A3B-abliterated](benchmarks/2026-12-14/Qwen4-35B-A3B-abliterated-BENCH-CARD.md)

**Flash-Next family** (Flash-Next, Swift1.5, Swift1.5-Huihui)
- 4× RTX 3090: 178 / 180 / 178 tok/s one stream, 606 / 688 / 719 tok/s 8 at once, 262K context (from the November cards, on the 3.0.2.x engine).
- The 3.0.3.0 release bench (vLLM 0.35.0, Flash-Next MTP, 4× RTX 3090) read 170.7 tok/s one stream (-4 % against 178) and 493.8 tok/s 8 at once at 4K ([CHANGELOG](docs/CHANGELOG.md#3030-release-bench)). The 8-at-once readings are different workloads (4K requests against the card's 16K conversations), so 493.8 against 606 is not a like-for-like drop, but the card was not repeated on 3.0.3.0 either; read 606 as the older figure.
- Bench cards: [Flash-Next](models/flash-next/benchmarks/2026-11-27/BENCH-CARD.md) · [Swift1.5](models/swift1.5/benchmarks/2026-11-12/BENCH-CARD.md) · [Swift1.5-Huihui](models/swift1.5-huihui/benchmarks/2026-11-12/BENCH-CARD.md)

**Hy4 Flash**
- 4× RTX 3090: 112 tok/s one stream, 254 tok/s 8 at once, 262K context.
- [Page](models/hy4flash/README.md) · [bench card](benchmarks/2026-11-27/Hy4-Flash-BENCH-CARD.md)

**Inkling 2 Mini**
- 1× RTX 3090: 198 tok/s one stream, 165K context (164,608 tokens since 3.0.2.4; the 198 tok/s is from the November card).
- 2× RTX 3090: 294 tok/s one stream, 838 tok/s 8 at once, 1M context.
- 4× RTX 3090: 367 tok/s one stream, 1,153 tok/s 8 at once, 1M context.
- [Page](models/inkling2-mini/README.md) · bench cards: [1×](models/inkling2-mini/benchmarks/2026-11-27/BENCH-CARD.md) · [2×](models/inkling2-mini/benchmarks/2026-11-27/TP2-BENCH-CARD.md) · [4×](models/inkling2-mini/benchmarks/2026-11-27/TP4-BENCH-CARD.md)

**Qwen3.8-27B family** (Qwen3.8-27B, ThinkingCap)
- 1× RTX 3090: 131 tok/s one stream, 262K context.
- 2× RTX 3090: 248 / 244 tok/s one stream, 740 / 731 tok/s 8 at once, 262K context.
- 4× RTX 3090: 316 / 287 tok/s one stream, 1,012 / 997 tok/s 8 at once, 262K context.
- Bench cards: [Qwen3.8-27B](models/qwen38-27b/benchmarks/2026-11-21/BENCH-CARD.md) · [ThinkingCap](models/thinkingcap/benchmarks/2026-11-21/BENCH-CARD.md)

**Nemotron 3.5 Super VL**
- 4× RTX 3090: 105 tok/s one stream, 444 tok/s 8 at once, 1M context.
- [Bench card](models/nemotron-super-vl/benchmarks/2026-11-12/BENCH-CARD.md)

**Ornith 1.5**
- 4× RTX 3090: 152 tok/s one stream, 522 tok/s 8 at once, 262K context.
- [Bench card](models/ornith1.5/benchmarks/2026-11-21/BENCH-CARD.md)

<sub>RTX 3090 at 220 W with P2P. One stream at a ~4K prompt, thinking on. "8 at once" differs by family: on Qwen4 it is the summed decode of eight concurrent 4K requests (24 at once: 24 concurrent 4K prompts); on every other family it is the card's test of eight 16K conversations followed by 512-token follow-ups sent together. The two are not comparable. Context is the longest served. Figures are from the linked bench cards (Qwen4: the [3.0.3.0 cards](benchmarks/2026-12-14/README.md)); Flash-Next, 27B and Hy4 are from earlier cards, with 3.0.3.0 spot readings in the [release bench](docs/CHANGELOG.md#3030-release-bench). One-stream cells are medians of a few prompts.</sub>

## Features

- **More context in the same VRAM:** embedding tables live in host RAM, so the cards hold more KV cache.
- **FP8 KV cache on Ampere,** with our own kernels for cards without native FP8.
- **Built for agents:** follow-up turns resume from cache, even with more conversations open than the cache holds.
- **Speculative decoding on by default:** DFlash2 on both Qwen4-35B-A3B lanes (default and abliterated); MTP on the Flash-Next and 27B families.
- **KV RAM cache:** evicted prefixes stay in host RAM and are restored on the next turn.
- **Swarm mode:** a higher session cap, backed by the KV RAM cache.
- **Vision, reasoning and tool calling** on every model except Hy4 Flash (text only).
- **One command:** `venv/bin/merlin serve <model> <model-folder>` picks the layout for your GPUs (`./setup.sh` runs it for you).

Every option: [How to serve](docs/how-to-serve.md) · [CHANGELOG](docs/CHANGELOG.md).

## Performance

<img src="docs/images/performance.svg" alt="Single-stream decode and cold prefill speed from 4K to 262K context, plus 1M for Qwen4-35B-A3B (2x and 4x): the default Qwen4-35B-A3B lane (2x and 4x RTX 3090) and the other model families; the abliterated Qwen4 lane is not in the graphic" width="100%">

**Bench cards** (the newest is 3.0.3.0; the other figures on this page come from these cards): [3.0.3.0](benchmarks/2026-12-14/README.md) ([Qwen4-35B-A3B](benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md), [Qwen4-35B-A3B-abliterated](benchmarks/2026-12-14/Qwen4-35B-A3B-abliterated-BENCH-CARD.md)) · [3.0.2.5](benchmarks/2026-12-06/README.md) · [3.0.2.4](benchmarks/2026-12-04/README.md) · [3.0.2.3](benchmarks/2026-11-27/README.md) · [3.0.2.2](benchmarks/2026-11-21/README.md) · [3.0.2.1](benchmarks/2026-11-12/README.md)

## Hardware

| GPUs | Status |
|---|---|
| 4× RTX 3090 | 🟢 Tested · 🟡 Hy4 Flash, Inkling 2 Mini testing |
| 2× RTX 3090 | 🟢 Tested · 🟡 Inkling 2 Mini testing |
| 1× RTX 3090 | 🟢 Tested · 🟡 Inkling 2 Mini testing |
| 4× RTX 3090 without P2P | 🟠 Partly tested |
| 4× RTX 4090, 2× / 4× CMP 170HX | 🟡 Testing on cloud-hosted cards |
| 8× RTX 3090, 48 GB Ada, A100, A30, 20 GB cards | ⚫ Profiles only |

Detail per model and layout: [hardware matrix](docs/merlin/hardware-matrix.md). [gpu-unlock](docs/merlin/hardware-matrix.md#optional-host-upgrade-gpu-unlock-geforce-ga102) is optional. P2P ([aikitoria's driver](https://github.com/aikitoria/open-gpu-kernel-modules)) is optional too, except for the Qwen4-35B-A3B lanes (including the abliterated one), whose 2x RTX 3090 rows need it. Four cards also have no-P2P Qwen4 rows (partly tested); two cards without P2P have no profile ([Qwen4 page](docs/merlin/qwen4.md)).

## Requirements

| | |
|---|---|
| OS | Linux x86-64, glibc 2.34 or newer |
| Driver | NVIDIA R580 or later (CUDA 13) |
| Python | 3.13 with [uv](https://docs.astral.sh/uv/) |
| Compiler | GCC 11+ (release wheel) · GCC 13+ (`--from-source`) |
| Tools | GNU `patch` and `flock` (`sudo apt install patch util-linux`) |

| Model | Host RAM | Checkpoint |
|---|---|---|
| Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated | 69 GiB | 42 GiB |
| Flash-Next, Swift1.5, Swift1.5-Huihui | 96 GiB | 115 GiB |
| Hy4 Flash | 140 GiB | 142 GiB |
| Inkling 2 Mini | — | 19 GiB |
| Qwen3.8-27B, ThinkingCap | — | 16 GiB |
| Nemotron 3.5 Super VL | — | 68 GiB |
| Ornith 1.5 | — | 66 GiB |

<sub>— : not measured.</sub>

The Checkpoint column is the model download alone. A fresh install also needs about 15 GiB for the engine (wheel, uv's package cache, the new venv), plus the DFlash2 drafter where it is used (0.79 GB for Qwen4, where it is the default; about 1.2 GB for Flash-Next, Swift1.5 and Swift1.5-Huihui with `--spec dflash2`), on one filesystem unless you pick another models folder. The default Qwen4 pack with its drafter is 43 GiB and a fresh install needs about 58 GiB; `./setup.sh` checks free space before it downloads.

`venv/bin/merlin doctor` checks your system. Other packs: each model's page.

## Credits

**Models:** [Qwen](https://huggingface.co/Qwen) · [UkisAI](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) · [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated) · [BottleCap AI](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B) ·
[NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) · [Tencent](https://huggingface.co/tencent/Hy4-flash) · [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [ornith-ai](https://huggingface.co/ornith-ai/Ornith-1.5-122B)

Built on [vLLM](https://github.com/vllm-project/vllm) and the open-source work listed in [CREDITS.md](CREDITS.md).

## Support

If Merlin saves you time, you can support it on [Ko-fi](https://ko-fi.com/halt95).

## Licence

Engine: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Each model keeps its own licence; see its page.
