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

Merlin is a [vLLM](https://github.com/vllm-project/vllm) fork tuned for NVIDIA Ampere and Ada GPUs. It serves fifteen open
models at long context (262K, up to 1M) on one to four RTX 3090s, behind one OpenAI-compatible API with vision, reasoning
and tool calling. One install, one command, pre-tuned profiles for the GPUs it finds.

**New in [3.0.3.3](docs/CHANGELOG.md#merlin-3033)** (2026-12-25, vLLM 0.35.0):

- Hy4.1 Flash (Tencent): 220B on four RTX 3090 with the DFly2.1 drafter and a 262K context.
- **Images on Hy4.1 Flash and Hy4 Flash,** as an option: `VISION=1`, off by default. Up to 8 megapixels per picture; text is then slower (about 4 % with one request, about 10 % with eight at once). Not together with `--swarm` or the KV RAM cache.
- **Hy4.1 Flash `--swarm`:** 16 concurrent requests instead of 8, backed by the KV RAM cache (experimental).
- **Muse Glimmer `--swarm`:** 32 concurrent requests on four RTX 3090, backed by the KV RAM cache (experimental). It sets the cache to `96g` and uses a smaller KV pool (6,491,646 tokens). It serves more requests at once, hardly more per second.
- **NemoChonk `--swarm`:** 24 concurrent requests on four RTX 3090 (experimental). It switches on the KV RAM cache at 32g and uses a slightly smaller KV pool (about 3.33 million tokens).

## Quick start

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh
```

Setup checks your GPUs, suggests a model, shows each download and its size, then serves on `127.0.0.1:8000`
(8100 for Qwen3.8-27B and its ThinkingCap). Nothing is installed system-wide; run it again to restart.
Pick a model with `./setup.sh --model <name>` (names [below](#models)).
More in [How to serve](docs/how-to-serve.md).

Manual install and wheel pins: [Setup](docs/SETUP.md).

## Models

| Model | Size | GPUs | `--model` | Page |
|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) | 35B-A3B MoE | 2 / 4 | `qwen4-35b-a3b` | [page](models/qwen4-35b-a3b/README.md) |
| [Qwen4-35B-A3B-abliterated](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin) | 35B-A3B MoE | 2 / 4 | `qwen4-35b-a3b-abliterated` | [page](models/qwen4-35b-a3b-abliterated/README.md) |
| [ThinkingCap-Qwen4-35B-A3B](https://huggingface.co/halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin) | 35B-A3B MoE | 2 / 4 | `qwen4-35b-a3b-thinkingcap` | [page](models/qwen4-35b-a3b-thinkingcap/README.md) |
| [Flash-Next](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `flash-next` | [page](models/flash-next/README.md) |
| [Swift1.5](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `swift1.5` | [page](models/swift1.5/README.md) |
| [Swift1.5-Huihui](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `swift1.5-huihui` | [page](models/swift1.5-huihui/README.md) |
| [Qwen3.8-27B](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin) | 27B dense | 1 / 2 / 4 | `27b` | [page](models/qwen38-27b/README.md) |
| [ThinkingCap](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin) | 27B dense | 2 / 4 | `27b-thinkingcap` | [page](models/thinkingcap/README.md) |
| [Nemotron 3.5 Super VL](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) | 120B-A12B MoE | 4 | `nemotron-super-vl` | [page](models/nemotron-super-vl/README.md) |
| [Ornith 1.5](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin) | 122B-A10B MoE | 4 | `ornith1.5` | [page](models/ornith1.5/README.md) |
| [Hy4.1 Flash](https://huggingface.co/halt95/Hy4.1-flash-W4A16-Merlin) | 220B-A12B MoE | 4 | `hy4.1flash` | [page](models/hy4.1flash/README.md) |
| [Hy4 Flash](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) | 220B-A12B MoE | 4 | `hy4flash` | [page](models/hy4flash/README.md) |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | MoE | 1 / 2 / 4 | `inkling2-mini` | [page](models/inkling2-mini/README.md) |
| [NemoChonk Nano 95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 95B-A7B MoE | 4 | `nemochonk` | [page](models/nemochonk/README.md) |
| [Muse Glimmer 1.5](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin) | 30B dense | 2 / 4 | `muse-glimmer` | [page](models/muse-glimmer/README.md) |

<sub>GPUs: RTX 3090 count. Other cards: see [Hardware](#hardware).</sub>

**Qwen4 family** (Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated, ThinkingCap-Qwen4-35B-A3B; DFlash2, 24 concurrent requests by default on the tested 2x and quad P2P rows)
- 4× RTX 3090: 284 / 268 / 253 tok/s one stream, 1,192 / 1,063 / 1,012 tok/s 8 at once, 1,481 / 1,431 / 1,339 tok/s with 24 at once, 4,644,803-token KV pool, 1M context.
- 2× RTX 3090: 271 / 274 / 242 tok/s one stream, 1,060 / 941 / 881 tok/s 8 at once, 1,074 / 1,057 / 992 tok/s with 24 at once, 1,477,361-token KV pool, 1M context.
- Qwen4-35B-A3B and the abliterated lane carry their 3.0.3.0 figures; ThinkingCap-Qwen4-35B-A3B is measured on 3.0.3.1.
- Plain `vllm serve` with tensor parallelism 2 warns and reports the fitted limit through `/v1/models`; an explicit `--max-model-len` is honoured.
- Bench cards: [Qwen4-35B-A3B](benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md) · [Qwen4-35B-A3B-abliterated](benchmarks/2026-12-14/Qwen4-35B-A3B-abliterated-BENCH-CARD.md) · [ThinkingCap-Qwen4-35B-A3B](benchmarks/2026-12-21/ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md)

**NemoChonk Nano 95B-A7B** (MTP)
- 4× RTX 3090: 170 tok/s one stream, 632 tok/s 8 at once, 3,393,797-token KV pool, 1M context.
- Bench card: [NemoChonk Nano 95B-A7B](benchmarks/2026-12-21/NemoChonk-Nano-95B-A7B-BENCH-CARD.md)

**Muse Glimmer 1.5 30B** (DFlash2)
- 2× RTX 3090: 303.3 tok/s one stream, 886.6 tok/s 8 at once, KV pool of 2,360,018 tokens, 1M context.
- 4× RTX 3090: 314.4 tok/s one stream, 975.0 tok/s 8 at once, KV pool of 7,860,528 tokens, 1M context.
- Bench card: [Muse Glimmer 1.5](benchmarks/2026-12-24/Muse-Glimmer-1.5-30B-BENCH-CARD.md)

**Flash-Next family** (Flash-Next, Swift1.5, Swift1.5-Huihui)
- 4× RTX 3090: 178 / 180 / 178 tok/s one stream, 606 / 688 / 719 tok/s 8 at once, 262K context.
- Bench cards: [Flash-Next](benchmarks/2026-11-27/Flash-Next-BENCH-CARD.md) · [Swift1.5](benchmarks/2026-11-12/Swift1.5-BENCH-CARD.md) · [Swift1.5-Huihui](benchmarks/2026-11-12/Swift1.5-Huihui-BENCH-CARD.md)

**Qwen3.8-27B / ThinkingCap**
- 1× RTX 3090: 131 tok/s one stream, 262K context.
- 2× RTX 3090: 248 / 244 tok/s one stream, 740 / 731 tok/s 8 at once, 262K context.
- 4× RTX 3090: 316 / 287 tok/s one stream, 1,012 / 997 tok/s 8 at once, 262K context.
- Bench cards: [Qwen3.8-27B](benchmarks/2026-11-21/Qwen3.8-27B-BENCH-CARD.md) · [ThinkingCap](benchmarks/2026-11-21/ThinkingCap-BENCH-CARD.md)

**Nemotron 3.5 Super VL / Ornith 1.5**
- 4× RTX 3090: 105 / 152 tok/s one stream, 444 / 522 tok/s 8 at once, 1M / 262K context.
- Bench cards: [Nemotron 3.5 Super VL](benchmarks/2026-11-12/Super-VL-BENCH-CARD.md) · [Ornith 1.5](benchmarks/2026-11-21/Ornith-1.5-BENCH-CARD.md)

**Hy4.1 Flash** (DFly2.1)
- 4× RTX 3090: 133.2 tok/s one stream, 404.2 tok/s 8 at once, 609,398-token KV pool, 262K context.
- Bench card: [Hy4.1 Flash](benchmarks/2026-12-24/Hy4.1-Flash-BENCH-CARD.md)

**Hy4 Flash**
- 4× RTX 3090: 112 tok/s one stream, 254 tok/s 8 at once, 609,398-token KV pool, 262K context.
- Bench card: [Hy4 Flash](benchmarks/2026-11-27/Hy4-Flash-BENCH-CARD.md)

**Inkling 2 Mini**
- 1× RTX 3090: 198 tok/s one stream, 139K context.
- 2× RTX 3090: 294 tok/s one stream, 838 tok/s 8 at once, 1M context.
- 4× RTX 3090: 367 tok/s one stream, 1,153 tok/s 8 at once, 1M context.
- Bench cards: [Inkling 2 Mini 1×](benchmarks/2026-11-27/Inkling-2-Mini-BENCH-CARD.md) · [Inkling 2 Mini 2×](benchmarks/2026-11-27/Inkling-2-Mini-TP2-BENCH-CARD.md) · [Inkling 2 Mini 4×](benchmarks/2026-11-27/Inkling-2-Mini-TP4-BENCH-CARD.md)

<sub>RTX 3090 at 220 W with P2P. One stream at a ~4K prompt, thinking on; 8 at once is the summed decode of eight concurrent 4K requests (Qwen4's 24 at once: 24 concurrent 4K prompts; Hy4.1 Flash: eight 16K conversations); context is the longest served. Figures are from the linked bench cards (ThinkingCap-Qwen4-35B-A3B and NemoChonk: the [3.0.3.1 cards](benchmarks/2026-12-21/README.md), except NemoChonk's KV pool, which is 3.0.3.2's; Muse Glimmer: the [3.0.3.2 card](benchmarks/2026-12-24/README.md); Hy4.1 Flash: the [3.0.3.3 card](benchmarks/2026-12-24/Hy4.1-Flash-BENCH-CARD.md); Qwen4: the [3.0.3.0 cards](benchmarks/2026-12-14/README.md)); Flash-Next, 27B and Hy4 Flash are from earlier cards. One-stream cells are medians of a few prompts.</sub>

## Features

- **More context in the same VRAM:** embedding tables live in host RAM, so the cards hold more KV cache.
- **FP8 KV cache on Ampere,** with our own kernels for cards without native FP8.
- **Built for agents:** follow-up turns resume from cache, even with more conversations open than the cache holds.
- **Speculative decoding on by default:** DFlash2 on the Qwen4-35B-A3B lanes (default, abliterated and ThinkingCap), with lookup drafting for repeated text, and on Muse Glimmer; MTP on the Flash-Next and 27B families and NemoChonk; DFly2.1 on Hy4.1 Flash and DFly2 on Hy4 Flash.
- **KV RAM cache:** evicted prefixes stay in host RAM and are restored on the next turn.
- **Swarm mode:** a higher session cap, backed by the KV RAM cache.
- **Vision, reasoning and tool calling** on every model, plus video on Muse Glimmer. On Hy4.1 Flash and Hy4 Flash images are [off until switched on](docs/how-to-serve.md#pictures-on-hy4-flash-and-hy41-flash).
- **One command:** `merlin serve <model>` picks the layout for your GPUs.

Every option: [How to serve](docs/how-to-serve.md) · [CHANGELOG](docs/CHANGELOG.md).

## Performance

<img src="docs/images/performance.svg" alt="Single-stream decode and cold prefill speed from 4K to 262K context, and 1M where measured: the Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated and ThinkingCap-Qwen4-35B-A3B lanes and Muse Glimmer 1.5 (2x and 4x RTX 3090), Hy4.1 Flash (4x RTX 3090), the other model families, and NemoChonk Nano 95B-A7B (4x RTX 3090)" width="100%">

**Bench cards** (the newest is 3.0.3.3; the other figures on this page come from these cards): [3.0.3.3](benchmarks/2026-12-24/README.md) ([Hy4.1 Flash](benchmarks/2026-12-24/Hy4.1-Flash-BENCH-CARD.md)) · [3.0.3.2](benchmarks/2026-12-24/README.md) ([Muse Glimmer 1.5](benchmarks/2026-12-24/Muse-Glimmer-1.5-30B-BENCH-CARD.md)) · [3.0.3.1](benchmarks/2026-12-21/README.md) ([ThinkingCap-Qwen4-35B-A3B](benchmarks/2026-12-21/ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md), [NemoChonk Nano 95B-A7B](benchmarks/2026-12-21/NemoChonk-Nano-95B-A7B-BENCH-CARD.md)) · [3.0.3.0](benchmarks/2026-12-14/README.md) ([Qwen4-35B-A3B](benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md), [Qwen4-35B-A3B-abliterated](benchmarks/2026-12-14/Qwen4-35B-A3B-abliterated-BENCH-CARD.md)) · [3.0.2.5](benchmarks/2026-12-06/README.md) · [3.0.2.4](benchmarks/2026-12-04/README.md) · [3.0.2.3](benchmarks/2026-11-27/README.md) · [3.0.2.2](benchmarks/2026-11-21/README.md) · [3.0.2.1](benchmarks/2026-11-12/README.md)

## Hardware

| GPUs | Status |
|---|---|
| 4× RTX 3090 | 🟢 Tested · 🟡 Hy4.1 Flash, Hy4 Flash, Inkling 2 Mini testing |
| 2× RTX 3090 | 🟢 Tested · 🟡 Inkling 2 Mini testing |
| 1× RTX 3090 | 🟢 Tested · 🟡 Inkling 2 Mini testing |
| 4× RTX 3090 without P2P | 🟠 Partly tested |
| 4× RTX 4090, 2× / 4× CMP 170HX | 🟡 Testing on cloud-hosted cards |
| 8× RTX 3090, 48 GB Ada, A100, A30, 20 GB cards | ⚫ Profiles only |

Detail per model and layout: [hardware](docs/merlin/hardware-matrix.md) · [all profiles](docs/merlin/hardware-profiles.md). P2P ([aikitoria's driver](https://github.com/aikitoria/open-gpu-kernel-modules))
and [gpu-unlock](docs/merlin/hardware-matrix.md#optional-host-upgrade-gpu-unlock-geforce-ga102) are optional. The tested 2x and 4x RTX 3090 profiles of Qwen4-35B-A3B (the abliterated and ThinkingCap packs included) and Muse Glimmer use P2P; without it, setup picks a separate profile for two or four cards, which is slower and untested ([Qwen4 page](models/qwen4-35b-a3b/README.md)). Hy4.1 Flash on four cards without P2P gets a profile of its own too, untested.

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
| Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated, ThinkingCap-Qwen4-35B-A3B | about 40 GiB with the FP8 table, 59 GiB with BF16 (computed) | 42 GiB |
| Flash-Next, Swift1.5, Swift1.5-Huihui | 96 GiB | 115 GiB |
| Qwen3.8-27B, ThinkingCap | — | 16 GiB |
| Nemotron 3.5 Super VL | — | 68 GiB |
| Ornith 1.5 | — | 66 GiB |
| Hy4.1 Flash | 140 GiB | 142 GiB |
| Hy4 Flash | 140 GiB | 142 GiB |
| Inkling 2 Mini | — | 19 GiB |
| NemoChonk Nano 95B-A7B | 18.5 GiB | 59 GiB |
| Muse Glimmer 1.5 | 20.4 GiB on two cards, 31.5 GiB on four | 19 GiB |

<sub>— : not measured.</sub>

The Checkpoint column is the model download alone. A fresh install also needs about 15 GiB for the engine (wheel, uv's package cache, the new venv), plus the DFlash2 drafter where it is used (0.7 GiB for Qwen4, where it is the default; about 1.1 GiB for Flash-Next, Swift1.5 and Swift1.5-Huihui with `--spec dflash2`, about 5.2 GiB for Muse Glimmer), on one filesystem unless you pick another models folder. The default Qwen4 pack with its drafter is 43 GiB and a fresh install needs about 58 GiB; `./setup.sh` checks free space before it downloads.

`merlin doctor` checks your system. Other packs: each model's page.

## Credits

**Models:** [Qwen](https://huggingface.co/Qwen) · [UkisAI](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) · [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated) · BottleCap AI ([27B](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B), [Qwen4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B)) ·
[NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) · Tencent ([Hy4.1](https://huggingface.co/tencent/Hy4.1-flash), [Hy4](https://huggingface.co/tencent/Hy4-flash)) · [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [ornith-ai](https://huggingface.co/ornith-ai/Ornith-1.5-122B) · [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)

Built on [vLLM](https://github.com/vllm-project/vllm) and the open-source work listed in [CREDITS.md](CREDITS.md).

## Support

If Merlin saves you time, you can support it on [Ko-fi](https://ko-fi.com/halt95).

## Licence

Engine: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Each model keeps its own licence; see its page.
