<!-- Modified by the Merlin project; see NOTICE. -->
<div align="center">

<img src="docs/images/merlin-hero.svg" alt="Merlin: open models at up to 1M context on consumer GPUs" width="100%">

[![vLLM](https://img.shields.io/badge/based_on-vLLM_0.33.0-30A2FF)](https://github.com/vllm-project/vllm/tree/v0.33.0)
[![GPUs](https://img.shields.io/badge/GPUs-Ampere_·_Ada-76B900?logo=nvidia&logoColor=white)](#hardware)
[![Context](https://img.shields.io/badge/context-262K%E2%80%931M-ffb000)](#models)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-lightgrey)](LICENSE)
[![Support](https://img.shields.io/badge/support-Ko--fi-FF5E5B?logo=kofi&logoColor=white)](https://ko-fi.com/halt95)
[![Discord](https://img.shields.io/badge/discord-join_the_community-5865F2?logo=discord&logoColor=white)](https://discord.gg/jVDYAwdGzt)

**[Quick start](#quick-start) · [Models](#models) · [Features](#features) · [Performance](#performance) · [Hardware](#hardware) · [How to serve](docs/how-to-serve.md) · [Changelog](docs/CHANGELOG.md)**

</div>

<br>

Merlin is a [vLLM](https://github.com/vllm-project/vllm) fork tuned for NVIDIA Ampere and Ada GPUs. It serves ten open
models at long context (262K, up to 1M) on one to four RTX 3090s, behind one OpenAI-compatible API with vision, reasoning
and tool calling. One install, one command, pre-tuned profiles for the GPUs it finds.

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
| [Flash-Next](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `flash-next` | [page](models/flash-next/README.md) |
| [Swift1.5](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `swift1.5` | [page](models/swift1.5/README.md) |
| [Swift1.5-Huihui](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin) | 125B MoE | 4 | `swift1.5-huihui` | [page](models/swift1.5-huihui/README.md) |
| [Qwen3.8-27B](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin) | 27B dense | 1 / 2 / 4 | `27b` | [page](models/qwen38-27b/README.md) |
| [ThinkingCap](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin) | 27B dense | 2 / 4 | `27b-thinkingcap` | [page](models/thinkingcap/README.md) |
| [Nemotron 3.5 Super VL](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) | 120B-A12B MoE | 4 | `nemotron-super-vl` | [page](models/nemotron-super-vl/README.md) |
| [Ornith 1.5](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin) | 122B-A10B MoE | 4 | `ornith1.5` | [page](models/ornith1.5/README.md) |
| [Hy4 Flash](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) | 220B-A12B MoE | 4 | `hy4flash` | [page](models/hy4flash/README.md) |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | MoE | 1 / 2 / 4 | `inkling2-mini` | [page](models/inkling2-mini/README.md) |

<sub>GPUs: RTX 3090 count. Other cards: see [Hardware](#hardware).</sub>

**Qwen4-35B-A3B**
- 2× RTX 3090: 275 tok/s one stream, 1,097 tok/s 8 at once, 1M context.
- 4× RTX 3090: 281 tok/s one stream, 1,182 tok/s 8 at once, 1M context.
- [Page](docs/merlin/qwen4.md) · [bench card](benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md)

**Flash-Next family** (Flash-Next, Swift1.5, Swift1.5-Huihui)
- 4× RTX 3090: 178 / 180 / 178 tok/s one stream, 606 / 688 / 719 tok/s 8 at once, 262K context.
- Bench cards: [Flash-Next](models/flash-next/benchmarks/2026-11-27/BENCH-CARD.md) · [Swift1.5](models/swift1.5/benchmarks/2026-11-12/BENCH-CARD.md) · [Swift1.5-Huihui](models/swift1.5-huihui/benchmarks/2026-11-12/BENCH-CARD.md)

**Qwen3.8-27B / ThinkingCap**
- 1× RTX 3090: 131 tok/s one stream, 262K context.
- 2× RTX 3090: 248 / 244 tok/s one stream, 740 / 731 tok/s 8 at once, 262K context.
- 4× RTX 3090: 316 / 287 tok/s one stream, 1,012 / 997 tok/s 8 at once, 262K context.
- Bench cards: [Qwen3.8-27B](models/qwen38-27b/benchmarks/2026-11-21/BENCH-CARD.md) · [ThinkingCap](models/thinkingcap/benchmarks/2026-11-21/BENCH-CARD.md)

**Nemotron 3.5 Super VL / Ornith 1.5**
- 4× RTX 3090: 105 / 152 tok/s one stream, 444 / 522 tok/s 8 at once, 1M / 262K context.
- Bench cards: [Nemotron 3.5 Super VL](models/nemotron-super-vl/benchmarks/2026-11-12/BENCH-CARD.md) · [Ornith 1.5](models/ornith1.5/benchmarks/2026-11-21/BENCH-CARD.md)

**Hy4 Flash**
- 4× RTX 3090: 112 tok/s one stream, 254 tok/s 8 at once, 262K context.
- [Page](models/hy4flash/README.md) · [bench card](benchmarks/2026-11-27/Hy4-Flash-BENCH-CARD.md)

**Inkling 2 Mini**
- 1× RTX 3090: 198 tok/s one stream, 139K context.
- 2× RTX 3090: 294 tok/s one stream, 838 tok/s 8 at once, 1M context.
- 4× RTX 3090: 367 tok/s one stream, 1,153 tok/s 8 at once, 1M context.
- [Page](models/inkling2-mini/README.md) · bench cards: [1×](models/inkling2-mini/benchmarks/2026-11-27/BENCH-CARD.md) · [2×](models/inkling2-mini/benchmarks/2026-11-27/TP2-BENCH-CARD.md) · [4×](models/inkling2-mini/benchmarks/2026-11-27/TP4-BENCH-CARD.md)

<sub>RTX 3090 at 220 W with P2P. One stream at a ~4K prompt, thinking on; 8 at once is the summed decode of eight concurrent requests (eight 16K conversations; Qwen4: eight 4K prompts); context is the longest served. Figures from the bench cards linked above.</sub>

## Features

- **More context in the same VRAM:** embedding tables live in host RAM, so the cards hold more KV cache.
- **FP8 KV cache on Ampere,** with our own kernels for cards without native FP8.
- **Built for agents:** follow-up turns resume from cache, even with more conversations open than the cache holds.
- **Speculative decoding on by default:** DFlash2 on Qwen4-35B-A3B; MTP on the Flash-Next and 27B families.
- **KV RAM cache:** evicted prefixes stay in host RAM and are restored on the next turn.
- **Swarm mode:** a higher session cap, backed by the KV RAM cache.
- **Vision, reasoning and tool calling** on every model except Hy4 Flash (text only).
- **One command:** `merlin serve <model>` picks the layout for your GPUs.

Every option: [How to serve](docs/how-to-serve.md) · [CHANGELOG](docs/CHANGELOG.md).

## Performance

<img src="docs/images/performance.svg" alt="Single-stream decode and cold prefill speed from 4K to 262K context, every model" width="100%">

**Bench cards:** [3.0.2.5](benchmarks/2026-12-06/README.md) · [3.0.2.4](benchmarks/2026-12-04/README.md) · [3.0.2.3](benchmarks/2026-11-27/README.md) · [3.0.2.2](benchmarks/2026-11-21/README.md) · [3.0.2.1](benchmarks/2026-11-12/README.md)

## Hardware

| GPUs | Status |
|---|---|
| 4× RTX 3090 | 🟢 Tested · 🟡 Hy4 Flash, Inkling 2 Mini testing |
| 2× RTX 3090 | 🟢 Tested · 🟡 Inkling 2 Mini testing |
| 1× RTX 3090 | 🟢 Tested · 🟡 Inkling 2 Mini testing |
| 4× RTX 3090 without P2P | 🟠 Partly tested |
| 4× RTX 4090, 2× / 4× CMP 170HX | 🟡 Testing on cloud-hosted cards |
| 8× RTX 3090, 48 GB Ada, A100, A30, 20 GB cards | ⚫ Profiles only |

Detail per model and layout: [hardware matrix](docs/merlin/hardware-matrix.md). P2P ([aikitoria's driver](https://github.com/aikitoria/open-gpu-kernel-modules))
and [gpu-unlock](docs/merlin/hardware-matrix.md#optional-host-upgrade-gpu-unlock-geforce-ga102) are optional, except for Qwen4-35B-A3B, which needs P2P.

## Requirements

| | |
|---|---|
| OS | Linux x86-64, glibc 2.34 or newer |
| Driver | NVIDIA R580 or later (CUDA 13) |
| Python | 3.13 with [uv](https://docs.astral.sh/uv/) |
| Compiler | GCC 11+ (release wheel) · GCC 13+ (`--from-source`) |

| Model | Host RAM | Disk |
|---|---|---|
| Qwen4-35B-A3B | 69 GiB | 42 GiB |
| Flash-Next, Swift1.5, Swift1.5-Huihui | 96 GiB | 115 GiB |
| Qwen3.8-27B, ThinkingCap | — | 16 GiB |
| Nemotron 3.5 Super VL | — | 68 GiB |
| Ornith 1.5 | — | 66 GiB |
| Hy4 Flash | 140 GiB | 142 GiB |
| Inkling 2 Mini | — | 19 GiB |

<sub>— : not measured.</sub>

`merlin doctor` checks your system. Other packs: each model's page.

## Credits

**Models:** [Qwen](https://huggingface.co/Qwen) · [UkisAI](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) · [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated) · [BottleCap AI](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B) ·
[NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) · [Tencent](https://huggingface.co/tencent/Hy4-flash) · [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [ornith-ai](https://huggingface.co/ornith-ai/Ornith-1.5-122B)

Built on [vLLM](https://github.com/vllm-project/vllm) and the open-source work listed in [CREDITS.md](CREDITS.md).

## Support

If Merlin saves you time, you can support it on [Ko-fi](https://ko-fi.com/halt95).

## Licence

Engine: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Each model keeps its own licence; see its page.
