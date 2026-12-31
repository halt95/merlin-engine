# Model recipes for Merlin 3.0.3.4

One directory per model: page, launcher, KV-scale sidecar, checkpoint checksums, licences. Engine: **vLLM 0.35.0**. Checkpoints are on Hugging Face; install steps are in [Setup](../docs/SETUP.md).

| Recipe | Checkpoint | Hardware | Launcher | Status |
|---|---|---|---|---|
| [flash-next/](flash-next/README.md) | [Flash-Next](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) | 4× RTX 3090, P2P | [serve.sh](flash-next/serve.sh) | 8 MP image cap; 980,346-token KV pool |
| [swift1.5/](swift1.5/README.md) | [Swift1.5](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) | 4× RTX 3090 | [serve.sh](swift1.5/serve.sh) | medium reasoning, BF16 MTP head, 8 MP default |
| [swift1.5-huihui/](swift1.5-huihui/README.md) | [Swift1.5-Huihui](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin) | 4× RTX 3090 | [serve.sh](swift1.5-huihui/serve.sh) | medium reasoning, BF16 MTP head, 8 MP default |
| [qwen38-27b/](qwen38-27b/README.md) | [27B](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin) | 1×, 2× or 4× RTX 3090, P2P on multi-card | [serve.sh](qwen38-27b/serve.sh), [serve-tp4.sh](qwen38-27b/serve-tp4.sh) | 8 MP default; KV pools 817,926 tokens TP2, 1,989,326 TP4 |
| [thinkingcap/](thinkingcap/README.md) | [ThinkingCap](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin) | as 27B | [serve.sh](thinkingcap/serve.sh), [serve-tp4.sh](thinkingcap/serve-tp4.sh) | forwards to the 27B launchers |
| [nemotron-super-vl/](nemotron-super-vl/README.md) | [Super VL](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) | 4× RTX 3090, P2P | [serve.sh](nemotron-super-vl/serve.sh) | tested; 1,856,367-token pool at the 1M default |
| [ornith1.5/](ornith1.5/README.md) | [Ornith 1.5](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin) | 4× RTX 3090, with or without P2P | [serve.sh](ornith1.5/serve.sh) | tested (`ornith-quad-3090`, `-nop2p`); 3 × 262K |
| [hy4.1flash/](hy4.1flash/README.md) | [Hy4.1 Flash](https://huggingface.co/halt95/Hy4.1-flash-W4A16-Merlin) | 4× RTX 3090, P2P; other rows untested | `./setup.sh --model hy4.1flash` | new in 3.0.3.3; testing; 609,398-token KV pool; Tencent Hy License 1.0 |
| [hy4flash/](hy4flash/README.md) | [Hy4 Flash](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) | 4× RTX 3090, P2P; other rows untested | `./setup.sh --model hy4flash` | testing; 609,398-token KV pool; Tencent Hy License 1.0 |
| [inkling2-mini/](inkling2-mini/README.md) | [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (official, pinned revision) | 1, 2 or 4× RTX 3090; 48 GB Ada untested | `./setup.sh --model inkling2-mini` | experimental, testing; Apache-2.0 |
| [nemochonk/](nemochonk/README.md) | [NemoChonk Nano 95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral format, 63.3 GB) | 4× RTX 3090, P2P | `./setup.sh --model nemochonk` | new in 3.0.3.1; tested on 4× RTX 3090 |
| [muse-glimmer/](muse-glimmer/README.md) | [Muse-Glimmer-1.5-30B-W4A16-Merlin](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin) (Meta, rotated pack) | 2× or 4× RTX 3090, P2P; without P2P untested | `./setup.sh --model muse-glimmer` | tested on 2× and 4× (TP2×PP2), TP4 untested; images ~3.2 MP, video on (one clip per request, at most 16 pictures, no sound) |
| [qwen4-35b-a3b/](qwen4-35b-a3b/README.md) | [Qwen4-35B-A3B](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) | 2× or 4× RTX 3090 tested | [serve.sh](qwen4-35b-a3b/serve.sh), `./setup.sh --model qwen4-35b-a3b` | effort high, 8 MP; [bench card](../benchmarks/2026-12-30/Qwen4-35B-A3B-BENCH-CARD.md) |
| [qwen4-35b-a3b-abliterated/](qwen4-35b-a3b-abliterated/README.md) | [Qwen4-35B-A3B-abliterated](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin) (huihui-ai, rotated pack) | as Qwen4-35B-A3B | [serve.sh](qwen4-35b-a3b-abliterated/serve.sh), `./setup.sh --model qwen4-35b-a3b-abliterated` | the rotated pack of huihui-ai's Qwen4-35B-A3B-abliterated; tested; Apache-2.0 |
| [qwen4-35b-a3b-thinkingcap/](qwen4-35b-a3b-thinkingcap/README.md) | [ThinkingCap-Qwen4-35B-A3B](https://huggingface.co/halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin) (BottleCap AI, rotated pack) | as Qwen4-35B-A3B | [serve.sh](qwen4-35b-a3b-thinkingcap/serve.sh), `./setup.sh --model qwen4-35b-a3b-thinkingcap` | new in 3.0.3.1; tested on 2× and 4× (TP2×PP2) RTX 3090, other rows untested; Apache-2.0 |

Recipe versions stay at 3.0.0 in Merlin 3.0.3.4; changes are in the [changelog](../docs/CHANGELOG.md). A hardware recipe is not a claim of validation on every GPU with the same memory.

## Conventions

- `serve.sh` is a recipe's entry point: a shim for `tools/merlin/launch.py --profile <id>`. `merlin serve <checkpoint-dir>` is the front door.
- Except on Hy4.1 Flash and Hy4 Flash, image caps are served defaults, not limits: a client that raises one per request (`mm_processor_kwargs`) can run the engine out of memory.
- `checkpoint.sha256` checks a download: run `sha256sum -c` inside the checkpoint directory.
- Bench cards are in `benchmarks/<date>/` ([index](../benchmarks/README.md)); check each card's engine version and configuration before comparing numbers.
- The installer needs a complete dependency hash lock; recipe availability does not mean GPU qualification passed.

## Checking the recipes

From the repository root, in a prepared `venv/` (CPU stubs only, no GPU qualification):

```bash
venv/bin/python models/check_links.py
venv/bin/python models/check_links.py --list-retired
```
