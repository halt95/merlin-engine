# Nemotron Super VL 120B-A12B on 4× RTX 3090

NVIDIA's Nemotron 3.5 Super VL (our W4A16 build with an INT4 MTP head) at its native 1M context on four RTX 3090 with P2P: TP2×PP2 with expert parallelism, Mamba-2 RecoverSSM, MTP speculative decoding and prefix caching, behind one OpenAI-compatible endpoint.
**Status: tested on the reference host** (profile `svl-quad-3090`); the KV pin has had no sustained-load test.

![Nemotron 3.5 Super VL on 4× RTX 3090, Merlin 3.0.2.1 at a glance](docs/images/svl-merlin-3.0.2.1-summary.png)

```bash
merlin serve nemotron-super-vl ~/models/nemotron-super-vl
# or: MODEL=~/models/nemotron-super-vl PORT=8100 bash models/nemotron-super-vl/serve.sh
```

Headline numbers, 4× RTX 3090 (Merlin 3.0.2.1 bench card, 2026-11-12; not re-measured since):

- Decode at 4K / 131K / 262K: 105 / 102 / 101 tok/s
- Cold prefill at 10K / 100K / 262K: 4,874 / 5,082 / 4,193 tok/s
- 8 agents at once (16K conversations): 444 tok/s thinking on, 417 off
- GSM8K-200: 196 thinking on, 194 off
- KV pool: 1,856,367 tokens (one 1M session or 5 × 262K)

Links: [Hugging Face](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) · [3.0.2.1 bench card](benchmarks/2026-11-12/BENCH-CARD.md) · [3.0.2 card](benchmarks/2026-11-04/BENCH-CARD.md) · [3.0.1 card](benchmarks/2026-11-02/BENCH-CARD.md) · [3.0.0 card](benchmarks/2026-10-20/BENCH-CARD.md)

## Settings

| Setting | Value |
|---|---|
| Layout | TP2 × PP2 + expert parallel |
| Layer partition | `VLLM_PP_LAYER_PARTITION=46,42` (`PP_PARTITION`) |
| State space | RecoverSSM: `--use-replayssm --mamba-backend triton`, Model Runner V2 |
| Speculation | MTP, 3 draft tokens, INT4 head |
| Prefix cache | `--enable-prefix-caching --mamba-cache-mode align`, `--block-size 64 --prefix-match-unit 64` |
| Chat history | `--default-chat-template-kwargs '{"truncate_history_thinking":false}'` (keeps cached prefixes; a request's own `chat_template_kwargs` overrides) |
| Chunk | `--max-num-batched-tokens 1024` |
| KV | FP8, `--kv-cache-memory-bytes 2684354560` (2.50 GiB per card) |
| Tools | `--enable-auto-tool-choice --tool-call-parser qwen3_coder`; reasoning parser `nemotron_v3` |
| Images | `--limit-mm-per-prompt '{"image":1,"video":0}'`, `--mm-processor-cache-gb 0` |

The checkpoint's own Nemotron template is used (no effort levels, thinking on by default).

## Options

Extra arguments go to `vllm serve` after the launcher's flags (later flags win). Environment:

| Variable | Effect |
|---|---|
| `MODEL` | Checkpoint folder (required) |
| `GPUS` (`0,1,2,3`), `PORT`, `HOST`, `SERVED` (`svl`) | Cards, listen address, served name |
| `VENV` (`<repo>/venv`), `TREE`, `CACHE_ROOT` | Environment, optional engine tree on `PYTHONPATH`, cache location |
| `KV_BYTES`, `MNBT`, `SEQS`, `MAXLEN`, `BLOCK`, `PP_PARTITION` | KV pin, batched tokens, sessions, context, block size, partition |
| `MAX_PIXELS` | Admission limit `VLLM_MAX_IMAGE_PIXELS` (unset by default, at least 8,388,608) |
| `VLLM_HOST_EMBED_TABLE=0` | Keep token embeddings on the GPU (default: pinned host RAM, about 1 GiB bf16 per table) |

## Known limits

- Images: 8 MP input is accepted; the model's processor downscales to about 3.4 MP (13,312 patches). No `--mm-processor-kwargs` cap applies.
- After boot, check that stage 0's two cards show the same free memory (the image preprocessor runs eagerly so GPU 0 has no extra CUDA context; about 9 % slower on an 8 MP image).
- Sessions held at once (5 × 262K, 9 × 131K) and the 8 MP image run are from the 3.0.0 card.

## License

Code here (launcher, tests, checksum lists): Apache-2.0 ([LICENSE](../../LICENSE)). The checkpoint `halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin` is a quantised derivative of [`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) and, like the original, is governed by the [OpenMDW License Agreement, version 1.1](https://openmdw.ai/license/1-1/) ([`licenses/LICENSE-OpenMDW-1.1`](licenses/LICENSE-OpenMDW-1.1)). Redistributors must keep the agreement and notices of origin ([`licenses/SuperVL-NOTICE`](licenses/SuperVL-NOTICE)). "NVIDIA" and "Nemotron" are NVIDIA's names, used only to say where the weights come from. This is a summary, not legal advice.
