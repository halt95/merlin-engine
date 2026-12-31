# Nemotron Super VL 120B-A12B on 4× RTX 3090

NVIDIA's Nemotron 3.5 Super VL (our W4A16 build with an INT4 MTP head) at its native 1M context on four RTX 3090 with P2P: TP2×PP2 with expert parallelism, Mamba-2 RecoverSSM, MTP speculative decoding and prefix caching, behind one OpenAI-compatible endpoint.
**Status: tested on the reference host** (profile `svl-quad-3090`); the KV pin has had no sustained-load test.

On a new machine this installs Merlin, downloads and checks the pack and starts the server ([SETUP](../../docs/SETUP.md)):

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh --model nemotron-super-vl
```

With Merlin installed and the pack in a folder:

```bash
merlin serve nemotron-super-vl ~/models/nemotron-super-vl
# or: MODEL=~/models/nemotron-super-vl PORT=8100 bash models/nemotron-super-vl/serve.sh
```

Headline numbers, 4× RTX 3090 (Merlin 3.0.3.4 [bench card](../../benchmarks/2026-12-30/Super-VL-BENCH-CARD.md), 2026-12-30 to 2026-12-31):

- Decode at 4K / 131K / 262K: 178 / 176 / 145 tok/s
- Cold prefill at 10K / 100K / 262K: 4,982 / 5,141 / 4,260 tok/s
- 8 agents at once (16K conversations): 603 tok/s thinking on, 572 off
- GSM8K-200: 196 thinking on, 195 off
- KV pool: 1,856,367 tokens (one 1M session or 5 × 262K)

Links: [Hugging Face](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) · [3.0.3.4 bench card](../../benchmarks/2026-12-30/Super-VL-BENCH-CARD.md) · [hardware](../../docs/merlin/hardware-matrix.md) · [changes by release](../../docs/CHANGELOG.md)

## Settings

| Setting | Value |
|---|---|
| Layout | TP2 × PP2 + expert parallel |
| Layer partition | `VLLM_PP_LAYER_PARTITION=46,42` (`PP_PARTITION`) |
| State space | RecoverSSM: `--use-replayssm --mamba-backend triton`, Model Runner V2 |
| Speculation | MTP, 3 draft tokens, INT4 head |
| Prefix cache | `--enable-prefix-caching`, `--block-size 64 --prefix-match-unit 64` |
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
| `MERLIN_SPEC_COUNTS_ON_HOST=0`, `MERLIN_MAMBA2_COMMIT_GRAPH=0`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0`, `MERLIN_CAUSAL_CONV1D_NOSPEC=0`, `MERLIN_PREFILL_JIT_WARMUP=0`, `VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE=0`, `VLLM_RECOVERSSM_PP_SPLIT_RECV=0` | Each turns off one of the speed switches that are on by default with P2P since 3.0.3.4 |
| `MERLIN_NEMOTRON_UNIFORM_VERIFY=0` | Draft check and drafter without complete CUDA graphs (on by default since 3.0.3.4; off: about twice the time per step with one request) |
| `VLLM_HOST_EMBED_TABLE=0` | Keep token embeddings on the GPU (default: pinned host RAM, about 1 GiB bf16 per table) |

## Known limits

- Images: 8 MP input is accepted; the model's processor downscales to about 3.4 MP (13,312 patches). No `--mm-processor-kwargs` cap applies.
- After boot, check that stage 0's two cards show the same free memory (the image preprocessor runs eagerly so GPU 0 has no extra CUDA context; about 9 % slower on an 8 MP image).

## License

Code here (launcher, tests, checksum lists): Apache-2.0 ([LICENSE](../../LICENSE)). The checkpoint `halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin` is a quantised derivative of [`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) and, like the original, is governed by the [OpenMDW License Agreement, version 1.1](https://openmdw.ai/license/1-1/) ([`licenses/LICENSE-OpenMDW-1.1`](licenses/LICENSE-OpenMDW-1.1)). Redistributors must keep the agreement and notices of origin ([`licenses/SuperVL-NOTICE`](licenses/SuperVL-NOTICE)). "NVIDIA" and "Nemotron" are NVIDIA's names, used only to say where the weights come from. This is a summary, not legal advice.
