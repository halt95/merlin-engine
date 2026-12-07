# Swift 1.5 · Merlin 3.0.2.4

W4A16 build of [UkisAI's Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) post-train (the Merlin checkpoint with Swift's 300 changed dense tensors transplanted), on the Merlin engine (vLLM 0.33.0). An independent derivative made by halt95, not made, reviewed or endorsed by UkisAI or Qwen.

- **Hardware:** 4× RTX 3090 24 GB with P2P.
- **Checkpoint:** [halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin).
- **Serve:** `merlin serve swift1.5` (install per [release/README.md](../../release/README.md); manual route below).

![Swift 1.5 on 4× RTX 3090, Merlin 3.0.2.1 at a glance](docs/images/swift15-merlin-3.0.2.1-summary.png)

## Numbers

Merlin 3.0.2.1 ([bench card, 2026-11-12](benchmarks/2026-11-12/BENCH-CARD.md)), still the current figures (not re-measured on 3.0.2.4), 4× RTX 3090, thinking on at medium:

| Measurement | Result |
|---|---|
| Decode, 4K / 131K / 262K prompt | 180 / 185 / 182 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,604 / 6,964 / 6,793 tok/s |
| 8 agents × 16K conversations, thinking on / off | 688 / 661 tok/s |
| GSM8K-200, thinking on at medium / off | 199 / 198 |
| KV pool | 924,993 tokens |

Earlier cards: [2026-11-05](benchmarks/2026-11-05/BENCH-CARD.md) (3.0.2), [2026-11-02](benchmarks/2026-11-02/BENCH-CARD.md) (3.0.1), [2026-10-20](benchmarks/2026-10-20/BENCH-CARD.md) (3.0.0).

## Qualification status

Tested on the reference 4× RTX 3090 host only: the generated launcher ran clean in a 2026-10-16 boot-and-check run and in the 3.0.0 release bench card (GSM8K-200 197/200, pool 924,993). The shipped Swift 1.5 8 MP stage-0 margin was 544 MiB, 20 MiB above the 524 MiB floor; it is no guarantee for larger images, other layouts or other hardware. Other hardware rows are untested (see the [hardware matrix](../../docs/merlin/hardware-matrix.md)). [Swift1.5-Huihui](../swift1.5-huihui/README.md) inherits the heavy results.

## Quick start

From the repository root, with the engine installed per [release/README.md](../../release/README.md) and the Hugging Face CLI available:

```bash
venv/bin/hf download halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin \
  --revision 4d4c7d3b0bb86c76838457e48c823061a3d2f8f6 --local-dir ./ckpt-swift
(cd ckpt-swift && sha256sum -c ../models/swift1.5/checkpoint.sha256)

# The generated launcher inherits CUDA_HOME; select the locked venv toolkit.
export CUDA_HOME="$(venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
TREE="$PWD" VENV="$PWD/venv" CACHE_ROOT="$PWD/.vllm-cache" \
  bash models/swift1.5/serve.sh "$PWD/ckpt-swift"
```

Set `VENV` to the environment in which this checkout was installed. Driver requirements: [install-0.33.md](../../release/install-0.33.md).

## Talk to it

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"flash-next","messages":[{"role":"user","content":"Hello!"}],"chat_template_kwargs":{"enable_thinking":false}}'
```

## Launcher defaults

| Setting | Generated Swift profile |
|---|---|
| Profile | `fn-swift1.5-quad-3090` (select explicitly; automatic selection chooses Flash-Next) |
| Layout | TP2 × PP2 + EP, layer partition 25,23 |
| Context | 262,144 tokens per request, 8 sequences |
| KV | FP8 E4M3, `--kv-cache-memory-bytes 4100000000` per card; [Swift-specific scales](scales/kv_scales-swift-e4m3.json) |
| Images | up to 42; 8,388,608 pixels per image by default (`IMG_CAP_PX`) |
| MTP | K=3, BF16 full-vocabulary head |
| Caching | prefix caching and RecoverSSM, block size 4,096; FGPC on |
| Thinking | on at `medium` (`xhigh` per request); Qwen3 reasoning and coder tool parsers |
| Served names | `flash-next-v2`, `flash-next`, `flash-mtp`, `flash-next-mtp` |
| Endpoint | `127.0.0.1:8000`; `HOST`, `PORT`, `MODEL_NAME` override it |
| Template | Froggeric's [`froggeric-qwen-v22.5.jinja`](../qwen38-27b/templates/froggeric-qwen-v22.5.jinja); `CHAT_TEMPLATE=<path>` serves another, empty serves the checkpoint's own |

Extra vLLM arguments follow the checkpoint path; environment overrides are in the [reference](docs/reference.md#build-and-serve). Other hardware rows: `merlin serve swift1.5 --profile <name>`, listed in the [hardware matrix](../../docs/merlin/hardware-matrix.md).

## Known limits

- At `xhigh`, a short output cap can end inside reasoning before answer content appears.
- The 8 MP margin above is measured on one layout; larger images, other layouts and other hardware are not covered.

## Documentation

[Reference](docs/reference.md) | [Changelog](CHANGELOG.md) | [Container](../../container/README.md) (Swift container build unqualified)

## Credits

Qwen ([Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)), UkisAI
([Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next)), Intel
([AutoRound INT4 experts](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)), RadixArk
([FP8 PLE table](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)), DominikBucko
([MTP INT4 packing recipe](https://github.com/DominikBucko/qwen38-flash-next-2x3090)), and the Merlin engine on
[vLLM](https://github.com/vllm-project/vllm). Provenance: [reference](docs/reference.md#checkpoint).

## License

Code in this directory: Apache-2.0 (the repository's `LICENSE`); the engine carries its own licence and `NOTICE`. The KV-scale sidecar
(`scales/kv_scales-swift-e4m3.json`) and the checkpoint you serve are subject to the Swift Open License v1.0
(`licenses/LICENSE-SWIFT`) and the Qwen Community License 1.0 (`licenses/LICENSE-QWEN`). Before commercial use:

- Swift Open License: Commercial Use by a Legal Entity with US$1,000,000 or more in gross revenue (most recent fiscal
  year, with its affiliates) is not licensed; a Qualified Non-Profit Organization's Non-Commercial or Research Purposes
  are exempt, and UkisAI offers a separate Swift Enterprise License (§§1 and 5).
- Qwen Community License: a product or service with more than 100,000,000 monthly active users or more than
  US$20,000,000 monthly revenue must display the model name prominently; a Model as a Service or AI Work Assistant
  business needs a separate Qwen licence before commercial use, with a narrow internal-use exception (§§1–2).

Summary: [docs/reference.md](docs/reference.md#licence-detail). Not legal advice; the licence texts govern. "UkisAI" and "Swift" are UkisAI's names, used here only to describe where the weights come from.
