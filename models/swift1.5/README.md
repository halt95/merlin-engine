# Swift 1.5 · Merlin 3.0.3.4

W4A16 build of [UkisAI's Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) post-train (the Flash-Next Merlin checkpoint with Swift's 300 changed dense tensors transplanted), on the Merlin engine (vLLM 0.35.0). An independent derivative made by halt95, not made, reviewed or endorsed by UkisAI or Qwen.

- **Hardware:** 4× RTX 3090 24 GB with P2P.
- **Checkpoint:** [halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin).
- **New machine:** `git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh --model swift1.5` installs Merlin, downloads and checks the pack and starts the server ([SETUP](../../docs/SETUP.md)).
- **Serve:** `merlin serve swift1.5 <dir>` with Merlin installed; manual route below.

## Numbers

Merlin 3.0.3.4, 4× RTX 3090 (220 W, PCIe Gen4), thinking on at reasoning effort medium ([bench card, 2026-12-31](../../benchmarks/2026-12-30/Swift1.5-BENCH-CARD.md)):

| Measurement | Result |
|---|---|
| Decode, 4K / 131K / 262K prompt | 195 / 194 / 178 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 7,175 / 8,582 / 8,588 tok/s |
| 8 agents × 16K conversations, thinking on / off | 690 / 649 tok/s |
| KV pool | 980,346 tokens printed at boot |

## Qualification status

Tested on the reference 4× RTX 3090 host only. With an 8 MP picture beside a cold 262K prompt at least 670 MiB stay free per card (2026-12-27), and with `--spec dflash2` and a cold 131K prompt 640 MiB (2026-12-31), against a floor of 524 MiB; that is no guarantee for larger images, other layouts or other hardware. Other hardware rows are untested (see [hardware](../../docs/merlin/hardware-matrix.md)). [Swift1.5-Huihui](../swift1.5-huihui/README.md) has its own card and shares this memory reading.

## Quick start

From the repository root, with the engine installed per [SETUP](../../docs/SETUP.md) and the Hugging Face CLI available:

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

Set `VENV` to the environment in which this checkout was installed. Driver requirements: [install-0.35.md](../../release/install-0.35.md).

## Talk to it

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"flash-next","messages":[{"role":"user","content":"Hello!"}],"chat_template_kwargs":{"enable_thinking":false}}'
```

## Launcher defaults

| Setting | Generated Swift profile |
|---|---|
| Profile | `fn-swift1.5-quad-3090` (with `merlin serve swift1.5 <dir>` or `./setup.sh --model swift1.5`) |
| Layout | TP2 × PP2 + EP, layer partition 25,23 |
| Context | 262,144 tokens per request, 8 sequences |
| KV | FP8 E4M3, `--kv-cache-memory-bytes 4525129728` per card; [Swift-specific scales](scales/kv_scales-swift-e4m3.json) |
| Images | up to 42; 8,388,608 pixels per image by default (`IMG_CAP_PX`) |
| MTP | K=3, BF16 full-vocabulary head |
| Thinking | on at `medium` (`xhigh` per request) |
| Served names | `flash-next-v2`, `flash-next`, `flash-mtp`, `flash-next-mtp` |
| Endpoint | `127.0.0.1:8000`; `HOST`, `PORT`, `MODEL_NAME` override it |
| Template | Froggeric's `froggeric-qwen-v22.5.jinja` (in [`../qwen38-27b/templates/`](../qwen38-27b/templates)); `CHAT_TEMPLATE=<path>` serves another |

Other options as in [Flash-Next](../flash-next/README.md#options); other hardware rows: `merlin serve swift1.5 <dir> --profile <name>` ([hardware](../../docs/merlin/hardware-matrix.md)).

## Known limits

- At `xhigh`, a short output cap can end inside reasoning before answer content appears.
- The 8 MP margin above is measured on one layout; larger images, other layouts and other hardware are not covered.

## Documentation

[Serving](../../docs/how-to-serve.md) | [Changelog](../../docs/CHANGELOG.md) | [Container](../../container/README.md) (Swift container build unqualified)

## Credits

Qwen ([Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)), UkisAI ([Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next)), Intel ([AutoRound INT4 experts](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)), RadixArk ([FP8 PLE table](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)), DominikBucko ([MTP INT4 packing recipe](https://github.com/DominikBucko/qwen38-flash-next-2x3090)), and the Merlin engine on [vLLM](https://github.com/vllm-project/vllm).

## License

Code in this directory: Apache-2.0 ([LICENSE](../../LICENSE)); the engine carries its own licence and `NOTICE`. The KV-scale sidecar (`scales/kv_scales-swift-e4m3.json`) and the checkpoint you serve are subject to the Swift Open License v1.0 ([`licenses/LICENSE-SWIFT`](licenses/LICENSE-SWIFT)) and the Qwen Community License 1.0 ([`licenses/LICENSE-QWEN`](licenses/LICENSE-QWEN)). Before commercial use:

- Swift Open License: commercial use by a legal entity with US$1,000,000 or more in gross revenue (most recent fiscal year, with affiliates) is not licensed; UkisAI offers a separate Swift Enterprise License (§§1 and 5).
- Qwen Community License: a product with more than 100,000,000 monthly active users or more than US$20,000,000 monthly revenue must display the model name; a Model-as-a-Service or AI work-assistant business needs a separate Qwen licence (§§1–2).

Not legal advice; the licence texts govern. "UkisAI" and "Swift" are UkisAI's names, used only to say where the weights come from.
