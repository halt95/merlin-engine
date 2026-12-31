# Swift1.5-Huihui · Merlin 3.0.3.4

The abliterated Swift 1.5 W4A16 checkpoint on the Merlin engine (vLLM 0.35.0), intended to reduce refusals.

- **Hardware:** 4× RTX 3090 24 GB with P2P.
- **Checkpoint:** [halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin).
- **New machine:** `git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh --model swift1.5-huihui` installs Merlin, downloads and checks the pack and starts the server ([SETUP](../../docs/SETUP.md)).
- **Serve:** `merlin serve swift1.5-huihui <dir>` with Merlin installed; manual route below.

## Numbers

Merlin 3.0.3.4, 4× RTX 3090 (220 W, PCIe Gen4), thinking on at reasoning effort medium ([bench card, 2026-12-31](../../benchmarks/2026-12-30/Swift1.5-Huihui-BENCH-CARD.md)):

| Measurement | Result |
|---|---|
| Decode, 4K / 131K / 262K prompt | 194 / 205 / 191 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 7,190 / 8,732 / 8,725 tok/s |
| 8 agents × 16K conversations, thinking on | 768 tok/s |
| KV pool | 980,346 tokens printed at boot |

## Qualification status

Tested on the reference 4× RTX 3090 host (profile `fn-swift1.5-huihui-quad-3090`). Pictures, sessions, needles and full GSM8K are on its own card; free memory with a picture beside a cold 262K prompt was read with Swift ([Swift's qualification status](../swift1.5/README.md#qualification-status)); other rows (a no-P2P 3090 row, 48 GB Ada rows) are untested ([hardware](../../docs/merlin/hardware-matrix.md)). Refusal behaviour has not been re-evaluated on the current engine.

## Checkpoint

The [Swift 1.5](../swift1.5/README.md) W4A16 checkpoint with [huihui-ai's abliteration](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated) carried onto 96 dense modules: `self_attn.o_proj` and `mlp.shared_expert.down_proj` in BF16, and `linear_attn.out_proj` re-packed to INT8 per channel; 132 stored tensors, listed in `EDITED_TENSORS.txt`. Everything else is Swift 1.5's, byte for byte.

## Quick start

From the repository root, with the engine installed per [SETUP](../../docs/SETUP.md):

```bash
venv/bin/hf download halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin \
  --revision 736e7fb2e95775693f7cc3c1bf525ef0f566818d --local-dir ./ckpt-swift-huihui
(cd ckpt-swift-huihui && sha256sum -c ../models/swift1.5-huihui/checkpoint.sha256)

# The generated launcher inherits CUDA_HOME; select the locked venv toolkit.
export CUDA_HOME="$(venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
TREE="$PWD" VENV="$PWD/venv" CACHE_ROOT="$PWD/.vllm-cache" \
  bash models/swift1.5-huihui/serve.sh "$PWD/ckpt-swift-huihui"
```

Set `VENV` to the environment this checkout was installed in. The launcher requires `EDITED_TENSORS.txt` in the checkpoint directory. Requests use `flash-next-swift-huihui` or `flash-next-abliterated`; `MODEL_NAME` overrides those names.

## Launcher defaults

Same as [Swift](../swift1.5/README.md#launcher-defaults): TP2 × PP2 + EP (25,23), 262,144-token context, 8 sequences, FP8 KV at 4,525,129,728 bytes per card, 42 images at 8 MP, MTP K=3 with a full-vocabulary BF16 head, thinking `medium` (`xhigh` per request). A reduced draft vocabulary is refused: `REDUCED_DRAFT_VOCAB` or `DRAFT_VOCAB` in the environment stops the launch. Unlike on Swift1.5, `--ple int6` is refused.

| Difference from Swift | Value |
|---|---|
| KV-scale sidecar | [dense-recalibrated](scales/qsa_kv_scales_swift_huihui_dense.json); `SCALES` overrides it |
| Served names | `flash-next-swift-huihui`, `flash-next-abliterated` |
| Checksum list | [checkpoint.sha256](checkpoint.sha256), 38 files |

## Known limits

The container route ([container](../../container/README.md)) and LXC serving with this recipe are untested.

## Credits

UkisAI ([Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next)) and huihui-ai ([the abliteration](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated), method from [remove-refusals-with-transformers](https://github.com/Sumandora/remove-refusals-with-transformers)); the rest of the credit list is the [Flash-Next one](../flash-next/README.md#credits).

## License

The weights derive from UkisAI's Swift 1.5 and carry the Swift Open License v1.0 ([`licenses/Huihui-LICENSE`](licenses/Huihui-LICENSE)) as well as the Qwen Community License 1.0; the KV-scale sidecar is model-derived data under the same licences, not Apache-2.0. The Swift Open License does not cover commercial use by an entity with US$1,000,000 or more in yearly gross revenue (with affiliates); UkisAI offers a separate licence (§§1 and 5). Notices: [`licenses/Huihui-NOTICE`](licenses/Huihui-NOTICE). The launcher here is Apache-2.0 ([LICENSE](../../LICENSE)).
