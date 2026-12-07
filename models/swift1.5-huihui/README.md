# Swift1.5-Huihui · Merlin 3.0.2.4

The abliterated Swift 1.5 W4A16 checkpoint on the Merlin engine (vLLM 0.33.0), intended to reduce refusals.

- **Hardware:** 4× RTX 3090 24 GB with P2P.
- **Checkpoint:** [halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin).
- **Serve:** `merlin serve swift1.5-huihui <dir>` (install per [release/README.md](../../release/README.md); manual route below).

## Numbers

Merlin 3.0.2.1 ([bench card, 2026-11-12](benchmarks/2026-11-12/BENCH-CARD.md)), still the current figures (not re-measured on 3.0.2.4), 4× RTX 3090, thinking on at medium:

| Measurement | Result |
|---|---|
| Decode, 4K / 131K / 262K prompt | 178 / 190 / 203 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,720 / 7,076 / 6,893 tok/s |
| 8 agents × 16K conversations, thinking on / off | 719 / 668 tok/s |
| GSM8K-200, thinking on at medium / off | 198 / 197 |
| KV pool | 924,993 tokens |

Earlier cards: [2026-11-05](benchmarks/2026-11-05/BENCH-CARD.md) (3.0.2), [2026-11-02](benchmarks/2026-11-02/BENCH-CARD.md) (3.0.1), [2026-10-20](benchmarks/2026-10-20/BENCH-CARD.md) (3.0.0).

## Qualification status

Tested on the reference 4× RTX 3090 host: the generated launcher (profile `fn-swift1.5-huihui-quad-3090`) ran clean in a 2026-10-16 boot-and-check run and in the 3.0.0 release bench card (2026-10-20). The 924,993-token KV pool was measured on it, and its 8 MP check passed with 902 MiB minimum free. Other heavy results are inherited from Swift ([Swift's qualification status](../swift1.5/README.md#qualification-status)); Huihui-specific quality, refusal, cache, MTP and capacity results are not established beyond its own bench cards. Refusal behaviour has not been re-evaluated on 0.32 (historical [bench card](benchmarks/2026-10-12/Huihui-BENCH-CARD.md)).

## Checkpoint

The [Swift 1.5](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) W4A16 checkpoint (UkisAI's fine-tune, in the Merlin format) with [huihui-ai's abliteration](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated) carried onto 96 dense modules: `self_attn.o_proj` (12 layers) and `mlp.shared_expert.down_proj` (48 layers) in BF16, and `linear_attn.out_proj` (36 GDN layers) re-packed to INT8 per channel; 132 stored tensors, listed in `EDITED_TENSORS.txt`. Everything else (routed experts, MTP draft head, PLE table, tokenizer, configs) is Swift 1.5's, byte for byte.

## Quick start

From the repository root, with the engine installed per [release/README.md](../../release/README.md):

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

Set `VENV` to the environment in which this checkout was installed. Driver requirements: [install-0.33.md](../../release/install-0.33.md). The launcher requires `EDITED_TENSORS.txt` in the checkpoint directory. Requests use `flash-next-swift-huihui` or `flash-next-abliterated`; `MODEL_NAME` overrides those names.

## Launcher defaults

Same as [Swift](../swift1.5/README.md#launcher-defaults): TP2 × PP2 + EP (25,23), 262,144-token context, 8 sequences, FP8 E4M3 KV at 4.1e9 bytes per card, 42 images with an 8 MP cap, MTP K=3 with full-vocabulary head (`DRAFT_HEAD` default `bf16`), FGPC on, thinking `medium` (`xhigh` per request). Reduced draft vocabulary was removed in 3.0.1: `REDUCED_DRAFT_VOCAB` or `DRAFT_VOCAB` set in the environment stops the launch.

| Difference from Swift | Value |
|---|---|
| KV-scale sidecar | [dense-recalibrated](scales/qsa_kv_scales_swift_huihui_dense.json); `SCALES` overrides it |
| Served names | `flash-next-swift-huihui`, `flash-next-abliterated` |
| Checksum list | [checkpoint.sha256](checkpoint.sha256), 38 files |
| Hardware profiles | `merlin serve swift1.5-huihui <dir>` selects among them |

Other environment defaults: [Swift reference](../swift1.5/docs/reference.md#build-and-serve).

## Known limits

- Huihui also has a no-P2P 3090 profile and untested 48 GB Ada profiles for two, four and eight cards ([hardware matrix](../../docs/merlin/hardware-matrix.md)).
- The container route ([container/README.md](../../container/README.md)) and LXC serving with this recipe are untested.

[CHANGELOG](CHANGELOG.md)

## Credits

UkisAI ([Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next)) and huihui-ai
([the abliteration](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated), method from
[remove-refusals-with-transformers](https://github.com/Sumandora/remove-refusals-with-transformers)) for the weights this checkpoint derives
from; the rest of the credit list is the [Flash-Next one](../flash-next/README.md#credits).

## License

This checkpoint's weights are a derivative of UkisAI's Swift 1.5 and carry the Swift Open License v1.0
([`licenses/Huihui-LICENSE`](licenses/Huihui-LICENSE)) as well as the Qwen Community License 1.0; its KV-scale sidecar
[`scales/qsa_kv_scales_swift_huihui_dense.json`](scales/qsa_kv_scales_swift_huihui_dense.json) is model-derived data under the same licences,
not Apache-2.0. The Swift Open License does not cover commercial use by an entity with US$1,000,000 or more in yearly gross revenue (with its
affiliates); UkisAI offers a separate licence (§§1 and 5). Provenance and the upstream notices: [`licenses/Huihui-NOTICE`](licenses/Huihui-NOTICE).
The launcher in this directory is Apache-2.0 (the repository's [LICENSE](../../LICENSE)).
