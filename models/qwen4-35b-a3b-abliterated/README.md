# Qwen4-35B-A3B-abliterated

The pack is the rotated pack of [`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated`](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated) (source revision `ab982bc91941d8fb1404683ba9e8d3baef3ebe39`, 2026-12-10, Apache-2.0 per its model card; abliteration on layers 3 to 31 per that card), published as [`halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin`](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin). It is built with Merlin's own rotated-GPTQ W4A16 recipe: routed experts INT4, everything else BF16 except the PLE table (FP8 by default, BF16 with `--ple bf16`), FP8 KV, Qwen's 2026-12-07 MTP head. The lane mirrors [Qwen4-35B-A3B](../qwen4-35b-a3b/README.md): the same profiles and statuses, KV pins and pools, DFlash2 default and options, `--swarm` and `--kv-ram-cache` rules, and the same rotated-pack rules (Marlin MoE path only, tensor parallel 4 or lower, no LoRA, no host expert offload). Hardware is as for that page ([hardware](../../docs/merlin/hardware-matrix.md)); profiles, options and install steps are there too.

```bash
./setup.sh --model qwen4-35b-a3b-abliterated
```

**Quality** against the pack's own BF16 source (Huihui's model, scored on the build's own generated corpus): KL divergence 0.04422 (95 % interval 0.0351 to 0.0542), top-1 agreement 94.93 %, perplexity +2.58 %, GSM8K-100 97 of 100. These come from the build's scoring engine, before the release tree, and were not repeated on 3.0.3.0.

**Speed** (2× RTX 3090, DFlash2, 3.0.3.0, 4K prompts; one-stream cells are medians of a few fixed prompts): 274.2 tok/s one stream and 941.1 tok/s at 8 streams. A same-day back-to-back A/B against the default pack on the same cards reads -3.7 % at one stream and -4.6 % at 8 streams. The gap is draft acceptance on Huihui's text: the DFlash2 drafter was trained on the base model (acceptance 0.2132 against 0.2238 at one stream). At 1M context on 2× the default FP8 PLE table finds 5 of 6 needles (one prompt is answered with a tool call, deterministically) and `--ple bf16` finds 6 of 6. Only the 2× DFlash2 row went through the install test on 3.0.3.0 (chat, streaming, tool and 8 MP image checks passed).

It has the same two builds as the default lane: the FP8 PLE table (default) and the BF16 PLE table (`./setup.sh --model qwen4-35b-a3b-abliterated --ple bf16`, `PLE_TABLE=bf16` on `merlin serve`; same download sizes and host RAM as the table on the [Qwen4 page](../qwen4-35b-a3b/README.md#the-pack)). BF16-PLE speed and quality (2× RTX 3090, DFlash2, against the FP8-PLE pack in the same setup): 256.5 tok/s one stream against 274.2, 940.5 at 8 streams against 941.1, GSM8K-300 294 of 300 against 294.

The DFlash2 drafter is the Qwen4 one (`RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0), trained on the base model; it is the default on every Qwen4 row, this one included (`--spec mtp` opts out).

## Switching the PLE table

With a verified pack of this model installed, `./setup.sh --model qwen4-35b-a3b-abliterated --ple bf16` (or `--ple fp8`) builds the other folder from it: identical files are hard-linked, only the differing files are downloaded, and the new folder is verified in full. The installed folder is not changed. FP8 to BF16 downloads 38.2 GiB (13 files) instead of 61.4 GiB; BF16 to FP8 downloads 19.1 GiB (14 files) instead of 42.3 GiB. `--no-reuse` downloads the whole pack (61.4 GiB BF16, 42.3 GiB FP8). Details: [SETUP.md](../../docs/SETUP.md#switching-the-ple-table-of-a-qwen4-pack).

Bench card: [3.0.3.0](../../benchmarks/2026-12-14/Qwen4-35B-A3B-abliterated-BENCH-CARD.md). Licence: Apache-2.0, like the base model (texts in [`licenses/`](licenses)); engine Apache-2.0 ([LICENSE](../../LICENSE)).
