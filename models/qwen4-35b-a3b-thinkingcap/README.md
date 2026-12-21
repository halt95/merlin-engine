# ThinkingCap-Qwen4-35B-A3B

Weights: [`halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin`](https://huggingface.co/halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin). The pack is a rotated pack of BottleCap AI's [`bottlecapai/ThinkingCap-Qwen4-35B-A3B`](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B) (pinned source revision `debbacbf319359d7ba2ec924da7dce4d4ffe44cf`, 2026-12-17, Apache-2.0): Merlin's own rotated-GPTQ W4A16 recipe (routed experts INT4 `uint4b8`, group size 128, expert-internal Hadamard rotation; attention, GDN, shared expert, `lm_head`, vision tower and Qwen's 2026-12-07 BF16 MTP head untouched; `mamba_ssm_dtype` `float32`; FP8 PLE table by default and BF16 with `--ple bf16`; FP8 KV with scales calibrated on ThinkingCap). The lane uses the geometry and KV pins of [Qwen4-35B-A3B](../qwen4-35b-a3b/README.md). The two- and four-card RTX 3090 profiles are tested; every other profile is untested. Profiles, options and install steps are on that page.

```bash
./setup.sh --model qwen4-35b-a3b-thinkingcap
```

- **Hardware:** as Qwen4-35B-A3B. Tested on 2× and 4× RTX 3090 with P2P (the bench card, 2026-12-21); every other row is untested ([hardware](../../docs/merlin/hardware-matrix.md)).
- **Download:** FP8 PLE table about 42.3 GiB (about 19 GiB host RAM for the table); BF16 table (`--ple bf16`, `PLE_TABLE=bf16` on `merlin serve`) about 61.4 GiB (about 38 GiB).
- **Licence:** Apache-2.0, like the base Qwen4-35B-A3B and this fine-tune (texts in [`licenses/`](licenses)); engine Apache-2.0 ([LICENSE](../../LICENSE)). BottleCap AI's older ThinkingCap-Qwen3.8-27B weights use PolyForm Small Business 1.0.0; this one does not.

## Switching the PLE table

With a verified pack of this model installed, `./setup.sh --model qwen4-35b-a3b-thinkingcap --ple bf16` (or `--ple fp8`) builds the other folder from it: identical files are hard-linked, only the differing files are downloaded, and the new folder is verified in full. The installed folder is not changed. FP8 to BF16 downloads 43.5 GiB (15 files) and BF16 to FP8 24.5 GiB (16 files). `--no-reuse` downloads the whole pack (61.4 GiB BF16, 42.3 GiB FP8). Details: [SETUP.md](../../docs/SETUP.md#switching-the-ple-table-of-a-qwen4-pack).

## Figures

Release build of 3.0.3.1; [bench card](../../benchmarks/2026-12-21/ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md).

- **Quality** against ThinkingCap's own BF16 source: KL divergence 0.2101 and top-1 agreement 89.13 % at 32K, 0.1891 and 90.26 % at 131K; perplexity 14.53 against 14.57; GSM8K 294 of 300. No loops in 36 runs on prompts of 111K to 207K tokens at effort `medium`. A code word hidden in a 261,863-token prompt was found at all three positions in chat format.
- **Speed** (2× RTX 3090, DFlash2, 4K prompts): about 11 % slower than the default Qwen4-35B-A3B pack for one request and about 17 % slower for eight at once, from this card and the [default pack's card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md); on long prompts the time per step is the same.
- **Needles** (raw text): the FP8 PLE table finds 6 of 6 at 131K, 262K and 1M on 2×; the BF16 table 6 of 6 at all three on 4×.

## Known limits

- **Very long prompts need room for the answer.** Above about 100,000 tokens, allow more than 16,384 output tokens: the model can reason for longer than that and the answer then comes back empty (12 of 36 runs in our test).
- The 32-seat `--swarm` mode and `--kv-ram-cache` have not been tested with this pack. Setup, including the BF16 build and switching the PLE table, was install-tested on 2026-12-21.
- The DFlash2 drafter is the Qwen4 one (`RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0), trained on the base model; `--spec mtp` opts out.
