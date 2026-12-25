# Qwen4-35B-A3B on Merlin

Qwen's 35B mixture-of-experts model ([`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache-2.0), quantised to INT4 experts, served on two or four RTX 3090s with the DFlash2 drafter, a native 1M-token context and 8 MP images. Two sibling lanes use the same profiles: [abliterated](../qwen4-35b-a3b-abliterated/README.md) and [ThinkingCap](../qwen4-35b-a3b-thinkingcap/README.md).

- **Hardware:** 2× or 4× RTX 3090, fastest with P2P (`nvidia-smi topo -p2p r` shows `OK`). Without P2P, two and four cards have their own profiles, which are slower and untested. No single 20 or 24 GB card fits. Other cards: [hardware](../../docs/merlin/hardware-matrix.md).
- **2× RTX 3090 (Merlin 3.0.3.0, default rotated pack):** DFlash2 271.3 tok/s one stream at a 4K prompt and 1,060.4 tok/s at 8 streams; with `--spec mtp` 215.7 and 682.2. KV pool 1,477,361 tokens (DFlash2) and 1,436,351 (MTP).
- **4× RTX 3090 (Merlin 3.0.3.0, default rotated pack):** DFlash2 284.2 tok/s one stream, 1,192.4 at 8 streams and 1,481.2 with 24 requests at once; with `--spec mtp` 227.1 and 726.5. KV pool 4,644,803 tokens (DFlash2) and 4,510,855 (MTP).
- Figures are medians of repeated requests at the shipped defaults; one-stream figures move several percent from run to run ([bench card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md)). Community reports on modded 20 GB RTX 3080s: [4×](../../benchmarks/2026-12-05-quad-3080-20g/Qwen4-35B-A3B-community-BENCH-CARD.md), [2×](../../benchmarks/2026-12-07-2x-3080-20g/Qwen4-35B-A3B-community-BENCH-CARD.md).
- **Links:** [pack](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) · [abliterated pack](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin) · [ThinkingCap pack](https://huggingface.co/halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin) · [options](../../docs/how-to-serve.md) · [hardware](../../docs/merlin/hardware-matrix.md)

## Install

```bash
./setup.sh --model qwen4-35b-a3b        # installs, downloads, verifies, serves
```

Step by step:

```bash
venv/bin/merlin pull qwen4-35b-a3b --models-dir "$HOME/models/qwen4-35b-a3b"
venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b"
```

`merlin pull` downloads, verifies and stamps the pack and fetches the DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GB, Apache-2.0) beside it; without the drafter the DFlash2 profiles refuse to start. For other copies run `venv/bin/merlin verify <dir> --checkpoint qwen4-35b-a3b`. Upgrading from 3.0.2.5: `merlin pull` on the old folder fetches only the 45 changed files (23.1 GiB); see [SETUP](../../docs/SETUP.md).

## The pack

Merlin's own rotated-GPTQ W4A16 recipe (published methods: GPTQ, YAQA, QuaRot and SpinQuant rotation): routed experts INT4, attention, GDN, shared expert, `lm_head`, Qwen's MTP head and the vision tower in BF16, FP8 KV with the pack's own scales. The engine applies the expert rotation online on the Marlin MoE path; `merlin serve` refuses a pack it cannot serve (tensor parallel above 4).

| Variant | Download | Host RAM | Select |
|---|---|---|---|
| FP8 PLE table (default) | 42.3 GiB | about 19 GiB | nothing |
| BF16 PLE table | 61.4 GiB | about 38 GiB | `--ple bf16` (pull), `PLE_TABLE=bf16` (serve) |

Setup and `merlin serve` ask for about 40 GiB (FP8) or 59 GiB (BF16) of free RAM, computed from Flash-Next's measured floor with this table; not measured for Qwen4. The BF16 build on 2× (3.0.3.0): 252.3 tok/s one stream against 277.7 with the FP8 table, GSM8K-300 293 against 295.

## Profiles

| Profile | Cards | Layout | Status |
|---|---|---|---|
| `fn-qwen4-35b-2x3090` | 2× 3090, P2P | TP2, 24 sessions, DFlash2 | tested |
| `fn-qwen4-35b-2x3090-nop2p` | 2× 3090, no P2P | TP2, 24 sessions, DFlash2, smaller KV pool | untested |
| `fn-qwen4-35b-quad-3090` | 4× 3090, P2P | TP2×PP2, 24 sessions, DFlash2 | tested |
| `fn-qwen4-35b-quad-3090-tp4` | 4× 3090, P2P | TP4, opt-in with `--tp 4` | tested |

`merlin serve` picks the profile for your cards; `--profile <id>` names another; `merlin list qwen4-35b-a3b` shows all. Every Qwen4 profile serves DFlash2 by default with a 4,096-token prefill chunk (1,024 under `--swarm` and `--spec mtp`). Rows for other hardware carry untested geometry sized from these. On a four-card host, `--tp 2` selects the quad TP2×PP2 row on all four cards; to serve on two, set `CUDA_VISIBLE_DEVICES=0,1`.

The default for four cards stays TP2×PP2. TP4 is an opt-in single-stream layout: one stream at 4K 287.6 tok/s against 236.2 (+21.7 %), eight streams equal, but a smaller pool (2,432,384 against 4,644,803 tokens), so keep the default for many long contexts. TP4 with expert parallelism has no row; tensor parallel above 4 is refused.

## Options

- `--spec mtp`: the MTP head instead of DFlash2 (no drafter download).
- `SEQS` (concurrent requests): 24 on the 2×, quad and TP4 rows; `CHUNK` 4,096 under DFlash2.
- `--swarm`: 32 concurrent requests on the 2×, quad P2P and quad no-P2P rows; turns on the KV RAM cache at its smallest size unless you set one.
- `--kv-ram-cache SIZE` (experimental): at least `48g` on 2×, `64g` on 4× with DFlash2. That only starts it; the cache helps once it holds more than the GPU pool.
- `--ple-store disk` (experimental): PLE table on local NVMe, less host RAM.

All flags and variables: [serving](../../docs/how-to-serve.md); caches and swarm: [features](../../docs/features.md).

## Switching the PLE table

With a verified pack of this model installed, `./setup.sh --model qwen4-35b-a3b --ple bf16` (or `--ple fp8`) builds the other folder from it: identical files are hard-linked, only the differing files are downloaded, and the new folder is verified in full. The installed folder is not changed. FP8 to BF16 downloads 38.2 GiB (13 files) instead of 61.4 GiB; BF16 to FP8 downloads 19.1 GiB (14 files) instead of 42.3 GiB. `--no-reuse` downloads the whole pack (61.4 GiB BF16, 42.3 GiB FP8). Details: [SETUP.md](../../docs/SETUP.md#switching-the-ple-table-of-a-qwen4-pack).

## Reasoning effort

Levels: `xhigh`, `high` (default), `low`, `off`. Set `"reasoning_effort"` per request; `"off"` turns thinking off.

## Tokenizer and image processor

Merlin never runs the repository's custom code: it uses the tokenizer and chat template shipped with the weights and stock image and video processors. With no `--max-model-len`, a 1M context that does not fit the KV memory is capped to what fits, with a warning naming the cap.

## Quality

GSM8K-100, greedy, Merlin 3.0.3.0: 98 and 97 on 2× RTX 3090, 98 on 4×; GSM8K-300: 295 of 300 on 2× ([bench card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md)). The 131K, 262K and 1M needles pass 6 of 6 on 2× and 4× with the FP8 PLE table.

## Known limits

- DFlash2, lookup drafting and the 4,096 chunk can change greedy tokens.
- Chat requests without tools keep tool-call markup as literal text; `stop_token_ids` takes at most 128 ids per request.
- The 24-seat caps were checked on the 2×, quad and TP4 rows and the 32-seat `--swarm` cap (DFlash2) on the 2×, quad and quad no-P2P rows. The 32-seat MTP tier is untested.
- Refused with a message: tensor parallel above 4, and tensor parallel above 2 with expert parallelism.
- Changes by release: [CHANGELOG](../../docs/CHANGELOG.md).

## Licence

Base model [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) is Apache-2.0; the pack is a quantised derivative under the same licence (texts in [`licenses/`](licenses)). The engine is Apache-2.0 ([LICENSE](../../LICENSE)).
