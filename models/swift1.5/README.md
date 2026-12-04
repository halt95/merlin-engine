# Swift 1.5 · Merlin 3.0.2.4

The launcher serves Froggeric's fixed Qwen3.8 template,
[`froggeric-qwen-v22.5.jinja`](../qwen38-27b/templates/froggeric-qwen-v22.5.jinja), the same template as the
27B recipes. Unlike the checkpoint's own `chat_template.jinja` (vendored in
[`models/flash-next/templates/`](../flash-next/templates/chat_template.jinja)), it accepts system messages after
the first turn, so coding agents' per-turn notes stay in place on `/v1/messages` and the prefix cache keeps
hitting. `CHAT_TEMPLATE=<path>` serves another template; `CHAT_TEMPLATE=` (empty) serves the checkpoint's own.

Recipe version: [3.0.0](VERSION). The engine lives at the repository root and currently uses **vLLM 0.33.0** plus the Merlin changes. The weights stay on Hugging Face:

[halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin).

This is a W4A16 build of [UkisAI's Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) post-train: the Merlin checkpoint with Swift's 300 changed dense tensors transplanted. It is an independent derivative made by halt95, not made, reviewed or endorsed by UkisAI or Qwen.

![Swift 1.5 on 4× RTX 3090, Merlin 3.0.2.1 at a glance: headline figures and the bench card each comes from](docs/images/swift15-merlin-3.0.2.1-summary.png)

## Qualification status

The canonical [serve.sh](serve.sh) is generated from the checkpoint profile in `tools/merlin/profiles/flash-next.json` by `tools/merlin/preflight.py`; it starts this checkout directly. A boot-and-check run of the generated launcher on 2026-10-16 gave: boot 443 s, GSM8K-20 19/20, ITL 4K / 32K 18.78 / 18.84 ms, 27/27 T=0 outputs matched the Flash-Next quad's Swift 1.5 outputs (report-only because argv differs); the 2026-10-20 Merlin 3.0.0 release bench card then measured GSM8K-200 197/200, pool 924,993; needles 23/23 at 262K and 10/10 at 131K (needle panel from the 2026-10-17 pre-release build). It is tested on the reference host.

| Evidence | Status |
|---|---|
| Swift vision at 8 MP (8,388,608 pixels per image) | Measured on 2026-10-15 on 4× RTX 3090 / 0.32: **stage-0 minimum free memory 902 MiB** (different served configuration). Generated launcher, 2026-10-16 8 MP burst after 8K prefill: **544 MiB**, 20 MiB above the 524 MiB floor |
| Generated 0.32 launcher on the assembled release tree | a boot-and-check run of the generated launcher (2026-10-16) and the 2026-10-20 release bench card both ran clean: tested on the reference host |
| KV pool and session residency | 924,993 tokens was measured on the generated launcher (2026-10-16); 3 × 262K and 6 × 131K sessions held at once on the 2026-10-20 bench card |
| Decode, prefill, follow-up latency and quality | 2026-11-12 Merlin 3.0.2.1 bench card (below): decode 180 / 185 / 182 tok/s at 4K / 131K / 262K, cold prefill 6,604 / 6,964 tok/s at 10K / 100K; agents (8 × 16K) 688 tok/s thinking on, 661 thinking off; GSM8K-200 199/200 at medium, 198/200 thinking off. The 2026-11-05 3.0.2 card: decode 181 / 187 / 186 tok/s at 4K / 131K / 262K, cold prefill 6,569 / 6,932 tok/s at 10K / 100K; agents (8 × 16K) 659 tok/s thinking on; GSM8K-200 199/200 at medium. The 2026-11-02 3.0.1 card: decode 176 / 186 / 186 tok/s, cold prefill 6,623 / 7,043 tok/s; agents (8 × 16K) 673 tok/s thinking on, 650 thinking off; GSM8K-200 199/200 at medium. The 2026-10-20 3.0.0 card (BF16 draft head): decode 177 / 180 / 177 tok/s, cold prefill 5,676 / 6,055 tok/s, agents 643 tok/s, GSM8K-200 197/200 thinking off. Historical, the 2026-10-17 pre-release bench run (INT8 draft head): agents aggregate 256 / 409 / 657 tok/s at n=2 / 4 / 8, GSM8K 198/200. The launcher qualification measured GSM8K-20 19/20 and ITL 18.78 / 18.84 ms at 4K / 32K; other earlier results are historical |

[Swift1.5-Huihui](../swift1.5-huihui/README.md) inherits Swift's heavy results. Its generated launcher independently passed the 2026-10-16 8 MP check with 902 MiB minimum free.

Merlin 3.0.2.4 did not re-measure this lane: every cell below is the 3.0.2.1 figure or older. The four-card rows take the Flash-Next quad row's draft-head words and restore points in 3.0.2.4 (see the [CHANGELOG](CHANGELOG.md)); they were measured on Flash-Next only and have not been run on this checkpoint.

## Merlin 3.0.2.1 bench card (2026-11-12), current figures

This lane was not re-measured on 3.0.2.2 or 3.0.2.3: the cells below are the current figures, carried forward from 3.0.2.1 after a spot check on 3.0.2.2 (4K decode and 100K prefill inside the run-to-run band; not re-measured on 3.0.2.3), as in the README table.

Maintainer measurements on 4× RTX 3090 (220 W, PCIe Gen4) with P2P (the aikitoria patched driver) and the Zagitta [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module, on vLLM 0.33.0, fresh `merlin serve` boots, 2026-11-11, published wheel; method and every cell in the [bench card](benchmarks/2026-11-12/BENCH-CARD.md). Decode is one stream with thinking on at reasoning effort medium, the server default (tok/s after the first streamed token); prefill is one cold request. With thinking on, a 512-token agent follow-up may end inside the reasoning, and reasoning tokens count. Sessions held at once and the 8 MP image panels were not re-run; they stay on the earlier cards below.

| Measurement | Swift1.5 |
|---|---|
| Decode, 4K / 131K / 262K prompt | 180 / 185 / 182 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,604 / 6,964 / 6,793 tok/s |
| Agents at once (8 × 16K conversations), total, thinking on / off | 688 tok/s / 661 tok/s |
| GSM8K-200 (5-shot), correct of 200, thinking on at medium / thinking off | 199 / 198 |
| Sessions held at once | Not re-measured on 3.0.2.1. 3.0.0 run: 3 × 262K and 6 × 131K, every session resident (re-sent prompts ≥ 99.91 % cached), 0 preemptions. |
| 8 MP image | Not re-measured on 3.0.2.1; see the 3.0.1 and 3.0.0 cards. |
| KV pool | 924,993 tokens |
| Against 3.0.2 | Within run-to-run spread: decode −1 % / −1 % / −2 % at 4K / 131K / 262K (262K sends 173.4–192.8 tok/s), 262K prefill 0 %. 8 agents +4 % in one run of 8; the same row on Flash-Next spread 5 % over six repeated runs, so not a gain. |

## Merlin 3.0.2 bench card (2026-11-05)

Maintainer measurements on 4× RTX 3090 (220 W, PCIe Gen4) with P2P (the aikitoria patched driver) and the Zagitta [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module, on vLLM 0.33.0, two fresh `merlin serve` boots (decode and prefill; agents and GSM8K), 2026-11-05; method and every cell in the [bench card](benchmarks/2026-11-05/BENCH-CARD.md). Decode is one stream with thinking on at reasoning effort medium, the server default (tok/s after the first streamed token); prefill is one cold request. With thinking on, a 512-token agent follow-up may end inside the reasoning, and reasoning tokens count. Rows marked (3.0.1 run) were not re-run for 3.0.2 and are on the 3.0.1 card below.

| Measurement | Swift1.5 |
|---|---|
| Decode, 4K / 131K / 262K prompt | 181 / 187 / 186 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,569 / 6,932 / 6,762 tok/s |
| Agents at once (8 × 16K conversations), total, thinking on / off | 659 tok/s / 650 tok/s (the off figure is a 3.0.1 run) |
| GSM8K-200 (5-shot), correct of 200, thinking on at medium / thinking off | 199 / 197 (thinking off from the 3.0.0 run) |
| Sessions held at once | Not re-measured on 3.0.2. 3.0.0 run: 3 × 262K and 6 × 131K, every session resident (re-sent prompts ≥ 99.91 % cached), 0 preemptions. |
| 8 MP image, one and two requests at once | Not re-measured on 3.0.2 (Pillow 13). 3.0.0 run, Pillow 12: correct; lowest free memory 1,158 MiB on any card. |
| KV pool | 924,993 tokens |
| Against 3.0.1 | Within run-to-run spread: decode +3 % / 0 % / 0 % at 4K / 131K / 262K, 262K prefill 0 %, 8 agents -2 %. GSM8K-200 thinking on unchanged (199). |

## Merlin 3.0.1 bench card (2026-11-02)

Maintainer measurements on 4× RTX 3090 (220 W, PCIe Gen4) with P2P (the aikitoria patched driver) and the Zagitta [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module, one fresh `merlin serve` boot per configuration, 2026-11-01 to 2026-11-02; method and every cell in the [bench card](benchmarks/2026-11-02/BENCH-CARD.md). Decode is one stream with thinking on at reasoning effort medium, the server default (tok/s after the first streamed token); prefill is one cold request. With thinking on, a 512-token agent follow-up may end inside the reasoning, and reasoning tokens count. Thinking-off GSM8K is from the 3.0.0 run. Rows marked (3.0.0 run) were not re-run for 3.0.1; they and the rest of the 3.0.0 figures are on the [3.0.0 bench card](benchmarks/2026-10-20/BENCH-CARD.md).

| Measurement | Swift1.5 |
|---|---|
| Decode, 4K / 131K / 262K prompt | 176 / 186 / 186 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,623 / 7,043 / 6,783 tok/s |
| Agents at once (8 × 16K conversations), total, thinking on / off | 673 / 650 tok/s |
| GSM8K-200 (5-shot), correct of 200, thinking on at medium / thinking off | 199 / 197 |
| Sessions held at once (3.0.0 run) | 3 × 262K and 6 × 131K, every session resident (re-sent prompts ≥ 99.91 % cached), 0 preemptions |
| 8 MP image, one and two requests at once (3.0.0 run) | correct; lowest free memory 1,158 MiB on any card |
| KV pool | 924,993 tokens |

## Quick start

This checkout includes the generated 0.33 launcher. Build and install the engine from this checkout using the repository-wide [release instructions](../../release/README.md); installation and container qualification are separate release checks.

The shared 0.33 installer is integrated. The dependency lock is complete: 223 exact pins with artifact SHA-256 hashes, resolved with uv; a dry-run `--require-hashes` install resolves. From the repository root, with the Hugging Face CLI available:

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

Set `VENV` to the environment in which this checkout was installed. Reference host: NVIDIA driver 610.43.02 (reports CUDA 13.3). The release lock selects a matched CUDA 13.0 toolkit (nvcc, crt, nvvm, nvJitLink 13.0.88, cccl 13.0.85, runtime 13.0.96, the pair torch 2.14.0 cu130 ships with); the 3.0.0 release wheel was served on it by every recipe (2026-10-20); the 3.0.2 wheel was served on it on 2026-11-04 by Flash-Next, Qwen3.8-27B (1, 2 and 4 GPUs), Nemotron 3.5 Super VL and Ornith 1.5, each with a 262K request. Other CUDA 13.x drivers (R580 or later) are expected to work through CUDA minor-version compatibility, but are untested. See the [driver requirements](../../release/install-0.33.md). The checksum list leaves out the HF card's `README.md`, so card edits do not affect verification.

## Launcher defaults

| Setting | Generated Swift profile |
|---|---|
| Profile | `fn-swift1.5-quad-3090` (select explicitly; automatic hardware selection chooses Flash-Next) |
| Hardware/layout | 4× RTX 3090 24 GB with P2P; TP2 × PP2 + EP, layer partition 25,23 |
| Context/admission | 262,144 tokens per request, 8 sequences, 1,056 batched tokens by default (`CHUNK` 1,024 plus one verify row per session slot; 1,024 with `PREFILL_RUNS=0`) |
| KV | FP8 E4M3, `--kv-cache-memory-bytes 4100000000` per card; [Swift-specific scales](scales/kv_scales-swift-e4m3.json) |
| Images | Up to 42; default cap 8,388,608 pixels per image, overridden with `IMG_CAP_PX` |
| MTP | K=3, full-vocabulary head (`DRAFT_HEAD=bf16\|int8\|int4`, default bf16); reduced draft vocabulary removed in 3.0.1 (`REDUCED_DRAFT_VOCAB` / `DRAFT_VOCAB` stop the launch; an empty value, or `REDUCED_DRAFT_VOCAB=0`, is accepted) |
| Caching | Prefix caching and RecoverSSM, block size 4,096, prefix-match unit 64; FGPC **on** (since 3.0.2.1, from the Flash-Next launcher) |
| Thinking/tools | Thinking on at `medium` (`xhigh` per request); Qwen3 reasoning and Qwen3 coder tool parsers |
| Served names | `flash-next-v2`, `flash-next`, `flash-mtp`, `flash-next-mtp` |
| Endpoint | `127.0.0.1:8000` by default; `HOST`, `PORT`, `MODEL_NAME` override it |

Additional vLLM arguments follow the checkpoint path. See the [reference](docs/reference.md#build-and-serve) for environment overrides. The tested Swift profile is the P2P-on 4 x RTX 3090 row. Other hardware has untested Swift rows (a no-P2P quad, sm_89, sm_86 48 GB and sm_80 layouts); two of them are 🟡 testing, their full-model runs passed on cloud-hosted cards with kernel parity qualification still to run: `fn-swift1.5-quad-24g-sm89` (4 x RTX 4090 24 GB) and `fn-swift1.5-sm80-64g-x2-pp2` (2 x CMP 170HX 64 GB). `merlin serve swift1.5` picks one that fits the host, or name it with `--profile`; they are listed in the [hardware matrix](../../docs/merlin/hardware-matrix.md).

## Talk to it

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"flash-next","messages":[{"role":"user","content":"Hello!"}],"chat_template_kwargs":{"enable_thinking":false}}'
```

Requests may choose `reasoning_effort` or disable thinking through `chat_template_kwargs`. At `xhigh`, a short output cap can end inside reasoning before answer content appears.

## Documentation

- [Reference](docs/reference.md): generated launcher contract, hardware, memory evidence and checks.
- [Changelog](CHANGELOG.md): Merlin 3.0.0 recipe changes and earlier releases.
- [2026-10-06 bench card](benchmarks/2026-10-06/BENCH-CARD.md) and [loop check](docs/loop-check.md): historical vLLM 0.30 measurements, not Merlin 3.0.0 qualification.
- [Container](../../container/README.md): repository-wide route; Swift container build and serving remain unqualified.

## Known limitations

The generated launcher ran clean in its 2026-10-16 boot-and-check run and in the 3.0.0 bench card. The 544 MiB result (20 MiB above the floor) records the generated launcher's measured 8 MP stage-0 margin; it is not a guarantee for larger images, other layouts or other hardware. Legacy speed, quality and cache-reuse numbers remain in their dated records.

## Credits

Qwen ([Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)), UkisAI
([Swift 1.5](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next)), Intel
([AutoRound INT4 experts](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)), RadixArk
([FP8 PLE table](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)), DominikBucko
([MTP INT4 packing recipe](https://github.com/DominikBucko/qwen38-flash-next-2x3090)), and the Merlin engine on
[vLLM](https://github.com/vllm-project/vllm). Checkpoint provenance is in the
[reference](docs/reference.md#checkpoint).

## License

Code in this directory (the launcher and the documentation): Apache-2.0 (the repository's `LICENSE`); the
engine is the repository root and carries its own licence and `NOTICE`. The KV-scale sidecar
(`scales/kv_scales-swift-e4m3.json`) and the checkpoint you serve are subject to the Swift Open License v1.0
(`licenses/LICENSE-SWIFT`) and the Qwen Community License 1.0 (`licenses/LICENSE-QWEN`). Two terms to know before commercial use:

- Swift Open License: Commercial Use by a Legal Entity with US$1,000,000 or more in gross revenue (most recent fiscal
  year, with its affiliates) is not licensed; a Qualified Non-Profit Organization's Non-Commercial or Research Purposes
  are exempt, and UkisAI offers a separate Swift Enterprise License (§§1 and 5).
- Qwen Community License: a product or service with more than 100,000,000 monthly active users or more than
  US$20,000,000 monthly revenue must display the model name prominently; a Model as a Service or AI Work Assistant
  business needs a separate Qwen licence before commercial use, with a narrow internal-use exception (§§1–2).

The full summary is in [docs/reference.md](docs/reference.md#licence-detail). It is not legal advice; the licence texts
govern. "UkisAI" and "Swift" are UkisAI's names, used here only to describe where the weights come from.
