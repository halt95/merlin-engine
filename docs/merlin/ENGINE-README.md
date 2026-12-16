<!-- Modified by the Merlin project from the upstream vLLM README; see NOTICE. -->
# Merlin engine

Merlin is a vLLM fork tuned for NVIDIA Ampere and Ada (**sm_80, sm_86 and sm_89**) GPUs, with model recipes for the seven checkpoints below, plus the Hy4 Flash, Inkling 2 Mini and Qwen4-35B-A3B lanes (the abliterated Qwen4 lane ships in 3.0.3.0 with the rotated pack of huihui-ai's Huihui-Qwen4-35B-A3B-abliterated). **Merlin 3.0.3.0 is built on vLLM 0.35.0.** It combines the engine, launchers, checkpoint checksums and installation tooling in one repository. Model weights stay on Hugging Face.

The fork carries the sm_86 FP8 QSA attention reader, host-memory PLE embedding offload, RecoverSSM, prefix-cache retention, persistent top-k and guard telemetry. It serves an OpenAI-compatible API with vision, reasoning and tool calling. See the [upstream vLLM README](https://github.com/vllm-project/vllm/blob/v0.35.0/README.md) and [vLLM documentation](https://docs.vllm.ai/); Merlin changes are described in [CHANGELOG.md](../CHANGELOG.md) and [NOTICE](../../NOTICE).

## Models

The [models/ index](../../models/README.md) leads to each recipe's launchers, requirements, checksum list and licences.

| Recipe | Recipe version | Hugging Face checkpoint | Reference layout |
|---|---|---|---|
| [Flash-Next](../../models/flash-next/README.md) | 3.0.0 | [Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) | 4× RTX 3090, TP2 × PP2 + EP |
| [Swift1.5](../../models/swift1.5/README.md) | 3.0.0 | [Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Qwen3.8-Flash-Next-W4A16-Merlin) | Same quad layout; tested on the reference host (Merlin 3.0.0 release bench card) |
| [Swift1.5-Huihui](../../models/swift1.5-huihui/README.md) | 3.0.0 | [Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Swift1.5-Huihui-Qwen3.8-Flash-Next-W4A16-Merlin) | Same quad layout; tested on the reference host (Merlin 3.0.0 release bench card) |
| [Qwen3.8-27B](../../models/qwen38-27b/README.md) | 3.0.0 | [Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin) | 1× RTX 3090 TP1, 2× TP2 or 4× TP4 |
| [ThinkingCap](../../models/thinkingcap/README.md) | 3.0.0 | [ThinkingCap-Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin) | Profile of the 27B recipe; separate weight licence |
| [Nemotron 3.5 Super VL](../../models/nemotron-super-vl/README.md) | 3.0.0 | [Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin](https://huggingface.co/halt95/Nemotron-3.5-Super-VL-120B-A12B-W4A16-Merlin) | 4× RTX 3090 |
| [Ornith 1.5](../../models/ornith1.5/README.md) | 3.0.0 | [Ornith-1.5-122B-A10B-W4A16-Merlin](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin) | 4× RTX 3090, with or without P2P |
| [Hy4 Flash](../../models/hy4flash/README.md) | none | [Hy4-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin) | 4× RTX 3090 (testing); 8× RTX 3090 and 4× or 8× 48 GB Ada untested; `./setup.sh --model hy4flash` |
| [Inkling 2 Mini](../../models/inkling2-mini/README.md) | none | [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (official checkpoint) | 1, 2 or 4× RTX 3090 (experimental, testing); `./setup.sh --model inkling2-mini` |
| [Qwen4-35B-A3B](../../models/qwen4-35b-a3b/README.md) | none | [Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) | 4× or 2× RTX 3090 tested (new in 3.0.2.4; DFlash2 on every row and 24 / 32 seats since 3.0.3.0); 63 rows, the rest untested; `./setup.sh --model qwen4-35b-a3b` |
| [Qwen4-35B-A3B-abliterated](../../models/qwen4-35b-a3b-abliterated/README.md) | none | [Qwen4-35B-A3B-abliterated-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin) (huihui-ai's model on the rotated pack) | 4× or 2× RTX 3090, the same rows and statuses as Qwen4-35B-A3B (new in 3.0.3.0; the weights are published at release); `./setup.sh --model qwen4-35b-a3b-abliterated` |

Recipe versions stay at 3.0.0 in Merlin 3.0.3.0 (the VERSION files are unchanged); the recipe changes are in the
[changelog](../CHANGELOG.md). The previous public release is Merlin 3.0.2.5.

## Install and serve

Use Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9 or newer; the release wheel's native libraries need at most GLIBC_2.34), a CUDA 13.x NVIDIA driver (R580 or later), Python 3.13 with venv support and headers, and uv. The engine installs from the prebuilt release wheel (sm_80, sm_86 and sm_89); building it from source instead needs C/C++ and Rust build tools and the prerequisites in [release/](../../release/README.md). For Flash-Next, plan for a 96 GB host-RAM allocation and at least 1 GiB of shared memory. The checkpoint is ~115 GiB; allow room for it plus caches, the build environment and any container image. Keep the GPUs free of other CUDA processes. The hardware matrix describes PCIe, BAR1 and P2P requirements.

Reference host: NVIDIA driver 610.43.02 (reports CUDA 13.3). The release lock selects a matched CUDA 13.0 toolkit (nvcc, crt, nvvm, nvJitLink 13.0.88, cccl 13.0.85, runtime 13.0.96, the pair torch 2.14.0 cu130 ships with); the 3.0.0 release wheel (vLLM 0.32.0) was served on it by every recipe (2026-10-20); the 3.0.2 wheel was served on it on 2026-11-04 by Flash-Next, Qwen3.8-27B (1, 2 and 4 GPUs), Nemotron 3.5 Super VL and Ornith 1.5, each with a 262K request. Other CUDA 13.x drivers (R580 or later) are expected to work through CUDA minor-version compatibility, but are untested. See the [driver requirements](../../release/install-0.35.md).

**Install status:** the shared installer, engine wheel and FlashInfer 0.7.6.post1 tile tooling are integrated on vLLM 0.35.0. The dependency lock (`release/requirements-0.35.lock`) is complete: 224 exact pins with artifact SHA-256 hashes, resolved with uv. A fresh install from the 3.0.0 release wheel was verified on the reference host and on a second host with 4× RTX 4090 (2026-10-20, about 1.5 minutes, no native build); fresh installs from the 3.0.2.1, 3.0.2.2 and 3.0.2.3 release wheels passed (the 3.0.2.3 one on a CPU-only host, 2026-11-28; see [release/README.md](../../release/README.md)); the 3.0.2.5 wheel was installed, verified and served on 2 x RTX 3090 (2026-12-07), and the 3.0.3.0 wheel is the one in [release/README.md](../../release/README.md); a GPU-host install of the 3.0.3.0 wheel is covered by the bench cards' install tests, not repeated here. The container image is not yet qualified. Historical recipe sections and bench cards describe vLLM 0.30 or 0.32; the Merlin 3.0.0 notes use the 2026-10-15 measurements.

**Quick start** (one command: host checks, a few questions with recommended defaults, every download shown with its size, the prebuilt wheel in about 1.5 minutes, the checkpoint verified, the server started):


```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh
```

Ctrl+C stops the server; `./setup.sh` again starts it straight away with the saved answers; `git pull && ./setup.sh` updates the engine without re-downloading the model. `--yes --model 27b` answers nothing, `--dry-run` shows the plan, `--reconfigure` asks again; every option, the update flow, where things live and how to uninstall are in [docs/SETUP.md](../../docs/SETUP.md), and [docs/how-to-serve.md](../../docs/how-to-serve.md) walks through it end to end. Nothing is installed system-wide (uv and Python 3.13 live under `.merlin/`, the engine in `venv/`).

**Manual route.** From the Merlin 3.0.3.0 checkout, install once with the shared [release/install-env.sh](../../release/install-env.sh), download a checkpoint, then serve it:

```bash
# Run from the repository root.
curl -fLO https://github.com/halt95/merlin-engine/releases/download/merlin-v3.0.3.0/vllm-0.35.0+merlin3.0.3.0.89ebf9e7a9-cp313-cp313-linux_x86_64.whl
MERLIN_WHEEL="$PWD/vllm-0.35.0+merlin3.0.3.0.89ebf9e7a9-cp313-cp313-linux_x86_64.whl" bash release/install-env.sh ./venv   # prebuilt engine for sm_80, sm_86 and sm_89, checked against release/merlin-wheel.sha256
# without MERLIN_WHEEL the installer compiles the engine instead (about 1.5 hours on 8 cores)

# Download the checkpoint separately with the Hugging Face CLI.
venv/bin/hf download halt95/Qwen3.8-Flash-Next-W4A16-Merlin --revision cec53e9f90e5995b81691604ec0b32191debf797 --local-dir /path/to/flash-next
(cd /path/to/flash-next && sha256sum -c /path/to/merlin-engine/models/flash-next/checkpoint.sha256)

# Serve it.
venv/bin/merlin serve /path/to/flash-next          # identifies the checkpoint, picks the profile for this host, starts vllm
venv/bin/merlin serve /path/to/flash-next --dry-run   # show the resolved cards, environment and vllm command first
```

`merlin serve` works for every checkpoint (Flash-Next, Swift1.5, Swift1.5-Huihui, 27B, ThinkingCap, Nemotron Super VL, Ornith 1.5, Inkling 2 Mini, Hy4 Flash, Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated): it reads `config.json` and the recipes' checksum lists to name the checkpoint (or take the name first: `merlin serve 27b /path/to/27b`), picks the largest **tested** layout that fits the GPUs it finds (a bigger host gets a card subset and a hint for the free cards; `--tp N`, `--profile ID`, `--instances N` and `GPUS=` narrow or multiply the choice), and starts the server through the one launcher, `tools/merlin/launch.py`. Every launcher knob (`PORT`, `HOST`, `KV_BYTES`, `MAX_PIXELS`, `RECOVERSSM`, `LPT`, `CHUNK`, `BLOCK_SIZE`, ...) is an environment variable, as before.

**Script guard (CJK / Hangul / Kana masking), on by default since 3.0.3.0.** Every server `merlin serve` and the recipe launchers start now runs with `MERLIN_SCRIPT_GUARD=latin`: CJK, Hiragana, Katakana and Hangul tokens are masked in the thinking and the answer of every request (scope `all`), so an English prompt does not come back with stray Chinese. It is on for every lane (Flash-Next family, Qwen4, 27B, Nemotron Super VL, Ornith, Inkling 2 Mini, Hy4 Flash) and the launcher prints a note naming it. Measured cost on Qwen4 2x RTX 3090: -0.2 % at one stream and -0.8 % at eight streams; at temperature 0 the output of prompts that produce no CJK is token-identical. To turn it off for the whole server export `MERLIN_SCRIPT_GUARD=off` (`0`, `none` and `false` also work) before `merlin serve`; a value you export always wins over the row's own default (`script_guard_default` in the row or its registry file; no row sets one in this release). To turn it off for one request, for example to get Chinese or Japanese text, send `vllm_xargs={"merlin_script": "off"}`; a request can also narrow the mask to the answer with `"merlin_script_scope": "content"`. A value that is not one of these words is refused at launch.

**Advanced: the recipe launchers.** `models/<recipe>/serve.sh` (and `serve-tp4.sh` / `serve-1card.sh` for 27B, ThinkingCap's forwarding pair) still exist and take the same arguments and knobs as in every earlier release; since Merlin 3.0.0 each is a short shim that calls `tools/merlin/launch.py --profile <its reference profile>`, so `bash models/flash-next/serve.sh /path/to/flash-next` and `MODEL=/path/to/27b bash models/qwen38-27b/serve.sh` run through the same launcher with that recipe's reference profile. The generated launchers under `tools/merlin/launchers/` pin the other hardware rows the same way.

The release dependency requirements include **torch 2.14.0**, **Triton 3.8.0**, **FlashInfer 0.7.6.post1**, **humming-kernels 0.1.20**, **Pillow 13.0.0**, **Transformers 5.20.2** and **instanttensor ≥ 0.2.2**. The 27B sm_86 profiles require the small-q FP8 verify tile and `FLASHINFER_SM8X_FP8_SMALLQ=cta32`; use the release patch/proof tooling, rather than a stock FlashInfer installation. The installer and its lock file own the full dependency set.

## Running under systemd

`merlin serve` (and `tools/merlin/launch.py`, which the `serve.sh` shims call) exits **78** when it refuses a configuration on purpose: an unqualified row or flag combination (for example `--spec dflash2` on a row with no DFlash2 geometry), a knob out of range, a swarm or KV RAM cache size that was never qualified, a checkpoint that does not match its row. The refusal comes about a second after the start, before anything loads, and the message ends with "this is a configuration refusal; restarting will not help (exit 78)". Retrying repeats it, so a supervisor must not restart it. 78 is EX_CONFIG from sysexits.h; the launcher, Python (1, 2) and vLLM (1) use no other meaning for it.

```ini
[Unit]
Description=Merlin serve
# stop a crash loop that never recovers; a refusal is already excluded below
StartLimitIntervalSec=3600
StartLimitBurst=5

[Service]
ExecStart=/opt/merlin-engine/venv/bin/merlin serve /models/flash-next
Restart=on-failure
RestartSec=10
# a configuration refusal (exit 78) is final: do not restart it
RestartPreventExitStatus=78
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

`Restart=on-failure` restarts every non-zero exit, so without `RestartPreventExitStatus=78` a refused configuration restarts again and again (one reported unit restarted 112 times). With it, systemd marks the unit failed on the first refusal and leaves the message in `journalctl -u <unit>`. `RestartPreventExitStatus=` also works with `Restart=always`, as in the shipped `models/flash-next/lxc/flash-next.service`.

| Exit | Meaning | Restart? |
|---|---|---|
| 0 | clean stop | no (or `Restart=always`) |
| 78 | configuration refused by design (the launcher's plan, flag, knob, geometry and qualification checks) | never: fix the unit or the environment |
| 1 | engine start or verification failed, a build or toolchain check failed, the host-RAM floor was missed, or another transient failure | yes, bounded by `StartLimitBurst` |
| 2 | usage error, a port in use, an unreadable file, an unresolvable host | yes, bounded by `StartLimitBurst` |
| 3 | `merlin serve` found no usable profile for the GPUs it sees (a driver or card that is not up yet can clear) | yes, bounded by `StartLimitBurst` |

The engine's own startup guards (the compile-profile and PLE-pull checks in `vllm/v1/e2_guards.py`) run after the launcher has started vLLM, so their refusals exit 1 like any engine start failure; their message carries the same "restarting will not help" sentence, and `StartLimitBurst` stops the loop.

## Hardware

Summary of the [hardware matrix](../../docs/merlin/hardware-matrix.md). A build target or community profile is not a hardware qualification.

| Hardware and model | Layout | KV pool (tokens) | Evidence |
|---|---|---|---|
| 4× RTX 3090: Flash-Next / Nemotron Super VL / Ornith 1.5 | TP2 × PP2 + EP (partition 25/23; 46/42; 25/23) | 886,980 / 1,856,367 (1 × 1M) / 894,618 | 🟢 Tested on the reference host |
| 4× RTX 3090 without P2P: Flash-Next; 27B TP4; Ornith 1.5 | TP2 × PP2 (the default); TP1 × PP4 by name (`--profile fn-quad-3090-nop2p-pp4`, partition 12/13/13/10: prefill +47-53 %, decode -14 %); Ornith, same recipe with P2P off | TP2 × PP2: ~886,980 (estimate); PP4: 858,866 (engine replay); Ornith 977,838 | ⚫ Untested (Flash-Next TP2 × PP2, 27B TP4; boot-checked with `--swarm` on 4× RTX 3090 without P2P, 2026-11-01); 🟢 Tested on the reference host with P2P off, 2026-10-19 (Flash-Next PP4); 🟢 Tested on a 4× RTX 3090 host without P2P, 2026-10-21 (Ornith) |
| 8× RTX 3090, Flash-Next | TP2 × PP4; TP4 × PP2 alternative | Estimated; confirm at boot | ⚫ Untested |
| 1× or 2× RTX 3090, 27B | TP1 (4 MP images) or TP2 | 271,506 / 817,926 (3.0.3.0; 826,689 on 3.0.2.x) | 🟢 Tested on the reference host |
| 4× RTX 3090, 27B | TP4, RecoverSSM on | 2,012,105 | 🟢 Tested on the reference host |
| sm_80 (A100, A30, CMP 170HX) and sm_89 (Lovelace) | Hardware-specific profiles | 4× CMP 170HX 64 GB Flash-Next (PP4 × TP1, FP8 KV): about 9,007,559 (estimate; 4,638,492 was the BF16 pool measured on 2026-10-19); 48 GB Ada rows (L40S, RTX 6000 Ada, modified RTX 4090 48 GB), estimates only | 🟡 Testing (full-model runs on cloud-hosted cards): the 4× RTX 4090 24 GB rows (Flash-Next, Swift1.5, the 27B on two or four cards, Nemotron) and the CMP 170HX 64 GB 27B and Nemotron rows; ⚫ Untested: every other profile, including the Flash-Next FP8 rows on CMP 170HX 64 GB and every 48 GB Ada row |

Flash-Next on two 24 GB cards is not implemented (it would need a host-RAM expert tier); single-card 27B is tested on the reference host (2026-10-21: 4 MP images, one 262K or two 131K sessions; 8 MP needs two or more cards). The generated Swift launcher passed a boot-and-check run on 2026-10-16 and the Merlin 3.0.0 release bench card (2026-10-20, after the 2026-10-17 pre-release bench run): the Swift quad is tested on the reference host. The generated Huihui launcher passed a boot-and-check run on 2026-10-16 and the Merlin 3.0.0 release bench card (2026-10-20): the Huihui quad is tested on the reference host. Swift's 27 T=0 outputs matched the Flash-Next quad despite argv differences; Huihui was checked on its own boot, image, and GSM8K run. Broader hardware and performance claims remain separately scoped.

## Measured on RTX 3090

Design-point and cache results below were measured on RTX 3090 GPUs with a pre-release vLLM 0.32 build on 2026-10-15; they are not 0.35 measurements. The release-candidate engine and then the merged release-candidate engine matched that reference's T=0 tokens and logprobs on four configurations, with 28/28 documents plus four controls per configuration. Tile results used a separate 0.32 candidate build. These results describe the served configurations; other GPUs and the final assembled release tree require separate qualification. Aggregate throughput and inter-token latency describe different benchmark windows.

| Design point | Aggregate decode | Per-agent time | Preemptions |
|---|---|---|---|
| Flash-Next, 6×127K | 574.5 tok/s | 10.78 ms/tok | 0 |
| 27B TP4, 14×127K | 439.5 tok/s | 31.79 ms/tok | 0 |

Flash-Next cold prefill at that design point was **5,423 tok/s**. With MTP off, the 32K follow-up cache-hit ratios were **0.998** for Flash-Next (TTFT **5.78 → 0.315 s**) and **0.9996** for 27B TP2 (**18.25 → 0.52 s**).

On a vLLM 0.32 candidate build with the FlashInfer 0.7.0.post1 tile enabled (not re-measured at these depths on 0.35 and FlashInfer 0.7.6.post1; the 3.0.2.1 bench card gives decode at 4K, 131K and 262K on the earlier vLLM 0.33 stack), 27B inter-token latency at **4K / 32K / 131K** was **19.99 / 21.41 / 25.27 ms** on TP2 and **15.83 / 16.62 / 18.37 ms** on TP4. The tile-on GSM8K-200 mean was **192.0/200**. These values supersede the earlier untiled 0.32 measurements; they do not qualify the final release assembly.

The Merlin image cap is **8,388,608 pixels (8 MP)**. 27B TP2 serves images up to 8 MP. With the vision-peak option on (`VLLM_MERLIN_VISION_PEAK=1`, the TP2 launcher default), the 50-item TP2 stress sweep's worst minimum free was 806 MiB per card (2026-10-15), above the 524 MiB floor. A separate knob OFF/ON identity check matched tokens and logprobs on 6/6 prompts. Flash-Next (902 MiB) meets the target. 27B TP4 left 690 MiB free on the retired RecoverSSM-off pin; at the shipped chunk 4096 with RecoverSSM on, the 2026-10-20 bench card measured 862 MiB lowest free (one 8 MP image, two at once, and four in one prompt; 2 cards: 886 MiB), above the 524 MiB floor. Swift's 2026-10-15 window left 902 MiB free on stage 0; the generated Swift launcher passed the 2026-10-16 8 MP burst after 8K prefill with 544 MiB stage-0 minimum free, 20 MiB above the 524 MiB floor. The generated Huihui launcher independently passed the same gate with 902 MiB minimum free. The chunked vision encoder is inert at this cap; larger caps need separate qualification.

## Moving from qwen38-flash-next-3090s v2.5.x

The engine now lives at the repository root, and recipes live under `models/<model>/`. Use `release/install-env.sh` with a fresh environment for the new checkout; the old bundle-and-patch installation and versioned script paths belong to their old release tags. If your clone's remote points at the old URL:

```bash
git remote set-url origin https://github.com/halt95/merlin-engine.git
```

Flash-Next and the 27B both run FGPC (`--enable-mamba-shared-prefix-checkpoint`): a first turn behind a shared prompt of at least one attention block resumes from the shared-prefix junction; a shorter shared prefix is not cached. On `fn-quad-3090` the row also sets `--prefix-cache-retention-interval 16384` (restore points every 16,384 tokens; no other row sets it): measured on 4 x RTX 3090, an edited turn at about 125K tokens answered in 2.09 s instead of 18.67 s, append turns were unchanged, no pool was lost and the tokens were identical. The block is 4,096 tokens on Flash-Next and 1,024 tokens on the 27B four-card rows; the other 27B rows take the block size vLLM computes for the hybrid layout (960 tokens on one RTX 3090). vLLM 0.35 has no `--mamba-cache-mode` (removed upstream; Mamba prefix caching follows `--enable-prefix-caching`) and the launchers no longer pass it; drop it from any `vllm serve` command of your own. The native context remains 262,144 tokens and no shipped profile enables YaRN. A YaRN extension is opt-in through `--hf-overrides` (recipe in [How to serve](../how-to-serve.md#longer-context-with-yarn-flash-next)), is tested on Flash-Next at 393K and 524K (MTP and DFlash2) and 917K (MTP), and changes numerics from the 0.30 releases. Sequence parallelism is off by default and can change output rounding. Oversubscribing the KV pool can still thrash prefix caching, and the upstream `qwen3_coder` parser can drop JSON-form `<tool_call>` blocks.

## Licence and security

The engine is Apache-2.0; retain [LICENSE](../../LICENSE), [NOTICE](../../NOTICE) and applicable third-party notices. Weight licences vary by checkpoint: see each recipe's `licenses/` directory and HF card, especially the Swift and ThinkingCap terms. See [SECURITY.md](../../SECURITY.md) for private vulnerability reporting and deployment assumptions.
