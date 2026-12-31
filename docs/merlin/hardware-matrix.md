# Merlin hardware: tested setups

Merlin 3.0.3.4, vLLM 0.35 base. The setups below were run and checked on the reference host: 4 x RTX 3090 24 GB at 220 W, PCIe Gen4 x16, P2P over the open-kernel-module patch, 96 GiB RAM (152 GiB for Muse Glimmer 1.5). Each model's bench card has the measured figures. The table lists Flash-Next, Qwen4-35B-A3B, ThinkingCap-Qwen4-35B-A3B, NemoChonk Nano 95B-A7B, Muse Glimmer 1.5 30B, Qwen3.8-27B, Nemotron Super VL and Ornith 1.5; the tested rows of Swift 1.5, Swift 1.5-Huihui, Hy4 Flash, Hy4.1 Flash and Inkling 2 Mini are in [hardware-profiles.md](hardware-profiles.md).

Every other GPU, layout and profile, with its calculated KV pool and its status (tested, testing, untested or community-validated), is in [hardware-profiles.md](hardware-profiles.md).

## Tested setups

| Platform | Model | Layout (profile) | Concurrent requests | Context fit (pool) | P2P | Label |
|---|---|---|---|---|---|---|
| 4 x RTX 3090 24 GB (the reference host) | Flash-Next | TP2xPP2+EP (`fn-quad-3090`); 16 concurrent requests on the named opt-in row `--profile fn-quad-3090-seats16` (untested, 980,346-token pool) | 8 (16 on the opt-in row) | 3 x 262K or 6 x 131K (980,346) | needed | **tested on the reference host** |
| 4 x RTX 3090 24 GB (the reference host) | Qwen4-35B-A3B ([Qwen4 page](../../models/qwen4-35b-a3b/README.md)) | TP2xPP2+EP (`fn-qwen4-35b-quad-3090`), FP8 KV, 1M native context | 24 (32 with `--swarm`) | **5,043,151 tokens** (the DFlash2 default at 24 seats at 15,500,574,720 B per card, 1,314 whole blocks, checked on the reference host on 2026-12-28 and reproduced exactly by the replay; MTP 4,510,855 at 16,151,740,416 B, 1,141 blocks; 4,893,354 read at boot at 8 seats): 16 x 262K or 4 x 1M by pool division | needed | tested at 8 seats (boot, smoke, GSM8K-100 98, a 1M needle) and at 24 default seats (boot fit, free-memory floor, a 262K request and 24 concurrent requests passed at the pins above, 1,514 tok/s in total at 24 concurrent 4K requests on DFlash2, rotated pack, release build); 32 `--swarm` seats checked on 2026-12-14 at the 1,122-block swarm pin; see the [Qwen4 bench card](../../benchmarks/2026-12-30/Qwen4-35B-A3B-BENCH-CARD.md) |
| 2 x RTX 3090 24 GB (also 2 x 24 GB sm_89, 2 x 32 GB sm_89) | Qwen4-35B-A3B | TP2+EP (`fn-qwen4-35b-2x3090`, without P2P `fn-qwen4-35b-2x3090-nop2p`, `fn-qwen4-35b-2x24g-sm89`, `fn-qwen4-35b-2x32g-sm89`); images up to 8 MP | 24 on `fn-qwen4-35b-2x3090` (32 with `--swarm`); 24 on the sm_89 cards at the DFlash2 default (8 with `--spec mtp`) | 2 x 24 GB: **1,477,361 tokens** (24 seats under DFlash2 at 8,965,324,800 B per card, 380 whole blocks, checked on the reference host and reproduced exactly by the replay; MTP 1,436,351 at 9,446,621,184 B, 364 blocks; 1,596,516 read at boot at 10 seats), 4 x 262K or 1 x 1M by pool division; without P2P on 2 x RTX 3090: 1,243,478 tokens (320 blocks); 2 x 32 GB: estimate ~2,697,452 tokens at the default DFlash2 pin (MTP ~2,920,185) | on (3090; off on the `-nop2p` row) / any | tested on 2 x RTX 3090 with P2P at 8 and 10 seats (boot, 262K and 1M needles, GSM8K-100 scored 98 and 97) and at 24 default seats (boot fit, free-memory floor, a 262K request and 24 concurrent requests passed at the pins above, DFlash2 and MTP); the 32-seat `--swarm` pin (the DFlash2 pin) booted and served 32 concurrent requests and a cold 262K request; untested without P2P and on the other cards |
| 4 x RTX 3090 24 GB (the reference host) | ThinkingCap-Qwen4-35B-A3B ([page](../../models/qwen4-35b-a3b-thinkingcap/README.md)) | TP2xPP2+EP (`fn-qwen4-35b-thinkingcap-quad-3090`), FP8 KV, 1M native context | 24 | **5,043,151 tokens** (the DFlash2 default, read at boot with Qwen4-35B-A3B on 2026-12-28; MTP 4,510,855, read at boot with this pack): 16 x 262K or 4 x 1M by pool division | needed | tested at the 24 default seats (boot fit, needles at 131K, 262K and 1M 6 of 6, an 8 MP image above the memory floor, 24 concurrent requests, DFlash2 and MTP); `--swarm` and the KV RAM cache are untested; see the [bench card](../../benchmarks/2026-12-30/ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md) |
| 2 x RTX 3090 24 GB | ThinkingCap-Qwen4-35B-A3B | TP2+EP (`fn-qwen4-35b-thinkingcap-2x3090`); images up to 8 MP | 24 | **1,477,361 tokens** (the DFlash2 default; MTP 1,436,351; both read at boot at the pins of `fn-qwen4-35b-2x3090`): 4 x 262K or 1 x 1M by pool division | needed | tested at the 24 default seats (boot fit, needles at 131K, 262K and 1M 6 of 6, GSM8K-300 293 of 300, an 8 MP image above the memory floor, 24 concurrent requests, DFlash2 and MTP); `--swarm` and the KV RAM cache are untested; see the [bench card](../../benchmarks/2026-12-30/ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md) |
| 4 x RTX 3090 24 GB (the reference host) | NemoChonk Nano 95B-A7B ([page](../../models/nemochonk/README.md)) | TP2xPP2+EP, DCP2, 1M context, W8A16 trunk, split draft head (`nemochonk-pp2tp2-3090`); the no-P2P twin is `nemochonk-pp2tp2-3090-nop2p` | 8 (24 with `--swarm`, experimental) | **3,393,797 tokens** (1,929 blocks, read at boot; 3,821,320 on the no-P2P twin): one 1M request | needed (the no-P2P twin is tested too) | tested on both rows (see the [bench card](../../benchmarks/2026-12-30/NemoChonk-Nano-95B-A7B-BENCH-CARD.md)); the three-card row, `nemochonk-tp4-3090` and every other NemoChonk row are untested |
| 1 x RTX 3090 24 GB | 27B | TP1 with vision (`27b-tp1-3090`) | 2 | 1 x 262K or 2 x 131K (271,506 measured); 4 MP images; 8 MP does not fit on one card | n/a | **tested on the reference host** |
| 2 x RTX 3090 24 GB | 27B | TP2 (`27b-tp2-3090`) | 16 | 3 x 262K or 6 x 131K (817,926 on 3.0.3.0; 826,689 on 3.0.2.x) | needed | **tested on the reference host** |
| 4 x RTX 3090 24 GB | 27B | TP4 (`27b-tp4-3090`) | 24 | 7 x 262K or 14 x 131K (1,989,326) | needed | **tested on the reference host** |
| 4 x RTX 3090 24 GB | Nemotron Super VL | TP2xPP2+EP, MTP K=3 (`svl-quad-3090`) | 9 | 1 x 1M or 5 x 262K (1,856,367 measured); 8 MP images accepted, downscaled to ~3.4 MP | needed | **tested on the reference host** |
| 4 x RTX 3090 24 GB | Ornith 1.5 | TP2xPP2+EP, MTP K=3 (`ornith-quad-3090`) | 8 | 3 x 262K (853,953; 894,618 on 3.0.2.x) | needed | **tested on the reference host** |
| 4 x RTX 3090, no P2P | Ornith 1.5 | the same recipe without P2P (`ornith-quad-3090-nop2p`) | 8 | 3 x 262K (977,838) | off | tested on a 4 x RTX 3090 host without P2P (PCIe x8) |
| 2 x RTX 3090 24 GB | Muse Glimmer 1.5 ([page](../../models/muse-glimmer/README.md)) | TP2 (`muse-glimmer-2x3090`), FP8 KV, DFlash2, 1M native context; images scaled to about 3.2 MP, video on (one clip per request, at most 16 pictures, no sound) | 8 | 2,360,018 tokens at 1M, measured | on | tested |
| 4 x RTX 3090 24 GB | Muse Glimmer 1.5 ([page](../../models/muse-glimmer/README.md)) | TP2xPP2 (`muse-glimmer-quad-3090`), or TP4 with `--profile muse-glimmer-quad-3090-tp4`; FP8 KV, DFlash2, 1M native context | 8 (32 on TP2xPP2 with `--swarm`, experimental) | TP2xPP2: 7,860,528 tokens, measured; TP4: 4,143,791 tokens, calculated | on | TP2xPP2: tested; TP4: started, untested |

## Flash-Next on 8 x RTX 3090 (octo)

On an 8-card RTX 3090 host with P2P, `merlin serve flash-next` prefers the tested `fn-quad-3090` row on four cards. To select the eight-card layout, use
`merlin serve flash-next /path/to/checkpoint --profile fn-octo-3090-tp2pp4` (untested / community-validated). The default is **TP2xPP4+EP** (cap 32, FP8 KV, partition 13,12,12,11); TP4xPP2 has cap 20 (partition 27,21). The partitions and the 2,048-token chunk are from a community eight-card report on Merlin 3.0.3.0 (GitHub #44, brandon-nuttall; [his card](../../benchmarks/2026-12-08-sm86-untested/Flash-Next-8x3090-community-BENCH-CARD.md)); the maintainers have no eight-card host, so all figures below are **untested estimates**. His starts read 4,592,906 and 2,728,367 tokens at the smaller pins of that release; the free memory he reported is what the pins below are calculated from.

| Registry profile | KV pin per card (untested estimate) | Pool (untested estimate) | 262K / 131K fit (untested estimate) |
|---|---|---|---|
| `fn-octo-3090-tp2pp4` | 11.89 GiB | 4,855,050 | 18 / 32 |
| `fn-octo-3090-tp4pp2` | 12.47 GiB | 2,793,903 | 10 / 17 |

The model has two KV heads, so more tensor parallelism can duplicate KV rather than shrink it. No eight-card run exists yet; to validate, report a pool-only boot, peak memory, and the checks below.

## Other platforms

- **sm_86 with more VRAM (RTX A6000, A40).** Capacities are untested estimates. An A40 reports ~45 GiB against the 48 GiB class, so preflight lowers the pin by ~3 GiB.
- **22.5 GiB cards (A10, A10G, L4).** Preflight lowers the KV pin for the VRAM shortfall, in whole blocks of the row (on the Qwen4 rows the DFlash2 pin is lowered automatically, in whole blocks, with a smaller pool); the pool and fit are estimates. Probe peer access with `nvidia-smi topo -p2p r`.
- **The tested label is name-gated.** Every row marked tested on the reference host matches the name `RTX 3090` only. Any other card on the row (RTX A5000, RTX 3090 Ti, 150 W A10 at 24 GB, ...) is reported **untested / community-validated**. The 🟡 testing label is gated the same way (`RTX 4090` or `CMP 170HX`).
- **Ampere sm_80 (A100, A30, CMP 170HX).** Build for sm_80 and use `WARM=0`. Profiles default to FP8 KV and P2P off; capacities are untested. On four 64 GB cards `merlin serve flash-next` picks `fn-sm80-64g-x4-pp4` (~70 % faster long-context prefill than the 2-card `fn-sm80-64g-x2-pp2` row); on 8 cards, one PP4 server on GPUs 0-3 (`--instances 2` starts two, ~69 GiB host RAM each).
- **Consumer Ada has no P2P by default.** NVIDIA's stock driver exposes no peer access on GeForce Ada, so the 4090 rows default to `P2P=off`. On such a host `merlin serve` keeps the 27B at the largest TP and prints the faster `merlin serve 27b <dir> --tp 1 --instances N` command.
- **Lovelace sm_89 (RTX 4090, modified RTX 4080 Super, L40S, RTX 6000 Ada, L4).** Build for sm_89 and use `WARM=0`; the profiles default to fp8 KV with bf16 selectable. The 48 GB Ada profiles are untested with estimated pools; the 4 x RTX 4090 24 GB rows of the 27B and Super VL are 🟡 testing. Flash-Next and Swift 1.5 passed full-model runs there in October with the KV pool of 3.0.3.3; at the larger one of 3.0.3.4 their rows are untested. `KV_BYTES=4095737856` starts at the size of those runs. The first boot compiles kernels.
- **No P2P.** NCCL moves data through host memory. The Flash-Next pools are measured on the reference host with software P2P off (980,346 tokens, `fn-quad-3090-nop2p`; 993,387, `fn-quad-3090-nop2p-pp4`); pools on other no-P2P hosts are estimates.

## Host requirements

Same for every Flash-Next row unless noted; preflight checks all of them ([reference](../../models/flash-next/README.md)).

| Requirement | Value |
|---|---|
| Host RAM | **96 GiB (98,304 MiB)** allocation. The FP8 PLE table takes about 47.7 GiB of host memory; the resident floor is roughly 69 GiB. Qwen4-35B-A3B's table takes about 19 GiB (FP8, default) or 38 GiB (BF16, `PLE_TABLE=bf16`). `--ple-store disk` (experimental) reads it from NVMe instead ([How to serve](../how-to-serve.md#the-ple-table-on-nvme-experimental)). |
| `/dev/shm` | Preflight warns below 1 GiB; container recipes allocate 8 GiB. |
| Driver | NVIDIA 580-series or newer (CUDA 13.x). Reference host: driver 610.43.02 (CUDA 13.3). Other CUDA 13.x drivers are expected to work but are untested. See the [driver requirements](../../release/install-0.35.md). |
| GPU state | Headless, with no other CUDA process. |
| glibc | **2.34 or newer** (Ubuntu 22.04, Debian 12, RHEL 9 or newer); `./setup.sh` refuses an older one. |
| Host type | Bare metal or LXC; VM passthrough and WSL2 receive a preflight warning ([WSL2](#wsl2)). |
| BAR1 (P2P only) | Preflight vetoes P2P below 1 GiB per card. Check `nvidia-smi -q -d MEMORY`. `P2P=ipc` (untested) needs peer access and BAR1 of 1 GiB or more between the cards of each tensor-parallel group only. On 8x RTX 3090, `merlin serve` chooses it when only cards of different pipeline stages lack peer access; this is calculated and hasn't run on such a host. `P2P=off` starts without it. |
| PCIe / power | Reference configuration: Gen4 x16 links, 220 W cap. Enable persistence before setting a cap. Other links and caps need measurement. |

## WSL2

Windows runs the engine only under WSL2, and no checkpoint has run there (⚫ untested; preflight warns and never
reports a tested row on WSL2). If you try it:

- **Pinned memory.** vLLM turns pinned host memory off on WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1` is set, on a
  WSL2 kernel 4.19.121 or newer (`wsl --update`). The host-resident embedding tables need it. The 27B, Super VL and Ornith launchers set it on WSL2; Flash-Next's
  leaves it to you, because Flash-Next can pin tens of GiB. NVIDIA notes that pinned memory under WSL is limited ([CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)).
- **WSL memory limit.** WSL2 gets 50 % of Windows RAM by default. Raise `memory=` in `%UserProfile%\.wslconfig`
  ([WSL configuration](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)), then run `wsl --shutdown`.
- **Peer-to-peer.** Peer access is usually absent under WSL2, so `merlin serve` picks the no-P2P row (with a serve script, set `P2P=off`).
- **Driver and toolkit.** Install the NVIDIA driver on Windows only, never inside WSL. The 0.35
  environment carries its own CUDA 13.0 toolkit, so leave `CUDA_HOME` unset. An external toolkit must pass the
  release's toolkit check ([install-0.35.md](../../release/install-0.35.md)): use the versioned `cuda-toolkit-13-0` package.

Reports from WSL2 runs are welcome ([Reporting a run](#reporting-a-run-the-community-validation-checklist)).

## Optional host upgrade: GPU unlock (GeForce GA102)

This is an optional, platform-level change. It is not a Merlin component, and Merlin runs without it; the bench numbers are measured with it.
[Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) is a third-party host kernel module (GPL-2) that lifts the GeForce cap on FP16/BF16 tensor math with FP32 accumulate, which the W4A16 GEMMs and attention use during prefill.

Measured on the reference host (4 x RTX 3090, 220 W cap, P2P on, 2026-10-25), single stream:

| Recipe | Prefill at 262K, stock to unlocked | Decode |
|---|---|---|
| Flash-Next TP2xPP2, MTP K=3 | about +16 % at every depth (TTFT 44.6 s to 38.3 s at 262K) | flat |
| Qwen3.8-27B TP2 | +28.6 % (TTFT 303.5 s to 235.8 s) | flat |

Prefill is the lever; decode does not move. The gain is limited by the power cap.

Before you install it:

- **Cold boot.** The unlock applies at a cold boot (power off, then on); unloading the module does not re-lock a card.
- **Firmware stays local.** The module's build step generates NVIDIA firmware images for personal use only; never redistribute them.
- **Version.** Upstream commit fc83321 broke RTX 3090 unlocks; use a revision without that regression (as of 2026-10-24).
- **Pinned kernels.** On a host with a pinned kernel and a patched (P2P) driver, `make install-deb` (DKMS) can rebuild the stock driver; build the `.ko` against the running kernel's headers instead.
- **Opt-in per card.** The module takes `gpu_unlock.targets=`; unlock one card first and compare it against a stock card.

**Checking it.** `merlin doctor` (as root, on the host itself) prints one line per card (`GPU unlock: on`, `off` or `unknown (<why>)`) and one for the module. `off` while the module is loaded most likely means the unlock failed on this boot. The check covers Ampere GA102 to GA106 (RTX 3050 to 3090 Ti) and Ada AD102 to AD107 (RTX 4060 to 4090); it is tested on RTX 3090 only, and the other cards are untested ⚫ (expected to work).

Since 3.0.1 every Merlin bench number is measured with this unlock on (220 W cap) plus P2P ([README](../../README.md)); earlier numbers are stock-card numbers. Say in a run report whether it was on.

## Running it

Run from the repository root on Linux with Bash, after building this checkout for sm_86, installing its serving environment in `venv/`, and making the Flash-Next recipe assets available under `models/flash-next/`. The draft head scores the full vocabulary and is BF16.

```bash
venv/bin/python tools/merlin/preflight.py

mkdir -p scripts
venv/bin/python tools/merlin/preflight.py --emit launcher --profile fn-octo-3090-tp2pp4 > scripts/serve-octo-3090-tp2pp4.sh
bash scripts/serve-octo-3090-tp2pp4.sh /path/to/Qwen3.8-Flash-Next-W4A16-Merlin
```

The generated file is the shim checked in as `tools/merlin/launchers/serve-octo-3090-tp2pp4.sh`; invoke it with `bash`. `MERLIN_HOME` and `MERLIN_PYTHON` override the checkout and interpreter. For the latency alternative, substitute `fn-octo-3090-tp4pp2`. An end-to-end eight-card launch has not been tested. [`models/flash-next/serve.sh`](../../models/flash-next/serve.sh) pins the tested row.

## Reporting a run (the community validation checklist)

A row whose full-model runs passed on cloud-hosted cards (or, for Hy4 Flash, Hy4.1 Flash and Inkling 2 Mini, on our own 3090s) is 🟡 **testing** until kernel parity qualification runs. A row becomes **tested** when someone runs it on v3 and reports all of:

1. hardware: cards, VRAM as `nvidia-smi` reports it, driver, P2P state (`nvidia-smi topo -p2p r`), topology (`nvidia-smi topo -m`), BAR1, PCIe link, host RAM, power cap, and GPU unlock state (on, off or unknown, as `merlin doctor` prints it);
2. the preflight output and the launcher used (with any `KV_BYTES` change);
3. the boot: time to ready and the logged pool (`GPU KV cache size: ... tokens`);
4. single-stream decode at 4K, 131K and 262K, and the N-way aggregate at the profile's concurrent-request cap;
5. the 262K needle test and a smoke chat (text, thinking, a tool call);
6. anything that failed: the first error line and the card it came from.

No one-command bench script exists yet; until then the list above is the contract.

