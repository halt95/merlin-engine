# Merlin engine hardware matrix (v3)

Applies to Flash-Next and the other recipes on the Merlin engine (Merlin 3.0.2.5, vLLM 0.33 base).

For every GPU platform: the layout to use, how many requests run at once, how much context fits, whether peer-to-peer (P2P) is needed, and **how much evidence there is**. Every row carries one of these labels (the README also uses **🟠 partly tested**: some models or layouts measured, others not):

- **tested on the reference host**: run and checked on the reference host (4 x RTX 3090, 220 W, PCIe Gen4 x16, P2P over the open-kernel-module patch, 96 GiB (98,304 MiB) RAM allocation).
- **🟡 testing**: full-model runs (boot, pool, 262K needles, concurrency, image, GSM8K) passed on cloud-hosted hardware of that kind (for Hy4 Flash and Inkling 2 Mini, on our own 3090s); kernel parity qualification has not run. Other cards that resolve to the row, or a P2P mode the runs did not cover, are reported untested.
- **untested / community-validated**: shipped so that it can be tried; the maintainers have not completed the full qualification. A row moves to "tested" only when a run on v3 reports its pool, decode at 4K / 131K / 262K, the needles and the smoke test.

A leading `~` means an **estimate** (see "Where the numbers come from"). Layouts, caps and pins describe configuration, not measurements.

## At a glance

| Platform | Model | Layout (profile) | Concurrent requests | Context fit (pool) | P2P | Label |
|---|---|---|---|---|---|---|
| 4 x RTX 3090 24 GB (the reference host) | Flash-Next | TP2xPP2+EP (`fn-quad-3090`); 16 concurrent requests on the named opt-in row `--profile fn-quad-3090-seats16` (untested, same pool) | 8 (16 on the opt-in row) | 3 x 262K or 6 x 131K (924,993) | needed | **tested on the reference host** |
| 4 x RTX 3090, no P2P | Flash-Next | the same layout (`fn-quad-3090-nop2p`, the default); PP4 x TP1 as the named prefill alternative (`--profile fn-quad-3090-nop2p-pp4`: prefill +47-53 %, decode -14 % against the default) | 8 (32) | ~3 x 262K / ~6 x 131K (PP4: 3 x / 6 x, 906,581 measured) | off | default: untested / community-validated; PP4: **tested on the reference host with P2P off** |
| **8 x RTX 3090 24 GB (octo)** | Flash-Next | **TP2xPP4+EP** (`fn-octo-3090-tp2pp4`); TP4xPP2+EP as the latency alternative (`fn-octo-3090-tp4pp2`) | **32** (20) | estimates: ~17 x 262K / ~31 x 131K (~4.66M); alt ~11 / ~20 (~2.96M) | on or off | untested / community-validated |
| 4 x RTX 3090 24 GB | Hy4 Flash | TP2xPP2+EP (`hy4flash-quad-3090`) | 8 (16 with the opt-in `--swarm`, experimental; 24 is untested) | 2 x 262K / 4 x 128K (609,398 measured) | needed | testing: full-model runs passed; kernel parity qualification pending |
| 4 x RTX 3090, no P2P | Hy4 Flash | the quad row with P2P off (`hy4flash-quad-3090-nop2p`, named: `--profile hy4flash-quad-3090-nop2p`) | 8 | the quad row's fit: 2 x 262K / 4 x 128K (609,398 measured with P2P on); no P2P-off reading | off | untested |
| 4 x RTX 3090 24 GB | Hy4 Flash | 16 concurrent requests as the named opt-in row `hy4flash-quad-3090-seats16` (`--profile hy4flash-quad-3090-seats16`), with a smaller KV pin | 16 | 533,211 tokens, 2 x 262K / 3 x 131K (the 8-request row: 609,398 and 4 x 128K) | needed | untested |
| **8 x RTX 3090 24 GB (octo)** | Hy4 Flash | TP4xPP2+EP (`hy4flash-octo-3090`), 1M context | 8 | **untested on hardware (estimate)**: 3 x 1M / 13 x 262K (4,145,665) | needed | untested |
| 4 x RTX 3090 24 GB (the reference host) | Qwen4-35B-A3B ([Qwen4 page](qwen4.md)) | TP2xPP2+EP (`fn-qwen4-35b-quad-3090`), FP8 KV, 1M native context; 16 concurrent requests on the named opt-in row `fn-qwen4-35b-quad-3090-seats16` (262K context) | 8 (16 on the opt-in row) | **4,893,354 tokens at boot**: 18 x 262K or 4 x 1M by pool division | needed | tested: boot, smoke, GSM8K-100 (98, 98, 98 and 99) and a 1M needle passed; see the [Qwen4 bench card](../../benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md) |
| 4 x RTX 3090, no P2P | Qwen4-35B-A3B | the same layout without P2P (`fn-qwen4-35b-quad-3090-nop2p`); PP4 x TP1 as the named alternative (`fn-qwen4-35b-quad-3090-nop2p-pp4`) | 8 (32) | estimate, not measured: ~4,602,528 tokens (PP4 ~4,590,521) | off | untested |
| **8 x RTX 3090 24 GB (octo)** | Qwen4-35B-A3B | TP2xPP4+EP (`fn-qwen4-35b-octo-3090-tp2pp4`) | 32 | estimate, not measured: ~10,541,790 tokens | on or off | untested |
| 2 x RTX 3090 24 GB (also 2 x 24 GB sm_89, 2 x 32 GB sm_89) | Qwen4-35B-A3B | TP2+EP (`fn-qwen4-35b-2x3090`, `fn-qwen4-35b-2x24g-sm89`, `fn-qwen4-35b-2x32g-sm89`); images up to 8 MP | 10 on `fn-qwen4-35b-2x3090`; 8 on the others | 2 x 24 GB: **1,596,516 tokens at boot**, 6 x 262K or 1 x 1M by pool division; 2 x 32 GB: estimate ~2,953,622 tokens | on (3090) / any | tested on 2 x RTX 3090 (boot, 262K and 1M needles, GSM8K-100 scored 99 and 99); untested on the other cards |
| 1 x 32 / 40 / 48 / 64 / 80 GB (sm_89 32 GB; sm_86 and sm_89 48 GB; sm_80 40, 64 and 80 GB) | Qwen4-35B-A3B | TP1 (`fn-qwen4-35b-1x32g-sm89`, `-1x48g-sm86`, `-1x48g-sm89`, `-sm80-40g-x1`, `-sm80-64g-x1`, `-sm80-80g-x1`); images up to 8 MP; **no one-card 24 GB row** (the weights take about 23 GiB) | 8 | estimates, not measured: 32 GB ~614,165 tokens; 48 GB sm_86 ~2,057,130; 48 GB sm_89 ~1,708,938; 40 GB ~1,312,721; 64 GB ~3,461,901; 80 GB ~4,862,671 | any | untested |
| 2 / 4 x 48 GB (sm_86 and sm_89) | Qwen4-35B-A3B | 2 x 48 GB PP2 x TP1 (`fn-qwen4-35b-2x48g-pp2-sm86`, `-sm89`); 4 x 48 GB TP2xPP2+EP (`fn-qwen4-35b-4x48g-tp2pp2-sm86`, `-sm89`); 8 x 48 GB sm_89 TP2xPP4+EP (`fn-qwen4-35b-8x48g-tp2pp4-sm89`) | 9 / 32 / 32 | estimates, not measured: 2 cards ~5,354,941 tokens; 4 cards ~11,798,481 | any | untested |
| 4 x RTX 3080 20 GB (sm_86; also 4 x RTX A4500 20 GB) | Qwen4-35B-A3B | TP2xPP2+EP, partition 21,19 (`fn-qwen4-35b-quad-20g-sm86`, FP8 KV, BF16 DFlash2 K=7 default at chunk 4,096; `--spec mtp` selects MTP K=3 at chunk 1,024, effort high by default) | 8 | **3,554,162 tokens (DFlash2 default, at boot)**; MTP 3,389,862 (at boot); 11 x 262K / 21 x 131K / 3 x 1M (3 x 262K and 1M needle measured) | on (`any`, tested on P2P on) | 🟡 testing on 4 x RTX 3080 20 GB (P2P on, 2026-12-07 [bench card](../../models/qwen4-35b-a3b/benchmarks/2026-12-07-quad-3080-20g/BENCH-CARD.md)); RTX A4500 and P2P off untested |
| 2 x RTX 3080 20 GB (sm_86; also 2 x RTX A4500 20 GB) | Qwen4-35B-A3B | TP2+EP (`fn-qwen4-35b-2x20g-sm86`, FP8 KV, BF16 DFlash2 K=7 default at chunk 2,048; `--spec mtp` selects MTP K=3 at chunk 1,024, 262K context) | 8 | **793,614 tokens (DFlash2 default, at boot)**; MTP 786,432 (at boot); 3 x 262K / 5 x 131K (3 x 262K resident measured) | on (`any`, tested on P2P on) | 🟡 testing on 2 x RTX 3080 20 GB (P2P on, 2026-12-07 [bench card](../../models/qwen4-35b-a3b/benchmarks/2026-12-07-2x-3080-20g/BENCH-CARD.md)); RTX A4500 and P2P off untested |
| 4 x 24 GB sm_89 (RTX 4090, L4), 4 x 20 GB sm_89 (RTX 4000 Ada), 4 x 32 GB sm_89, 4 x A30 24 GB | Qwen4-35B-A3B | TP2xPP2+EP (`fn-qwen4-35b-quad-24g-sm89`, `-quad-20g-sm89`, `-quad-32g-sm89`, `-quad-24g-sm80`); PP4 x TP1 (`-quad-24g-sm89-pp4`) | 8 / 8 / 19 / 3 | estimates, not measured: 24 GB ~4,602,528 tokens; 20 GB sm_89 ~3,389,862; 32 GB ~6,939,812 | any | untested |
| sm_80 80 / 64 / 40 / 32 GB (A100 80 GB; CMP 170HX 64 GB and 32 GB; 40 GB cards) | Qwen4-35B-A3B | 1 x 80 GB TP1; 2 x 80 GB TP2+EP or PP2; 4 x 80 GB TP2xPP2+EP; 2 x 64 GB PP2; 4 x 64 GB PP4; 4 x 40 GB PP4; 3 / 4 x 32 GB PP3 / PP4 (profile ids `fn-qwen4-35b-sm80-...` in the complete table below) | 2 / 20 / 19 / 32 / 12 / 8 / 14 / 3 / 8 | estimates, not measured: 1 x 80 GB ~4,862,671 tokens; 4 x 80 GB ~21,511,816; the rest are in the complete table | any (TP2: on) | untested |
| 2 x 48 GB sm_86 (RTX A6000, A40) | Flash-Next | PP2 x TP1, fp8 KV default, bf16 selectable (`fn-2x48g-pp2-sm86`) | 9 | ~5 x 262K / ~9 x 131K | any | untested / community-validated |
| 4 x 48 GB sm_86 | Flash-Next | TP2xPP2+EP, fp8 KV default, bf16 selectable (`fn-4x48g-tp2pp2-sm86`) | 32 | ~25 / ~46 | any | untested / community-validated |
| 4 x NVIDIA A10 / A10G 22.5 GiB as reported (sm_86; AWS g5.12xlarge, g5.24xlarge) | Flash-Next | the no-P2P quad (`fn-quad-3090-nop2p`) with the **KV pin lowered by the ~1.5 GiB these cards lack against a 3090** (preflight prints the value) | 8 | estimate: ~559K pool, ~1 x 262K / ~3 x 131K | off (AWS does not document P2P) | untested / community-validated |
| 8 x NVIDIA A10G 22.5 GiB (sm_86; AWS g5.48xlarge) | Flash-Next | octo TP2xPP4+EP (`fn-octo-3090-tp2pp4`) with the pin lowered by preflight | 32 | estimate: ~4.03M pool, ~14 x 262K / ~26 x 131K | on or off | untested / community-validated |
| 4 x NVIDIA L4 22.5 GiB (sm_89; AWS g6.12xlarge, GCP g2-standard-48) | Flash-Next | the sm_89 quad (`fn-quad-24g-sm89`), fp8 KV default, bf16 selectable; preflight lowers the pin | 8 | estimate: ~560K pool, ~1 x 262K / ~3 x 131K | off by default | untested / community-validated |
| 4 x RTX A5000 / RTX 3090 Ti / other sm_86 24 GB (24,564 MiB) | Flash-Next, 27B, Super VL, Ornith 1.5 | the 3090 rows (`fn-quad-3090`, `27b-tp2-3090`, `27b-tp4-3090`, `svl-quad-3090`, `ornith-quad-3090`) | as the 3090 rows | as the 3090 rows | needed | **untested / community-validated** |
| 4 x RTX 4090 24 GB (sm_89) | Flash-Next | the quad layout, **fp8 KV default**, bf16 selectable (`fn-quad-24g-sm89`, the default); PP4 x TP1 as the named no-P2P prefill alternative (`--profile fn-quad-24g-sm89-pp4`; about 3x faster prefill on cloud-hosted RTX 4090s) | 8 (bf16: 3; PP4: 32) | ~3 x 262K / ~6 x 131K (bf16: ~1 / ~3; PP4: ~1 / ~3) | 4090: off by default | fp8: 🟡 testing (cloud-hosted 4 x RTX 4090); bf16 and PP4: untested / community-validated |
| 4 x 20 GB sm_86 / sm_89 (RTX 3080 20GB, RTX A4500; RTX 4000 Ada) | Flash-Next | the quad layout with a 1 x 262K KV pin; some expert weights stay in host RAM (`fn-quad-20g-sm86`, `fn-quad-20g-sm89`) | 8 | ~1 x 262K / ~1 x 131K (~265,888) | any | untested / community-validated. Measured only on 3090s limited to 20 GB: it fits (363-769 MiB free per card), 262K prefill 56.2 s. The host-RAM expert offload uses ~8 GiB more RAM (`MERLIN_COLD_EXPERTS=0` turns it off) |
| 4 x A30 24 GB (sm_80) | Flash-Next | the quad layout, **FP8 KV default** (`fn-quad-24g-sm80`) | 3 | estimate: ~921,248-token pool, ~3 x 262K / ~6 x 131K (not measured) | off by default; on if the driver reports P2P | ⚫ untested |
| 1 x RTX 3090 24 GB | Inkling 2 Mini (experimental; `./setup.sh --model inkling2-mini`) | TP1, FP8 KV, 8 MP images (`inkling2-mini-tp1-spec-3090`) | 1 | 164,666-token pool measured; one request, no 262K context on one card | n/a (one card) | testing: full-model runs passed; kernel parity qualification pending |
| 2 x RTX 3090 24 GB | Inkling 2 Mini (experimental) | TP2 + EP, FP8 KV, 8 MP images, up to four images per prompt (`inkling2-mini-tp2-3090`); 1,048,576-token context by default (`MAXLEN=262144` for 262K) | 8 (24 with `--swarm`, experimental, untested: the 24-request run stalled; needs 12 GiB of host KV cache per card) | 1,146,340-token pool measured at 1M context: one 1M request, 4 x 262K / 7 x 131K | on | testing: bench card measured; kernel parity qualification pending |
| 4 x RTX 3090 24 GB | Inkling 2 Mini (experimental) | TP4 + EP, FP8 KV, 8 MP images, up to four images per prompt (`inkling2-mini-tp4-3090`); 1,048,576-token context by default (`MAXLEN=262144` for 262K) | 8 (24 with `--swarm`, experimental; the 24-request run passed; needs 12 GiB of host KV cache per card) | 2,971,967-token pool measured at 1M context: two 1M requests, 9 x 262K / 16 x 131K | on | testing: bench card measured; kernel parity qualification pending |
| 2 / 4 x RTX 3090 24 GB, no P2P | Inkling 2 Mini (experimental) | TP2 / TP4 + EP with P2P off (`inkling2-mini-tp2-3090-nop2p`, `inkling2-mini-tp4-3090-nop2p`), otherwise like the P2P rows; named only (`merlin serve inkling2-mini <folder> --profile <id>`), never picked automatically | 8 | the P2P rows' pools: 1,146,340 (TP2) and 2,971,967 (TP4) tokens; no P2P-off boot | off | untested |
| 2 / 4 x RTX 3090 24 GB | Inkling 2 Mini (experimental) | 16 concurrent requests as the named opt-in rows `inkling2-mini-tp2-3090-seats16`, `inkling2-mini-tp4-3090-seats16` (`merlin serve inkling2-mini <folder> --profile <row>`; never picked automatically); TP1 stays at one request | 16 | the 8-request rows' pools | on | untested |
| 1 / 2 / 4 x 48 GB Ada (RTX 6000 Ada, L40S, modified RTX 4090 48 GB) | Inkling 2 Mini (experimental) | TP1 (`inkling2-mini-tp1-spec-48g-sm89`); TP2 + EP (`inkling2-mini-tp2-48g-sm89`); TP4 + EP (`inkling2-mini-tp4-48g-sm89`); FP8 KV; TP2 / TP4 at 1M context | 8 / 8 / 8 | estimates only: ~4 / ~10 / ~21 x 262K; ~1.13M pool tokens at 262,144-token context (one card), ~3.06M / ~6.58M at 1M context | any / any / any | untested |
| 2 / 4 x 48 GB Ada (RTX 6000 Ada, L40S) | Flash-Next | PP2 x TP1 (`fn-2x48g-pp2-sm89`); TP2xPP2+EP (`fn-4x48g-tp2pp2-sm89`); fp8 KV default, bf16 selectable | 9 / 32 (bf16: 4 / 8) | ~5 / ~9 and ~25 / ~46 (bf16: ~2 / ~4 and ~13 / ~24) | off by default | untested / community-validated |
| 4 x 32 GB Ada (modified RTX 4080 Super) | Flash-Next | TP2xPP2+EP, fp8 KV default, bf16 selectable (`fn-quad-32g-sm89`) | 19 (bf16: 8) | ~10 / ~19 (bf16: ~5 / ~10) | off by default | untested / community-validated |
| 1 / 2 / 4 x A100 80 GB (sm_80) | Flash-Next | TP1 (`fn-sm80-80g-x1`); TP2+EP or PP2 (`fn-sm80-80g-x2-tp2`, `-pp2`); TP2xPP2+EP (`fn-sm80-80g-x4-tp2pp2`); **FP8 KV default** | 2 / 20 (PP2: 19) / 32 | FP8 estimates (not measured): ~670,339 (~2 / ~4); ~5,632,351 (~21 / ~38; PP2: ~5,542,473, ~21 / ~37); ~14,552,736 (~55 / ~99) | `-x1`: n/a (one card); `-x2-tp2` and `-x4-tp2pp2`: on by default (NVLink / PCIe), off selectable; `-x2-pp2`: off only | ⚫ untested |
| 2 x CMP 170HX 64 GB (sm_80) | Flash-Next | PP2 x TP1, **FP8 KV default** (`fn-sm80-64g-x2-pp2`) | 12 | FP8 estimate: ~3,475,280 tokens, ~13 x 262K / ~23 x 131K (not measured) | off (stock) | ⚫ untested on FP8 (the BF16 runs were 🟡 testing) |
| 3 or 4 x CMP 170HX 32 GB, 4 x 40 GB | Flash-Next | PP3 / PP4 x TP1, **FP8 KV default** (`fn-sm80-32g-x3-pp3`, `-x4-pp4`, `fn-sm80-40g-x4-pp4`) | 3 / 8 / 14 | FP8 estimates (not measured): ~913,863 / ~2,370,218 / ~4,121,486 tokens, ~3 / ~9 / ~15 x 262K | off (stock) | ⚫ untested |
| 1 x RTX 3090 24 GB | 27B | TP1 with vision (`27b-tp1-3090`) | 2 | 1 x 262K or 2 x 131K (271,506 measured); 4 MP images; 8 MP does not fit on one card | n/a | **tested on the reference host** |
| 2 x RTX 3090 24 GB | 27B | TP2 (`27b-tp2-3090`) | 16 | 3 x 262K or 6 x 131K (826,689) | needed | **tested on the reference host** |
| 4 x RTX 3090 24 GB | 27B | TP4 (`27b-tp4-3090`) | 24 | 7 x 262K or 14 x 131K (2,012,105) | needed | **tested on the reference host** |
| 2 x 20 GB sm_86 / sm_89 (RTX 3080 20GB, RTX A4500; RTX 4000 Ada) | 27B | TP2 (`27b-tp2-sm86-20g`, `27b-tp2-sm89-20g`): the 3090 layout with a smaller KV pin | 16 | ~2 x 262K / ~3 x 131K (525,224) | any | untested / community-validated; booted and served a 262K prefill on 3090s limited to 20 GB (1,617 MiB minimum free) |
| 4 x 20 GB sm_86 / sm_89 (RTX 3080 20GB, RTX A4500; RTX 4000 Ada) | 27B | TP4 (`27b-tp4-sm86-20g`, `27b-tp4-sm89-20g`): the 3090 layout with a smaller KV pin | 24 | ~5 x 262K / ~9 x 131K (1,311,720) | any | untested / community-validated; booted and served a 262K prefill on 3090s limited to 20 GB (2,595 MiB minimum free) |
| 1 x RTX 4090 24 GB (sm_89) | 27B | TP1 (`27b-tp1-sm89-24g`) | 2 | ~1 x 262K / ~2 x 131K (~271,506, as the 3090 row) | n/a | untested / community-validated |
| 2 x RTX 4090 24 GB (sm_89) | 27B | TP2 (`27b-tp2-sm89-24g`) | 16 | ~3 x 262K / ~6 x 131K (826,689) | off (consumer Ada has no peer access by default) | 🟡 testing (cloud-hosted 4 x RTX 4090) |
| 1 x modified RTX 4080 32 GB (sm_89) | 27B | TP1 (`27b-tp1-sm89-32g`) | 2 | ~1 x 262K / ~2 x 131K (~271,506, as the 3090 row) | n/a | untested / community-validated |
| 2 x modified RTX 4080 32 GB (sm_89) | 27B | TP2 (`27b-tp2-sm89-32g`) | 16 | ~3 x 262K / ~6 x 131K (826,689, as the 3090 row) | off (consumer Ada has no peer access by default) | untested / community-validated |
| 1 x modified RTX 4090 48 GB (sm_89) | 27B | TP1 (`27b-tp1-sm89-48g`) | 2 | ~1 x 262K / ~2 x 131K (~271,506, as the 3090 row) | n/a | untested / community-validated |
| 4 x RTX 3090 24 GB | Nemotron Super VL | TP2xPP2+EP, MTP K=3 (`svl-quad-3090`) | 9 | 1 x 1M or 5 x 262K (1,856,367 measured); 8 MP images accepted, downscaled to ~3.4 MP | needed | **tested on the reference host** |
| 4 x RTX 3090 24 GB | Ornith 1.5 | TP2xPP2+EP, MTP K=3 (`ornith-quad-3090`) | 8 | 3 x 262K (894,618) | needed | **tested on the reference host** |
| 4 x RTX 3090, no P2P | Ornith 1.5 | the same recipe without P2P (`ornith-quad-3090-nop2p`) | 8 | 3 x 262K (977,838) | off | tested on a 4 x RTX 3090 host without P2P (PCIe x8) |

**Does not fit** (preflight says so instead of failing at boot): Flash-Next on 12 GB cards; on 20 GB cards in any count but four; on 2 x 24 GB (it would need a host-RAM expert tier, which is not implemented); on any single card below 80 GB; on 2 x 40 GB; on 3 x 24 GB; on 8 x 24 GB sm_89 (the octo rows are sm_86 only; use `--gpus` to take four cards for the sm_89 quad); and on sm_90 or newer.

Swift1.5 and Swift1.5-Huihui use the same quad layout with their own checkpoint profiles, including on 4 x 20 GB cards (`fn-swift1.5-quad-20g-sm86`, `-sm89`, `fn-swift1.5-huihui-quad-20g-sm86`, `-sm89`; untested). Both serve `medium` reasoning by default. The pool on both is the quad's 924,993 tokens (measured); the 3 x 262K / 6 x 131K fit is inherited from the quad.

Regenerate a launcher with `python tools/merlin/preflight.py --emit launcher --profile <id> > models/swift1.5/serve.sh`. Use `--profile` to choose a checkpoint explicitly; automatic hardware selection still chooses Flash-Next.

## Consumer Ada (sm_89) shapes by checkpoint

All rows below are **untested / community-validated** except the 4 x RTX 4090 24 GB rows, whose full-model runs passed on cloud-hosted cards (`fn-quad-24g-sm89`, `fn-swift1.5-quad-24g-sm89`, `27b-tp4-sm89-24g`, `27b-tp2-sm89-24g`, `svl-quad-sm89-24g`: 🟡 testing); Consumer Ada has no P2P by default, so every row defaults to P2P off (`on` only when `nvidia-smi topo -p2p r` reports it).

| Shape | Flash-Next | Swift 1.5 / Huihui (`--profile`) | 27B (TP4 / TP2 / TP1) | Super VL |
|---|---|---|---|---|
| 4 x RTX 4090 24 GB | `fn-quad-24g-sm89` | `fn-swift1.5-quad-24g-sm89`, `fn-swift1.5-huihui-quad-24g-sm89` | `27b-tp4-sm89-24g`, `27b-tp2-sm89-24g`, `27b-tp1-sm89-24g` | `svl-quad-sm89-24g` |
| 4 x RTX 4080 32 GB (modified) | `fn-quad-32g-sm89` | `fn-swift1.5-quad-32g-sm89`, `fn-swift1.5-huihui-quad-32g-sm89` | `27b-tp4-sm89-32g`, `27b-tp2-sm89-32g`, `27b-tp1-sm89-32g` | `svl-quad-sm89-32g` |
| 2 x RTX 4090 48 GB (modified) | `fn-2x48g-pp2-sm89` | `fn-swift1.5-2x48g-pp2-sm89`, `fn-swift1.5-huihui-2x48g-pp2-sm89` | `27b-tp2-sm89-48g`, `27b-tp1-sm89-48g` | refused: no two-card Super VL layout |
| 4 x RTX 4090 48 GB (modified) | `fn-4x48g-tp2pp2-sm89` | `fn-swift1.5-4x48g-tp2pp2-sm89`, `fn-swift1.5-huihui-4x48g-tp2pp2-sm89` | `27b-tp4-sm89-48g`, `27b-tp2-sm89-48g`, `27b-tp1-sm89-48g` | `svl-quad-sm89-48g` |

The Swift and Huihui rows copy the Flash-Next row's layout and per-card KV pin with P2P off, and use fp8 KV only.

The 27B and Super VL rows keep the 3090 rows' **per-card KV pins**, so their pools are the 3090 pools; the extra VRAM of the 32 / 48 GB cards is headroom. Super VL ran on cloud-hosted 4 x RTX 4090 24 GB without P2P; the 32 / 48 GB Ada rows have not run.

### L40S-class additions

L40S, RTX 6000 Ada and modified 48 GB RTX 4090 cards match by sm_89 and reported memory.
These profiles default to P2P off. Each pin uses a conservative 44 GiB per-card budget.
Pool sizes are estimates.

| Model | Cards | Profile | Per-rank KV bytes | Estimated pool tokens |
|---|---:|---|---:|---:|
| Flash-Next | 8 | `fn-8x48g-tp2pp4-sm89` | 33,549,189,120 | 12,939,719 |
| Flash-Next | 4 | `fn-4x48g-tp4-sm89` (TP4 x PP1, named only) | 25,211,437,056 | 3,074,574 |
| Swift1.5 | 8 | `fn-swift1.5-8x48g-tp2pp4-sm89` | 33,549,189,120 | 12,939,719 |
| Swift1.5-Huihui | 8 | `fn-swift1.5-huihui-8x48g-tp2pp4-sm89` | 33,549,189,120 | 12,939,719 |
| Hy4 Flash W4A16 | 4 | `hy4flash-4x48g-tp2pp2-sm89` (1M context, chunk 4096) | 20,300,000,000 | 7,792,377 |
| Hy4 Flash W4A16 | 8 | `hy4flash-8x48g-tp4pp2-sm89` (1M context, chunk 4096) | 31,400,000,000 | 12,053,209 |
| Ornith 1.5 | 4 | `ornith-quad-sm89-48g` | 25,232,932,864 | 6,339,087 |
| Inkling 2 Mini | 1 | `inkling2-mini-tp1-spec-48g-sm89` | 24,668,012,544 | 1,131,456 |
| Inkling 2 Mini | 2 | `inkling2-mini-tp2-48g-sm89` | 32,212,254,720 | 3,060,365 |
| Inkling 2 Mini | 4 | `inkling2-mini-tp4-48g-sm89` | 35,433,480,192 | 6,581,714 |

The three Inkling 2 Mini rows are experimental and untested; every figure above is an estimate. They use FP8 KV and a 1,048,576-token context by default (`MAXLEN=262144` for 262K). The TP2 and TP4 rows keep P2P on by default; an L40S or RTX 6000 Ada ships with it off, and there the rows also accept P2P off.

## Complete profile table

This block is a verbatim registry export. Every `~` pool or fit is an **untested estimate**.

Generated from `tools/merlin/profiles/flash-next.json` by `python tools/merlin/preflight.py --emit matrix`.

<!-- BEGIN matrix (generated: tools/merlin/preflight.py --emit matrix) -->
| Profile | Cards | Arch | P2P | Layout | seqs | KV | Pool (tokens) | 262K / 131K | Status |
|---|---|---|---|---|---|---|---|---|---|
| `fn-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 8 | fp8 | 924,993 | 3 / 6 | tested on the reference host |
| `fn-quad-3090 kv-bf16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 3 | bf16 | ~486,838 | ~1 / 3 | untested / community-validated |
| `fn-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 8 | fp8 | ~924,993 | ~3 / 6 | untested / community-validated |
| `fn-quad-3090-nop2p kv-bf16` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 3 | bf16 | ~486,838 | ~1 / 3 | untested / community-validated |
| `fn-quad-3090-nop2p-pp4` | 4 x 24 GB | sm_86 | off | TP1xPP4 | 32 | fp8 | 906,581 | 3 / 6 | tested on the reference host with P2P off (2026-10-19) |
| `fn-quad-3090-seats16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 16 | fp8 | ~924,993 | ~3 / 6 | untested / community-validated |
| `fn-octo-3090-tp2pp4` | 8 x 24 GB | sm_86 | any | TP2xPP4+EP | 32 | fp8 | ~4,656,696 | ~17 / 31 | untested / community-validated |
| `fn-octo-3090-tp4pp2` | 8 x 24 GB | sm_86 | any | TP4xPP2+EP | 20 | fp8 | ~2,962,227 | ~11 / 20 | untested / community-validated |
| `fn-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~1,419,322 | ~5 / 9 | untested / community-validated |
| `fn-2x48g-pp2-sm86 kv-bf16` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 4 | bf16 | ~726,513 | ~2 / 4 | untested / community-validated |
| `fn-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~6,767,060 | ~25 / 46 | untested / community-validated |
| `fn-4x48g-tp2pp2-sm86 kv-bf16` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 8 | bf16 | ~3,580,138 | ~13 / 24 | untested / community-validated |
| `fn-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~924,993 | ~3 / 6 | 🟡 testing: full-model runs passed on cloud-hosted hardware; kernel parity qualification still to run |
| `fn-quad-24g-sm89 kv-bf16` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 3 | bf16 | ~486,838 | ~1 / 3 | untested / community-validated |
| `fn-quad-24g-sm89-pp4` | 4 x 24 GB | sm_89 | off | TP1xPP4 | 32 | fp8 | ~506,083 | ~1 / 3 | untested / community-validated |
| `fn-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | ~265,888 | ~1 / 1 | untested / community-validated |
| `fn-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~265,888 | ~1 / 1 | untested / community-validated |
| `fn-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 3 | fp8 | ~921,248 | ~3 / 6 | untested / community-validated |
| `fn-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~1,419,322 | ~5 / 9 | untested / community-validated |
| `fn-2x48g-pp2-sm89 kv-bf16` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 4 | bf16 | ~726,513 | ~2 / 4 | untested / community-validated |
| `fn-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~6,767,060 | ~25 / 46 | untested / community-validated |
| `fn-4x48g-tp2pp2-sm89 kv-bf16` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 8 | bf16 | ~3,580,138 | ~13 / 24 | untested / community-validated |
| `fn-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~2,868,604 | ~10 / 19 | untested / community-validated |
| `fn-quad-32g-sm89 kv-bf16` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 8 | bf16 | ~1,516,690 | ~5 / 10 | untested / community-validated |
| `fn-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 2 | fp8 | ~670,339 | ~2 / 4 | untested / community-validated |
| `fn-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~5,632,351 | ~21 / 38 | untested / community-validated |
| `fn-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~5,542,473 | ~21 / 37 | untested / community-validated |
| `fn-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~14,552,736 | ~55 / 99 | untested / community-validated |
| `fn-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~3,475,280 | ~13 / 23 | untested / community-validated |
| `fn-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~2,370,218 | ~9 / 15 | untested / community-validated |
| `fn-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 3 | fp8 | ~913,863 | ~3 / 6 | untested / community-validated |
| `fn-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~4,121,486 | ~15 / 27 | untested / community-validated |
| `fn-sm80-64g-x4-pp4` | 4 x 64 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~9,007,559 | ~34 / 60 | untested / community-validated |
| `fn-swift1.5-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 8 | fp8 | 924,993 | 3 / 6 | tested on the reference host |
| `fn-swift1.5-quad-3090 kv-bf16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 3 | bf16 | ~486,838 | ~1 / 3 | untested / community-validated |
| `fn-swift1.5-quad-3090-seats16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 16 | fp8 | ~924,993 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-huihui-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 8 | fp8 | 924,993 | 3 / 6 | tested on the reference host |
| `fn-swift1.5-huihui-quad-3090 kv-bf16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 3 | bf16 | ~486,838 | ~1 / 3 | untested / community-validated |
| `fn-swift1.5-huihui-quad-3090-seats16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 16 | fp8 | ~924,993 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 8 | fp8 | ~924,993 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-quad-3090-nop2p kv-bf16` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 3 | bf16 | ~486,838 | ~1 / 3 | untested / community-validated |
| `fn-swift1.5-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~924,993 | ~3 / 6 | 🟡 testing: full-model runs passed on cloud-hosted hardware; kernel parity qualification still to run |
| `fn-swift1.5-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~2,868,604 | ~10 / 19 | untested / community-validated |
| `fn-swift1.5-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~1,419,322 | ~5 / 9 | untested / community-validated |
| `fn-swift1.5-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~6,767,060 | ~25 / 46 | untested / community-validated |
| `fn-swift1.5-huihui-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 8 | fp8 | ~924,993 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-huihui-quad-3090-nop2p kv-bf16` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 3 | bf16 | ~486,838 | ~1 / 3 | untested / community-validated |
| `fn-swift1.5-huihui-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~924,993 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-huihui-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~2,868,604 | ~10 / 19 | untested / community-validated |
| `fn-swift1.5-huihui-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~1,419,322 | ~5 / 9 | untested / community-validated |
| `fn-swift1.5-huihui-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~6,767,060 | ~25 / 46 | untested / community-validated |
| `fn-swift1.5-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~1,419,322 | ~5 / 9 | untested / community-validated |
| `fn-swift1.5-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~6,767,060 | ~25 / 46 | untested / community-validated |
| `fn-swift1.5-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | ~265,888 | ~1 / 1 | untested / community-validated |
| `fn-swift1.5-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~265,888 | ~1 / 1 | untested / community-validated |
| `fn-swift1.5-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 3 | fp8 | ~921,248 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 2 | fp8 | ~670,339 | ~2 / 4 | untested / community-validated |
| `fn-swift1.5-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~5,632,351 | ~21 / 38 | untested / community-validated |
| `fn-swift1.5-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~5,542,473 | ~21 / 37 | untested / community-validated |
| `fn-swift1.5-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~14,552,736 | ~55 / 99 | untested / community-validated |
| `fn-swift1.5-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~3,475,280 | ~13 / 23 | untested / community-validated |
| `fn-swift1.5-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~2,370,218 | ~9 / 15 | untested / community-validated |
| `fn-swift1.5-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 3 | fp8 | ~913,863 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~4,121,486 | ~15 / 27 | untested / community-validated |
| `fn-swift1.5-huihui-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~1,419,322 | ~5 / 9 | untested / community-validated |
| `fn-swift1.5-huihui-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~6,767,060 | ~25 / 46 | untested / community-validated |
| `fn-swift1.5-huihui-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | ~265,888 | ~1 / 1 | untested / community-validated |
| `fn-swift1.5-huihui-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~265,888 | ~1 / 1 | untested / community-validated |
| `fn-swift1.5-huihui-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 3 | fp8 | ~921,248 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 2 | fp8 | ~670,339 | ~2 / 4 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~5,632,351 | ~21 / 38 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~5,542,473 | ~21 / 37 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~14,552,736 | ~55 / 99 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~3,475,280 | ~13 / 23 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~2,370,218 | ~9 / 15 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 3 | fp8 | ~913,863 | ~3 / 6 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~4,121,486 | ~15 / 27 | untested / community-validated |
| `fn-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~12,939,719 | ~48 / 86 | untested / community-validated |
| `fn-swift1.5-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~12,939,719 | ~48 / 86 | untested / community-validated |
| `fn-swift1.5-huihui-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~12,939,719 | ~48 / 86 | untested / community-validated |
| `fn-4x48g-tp4-sm89` | 4 x 48 GB | sm_89 | any | TP4xPP1 | 16 | fp8 | ~3,074,574 | ~11 / 21 | untested / community-validated |
| `fn-qwen4-35b-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 8 | fp8 | ~4,602,528 (MTP; 4,893,354 with the default DFlash2 pin, at boot) | ~16 / 29 | tested on the reference host |
| `fn-qwen4-35b-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 8 | fp8 | ~4,602,528 | ~16 / 29 | untested / community-validated |
| `fn-qwen4-35b-quad-3090-nop2p-pp4` | 4 x 24 GB | sm_86 | off | TP1xPP4 | 32 | fp8 | ~4,590,521 | ~16 / 29 | untested / community-validated |
| `fn-qwen4-35b-quad-3090-seats16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 16 | fp8 | ~4,235,498 | ~16 / 28 | untested / community-validated |
| `fn-qwen4-35b-octo-3090-tp2pp4` | 8 x 24 GB | sm_86 | any | TP2xPP4+EP | 32 | fp8 | ~10,541,790 | ~37 / 67 | untested / community-validated |
| `fn-qwen4-35b-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~5,354,941 | ~18 / 34 | untested / community-validated |
| `fn-qwen4-35b-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~11,798,481 | ~41 / 75 | untested / community-validated |
| `fn-qwen4-35b-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~4,602,528 | ~16 / 29 | untested / community-validated |
| `fn-qwen4-35b-quad-24g-sm89-pp4` | 4 x 24 GB | sm_89 | off | TP1xPP4 | 32 | fp8 | ~4,590,521 | ~16 / 29 | untested / community-validated |
| `fn-qwen4-35b-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | 3,389,862 (MTP; 3,554,162 with the default DFlash2 pin, at boot) | 11 / 21 | 🟡 testing: full-model runs passed on cloud-hosted hardware; kernel parity qualification still to run |
| `fn-qwen4-35b-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~3,389,862 | ~11 / 21 | untested / community-validated |
| `fn-qwen4-35b-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 8 | fp8 | ~4,602,528 | ~16 / 29 | untested / community-validated |
| `fn-qwen4-35b-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~5,354,941 | ~18 / 34 | untested / community-validated |
| `fn-qwen4-35b-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~11,798,481 | ~41 / 75 | untested / community-validated |
| `fn-qwen4-35b-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~6,939,812 | ~24 / 44 | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~4,862,671 | ~17 / 31 | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~10,849,960 | ~38 / 69 | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~10,489,762 | ~36 / 67 | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~21,511,816 | ~75 / 137 | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~7,928,355 | ~27 / 50 | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~7,255,985 | ~25 / 46 | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~5,002,748 | ~17 / 32 | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~9,585,265 | ~33 / 61 | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x4-pp4` | 4 x 64 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~17,541,635 | ~61 / 112 | untested / community-validated |
| `fn-qwen4-35b-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~22,684,460 | ~79 / 145 | untested / community-validated |
| `fn-qwen4-35b-4x48g-tp4-sm89` | 4 x 48 GB | sm_89 | any | TP4xPP1 | 16 | fp8 | ~5,751,159 | ~20 / 36 | untested / community-validated |
| `fn-qwen4-35b-2x3090` | 2 x 24 GB | sm_86 | on | TP2xPP1+EP | 10 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~1,564,859 (MTP; 1,596,516 with the default DFlash2 pin, at boot) | ~5 / 10 | tested on the reference host |
| `fn-qwen4-35b-2x24g-sm89` | 2 x 24 GB | sm_89 | any | TP2xPP1+EP | 8 | fp8 | ~1,564,859 | ~5 / 10 | untested / community-validated |
| `fn-qwen4-35b-2x32g-sm89` | 2 x 32 GB | sm_89 | any | TP2xPP1+EP | 8 | fp8 | ~2,953,622 | ~10 / 18 | untested / community-validated |
| `fn-qwen4-35b-1x32g-sm89` | 1 x 32 GB | sm_89 | any | TP1xPP1 | 8 | fp8 | ~614,165 | ~2 / 4 | untested / community-validated |
| `fn-qwen4-35b-1x48g-sm86` | 1 x 48 GB | sm_86 | any | TP1xPP1 | 8 | fp8 | ~2,057,130 | ~7 / 13 | untested / community-validated |
| `fn-qwen4-35b-1x48g-sm89` | 1 x 48 GB | sm_89 | any | TP1xPP1 | 8 | fp8 | ~1,708,938 | ~6 / 10 | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x1` | 1 x 64 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~3,461,901 | ~12 / 22 | untested / community-validated |
| `fn-qwen4-35b-2x20g-sm86` | 2 x 20 GB | sm_86 | any | TP2xPP1+EP | 8 | fp8 | 786,432 (MTP; 793,614 with the default DFlash2 pin, at boot) | 3 / 5 | 🟡 testing: full-model runs passed on cloud-hosted hardware; kernel parity qualification still to run |
| `fn-qwen4-35b-3x20g-pp3-sm86` | 3 x 20 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~2,285,255 | ~8 / 14 | untested / community-validated |
| `fn-qwen4-35b-8x20g-tp2pp4-sm86` | 8 x 20 GB | sm_86 | any | TP2xPP4+EP | 8 | fp8 | ~8,448,640 | ~29 / 54 | untested / community-validated |
| `fn-qwen4-35b-3x24g-pp3-sm86` | 3 x 24 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~3,249,785 | ~11 / 20 | untested / community-validated |
| `fn-qwen4-35b-3x48g-pp3-sm86` | 3 x 48 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~9,036,964 | ~31 / 57 | untested / community-validated |
| `fn-qwen4-35b-8x48g-tp2pp4-sm86` | 8 x 48 GB | sm_86 | any | TP2xPP4+EP | 8 | fp8 | ~25,449,980 | ~89 / 163 | untested / community-validated |
| `fn-qwen4-35b-2x20g-sm89` | 2 x 20 GB | sm_89 | any | TP2xPP1+EP | 8 | fp8 | ~902,524 | ~3 / 6 | untested / community-validated |
| `fn-qwen4-35b-3x20g-pp3-sm89` | 3 x 20 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~2,285,255 | ~8 / 14 | untested / community-validated |
| `fn-qwen4-35b-8x20g-tp2pp4-sm89` | 8 x 20 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~8,448,640 | ~29 / 54 | untested / community-validated |
| `fn-qwen4-35b-3x24g-pp3-sm89` | 3 x 24 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~3,249,785 | ~11 / 20 | untested / community-validated |
| `fn-qwen4-35b-8x24g-tp2pp4-sm89` | 8 x 24 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~10,877,975 | ~38 / 69 | untested / community-validated |
| `fn-qwen4-35b-3x32g-pp3-sm89` | 3 x 32 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~5,178,844 | ~18 / 33 | untested / community-validated |
| `fn-qwen4-35b-8x32g-tp2pp4-sm89` | 8 x 32 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~15,736,644 | ~55 / 100 | untested / community-validated |
| `fn-qwen4-35b-3x48g-pp3-sm89` | 3 x 48 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~9,036,964 | ~31 / 57 | untested / community-validated |
| `fn-qwen4-35b-sm80-24g-x2-tp2` | 2 x 24 GB | sm_80 | any | TP2xPP1+EP | 8 | fp8 | ~1,564,859 | ~5 / 10 | untested / community-validated |
| `fn-qwen4-35b-sm80-24g-x3-pp3` | 3 x 24 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~3,249,785 | ~11 / 20 | untested / community-validated |
| `fn-qwen4-35b-sm80-24g-x8-tp2pp4` | 8 x 24 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~10,877,975 | ~38 / 69 | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x1` | 1 x 32 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~614,165 | ~2 / 4 | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x2-tp2` | 2 x 32 GB | sm_80 | any | TP2xPP1+EP | 8 | fp8 | ~2,953,622 | ~10 / 18 | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x8-tp2pp4` | 8 x 32 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~15,736,644 | ~55 / 100 | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x1` | 1 x 40 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~1,312,721 | ~4 / 8 | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x2-tp2` | 2 x 40 GB | sm_80 | any | TP2xPP1+EP | 8 | fp8 | ~4,194,304 | ~14 / 26 | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x3-pp3` | 3 x 40 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~6,987,838 | ~24 / 44 | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x8-tp2pp4` | 8 x 40 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~20,287,144 | ~71 / 129 | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x3-pp3` | 3 x 64 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~12,891,081 | ~45 / 82 | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x8-tp2pp4` | 8 x 64 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~35,163,315 | ~123 / 225 | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x3-pp3` | 3 x 80 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~16,749,200 | ~58 / 107 | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x8-tp2pp4` | 8 x 80 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~44,876,651 | ~157 / 287 | untested / community-validated |
| `fn-qwen4-35b-quad-3090-tp4` | 4 x 24 GB | sm_86 | on | TP4xPP1 | 8 | fp8 | ~2,481,363 | ~8 / 15 | tested on the reference host |
| `fn-qwen4-35b-quad-24g-sm89-tp4` | 4 x 24 GB | sm_89 | any | TP4xPP1 | 8 | fp8 | ~2,481,363 | ~8 / 15 | untested / community-validated |
| `fn-qwen4-35b-quad-24g-sm80-tp4` | 4 x 24 GB | sm_80 | any | TP4xPP1 | 8 | fp8 | ~2,481,363 | ~8 / 15 | untested / community-validated |
<!-- END matrix -->

Reference entries: Super VL in `tools/merlin/profiles/nemotron-super-vl.json` ([`models/nemotron-super-vl/serve.sh`](../../models/nemotron-super-vl/serve.sh)); Ornith 1.5 in `tools/merlin/profiles/ornith.json` ([`models/ornith1.5/serve.sh`](../../models/ornith1.5/serve.sh), which picks the no-P2P row on a host without peer-to-peer; `P2P=on|off` overrides); 27B in `tools/merlin/profiles/qwen38-27b.json` ([TP2](../../models/qwen38-27b/serve.sh), [TP4](../../models/qwen38-27b/serve-tp4.sh), [single card](../../models/qwen38-27b/serve-1card.sh): pool 271,506, 4 MP images).

## Where the numbers come from

| Figures | Provenance | What is established |
|---|---|---|
| Qwen4 `fn-qwen4-35b-quad-3090` pool 4,893,354 and 2 x RTX 3090 pool 1,596,516 | Read at boot on the 3.0.2.5 release build at 1M context (4 x RTX 3090 on 2026-12-06, 2 x RTX 3090 on 2026-12-07); see the [Qwen4 bench card](../../benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md) | Measured. GSM8K-100: 2 x scored 99 and 99; 4 x scored 98, 98, 98 and 99. The complete profile table lists an older estimate for the quad. |
| Flash-Next reference pool 924,993; pin 4.1e9 bytes; nominal 3 x 262K / 6 x 131K fit | v3.0.0 qualification, 2026-10-10; re-read 2026-10-15 | The pool is measured. The context fits are capacity summaries. |
| 27B pools: 826,689 (TP2), 2,012,105 (TP4), 271,506 (TP1) | TP2: 27B v1.3.0 evidence, 2026-10-08. TP4: release bench card, 2026-10-20. TP1: single-card check, 2026-10-21 | TP2 is historical pool evidence; TP4 and TP1 are measured. |
| All other pools, fits, pins and block counts, including the octo values below | `tools/merlin/profiles/flash-next.json` | **Untested estimates only.** |
| Layouts, GPU classes, concurrency caps, image-cap default | Checked-in profile registries | Configuration, not measured guarantees. |

**FP8 KV.** FP8 KV (fp8_e4m3) is the default on every sm_80 Flash-Next, Swift and Huihui row, as on the 27B and Super VL sm_80 rows. Those pools are estimates, **⚫ untested: a profile ships, not yet run by us, expected to work**. The sm_86 and sm_89 rows default to fp8 with bf16 selectable (`--emit launcher --kv bf16`, about half the pool).

FP8 KV booted on sm_80 for 27B and Super VL (4 x CMP 170HX smoke): every needle exact, GSM8K-50 48/50 on each; those 64 GB rows are 🟡 testing.

## Flash-Next on 8 x RTX 3090 (octo)

On an 8-card RTX 3090 host with P2P, `merlin serve flash-next` prefers the tested `fn-quad-3090` row on four cards. To select the eight-card layout, use
`merlin serve flash-next /path/to/checkpoint --profile fn-octo-3090-tp2pp4` (untested / community-validated). The default is **TP2xPP4+EP** (cap 32, FP8 KV); TP4xPP2 has cap 20. All figures below are **untested estimates**.

| Registry profile | KV pin per card (untested estimate) | Pool (untested estimate) | 262K / 131K fit (untested estimate) |
|---|---|---|---|
| `fn-octo-3090-tp2pp4` | 11.25 GiB | 4,656,696 | 17 / 31 |
| `fn-octo-3090-tp4pp2` | 12.19 GiB | 2,962,227 | 11 / 20 |

The model has two KV heads, so more tensor parallelism can duplicate KV rather than shrink it. No eight-card run exists yet; to validate, report a pool-only boot, peak memory, and the checks below.

## Other platforms

- **sm_86 with more VRAM (RTX A6000, A40).** Capacities are untested estimates. An A40 reports ~45 GiB against the 48 GiB class, so preflight lowers the pin by ~3 GiB.
- **22.5 GiB cards (A10, A10G, L4).** Preflight lowers the KV pin for the VRAM shortfall; the pool and fit are estimates. Probe peer access with `nvidia-smi topo -p2p r`.
- **The tested label is name-gated.** Every row marked tested on the reference host matches the name `RTX 3090` only. Any other card on the row (RTX A5000, RTX 3090 Ti, 150 W A10 at 24 GB, ...) is reported **untested / community-validated**. The 🟡 testing label is gated the same way (`RTX 4090` or `CMP 170HX`).
- **Ampere sm_80 (A100, A30, CMP 170HX).** Build for sm_80 and use `WARM=0`. Profiles default to FP8 KV and P2P off; capacities are untested. On four 64 GB cards `merlin serve flash-next` picks `fn-sm80-64g-x4-pp4` (~70 % faster long-context prefill than the 2-card `fn-sm80-64g-x2-pp2` row); on 8 cards, one PP4 server on GPUs 0-3 (`--instances 2` starts two, ~69 GiB host RAM each).
- **Consumer Ada has no P2P by default.** NVIDIA's stock driver exposes no peer access on GeForce Ada, so the 4090 rows default to `P2P=off`. On such a host `merlin serve` keeps the 27B at the largest TP and prints the faster `merlin serve 27b <dir> --tp 1 --instances N` command.
- **Lovelace sm_89 (RTX 4090, modified RTX 4080 Super, L40S, RTX 6000 Ada, L4).** Build for sm_89 and use `WARM=0`; the profiles default to fp8 KV with bf16 selectable. The 48 GB Ada profiles are untested with estimated pools; the 4 x RTX 4090 24 GB row is 🟡 testing. The first boot compiles kernels.
- **No P2P.** NCCL moves data through host memory. The PP4 pool is measured on the reference host with software P2P off (906,581 tokens, `fn-quad-3090-nop2p-pp4`); pools on other no-P2P hosts are estimates.

## Host requirements

Same for every Flash-Next row unless noted; preflight checks all of them ([reference](../../models/flash-next/docs/reference.md)).

| Requirement | Value |
|---|---|
| Host RAM | **96 GiB (98,304 MiB)** allocation. The FP8 PLE table takes about 47.7 GiB of host memory; the resident floor is roughly 69 GiB. Qwen4-35B-A3B's table takes about 19 GiB (FP8, default) or 38 GiB (BF16, `PLE_TABLE=bf16`). `--ple-store disk` (experimental) reads it from NVMe instead ([How to serve](../how-to-serve.md#the-ple-table-on-nvme-experimental)). |
| `/dev/shm` | Preflight warns below 1 GiB; container recipes allocate 8 GiB. |
| Driver | NVIDIA 580-series or newer (CUDA 13.x). Reference host: driver 610.43.02 (CUDA 13.3). Other CUDA 13.x drivers are expected to work but are untested. See the [driver requirements](../../release/install-0.33.md). |
| GPU state | Headless, with no other CUDA process. |
| glibc | **2.34 or newer** (Ubuntu 22.04, Debian 12, RHEL 9 or newer); `./setup.sh` refuses an older one. |
| Host type | Bare metal or LXC; VM passthrough and WSL2 receive a preflight warning ([WSL2](#wsl2)). |
| BAR1 (P2P only) | Preflight vetoes P2P below 1 GiB per card. Check `nvidia-smi -q -d MEMORY`. `P2P=ipc` (opt-in, untested) needs peer access and BAR1 of 1 GiB or more between the cards of each tensor-parallel group. |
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
- **Driver and toolkit.** Install the NVIDIA driver on Windows only, never inside WSL. The 0.33
  environment carries its own CUDA 13.0 toolkit, so leave `CUDA_HOME` unset. An external toolkit must pass the
  release's toolkit check ([install-0.33.md](../../release/install-0.33.md)): use the versioned `cuda-toolkit-13-0` package.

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

Run from the repository root on Linux with Bash, after building this checkout for sm_86, installing its serving environment in `venv/`, and making the Flash-Next recipe assets available under `models/flash-next/`. The draft head scores the full vocabulary (`DRAFT_HEAD=bf16|int8|int4`, default `bf16`).

```bash
venv/bin/python tools/merlin/preflight.py

mkdir -p scripts
venv/bin/python tools/merlin/preflight.py --emit launcher --profile fn-octo-3090-tp2pp4 > scripts/serve-octo-3090-tp2pp4.sh
bash scripts/serve-octo-3090-tp2pp4.sh /path/to/Qwen3.8-Flash-Next-W4A16-Merlin
```

The generated file is the shim checked in as `tools/merlin/launchers/serve-octo-3090-tp2pp4.sh`; invoke it with `bash`. `MERLIN_HOME` and `MERLIN_PYTHON` override the checkout and interpreter. For the latency alternative, substitute `fn-octo-3090-tp4pp2`. An end-to-end eight-card launch has not been tested. [`models/flash-next/serve.sh`](../../models/flash-next/serve.sh) pins the tested row.

## Reporting a run (the community validation checklist)

A row whose full-model runs passed on cloud-hosted cards (or, for Hy4 Flash and Inkling 2 Mini, on our own 3090s) is 🟡 **testing** until kernel parity qualification runs. A row becomes **tested** when someone runs it on v3 and reports all of:

1. hardware: cards, VRAM as `nvidia-smi` reports it, driver, P2P state (`nvidia-smi topo -p2p r`), topology (`nvidia-smi topo -m`), BAR1, PCIe link, host RAM, power cap, and GPU unlock state (on, off or unknown, as `merlin doctor` prints it);
2. the preflight output and the launcher used (with any `KV_BYTES` change);
3. the boot: time to ready and the logged pool (`GPU KV cache size: ... tokens`);
4. single-stream decode at 4K, 131K and 262K, and the N-way aggregate at the profile's concurrent-request cap;
5. the 262K needle test and a smoke chat (text, thinking, a tool call);
6. anything that failed: the first error line and the card it came from.

No one-command bench script exists yet; until then the list above is the contract.

## Design constraints

The quad stays TP2xPP2+EP, 8 concurrent requests, fp8 KV, pin 4.1e9. No quant is lowered to make a platform fit, and nothing uses NVMe by default.

## `merlin serve`: one front end for every checkpoint

`merlin serve [checkpoint] [checkpoint-dir] [--profile ID | --tp N] [--instances N] [--dry-run] [-- extra vllm args]`
picks a profile and a card set, then starts the server. `merlin
list [checkpoint] [--arch sm_80|sm_86|sm_89] [--cards N] [--vram GB]` prints the checkpoint -> profile -> status ->
hardware -> launcher-file table. `merlin doctor [args]` runs `tools/merlin/preflight.py` and reports the card set `merlin serve` would pick.

- **Checkpoint.** A name (`flash-next`, `swift1.5`, `swift1.5-huihui`, `27b`, `27b-thinkingcap`, `nemotron-super-vl`, `ornith1.5`, `inkling2-mini`, `hy4flash`)
  or just the directory.
- **Profile.** With no `--profile`, the largest **tested** layout that fits a homogeneous card class on this host; if no
  tested row matches the hardware, the largest fitting untested row, labelled `untested / community-validated`. `--tp N` restricts to that tensor-parallel size; `--profile ID` names a row (still checked against the hardware).
  On an 8 x 3090 host with P2P the default is one tested quad on GPUs 0-3, so the octo rows need `--profile fn-octo-3090-tp2pp4`;
  `--instances N` prefers the layout with the most tested instances (16 x 3090 `--instances 2` = two tested quads, not
  two untested octos). A row with `"auto_select": false`
  is a **named alternative**: never the automatic pick while another row of its class fits, run with `--profile`. The Flash-Next 4 x 24 GB no-P2P default stays TP2xPP2; the PP4 x TP1 rows `fn-quad-3090-nop2p-pp4` (tested on the reference host with P2P off) and `fn-quad-24g-sm89-pp4` (untested) are named alternatives.
- **Cards.** `GPUS=` / `CUDA_VISIBLE_DEVICES=` always win. Otherwise a layout smaller than the host takes idle cards (a card holding more than 1 GiB is skipped), tested cards first. Free cards of the same class are printed with
  the command for another instance (`GPUS=4,5,6,7 PORT=8001 merlin serve ...`). A layout never spans classes. Same-class mixes (RTX 3090 + RTX 3090 Ti, A10 + A10G, A6000 + A40)
  may share a layout, run at the slower card's pace, and are labelled tested only when every card matches the row's tested names.
- **`--instances N`.** N disjoint sets of the profile's size, each with its own `PORT`, cache root and log. `merlin serve` refuses a
  Flash-Next launch when the host memory available now is below the layout's resident floor (~69 GiB at four workers
  plus ~2 GiB per worker above four: a TP2xPP4 octo needs ~77 GiB). "Available" is MemAvailable capped by the cgroup, with the reclaimable page
  cache (`inactive_file`) not counted as used.
- **Reduced pools.** A card under the VRAM its row's pin was sized for (A10 / A10G / L4 report 22.5 GiB against the
  24 GiB class) gets a KV pin lowered by the shortfall, printed as `reduced pool` with the estimated token count; quality is unchanged. Rows that keep a
  smaller class's pin (the sm_89 32 / 48 GB 27B and Super VL rows keep the 24 GB pin, `serve.pin_vram_gib`) lose
  nothing on an L40S at 45 GiB. A pin that holds no full 262K session is refused.
- `--dry-run` prints the resolved cards and the final `vllm serve` line and starts
  nothing (`--simulate 4x3090` simulates a host). Extra arguments after `--` go to `vllm serve` last.

## The one launcher: `tools/merlin/launch.py`

Every launcher file in the repository is a shim for `tools/merlin/launch.py --profile <id>`, which reads the profile from `tools/merlin/profiles/*.json`, runs the start-up checks and starts `vllm serve`.
