# Merlin engine hardware matrix (v3)

Applies to Flash-Next and the other recipes on the Merlin engine (Merlin 3.0.3.0, vLLM 0.35 base).

For every GPU platform: the layout to use, how many requests run at once, how much context fits, whether peer-to-peer (P2P) is needed, and **how much evidence there is**. Every row carries one of these labels (the README also uses **🟠 partly tested**: some models or layouts measured, others not):

- **tested on the reference host**: run and checked on the reference host (4 x RTX 3090, 220 W, PCIe Gen4 x16, P2P over the open-kernel-module patch, 96 GiB (98,304 MiB) RAM allocation).
- **🟡 testing**: full-model runs (boot, pool, 262K needles, concurrency, image, GSM8K) passed on cloud-hosted hardware of that kind (for Hy4 Flash and Inkling 2 Mini, on our own 3090s); kernel parity qualification has not run. Other cards that resolve to the row, or a P2P mode the runs did not cover, are reported untested.
- **untested / community-validated**: shipped so that it can be tried; the maintainers have not completed the full qualification. A row moves to "tested" only when a run on v3 reports its pool, decode at 4K / 131K / 262K, the needles and the smoke test.

A leading `~` means an **estimate** (see "Where the numbers come from"). Layouts, caps and pins describe configuration, not measurements.

## At a glance

| Platform | Model | Layout (profile) | Concurrent requests | Context fit (pool) | P2P | Label |
|---|---|---|---|---|---|---|
| 4 x RTX 3090 24 GB (the reference host) | Flash-Next | TP2xPP2+EP (`fn-quad-3090`); 16 concurrent requests on the named opt-in row `--profile fn-quad-3090-seats16` (untested, same pool) | 8 (16 on the opt-in row) | 3 x 262K or 5 x 131K (886,980) | needed | **tested on the reference host** |
| 4 x RTX 3090, no P2P | Flash-Next | the same layout (`fn-quad-3090-nop2p`, the default); PP4 x TP1 as the named prefill alternative (`--profile fn-quad-3090-nop2p-pp4`: prefill +47-53 %, decode -14 % against the default) | 8 (32) | ~3 x 262K / ~5 x 131K (PP4: 3 x / 5 x, 858,866 engine replay; 906,581 measured on the 3.0.0 tree) | off | default: untested / community-validated; PP4: **tested on the reference host with P2P off** |
| **8 x RTX 3090 24 GB (octo)** | Flash-Next | **TP2xPP4+EP** (`fn-octo-3090-tp2pp4`); TP4xPP2+EP as the latency alternative (`fn-octo-3090-tp4pp2`) | **32** (20) | **17 x 262K / 30 x 131K** (`4,592,906` measured on `3.0.3.0`); alt **10 / 17** (`2,728,367` measured on `3.0.3.0`) | on or off | **🟡 testing**: `P2P=on` full-model runs passed on `3.0.3.0` (`1,105` / `865–881 MiB` free); kernel parity qualification pending ([sm_86 octo card](../../models/flash-next/benchmarks/2026-12-08-sm86-untested/BENCH-CARD.md)) |
| 4 x RTX 3090 24 GB | Hy4 Flash | TP2xPP2+EP (`hy4flash-quad-3090`) | 8 (16 with the opt-in `--swarm`, experimental, tested; 24 is untested) | 2 x 262K / 4 x 128K (609,398 measured) | needed | testing: full-model runs passed; kernel parity qualification pending |
| 4 x RTX 3090, no P2P | Hy4 Flash | the quad row with P2P off (`hy4flash-quad-3090-nop2p`, named: `--profile hy4flash-quad-3090-nop2p`) | 8 | the quad row's fit: 2 x 262K / 4 x 128K (609,398 measured with P2P on); no P2P-off reading | off | untested |
| 4 x RTX 3090 24 GB | Hy4 Flash | 16 concurrent requests as the named opt-in row `hy4flash-quad-3090-seats16` (`--profile hy4flash-quad-3090-seats16`), with a whole-block KV pin just under the 8-request row's | 16 | 609,398 tokens, 2 x 262K / 4 x 131K (the same pool as the 8-request row; checked on the reference host at this pin: a 262K request served, 16 concurrent requests decoded 129.98 tok/s in total) | needed | untested (opt-in row) |
| **8 x RTX 3090 24 GB (octo)** | Hy4 Flash | TP4xPP2+EP (`hy4flash-octo-3090`), 1M context | 8 | **untested on hardware (estimate)**: 3 x 1M / 13 x 262K (4,145,665) | needed | untested |
| 4 x RTX 3090 24 GB (the reference host) | Qwen4-35B-A3B ([Qwen4 page](qwen4.md)) | TP2xPP2+EP (`fn-qwen4-35b-quad-3090`), FP8 KV, 1M native context | 24 (32 with `--swarm`) | **4,644,803 tokens** (the DFlash2 default at 24 seats at 15,061,745,664 B per card, 1,197 whole blocks, checked on the reference host and reproduced exactly by the replay; MTP 4,510,855 at 16,151,740,416 B, 1,141 blocks; 4,893,354 read at boot at 8 seats): 15 x 262K or 4 x 1M by pool division | needed | tested at 8 seats (boot, smoke, GSM8K-100 98, 98, 98 and 99, a 1M needle) and at 24 default seats (boot fit, free-memory floor, a 262K request and 24 concurrent requests passed at the pins above, 1,481 tok/s in total at 24 concurrent 4K requests on DFlash2, rotated pack, release build); 32 `--swarm` seats checked on 2026-12-14 at the 1,122-block swarm pin; see the [Qwen4 bench card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md) |
| 4 x RTX 3090, no P2P | Qwen4-35B-A3B | the same layout without P2P (`fn-qwen4-35b-quad-3090-nop2p`); PP4 x TP1 as the named alternative (`fn-qwen4-35b-quad-3090-nop2p-pp4`) | 24 (32) | estimate, not measured: ~4,396,251 tokens at the default DFlash2 pin (PP4 ~2,575,179 at its 32 seats; MTP ~4,249,700, PP4 ~4,538,553) | off | untested (the 24-seat row's DFlash2 `--swarm` pin was checked 2026-12-15 without P2P: 32 of 32 streams) |
| **8 x RTX 3090 24 GB (octo)** | Qwen4-35B-A3B | TP2xPP4+EP (`fn-qwen4-35b-octo-3090-tp2pp4`) | 32 | estimate, not measured: ~6,518,904 tokens at the default DFlash2 pin (MTP ~10,422,449) | on or off | untested |
| 2 x RTX 3090 24 GB (also 2 x 24 GB sm_89, 2 x 32 GB sm_89) | Qwen4-35B-A3B | TP2+EP (`fn-qwen4-35b-2x3090`, `fn-qwen4-35b-2x24g-sm89`, `fn-qwen4-35b-2x32g-sm89`); images up to 8 MP | 24 on `fn-qwen4-35b-2x3090` (32 with `--swarm`); 24 on the sm_89 cards at the DFlash2 default (8 with `--spec mtp`) | 2 x 24 GB: **1,477,361 tokens** (24 seats under DFlash2 at 8,965,324,800 B per card, 380 whole blocks, checked on the reference host and reproduced exactly by the replay; MTP 1,436,351 at 9,446,621,184 B, 364 blocks; 1,596,516 read at boot at 10 seats), 4 x 262K or 1 x 1M by pool division; 2 x 32 GB: estimate ~2,697,452 tokens at the default DFlash2 pin (MTP ~2,920,185) | on (3090) / any | tested on 2 x RTX 3090 at 8 and 10 seats (boot, 262K and 1M needles, GSM8K-100 scored 99 and 99) and at 24 default seats (boot fit, free-memory floor, a 262K request and 24 concurrent requests passed at the pins above, DFlash2 and MTP); the 32-seat `--swarm` pin (the DFlash2 pin) booted and served 32 concurrent requests and a cold 262K request; untested on the other cards |
| 1 x 32 / 40 / 48 / 64 / 80 GB (sm_89 32 GB; sm_86 and sm_89 48 GB; sm_80 40, 64 and 80 GB) | Qwen4-35B-A3B | TP1 (`fn-qwen4-35b-1x32g-sm89`, `-1x48g-sm86`, `-1x48g-sm89`, `-sm80-40g-x1`, `-sm80-64g-x1`, `-sm80-80g-x1`); images up to 8 MP; **no one-card 24 GB row** (the weights take about 23 GiB) | 8 | estimates, not measured, at the default DFlash2 pin (MTP in brackets): 32 GB ~517,734 tokens (~588,926); 48 GB sm_86 ~2,093,296 (~2,033,841); 48 GB sm_89 ~1,723,211 (~1,689,592); 40 GB ~1,306,864 (~1,297,860); 64 GB ~3,581,349 (~3,422,710); 80 GB ~5,065,547 (~4,807,622) | any | untested |
| 2 / 4 x 48 GB (sm_86 and sm_89) | Qwen4-35B-A3B | 2 x 48 GB PP2 x TP1 (`fn-qwen4-35b-2x48g-pp2-sm86`, `-sm89`); 4 x 48 GB TP2xPP2+EP (`fn-qwen4-35b-4x48g-tp2pp2-sm86`, `-sm89`); 8 x 48 GB sm_89 TP2xPP4+EP (`fn-qwen4-35b-8x48g-tp2pp4-sm89`) | 9 / 32 / 32 | estimates, not measured, at the default DFlash2 pin (MTP in brackets): 2 cards ~5,367,155 tokens (~5,294,319); 4 cards ~12,602,330 (~11,664,913) | any | untested |
| 4 x 24 GB sm_89 (RTX 4090, L4), 4 x 20 GB, 4 x 32 GB sm_89, 4 x A30 24 GB | Qwen4-35B-A3B | TP2xPP2+EP (`fn-qwen4-35b-quad-24g-sm89`, `-quad-20g-sm86`, `-quad-20g-sm89`, `-quad-32g-sm89`, `-quad-24g-sm80`); PP4 x TP1 (`-quad-24g-sm89-pp4`) | 24 (8 with `--spec mtp`) / 8 / 8 / 19 / 24 (8 with `--spec mtp`) | estimates, not measured, at the default DFlash2 pin (MTP in brackets): 24 GB ~4,644,803 tokens (~4,550,424); 20 GB sm_86 ~3,662,248 and sm_89 ~3,514,671 (~3,351,486); 32 GB ~7,347,799 (~6,861,248). Cards that report 22.5 GiB (L4) get a smaller DFlash2 pin from preflight automatically, in whole blocks, with a smaller pool than these figures | any | untested |
| sm_80 80 / 64 / 40 / 32 GB (A100 80 GB; CMP 170HX 64 GB and 32 GB; 40 GB cards) | Qwen4-35B-A3B | 1 x 80 GB TP1; 2 x 80 GB TP2+EP or PP2; 4 x 80 GB TP2xPP2+EP; 2 x 64 GB PP2; 4 x 64 GB PP4; 4 x 40 GB PP4; 3 / 4 x 32 GB PP3 / PP4 (profile ids `fn-qwen4-35b-sm80-...` in the complete table below) | 8 / 20 / 19 / 32 / 12 / 8 / 14 / 8 / 8 | estimates, not measured, at the default DFlash2 pin (MTP in brackets): 1 x 80 GB ~5,065,547 tokens (~4,807,622); 4 x 80 GB ~23,204,598 (~21,268,286); the rest are in the complete table | any (TP2: on) | untested |
| 2 x 48 GB sm_86 (RTX A6000, A40) | Flash-Next | PP2 x TP1, fp8 KV default, bf16 selectable (`fn-2x48g-pp2-sm86`) | 9 | ~5 x 262K / ~9 x 131K | any | untested / community-validated |
| 4 x 48 GB sm_86 | Flash-Next | TP2xPP2+EP, fp8 KV default, bf16 selectable (`fn-4x48g-tp2pp2-sm86`) | 32 | ~24 / ~43 | any | untested / community-validated |
| 4 x NVIDIA A10 / A10G 22.5 GiB as reported (sm_86; AWS g5.12xlarge, g5.24xlarge) | Flash-Next | the no-P2P quad (`fn-quad-3090-nop2p`) with the **KV pin lowered by the ~1.5 GiB these cards lack against a 3090** (preflight prints the value) | 8 | estimate: ~559K pool, ~1 x 262K / ~3 x 131K | off (AWS does not document P2P) | untested / community-validated |
| 8 x NVIDIA A10G 22.5 GiB (sm_86; AWS g5.48xlarge) | Flash-Next | octo TP2xPP4+EP (`fn-octo-3090-tp2pp4`) with the pin lowered by preflight | 32 | estimate: ~4.03M pool, ~14 x 262K / ~26 x 131K | on or off | untested / community-validated |
| 4 x NVIDIA L4 22.5 GiB (sm_89; AWS g6.12xlarge, GCP g2-standard-48) | Flash-Next | the sm_89 quad (`fn-quad-24g-sm89`), fp8 KV default, bf16 selectable; preflight lowers the pin | 8 | estimate: ~560K pool, ~1 x 262K / ~3 x 131K | off by default | untested / community-validated |
| 4 x RTX A5000 / RTX 3090 Ti / other sm_86 24 GB (24,564 MiB) | Flash-Next, 27B, Super VL, Ornith 1.5 | the 3090 rows (`fn-quad-3090`, `27b-tp2-3090`, `27b-tp4-3090`, `svl-quad-3090`, `ornith-quad-3090`) | as the 3090 rows | as the 3090 rows | needed | **untested / community-validated** |
| 4 x RTX 4090 24 GB (sm_89) | Flash-Next | the quad layout, **fp8 KV default**, bf16 selectable (`fn-quad-24g-sm89`, the default); PP4 x TP1 as the named no-P2P prefill alternative (`--profile fn-quad-24g-sm89-pp4`; about 3x faster prefill on cloud-hosted RTX 4090s) | 8 (bf16: 3; PP4: 32) | ~3 x 262K / ~5 x 131K (bf16: ~1 / ~3; PP4: ~1 / ~3) | 4090: off by default | fp8: 🟡 testing (cloud-hosted 4 x RTX 4090); bf16 and PP4: untested / community-validated |
| 4 x 20 GB sm_86 / sm_89 (RTX 3080 20GB, RTX A4500; RTX 4000 Ada) | Flash-Next | the quad layout with a 1 x 262K KV pin; some expert weights stay in host RAM (`fn-quad-20g-sm86`, `fn-quad-20g-sm89`) | 8 | engine replay ~1 x 262K / ~1 x 131K (~269,326 at the 1,256,000,000 B pin = 76 blocks; the earlier 1,200,000,000 B pin held 72 against the 75 one 262,144-token request needs and the 3.0.3.0 reference-host boot refused it, so the pin was raised +4 blocks; reference-host boot proof of the raised pin is pending) | any | untested / community-validated. Measured only on 3090s limited to 20 GB: it fits (363-769 MiB free per card, at the earlier 1,200,000,000 B pin), 262K prefill 56.2 s. The host-RAM expert offload uses ~8 GiB more RAM (`MERLIN_COLD_EXPERTS=0` turns it off) |
| 4 x A30 24 GB (sm_80) | Flash-Next | the quad layout, **FP8 KV default** (`fn-quad-24g-sm80`) | 3 | estimate: ~883,389-token pool, ~3 x 262K / ~5 x 131K (not measured) | off by default; on if the driver reports P2P | ⚫ untested |
| 1 x RTX 3090 24 GB | Inkling 2 Mini (experimental; `./setup.sh --model inkling2-mini`) | TP1, FP8 KV, 8 MP images (`inkling2-mini-tp1-spec-3090`) | 1 | 164,666-token pool measured; one request, no 262K context on one card | n/a (one card) | testing: full-model runs passed; kernel parity qualification pending |
| 2 x RTX 3090 24 GB | Inkling 2 Mini (experimental) | TP2 + EP, FP8 KV, 8 MP images, up to four images per prompt (`inkling2-mini-tp2-3090`); 1,048,576-token context by default (`MAXLEN=262144` for 262K) | 8 (24 with `--swarm`, experimental, untested: the 24-request run stalled; needs 12 GiB of host KV cache per card) | 1,146,340-token pool measured at 1M context: one 1M request, 4 x 262K / 7 x 131K | on | testing: bench card measured; kernel parity qualification pending |
| 4 x RTX 3090 24 GB | Inkling 2 Mini (experimental) | TP4 + EP, FP8 KV, 8 MP images, up to four images per prompt (`inkling2-mini-tp4-3090`); 1,048,576-token context by default (`MAXLEN=262144` for 262K) | 8 (24 with `--swarm`, experimental; the 24-request run passed; needs 12 GiB of host KV cache per card) | 2,971,967-token pool measured at 1M context: two 1M requests, 9 x 262K / 16 x 131K | on | testing: bench card measured; kernel parity qualification pending |
| 2 / 4 x RTX 3090 24 GB, no P2P | Inkling 2 Mini (experimental) | TP2 / TP4 + EP with P2P off (`inkling2-mini-tp2-3090-nop2p`, `inkling2-mini-tp4-3090-nop2p`), otherwise like the P2P rows; named only (`merlin serve inkling2-mini <folder> --profile <id>`), never picked automatically | 8 | the P2P rows' pools: 1,146,340 (TP2) and 2,971,967 (TP4) tokens; no P2P-off boot | off | untested |
| 2 / 4 x RTX 3090 24 GB | Inkling 2 Mini (experimental) | 16 concurrent requests as the named opt-in rows `inkling2-mini-tp2-3090-seats16`, `inkling2-mini-tp4-3090-seats16` (`merlin serve inkling2-mini <folder> --profile <row>`; never picked automatically); TP1 stays at one request | 16 | the 8-request rows' pools | on | untested |
| 1 / 2 / 4 x 48 GB Ada (RTX 6000 Ada, L40S, modified RTX 4090 48 GB) | Inkling 2 Mini (experimental) | TP1 (`inkling2-mini-tp1-spec-48g-sm89`); TP2 + EP (`inkling2-mini-tp2-48g-sm89`); TP4 + EP (`inkling2-mini-tp4-48g-sm89`); FP8 KV; TP2 / TP4 at 1M context | 8 / 8 / 8 | estimates only: ~4 / ~10 / ~21 x 262K; ~1.13M pool tokens at 262,144-token context (one card), ~3.06M / ~6.58M at 1M context | any / any / any | untested |
| 2 / 4 x 48 GB Ada (RTX 6000 Ada, L40S) | Flash-Next | PP2 x TP1 (`fn-2x48g-pp2-sm89`); TP2xPP2+EP (`fn-4x48g-tp2pp2-sm89`); fp8 KV default, bf16 selectable | 9 / 32 (bf16: 4 / 8) | ~5 / ~9 and ~24 / ~43 (bf16: ~2 / ~4 and ~13 / ~22) | off by default | untested / community-validated |
| 4 x 32 GB Ada (modified RTX 4080 Super) | Flash-Next | TP2xPP2+EP, fp8 KV default, bf16 selectable (`fn-quad-32g-sm89`) | 19 (bf16: 8) | ~10 / ~18 (bf16: ~5 / ~9) | off by default | untested / community-validated |
| 1 / 2 / 4 x A100 80 GB (sm_80) | Flash-Next | TP1 (`fn-sm80-80g-x1`); TP2+EP or PP2 (`fn-sm80-80g-x2-tp2`, `-pp2`); TP2xPP2+EP (`fn-sm80-80g-x4-tp2pp2`); **FP8 KV default** | 2 / 20 (PP2: 19) / 32 | FP8 estimates (not measured): ~642,791 (~2 / ~4); ~5,400,884 (~20 / ~35; PP2: ~5,314,700, ~20 / ~35); ~13,954,679 (~53 / ~92) | `-x1`: n/a (one card); `-x2-tp2` and `-x4-tp2pp2`: on by default (NVLink / PCIe), off selectable; `-x2-pp2`: off only | ⚫ untested |
| 2 x CMP 170HX 64 GB (sm_80) | Flash-Next | PP2 x TP1, **FP8 KV default** (`fn-sm80-64g-x2-pp2`) | 12 | FP8 estimate: ~3,332,460 tokens, ~12 x 262K / ~22 x 131K (not measured) | off (stock) | ⚫ untested on FP8 (the BF16 runs were 🟡 testing) |
| 3 or 4 x CMP 170HX 32 GB, 4 x 40 GB | Flash-Next | PP3 / PP4 x TP1, **FP8 KV default** (`fn-sm80-32g-x3-pp3`, `-x4-pp4`, `fn-sm80-40g-x4-pp4`) | 3 / 8 / 14 | FP8 estimates (not measured): ~865,765 / ~2,245,470 / ~3,904,565 tokens, ~3 / ~8 / ~14 x 262K | off (stock) | ⚫ untested |
| 1 x RTX 3090 24 GB | 27B | TP1 with vision (`27b-tp1-3090`) | 2 | 1 x 262K or 2 x 131K (271,506 measured); 4 MP images; 8 MP does not fit on one card | n/a | **tested on the reference host** |
| 2 x RTX 3090 24 GB | 27B | TP2 (`27b-tp2-3090`) | 16 | 3 x 262K or 6 x 131K (817,926 on 3.0.3.0; 826,689 on 3.0.2.x) | needed | **tested on the reference host** |
| 4 x RTX 3090 24 GB | 27B | TP4 (`27b-tp4-3090`) | 24 | 7 x 262K or 14 x 131K (2,012,105) | needed | **tested on the reference host** |
| 2 x 20 GB sm_86 / sm_89 (RTX 3080 20GB, RTX A4500; RTX 4000 Ada) | 27B | TP2 (`27b-tp2-sm86-20g`, `27b-tp2-sm89-20g`): the 3090 layout with a smaller KV pin | 16 | ~2 x 262K / ~3 x 131K (525,224) | any | untested / community-validated; booted and served a 262K prefill on 3090s limited to 20 GB (1,617 MiB minimum free) |
| 4 x 20 GB sm_86 / sm_89 (RTX 3080 20GB, RTX A4500; RTX 4000 Ada) | 27B | TP4 (`27b-tp4-sm86-20g`, `27b-tp4-sm89-20g`): the 3090 layout with a smaller KV pin | 24 | ~5 x 262K / ~9 x 131K (1,311,720) | any | untested / community-validated; booted and served a 262K prefill on 3090s limited to 20 GB (2,595 MiB minimum free) |
| 1 x RTX 4090 24 GB (sm_89) | 27B | TP1 (`27b-tp1-sm89-24g`) | 2 | ~1 x 262K / ~2 x 131K (~271,506, as the 3090 row) | n/a | untested / community-validated |
| 2 x RTX 4090 24 GB (sm_89) | 27B | TP2 (`27b-tp2-sm89-24g`) | 16 | ~3 x 262K / ~6 x 131K (817,926, as the 3090 row on 3.0.3.0; 826,689 measured on 3.0.2.x) | off (consumer Ada has no peer access by default) | 🟡 testing (cloud-hosted 4 x RTX 4090) |
| 1 x modified RTX 4080 32 GB (sm_89) | 27B | TP1 (`27b-tp1-sm89-32g`) | 2 | ~1 x 262K / ~2 x 131K (~271,506, as the 3090 row) | n/a | untested / community-validated |
| 2 x modified RTX 4080 32 GB (sm_89) | 27B | TP2 (`27b-tp2-sm89-32g`) | 16 | ~3 x 262K / ~6 x 131K (817,926, as the 3090 row) | off (consumer Ada has no peer access by default) | untested / community-validated |
| 1 x modified RTX 4090 48 GB (sm_89) | 27B | TP1 (`27b-tp1-sm89-48g`) | 2 | ~1 x 262K / ~2 x 131K (~271,506, as the 3090 row) | n/a | untested / community-validated |
| 4 x RTX 3090 24 GB | Nemotron Super VL | TP2xPP2+EP, MTP K=3 (`svl-quad-3090`) | 9 | 1 x 1M or 5 x 262K (1,856,367 measured); 8 MP images accepted, downscaled to ~3.4 MP | needed | **tested on the reference host** |
| 4 x RTX 3090 24 GB | Ornith 1.5 | TP2xPP2+EP, MTP K=3 (`ornith-quad-3090`) | 8 | 3 x 262K (894,618) | needed | **tested on the reference host** |
| 4 x RTX 3090, no P2P | Ornith 1.5 | the same recipe without P2P (`ornith-quad-3090-nop2p`) | 8 | 3 x 262K (977,838) | off | tested on a 4 x RTX 3090 host without P2P (PCIe x8) |

**Does not fit** (preflight says so instead of failing at boot): Flash-Next on 12 GB cards; on 20 GB cards in any count but four; on 2 x 24 GB (it would need a host-RAM expert tier, which is not implemented); on any single card below 80 GB; on 2 x 40 GB; on 3 x 24 GB; on 8 x 24 GB sm_89 (the octo rows are sm_86 only; use `--gpus` to take four cards for the sm_89 quad); and on sm_90 or newer.

Swift1.5 and Swift1.5-Huihui use the same quad layout with their own checkpoint profiles, including on 4 x 20 GB cards (`fn-swift1.5-quad-20g-sm86`, `-sm89`, `fn-swift1.5-huihui-quad-20g-sm86`, `-sm89`; untested). Both serve `medium` reasoning by default. The pool on both is the quad's 886,980 tokens (measured at 3.0.3.0); the 3 x 262K / 5 x 131K fit is inherited from the quad.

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
| Flash-Next | 8 | `fn-8x48g-tp2pp4-sm89` | 33,549,189,120 | 12,258,681 |
| Flash-Next | 4 | `fn-4x48g-tp4-sm89` (TP4 x PP1, named only) | 25,211,437,056 | 2,948,222 |
| Swift1.5 | 8 | `fn-swift1.5-8x48g-tp2pp4-sm89` | 33,549,189,120 | 12,258,681 |
| Swift1.5-Huihui | 8 | `fn-swift1.5-huihui-8x48g-tp2pp4-sm89` | 33,549,189,120 | 12,258,681 |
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
| `fn-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 8 | fp8 | 886,980 | 3 / 5 | tested on the reference host |
| `fn-quad-3090 kv-bf16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 3 | bf16 | ~466,831 | ~1 / 3 | untested / community-validated |
| `fn-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 8 | fp8 | ~886,980 | ~3 / 5 | untested / community-validated |
| `fn-quad-3090-nop2p kv-bf16` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 3 | bf16 | ~466,831 | ~1 / 3 | untested / community-validated |
| `fn-quad-3090-nop2p-pp4` | 4 x 24 GB | sm_86 | off | TP1xPP4 | 32 | fp8 | 858,866 | 3 / 5 | tested on the reference host with P2P off (2026-10-19) |
| `fn-quad-3090-seats16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 16 | fp8 | ~886,980 | ~3 / 5 | untested / community-validated |
| `fn-octo-3090-tp2pp4` | 8 x 24 GB | sm_86 | any | TP2xPP4+EP | 32 | fp8 | 4,592,906 | 17 / 30 | 🟡 testing: full-model runs passed on cloud-hosted hardware; kernel parity qualification still to run |
| `fn-octo-3090-tp4pp2` | 8 x 24 GB | sm_86 | any | TP4xPP2+EP | 20 | fp8 | 2,728,367 | 10 / 17 | 🟡 testing: full-model runs passed on cloud-hosted hardware; kernel parity qualification still to run |
| `fn-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~1,360,994 | ~5 / 9 | untested / community-validated |
| `fn-2x48g-pp2-sm86 kv-bf16` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 4 | bf16 | ~696,656 | ~2 / 4 | untested / community-validated |
| `fn-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~6,488,961 | ~24 / 43 | untested / community-validated |
| `fn-4x48g-tp2pp2-sm86 kv-bf16` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 8 | bf16 | ~3,433,009 | ~13 / 22 | untested / community-validated |
| `fn-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~886,980 | ~3 / 5 | 🟡 testing: full-model runs passed on cloud-hosted hardware; kernel parity qualification still to run |
| `fn-quad-24g-sm89 kv-bf16` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 3 | bf16 | ~466,831 | ~1 / 3 | untested / community-validated |
| `fn-quad-24g-sm89-pp4` | 4 x 24 GB | sm_89 | off | TP1xPP4 | 32 | fp8 | ~479,447 | ~1 / 3 | untested / community-validated |
| `fn-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | ~269,326 | ~1 / 1 | untested / community-validated |
| `fn-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~269,326 | ~1 / 1 | untested / community-validated |
| `fn-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 3 | fp8 | ~883,389 | ~3 / 5 | untested / community-validated |
| `fn-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~1,360,994 | ~5 / 9 | untested / community-validated |
| `fn-2x48g-pp2-sm89 kv-bf16` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 4 | bf16 | ~696,656 | ~2 / 4 | untested / community-validated |
| `fn-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~6,488,961 | ~24 / 43 | untested / community-validated |
| `fn-4x48g-tp2pp2-sm89 kv-bf16` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 8 | bf16 | ~3,433,009 | ~13 / 22 | untested / community-validated |
| `fn-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~2,750,716 | ~10 / 18 | untested / community-validated |
| `fn-quad-32g-sm89 kv-bf16` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 8 | bf16 | ~1,454,360 | ~5 / 9 | untested / community-validated |
| `fn-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 2 | fp8 | ~642,791 | ~2 / 4 | untested / community-validated |
| `fn-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~5,400,884 | ~20 / 35 | untested / community-validated |
| `fn-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~5,314,700 | ~20 / 35 | untested / community-validated |
| `fn-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~13,954,679 | ~53 / 92 | untested / community-validated |
| `fn-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~3,332,460 | ~12 / 22 | untested / community-validated |
| `fn-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~2,245,470 | ~8 / 14 | untested / community-validated |
| `fn-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 3 | fp8 | ~865,765 | ~3 / 5 | untested / community-validated |
| `fn-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~3,904,565 | ~14 / 25 | untested / community-validated |
| `fn-sm80-64g-x4-pp4` | 4 x 64 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~8,533,477 | ~32 / 54 | untested / community-validated |
| `fn-swift1.5-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 8 | fp8 | 886,980 | 3 / 5 | tested on the reference host |
| `fn-swift1.5-quad-3090 kv-bf16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 3 | bf16 | ~466,831 | ~1 / 3 | untested / community-validated |
| `fn-swift1.5-quad-3090-seats16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 16 | fp8 | ~886,980 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-huihui-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 8 | fp8 | 886,980 | 3 / 5 | tested on the reference host |
| `fn-swift1.5-huihui-quad-3090 kv-bf16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 3 | bf16 | ~466,831 | ~1 / 3 | untested / community-validated |
| `fn-swift1.5-huihui-quad-3090-seats16` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 16 | fp8 | ~886,980 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 8 | fp8 | ~886,980 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-quad-3090-nop2p kv-bf16` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 3 | bf16 | ~466,831 | ~1 / 3 | untested / community-validated |
| `fn-swift1.5-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~886,980 | ~3 / 5 | 🟡 testing: full-model runs passed on cloud-hosted hardware; kernel parity qualification still to run |
| `fn-swift1.5-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~2,750,716 | ~10 / 18 | untested / community-validated |
| `fn-swift1.5-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~1,360,994 | ~5 / 9 | untested / community-validated |
| `fn-swift1.5-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~6,488,961 | ~24 / 43 | untested / community-validated |
| `fn-swift1.5-huihui-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 8 | fp8 | ~886,980 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-huihui-quad-3090-nop2p kv-bf16` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 3 | bf16 | ~466,831 | ~1 / 3 | untested / community-validated |
| `fn-swift1.5-huihui-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~886,980 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-huihui-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~2,750,716 | ~10 / 18 | untested / community-validated |
| `fn-swift1.5-huihui-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~1,360,994 | ~5 / 9 | untested / community-validated |
| `fn-swift1.5-huihui-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~6,488,961 | ~24 / 43 | untested / community-validated |
| `fn-swift1.5-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~1,360,994 | ~5 / 9 | untested / community-validated |
| `fn-swift1.5-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~6,488,961 | ~24 / 43 | untested / community-validated |
| `fn-swift1.5-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | ~269,326 | ~1 / 1 | untested / community-validated |
| `fn-swift1.5-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~269,326 | ~1 / 1 | untested / community-validated |
| `fn-swift1.5-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 3 | fp8 | ~883,389 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 2 | fp8 | ~642,791 | ~2 / 4 | untested / community-validated |
| `fn-swift1.5-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~5,400,884 | ~20 / 35 | untested / community-validated |
| `fn-swift1.5-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~5,314,700 | ~20 / 35 | untested / community-validated |
| `fn-swift1.5-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~13,954,679 | ~53 / 92 | untested / community-validated |
| `fn-swift1.5-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~3,332,460 | ~12 / 22 | untested / community-validated |
| `fn-swift1.5-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~2,245,470 | ~8 / 14 | untested / community-validated |
| `fn-swift1.5-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 3 | fp8 | ~865,765 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~3,904,565 | ~14 / 25 | untested / community-validated |
| `fn-swift1.5-huihui-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~1,360,994 | ~5 / 9 | untested / community-validated |
| `fn-swift1.5-huihui-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~6,488,961 | ~24 / 43 | untested / community-validated |
| `fn-swift1.5-huihui-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | ~269,326 | ~1 / 1 | untested / community-validated |
| `fn-swift1.5-huihui-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~269,326 | ~1 / 1 | untested / community-validated |
| `fn-swift1.5-huihui-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 3 | fp8 | ~883,389 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 2 | fp8 | ~642,791 | ~2 / 4 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~5,400,884 | ~20 / 35 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~5,314,700 | ~20 / 35 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~13,954,679 | ~53 / 92 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~3,332,460 | ~12 / 22 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~2,245,470 | ~8 / 14 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 3 | fp8 | ~865,765 | ~3 / 5 | untested / community-validated |
| `fn-swift1.5-huihui-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~3,904,565 | ~14 / 25 | untested / community-validated |
| `fn-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~12,258,681 | ~46 / 78 | untested / community-validated |
| `fn-swift1.5-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~12,258,681 | ~46 / 78 | untested / community-validated |
| `fn-swift1.5-huihui-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~12,258,681 | ~46 / 78 | untested / community-validated |
| `fn-4x48g-tp4-sm89` | 4 x 48 GB | sm_89 | any | TP4xPP1 | 16 | fp8 | ~2,948,222 | ~11 / 19 | untested / community-validated |
| `fn-qwen4-35b-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 24 | fp8 | 4,510,855 (MTP; 4,644,803 with the default DFlash2 pin, at boot) | 15 / ~27 (DFlash2; MTP 15 / 27) | tested on the reference host |
| `fn-qwen4-35b-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 24 | fp8 | ~4,249,700 (MTP; 4,396,251 with the default DFlash2 pin, engine replay, untested) | 14 / ~25 (DFlash2; MTP ~14 / 25) | untested / community-validated |
| `fn-qwen4-35b-quad-3090-nop2p-pp4` | 4 x 24 GB | sm_86 | off | TP1xPP4 | 32 | fp8 | ~4,538,553 (MTP; 2,575,179 with the default DFlash2 pin, engine replay, untested) | 8 / ~15 (DFlash2; MTP ~15 / 27) | untested / community-validated |
| `fn-qwen4-35b-octo-3090-tp2pp4` | 8 x 24 GB | sm_86 | any | TP2xPP4+EP | 32 | fp8 | ~10,422,449 (MTP; 6,518,904 with the default DFlash2 pin, engine replay, untested) | 20 / ~38 (DFlash2; MTP ~35 / 62) | untested / community-validated |
| `fn-qwen4-35b-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~5,294,319 (MTP; 5,367,155 with the default DFlash2 pin, engine replay, untested) | 17 / ~31 (DFlash2; MTP ~18 / 31) | untested / community-validated |
| `fn-qwen4-35b-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~11,664,913 (MTP; 12,602,330 with the default DFlash2 pin, engine replay, untested) | 41 / ~75 (DFlash2; MTP ~39 / 70) | untested / community-validated |
| `fn-qwen4-35b-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~4,550,424 (MTP; 4,644,803 with the default DFlash2 pin, engine replay, untested) | 15 / ~27 (DFlash2; MTP ~15 / 27) | untested / community-validated |
| `fn-qwen4-35b-quad-24g-sm89-pp4` | 4 x 24 GB | sm_89 | off | TP1xPP4 | 32 | fp8 | ~4,538,553 (MTP; 2,575,179 with the default DFlash2 pin, engine replay, untested) | 8 / ~15 (DFlash2; MTP ~15 / 27) | untested / community-validated |
| `fn-qwen4-35b-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | ~3,351,486 (MTP; 3,662,248 with the default DFlash2 pin, engine replay, untested) | 11 / ~21 (DFlash2; MTP ~11 / 20) | untested / community-validated |
| `fn-qwen4-35b-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~3,351,486 (MTP; 3,514,671 with the default DFlash2 pin, engine replay, untested) | 11 / ~20 (DFlash2; MTP ~11 / 20) | untested / community-validated |
| `fn-qwen4-35b-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~4,550,424 (MTP; 4,644,803 with the default DFlash2 pin, engine replay, untested) | 15 / ~27 (DFlash2; MTP ~15 / 27) | untested / community-validated |
| `fn-qwen4-35b-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~5,294,319 (MTP; 5,367,155 with the default DFlash2 pin, engine replay, untested) | 17 / ~31 (DFlash2; MTP ~18 / 31) | untested / community-validated |
| `fn-qwen4-35b-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~11,664,913 (MTP; 12,602,330 with the default DFlash2 pin, engine replay, untested) | 41 / ~75 (DFlash2; MTP ~39 / 70) | untested / community-validated |
| `fn-qwen4-35b-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~6,861,248 (MTP; 7,347,799 with the default DFlash2 pin, engine replay, untested) | 23 / ~43 (DFlash2; MTP ~23 / 41) | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~4,807,622 (MTP; 5,065,547 with the default DFlash2 pin, engine replay, untested) | 16 / ~29 (DFlash2; MTP ~16 / 28) | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~10,727,130 (MTP; 11,429,088 with the default DFlash2 pin, engine replay, untested) | 37 / ~68 (DFlash2; MTP ~36 / 64) | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~10,371,010 (MTP; 10,641,104 with the default DFlash2 pin, engine replay, untested) | 34 / ~63 (DFlash2; MTP ~35 / 62) | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~21,268,286 (MTP; 23,204,598 with the default DFlash2 pin, engine replay, untested) | 75 / ~138 (DFlash2; MTP ~72 / 127) | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~7,838,600 (MTP; 8,011,897 with the default DFlash2 pin, engine replay, untested) | 26 / ~48 (DFlash2; MTP ~26 / 47) | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~7,173,842 (MTP; 4,271,405 with the default DFlash2 pin, engine replay, untested) | 13 / ~25 (DFlash2; MTP ~24 / 43) | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~4,946,113 (MTP; 3,927,323 with the default DFlash2 pin, engine replay, untested) | 12 / ~23 (DFlash2; MTP ~16 / 29) | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~9,476,752 (MTP; 5,686,211 with the default DFlash2 pin, engine replay, untested) | 18 / ~34 (DFlash2; MTP ~32 / 57) | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x4-pp4` | 4 x 64 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~17,343,051 (MTP; 10,585,991 with the default DFlash2 pin, engine replay, untested) | 33 / ~63 (DFlash2; MTP ~59 / 104) | untested / community-validated |
| `fn-qwen4-35b-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~22,427,655 (MTP; 14,414,064 with the default DFlash2 pin, engine replay, untested) | 46 / ~86 (DFlash2; MTP ~76 / 134) | untested / community-validated |
| `fn-qwen4-35b-4x48g-tp4-sm89` | 4 x 48 GB | sm_89 | any | TP4xPP1 | 16 | fp8 | ~5,686,051 (MTP; 6,049,776 with the default DFlash2 pin, engine replay, untested) | 19 / ~36 (DFlash2; MTP ~19 / 34) | untested / community-validated |
| `fn-qwen4-35b-2x3090` | 2 x 24 GB | sm_86 | on | TP2xPP1+EP | 24 | fp8 | 1,436,351 (MTP; 1,477,361 with the default DFlash2 pin, at boot) | 4 / ~8 (DFlash2; MTP 4 / 8) | tested on the reference host |
| `fn-qwen4-35b-2x24g-sm89` | 2 x 24 GB | sm_89 | any | TP2xPP1+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~1,547,144 (MTP; 1,477,361 with the default DFlash2 pin, engine replay, untested) | 4 / ~8 (DFlash2; MTP ~5 / 9) | untested / community-validated |
| `fn-qwen4-35b-2x32g-sm89` | 2 x 32 GB | sm_89 | any | TP2xPP1+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~2,920,185 (MTP; 2,697,452 with the default DFlash2 pin, engine replay, untested) | 8 / ~15 (DFlash2; MTP ~9 / 17) | untested / community-validated |
| `fn-qwen4-35b-1x32g-sm89` | 1 x 32 GB | sm_89 | any | TP1xPP1 | 8 | fp8 | ~588,926 (MTP; 517,734 with the default DFlash2 pin, engine replay, untested) | 1 / ~2 (DFlash2; MTP ~2 / 3) | untested / community-validated |
| `fn-qwen4-35b-1x48g-sm86` | 1 x 48 GB | sm_86 | any | TP1xPP1 | 8 | fp8 | ~2,033,841 (MTP; 2,093,296 with the default DFlash2 pin, engine replay, untested) | 6 / ~12 (DFlash2; MTP ~6 / 12) | untested / community-validated |
| `fn-qwen4-35b-1x48g-sm89` | 1 x 48 GB | sm_89 | any | TP1xPP1 | 8 | fp8 | ~1,689,592 (MTP; 1,723,211 with the default DFlash2 pin, engine replay, untested) | 5 / ~10 (DFlash2; MTP ~5 / 10) | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x1` | 1 x 64 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~3,422,710 (MTP; 3,581,349 with the default DFlash2 pin, engine replay, untested) | 11 / ~20 (DFlash2; MTP ~11 / 20) | untested / community-validated |
| `fn-qwen4-35b-2x20g-sm86` | 2 x 20 GB | sm_86 | any | TP2xPP1+EP | 8 | fp8 | ~865,434 (MTP; 776,218 with the default DFlash2 pin, engine replay, untested) | 2 / ~4 (DFlash2; MTP ~3 / 5) | untested / community-validated |
| `fn-qwen4-35b-3x20g-pp3-sm86` | 3 x 20 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~2,259,384 (MTP; 1,690,877 with the default DFlash2 pin, engine replay, untested) | 5 / ~9 (DFlash2; MTP ~7 / 13) | untested / community-validated |
| `fn-qwen4-35b-8x20g-tp2pp4-sm86` | 8 x 20 GB | sm_86 | any | TP2xPP4+EP | 8 | fp8 | ~8,352,995 (MTP; 5,269,865 with the default DFlash2 pin, engine replay, untested) | 16 / ~31 (DFlash2; MTP ~28 / 50) | untested / community-validated |
| `fn-qwen4-35b-3x24g-pp3-sm86` | 3 x 24 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~3,212,995 (MTP; 2,484,080 with the default DFlash2 pin, engine replay, untested) | 8 / ~14 (DFlash2; MTP ~10 / 19) | untested / community-validated |
| `fn-qwen4-35b-3x48g-pp3-sm86` | 3 x 48 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~8,934,658 (MTP; 7,239,430 with the default DFlash2 pin, engine replay, untested) | 23 / ~42 (DFlash2; MTP ~30 / 53) | untested / community-validated |
| `fn-qwen4-35b-8x48g-tp2pp4-sm86` | 8 x 48 GB | sm_86 | any | TP2xPP4+EP | 8 | fp8 | ~25,161,867 (MTP; 16,326,174 with the default DFlash2 pin, engine replay, untested) | 52 / ~97 (DFlash2; MTP ~85 / 151) | untested / community-validated |
| `fn-qwen4-35b-2x20g-sm89` | 2 x 20 GB | sm_89 | any | TP2xPP1+EP | 8 | fp8 | ~865,434 (MTP; 817,072 with the default DFlash2 pin, engine replay, untested) | 3 / ~4 (DFlash2; MTP ~3 / 5) | untested / community-validated |
| `fn-qwen4-35b-3x20g-pp3-sm89` | 3 x 20 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~2,259,384 (MTP; 1,690,877 with the default DFlash2 pin, engine replay, untested) | 5 / ~9 (DFlash2; MTP ~7 / 13) | untested / community-validated |
| `fn-qwen4-35b-8x20g-tp2pp4-sm89` | 8 x 20 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~8,352,995 (MTP; 5,269,865 with the default DFlash2 pin, engine replay, untested) | 16 / ~31 (DFlash2; MTP ~28 / 50) | untested / community-validated |
| `fn-qwen4-35b-3x24g-pp3-sm89` | 3 x 24 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~3,212,995 (MTP; 2,484,080 with the default DFlash2 pin, engine replay, untested) | 8 / ~14 (DFlash2; MTP ~10 / 19) | untested / community-validated |
| `fn-qwen4-35b-8x24g-tp2pp4-sm89` | 8 x 24 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~10,754,828 (MTP; 6,850,439 with the default DFlash2 pin, engine replay, untested) | 21 / ~40 (DFlash2; MTP ~36 / 64) | untested / community-validated |
| `fn-qwen4-35b-3x32g-pp3-sm89` | 3 x 32 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~5,120,216 (MTP; 4,070,486 with the default DFlash2 pin, engine replay, untested) | 13 / ~23 (DFlash2; MTP ~17 / 30) | untested / community-validated |
| `fn-qwen4-35b-8x32g-tp2pp4-sm89` | 8 x 32 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~15,558,493 (MTP; 10,007,732 with the default DFlash2 pin, engine replay, untested) | 32 / ~59 (DFlash2; MTP ~53 / 93) | untested / community-validated |
| `fn-qwen4-35b-3x48g-pp3-sm89` | 3 x 48 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~8,934,658 (MTP; 7,239,430 with the default DFlash2 pin, engine replay, untested) | 23 / ~42 (DFlash2; MTP ~30 / 53) | untested / community-validated |
| `fn-qwen4-35b-sm80-24g-x2-tp2` | 2 x 24 GB | sm_80 | any | TP2xPP1+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~1,547,144 (MTP; 1,477,361 with the default DFlash2 pin, engine replay, untested) | 4 / ~8 (DFlash2; MTP ~5 / 9) | untested / community-validated |
| `fn-qwen4-35b-sm80-24g-x3-pp3` | 3 x 24 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~3,212,995 (MTP; 2,484,080 with the default DFlash2 pin, engine replay, untested) | 8 / ~14 (DFlash2; MTP ~10 / 19) | untested / community-validated |
| `fn-qwen4-35b-sm80-24g-x8-tp2pp4` | 8 x 24 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~10,754,828 (MTP; 6,850,439 with the default DFlash2 pin, engine replay, untested) | 21 / ~40 (DFlash2; MTP ~36 / 64) | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x1` | 1 x 32 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~588,926 (MTP; 517,734 with the default DFlash2 pin, engine replay, untested) | 1 / ~2 (DFlash2; MTP ~2 / 3) | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x2-tp2` | 2 x 32 GB | sm_80 | any | TP2xPP1+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~2,920,185 (MTP; 2,697,452 with the default DFlash2 pin, engine replay, untested) | 8 / ~15 (DFlash2; MTP ~9 / 17) | untested / community-validated |
| `fn-qwen4-35b-sm80-32g-x8-tp2pp4` | 8 x 32 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~15,558,493 (MTP; 10,007,732 with the default DFlash2 pin, engine replay, untested) | 32 / ~59 (DFlash2; MTP ~53 / 93) | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x1` | 1 x 40 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~1,297,860 (MTP; 1,306,864 with the default DFlash2 pin, engine replay, untested) | 4 / ~7 (DFlash2; MTP ~4 / 7) | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x2-tp2` | 2 x 40 GB | sm_80 | any | TP2xPP1+EP | 8 | fp8 | ~4,146,821 (MTP; 4,397,002 with the default DFlash2 pin, engine replay, untested) | 14 / ~25 (DFlash2; MTP ~14 / 24) | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x3-pp3` | 3 x 40 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~6,908,730 (MTP; 5,556,292 with the default DFlash2 pin, engine replay, untested) | 17 / ~32 (DFlash2; MTP ~23 / 41) | untested / community-validated |
| `fn-qwen4-35b-sm80-40g-x8-tp2pp4` | 8 x 40 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~20,057,478 (MTP; 12,968,417 with the default DFlash2 pin, engine replay, untested) | 41 / ~77 (DFlash2; MTP ~68 / 120) | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x3-pp3` | 3 x 64 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~12,745,144 (MTP; 10,408,374 with the default DFlash2 pin, engine replay, untested) | 33 / ~62 (DFlash2; MTP ~43 / 76) | untested / community-validated |
| `fn-qwen4-35b-sm80-64g-x8-tp2pp4` | 8 x 64 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~34,765,240 (MTP; 22,640,760 with the default DFlash2 pin, engine replay, untested) | 72 / ~136 (DFlash2; MTP ~118 / 209) | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x3-pp3` | 3 x 80 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~16,559,587 (MTP; 13,577,318 with the default DFlash2 pin, engine replay, untested) | 43 / ~81 (DFlash2; MTP ~56 / 99) | untested / community-validated |
| `fn-qwen4-35b-sm80-80g-x8-tp2pp4` | 8 x 80 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~44,368,613 (MTP; 28,955,346 with the default DFlash2 pin, engine replay, untested) | 92 / ~173 (DFlash2; MTP ~151 / 266) | untested / community-validated |
| `fn-qwen4-35b-quad-3090-tp4` | 4 x 24 GB | sm_86 | on | TP4xPP1 | 24 | fp8 | 2,342,479 (MTP; 2,432,384 with the default DFlash2 pin, at boot) | 7 / ~14 (DFlash2; MTP 7 / 14) | tested on the reference host |
| `fn-qwen4-35b-quad-24g-sm89-tp4` | 4 x 24 GB | sm_89 | any | TP4xPP1 | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~2,453,272 (MTP; 2,432,384 with the default DFlash2 pin, engine replay, untested) | 7 / ~13 (DFlash2; MTP ~8 / 14) | untested / community-validated |
| `fn-qwen4-35b-quad-24g-sm80-tp4` | 4 x 24 GB | sm_80 | any | TP4xPP1 | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~2,453,272 (MTP; 2,432,384 with the default DFlash2 pin, engine replay, untested) | 7 / ~13 (DFlash2; MTP ~8 / 14) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-3090` | 4 x 24 GB | sm_86 | on | TP2xPP2+EP | 24 | fp8 | 4,510,855 (MTP; 4,644,803 with the default DFlash2 pin, at boot) | 15 / ~27 (DFlash2; MTP 15 / 27) | tested on the reference host |
| `fn-qwen4-35b-abliterated-quad-3090-nop2p` | 4 x 24 GB | sm_86 | off | TP2xPP2+EP | 24 | fp8 | ~4,249,700 (MTP; 4,396,251 with the default DFlash2 pin, engine replay, untested) | 14 / ~25 (DFlash2; MTP ~14 / 25) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-3090-nop2p-pp4` | 4 x 24 GB | sm_86 | off | TP1xPP4 | 32 | fp8 | ~4,538,553 (MTP; 2,575,179 with the default DFlash2 pin, engine replay, untested) | 8 / ~15 (DFlash2; MTP ~15 / 27) | untested / community-validated |
| `fn-qwen4-35b-abliterated-octo-3090-tp2pp4` | 8 x 24 GB | sm_86 | any | TP2xPP4+EP | 32 | fp8 | ~10,422,449 (MTP; 6,518,904 with the default DFlash2 pin, engine replay, untested) | 20 / ~38 (DFlash2; MTP ~35 / 62) | untested / community-validated |
| `fn-qwen4-35b-abliterated-2x48g-pp2-sm86` | 2 x 48 GB | sm_86 | any | TP1xPP2 | 9 | fp8 | ~5,294,319 (MTP; 5,367,155 with the default DFlash2 pin, engine replay, untested) | 17 / ~31 (DFlash2; MTP ~18 / 31) | untested / community-validated |
| `fn-qwen4-35b-abliterated-4x48g-tp2pp2-sm86` | 4 x 48 GB | sm_86 | any | TP2xPP2+EP | 32 | fp8 | ~11,664,913 (MTP; 12,602,330 with the default DFlash2 pin, engine replay, untested) | 41 / ~75 (DFlash2; MTP ~39 / 70) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-24g-sm89` | 4 x 24 GB | sm_89 | any | TP2xPP2+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~4,550,424 (MTP; 4,644,803 with the default DFlash2 pin, engine replay, untested) | 15 / ~27 (DFlash2; MTP ~15 / 27) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-24g-sm89-pp4` | 4 x 24 GB | sm_89 | off | TP1xPP4 | 32 | fp8 | ~4,538,553 (MTP; 2,575,179 with the default DFlash2 pin, engine replay, untested) | 8 / ~15 (DFlash2; MTP ~15 / 27) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-20g-sm86` | 4 x 20 GB | sm_86 | any | TP2xPP2+EP | 8 | fp8 | ~3,351,486 (MTP; 3,662,248 with the default DFlash2 pin, engine replay, untested) | 11 / ~21 (DFlash2; MTP ~11 / 20) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-20g-sm89` | 4 x 20 GB | sm_89 | any | TP2xPP2+EP | 8 | fp8 | ~3,351,486 (MTP; 3,514,671 with the default DFlash2 pin, engine replay, untested) | 11 / ~20 (DFlash2; MTP ~11 / 20) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-24g-sm80` | 4 x 24 GB | sm_80 | any | TP2xPP2+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~4,550,424 (MTP; 4,644,803 with the default DFlash2 pin, engine replay, untested) | 15 / ~27 (DFlash2; MTP ~15 / 27) | untested / community-validated |
| `fn-qwen4-35b-abliterated-2x48g-pp2-sm89` | 2 x 48 GB | sm_89 | any | TP1xPP2 | 9 | fp8 | ~5,294,319 (MTP; 5,367,155 with the default DFlash2 pin, engine replay, untested) | 17 / ~31 (DFlash2; MTP ~18 / 31) | untested / community-validated |
| `fn-qwen4-35b-abliterated-4x48g-tp2pp2-sm89` | 4 x 48 GB | sm_89 | any | TP2xPP2+EP | 32 | fp8 | ~11,664,913 (MTP; 12,602,330 with the default DFlash2 pin, engine replay, untested) | 41 / ~75 (DFlash2; MTP ~39 / 70) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-32g-sm89` | 4 x 32 GB | sm_89 | any | TP2xPP2+EP | 19 | fp8 | ~6,861,248 (MTP; 7,347,799 with the default DFlash2 pin, engine replay, untested) | 23 / ~43 (DFlash2; MTP ~23 / 41) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-80g-x1` | 1 x 80 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~4,807,622 (MTP; 5,065,547 with the default DFlash2 pin, engine replay, untested) | 16 / ~29 (DFlash2; MTP ~16 / 28) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-80g-x2-tp2` | 2 x 80 GB | sm_80 | on | TP2xPP1+EP | 20 | fp8 | ~10,727,130 (MTP; 11,429,088 with the default DFlash2 pin, engine replay, untested) | 37 / ~68 (DFlash2; MTP ~36 / 64) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-80g-x2-pp2` | 2 x 80 GB | sm_80 | off | TP1xPP2 | 19 | fp8 | ~10,371,010 (MTP; 10,641,104 with the default DFlash2 pin, engine replay, untested) | 34 / ~63 (DFlash2; MTP ~35 / 62) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-80g-x4-tp2pp2` | 4 x 80 GB | sm_80 | any | TP2xPP2+EP | 32 | fp8 | ~21,268,286 (MTP; 23,204,598 with the default DFlash2 pin, engine replay, untested) | 75 / ~138 (DFlash2; MTP ~72 / 127) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-64g-x2-pp2` | 2 x 64 GB | sm_80 | any | TP1xPP2 | 12 | fp8 | ~7,838,600 (MTP; 8,011,897 with the default DFlash2 pin, engine replay, untested) | 26 / ~48 (DFlash2; MTP ~26 / 47) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-32g-x4-pp4` | 4 x 32 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~7,173,842 (MTP; 4,271,405 with the default DFlash2 pin, engine replay, untested) | 13 / ~25 (DFlash2; MTP ~24 / 43) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-32g-x3-pp3` | 3 x 32 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~4,946,113 (MTP; 3,927,323 with the default DFlash2 pin, engine replay, untested) | 12 / ~23 (DFlash2; MTP ~16 / 29) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-40g-x4-pp4` | 4 x 40 GB | sm_80 | any | TP1xPP4 | 14 | fp8 | ~9,476,752 (MTP; 5,686,211 with the default DFlash2 pin, engine replay, untested) | 18 / ~34 (DFlash2; MTP ~32 / 57) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-64g-x4-pp4` | 4 x 64 GB | sm_80 | any | TP1xPP4 | 8 | fp8 | ~17,343,051 (MTP; 10,585,991 with the default DFlash2 pin, engine replay, untested) | 33 / ~63 (DFlash2; MTP ~59 / 104) | untested / community-validated |
| `fn-qwen4-35b-abliterated-8x48g-tp2pp4-sm89` | 8 x 48 GB | sm_89 | any | TP2xPP4+EP | 32 | fp8 | ~22,427,655 (MTP; 14,414,064 with the default DFlash2 pin, engine replay, untested) | 46 / ~86 (DFlash2; MTP ~76 / 134) | untested / community-validated |
| `fn-qwen4-35b-abliterated-4x48g-tp4-sm89` | 4 x 48 GB | sm_89 | any | TP4xPP1 | 16 | fp8 | ~5,686,051 (MTP; 6,049,776 with the default DFlash2 pin, engine replay, untested) | 19 / ~36 (DFlash2; MTP ~19 / 34) | untested / community-validated |
| `fn-qwen4-35b-abliterated-2x3090` | 2 x 24 GB | sm_86 | on | TP2xPP1+EP | 24 | fp8 | 1,436,351 (MTP; 1,477,361 with the default DFlash2 pin, at boot) | 4 / ~8 (DFlash2; MTP 4 / 8) | tested on the reference host |
| `fn-qwen4-35b-abliterated-2x24g-sm89` | 2 x 24 GB | sm_89 | any | TP2xPP1+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~1,547,144 (MTP; 1,477,361 with the default DFlash2 pin, engine replay, untested) | 4 / ~8 (DFlash2; MTP ~5 / 9) | untested / community-validated |
| `fn-qwen4-35b-abliterated-2x32g-sm89` | 2 x 32 GB | sm_89 | any | TP2xPP1+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~2,920,185 (MTP; 2,697,452 with the default DFlash2 pin, engine replay, untested) | 8 / ~15 (DFlash2; MTP ~9 / 17) | untested / community-validated |
| `fn-qwen4-35b-abliterated-1x32g-sm89` | 1 x 32 GB | sm_89 | any | TP1xPP1 | 8 | fp8 | ~588,926 (MTP; 517,734 with the default DFlash2 pin, engine replay, untested) | 1 / ~2 (DFlash2; MTP ~2 / 3) | untested / community-validated |
| `fn-qwen4-35b-abliterated-1x48g-sm86` | 1 x 48 GB | sm_86 | any | TP1xPP1 | 8 | fp8 | ~2,033,841 (MTP; 2,093,296 with the default DFlash2 pin, engine replay, untested) | 6 / ~12 (DFlash2; MTP ~6 / 12) | untested / community-validated |
| `fn-qwen4-35b-abliterated-1x48g-sm89` | 1 x 48 GB | sm_89 | any | TP1xPP1 | 8 | fp8 | ~1,689,592 (MTP; 1,723,211 with the default DFlash2 pin, engine replay, untested) | 5 / ~10 (DFlash2; MTP ~5 / 10) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-64g-x1` | 1 x 64 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~3,422,710 (MTP; 3,581,349 with the default DFlash2 pin, engine replay, untested) | 11 / ~20 (DFlash2; MTP ~11 / 20) | untested / community-validated |
| `fn-qwen4-35b-abliterated-2x20g-sm86` | 2 x 20 GB | sm_86 | any | TP2xPP1+EP | 8 | fp8 | ~865,434 (MTP; 776,218 with the default DFlash2 pin, engine replay, untested) | 2 / ~4 (DFlash2; MTP ~3 / 5) | untested / community-validated |
| `fn-qwen4-35b-abliterated-3x20g-pp3-sm86` | 3 x 20 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~2,259,384 (MTP; 1,690,877 with the default DFlash2 pin, engine replay, untested) | 5 / ~9 (DFlash2; MTP ~7 / 13) | untested / community-validated |
| `fn-qwen4-35b-abliterated-8x20g-tp2pp4-sm86` | 8 x 20 GB | sm_86 | any | TP2xPP4+EP | 8 | fp8 | ~8,352,995 (MTP; 5,269,865 with the default DFlash2 pin, engine replay, untested) | 16 / ~31 (DFlash2; MTP ~28 / 50) | untested / community-validated |
| `fn-qwen4-35b-abliterated-3x24g-pp3-sm86` | 3 x 24 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~3,212,995 (MTP; 2,484,080 with the default DFlash2 pin, engine replay, untested) | 8 / ~14 (DFlash2; MTP ~10 / 19) | untested / community-validated |
| `fn-qwen4-35b-abliterated-3x48g-pp3-sm86` | 3 x 48 GB | sm_86 | any | TP1xPP3 | 8 | fp8 | ~8,934,658 (MTP; 7,239,430 with the default DFlash2 pin, engine replay, untested) | 23 / ~42 (DFlash2; MTP ~30 / 53) | untested / community-validated |
| `fn-qwen4-35b-abliterated-8x48g-tp2pp4-sm86` | 8 x 48 GB | sm_86 | any | TP2xPP4+EP | 8 | fp8 | ~25,161,867 (MTP; 16,326,174 with the default DFlash2 pin, engine replay, untested) | 52 / ~97 (DFlash2; MTP ~85 / 151) | untested / community-validated |
| `fn-qwen4-35b-abliterated-2x20g-sm89` | 2 x 20 GB | sm_89 | any | TP2xPP1+EP | 8 | fp8 | ~865,434 (MTP; 817,072 with the default DFlash2 pin, engine replay, untested) | 3 / ~4 (DFlash2; MTP ~3 / 5) | untested / community-validated |
| `fn-qwen4-35b-abliterated-3x20g-pp3-sm89` | 3 x 20 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~2,259,384 (MTP; 1,690,877 with the default DFlash2 pin, engine replay, untested) | 5 / ~9 (DFlash2; MTP ~7 / 13) | untested / community-validated |
| `fn-qwen4-35b-abliterated-8x20g-tp2pp4-sm89` | 8 x 20 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~8,352,995 (MTP; 5,269,865 with the default DFlash2 pin, engine replay, untested) | 16 / ~31 (DFlash2; MTP ~28 / 50) | untested / community-validated |
| `fn-qwen4-35b-abliterated-3x24g-pp3-sm89` | 3 x 24 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~3,212,995 (MTP; 2,484,080 with the default DFlash2 pin, engine replay, untested) | 8 / ~14 (DFlash2; MTP ~10 / 19) | untested / community-validated |
| `fn-qwen4-35b-abliterated-8x24g-tp2pp4-sm89` | 8 x 24 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~10,754,828 (MTP; 6,850,439 with the default DFlash2 pin, engine replay, untested) | 21 / ~40 (DFlash2; MTP ~36 / 64) | untested / community-validated |
| `fn-qwen4-35b-abliterated-3x32g-pp3-sm89` | 3 x 32 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~5,120,216 (MTP; 4,070,486 with the default DFlash2 pin, engine replay, untested) | 13 / ~23 (DFlash2; MTP ~17 / 30) | untested / community-validated |
| `fn-qwen4-35b-abliterated-8x32g-tp2pp4-sm89` | 8 x 32 GB | sm_89 | any | TP2xPP4+EP | 8 | fp8 | ~15,558,493 (MTP; 10,007,732 with the default DFlash2 pin, engine replay, untested) | 32 / ~59 (DFlash2; MTP ~53 / 93) | untested / community-validated |
| `fn-qwen4-35b-abliterated-3x48g-pp3-sm89` | 3 x 48 GB | sm_89 | any | TP1xPP3 | 8 | fp8 | ~8,934,658 (MTP; 7,239,430 with the default DFlash2 pin, engine replay, untested) | 23 / ~42 (DFlash2; MTP ~30 / 53) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-24g-x2-tp2` | 2 x 24 GB | sm_80 | any | TP2xPP1+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~1,547,144 (MTP; 1,477,361 with the default DFlash2 pin, engine replay, untested) | 4 / ~8 (DFlash2; MTP ~5 / 9) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-24g-x3-pp3` | 3 x 24 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~3,212,995 (MTP; 2,484,080 with the default DFlash2 pin, engine replay, untested) | 8 / ~14 (DFlash2; MTP ~10 / 19) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-24g-x8-tp2pp4` | 8 x 24 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~10,754,828 (MTP; 6,850,439 with the default DFlash2 pin, engine replay, untested) | 21 / ~40 (DFlash2; MTP ~36 / 64) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-32g-x1` | 1 x 32 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~588,926 (MTP; 517,734 with the default DFlash2 pin, engine replay, untested) | 1 / ~2 (DFlash2; MTP ~2 / 3) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-32g-x2-tp2` | 2 x 32 GB | sm_80 | any | TP2xPP1+EP | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~2,920,185 (MTP; 2,697,452 with the default DFlash2 pin, engine replay, untested) | 8 / ~15 (DFlash2; MTP ~9 / 17) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-32g-x8-tp2pp4` | 8 x 32 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~15,558,493 (MTP; 10,007,732 with the default DFlash2 pin, engine replay, untested) | 32 / ~59 (DFlash2; MTP ~53 / 93) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-40g-x1` | 1 x 40 GB | sm_80 | any | TP1xPP1 | 8 | fp8 | ~1,297,860 (MTP; 1,306,864 with the default DFlash2 pin, engine replay, untested) | 4 / ~7 (DFlash2; MTP ~4 / 7) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-40g-x2-tp2` | 2 x 40 GB | sm_80 | any | TP2xPP1+EP | 8 | fp8 | ~4,146,821 (MTP; 4,397,002 with the default DFlash2 pin, engine replay, untested) | 14 / ~25 (DFlash2; MTP ~14 / 24) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-40g-x3-pp3` | 3 x 40 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~6,908,730 (MTP; 5,556,292 with the default DFlash2 pin, engine replay, untested) | 17 / ~32 (DFlash2; MTP ~23 / 41) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-40g-x8-tp2pp4` | 8 x 40 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~20,057,478 (MTP; 12,968,417 with the default DFlash2 pin, engine replay, untested) | 41 / ~77 (DFlash2; MTP ~68 / 120) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-64g-x3-pp3` | 3 x 64 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~12,745,144 (MTP; 10,408,374 with the default DFlash2 pin, engine replay, untested) | 33 / ~62 (DFlash2; MTP ~43 / 76) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-64g-x8-tp2pp4` | 8 x 64 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~34,765,240 (MTP; 22,640,760 with the default DFlash2 pin, engine replay, untested) | 72 / ~136 (DFlash2; MTP ~118 / 209) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-80g-x3-pp3` | 3 x 80 GB | sm_80 | any | TP1xPP3 | 8 | fp8 | ~16,559,587 (MTP; 13,577,318 with the default DFlash2 pin, engine replay, untested) | 43 / ~81 (DFlash2; MTP ~56 / 99) | untested / community-validated |
| `fn-qwen4-35b-abliterated-sm80-80g-x8-tp2pp4` | 8 x 80 GB | sm_80 | any | TP2xPP4+EP | 8 | fp8 | ~44,368,613 (MTP; 28,955,346 with the default DFlash2 pin, engine replay, untested) | 92 / ~173 (DFlash2; MTP ~151 / 266) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-3090-tp4` | 4 x 24 GB | sm_86 | on | TP4xPP1 | 24 | fp8 | 2,342,479 (MTP; 2,432,384 with the default DFlash2 pin, at boot) | 7 / ~14 (DFlash2; MTP 7 / 14) | tested on the reference host |
| `fn-qwen4-35b-abliterated-quad-24g-sm89-tp4` | 4 x 24 GB | sm_89 | any | TP4xPP1 | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~2,453,272 (MTP; 2,432,384 with the default DFlash2 pin, engine replay, untested) | 7 / ~13 (DFlash2; MTP ~8 / 14) | untested / community-validated |
| `fn-qwen4-35b-abliterated-quad-24g-sm80-tp4` | 4 x 24 GB | sm_80 | any | TP4xPP1 | 24 (DFlash2 default; 8 with `--spec mtp`) | fp8 | ~2,453,272 (MTP; 2,432,384 with the default DFlash2 pin, engine replay, untested) | 7 / ~13 (DFlash2; MTP ~8 / 14) | untested / community-validated |
<!-- END matrix -->

Reference entries: Super VL in `tools/merlin/profiles/nemotron-super-vl.json` ([`models/nemotron-super-vl/serve.sh`](../../models/nemotron-super-vl/serve.sh)); Ornith 1.5 in `tools/merlin/profiles/ornith.json` ([`models/ornith1.5/serve.sh`](../../models/ornith1.5/serve.sh), which picks the no-P2P row on a host without peer-to-peer; `P2P=on|off` overrides); 27B in `tools/merlin/profiles/qwen38-27b.json` ([TP2](../../models/qwen38-27b/serve.sh), [TP4](../../models/qwen38-27b/serve-tp4.sh), [single card](../../models/qwen38-27b/serve-1card.sh): pool 271,506, 4 MP images).

## Where the numbers come from

| Figures | Provenance | What is established |
|---|---|---|
| Qwen4 `fn-qwen4-35b-quad-3090` pool 4,644,803 and 2 x RTX 3090 pool 1,477,361 (DFlash2, the default) | Read at boot on the 3.0.3.0 release build at 1M context (2026-12-14 and 2026-12-15); see the [Qwen4 bench card](../../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md). The 3.0.2.5 build read 4,893,354 and 1,596,516 ([3.0.2.5 card](../../benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md), history) | Measured. GSM8K-100 on 3.0.3.0: 2 x scored 98 and 97; 4 x scored 98. |
| Flash-Next reference pool 886,980 (3.0.3.0 boot and the registry figure; 3.0.2.5 printed 924,993, before the prefill checkpoint block); pin 4.1e9 bytes; nominal 3 x 262K / 5 x 131K fit | v3.0.0 qualification, 2026-10-10; re-read 2026-10-15; 3.0.3.0 boot 2026-12-10 | The pool is measured. On vLLM 0.35 the printed figure divides the same 247 usable blocks per worker by 73 blocks per request instead of 70 (one extra prefill-checkpoint block per GDN group), so the printed tokens fall 4.1 % with the physical pool unchanged. The context fits are capacity summaries. |
| 27B pools: 826,689 (TP2, 3.0.2.x evidence; the 3.0.3.0 boot read 817,926), 2,012,105 (TP4), 271,506 (TP1) | TP2: 27B v1.3.0 evidence, 2026-10-08. TP4: release bench card, 2026-10-20. TP1: single-card check, 2026-10-21 | TP2 is historical pool evidence; TP4 and TP1 are measured. |
| Qwen4 `fn-qwen4-35b-sm80-24g-x2-tp2` (2 x A30 24 GB) decode, prefill, needle and agentic figures | **Community-measured, not by us**: [halt95/merlin-engine discussion #56](https://github.com/halt95/merlin-engine/discussions/56), [privat](https://github.com/privat)'s bench card on Merlin 3.0.2.5 built from public commit 8993711228; 2 x NVIDIA A30 24 GB (sm_80), 165 W, PCIe cross-NUMA (no NVLink), 1M context | As posted: single-stream thinking on 165.2 tok/s at 4K, 167.8 at 131K, 173.9 at 262K; thinking off 131.5 at 4K; cold prefill 6,488 tok/s at 10K, 5,584 at 262K (TTFT 46.9 s); needle 23/23 at 262K and 10/10 at 131K; agentic c8 up to 386.5 output tok/s, 0 errors. Not reproduced by us and no pool reading was posted: the row stays untested / community-validated and its ~1,547,144 pool is still an estimate. |
| All other pools, fits, pins and block counts, including the octo values below | `tools/merlin/profiles/flash-next.json` | **Untested estimates only.** |
| Layouts, GPU classes, concurrency caps, image-cap default | Checked-in profile registries | Configuration, not measured guarantees. |

**FP8 KV.** FP8 KV (fp8_e4m3) is the default on every sm_80 Flash-Next, Swift and Huihui row, as on the 27B and Super VL sm_80 rows. Those pools are estimates, **⚫ untested: a profile ships, not yet run by us, expected to work**. The sm_86 and sm_89 rows default to fp8 with bf16 selectable (`--emit launcher --kv bf16`, about half the pool).

FP8 KV booted on sm_80 for 27B and Super VL (4 x CMP 170HX smoke): every needle exact, GSM8K-50 48/50 on each; those 64 GB rows are 🟡 testing.

## Flash-Next on 8 x RTX 3090 (octo)

On an 8-card RTX 3090 host with P2P, `merlin serve flash-next` prefers the tested `fn-quad-3090` row on four cards. To select the eight-card layout, use
`merlin serve flash-next /path/to/checkpoint --profile fn-octo-3090-tp2pp4` (**🟡 testing** on `P2P=on` from Merlin 3.0.2.5 full-model runs; `P2P=off`, kernel parity qualification, and Merlin 3.0.3.0 GPU verification remain pending). The default is **TP2xPP4+EP** (cap 32, FP8 KV, partition `13,12,12,11`); TP4xPP2 has cap 20 (partition `27,21`). Merlin 3.0.3.0 figures below are **re-derived estimates** pending Phase 3 8-card RTX 3090 GPU verification.

| Registry profile | KV pin per card | Merlin 3.0.3.0 pool (re-derived estimate) | 262K / 131K fit (re-derived estimate) | Merlin 3.0.2.5 measured (`P2P=on`) |
|---|---|---|---|---|
| `fn-octo-3090-tp2pp4` | 11.25 GiB | ~4,593,310 | ~17 / 30 | 4,789,745 (`17 / 32`) |
| `fn-octo-3090-tp4pp2` | 12.19 GiB | ~2,728,367 | ~10 / 17 | 2,879,943 (`10 / 19`) |

The model has two KV heads, so more tensor parallelism can duplicate KV rather than shrink it. Exact Merlin 3.0.3.0 boot, pool, decode, needle, and 8 MP headroom figures will replace the re-derived estimates after Phase 3 8-card GPU verification (see [the octo bench card](../../models/flash-next/benchmarks/2026-12-08-sm86-untested/BENCH-CARD.md)).

## Other platforms

- **sm_86 with more VRAM (RTX A6000, A40).** Capacities are untested estimates. An A40 reports ~45 GiB against the 48 GiB class, so preflight lowers the pin by ~3 GiB.
- **22.5 GiB cards (A10, A10G, L4).** Preflight lowers the KV pin for the VRAM shortfall (on the Qwen4 rows the DFlash2 pin is lowered automatically, in whole blocks, with a smaller pool); the pool and fit are estimates. Probe peer access with `nvidia-smi topo -p2p r`.
- **The tested label is name-gated.** Every row marked tested on the reference host matches the name `RTX 3090` only. Any other card on the row (RTX A5000, RTX 3090 Ti, 150 W A10 at 24 GB, ...) is reported **untested / community-validated**. The 🟡 testing label is gated the same way (`RTX 4090` or `CMP 170HX`).
- **Ampere sm_80 (A100, A30, CMP 170HX).** Build for sm_80 and use `WARM=0`. Profiles default to FP8 KV and P2P off; capacities are untested. On four 64 GB cards `merlin serve flash-next` picks `fn-sm80-64g-x4-pp4` (~70 % faster long-context prefill than the 2-card `fn-sm80-64g-x2-pp2` row); on 8 cards, one PP4 server on GPUs 0-3 (`--instances 2` starts two, ~69 GiB host RAM each).
- **Consumer Ada has no P2P by default.** NVIDIA's stock driver exposes no peer access on GeForce Ada, so the 4090 rows default to `P2P=off`. On such a host `merlin serve` keeps the 27B at the largest TP and prints the faster `merlin serve 27b <dir> --tp 1 --instances N` command.
- **Lovelace sm_89 (RTX 4090, modified RTX 4080 Super, L40S, RTX 6000 Ada, L4).** Build for sm_89 and use `WARM=0`; the profiles default to fp8 KV with bf16 selectable. The 48 GB Ada profiles are untested with estimated pools; the 4 x RTX 4090 24 GB row is 🟡 testing. The first boot compiles kernels.
- **No P2P.** NCCL moves data through host memory. The PP4 pool is measured on the reference host with software P2P off (858,866 tokens, `fn-quad-3090-nop2p-pp4`); pools on other no-P2P hosts are estimates.

## Host requirements

Same for every Flash-Next row unless noted; preflight checks all of them ([reference](../../models/flash-next/docs/reference.md)).

| Requirement | Value |
|---|---|
| Host RAM | **96 GiB (98,304 MiB)** allocation. The FP8 PLE table takes about 47.7 GiB of host memory; the resident floor is roughly 69 GiB. Qwen4-35B-A3B's table takes about 19 GiB (FP8, default) or 38 GiB (BF16, `PLE_TABLE=bf16`). `--ple-store disk` (experimental) reads it from NVMe instead ([How to serve](../how-to-serve.md#the-ple-table-on-nvme-experimental)). |
| `/dev/shm` | Preflight warns below 1 GiB; container recipes allocate 8 GiB. |
| Driver | NVIDIA 580-series or newer (CUDA 13.x). Reference host: driver 610.43.02 (CUDA 13.3). Other CUDA 13.x drivers are expected to work but are untested. See the [driver requirements](../../release/install-0.35.md). |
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

- **Checkpoint.** A name (`flash-next`, `swift1.5`, `swift1.5-huihui`, `qwen4-35b-a3b`, `qwen4-35b-a3b-abliterated`, `27b`, `27b-thinkingcap`, `nemotron-super-vl`, `ornith1.5`, `inkling2-mini`, `hy4flash`)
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
  24 GiB class) gets a KV pin lowered by the shortfall, printed as `reduced pool` with the estimated token count (on the Qwen4 rows, including L4, the DFlash2 pin is lowered automatically, in whole blocks, to a smaller pool); quality is unchanged. Rows that keep a
  smaller class's pin (the sm_89 32 / 48 GB 27B and Super VL rows keep the 24 GB pin, `serve.pin_vram_gib`) lose
  nothing on an L40S at 45 GiB. A pin that holds no full 262K session is refused.
- `--dry-run` prints the resolved cards and the final `vllm serve` line and starts
  nothing (`--simulate 4x3090` simulates a host). Extra arguments after `--` go to `vllm serve` last.

## The one launcher: `tools/merlin/launch.py`

Every launcher file in the repository is a shim for `tools/merlin/launch.py --profile <id>`, which reads the profile from `tools/merlin/profiles/*.json`, runs the start-up checks and starts `vllm serve`.
