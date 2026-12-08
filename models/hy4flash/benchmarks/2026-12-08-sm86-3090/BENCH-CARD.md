# Hy4-Flash on 8× / 4× RTX 3090 (`sm_86`, 24 GB) — Merlin 3.0.3.0 Bench Card

> **Promoted profile rows (`untested -> testing`):** `hy4flash-octo-3090`, `hy4flash-quad-3090-1m`, and `hy4flash-quad-3090-nop2p` (`match.testing_gpu_names: ["RTX 3090$", "RTX 3090 Ti$"]`).
> **Engine & Pack:** Re-verified on Merlin `3.0.3.0` (`upstream/main` `67208f3d`, `vllm 0.35.0+merlin3.0.3.0.89ebf9e7a9`, `torch 2.14.0+cu130`, `CUDA 13.0`), checkpoint `halt95/Hy4-flash-W4A16-Merlin` (`HYV4FlashForCausalLM`, W4A16 LatentMoE + FP8 Engram tables pinned in host RAM, `fp8_ds_mla` KV cache), **shipped BF16 `DFly2` draft head (`K=3`, `use_local_argmax_reduction=true`)** — no draft quantization or `#36` knobs.
> **Scope & Invariants:** Only previously `untested` `sm_86` `24 GB` profiles were modified. `hy4flash-quad-3090`, `hy4flash-quad-3090-seats16`, `hy4flash-quad-3090-tp4`, `hy4flash-*-sm89`, and all non-`hy4flash` registries have **0 diff** against `upstream/main` (`67208f3d`).

---

## 1. Host & Qualification Summary

| Check Item | Observed Configuration (`225.0 W` Cap, Persistent) |
|---|---|
| **GPUs (`8×` box)** | `7 × NVIDIA GeForce RTX 3090` (`24,576 MiB`) + `1 × NVIDIA GeForce RTX 3090 Ti` (`24,564 MiB`), PCIe Gen4 x8 links across 4 root complexes, `32,768 MiB` BAR1 per GPU |
| **GPUs (`4×` subset)** | `3 × RTX 3090` + `1 × RTX 3090 Ti` on a single `PHB` root complex |
| **Driver & Runtime** | NVIDIA `595.91.07` (all-pairs P2P `OK`), PyTorch `2.14.0+cu130`, CUDA `13.0`, FlashInfer `0.7.6.post1`, `gpu_unlock` module loaded |
| **Power Cap & Hygiene** | `225.0 W` per GPU; `0` post-ready runtime Triton JIT compiles across all `3.0.3.0` (`67208f3d`) validation & speed runs |

---

## 2. Standalone Merlin `3.0.3.0` (`67208f3d`) Acceptance & Speed Summary

All three promoted rows passed full `Merlin 3.0.3.0` (`vLLM 0.35.0`, `67208f3d`) GPU re-verification, passing `5/5` text/tool/streaming smoke, multi-session `260K` residency (`0.0` preemptions, `99.84%` prefix cache hits), max-context needle recall (`0.0` preemptions), `8/8` sanity coherence + `131K` needle, `min_free >= 524.0 MiB` (`200 ms` polling), and `0` post-ready runtime Triton JIT compiles:

| Profile | Config Summary (`67208f3d` Accepted Keys Only) | KV Pin / Logged Pool | `5/5` Smoke + Residency + Max Needle (`0` Preemptions) | Cold Prefill `4K / 32K / 100K` (`tok/s`) | `c=1` Decode `4K / 32K / 131K` (`ms/step`) | `c=4` / `c=8` Overlap (`@ gap ms`) | `min_free` (`>= 524 MiB`) | `3.0.3.0` Acceptance & Sanity | Status |
|---|---|---|---|---|---|---|---|---|---|
| `hy4flash-octo-3090` (`8×`, `P2P=on`) | `kv_cache_memory: 8.20e9`, `AUTO_TOPO`, `LATENT_IPC`, `PAIR_REDUCE`, `ADAPTIVE_GATHER_COPY`, `PREFILL_WORKSPACE`, `#21` flags (`GATE_FP32=1`) | `8.20 GB` / **`3,147,661`** (`32,552` blk, `3.00× 1M`, `10×262K`) | `5/5`, `3×260K` (`99.84%`, `0` pre), **`1,046K` needle (`816.86s`, `1,280.5 tok/s`)** | `2,260.5 / 3,972.0 / 3,625.0` | `109.3 / 109.0 / 109.9` (`20.11 / 20.35 / 21.10ms`; val `262K 122.08@22.13ms`; `32K high 153.7`) | `312.4/300.4 @ 29.57ms` / `472.4/442.9 @ 42.06ms` (`val c8 457.42/441.54 @ 43.43ms`) | **`1,481.0–1,485.0 MiB`** (`GPU 4`) | **`overall_pass=True`**; `dPPL=-0.0124%`, `pf_kl=0.0133 (97.85%)`, `ar_kl=0.00107`, `0` hi-conf flips *(0.0329 near-tie flip at 32K)* | **`testing`** |
| `hy4flash-quad-3090-1m` (`4×`, `P2P=on`) | `MERLIN_HY4_INDEXPAGE=1`, `MERLIN_HY4_ROPE_ON_THE_FLY=1` + `#21` flags (`E4M3_FOLD`, `SPARSE_DECODE*`, `SPARSE_PREFILL`) | `2.23 GB` / **`1,057,477`** (`8,436+2,067` blk, `1.01× 1M`, `3×262K`) | `5/5`, `3×260K` (`487.12s`, `99.84%`), **`1,046K` needle (`1,039.93s`, `1,005.8 tok/s`)** | `1,401.2 / 1,798.4 / 1,735.3` | `74.3 / 71.4 / 68.4` (`30.66 / 30.25 / 31.05ms`; val `262K 80.89@32.04ms`; `32K high 80.5`) | `208.6/192.2 @ 45.02ms` / `355.5/291.3 @ 50.66ms` (`val c8 233.57/227.68 @ 79.52ms`) | **`832.0–834.0 MiB`** (`GPU 3`) | **`overall_pass=True`**; `8/8` coherent, `131K PASS`, **`0` runtime JIT** | **`testing`** |
| `hy4flash-quad-3090-nop2p` (`4×`, `P2P=off`) | `NCCL_P2P_DISABLE=1` (`IPC=off`) + `#21` flags (`E4M3_FOLD`, `SPARSE_DECODE*`, `SPARSE_PREFILL`) | `1.60 GB` / **`609,398`** (`6,351` blk, `2.32× 262K`, `2×262K`) | `5/5`, `2×260K` (`443.91s`, `99.84%`), **`260K` needle (`218.88s`, `1,187.9 tok/s`)** | `1,090.5 / 1,271.9 / 1,234.8` | `71.8 / 64.0 / 63.1` (`31.98 / 31.62 / 32.58ms`; val `262K 68.57@33.67ms`; `32K high 92.7`) | `184.7/168.8 @ 51.80ms` / `264.9/302.3 @ 259.91ms` (`val c8 226.68/222.51 @ 83.12ms`) | **`598.0–600.0 MiB`** (`GPU 3`) | **`overall_pass=True`**; `8/8` coherent, `131K PASS`, **`0` runtime JIT** | **`testing`** |

### `hy4flash-octo-3090` `10.8 GB` Pin Root-Cause & `hy4flash-quad-3090-seats16` Audit (`Kept untested`)

- **`hy4flash-octo-3090` `10.8 GB -> 8.20 GB` fix:** Booting `hy4flash-octo-3090` at the earlier unmeasured `10,800,000,000` B desk estimate deterministically ran out of memory during CUDA graph capture on `PP1` ranks 4–7 (`10,800,332,800` B requested vs `10,432–10,478 MiB` free before KV, spilling to `min_free = 37.0 MiB`). Lowering `kv_cache_memory` to `8,200,000,000` B leaves `1,481.0–1,485.0 MiB` free on `PP1` on `3.0.3.0` (`1,467.0–1,479.0 MiB` on `3.0.2.5`) across full `1M` validation while retaining `3,147,661` KV tokens (`3.00× 1M`).
- **`hy4flash-quad-3090-seats16` (kept `untested`, 0 diff vs `upstream/main`):** On `3.0.2.5` (`KV=1.40 GB`, `533,211` tokens), `min_free_mib` dipped to `514.0 MiB` on the `24,564 MiB` `RTX 3090 Ti` (`537 / 551 / 551 MiB` on the three `24,576 MiB` `RTX 3090` cards), failing the `>= 524 MiB` floor (`overall_pass = False`). Upstream `3.0.3.0` subsequently box-checked `seats16` at `1,599,842,304` B (`6,351` blocks, `609,398` tokens, `610 MiB` floor) while keeping it `untested`; this PR leaves `hy4flash-quad-3090-seats16` untouched (`0` diff).

### Historical `3.0.2.5` (`8993711`) Reference Checkpoints

- `hy4flash-octo-3090`: `2,296.1 / 3,814.2 / 3,499.9 / 2,857.6` cold prefill, `20.29–20.69 ms/step`, `c=8 468.5/415.7 @ 41.73 ms`, `1,046K` needle `818.09 s` (`1,278.6 tok/s`), `min_free=1,467.0–1,479.0 MiB`, `kl_ppl_gate` PASS (`0` flips), `0` JIT.
- `hy4flash-quad-3090-1m`: `1,562.5 / 1,936.8 / 1,847.2 / 1,604.7` cold prefill, `30.42–31.05 ms/step`, `c=8 400.0/376.9 @ 49.53 ms`, `1,046K` needle `1,040.79 s`, `min_free=808.0–818.0 MiB`, `kl_ppl_gate` EXACT `0.0`, `0` JIT.
- `hy4flash-quad-3090-nop2p`: `1,182.0 / 1,349.4 / 1,304.8 / 1,195.6` cold prefill, `31.73–32.27 ms/step`, `c=8 230.9/233.0 @ 83.99 ms`, `260K` needle `214.81 s`, `min_free=576.0–584.0 MiB`, `kl_ppl_gate` EXACT `0.0`, `0` JIT.

---

## 3. Merlin `3.0.3.0` (`67208f3d`) Opt-In Kernel Comparison (`8× RTX 3090`, `KV=8.20 GB`, `AUTO_TOPO=1`)

| Configuration (`0` Post-Ready JIT) | `4K / 32K / 100K` Cold Prefill (`tok/s`) | `c=1` `4K / 32K / 131K` Decode (`ms/step`) | `c=8` `16K` `no_think` / `high` (`@ gap ms`) | `min_free` (`MiB`) | `kl_ppl_gate` vs Stock `3.0.3.0` (`0` Hi-Conf Flips) |
|---|---|---|---|---|---|
| Stock `3.0.3.0` (`8.20 GB`, no profile PR env) | `2,248.4 / 3,485.2 / 3,131.0` | `99.6 / 102.6 / 94.5` (`21.89 / 22.19 / 23.26 ms`) | `399.8/370.6 @ 51.09ms` / `373.6/370.6 @ 53.19ms` | `1,517.0` | Baseline (`overall_ppl=1.0846`) |
| **Standalone Profile PR `#47` (`67208f3d`)** | `2,260.5 / 3,972.0 / 3,625.0` | `109.3 / 109.0 / 109.9` (`20.11 / 20.35 / 21.10 ms`) | `472.4/442.9 @ 42.06ms` / `438.6/428.9 @ 44.27ms` | `1,481.0–1,485.0` | `dPPL=-0.0124%`, `pf_kl=0.0133 (97.85%)`, `ar_kl=0.00107 (5/8)`, `0` flips |
| **`+ PR #41` (`MERLIN_HY4_BF16_GEMM=1`, 61/91 TP4 routes)** | **`2,347.8`** / `3,977.2 / 3,618.8` | `111.9 / 105.2 / 100.1` (`19.64 / 19.87 / 20.72 ms`; `4K high 154.0`) | `459.7/427.9 @ 42.02ms` / `443.4/427.1 @ 43.83ms` | `1,461.0` | `dPPL=-0.0124%`, `ar_kl=0.00135 (5/8)`, `0` flips *(T6 `8/8` coherent)* |
| **`+ PR #41 + MERLIN_HY4_OCC_KERNELS=1` (upstream `#40` opt-in)** | `2,181.8` / **`4,054.0 / 3,957.7`** | **`113.0 / 106.5 / 108.8` (`19.46 / 19.62 / 20.21 ms`; `32K high 153.5`)** | **`552.4/533.2 @ 34.42ms` / `531.6/517.1 @ 37.17ms`** | `1,465.0` | `dPPL=-0.0124%`, `ar_kl=0.00170 (4/8)`, `0` flips *(T6 `8/8` coherent, `131K PASS`)* |
