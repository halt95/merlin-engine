# Hy4-Flash on 8× / 4× RTX 3090 (`sm_86`, 24 GB) — Merlin 3.0.2.5 Bench Card (2026-12-08)

> **Promoted profile rows (`untested -> testing`):** `hy4flash-octo-3090`, `hy4flash-quad-3090-1m`, and `hy4flash-quad-3090-nop2p` (`match.testing_gpu_names: ["RTX 3090$", "RTX 3090 Ti$"]`).
> **Engine & Pack:** Merlin `3.0.2.5` (`merlin-v3.0.2.5` / `8993711`, `vllm 0.33.0+merlin3.0.2.5.ed77c70e36`), checkpoint `halt95/Hy4-flash-W4A16-Merlin` (`HYV4FlashForCausalLM`, W4A16 LatentMoE + FP8 Engram tables pinned in host RAM, `fp8_ds_mla` KV cache), **shipped BF16 `DFly2` draft head (`K=3`, `use_local_argmax_reduction=true`)** — no draft quantization or `#36` knobs.
> **Scope & Invariants:** Only previously `untested` `sm_86` `24 GB` profiles were modified. `hy4flash-quad-3090`, `hy4flash-quad-3090-seats16`, `hy4flash-quad-3090-tp4`, `hy4flash-*-sm89`, and all non-`hy4flash` registries have **0 diff**.

---

## 1. Host & Qualification Summary

| Check Item | Observed Configuration (`225.0 W` Cap, Persistent) |
|---|---|
| **GPUs (`8×` box)** | `7 × NVIDIA GeForce RTX 3090` (`24,576 MiB`) + `1 × NVIDIA GeForce RTX 3090 Ti` (`24,564 MiB`), PCIe Gen4 x8 links across 4 root complexes, `32,768 MiB` BAR1 per GPU |
| **GPUs (`4×` subset)** | `3 × RTX 3090` + `1 × RTX 3090 Ti` on a single `PHB` root complex |
| **Driver & Runtime** | NVIDIA `595.91.07` (all-pairs P2P `OK`), PyTorch `2.14.0+cu130`, CUDA `13.0`, `gpu_unlock` module loaded |
| **Power Cap & Hygiene** | `225.0 W` per GPU; `0` post-ready runtime Triton JIT compiles across every validation & speed run |

---

## 2. Standalone Merlin `3.0.2.5` (`8993711`) Acceptance & Speed Summary

All three promoted rows below were measured directly on unmodified upstream `merlin-v3.0.2.5` (`8993711`, zero engine code patches), passing `5/5` text/tool/streaming smoke, multi-session `260K` residency (`0.0` preemptions, `>= 99.64%` prefix cache hits), max-context needle recall (`0.0` preemptions), `min_free >= 524.0 MiB` (`200 ms` polling), `0` post-ready runtime Triton JIT compiles, and `kl_ppl_gate` vs stock `3.0.2.5` controls (`0` high-confidence flips `> 1.00`):

| Profile | Config Delta (`8993711` Accepted Keys Only) | KV Pin / Logged Pool | `5/5` Smoke + Residency + Max Needle (`0` Preemptions) | Cold Prefill `4K / 32K / 100K / 262K` (`tok/s`) | `c=1` Direct Decode (`ms/step`) | `c=4` / `c=8` Overlap (`@ gap ms`) | `min_free` (`>= 524 MiB`) | `kl_ppl_gate` vs Stock `3.0.2.5` | Status |
|---|---|---|---|---|---|---|---|---|---|
| `hy4flash-octo-3090` (`8×`, `P2P=on`) | `kv_cache_memory: 8.20e9` *(fixes `10.8e9` OOM)* + `LATENT_IPC`, `PAIR_REDUCE`, `ADAPTIVE_GATHER_COPY`, `PREFILL_WORKSPACE`, `#21` 4 flags | `8.20 GB` / **`3,147,661`** (`32,552` blk, `3.00× 1M`, `10×262K`) | `5/5`, `3×260K` (`284.4s`, `99.64%`), **`1,046K` needle (`818.1s`, `1,278.6 tok/s`)** | `2,296.1 / 3,814.2 / 3,499.9 / 2,857.6` | `114.3 / 112.5 / 96.3` (`20.29–20.69ms`; val `262K 114.7@20.14ms`; `32K high 161.4`) | `307.2/292.9 @ 30.11ms` / `468.5/415.7 @ 41.73ms` (`val c8 460.2 @ 43.28ms`) | **`1,467.0–1,479.0 MiB`** (`GPU 4`) | **PASS** (`-0.0050%` dPPL, `0.0126` pf KL, `0.0244` M=1 KL, `94.59%` top1, `0` flips) | **`testing`** |
| `hy4flash-quad-3090-1m` (`4×`, `P2P=on`) | Added `MERLIN_HY4_ROPE_ON_THE_FLY=1` + `#21` 4 flags (`E4M3_FOLD`, `SPARSE_DECODE*`, `SPARSE_PREFILL`) | `2.23 GB` / **`1,057,477`** (`8,436+2,067` blk, `1.01× 1M`, `3×262K`) | `5/5`, `3×260K` (`493.2s`, `99.64–99.65%`), **`1,046K` needle (`1,040.8s`, `1,005.0 tok/s`)** | `1,562.5 / 1,936.8 / 1,847.2 / 1,604.7` | `70.9 / 69.3 / 72.7` (`30.42–31.05ms`; val `262K 96.2@29.99ms`; `32K high 93.1`) | `251.5/217.3 @ 40.12ms` / `400.0/376.9 @ 49.53ms` (`val c8 205.6 @ 95.65ms`) | **`808.0–818.0 MiB`** (`GPU 3`) | **EXACT `0.0`** (`+0.0000%` dPPL, `0.000000` KL, `3/3` dec, `8/8` AR, `0` flips) | **`testing`** |
| `hy4flash-quad-3090-nop2p` (`4×`, `P2P=off`) | `NCCL_P2P_DISABLE=1` (`IPC=off`) + `#21` 4 flags (`E4M3_FOLD`, `SPARSE_DECODE*`, `SPARSE_PREFILL`) | `1.60 GB` / **`609,398`** (`6,351` blk, `2.32× 262K`, `2×262K`) | `5/5`, `2×260K` (`439.5s`, `99.64%`), **`260K` needle (`214.8s`, `1,210.4 tok/s`)** | `1,182.0 / 1,349.4 / 1,304.8 / 1,195.6` | `64.8 / 66.9 / 67.0` (`31.73–32.27ms`; val `262K 83.7@30.96ms`; `4K high 89.0`) | `192.1/188.7 @ 49.53ms` / `230.9/233.0 @ 83.99ms` (`c8 high 252.8 @ 75.07ms`) | **`576.0–584.0 MiB`** (`GPU 3`) | **EXACT `0.0`** (`+0.0000%` dPPL, `0.000000` KL, `3/3` dec, `8/8` AR, `0` flips) | **`testing`** |

### `hy4flash-octo-3090` `10.8 GB` Pin Root-Cause & `hy4flash-quad-3090-seats16` Audit (`Kept untested`)

- **`hy4flash-octo-3090` `10.8 GB -> 8.20 GB` fix:** Booting `hy4flash-octo-3090` at the earlier unmeasured `10,800,000,000` B desk estimate deterministically ran out of memory during CUDA graph capture on `PP1` ranks 4–7 (`10,800,332,800` B requested vs `10,432–10,478 MiB` free before KV, spilling to `min_free = 37.0 MiB`). Lowering `kv_cache_memory` to `8,200,000,000` B leaves `1,467.0–1,479.0 MiB` free on `PP1` (`>= 2,175 MiB` on `PP0`) across full `1M` validation while retaining `3,147,661` KV tokens (`3.00× 1M`).
- **`hy4flash-quad-3090-seats16` (`KV=1.40 GB`, `533,211` tokens, `untested`):** Passed `5/5` smoke, `2 × 260K` residency (`274.1 s`, `99.64%`, `0` preemptions), `c8` (`277.7 tok/s @ 69.13 ms`), and `260K` needle (`133.0 s`, `1,954.4 tok/s`), **but `min_free_mib` dipped to `514.0 MiB`** on the `24,564 MiB` `RTX 3090 Ti` (`537 / 551 / 551 MiB` on the three `24,576 MiB` `RTX 3090` cards), failing the `>= 524 MiB` floor (`overall_pass = False`). Therefore `hy4flash-quad-3090-seats16` remains **`untested`** with **0 diff**.

---

## 3. Opt-In Sibling Code PR Summary (`8× RTX 3090`, Separately Reviewed)

| Configuration | `4K / 32K / 100K / 262K / 1M` Cold Prefill (`tok/s`) | `1M` Needle TTFT (`s`) | `c=1` `4K / 131K / 262K` Validation (`ms/step`) | `c=8` `16K` Overlap (`@ gap ms`) | `min_free` (`MiB`) |
|---|---|---|---|---|---|
| Stock `3.0.2.5` (`8.20 GB`, raw order, `GATE_FP32=1`) | `2,008.8 / 3,294.3 / 2,997.9 / —` | — | `98.3 / — / 92.4 tok/s` (`24.02–24.86 ms`) | `357.8 / 346.9 @ 54.47 ms` | `1,475.0` |
| **Standalone Profile PR (`8993711`, no code PRs)** | `2,296.1 / 3,814.2 / 3,499.9 / 2,857.6 / 1,278.6` | `818.09 s` | `109.54 / 132.50 / 114.68 tok/s` (`19.97–20.14 ms`) | `468.5 / 415.7 @ 41.73 ms` | `1,467.0–1,479.0` |
| **With sibling code PRs (`#20` + `#40` + `#41` + opt-ins)** | **`2,797.5 / 4,306.8 / 4,098.6 / 3,526.5 / 1,762.1`** | **`593.61 s`** | **`139.88 / 146.58 / 146.59 tok/s` (`18.43–19.32 ms`)** | **`553.9 / 506.4 @ 35.88 ms`** (`val 553.1 / 522.9`) | `1,445.0–1,457.0` |
