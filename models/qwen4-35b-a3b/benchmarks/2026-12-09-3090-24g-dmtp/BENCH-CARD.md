# Qwen4-35B-A3B (`--spec dmtp`) on 2 x & 4 x RTX 3090 24 GB (sm_86, P2P On) Benchmark Card

**Date:** 2026-12-09 · **Hardware:** `2 x` (`TP2xPP1+EP`, `fn-qwen4-35b-2x3090`) and `4 x` (`TP2xPP2+EP`, `fn-qwen4-35b-quad-3090`) `NVIDIA GeForce RTX 3090 24 GB` (`sm_86`, 82 SMs, PCIe Gen4 x8, all-pairs P2P on, 225 W cap) · **Build:** `merlin-engine` `feat/qwen4-35b-dmtp` (`0.33.0+merlin3.0.2.5`) · **Target:** `Qwen4-35B-A3B` W4A16 (`fp8_e4m3` KV, `1M` native context) · **Drafter:** `Piggy12/Qwen4-35B-A3B-dmtp` (`dfa64aaed366`, shipped BF16 weights + BF16 draft KV, shared `target.embed_tokens` and `target.lm_head`, host-UVA selector codebooks) · **Policy:** Opt-in `--spec dmtp` (`DFlash2` stays the shipped default on both profiles).

---

## 1. Qualified Pin & Pool Summary

| Config | Profile (`--spec dmtp`) | Mode (`MERLIN_DMTP_L4_SWA`) | KV Pin (`kv_cache_memory`) | `CHUNK` | `SEQS` | GPU KV Pool (`1M` fit) | `8 MP` `20 ms` Min Free (`>= 524 MiB`) |
|---|---|---|---:|---:|---:|---:|---:|
| **4 x RTX 3090** | `fn-qwen4-35b-quad-3090` | `0` (shipped default) | `14,227,079,168 B` (`13.25 GiB`) | `4096` | `8` | `2,994,825 tok` (`2.86x`, `775 blks`) | **`745.0 MiB`** (`PP1`, `5,991 MiB` `PP0`) |
| **4 x RTX 3090** | `fn-qwen4-35b-quad-3090` `--swarm` | `0` (shipped default) | `12,616,466,432 B` (`11.75 GiB`) | `2048` (`1024` default) | `24` | `2,684,041 tok` (`2.56x`) | **`2,285.0 MiB`** (`PP1`, `6,983 MiB` `PP0`) |
| **2 x RTX 3090** | `fn-qwen4-35b-2x3090` | `0` (shipped default) | `8,187,281,408 B` (`7.625 GiB`) | `2048` | `8` | `1,060,357 tok` (`1.01x`, `271 blks`) | **`639.0 MiB`** |
| **2 x RTX 3090** | `fn-qwen4-35b-2x3090` (opt-in SWA) | `8192` (`MERLIN_DMTP_L4_SWA=8192`) | `7,784,628,224 B` (`7.25 GiB`) | `4096` | `8` | `1,119,984 tok` (`1.07x`) | **`769.0 MiB`** |

- Both `fn-qwen4-35b-quad-3090` (`775 x 18,350,080 B` on tight `PP1`) and `fn-qwen4-35b-2x3090` (`271 x 30,146,560 B`) use `MERLIN_FA2_TRITON_SPLITKV=1` and `MERLIN_DFLASH_SM86_LINEAR=1`; `4 x RTX 3090` also activates `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=1` (`passes=(1, 6)`, `64 MiB` comm + `244 MiB` stage-0 rows).
- **2 x RTX 3090 Swarm Policy:** `serve.qwen4_dmtp.swarm` is intentionally omitted on `fn-qwen4-35b-2x3090` (`>= 7.58 GiB` `1M` KV floor under `L4_SWA=0` leaves insufficient VRAM for `SEQS=16` scratch + `524 MiB` `8 MP` floor; use `DFlash2` `--swarm`).

---

## 2. Official `benchmarks/suite/run.py --all --effort high` Results

| Context / Check | `4 x RTX 3090` (`L4_SWA=0`, `13.25 GiB`) | `2 x RTX 3090` (`L4_SWA=8192`, `7.25 GiB`) |
|---|---|---|
| **Decode ON (`4K / 130K / 262K`)** | **`287.0 / 323.0 / 403.5 tok/s`** (`13.52 / 14.15 / 14.86 ms ITL`, `3.82 / 4.35 / 5.33 tok/ev`) | **`290.5 / 248.2 / 300.3 tok/s`** (`14.00 / 14.71 / 14.98 ms ITL`) |
| **Decode OFF (`4K / 130K / 262K`)** | **`183.8 / 195.2 / 198.2 tok/s`** (`13.31 / 14.08 / 14.83 ms ITL`, `2.44 / 2.72 / 2.78 tok/ev`) | **`168.2 / 161.7 / 191.8 tok/s`** |
| **Cold Prefill (`10K / 100K / 262K`)** | **`10,008 / 12,137 / 11,347 tok/s`** (`1.02 s / 8.39 s / 23.08 s` TTFT) | **`7,260 / 6,944 / 6,381 tok/s`** |
| **Needle Panel (`262K` + `131K`)** | **`23/23` (`100%`) + `10/10` (`100%`)**, `0` invalid | **`23/23` (`100%`) + `10/10` (`100%`)**, `0` invalid |

---

## 3. Acceptance (`4/4`), Speed Matrix vs `DFlash2`, Exactness & Host KV Tier (`--kv-ram-cache 12g`)

- **4/4 `qwen4_acceptance.py`:**
  - `4 x RTX 3090` (`13.25 GiB`, `L4_SWA=0`): `7/7` smoke PASS · `3 x 262K` PASS (`preemptions_delta=0`, `56.33%` peak KV, `66.788 s`) · `1M` needle PASS (`1,044,547` tokens, `TTFT=122.073 s`, `8,556.8 tok/s`, `'OMEGA-1M-9147'`) · `8 MP` PASS (`737.0 MiB` min free on `PP1`, `>= 524 MiB`).
  - `2 x RTX 3090` (`7.25 GiB`, `L4_SWA=8192`): `7/7` smoke PASS · `3 x 262K` PASS (`0` preemptions, `100.0%` KV) · `1M` needle PASS (`1,044,568` tokens, `219.778 s`, `4,752.8 tok/s`) · `8 MP` PASS (`769.0 MiB` min free).
- **`DFlash2` `82-SM + FOUR_CARD_DRAFT_HEAD` A/B & DMTP Head-to-Head:**
  - `DFlash2` OPT (`SPLITKV=1, SM86_LINEAR=1` on `2 x`; `+FOUR_CARD_DRAFT_HEAD=1` on `4 x`): **`2 x`** `+3.48%` `comp_tps` / `+1.41%` `comp_hw` (`c=1` `277.76 -> 280.82 tok/s`, `-143 us/step`, `7/7` KL `PASS`, `8 MP 751.0 MiB`); **`4 x`** `+2.91%` `comp_tps` / `+2.83%` `comp_hw` (`c=1` `287.86 -> 294.46 tok/s`, `-327 us/step`, `12/12` accept exact, `8 MP 689.0 MiB`).
  - **DMTP vs `DFlash2` OPT (`40/40/20` speed matrix):** `2 x` `-10.96%` `comp_tps` / `-11.91%` `comp_hw` (`accept_ab c=1` `242.98 tok/s @ 13.285 ms`, `10/12` exact); `4 x` `-6.58%` `comp_tps` / `-14.68%` `comp_hw` (`ma_agg +1.44%`, `accept_ab c=1` `262.24 tok/s @ 12.387 ms`, `12/12` exact vs `DFlash2` golden). **`DFlash2` remains the default drafter.**
- **Lossless Exactness, `T>0` & Multi-Turn Reuse:**
  - **`4 x RTX 3090`:** `22/22` (`100%`) `T=0` greedy exact vs `DFlash2` golden (`mean_accept_len=3.9248`); stochastic `T=0.6` (`nll=0.16620`) / `T=1.0` (`nll=0.40138`, `max_rep=0.0645`, rollback `acc=3.2174`); `kl_ppl_gate` `Part A <= 32K` & `Part C 8/8` (`ar_kl=0.000000`, `0` flips; `131K` QSA grouped sparse prefill `>= 4096` chunk FP8/BF16 variance confirmed identically on target `DFlash2` server); `32K/100K` multi-turn reuse `99.71%/99.66%` & `99.91%/99.89%`.
  - **`2 x RTX 3090`:** `20/22` `T=0` greedy exact; `kl_ppl_gate` `7/7 PASS` (`dPPL=+0.0019%`, `ar_kl=0.0`, `8/8` exact, `0` flips); `T=0.6` (`0.16751`) / `T=1.0` (`0.42083`, rollback `acc=3.2841`); `32K/100K` multi-turn reuse `99.71%/99.65%` & `99.91%/99.86%`.
- **Standalone & Swarm Host-RAM KV Tier (`--kv-ram-cache 12g`, `MERLIN_KV_HOST_TIER__VERIFY_RESTORE=1`, `0` JIT):**
  - `2 x RTX 3090` `DFlash2` (`12 GiB`/rank): `4/4` exact, `max_rep=0.0`, `64,960` restore tokens, `124/124` `KV verify equal=True` (`0` False), `0` load errors, `0` unit loss, `8 MP 733.0 MiB`.
  - `2 x RTX 3090` `DMTP` (`7.625 GiB`, `L4_SWA=0`, `12 GiB`/rank): `4/4` exact, `max_rep=0.0`, `65,600` hit tokens, `76/76` `KV verify equal=True` (`0` False), `0` load errors, `0` unit loss, `8 MP 639.0 MiB`.
  - `4 x RTX 3090` `DFlash2` (`12 GiB`/rank): `4/4` exact (`4,682,563` overflow), `max_rep=0.0`, `20,608` host hit tokens, `44/44` `KV verify equal=True` (`0` False), `0` load errors, `0` unit loss, `8 MP 647.0 MiB`.
  - `4 x RTX 3090` `DMTP` (`13.25 GiB`, `L4_SWA=0`, `12 GiB`/rank): `4/4` exact (`2,912,270` overflow), `max_rep=0.0`, `21,568` host hit tokens, `44/44` `KV verify equal=True` (`0` False), `0` load errors, `0` unit loss, `8 MP 745.0 MiB`.
  - `4 x RTX 3090` `DMTP` `--swarm` (`11.75 GiB`, `CHUNK=2048`, `SEQS=24`, `12 GiB`/rank): `24/24` wave-1 (`38.21 s`) + `4/4` filler + `24/24` wave-2 (`32.30 s`), `85,312` host hit tokens, `176/176` `KV verify equal=True` (`0` False), `max_rep=0.0`, `0` load errors, `0` unit loss, `8 MP 2,285.0 MiB`.
