# Qwen3.8-Flash-Next DMTP (`--spec dmtp`) & Swarm KV-RAM Cache — 4 × RTX 3090 24 GB Bench Card (2026-12-17 / 2026-12-10)

> **Provenance.** Reference hardware: `4 x RTX 3090 24 GB` (`sm_86`, PCIe Gen4 x8, all-pairs P2P on, 225 W power cap), re-qualified on `merlin-v3.0.3.0` (`67208f3d`, vLLM `0.35.0`, BF16 shipped draft weights + shared `target.embed_tokens` and `target.lm_head`, host-UVA selector codebooks, `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=1`, `VLLM_MERLIN_DRAFT_HEAD_KERNEL` stripped); initial `0.33.0` comparison campaign ran 2026-12-10.
> Target checkpoint: [`halt95/Qwen3.8-Flash-Next-W4A16-Merlin`](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin). Opt-in DMTP drafter: [`Piggy12/Qwen3.8-next-120b-dmtp`](https://huggingface.co/Piggy12/Qwen3.8-next-120b-dmtp) (`99cf86c63a1fc9a7881f45f3c384737c53fb8574`, `K=7` via native 1-step `Qwen4ExpMTP` `T1` + mini-Qwen4 `T1Conditioner` + 5× SWA-2048 layers `T2..T7`, zero Layer-4 full-attn KV tax). DFlash2 drafter: [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2).
> **Shipping status:** `fn-quad-3090` keeps `--spec mtp` as default and promotes `--spec dmtp` as `tested` opt-in (`serve.dmtp`, plus `serve.dmtp.swarm` and `serve.dflash2.swarm` at `24` seats / `12 GiB` per rank = `48g` KV RAM cache). Zero runtime draft-head or draft-MoE quantization (shipped BF16 only).

---

## 1. Qualified `fn-quad-3090` Geometries (`TP2 × PP2 + EP`)

### 1a. Merlin `3.0.3.0` (`vLLM 0.35.0`, `20 MiB` PP1 block stride)

| Speculative Mode | Mode | Partition | Chunk | Whole-Block Pin (`B`) | KV Blocks (`20 MiB`) | GPU KV Pool | 8 MP Min Free (`>= 524 MiB`) | Runtime JIT |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`--spec dmtp`** (opt-in) | Standalone (`8` seats) | `[25, 23]` | `2,048` | `3,082,813,440` | `147` | `434,920` (`1.66× 262K`) | **`895.0 MiB`** (`GPU 7`) | `0` |
| **`--spec dmtp --swarm`** | `24` seats + `--kv-ram-cache 48g` | `[25, 23]` | `1,024` / `2,048` | `2,495,610,880` | `119` | `359,685` (`1.37× 262K`) | **`1,471.0 MiB`** (`T5`, `GPU 7`) | `0` DMTP |
| **`--spec mtp`** (control) | Default (`8` seats) | `[25, 23]` | `1,024` | `4,100,000,000` | `248` (`14/15.8 MiB`) | `886,980` (`3.38× 262K`) | `615.0 MiB` (`T5`) | — |
| **`--spec dflash2 --swarm`** | `24` seats + `--kv-ram-cache 48g` | `[24, 24]` | `1,024` / `2,048` | `3,628,072,960` | `173` | `495,480` (`1.89× 262K`) | `559.0 MiB` (`T5`, `GPU 7`) | — |

- **`3.0.3.0` (`67208f3d`) Flash-Next DMTP Summary:** `speed_bench --mode full --include-262k` PASS (`T1 cold` `5,787.1 / 7,677.3 / 7,737.9 / 7,403.7 tok/s`, `T3 c=1 medium` `253.6 / 258.0 / 269.1 tok/s @ acc=5.10 / 5.24 / 5.43` [`+46.3%` over `MTP` `176.4`, `+26.9%` over `DFlash2` `203.3` at 32K], `T4 c=8_medium` `1,694.4 tok/s @ acc=4.58`, `8/8` coherent, `131K` needle PASS); `fn_acceptance.py` `7/7` smoke + `8 MP 895.0 MiB`; standalone `--kv-ram-cache 12g` PASS (`4/4` exact, `118,784` hit tokens, `228/228` `KV verify equal=True`, `0` unit loss, `max_rep_4gram=0.0`, `0` JIT); `24`-seat `--swarm` PASS (`T3 c=1 32K_med 273.8 tok/s @ acc=5.47`, `T4 c=8 1,078.2 tok/s`, `24/24` wave-1 `100.24s` + `4/4` filler + `24/24` wave-2 `15.39s` `602,112` hit tokens, `1,392/1,392` `KV verify equal=True`, `0` load errors, `0` unit loss, `max_rep_4gram=0.0`, `0` DMTP JITs; vs `DFlash2 --swarm` `24/24` `594,560` hits).

### 1b. Historical `0.33.0` (`2026-12-10`) `fn-quad-3090` Summary

| Speculative Mode | Mode | Partition | Chunk | KV Pin (`B`) | KV Blocks | GPU KV Pool | 8 MP 20 ms Min Free (`>= 524 MiB`) | Runtime JIT |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`--spec dmtp`** (opt-in) | Standalone (`8` seats) | `[25, 23]` | `2,048` | `3,100,000,000` | `187` | `609,484` (`2.33× 262K`) | `699.0–701.0 MiB` (`GPU 7`) | `0` |
| **`--spec dmtp --swarm`** | `24` seats + `--kv-ram-cache 48g` | `[25, 23]` | `1,024` / `2,048` | `2,500,000,000` | — | `491,520` (`1.88× 262K`) | `869.0 MiB` (`GPU 7`) | `0` |
| **`--spec dflash2`** (opt-in) | Standalone + `--kv-ram-cache 48g` | `[24, 24]` | `2,048` | `3,630,000,000` | `256` | `815,203` (`3.11× 262K`) | `613.0 MiB` (`GPU 7`) | `0` |
| **`--spec dflash2 --swarm`** | `24` seats + `--kv-ram-cache 48g` | `[24, 24]` | `1,024` / `2,048` | `3,000,000,000` | `211` | `671,344` (`2.56× 262K`) | `1,181.0 MiB` (`GPU 7`) | `0` |

---

## 2. Three-Way Comparison (`DMTP` vs `DFlash2` vs `MTP`, `fn-quad-3090`)

Matched speed & acceptance matrix across identically instrumented `Merlin 3.0.2.5` boots (`c=1` step latency, `c=8` concurrency, and real-prompt `draft_accept_ab` at `K=7`/`K=3`):

| Metric | `MTP` (`4.10 GB`, `[25,23]`) | `DFlash2` (`3.63 GB`, `[24,24]`) | `DMTP` (`3.10 GB`, `[25,23]`) | `DMTP` vs `MTP` | `DMTP` vs `DFlash2` |
|---|---:|---:|---:|---:|---:|
| **Cold Prefill `100K` (`tok/s`)** | `7,142.6` | `7,849.1` | `7,544.6` | `+5.63%` | `-3.88%` |
| **Cold Prefill `262K` (`tok/s`)** | `6,490.4` | `7,522.9` | `7,183.5` | `+10.68%` | `-4.51%` |
| **`c=1` `4K` OFF (`tok/s`)** | `128.4` | `159.2` | `141.0` | `+9.81%` | `-11.43%` |
| **`c=1` `4K` HIGH (`tok/s`)** | `128.5` | `162.5` | `169.4` | `+31.83%` | `+4.25%` |
| **`c=1` `131K` HIGH (`tok/s`)** | `145.2` | `159.0` | `151.3` | `+4.20%` | `-4.84%` |
| **`c=1` HW Step Time (`ms/step`, 4K–131K)** | `19.51–20.08` | `15.18–15.55` | `19.37–19.55` | `-0.7%` to `-2.6%` | `+25.7%` to `+27.6%` |
| **`c=4` Overlap (`tok/s`)** | `431.8` | `655.5` | `557.5` | `+29.11%` | `-14.95%` |
| **`c=8_high` Overlap (`tok/s`)** | `553.3` | `715.1` | `549.5` | `-0.69%` | `-23.16%` |
| **`draft_accept_ab` `c=1` (`tok/s` / `ms` / `acc`)** | `146.94` (`19.591`, `2.891`) | `187.30` (`15.016`, `2.827`) | **`199.96`** (`18.893`, **`3.804`**) | **`+36.08%`** | **`+6.76%`** |
| **`draft_accept_ab` `c=8` (`ov` / `agg` / `acc`)** | `540.66 / 493.15` (`2.944`) | `659.94 / 612.14` (`2.875`) | **`676.55 / 616.80`** (**`3.837`**) | **`+25.13%` (`ov`)** | **`+2.52%` (`ov`)** |
| **8 MP 20 ms Min Free (`MiB`)** | `671.0` | `749.0` | `699.0` | `+28.0 MiB` | `-50.0 MiB` |

- **`40/40/20` Composite vs `MTP`:** `+18.65% comp_tps`, `+5.71% comp_hw`, **`+24.93% comp_ab`**.
- **`40/40/20` Composite vs `DFlash2`:** **`+2.71% comp_ab`** (`comp_tps -7.29%`, `comp_hw -22.25%` due to PP stage-1 speculative forward latency).

---

## 3. Official Suite (`benchmarks/suite --all --effort high`, `DMTP`, `0` Invalid)

| Workload | Metric | Result | Notes |
|---|---|---:|---|
| **Decode Ladder `4K` / `131K` ON** | Median `tok/s` (`ITL ms`, `tok/ev`) | **`221.2`** (`19.84`, `4.34`) / **`224.7`** (`19.96`, `4.34`) | `3/3` valid per cell, TTFT `0.77s` / `17.30s` |
| **Decode Ladder `4K` / `131K` OFF** | Median `tok/s` (`ITL ms`, `tok/ev`) | **`129.1`** (`19.53`, `2.51`) / **`126.5`** (`19.87`, `2.48`) | `3/3` valid per cell, TTFT `0.80s` / `17.30s` |
| **Exact `262K` (`261,888` tok, `128` out)** | Median `tok/s` ON / OFF | **`216.3`** (`203.0–216.4`, `4.00 tok/ev`) / **`130.3`** (`124.9–147.0`, `2.51`) | Cold TTFT `36.0s` / `35.8s`, `3/3` valid each |
| **Cold Prefill `10K` / `100K` / `262K`** | `tok/s` (`TTFT s`) | **`6,442`** (`1.58s`) / **`7,561`** (`13.48s`) / **`7,280`** (`35.97s`) | `0` runtime JITs |
| **Needle Panel (`262K` & `131K`)** | Exact pass / valid | **`23/23 @ 262K`** (`100%`) + **`10/10 @ 131K`** (`100%`) | `0` invalid sends |
| **Multi-Turn Prefix Reuse (`32K` / `100K`)** | Cached ratio `t2` / `t3` | **`99.46% / 99.46%`** (`0.533s / 0.780s`) / **`99.86% / 99.87%`** (`0.671s / 0.861s`) | — |
| **`2× 262K` Concurrent (`DMTP` `3.10 GB`)** | Preemptions / `min_free` | `0` (`num_preemptions_total=0.0`) / `701.0 MiB` (`GPU 7/8`) | `7,291.9 tok/s` `262K` needle |

---

## 4. Exactness, Acceptance, `kl_ppl_gate` & KV-RAM Cache / Swarm Qualification

| Gate | Outcome | Key Measurements |
|---|---|---|
| **`kl_ppl_gate` (`moe-nonbitwise` vs `MTP`)** | **`PASS`** | `dPPL = -0.1037%`, `prefill_kl = 0.018962` (`top1 = 0.9878`), `decode_m1_kl = 0.004971` (`dec_exact = 2/3`: `4K` + `131K`), **`ar_kl = 0.000677` (`7/8` exact)**, **`hi_conf_flips = 0`** |
| **Greedy Exactness & Acceptance Depth** | **`PASS`** | `15/22` greedy bit-exact vs `MTP` (`4K` & `131K` exact; `7` deep-MoE BF16 near-ties); stochastic `T=0.6`/`T=1.0` `max_rep = 0.075`; Acceptance Combined **`5.938`** (`T=0.0`, GSM8K `5.682`, HumanEval `6.620`) / **`5.773`** (`T=0.6`) |
| **`--spec dmtp --kv-ram-cache 12g` (`VERIFY_RESTORE=1`)** | **`PASS`** | **`4/4` exact**, `tokens_hit = 64,960`, `census_restored_requests = 4.0`, `census_unit_lost = 0.0`, **`168/168` verify `equal=True` (`0` mismatches)**, `max_rep_4gram = 0.0`, `8 MP 899.0 MiB`, `0` JIT |
| **`--spec dmtp --swarm` (`SEQS=24`, `48g`)** | **`PASS`** | **`24/24` W1 (`47.42s`) + `4/4` filler + `24/24` W2 (`3.86s`, `333,824` cached)**, `tokens_hit = 264,064`, **`744/744` verify `equal=True` (`0` mismatches)**, `census_unit_lost = 0.0`, `8 MP 869.0 MiB`, `0` JIT |
| **`--spec dflash2 --kv-ram-cache 12g` (`VERIFY_RESTORE=1`)** | **`PASS`** | **`4/4` exact**, `tokens_hit = 21,568`, `census_unit_lost = 0.0`, **`52/52` verify `equal=True` (`0` mismatches)**, `max_rep_4gram = 0.0`, `8 MP 613.0 MiB`, `0` JIT |
| **`--spec dflash2 --swarm` (`SEQS=24`, `48g`)** | **`PASS`** | **`24/24` W1 (`47.46s`) + `4/4` filler + `24/24` W2 (`4.59s`, `336,704` cached)**, `tokens_hit = 252,608`, **`768/768` verify `equal=True` (`0` mismatches)**, `census_unit_lost = 0.0`, `8 MP 1,181.0 MiB`, `0` JIT |
