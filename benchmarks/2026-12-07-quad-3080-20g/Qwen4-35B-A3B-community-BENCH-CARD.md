# Community report (not measured by the maintainers): Qwen4-35B-A3B on 4 × RTX 3080 20 GB (2026-12-07)

**Merlin version tested: 3.0.2.5 (vLLM 0.33.0).** The figures predate 3.0.3.0 and 3.0.3.1.

> **Provenance.** Community report from [brandon-nuttall](https://github.com/brandon-nuttall). The maintainers did not measure these figures and have not run this row on a 20 GB card, so the row stays **untested / community-validated** in the registry. The figures below are the contributor's, taken on Merlin 3.0.2.5 on their own hardware (225 W cap), and are quoted as reported. The registry pins differ: this row's DFlash2 pin is the maintainers' whole-block 11,878,268,928 B (944 blocks; the 906 blocks below were the contributor's 3.0.2.5 pin), see `tools/merlin/profiles/flash-next.json`.
>
> **Profile row:** `fn-qwen4-35b-quad-20g-sm86` (registry status `untested`).
> **Engine & Pack:** Merlin `3.0.2.5` (`merlin-v3.0.2.5`, `vllm 0.33.0`, wheel `vllm-0.33.0+merlin3.0.2.5.ed77c70e36`), target `Qwen4-35B-A3B` (`Qwen4ExpForConditionalGeneration`, FP8 `qsa_kv_scales.json` KV cache, INT4 routed experts, BF16 GDN / attention / shared expert / `lm_head` / MTP, embeddings & PLE in host RAM), shipped BF16 drafter `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`).
> **Status classification:** All `benchmarks/suite` (`--all --effort high`), `qwen4_acceptance` (4/4), `speed_bench`, `draft_accept_ab`, and 2-layer `kl_ppl_gate` parity runs passed with zero prefill/decode/spec runtime Triton JIT compiles and zero `Using default MoE config` warnings. The registry row stays untested.

---

## 1. Host & 6-Point Qualification Checklist (`docs/merlin/hardware-matrix.md`)

| Check Item | Measured / Observed Value |
|---|---|
| **GPUs** | `4 × NVIDIA GeForce RTX 3080` (20 GB modded GA102, `20,480 MiB` per card, PCI `10de:2206`, vBIOS `94.02.27.00.14`, `225.00 W` cap) |
| **Host Platform** | Bare-metal `AMD EPYC 7282` (16C / 32T), `123 GiB` host RAM, kernel `7.0.0-43-generic`, `/dev/shm` `63,090 MiB` |
| **Driver & CUDA Stack** | NVIDIA driver `615.71.09`, PyTorch `2.14.0+cu130`, CUDA `13.0` |
| **`merlin doctor` unlock & P2P** | `P2P: driver view 'on', effective 'on'`; `GPU unlock: off (gpu_unlock loaded)` |
| **`nvidia-smi topo -p2p r`** | `OK` across all 6 GPU pairs (`0-1`, `0-2`, `0-3`, `1-2`, `1-3`, `2-3`) |
| **PCIe Link, Topology & BAR1** | PCIe `Gen4 x16` per GPU (`GPU0–GPU1 PHB`, `GPU2–GPU3 PHB`, cross-pair `NODE`, NUMA `0`); `BAR1 32,768 MiB` per GPU |
| **IOMMU** | `cmdline no explicit setting (kernel default unknown); visible groups 0` |
| **Row Config (Default DFlash2)** | `TP2 × PP2 + EP`, `partition: [21, 19]`, `SPEC=dflash2` (BF16 `K=7`), `chunk=4096`, `max_num_seqs=8`, `max_model_len=1,048,576`, `kv_cache_memory=11,405,146,624` B, `NCCL_BUFFSIZE=8388608`, `NCCL_MAX_NCHANNELS=8`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `MERLIN_SAMPLED_VERIFY_EXACT_MASK=1` |
| **KV Pool & Runtime Health** | Boot pool **`3,554,162` tokens** (`3.39 × 1M`, `906` blocks at `[11.25, 12.0] MiB/block`, `11 × 262K` resident fit); `READY=136s`, `0` default-MoE warnings, `0` prefill/decode/spec runtime Triton JITs |

---

## 2. Official `benchmarks/suite` Results (`--all --effort high`)

Run with zero overrides against the served DFlash2 configuration (`4K` chunk, `PP [21, 19]`, `max_num_seqs=8`, `0` invalid sends across the entire suite):

### 2.1 Single-Stream Decode Ladder

| Prompt Tokens | Thinking (`effort=high`) | Decode (`tok/s`) | ITL (`ms`) | Tokens / Event | Cold TTFT (`s`) | Valid Sends | Completion Tokens |
|---|---|---|---|---|---|---|---|
| `4,058` | on | **271.7** | `13.83` | `3.77` | `0.59` | `3/3` | `177–233` |
| `130,398` | on | **240.3** | `14.89` | `3.45` | `11.70` | `3/3` | `224–233` |
| `4,116` | off | **159.4** | `14.14` | `2.24` | `0.61` | `3/3` | `362–422` |
| `130,456` | off | **153.9** | `14.79` | `2.25` | `11.69` | `3/3` | `367–432` |

### 2.2 Exact 262K (`261,888` Prompt Tokens, `max_tokens=128`)

| Thinking | Decode Median (`tok/s`) | Range (`tok/s`) | ITL (`ms`) | Tokens / Event | Cold TTFT (`s`) | Exact Match | Prefix Hit Tokens (Sends 1/2/3) |
|---|---|---|---|---|---|---|---|
| on (`high`) | **234.2** | `231.0–261.3` | `15.21` | `3.37` | `24.7` | `yes` | `0 / 0 / 139,264` |
| off | **165.0** | `160.6–177.8` | `15.04` | `2.42` | `24.4` | `yes` | `0 / 0 / 139,264` |

### 2.3 Cold Prefill, TTFT & Needle Panel

- **Cold Prefill (`benchmarks/suite`):**
  - `10,169` tokens: **9,164 tok/s** (`1.11 s` TTFT)
  - `101,857` tokens: **11,216 tok/s** (`9.08 s` TTFT)
  - `261,888` tokens: **10,611 tok/s** (`24.68 s` TTFT)
- **TTFT Ladder (`3/3` valid, `thinking=on`):** `4,056` tokens `0.59 s` (`6,821 tok/s`), `130,396` tokens `11.75 s` (`11,094 tok/s`).
- **Needle Panel (55% depth, image included, thinking off, greedy, fresh salt):**
  - `131,072` depth (`130,653` prompt tokens): **`10/10`** exact (`72.2–100.0%` Wilson 95% CI, `0` invalid)
  - `262,144` depth (`258,606` prompt tokens): **`23/23`** exact (`85.7–100.0%` Wilson 95% CI, `0` invalid)

---

## 3. Acceptance Gate (`qwen4_acceptance.py` `4/4` PASS)

| Acceptance Sub-Gate | Measured Result | Threshold / Verdict |
|---|---|---|
| **7-Case API & Tool/Vision Smoke** | **`7/7` PASS** (`think_high`, `think_off_bool`, `think_off_effort`, non-stream tool `Berlin`, stream tool `Tokyo`, stream stop, OCR `Q-8842-XK`) | PASS |
| **`3 × 262K` Concurrent Resident Needles** | **`3/3` found** (`259,470` / `259,454` / `259,470` prompt tokens, wall `70.582 s`, peak KV `95.69%`, **`0` preemptions**) | PASS |
| **`1M` Native Context Needle** | **Found `OMEGA-1M-9147`** (`1,044,568` prompt tokens, TTFT **`131.133 s`**, **`7,965.7 tok/s`**, **`0` preemptions**) | PASS |
| **`8 MP` Image Headroom Floor** | Peak used `19,090 MiB` / **`1,017.0 MiB` free** (`GPU 0/1`), `1,401.0 MiB` free (`GPU 2/3`), answer `8472` (`3.479 s`) | PASS (`>= 524 MiB`) |

---

## 4. `speed_bench`, `draft_accept_ab`, MTP Comparison & Parity Gates

### 4.1 Stock `3.0.2.5` MTP Baseline vs Optimized BF16 DFlash2 Row (`speed_bench --mode full`)

- **Composite speedup (40/40/20 cold prefill / c=1 decode / multi-agent c=2..8):** **`+14.03%` token throughput**, **`+10.39%` hardware step speed**
- **Cold prefill (`T1`):** mean **`+16.54%`** (`100K`: `9,446.2 -> 11,900.4 tok/s`, **`+25.98%`**; `262K`: `8,633.6 -> 11,144.06 tok/s`, `22.29 s` TTFT)
- **Single-stream `T3` & `131K` sanity:** `c=1` `tok/s` mean **`+9.26%`** (`c=1` hardware step **`+0.15%`**); `T6` `8/8` coherent (`5/8` SHA-256 exact), `131K` needle `9.634 s` (vs `12.363 s` stock baseline), `8 MP` `3.338 s` (`1,061.0 MiB` min free across full `speed_bench`).
- **Multi-agent `T4`:** overall **`+17.55%`**, aggregate **`+8.39%`** (`c=8` `thinking=high` **`928.19 agg / 1,010.0 overlap tok/s`**, `12,752 tok/s` prefill).
- **Deterministic `draft_accept_ab` (`max_tokens=256`, 12 prompts `c=1`, 8 prompts `c=8`):**
  - `c=1`: **`260.42 tok/s`** net decode (`3.84 ms/tok`, **`13.07 ms/step`**, mean acceptance **`3.4327`**, `pos0=0.744`)
  - `c=8`: **`909.55 tok/s` pure overlap** / **`797.50 tok/s` aggregate** (`23.177 ms` median step gap, mean acceptance **`3.4696`**, `pos0=0.743`)

### 4.2 Shipped BF16 MTP Lane (`SPEC=mtp`, `kv_cache_memory=12,005,146,624` B) & `48g` Host KV Tier

- Boot pool: **`3,389,862` tokens** (`3.23 × 1M`, `848` blocks at `[12, 13.5] MiB/block`; `11 × 262K` / `21 × 131K` / `3 × 1M` by engine replay), `4/4` sanity (`4K 166.74`, `16K 167.46`, `c4 452.1/480.75 tok/s`), `8 MP` free floor **`615.0 MiB`** (`>= 524 MiB`) with `--kv-ram-cache 48g` (`mlock ok`, `910` blocks, `LimitMEMLOCK=infinity`), `0` post-ready runtime JITs.

### 4.3 `kl_ppl_gate` Mathematical Equivalence Verification

1. **Same-drafter parity (`SPEC=mtp`, `CHUNK=1024`, tested build vs stock `3.0.2.5` baseline):** **strict `7/7` PASS** — **`0.000000` KL**, `1.0000` top-1 match, and `0.00000%` delta PPL across all `2,400` prefill positions, `72/72` decode probes (`3/3` exact lengths), and **`8/8` SHA-256 exact** autoregressive generations (`0` flips).
2. **DFlash2 vs MTP baseline (DFlash2 run vs MTP baseline run):** delta PPL **`+0.01124%`** (`1.049642` vs `1.049524`), prefill mean KL `0.004418` (`0.9975` top-1 match across `2,400` positions), `3/8` exact AR matches, **`0` high-confidence flips `> 1.00`** (`decode`/`AR` tail differences expected from `CHUNK=4096` + `DFlash2` draft conditioning; apples-to-apples DFlash2 parity separately verified at `0.000000` prefill/AR KL on 2 cards).
