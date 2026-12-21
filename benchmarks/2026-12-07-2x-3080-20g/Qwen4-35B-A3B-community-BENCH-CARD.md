# Community report (not measured by the maintainers): Qwen4-35B-A3B on 2 × RTX 3080 20 GB (2026-12-07)

**Merlin version tested: 3.0.2.5 (vLLM 0.33.0).** The figures predate 3.0.3.0 and 3.0.3.1.

> **Provenance.** Community report from [brandon-nuttall](https://github.com/brandon-nuttall). The maintainers did not measure these figures and have not run this row on a 20 GB card, so the row stays **untested / community-validated** in the registry. The figures below are the contributor's, taken on Merlin 3.0.2.5 on their own hardware (225 W cap), and are quoted as reported. The registry pins differ: the DFlash2 pin is the maintainers' whole-block 5,402,787,840 B (229 blocks, chunk 4,096; the contributor ran 222 blocks at chunk 2,048), and the MTP pin is the contributor's measured 211 blocks rounded to whole bytes, 5,475,926,016 B, where the 3.0.3.0 engine replay reads 754,112 tokens (2 x 262K) against the 3.0.2.5 boot figure of 786,432.
>
> **Profile row:** `fn-qwen4-35b-2x20g-sm86` (registry status `untested`).
> **Engine & Pack:** Merlin `3.0.2.5` (`merlin-v3.0.2.5`, `vllm 0.33.0`, wheel `vllm-0.33.0+merlin3.0.2.5.ed77c70e36`), target `Qwen4-35B-A3B` (`Qwen4ExpForConditionalGeneration`, FP8 `qsa_kv_scales.json` KV cache, INT4 routed experts, BF16 GDN / attention / shared expert / `lm_head` / MTP, embeddings & PLE in host RAM), shipped BF16 drafter `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`).
> **Critical pin fix:** Stock `3.0.2.5` inherited an estimated `6,299,844,608 B` (`5.87 GiB`) KV pin that left only `63 MiB` free and failed the `8 MP` image test. Lowering the pins to `5,242,880,000 B` (default DFlash2 `K=7`) and `5,494,538,240 B` (MTP `K=3`) preserves the full `3 × 262K` resident pool (`3.03×` / `3.00×`) while raising the `8 MP` free-memory floor to **`949.0 MiB`** / **`867.0 MiB`** (`>= 524 MiB`).

---

## 1. Host & 6-Point Qualification Checklist (`docs/merlin/hardware-matrix.md`)

| Check Item | Measured / Observed Value |
|---|---|
| **GPUs** | `2 × NVIDIA GeForce RTX 3080` (`GPU0,GPU1`, 20 GB modded GA102, `20,480 MiB` per card, PCI `10de:2206`, vBIOS `94.02.27.00.14`, `225.00 W` cap) |
| **Host Platform** | Bare-metal `AMD EPYC 7282` (16C / 32T), `123 GiB` host RAM, kernel `7.0.0-43-generic`, `/dev/shm` `63,090 MiB` |
| **Driver & CUDA Stack** | NVIDIA driver `615.71.09`, PyTorch `2.14.0+cu130`, CUDA `13.0` |
| **`merlin doctor` unlock & P2P** | `P2P: driver view 'on', effective 'on'`; `GPU unlock: off (gpu_unlock loaded)` |
| **`nvidia-smi topo -p2p r`** | `OK` on `GPU0–GPU1` (`PHB` peer link active; `FlashInfer PCIe IPC` + `NCCL P2P` active) |
| **PCIe Link, Topology & BAR1** | PCIe `Gen4 x16` (`GPU0–GPU1 PHB`, NUMA `0`); `BAR1 32,768 MiB` per GPU |
| **IOMMU** | `cmdline no explicit setting (kernel default unknown); visible groups 0` |
| **Row Config (Default DFlash2)** | `TP2 + EP`, `SPEC=dflash2` (BF16 `K=7`), `chunk=2048`, `max_num_seqs=8`, `max_model_len=262,144`, `kv_cache_memory=5,242,880,000` B, `interconnect.default="on"`, `MERLIN_SAMPLED_VERIFY_EXACT_MASK=1` |
| **KV Pool & Runtime Health** | Boot pool **`793,614` tokens** (`3.03 × 262K`, `222` blocks at `22.5 MiB/block`); `READY=172s`, `0` default-MoE warnings, `0` prefill/decode/spec runtime Triton JITs |

---

## 2. Official `benchmarks/suite` Results (`--all --effort high`)

Run with zero overrides against the served DFlash2 configuration (`2048` chunk, `max_num_seqs=8`, `0` invalid sends across the entire suite):

### 2.1 Single-Stream Decode Ladder

| Prompt Tokens | Thinking (`effort=high`) | Decode (`tok/s`) | ITL (`ms`) | Tokens / Event | Cold TTFT (`s`) | Valid Sends | Completion Tokens |
|---|---|---|---|---|---|---|---|
| `4,058` | on | **264.0** | `14.27` | `3.71` | `0.67` | `3/3` | `256–256` |
| `130,398` | on | **233.2** | `14.60` | `3.30` | `22.63` | `3/3` | `137–236` |
| `4,116` | off | **150.7** | `14.13` | `2.12` | `0.68` | `3/3` | `398–463` |
| `130,456` | off | **151.6** | `14.54` | `2.19` | `22.57` | `3/3` | `300–425` |

### 2.2 Exact 262K (`261,888` Prompt Tokens, `max_tokens=128`)

| Thinking | Decode Median (`tok/s`) | Range (`tok/s`) | ITL (`ms`) | Tokens / Event | Cold TTFT (`s`) | Exact Match |
|---|---|---|---|---|---|---|
| on (`high`) | **261.8** | `247.8–270.4` | `14.75` | `3.66` | `48.4` | `yes` |
| off | **193.2** | `184.1–198.0` | `14.61` | `2.67` | `48.0` | `yes` |

### 2.3 Cold Prefill, TTFT & Needle Panel

- **Cold Prefill (`benchmarks/suite`):**
  - `10,169` tokens: **6,279 tok/s** (`1.62 s` TTFT)
  - `101,857` tokens: **5,864 tok/s** (`17.37 s` TTFT)
  - `261,888` tokens: **5,415 tok/s** (`48.37 s` TTFT)
- **TTFT Ladder (`3/3` valid, `thinking=on`):** `4,056` tokens `0.67 s` (`6,075 tok/s`), `130,396` tokens `22.62 s` (`5,765 tok/s`).
- **Needle Panel (55% depth, image included, thinking off, greedy, fresh salt):**
  - `131,072` depth (`130,653` prompt tokens): **`10/10`** exact (`72.2–100.0%` Wilson 95% CI, `0` invalid)
  - `262,144` depth (`258,606` prompt tokens): **`23/23`** exact (`85.7–100.0%` Wilson 95% CI, `0` invalid)

---

## 3. Acceptance Gate (`qwen4_acceptance.py` `3/3` PASS)

| Acceptance Sub-Gate | Measured Result | Threshold / Verdict |
|---|---|---|
| **7-Case API & Tool/Vision Smoke** | **`7/7` PASS** (`think_high`, `think_off_bool`, `think_off_effort`, non-stream tool `Berlin`, stream tool `Tokyo`, stream stop, OCR `Q-8842-XK`) | PASS |
| **`3 × 262K` Concurrent Resident Needles** | **`3/3` found** (`259,470` / `259,454` / `259,470` prompt tokens, wall `148.298 s`, peak KV `100.0%`, **`0` preemptions**) | PASS |
| **`8 MP` Image Headroom Floor** | Peak used `19,157 MiB` / **`949.0 MiB` free** (`GPU 0` and `GPU 1`), answer `8472` (`3.794 s`) | PASS (`>= 524 MiB`; stock failed at `63.0 MiB`) |

---

## 4. `speed_bench`, `draft_accept_ab`, MTP Comparison & 2-Layer `kl_ppl_gate` Proof

### 4.1 Stock `3.0.2.5` MTP vs Optimized BF16 DFlash2 Row (`speed_bench --mode full`)

- **Composite speedup (40/40/20 cold prefill / c=1 decode / multi-agent c=2..8):** **`+12.87%` token throughput**, **`+6.44%` hardware step speed**
- **Cold prefill (`T1`):** mean **`+13.68%`** (`100K`: `5,352.3 -> 6,052.8 tok/s`, **`+13.09%`**; `262K`: `4,853.5 -> 5,481.55 tok/s`, `45.325 s` TTFT)
- **Single-stream `T3` & `131K` sanity:** `c=1` `tok/s` mean **`+18.62%`** (`c=1` hardware step **`+2.54%`**); `T6` `8/8` coherent (`5/8` SHA-256 exact), `131K` needle `19.795 s` (vs `22.218 s` stock baseline), `8 MP` **`3.686 s` PASS (`1,157.0 MiB` min free)** vs stock failure.
- **Multi-agent `T4`:** overall **`+6.73%`**, aggregate **`+5.76%`** (`c=8` `thinking=high` **`914.35 agg / 975.35 overlap tok/s`**).
- **Deterministic `draft_accept_ab` (`max_tokens=256`, 12 prompts `c=1`, 8 prompts `c=8`):**
  - `c=1`: **`238.07 tok/s`** net decode (`4.20 ms/tok`, **`13.389 ms/step`**, mean acceptance **`3.2229`**, `pos0=0.700`)
  - `c=8`: **`864.18 tok/s` pure overlap** / **`775.48 tok/s` aggregate** (`24.975 ms` median step gap, mean acceptance **`3.3568`**, `pos0=0.745`)

### 4.2 Shipped BF16 MTP Lane (`SPEC=mtp`, `kv_cache_memory=5,494,538,240` B)

- Boot pool: **`786,432` tokens** (`3.00 × 262K`, `211` blocks at `24.75 MiB/block`; `3 × 262K` / `5 × 131K` by engine replay), `4/4` sanity (`4K 170.79`, `16K 166.57`, `c4 490.17/529.97 tok/s`), `8 MP` free floor **`867.0 MiB`** (`>= 524 MiB`), `0` post-ready runtime JITs.

### 4.3 Two-Layer `kl_ppl_gate` Apples-to-Apples Mathematical Proof

Comparing `DFlash2 K=7 + chunk 2048` directly against `MTP K=3 + chunk 1024` mixes drafter-path and chunk-size differences (`delta_ppl_pct=-0.0001%`, `1` near-tie `arith` step-0 flip at `margin=2.0`, `KL=0.6283`). Isolating both variables proves exact kernel and optimization parity:

1. **MTP parity (tested build vs stock `3.0.2.5` MTP baseline):** **`7/7` PASS (`moe-nonbitwise`)** — **`0.000000` prefill KL**, `1.0000` prefill top-1 (`2,400` positions), `0.000000%` delta PPL, **`0.000000` AR KL**, **`8/8` SHA-256 exact** AR generations, decode mean KL `0.006876`, `0` flips.
2. **DFlash2 parity (tested build with `DFlash2 K=7, chunk 2048` vs pure stock `3.0.2.5` [`fn-qwen4-35b-2x3090`, `CHUNK=2048, MAXLEN=262144`]):** **`7/7` PASS (`moe-nonbitwise`)** — **`0.000000` prefill KL**, `1.0000` prefill top-1 (`2,400` positions), `0.000000%` delta PPL, **`0.000000` AR KL**, **`8/8` SHA-256 exact** AR generations, `3/3` exact decode probe lengths (`72/72` probes, `1.0000` decode top-1, mean KL `0.006046`), `0` flips (while stock hit `9` runtime `_prepare_dflash_inputs_kernel` JITs vs **`0`** on the tested build).
