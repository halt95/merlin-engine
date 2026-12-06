# Hy4 Flash (`hy4flash-8x48g-tp4pp2-sm89`), 8 x L40S (`sm_89`, ECC On, 46,068 MiB) — Community Bench Card, 2026-12-06

Cloud-hosted full-model validation of **`hy4flash-8x48g-tp4pp2-sm89`** (`TP4 x PP2 + EP`, `DCP2`, partition `[21, 21]`, chunk `4096`, `max_model_len = 1048576`) on **8 x NVIDIA L40S (`sm_89`, ECC Enabled, `46,068 MiB` total / `45,461 MiB` usable)** running unmodified Merlin `3.0.2.4` (`5f3bd84`, stock release wheel).

**Key Findings & Verdict (`testing`, `match.testing_gpu_names = ["L40S$"]`, `serve.kv_cache_memory = 28000000000`):**
1. **Shipped `31.4 GB` Estimate Breached Floor on ECC-On L40S (`460.0 MiB < 524 MiB`):** At `31,400,000,000 B` (`12,053,209` tokens / `11.49x 1M`), functional checks passed, **but `PP1` GPUs `4–7` dipped to `460.0 MiB` free VRAM (`45,001 / 46,068 MiB` used)** under ECC overhead.
2. **Verified ECC-On Pin (`28,000,000,000 B` / `28.0 GB`):** Lowering the KV pin to `28.0 GB` yields **`10,748,097` KV tokens (`10.25x 1M`, `111,153` blocks)** while clearing all 6 checklist gates with **`3,702.0 MiB` minimum free** on `PP1` (`4,370.0 MiB` on `PP0`), `0` preemptions, and `0` runtime Triton loads. Untested sibling cards (`RTX 4090 48 GB`, `RTX 6000 Ada`) remain downgraded to `untested` by preflight (`testing_gpu_names: ["L40S$"]`).

---

## 1. Hardware, Driver, Engine & Checkpoint Provenance

| Parameter | Value |
|---|---|
| Host & CPU | Cloud container (`5.15.0-186-generic`), `2 x Intel Xeon Platinum 8558` (`96` physical cores / `192` threads, `4` NUMA nodes) |
| Host RAM & SHM | `2.0 TiB` total (`1.9 TiB` available), `/dev/shm 1,031,168 MiB` |
| GPUs | `8 x NVIDIA L40S` (`0x26B910DE`, `sm_89`), `46,068 MiB` VRAM each, **ECC `Enabled`**, `350.00 W` cap |
| PCIe / BAR1 / P2P | `GPUs 0–3` on NUMA 0 (`PIX/PXB`), `GPUs 4–7` on NUMA 2 (`PIX/PXB`), cross-socket `SYS`; `BAR1 = 65,536 MiB`; `nvidia-smi topo -p2p r`: `All OK`; `PYNCCL` on all groups, `--disable-custom-all-reduce` |
| NVIDIA Driver / CUDA | `595.91.07` / CUDA `13.2` |
| Engine & Checkpoint | Merlin `3.0.2.4` (`5f3bd84`, release wheel); `halt95/Hy4-flash-W4A16-Merlin` rev `45a685b169f418b0f8e22867fc631ab68d107610` (`157` files verified, FP8 Engram) |
| Profile / KV Pin | `hy4flash-8x48g-tp4pp2-sm89`, `serve.kv_cache_memory = 28000000000` (`28.0 GB`, updated from `31.4 GB`), `max_model_len = 1048576`, `max_num_seqs = 8`, chunk `4096`, DFly2 `K=3` |
| Pre-flight / Doctor | `merlin doctor --model hy4flash --profile hy4flash-8x48g-tp4pp2-sm89 --gpus 0,1,2,3,4,5,6,7` exited `0` (prior to promotion: `STATUS UNTESTED`, `BAR1 65536 MiB`, `P2P: effective 'on'`) |
| Boot & Pool (`28.0 GB`) | Boot ready in **`121 s`** (`286 s` cold-compile on first `31.4 GB` boot); logged `GPU KV cache size: 10,748,097 tokens, Maximum concurrency for 1,048,576 tokens per request: 10.25x` (`111,153` blocks, `0` runtime Triton loads across `8` armed workers) |

---

## 2. Single-Stream Decode & Prefill Ladder (`c=1`, Uncached, Verified `28.0 GB` Pin)

Client-timed SSE (`128` output tokens per send, `cached_tokens = 0`, `preemptions_delta = 0`; `5/5` text/tool/streaming smoke passed):

| Prompt class | Prompt tokens | Decode `tok/s` | `ms/tok` | `ms/step` | Median ITL (ms) | P95 ITL (ms) | `DFly2` accept len (tok/step) | Cold TTFT (s) | Prefill `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4K` | `4,098` | **78.83** | 12.685 | 30.981 | 31.442 | 32.129 | 2.5000 | 1.416 | 2,894.35 |
| `131K` | `131,069` | **86.75** | 11.527 | 28.152 | 30.130 | 30.661 | 2.4423 | 25.215 | 5,198.14 |
| `262K` | `262,142` | **92.32** | 10.832 | 27.512 | 30.538 | 31.210 | 2.5400 | 58.241 | 4,501.03 |

---

## 3. `8`-Way Concurrent Aggregate, `3 x 260K` Residency & True `1M` Needle (`28.0 GB`)

- **8-Way Concurrent (`16,384` prompt tokens x `8`, `max_num_seqs = 8`, `all_http_200 = true`):**
  - Cold prefill makespan: `21.696 s` (**`6,059.14 tok/s`** aggregate cold prefill)
  - Aggregate decode: **`332.10 tok/s`** (`329.97` pure overlap, mean per-request `41.79 tok/s`, median step gap `60.353 ms`, `DFly2` mean accept `2.5184`, `preemptions_delta = 0`; at `31.4 GB`, agg read `340.80 tok/s`)
- **`3 x 260,000` Concurrent KV Residency (`259,997`, `259,999`, `260,005` tok):**
  - Simultaneous cold completions: `3/3` exact salted needles in **`169.96 s`** wall (`preemptions_delta = 0`)
  - Immediate prefix-cached re-sends: **`99.64%`** cache hit across all `3` streams (`0` preemptions)
- **Fresh Uncached True `1M` Needle (`1,046,003` prompt tokens, `cached_tokens = 0`):**
  - Exact needle `HY4-MAXN-1021K-9421` recovered (`finish_reason="stop"`) in **`439.109 s` TTFT** (`2,382.1 tok/s`, `preemptions_delta = 0`)

---

## 4. `200 ms` `nvidia-smi` Free VRAM Floor — `31.4 GB` Breach vs `28.0 GB` Promoted Pin

| Pin | Samples | Wall (s) | PP0 (`GPUs 0–3`) Peak Used / Min Free | PP1 (`GPUs 4–7`) Peak Used / Min Free | Floor Verdict (`>= 524 MiB`) |
|---|---:|---:|---|---|---|
| Shipped `31.4 GB` (`31,400,000,000 B`) | `1,953` | `752.61` | `44,333` / `1,128.0 MiB` | `45,001` / **`460.0 MiB`** | **FAIL (`-64 MiB` below floor)** |
| **Promoted `28.0 GB` (`28,000,000,000 B`)** | `1,961` | `754.03` | `41,091` / `4,370.0 MiB` | `41,759` / **`3,702.0 MiB`** | **PASS (`+3,178 MiB` margin)** |

Per-GPU telemetry at `28.0 GB` (`46,068 MiB` total): `GPUs 0–3` `291.8–304.0 W` avg (`382.7 W` max), `77–81 °C`, `2,490–2,505 MHz` median SM; `GPUs 4–7` `300.9–306.2 W` avg (`393.7 W` max), `76–79 °C`, `2,490–2,505 MHz` median SM.

---

## 5. Coverage Ledger

| Check | Status |
|---|---|
| `merlin doctor`, boot (`121 s`), KV pool (`10,748,097` tok / `10.25x 1M`), `0` runtime Triton loads | Measured (`2026-12-06`, `8 x L40S ECC-on`) |
| `5/5` text/tool/streaming smoke + `c=1` `4K` / `131K` / `262K` + `8`-way agg (`332.1 tok/s`) | Measured (`2026-12-06`) |
| `3 x 260K` residency (`99.64%`) + fresh `1,046,003`-tok `1M` needle + VRAM floor (`3,702 MiB`) | Measured (`2026-12-06`, `0` preemptions) |
| `RTX 4090 48 GB` / `RTX 6000 Ada` silicon (`testing_gpu_names` gate) | Not yet run (`preflight` downgrades to `untested` on non-`L40S$` cards) |
| Image / multimodal benchmarks (`benchmarks/suite/run.py`) | Not applicable (`Hy4 Flash` serves text only) |
