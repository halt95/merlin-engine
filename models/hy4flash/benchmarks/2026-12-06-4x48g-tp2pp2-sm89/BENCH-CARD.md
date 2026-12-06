# Hy4 Flash (`hy4flash-4x48g-tp2pp2-sm89`), 4 x L40S (`sm_89`, ECC On, 46,068 MiB) — Community Bench Card, 2026-12-06

Cloud-hosted full-model validation of **`hy4flash-4x48g-tp2pp2-sm89`** (`TP2 x PP2 + EP`, `DCP2`, partition `[21, 21]`, chunk `4096`, `max_model_len = 1048576`) on **4 x NVIDIA L40S (`sm_89`, ECC Enabled, `46,068 MiB` total / `45,461 MiB` usable)** running unmodified Merlin `3.0.2.4` (`5f3bd84`, stock release wheel).

**Key Findings & Verdict (`testing`, `match.testing_gpu_names = ["L40S$"]`, `serve.kv_cache_memory = 18000000000`):**
1. **Shipped `20.3 GB` Estimate Breached Floor on ECC-On L40S (`128.0 MiB < 524 MiB`):** At `20,300,000,000 B` (`7,792,377` tokens / `7.43x 1M`), functional checks passed, **but `PP1` GPUs `2–3` dropped to `128.0 MiB` free VRAM (`45,333 / 46,068 MiB` used)** under ECC overhead — only `128 MiB` above hard OOM.
2. **Verified ECC-On Pin (`18,000,000,000 B` / `18.0 GB`):** Lowering the KV pin to `18.0 GB` yields **`6,909,442` KV tokens (`6.59x 1M`, `71,455` blocks)** while clearing the VRAM safety floor with **`2,322.0 MiB` free** on `PP1` (`3,682.0 MiB` on `PP0`) across all 6 checklist gates with `0` preemptions and `0` runtime Triton loads. Untested sibling cards (`RTX 4090 48 GB`, `RTX 6000 Ada`) remain downgraded to `untested` by preflight (`testing_gpu_names: ["L40S$"]`).

---

## 1. Hardware, Driver, Engine & Checkpoint Provenance

| Parameter | Value |
|---|---|
| Host & CPU | Cloud container (`5.15.0-186-generic`), `2 x Intel Xeon Platinum 8558` (`96` physical cores / `192` threads, `4` NUMA nodes) |
| Host RAM & SHM | `2.0 TiB` total (`1.9 TiB` available), `/dev/shm 1,031,168 MiB` |
| GPUs | `4 x NVIDIA L40S` (`0x26B910DE`, `sm_89`, GPUs `0–3` on NUMA 0), `46,068 MiB` VRAM, **ECC `Enabled`**, `350.00 W` cap |
| PCIe / BAR1 / P2P | `GPU2–GPU3 = PIX`, others `PXB` on NUMA 0; `BAR1 = 65,536 MiB`; `nvidia-smi topo -p2p r`: `All OK`; `PYNCCL` on all groups, `--disable-custom-all-reduce` |
| NVIDIA Driver / CUDA | `595.91.07` / CUDA `13.2` |
| Engine & Checkpoint | Merlin `3.0.2.4` (`5f3bd84`, release wheel); `halt95/Hy4-flash-W4A16-Merlin` rev `45a685b169f418b0f8e22867fc631ab68d107610` (`157` files verified, FP8 Engram) |
| Profile / KV Pin | `hy4flash-4x48g-tp2pp2-sm89`, `serve.kv_cache_memory = 18000000000` (`18.0 GB`, updated from `20.3 GB`), `max_model_len = 1048576`, `max_num_seqs = 8`, chunk `4096`, DFly2 `K=3` |
| Pre-flight / Doctor | `merlin doctor --model hy4flash --profile hy4flash-4x48g-tp2pp2-sm89 --gpus 0,1,2,3` exited `0` (prior to promotion: `STATUS UNTESTED`, `BAR1 65536 MiB`, `P2P: effective 'on'`, `PASS`) |
| Boot & Pool (`18.0 GB`) | Boot ready in **`120 s`** (`115 s` at `20.3 GB`); logged `GPU KV cache size: 6,909,442 tokens, Maximum concurrency for 1,048,576 tokens per request: 6.59x` (`71,455` blocks, `0` runtime Triton loads across `4` armed workers) |

---

## 2. Single-Stream Decode & Prefill Ladder (`c=1`, Uncached, Verified `18.0 GB` Pin)

Client-timed SSE (`128` output tokens per send, `cached_tokens = 0`, `preemptions_delta = 0`; `5/5` text/tool/streaming smoke passed):

| Prompt class | Prompt tokens | Decode `tok/s` | `ms/tok` | `ms/step` | Median ITL (ms) | P95 ITL (ms) | `DFly2` accept len (tok/step) | Cold TTFT (s) | Prefill `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4K` | `4,098` | **83.44** | 11.984 | 30.440 | 30.514 | 31.181 | 2.5400 | 1.535 | 2,670.31 |
| `131K` | `131,069` | **75.95** | 13.166 | 28.829 | 30.831 | 31.757 | 2.2069 | 29.978 | 4,372.16 |
| `262K` | `262,142` | **67.84** | 14.741 | 28.802 | 31.355 | 32.057 | 1.9692 | 67.737 | 3,870.00 |

*(Note: at the unsafe `20.3 GB` pin, `c=1` read `87.36 / 89.89 / 90.15 tok/s` with `2.7083 / 2.6667 / 2.54` draft accept, indicating run-to-run prompt variance in single-sample `128`-token draws.)*

---

## 3. `8`-Way Concurrent Aggregate, `3 x 260K` Residency & True `1M` Needle (`18.0 GB`)

- **8-Way Concurrent (`16,384` prompt tokens x `8`, `max_num_seqs = 8`, `all_http_200 = true`):**
  - Cold prefill makespan: `26.735 s` (**`4,915.43 tok/s`** aggregate cold prefill)
  - Aggregate decode: **`310.90 tok/s`** (`313.34` pure overlap, mean per-request `38.61 tok/s`, median step gap `63.440 ms`, `DFly2` mean accept `2.4915`, `preemptions_delta = 0`)
- **`3 x 260,000` Concurrent KV Residency (`259,999`, `259,999`, `260,005` tok):**
  - Simultaneous cold completions: `3/3` exact salted needles in **`198.34 s`** wall (`preemptions_delta = 0`)
  - Immediate prefix-cached re-sends: **`99.64%`** cache hit across all `3` streams (`0` preemptions)
- **Fresh Uncached True `1M` Needle (`1,046,003` prompt tokens, `cached_tokens = 0`):**
  - Exact needle `HY4-MAXN-1021K-9421` recovered (`finish_reason="stop"`) in **`478.096 s` TTFT** (`2,187.9 tok/s`, `preemptions_delta = 0`)

---

## 4. `200 ms` `nvidia-smi` Free VRAM Floor — `20.3 GB` Breach vs `18.0 GB` Promoted Pin

| Pin | Samples | Wall (s) | PP0 (`GPU 0/1`) Peak Used / Min Free | PP1 (`GPU 2/3`) Peak Used / Min Free | Floor Verdict (`>= 524 MiB`) |
|---|---:|---:|---|---|---|
| Shipped `20.3 GB` (`20,300,000,000 B`) | `2,312` | `840.96` | `43,973` / `1,488.0 MiB` | `45,333` / **`128.0 MiB`** | **FAIL (`-396 MiB` below floor)** |
| **Promoted `18.0 GB` (`18,000,000,000 B`)** | `2,314` | `840.48` | `41,779` / `3,682.0 MiB` | `43,139` / **`2,322.0 MiB`** | **PASS (`+1,798 MiB` margin)** |

Per-GPU telemetry at `18.0 GB` (`46,068 MiB` total): `GPU 0–1` `323.0 / 322.6 W` avg (`365.1 W` max), `78–81 °C`, `2,445–2,460 MHz` median SM; `GPU 2–3` `315.0 / 316.4 W` avg (`360.4 W` max), `77–78 °C`, `2,460–2,475 MHz` median SM.

---

## 5. Coverage Ledger

| Check | Status |
|---|---|
| `merlin doctor`, boot (`120 s`), KV pool (`6,909,442` tok / `6.59x 1M`), `0` runtime Triton loads | Measured (`2026-12-06`, `4 x L40S ECC-on`) |
| `5/5` text/tool/streaming smoke + `c=1` `4K` / `131K` / `262K` + `8`-way agg (`310.9 tok/s`) | Measured (`2026-12-06`) |
| `3 x 260K` residency (`99.64%`) + fresh `1,046,003`-tok `1M` needle + VRAM floor (`2,322 MiB`) | Measured (`2026-12-06`, `0` preemptions) |
| `RTX 4090 48 GB` / `RTX 6000 Ada` silicon (`testing_gpu_names` gate) | Not yet run (`preflight` downgrades to `untested` on non-`L40S$` cards) |
| Image / multimodal benchmarks (`benchmarks/suite/run.py`) | Not applicable (`Hy4 Flash` serves text only) |
