# Hy4 Flash (`hy4flash-quad-3090-1m`), 4 x RTX A5000 (`sm_86`, 1M Opt-In) — Community Bench Card, 2026-12-06

Cloud-hosted full-model validation of the opt-in 1M profile **`hy4flash-quad-3090-1m`** (`TP2 x PP2 + EP`, `DCP2`, partition `[21, 21]`, two-pool IndexPool `MERLIN_HY4_INDEXPAGE=1`, cold experts on both stages `12,16,22,28,29,30,33` at `hot_frac=0.375`, `serve.kv_cache_memory = 2230000000` / `2.23 GB`) on **4 x NVIDIA RTX A5000 24 GB (`sm_86`)** running unmodified Merlin `3.0.2.4` (`5f3bd84`, stock release wheel).

**Key Findings & Verdict (`testing`, `match.testing_gpu_names = ["RTX A5000$"]`):**
1. **Shipped `3.0.2.4` (`MERLIN_HY4_ROPE_ON_THE_FLY` unset):** All functional tests including the `1,046,003`-token needle passed, **however minimum free VRAM breached the `>= 524 MiB` floor at `463.0 MiB`** (`GPU 0/1`) because the static `1,048,576`-position RoPE cache allocates `256 MiB` per card (as anticipated in `hy4flash.json` notes).
2. **Verified Configuration (`MERLIN_HY4_ROPE_ON_THE_FLY=1` added to profile `env`):** Enabling on-the-fly RoPE reclaimed `~256 MiB` per card, lifting the minimum free VRAM floor to **`719.0 MiB`** (`GPU 0/1`, `811.0 MiB` on `GPU 2/3` across `8,124` samples) while passing all 6 checklist gates with `0` preemptions and `0` runtime Triton loads.
3. **BAR1 / `merlin doctor` Disclosure:** The cloud rental host had Resizable BAR disabled (`BAR1 = 256 MiB < 1 GiB`), so `merlin doctor` exited `3` (`effective P2P: off`, refusing P2P-on profiles to prevent NCCL P2P hangs on 256 MiB BAR1 hosts). Launching directly via `tools/merlin/launch.py` exercised raw CUDA P2P (`nvidia-smi topo -p2p r`: `All 12 pairs OK`), `FLASHINFER_PCIE_IPC`, `MERLIN_HY4_DCP_IPC` (`Hy4IpcLayout`), and `MERLIN_LATENT_IPC` stably across both ~41-minute runs (`> 80` min total, zero hangs); **hosts running `merlin doctor` / `merlin serve` require `BAR1 >= 1 GiB` (ReBAR enabled).**

---

## 1. Hardware, Driver, Engine & Checkpoint Provenance

| Parameter | Value |
|---|---|
| Host & CPU | Cloud container (`6.8.0-149-generic`), `1 x AMD EPYC 7742 64-Core Processor` (`64` cores / `128` threads, `1` NUMA node) |
| Host RAM & SHM | `503 GiB` total (`447 GiB` available; `342 GiB` container report), `/dev/shm 128000 MiB` |
| GPUs | `4 x NVIDIA RTX A5000` (`0x223110DE`, `sm_86`), `24,564 MiB` VRAM each, ECC `Disabled`, `230.00 W` cap |
| PCIe / BAR1 / P2P | `GPU0–GPU1 = PIX`, all other pairs `NODE`; `nvidia-smi topo -p2p r`: `All 12 pairs OK`; host BIOS `BAR1 = 256 MiB` (`merlin doctor` exited `3`); `launch.py` used `FLASHINFER_PCIE_IPC`, `MERLIN_HY4_DCP_IPC`, `MERLIN_LATENT_IPC`, `PYNCCL` on `dcp/pp/ep` |
| NVIDIA Driver / CUDA | `620.70.10` / CUDA `13.5` |
| Engine & Checkpoint | Merlin `3.0.2.4` (`5f3bd84`, release wheel); `halt95/Hy4-flash-W4A16-Merlin` rev `45a685b169f418b0f8e22867fc631ab68d107610` (`157` files verified, FP8 Engram) |
| Profile / KV Pin | `hy4flash-quad-3090-1m`, `serve.kv_cache_memory = 2230000000` (`2.23 GB`), `max_model_len = 1048576`, `max_num_seqs = 8`, chunk `1024`, DFly2 `K=3`, `MERLIN_HY4_INDEXPAGE=1`, `MERLIN_HY4_PREFILL_WORKSPACE=1`, `MERLIN_HY4_ROPE_ON_THE_FLY=1` |
| Boot & Pool (`ROPE_ON_THE_FLY=1`) | Boot ready in **`121 s`** (`141 s` shipped); logged `GPU KV cache size: 1,057,477 tokens, Maximum concurrency for 1,048,576 tokens per request: 1.01x` (`8,436` main + `2,067` IndexPool blocks; `0` runtime Triton loads across `4` armed workers) |

---

## 2. Single-Stream Decode & Prefill (`c=1`, Uncached, `MERLIN_HY4_ROPE_ON_THE_FLY=1`)

Client-timed SSE (`128` output tokens per send, `cached_tokens = 0`, `preemptions_delta = 0`; `5/5` text/tool/streaming smoke passed):

| Prompt class | Prompt tokens | Decode `tok/s` | `ms/tok` | `ms/step` | Median ITL (ms) | P95 ITL (ms) | `DFly2` accept len (tok/step) | Cold TTFT (s) | Prefill `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4K` | `4,098` | **74.63** | 13.399 | 36.993 | 36.665 | 41.360 | 2.7826 | 2.782 | 1,472.92 |
| `131K` | `131,067` | **79.33** | 12.605 | 32.669 | 34.295 | 36.562 | 2.6122 | 86.625 | 1,513.04 |
| `262K` | `262,139` | **81.78** | 12.228 | 32.354 | 34.958 | 37.520 | 2.6875 | 202.226 | 1,296.27 |

*(Shipped baseline without `MERLIN_HY4_ROPE_ON_THE_FLY=1` measured `74.13 / 78.50 / 69.98 tok/s` at `4K / 131K / 262K`.)*

---

## 3. `8`-Way Concurrent Aggregate, `3 x 260K` Residency & True `1M` Needle (`0` Preemptions)

- **8-Way Concurrent (`16,384` prompt tokens x `8`, `max_num_seqs = 8`, `all_http_200 = true`):**
  - Cold prefill makespan: `75.346 s` (`1,744.78 tok/s`)
  - Aggregate decode: **`220.85 tok/s`** (`222.29` pure overlap, mean per-request `24.21 tok/s`, median step gap `88.233 ms`, `DFly2` mean accept `2.4830`, `preemptions_delta = 0`)
- **`3 x 260,000` Concurrent KV Residency (`259,997` tok x `3`):**
  - Simultaneous cold completions: `3/3` exact salted needles recovered in **`604.48 s`** wall (`preemptions_delta = 0`)
  - Immediate prefix-cached re-sends: **`99.64%`** cache hit across all `3` streams (`0` preemptions)
- **Fresh Uncached True `1M` Needle (`1,046,012` prompt tokens, `cached_tokens = 0`):**
  - Exact needle `HY4-MAXN-1021K-9421` recovered (`finish_reason="stop"`) in **`1,438.24 s` TTFT** (`727.3 tok/s`, `preemptions_delta = 0`; shipped control recovered `1,046,003` tok in `1,437.59 s`)

---

## 4. `200 ms` `nvidia-smi` Free VRAM Floor — Shipped Breach vs `ROPE_ON_THE_FLY=1` Fix

| Configuration | Samples | Wall (s) | GPU 0/1 Peak Used / Min Free (MiB) | GPU 2/3 Peak Used / Min Free (MiB) | Floor Verdict (`>= 524 MiB`) |
|---|---:|---:|---|---|---|
| Shipped (`ROPE_ON_THE_FLY` off) | `8,126` | `2,455.57` | `23,671` / **`463.0`** | `23,575` / `559.0` | **FAIL (`-61 MiB` on `PP0`)** |
| **Promoted (`MERLIN_HY4_ROPE_ON_THE_FLY=1`)** | `8,124` | `2,451.83` | `23,415` / **`719.0`** | `23,323` / `811.0` | **PASS (`+195 MiB` margin)** |

Peak board power with `ROPE_ON_THE_FLY=1`: `226.3 W`, peak temperature `81.3 °C`.

---

## 5. Coverage Ledger

| Check | Status |
|---|---|
| `merlin doctor` (`BAR1 = 256 MiB` -> `exit 3`), `launch.py` boot (`121 s`), KV pool (`1,057,477` tok), `0` runtime Triton loads | Measured (`2026-12-06`, `4 x RTX A5000`) |
| `5/5` text/thinking/tool/streaming smoke + `c=1` `4K` / `131K` / `262K` decode | Measured (`2026-12-06`) |
| `8`-way agg (`16K`) + `3 x 260K` residency (`99.64%`) + fresh `1,046,012`-tok `1M` needle | Measured (`2026-12-06`, `0` preemptions) |
| `200 ms` VRAM safety floor with `MERLIN_HY4_ROPE_ON_THE_FLY=1` (`719.0 MiB >= 524 MiB`) | Measured (`2026-12-06`, `8,124` samples) |
| `RTX 3090` / `RTX 3090 Ti` & `BAR1 >= 1 GiB` `merlin serve` end-to-end | Not yet run (`testing_gpu_names` restricts to `RTX A5000$`) |
| Image / multimodal benchmarks (`benchmarks/suite/run.py`) | Not applicable (`Hy4 Flash` serves text only) |
