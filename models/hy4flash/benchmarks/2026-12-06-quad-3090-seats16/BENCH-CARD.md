# Hy4 Flash (`hy4flash-quad-3090-seats16`), 4 x RTX A5000 (`sm_86`, 16 Seats) — Community Bench Card, 2026-12-06

Cloud-hosted full-model community evaluation of **`hy4flash-quad-3090-seats16`** (`TP2 x PP2 + EP`, `DCP2`, partition `[21, 21]`, `max_num_seqs = 16`, CUDA-graph ladder to `64`, `serve.kv_cache_memory = 1400000000` / `1.40 GB`) on **4 x NVIDIA RTX A5000 24 GB (`sm_86`)** running unmodified Merlin `3.0.2.4` (`5f3bd84`, stock release wheel).

**Verdict:** **UNTESTED (VRAM Safety Floor Breach — `min_free = 417.0 MiB < 524 MiB`)** — all functional checks passed (`5/5` smoke, `c=1` `88–91 tok/s`, `c=16` `380.64 tok/s`, `2 x 260K` residency, `260K` needle), **however minimum free VRAM dipped to `417.0 MiB` on `GPU 0/1` (`433.0 MiB` on `GPU 2/3`)** below the `>= 524 MiB` release floor, and the host BIOS had `BAR1 = 256 MiB` (`merlin doctor` exited `3` due to `effective P2P: off`, though `tools/merlin/launch.py` ran raw CUDA P2P/IPC cleanly). Per project policy, `hy4flash-quad-3090-seats16` remains **`status: "untested"`** in [`tools/merlin/profiles/hy4flash.json`](../../../../tools/merlin/profiles/hy4flash.json).

---

## 1. Hardware, Driver, Engine & Checkpoint Provenance

| Parameter | Value |
|---|---|
| Host & CPU | Cloud container (`6.8.0-149-generic`), `1 x AMD EPYC 7742 64-Core Processor` (`64` cores / `128` threads, `1` NUMA node) |
| Host RAM & SHM | `503 GiB` total (`447 GiB` available; `342 GiB` container report), `/dev/shm 128000 MiB` |
| GPUs | `4 x NVIDIA RTX A5000` (`0x223110DE`, `sm_86`), `24,564 MiB` VRAM each, ECC `Disabled`, `230.00 W` cap |
| PCIe / BAR1 / P2P | `GPU0–GPU1 = PIX`, all other pairs `NODE`; `nvidia-smi topo -p2p r`: `All 12 pairs OK`; host BIOS `BAR1 = 256 MiB` (ReBAR off); `merlin doctor` reported `P2P: effective 'off'` (`exit 3`); direct `launch.py` enabled `FLASHINFER_PCIE_IPC`, `MERLIN_HY4_DCP_IPC` (`Hy4IpcLayout`), `MERLIN_LATENT_IPC`, `PYNCCL` on `dcp/pp/ep` |
| NVIDIA Driver / CUDA | `620.70.10` / CUDA `13.5` |
| Engine & Checkpoint | Merlin `3.0.2.4` (`5f3bd84`); `halt95/Hy4-flash-W4A16-Merlin` rev `45a685b169f418b0f8e22867fc631ab68d107610` (`157` files verified, FP8 Engram) |
| Profile / KV Pin | `hy4flash-quad-3090-seats16`, `serve.kv_cache_memory = 1400000000` (`1.40 GB`), `max_model_len = 262144`, `max_num_seqs = 16`, chunk `1024`, CUDA graphs `[1..64]`, DFly2 `K=3`, `MERLIN_HY4_ROPE_ON_THE_FLY=1`, cold layers `28,30,33` |
| Boot & Pool | Boot ready in **`266 s`**; logged `GPU KV cache size: 533,211 tokens, Maximum concurrency for 262,144 tokens per request: 2.03x` (`5,557` blocks, `0` runtime Triton loads across `4` armed workers) |

---

## 2. Functional Checks & Throughput (All Functional Gates Passed, Floor Breached)

- **Smoke (`5/5`):** `high`, `no_think`, non-stream tool, stream tool, and stream stop all passed.
- **`c=1` Decode Ladder (`128` output tokens, uncached, `0` preemptions):**

| Prompt class | Prompt tokens | Decode `tok/s` | `ms/tok` | `ms/step` | Median ITL (ms) | P95 ITL (ms) | `DFly2` accept len (tok/step) | Cold TTFT (s) | Prefill `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4K` | `4,107` | **88.21** | 11.337 | 31.300 | 31.460 | 33.374 | 2.7609 | 2.480 | 1,655.79 |
| `131K` | `131,069` | **89.06** | 11.228 | 29.708 | 31.495 | 33.169 | 2.6667 | 80.932 | 1,619.49 |
| `262K` | `261,854` | **90.79** | 11.015 | 29.764 | 32.441 | 33.634 | 2.7021 | 191.022 | 1,370.80 |

- **`16`-Way Concurrent Aggregate (`4,096` prompt tokens x `16`, `max_num_seqs = 16`, `all_http_200 = true`):**
  - Cold prefill makespan `33.626 s` (`1,955.15 tok/s`); aggregate decode **`380.64 tok/s`** (`378.99` overlap, mean `18.25 tok/s`, median step gap `107.849 ms`, `DFly2` mean accept `2.5965`, `preemptions_delta = 0`).
- **`2 x 260,000` Concurrent Residency (`259,997` + `259,999` tok):** Passed in `380.91 s` wall (`hits = [99.64%, 99.64%]`, `preemptions_delta = 0`).
- **Fresh Uncached `262K` Needle (`260,011` tok):** `HY4-MAXN-253K-9421` found in `189.126 s` TTFT (`1,374.8 tok/s`, `preemptions_delta = 0`).

---

## 3. `200 ms` `nvidia-smi` Free VRAM Floor — Failure Record (`< 524 MiB`)

Sampled across `910.96 s` (`3,071` samples; peak power `219.6 W`, peak temperature `80.3 °C`):

| GPU Index | Stage / Role | VRAM Total (MiB) | Peak Used (MiB) | Min Free (MiB) | Floor Result (`>= 524 MiB`) |
|---|---|---:|---:|---:|---|
| `0` | `PP0 TP0 DCP0` | 24,564 | 23,717 | **417.0** | **FAIL (`-107 MiB`)** |
| `1` | `PP0 TP1 DCP1` | 24,564 | 23,717 | **417.0** | **FAIL (`-107 MiB`)** |
| `2` | `PP1 TP0 DCP0` | 24,564 | 23,701 | **433.0** | **FAIL (`-91 MiB`)** |
| `3` | `PP1 TP1 DCP1` | 24,564 | 23,701 | **433.0** | **FAIL (`-91 MiB`)** |

**Diagnosis:** Lowering `kv_cache_memory` below `~1.38 GB` drops the pool below `524,288` tokens (`2 x 262K`), while `1.40 GB` + CUDA-graph ladder to `64` + `max_num_seqs=16` buffers + IPC peer buffers left `417–433 MiB` free on `24,564 MiB` RTX A5000 (`12 MiB` smaller total VRAM than `24,576 MiB` RTX 3090). Until re-tested on `4 x RTX 3090` with `BAR1 >= 1 GiB` and ReBAR on (or with a revised graph/pin budget), `hy4flash-quad-3090-seats16` remains **`untested`**.
