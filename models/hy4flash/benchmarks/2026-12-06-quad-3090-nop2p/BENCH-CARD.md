# Hy4 Flash (`hy4flash-quad-3090-nop2p`), 4 x RTX A5000 (`sm_86`, P2P Off) — Community Bench Card, 2026-12-06

Cloud-hosted full-model community validation of **`hy4flash-quad-3090-nop2p`** (`TP2 x PP2 + EP`, `DCP2`, partition `[21, 21]`, `NCCL_P2P_DISABLE=1`, CUDA IPC peer buffers disabled) on **4 x NVIDIA RTX A5000 24 GB (`sm_86`)** running unmodified Merlin `3.0.2.4` (`5f3bd84`, stock release wheel).

**Verdict:** **PASS (`testing`, `match.testing_gpu_names = ["RTX A5000$"]`)** — all 6 checklist gates passed with zero preemptions, zero runtime Triton kernel loads, and `681.0 MiB` minimum free VRAM (`>= 524 MiB` floor). Sibling `RTX 3090` / `RTX 3090 Ti` cards remain downgraded to `untested` by preflight until validated on 3090 hardware with P2P off.

> *Note on validation harness:* Official multimodal harness [`benchmarks/suite/run.py`](../../../../benchmarks/suite/run.py) embeds an image (`ocr_text.png`) on every send and sets `enable_thinking: False`. Because Hy4 Flash serves text only with `reasoning_effort`, validation uses full-model OpenAI-compatible SSE probes covering the 6-point checklist in [`docs/merlin/hardware-matrix.md`](../../../../docs/merlin/hardware-matrix.md).

---

## 1. Hardware, Driver, Engine & Checkpoint Provenance

| Parameter | Value |
|---|---|
| Host & CPU | Cloud container (`6.8.0-149-generic`), `1 x AMD EPYC 7742 64-Core Processor` (`64` cores / `128` threads, `1` NUMA node) |
| Host RAM & SHM | `503 GiB` total (`447 GiB` available; `342 GiB` container report), `/dev/shm 128000 MiB` |
| GPUs | `4 x NVIDIA RTX A5000` (`0x223110DE`, `sm_86`), `24,564 MiB` VRAM each, ECC `Disabled`, `230.00 W` cap |
| PCIe / BAR1 / P2P | `GPU0–GPU1 = PIX`, all other pairs `NODE`; `BAR1 = 256 MiB` (ReBAR off); P2P disabled via `NCCL_P2P_DISABLE=1` (`PYNCCL` on all groups; `--disable-custom-all-reduce`; `MERLIN_LATENT_IPC`, `MERLIN_HY4_DCP_IPC`, `MERLIN_HY4_DCP_IPC_INDEXER` omitted) |
| NVIDIA Driver / CUDA | `620.70.10` / CUDA `13.5` |
| Engine | Merlin `3.0.2.4` (`5f3bd84`, wheel sha256 `e33c7366d9725531d4e34c17923281b89eb9642a5d04c76d6413412bf50416b6`) |
| Checkpoint | `halt95/Hy4-flash-W4A16-Merlin`, revision `45a685b169f418b0f8e22867fc631ab68d107610` (`157` files verified via `merlin verify`), FP8 Engram tables |
| Profile / KV Pin | `hy4flash-quad-3090-nop2p`, `serve.kv_cache_memory = 1600000000` (`1.60 GB`), `max_model_len = 262144`, `max_num_seqs = 8`, chunk `1024`, DFly2 `K=3`, `MERLIN_HY4_ROPE_ON_THE_FLY=1`, cold layers `28,30,33` (`hot_frac=0.375`) |
| Pre-flight / Doctor | `merlin doctor --model hy4flash --profile hy4flash-quad-3090-nop2p --gpus 0,1,2,3` exited `0` (prior to promotion: `STATUS UNTESTED`, `P2P: effective 'off'`, `host RAM 342 GiB PASS`) |
| Boot & Pool | Boot ready in **`306 s`**; logged `GPU KV cache size: 609,398 tokens, Maximum concurrency for 262,144 tokens per request: 2.32x` (`6,351` blocks, `0` runtime Triton loads after warm-up across `4` armed workers) |

---

## 2. Functional Smoke (`5/5`, `hy_v4` parsers, `reasoning_effort="high"`)

| Check | Result | Details |
|---|---|---|
| Deterministic reasoning (`effort="high"`) | **PASS** | Non-empty `reasoning` + exact answer |
| Deterministic `no_think` | **PASS** | Exact `"OK"`, `0` reasoning tokens |
| Non-streamed tool call (`hy_v4`) | **PASS** | `get_weather("Berlin")` parsed cleanly |
| Streamed tool call (`hy_v4`) | **PASS** | `get_weather("Tokyo")` delta parsed cleanly |
| Streamed chat completion (`stop`) | **PASS** | `finish_reason="stop"`, exact sequence |

---

## 3. Single-Stream Decode & Prefill Ladder (`c=1`, Uncached Fresh Prompts)

Client-timed SSE (`128` output tokens per send, `cached_tokens = 0`, `preemptions_delta = 0`):

| Prompt class | Prompt tokens | Decode `tok/s` | `ms/tok` | `ms/step` | Median ITL (ms) | P95 ITL (ms) | `DFly2` accept len (tok/step) | Cold TTFT (s) | Prefill `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4K` | `4,122` | **71.59** | 13.968 | 36.956 | 37.020 | 38.052 | 2.6875 | 3.563 | 1,156.86 |
| `131K` | `131,041` | **77.78** | 12.857 | 35.496 | 37.410 | 38.394 | 2.7609 | 106.472 | 1,230.75 |
| `262K` | `261,868` | **72.71** | 13.753 | 35.645 | 38.108 | 39.734 | 2.6122 | 241.386 | 1,084.85 |

---

## 4. `8`-Way Concurrent Aggregate, Residency & Max-Context Needle (`0` Preemptions)

- **8-Way Concurrent (`16,384` prompt tokens x `8`, `max_num_seqs = 8`, `all_http_200 = true`):**
  - Cold prefill makespan: `96.883 s` (`1,356.81 tok/s` aggregate cold prefill)
  - Aggregate decode: **`219.54 tok/s`** (`221.05 tok/s` pure overlap, mean per-request `23.42 tok/s`, median step gap `85.236 ms`, `DFly2` mean accept `2.3893`, `preemptions_delta = 0`)
- **`2 x 260,000` Concurrent KV Residency (`259,997` + `259,999` prompt tokens):**
  - Simultaneous cold completions: `2/2` exact salted needle recovery in **`480.61 s`** wall (`preemptions_delta = 0`, `peak_kv_cache_usage_perc = 0.4044`)
  - Immediate prefix-cached re-sends: **`99.64%`** cache hit on both streams (`0` preemptions)
- **Fresh Uncached Max-Context (`262K`) Needle (`260,011` prompt tokens, `cached_tokens = 0`):**
  - Exact needle `HY4-MAXN-253K-9421` recovered (`finish_reason="stop"`) in **`240.885 s` TTFT** (`1,079.4 tok/s`, `preemptions_delta = 0`)

---

## 5. `200 ms` `nvidia-smi` Free VRAM Floor (Floor Target `>= 524 MiB`)

Sampled across the full `1,202.17 s` run (`3,992` samples; peak board draw `216.4 W`, peak temperature `79.5 °C`):

| GPU Index | Stage / Role | VRAM Total (MiB) | Peak Used (MiB) | Min Free (MiB) | Avg / Max Power (W) | Median SM Clock (MHz) |
|---|---|---:|---:|---:|---:|---:|
| `0` | `PP0 TP0 DCP0` | 24,564 | 23,453 | **681.0** | 194.1 / 204.7 | 1,830 |
| `1` | `PP0 TP1 DCP1` | 24,564 | 23,453 | **681.0** | 198.3 / 207.9 | 1,815 |
| `2` | `PP1 TP0 DCP0` | 24,564 | 23,443 | 691.0 | 188.8 / 216.4 | 1,800 |
| `3` | `PP1 TP1 DCP1` | 24,564 | 23,443 | 691.0 | 185.3 / 216.3 | 1,815 |

Minimum free across all `3,992` samples: **`681.0 MiB`** (`GPU 0/1`, `+157 MiB` above the `524 MiB` safety floor).

---

## 6. Coverage Ledger

| Check | Status |
|---|---|
| `merlin doctor`, boot (`306 s`), KV pool (`609,398` tok), `0` runtime Triton loads | Measured (`2026-12-06`, `4 x RTX A5000`) |
| `5/5` text/thinking/tool/streaming smoke | Measured (`2026-12-06`) |
| `c=1` `4K` / `131K` / `262K` decode & prefill | Measured (`2026-12-06`) |
| `8`-way concurrent aggregate (`16,384` tok) | Measured (`2026-12-06`) |
| `2 x 260K` simultaneous residency (`99.64%` cache hits, `0` preemptions) | Measured (`2026-12-06`) |
| Fresh `260,011`-token max-context needle (`0` preemptions) + `200 ms` VRAM floor (`681 MiB`) | Measured (`2026-12-06`) |
| `RTX 3090` / `RTX 3090 Ti` P2P-off silicon (`testing_gpu_names` gate) | Not yet run (`preflight` downgrades to `untested` on non-A5000 cards) |
| Image / multimodal benchmarks (`benchmarks/suite/run.py`) | Not applicable (`Hy4 Flash` serves text only) |
