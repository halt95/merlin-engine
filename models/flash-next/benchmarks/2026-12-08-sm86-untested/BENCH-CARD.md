# Qwen3.8-Flash-Next — `sm_86` Previously-Untested Profiles Bench Card (Merlin 3.0.2.5, 2026-12-08)

> **Provenance & Constraints.** All measurements ran locally on Merlin `3.0.2.5` (`upstream/main` `8993711`, wheel `vllm-0.33.0+merlin3.0.2.5.ed77c70e36-cp313-cp313-linux_x86_64.whl`), keeping the **shipped BF16 draft head** (`target.lm_head` weight-sharing intact; `VLLM_MERLIN_DRAFT_HEAD_KERNEL` unset) and `225 W` per-card power limits. Only **untested** `sm_86` profiles are promoted (`untested -> testing`):
> - `fn-octo-3090-tp4pp2` and `fn-octo-3090-tp2pp4`: `7 x NVIDIA GeForce RTX 3090 + 1 x NVIDIA GeForce RTX 3090 Ti` (`P2P=on`, PCIe Gen4 x8)
> - `fn-quad-20g-sm86`: real `4 x NVIDIA GeForce RTX 3080 20 GB` (`P2P=on`, PCIe Gen4 x16)
>
> Already-`tested` reference rows (`fn-quad-3090` and `fn-qwen4-35b-*`) are untouched in this PR.

## 1. Profile & Capacity Summary (`upstream/main` `8993711` Standalone vs Opt-In `#34/#35`)

| Profile | Hardware (`P2P=on`, `225 W`) | Updated Settings (`8993711` Accepted Keys Only) | KV Pool (`262K` fit) | Standalone `8993711` `min_free` | Opt-In `#34/#35` `3 x 262K` (`0` Preempt) | Opt-In `#34/#35` `8 MP` `min_free` | Status |
|---|---|---|---|---|---|---|---|
| `fn-octo-3090-tp4pp2` | `7 x RTX 3090 + 1 x RTX 3090 Ti` | `partition=[27, 21]`, `chunk=2048`, `VLLM_MERLIN_PP_DECODE_BALANCE=1`, `KERN=0` | `2,879,943` (`10.99x`, `10 x 262K / 19 x 131K`) | `827.0 MiB` (`+252 MiB` vs stock) | Pass (`44.12%` peak KV) | `843.0 MiB` (`GPU 1,7`) | `testing` |
| `fn-octo-3090-tp2pp4` | `7 x RTX 3090 + 1 x RTX 3090 Ti` | `partition=[13, 12, 12, 11]`, `chunk=2048`, `VLLM_MERLIN_PP_DECODE_BALANCE=0`, `KERN=0` | `4,789,745` (`18.27x`, `+133K` vs `[12..12]`) | `1,137.0 MiB` (`+244 MiB` vs stock) | Pass (`26.04%` peak KV) | `1,127.0 MiB` (`GPU 7,8`) | `testing` |
| `fn-quad-20g-sm86` | `4 x RTX 3080 20 GB` | `MERLIN_COLD_EXPERTS_HOT_FRAC=0.55`, `VLLM_MERLIN_PP_DECODE_BALANCE=1` | `265,888` (`1.01x`, `1 x 262K / 1 x 131K`) | `591.0 MiB` | N/A (`1 x 262K` pool) | `603.0 MiB` (`599.0 MiB` full sweep) | `testing` |

## 2. Standalone Merlin `3.0.2.5` (`8993711`) vs Stock Baseline (No Engine Code Changes)

| Profile | Stock `3.0.2.5` (`AB c1`, `ms/step` / `AB c8` `ov/agg`, `gap`) | Standalone Profile PR (`AB c1`, `ms/step` / `AB c8` `ov/agg`, `gap`) | Concurrency & Prefill Highlights vs Stock | Smoke & `8 MP` |
|---|---|---|---|---|
| `fn-octo-3090-tp4pp2` | `206.84` (`14.18 ms`) / `774.4 / 854.8` (`27.70 ms`), `575.0 MiB` free | **`211.25` (`14.05 ms`) / `893.4 / 803.3` (`23.58 ms`)**, **`827.0 MiB`** free | `c16`: `1,199.5 -> 1,330.1 ov`; `c20`: `1,209.3 -> 1,349.1 ov`; `+252 MiB` VRAM floor | `8/8 + 131K + 8 MP` PASS |
| `fn-octo-3090-tp2pp4` | `170.86` (`17.24 ms`) / `655.2 / 722.5` (`31.63 ms`), `893.0 MiB` free | **`174.49` (`16.93 ms`) / `712.5 / 650.5` (`30.63 ms`)**, **`1,137.0 MiB`** free | `c16`: `976.4 -> 1,250.7 ov` (`+28.1%`); `100K pf`: `12,125 -> 13,121 tok/s`; `+133K` KV | `8/8 + 131K + 8 MP` PASS |
| `fn-quad-20g-sm86` | `124.50` (`23.66 ms`) / `363.6 / 385.8` (`60.15 ms`), `675.0 MiB` free | **`125.99` (`23.38 ms`) / `497.1 / 462.2` (`42.99 ms`)**, **`591.0 MiB`** free | `AB c8 ov`: **`+36.7%`** (`497.1` vs `363.6`); `T1`: `3,003..3,857 -> 3,149..3,951 tok/s` | `8/8 + 131K + 8 MP` PASS |

## 3. Opt-In `#34/#35` Official `benchmarks/suite`, `fn_acceptance.py`, and `kl_ppl_gate` (`0` Post-Ready JIT)

With open PRs `#34` (`MERLIN_PREFILL_JIT_WARMUP=1`, plus `MERLIN_COLD_STAGE=1` / `MERLIN_COLD_EXPERTS_ADAPTIVE=1` on `20 GB`) and `#35` (`VLLM_QWEN4_EXP_MTP_REPLICATED_FC=1`, `MERLIN_QWEN4_EXP_TARGET_ARGMAX=1`) enabled, all post-ready runtime Triton JIT compiles drop from `16–84` to **`0`**:

| Profile (`0` JIT) | `benchmarks/suite` (`4K / 131K / exact-262K` on; `exact-262K` off) | Cold Prefill (`10K / 100K / 262K` tok/s) & `262K` TTFT | `AB` `c=1` / `c=8` (`tok/s`, `ms`) | Needles (`262K`, `131K`) & `0` Inv | `fn_acceptance` (`7/7`, `3x262K`, `8 MP`) | `kl_ppl_gate` vs Stock `3.0.2.5` (`flips > 1.0`) |
|---|---|---|---|---|---|---|
| `fn-octo-3090-tp4pp2` | **`207.2 / 226.1 / 227.9`** (`off`: `158.0 / 157.7 / 190.1`) | `6,813 / 7,745 / 7,452` (`35.1 s`) | `212.08` (`14.04 ms`) / `882.7 / 794.7` (`22.10 ms`) | **`23/23 + 10/10`**, `0` invalid | `7/7`, `3x262K 0 pre (44.12%)`, **`843.0 MiB`** (`2.82 s`) | Same-topo ctrl: `0.000000` KL, `+0.0%` dPPL, **`0` flips** |
| `fn-octo-3090-tp2pp4` | **`179.5 / 193.6 / 186.8`** (`off`: `131.8 / 129.6 / 141.1`) | **`9,313 / 12,592 / 12,319`** (`21.3 s`) | `173.76` (`16.93 ms`) / `730.2 / 663.8` | **`23/23 + 10/10`**, `0` invalid | `7/7`, `3x262K 0 pre (26.04%, 64.6 s)`, **`1,127.0 MiB`** (`2.79 s`) | Same-topo ctrl: `0.000000` KL, `+0.0%` dPPL, **`0` flips** |
| `fn-quad-20g-sm86` | **`140.9 / 147.4 / 141.2`** (`off`: `110.9 / 109.5 / 118.6`) | **`4,655 / 5,058 / 4,949`** (`52.9 s`) | **`138.58`** (`21.17 ms`) / **`578.9 / 534.3`** (`36.12 ms`) | **`23/23 + 10/10`**, `0` invalid | `7/7`, N/A (`1x262K`), **`603.0 MiB`** (`4.74 s`) | Direct: `0.000000` KL, `+0.0000%` dPPL, `8/8` AR, **`0` flips** |
