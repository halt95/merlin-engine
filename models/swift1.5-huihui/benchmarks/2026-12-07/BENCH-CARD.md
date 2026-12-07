# Qwen3.8-Flash-Next Swift 1.5 Huihui — Pure-BF16 `sm_86` Bench Card (`RTX 3090` & `RTX 3080 20 GB`), 2026-12-07

> **Provenance.** Quiet zero-override `benchmarks/suite/run.py --all --effort medium`, full GPU acceptance (`bench/fn_acceptance.py`), A/B speculative timing (`bench/draft_accept_ab.py`), and calibrated logit quality checks (`bench/kl_ppl_gate.py`) on Merlin `3.0.2.4` with the `PR 1–3` `sm_86` / `Qwen4Exp` pure-BF16 stack, pure **BF16 draft head**, FP8 (`fp8_e4m3`) KV cache (`qsa_kv_scales_swift_huihui_dense.json` + `EDITED_TENSORS.txt` auto-detected), `225 W` per-GPU power limit (`P2P on`), and `0` post-ready runtime Triton JIT hits through boot and suite execution.
>
> Checkpoint: `Swift 1.5-Huihui` (`27` safetensor shards, `flash-next-swift-huihui`).

## 1. Profile, Capacity & Headroom Summary

| Profile | GPUs (`225 W`, `P2P on`) | Layout / Partition | `KV_BYTES` | Measured KV Pool (`262K` / `131K` fit) | `3 x 262K` (`0` Preempt) | `8 MP` Min Free VRAM | Invalid Sends | Status |
|---|---|---|---|---|---|---|---|---|
| `fn-swift1.5-huihui-quad-3090` | `4 x RTX 3090 24 GB` | `TP2xPP2+EP` (`25,23`) | `4,100,000,000` | `924,993` (`248` blks, `3.53x` / `6x`) | Pass (`99.19%` peak KV usage) | `1,007.0 MiB` (`GPU 0`) | `0` | `tested` |
| `fn-swift1.5-huihui-quad-20g-sm86` | `4 x RTX 3080 20 GB` (`68-SM`) | `TP2xPP2+EP` (`25,23`) | `1,200,000,000` | `265,888` (`72` blks, `1.01x` / `1x`) | N/A (`1 x 262K`) | `637.0 MiB` (`GPU 0`) | `0` | `testing` |

## 2. Single-Stream Decode Ladder & Exact `262K` (`benchmarks/suite`, Medians)

Thinking on sends `reasoning_effort: "medium"`; thinking off sends `enable_thinking: false`.

| Profile | `4K` on (`tok/s` / `ITL ms` / `tok/ev`) | `131K` on (`tok/s` / `ITL ms` / `tok/ev`) | `4K` off (`tok/s` / `ITL ms` / `tok/ev`) | `131K` off (`tok/s` / `ITL ms` / `tok/ev`) | `exact262` on (`tok/s` / range / cold TTFT) | `exact262` off (`tok/s` / range / cold TTFT) |
|---|---|---|---|---|---|---|
| `fn-swift1.5-huihui-quad-3090` | `182.8` (`17.19` / `3.11`) | `195.4` (`17.64` / `3.32`) | `137.4` (`17.23` / `2.36`) | `138.5` (`17.75` / `2.42`) | `199.7` (`199.6-200.1`, `37.8 s`) | `139.7` (`136.6-151.8`, `37.9 s`) |
| `fn-swift1.5-huihui-quad-20g-sm86` | `157.7` (`20.87` / `3.23`) | `164.9` (`21.69` / `3.46`) | `119.5` (`20.02` / `2.41`) | `114.1` (`20.88` / `2.37`) | `159.9` (`156.5-160.8`, `49.1 s`) | `113.4` (`107.9-123.9`, `48.9 s`) |

## 3. Cold Prefill, TTFT, Needles & Functional Acceptance

| Profile | Cold Prefill `10,157 / 101,845 / 261,888` (`tok/s` / `TTFT`) | Median TTFT `4,044 / 130,384` (`s` / `tok/s`) | Needle Panel `262K` & `131K` | Smoke (`7/7`) & `8 MP` Image |
|---|---|---|---|---|
| `fn-swift1.5-huihui-quad-3090` | `6,723` (`1.51s`) / `7,182` (`14.18s`) / `6,925` (`37.82s`) | `0.70s` (`5,808`) / `18.25s` (`7,144`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS (`1,007.0 MiB`) |
| `fn-swift1.5-huihui-quad-20g-sm86` | `4,889` (`2.08s`) / `5,377` (`18.94s`) / `5,329` (`49.15s`) | `1.00s` (`4,024`) / `23.71s` (`5,499`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS (`637.0 MiB`) |

## 4. A/B Speedup vs Stock `3.0.2.4` & Calibrated Logit Parity (`kl_ppl_gate.py`)

Both profiles opt into the same pure-BF16 environment defaults validated on `fn-quad-3090` and `fn-quad-20g-sm86`, passing all `7/7` `moe-nonbitwise` calibrated `kl_ppl_gate.py` checks with `0` flips `> 1.00`:

- **`fn-swift1.5-huihui-quad-3090` vs `3.0.2.4` stock:** `T3 131K_off`: `112.8 -> 147.1 tok/s` (`+30.4%`); `draft_accept_ab` `c=1`: `143.21 -> 177.87 tok/s` (`20.685 -> 16.833 ms/step`, `acc=3.0059`); `c=8`: `530.94 -> 677.00 tok/s`. `kl_ppl_gate.py`: `ΔPPL -0.00008%` (`1.197613 -> 1.197612`), `pf_kl=0.000380`, `top1=1.00000`, `dec_kl=0.001356` (`2/2`, `1.00000`), `ar_kl=0.000394` (`6/8`), **`0` flips `> 1.00`** (**`7/7` `moe-nonbitwise` PASS**).
- **`fn-swift1.5-huihui-quad-20g-sm86` vs `3.0.2.4` stock:** `T1` cold prefill `3,067..3,900 -> 3,664 / 4,874 / 4,919 tok/s` (`+20-26%`); `draft_accept_ab` `c=1`: `128.05 -> 147.16 tok/s` (`23.382 -> 20.487 ms/step`, `acc=3.0315`); `c=8`: `395.79 -> 593.87 tok/s` (**`+50.0%`**). `kl_ppl_gate.py`: `ΔPPL +0.01911%` (`1.198605 -> 1.198834`), `pf_kl=0.001024`, `top1=0.99851`, `dec_kl=0.003583` (`0.96875`), `ar_kl=0.000778` (`5/8`), **`0` flips `> 1.00`** (**`7/7` `moe-nonbitwise` PASS**).
