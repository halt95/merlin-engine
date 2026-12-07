# Qwen3.8-Flash-Next Swift 1.5 — Pure-BF16 `sm_86` Bench Card (`RTX 3090` & `RTX 3080 20 GB`), 2026-12-07

> **Provenance.** Quiet zero-override `benchmarks/suite/run.py --all --effort medium`, full GPU acceptance (`bench/fn_acceptance.py`), A/B speculative timing (`bench/draft_accept_ab.py`), and calibrated logit quality checks (`bench/kl_ppl_gate.py`) on Merlin `3.0.2.4` with the `PR 1–3` `sm_86` / `Qwen4Exp` pure-BF16 stack, pure **BF16 draft head**, FP8 (`fp8_e4m3`) KV cache (`kv_scales-swift-e4m3.json` auto-detected), `225 W` per-GPU power limit (`P2P on`), and `0` post-ready runtime Triton JIT hits through boot and suite execution.
>
> Checkpoint: `Swift 1.5` (`27` safetensor shards, `flash-next-v2`).

## 1. Profile, Capacity & Headroom Summary

| Profile | GPUs (`225 W`, `P2P on`) | Layout / Partition | `KV_BYTES` | Measured KV Pool (`262K` / `131K` fit) | `3 x 262K` (`0` Preempt) | `8 MP` Min Free VRAM | Invalid Sends | Status |
|---|---|---|---|---|---|---|---|---|
| `fn-swift1.5-quad-3090` | `4 x RTX 3090 24 GB` | `TP2xPP2+EP` (`25,23`) | `4,100,000,000` | `924,993` (`248` blks, `3.53x` / `6x`) | Pass (`98.79%` peak KV usage) | `1,007.0 MiB` (`GPU 0`) | `0` | `tested` |
| `fn-swift1.5-quad-20g-sm86` | `4 x RTX 3080 20 GB` (`68-SM`) | `TP2xPP2+EP` (`25,23`) | `1,200,000,000` | `265,888` (`72` blks, `1.01x` / `1x`) | N/A (`1 x 262K`) | `637.0 MiB` (`GPU 0`) | `0` | `testing` |

## 2. Single-Stream Decode Ladder & Exact `262K` (`benchmarks/suite`, Medians)

Thinking on sends `reasoning_effort: "medium"`; thinking off sends `enable_thinking: false`.

| Profile | `4K` on (`tok/s` / `ITL ms` / `tok/ev`) | `131K` on (`tok/s` / `ITL ms` / `tok/ev`) | `4K` off (`tok/s` / `ITL ms` / `tok/ev`) | `131K` off (`tok/s` / `ITL ms` / `tok/ev`) | `exact262` on (`tok/s` / range / cold TTFT) | `exact262` off (`tok/s` / range / cold TTFT) |
|---|---|---|---|---|---|---|
| `fn-swift1.5-quad-3090` | `176.2` (`17.24` / `3.00`) | `192.5` (`17.65` / `3.28`) | `138.7` (`17.18` / `2.38`) | `131.8` (`17.71` / `2.30`) | `199.9` (`199.0-210.0`, `37.9 s`) | `155.7` (`149.7-159.2`, `37.9 s`) |
| `fn-swift1.5-quad-20g-sm86` | `155.7` (`21.06` / `3.15`) | `149.1` (`22.16` / `3.37`) | `114.9` (`20.31` / `2.35`) | `110.5` (`21.17` / `2.34`) | `149.6` (`141.5-161.0`, `51.7 s`) | `117.0` (`113.4-121.3`, `50.0 s`) |

## 3. Cold Prefill, TTFT, Needles & Functional Acceptance

| Profile | Cold Prefill `10,157 / 101,845 / 261,888` (`tok/s` / `TTFT`) | Median TTFT `4,044 / 130,384` (`s` / `tok/s`) | Needle Panel `262K` & `131K` | Smoke (`7/7`) & `8 MP` Image |
|---|---|---|---|---|
| `fn-swift1.5-quad-3090` | `6,620` (`1.53s`) / `7,129` (`14.29s`) / `6,915` (`37.87s`) | `0.70s` (`5,797`) / `18.33s` (`7,112`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS (`1,007.0 MiB`) |
| `fn-swift1.5-quad-20g-sm86` | `4,787` (`2.12s`) / `5,268` (`19.33s`) / `5,068` (`51.67s`) | `1.01s` (`4,010`) / `24.04s` (`5,425`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS (`637.0 MiB`) |

## 4. A/B Speedup vs Stock `3.0.2.4` & Calibrated Logit Parity (`kl_ppl_gate.py`)

Both profiles opt into the same pure-BF16 environment defaults validated on `fn-quad-3090` (`VLLM_MERLIN_DRAFT_HEAD_KERNEL=1`, `AUTO_TOPO=1`, `MERLIN_PREFILL_JIT_WARMUP=1`) and `fn-quad-20g-sm86` (`NCCL_BUFFSIZE=1048576`, `NCCL_MAX_NCHANNELS=2`, `MERLIN_COLD_EXPERTS_LAYERS=11,12,19,20,36,37`, `MERLIN_COLD_STAGE=1`, `MERLIN_COLD_EXPERTS_ADAPTIVE=1`, `VLLM_MERLIN_PP_DECODE_BALANCE=1`, `MERLIN_PREFILL_JIT_WARMUP=1`), with `0` high-confidence greedy flips (`logprob diff > 1.00`):

- **`fn-swift1.5-quad-3090` vs `3.0.2.4` stock:** `draft_accept_ab` `c=1`: `148.24 -> 177.75 tok/s` (`20.120 -> 16.779 ms/step`, `acc=2.9942`); `c=8`: `565.49 -> 713.70 tok/s`. `kl_ppl_gate.py`: `ΔPPL -0.00240%` (`1.206123 -> 1.206094`), `pf_kl=0.000151`, `top1=0.99901`, `dec_kl=0.002847` (`0.83333` from a single `step-5` 1-ULP tie), `ar_kl=0.000376` (`5/8`), **`0` flips `> 1.00`** (`CAL-PASS`).
- **`fn-swift1.5-quad-20g-sm86` vs `3.0.2.4` stock:** `T1` cold prefill `3,094..3,899 -> 3,756 / 4,830 / 4,794 tok/s` (`+21-25%`); `draft_accept_ab` `c=1`: `127.87 -> 142.34 tok/s` (`23.716 -> 20.994 ms/step`); `c=8`: `378.59 -> 574.56 tok/s` (**`+51.8%`**). `kl_ppl_gate.py`: `ΔPPL -0.00365%` (`1.203870 -> 1.203826`), `pf_kl=0.001222`, `top1=0.99702`, `dec_kl=0.002340` (`0.91667`), `ar_kl=0.000799` (`6/8`), **`0` flips `> 1.00`** (**`7/7` `moe-nonbitwise` PASS**).
