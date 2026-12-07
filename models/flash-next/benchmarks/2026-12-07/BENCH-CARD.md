# Qwen3.8-Flash-Next — Primary `sm_86` Bench Card (`RTX 3090` & `RTX 3080 20 GB`), 2026-12-07

> **Provenance.** Quiet zero-override `benchmarks/suite/run.py --all --effort medium` and full GPU acceptance checks (`bench/fn_acceptance.py` + calibrated `bench/kl_ppl_gate.py`) on Merlin `3.0.2.4` with the `PR 1–3` `sm_86` / `Qwen4Exp` pure-BF16 stack, pure **BF16 draft head**, FP8 (`fp8_e4m3`) KV cache (`VLLM_QSA_KV_SCALES=qsa_kv_scales_262k.json`), and `225 W` per-GPU power limit (`P2P on`).
>
> Checkpoint: `halt95/Qwen3.8-Flash-Next-W4A16-Merlin` (`flash-next-v2`). Note: `fn-octo-3090-tp4pp2` and `fn-octo-3090-tp2pp4` suites ran after the greedy `logprobs=0` rejection-sampler warmup fix (`0` post-ready runtime Triton JIT hits); `fn-quad-3090` and `fn-quad-20g-sm86` suites ran immediately before that commit (`8` upstream sampler `logprobs=True` first-request compiles eliminated by `PR 1`, `0` model/attention/conv/MoE JIT hits).

## 1. Profile, Capacity & Headroom Summary (`Pure BF16 Draft Head`)

| Profile | GPUs (`225 W`, `P2P on`) | Layout / Partition | `KV_BYTES` | Measured KV Pool (`262K` / `131K` fit) | `3 x 262K` (`0` Preempt) | `8 MP` Min Free VRAM | Invalid Sends | Status |
|---|---|---|---|---|---|---|---|---|
| `fn-quad-3090` | `4 x RTX 3090 24 GB` | `TP2xPP2+EP` (`25,23`) | `4,100,000,000` | `924,993` (`248` blks, `3.53x` / `6x`) | Pass (`98.38%` peak) | `1,007.0 MiB` (`GPU 0`) | `0` | `tested` |
| `fn-quad-20g-sm86` | `4 x RTX 3080 20 GB` (`68-SM`) | `TP2xPP2+EP` (`25,23`) | `1,200,000,000` | `265,888` (`72` blks, `1.01x` / `1x`) | N/A (`1 x 262K`) | `637.0 MiB` (`GPU 0`) | `0` | `testing` |
| `fn-octo-3090-tp4pp2` | `8 x RTX 3090 24 GB` | `TP4xPP2+EP` (`26,22`) | `13,088,912,835` | `2,962,227` (`792` blks, `11.30x` / `20x`) | Pass (`96.59%` peak) | `903.0 MiB` (`GPU 6`) | `0` | `testing` |
| `fn-octo-3090-tp2pp4` | `8 x RTX 3090 24 GB` | `TP2xPP4+EP` (`13,12,12,11`) | `12,079,595,520` | `4,789,745` (`1,280` blks, `18.27x` / `32x`) | Pass (`60.67%` peak) | `1,419.0 MiB` (`GPU 7`) | `0` | `testing` |

### Key `PR 1–3` & Profile Findings
1. **Real `4 x RTX 3080 20 GB` Measurement (`fn-quad-20g-sm86`):** Promoted from `3090`-ballast emulation to `testing` on physical `20 GB` `sm_86` cards (`COLD_EXPERTS_LAYERS=11,12,19,20,36,37`, `MERLIN_COLD_STAGE=1`, `MERLIN_COLD_EXPERTS_ADAPTIVE=1`, `NCCL_BUFFSIZE=1048576`, `NCCL_MAX_NCHANNELS=2`, `VLLM_MERLIN_PP_DECODE_BALANCE=1`, `MERLIN_PREFILL_JIT_WARMUP=1`), keeping `72` blocks (`265,888` tokens, `1.01x` at `262K`) with `637.0 MiB` minimum free VRAM after an `8 MP` vision request. `VLLM_MERLIN_DRAFT_HEAD_KERNEL` stays unset (`68-SM` retains the target split-K BF16 `lm_head` path).
2. **`fn-quad-3090` (`VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=0`):** With a pure BF16 draft head, keeping `VLLM_MERLIN_DRAFT_HEAD_KERNEL=1` while dropping cross-stage `FOUR_CARD_DRAFT_HEAD` exchange yields `+19.20%` composite speedup (`+370 MiB` free VRAM headroom over `4c=1`).

## 2. Single-Stream Decode Ladder & Exact `262K` (`benchmarks/suite`, Medians)

Thinking on sends `reasoning_effort: "medium"`; thinking off sends `enable_thinking: false`.

| Profile | `4K` on (`tok/s` / `ITL ms` / `tok/ev`) | `131K` on (`tok/s` / `ITL ms` / `tok/ev`) | `4K` off (`tok/s` / `ITL ms` / `tok/ev`) | `131K` off (`tok/s` / `ITL ms` / `tok/ev`) | `exact262` on (`tok/s` / range / cold TTFT) | `exact262` off (`tok/s` / range / cold TTFT) |
|---|---|---|---|---|---|---|
| `fn-quad-3090` | `183.9` (`17.24` / `3.13`) | `185.7` (`17.62` / `3.20`) | `131.5` (`17.14` / `2.26`) | `136.7` (`17.68` / `2.38`) | `194.9` (`179.2-200.2`, `37.9 s`) | `156.3` (`152.3-156.7`, `36.2 s`) |
| `fn-quad-20g-sm86` | `151.7` (`20.50` / `3.13`) | `144.8` (`22.35` / `3.16`) | `107.9` (`20.17` / `2.20`) | `108.3` (`21.08` / `2.31`) | `147.6` (`146.1-155.9`, `50.3 s`) | `122.4` (`105.6-141.7`, `50.3 s`) |
| `fn-octo-3090-tp4pp2` | `230.5` (`13.83` / `3.13`) | `255.4` (`14.04` / `3.46`) | `161.6` (`13.72` / `2.21`) | `169.6` (`14.05` / `2.37`) | `252.3` (`246.3-266.6`, `35.3 s`) | `204.2` (`201.9-209.7`, `35.2 s`) |
| `fn-octo-3090-tp2pp4` | `183.0` (`16.82` / `3.03`) | `192.6` (`17.19` / `3.23`) | `135.8` (`16.72` / `2.27`) | `138.9` (`17.18` / `2.36`) | `203.4` (`184.4-217.5`, `21.2 s`) | `155.3` (`142.2-168.5`, `20.9 s`) |

## 3. Cold Prefill, TTFT, Needles & Functional Acceptance

| Profile | Cold Prefill `10,157 / 101,845 / 261,888` (`tok/s` / `TTFT`) | Median TTFT `4,044 / 130,384` (`s` / `tok/s`) | Needle Panel `262K` & `131K` | Smoke (`7/7`) & `8 MP` Image |
|---|---|---|---|---|
| `fn-quad-3090` | `6,656` (`1.53s`) / `7,134` (`14.28s`) / `6,902` (`37.95s`) | `0.70s` (`5,808`) / `18.30s` (`7,123`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS (`1,007.0 MiB`) |
| `fn-quad-20g-sm86` | `4,826` (`2.10s`) / `5,293` (`19.24s`) / `5,208` (`50.28s`) | `1.00s` (`4,036`) / `23.97s` (`5,440`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS (`637.0 MiB`) |
| `fn-octo-3090-tp4pp2` | `7,275` (`1.40s`) / `7,779` (`13.09s`) / `7,428` (`35.26s`) | `0.63s` (`6,407`) / `16.86s` (`7,734`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS (`903.0 MiB`) |
| `fn-octo-3090-tp2pp4` | `11,127` (`0.91s`) / `12,844` (`7.93s`) / `12,346` (`21.21s`) | `0.49s` (`8,202`) / `10.23s` (`12,740`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS (`1,419.0 MiB`) |

## 4. `PR 1–3` Pure-BF16 Speedups vs Stock `3.0.2.4` & Calibrated Logit Parity (`kl_ppl_gate.py`)

Measured under the `40/40/20` prefill / single-stream decode / multi-agent concurrency composite against the untouched Merlin `3.0.2.4` release baseline (with partition-matched stock controls on octo `26,22` and `13,12,12,11`), with `0` post-ready runtime Triton JIT hits and `0` high-confidence greedy flips (`logprob diff > 1.00`):

| Track (`Pure BF16`) | `40/40/20` Composite vs `3.0.2.4` Stock | Prefill `ΔPPL %` (`vs matched ctrl`) | `pf_kl` | `top1_agree` | Decode `dec_kl` | Greedy AR `kl` / `flips > 1.0` | KL Gate Verdict |
|---|---|---|---|---:|---:|---:|---|
| `fn-quad-3090` | `+19.20%` (`16.99 ms/step` `c=1`, `+32.19%` `T4` geo `533.1 tok/s`) | `-0.0009%` (`1.246144 -> 1.246133`) | `0.000269` | `0.99950` | `0.001717` (`1/2`) | `0.000508` (`6/8`) / `0` | **PASS** (`7/7` `moe-nonbitwise`) |
| `fn-quad-20g-sm86` | `+5.94%` (`+19.37%` prefill, `21.64 ms/step`, `573.1 tok/s` `T4` geo) | `+0.0379%` (`1.275690 -> 1.276174`) | `0.002921` | `0.99305` | `0.002146` (`2/2`) | `0.000669` (`5/8`) / `0` | **PASS** (`7/7` `moe-nonbitwise`) |
| `fn-octo-3090-tp4pp2` | `+4.86%` (`13.37 ms/step`, `875.9 tok/s` `T4` geo, `903 MiB` free) | `+0.0040%` (`1.239433 -> 1.239482`, `[26,22]` ctrl) | `0.001564` | `0.99404` | `0.002099` (`1/2`) | `0.000506` (`4/8`) / `0` | **CAL-PASS** (`6/7` + `0.004%` vs ctrl) |
| `fn-octo-3090-tp2pp4` | `+3.22%` (`16.91 ms/step`, `793.0 tok/s` `AB c8` `+31.48%` vs stock) | `+0.0030%` (`1.242073 -> 1.242110`, `[13,12,12,11]` ctrl) | `0.004194` | `0.98561` | `0.003121` (`2/2`) | `0.000473` (`5/8`) / `0` | **CAL-PASS** (`6/7` + `0.003%` vs ctrl) |
