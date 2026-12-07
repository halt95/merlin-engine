# Qwen3.8-Flash-Next — Cloud-Validated Community Bench Card (`sm_89` & `sm_80`), 2026-12-07

> **Provenance.** Unattended cloud-hosted qualification runs on untouched Merlin `3.0.2.4` release bits (`upstream/main`, wheel `0.33.0+merlin3.0.2.4.a322f0ac20-cp313-cp313-linux_x86_64.whl`), pure BF16 draft head, FP8 (`fp8_e4m3`) KV cache (`VLLM_QSA_KV_SCALES=qsa_kv_scales_262k.json`), `WARM=0`, and zero custom tuning flags. Every profile was tested with `benchmarks/suite/run.py --all --effort medium` and full GPU acceptance checks (`7/7` functional smoke, `3 x 262K` resident concurrency where `fit_262k >= 3`, and an `8 MP` vision request verifying `>= 524 MiB` minimum free VRAM per rank).
>
> Checkpoint: `halt95/Qwen3.8-Flash-Next-W4A16-Merlin` (commit `cec53e9f90e5995b81691604ec0b32191debf797`).
> Hardware tiers tested:
> - `sm_89`: `4 x NVIDIA L40S` (`46,068 MiB` ECC-on, `P2P=on`) and `4 x NVIDIA GeForce RTX 4090` (`24,564 MiB`, `P2P=off`)
> - `sm_80`: `4 x NVIDIA A100-SXM4-80GB` (`81,920 MiB` ECC-on, `NV12` `P2P=on` and `P2P=off` mode)

## 1. Profile & Capacity Summary

| Profile | Cloud GPUs Tested | P2P Mode | `KV_BYTES` | Measured KV Pool (`262K` fit) | `3 x 262K` (`0` Preempt) | `8 MP` Min Free VRAM | Invalid Sends | Status Promoted |
|---|---|---|---|---|---|---|---|---|
| `fn-4x48g-tp2pp2-sm89` | `4 x NVIDIA L40S` (`ECC-on`) | `on` | `25,500,000,000` | `5,778,402` (`22.04x`) | Pass (`50.29%` peak) | `1,256.0 MiB` (`GPU 2`) | `0` | `testing` |
| `fn-2x48g-pp2-sm89` | `2 x NVIDIA L40S` (`ECC-on`) | `on` | `7,500,000,000` | `895,034` (`3.41x`) | Pass (`98.33%` peak) | `1,106.0 MiB` (`GPU 0`) | `0` | `testing` |
| `fn-quad-24g-sm89` | `4 x RTX 4090` | `off` | `4,100,000,000` | `924,993` (`3.53x`) | Pass (`99.19%` peak) | `526.0 MiB` (`GPU 1`) | `0` | `testing` |
| `fn-quad-24g-sm89-pp4` | `4 x RTX 4090` | `off` | `2,500,000,000` | `506,083` (`1.93x`) | N/A (`1 x 262K`) | `2,344.0 MiB` (`GPU 0`) | `0` | `testing` |
| `fn-sm80-80g-x4-tp2pp2` | `4 x A100-SXM4-80GB` (`ECC-on`) | `on` | `60,000,000,000` | `13,601,528` (`51.89x`) | Pass (`21.31%` peak) | `1,555.0 MiB` (`GPU 2`) | `0` | `testing` |
| `fn-sm80-80g-x2-tp2` | `2 x A100-SXM4-80GB` (`ECC-on`) | `on` | `42,000,000,000` | `5,123,042` (`19.54x`) | Pass (`56.58%` peak) | `1,829.0 MiB` (`GPU 0`) | `0` | `testing` |
| `fn-sm80-80g-x2-pp2` | `2 x A100-SXM4-80GB` (`ECC-on`) | `off` | `42,000,000,000` | `5,036,909` (`19.21x`) | Pass (`57.55%` peak) | `4,751.0 MiB` (`GPU 1`) | `0` | `testing` |
| `fn-sm80-80g-x1` | `1 x A100-SXM4-80GB` (`ECC-on`) | `on` | `8,000,000,000` | `513,053` (`1.96x`) | N/A (`1 x 262K`) | `2,435.0 MiB` (`GPU 0`) | `0` | `testing` |

### ECC & Real-Hardware Pin Findings
1. **A100-SXM4-80GB (`ECC-on`, `79.28 GiB` usable vs `80 GiB` nominal):** The previous `64,199,589,888 B` (`59.79 GiB`) estimate for `fn-sm80-80g-x4-tp2pp2` raised `torch.OutOfMemoryError` at startup on PP1 (`58.72 GiB` free before KV allocation with `20.55 GiB` used by weights and CUDA/NCCL/NVLink contexts). The `sm80-80g` profile pins are updated directly to the verified ECC-safe pins above (`60e9` / `42e9` / `42e9` / `8e9`).
2. **NVIDIA L40S (`ECC-on`, `46,068 MiB` / `45.0 GiB` vs `48 GB` nominal class):** Preflight's linear `26,625,441,792 B` shortfall adjustment for `fn-4x48g-tp2pp2-sm89` left only `334.0 MiB` free on PP1 (`GPU 2/3`) due to `128`-size CUDA graph capture (`0.58 GiB`). Lowering `KV_BYTES` to `25,500,000,000` (`4x`) and `7,500,000,000` (`2x`) on `45 GiB` ECC-on L40S delivers `>= 1,106 MiB` free VRAM through `8 MP` images; full `48 GB` Ada cards keep the nominal `29,859,250,176` / `11,854,151,680` pins untested.

## 2. Single-Stream Decode Ladder & Exact `262K` (`benchmarks/suite`, Medians)

Thinking on sends `reasoning_effort: "medium"`; thinking off sends `enable_thinking: false`.

| Profile | `4K` on (`tok/s`) | `131K` on (`tok/s`) | `4K` off (`tok/s`) | `131K` off (`tok/s`) | `exact262` on (`tok/s` / cold TTFT) | `exact262` off (`tok/s` / cold TTFT) |
|---|---|---|---|---|---|---|
| `fn-4x48g-tp2pp2-sm89` | `161.7` | `176.9` | `116.4` | `119.8` | `177.7` (`19.2 s`) | `138.2` (`20.0 s`) |
| `fn-2x48g-pp2-sm89` | `121.5` | `120.2` | `87.6` | `88.9` | `135.7` (`23.2 s`) | `105.8` (`22.7 s`) |
| `fn-quad-24g-sm89` | `191.1` | `190.5` | `142.7` | `139.1` | `190.5` (`18.5 s`) | `165.9` (`18.3 s`) |
| `fn-quad-24g-sm89-pp4` | `152.4` | `154.9` | `107.2` | `107.5` | `169.2` (`12.7 s`) | `121.4` (`12.8 s`) |
| `fn-sm80-80g-x4-tp2pp2` | `201.5` | `215.5` | `153.5` | `151.4` | `217.3` (`19.7 s`) | `187.2` (`19.7 s`) |
| `fn-sm80-80g-x2-tp2` | `217.5` | `224.0` | `149.0` | `158.4` | `247.0` (`37.7 s`) | `184.4` (`37.4 s`) |
| `fn-sm80-80g-x2-pp2` | `161.6` | `182.1` | `124.2` | `123.7` | `182.7` (`34.1 s`) | `142.1` (`35.5 s`) |
| `fn-sm80-80g-x1` | `173.3` | `192.3` | `129.1` | `131.1` | `197.1` (`57.1 s`) | `139.8` (`57.1 s`) |

## 3. Cold Prefill, TTFT, Needles & Functional Acceptance

| Profile | Cold Prefill `10K / 100K / 262K` (`tok/s`) | Median TTFT `4K / 131K` (`s` / `tok/s`) | Needle Panel `262K` & `131K` | Smoke (`7/7`) & `8 MP` Image |
|---|---|---|---|---|
| `fn-4x48g-tp2pp2-sm89` | `11,290 / 13,032 / 13,664` | `0.38s` (`10,504`) / `10.36s` (`12,586`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS |
| `fn-2x48g-pp2-sm89` | `10,023 / 11,542 / 11,280` | `0.48s` (`8,492`) / `11.28s` (`11,558`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS |
| `fn-quad-24g-sm89` | `12,084 / 14,602 / 14,125` | `0.44s` (`9,245`) / `8.91s` (`14,626`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS |
| `fn-quad-24g-sm89-pp4` | `16,485 / 20,907 / 20,577` | `0.34s` (`12,016`) / `6.24s` (`20,900`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS |
| `fn-sm80-80g-x4-tp2pp2` | `12,163 / 13,883 / 13,269` | `0.41s` (`9,953`) / `9.36s` (`13,936`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS |
| `fn-sm80-80g-x2-tp2` | `6,566 / 7,413 / 6,955` | `0.64s` (`6,303`) / `18.97s` (`6,872`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS |
| `fn-sm80-80g-x2-pp2` | `7,145 / 7,908 / 7,678` | `0.63s` (`6,419`) / `16.52s` (`7,892`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS |
| `fn-sm80-80g-x1` | `4,745 / 4,949 / 4,587` | `0.84s` (`4,803`) / `26.61s` (`4,899`) | `23/23` & `10/10` (`100%`) | `7/7` PASS, `8 MP` PASS |
