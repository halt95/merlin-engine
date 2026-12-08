# Swift 1.5-Huihui (`fn-swift1.5-huihui-quad-20g-sm86`) — Real `4 x RTX 3080 20 GB` Bench Card (Merlin 3.0.2.5, 2026-12-08)

> **Provenance & Constraints.** Measured locally on real `4 x NVIDIA GeForce RTX 3080 20 GB` (`P2P=on`, PCIe Gen4 x16, `225 W` limit) running Merlin `3.0.2.5` (`upstream/main` `8993711`, wheel `vllm-0.33.0+merlin3.0.2.5.ed77c70e36-cp313-cp313-linux_x86_64.whl`), keeping the **shipped BF16 draft head** and `5`-layer static cold-expert offload (`L11,12,19,20,37`). Already-`tested` `3090` rows (`fn-swift1.5-huihui-quad-3090`) are untouched in this PR.

## 1. Profile Summary & Standalone `8993711` Check

| Metric | Standalone `8993711` (`HOT_FRAC=0.55`, `VLLM_MERLIN_PP_DECODE_BALANCE=1`) | Opt-In `#34/#35` (`COLD_STAGE=1`, `ADAPTIVE=1`, `JIT_WARMUP=1`) |
|---|---|---|
| KV Pool (`1,200,000,000 B` / rank) | `265,888` tokens (`1.01x`, `1 x 262K / 1 x 131K`) | `265,888` tokens (`1.01x`, `1 x 262K / 1 x 131K`) |
| `8 MP` Image `min_free` VRAM | `591.0 MiB` (`4.94 s`, floor `524 MiB`) | `579.0 MiB` (`4.96 s`, `GPU 2,3`) |
| `AB c=1` Decode | `128.38 tok/s` (`22.92 ms/step`, accept `2.957`) | **`140.39 tok/s`** (`21.02 ms/step`, accept `2.965`, `12/12` exact) |
| `AB c=8` Decode (`ov / agg`) | `496.91 / 461.08 tok/s` (`gap 47.51 ms`, accept `2.952`) | **`586.98 / 540.85 tok/s`** (`gap 40.10 ms`, accept `2.944`) |
| Post-Ready Runtime JIT | `44` stock compiles | **`0`** |

## 2. Official `benchmarks/suite`, `fn_acceptance.py`, and `kl_ppl_gate` (`Opt-In #34/#35`, `0` JIT)

| Check | Result (`0` Invalid Sends) |
|---|---|
| `benchmarks/suite` Decode (`4K / 131K` on; `off`) | **`155.5 / 154.8 tok/s`** (`off`: `111.4 / 111.0 tok/s`) |
| `benchmarks/suite` Exact `262K` (`on / off`, cold TTFT) | **`158.0 / 108.0 tok/s`** (`51.8 s`) |
| `benchmarks/suite` Cold Prefill (`10K / 100K / 262K`) | **`4,690 / 5,096 / 5,054 tok/s`** |
| Needles (`262K` & `131K`) | **`23/23` at `262K` + `10/10` at `131K`** (`0` invalid) |
| `fn_acceptance.py` (`7/7` smoke + `8 MP`) | **`7/7` PASS**, `8 MP` PASS (`579.0 MiB` free) |
| `kl_ppl_gate` vs Stock `3.0.2.5` (`8993711`) | **`0.000000` KL**, `+0.0000%` dPPL, `8/8` greedy AR exact, **`0` flips > 1.00** |
