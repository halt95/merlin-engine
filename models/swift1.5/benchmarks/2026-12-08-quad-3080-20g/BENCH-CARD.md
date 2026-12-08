# Swift 1.5 (`fn-swift1.5-quad-20g-sm86`) — Real `4 x RTX 3080 20 GB` Bench Card (Merlin 3.0.2.5, 2026-12-08)

> **Provenance & Constraints.** Measured locally on real `4 x NVIDIA GeForce RTX 3080 20 GB` (`P2P=on`, PCIe Gen4 x16, `225 W` limit) running Merlin `3.0.2.5` (`upstream/main` `8993711`, wheel `vllm-0.33.0+merlin3.0.2.5.ed77c70e36-cp313-cp313-linux_x86_64.whl`), keeping the **shipped BF16 draft head** and `5`-layer static cold-expert offload (`L11,12,19,20,37`). Already-`tested` `3090` rows (`fn-swift1.5-quad-3090`) are untouched in this PR.

## 1. Profile Summary & Standalone `8993711` Check

| Metric | Standalone `8993711` (`HOT_FRAC=0.55`, `VLLM_MERLIN_PP_DECODE_BALANCE=1`) | Opt-In `#34/#35` (`COLD_STAGE=1`, `ADAPTIVE=1`, `JIT_WARMUP=1`) |
|---|---|---|
| KV Pool (`1,200,000,000 B` / rank) | `265,888` tokens (`1.01x`, `1 x 262K / 1 x 131K`) | `265,888` tokens (`1.01x`, `1 x 262K / 1 x 131K`) |
| `8 MP` Image `min_free` VRAM | `593.0 MiB` (`5.10 s`, floor `524 MiB`) | `579.0 MiB` (`4.87 s`, `GPU 3`) |
| `AB c=1` Decode | `129.44 tok/s` (`23.34 ms/step`, accept `3.037`) | **`140.67 tok/s`** (`21.39 ms/step`, accept `3.025`, `12/12` exact) |
| `AB c=8` Decode (`ov / agg`) | `486.91 / 443.23 tok/s` (`gap 48.63 ms`, accept `2.960`) | **`576.48 / 522.16 tok/s`** (`gap 41.01 ms`, accept `2.960`) |
| Post-Ready Runtime JIT | `44` stock compiles | **`0`** |

## 2. Official `benchmarks/suite`, `fn_acceptance.py`, and `kl_ppl_gate` (`Opt-In #34/#35`, `0` JIT)

| Check | Result (`0` Invalid Sends) |
|---|---|
| `benchmarks/suite` Decode (`4K / 131K` on; `off`) | **`146.8 / 156.6 tok/s`** (`off`: `108.5 / 109.1 tok/s`) |
| `benchmarks/suite` Exact `262K` (`on / off`, cold TTFT) | **`145.9 / 113.9 tok/s`** (`53.0 s`) |
| `benchmarks/suite` Cold Prefill (`10K / 100K / 262K`) | **`4,648 / 5,052 / 4,939 tok/s`** |
| Needles (`262K` & `131K`) | **`23/23` at `262K` + `10/10` at `131K`** (`0` invalid) |
| `fn_acceptance.py` (`7/7` smoke + `8 MP`) | **`7/7` PASS**, `8 MP` PASS (`579.0 MiB` free) |
| `kl_ppl_gate` vs Stock `3.0.2.5` (`8993711`) | **`0.000000` KL**, `+0.0000%` dPPL, `8/8` greedy AR exact, **`0` flips > 1.00** |
