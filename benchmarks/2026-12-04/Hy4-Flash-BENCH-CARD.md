# Hy4 Flash — Merlin 3.0.2.4 bench card, 2026-12-04

> **Provenance.** Maintainer measurements on the reference host: 4 x RTX 3090 at 220 W with P2P enabled (aikitoria's open-gpu-kernel-modules P2P driver) and Zagitta's gpu-unlock, PCIe Gen4, no NVLink. Streams are client-timed; drivers, raw streams and boot logs are not published.
> Engine: Merlin 3.0.2.4 on vLLM 0.33.0 (release wheel `0.33.0+merlin3.0.2.4.a322f0ac20`), measured on 2026-12-04 (UTC) on trees of the 3.0.2.4 line taken before the final release commit. No CUDA, C++ or Rust file differs between the measured trees and the release; the other later changes were not audited line by line against this run for this card.
> This is a speed A/B card, not a full re-run of the 3.0.2.3 card: one session of three boots of the `hy4flash-quad-3090` row (`./setup.sh --model hy4flash`, launcher `tools/merlin/launch.py --profile hy4flash-quad-3090`; TP2 × PP2 × DCP2, DFly2 K=3, FP8 KV `fp8_ds_mla`, text only; served default thinking effort `high`), in the order previous row, new row, previous row again. The previous row is the row as it was in 3.0.2.3 (same code base, without the settings and kernels below); its second boot is the control and shows the run-to-run band. Decode comparisons use medians of three sends.
> The 3.0.2.4 row differs from the 3.0.2.3 row by the changes listed in the release changelog: a sparse MLA decode clamp under DCP, a RoPE cache, fused residual and shared-expert paths, and the long-prefill workspace (`MERLIN_HY4_PREFILL_WORKSPACE=1`, the indexer logits cap raised from 16 to 64 MiB without extra VRAM). The run measured these together; it does not separate their parts. The single-push DCP-IPC combine is on in both arms, because the tree already carried it; its own on/off speed A/B was run separately (section 5) and read a loss, and it ships on. The two opt-in switches `MERLIN_HY4_SPARSE_SPLIT_32` and `MERLIN_HY4_TARGET_ARGMAX` are off in both arms.
> Checkpoint: [halt95/Hy4-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin). Every other figure of the [3.0.2.3 card](../2026-11-27/Hy4-Flash-BENCH-CARD.md) is carried forward unchanged and was not re-measured on 3.0.2.4 (section 5).

## 1. Speed against the previous row

All three boots served the same pool (609,398 tokens, 2.32× at 262K context; the boot context was 262,144), K=3 DFly2, effort `high`, chunk 1024. Rows: one stream = a 3,840-token prompt, 256 tokens out, thinking on, median of 3 sends; 8 agents = eight simultaneous 1,024-token prompts with 256 tokens out each, total tokens decoded by all eight / wall time (prefill included), one run of 8; TTFT = a cold 4,096-token and a cold 32,768-token prompt, 8 tokens out, median of 3 sends. The change is the new row against the mean of the two previous-row boots; the band is the spread between those two boots.

| figure | previous row, boot 1 | previous row, boot 2 (control) | 3.0.2.4 row | change | band |
|---|---|---|---|---|---|
| one stream, 3,840-token prompt, tok/s | 97.74 | 97.56 | 99.94 | +2.3 % | 0.2 % |
| 8 agents, 1,024-token prompts, total tok/s | 182.67 | 181.75 | 225.79 | +23.9 % | 0.5 % |
| TTFT, 4,096-token prompt, s | 2.414 | 2.397 | 1.916 | 20.4 % faster | 0.7 % |
| TTFT, 32,768-token prompt, s | 16.944 | 16.906 | 14.510 | 14.3 % faster | 0.2 % |

Every change is far outside its band. The speed gains are on the 8-agent row and on prefill; the one-stream gain is small. These absolute figures come from this run's own driver (a 3,840-token prompt, 256 tokens out, 262K boot) and are **not comparable with the ladder, 8-agent (eight 16K conversations) or cold-prefill tables of the [3.0.2.3 card](../2026-11-27/Hy4-Flash-BENCH-CARD.md)**; read the comparison inside this table only.

Tokens: the serial 4K-prompt decode of the previous row and the new row was compared token by token on three prompts, **bitwise identical** (0 of 3 differ), and so was the control boot against the first previous-row boot. (Concurrent waves of this model are nondeterministic run to run, so the 8-agent row is not a bitwise comparison.)

Tool-loop agent windows (information, not a bar): window throughput over the tool-loop workload at one agent 53.29 and 53.81 tok/s on the two previous-row boots against 56.24 on the new row (+5.0 %, band 1.0 %), and at eight agents 95.20 and 101.04 against 102.39 (+4.4 %, band 5.9 %: inside the band, so no change is claimed there).

## 2. Memory floor

Lowest free room per card counted as total minus used (the unit of the 524 MiB floor), sampled by nvidia-smi at 100 ms, over the load and warm-up windows: previous row 686 and 688 MiB on its two boots, **new row 708 MiB, pass (≥ 524)**. In the tool-loop windows (information) the lowest room was 664 to 666 MiB on the previous row and 686 to 688 MiB on the new row. The long-prefill workspace takes no extra VRAM (the logits cap rises inside the boot-reserved workspace).

## 3. Boot and pool

Both rows boot the same pool, 609,398 tokens (2.32× at 262K), as on the 3.0.2.3 card. Boot time was 346 s (previous row, first boot) and 372 s (new row); boot time is not a figure of this card.

## 4. Draft acceptance

Tokens per decode step, as the run's engine metrics read them, were the same on both rows: 2.65 (previous row, both boots) and 2.66 (new row) in the 4K one-stream decode, and 2.57, 2.56 and 2.52 in the 8-agent decode (one run each). The speed change is therefore not a change of the draft's acceptance.

## 5. Coverage of this card

| figure | status on 3.0.2.4 |
|---|---|
| One stream (3,840-token prompt), 8 agents (1,024-token prompts), TTFT at 4K and 32K, previous row against new row, bitwise tokens, memory floor | Measured 2026-12-04 (one session, three boots, control repeat) |
| Tool-loop agent windows, one and eight agents | Measured 2026-12-04 (information) |
| Decode ladder to 130K, exact 262K, cold prefill to 262K, 8 agents of 16K, 2 / 4 / 8 agents thinking off | Carried from the 2026-11-27 card, not re-measured |
| Real-text decode, sessions (2 × 262K, 4 × 131K), text needle panel, GSM8K-200 | Carried from the 2026-11-27 card, not re-measured |
| Single-push DCP-IPC combine on against off | Run separately on 2026-12-04, four cards: with the combine on, time per token at 4K was 5.8 % higher and draft acceptance 8.3 % lower (8.9 % lower at 8 agents); pool, floor and host RAM passed. The combine ships on because its quality gate passed; the figures on this card were measured with it on in both arms. |
| Per-change attribution of the speed gain | Not run (the changes were measured together) |
| `MERLIN_HY4_TARGET_ARGMAX=1` | Not run (off by default) |
| 8 MP images, image needle panel | Not applicable: the row is text only |
| 1M context, 8-card row (`hy4flash-octo-3090`), no-P2P and 16-seat rows | Not run / untested |

Other CPU load on the host: not recorded on these rows.
