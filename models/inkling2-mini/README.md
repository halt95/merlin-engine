# Inkling 2 Mini — experimental profiles

Status: **experimental**. Only the three RTX 3090 profiles have measured figures:
`inkling2-mini-tp1-spec-3090` (the [one-card bench card](benchmarks/2026-11-27/BENCH-CARD.md)),
`inkling2-mini-tp2-3090` (the [two-card bench card](benchmarks/2026-11-27/TP2-BENCH-CARD.md)) and
`inkling2-mini-tp4-3090` (the [four-card bench card](benchmarks/2026-11-27/TP4-BENCH-CARD.md)), all 3.0.2.3;
this README makes no quality, residency or host-tier qualification claim.

Source: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
Pinned commit: `ed40e7da625f594fc9c4990f5f66be24873c22d7`.
Release checksum manifest: [`checkpoint.sha256`](checkpoint.sha256) (the Hub's file hashes at that commit).

Install and serve: `./setup.sh --model inkling2-mini` (download, verify, start), or `merlin pull inkling2-mini` then
`merlin serve inkling2-mini <folder>`. Both pick the profile by card count: 1, 2 or 4 x RTX 3090 take
`inkling2-mini-tp1-spec-3090`, `inkling2-mini-tp2-3090` or `inkling2-mini-tp4-3090`; 1, 2 or 4 x 48 GB Ada take the
untested `*-48g-sm89` rows. `--tp N` or `GPUS=` narrows the layout, `--profile` names any profile (the two other
one-card 3090 rows are named only), and the two- and four-card rows serve the native 1M context by default (below). `./setup.sh --model inkling2-mini --swarm` is accepted by
the installer and the launcher on the two- and four-card 3090 rows (`inkling2-mini-tp2-3090`, `inkling2-mini-tp4-3090`) and refused on every
other Inkling row while its cap is provisional. On those two rows the swarm is experimental and off by default (the 24-session cap is tested on the four-card row and untested on the two-card row)
(the default stays 8 sessions), and it needs the KV host cache at 12 GiB per rank (12 GiB per rank passed the four-card 24-seat run; two cards stalled).
The 24-seat qualification run passed on four cards (floor 706 MiB against the 524 MiB bar, `repo_fix` x24 168.3 tok/s, `tool_loop` x24 124.9 tok/s, no stall) and stalled on two (a `tool_loop` x24 engine stall and a 508 MiB floor), so the four-card cap is tested and two cards stay untested at 24.
The embedding table stays in host RAM and its host RAM need has not been measured; the download is about
19 GiB (18.8 GiB).

Four untested rows are named only: no automatic path ever picks them, with or without `--tp`, `GPUS=` or `merlin doctor`, and
setup's layout menu never lists them. Run one by naming it with `--profile`:

```bash
venv/bin/merlin serve inkling2-mini <folder> --profile inkling2-mini-tp4-3090-nop2p    # 4 x RTX 3090 without P2P, NCCL
venv/bin/merlin serve inkling2-mini <folder> --profile inkling2-mini-tp2-3090-nop2p    # 2 x RTX 3090 without P2P, NCCL
venv/bin/merlin serve inkling2-mini <folder> --profile inkling2-mini-tp4-3090-seats16  # 4 x RTX 3090 with P2P, 16 seats
venv/bin/merlin serve inkling2-mini <folder> --profile inkling2-mini-tp2-3090-seats16  # 2 x RTX 3090 with P2P, 16 seats
```

A `-nop2p` row is its sibling with the interconnect off (NCCL, no PCIe all-reduce word); a host without peer access that does not
name it still gets the one-card default. A `-seats16` row is its sibling at 16 seats (same pin and pool, wider CUDA-graph ladder).
`--swarm` is refused on all four (their KV host-tier caps stay provisional).

The named profiles are defined in
[`tools/merlin/profiles/inkling2-mini.json`](../../tools/merlin/profiles/inkling2-mini.json).
Their context limits, byte budgets and concurrency caps are provisional
configuration values, not measured capacity guarantees.

The configuration requests BF16 activations, FP8 E4M3 target KV, host
embeddings and full-vocabulary DSpark drafting with BF16 draft KV. Default
reasoning effort is medium. Individual profiles differ in layout, memory
placement and admission limits; consult the registry for each profile.

Three profiles have a public benchmark card, and none of the cards qualifies its profile. On one RTX 3090
(`inkling2-mini-tp1-spec-3090`) the model fits a 164,666-token KV pool since 3.0.2.4 (138,982 in 3.0.2.3 and in the bench card below; no 262K context on one card). On two RTX 3090
(`inkling2-mini-tp2-3090`) the pool is 1,146,340 tokens at the 12.1e9 B pin and the 1M served context (3.0.2.4; the 3.0.2.3 bench
card read 1,052,074 at 262K context): three 262K and six 131K sessions held at once on the card. On four (`inkling2-mini-tp4-3090`) it is
2,971,967 tokens at the 16e9 B pin, chunk 4,096 and 1M context (2,747,953 on the bench card at 262K context and chunk 2,048; 2,591,296 at
262K and chunk 4,096), with the same sessions held on the card. By the engine replay the pools hold 4 and 9 requests of 262K and 7 and 16 of
131K (earlier docs said 8 and 19). All serve 8 MP images, and the model always reasons (no thinking-off row). The two multi-card
rows serve the checkpoint's native 1,048,576-token context by default (superseding the 262,144 default of 3.0.2.3) at the same pins as before, with up to four images per prompt and a long-prefill threshold of 512 tokens: one 1M request on two
cards, two on four. Since 3.0.2.4 the 1M draft RoPE rows are computed per step and the block tables are ring tables, so the 1M
context no longer takes extra memory per card and holds the image floor at the served pins (measured: floor minimum 930 MiB on two
cards and 1,306 MiB on four, bar 524; four 8 MP images pass; bitwise match 6 of 6). The earlier opt-in recipe, a lowered `KV_BYTES`
(`11350000000` on two cards, `14950000000` on four), is retired. To serve 262,144 tokens instead, put `MAXLEN=262144` in front of the serve
command (an optional override only: since the host-tier fix the KV host tier keeps `sconv_tail` and the ring block tables on, so the tier no longer
needs it and the 262K pool is the same size, 1,052,074 tokens on two cards, with the tier on; the host-tier fix is not fully qualified, see Known limits in the [CHANGELOG](../../docs/CHANGELOG.md#known-limits)). On four cards chunk 4,096 (prefill and TTFT up about 10 %) moved decode by -0.69 % at 4K and -0.40 % at 136K against chunk 2,048
(band 1 %), with needles 17 of 17. The PCIe all-reduce (`MERLIN_INKLING2_PCIE_IPC_AR=1`) is on by default on the two multi-card 3090 rows (`MERLIN_INKLING2_PCIE_IPC_AR=0` opts out): the release-build quality panel passed (GSM8K-200 194/200, needles all found, images correct), two-card output is value-identical to NCCL, and four-card output is not bit-identical to it (reduction order); at temperature 0 that can change the tokens picked (one short release-smoke prompt looped on four cards with it on and finished with it off; both finished at the served sampling defaults), so set `MERLIN_INKLING2_PCIE_IPC_AR=0` when four-card greedy output must match NCCL. No other profile has a card. Hardware qualification must cover pool fit, residency, restoration, output quality, vision, streaming and a fresh install before a profile is labelled tested.

`inkling2-mini-tp1-spec-3090`, `inkling2-mini-tp2-3090` and `inkling2-mini-tp4-3090` are labelled testing (bench card
measured; kernel parity qualification pending); every other profile is untested. `inkling2-mini-tp1-spec-48g-sm89`,
`inkling2-mini-tp2-48g-sm89` and `inkling2-mini-tp4-48g-sm89` are for one, two and four 48 GB Ada cards (L40S, RTX 6000 Ada,
modified RTX 4090 48 GB). Every pin and pool figure on them is an estimate, and no 48 GB card has run the model. In 3.0.2.3
the one-card Ada row serves eight slots at a 2,048-token chunk, the two Ada multi-card rows keep P2P on by default but accept
P2P off (NCCL forced, the PCIe all-reduce forced off), and the FP8 KV decode on sm_89 uses the hardware E4M3 conversion. In 3.0.2.4 the
Ada two- and four-card rows take their 3090 siblings' launch words: the native 1M served context, the
PCIe all-reduce (`MERLIN_INKLING2_PCIE_IPC_AR=1` with P2P on; P2P off forces it off), the long-prefill threshold 512, and chunk 4,096 on
the four-card row. All of it is carried untested: no Ada hardware has run any of it (see the
[hardware matrix](../../docs/merlin/hardware-matrix.md)).

**Calibrated FP8 KV scales (opt-in, untested).** Put `KV_SCALES=<sidecar.json>` in front of the serve command (it sets
`MERLIN_INKLING2_KV_SCALES`) to serve with per-layer K and V FP8 scales instead of unit scale. The sidecar is made offline by
`tools/inkling2_kv_calibrate.py`, which boots the model in BF16 KV, drives real-text traffic at depth and merges the
per-rank dumps (`serve`, `traffic` and `merge` subcommands; run `python tools/inkling2_kv_calibrate.py --help`). The launcher
checks the sidecar against the checkpoint and prints a note. The scales have not been run on hardware against unit scale, and
with no sidecar the launch plan is unchanged.

The upstream card declares Apache-2.0 and links a separate
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/)
(last updated July 15, 2026; read November 21, 2026). The AUP states use
conditions and downstream responsibilities, restrictions on harmful and
unlawful uses, and disclosure obligations. Preserve both references; this
page makes no claim about their legal interaction.
The Apache-2.0 text and a notice are in [`licenses/`](licenses/).
