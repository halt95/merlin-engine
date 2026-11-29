# Inkling 2 Mini — experimental profiles

Status: **experimental; setup withheld**. Only the three RTX 3090 profiles have measured figures:
`inkling2-mini-tp1-spec-3090` (the [one-card bench card](benchmarks/2026-11-27/BENCH-CARD.md)),
`inkling2-mini-tp2-3090` (the [two-card bench card](benchmarks/2026-11-27/TP2-BENCH-CARD.md)) and
`inkling2-mini-tp4-3090` (the [four-card bench card](benchmarks/2026-11-27/TP4-BENCH-CARD.md)), all 3.0.2.3;
this README makes no quality, residency or host-tier qualification claim.

Source: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
Pinned commit: `ed40e7da625f594fc9c4990f5f66be24873c22d7`.
The release checksum manifest is pending.

The named profiles are defined in
[`tools/merlin/profiles/inkling2-mini.json`](../../tools/merlin/profiles/inkling2-mini.json).
Their context limits, byte budgets and concurrency caps are provisional
configuration values, not measured capacity guarantees. The profiles are
withheld from automatic selection.

The configuration requests BF16 activations, FP8 E4M3 target KV, host
embeddings and full-vocabulary DSpark drafting with BF16 draft KV. Default
reasoning effort is medium. Individual profiles differ in layout, memory
placement and admission limits; consult the registry for each profile.

Three profiles have a public benchmark card, and none of the cards qualifies its profile. On one RTX 3090
(`inkling2-mini-tp1-spec-3090`) the model fits a 138,982-token KV pool (no 262K context on one card). On two RTX 3090
(`inkling2-mini-tp2-3090`) the pool is 1,052,074 tokens at the 12.1e9 B pin: three 262K and six 131K sessions held at once.
On four (`inkling2-mini-tp4-3090`) it is 2,747,953 tokens at the 16e9 B pin, with the same sessions held. All serve 8 MP
images, and the model always reasons (no thinking-off row). The two multi-card rows serve 262,144 tokens by default and
up to four images per prompt, with a long-prefill threshold of 512 tokens; the checkpoint's native 1,048,576-token context is
an opt-in at a lower KV pin (`MAXLEN=1048576` with `KV_BYTES=11350000000` on two cards, `14950000000` on four: one 1M
request on two cards, two on four), because the 1M-sized draft RoPE table and block tables take 0.7 to 1.0 GiB more per
card and break the image floor at the served pin. The PCIe all-reduce (`MERLIN_INKLING2_PCIE_IPC_AR=1`) is on by default on the two multi-card 3090 rows (`MERLIN_INKLING2_PCIE_IPC_AR=0` opts out): the release-candidate quality panel passed (GSM8K-200 194/200, needles all found, images correct), two-card output is value-identical to NCCL, and four-card output is not bit-identical to it (reduction order). The four-card 4,096-token chunk is not shipped. No other profile has a card. Hardware qualification must cover pool fit, residency, restoration, output quality, vision, streaming and a fresh
install before a profile is labelled tested.

`inkling2-mini-tp1-spec-3090`, `inkling2-mini-tp2-3090` and `inkling2-mini-tp4-3090` are labelled testing (bench card
measured; kernel parity qualification pending); every other profile is untested. `inkling2-mini-tp1-spec-48g-sm89`,
`inkling2-mini-tp2-48g-sm89` and `inkling2-mini-tp4-48g-sm89` are for one, two and four 48 GB Ada cards (L40S, RTX 6000 Ada,
modified RTX 4090 48 GB). Every pin and pool figure on them is an estimate, and no 48 GB card has run the model. In 3.0.2.3
the one-card Ada row serves eight slots at a 2,048-token chunk, the two Ada multi-card rows keep P2P on by default but accept
P2P off (NCCL and the PCIe all-reduce forced off), and the FP8 KV decode on sm_89 uses the hardware E4M3 conversion; all
untested on Ada hardware (see the [hardware matrix](../../docs/merlin/hardware-matrix.md)).

The upstream card declares Apache-2.0 and links a separate
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/)
(last updated July 15, 2026; read November 21, 2026). The AUP states use
conditions and downstream responsibilities, restrictions on harmful and
unlawful uses, and disclosure obligations. Preserve both references; this
page makes no claim about their legal interaction.
