# Inkling 2 Mini — experimental profiles

Thinking Machines' Inkling 2 Mini (official checkpoint, pinned commit `ed40e7da625f594fc9c4990f5f66be24873c22d7`, ~19 GiB download) on 1, 2 or 4 x RTX 3090. **Experimental**: the three 3090 profiles have bench cards from 3.0.2.3, not measured again since although 3.0.3.4 sets the memory up differently; none qualifies its profile; every other profile is untested.

```bash
./setup.sh --model inkling2-mini                    # download, verify, serve
merlin pull inkling2-mini && merlin serve inkling2-mini <folder>
```

Both pick the profile by card count.

Links: [Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · bench cards [1 card](../../benchmarks/2026-11-27/Inkling-2-Mini-BENCH-CARD.md), [2 cards](../../benchmarks/2026-11-27/Inkling-2-Mini-TP2-BENCH-CARD.md), [4 cards](../../benchmarks/2026-11-27/Inkling-2-Mini-TP4-BENCH-CARD.md) · [checksums](checkpoint.sha256)

## Rows

Defined in [`tools/merlin/profiles/inkling2-mini.json`](../../tools/merlin/profiles/inkling2-mini.json); context limits, byte budgets and caps are provisional configuration, not capacity guarantees.

| Profile | Hardware | Status |
|---|---|---|
| `inkling2-mini-tp1-spec-3090` | 1 x RTX 3090 | testing |
| `inkling2-mini-tp2-3090` | 2 x RTX 3090, 1M context | testing |
| `inkling2-mini-tp4-3090` | 4 x RTX 3090, 1M context | testing |
| `inkling2-mini-tp1-spec-48g-sm89`, `-tp2-48g-sm89`, `-tp4-48g-sm89` | 1, 2, 4 x 48 GB Ada (L40S, RTX 6000 Ada, 4090 48 GB) | ⚫ untested |
| `inkling2-mini-tp4-3090-nop2p`, `inkling2-mini-tp2-3090-nop2p` | 4 or 2 x RTX 3090 without P2P (NCCL), named only | ⚫ untested |
| `inkling2-mini-tp4-3090-seats16`, `inkling2-mini-tp2-3090-seats16` | 4 or 2 x RTX 3090, 16 seats, named only | ⚫ untested |
| two other one-card 3090 rows | named only | ⚫ untested |

Named-only rows are never picked automatically; run one with `--profile`, e.g. `venv/bin/merlin serve inkling2-mini <folder> --profile inkling2-mini-tp4-3090-nop2p`.
Config: BF16 activations, FP8 E4M3 KV, host embeddings, full-vocabulary DSpark drafting with BF16 draft KV, reasoning effort medium (the model always reasons), 8 MP images.

## Options

| Option | Effect |
|---|---|
| `--tp N`, `GPUS=` | Narrow the layout |
| `--profile ID` | Name any row |
| `MAXLEN=262144` | Put directly before `HOST=` in the serve command to serve 262,144 tokens instead of the 1M default on the two- and four-card rows (optional override; the 262K pool is the same size) |
| `--swarm` | Experimental, off by default (8 sessions). Accepted on the two- and four-card 3090 rows only, 24 sessions, needs the KV host cache at 12 GiB per rank. On two cards 24 agents run to the end: in our test on 2026-12-29 none of 4,546 steps took longer than half a second. Refused on every other row |
| `MERLIN_INKLING2_PCIE_IPC_AR=0` | Opt out of the PCIe all-reduce (on by default on the two multi-card 3090 rows); four-card greedy output is not bit-identical to NCCL, so set it when that must match |
| `KV_SCALES=<sidecar.json>` | Calibrated per-layer FP8 KV scales from `tools/inkling2_kv_calibrate.py` (untested on hardware) |
| `MERLIN_KV_PROMPT_TAIL_TOKENS=0` | Turns off what lets another question about the same text use the prefix cache. On by default (`128`) on two RTX 3090 with P2P |
| `MERLIN_KV_TIER_INKLING_ANSWER_UNITS=1` | **Off by default.** With the KV RAM cache on, a finished request also stores a restore unit at the end of its answer, so a follow-up turn that extends the previous prompt and answer restores the answer tokens too. With it off the stored unit stops at the end of the prompt, so the answer of the previous turn is recomputed. Not part of a release gate |

## Known limits

- No quality, residency or host-tier qualification claim; the embedding table stays in host RAM and its RAM need is unmeasured.
- Every 48 GB Ada figure is an estimate; no Ada card has run the model.
- Another question about a text that was just read is usually answered from the prefix cache. Sometimes it isn't, and the whole text is computed again. The answer is right, only slower. On two RTX 3090 with P2P this now happens mainly when the first question was longer than 128 tokens.
- Long counts: asked to count to 1,500 straight away, without its thinking part and with eight requests at once, it repeated a number or jumped back in 17 of 120 replies, once or several times, and then went on correctly (two RTX 3090, 2026-12-30). It happened with and without drafts, and with 16-bit KV too. We haven't found the cause.
- No video: the checkpoint's processor takes pictures only.
- Known limits by release: [CHANGELOG](../../docs/CHANGELOG.md). Other cards: [hardware](../../docs/merlin/hardware-matrix.md).

## Licence

The upstream card declares Apache-2.0 and links a separate [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/); preserve both references. Text and notice in [`licenses/`](licenses).
