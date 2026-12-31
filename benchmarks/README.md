<!-- Modified by the Merlin project; see NOTICE. -->
# Bench list

Every release's bench card, newest first. Cards up to 2026-10-12 come from the earlier per-model repositories
(qwen38-flash-next-3090s, qwen38-27b-3090s, Swift1.5-qwen38-flash-next-3090s) and are unchanged apart from their file
names, which now carry the checkpoint so cards from the same day sit side by side, and a historical-switch note on
two 2026-10-12 cards.

| date | card | release |
|---|---|---|
| 2026-12-30 | [Merlin 3.0.3.4](2026-12-30/README.md) | Merlin 3.0.3.4 (vLLM 0.35; new cards for the Qwen3.8 Flash-Next family, Hy4.1 Flash, Muse Glimmer 1.5, NemoChonk Nano, Nemotron 3.5 Super VL, Ornith 1.5, the Qwen3.8-27B family and the Qwen4 family; every other model keeps its latest dated card) |
| 2026-12-24 | [Merlin 3.0.3.3: Hy4.1 Flash](2026-12-24/Hy4.1-Flash-BENCH-CARD.md) | Merlin 3.0.3.3 (vLLM 0.35; Hy4.1 Flash new in 3.0.3.3 on four RTX 3090; every other model keeps its 3.0.3.2 or earlier card) |
| 2026-12-24 | [Merlin 3.0.3.2: Muse Glimmer 1.5 30B](2026-12-24/README.md) | Merlin 3.0.3.2 (vLLM 0.35; Muse Glimmer new in 3.0.3.2 on two and four RTX 3090; every other model keeps its 3.0.3.1 or earlier card) |
| 2026-12-21 | [Merlin 3.0.3.1: NemoChonk Nano 95B-A7B and ThinkingCap-Qwen4-35B-A3B](2026-12-21/README.md) | Merlin 3.0.3.1 (vLLM 0.35; NemoChonk new in 3.0.3.1 on four and three RTX 3090; ThinkingCap-Qwen4-35B-A3B on four and two; Qwen4-35B-A3B and the abliterated pack keep their 3.0.3.0 cards, as does every other model) |
| 2026-12-14 | [Merlin 3.0.3.0: Qwen4-35B-A3B and Qwen4-35B-A3B-abliterated](2026-12-14/README.md) | Merlin 3.0.3.0 (vLLM 0.35; both Qwen4 lanes on the rotated pack, four and two RTX 3090, DFlash2 and MTP, FP8 and BF16 PLE builds; every other lane keeps its 3.0.2.5 or earlier card) |
| 2026-12-06 | [Merlin 3.0.2.5: re-measured lanes](2026-12-06/README.md) | Merlin 3.0.2.5 (vLLM 0.33; Qwen4-35B-A3B re-run on four and two RTX 3090, DFlash2 and MTP, plus the shipped DFlash2 defaults; Hy4 Flash quad kernel A/B for the new sparse defaults; every other lane keeps its 3.0.2.4 or earlier card) |
| 2026-12-04 | [Merlin 3.0.2.4: re-measured lanes](2026-12-04/README.md) | Merlin 3.0.2.4 (vLLM 0.33; Qwen4-35B-A3B new, on four and two RTX 3090, single runs; Hy4 Flash quad speed changes against the previous row; every other lane keeps its 3.0.2.3 or earlier cards) |
| 2026-11-27 | [Merlin 3.0.2.3: re-measured lanes](2026-11-27/README.md) | Merlin 3.0.2.3 (vLLM 0.33; Flash-Next and Hy4 Flash re-run, Inkling 2 Mini on one, two and four cards, the rest carried from 3.0.2.2 and 3.0.2.1) |
| 2026-11-21 | [Merlin 3.0.2.2: re-measured lanes](2026-11-21/README.md) | Merlin 3.0.2.2 (vLLM 0.33; four lanes re-run, the rest carried from 3.0.2.1 after a spot check) |
| 2026-11-12 | [Merlin 3.0.2.1: all checkpoints](2026-11-12/README.md) | Merlin 3.0.2.1 (vLLM 0.33; measured 2026-11-09 to 2026-11-12 UTC) |
| 2026-11-04 | [Merlin 3.0.2: all checkpoints](2026-11-04/README.md) | Merlin 3.0.2 (vLLM 0.33; Swift1.5, Swift1.5-Huihui and ThinkingCap run 2026-11-05) |
| 2026-11-02 | [Merlin 3.0.1: all checkpoints](2026-11-02/README.md) | Merlin 3.0.1 (measured with gpu-unlock plus P2P) |
| 2026-10-20 | [Merlin 3.0.0: all checkpoints](2026-10-20/README.md) | Merlin 3.0.0 (one engine for every checkpoint) |
| 2026-10-12 | [Flash-Next v2.5.2](2026-10-12/Flash-Next-BENCH-CARD.md) | qwen38-flash-next-3090s v2.5.2 |
| 2026-10-12 | [Swift1.5-Huihui](2026-10-12/Swift1.5-Huihui-BENCH-CARD.md) | qwen38-flash-next-3090s v2.5.3 |
| 2026-10-12 | [Qwen3.8-27B v1.3.0](2026-10-12/Qwen3.8-27B-BENCH-CARD.md) | qwen38-27b-3090s v1.3.0 |
| 2026-10-12 | [ThinkingCap (v1.3.0 profile)](2026-10-12/ThinkingCap-BENCH-CARD.md) | qwen38-27b-3090s v1.3.0 |
| 2026-10-06 | [Flash-Next v2.5.1](2026-10-06/Flash-Next-BENCH-CARD.md) | qwen38-flash-next-3090s v2.5.1 |
| 2026-10-06 | [Swift1.5 on v2.5.1](2026-10-06/Swift1.5-BENCH-CARD.md) | Swift1.5-qwen38-flash-next-3090s v2.5.1 |
| 2026-10-05 | [Flash-Next v2.5.0 (superseded by v2.5.1; history, in the 3.0.1 tree)](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.1/benchmarks/2026-10-05/Flash-Next-BENCH-CARD_OLD.md) | qwen38-flash-next-3090s v2.5.0 |
| 2026-09-27 | [Swift1.5 on v2.2.0](2026-09-27/Swift1.5-BENCH-CARD.md) | Swift1.5-qwen38-flash-next-3090s v2.2.0 |
| 2026-09-26 | [Qwen3.8-27B v1.0.0](2026-09-26/Qwen3.8-27B-BENCH-CARD.md) | qwen38-27b-3090s v1.0.0 |
| 2026-09-25 | [Qwen3.8-27B, earlier three-patch build](2026-09-25/Qwen3.8-27B-BENCH-CARD.md) | qwen38-27b-3090s (pre-1.0) |
| 2026-09-24 | [Flash-Next v2.2.0](2026-09-24/Flash-Next-BENCH-CARD.md) | qwen38-flash-next-3090s v2.2.0 |
| 2026-09-17 | [Flash-Next v2 qualification](2026-09-17/Flash-Next-BENCH-CARD.md) | qwen38-flash-next-3090s v2.0.1 |
| 2026-09-08 | [Flash-Next production reference](2026-09-08/Flash-Next-BENCH-CARD.md) | qwen38-flash-next-3090s (v1) |
| 2026-09-05 | [Flash-Next production reference](2026-09-05/Flash-Next-BENCH-CARD.md) | qwen38-flash-next-3090s (v1) |
