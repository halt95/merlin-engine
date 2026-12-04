# Merlin 3.0.2.4 bench cards — measured 2026-12-04

Two lanes were benched on 3.0.2.4 on the reference host (4 x RTX 3090 at 220 W, P2P on; two RTX 3090 for the Qwen4-35B-A3B two-card row), on vLLM 0.33.0, on trees of the 3.0.2.4 line taken before the final release commit
(release wheel `vllm-0.33.0+merlin3.0.2.4.a322f0ac20`; no CUDA, C++ or Rust file differs between the measured trees and the release; the other later changes were not audited line by line against each run).
**Qwen4-35B-A3B is new in 3.0.2.4** and has a first card, with every figure a single run. **Hy4 Flash** has a speed A/B card for the quad row: its decode, 8-agent and
time-to-first-token changes against the previous row, with bitwise-identical tokens.
**Every other lane keeps its card from [3.0.2.3](../2026-11-27/README.md), [3.0.2.2](../2026-11-21/README.md) or [3.0.2.1](../2026-11-12/README.md), carried forward unchanged:
Qwen3.8-Flash-Next, Swift1.5, Swift1.5-Huihui, Qwen3.8-27B, ThinkingCap, Nemotron 3.5 Super VL, Ornith 1.5 and Inkling 2 Mini on one, two and four cards were not re-measured on 3.0.2.4.**
The Hy4 Flash figures of the 3.0.2.3 card that this release's card does not repeat (the ladder, exact 262K, cold prefill, 16K agents, GSM8K-200, sessions and needles) are carried too, and are not re-measured.
Inkling 2 Mini's KV pools in the README are the 3.0.2.4 re-pinned figures; its measured cells are the 3.0.2.3 cards.

The Qwen4-35B-A3B card has the single-stream decode at 4K and 128K with MTP on and off on four and two cards, draft acceptance, 8 streams, the 262K and 1M needles, GSM8K-300 paired against the BF16 checkpoint
with the teacher-forced reading, the KV pool and host-tier restore, 8 MP images and the memory floor on two cards, and the n-gram table on disk. It is not a full ladder (section 9 of the card lists what was not run).
Tensor parallel above 2 gave wrong output on the reference host and is refused for Qwen4 in this release; those arms are not on the card.
The Hy4 Flash card has the speed comparison, the bitwise token check and the memory floor.

| card | checkpoint | GPUs | compared with |
|---|---|---|---|
| [Qwen4-35B-A3B](Qwen4-35B-A3B-BENCH-CARD.md) | Qwen4-35B-A3B | 4 and 2 | first card of the lane; single runs, no earlier column |
| [Hy4 Flash](Hy4-Flash-BENCH-CARD.md) | Hy4 Flash | 4 | the previous quad row, same session (the [3.0.2.3 card](../2026-11-27/Hy4-Flash-BENCH-CARD.md) is the reference for every carried figure) |
