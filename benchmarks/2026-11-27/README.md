# Merlin 3.0.2.3 bench cards — measured 2026-11-27

Three lanes were benched on 3.0.2.3 on the reference host, on vLLM 0.33.0, on trees that carry this release's engine code;
the later non-comment engine changes are to the Inkling 2 Mini lane, to the Flash-Next launcher's handling of
`--spec` other than `mtp`, and for Hy4 Flash the router/down overlap fix (opt-in, not on by default), the logging of its stand-down and
switches on rows the card did not run; none changes what the measured rows serve; no CUDA, C++ or Rust file differs. The Inkling 2 Mini two- and four-card cards booted through
this release's launcher; the one-card card booted through the earlier card tree (same serving code). Every other lane keeps its card from
[3.0.2.1](../2026-11-12/README.md) or [3.0.2.2](../2026-11-21/README.md), carried forward.
Each card has the single-stream decode ladder, the exact 262K row (261,888 prompt tokens + 128 out), cold prefill, 8-agent
rows and GSM8K-200 where the layout runs them, then sessions held at once, 8 MP images, needle panels and real-text decode.
Inkling 2 Mini has one card per row (one, two and four RTX 3090).
The Flash-Next card covers the 4 x 24 GB row, the 4 x 20 GB row (emulated on 3090s) and the opt-in DFlash2 boot.

| card | checkpoint | GPUs | compared with |
|---|---|---|---|
| [Qwen3.8-Flash-Next](Flash-Next-BENCH-CARD.md) | Qwen3.8-Flash-Next | 4 x 24 GB; 4 x 20 GB (emulated); DFlash2 boot | 3.0.2.1 (2026-11-12), 3.0.2.2 (2026-11-21) |
| [Hy4 Flash](Hy4-Flash-BENCH-CARD.md) | Hy4 Flash | 4 | first card of the lane; the 3.0.2.2 changelog table as reference |
| [Inkling 2 Mini](Inkling-2-Mini-BENCH-CARD.md) | Inkling 2 Mini | 1 | first card of the lane |
| [Inkling 2 Mini, TP2](Inkling-2-Mini-TP2-BENCH-CARD.md) | Inkling 2 Mini | 2 | first card of the row |
| [Inkling 2 Mini, TP4](Inkling-2-Mini-TP4-BENCH-CARD.md) | Inkling 2 Mini | 4 | first card of the row |
