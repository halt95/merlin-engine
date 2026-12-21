# Merlin 3.0.3.1 bench cards — release build, measured 2026-12-21

Two models get 3.0.3.1 cards on RTX 3090 (220 W, P2P, vLLM 0.35.0) at the shipped defaults: **NemoChonk Nano 95B-A7B**, new in 3.0.3.1, on four cards, and **ThinkingCap-Qwen4-35B-A3B**, its first card, on two and four cards. What changed is in the [changelog](../../docs/CHANGELOG.md#merlin-3031).

**Qwen4-35B-A3B** and **Qwen4-35B-A3B-abliterated** are carried lanes in 3.0.3.1: they keep their [3.0.3.0 cards](../2026-12-14/README.md), and the 3.0.3.1 check of their step time against 3.0.3.0 is reported in the release notes.

Every other model keeps its latest dated card until a new card is measured: [3.0.3.0](../2026-12-14/README.md), [3.0.2.5](../2026-12-06/README.md), [3.0.2.4](../2026-12-04/README.md), [3.0.2.3](../2026-11-27/README.md), [3.0.2.2](../2026-11-21/README.md) or [3.0.2.1](../2026-11-12/README.md). GPU layouts and every tested and untested row: [hardware](../../docs/merlin/hardware-matrix.md) and [all profiles](../../docs/merlin/hardware-profiles.md).

| card | GPUs | compared with |
|---|---|---|
| [ThinkingCap-Qwen4-35B-A3B](ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md) | 2 and 4 | new lane; the default pack has its own [3.0.3.0 card](../2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md) |
| [NemoChonk Nano 95B-A7B](NemoChonk-Nano-95B-A7B-BENCH-CARD.md) | 4 | new lane; no earlier card |
