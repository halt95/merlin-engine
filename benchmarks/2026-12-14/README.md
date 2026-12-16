# Merlin 3.0.3.0 bench card — measured 2026-12-14

Two models were benched on 3.0.3.0, both on the rotated pack: **Qwen4-35B-A3B** and **Qwen4-35B-A3B-abliterated** (the Huihui model) on two and four RTX 3090 (220 W, P2P, vLLM 0.35.0) at the shipped defaults (DFlash2, FP8 KV, 24 seats, FP8 PLE table), beside the previous pack as measured on 2026-12-14 on the pre-release build (2 ×) and on an earlier tree of this release (quad); the same-tree comparison is the pooled A/B on the Qwen4-35B-A3B card.

The other lanes' 3.0.3.0 spot readings (Flash-Next, Hy4 Flash, Qwen3.8-27B) are in the [changelog's release bench](../../docs/CHANGELOG.md#3030-release-bench); they have no new card. Every other model keeps its card from [3.0.2.5](../2026-12-06/README.md), [3.0.2.4](../2026-12-04/README.md), [3.0.2.3](../2026-11-27/README.md), [3.0.2.2](../2026-11-21/README.md) or [3.0.2.1](../2026-11-12/README.md).

| card | GPUs | compared with |
|---|---|---|
| [Qwen4-35B-A3B](Qwen4-35B-A3B-BENCH-CARD.md) | 2 and 4 | the previous pack (2026-12-14 pre-release build, 2 ×; the pooled same-tree A/B); the [3.0.2.5 card](../2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md) |
| [Qwen4-35B-A3B-abliterated](Qwen4-35B-A3B-abliterated-BENCH-CARD.md) | 2 and 4 | the default rotated pack on the same cards |
