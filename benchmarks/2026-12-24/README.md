# Merlin 3.0.3.2 and 3.0.3.3 bench cards — measured 2026-12-23 and 2026-12-24

One model gets a 3.0.3.2 card on RTX 3090 (220 W, P2P, vLLM 0.35.0) at the shipped defaults: **Muse Glimmer 1.5 30B**, new in 3.0.3.2, on two and four cards. What changed is in the [changelog](../../docs/CHANGELOG.md#merlin-3032).

One model gets a 3.0.3.3 card: **Hy4.1 Flash**, new in 3.0.3.3, on four cards ([changelog](../../docs/CHANGELOG.md#merlin-3033)).

Every other model keeps its latest dated card until a new card is measured: [3.0.3.1](../2026-12-21/README.md), [3.0.3.0](../2026-12-14/README.md), [3.0.2.5](../2026-12-06/README.md), [3.0.2.4](../2026-12-04/README.md), [3.0.2.3](../2026-11-27/README.md), [3.0.2.2](../2026-11-21/README.md) or [3.0.2.1](../2026-11-12/README.md). GPU layouts and every tested and untested row: [hardware](../../docs/merlin/hardware-matrix.md) and [all profiles](../../docs/merlin/hardware-profiles.md).

| card | GPUs | compared with |
|---|---|---|
| [Muse Glimmer 1.5 30B](Muse-Glimmer-1.5-30B-BENCH-CARD.md) | 2 and 4 | new lane; no earlier card |
| [Hy4.1 Flash](Hy4.1-Flash-BENCH-CARD.md) (3.0.3.3) | 4 | new lane; no earlier card |
