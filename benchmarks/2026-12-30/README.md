# Merlin 3.0.3.4 bench cards — measured 2026-12-29 to 2026-12-31

New cards for the models that start differently in 3.0.3.4, on RTX 3090 (220 W, P2P unless the card says otherwise, vLLM 0.35.0) at the shipped defaults. What changed is in the [changelog](../../docs/CHANGELOG.md#merlin-3034).

Decode figures at 100K tokens and more on cards from before 3.0.3.0 were read too high, on Flash-Next by about 14 % at 262K: the server decoded the whole prompt again after the first token, and several steps reached the client as one.

Every other model keeps its latest dated card until a new card is measured: [3.0.3.3 and 3.0.3.2](../2026-12-24/README.md), [3.0.3.1](../2026-12-21/README.md), [3.0.3.0](../2026-12-14/README.md), [3.0.2.5](../2026-12-06/README.md), [3.0.2.4](../2026-12-04/README.md), [3.0.2.3](../2026-11-27/README.md), [3.0.2.2](../2026-11-21/README.md) or [3.0.2.1](../2026-11-12/README.md).

| card | GPUs | compared with |
|---|---|---|
| [Hy4.1 Flash](Hy4.1-Flash-BENCH-CARD.md) | 4 | [3.0.3.3, 2026-12-24](../2026-12-24/Hy4.1-Flash-BENCH-CARD.md) |
| [NemoChonk Nano 95B-A7B](NemoChonk-Nano-95B-A7B-BENCH-CARD.md) | 4 | [3.0.3.1, 2026-12-21](../2026-12-21/NemoChonk-Nano-95B-A7B-BENCH-CARD.md) |
| [Flash-Next](Flash-Next-BENCH-CARD.md) | 4 | [3.0.2.3, 2026-11-27](../2026-11-27/Flash-Next-BENCH-CARD.md) |
| [Muse Glimmer 1.5 30B](Muse-Glimmer-1.5-30B-BENCH-CARD.md) | 2 and 4 | [3.0.3.2, 2026-12-23](../2026-12-24/Muse-Glimmer-1.5-30B-BENCH-CARD.md) |
| [Ornith 1.5](Ornith-1.5-BENCH-CARD.md) | 4 | [3.0.2.2, 2026-11-21](../2026-11-21/Ornith-1.5-BENCH-CARD.md) |
| [Nemotron 3.5 Super VL](Super-VL-BENCH-CARD.md) | 4 | [3.0.2.1, 2026-11-12](../2026-11-12/Super-VL-BENCH-CARD.md) |
| [Qwen4-35B-A3B](Qwen4-35B-A3B-BENCH-CARD.md) | 2 and 4 | [3.0.3.0, 2026-12-14](../2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md) |
| [Qwen3.8-27B](Qwen3.8-27B-BENCH-CARD.md) | 2 and 4 | [3.0.2.1, 2026-11-12](../2026-11-12/Qwen3.8-27B-BENCH-CARD.md) and [3.0.2.2, 2026-11-21](../2026-11-21/Qwen3.8-27B-BENCH-CARD.md) |
| [Swift1.5](Swift1.5-BENCH-CARD.md) | 4 | [3.0.2.1, 2026-11-12](../2026-11-12/Swift1.5-BENCH-CARD.md) |
| [Swift1.5-Huihui](Swift1.5-Huihui-BENCH-CARD.md) | 4 | [3.0.2.1, 2026-11-12](../2026-11-12/Swift1.5-Huihui-BENCH-CARD.md) |
| [Qwen4-35B-A3B-abliterated](Qwen4-35B-A3B-abliterated-BENCH-CARD.md) | 2 and 4 | [3.0.3.0, 2026-12-14](../2026-12-14/Qwen4-35B-A3B-abliterated-BENCH-CARD.md) |
| [ThinkingCap-Qwen4-35B-A3B](ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md) | 2 and 4 | [3.0.3.1, 2026-12-21](../2026-12-21/ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md) |
| [ThinkingCap](ThinkingCap-BENCH-CARD.md) | 2 and 4 | [3.0.2.1, 2026-11-12](../2026-11-12/ThinkingCap-BENCH-CARD.md) and [3.0.2.2, 2026-11-21](../2026-11-21/ThinkingCap-BENCH-CARD.md) |

