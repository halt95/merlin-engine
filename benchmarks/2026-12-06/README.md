# Merlin 3.0.2.5 bench card — measured 2026-12-06

One lane was re-benched on 3.0.2.5: **Qwen4-35B-A3B** on four and two RTX 3090 (220 W, P2P on, vLLM 0.33.0), DFlash2 and MTP side by side against the 3.0.2.4 tree measured the same way. The card also gives the shipped DFlash2 defaults (two cards: 10 seats, 4,096 chunk; four cards: 4,096 chunk), measured separately.

Hy4 Flash keeps its older card. In 3.0.2.5 its `hy4flash-quad-3090` row turns on sparse decode, decode graphs, sparse prefill and the E4M3 fold by default (GitHub #21, brandon-nuttall). A separate four-card kernel A/B read: one-stream step +8.1 %, eight streams +13.9 %, 32K prefill +32.5 %, GSM8K 98 against 99, lowest 8 MP free room 682 MiB; greedy output differs from 3.0.2.4.

Every other lane keeps its card from [3.0.2.4](../2026-12-04/README.md), [3.0.2.3](../2026-11-27/README.md), [3.0.2.2](../2026-11-21/README.md) or [3.0.2.1](../2026-11-12/README.md).

| card | checkpoint | GPUs | compared with |
|---|---|---|---|
| [Qwen4-35B-A3B](Qwen4-35B-A3B-BENCH-CARD.md) | Qwen4-35B-A3B | 4 and 2 | the 3.0.2.4 tree in the same session, and the [3.0.2.4 card](../2026-12-04/Qwen4-35B-A3B-BENCH-CARD.md) |
