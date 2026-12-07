# Merlin 3.0.2.5 bench card — measured 2026-12-06/07

One model was re-benched on 3.0.2.5: **Qwen4-35B-A3B** on two and four RTX 3090 (220 W, P2P, vLLM 0.33.0) at the shipped defaults (DFlash2), beside the 3.0.2.4 build measured the same way.

Hy4 Flash keeps its [3.0.2.3 card](../2026-11-27/Hy4-Flash-BENCH-CARD.md). 3.0.2.5 turns on its sparse decode, sparse prefill and E4M3 fold kernels on 4× RTX 3090 (by brandon-nuttall). A four-card A/B against the old kernels: one-stream step +8.1 %, 8 streams +13.9 %, 32K prefill +32.5 %, GSM8K-100 98 against 99, lowest free VRAM 682 MiB per card; greedy output differs from 3.0.2.4.

Every other model keeps its card from [3.0.2.4](../2026-12-04/README.md), [3.0.2.3](../2026-11-27/README.md), [3.0.2.2](../2026-11-21/README.md) or [3.0.2.1](../2026-11-12/README.md).

| card | GPUs | compared with |
|---|---|---|
| [Qwen4-35B-A3B](Qwen4-35B-A3B-BENCH-CARD.md) | 2 and 4 | the 3.0.2.4 build in the same session; the published [3.0.2.4 card](../2026-12-04/Qwen4-35B-A3B-BENCH-CARD.md) |
