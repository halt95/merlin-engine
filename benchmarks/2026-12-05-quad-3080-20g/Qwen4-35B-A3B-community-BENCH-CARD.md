# Qwen4-35B-A3B — community bench card, 2026-12-05: 4 x RTX 3080 20 GB (modded), quad P2P

> **Provenance.** Community contribution by [brandon-nuttall](https://github.com/brandon-nuttall) (GitHub #25), not maintainer measurements. Host: Supermicro Super Server,
> 1 x AMD EPYC 7282 (16 C / 32 T), 123 GiB RAM, Ubuntu 26.04.1, kernel 7.0.0-43-generic.
> 4 x modded RTX 3080 20 GB (GA102, PCI ID `10de:2206`, vBIOS 94.02.27.00.14), 225 W cap, PCIe Gen4 x16,
> no NVLink, all-pairs P2P `OK` (`nvidia-smi topo -p2p r`). Driver 615.71.09 open kernel modules built as
> `/lib/modules/.../updates/p2p/nvidia.ko` with the dynamic-BAR1 P2P patch (`nv_dynbar1_*` parameters;
> noon-at-cgn/geforce-dynbar1-p2p). Engine: Merlin **3.0.2.4**
> (vLLM 0.33.0, release wheel `vllm-0.33.0+merlin3.0.2.4.a322f0ac20-cp313-cp313-linux_x86_64.whl`,
> sha256 `e33c7366d9725531d4e34c17923281b89eb9642a5d04c76d6413412bf50416b6`, tag commit `e66e53b`).
> Served with `merlin serve` on row **`fn-qwen4-35b-quad-20g-sm86`** (TP2 x PP2 + EP, 8 seats, MTP K=3,
> FP8 KV from the checkpoint's own `qsa_kv_scales.json`, `max_model_len` 1,048,576), P2P on, 48 GiB RAM KV
> tier. Checkpoint: [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin),
> pinned revision `837652da19ca08c076e4a3e83402cffa3fbc29ff`, 92 files, 42.28 GiB, FP8 PLE table.
> Streams are client-timed; raw `rows.jsonl` and `report.json` retained by the contributor.
>
> **Co-tenancy (read the figures with this).** The endpoint was live and also serving other clients
> throughout: 0–2 concurrent requests from them, not a quiet host. This is the suite's
> "measure what is running now" mode, not a lab run, and the numbers should be read against the
> 4 x RTX 3090 reference row with that in mind.

## 1. Single-stream decode ladder

T=0, a needle prompt at depth with the image, every send a cold prefill (cache salt); thinking on <= 256
tokens, thinking off = the answer-plus-summary task (natural stop, <= 1,024 tokens); 3 sends per cell, each
cell the median of the valid sends. tok/s = tokens after the first streamed event / time from the first to
the last event.

| prompt tokens | thinking | decode tok/s | ITL ms | tokens/event | TTFT s | valid | completion tokens |
|---|---|---|---|---|---|---|---|
| 4,058 | on | 177.4 | 14.91 | 2.74 | 0.55 | 3/3 | 255-256 |
| 130,398 | on | 151.6 | 17.19 | 2.74 | 14.99 | 3/3 | 137-224 |
| 4,116 | off | 146.8 | 14.88 | 2.18 | 0.59 | 3/3 | 335-442 |
| 130,456 | off | 109.4 | 19.83 | 2.16 | 14.85 | 3/3 | 344-473 |

## 2. Exact 262K

Exactly 261,888 prompt tokens with a 128-token output cap, both thinking modes, one stream, 3 sends with one
cache salt (send 1 cold); each send uses a different prompt text.

| prompt tokens | thinking | tok/s (median) | sends, tok/s | ITL ms | tokens/event | cold TTFT s | exact |
|---|---|---|---|---|---|---|---|
| 261,888 | on | 154.7 | 153.6-158.0 | 18.97 | 2.84 | 45.6 | yes |
| 261,888 | off | 123.7 | 121.6-149.8 | 18.81 | 2.37 | 44.4 | yes |

## 3. Cold prefill

| prompt tokens | prefill | TTFT s |
|---|---|---|
| 10,169 | 6802 tok/s | 1.49 |
| 101,857 | 6102 tok/s | 16.69 |
| 261,888 | 5738 tok/s | 45.64 |

One cold send per depth (8 tokens out at 10K and 100K). The 262K row is the cold thinking-on send of
section 2: prompt tokens / time to first token.

## 4. Time to first token

3 cold sends per depth, 8 tokens out, thinking on: the median time from the request to the first streamed
token event, and the prompt tokens per second of that interval.

| prompt tokens | TTFT s | prefill tok/s | valid |
|---|---|---|---|
| 4,056 | 0.70 | 5815 | 3/3 |
| 130,396 | 21.79 | 5984 | 3/3 |

## 5. Needle panel

Single-occurrence needles (the code appears once in the prompt, 55 % into the haystack), an image in the
prompt, thinking off, greedy, a fresh cache salt per request, sent one at a time.

| depth | planned | completed-valid | completion yield | exact pass (of valid) | Wilson 95 % CI | legacy pass | incomplete/invalid | prompt tokens (min-max) |
|---|---|---|---|---|---|---|---|---|
| 262,144 | 23 | 23 | 100 % | 23 | 85.7-100.0 % | 23 | 0 | 258,606-258,606 |
| 131,072 | 10 | 10 | 100 % | 10 | 72.2-100.0 % | 10 | 0 | 130,653-130,653 |

Thinking on: 17 of 17 responses carried reasoning. Thinking off: 0 of 42 carried reasoning. Invalid sends in
the whole run: 0.

## 6. Boot, KV pool and memory (measured)

| figure | measured on this host |
|---|---|
| Boot to `merlin: Ready` (fresh service start, warm page cache) | 360 s |
| KV pool read at boot | **3,389,862 tokens** (848 blocks; 3.23 x 1M-token concurrency) — equal to the row's replay estimate |
| KV pin | 12,005,146,624 B per card (the row's `kv_cache_memory`) |
| GPU memory after boot | 17,095 / 17,055 / 18,921 / 18,921 MiB of 20,480 MiB (TP2xPP2, asymmetric stages) |
| Host RAM | ~20 GiB PLE table + token embedding, 48 GiB KV RAM tier (`--kv-ram-cache 48g`) |
| Cards | 4 x RTX 3080 20 GB, 225 W each, PCIe Gen4 x16, P2P all-pairs OK |

## 7. Row acceptance gates (all four met)

| gate | result |
|---|---|
| Boot at the row's KV pin with the engine pool equal to the replay figure | met: 3,389,862 tokens |
| A 1M-context request | met: 1,047,025 prompt tokens, correct needle answer, 232.1 s, 0 preemptions |
| 3 x 262K resident, separately | met: 3 concurrent 261,025-token requests, all 200, correct answers, 125.9 s wall, **0 preemptions** before/after |
| A Qwen 4 smoke (effort high, tools, image) | met: **7 of 7** — thinking on at effort high (66 reasoning tokens), thinking off by keyword and by effort (0 reasoning tokens), tool call (`get_weather {"city": "Berlin"}`), streamed tool call, streamed chat (`finish: stop`), image order number `Q-8842-XK` |

## 8. Coverage of this card

| figure | status |
|---|---|
| Decode at 4K and 131K, thinking on and off | Measured 2026-12-05, 3 sends per cell |
| Exact 262K row, both thinking modes | Measured 2026-12-05, 3 sends each |
| Cold prefill 10K / 102K / 262K | Measured 2026-12-05, one send per depth |
| TTFT 4K / 131K | Measured 2026-12-05, 3 sends per depth |
| Needle panel 262K (23) and 131K (10) | Measured 2026-12-05, 100 % exact |
| Boot, pool, VRAM, 1M request, 3 x 262K residency | Measured 2026-12-05 |
| GSM8K, MMLU, a paired quality panel against BF16 | Not run |
| 8 MP image floor, 16K/136K prefill rows, 8-agent overlap, sessions held at once | Not run |
| 32K and 262K thinking-off throughput rows, real-text decode | Not run |
| DFlash2 (`--spec dflash2`), `--swarm`, the 2-card rows, every other row | Not run |
| MTP-off identity against MTP-on | Not measured |
