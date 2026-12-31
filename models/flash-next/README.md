# Qwen3.8-Flash-Next on 4× RTX 3090

Qwen3.8-Flash-Next at its full 262K context on four RTX 3090s, with vision, tool calls and cached agent follow-ups, behind one OpenAI-compatible endpoint. Recipe 3.0.0; Merlin 3.0.3.4 serves it on vLLM 0.35.0.

- **Hardware:** four headless RTX 3090s (24 GB) with PCIe peer-to-peer. Other cards: see [hardware](../../docs/merlin/hardware-matrix.md).
- **Checkpoint:** [halt95/Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) (about 115 GiB), built on Qwen's model with Intel's AutoRound INT4 experts and RadixArk's FP8 PLE table.
- **Install:** [SETUP](../../docs/SETUP.md), then:

```bash
./setup.sh --model flash-next                        # installs, downloads and serves
venv/bin/merlin serve flash-next <checkpoint-dir>   # later, by hand
```

## Numbers

Merlin 3.0.3.4, 4× RTX 3090 (220 W, PCIe Gen4), thinking on at reasoning effort medium ([bench card, 2026-12-30](../../benchmarks/2026-12-30/Flash-Next-BENCH-CARD.md)):

| Measurement | Result |
|---|---|
| Decode, 4K / 131K / 262K prompt | 197 / 197 / 177 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 7,154 / 8,646 / 8,644 tok/s |
| 8 agents × 16K conversations, thinking on | 712 tok/s |
| KV pool (Merlin 3.0.3.4) | 980,346 tokens printed at boot |

Earlier cards are in [benchmarks/](../../benchmarks). Check a card's engine version before comparing numbers.

## Quick start

Install Merlin as in [SETUP](../../docs/SETUP.md), then from the repository root:

```bash
venv/bin/hf download halt95/Qwen3.8-Flash-Next-W4A16-Merlin --revision cec53e9f90e5995b81691604ec0b32191debf797 --local-dir ~/models/Flash-Next-Merlin
TREE="$PWD" VENV="$PWD/venv" CACHE_ROOT="$PWD/.vllm-cache" \
  models/flash-next/serve.sh ~/models/Flash-Next-Merlin
```

Wait for `Application startup complete` and a KV pool line of `980,346 tokens`. The endpoint defaults to `127.0.0.1:8000`; set `VLLM_API_KEY` if exposing it with `HOST=0.0.0.0`.

The host needs about 96 GB RAM (the checkpoint carries a host-resident embedding table) and at least 1 GB `/dev/shm`.

## Defaults

| Setting | Value |
|---|---|
| Layout | TP2 × PP2 with expert parallel |
| Context | 262,144 tokens |
| Speculative decoding | MTP K=3; with fewer than 8 seats (`SEQS`) the draft head runs on the last two cards only, and the start takes a little longer |
| KV | FP8, 980,346-token pool (886,980 without the drafter) |
| Vision | 8 MP per image, up to 42 images (a served default, not a limit) |
| Template | Froggeric's `froggeric-qwen-v22.5.jinja` |

Named-only: `--profile fn-quad-3090-seats16` (16 seats, 980,346-token pool, run with short requests only; +35.2 % throughput at 16 streams against the 8-seat row, measured for 3.0.2.4). The 20 GB and eight-card rows are listed in [hardware](../../docs/merlin/hardware-matrix.md); the 8 × RTX 3090 rows are community-reported and stay untested ([report](../../benchmarks/2026-12-08-sm86-untested/Flash-Next-8x3090-community-BENCH-CARD.md)).

## Options

| Option | Effect |
|---|---|
| `VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS=0` | Keep every prompt step at 1,024 tokens. By default they grow to 2,048 while nobody decodes, for a lone request from about 4,100 new tokens on |
| `--spec dflash2` | DFlash2 drafter instead of MTP: measured on 4 × 3090, untested on other GPUs, where the start says so (run `./setup.sh --model flash-next --spec dflash2` first). On 3.0.3.4 one request writes about 3 to 10 % faster than with MTP when thinking is on (203.9 against 197.1 tok/s at 4K, 181.9 against 177.4 at 262K); eight agents at once are about 3 to 4 % slower ([bench card, section 9](../../benchmarks/2026-12-30/Flash-Next-BENCH-CARD.md)). KV pool on four cards: 850,443 tokens |
| `--kv-ram-cache 64g` | Experimental host-RAM tier for evicted prefix KV. Smallest size with MTP on 4 × 3090: `8g`; with DFlash2: `48g` |
| `--swarm` | Experimental: up to 24 sessions instead of 8; needs the cache at `48g` or more |
| `--ple int6` | INT6 PLE table: 38.74 GiB host RAM instead of 47.68 GiB |
| `--ple-store disk` | Experimental: embedding table read from NVMe, frees about 47.7 GiB RAM for about 2 % slower decode |
| `--context 512k` | Experimental YaRN past 262K (picks the smallest factor from 1.5, 2, 4) |
| `CHAT_TEMPLATE=<path>` | Serve another template; empty serves the checkpoint's own |
| `AUTO_TOPO=1` | On a host that is not the reference one, read the GPU topology and set the card order and P2P/NCCL variables; falls back to the fixed settings on any doubt. More than four GPUs: pick four by UUID with `CUDA_VISIBLE_DEVICES` |

Details of every flag: [serving](../../docs/how-to-serve.md) and [features](../../docs/features.md).

## Talk to it

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "flash-next", "messages": [{"role": "user", "content": "Hello!"}]}'
```

- Thinking is on by default. A short `max_tokens` can end inside the reasoning; send `"chat_template_kwargs": {"enable_thinking": false}` to turn it off.
- Keep `reasoning_effort`, `enable_thinking` and the `tools` list the same across a conversation, and send assistant turns back with their `reasoning` and `tool_calls`, so the prefix cache keeps hitting.
- Check health with a real generation, not `/v1/models`, which can answer after the engine has died.
- Out of memory at boot: look for other GPU processes or a display server on the cards. Host OOM kill: not enough RAM for the host-resident tables. `Bus error` at boot: `/dev/shm` too small. Import failures: a stray `vllm/` directory shadows the engine.
- Empty reply with `finish_reason: "length"`: thinking used the output budget; raise `max_tokens` or turn thinking off. Empty reply with `finish_reason: "stop"` and zero tokens: retry once.

## Known limits

- A custom KV pool must stay larger than the per-request context limit plus scheduling overhead.
- Measured on one reference 4× RTX 3090 host; other hardware is untested or community-validated.
- The container and Proxmox LXC routes are not re-qualified on the 0.35 tree ([container](../../container/README.md)).

## Documentation

[Serving](../../docs/how-to-serve.md) | [Features](../../docs/features.md) | [Hardware](../../docs/merlin/hardware-matrix.md) | [Changelog](../../docs/CHANGELOG.md) | [Benchmarks](../../benchmarks)

## Credits

Qwen ([Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)), Intel ([AutoRound INT4 experts](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)), RadixArk ([FP8 PLE table](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)), [CoolShades](https://github.com/CoolShades) (idle-power report), brandon-nuttall (local-argmax mixin, community rows), mgabor3141, DominikBucko ([MTP INT4 packing recipe](https://github.com/DominikBucko/qwen38-flash-next-2x3090)), the [`peakcrosser7` Flash-Next branch](https://github.com/peakcrosser7/vllm/commits/release/qwen38next_offload), aikitoria's open-kernel-module patch (P2P on consumer Ampere) and Zagitta's [gpu-unlock](https://github.com/Zagitta/gpu-unlock). Upstream vLLM fixes are credited in the commit messages and in `NOTICE`.

## License

Code in this repository: Apache-2.0 ([LICENSE](../../LICENSE)); the vLLM fork is Apache-2.0 with the modified files listed in `NOTICE`. Model weights carry the Qwen Community License 1.0 ([`licenses/`](licenses)); they are not part of this repository.
