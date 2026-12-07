# Qwen3.8-Flash-Next on 4× RTX 3090

Qwen3.8-Flash-Next at its full 262K context on four RTX 3090s, with vision, tool calls and cached agent follow-ups, behind one OpenAI-compatible endpoint. Recipe 3.0.0 on vLLM 0.33.0.

- **Hardware:** four headless RTX 3090s (24 GB) with PCIe peer-to-peer. Other cards: see the [hardware matrix](../../docs/merlin/hardware-matrix.md).
- **Checkpoint:** [halt95/Qwen3.8-Flash-Next-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin) (about 115 GiB).
- **Install:** [release/README.md](../../release/README.md), then:

```bash
./setup.sh --model flash-next
merlin serve flash-next <checkpoint-dir>
```

![Qwen3.8-Flash-Next on 4× RTX 3090, Merlin 3.0.2.3 at a glance](docs/images/flashnext-merlin-3.0.2.3-summary.png)

## Numbers

Merlin 3.0.2.3, 4× RTX 3090 (220 W, PCIe Gen4), thinking on at reasoning effort medium ([bench card, 2026-11-27](benchmarks/2026-11-27/BENCH-CARD.md)):

| Measurement | Result |
|---|---|
| Decode, 4K / 131K / 262K prompt | 178 / 196 / 204 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,605 / 7,013 / 6,818 tok/s |
| 8 agents × 16K conversations, thinking on | 606 tok/s |
| KV pool | 924,993 tokens |

Earlier cards: [2026-11-12](benchmarks/2026-11-12/BENCH-CARD.md) (3.0.2.1), [2026-11-04](benchmarks/2026-11-04/BENCH-CARD.md) (3.0.2), [2026-11-02](benchmarks/2026-11-02/BENCH-CARD.md) (3.0.1), [2026-10-20](benchmarks/2026-10-20/BENCH-CARD.md) (3.0.0).

## Quick start

Build with the shared 0.33 installer ([release/README.md](../../release/README.md)), then from the repository root:

```bash
venv/bin/hf download halt95/Qwen3.8-Flash-Next-W4A16-Merlin --revision cec53e9f90e5995b81691604ec0b32191debf797 --local-dir ~/models/Flash-Next-Merlin
TREE="$PWD" VENV="$PWD/venv" CACHE_ROOT="$PWD/.vllm-cache" \
  models/flash-next/serve.sh ~/models/Flash-Next-Merlin
```

Wait for `Application startup complete` and check `GPU KV cache size: 924,993 tokens`. The endpoint defaults to `127.0.0.1:8000`; set `VLLM_API_KEY` if exposing it with `HOST=0.0.0.0`. See [health checks](docs/reference.md#check-its-working) and [troubleshooting](docs/reference.md#troubleshooting).

The host needs about 96 GB RAM (the checkpoint carries a host-resident n-gram embedding table) and at least 1 GB `/dev/shm`.

## Defaults

| Setting | Value |
|---|---|
| Layout | TP2 × PP2 with expert parallel |
| Context | 262,144 tokens |
| Speculative decoding | MTP K=3 |
| KV | FP8, pool of 924,993 tokens |
| Vision | 8 MP per image (`IMG_CAP_PX=8388608`), up to 42 images; a served default, not an enforced limit |
| Prefix checkpoint | on (`--enable-mamba-shared-prefix-checkpoint`) |
| Template | Froggeric's [`froggeric-qwen-v22.5.jinja`](../qwen38-27b/templates/froggeric-qwen-v22.5.jinja) |

## Options

| Option | Effect |
|---|---|
| `--spec dflash2` | DFlash2 instead of MTP on the three qualified 4 × 3090 P2P rows; +5-18 % decode, 815,203-token pool (run `./setup.sh --model flash-next --spec dflash2` first) |
| `--kv-ram-cache 64g` | experimental host-RAM tier for evicted prefix KV; MTP only; smallest size on 4 × 3090 is `8g` |
| `--swarm` | experimental: up to 24 sessions instead of 8; needs the cache at 48g or more |
| `--ple-store disk` | experimental: embedding table read from NVMe, frees about 47.7 GiB host RAM for about 2 % slower decode |
| `--ple int6` | INT6 PLE table: 38.74 GiB host RAM instead of 47.68 GiB (`./setup.sh --model flash-next --ple int6`) |
| `--context 512k` | experimental YaRN past 262K |
| `CHAT_TEMPLATE=<path>` | serve another template; empty serves the checkpoint's own |
| `VLLM_RECOVERSSM_PP_SPLIT_RECV=1`, `VLLM_MERLIN_PP_DECODE_BALANCE=1` | optional engine switches, off by default |

Supported rows, sizing and limits: [3.0.1 options](docs/reference.md#merlin-301-options), [3.0.2 options](docs/reference.md#merlin-302-options), [Context size](docs/reference.md#context-size-302), [How to serve](../../docs/how-to-serve.md#the-ple-table-on-nvme-experimental). The container and Proxmox LXC recipes ([container](../../container/README.md), [LXC](docs/reference.md#proxmox-lxc)) are not re-qualified on the 0.33 tree.

## Talk to it

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "flash-next", "messages": [{"role": "user", "content": "Hello!"}]}'
```

- Thinking is on by default. A short `max_tokens` can end inside the reasoning; send `"chat_template_kwargs": {"enable_thinking": false}` to turn it off.
- Keep `reasoning_effort`, `enable_thinking` and the `tools` list the same across a conversation, and send assistant turns back with their `reasoning` and `tool_calls`, so the prefix cache keeps hitting.
- If a reply comes back empty with `finish_reason: "stop"` and zero tokens, retry once.

## Known limits

- A custom KV pool must stay larger than the per-request context limit plus scheduling overhead.
- Cache-hit figures were measured with MTP off.
- Measured on one reference 4× RTX 3090 host; other hardware is untested or community-validated.
- More: [known behaviours](docs/reference.md#known-behaviours-of-the-qwen38-flash-next-architecture-in-vllm).

## Documentation

[CHANGELOG.md](CHANGELOG.md) | [docs/reference.md](docs/reference.md) | [docs/topology-selector.md](docs/topology-selector.md) | [docs/history.md](docs/history.md)

## Credits

Qwen ([Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)), Intel
([AutoRound INT4 experts](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)), RadixArk
([FP8 PLE table](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)), [CoolShades](https://github.com/CoolShades)
(idle-power report), brandon-nuttall (local-argmax mixin), mgabor3141
(club-3090 [discussion](https://github.com/noonghunna/club-3090/discussions/1572) report), DominikBucko
([MTP INT4 packing recipe](https://github.com/DominikBucko/qwen38-flash-next-2x3090)), the
[`peakcrosser7` Flash-Next branch](https://github.com/peakcrosser7/vllm/commits/release/qwen38next_offload) behind vLLM
[model-support](https://github.com/vllm-project/vllm/pull/53896) and [PLE-offload](https://github.com/vllm-project/vllm/pull/53899) contributions, aikitoria's open-kernel-module patch (P2P on consumer Ampere), and Zagitta's [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module (its NVIDIA firmware is personal-use and not shipped; proposed by [Sudzpel](https://github.com/Sudzpel)). Upstream vLLM fixes are credited in the commit messages, in `NOTICE` and in [the full credit list](docs/reference.md#credit).

## License

Code in this repository: Apache-2.0 (the repository's `LICENSE`); the vLLM fork is Apache-2.0 with the modified files listed in `NOTICE`. Model weights, including the quantised derivatives credited above, carry the Qwen Community License 1.0 ([`licenses/LICENSE.qwen-community-1.0`](licenses/LICENSE.qwen-community-1.0)); they are not part of this repository.
