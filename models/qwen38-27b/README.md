# Qwen3.8-27B and ThinkingCap on 1, 2 or 4× RTX 3090

Qwen3.8-27B and its [ThinkingCap](../thinkingcap/README.md) fine-tune (W4A16, AWQ int4 body) at full 262K context with vision, tools, FP8 E4M3 KV and MTP K=4, on the Merlin engine (vLLM 0.35.0), recipe 3.0.0.

- **Hardware:** 2× or 4× RTX 3090 24 GB with P2P (measured); one card takes 4 MP images.
- **Checkpoints:** [halt95/Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin) (Apache-2.0) and [halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin) (BottleCap AI's fine-tune; [weights licence](#license); an independent derivative, not endorsed by BottleCap AI or Qwen).
- **New machine:** `git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh --model 27b` (or `27b-thinkingcap`) installs Merlin, downloads and checks the pack and starts the server ([SETUP](../../docs/SETUP.md)).
- **Serve:** `merlin serve 27b <dir>` with Merlin installed; manual route in Quick start. Both checkpoints answer as `qwen38-27b` on port 8100, reasoning effort `medium` by default.

| Profile | Launchers |
|---|---|
| Qwen3.8-27B | [TP2](serve.sh), [TP4](serve-tp4.sh) |
| ThinkingCap | [TP2](../thinkingcap/serve.sh), [TP4](../thinkingcap/serve-tp4.sh) |

## Numbers

4× RTX 3090 (220 W, PCIe Gen4) with P2P, thinking on at medium. TP2 is the Merlin 3.0.3.4 card ([2026-12-30](../../benchmarks/2026-12-30/Qwen3.8-27B-BENCH-CARD.md), measured 2026-12-31); TP4 is the Merlin 3.0.3.4 card too (measured 2026-12-31); 1 card is the Merlin 3.0.2.1 card ([2026-11-12](../../benchmarks/2026-11-12/Qwen3.8-27B-BENCH-CARD.md)).

| Measurement | TP4 (3.0.3.4) | TP2 (3.0.3.4) | 1 card (3.0.2.1) |
|---|---|---|---|
| Decode, 4K / 131K / 262K prompt | 313 / 290 / 238 tok/s | 245 / 186 / 141 tok/s | 131 / 102 / 75 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 3,903 / 3,042 / 2,098 tok/s | 2,329 / 1,691 / 1,123 tok/s | 1,234 / 891 / 587 tok/s |
| 8 agents × 16K, thinking on / off | 951 / 936 tok/s | 723 / 665 tok/s | n/a |
| KV pool | 1,989,326 tokens | 817,926 tokens | 271,506 tokens |

## What you need

Two or four 24 GB RTX 3090s (one for the single-card row), Linux x86_64 and the 0.35 environment from [SETUP](../../docs/SETUP.md). The tested numbers use P2P; without it `merlin serve 27b <dir> --tp 2` picks the no-P2P row (untested). Host-resident embeddings need about 2.4 GiB of extra pinned host RAM. Other hardware: [hardware](../../docs/merlin/hardware-matrix.md).

## Quick start

From the repository root:

```bash
HF_HUB_DISABLE_TELEMETRY=1 venv/bin/hf download halt95/Qwen3.8-27B-W4A16-Merlin --revision 7a0af39f63dd4fb0733c23d3ec126762074a503f --local-dir ./ckpt
(cd ckpt && sha256sum -c ../models/qwen38-27b/checkpoint.sha256)
# For ThinkingCap, see ../thinkingcap/README.md.

# Explicitly select the launchers' 8 MP default:
MAX_PIXELS=8388608 MODEL=$PWD/ckpt models/qwen38-27b/serve.sh        # or serve-tp4.sh
```

The server listens on `127.0.0.1:8100` (`HOST=0.0.0.0` exposes it; set `VLLM_API_KEY` then). A fresh compile cache takes several minutes. Wait for `Application startup complete` (pool 817,926 tokens on TP2, 1,989,326 on TP4), then send a real generation; do not use `/v1/models` as a health check.

```bash
curl http://127.0.0.1:8100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b","messages":[{"role":"user","content":"Explain a stack and a queue."}]}'
```

## Options

| Option | Effect |
|---|---|
| `--kv-ram-cache SIZE` | Experimental host-RAM tier for evicted prefix KV; smallest size `9g` (1 card), `10g` (2), `12g` (4) |
| `--swarm` | Experimental: up to 32 sessions instead of 24 on four cards, with the cache at `48g` |
| `P2P=off` | No-P2P row (untested) |
| `MAX_PIXELS` | Per-image pixel cap, default 8,388,608 (a served default: a client raising it per request can run the engine out of memory) |
| `SPEC_K=3` or `1` | MTP draft length instead of 4 |
| `CHAT_TEMPLATE=<path>` | Another template; default is Froggeric's [`froggeric-qwen-v22.5.jinja`](templates/froggeric-qwen-v22.5.jinja) |

Per request: `"chat_template_kwargs": {"reasoning_effort": "medium"}` (`xhigh` too) or `{"enable_thinking": false}`; a short `max_tokens` can end inside the reasoning. Up to 64 images per prompt. Other settings: [serving](../../docs/how-to-serve.md).

## Known limitations

- Tested on one setup: 4× RTX 3090 at 220 W, PCIe Gen4 x16, with P2P. Other cards and no-P2P rows are untested.
- 20 GB cards (RTX 3080 20GB, RTX A4500, RTX 4000 Ada) have two- and four-card rows, untested ([hardware](../../docs/merlin/hardware-profiles.md)); 12 GB and 16 GB cards are refused. Windows is WSL2 only, untested.
- The container route is unqualified for this release.
- On TP4 a long prefill slows other sessions' decode and delays new sessions' first token; the KV RAM cache does not change that.
- Changing `FLASHINFER_SM8X_FP8_SMALLQ`, `SPEC_K` or prefix-cache reuse can change output at near-tied tokens; changing `--limit-mm-per-prompt` needs a fresh compile cache (`VLLM_CACHE_ROOT`).

## What's new in v1.3.0

Historical release notes for vLLM 0.30: see the [changelog](../../docs/CHANGELOG.md).

## Documentation

[Serving](../../docs/how-to-serve.md) | [Hardware](../../docs/merlin/hardware-matrix.md) | [Changelog](../../docs/CHANGELOG.md)

## Credits

Qwen ([Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)), philbert ([AWQ int4 base checkpoint](https://huggingface.co/philbert440/Qwen3.8-27B-W4A16-AWQ)), BottleCap AI ([ThinkingCap-Qwen3.8-27B](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B)), [vLLM](https://github.com/vllm-project/vllm) and lucifer1004 ([uniform multi-token decode](https://github.com/vllm-project/vllm/pull/47979)), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [compressed-tensors](https://github.com/vllm-project/compressed-tensors), froggeric ([chat templates](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)), aikitoria's open-kernel-module patch, Zagitta's [gpu-unlock](https://github.com/Zagitta/gpu-unlock) and [CoolShades](https://github.com/CoolShades).

## License

Code here: Apache-2.0 ([LICENSE](../../LICENSE)). The checkpoint `halt95/Qwen3.8-27B-W4A16-Merlin` is Apache-2.0 like its bases ([`licenses/`](licenses)). The ThinkingCap checkpoint is not: its licence is in [ThinkingCap](../thinkingcap/README.md#license).
