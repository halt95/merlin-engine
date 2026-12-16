# Qwen3.8-27B and ThinkingCap on 1, 2 or 4× RTX 3090

Qwen3.8-27B and its ThinkingCap fine-tune (W4A16, AWQ int4 body) at full 262K context with vision, tools, FP8 E4M3 KV and MTP K=4, on the Merlin engine (vLLM 0.35.0), recipe 3.0.0.

- **Hardware:** 2× or 4× RTX 3090 24 GB with P2P (measured); one card takes 4 MP images.
- **Checkpoints:** [halt95/Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/Qwen3.8-27B-W4A16-Merlin) (Apache-2.0) and [halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin) (BottleCap AI's reasoning fine-tune; [weights licence](#license); an independent quantised derivative, not published, reviewed or endorsed by BottleCap AI or Qwen).
- **Serve:** `merlin serve 27b <dir>` (install per [release/README.md](../../release/README.md); manual route in Quick start). Both checkpoints answer as `qwen38-27b` on port 8100, reasoning effort `medium` by default.

| Profile | Launchers |
|---|---|
| Qwen3.8-27B | [TP2](serve.sh), [TP4](serve-tp4.sh) |
| ThinkingCap | [TP2](../thinkingcap/serve.sh), [TP4](../thinkingcap/serve-tp4.sh) |

## Numbers

4× RTX 3090 (220 W, PCIe Gen4), thinking on at medium. TP4 is the Merlin 3.0.2.2 card ([2026-11-21](benchmarks/2026-11-21/BENCH-CARD.md)); TP2 and 1 card are the Merlin 3.0.2.1 card ([2026-11-12](benchmarks/2026-11-12/BENCH-CARD.md)).

| Measurement | TP4 (3.0.2.2) | TP2 (3.0.2.1) | 1 card (3.0.2.1) |
|---|---|---|---|
| Decode, 4K / 131K / 262K prompt | 316 / 296 / 267 tok/s | 248 / 197 / 160 tok/s | 131 / 102 / 75 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 3,903 / 3,023 / 2,118 tok/s | 2,345 / 1,687 / 1,117 tok/s | 1,234 / 891 / 587 tok/s |
| 8 agents × 16K, thinking on / off | 1,012 / 857 tok/s | 740 / 677 tok/s | n/a |
| GSM8K-200, thinking off | 195 | 194 | 194 |
| KV pool | 2,012,105 tokens | 817,926 tokens (826,689 on 3.0.2.x) | 271,506 tokens |

Earlier cards: [2026-11-04](benchmarks/2026-11-04/BENCH-CARD.md) (3.0.2), [2026-11-02](benchmarks/2026-11-02/BENCH-CARD.md) (3.0.1), [2026-10-20](benchmarks/2026-10-20/BENCH-CARD.md) (3.0.0, sessions held and 8 MP image panels).

## What you need

Two or four 24 GB RTX 3090s (one for the single-card row), Linux x86_64 and the shared 0.35 environment from [release/README.md](../../release/README.md) (it carries its own CUDA 13.0 toolkit). The tested numbers use P2P; without it `merlin serve 27b <dir> --tp 2` picks the no-P2P row, or run `P2P=off bash models/qwen38-27b/serve.sh` (RTX 3090 no-P2P rows are untested ⚫). Host-resident embeddings need about 2.4 GiB of extra pinned host RAM. Other hardware: [hardware matrix](../../docs/merlin/hardware-matrix.md).

## Quick start

Install per [release/README.md](../../release/README.md), then from the Merlin-engine repository root:

```bash
HF_HUB_DISABLE_TELEMETRY=1 venv/bin/hf download halt95/Qwen3.8-27B-W4A16-Merlin --revision 7a0af39f63dd4fb0733c23d3ec126762074a503f --local-dir ./ckpt
(cd ckpt && sha256sum -c ../models/qwen38-27b/checkpoint.sha256)
# Or download ThinkingCap (its weights have a separate licence):
HF_HUB_DISABLE_TELEMETRY=1 venv/bin/hf download halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin --revision 916246dd9059f3eee5d27b9c49b67f04bce363fb --local-dir ./ckpt-thinkingcap
(cd ckpt-thinkingcap && sha256sum -c ../models/thinkingcap/checkpoint.sha256)

# Explicitly select the launchers' 8 MP default:
MAX_PIXELS=8388608 MODEL=$PWD/ckpt models/qwen38-27b/serve.sh
MAX_PIXELS=8388608 MODEL=$PWD/ckpt models/qwen38-27b/serve-tp4.sh
MAX_PIXELS=8388608 MODEL=$PWD/ckpt-thinkingcap models/thinkingcap/serve.sh
MAX_PIXELS=8388608 MODEL=$PWD/ckpt-thinkingcap models/thinkingcap/serve-tp4.sh
```

Choose one launch command. The server listens on `127.0.0.1:8100`; `HOST=0.0.0.0` exposes it, so set `VLLM_API_KEY` then. A fresh compile cache takes several minutes. Wait for `Application startup complete` (expected pool 817,926 tokens on TP2 on 3.0.3.0, 826,689 on 3.0.2.x; 2,012,105 on TP4), then send a real generation; do not use `/v1/models` as a health check.

```bash
curl http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b","messages":[{"role":"user","content":"Explain the difference between a stack and a queue."}]}'
```

## Options

| Option | Effect |
|---|---|
| `--kv-ram-cache SIZE` | experimental host-RAM tier for evicted prefix KV; smallest size `9g` (1 card), `10g` (2), `12g` (4); RecoverSSM path only; see [SETUP](../../docs/SETUP.md) |
| `--swarm` | experimental: up to 32 sessions instead of 24 on the quad card, with the cache at 48g |
| `P2P=off` | no-P2P row (untested) |
| `MAX_PIXELS` | per-image pixel cap, default 8,388,608 (8 MP; a served default, not an enforced limit: a client raising it per request can run the engine out of memory) |
| `SERVED=` | served model name (default `qwen38-27b`) |
| `SPEC_K=3` / `SPEC_K=1` | MTP draft length instead of K=4 ([SPEC_K](docs/reference.md#spec_k)) |
| `CHAT_TEMPLATE=<path>` | another template; empty serves the checkpoint's own (default: Froggeric's [`froggeric-qwen-v22.5.jinja`](templates/froggeric-qwen-v22.5.jinja)) |

Per-request: `"chat_template_kwargs": {"reasoning_effort": "medium"}` (`xhigh` included) or `{"enable_thinking": false}`; a short `max_tokens` can end inside the reasoning. Up to 64 images per prompt. Launcher settings: [0.35 launcher settings](docs/reference.md#vllm-035-launcher-settings).

## Known limitations

- Tested on one setup: 4× RTX 3090 at 220 W, PCIe Gen4 x16, with P2P; sm_86 only. Other cards and no-P2P rows are untested ⚫ or 🟡 testing ([hardware matrix](../../docs/merlin/hardware-matrix.md)).
- One 20 GB card has no row; 12 GB and 16 GB cards are refused. Windows is WSL2 only, untested ([WSL2](../../docs/merlin/hardware-matrix.md#wsl2)).
- The container route is unqualified for this release.
- On TP4, a long prefill slows other sessions' decode and delays new sessions' first token; the KV RAM cache does not change that.
- Changing the verify tile (`FLASHINFER_SM8X_FP8_SMALLQ`), `SPEC_K` or prefix-cache reuse can change output at near-tied tokens; changing `--limit-mm-per-prompt` needs a fresh compile cache (`VLLM_CACHE_ROOT`).
- The ThinkingCap token saving was measured on arithmetic word problems only.
- Full list: [Known behaviours](docs/reference.md#known-behaviours).

## What's new in v1.3.0

Historical release notes for vLLM 0.30: see [CHANGELOG.md](CHANGELOG.md#v130) and [What is in v1.3.0](docs/reference.md#what-is-in-v130).

## Documentation

[CHANGELOG.md](CHANGELOG.md) | [docs/reference.md](docs/reference.md) | [docs/loop-check.md](docs/loop-check.md) | [docs/history.md](docs/history.md)

## Credits

Qwen ([Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)), philbert
([AWQ int4 base checkpoint](https://huggingface.co/philbert440/Qwen3.8-27B-W4A16-AWQ)), BottleCap AI
([ThinkingCap-Qwen3.8-27B](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B); the ThinkingCap profile serves a
quantised derivative of it, not affiliated with or endorsed by BottleCap AI), [vLLM](https://github.com/vllm-project/vllm)
and lucifer1004 ([uniform multi-token decode](https://github.com/vllm-project/vllm/pull/47979), which patch 0001 ports),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer) (which the verify tile patches),
[compressed-tensors](https://github.com/vllm-project/compressed-tensors) (the checkpoint format; `quant/` packs with it),
froggeric ([Qwen-Fixed-Chat-Templates](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) v22.5),
[aikitoria's open-kernel-module patch](https://github.com/aikitoria/open-gpu-kernel-modules) (P2P on consumer Ampere),
Zagitta's [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module (its NVIDIA firmware is personal-use and not shipped; proposed by [Sudzpel](https://github.com/Sudzpel)),
and [CoolShades](https://github.com/CoolShades)'s Flash-Next
[idle-power report](https://github.com/halt95/merlin-engine/issues/2) and
[contribution](https://github.com/halt95/qwen38-flash-next-3090s/pull/3), behind the guard fix in Merlin engine v2.5.2.
Third-party notices: the repository's `NOTICE`; links per item: [Credit](docs/reference.md#credit).

## License

Code in this repository (patches, install and serve scripts, quantisation tools, checksums): Apache-2.0
([LICENSE](../../LICENSE)); the patches modify the Apache-2.0 engine (vLLM and Merlin engine v2.5.2) and FlashInfer, see `NOTICE` (repository root).
Model weights are not part of this repository. The checkpoint `halt95/Qwen3.8-27B-W4A16-Merlin` is Apache-2.0 like its
bases. The ThinkingCap checkpoint `halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin` is not:

**Licence of the ThinkingCap weights.** ThinkingCap is licensed by BottleCap AI under the
[PolyForm Small Business License 1.0.0](https://polyformproject.org/licenses/small-business/1.0.0), plus BottleCap AI's
additional permission for personal, non-commercial use by an individual, free of charge. A business may use it only if it
qualifies as a "Small Business" under the PolyForm text (fewer than 100 employees and independent contractors in
total, and under US$1 million in prior-year revenue, in 2019 dollars adjusted for inflation); any other commercial use needs a separate licence from BottleCap AI. **There is no
unrestricted commercial use.** Required Notice: Copyright 2026 BottleCap AI (https://bottlecapai.com). These terms cover
the ThinkingCap weights on Hugging Face, which carry the licence files; they do not cover this repository's code, which
stays Apache-2.0. Copies of BottleCap AI's `LICENSE` and `NOTICE`, the PolyForm text and Qwen's Apache-2.0 text are in
[`licenses/`](licenses/) and [`../thinkingcap/licenses/`](../thinkingcap/licenses/); the changes made to the checkpoint are listed in `NOTICE` (repository root). This is a summary, not legal
advice.
