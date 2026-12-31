# ThinkingCap-Qwen3.8-27B on 2× or 4× RTX 3090

BottleCap AI's ThinkingCap fine-tune of Qwen3.8-27B (our W4A16 build), on the Merlin engine (vLLM 0.35.0), recipe 3.0.0. An independent quantised derivative, **not** published, reviewed or endorsed by BottleCap AI or Qwen. A profile of the [Qwen3.8-27B recipe](../qwen38-27b/README.md): the wrappers forward to its TP2/TP4 launchers.

- **Hardware:** 2× or 4× RTX 3090 24 GB with P2P. Other cards: [hardware](../../docs/merlin/hardware-matrix.md).
- **Checkpoint:** [halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin).
- **New machine:** `git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh --model 27b-thinkingcap` installs Merlin, downloads and checks the pack and starts the server ([SETUP](../../docs/SETUP.md)).
- **Serve:** `merlin serve 27b-thinkingcap <dir>`, or the wrappers below. Served name `qwen38-27b`, port 8100.

## Numbers

Thinking on at medium, RTX 3090 (220 W, PCIe Gen4) with P2P. TP2 and TP4 are the Merlin 3.0.3.4 card ([2026-12-30](../../benchmarks/2026-12-30/ThinkingCap-BENCH-CARD.md), measured 2026-12-31). Every table: [bench card](../../benchmarks/2026-12-30/ThinkingCap-BENCH-CARD.md).

| Measurement | TP4 (3.0.3.4) | TP2 (3.0.3.4) |
|---|---|---|
| Decode, 4K / 131K / 262K prompt | 310 / 255 / 216 tok/s | 245 / 169 / 144 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 3,907 / 3,038 / 2,076 tok/s | 2,338 / 1,708 / 1,125 tok/s |
| 8 agents × 16K, thinking on / off | 997 / 905 tok/s | 719 / 651 tok/s |
| KV pool | 1,989,326 tokens | 817,926 tokens |

## Differences from Qwen3.8-27B

| | Qwen3.8-27B | ThinkingCap |
|---|---|---|
| Default reasoning effort | `medium` | `medium` (`xhigh` per request) |
| Serve scripts (dual / quad card) | [`../qwen38-27b/serve.sh`](../qwen38-27b/serve.sh) / [`serve-tp4.sh`](../qwen38-27b/serve-tp4.sh) | [`serve.sh`](serve.sh) / [`serve-tp4.sh`](serve-tp4.sh) |
| Weights licence | Apache-2.0 | PolyForm Small Business 1.0.0 plus BottleCap AI's personal-use permission ([License](#license)) |

## Quick start

Install the engine as in the [Qwen3.8-27B Quick start](../qwen38-27b/README.md#quick-start), then from the repository root:

```bash
HF_HUB_DISABLE_TELEMETRY=1 venv/bin/hf download halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin --revision 916246dd9059f3eee5d27b9c49b67f04bce363fb --local-dir ./ckpt-thinkingcap
(cd ckpt-thinkingcap && sha256sum -c ../models/thinkingcap/checkpoint.sha256)   # the 11 checkpoint files
MAX_PIXELS=8388608 MODEL=$PWD/ckpt-thinkingcap models/thinkingcap/serve.sh        # dual card, TP=2
MAX_PIXELS=8388608 MODEL=$PWD/ckpt-thinkingcap models/thinkingcap/serve-tp4.sh    # quad card, TP=4
```

## Options

| Option | Effect |
|---|---|
| `THINKING` | defaults to `medium`; set `'{"enable_thinking": true, "reasoning_effort": "xhigh"}'` for xhigh as the server default |
| `PORT`, `HOST`, `KV_BYTES`, `SPEC_K`, `MAX_PIXELS`, ... | passed through to the 27B launcher |

## Known limitations

- The token saving was measured on arithmetic word problems only; none is claimed beyond that.
- The [Qwen3.8-27B known limitations](../qwen38-27b/README.md#known-limitations) apply.

## Credits

BottleCap AI ([ThinkingCap-Qwen3.8-27B](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B)), Qwen, philbert (AWQ int4 base); the rest is the [Qwen3.8-27B one](../qwen38-27b/README.md#credits).

## License

Code here (two launchers, checksum list): Apache-2.0 ([LICENSE](../../LICENSE)). The weights are licensed by BottleCap AI under the [PolyForm Small Business License 1.0.0](https://polyformproject.org/licenses/small-business/1.0.0), plus its additional permission for personal, non-commercial use by an individual, free of charge. A business may use them only if it qualifies as a "Small Business" under that text (fewer than 100 employees and contractors in total, under US$1 million in prior-year revenue); any other commercial use needs a separate licence from BottleCap AI. **There is no unrestricted commercial use.** Required Notice: Copyright 2026 BottleCap AI (https://bottlecapai.com). These terms cover the weights on Hugging Face, not this repository's code. Licence texts: [`licenses/`](licenses) and [`../qwen38-27b/licenses/`](../qwen38-27b/licenses); the changes made to the checkpoint are listed in `NOTICE`. This is a summary, not legal advice.
