# ThinkingCap-Qwen3.8-27B on 2× or 4× RTX 3090

BottleCap AI's ThinkingCap fine-tune of Qwen3.8-27B (our W4A16 build: AWQ int4 body, int4 `lm_head` and MTP drafter, calibrated FP8 KV; 11 files, about 17 GB) at the full 262K context with vision, tool calls and MTP, on the Merlin engine (vLLM 0.35.0), recipe 3.0.0. It is an independent quantised derivative, **not** published, reviewed or endorsed by BottleCap AI or Qwen. A profile of the [Qwen3.8-27B recipe](../qwen38-27b/README.md): the wrappers forward to its TP2/TP4 launchers.

- **Hardware:** 2× or 4× RTX 3090 24 GB with P2P.
- **Checkpoint:** [halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin](https://huggingface.co/halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin).
- **Serve:** `merlin serve 27b <dir>` on the ThinkingCap checkpoint, or the wrappers below. Served name `qwen38-27b`, port 8100, reasoning effort `medium` by default.

## Numbers

Thinking on at medium, 4× RTX 3090 (220 W, PCIe Gen4). TP4 is the Merlin 3.0.2.2 card ([2026-11-21](benchmarks/2026-11-21/BENCH-CARD.md)); TP2 is the Merlin 3.0.2.1 card ([2026-11-12](benchmarks/2026-11-12/BENCH-CARD.md)).

| Measurement | TP4 (3.0.2.2) | TP2 (3.0.2.1) |
|---|---|---|
| Decode, 4K / 131K / 262K prompt | 287 / 277 / 274 tok/s | 244 / 179 / 163 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 3,900 / 3,025 / 2,118 tok/s | 2,332 / 1,679 / 1,116 tok/s |
| 8 agents × 16K, thinking on / off | 997 / 875 tok/s | 731 / 663 tok/s |
| GSM8K-200, thinking on at medium / off | 197 / 194 | - / 195 |
| KV pool | 2,012,105 tokens | 817,926 tokens (826,689 on 3.0.2.x) |

Earlier cards: [2026-11-05](benchmarks/2026-11-05/BENCH-CARD.md) (3.0.2), [2026-11-02](benchmarks/2026-11-02/BENCH-CARD.md) (3.0.1), [2026-10-12](benchmarks/2026-10-12/ThinkingCap-BENCH-CARD.md) (historical vLLM 0.30). Profile detail: [ThinkingCap checkpoint profile](../qwen38-27b/docs/reference.md#thinkingcap-checkpoint-profile).

## Differences from Qwen3.8-27B

| | Qwen3.8-27B | ThinkingCap |
|---|---|---|
| Default reasoning effort | `medium` | `medium` (`xhigh` per request) |
| Serve scripts (dual / quad card) | [`../qwen38-27b/serve.sh`](../qwen38-27b/serve.sh) / [`serve-tp4.sh`](../qwen38-27b/serve-tp4.sh) | [`serve.sh`](serve.sh) / [`serve-tp4.sh`](serve-tp4.sh) |
| Checkpoint list | [`checkpoint.sha256`](../qwen38-27b/checkpoint.sha256) | [`checkpoint.sha256`](checkpoint.sha256) |
| Weights licence | Apache-2.0 | PolyForm Small Business 1.0.0 plus BottleCap AI's personal-use permission ([License](#license)) |

## Quick start

Install the shared engine as in the [Qwen3.8-27B Quick start](../qwen38-27b/README.md#quick-start), then from the repository root:

```bash
HF_HUB_DISABLE_TELEMETRY=1 venv/bin/hf download halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin --revision 916246dd9059f3eee5d27b9c49b67f04bce363fb --local-dir ./ckpt-thinkingcap
(cd ckpt-thinkingcap && sha256sum -c ../models/thinkingcap/checkpoint.sha256)   # the 11 checkpoint files
MAX_PIXELS=8388608 MODEL=$PWD/ckpt-thinkingcap models/thinkingcap/serve.sh        # dual card, TP=2
MAX_PIXELS=8388608 MODEL=$PWD/ckpt-thinkingcap models/thinkingcap/serve-tp4.sh    # quad card, TP=4
```

## Options

| Option | Effect |
|---|---|
| `THINKING` | defaults to `{"enable_thinking": true, "reasoning_effort": "medium"}`; set `'{"enable_thinking": true, "reasoning_effort": "xhigh"}'` for xhigh as the server default |
| per-request `"chat_template_kwargs": {"reasoning_effort": "xhigh"}` | choose effort for one request |
| `PORT`, `HOST`, `KV_BYTES`, `SPEC_K`, `MAX_PIXELS`, ... | passed through to the 27B launcher |
| `CHAT_TEMPLATE=<path>` | another template; empty serves the checkpoint's own (default: Froggeric's [`froggeric-qwen-v22.5.jinja`](../qwen38-27b/templates/froggeric-qwen-v22.5.jinja)) |

## Known limitations

- The historical 0.30 ThinkingCap token saving was measured on arithmetic word problems only; no token-savings result is claimed on 0.35 beyond the 3.0.2 card.
- Everything in the [Qwen3.8-27B known limitations](../qwen38-27b/README.md#known-limitations) applies.

## Credits

BottleCap AI ([ThinkingCap-Qwen3.8-27B](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B); this profile serves a quantised
derivative of it, not affiliated with or endorsed by BottleCap AI), Qwen ([Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)), philbert
([AWQ int4 base checkpoint](https://huggingface.co/philbert440/Qwen3.8-27B-W4A16-AWQ)); the rest of the credit list is the
[Qwen3.8-27B one](../qwen38-27b/README.md#credits).

## License

Code in this directory (the two launchers, the checksum list): Apache-2.0 (the repository's [LICENSE](../../LICENSE)). Model weights are
not part of this repository. The ThinkingCap checkpoint `halt95/ThinkingCap-Qwen3.8-27B-W4A16-Merlin` is not Apache-2.0:

**Licence of the ThinkingCap weights.** ThinkingCap is licensed by BottleCap AI under the
[PolyForm Small Business License 1.0.0](https://polyformproject.org/licenses/small-business/1.0.0), plus BottleCap AI's
additional permission for personal, non-commercial use by an individual, free of charge. A business may use it only if it
qualifies as a "Small Business" under the PolyForm text (fewer than 100 employees and independent contractors in
total, and under US$1 million in prior-year revenue, in 2019 dollars adjusted for inflation); any other commercial use needs a separate licence from BottleCap AI. **There is no
unrestricted commercial use.** Required Notice: Copyright 2026 BottleCap AI (https://bottlecapai.com). These terms cover
the ThinkingCap weights on Hugging Face, which carry the licence files; they do not cover this repository's code, which
stays Apache-2.0. Copies of BottleCap AI's `LICENSE` and `NOTICE` and the PolyForm text are in [`licenses/`](licenses/) (Qwen's
Apache-2.0 text is [`../qwen38-27b/licenses/LICENSE-Apache-2.0-Qwen.txt`](../qwen38-27b/licenses/LICENSE-Apache-2.0-Qwen.txt)); the changes made to
the checkpoint are listed in the repository's `NOTICE`. This is a summary, not legal advice.
