# Muse Glimmer 1.5 30B on RTX 3090

Meta's 30B multimodal model ([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)) on two or four RTX 3090 24 GB: FP8 KV, the DFlash2 drafter, images, video and a 1,048,576-token (1M) native context. **New in 3.0.3.2.** The two-card and four-card (TP2×PP2) RTX 3090 profiles are tested; TP4 is untested, and other cards' profiles are calculated.

Merlin serves it in its own [4-bit pack](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin) (rotated GPTQ: MLP, attention and output head), with the embedding table in host RAM. The files are 4-bit; Merlin calculates the MLP, attention and output head with INT8 activations by default, and quality was measured that way.

- **Hardware:** two or four RTX 3090, tested with CUDA peer-to-peer (`nvidia-smi topo -p2p r` shows `OK`), Linux x86_64. One 24 GB card has no profile. Without peer-to-peer, two and four RTX 3090 have calculated, untested profiles; the one for two cards had one smoke test. Profiles for other cards carry calculated sizes: [hardware](../../docs/merlin/hardware-matrix.md). We have no RTX 40 or A100 class card to test on; their KV pools and contexts are those of 3.0.3.3 ([which speed switches they start with](../../docs/merlin/hardware-profiles.md#muse-glimmer-on-other-gpus)).
- **Install:** `./setup.sh --model muse-glimmer` downloads the pack and the DFlash2 drafter (5.5 GB), checks every file and starts the server.
- **Licence:** Apache-2.0 for the model, the pack and the drafter, with Meta's [usage policy](licenses/USAGE_POLICY.md) (texts in [`licenses/`](licenses)). The engine is Apache-2.0 ([LICENSE](../../LICENSE)).

## Install and serve

```bash
git clone https://github.com/halt95/merlin-engine.git
cd merlin-engine
./setup.sh --model muse-glimmer
```

Cards without a profile of their own get calculated settings, marked as never run; a single 24 GB card is too small and is refused. Where four cards have two layouts it takes TP2×PP2, and it takes the full context length; `./setup.sh --model muse-glimmer --ask` asks for both. `merlin pull muse-glimmer` downloads the pack and the drafter (`meta-models/Muse-Glimmer-1.5-30B-assistant`) beside it and checks them against [`checkpoint.sha256`](checkpoint.sha256) and [`dflash2.sha256`](dflash2.sha256); `merlin verify <dir> --checkpoint muse-glimmer` checks a folder again.

```bash
venv/bin/merlin pull muse-glimmer --models-dir "$HOME/models/muse-glimmer"
venv/bin/merlin serve muse-glimmer "$HOME/models/muse-glimmer"
```

## The pack

| Variant | Download | Host RAM | Select |
|---|---|---|---|
| 4-bit (default) | 20.2 GB | 18.4 GiB on two RTX 3090, 28.3 GiB on four | nothing |

Pack: [`halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin`](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin), revision `9ebcc376a9613ccd119f42a112f05c3116d3c8f9`.

With eight clips sent at once, five-minute ones among them, the server's own processes used up to 13.4 GiB of host RAM on two RTX 3090 and 16.4 GiB on four, not counting the embedding tables in shared memory (about 8 GiB on two, 15 on four; measured for 3.0.3.2, December 2026).

Calibration: 256 text rows (934,088 tokens, 55 with tool calls), selected from a pool built from public datasets (chat, code, tool calling, maths, JSON output, news summaries). Most rows carry earlier dialogue turns from those datasets; the last reply in each row is written by the BF16 Qwen4-35B-A3B model. Rendered with Muse Glimmer's chat template. No images.

## Profiles

The tested profiles are defined in [`tools/merlin/profiles/muse-glimmer.json`](../../tools/merlin/profiles/muse-glimmer.json). For all other cards Merlin calculates the settings from their memory and number.

| Profile | Layout | Context | Status |
|---|---|---|---|
| `muse-glimmer-2x3090` | TP2, DFlash2, 8 sessions | 1,048,576 | tested |
| `muse-glimmer-quad-3090` (default on four cards) | TP2×PP2, DFlash2, 8 sessions | 1,048,576 | tested |
| `muse-glimmer-quad-3090-tp4` | TP4, DFlash2, 8 sessions | 1,048,576 | untested |

`merlin serve` picks the profile for your cards; `--profile <id>` names another; `merlin list muse-glimmer` shows all.

## Settings

| Variable or flag | Default | Effect |
|---|---|---|
| `--context SIZE` | native 1M | A shorter context, for example `256k` |
| `SPEC` | `dflash2` | `none` serves without the drafter |
| `SEQS` | `8` | Concurrent requests |
| `MUSE_INT8_ACT` | `all` | INT8 activations in the MLP, attention and output head; `mlp`: in the MLP only; `off` runs 16-bit ones |
| `MERLIN_MUSE_ADAPTIVE_W`, `MERLIN_MUSE_SHORT_DRAFT`, `MERLIN_MUSE_ROWS_32` | on for two and four RTX 3090 (TP2, TP2×PP2), off elsewhere because their graphs take KV pool; measured step times (`MERLIN_MUSE_STEP_MS`) on two | The number of drafted tokens follows how many requests run and how many drafts were accepted |
| `MERLIN_DRAFT_PACKED_TOPK`, `MERLIN_DFLASH2_ONE_MASK_ROW` | on for four RTX 3090 (TP2×PP2), off elsewhere | The draft's candidates go between the cards in one exchange, and its mask token is embedded once. Two RTX 3090: no difference in speed measured; replies can differ, as they do between two starts with the same settings. Four, together with `VLLM_TARGET_SEQ_LENS_ASYNC_PP`: about 8 % less time per step with one request and about 2 % with eight. `<NAME>=1` turns one on, `<NAME>=0` off |
| `MERLIN_MUSE_QK_ROPE_FUSE` with `MERLIN_MUSE_QK_ROPE_STORE` | off | Normalises and rotates queries and keys and writes the FP8 KV cache in one kernel. On two RTX 3090 the steps were 1.4 % shorter, but in our test the KLD against the BF16 model was slightly higher (0.03078 instead of 0.03025 over the same 24 texts, lower bounds from the top 20 tokens); `1` for both turns it on |
| `VLLM_TARGET_SEQ_LENS_ASYNC_PP` | on for four RTX 3090 (TP2×PP2) | Verify plans no longer wait for the drafts; `0` turns it off |
| `MERLIN_MUSE_UNIFORM_VERIFY`, `MERLIN_MUSE_DRAFT_WINDOW` | on for two and four RTX 3090 (TP2, TP2×PP2), off elsewhere because their graphs take KV pool | Complete CUDA graphs for the draft check and the drafter; `<NAME>=0` turns one off, `<NAME>=1` turns one on and takes the memory from the pool |
| `MERLIN_MUSE_SPLIT_FC` | on for every profile with TP2 or TP4; untested on the calculated ones | Each card reads its share of one weight of the drafter; `0` turns it off |
| `MERLIN_MUSE_SPARSE_VERIFY`, `MERLIN_MUSE_ROPE_ONCE`, `MERLIN_MUSE_FUSE_SILU_ROT`, `MERLIN_DFLASH_SM86_LINEAR` | on for two and four RTX 3090 (TP2, TP2×PP2), off elsewhere (`_SPARSE_VERIFY` needs TP2 or TP4, `_SM86_LINEAR` an RTX 30-class card) | Shorter draft and verify steps; `<NAME>=0` in front of the start command turns one off, `<NAME>=1` on |

`--kv-ram-cache SIZE` (experimental, two RTX 3090 with TP2 and four with TP2×PP2) keeps prefix KV blocks the GPU pool drops in host RAM, so a returning prompt is restored instead of computed again. Use `32g` on two cards and `96g` on four, which takes that much host RAM on top of the server's own. A small size only starts it; the cache helps once it holds more than the GPU pool. At `16g` only one of five test documents came back. It starts empty after a restart.

First token on two RTX 3090 with `--kv-ram-cache 32g`, one request at a time:

| Document | From the RAM cache | Computed |
|---|---|---|
| 3K tokens | 0.09 s | 0.81 s |
| 8K tokens | 0.11 s | 2.36 s |
| 16K tokens | 0.15 s | 4.46 s |
| 32K tokens | 0.40 s | 9.24 s |
| 64K tokens | 0.91 s | 19.91 s |

First token on four RTX 3090 with `--kv-ram-cache 96g`, one request at a time:

| Document | From the RAM cache | Computed |
|---|---|---|
| 3K tokens | 0.08 s | 0.68 s |
| 8K tokens | not kept in this run | 1.48 s |
| 16K tokens | 0.13 s | 2.83 s |
| 32K tokens | 0.22 s | 5.32 s |
| 64K tokens | 0.63 s | 11.16 s |

`--swarm` (experimental, four RTX 3090) serves 32 requests at once, sets the cache to `96g` and uses a smaller KV pool (6,491,646 tokens); a host that can't hold it is refused. It serves more requests at once, hardly more per second: with texts of about 2,500 tokens it finished 1.27 texts per second with 8 at once, 1.52 with 16 and 1.37 with 32. Muse Glimmer can misread digits in pictures, even with one request running; the original BF16 model does so too. With 16 or more requests at once, so with `--swarm`, it happened more often: in our tests one number that is hard to read came out right in 20 of 20 tries alone, 20 of 20 with 8 at once, 16 of 20 with 16, 19 of 20 with 24 and 37 of 40 with 32, and a second one in 18 of 20 with 32. The TP4 profile offers neither yet.

The KV disk cache is not available on Muse Glimmer. All flags: [how to serve](../../docs/how-to-serve.md); caches and swarm: [features](../../docs/features.md).

## Reasoning effort

Levels: `xhigh`, `high`, `medium` (our default), `low`. Set `"reasoning_effort"` per request. Meta's own default is `xhigh`.

At `high` and `xhigh` the model can copy a long, disjointed text into its reasoning until the token limit and return an empty answer; the original weights do the same. Hard images can also think past 8,192 tokens at `xhigh`. Thinking counts towards `max_tokens`: a small limit can end in an empty answer with `finish_reason: "length"`, at `low` too. If you raise the effort, raise `max_tokens` as well.

## Images

An image is scaled down to at most 4,096 tokens, about 3.2 megapixels.

Video is on: one clip per request, no sound. The model gets up to 16 pictures spread evenly over the clip (10 seconds: one about every 0.6 seconds; five minutes: one about every 19 seconds), so quicker changes blur into each other. Each picture is scaled to about 588 × 336, whatever the clip's size: send a screenshot for small print. A clip takes about 4,400 tokens. The first token came after 2.1 to 2.7 s for a short 720p clip, 4.5 s for 10 seconds in 4K and 4 to 21 s for five minutes in 4K, depending on the cards and the file's size; a clip that is broken or over 1 GiB (as a file or decoded), or a second one in the same request, is refused with a message (400), and `VIDEOS_PER_PROMPT=0` turns video off. A clip may be up to 1 GiB (`VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`, `VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB`) and can hold about 2 GiB of host RAM while it is read; with the default reader (OpenCV) each pass over a clip is limited to about 300 seconds (`MERLIN_VIDEO_DECODE_TIMEOUT`), and a single decoding step can run past that. Lower these, or turn video off, when clients you don't trust can reach the server; the address of a clip is fetched as that of a picture, see [Setup](../../docs/SETUP.md).

## Figures

Two and four RTX 3090 at 220 W, default profiles, Merlin 3.0.3.4, 2026-12-30 ([bench card](../../benchmarks/2026-12-30/Muse-Glimmer-1.5-30B-BENCH-CARD.md)):

| Measurement | 2× RTX 3090 (TP2) | 4× RTX 3090 (TP2×PP2) |
|---|---|---|
| One request, 4K prompt, decode | 308.4 | 353.6 |
| Eight requests, total decode | 872.9 | 990.4 |
| Cold time to first token, 32K prompt | 9.174 s | 5.314 s |
| KV pool, tokens | 2,360,018 | 7,860,528 |
| First start, compiles its kernels | 7.4 min | 6.6 min |
| Later starts | about 2 min | about 2 min |

Long new prompts delay everyone: with up to ten requests at once, long prompts and pictures among them, the longest wait for a first token was 20 seconds in 25 minutes on two cards and 14 seconds on four; follow-up questions took about one second at the median (measured for 3.0.3.2, December 2026).

Quality: on 24 held-out texts (87,132 tokens) against the BF16 original weights, KLD 0.0305 (a lower bound, from the top 20 tokens) and the same first choice 94.0 % of the time, on two cards, without the drafter.

## Known limits

- Only the two-card and four-card (TP2×PP2) RTX 3090 profiles are tested. The figures come from one machine.
- Answers at temperature 0 are not guaranteed to be identical between batch sizes and layouts.
- Images are scaled to about 3.2 megapixels, and digits in larger pictures can be misread. Video is read as at most 16 pictures per clip, without sound.
- A follow-up that branches off shortly before the end of the earlier prompt reuses its cache; one that changes text 3,000 tokens before the end was read again in full in our test.
- KV pool sizes of profiles for other cards are calculated.
- The KV cache cannot spill to disk.
