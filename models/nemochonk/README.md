# NemoChonk Nano 95B-A7B on 4× RTX 3090

Mistral's NemoChonk Nano 95B-A7B Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) on four RTX 3090 24 GB: FP8 KV, MTP K=3, decode context parallelism (`DCP=2`), the vision tower resident and a 1,048,576-token (1M) native context. **New in 3.0.3.1.** The default profile and the one without P2P are tested on our test machine; every other profile is untested.

It is a hybrid mixture-of-experts model with about 7B active parameters: 32 gated-delta-product linear-attention layers, 8 sparse-attention layers, 28 MoE layers (512 routed experts, top 10) and a Pixtral-style vision encoder. Merlin serves the dense trunk in 8-bit weights (W8A16; `W8A16_TRUNK=0` keeps BF16), the sparse attention and head in BF16, and the routed experts through Marlin W4A16.

- **Hardware:** four RTX 3090 with CUDA peer-to-peer, Linux x86_64. Four 3090s without P2P have their own tested profile (a 3,821,320-token pool; on Merlin 3.0.3.1, 132.6 tok/s for one request against 170.0 with P2P). The three-card layouts (TP1×PP3, 262,144 context) and profiles for 1 to 8 cards of 20 to 80 GB are untested: [hardware](../../docs/merlin/hardware-matrix.md).
- **Install:** `./setup.sh --model nemochonk` downloads the checkpoint (63.3 GB) at the tested revision and checks every file; `merlin pull nemochonk` and `merlin verify` cover it too (see Install below).
- **Licence:** Mistral 5 Ecosystem Open-Weight License, a modified MIT licence. A hosted service, or a company with more than 1 billion US dollars of revenue in any 12 months, needs a separate commercial licence from Mistral. Read the [licence](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md) before serving it to others. The engine is Apache-2.0 ([LICENSE](../../LICENSE)).

## Install and serve

One command installs Merlin, downloads the Mistral-format checkpoint (63.3 GB) at the revision we tested, checks every file and starts the server. Read the model's [licence](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md) first; setup shows it and asks before the download. The weights in newer revisions up to 2026-12-18 are the same files; only the model card changed.

```bash
git clone https://github.com/halt95/merlin-engine.git
cd merlin-engine
./setup.sh --model nemochonk
```

Setup picks the profile `merlin serve nemochonk` would pick for your GPUs, refuses hardware without a NemoChonk profile and a host with too little free RAM, and keeps finished files if a download stops (run it again to continue). `--dry-run` prints the plan with sizes; `--models-dir DIR` chooses the folder (default `~/models/nemochonk`). `merlin pull nemochonk` downloads and checks the checkpoint only; `merlin verify DIR --checkpoint nemochonk` checks a folder again against [`checkpoint.sha256`](checkpoint.sha256).

You need git, curl, `patch`, `flock` (package `util-linux`), GCC/G++ 11 or newer (13 or newer recommended), an NVIDIA driver with CUDA 13 (R580 or newer) and Linux x86_64 with glibc 2.34 or newer. Setup fetches uv itself when it is missing, and uv fetches Python 3.13.

Manual alternative: install the engine as in [release/install-0.35.md](../../release/install-0.35.md), then `venv/bin/hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 734979ee6f2e51b194a223139ce58b00f7a6dde2 --local-dir /path/to/NemoChonk-Nano-95B-A7B-Preview` and check it with `sha256sum -c` against [`checkpoint.sha256`](checkpoint.sha256) inside that folder.

```bash
# Start the default profile (nemochonk-pp2tp2-3090)
venv/bin/merlin serve nemochonk /path/to/NemoChonk-Nano-95B-A7B-Preview

# Inspect or record the resolved KV pool without a byte pin
POOL_ONLY=1 venv/bin/merlin serve nemochonk /path/to/NemoChonk-Nano-95B-A7B-Preview

# Run the named-only, untested TP4 profile: a profiling boot first, then set KV_BYTES to a pin that passed
POOL_ONLY=1 venv/bin/merlin serve nemochonk /path/to/NemoChonk-Nano-95B-A7B-Preview --profile nemochonk-tp4-3090
```

`merlin serve nemochonk <folder>` checks that `params.json` and `tekken.json` exist in `<folder>` and uses `--tokenizer-mode mistral --config-format mistral --load-format mistral`.

## Profiles

Defined in [`tools/merlin/profiles/nemochonk.json`](../../tools/merlin/profiles/nemochonk.json).

| Profile | Layout | Context | Status |
|---|---|---|---|
| `nemochonk-pp2tp2-3090` (default) | TP2×PP2 + EP, `DCP=2`, MTP K=3, vision | 1,048,576 | tested |
| `nemochonk-pp2tp2-3090-nop2p` (picked without P2P) | TP2×PP2 + EP, `DCP=2`, MTP K=3, vision | 1,048,576 | tested |
| `nemochonk-tp4-3090` (`--profile`, needs `KV_BYTES` or `POOL_ONLY=1`) | TP4, no EP, no DCP | 262,144 | untested |

Default settings worth knowing: FP8 KV (`fp8_ds_mla`), FP32 recurrent state, 8 sessions (`SEQS`, up to 16; 24 with [`--swarm`](#swarm)), 4,096-token prefill chunks, 4 images per prompt, generation defaults `temperature 1.0, top_p 1.0, min_p 0.005`, Mistral reasoning and tool-call parsers, served name `nemochonk-nano` on `127.0.0.1:8000`. The model always reasons: `"reasoning_effort"` per request takes `low`, `high` (default) and `max`; `none` and `chat_template_kwargs` are refused with HTTP 400. KV pin: 5,703,667,200 bytes per card (1,929 blocks), a pool of about 3.39 million tokens. On 3.0.3.4 every card kept at least 1,198 MiB of free memory at this size, with pictures of rising size.

## Settings

Set launcher settings in front of the command, for example `SEQS=4 CHUNK=2048 venv/bin/merlin serve nemochonk /path/to/weights`. Raising `SEQS` above 8, `CHUNK` above 4,096 or `IMAGES` above 4, changing `DCP`, `PP_PARTITION` or `VISION`, or `W8A16_TRUNK=0` with the default head split changes the memory plan: the launcher then refuses unless you pass `KV_BYTES` or `POOL_ONLY=1`. 4 x A100 80 GB with P2P reads prompts in chunks of 8,192 (`CHUNK=4096` goes back; with `W8A16_TRUNK=0` it starts at 4,096 and 8,192 needs `KV_BYTES`). We have not tested that profile: its speed settings are the ones a user reported running, and its KV pool and the memory for chunk 8,192 are calculated from that user's readings at chunk 4,096.

| Variable | Default | Effect |
|---|---|---|
| `KV_BYTES` | built in | Per-card KV pin. `POOL_ONLY=1` drops the pin and prints the pool |
| `DCP` | `2` | Splits the single KV head's tokens across each TP2 pair: about twice the pool for a slower decode step |
| `DCP_COMM`, `DCP_SELECT` | `ipc`, `fused` | How the DCP ranks exchange data; the defaults are the tested ones |
| `SEQS`, `CHUNK`, `IMAGES`, `MAXLEN` | `8`, `4096`, `4`, `1048576` | Sessions, prefill chunk, images per prompt, context (never above 1M) |
| `SPLIT_HEAD` | `1` | Splits the draft head over all four cards: faster decode for about 13 % less KV pool. Off with one seat (`SEQS=1`), because it needs two |
| `W8A16_TRUNK` | `1` | 8-bit trunk weights. With these and the other speed settings on, the KLD against the start without them was 1.2e-3 on average and 1.9e-2 at p99 (3.0.3.1; from the top 20 tokens, so a lower bound) |
| `IDX_LOCAL_WIDTH` | `1` | Faster long prompts, with the same output for one request at a time: a cold 1M prompt starts after 206 s instead of 256 s; `0` turns it off |
| `GDP_PREFILL` | `1` | New prompts start 1 to 1.6 % sooner, with the same output for one request at a time, with about 98 MiB more free memory; `0` turns it off |
| `MTP_PREFILL_KV` | `1` | On four RTX 3090 with P2P, a part of a prompt that drafts nothing only fills the drafter's cache; `0` turns it off |
| `FUSED_AR_WIDE` | `0` | `1`: two steps of the exchange between the cards in one kernel |
| `TOPK_FAST`, `INDEXER_F16` | `0` | Off by default. `TOPK_FAST=1`: faster search in long prompts at the same output. `INDEXER_F16=1`: scoring with FP16 instead of BF16, so replies can differ. Not measured with the default settings; in a test with other settings a cold 1M prompt started sooner, but a step with eight requests took slightly longer |
| `MERLIN_SM86_SKINNY_GEMM`, `NEMOCHONK_MTP_SKINNY_GEMM` | `0` | Off by default. `1`: kernels for small matrix products; replies can differ in rounding. Not measured with the default settings; in a test with other settings a step with one request was shorter, but with eight requests a step gave slightly fewer tokens |
| `SHORTCUT_MOE_OVERLAP` | `0` | `1`: works on two parts of a step at the same time |
| `ADAPTIVE_MTP` | `0` | `1`: two draft tokens instead of three once three or more requests run; works with `--swarm` and the KV RAM cache, but conversations that come back from that cache have not been tested with it |
| `MERLIN_NEMOCHONK_MEMORY_CAP` | `1` | PyTorch frees its unused memory while 200 MiB per card are still free, instead of when an allocation fails; `0` turns it off |
| `MERLIN_NEMOCHONK_RESIDUAL_BLOCKS` | `1` | Reads prompts of every length with one set of buffers instead of one per length; `0` turns it off |
| `SPEC` | `mtp` | `none` is for measurement boots only |
| `HOST`, `PORT`, `SERVED`, `GPUS` | `127.0.0.1`, `8000`, `nemochonk-nano`, `0,1,2,3` | Endpoint and cards |

Refused rather than changed: any KV dtype other than FP8, any lower-bit trunk or non-BF16 dtype, a non-FP32 recurrent state, reduced draft vocabulary, `SPEC_K` other than 3, `MAXLEN` above 1M, `DCP` on layouts without it, CPU weight offload while images are on, and `--kv-disk-cache`. `ADAPTIVE_MTP=1` is refused with more than two pipeline stages.

## KV RAM cache

`--kv-ram-cache` keeps prefix KV blocks that no longer fit on the GPUs in host RAM and restores them instead of reading the prompt again. It adds no context and no sessions. Off by default, on with [`--swarm`](#swarm); experimental; default profile only.

```bash
merlin serve nemochonk <folder> --kv-ram-cache 32g
```

`32g` per server (8 GiB per card) is the size we tested; the smallest is `4g`. The cache is locked in RAM, so the memlock limit must allow it (`LimitMEMLOCK=infinity`, `ulimit -l unlimited`, or `lxc.prlimit.memlock` on LXC), and `merlin serve` and `merlin doctor` refuse a host without room for the cache plus the server's 18.5 GiB (about 51 GiB free for `32g`). In our test on four RTX 3090 (a pool cut to about 1.07 million tokens so it filled up), five prompts from 1,793 to 262,144 tokens came back from RAM, each running alone, with the same output as without the cache, and a restore we made fail fell back to reading the prompt again. Limits: prompts up to 1,792 tokens are never copied; with a full pool, requests pause and resume far more often than without the cache; restores under heavy load are lightly tested. Refused with the cache: every other profile, `DCP=0`, `SPEC=none`, `POOL_ONLY=1` and `--kv-disk-cache`.

## Swarm

`--swarm` serves 24 requests at once instead of 8, on the default profile only (four RTX 3090 with P2P). Experimental.

```bash
merlin serve nemochonk <folder> --swarm
```

It switches on the KV RAM cache at 32g (a smaller `--kv-ram-cache` is refused), lowers the KV pin to 5,588,352,000 bytes per card (3,325,182 tokens), stops the CUDA-graph list at 48 tokens and sets `PP_DECODE_BALANCE=1`, which keeps the two pipeline stages evenly loaded (`PP_DECODE_BALANCE=0` turns it off). Setup takes `--swarm` too. Without `--swarm` nothing changes. In our test with 24 requests no conversation came back from the KV RAM cache, so that is not shown yet.

Based on [GitHub PR #71](https://github.com/halt95/merlin-engine/pull/71) by brandon-nuttall, who measured 16 sessions on Merlin 3.0.3.1 (four RTX 3090, 225 W): 658.2 tok/s at 8 requests and 946.9 tok/s at 16. His branch also covers eight 24 GB cards and four 20 GB cards; those are not switched on here. The two draft tokens (`ADAPTIVE_MTP=1`) under `--swarm` and with the KV RAM cache are based on his [GitHub PR #72](https://github.com/halt95/merlin-engine/pull/72).

## Figures

Four RTX 3090 at 220 W, default profile, 2026-12-29 ([bench card](../../benchmarks/2026-12-30/NemoChonk-Nano-95B-A7B-BENCH-CARD.md)):

| Measurement | Result |
|---|---|
| One request, 4K prompt, decode (median of 16 prompts) | 167.9 tok/s |
| Eight requests, total decode | 638.0 tok/s |
| Cold time to first token, 32K / 131K / 262K / 1M prompt | 3.63 s / 13.3 s / 28.6 s / 178.9 s |
| GSM8K | 296 of 300 |
| Needles at 131K, 262K and 1M; images | 6 of 6 at each depth; 4 of 5 in the card's run (the fifth reply was empty; asked three more times on the release version, it was right each time) |

Single-request speed depends on how many drafted tokens are accepted, so it varies by prompt. Startup takes about 4 minutes (about 8 on the first start after a fresh install). One 1M request fits the pool; two 262K requests at once were tested, larger mixes were not.

## Known limits

- Two profiles are labelled `tested`: four RTX 3090 with P2P (the default) and without it. The three-card layout is untested, and so is every other profile. The figures come from one machine.
- If replies come back with stray Chinese characters, start with `MERLIN_SCRIPT_GUARD=latin` to mask them. The filter is off by default.
- Image-cap overrides sent per request (`mm_processor_kwargs`) can still exceed VRAM.
- The KV cache cannot spill to disk.
- No video: the checkpoint takes pictures only.
