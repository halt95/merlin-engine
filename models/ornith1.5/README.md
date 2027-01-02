# Ornith 1.5 122B-A10B on 4× RTX 3090

ornith-ai's fine-tune of Qwen3.5-122B-A10B, W4A16 at 262K context on four RTX 3090: TP2×PP2 with expert parallelism, Gated DeltaNet RecoverSSM, MTP speculative decoding with the model's own draft head, prefix caching, behind one OpenAI-compatible endpoint. The model's own chat template and sampling are served as shipped (T 0.6, top_p 0.95, top_k 20).
**Status: tested on the reference host** (`ornith-quad-3090`, with P2P) and on a 4 × RTX 3090 host without P2P (`ornith-quad-3090-nop2p`).

On a new machine this installs Merlin, downloads and checks the pack and starts the server ([SETUP](../../docs/SETUP.md)):

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh --model ornith1.5
```

With Merlin installed and the pack in a folder:

```bash
merlin serve ornith1.5 /path/to/Ornith-1.5-122B-A10B-W4A16-Merlin
# or: MODEL=/path/to/Ornith-1.5-122B-A10B-W4A16-Merlin PORT=8000 bash models/ornith1.5/serve.sh
```

Headline numbers, 4× RTX 3090 (Merlin 3.0.3.4 [bench card](../../benchmarks/2026-12-30/Ornith-1.5-BENCH-CARD.md), 2026-12-31):

- Decode at 4K / 131K / 262K: 171 / 129 / 119 tok/s
- Cold prefill at 10K / 100K / 262K: 6,519 / 4,169 / 2,320 tok/s
- 8 agents at once (16K conversations): 553 tok/s thinking on, 516 off
- GSM8K-200: 195 thinking on, 193 off
- KV pool: 853,953 tokens (894,618 on 3.0.2.2: same memory, but since 3.0.3.0 each request is counted with one more saved state)

Links: [Hugging Face](https://huggingface.co/halt95/Ornith-1.5-122B-A10B-W4A16-Merlin) · [3.0.3.4 bench card](../../benchmarks/2026-12-30/Ornith-1.5-BENCH-CARD.md) · [3.0.0 bench card](../../benchmarks/2026-10-21/Ornith-1.5-BENCH-CARD.md) · [hardware](../../docs/merlin/hardware-matrix.md) · [changes by release](../../docs/CHANGELOG.md)

## Rows

| Profile | Hardware | Status |
|---|---|---|
| `ornith-quad-3090` | 4 × RTX 3090 with P2P | tested |
| `ornith-quad-3090-nop2p` | 4 × RTX 3090 without P2P | tested |
| `ornith-quad-3090-nop2p-pp4` | 4 × RTX 3090 without P2P, TP1 × PP4 for long prompts; only by name (`--profile`) | ⚫ untested by us, measured by the community |
| `ornith-quad-sm89-48g` | 4 × 48 GB Ada (RTX 6000 Ada, L40S, 4090 48 GB); est. pool 6,339,087 tokens (19 × 262K) | ⚫ untested |

`serve.sh` reads the cards' peer access and serves the matching 3090 row (unreadable: refused, set `P2P`).

## Options

Extra arguments go to `vllm serve` after the launcher's flags; later flags win.

| Variable | Default / effect |
|---|---|
| `MODEL` | required: checkpoint directory |
| `GPUS` | `0,1,2,3` |
| `PORT`, `HOST`, `SERVED` | `8000`, `127.0.0.1`, `ornith` |
| `VENV`, `TREE`, `CACHE_ROOT` | `<repo>/venv`; unset (optional engine tree first on `PYTHONPATH`); `<repo>/.vllm-cache` |
| `P2P` | unset: probe cards; `on` / `off` picks the row. `launch.py --profile <row>` refuses a mismatch |
| `KV_BYTES` | `3556769792` (P2P row) / `3892314112` (no-P2P row) |
| `CHUNK`, `SEQS`, `MAXLEN` | `1024`, `8`, `262144` |
| `BLOCK_SIZE` | `4608` (at least 4608) |
| `LPT` | unset (no long-prefill threshold) |
| `PP_PARTITION` | `25,23` (one count per pipeline stage, summing to 48; empty = even split) |
| `MAX_PIXELS` | `8388608` (at least 8,388,608) |
| `UV` | `1` uniform verify on; `0` off |
| `--kv-ram-cache SIZE` (`merlin serve`) | host-RAM KV cache, GiB per server (`48g` = 12 GiB per rank), minimum `4g`; untested on Ornith; see [features](../../docs/features.md) |

## Settings

| Setting | Value |
|---|---|
| Layout | TP2 × PP2 + expert parallel; `VLLM_PP_LAYER_PARTITION=25,23` (`PP_PARTITION`) |
| State space | RecoverSSM: `--use-replayssm --mamba-backend triton`, Model Runner V2; SSM state fp32 |
| Speculation | MTP, 3 draft tokens, INT4 routed experts; with P2P the draft head runs on all four cards (`VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=0` turns that off, `VLLM_MERLIN_DRAFT_HEAD_KERNEL=0` its kernel; it is also off with your own `--speculative-config`, `--compilation-config` or `--enforce-eager`). With fewer than 8 seats (`SEQS`) the draft head runs on the last two cards only, and the start takes a little longer |
| Uniform verify | `MERLIN_MOE_UNIFORM_VERIFY=1` (`UV`) |
| Prefix cache | `--enable-prefix-caching`, `--block-size 4608 --prefix-match-unit 64` |
| Chunk | `--max-num-batched-tokens 1024` |
| KV | FP8 with the checkpoint's calibrated scales; byte-pinned `--kv-cache-memory-bytes`; 3 × 262K by engine fit |
| Interconnect | P2P: `NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`; no P2P: `NCCL_P2P_DISABLE=1` |
| Images | 8 MP (longest edge 8,388,608 px), 8 images per prompt, `--mm-processor-cache-gb 0` |
| Tools | `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, reasoning parser `qwen3` |

The launcher also sets `VLLM_MERLIN_EXTRA_CONTROL_TOKENS` to the six FIM tokens so the control-token sanitizer encodes them as text.

## Known limits

- The model's chat template rejects a system message that is not first; per-turn system messages error and lose prefix-cache reuse.
- Each KV pin's 8 MP + 262K headroom was measured with uniform verify off.
- Temperature-0 output can drift across fresh compile caches, with or without UV.
- The no-P2P host's 262K identity requests failed (prompt plus output over 262,144 tokens) and give no identity evidence.
- Quoted control markers (for example `<|im_end|>`) can re-encode differently on replay (upstream, transformers#49891).

## Checkpoint

`checkpoint.sha256` lists the 130 files of the Hugging Face repository; inside the checkpoint directory run `sha256sum -c <merlin-engine>/models/ornith1.5/checkpoint.sha256`. Build: source `ornith-ai/Ornith-1.5-122B` @ `dfa07bab90e90746ffbfc0b0cba3126eb9265de2`; routed experts INT4 g128; MTP experts INT4 g128 RTN, MTP attention, router, norms and shared expert BF16; GDN projections INT8; FP8 KV scales calibrated over the 12 attention layers and the MTP layer.

## License

Code here (launcher, checksum list): Apache-2.0 ([LICENSE](../../LICENSE)). The checkpoint `halt95/Ornith-1.5-122B-A10B-W4A16-Merlin` is a quantised derivative of [`ornith-ai/Ornith-1.5-122B`](https://huggingface.co/ornith-ai/Ornith-1.5-122B) (MIT, [`licenses/LICENSE-MIT`](licenses/LICENSE-MIT)), itself a fine-tune of [`Qwen/Qwen3.5-122B-A10B`](https://huggingface.co/Qwen/Qwen3.5-122B-A10B), whose materials keep their Apache-2.0 terms ([`licenses/LICENSE-Apache-2.0-Qwen.txt`](licenses/LICENSE-Apache-2.0-Qwen.txt)). Provenance and changes: [`licenses/Ornith-NOTICE`](licenses/Ornith-NOTICE). This is a summary, not legal advice.
