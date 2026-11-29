# Ornith 1.5 122B-A10B on 4× RTX 3090

Ornith 1.5 is ornith-ai's fine-tune of Qwen3.5-122B-A10B. Merlin serves its W4A16 build at 262K context on four
RTX 3090s, behind one OpenAI-compatible endpoint:
- TP2×PP2 with expert parallelism;
- Gated DeltaNet RecoverSSM;
- MTP speculative decoding with the model's own draft head;
- prefix caching.

The model's own chat template and sampling are served as shipped: T 0.6, top_p 0.95, top_k 20. The reasoning parser
is `qwen3` and the tool-call parser `qwen3_coder`.

> **Status: tested on the reference host** (registry profile `ornith-quad-3090`, 4 × RTX 3090 with P2P), and on a
> 4 × RTX 3090 host without P2P (`ornith-quad-3090-nop2p`). The full 3.0.0 bench card ran on the reference host on 2026-10-21; the 3.0.1 card re-measured decode, prefill, agents and GSM8K (2026-11-02); the 3.0.2 card re-measured decode and prefill on vLLM 0.33, and agents and GSM8K were re-measured for 3.0.2.1.

Four 48 GB Ada cards (RTX 6000 Ada, L40S, modified RTX 4090 48 GB; P2P or not) take the ⚫ **untested** profile
`ornith-quad-sm89-48g` (3.0.2.3): the same TP2 x PP2 layout with a larger KV pin, an estimated pool of 6,339,087 tokens
(19 sessions at 262K), scaled from the 3090 boot; no 48 GB card has run it.

```bash
MODEL=/path/to/Ornith-1.5-122B-A10B-W4A16-Merlin PORT=8000 bash models/ornith1.5/serve.sh
# or, from the checkout: merlin serve ornith1.5 /path/to/Ornith-1.5-122B-A10B-W4A16-Merlin
```

Extra arguments go to `vllm serve` after the launcher's own flags; later flags win. Environment knobs:

| Knob | Default |
|---|---|
| `MODEL` | required (the checkpoint directory) |
| `GPUS` | `0,1,2,3` |
| `PORT` | `8000` |
| `HOST` | `127.0.0.1` |
| `SERVED` | `ornith` |
| `VENV` | `<repo>/venv` |
| `TREE` | unset (optional engine tree, put first on `PYTHONPATH`) |
| `CACHE_ROOT` | `<repo>/.vllm-cache` |
| `P2P` | unset: `serve.sh` reads the cards' peer access (`nvidia-smi topo -p2p r`) and serves `ornith-quad-3090` with P2P or `ornith-quad-3090-nop2p` without (unreadable: refused, set `P2P`); `on` / `off` picks that row. `launch.py --profile <row>` refuses a mismatch |
| `KV_BYTES` | `3556769792` (P2P row) / `3892314112` (no-P2P row) |
| `CHUNK` | `1024` |
| `SEQS` | `8` |
| `MAXLEN` | `262144` |
| `BLOCK_SIZE` | `4608` (at least 4608) |
| `LPT` | unset (no long-prefill threshold) |
| `PP_PARTITION` | `25,23` (two counts summing to 48; empty = the engine's even split) |
| `MAX_PIXELS` | `8388608` (at least 8,388,608) |
| `UV` | `1` (uniform verify on; `0` = off) |

## Merlin 3.0.2.2 bench card (2026-11-21)

Maintainer measurements on 4× RTX 3090 (220 W, PCIe Gen4) with P2P and gpu-unlock, on vLLM 0.33.0; decode is one stream with thinking on at reasoning effort medium (tok/s after the first streamed token), prefill is one cold request, and the agent rows are 8 × 16K conversations. Method and every cell are in the bench card. Four cards, [3.0.2.2 bench card](benchmarks/2026-11-21/BENCH-CARD.md); Merlin 3.0.2.2 re-measured every row.

| Measurement | Ornith 1.5 |
|---|---|
| Decode, 4K / 131K / 262K prompt | 152 / 106 / 106 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,484 / 4,101 / 2,302 tok/s |
| Agents at once (8 × 16K conversations), total, thinking on / off | 522 / 481 tok/s |
| GSM8K-200 (5-shot), thinking on / thinking off | 195 / 192 |
| KV pool | 894,618 tokens |

## Previous release: Merlin 3.0.2.1 bench card (2026-11-12)

Merlin 3.0.2.2 re-measured every row: [3.0.2.2 bench card](benchmarks/2026-11-21/BENCH-CARD.md). The cells below are the 3.0.2.1 figures.

Maintainer measurements on 4× RTX 3090 (220 W, PCIe Gen4) with P2P (the aikitoria patched driver) and the Zagitta [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module, on vLLM 0.33.0, fresh `merlin serve` boots, 2026-11-10 and 2026-11-11, on the previous build of the 3.0.2.1 wheel (built on 2026-11-10, before the prefill runs change; not re-measured on the published wheel); method and every cell in the [bench card](benchmarks/2026-11-12/BENCH-CARD.md). Decode is one stream with thinking on (this template has no effort levels) (tok/s after the first streamed token); prefill is one cold request. With thinking on, a 512-token agent follow-up may end inside the reasoning, and reasoning tokens count. The prompts-sent-at-once test and the image panel were not re-run; they stay on the earlier cards below.

| Measurement | Ornith 1.5 |
|---|---|
| Decode, 4K / 131K / 262K prompt | 149 / 122 / 107 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,411 / 4,059 / 2,284 tok/s |
| Agents at once (8 × 16K conversations), total, thinking on / off | 516 / 484 tok/s |
| GSM8K-200 (5-shot), correct of 200, thinking on / thinking off | 195 / 191 |
| KV pool | 894,618 tokens |
| Against 3.0.2 | Within run-to-run spread: decode +3 % / 0 % / −4 % at 4K / 131K / 262K, 262K prefill 0 %. Against the 3.0.1-run agents figure −2 %; prompts sent at once and the images were not re-measured. |

## Merlin 3.0.2 bench card (2026-11-04)

Maintainer measurements on 4× RTX 3090 (220 W, PCIe Gen4) with P2P (the aikitoria patched driver) and the Zagitta [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module, on vLLM 0.33.0, one fresh `merlin serve` boot per configuration, 2026-11-04; method and every cell in the [bench card](benchmarks/2026-11-04/BENCH-CARD.md). Decode is one stream with thinking on (this template has no effort levels) (tok/s after the first streamed token); prefill is one cold request. With thinking on, a 512-token agent follow-up may end inside the reasoning, and reasoning tokens count. Rows marked (3.0.1 run) were not re-run for 3.0.2 and are on the 3.0.1 card below.

| Measurement | Ornith 1.5 |
|---|---|
| Decode, 4K / 131K / 262K prompt | 145 / 122 / 111 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,385 / 4,068 / 2,288 tok/s |
| Agents at once (8 × 16K conversations), total, thinking on / off | 528 / 486 tok/s (3.0.1 run) |
| GSM8K-200 (5-shot), correct of 200, thinking on / thinking off | 196 / 190 (3.0.1 run) |
| Prompts sent at once (not a residency test) | Not re-measured on 3.0.2. 3.0.0 run: 3 × ~262K needle prompts (259,261-261,565 tokens) sent at once, every needle found. |
| KV pool | 894,618 tokens |
| Against 3.0.1 | Within run-to-run spread: decode 0 % / +6 % / +6 % at 4K / 131K / 262K, 262K prefill +1 %. |

## Merlin 3.0.1 bench card (2026-11-02)

Maintainer measurements on 4× RTX 3090 (220 W, PCIe Gen4) with P2P (the aikitoria patched driver) and the Zagitta [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module, one fresh `merlin serve` boot per configuration, 2026-11-01 to 2026-11-02; method and every cell in the [bench card](benchmarks/2026-11-02/BENCH-CARD.md). Decode is one stream with thinking on, full thinking because this template has no effort levels (tok/s after the first streamed token); prefill is one cold request. With thinking on, a 512-token agent follow-up may end inside the reasoning, and reasoning tokens count. Thinking-off GSM8K is from the 3.0.0 run. Rows marked (3.0.0 run) were not re-run for 3.0.1; they and the rest of the 3.0.0 figures are on the [3.0.0 bench card](benchmarks/2026-10-21/BENCH-CARD.md).

| Measurement | Ornith 1.5 |
|---|---|
| Decode, 4K / 131K / 262K prompt (262K = exactly 261,888 prompt tokens + 128 out) | 146 / 115 / 105 tok/s |
| Cold prefill, 10K / 100K / 262K prompt | 6,218 / 3,994 / 2,261 tok/s |
| Agents at once (8 × 16K conversations), total, thinking on / off | 528 / 486 tok/s |
| GSM8K-200 (5-shot), correct of 200, thinking on / thinking off | 196 / 190 |
| Prompts sent at once (not a residency test) (3.0.0 run) | 3 × ~262K needle prompts (259,261-261,565 tokens) sent at once, every needle found |
| Needles (3.0.0 run) | 10/10 at 131K and 23/23 at 262K, exact |
| Agent-trace replay (recorded tool-use sessions) (3.0.0 run) | 52/52 tool calls valid, decode p50 149 tok/s |
| KV pool | 894,618 tokens |
| MTP acceptance (tokens per step, K=3, served sampling, thinking on) (3.0.0 run) | prose 2.39-2.48, code 2.56, GSM8K 2.58 |

## The recipe

| Setting | Value | Why |
|---|---|---|
| Layout | TP2 × PP2 + expert parallel | four 24 GB cards, 122B weights at W4A16 |
| Layer partition | `VLLM_PP_LAYER_PARTITION=25,23` (`PP_PARTITION`) | the MTP layer rides the 23-layer stage |
| State space | RecoverSSM: `--use-replayssm --mamba-backend triton`, Model Runner V2; SSM state fp32 | |
| Speculation | MTP, 3 draft tokens, probabilistic drafting | the model's own MTP head; its routed experts are INT4 (acceptance equal to BF16: 2.943 vs 2.947) |
| Uniform verify | `MERLIN_MOE_UNIFORM_VERIFY=1` (`UV`) | runs the verify batch through one MoE graph; bitwise identical to UV off at 1 session on one compile cache (same answers at 6 sessions and 258K) |
| Prefix cache | `--enable-prefix-caching --mamba-cache-mode align`, `--block-size 4608 --prefix-match-unit 64` | the engine needs ≥ 4,512 at fp32 SSM state; `--mamba-cache-mode` is deprecated on vLLM 0.33 and has no effect |
| Chunk | `--max-num-batched-tokens 1024` | 2048 fits but measured no gain |
| KV | FP8 with the checkpoint's calibrated scales. `--kv-cache-memory-bytes 3556769792` with P2P, `3892314112` without | byte-pinned, never a utilisation fraction; 3 × 262K by engine fit on both rows. Each pin was verified at 8 MP + 262K with uniform verify off; the UV full card then held 262K needles and answered 3 × ~262K needle prompts sent at once |
| Interconnect | with P2P: `NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`; without: `NCCL_P2P_DISABLE=1`; custom all-reduce off on both | |
| Images | `--mm-processor-kwargs` longest edge 8,388,608 px, 8 images per prompt, `--mm-processor-cache-gb 0` | the 8 MP release floor |
| Tools | `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, reasoning parser `qwen3` | |

## Limits of the evidence

- Each KV pin's 8 MP + 262K headroom was measured with uniform verify off. The UV full card then held 262K needles and
  answered 3 × ~262K needle prompts sent at once, but UV's own image headroom was not measured separately.
- Uniform verify is bitwise identical to UV off at 1 session (0 of 1,456 positions differ), with the same answers at 6 sessions
  and on a 258,000-token row, when both boots share one compile cache. A fresh compile cache drifts at temperature 0, with or without UV.
- The no-P2P host's 262K identity requests failed (prompt plus output over 262,144 tokens) and give no identity evidence. The
  RecoverSSM check on the no-P2P host matched at 6 sessions; at 1 session the outputs differed on 9 of 12 prompts (temperature-0
  drift).
- Quoted control markers can re-encode differently when replayed. If a user message spells a marker such as
  `<|im_end|>` next to punctuation or code, the sanitized prompt can tokenize differently from a plain encode of the same
  text, so a replayed conversation can differ from the first pass (4 of 6 quoted-marker cases in the CPU check, 2026-11-03).
  This is upstream behaviour (transformers#49891). The check is kept as a monitor, and nothing in
  the engine works around it.

## Host-RAM KV cache

`merlin serve ornith1.5 <dir> --kv-ram-cache SIZE` turns on the host-RAM KV cache: prefix KV blocks the GPU pool evicts
are kept in host RAM and restored instead of recomputed. SIZE is GiB per server, split over the four TP2 x PP2 ranks
(`--kv-ram-cache 48g` = 12 GiB per rank), pinned, on top of the server's own host RAM; it adds no context or sessions.
The engine accepts it on Ornith's RecoverSSM path; the smallest size is `4g` (1 GiB per rank);
whether that holds one 262K restore unit on Ornith is not yet verified. It is untested ⚫ on Ornith until its hardware qualification runs. See
[SETUP](../../docs/SETUP.md).

## Launcher environment

Besides the reference argv, the launcher sets `VLLM_CACHE_ROOT` / `TRITON_CACHE_DIR` under `CACHE_ROOT`, per-port
`MASTER_PORT` / `VLLM_PORT`, `VLLM_NO_USAGE_STATS=1` / `DO_NOT_TRACK=1`, `HF_HUB_OFFLINE=1`, `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` and the
venv-toolkit `CUDA_HOME` default, and it puts `TREE` first on `PYTHONPATH` while keeping an inherited `PYTHONPATH` behind it.

Merlin 3.0.2 changes for Ornith: the launcher sets `VLLM_MERLIN_EXTRA_CONTROL_TOKENS` to the six FIM tokens
(`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`), so the control-token
sanitizer encodes them as text when they appear in chat content (`--sanitize-control-tokens`, on by default). It acts only on
the sanitize path and is empty on the other recipes. `serve.sh` runs `launch.py --profile ornith-quad-3090 --p2p-probe`: `P2P=on`
or `P2P=off` picks the row without probing, otherwise the cards' peer access decides (`ornith-quad-3090` when every pair has it,
`ornith-quad-3090-nop2p` otherwise), and an unreadable probe stops the launch with "set P2P=on or P2P=off". Before it sets its
own values the launcher clears an inherited `NCCL_P2P_DISABLE`, `NCCL_P2P_LEVEL`, `NCCL_PROTO`, `NCCL_ALGO` and
`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`.

## Checkpoint

`checkpoint.sha256` lists the 130 files of the Hugging Face repository (the KV-calibrated pack plus `NOTICE`, `LICENSE-MIT`, `LICENSE-QWEN` and ornith-ai's card with its two images); the model card `README.md` and its two images are not listed. Run
`sha256sum -c checkpoint.sha256` inside the checkpoint directory.

Build:
- source `ornith-ai/Ornith-1.5-122B` @ `dfa07bab90e90746ffbfc0b0cba3126eb9265de2`;
- routed experts INT4 g128;
- MTP routed experts INT4 g128 RTN; MTP attention, router, norms and shared expert stay BF16;
- GDN projections INT8;
- FP8 KV scales calibrated over the 12 attention layers and the MTP layer.

The model's own chat template rejects a system message that is not the first message. A client that sends per-turn
system messages gets an error, and with in-place system prompts it loses prefix-cache reuse.

## License

Code in this directory (the launcher and checksum list): Apache-2.0 (the repository's [LICENSE](../../LICENSE)).
Model weights are not part of this repository. The checkpoint `halt95/Ornith-1.5-122B-A10B-W4A16-Merlin` is a quantised
derivative of [`ornith-ai/Ornith-1.5-122B`](https://huggingface.co/ornith-ai/Ornith-1.5-122B), whose model card declares the
MIT License ([`licenses/LICENSE-MIT`](licenses/LICENSE-MIT); the source repository ships no licence file). Ornith 1.5 is a
fine-tune of [`Qwen/Qwen3.5-122B-A10B`](https://huggingface.co/Qwen/Qwen3.5-122B-A10B); the Qwen materials within it retain
their Apache-2.0 terms ([`licenses/LICENSE-Apache-2.0-Qwen.txt`](licenses/LICENSE-Apache-2.0-Qwen.txt)). Provenance and the
changes made to the checkpoint: [`licenses/Ornith-NOTICE`](licenses/Ornith-NOTICE). This is a summary, not legal advice; the
licence texts govern.
