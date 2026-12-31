# Serving

From GPUs to a running, OpenAI-compatible endpoint. Merlin runs on Linux x86-64 with glibc 2.34 or newer and NVIDIA Ampere or Ada cards (sm_80, sm_86, sm_89). Install, RAM and disk needs: [SETUP.md](SETUP.md). Tested hardware: [hardware.md](merlin/hardware-matrix.md). Optional features (RAM and NVMe KV cache, swarm, lookup drafting): [features.md](features.md).

## Start

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine
./setup.sh                              # asks for the model; Enter takes the one suggested for this PC
./setup.sh --model 27b --port 8100      # Qwen3.8-27B
./setup.sh --yes --model <name>         # no questions, recommended answers
```

Setup checks the host and asks two things: which model, and whether to download it (Enter takes the recommended answer). The rest takes the recommended value, and each has a flag; `./setup.sh --ask` asks for more of them, such as layout, port and context. Setup shows every download with its size, then installs into `venv/` and starts the server on `127.0.0.1`. Nothing needs sudo. The server is ready when `merlin: Ready: ...` prints; the first start compiles kernels and takes longer.

Then, in a second terminal, ask it something (Flash-Next on port 8000; for another model take its name and port from [Models](#models)):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "flash-next", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 512}'
```

If something is in the way, the message says what is wrong and what to do. `venv/bin/merlin doctor` checks this PC at any time, and [When something is wrong](#when-something-is-wrong) lists the common cases.

| Later | Command |
|---|---|
| Start again | `./setup.sh` |
| Update the engine | Ctrl+C, then `git pull && ./setup.sh` |
| Change your answers | `./setup.sh --ask` |
| See the plan, change nothing | `./setup.sh --dry-run` |
| Stop the server | Ctrl+C |

## Models

One server runs one model. Setup keeps its answers per model, so switching back downloads nothing. Names are the `--model` value of `./setup.sh` and the first argument of `merlin serve`; the model name is what requests put in `"model"`.

| Model | Serve | Model name in requests | Port |
|---|---|---|---|
| [Flash-Next](../models/flash-next/README.md) | `./setup.sh --model flash-next` | `flash-next` | 8000 |
| [Swift1.5](../models/swift1.5/README.md) | `./setup.sh --model swift1.5` | `flash-next-v2` | 8000 |
| [Swift1.5-Huihui](../models/swift1.5-huihui/README.md) | `./setup.sh --model swift1.5-huihui` | `flash-next-swift-huihui` | 8000 |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b/README.md) | `./setup.sh --model qwen4-35b-a3b` | `qwen4-35b-a3b` (alias `qwen4`) | 8000 |
| [Muse Glimmer 1.5](../models/muse-glimmer/README.md) | `./setup.sh --model muse-glimmer` | `muse-glimmer` | 8000 |
| [Qwen4-35B-A3B-abliterated](../models/qwen4-35b-a3b-abliterated/README.md) | `./setup.sh --model qwen4-35b-a3b-abliterated` | `qwen4-35b-a3b-abliterated` (alias `qwen4-abliterated`) | 8000 |
| [ThinkingCap-Qwen4-35B-A3B](../models/qwen4-35b-a3b-thinkingcap/README.md) | `./setup.sh --model qwen4-35b-a3b-thinkingcap` | `qwen4-35b-a3b-thinkingcap` (alias `qwen4-thinkingcap`) | 8000 |
| [Qwen3.8-27B](../models/qwen38-27b/README.md) | `./setup.sh --model 27b` | `qwen38-27b` | 8100 |
| [ThinkingCap 27B](../models/thinkingcap/README.md) | `./setup.sh --model 27b-thinkingcap` | `qwen38-27b` | 8100 |
| [Nemotron 3.5 Super VL](../models/nemotron-super-vl/README.md) | `./setup.sh --model nemotron-super-vl` | `svl` | 8000 |
| [Ornith 1.5](../models/ornith1.5/README.md) | `./setup.sh --model ornith1.5` | `ornith` | 8000 |
| [Hy4.1 Flash](../models/hy4.1flash/README.md) | `./setup.sh --model hy4.1flash` | `hy4.1flash` | 8000 |
| [Hy4 Flash](../models/hy4flash/README.md) | `./setup.sh --model hy4flash` | `hy4flash` | 8000 |
| [Inkling 2 Mini](../models/inkling2-mini/README.md) (experimental) | `./setup.sh --model inkling2-mini` | `inkling2-mini` | 8000 |
| [NemoChonk Nano 95B-A7B](../models/nemochonk/README.md) | `./setup.sh --model nemochonk` | `nemochonk-nano` | 8000 |

`venv/bin/merlin pull <name>` downloads and verifies a model without serving it.

## Commands

Run from the checkout as `venv/bin/merlin`.

| Command | What it does |
|---|---|
| `merlin serve <model> <dir>` | serve the model folder `<dir>` on the largest tested layout for the GPUs found, or the largest untested one if no tested one fits; `MERLIN_CHECKPOINT_DIR` can name the folder instead |
| `merlin serve <model> --dry-run` | print the profile, cards, environment and command; start nothing |
| `merlin tune <model> [dir]` | find and check a larger KV size for this PC (up to three starts, several minutes each); `merlin tune --reset` goes back. After `./setup.sh`, plain `merlin tune` is enough; stop the running server first |
| `merlin list [model]` | every profile: checkpoint, status, hardware, launcher |
| `merlin pull <model>` | download and verify only |
| `merlin verify <dir>` | re-hash a checkpoint against its published checksums |
| `merlin doctor` | hardware report: GPUs, PCIe links, P2P, driver, RAM, GPU unlock state |
| `merlin doctor --report` | one redacted file for bug reports |

### `merlin serve` options

| Option | Effect |
|---|---|
| `--tp N` | pick the layout by tensor-parallel size |
| `--profile <id>` | force one profile (checked against your hardware) |
| `--instances N` | N servers on separate cards and consecutive ports, in the foreground; if one exits, all stop |
| `--wait-ready SECONDS` | with `--instances`: wait until every instance answers `/health` |
| `--context SIZE` | tokens per request (`512k` = 524,288); past 262K adds YaRN ([below](#longer-context-with-yarn-flash-next)) |
| `--spec mtp\|dflash2\|off` | drafter; DFlash2 is the default on every Qwen4 row; `off` serves Hy4 Flash and Hy4.1 Flash without one |
| `--swarm` | experimental: more concurrent requests ([features](features.md#swarm)) |
| `--ui` | also serve the [chat page](#the-chat-page) |
| `--kv-ram-cache SIZE` | experimental: keep evicted prefixes in host RAM ([features](features.md#kv-ram-cache)) |
| `--kv-disk-cache SIZE --kv-disk-dir PATH` | experimental: a third level on local NVMe ([features](features.md#nvme-kv-cache-experimental)) |
| `--ple fp8\|int6\|bf16` | Flash-Next and Swift1.5 embedding table (`int6` saves about 9 GiB of host RAM); on a Qwen4 pack `fp8` or `bf16`. Each table of a Qwen4 pack has a folder of its own; [setup](SETUP.md#switching-the-ple-table-of-a-qwen4-pack) makes the second one from the first |
| `--ple-store ram\|disk` | experimental: keep the embedding table on NVMe; default `ram` (about 2-3 % slower decode on disk) |
| `--served-suffix` | with `--instances`: append `-<i>` to each served model name |
| `--dry-run` | print the resolved command and environment; start nothing |
| `--simulate SPEC` | preflight's hardware spec (for example `4x3090`); with `--dry-run`, shows what would run on that hardware |
| `-- <vLLM args>` | pass anything after `--` straight to vLLM |

Setup takes the same `--tp`, `--instances`, `--context`, `--spec`, `--swarm`, `--kv-ram-cache`, `--kv-disk-cache`, `--kv-disk-dir`, `--ple` and `--ple-store`, and `--dry-run` and `--simulate`. It adds `--model`, `--models-dir`, `--host`, `--api-key`, `--port`, `--yes`, `--ask` (`--reconfigure` is the same), `--ui` / `--no-ui`, `--vision` / `--no-vision`, `--engram`, `--no-prebuild`, `--rehash`, `--reuse-from DIR`, `--no-reuse` and `--from-source`; [SETUP.md](SETUP.md) lists what each one does. It has no `--profile`, `--wait-ready` or `-- <vLLM args>`. Per-model limits of each flag are on the model pages.

A launcher that refuses a combination on purpose exits with code 78 before anything loads, and says why; fix the command instead of retrying.

### `merlin tune`

The KV size in a profile leaves room for every PC. `merlin tune` looks for a larger one for yours and checks it:

```bash
venv/bin/merlin tune            # the model you set up; or: merlin tune <model> [dir]
```

Stop the running server first. It starts the model, sends long texts and large pictures, and reads the free memory of every card. A second start, on an empty compile cache, proves the new size; there are three at most, several minutes each. 524 MiB have to stay free on every card. Two starts never end at exactly the same reading, so a new size also needs a reserve: it is only saved if the second start leaves 662 MiB. How much you gain depends on the model, and some have nothing to gain (Flash-Next on our four RTX 3090, for example); then the usual size stays.

Later starts use the result as long as the model files, profile, settings, cards, driver and engine are the same. `KV_BYTES` wins over it, and `merlin tune --reset` goes back.

## Environment settings

Set with `VAR=value merlin serve ...`. An exported value wins over the profile's default; `=0` turns an "on" switch off. Launcher knobs not listed here keep their defaults; `merlin serve --dry-run` prints every value in use.

| Name | Default | What it does |
|---|---|---|
| `GPUS` | all | cards to use, for example `0,1`; the layout follows the count |
| `PORT`, `HOST` | 8000 (27B 8100), `127.0.0.1` | listen port and address; `MERLIN_SKIP_PORT_CHECK=1` skips the in-use check |
| `VLLM_API_KEY` | none | API key; always set it with `HOST=0.0.0.0` |
| `SEQS`, `MAXLEN` | profile | override the session cap and the context length |
| `P2P` | auto | `on` or `off` picks the P2P row |
| `PLE_TABLE` | `fp8` | `bf16` serves the Qwen4 BF16 table pack |
| `CHAT_TEMPLATE`, `USE_CKPT_TEMPLATE` | the recipe's template | `CHAT_TEMPLATE=<file>` serves another chat template; `USE_CKPT_TEMPLATE=1` uses the checkpoint's own template and sampling, `0` the recipe's |
| `GENERATION_OVERRIDE` | the recipe's sampling; `{"min_p":0.1}` on Hy4.1 Flash and Hy4 Flash | the server's sampling defaults as a JSON object, laid over the checkpoint's own; `none` leaves them out. Not read for Nemotron Super VL, Inkling 2 Mini and Muse Glimmer |
| `QWEN4_ROUTE` | by checkpoint name | `27b` or `flash-next`: which recipe serves a Qwen 4 checkpoint whose class name is not recognised (untested route; calibrate with `SCALES=`, size with `KV_BYTES=auto`) |
| `MERLIN_READY_BANNER` | on | `0` turns off the `Ready` line |
| `MERLIN_SCRIPT_GUARD` | `off` | `latin` keeps Chinese, Japanese and Korean characters out of the replies ([below](#script-guard)) |
| `MERLIN_NUMA_INTERLEAVE` | auto | `0` never wraps the engine in `numactl`; `1` forces it ([below](#hosts-with-more-than-one-numa-node)) |
| `AUTO_TOPO` | off | `1` orders a multi-GPU group by PCIe topology; `strict` refuses to start instead of guessing |
| `VLLM_MERLIN_HEALTH_STALL_S` | `120` | `/health` returns 503 after this many seconds without an engine step while requests wait; `0` turns it off |
| `MERLIN_SPEC_LOOKUP` | on for Qwen4 lanes | lookup drafts ([features](features.md#lookup-drafting)); `=0` turns them off |
| `MERLIN_QWEN4_HCSP_PREFILL` | on for Qwen4 on 2 RTX 3090 with DFlash2 and for Flash-Next on 4 RTX 3090 with P2P | long-prompt split over a card pair ([features](features.md#prefill-split)); `=0` turns it off |
| `MERLIN_DFLASH_PREFILL_WINDOW` | on | DFlash and DFlash2 skip drafter work on long-prompt rows nothing can read; tokens unchanged; `=0` turns it off |
| `MERLIN_QWEN4_QSA_SPARSE_PREFILL` | on | grouped-row sparse prefill kernel for Qwen4; `=0` uses the per-row kernel. Flash-Next uses it only when `=1` is set (measured there: too little gain, and slower on some prompts) |
| `MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT` | on for Qwen4, and for Flash-Next on 4 RTX 3090 with P2P | split the search in long prompts across a card pair at 65,536 tokens and above; `=0` replicates it |
| `VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS` | `2048` for Flash-Next on 4 RTX 3090 with P2P and the MTP drafter | prompt tokens per step while nobody decodes; a lone request takes such steps from two in a row on (about 4,100 new tokens), else steps of 1,024; `=0` keeps every step at 1,024 |
| `MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER` | on | a long Qwen4 prompt that runs alone gives the same output whatever ran before it; `=0` restores the old order |
| `VLLM_HOST_EMBED_TABLE` | on (Qwen4) | Qwen4 token embeddings in host RAM; `=0` opts out |
| `VLLM_E2_SCHED_MISS_DEFER_S` | `120` | hybrid models under oversubscription: seconds a cold request may wait behind prefix-pinned ones so follow-up turns keep their cache hit; `0` is strict arrival order |
| `VLLM_E2_SCHED_COHERENT_YIELD` | `1` | under the same load, free blocks from whole sessions instead of one pin at a time; `0` is stock behaviour |
| `MERLIN_KV_DISK_TIER_GIB`, `MERLIN_KV_DISK_TIER_DIR` | off | what `--kv-disk-cache` and `--kv-disk-dir` set; the rest are in [features](features.md#nvme-kv-cache-experimental) |

The Qwen4 kernel switches that are off by default (`MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK`, `MERLIN_QWEN4_HC_SM8X_SMALL_M`, `MERLIN_QWEN4_GDN_W8_SMALLM`) are not for normal use: they are slower, unfinished or for later releases.

### Hosts with more than one NUMA node

On a host where more than one NUMA node holds memory (a two-socket board, or cards on different sockets) the launcher starts the engine under `numactl --interleave=all`, so the host-RAM tables spread over every memory controller. A community run on a cross-NUMA 2x A30 host measured +2 to +7 % decode with prefill unchanged ([discussion #56](https://github.com/halt95/merlin-engine/discussions/56) by [privat](https://github.com/privat)). `merlin doctor` prints the node count and whether interleave will be used; a single-node host is not touched.

- Needs `numactl` on `PATH` (`sudo apt install numactl`). Without it, or where it cannot run (a container whose seccomp profile blocks `set_mempolicy` needs `--cap-add SYS_NICE`), the launcher prints one warning and starts the engine as before.
- A `numactl` or `taskset` you started the launcher under is kept; nothing is wrapped around it.

### The PLE table on NVMe (experimental)

`--ple-store disk` reads the embedding table (Flash-Next, Qwen4, Hy4 Flash, Hy4.1 Flash) from NVMe instead of RAM. On 2x RTX 3090 it measured about 2-3 % slower decode and up to about 5 % slower prefill than RAM (4k-1M context); results depend on the disk and the page cache. The default is `ram`, and setup never picks `disk` for you; `merlin serve` warns whenever it is on. Use it only if RAM is tight and the checkpoint is on local NVMe, and do not modify the checkpoint files while serving.

### Longer context with YaRN (Flash-Next)

No profile turns YaRN on by default. `--context SIZE`, or `-- --max-model-len N` above 262K, adds the override; an explicit `--hf-overrides` wins. For 393,216 tokens:

```bash
venv/bin/merlin serve ~/models/flash-next -- --max-model-len 393216 --hf-overrides '{"text_config": {"max_position_embeddings": 393216, "rope_parameters": {"rope_type": "yarn", "factor": 1.5, "original_max_position_embeddings": 262144, "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "mrope_interleaved": true}}}'
```

| Length | `factor` | `max_position_embeddings` | `--max-model-len` | Tested with |
|---|---|---|---|---|
| 393K | 1.5 | 393216 | 393216 | MTP and DFlash2 |
| 524K | 2.0 | 524288 | 524288 | MTP |

The drafter keeps its native RoPE, so acceptance can drop past 262K. A context that one request cannot hold in the profile's KV pool is refused, and the message names the largest that fits. On the Qwen3.8 Flash-Next family's quad profiles that can be more than the pool at the usual context (980,346 tokens): `fn-quad-3090` takes up to 1,048,576 tokens, one such request at a time, and so do the Swift1.5 and Huihui ones, not run there. `fn-quad-3090` gives the pool a little less memory with more than 262,144 tokens of context, because long prompts need more beside it: at 1,048,576 tokens of context it is printed as 1,068,360 tokens, room for one such request (one long request needs fewer KV blocks per token than several short ones); `KV_BYTES` sets another size.

## The chat page

After `./setup.sh` for local use, open `http://127.0.0.1:8000/chat` (the port you chose; `http://127.0.0.1:8000` leads there too). On a desktop it opens by itself once the server is ready.

- Answers appear as they are written. The model's thinking is folded above the answer, and Stop ends an answer early.
- Settings: how hard the model thinks and how long an answer may get. Pictures can be added when the model takes them; they are scaled down to 3 megapixels in the browser.
- The page is light or dark, as your system is; the sun and moon at the top right switch it, and the browser remembers that. The top line names the model.
- Chats are saved only in the browser, on that computer and at that address. Delete them on the page or with the browser's site data. Your messages go to the server that runs the model.
- When the server has an API key, the page asks for it and forgets it when the tab is closed. Over a network without https, the key and your messages travel unencrypted.
- The page loads nothing from the internet and cannot change what is served.

| Started with | Chat page |
|---|---|
| `./setup.sh`, this machine only | on; `--no-ui` turns it off, and setup remembers that |
| `./setup.sh`, network access | off; `--ui` turns it on, and setup remembers that |
| `merlin serve`, `vllm serve` | off; `--ui` turns it on |

The server runs on another computer that you reach over SSH? Keep local access and run `ssh -L 8000:127.0.0.1:8000 you@server` on your own computer, then open the address there.

## Talk to it

The server speaks the OpenAI API at `http://127.0.0.1:8000/v1`, and `/v1/messages`.

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "flash-next", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 64}'
```

```python
from openai import OpenAI

# The client reads OPENAI_API_KEY: any value locally, the generated key on a network.
client = OpenAI(base_url="http://127.0.0.1:8000/v1")
reply = client.chat.completions.create(model="flash-next", messages=[{"role": "user", "content": "Say hello."}])
print(reply.choices[0].message.content)
```

To chat in the browser: [the chat page](#the-chat-page). Coding agents and other chat clients: [clients.md](clients.md).

- **Images:** up to 8 MP (one-card 27B 4 MP); Nemotron scales them down to about 3.4 MP, Muse Glimmer to about 3.2 MP and also takes [video](../models/muse-glimmer/README.md). Hy4 Flash and Hy4.1 Flash take them only when switched on ([below](#pictures-on-hy4-flash-and-hy41-flash)), and a request can't raise their pixel limit with `max_pixels`. For untrusted clients add `-- --allowed-media-domains <host>`.
- **Thinking** is on by default; a short `max_tokens` can end inside the reasoning with empty `content`.
- A chat request with no tools keeps tool-call markup as literal text on the Qwen and Flash-Next models; `stop_token_ids` takes at most 128 ids.

| Model | Turn thinking off per request |
|---|---|
| Qwen3.8 checkpoints | `"chat_template_kwargs": {"enable_thinking": false}` |
| Qwen4 family | `"reasoning_effort": "off"` |
| Hy4.1 Flash, Hy4 Flash | `"chat_template_kwargs": {"reasoning_effort": "no_think"}` |
| Inkling 2 Mini | always reasons |
| Muse Glimmer 1.5 | always reasons; `"reasoning_effort": "low"` is the shortest |
| NemoChonk | always reasons; `"reasoning_effort"` takes `low`, `high` (default) and `max`; `none` and `chat_template_kwargs` are refused with HTTP 400 |

### Pictures on Hy4 Flash and Hy4.1 Flash

Off by default. On the 4 x RTX 3090 profile, switch them on for a start with `VISION=1`, or once with setup, which saves the answer:

```bash
VISION=1 venv/bin/merlin serve hy4flash ~/models/hy4flash      # or hy4.1flash
./setup.sh --model hy4flash --vision                           # --no-vision: text only again
```

- Up to 8 megapixels per picture (`MAX_PIXELS` lowers the limit), PNG, JPEG or WebP, sent as `image_url` in a chat request.
- The price: more experts sit in host RAM, so text is slower (about 4 % with one request, 3 to 12 % with eight at once, measured on Hy4.1 Flash).
- Not together with `--swarm` or the KV RAM cache; at most 8 sessions and 262,144 tokens of context.
- Large solid block digits can be misread.
- Without `VISION=1` a request with a picture is refused with HTTP 400 (`... is not a multimodal model`).
- `merlin serve` does not read setup's saved answer: give `VISION=1` there. The start message says whether pictures are on.

### Script guard

Off by default. If replies in English or another European language come back with stray Chinese characters, start the server with `MERLIN_SCRIPT_GUARD=latin`: it masks Chinese, Japanese and Korean characters in thinking, answers and tool calls. It stays off for a request whose own output format asks for such characters. One request can turn it on or off for itself with `"vllm_xargs": {"merlin_script": "latin"}` or `"off"`.

## Serve on your network

Pass `--host 0.0.0.0` to `./setup.sh`. Setup generates a key, shows it once and keeps it in `.merlin/api-key`; clients send it as a bearer token:

```bash
export OPENAI_API_KEY="$(cat .merlin/api-key)"
curl -s "http://my-server:8000/v1/models" -H "Authorization: Bearer $OPENAI_API_KEY"
```

Started by hand, set `HOST=0.0.0.0` and `VLLM_API_KEY`; without a key every client that can reach the machine gets in. Merlin is meant for your own network: put a reverse proxy with TLS in front before opening it wider.

## Choose your GPUs

```bash
GPUS=5,6 venv/bin/merlin serve ~/models/27b                  # 27B on GPUs 5 and 6 (TP=2)
GPUS=9,10,11,12 PORT=8101 venv/bin/merlin serve ~/models/27b # 27B on GPUs 9-12, its own port
venv/bin/merlin serve ~/models/27b --tp 1 --instances 4      # four one-GPU servers, ports 8100-8103
```

Without P2P, run several one-GPU 27B servers; `merlin serve` prints the `--tp 1 --instances N` command. Which layouts are tested for which model: [hardware.md](merlin/hardware-matrix.md).

How `merlin serve` picks:

- **Profile.** With no `--profile`, the largest tested layout that fits one card class on this host; if no tested row fits, the largest untested one, labelled as such. `--tp N` limits the tensor-parallel size; `--profile ID` names a row (still checked against the hardware). `--instances N` prefers the layout with the most tested instances (16 x 3090 `--instances 2` starts two tested quads, not two untested octos).
- **Cards.** `GPUS=` / `CUDA_VISIBLE_DEVICES=` always win. Otherwise idle cards are taken (a card holding more than 1 GiB is skipped), tested cards first, never across card classes.
- **Host memory.** A Flash-Next start is refused when the host memory available now is below the layout's resident floor (about 69 GiB at four workers, plus about 2 GiB per worker above four). The reclaimable page cache (`inactive_file`) is not counted as used.
- **Reduced pools.** A card under its row's VRAM class (A10, A10G and L4 report 22.5 GiB) gets a KV pin lowered by the shortfall, in whole blocks, shown as `reduced pool`; rows that keep a smaller class's pin (`serve.pin_vram_gib`) lose nothing on a larger card.
- `merlin list [checkpoint] [--arch sm_80|sm_86|sm_89] [--cards N] [--vram GB]` prints every profile with its status and hardware.

## Running under systemd

`merlin serve` exits **78** when it refuses a configuration on purpose (an unqualified row or flag combination, a value out of range, a checkpoint that does not match its row). Retrying repeats it, so a supervisor must not restart it.

```ini
[Service]
ExecStart=/opt/merlin-engine/venv/bin/merlin serve /models/flash-next
Restart=on-failure
RestartSec=10
StartLimitIntervalSec=3600
StartLimitBurst=5
RestartPreventExitStatus=78
LimitMEMLOCK=infinity
```

| Exit | Meaning | Restart? |
|---|---|---|
| 0 | a stop you asked for | no |
| 78 | configuration refused by design | never: fix the unit or the environment |
| 1 | engine start or verification failed, host-RAM floor missed | yes, bounded by `StartLimitBurst` |
| 2 | usage error, port in use, unreadable file | yes, bounded |
| 3 | no usable profile for the GPUs found | yes, bounded |

## When something is wrong

| Symptom | What to do |
|---|---|
| Setup stops with `FAIL` lines | Each line carries its fix; neither the engine nor the model was downloaded. Fix it and run `./setup.sh` again. |
| Unsure the host is ready | `merlin doctor` |
| Unsure what will start | `merlin serve <model> --dry-run` |
| First start seems stuck | It compiles kernels first; wait for the `Ready` line. |
| `/health` returns 503 | The engine stalled for 120 s or hit an error (see the log at ERROR). Restart the server. |
| A download broke off or a checksum failed | Run `./setup.sh` again; it resumes and names any file to delete. |
| Qwen4 PLE pack mismatch | Set `PLE_TABLE=bf16` for the BF16 pack, or unset it. |
| Filing a bug | `merlin doctor --report` writes one redacted file; read it, then attach it. |

More: [SETUP.md](SETUP.md).

## Uninstall

Delete `.merlin/`, `venv/`, `.vllm-cache/` and the `.build-*` files in the checkout, the models folder (`~/models/<model>` by default), and `~/.cache/uv` if nothing else uses uv. Nothing else was written: no packages, services, shell profiles or system paths.
