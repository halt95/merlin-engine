# How to serve

From GPUs to a running, OpenAI-compatible endpoint in one command. Merlin runs on Linux x86-64 with glibc 2.34 or newer and NVIDIA Ampere or Ada cards (sm_80, sm_86, sm_89). RAM and disk needs per checkpoint: [SETUP.md](SETUP.md).

## 1. Install and start

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine
./setup.sh                              # Flash-Next, the recommended default
./setup.sh --model 27b --port 8100      # Qwen3.8-27B
./setup.sh --model qwen4-35b-a3b        # Qwen4-35B-A3B
./setup.sh --yes --model <name>         # no questions, recommended answers
```

Setup checks the host, asks a few questions (Enter takes each recommended answer), shows every download with its size and asks once, then installs into `venv/` and starts the server on `127.0.0.1`. Nothing needs sudo.
It is ready when `merlin: Ready: ...` prints (`MERLIN_READY_BANNER=0` turns that line off); the first start compiles kernels and takes longer.

| Later | Command |
|---|---|
| Start again | `./setup.sh` |
| Update the engine | Ctrl+C, then `git pull && ./setup.sh` |
| Change your answers | `./setup.sh --reconfigure` |
| See the plan, change nothing | `./setup.sh --dry-run` |
| Stop the server | Ctrl+C |

## 2. Merlin commands

`./setup.sh` remembers its answers per model; `merlin serve` takes the same choices as flags. All setup options: [SETUP.md](SETUP.md#flags).

Commands run from the checkout as `venv/bin/merlin`.

| Command | What it does |
|---|---|
| `merlin serve <model>` | serve on the largest tested layout for the GPUs found |
| `merlin serve <model> --dry-run` | print the profile, cards, environment and command; start nothing |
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
| `--instances N` | N servers on separate cards and consecutive ports, in the foreground |
| `--wait-ready SECONDS` | with `--instances`: wait until every instance answers `/health` |
| `--context SIZE` | tokens per request (`512k` = 524,288); past 262K adds YaRN ([below](#longer-context-with-yarn-flash-next)) |
| `--spec mtp\|dflash2` | drafter; DFlash2 is the default on every Qwen4 row (`--spec dflash2 --swarm` is also an opt-in on four RTX 3090 Flash-Next) |
| `--swarm` | experimental: more concurrent requests where the model page lists it (KV RAM cache) |
| `--kv-ram-cache SIZE` | experimental: keep evicted prefixes in host RAM (for example `24g`) |
| `--kv-disk-cache SIZE --kv-disk-dir PATH` | experimental, untested until gated: a third level on local NVMe under the RAM cache ([NVMe KV cache](merlin/kv-disk-cache.md)) |
| `--ple fp8\|int6` | Flash-Next and Swift1.5 embedding table; `int6` saves about 9 GiB of host RAM |
| `--ple-store ram\|disk` | experimental: keep the Flash-Next, Qwen4 or Hy4 Flash table on NVMe ([below](#the-ple-table-on-nvme-experimental)) |
| `-- <vLLM args>` | pass anything after `--` straight to vLLM |

Setup takes `--tp`, `--instances`, `--context`, `--spec`, `--swarm`, `--kv-ram-cache`, `--ple` and `--ple-store` like `merlin serve` (plus `--model`, `--models-dir`, `--host`, `--api-key`, `--port`, `--yes`, `--reconfigure`); it has no `--profile`, `--wait-ready` or `-- <vLLM args>`: use `merlin serve` for those.
Per-model limits of each flag are on the [model pages](../models/README.md); every flag and environment variable is in the [CHANGELOG](CHANGELOG.md#3030-new-flags-and-environment-variables) (the newest table; earlier releases have their own).

Common environment variables:

- `GPUS=0,1` picks cards; `PORT=8101` the port (`MERLIN_SKIP_PORT_CHECK=1` skips the in-use check).
- `HOST=0.0.0.0` with `VLLM_API_KEY` serves on your network.
- `SEQS` and `MAXLEN` override the session cap and context length; `P2P=on` or `P2P=off` picks the P2P row.
- `PLE_TABLE=bf16` serves the Qwen4 BF16 table pack (`merlin serve` has no `--ple bf16`).

#### Hosts with more than one NUMA node

On a host where more than one NUMA node holds memory (a two-socket board, or cards on different sockets) the launcher starts the engine under `numactl --interleave=all`, so the host-RAM tables (PLE, n-gram) spread over every memory controller instead of sitting on one. A community run on a cross-NUMA 2× A30 host measured +2 to +7 % decode with prefill unchanged ([discussion #56](https://github.com/halt95/merlin-engine/discussions/56) by [privat](https://github.com/privat)). The plan notes say `NUMA: N nodes, engine memory interleaved`, and `merlin doctor` prints the node count, each card's node and whether interleave will be used. A single-node host is not touched.

- Needs `numactl` on `PATH` (`sudo apt install numactl`). Without it, or where it cannot run (a container whose seccomp profile blocks `set_mempolicy` needs `--cap-add SYS_NICE`), the launcher prints one warning and starts the engine as before.
- `MERLIN_NUMA_INTERLEAVE=0` turns it off; `=1` forces it on (also on a one-node host) and refuses to start when `numactl` is missing.
- A `numactl` or `taskset` you started the launcher under (a memory policy or a narrower CPU set) is kept and nothing is wrapped around it; so is the placement the `AUTO_TOPO` selector picks.

#### The PLE table on NVMe (experimental)

`--ple-store disk` reads the Flash-Next (also Qwen4 and Hy4 Flash) embedding table from NVMe instead of RAM (about 2 % slower). Default is `ram`.

- Use it only if RAM is tight and the checkpoint is on local NVMe.
- Do not modify the checkpoint files while serving.

### Longer context with YaRN (Flash-Next)

No profile turns YaRN on by default. `--context SIZE`, or `-- --max-model-len N` above 262K, adds the override; an explicit `--hf-overrides` wins. For 393,216 tokens:

```bash
venv/bin/merlin serve ~/models/flash-next -- --max-model-len 393216 --hf-overrides '{"text_config": {"max_position_embeddings": 393216, "rope_parameters": {"rope_type": "yarn", "factor": 1.5, "original_max_position_embeddings": 262144, "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "mrope_interleaved": true}}}'
```

| Length | `factor` | `max_position_embeddings` | `--max-model-len` | Tested with |
|---|---|---|---|---|
| 393K | 1.5 | 393216 | 393216 | 🟢 MTP and DFlash2 |
| 524K | 2.0 | 524288 | 524288 | 🟢 MTP |
| 917K | 4.0 | 1048576 | 917504 | historical (3.0.2.x recipe evidence; not available on 3.0.3.0: the launcher refuses a context above the 886,980-token pool) |

The drafter keeps its native RoPE, so acceptance can drop past 262K.

## 3. Talk to it

The server speaks the OpenAI API at `http://127.0.0.1:8000/v1`, and `/v1/messages`. Each checkpoint answers to a model name:

| Checkpoint | `--model` | Model name in requests | Default port |
|---|---|---|---|
| Flash-Next | `flash-next` | `flash-next-v2` | 8000 |
| Swift1.5 | `swift1.5` | `flash-next-v2` | 8000 |
| Swift1.5-Huihui | `swift1.5-huihui` | `flash-next-swift-huihui` | 8000 |
| Qwen3.8-27B | `27b` | `qwen38-27b` | 8100 |
| ThinkingCap | `27b-thinkingcap` | `qwen38-27b` | 8100 |
| Nemotron 3.5 Super VL | `nemotron-super-vl` | `svl` | 8000 |
| Ornith 1.5 | `ornith1.5` | `ornith` | 8000 |
| Hy4 Flash | `hy4flash` | `hy4flash` | 8000 |
| Qwen4-35B-A3B | `qwen4-35b-a3b` | `qwen4-35b-a3b` (alias `qwen4`) | 8000 |
| Qwen4-35B-A3B-abliterated | `qwen4-35b-a3b-abliterated` | `qwen4-35b-a3b-abliterated` (alias `qwen4-abliterated`) | 8000 |
| Inkling 2 Mini (experimental) | `inkling2-mini` | `inkling2-mini` | 8000 |

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "flash-next-v2", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 64}'
```

```python
from openai import OpenAI

# The client reads OPENAI_API_KEY: set it to anything when served locally, to the key setup generated on a network (step 4).
client = OpenAI(base_url="http://127.0.0.1:8000/v1")
reply = client.chat.completions.create(model="flash-next-v2", messages=[{"role": "user", "content": "Say hello."}])
print(reply.choices[0].message.content)
```

Coding agents and chat clients (opencode, Cline/Roo, Aider, Continue): [Connect a client](clients.md).

- **Images:** up to 8 MP (Nemotron 3.4 MP, one-card 27B 4 MP). Untrusted clients: add `-- --allowed-media-domains <host>`.
- **Health.** `/health` returns 503 when the engine completes no step for 120 s with requests in flight (`VLLM_MERLIN_HEALTH_STALL_S` changes it, `0` turns it off).

Thinking is on by default; a short `max_tokens` can end inside the reasoning with empty `content`.

Since 3.0.3.0 (vLLM 0.35): a chat request with no tools keeps tool-call markup as literal text on the Qwen and Flash-Next models, and Inkling 2 Mini parses it. `stop_token_ids` takes at most 128 ids per request.

| Model | Turn thinking off per request |
|---|---|
| Qwen3.8 checkpoints | `"chat_template_kwargs": {"enable_thinking": false}` |
| Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated | `"reasoning_effort": "off"` |
| Hy4 Flash | `"chat_template_kwargs": {"reasoning_effort": "no_think"}` |
| Inkling 2 Mini | always reasons |

### Script guard (multilingual use)

The script guard is on by default on every model: it masks CJK, Hiragana, Katakana and Hangul tokens in thinking and in answers, so a server that must answer in those scripts needs it off. `MERLIN_SCRIPT_GUARD=off` turns it off for the server (export it before `merlin serve`); `"vllm_xargs": {"merlin_script": "off"}` turns it off for one request. Details: the [options table](CHANGELOG.md#3030-new-flags-and-environment-variables).

## 4. Serve on your network

Answer `network` at the Access question (or pass `--host 0.0.0.0`). Setup generates a key, shows it once and keeps it in `.merlin/api-key`; clients send it as a bearer token:

```bash
export OPENAI_API_KEY="$(cat .merlin/api-key)"
export SERVER_HOST="my-server"   # this machine's name or address
curl -s "http://$SERVER_HOST:8000/v1/models" -H "Authorization: Bearer $OPENAI_API_KEY"
```

Started by hand (`merlin serve`), set `HOST=0.0.0.0` and `VLLM_API_KEY`; without a key every client that can reach the machine gets in.
Merlin is meant for your own network: put a reverse proxy with TLS in front before opening it wider. Streams send a keep-alive every 15 s; `-- --sse-keep-alive-interval 0` turns it off.

## 5. Choose your GPUs

Setup's Layout question covers the common cases. By hand:

```bash
GPUS=5,6 venv/bin/merlin serve ~/models/27b                  # 27B on GPUs 5 and 6 (TP=2)
GPUS=9,10,11,12 PORT=8101 venv/bin/merlin serve ~/models/27b # 27B on GPUs 9-12, its own port
venv/bin/merlin serve ~/models/27b --tp 1 --instances 4      # four one-GPU servers, ports 8100-8103
venv/bin/merlin serve ~/models/flash-next --dry-run                 # print the plan, start nothing
```

- **`GPUS=`** (or `CUDA_VISIBLE_DEVICES=`) uses exactly those cards; the layout follows the count.
- **`--instances N`** runs in the foreground; if one instance exits, all stop (exit 1).
- **`AUTO_TOPO=1`** (opt-in) orders any multi-GPU group by PCIe topology; with `MERLIN_PCIE_IPC_TUNE_BUS_IDS=1` the tuned IPC cache records the PCI bus order and re-tunes when it changes. `AUTO_TOPO=strict` refuses to start instead of guessing.
- **Without P2P,** run several one-GPU 27B servers: `merlin serve` prints the `--tp 1 --instances N` command.
- **Optional RTX 3090 upgrades:** PCIe P2P and Zagitta's GPU unlock both speed Merlin up and neither is required; see [the unlock](merlin/hardware-matrix.md#optional-host-upgrade-gpu-unlock-geforce-ga102).

## 6. Which GPUs run what

The tested hardware, every profile and the full table for other cards are in the [hardware matrix](merlin/hardware-matrix.md); `venv/bin/merlin list` prints the profiles on your machine.

### Which checkpoint runs where

Full 262K-token conversations held at once; `merlin serve` and `./setup.sh` pick the setup from the GPUs they find. 🟢 tested on our hardware, ⚫ the engine's estimate, not yet run by us.

| Setup | Flash-Next, Swift1.5, Huihui | Qwen3.8-27B, ThinkingCap | Ornith 1.5 | Qwen4-35B-A3B |
|---|---|---|---|---|
| 1× RTX 3090 | needs 4 cards | 🟢 1 | needs 4 cards | no row |
| 2× RTX 3090 | needs 4 cards | 🟢 3 | needs 4 cards | 🟢 4 |
| 4× RTX 3090 | 🟢 3 | 🟢 7 | 🟢 3 | 🟢 15 |
| 8× RTX 3090 | ⚫ 16 | 🟢 2 servers × 7 | 🟢 2 servers × 3 | ⚫ ~20 (`--profile`; ~35 with `--spec mtp`) |

Without P2P the same layouts run with P2P off (the 2-card Qwen4 row needs P2P).
Qwen4 TP4 (`--tp 4`, expert parallelism off) is opt-in, tested on 4× RTX 3090; TP4 with expert parallelism and TP above 4 are refused.
Other cards and models: [hardware matrix](merlin/hardware-matrix.md).

## 7. Switch or add a model

One server runs one model. To add another:

```bash
./setup.sh --model ornith1.5      # its own questions and folder; only its checkpoint is downloaded
./setup.sh --model swift1.5       # back again: saved answers, nothing to download
./setup.sh --model hy4flash       # picks its row from the cards it finds
venv/bin/merlin pull 27b          # download and verify only, without serving
```

Answers are kept per model, so one model's folder, port and layout never apply to another.

## 8. When something is wrong

| Symptom | What to do |
|---|---|
| Setup stops with `FAIL` lines | Each line carries its fix; nothing was downloaded. Fix it and run `./setup.sh` again. |
| Unsure the host is ready | `merlin doctor` |
| Unsure what will start | `merlin serve <model> --dry-run` |
| First start seems stuck | It compiles kernels first; wait for the `Ready` line. |
| `/health` returns 503 | The engine stalled for 120 s or hit an error (see the log at ERROR). Restart the server. |
| A download broke off or a checksum failed | Run `./setup.sh` again; it resumes and names any file to delete. |
| Qwen4 PLE pack mismatch | Set `PLE_TABLE=bf16` for the BF16 pack, or unset it. |
| Qwen4 shards unverified | Run `merlin verify <dir> --checkpoint qwen4-35b-a3b`. |
| Filing a bug | `merlin doctor --report` writes one redacted file; read it, then attach it. |

All options and where each file lives: [SETUP.md](SETUP.md).

## 9. Uninstall

Delete `.merlin/`, `venv/`, `.vllm-cache/` and the `.build-*` files in the checkout, the models folder (`~/models/<model>` by default), and `~/.cache/uv` if nothing else uses uv. Nothing else was written: no packages, services, shell profiles or system paths.
