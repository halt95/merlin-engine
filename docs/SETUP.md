# setup.sh: install and serve in one command

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh
```

`setup.sh` checks the host, asks a few questions (Enter takes the recommended answer, worked out from your GPUs and RAM), shows every download with its size, installs the engine from the prebuilt release wheel (about 1.5 minutes; nothing system-wide, no sudo), downloads and verifies the model, and starts the server in the foreground. Ctrl+C stops it; `./setup.sh` again starts it with the saved answers and asks nothing.

To update, stop the server, then `git pull && ./setup.sh`. The engine updates; the model is not downloaded again. A checkout of a release tag is on no branch, so `git pull` cannot move it: use `git fetch origin main && git checkout FETCH_HEAD && ./setup.sh` there.

For serving options after setup, see [Serving](how-to-serve.md). For what runs on which cards, see [Hardware](merlin/hardware-matrix.md).

## What a run looks like

```
Merlin 3.0.3.3 setup (by Halt95)
  host     GPUs 4 x NVIDIA GeForce RTX 3090 (24 GB), P2P on, driver 610.43.02, RAM 96 GiB

Model  (Enter = recommended)
  1) flash-next         115.3 GiB  Qwen3.8 Flash-Next W4A16 (the reference recipe)  (recommended)
  ...
Layout  (Enter = recommended)
Models folder (an existing download is reused) [~/models/flash-next]:
Access: 1) local (127.0.0.1)  2) network (0.0.0.0, an API key is required)
Port [8000]:

Downloads
  engine wheel                                                  130 MiB
  Python packages (224 from release/requirements-0.35.lock)    3.7 GiB
  checkpoint flash-next                                      115.3 GiB
  total                                                      119.1 GiB

Proceed with the downloads above? (y/n) [y]:
```

Then the engine installs, the model downloads (resumable) and is checked against `models/<model>/checkpoint.sha256`, `merlin doctor` prints a hardware report, and the server starts. The log ends with the endpoint (`http://127.0.0.1:8000/v1`, OpenAI-compatible) and a `curl` test line.

## Host checks (before anything is downloaded)

Every failure prints the exact fix and stops before anything is downloaded. Nothing is installed system-wide; the fixes are the only lines that mention `sudo`.

| Check | Requirement | Fix printed |
|---|---|---|
| platform | Linux x86-64 | (the wheel and the lock are built for it) |
| glibc | 2.34 or newer | a distribution with glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9 or newer) |
| curl, tar, git, sha256sum, patch, flock | present | `sudo apt install curl tar git coreutils patch util-linux` |
| NVIDIA driver | R580 or later (CUDA 13) | `sudo apt install nvidia-driver-580-open` (or the .run installer), reboot |
| GPUs | at least one card with a Merlin layout | `merlin doctor` explains what fits |
| compiler | GCC/G++ 11 or newer for the release wheel (11 and 12 warn: serving JIT-compiles FlashInfer and Triton code); 13 or newer for `--from-source`; `CC` / `CXX` pick one and it is remembered | Ubuntu 24.04 `sudo apt install gcc-13 g++-13`, then `./setup.sh` again |
| git | a git clone (not a ZIP) with a clean tracked tree | `git clone`; commit or revert changes |
| host RAM | the model's resident need ([table below](#flash-next-host-ram-ple-table-and-kv-ram-cache)) against host RAM and what is free now; 27B and Super VL warn below 32 GiB | a smaller `--kv-ram-cache`, add RAM, or `--model 27b` |
| disk | the wheel, uv's package cache (up to 3.7 GiB), the new venv (about 11 GiB) and the model's remaining bytes, per filesystem | free space or `--models-dir` |
| models folder | empty, or this model's checkpoint; a folder holding another checkpoint is refused | `--models-dir` another folder |
| `--from-source` only | cargo, cmake, ninja | rustup; `sudo apt install cmake ninja-build` |

With more than one NUMA node holding memory, the launcher runs the engine under `numactl --interleave=all` (install `numactl` to get it; `MERLIN_NUMA_INTERLEAVE=0` opts out).

## Questions

| Question | Default (Enter) | Flag |
|---|---|---|
| model | recommended from the hardware: Flash-Next on 4 x 24 GB with at least 96 GiB RAM, otherwise the 27B | `--model flash-next\|swift1.5\|swift1.5-huihui\|27b\|27b-thinkingcap\|nemotron-super-vl\|ornith1.5\|inkling2-mini\|hy4flash\|hy4.1flash\|qwen4-35b-a3b\|qwen4-35b-a3b-abliterated\|qwen4-35b-a3b-thinkingcap\|nemochonk\|muse-glimmer` |
| layout | what `merlin serve` picks (the largest tested layout that fits); the other sizes and `--instances N` partitions are listed | `--tp N`, `--instances N` |
| drafter | asked only where DFlash2 is qualified: `mtp` (bigger KV pool) or `dflash2` (Qwen4 rows default to it) | `--spec mtp\|dflash2` |
| swarm | asked only on rows with a swarm cap: no (default session cap) or yes (more sessions, with a KV RAM cache; experimental) | `--swarm` / `--no-swarm` |
| pictures (Hy4.1 Flash, Hy4 Flash) | no; asked on four RTX 3090 with P2P, not with `--swarm` or the KV RAM cache | `--vision` / `--no-vision` |
| Engram pack (Hy4 Flash) | FP8 tables; BF16 tables need about 198 GiB of host RAM | `--engram fp8\|bf16` |
| models folder | `~/models/<model>`; an existing folder is reused when its checksums pass | `--models-dir DIR` |
| access | this machine only (127.0.0.1); network (0.0.0.0) generates an API key, shows it once and keeps it in `.merlin/api-key` | `--host 127.0.0.1\|0.0.0.0`, `--api-key KEY` |
| port | 8000 (Qwen3.8-27B and its ThinkingCap: 8100) | `--port P` |

After the last question setup lists the answers; a number asks that one again. Nothing is downloaded or saved before the download confirmation. Answers are saved per model in `.merlin/setup.json`. The PLE table and the KV RAM cache are flags, never questions.

## Network access and API-key scope

The generated key (`VLLM_API_KEY` or `--api-key`) protects the route prefixes `/v1`, `/v2`, `/inference`, `/cohere`, `/generative_scoring`, `/tokenize` and `/detokenize`. It does **not** authenticate `/invocations` (the SageMaker generation endpoint), or ops routes such as `/metrics`, `/version`, `/health` and `/ping`. A network bind (`HOST=0.0.0.0`, `--host ::`, or a LAN address) therefore stays reachable through these routes even when a key is set. The launcher warns on a non-loopback bind, including when a key is configured.

Keep the backend on `HOST=127.0.0.1` behind a reverse proxy that authenticates every published route, including `/invocations` and the ops routes, or restrict access with a firewall or private network. An API key alone does not secure the whole listener.

The server's own worker processes also open ports on the machine's network address, whatever `HOST` is. They have no authentication: let a firewall block them from other machines.

Image and media URLs in requests are fetched as in upstream vLLM: any host, with redirects followed. If untrusted clients can reach the server, restrict fetches with `--allowed-media-domains`. Upstream also trusts client-supplied `multi_modal_uuids` as multimodal cache identities, so reusing a UUID can reuse another request's cached image embedding; give mutually untrusted clients separate server instances, or have a trusted gateway strip those fields.

## Flash-Next host RAM: PLE table and KV RAM cache

The PLE ("n-gram") embedding table lives in host RAM by default, one copy per server. Setup's host-RAM gate counts it, with the KV RAM cache the flags ask for:

| PLE table | `--kv-ram-cache` (per rank, 4 ranks) | resident need, 4 workers | smallest container |
|---|---|---|---|
| FP8 | off | 69 GiB | 96 GiB qualified |
| FP8 | 16g (4 GiB) | 85 GiB | 96 GiB |
| FP8 | 24g (6 GiB) | 93 GiB | 96 GiB |
| INT6 g32 | off | 60.06 GiB (estimate) | unmeasured |

Qwen4-35B-A3B keeps a smaller table in RAM: about 19 GiB with the FP8 table (the default; 20 GiB with the token embedding) and about 38 GiB with the BF16 table (`--ple bf16`). Setup and `merlin serve` ask for about 40 GiB (FP8) or 59 GiB (BF16) of free RAM, computed from Flash-Next's measured floor with this table; not measured for Qwen4.

- `--ple-store disk` (experimental) reads the table from the checkpoint's files on NVMe instead and frees that RAM, for about 2 % slower decode on 4 x RTX 3090 once cached. `merlin serve` warns whenever it is on.
- `--ple int6` (flash-next and swift1.5 only) lays a smaller INT6 table over the FP8 checkpoint as `<folder>-int6`, saving about 9 GiB per server.
- `--kv-ram-cache SIZE` (for example `24g`) keeps prefix KV blocks the GPU evicts in host RAM and restores them instead of recomputing; output is identical to a GPU cache hit. It does not add context. A size too small to hold one 262K restore unit per rank is refused with the smallest size named (`8g` on the common four-card rows; `0` turns it off). `--kv-disk-cache SIZE --kv-disk-dir PATH` adds an experimental NVMe level under it. Both are described in [Features](features.md).
- `--swarm` raises the session cap on the tested four-card rows (and sets the KV RAM cache to the tested size). It is experimental.

The smallest `--kv-ram-cache` size per server:

| Layout | Smallest size |
|---|---|
| Flash-Next family on four cards, MTP | `8g` |
| Flash-Next family, DFlash2 | `48g` |
| Qwen3.8-27B on 1 / 2 / 4 cards | `9g` / `10g` / `12g` |
| Qwen4-35B-A3B with DFlash2, 2× / 4× | `48g` / `64g` |
| Muse Glimmer 1.5 on two RTX 3090 | `2g` |
| Muse Glimmer 1.5 on four RTX 3090 | `4g` |

## Muse Glimmer 1.5

`./setup.sh --model muse-glimmer` downloads the Merlin pack (20.2 GB) and the DFlash2 drafter (5.5 GB) beside it, checks every file and starts the server; `--models-dir DIR` with a copy of the pack uses that copy. It asks for the layout where four cards have two (`TP2xPP2`, the default, or `TP4`) and for the context length (native 1,048,576 tokens, or shorter). `--tp` and `--context` set the same without questions. `--kv-ram-cache` is offered on two RTX 3090 (TP2, `32g`) and four (TP2×PP2, `96g`, [how to size it](features.md#kv-ram-cache)). `--swarm` (experimental, four RTX 3090) serves 32 requests at once, sets the cache to `96g` and uses a smaller KV pool (6,491,646 tokens). The KV disk cache is not offered on this model yet. Cards without a profile are refused. Images are scaled to at most 4,096 tokens, about 3.2 megapixels. Video is on: one clip per request, at most 16 pictures from it, without sound. [Model page](../models/muse-glimmer/README.md).

## Drafter: MTP or DFlash2

`--spec mtp|dflash2` picks the speculative drafter. `dflash2` is incoai's block-diffusion drafter: on `fn-quad-3090` eight streams +33.8 % and one stream -4.5 % against MTP, with a smaller KV pool (one 262K session or two 131K). It runs on the Flash-Next family rows with a qualified DFlash2 geometry and on the Qwen4-35B-A3B rows (where it is the default); other rows refuse it. Setup downloads the drafter (about 1.2 GB for Flash-Next, 0.79 GB for Qwen4) to a `*-dflash2` folder beside the model folder and checks it against its checksum list.

## Flags

| Flag | Effect |
|---|---|
| `--yes` / `-y` | no questions: the recommended (or given) answers, downloads confirmed |
| `--reconfigure` | ask again (the saved answers are the defaults) |
| `--dry-run` | print the checks, answers, download plan and serve command; download and write nothing |
| `--simulate SPEC` | run the checks and plan against made-up hardware (`4x3090`, `2x3090:ram=64`, ...); implies `--dry-run` |
| `--no-start` | install and download, then stop before `merlin serve` |
| `--no-prebuild` | skip the background FlashInfer GPU module build (the first start then builds them itself) |
| `--rehash` | hash every checkpoint file again even when the verified marker is current |
| `--kv-ram-cache SIZE` | host-RAM cache for evicted prefix KV (experimental) |
| `--kv-disk-cache SIZE --kv-disk-dir PATH` | NVMe level under the KV RAM cache (experimental, off by default); more `--kv-disk-*` options in [Features](features.md) |
| `--swarm` / `--no-swarm` | the row's high-concurrency session cap (experimental) |
| `--spec mtp\|dflash2` | the drafter |
| `--spec off` | Hy4.1 Flash and Hy4 Flash: serve without the drafter; saved until `--reconfigure` |
| `--vision` / `--no-vision` | Hy4.1 Flash and Hy4 Flash on four RTX 3090: take pictures or not (off by default, saved); not with `--swarm` or the KV RAM cache |
| `--ple fp8\|int6\|bf16` | the PLE table variant (`bf16` for Qwen4 selects the BF16 pack) |
| `--reuse-from DIR` / `--no-reuse` | Qwen4 packs with `--ple`: build the other table's folder from the installed pack in `DIR` (hard links, only the differing files downloaded), or download the whole pack as before; [how much it saves](#switching-the-ple-table-of-a-qwen4-pack) |
| `--ple-store ram\|disk` | where the PLE table lives (above) |
| `--from-source` | compile the engine (about 1.5 h on 8 cores) instead of taking the release wheel |
| `--help` | the option list |

Non-interactive example: `./setup.sh --yes --model 27b --models-dir /data/27b --host 0.0.0.0 --api-key "$KEY" --port 8100 --tp 2`.

Environment overrides: `MERLIN_WHEEL=<file>` installs a local copy of the release wheel and `MERLIN_WHEEL_URL=<url>` fetches it from elsewhere (both are still checked against `release/merlin-wheel.sha256`); `HF_TOKEN` is passed to Hugging Face when set (no Merlin checkpoint needs it); `CC` / `CXX` name the compiler pair.

## Downloads

The plan is shown with sizes and confirmed once, after the questions (`--yes` skips the question). An unknown size is shown as unknown, never zero.

- uv (26 MB) and Python 3.13 (33 MB) into `.merlin/`, only when the host has none, checksum-verified.
- The engine wheel from the GitHub release `merlin-v<version>` named in `release/merlin-wheel.sha256`, verified against that sha256 (a wrong file is deleted, not installed); a partial download resumes.
- The Python packages of `release/requirements-0.35.lock` (224 pins with hashes), cached by uv.
- The model, by `hf download` (resumable), pinned to one revision. A model whose revision is not public yet is served from a local copy only (`--models-dir`).

Sizes come from the Hugging Face API, or from `release/download-sizes.json` when it is unreachable.

NemoChonk (`--model nemochonk`) is Mistral's own checkpoint. Setup shows its licence and asks before the 63.3 GB download, then checks every file against `models/nemochonk/checkpoint.sha256`. See the [model page](../models/nemochonk/README.md).

## Verification

After the download every file in `models/<model>/checkpoint.sha256` is hashed. A pass writes `<models folder>/.merlin-verified.json`; later runs skip the full re-hash while the list, file set, sizes and mtimes match, or you pass `--rehash`. A failure names the files: delete them and run again.

`merlin pull <model> [--models-dir DIR] [--rehash] [--dry-run]` runs only the download and verification, with no GPU, driver or compiler check, so it works on a host that only downloads.

## Re-runs and updates

- `./setup.sh` again uses the saved answers and asks nothing. The venv is reused when `.merlin/state.json` records the same wheel, lock and commit, and the model is skipped when its marker is current.
- Stop the server first, then `git pull && ./setup.sh`. The engine is installed editable, so `git pull` already changes the source a running server imports. Every server started from this checkout holds `.merlin/serve.lock`, and a reinstall stops at once while one runs.
- A new commit, lock or wheel reinstalls the engine. The old venv is kept aside until the new one verifies, and restored if the install or verify fails. The model is never re-downloaded.
- `./setup.sh --reconfigure` asks the questions again.

### Switching the PLE table of a Qwen4 pack

If a verified Qwen4 pack is already installed, `./setup.sh --model <model> --ple bf16` (or `--ple fp8` the other way) does not download the other pack again. It builds the new folder from the installed one: files that are byte-identical in both packs are hard-linked (no extra disk, no download), and only the files that differ are fetched at the pinned revision. The new folder is then verified in full against its own checksum list. The installed folder is never changed. The linked files are shared by both folders: deleting either folder is safe, but editing a file in place, or changing its permissions or owner (`chmod`, `chown`), changes it in both. The new folder is named `<folder>-ple-bf16` (for example `~/models/qwen4-35b-a3b-ple-bf16`; going back to FP8 uses the folder name without that suffix) unless `--models-dir` says otherwise. `--dry-run` shows the plan: files linked, files fetched, bytes.

| Model | Installed -> wanted | Download | Linked from the installed pack | Full pack (what `--no-reuse` downloads) |
|---|---|---|---|---|
| Qwen4-35B-A3B | FP8 -> BF16 | 13 files, 38.2 GiB (41.0 GB) | 68 files, 23.2 GiB | 61.4 GiB |
| Qwen4-35B-A3B | BF16 -> FP8 | 14 files, 19.1 GiB (20.5 GB) | 68 files, 23.2 GiB | 42.3 GiB |
| Qwen4-35B-A3B-abliterated | FP8 -> BF16 | 13 files, 38.2 GiB (41.0 GB) | 72 files, 23.2 GiB | 61.4 GiB |
| Qwen4-35B-A3B-abliterated | BF16 -> FP8 | 14 files, 19.1 GiB (20.5 GB) | 72 files, 23.2 GiB | 42.3 GiB |
| ThinkingCap-Qwen4-35B-A3B | FP8 -> BF16 | 15 files, 43.5 GiB (46.8 GB) | 66 files, 17.8 GiB | 61.4 GiB |
| ThinkingCap-Qwen4-35B-A3B | BF16 -> FP8 | 16 files, 24.5 GiB (26.3 GB) | 66 files, 17.8 GiB | 42.3 GiB |

The figures are the differing files of the two shipped checksum lists, sized at the pinned revisions (the files that differ are the first eleven weight shards, `config.json`, `model.safetensors.index.json`, and for FP8 also `ple_scale.safetensors`). The new folder needs about as much free space as it downloads (hard links add none); on a different filesystem the linked files are copied instead (still no download) and the disk check counts them. Flags: `--reuse-from DIR` names the installed pack, `--no-reuse` downloads the whole pack as before. A folder still holds one variant: the other table goes in its own folder.

### Upgrading Qwen4-35B-A3B from 3.0.2.5

3.0.3.0 replaced the Qwen4-35B-A3B pack under the same file names, so a 3.0.2.5 copy fails `merlin verify`. You do not need to download the whole pack again. Run the pull on the folder that holds the old pack:

```bash
venv/bin/merlin pull qwen4-35b-a3b --models-dir "$HOME/models/qwen4-35b-a3b" --dry-run   # the plan only
venv/bin/merlin pull qwen4-35b-a3b --models-dir "$HOME/models/qwen4-35b-a3b"             # plan, one question, then the swap
venv/bin/merlin pull qwen4-35b-a3b --ple bf16 --models-dir "$HOME/models/qwen4-35b-a3b-bf16"   # the BF16 pack
./setup.sh --model qwen4-35b-a3b                                                           # the same, from setup
```

Pull recognises the 3.0.2.5 pack and shows a plan: how many files change, how much it fetches, and how many files are stale. It asks once (`--yes` skips the question). It then fetches the changed files at the pinned revision, checks them against `checkpoint.sha256` and swaps them in. A rerun after an interruption resumes. `--dry-run` prints the plan and changes nothing.

- **Fetch size:** 45 files, 23.1 GiB (24.8 GB), for the FP8 pack and for the BF16 pack. The other files (37 for FP8, 36 for BF16) are unchanged and stay. Have about 24.1 GiB free for the migration alone (the check adds a 1 GiB margin), plus any engine or drafter download still outstanding.
- **Stale files:** the 55 replaced files (23.1 GiB) are moved to `<folder>/.merlin-previous-3.0.2.5/`, not deleted. To roll back, move them back. To free the space, delete that folder.
- **Abliterated lane:** it is new in 3.0.3.0, has no previous pack and is not affected.

### Troubleshooting

- **A host check fails:** the message names the fix; run `./setup.sh` again. `./setup.sh --dry-run` shows every check without installing.
- **A download is interrupted:** run `./setup.sh` again; downloads resume.
- **Checksum verification fails:** delete the files it names and run again.
- **Setup refuses to reinstall:** a server from this checkout is still running; stop it.
- **Setup asks for more host RAM than you have:** use `merlin pull` then `merlin serve`, or `--ple-store disk`.

## Where things live

| Path | Content |
|---|---|
| `.merlin/setup.json` | the saved answers (mode 0600) |
| `.merlin/api-key` | the API key for network access (mode 0600) |
| `.merlin/state.json` | the install record (wheel sha, lock hash, commit, venv) |
| `.merlin/setup.lock`, `.merlin/serve.lock` | held during an install, and by every running server |
| `.merlin/bin/`, `.merlin/python/`, `.merlin/downloads/`, `.merlin/hf/` | uv, the repo-local Python, the release wheel, the download-only `hf` environment |
| `venv/` | the engine environment |
| `.vllm-cache/` | compile and Triton caches |
| `~/.cache/uv/` | uv's package cache (about 3.7 GiB; `uv cache clean` empties it) |
| `<models folder>` | the model and its `.merlin-verified.json` marker |

`.merlin/`, `venv/`, `.vllm-cache/` and the `.build-*` files are git-ignored.

## Uninstall

Delete the checkout's `.merlin/`, `venv/`, `.vllm-cache/` and `.build-*` files, and the models folder (`~/models/<model>` by default, or your `--models-dir`) with any `-int6` or `*-dflash2` folder beside it. Optionally also uv's cache `~/.cache/uv` and the Hugging Face folder `~/.cache/huggingface` (shared with other tools; setup's downloads leave only update-check stamps and the `xet/` cache there). Setup installs no system packages, services or shell profiles.

## Manual route

The pieces setup drives are documented on their own: [release/install-env.sh](../release/README.md) (the venv), `hf download` plus `sha256sum -c models/<model>/checkpoint.sha256` (the model), `merlin doctor` and `merlin serve` ([Serving](how-to-serve.md)).
