# setup.sh: install and serve in one command

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh
```

`setup.sh` checks the host, asks a few questions (Enter takes the recommended answer, computed from the GPUs and RAM it
finds), shows every download with its size, installs the engine from the prebuilt release wheel (about 1.5 minutes;
nothing system-wide, no sudo), downloads and verifies the checkpoint, and starts the server in the foreground.
Ctrl+C stops it; `./setup.sh` again starts it straight away with the saved answers and asks nothing.
To update, stop the server, then `git pull && ./setup.sh`: the engine updates without re-downloading the model.
The plain clone above follows `main`, which is where 3.0.3.0 and its in-place Qwen4 upgrade live (an existing 3.0.2.5 Qwen4 folder is
upgraded by fetching only the changed files, see [Upgrading Qwen4-35B-A3B from 3.0.2.5](#upgrading-qwen4-35b-a3b-from-3025)).
A checkout of a release tag is on no branch, so `git pull` cannot move it; run `git checkout main && git pull` to return to `main`.

New to serving? [How to serve](how-to-serve.md) walks through it end to end, from the first run to a networked endpoint.

## What a run looks like

```
Merlin 3.0.3.0 setup (by Halt95)
  repo     ~/merlin-engine
  host     GPUs 4 x NVIDIA GeForce RTX 3090 (24 GB), P2P on, driver 610.43.02, RAM 96 GiB

Model  (Enter = recommended)
  1) flash-next         115.3 GiB  Qwen3.8 Flash-Next W4A16 (the reference recipe)  (recommended)
  2) swift1.5           115.3 GiB  Swift 1.5 Flash-Next W4A16 (UkisAI fine-tune)
  3) swift1.5-huihui    115.3 GiB  Swift 1.5 Huihui Flash-Next W4A16 (abliterated)
  4) 27b                 15.9 GiB  Qwen3.8 27B W4A16 (dense; 1, 2 or 4 cards)
  5) 27b-thinkingcap     15.9 GiB  ThinkingCap Qwen3.8 27B W4A16 (BottleCap AI; separate weight
                                   licence)
  6) nemotron-super-vl   67.9 GiB  Nemotron 3.5 Super VL 120B-A12B W4A16 (4 cards)
  7) ornith1.5           66.4 GiB  Ornith 1.5 122B-A10B W4A16 (4 x 24 GB; with or without P2P)
  8) inkling2-mini       18.8 GiB  Inkling 2 Mini (official NVFP4/MXFP8; 1, 2 or 4 x 3090 testing, 48 GB
                                   Ada untested)
  9) hy4flash           142.1 GiB  Hy4 Flash W4A16 + FP8 or BF16 Engram (4 or 8 cards, 24 GB sm_86
                                   or 48 GB sm_89)
 10) qwen4-35b-a3b      42.3 GiB  Qwen4-35B-A3B W4A16 (official Qwen 4 MoE; 4 x and 2 x RTX 3090 tested,
                                   other rows untested)
 11) qwen4-35b-a3b-abliterated  42.3 GiB  Qwen4-35B-A3B-abliterated W4A16 (huihui-ai's model on the rotated W4A16 recipe; 4 x and 2 x RTX 3090 tested,
                                   other rows untested)
     why flash-next: 4 x GeForce RTX 3090, P2P on, 96 GiB RAM: fn-quad-3090 [tested] fits with the
     qualified RAM

Model [flash-next]:

Layout  (Enter = recommended)
  1) default  fn-quad-3090 [tested] on GPUs 0,1,2,3  (recommended)
     why default: what merlin serve picks

Layout [default]:

Models folder (an existing download is reused) [~/models/flash-next]:

Access
  1) local    this machine only (127.0.0.1)
  2) network  every host that can reach this machine (0.0.0.0), an API key is required

Access [local]:

Port [8000]:

Your answers  (nothing is downloaded or saved yet)
  1) model   flash-next
  2) layout  default layout
  3) folder  ~/models/flash-next
  4) access  local (127.0.0.1)
  5) port    8000

Change an answer? (Enter = no, or 1-5) [no]:

Downloads
  engine wheel                                                  130 MB
    github.com/halt95/merlin-engine release merlin-v3.0.3.0
  Python packages (224 from release/requirements-0.35.lock)    3.7 GiB
    PyPI via uv (cached after the first install); about 11.2 GiB installed
  checkpoint flash-next                                      115.3 GiB
    Hugging Face halt95/Qwen3.8-Flash-Next-W4A16-Merlin @ cec53e9 -> ~/models/flash-next
    40 files, 115.3 GiB in all, size from Hugging Face API
  --------------------------------------------------------------------
  total                                                      119.1 GiB

Serve
  HOST=127.0.0.1 PORT=8000 ~/merlin-engine/venv/bin/python ~/merlin-engine/merlin_cli.py serve flash-next       ~/models/flash-next

Proceed with the downloads above? (y/n) [y]:
```

Then the engine installs (`release/install-env.sh` with the wheel, then `--verify`), `hf download` fetches the
checkpoint (resumable), every file is checked against `models/<model>/checkpoint.sha256`, `merlin doctor` prints the
hardware report, and the server starts:

```
Endpoint: http://127.0.0.1:8000/v1  (OpenAI-compatible; /v1/messages for /v1/messages clients)
Test (once the log says `Application startup complete`):
  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "flash-next-v2", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 32}'
Ctrl+C stops the server; ./setup.sh starts it again without questions.
```

## Host checks (before anything is downloaded)

Every failure prints the exact fix and stops. Nothing is installed system-wide; the fixes are the only lines that
mention `sudo`. The bootstrap itself (uv and Python 3.13 into `.merlin/`, about 60 MB, both checksum-verified) runs
before the Python checks because the checks are written in Python; a `--dry-run` fetches neither and runs on any
`python3` 3.10+ it finds, or says what a real run would fetch.

| Check | Requirement | Fix printed |
|---|---|---|
| platform | Linux x86-64 | (the wheel and the lock are built for it) |
| glibc | 2.34 or newer (`--from-source`: 2.31); checked by `./setup.sh` before it fetches anything | a distribution with glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9 or newer) |
| curl, tar, git, sha256sum | present | `sudo apt install curl tar git coreutils` |
| NVIDIA driver | `nvidia-smi` present, R580 or later (CUDA 13) | `sudo apt install nvidia-driver-580-open` (or the .run installer), reboot |
| GPUs | at least one card with a Merlin layout | `merlin doctor` explains what fits |
| compiler | GCC/G++ >= 11 for the release wheel (serving JIT-compiles FlashInfer and Triton code; 11 and 12 are a `WARN`, untested), >= 13 for `--from-source`: `CC` / `CXX`, else the remembered pair, else `cc` / `c++`; a `gcc-13` / `g++-13` (or 14, 15) pair on PATH is found by itself and remembered in `.merlin/setup.json` | Ubuntu 24.04 `sudo apt install gcc-13 g++-13`; Ubuntu 22.04 the same after `sudo add-apt-repository ppa:ubuntu-toolchain-r/test`; RHEL 9 `sudo dnf install gcc-toolset-13-gcc gcc-toolset-13-gcc-c++` with `CC` / `CXX` set to `/opt/rh/gcc-toolset-13/root/usr/bin/gcc` / `g++`; Debian 12 packages no GCC 13. Then `./setup.sh` again |
| git | a git clone (not a ZIP), tracked tree clean | `git clone`; commit or revert changes |
| patch, flock | GNU `patch` and `flock` (util-linux); the FlashInfer tile patch needs both, and checking now avoids a failure after the downloads | `sudo apt install patch util-linux` |
| host RAM | Flash-Next: the resident need of the PLE table and KV RAM cache the flags ask for (Flash-Next FP8, cache off: 69 GiB floor, 96 GiB qualified; Qwen4 with the table in RAM and the cache off: 69 GiB with the FP8 table, about 88 GiB with the BF16 table; [the table below](#flash-next-host-ram-ple-table-and-kv-ram-cache)) against host RAM (MemTotal, lowered to the cgroup `memory.max`) and, on real hardware, the memory available now (MemAvailable, capped by what the cgroup has left); 27B / Super VL: a warning below 32 GiB | a smaller `--kv-ram-cache`, add RAM, or `--model 27b` |
| disk | per filesystem: the wheel download, uv's package cache (up to 3.7 GiB), the new venv (about 11 GiB), the previous venv while the new one verifies, and the checkpoint's remaining bytes (a resume needs only what is still missing) | free space or `--models-dir` |
| models folder | empty, or this model's checkpoint; a folder holding another checkpoint (by its `config.json` or verified marker) is refused | `--models-dir` another folder |
| `--from-source` only | cargo, cmake, ninja | rustup; `sudo apt install cmake ninja-build` |

NUMA is not a check, but it changes how the server starts: with more than one NUMA node holding memory, the launcher runs the engine under `numactl --interleave=all` (the host-RAM tables then use every memory controller; +2 to +7 % decode on a cross-NUMA 2× A30 host, [discussion #56](https://github.com/halt95/merlin-engine/discussions/56) by [privat](https://github.com/privat)). Install `numactl` (`sudo apt install numactl`) to get it; without it the server starts as before with one warning. `MERLIN_NUMA_INTERLEAVE=0` opts out, `=1` forces it. `merlin doctor` shows the node count and the choice. Details: [How to serve](how-to-serve.md#hosts-with-more-than-one-numa-node).

## Questions

| Question | Default (Enter) | Flag |
|---|---|---|
| model | recommended from the hardware: Flash-Next on 4 x 24 GB (or 2 x 48 GB) with >= 96 GiB RAM; otherwise the 27B; the reason is shown | `--model flash-next\|swift1.5\|swift1.5-huihui\|27b\|27b-thinkingcap\|nemotron-super-vl\|ornith1.5\|inkling2-mini\|hy4flash\|qwen4-35b-a3b\|qwen4-35b-a3b-abliterated` (the last is huihui-ai's abliterated Qwen4-35B-A3B on the rotated pack; the 2 x, quad and quad TP4 RTX 3090 rows are tested, every other row untested) |
| layout | what `merlin serve` picks (the largest tested layout that fits), with every other tensor-parallel size and every `--instances N` partition the host allows listed; one exception: a single-card 27B pick on a multi-card class without P2P recommends `--tp 1 --instances N` over all idle cards, with the measured reason (4 x CMP 170HX: TP1 x 4 = 873 tok/s, TP2 x 2 = 523, TP4 = 371; each single-card server takes images up to 4 MP, the multi-card layouts 8 MP) -- this is setup's recommendation only, `merlin serve`'s own default is unchanged | `--tp N`, `--instances N` (Qwen4-35B-A3B: four cards run TP2 x PP2; TP4 with expert parallelism off is an opt-in named row; TP above 4, and TP4 with expert parallelism on, are refused) |
| drafter (Flash-Next family) | asked only on the rows with a qualified DFlash2 geometry (the three 4 x 3090 P2P rows: Flash-Next, Swift1.5, Swift1.5-Huihui; and the Swift1.5 / Swift1.5-Huihui `-nop2p` rows): `mtp` (recommended; the bigger pool: 5 x 131K or 3 x 262K) or `dflash2` (eight streams +33.8 %, one stream -4.5 % against MTP on `fn-quad-3090`; 1 x 262K or 2 x 131K only; downloads the drafter). On the Qwen4-35B-A3B 2 x and 4 x RTX 3090 rows the question is asked too, with `dflash2` recommended (3.0.2.5); `--yes`, a piped run and every other row takes its registered default: `mtp`, and `dflash2` on every Qwen4 row (the two asked rows and the other Qwen4 rows, each at its registered DFlash2 default) | `--spec mtp\|dflash2` |
| swarm (Flash-Next 4 x 3090, Qwen4-35B-A3B 2 x / quad 3090 (32 sessions, DFlash2), 27B quad-card and Inkling 2 Mini two- and four-card 3090 rows; Hy4 Flash quad by flag) | asked only on the rows that have a swarm cap: no (the default session cap, 8 on Flash-Next and Inkling and 24 on the 27B quad card); yes serves up to 24 / 32 / 24 sessions with the KV RAM cache set to 48g on Flash-Next and the 27B and 12 GiB per rank on Inkling (experimental; Inkling tested on four cards, stalled in testing on two; with the host KV tier on, step time at 24 sessions is well above the tier-off step time, fix planned for 3.0.3.1); the Hy4 Flash quad row takes `--swarm` for 16 sessions at 3 GiB per rank (16 seats tested, 24 untested); `--yes`, a piped run and every other row take no | `--swarm` / `--no-swarm` |
| Engram pack (Hy4 Flash) | not asked: FP8 Engram tables (about 60 GiB pinned in host RAM). The BF16 Engram tables (about 118 GiB pinned, about 198 GiB of host RAM available) are chosen with the flag; setup sizes the host RAM, memlock and disk checks for the pack and starts the launcher with `ENGRAM` set to match | `--engram fp8\|bf16` |
| models folder | `~/models/<model>` (with `--ple int6` still the FP8 checkpoint; the INT6 overlay is `<folder>-int6`); an existing folder is reused and skipped when its checksums pass | `--models-dir DIR` |
| access | this machine only (127.0.0.1); network (0.0.0.0) generates an API key, shows it once, and keeps it in `.merlin/api-key` (mode 0600); clients send `Authorization: Bearer <key>`; any other saved bind (a specific address such as `192.0.2.10` or `fd00::5`, the IPv6 wildcard `::`, the IPv6 loopback `::1`) is offered as a third choice, `keep`, and is the default, so Enter or `--yes --reconfigure` never changes it; only the literal loopback addresses 127.0.0.1 and ::1 serve without an API key: `localhost` is a name, and setup saves it as 127.0.0.1 (and says so) | `--host 127.0.0.1\|0.0.0.0`, `--api-key KEY` |
| port | the model's default: 8000 for every model except the 27B and ThinkingCap, 8100 | `--port P` |

After the last question setup lists the answers. A number asks that question again (another model also asks its own layout, folder and port again); Enter, or `n`, carries on. Answers given by flags are listed but not offered. Nothing is downloaded or saved before the download confirmation, so `n` there, or Ctrl+C at any point before it, leaves nothing behind of the engine packages, the checkpoint downloads or the saved answers (the shell bootstrap can already have fetched uv and Python and created `.merlin/` before the question).

Answers are saved per model: the folder, port and layout of Flash-Next are never applied to 27B. `--model 27b` after a
Flash-Next run takes 27B's own saved answers, or its defaults. The PLE table and the KV RAM cache are flags, never
questions: [Flash-Next host RAM](#flash-next-host-ram-ple-table-and-kv-ram-cache).

## Network access and API-key scope

The generated key (`VLLM_API_KEY` or `--api-key`) protects the route prefixes `/v1`, `/v2`, `/inference`, `/cohere`,
`/generative_scoring`, `/tokenize` and `/detokenize`. It does **not** authenticate `/invocations` (the SageMaker generation
endpoint), or ops routes such as `/metrics`, `/version`, `/health` and `/ping`. A network bind (`HOST=0.0.0.0`, `--host ::`,
or a LAN address) therefore remains reachable through these unguarded routes even when an API key is set. The launcher
warns on a non-loopback bind, including when a key is configured.

Keep the backend on `HOST=127.0.0.1` behind a reverse proxy that authenticates every published route, including
`/invocations` and the ops routes, or restrict network access with a firewall or private network. An API key alone
does not secure the whole listener.

Image and media URLs in requests are fetched as in upstream vLLM: any host, with redirects followed. If untrusted
clients can reach the server, restrict fetches with `--allowed-media-domains`.

On a shared server, upstream also trusts client-supplied `multi_modal_uuids` / content-part `uuid` values as
multimodal cache identities when no processor or media kwargs are set. Reusing a UUID can reuse another request's
cached image embedding; an API key does not provide per-client cache isolation. Give mutually untrusted clients
separate server instances, or have a trusted gateway strip or reject these UUID fields before forwarding requests.

## Flash-Next host RAM: PLE table and KV RAM cache

Flash-Next holds its PLE ("n-gram") embedding table in host RAM, one copy per server. Qwen4-35B-A3B (its pack is on Hugging Face, pinned by commit: FP8 PLE on `main`, BF16 PLE on the `ple-bf16` branch) holds a smaller one: the table and the token embedding take about 20 GiB with the FP8 table (the default; the table alone is about 19 GiB) and about 39 GiB with the BF16 variant (about 38 GiB for the table), which is an opt-in (`--ple bf16` on setup and `merlin pull`, `PLE_TABLE=bf16` on `merlin serve`, `merlin verify --ple bf16` for its checksum list); the whole-server need has not been measured. Setup's host-RAM gate for one Qwen4 server on two or four cards, with the table in RAM and the KV RAM cache off, is 69 GiB of available memory with the FP8 table and about 88 GiB with the BF16 table (the 69 GiB Flash-Next floor plus the 19 GiB the BF16 table adds); these are setup thresholds, separate from the 20 / 39 GiB table-plus-embedding figures above and from the unmeasured whole-server peak. Setup asks nothing about the
table or the KV RAM cache (the answers list shows both, with the flag that changes each): the FP8 table and the cache off are the defaults, and two flags opt in, on `./setup.sh` and
on `merlin serve` alike (so the cache can be turned on without running setup again):

- `--kv-ram-cache SIZE` turns on a host-RAM cache for the prefix KV blocks the GPU pool evicts: a later request that
  shares the prefix gets them restored from RAM instead of recomputed. It does not add context (the GPU KV pool is
  unchanged) and it does not change the session cap (`--swarm`, below, does); it is host RAM (an optional NVMe level can sit under it: `--kv-disk-cache`, below). SIZE is the host RAM the cache takes per server,
  in whole GiB: `24g`, `24G`, `24gib` or `24`; `0` turns a saved one off. It is split over the server's ranks
  (TP x PP) into the engine knob `MERLIN_KV_HOST_TIER_GIB` (the KV host tier, GiB per rank): `--kv-ram-cache 24g` on
  the four-rank TP2 x PP2 layout is 6 GiB per rank. With `--instances N` every server gets SIZE. A size that does not
  split into whole GiB per rank is rounded down (`--kv-ram-cache 22g` on four ranks is 20g, 5 GiB per rank) and the
  plan says so. The smallest size holds one 262K restore unit on every rank, rounded up to whole GiB per rank; a
  smaller one is refused before anything starts, and the refusal names the smallest size or `0` (off). The smallest
  size per server:

  | Layout | Smallest size |
  |---|---|
  | Flash-Next family on four cards: RTX 3090 (with or without P2P, PP4 too), RTX 4090 (PP4 too), 32 GB, 48 GB (TP2 x PP2, or TP4 on `fn-4x48g-tp4-sm89`) | `8g` |
  | Flash-Next family, 8 x RTX 3090: TP2 x PP4 / TP4 x PP2 | `8g` / `16g` |
  | Flash-Next family, 8 x 48 GB Ada (TP2 x PP4) | `8g` |
  | Flash-Next family, 2 x 48 GB PP2 (sm_86, sm_89) | `6g` |
  | Flash-Next, one 80 GB sm_80 card | `4g` |
  | Flash-Next, 2 x 80 GB sm_80: TP2 / PP2 | `4g` / `6g` |
  | Flash-Next family, 2 x 64 GB sm_80 PP2 | `6g` |
  | Flash-Next family, 3 x 32 GB sm_80 PP3 | `6g` |
  | Flash-Next family, four sm_80 cards (24, 32, 40, 64 or 80 GB) | `8g` |
  | Qwen3.8-27B and ThinkingCap, one / two / four cards, any hardware | `9g` / `10g` / `12g` |
  | Ornith 1.5, with or without P2P | `4g` (fallback) |
  | Hy4 Flash, four / eight RTX 3090 (3 GiB per rank; a candidate, not yet qualified on hardware) | `12g` / `24g` |

  The BF16 KV variant of an FP8 row (a generated `-kv-bf16` launcher) needs more, for example `12g` on 4 x RTX 3090;
  the refusal names it.
  Ornith 1.5 has no recorded block count, so it keeps a `4g` fallback (1 GiB per rank) that is not yet verified to
  hold one restore unit. A direct recipe launch checks `MERLIN_KV_HOST_TIER_GIB` against the same per-rank minimum.
  The plan prints the per-server, per-rank and total sizes.
  It is experimental on the Flash-Next family (the MTP drafter, and the DFlash2 drafter on `fn-quad-3090` at 48g or more) and on the 27B and ThinkingCap (RecoverSSM
  path only); Ornith 1.5 accepts it on its RecoverSSM path, untested ⚫, and the plan says so. Setup saves the flag with the other answers and passes it to
  `merlin serve`; it never exports the knob itself, and `merlin serve --kv-ram-cache` overrides an exported one.
  Capacity is computed from the resolved KV layout and the restore-unit manifest. The tier is one cache with the GPU pool (the allocator demotes a block to RAM before reusing it),
  so it has no mirror floor: there is no minimum size below which it holds nothing, and its capacity is about the
  size you give it, less a few blocks of in-flight transfer credit per rank. What it restores is one restore unit
  per prefix boundary: the full-attention chain (the QSA main and compressed-index groups included) up to 262,144
  tokens, any sliding-window tail, and one recurrent (GDN/PLE) state per recurrent group; the QSA ring slots never
  move. The unit size comes from the resolved KV layout, so it differs per profile (about 4 GiB over four ranks on
  `fn-swift1.5-quad-3090`; the engine logs the exact figure). The cache needs room for at least one 262K restore
  unit. Sizes below the minimum above are refused. Sizes above the row's tested size are untested ⚫ and the plan says so: the row's `--swarm` size where it has one (64g on the Qwen4-35B-A3B quad rows, 48g on its 2 x 3090 row), else 48g, the largest size qualified as a default; the 27B also has recorded runs at 96g (hit rate and host memory in the CHANGELOG Known limits), which do not qualify that size.
  The cache locks its memory and fails closed when it cannot (the refusal says so): under systemd set
  `LimitMEMLOCK=infinity`; in a container run `ulimit -l unlimited`, or use a privileged LXC or CAP_IPC_LOCK.
- `--context SIZE` (experimental) serves this many tokens per request (`512k` = 524,288) and is saved per model; Enter
  and `--yes` keep native. Setup checks the layout's KV pool before downloading; the YaRN recipe is built from the
  checkpoint's `config.json` at serve time.
- `--swarm` (experimental) serves the row's tested high-concurrency cap instead of its default: up to 24 sessions on the
  Flash-Next 4 x 3090 profiles (default 8), 32 on the 27B quad card, TP4 (default 24). The Qwen4-35B-A3B 3090 rows are different since 3.0.3.0: default 24 sessions, `--swarm` 32 on two and four cards, the KV RAM cache at 16 GiB per rank on four cards (64g) and 24 GiB per rank on two (48g) with `--swarm` and under DFlash2; tested at the 24-seat default on two and four cards (and TP4) and at the 32-seat DFlash2 `--swarm` cap on two cards (2026-12-13), four cards (2026-12-14) and four cards without P2P (2026-12-15, 32 of 32 streams); TP4 and the no-P2P PP4 row have no swarm cap and refuse `--swarm`; the 32-seat MTP `--swarm` tier has no passing test on any Qwen4 row, and every other Qwen4 row has no swarm cap and refuses `--swarm` (the [Qwen4 page](merlin/qwen4.md) has the numbers). Two rows are new in 3.0.2.4: Inkling 2 Mini on two and four RTX 3090s (24 sessions instead of 8, KV host cache at 12 GiB per rank; tested on four cards, stalled in testing on two; with the host KV tier on, step time at 24 sessions is well above the tier-off step time, fix planned for 3.0.3.1) and Hy4 Flash on the
  four-card 3090 row (16 sessions instead of 8, 3 GiB per rank, CUDA-graph capture capped at 64; the 24-seat arm stalled at admission,
  the fix is in this release; 16 seats stay untested until they are re-run with it, and 24 are untested); every other Inkling and Hy4 row refuses
  `--swarm` while its cap is provisional. The Flash-Next and 27B caps were tested with the KV RAM
  cache at 48g (12 GiB per rank over four ranks), so `--swarm` needs that: without `--kv-ram-cache` setup and `merlin
  serve` set the cache to 48g and say so, and the RAM check counts it; a smaller `--kv-ram-cache` is refused, never
  raised, and so is `--kv-ram-cache 0` beside swarm mode (a saved answer included: setup says which flag to change; the
  question is not asked while `--kv-ram-cache 0` is given). It is refused on rows with no swarm cap (the message names the
  rows that have one) and with `--spec dflash2`, except on the Qwen4 DFlash2 rows and, since 3.0.3.0, on `fn-quad-3090`, where `--spec dflash2 --swarm` is an opt-in (Flash-Next stays on MTP by default). `merlin serve` counts an exported `SWARM=1` as `--swarm` and checks an
  exported `MERLIN_KV_HOST_TIER_GIB` instead of overwriting it. An exported `SEQS` still wins over every cap. A row whose
  swarm cap has not been run on the reference host says "untested ⚫ (expected to work)" in the notes. Setup asks once, default no, on rows that have a swarm cap; `--no-swarm`
  turns a saved answer off. On a profile that has a swarm cap, setup's notes and the plan say which cap applies (default or `--swarm`; setup does not
  read an exported `SEQS`, `merlin serve` does and warns when it is above the default).
- `--ple fp8|int6` picks the PLE table: `fp8` (47.68 GiB, the default) or `int6`, the INT6 g32 table (38.74 GiB; it
  passed the 3.0.1 quality checks against FP8 on flash-next and swift1.5). There is no second checkpoint: flash-next,
  swift1.5 and swift1.5-huihui carry byte-identical FP8 PLE shards, and one INT6 PLE pack serves flash-next and swift1.5.
  swift1.5-huihui is refused for now: its MTP acceptance with the INT6 table fell past the threshold; serve it with FP8.
  With `--ple int6` setup (and `merlin pull <model> --ple int6`)
  verifies the FP8 checkpoint in `--models-dir`, downloads the pack once into `flash-next-ple-int6` beside it
  (`MERLIN_PLE_PACK_DIR` points at a local copy instead), and builds
  `<folder>-int6`: relative symlinks to the FP8 checkpoint's files and the pack's shards plus a generated `config.json`
  and index (`ple_embedding_dtype` `int6_g32`). The FP8 files are never changed. On a filesystem without symlinks the
  overlay uses hard links when everything shares one filesystem, else setup refuses (it never copies the table). A
  re-run keeps a current overlay and rebuilds a stale one (a changed FP8 checkpoint, pack or checksum list).
  `merlin serve <model> <folder>-int6 --ple int6` refuses an overlay that is stale or whose checkpoint or pack is
  unverified; `merlin verify <folder>-int6 --ple int6` re-hashes the checkpoint and the pack and checks the overlay.
  A container must mount the common parent of the checkpoint, the pack and the overlay (e.g. `-v ~/models:/models`),
  or the relative links do not resolve. `merlin serve` refuses an INT6 checkpoint without `--ple int6`; `--ple fp8`
  drops a saved `int6`. There is no INT4 table.
- `--ple-store ram|disk` picks where the PLE table lives (experimental). `ram` is the default. `disk` reads rows from the
  checkpoint's own files through the page cache, so the server no longer holds the table (47.68 GiB FP8, 38.74 GiB INT6):
  in our run free memory after startup was 47.7-47.8 GiB (FP8) and 38.8-38.9 GiB (INT6) higher than with `ram`, and the
  output was token for token identical at temperature 0. It costs speed: decode is about 2 % slower once the table is
  cached (median +1.8 % FP8, +2.3 % INT6; up to about 5 % on all-new random text at 262K), 9-11 % slower on the first send of
  a text whose rows are not cached yet (+9 % FP8, +11 % INT6; about +3 % on the second send), and the first token of a cold
  262K prompt takes +7 % to +53 % longer with FP8 and +16 % with INT6; cached, it is unchanged. With a large
  `--kv-ram-cache` (96g on a 152 GiB host) the table never fully warms: about +10-11 % decode at 262K and +15-30 % first
  token for as long as it runs. Measured with the FP8 table and the INT6 pack on 4 x RTX 3090 and one Gen4 NVMe; other disks
  and layouts are untested ⚫, and a slower disk will cost more. The figures were measured on the 0.32 tree; on 3.0.2 (vLLM 0.33) the
  FP8 table was re-measured against `ram` (output identical, decode and warm first token within run-to-run noise),
  and the INT6 figures are from the 0.32 tree. Setup asks after the models folder, for the Flash-Next
  family, only when every table file is on local NVMe; elsewhere it says why in one line and stays on RAM. Enter always
  means RAM; the question says so when your flags would not fit with the table in RAM and would fit on NVMe. `--yes` never
  asks. A saved `disk` is checked on every run and goes back to RAM once the table (with `--ple int6`, the pack) is no
  longer on NVMe; an explicit `--ple-store disk` stays, and `merlin serve --ple-store disk` on other storage warns and runs.
  The table is read once after startup only if the free memory, less any KV RAM cache and 4 GiB, can hold all of it. Do not
  write to, touch, `chmod`, link, move or remove the table's files while the server runs: the server stops when it sees
  one change. [How to serve](how-to-serve.md#the-ple-table-on-nvme-experimental) has the full table and its limits.

The host-RAM check adds, per server, the table (none under `--ple-store disk`, with a warning below 16 GiB of page cache), the rest of the server (the measured FP8 floor less the FP8 table: about
21.3 GiB at four workers, plus 2 GiB per worker above four) and the cache, and refuses flags that do not fit, naming the
largest `--kv-ram-cache` that would:

| PLE table | `--kv-ram-cache` (per rank, 4 ranks) | resident need, 4 workers | smallest container |
|---|---|---|---|
| FP8 | off | 69 GiB | 72 GiB tested minimum (96 GiB qualified) |
| FP8 | 16g (4 GiB) | 85 GiB | 96 GiB |
| FP8 | 24g (6 GiB) | 93 GiB | 96 GiB |
| INT6 g32 | off | 60.06 GiB (estimate) | unmeasured (no capped-host boot yet) |
| INT6 g32 | 32g (8 GiB) | 92 GiB (estimate) | 96 GiB |

Only FP8 with the cache off has measured boots (the 69 GiB floor, 96 GiB qualified; tested minimum 72 GiB, where a capped
host booted and passed 262K, while 64 GiB was OOM-killed at boot, so a 64 GB host is unsupported and the launcher refuses
below the floor; `MERLIN_SKIP_RAM_CHECK=1` keeps it a warning). The other rows are estimates from
that floor and the measured 9 GiB table difference (67 vs 58 GiB used on the reference host); none has booted
under a capped container yet, so setup warns on them.

With `--ple-store disk` the resident need is the figure above less the PLE table (about 21 GiB at four workers with FP8 and
no cache), computed and not booted on a capped host; the run measured the table's share (free memory rose by 47.7-47.8 GiB with
FP8 and 38.8-38.9 GiB with INT6, on a 152 GiB host). The table then sits in the page cache, which counts as free memory
and which the kernel can take back. For the table to stay warm, the free memory left after the server and the KV RAM cache
must hold it (about 48 GiB with FP8, 39 GiB with INT6, plus 4 GiB of headroom); otherwise it is read as requests need it.

## Drafter: MTP or DFlash2

`--spec mtp|dflash2` (on `./setup.sh` and `merlin serve`; default `mtp`, except `dflash2` on the Qwen4-35B-A3B rows below) picks the speculative drafter. `dflash2` is
incoai's DFlash2 block-diffusion drafter: one stream -4.5 % and eight streams +33.8 % decode against MTP on `fn-quad-3090` (3.0.3.0), but its KV pool is 495,480 tokens
(pin 3,628,072,960 B = 173 whole 20 MiB blocks, FP32 GDN state, align-mode prefix caching; the engine replay of 3.0.3.0), which holds 1 x 262K (2 x 131K) by the engine's fit,
fewer sessions than MTP's pool. It runs only on the Flash-Next family rows
with a qualified DFlash2 geometry, the three 4 x 3090 P2P rows and the Swift1.5 / Swift1.5-Huihui `-nop2p` rows, and on the Qwen4-35B-A3B rows; every other row, and 27B, Super VL and Ornith (which run
their own MTP head), refuse it, as does the launcher for a raw `SPEC=dflash2`. On cards that report a little less VRAM
than their class the DFlash2 pin is lowered the same way as the MTP one and the plan marks it untested ⚫.
`./setup.sh --spec dflash2` downloads `incoai/Qwen3.8-Flash-Next-DFlash2` at its pinned revision (about 1.2 GB) to
`flash-next-dflash2` beside the checkpoint folder (`~/models/flash-next-dflash2` with the default `~/models/<model>`;
`<parent of DIR>/flash-next-dflash2` with `--models-dir DIR`), checks `config.json` and `model.safetensors` against
`models/flash-next/dflash2.sha256`, and starts the server with `DFLASH2_MODEL` set. Both setup and
`merlin serve --spec dflash2` take the drafter from, in order: `DFLASH2_MODEL` when set; `flash-next-dflash2` beside
the checkpoint folder when it holds the drafter; `~/models/flash-next-dflash2` when it holds one (where earlier
releases put it with any `--models-dir`, so an existing copy is not downloaded again); otherwise the folder beside the
checkpoint, where setup downloads it. The start-up note names the folder taken. `merlin serve` refuses before boot when
the drafter is not there.

Since 3.0.2.5 DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GB on the Hub, checked against `models/qwen4-35b-a3b/dflash2.sha256`) is the default drafter on every Qwen4-35B-A3B row (the two RTX 3090 rows since 3.0.2.5, every row since 3.0.3.0): `./setup.sh --model qwen4-35b-a3b` and `merlin pull qwen4-35b-a3b` fetch it into `qwen4-35b-a3b-dflash2` beside the checkpoint, and `--spec mtp` opts out (a saved 3.0.2.4 `mtp` answer is not kept). The drafter is licensed Apache-2.0 (LICENSE commit e2d573467f835d61d460885e34eb2b0fdd52f187) and Merlin does not redistribute it; seats (24 by default and 32 with `--swarm` since 3.0.3.0), swarm and numbers are on the [Qwen4 page](merlin/qwen4.md).

## Flags

| Flag | Effect |
|---|---|
| `--yes` / `-y` | no questions: the recommended (or given) answers, downloads confirmed |
| `--reconfigure` | ask again (the saved answers are the defaults) |
| `--dry-run` | print the checks, answers, download plan and serve command; download nothing, write nothing (not even the answers) |
| `--simulate SPEC` | run the checks and plan against preflight's fabricated hardware (`4x3090`, `2x3090:ram=64`, `4x4090:nop2p`, ...); implies `--dry-run` unless `--no-start` (nothing ever starts on simulated hardware) |
| `--no-start` | install and download, then stop before `merlin serve` |
| `--rehash` | hash every checkpoint file again even when the verified marker is current |
| `--kv-ram-cache SIZE` | Flash-Next and the 27B (both experimental: a session evicted under heavy concurrent prefill may recompute, output identical) and Ornith 1.5 (untested ⚫): a host-RAM cache for evicted prefix KV blocks (restored instead of recomputed; no extra context or sessions; host RAM, with an optional NVMe level under it, see the `--kv-disk-*` rows), SIZE GiB per server (`24g`, `24gib`, `24`; `0` = off), split evenly over its ranks; also on `merlin serve` |
| `--kv-disk-cache SIZE --kv-disk-dir PATH` | experimental, off by default: an NVMe level under `--kv-ram-cache` (needs it), `SIZE` GiB per server (`400g`, `1t`; `0` = off) in `PATH`, a folder on a local drive. Setup runs the host checks before it downloads, applies the flags to this run only and never saves them. Guide: [NVMe KV cache](merlin/kv-disk-cache.md); also on `merlin serve` |
| `--kv-disk-persist on\|off` | keep the NVMe cache across restarts (default `on`) |
| `--kv-disk-mode rw\|ro` | `rw` (default) or `ro` (serve what is on disk, never write) |
| `--kv-disk-write-budget SIZE` | most the NVMe cache writes per day, the total across ranks (default `200g`); set it from the drive's TBW |
| `--kv-disk-write-rate-max SIZE/s` | cap on the spill write rate (default auto: backs off when write latency climbs) |
| `--kv-disk-cache-prune` | delete other namespaces in the cache folder at boot (default off) |
| `--kv-disk-probe` | log a short (up to 1 GiB) burst write and read probe at boot (default off) |
| `--kv-disk-assume-nvme` | record that the folder is NVMe when a container or VM hides the drive type; the O_DIRECT check still runs |
| `--swarm` / `--no-swarm` | Flash-Next 4 x 3090 and 27B quad-card rows (experimental): the row's tested high-concurrency cap, 24 / 32 sessions instead of 8 / 24, with the KV RAM cache set to the tested 48g unless `--kv-ram-cache` gives at least that; a smaller cache is refused; also on `merlin serve --swarm`. Since 3.0.3.0 `fn-quad-3090` also takes `--spec dflash2 --swarm` (opt-in) and the Qwen4-35B-A3B 3090 rows serve 24 sessions by default and 32 with it (KV RAM cache 64g on four cards, 48g on two). 3.0.2.4 adds two rows: Inkling 2 Mini on two and four RTX 3090s (24 sessions, 12 GiB per rank; tested on four cards, stalled in testing on two; with the host KV tier on, step time at 24 sessions is well above the tier-off step time, fix planned for 3.0.3.1) and Hy4 Flash on four RTX 3090s (16 sessions, 3 GiB per rank; untested); every other Inkling and Hy4 row refuses it |
| `--spec mtp\|dflash2` | Flash-Next: the drafter, `mtp` (default) or `dflash2` (eight streams +33.8 %, one stream -4.5 % against MTP on `fn-quad-3090`; 1 x 262K or 2 x 131K only; downloads the drafter). Qwen4-35B-A3B rows: `dflash2` is the default (every row since 3.0.3.0; the 2 x and 4 x RTX 3090 rows since 3.0.2.5), `mtp` opts out; also on `merlin serve` and `merlin pull` |
| `--ple fp8\|int6\|bf16` | Flash-Next: the PLE table, `fp8` (default) or `int6` (INT6 g32: the family pack laid over the FP8 checkpoint as `<folder>-int6`; flash-next and swift1.5 only, swift1.5-huihui not yet qualified); Qwen4-35B-A3B: `bf16` selects the BF16 n-gram table pack (`PLE_TABLE=bf16` on `merlin serve`); also on `merlin serve` and `merlin pull` |
| `--ple-store ram\|disk` | Flash-Next: where the PLE table lives, `ram` (default) or `disk` (experimental: read from the checkpoint's files on NVMe, frees the table's host RAM, about 2 % slower decode once cached, 9-11 % on text not read before; measured on 4 x RTX 3090 with one NVMe, other setups untested ⚫); Qwen4-35B-A3B: experimental, FP8 table (measured on 2 x RTX 3090: frees ~19 GiB, 177.5 vs 177.9 tok/s); the BF16 table (`--ple bf16`) also works from disk (opt-in) but decoded about 11 % slower than from RAM (155.1 vs 173.9 tok/s, one stream, 4K) on a host whose page cache was busy, and it needs about 38 GiB of free page cache to stay warm (the launcher warns below that); also on `merlin serve` |
| `--from-source` | compile the engine (about 1.5 h on 8 cores) instead of taking the release wheel |
| `--help` | the option list |

Non-interactive example: `./setup.sh --yes --model 27b --models-dir /data/27b --host 0.0.0.0 --api-key "$KEY" --port 8100 --tp 2`.

Environment overrides: `MERLIN_WHEEL=<file>` installs a local copy of the release wheel, `MERLIN_WHEEL_URL=<url>` fetches
it from elsewhere (both still checked against `release/merlin-wheel.sha256`); `MERLIN_RELEASE_VERSION` overrides the
release version, which setup reads from the wheel name in `release/merlin-wheel.sha256` (the tag the wheel was uploaded to; the
`## Merlin <version>` heading of `docs/CHANGELOG.md` is the fallback when the wheel name carries no release); `MERLIN_UV_VERSION` another uv (checked against its published `.sha256` only);
`HF_TOKEN` is passed to the Hugging Face API and to `hf download` when set (no Merlin checkpoint needs it); `CC` / `CXX` name the compiler
pair (remembered).

## Downloads

The plan is shown with sizes before anything starts and confirmed once, after the questions (`--yes` skips the
question; a saved re-run asks nothing). An unknown size is shown as unknown, never as zero.

- uv (26 MB) and Python 3.13 (33 MB) into `.merlin/`, only when the host has none: uv's archive is checked against the
  release's published `.sha256` and, for the pinned version, the digest recorded in `setup.sh`;
- the engine wheel from the GitHub release `merlin-v<version>` named by `release/merlin-wheel.sha256`, verified against
  that sha256 (a wrong file is deleted, not installed); `curl -C -` resumes a partial download; the asset name with
  `+`, its `%2B` form and the `.` form GitHub may rename it to are all tried;
- the Python packages of `release/requirements-0.35.lock` (224 pins with hashes), fetched by uv and cached, so a
  reinstall takes them from the cache;
- the checkpoint, by the venv's `hf download` (resumable), pinned to one revision: the one `checkpoint.sha256` or
  `release/download-sizes.json` records. A checkpoint whose Hugging Face revision is not public yet
  (a pack waiting for its upload step) is served from a local copy only
  (`--models-dir`); nothing is downloaded from a moving `main`.

Checkpoint sizes come from the Hugging Face API, or from `release/download-sizes.json` when it is unreachable.

## Verification

After the download every file in `models/<model>/checkpoint.sha256` is hashed. A pass writes
`<models folder>/.merlin-verified.json` (the model, the checksum list's hash, each file's size and mtime). Later runs
skip the full re-hash while those match, and re-hash whenever the list, the file set, a size or an mtime changed, or
with `--rehash`. The trade-off: a corruption that keeps a file's size and mtime passes until `--rehash` (a 115 GiB
re-hash takes minutes, which is why the marker exists). A failure names the files; delete them and run again
(`hf download` fetches them anew).

`merlin pull <model> [--models-dir DIR] [--rehash] [--dry-run]` runs only the download and verification: no GPU,
driver or compiler check, no serving choice. It uses the engine venv's `hf` when there is one, else a small
`.merlin/hf` environment with the lock's huggingface-hub, so it works on a host that only downloads.

## Re-runs and updates

- `./setup.sh` again: the saved answers (`.merlin/setup.json`) are used, nothing is asked (not even the download
  confirmation), the venv is reused when `.merlin/state.json` records the same wheel sha, lock hash and commit, the
  checkpoint is skipped when its marker is current, and the server starts.
- Stop the server first, then `git pull && ./setup.sh`: the engine is installed editable, so `git pull` already
  changes the Python source a running server imports, before setup starts. Every server started from this checkout
  holds `.merlin/serve.lock`; a reinstall stops at once, with nothing changed, while one runs (a server started
  by an older launcher does not hold it: restart it once after updating). A moved commit, changed lock or changed
  wheel reinstalls the engine: the working venv is
  moved aside and the build products the install writes into the checkout (`vllm/*.so`, the flash-attn and
  third_party trees, `vllm/vllm-rs`, `vllm/_version.py`, `.build-products*`, `.build-source`) are copied to
  `.merlin/products-old-*`; the new venv is installed and verified, then both copies are removed. If the install or
  the verify fails, the old venv and the old products come back and setup checks the products as the launcher does
  before it says the previous install is restored (a copy that cannot be restored or checked is kept and named). The
  copy needs free disk the size of the products for the length of the install. The packages come from uv's cache; the model is never
  re-downloaded. The install holds `.merlin/setup.lock`: a second `./setup.sh` in the same checkout stops at
  once with a message instead of moving the first one's venv. A `.merlin/venv-old-*` left by an
  install that was killed is named at the end of the next successful install and kept until you remove it.
- `./setup.sh --reconfigure`: the questions again, with the saved answers as defaults.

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

## Where things live

| Path | Content |
|---|---|
| `.merlin/bin/` | uv (fetched, or a link to the one on PATH) and a `python3` link to the repo-local Python, for `release/install-env.sh` |
| `.merlin/python/` | the uv-managed Python 3.13 (`UV_PYTHON_INSTALL_DIR`) |
| `.merlin/downloads/` | the release wheel |
| `.merlin/setup.json` | the answers (model, host, compiler; folder, port and layout per model, and the flags that apply to the model: `--ple` for Flash-Next, `--kv-ram-cache` and `--swarm` for Flash-Next and the 27B, `--swarm` also for Inkling 2 Mini and Hy4 Flash), mode 0600 |
| `.merlin/api-key` | the API key for network access, mode 0600 (`.merlin/` itself is 0700) |
| `.merlin/state.json` | the install record (wheel sha, lock hash, commit, venv) |
| `.merlin/setup.lock` | held while the engine installs, so two `./setup.sh` runs never install over each other |
| `.merlin/serve.lock` | held shared by every running server of this checkout and exclusively by an install, so an install never moves a running server's venv |
| `.merlin/hf/` | the download-only `hf` environment (`merlin pull` without the engine) |
| `venv/` | the engine environment `release/install-env.sh` created |
| `.build-source`, `.build-products`, `.build-products.sha256`, `.build-native`, `.build-flashinfer.sha256` | install-env's provenance, product hashes, native-source identity and FlashInfer patch record, in the checkout; the launchers check them at every start |
| `.vllm-cache/` | compile / Triton caches the launcher writes |
| `~/.cache/uv/` | uv's package cache (about 3.7 GiB; `uv cache clean` empties it) |
| `<models folder>` | the checkpoint and its `.merlin-verified.json` marker |

`.merlin/`, `venv/`, `.vllm-cache/` and the `.build-*` files are git-ignored.

## Uninstall

Delete:

- inside the checkout: `.merlin/`, `venv/`, `.vllm-cache/` and the `.build-*` files;
- the models folder (`~/models/<model>` by default, or your `--models-dir`);
- with `--ple int6`: the INT6 PLE overlay next to it (`<folder>-int6`) and the INT6 PLE pack beside it
  (`flash-next-ple-int6`, unless `MERLIN_PLE_PACK_DIR` pointed at your own copy);
- with `--spec dflash2`, or on any Qwen4-35B-A3B row (DFlash2 is the default drafter there) (`qwen4-35b-a3b-dflash2` beside the checkpoint folder): the DFlash2 drafter (`flash-next-dflash2` beside the models folder, plus
  `~/models/flash-next-dflash2` if an earlier release put it there, or the folder `DFLASH2_MODEL` names);
- `~/models` itself once it is empty;
- uv's package cache, `~/.cache/uv` (`$UV_CACHE_DIR`, or `$XDG_CACHE_HOME/uv`, when set), if you do not use uv
  otherwise;
- the Hugging Face folder that `hf download` writes, `~/.cache/huggingface` (`$HF_HOME`, or
  `$XDG_CACHE_HOME/huggingface`, when set). Setup's downloads go straight into the models folder, so here they leave
  only `hf`'s update-check stamps (`.check_for_update_done` and similar dot files) and its `xet/` folder (the Xet
  transfer cache and one log per download; `$HF_XET_CACHE` when set); the `hub/` model cache (`$HF_HUB_CACHE`) is not
  used. The folder is shared with every other Hugging Face tool, so removing it is your choice: delete `xet/` and the
  stamps if you use other Hugging Face tools, the whole folder if you use none.

Setup installs no system packages, services or shell profiles and writes no system paths.

## Manual route

The pieces `setup.sh` drives are documented on their own: [release/install-env.sh](../release/README.md) (the venv),
`hf download` plus `sha256sum -c models/<model>/checkpoint.sha256` (the checkpoint), `merlin doctor` and
`merlin serve` ([README](../README.md#quick-start)).
