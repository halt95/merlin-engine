# How to serve

From GPUs to a running, OpenAI-compatible endpoint in one command, then everything you can change afterwards.
Merlin runs on Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9 or newer) and NVIDIA Ampere or Ada cards (sm_80, sm_86, sm_89). Which GPUs run which checkpoint,
and every profile the engine ships, is in [Which GPUs run what](#6-which-gpus-run-what); what each checkpoint needs in
RAM and disk is in [SETUP.md](SETUP.md), and setup prints it for your choice.

## 1. Install and start

```bash
git clone https://github.com/halt95/merlin-engine.git && cd merlin-engine && ./setup.sh
```

`./setup.sh` does the whole job and asks before anything large happens. For Qwen4-35B-A3B (42.3 GiB checkpoint; 2 or 4 x RTX 3090 tested):

```bash
./setup.sh --model qwen4-35b-a3b                  # asks the same questions; Qwen4 rows serve with MTP
./setup.sh --model qwen4-35b-a3b --spec dflash2   # opt-in: RadixArk's drafter (0.8 GB) on the 2 x and 4 x RTX 3090 rows; +26.7 % decode on two RTX 3090 in one run
./setup.sh --model qwen4-35b-a3b --ple bf16 --models-dir ~/models/qwen4-35b-a3b-bf16   # the BF16 n-gram table pack, in its own folder
```

All 60 Qwen4-35B-A3B rows, with their DFlash2 and swarm marks, are under [Every profile](#every-profile) (the Qwen4-35B-A3B section is open by default).

The steps:

1. **Checks the host**: glibc (2.34 or newer), GPUs, NVIDIA driver (R580 or later), RAM, disk, compiler (GCC/G++ 11 or
   newer for the release wheel, a warning below 13; 13 or newer to build from source). A problem
   prints a `FAIL` line with the fix, and nothing is downloaded.
2. **Asks five questions**, each with a recommended answer that Enter takes, and two more only where they apply:

   | Question | Recommended on 4× RTX 3090 | Flag |
   |---|---|---|
   | Model | `flash-next` (chosen from your GPUs and RAM, with the reason shown; `--model qwen4-35b-a3b` for Qwen4-35B-A3B) | `--model` |
   | Layout | the largest tested layout for your cards | `--tp`, `--instances` |
   | Models folder | `~/models/<model>`; an existing download is reused | `--models-dir` |
   | Access | `local` (this machine only) | `--host`, `--api-key` |
   | Port | 8000 (27B: 8100) | `--port` |
   | Drafter (Flash-Next family and Qwen4-35B-A3B rows with DFlash2) | `mtp` | `--spec` |
   | Swarm mode (rows with a swarm cap) | no | `--swarm` |

3. **Lets you change an answer**: it lists them, a number asks that question again, Enter carries on.
4. **Shows every download with its size** (the prebuilt engine, the Python packages, the checkpoint) and asks once.
   `n` stops with nothing downloaded and nothing saved.
5. **Installs and starts**: the prebuilt engine into `venv/`, the checkpoint checked file by file against its
   checksums, then the server on `127.0.0.1` (port 8000; 8100 for the 27B and ThinkingCap). It is ready when
   `merlin: Ready: ...` prints the URL, model name, context length and where the key is (until then a `starting...`
   line every minute); the first start compiles kernels and takes longer than later ones. `MERLIN_READY_BANNER=0`
   turns the Ready line off.

Nothing is installed system-wide and nothing needs sudo: uv and Python 3.13 live in `.merlin/`, the engine in `venv/`.

| Later | Command |
|---|---|
| Start again (no questions) | `./setup.sh` |
| Update the engine (the model is not downloaded again) | stop the server (Ctrl+C), then `git pull && ./setup.sh` |
| Change your answers | `./setup.sh --reconfigure` |
| See the plan, change nothing | `./setup.sh --dry-run` |
| No questions at all | `./setup.sh --yes --model 27b --port 8100` |
| No questions at all, Qwen4-35B-A3B | `./setup.sh --yes --model qwen4-35b-a3b` (add `--spec dflash2` for the opt-in drafter on a 2 or 4 x RTX 3090 host) |
| Stop the server | Ctrl+C |

## 2. Merlin commands

`./setup.sh` remembers its answers per model. `merlin serve` takes the same choices as flags, so you can change a
setting without running setup again. The full setup option list is in [SETUP.md](SETUP.md#flags).

| Command | What it does |
|---|---|
| `./setup.sh` | check the host, ask a few questions, download, verify and start |
| `./setup.sh --yes --model <name>` | the same with the recommended answers and no questions |
| `./setup.sh --reconfigure` | ask again, with the saved answers as defaults |
| `./setup.sh --dry-run` | print the checks, answers, downloads and serve command; change nothing |
| `venv/bin/merlin serve <model>` | serve on the largest tested layout for the GPUs found |
| `venv/bin/merlin serve <model> --dry-run` | print the profile, cards, environment and command; start nothing |
| `venv/bin/merlin list [model]` | every profile: checkpoint, status, hardware, launcher |
| `venv/bin/merlin pull <model>` | download and verify only |
| `venv/bin/merlin verify <dir>` | re-hash every file of a checkpoint against its published checksums |
| `venv/bin/merlin doctor` | the hardware report: GPUs, PCIe links, P2P, driver, RAM, shared memory, GPU unlock state per card |
| `venv/bin/merlin doctor --report [FILE] [--log FILE] [--lines N]` | one redacted file for bug reports: the hardware report, the serve plan and the last `N` (default 200) lines of the newest `merlin-*.log` or of `--log FILE`; mode 0600 |

### Turn on the Merlin features

```bash
./setup.sh --swarm                # experimental: more sessions on 4× RTX 3090, with a 48 GB KV RAM cache
./setup.sh --kv-ram-cache 24g     # experimental: keep evicted prefixes in host RAM and restore them
./setup.sh --spec dflash2         # Flash-Next family on 4× RTX 3090 with P2P: faster decode (downloads the 1.2 GB drafter)
./setup.sh --ple int6             # Flash-Next and Swift1.5: about 9 GiB less host RAM
./setup.sh --model qwen4-35b-a3b --ple bf16 --models-dir ~/models/qwen4-35b-a3b-bf16   # Qwen4-35B-A3B with the BF16 n-gram table pack (about 39 GiB of host RAM instead of 20), in its own folder
./setup.sh --ple-store disk       # experimental, Flash-Next family on NVMe: frees the 47.7 GiB table's host RAM for about 2 % slower decode
venv/bin/merlin serve ~/models/flash-next --swarm   # the same flags without running setup
```

The table below has each flag's limits.

### `merlin serve` options

`./setup.sh` takes `--tp`, `--instances`, `--spec`, `--kv-ram-cache`, `--swarm`, `--ple`, `--ple-store` and `--context` too.

| Option | Effect |
|---|---|
| `--tp N` | pick the layout with this tensor-parallel size. Qwen4-35B-A3B refuses tensor parallel above 2 in this release (wrong output was found on the reference host): the tested four-card row is TP2 x PP2, and the 3-card and 8-card rows need `--profile` |
| `--instances N` | run N servers in the foreground on separate cards and consecutive ports; Ctrl+C stops them all |
| `--wait-ready SECONDS` | with `--instances`: wait until every instance answers `/health` and is still running; if one dies or misses the deadline, all are stopped and the command exits 1; after readiness the command stays in the foreground |
| `--profile <id>` | force one profile (checked against your hardware) |
| `--context SIZE` | serve this many tokens per request, in tokens or binary `k`/`m` (`512k` = 524,288). Past 262K it adds YaRN from the checkpoint's `config.json`; a size above the layout's KV pool is refused. See the [Flash-Next reference](../models/flash-next/docs/reference.md#context-size-302) for what has been tested |
| `--spec mtp\|dflash2` | Flash-Next family: the drafter. `mtp` is the default. `dflash2` decodes 5–18 % faster and holds three 262K sessions instead of six 131K ones. Qwen4-35B-A3B: opt-in on `fn-qwen4-35b-quad-3090` and `fn-qwen4-35b-2x3090` (RadixArk's drafter, fetched by `./setup.sh --model qwen4-35b-a3b --spec dflash2` or `merlin pull qwen4-35b-a3b --spec dflash2` into `qwen4-35b-a3b-dflash2` beside the checkpoint; 225.0 against 177.6 tok/s for MTP on two RTX 3090, +26.7 %, and paired GSM8K-100 98 against 99 (equal), one run each; opt-in, MTP stays the default; [Qwen4 page](merlin/qwen4.md#dflash2-opt-in)); refused on every other Qwen4 row and with `--swarm` |
| `--kv-ram-cache SIZE` | **Experimental.** Keeps conversation prefixes the GPU evicts in host RAM (for example `24g`) and restores them instead of recomputing them; output is identical. Flash-Next family with MTP and Qwen3.8-27B; Ornith 1.5 accepts it, untested ⚫. Off by default; adds no context or sessions. Not with `--spec dflash2`. Tuning knobs: [Flash-Next reference](../models/flash-next/docs/reference.md#kv-ram-cache-tuning-knobs) |
| `--swarm` | **Experimental.** Raises the session cap on 4× RTX 3090, with or without P2P: 8 → 24 on Flash-Next, Swift1.5 and Swift1.5-Huihui, 24 → 32 on Qwen3.8-27B and ThinkingCap (four cards). Tested on Flash-Next and the 27B with P2P; untested ⚫ on Swift1.5 and Swift1.5-Huihui and on every row without P2P (the server prints a warning there). New in 3.0.2.4: Hy4 Flash on four cards (8 → 16, 3 GiB of KV RAM cache per card; 16 seats tested, 24 untested ⚫), Inkling 2 Mini on two or four cards (8 → 24, 12 GiB per card; tested on four cards, untested ⚫ on two) and Qwen4-35B-A3B on its two-card RTX 3090 row (`fn-qwen4-35b-2x3090`: 8 → 16, 12 GiB per card; tested (one run on 2 x RTX 3090: 16 seats for 12 rounds plus a concurrent 524,288-token session, 1,137 requests, 0 failures, GPU memory floor at least 2.0 GiB)) and its two four-card RTX 3090 rows (`fn-qwen4-35b-quad-3090` and `-nop2p`: 8 → 24, 12 GiB per card; tested (one run on 4 x RTX 3090: 24 seats for 12 rounds plus a concurrent 1M-token session, 1,724 requests, 0 failures, GPU memory floor at least 1.3 GiB) on the P2P row, untested ⚫ (expected to work; the same swarm settings passed on the P2P quad row) on `-nop2p`); every other Hy4 Flash, Inkling and Qwen4 row refuses it. Without `--kv-ram-cache` it sets the KV RAM cache the cap was tested with: 12 GiB per card on Flash-Next, the 27B, Inkling 2 Mini and Qwen4 (48g on four cards, 24g on two), 3 GiB per card on Hy4 Flash (12g on four cards); a smaller `--kv-ram-cache` is refused. Refused on profiles without a swarm cap and with `--spec dflash2`. An exported `SEQS` overrides every cap. `./setup.sh --no-swarm` turns off a saved answer |
| `--ple fp8\|int6\|bf16` | Flash-Next and Swift1.5: the embedding table. `fp8` is the default; `int6` saves about 9 GiB of host RAM; `merlin verify <dir> --ple int6` checks the pack and `MERLIN_PLE_PACK_DIR` points at a local copy. Swift1.5-Huihui serves `fp8` only. Qwen4-35B-A3B: `bf16` on setup, `merlin pull` and `merlin verify` selects the BF16 n-gram table pack (about 39 GiB of host RAM with the embedding, against 20 GiB for FP8; `merlin verify "$HOME/models/qwen4-35b-a3b-bf16" --checkpoint qwen4-35b-a3b --ple bf16`). `merlin serve` has no `--ple bf16` (its `--ple` takes `fp8` or `int6`): serve the BF16 pack with `PLE_TABLE=bf16` |
| `--ple-store ram\|disk` | **Experimental.** Flash-Next family: where the embedding (PLE, n-gram) table lives. `ram` is the default. `disk` reads its rows from the checkpoint's own files on NVMe, so the server no longer holds the table in its own memory (47.7 GiB with `--ple fp8`, 38.7 GiB with `--ple int6`). Decode is about 2 % slower once the table is cached and 9–11 % slower on text whose rows are not cached yet; output matched `ram` token for token. Measured on 4× RTX 3090 with one NVMe, with the FP8 table and the INT6 pack; everything else is untested ⚫. Figures are from the 0.32 tree; on 3.0.2 (vLLM 0.33) the FP8 table was re-measured against `ram` (output identical, decode and warm first token within run-to-run noise), and the INT6 figures are from the 0.32 tree. Qwen4-35B-A3B (experimental): the FP8 table frees ~19 GiB for 177.5 against 177.9 tok/s (2 x RTX 3090, three runs each); the BF16 table (`PLE_TABLE=bf16`) is about 11 % slower than from RAM (155.1 against 173.9 tok/s) on a busy page cache and needs about 38 GiB of free page cache to stay warm (the launcher warns below that). See [the costs below](#the-ple-table-on-nvme-experimental) |
| `-- <vLLM args>` | pass anything after `--` straight to vLLM. Merlin notes a recipe value you override; an extra `--speculative-config` (any spelling vLLM accepts: `--speculative_config`, `-sc` or `--speculative-config.KEY`) merges with the recipe's, and changing its method or K is refused |

#### The PLE table on NVMe (experimental)

The Flash-Next family reads rows of a large embedding table (the PLE or n-gram table: 47.7 GiB with `--ple fp8`, 38.7 GiB with `--ple int6`) at every step. `--ple-store ram`, the default, holds it in the server's own memory. `--ple-store disk` leaves it in the checkpoint's own files on NVMe and reads the rows from there through the kernel's page cache. The rows are the same bytes either way: in our run the output was token for token identical to `ram` (304 of 304 comparisons with FP8, 225 of 225 with INT6, all at temperature 0).

**How to choose.** Stay on `ram` if the host has the memory: it costs no speed. Use `disk` when you need that memory for something else, such as a smaller host, a larger `--kv-ram-cache` or other programs, and the checkpoint (with `--ple int6`, the pack too) is on local NVMe. In return you pay about 2 % of decode speed once the table is cached, and more for text whose table rows have not been read yet. All costs are against `ram` on the same host:

| Decode, one session | FP8 table | INT6 pack |
|---|---|---|
| Table cached (warm-up done) | +1.8 % median (+1.1 to +2.3 % by text); +5.5 % on all-new random text at 262K | +2.3 % median (+1.2 to +2.7 % by text); +5.3 % on all-new random text at 262K |
| First send of a text, table not cached | +9 % (+8 to +13 % by text) | +11 % (+7 to +17 % by text) |
| Second send of the same text | +3 % (+1 to +4 %) | +3 % (+1 to +8 %) |

| Time to first token | FP8 table | INT6 pack |
|---|---|---|
| Table cached | +0.4 % median, worst +1.3 % | 0.0 % median, worst +0.7 % |
| First send, 262K real text, table empty | +7 % (chat) and +16 % (long document): +2.9 s and +6.3 s on about 39 s | +16 % (chat): +6.2 s |
| First send, 262K all-new random text, table empty | +53 %: +19 s on 36 s | not measured |
| First send, 32K all-new random text, table empty | not measured | +114 %: +4.9 s on 4.3 s |
| First send, 4K to 131K real text, 8 to 10 % of the table cached | +15 to +37 %: +0.3 to +2.8 s | +43 to +90 %: +0.6 to +2.0 s |
| Second send of the same text | within +1.2 % | within +2.1 % |

Warm decode figures are the median of 16 text-and-boot aggregates (8 texts, 2 boots) against 2 `ram` boots. Two `ram` boots differed from each other by up to 1.9 % (FP8) and 1.6 % (INT6) per text, and by 4.9 % and 2.2 % on 262K random text, so single texts are not resolved. Warm first-token figures cover 30 sends of 4K to 262K tokens.

- **When the table is "not cached".** Right after the server starts and before the warm-up has finished, with `PLE_WARM=0`, when the warm-up was skipped (below), and after the kernel has taken the table's pages back because other programs needed the memory. The cold rows above come from a restart with the warm-up off and the table evicted from the page cache. Each new text reads the rows it needs: a first send of a 262K text brought 4 to 15 % of the table into the cache for real text and 23 to 29 % for all-new random text (FP8). A second send of the same text found them there, with no disk reads at all in any of the 35 second sends. On first token, short prompts show the largest percentages.
- **Pauses.** While the table is cold or partly cold, the longest gap between two streamed tokens in a send reached 60 ms (INT6: 48 ms), against a typical gap of 18 ms. In the 4K steady-text send the longest gap was 19 ms on `ram`, 24 to 27 ms warm, and 60 ms (FP8) or 48 ms (INT6) cold.
- **Warm-up.** After the server is ready it reads the table once in the background (39 s for FP8 and 32 s for INT6 on the NVMe below), but only if the free memory, less any KV RAM cache and 4 GiB of headroom, can hold the whole table. Otherwise it is skipped and the table stays cold until requests have read it. `PLE_WARM=0` turns the warm-up off.
- **Memory.** The process that held the table went from 48.6 GiB of private memory with `ram` to 0.9 GiB with `disk` (INT6: 39.7 to 0.9 GiB), and free memory (`MemAvailable`) after the server was ready was 47.7 to 47.8 GiB higher with FP8 and 38.8 to 38.9 GiB higher with INT6. The table does not vanish: once the warm-up has read it, it sits in the page cache (about 48 GiB for FP8 and 39 GiB for INT6, plus about 100 and 83 MiB of page tables). Page cache counts as free memory because the kernel can take it back, at the price of reading those rows from the disk again. So the server's own need is about 21 GiB at four workers (the 69 GiB it needs with `ram`, less the table: computed, not booted on a capped host), plus any KV RAM cache, plus enough free memory for the page cache to hold the table if you want it to stay warm. Below that plus 16 GiB of page cache you get a warning.
- **With a large `--kv-ram-cache` the table never fully warms.** With `--ple-store disk --kv-ram-cache 96g` on a 152 GiB host, the free memory left room for only 38.8 GiB of the 47.7 GiB table, so the warm-up was skipped, and the table was still 11 % cached after 11 minutes of requests. For as long as the cache leaves too little memory for the table, every new text pays the cold cost. Decode was +10.6 % on average over four 262K sends (+8.7 to +11.7 %; +8.9 % timed from the stream) and +3.5 % on 4K steady text, where the first token took +20 % (0.81 s against 0.67 s). At 262K the first token took +15 % to +30 % longer (chat +15.0 % and +16.8 %, long document +30.0 % and +18.5 %). A 32K all-new random prompt took +7.3 % decode and +70 % first token on its first send. Three new 262K random prompts sent together took +58 % longer to the last first token (177 s against 110 to 114 s). These compare with `ram` without a KV RAM cache, and were measured with FP8 only.
- **What was measured, and what was not.** Flash-Next with the FP8 table and with the INT6 pack, on 4× RTX 3090 with the GPU unlock (the layout of the 3.0.1 bench card, 924,993-token KV pool), MTP, on one NVMe: an MSI M460 1 TB (PCIe Gen4, no DRAM cache), which read about 183,000 random 4 KiB blocks a second with 32 threads. Other disks are untested ⚫, and a slower disk will cost more. Swift1.5, Swift1.5-Huihui, `--spec dflash2`, other GPU layouts and other cards are untested ⚫. Setup offers `disk` only on local NVMe; `merlin serve --ple-store disk` on SATA, rotating, network or unidentified storage prints a warning and runs, and it can be far slower there. The token comparison covers 28 short documents, the 4K to 262K prompts, a 258K needle test, an 8 MP image and the steady text; 259 of the 304 FP8 comparisons and 180 of the 225 INT6 comparisons are from `disk` boots, the rest a second `ram` boot against the first.
- **On vLLM 0.33 (Merlin 3.0.2).** The figures above are from the 0.32 tree. On 3.0.2 the FP8 table was re-measured against `ram` (4× RTX 3090, one Gen4 NVMe): free memory 47.8 GiB higher, output identical, and decode, warm first token and 262K unchanged within run-to-run noise; with the warm-up read off, the first request after a cold start waits longer for its first token (+51 % at 10K) until the page cache holds the table.
- **How the percentages were taken.** Decode cost is the engine's own step time: decode time divided by the engine's count of speculative-decoding steps. The bench cards time decode from the streamed events, and at 262K the stream carries fewer events than the engine has steps (for example 27 events for 37 steps on random text), so event-timed figures at 262K are smaller: warm +0.5 to +2.7 % instead of +1.5 to +5.5 %, and first sends that started with the table empty +2.8 to +8.9 % (FP8) instead of +7.8 to +10.0 %. Each setting was booted twice, except FP8 cold (three boots) and the 96g run (one). The 3.0.1 figures on the bench cards are unchanged by any of this.
- **The files must not change while serving.** The server checks each table file's size and timestamps (including the change time) every time it reads rows from it, and stops with an error before using those rows if anything differs from when it started. That counts as a change: a write, `touch`, `chmod`, a new hard link, removing or moving the file, and `rsync -a` with or without `--inplace` (by default rsync renames a new file over the old one, which also changes the old file). A truncated file or a disk read error stops the server at once. Reading the files, as `merlin verify` does, is fine.

Environment: `GPUS=0,1` picks the cards, `PORT=8101` the port (a port already in use stops the launch;
`MERLIN_SKIP_PORT_CHECK=1` skips that check), `HOST=0.0.0.0` with `VLLM_API_KEY` serves on your
network ([step 4](#4-serve-on-your-network)). `SWARM=1` is the same as `--swarm`; `KV_DTYPE=fp8` is accepted
for the Flash-Next family and changes nothing (every row, sm_80 included, defaults to FP8 KV). `SEQS` and `MAXLEN` override the session cap and context length on
Flash-Next family models, the 27B and Ornith 1.5 (a note is printed when either is off the tested row); `PP_PARTITION` sets Flash-Next's pipeline split.

New in 3.0.2: `P2P=on` or `P2P=off` now also picks the Ornith 1.5 row (without it, Ornith's `serve.sh` reads the cards' peer access and stops with "set P2P=on or P2P=off" if it cannot); the P2P mode alone decides `NCCL_P2P_DISABLE`, `NCCL_P2P_LEVEL`, `NCCL_PROTO`, `NCCL_ALGO` and `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`, and a value inherited from your shell is replaced with a note; `VLLM_SERVER_DEV_MODE` is dropped unless `MERLIN_ALLOW_SERVER_DEV_MODE=1` (the development routes have no API-key protection); `MERLIN_READY_BANNER=0` turns the Ready line off. Pipeline-parallel layouts take two optional engine switches, both off by default: `VLLM_RECOVERSSM_PP_SPLIT_RECV=1` (commit the deferred RecoverSSM step after the token counts arrive) and `VLLM_MERLIN_PP_DECODE_BALANCE=1` (**experimental**: cap decode rows per step to even out pipeline microbatches). Neither changes the tokens.

`P2P=ipc` (new in 3.0.2, Flash-Next family rows with tensor parallelism, **untested**): NCCL runs without its P2P transport
(shared memory between ranks, as with `P2P=off`) while the PCIe-IPC all-reduce still uses CUDA peer access. It is for
hosts where NCCL's P2P bootstrap hangs but peer access works. Since 3.0.2.2 it needs CUDA peer access and BAR1 of 1 GiB or
more only between the cards of each tensor-parallel group (on the TP2 x PP2 quads, GPUs 0-1 and 2-3 in rank order), not
between every pair: the pipeline stages talk through shared memory in this mode. `merlin serve` checks this when it picks
the row and `merlin doctor --p2p ipc` reports it; a refusal names the pair ("TP pair (GPU 2, GPU 3) has no CUDA peer
access") or the card ("GPU 5 BAR1 256 MiB < 1 GiB"). When the usual cards fail the check, `merlin serve` can take
peer-connected TP groups out of order (`CUDA_VISIBLE_DEVICES=0,2,1,3`). We have not run ipc mode, and a rig with peer access
on its TP pairs only cannot be verified without that hardware. It is never a default, a row without it refuses it, and the
Ready line names it. The checks are in `tools/merlin/` of the Merlin-engine checkout, which the `merlin` command runs
(the wheel carries only that entry point), so they need no new wheel.

New in 3.0.2.4 (every switch below is off unless a row's words turn it on; the full list with defaults is the [CHANGELOG](CHANGELOG.md#merlin-3024) table):

- **Qwen4-35B-A3B:** `PLE_TABLE=bf16 venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b-bf16"` serves the BF16 n-gram table (`--ple bf16` is for setup, pull and verify; `merlin serve` does not take it) (about 39 GiB of host RAM instead of 20), and with `PLE_STORE=disk` it reads that table from NVMe at about 11 % slower decode on a busy page cache (the FP8 table on disk has no measurable cost). `IMG_CAP_PX` overrides the 8 MP image cap. Send `"reasoning_effort": "off"` or `"thinking": 0` to turn thinking off. Tensor parallel above 2 is refused, and `--swarm` is refused on every Qwen4 row.
- **Hy4 Flash:** `MERLIN_HY4_ROPE_ON_THE_FLY` (on for `hy4flash-quad-3090`; export `=0` to turn it off) and `MERLIN_HY4_PREFILL_WORKSPACE` (on for that row; needs `MERLIN_HY4_INDEXER_SELECT=1`); opt-in only: `MERLIN_HY4_PREFILL_ATTN`, `MERLIN_HY4_INDEXER_TILED_SCORER`, `MERLIN_HY4_INDEXER_RADIX_SELECT`, `MERLIN_HY4_SPARSE_SPLIT_32`, `MERLIN_HY4_TARGET_ARGMAX`, and `MERLIN_HY4_INDEXPAGE` (the two-pool geometry of `hy4flash-quad-3090-1m`). The host KV tier's duplicate-key twin copy is `MERLIN_KV_TIER_TWIN_SHADOW=1`.
- **Inkling 2 Mini:** `KV_SCALES=<file>` (`MERLIN_INKLING2_KV_SCALES`) loads a calibrated per-layer FP8 KV scale sidecar made offline by `tools/inkling2_kv_calibrate.py` (untested); `MERLIN_PCIE_IPC_TUNE=fresh` re-measures the TP4 all-reduce tactics instead of the packaged table (`pinned`, the default). `MAXLEN=262144` is an optional override now; the default is the native 1,048,576 tokens.
- **Engine, opt-in and not yet run on hardware:** `MERLIN_NVLINK_PAIR_AR=1` (NVLink-pair all-reduce; `python tools/merlin/qualify_nvlink.py` detects pairs and runs the qualification arms, `--dry-run` only prints the plan), `MERLIN_COLD_STAGE=1` (cold-expert batched promotion, with `MERLIN_COLD_STAGE_MB`, `_MIN_HITS`, `_MIN_TOKENS` and `_BURST`), `MERLIN_PINNED_UVA_EXACT=1`, `MERLIN_HOST_MEM_SUBTRACT_CMA=1` and `MERLIN_PLE_WARM_THREADS=N`.
- **Prompt scores:** `VLLM_MERLIN_PROMPT_LOGPROBS_HOST_BUDGET_MIB=N` caps the host memory the retained prompt scores of all scoring requests may use (0, the default, is off); `vllm_xargs={"merlin_script": "latin"}` masks CJK, Hiragana, Katakana and Hangul tokens for one request (`merlin_script_scope: "content"` only after the reasoning end; the server-wide default `MERLIN_SCRIPT_GUARD` is off).

### Longer context with YaRN (Flash-Next)

No profile turns YaRN on by default. `--context SIZE`, or a bare `-- --max-model-len N` above 262K, adds the YaRN
override for you; an explicit `--hf-overrides` always wins. This override gives 393,216 tokens:

```bash
venv/bin/merlin serve ~/models/flash-next -- --max-model-len 393216 --hf-overrides '{"text_config": {"max_position_embeddings": 393216, "rope_parameters": {"rope_type": "yarn", "factor": 1.5, "original_max_position_embeddings": 262144, "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "mrope_interleaved": true}}}'
```

| Length | `factor` | `max_position_embeddings` | `--max-model-len` | Tested with |
|---|---|---|---|---|
| 393K | 1.5 | 393216 | 393216 | 🟢 MTP and DFlash2 |
| 524K | 2.0 | 524288 | 524288 | 🟢 MTP; DFlash2 ⚫ untested with this override |
| 917K | 4.0 | 1048576 | 917504 | 🟢 MTP |
| 1M | 4.0 | 1048576 | 1048576 | ⚫ untested |

YaRN on Qwen3.8-27B is untested. The drafter keeps its native RoPE, so acceptance can drop past 262K.

## 3. Talk to it

The server speaks the OpenAI API at `http://127.0.0.1:8000/v1`, and `/v1/messages` for clients that use that API.
Each checkpoint answers to a model name:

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

**Coding agents and chat clients** (OpenAI-compatible and Anthropic-compatible clients such as opencode, Cline/Roo, Aider and Continue): copy-paste settings in
[Connect a client](clients.md).

**Thinking.** The Qwen3.8 checkpoints think before answering by default. Turn it off for one request with
`"chat_template_kwargs": {"enable_thinking": false}`; with thinking on, a short `max_tokens` can end inside the
reasoning with empty `content`. Qwen4-35B-A3B has the effort levels xhigh, high, low and off (no medium) and serves **high** by default; send `"reasoning_effort": "off"` (or `"thinking": 0`, `"thinking": false`, `"enable_thinking": false`) to turn thinking off. Hy4 Flash serves reasoning effort `high` by default and takes only `high` and `no_think`:
send `"chat_template_kwargs": {"reasoning_effort": "no_think"}` for no thinking. Inkling 2 Mini always reasons (default
effort medium): every request for thinking off was served with reasoning on, so it has no thinking-off switch. Each
checkpoint's card lists its recommended sampling settings.

**Images.** Send them as OpenAI image content parts, up to 8 MP per image (Nemotron: its native ~3.4 MP; the one-card 27B layout: 4 MP).
Image and media URLs behave as in upstream vLLM: any host, and redirects are followed. If untrusted clients can reach
the API, restrict fetches with `merlin serve <model> -- --allowed-media-domains <host>`.

**Health.** `/health` returns 503 when the engine completes no step for 120 s with requests in flight
(`VLLM_MERLIN_HEALTH_STALL_S` changes it, `0` turns it off), so a supervisor or load balancer can restart a stuck
server. The stall watch runs when the server logs stats (the default) with one API server and one engine; with more
than one of either it is off. A failed request logs its cause at ERROR and returns a clear error message.

**Request limits.** `allowed_token_ids` and `logit_bias` take up to 1,024 entries; `bad_words` takes up to 128
sequences with at most 1,024 tokens between them; `stop_token_ids` takes up to 128 when `min_tokens` is set. More
returns HTTP 400. With speculative decoding (every shipped profile), `logit_bias` is refused.
Generative scoring takes up to 32 items and 32,768 tokens per request.

## 4. Serve on your network

Answer `network` at the Access question (or pass `--host 0.0.0.0`). Setup generates a key, shows it once and keeps
it in `.merlin/api-key`; clients send it as a bearer token:

```bash
export OPENAI_API_KEY="$(cat .merlin/api-key)"
export SERVER_HOST="my-server"   # this machine's name or address
curl -s "http://$SERVER_HOST:8000/v1/models" -H "Authorization: Bearer $OPENAI_API_KEY"
```

Started by hand instead (`merlin serve`, step 2), set `HOST=0.0.0.0` and `VLLM_API_KEY`. Without a key the launcher
warns that every client that can reach the machine gets in. Merlin is meant for your own network: put a reverse
proxy with TLS in front before you open it to anything wider.

Streams (chat completions, completions, Messages and Responses) send a keep-alive comment every 15 s while they wait
(a queued request, a long prefill), so proxies with a 30–60 s timeout keep the connection open. `merlin serve <model> -- --sse-keep-alive-interval 0` turns it off; any
other number of seconds replaces the 15.

## 5. Choose your GPUs

**Optional host upgrades on RTX 3090s.** PCIe P2P and Zagitta's GPU unlock both speed Merlin up, and neither is
required. The unlock lifts the GeForce limit on FP16/BF16 math: about 16 % faster prefill on Flash-Next and 29 % on the
27B, with decode and output unchanged. It needs a cold boot to take effect, and `merlin doctor` reports each card's
unlock state (run it as root on the host). See the
[hardware matrix](merlin/hardware-matrix.md#optional-host-upgrade-gpu-unlock-geforce-ga102) before installing it; our bench numbers are measured with it.

Setup's Layout question covers the common cases. On a bigger host, or to run things by hand, `merlin serve` takes
the same choices directly:

```bash
GPUS=5,6 venv/bin/merlin serve ~/models/qwen38-27b                  # 27B on GPUs 5 and 6 (TP=2)
GPUS=9,10,11,12 PORT=8101 venv/bin/merlin serve ~/models/qwen38-27b # 27B on GPUs 9-12 (TP=4), its own port
venv/bin/merlin serve ~/models/qwen38-27b --tp 1 --instances 4      # four one-GPU servers, ports 8100-8103
venv/bin/merlin serve ~/models/flash-next --dry-run                 # print the plan, start nothing
venv/bin/merlin list                                                # every checkpoint, profile and status
```

- **`GPUS=`** (or `CUDA_VISIBLE_DEVICES=`) uses exactly those cards; the layout follows the count.
- **`--tp N`** picks the layout by tensor-parallel size; **`--profile <id>`** forces one profile.
- **`--instances N`** starts N servers on separate cards, each on its own port, and stays in the foreground.
  Ctrl+C, SIGTERM or a closed terminal (SIGHUP) stops all process groups started by this command (exit 130, 143 or
  129). If any instance exits, the command stops the others and exits 1. Each instance writes to the printed log path.
  `--wait-ready SECONDS` adds a startup deadline; reaching readiness does not detach the servers.
  The command does not return while the servers run, so `merlin serve ... --instances N --wait-ready S && next` never
  reaches `next`. In a script, start it in the background and poll `/health` on each port.
- **Flash-Next on four cards without P2P** can also run PP4: `--profile fn-quad-3090-nop2p-pp4` (RTX 3090, tested:
  prefill 47–53 % faster, decode 14 % slower) or `--profile fn-quad-24g-sm89-pp4` (RTX 4090, untested). TP2×PP2
  stays the default.
- **More sessions, less RAM, longer context:** `--swarm`, `--kv-ram-cache`, `--ple int6` and YaRN are in the
  [Merlin commands](#2-merlin-commands).
- **Without peer-to-peer** (most RTX 4090 and CMP 170HX hosts), several one-GPU 27B servers serve many users faster
  than one large one; one large server holds the most context. `merlin serve` starts the
  large one by default and prints the `--tp 1 --instances N` command for the other. On RTX 3090s without P2P the 27B,
  Nemotron and Flash-Next run their no-P2P profiles: the same layouts with P2P off. On four 3090s Ornith 1.5 and
  Flash-Next's PP4 layout are tested that way; Flash-Next's default layout and the 27B were boot-checked with
  `--swarm` (2026-11-01), and Nemotron is not yet run.

## 6. Which GPUs run what

### Hardware

| Hardware | VRAM per card | Arch | Profiles | Testing | Performance |
|---|---|---|---|---|---|
| 4× RTX 3090, PCIe p2p | 24 GB | sm_86 | Included | 🟢 Tested | 🟢 Optimised |
| 2× RTX 3090 | 24 GB | sm_86 | Included | 🟢 Tested | 🟢 Optimised |
| 4× RTX 3090 w/o p2p | 24 GB | sm_86 | Included | 🟠 Partly tested | 🟠 Optimising |
| 8× RTX 3090 | 24 GB | sm_86 | Included | ⚫ Untested | 🟠 Optimising |
| 4× RTX 4090 | 24 GB | sm_89 | Included | 🟡 Testing | 🟠 Optimising |
| 1, 2, 4 or 8× RTX 6000 Ada / L40S / RTX 4090 48 GB (modded) | 48 GB | sm_89 | Included | ⚫ Untested | 🔴 Unoptimised |
| 4× CMP 170HX | 64 GB (unlocked) | sm_80 | Included | 🟡 Testing | 🟠 Optimising |
| 2× CMP 170HX | 64 GB (unlocked) | sm_80 | Included | 🟡 Testing | 🟠 Optimising |
| A100 | 40 / 80 GB | sm_80 | Included | ⚫ Untested | 🔴 Unoptimised |
| A30 | 24 GB | sm_80 | Included | ⚫ Untested | 🔴 Unoptimised |
| 2× or 4× RTX 3080 20GB / RTX A4500 / RTX 4000 Ada | 20 GB | sm_86 / sm_89 | Included | ⚫ Untested | 🔴 Unoptimised |

🟢 **Tested**: measured on our hardware. 🟡 **Testing**: full-model serving runs passed on cloud-hosted cards or, for Hy4 Flash and Inkling 2 Mini, on our own 3090s; kernel parity qualification is still to run. 🟠 **Partly tested**: some models or layouts measured on our hardware (here Ornith 1.5 and Flash-Next PP4). ⚫ **Untested**: a profile ships; not run by us yet, expected to work.
A row shows the best state of any checkpoint's profile for those cards; the tables below give it per checkpoint.
🟢 **Optimised**: measured and tuned on this hardware. 🟠 **Optimising**: works, tuning in progress. 🔴 **Unoptimised**: runs on the stock
profile, not tuned yet.

### Which checkpoint runs where

Find your GPUs and card count. Each cell says how the checkpoint runs there and how many full 262K-token
conversations it holds at once; `merlin serve` and `./setup.sh` pick the setup from the GPUs they find. Nemotron,
native 1M, has its own table below.

| Setup | Flash-Next, Swift1.5, Huihui | Qwen3.8-27B, ThinkingCap | Ornith 1.5 | Qwen4-35B-A3B |
|---|---|---|---|---|
| 1× RTX 3090 | needs 4 cards | 🟢 1 session | needs 4 cards | no row (does not fit one 24 GB card) |
| 2× RTX 3090 | needs 4 cards | 🟢 3 sessions | needs 4 cards | 🟢 ~5 sessions (pool 1,564,859 tokens read at boot; the count is a division) |
| 3× RTX 3090 | needs 4 cards | see [Every profile](#every-profile) | needs 4 cards | ⚫ ~11 sessions (`--profile fn-qwen4-35b-3x24g-pp3-sm86`, TP1 x PP3; auto-pick uses the 2-card row) |
| 4× RTX 3090 | 🟢 3 sessions | 🟢 7 sessions | 🟢 3 sessions | 🟢 ~16 sessions (8 at once; the 16 is an estimated KV fit at 262K; pool read at boot 4,306,651 tokens at 262K context, 4,602,528 at 1M; `fn-qwen4-35b-quad-3090-seats16` is the untested opt-in 16-at-once row) |
| 8× RTX 3090 | ⚫ 17 sessions (Flash-Next only) | 🟢 2 servers × 7 sessions (4 cards each) | 🟢 2 servers × 3 sessions (4 cards each) | ⚫ ~37 sessions (`--profile fn-qwen4-35b-octo-3090-tp2pp4`; auto-pick uses the 4-card row) |
| 2× RTX 3090, no P2P | needs 4 cards | ⚫ 3 sessions | needs 4 cards | no row (the 2-card row needs P2P) |
| 4× RTX 3090, no P2P | 🟢 3 sessions (PP4 layout) | ⚫ 7 sessions | 🟢 3 sessions | ⚫ ~16 sessions (8 at once; `fn-qwen4-35b-quad-3090-nop2p`) |
| 8× RTX 3090, no P2P | ⚫ 17 sessions (Flash-Next only) | ⚫ 2 servers × 7 sessions (4 cards each) | 🟢 2 servers × 3 sessions (4 cards each) | ⚫ ~37 sessions (`--profile`) |

<details>
<summary><b>Other Ampere and Ada GPUs</b>: RTX A6000 / A40, RTX 4090, 20, 32 and 48 GB Ampere and Ada cards, A30, A100, CMP 170HX</summary>

Qwen4-35B-A3B on these GPUs has no column here: all of its rows are ⚫ untested, listed under [Every profile](#every-profile) below.

| Setup | Flash-Next, Swift1.5, Huihui | Qwen3.8-27B, ThinkingCap | Ornith 1.5 |
|---|---|---|---|
| 1× RTX A6000 / A40, 48 GB | needs 2 cards | ⚫ 3 sessions | no profile yet |
| 2× RTX A6000 / A40, 48 GB | ⚫ 5 sessions | ⚫ 8 sessions | no profile yet |
| 4× RTX A6000 / A40, 48 GB | ⚫ 25 sessions | ⚫ 18 sessions | no profile yet |
| 1× RTX 3080 20GB / RTX A4500 / RTX 4000 Ada, 20 GB | needs 4 cards | no profile yet | no profile yet |
| 2× RTX 3080 20GB / RTX A4500 / RTX 4000 Ada, 20 GB | needs 4 cards | ⚫ 2 sessions | no profile yet |
| 4× RTX 3080 20GB / RTX A4500 / RTX 4000 Ada, 20 GB | ⚫ 1 session (cold-expert offload) | ⚫ 5 sessions | no profile yet |
| 1× RTX 4090, 24 GB | needs 4 cards | ⚫ 1 session | no profile yet |
| 2× RTX 4090, 24 GB | needs 4 cards | 🟡 3 sessions | no profile yet |
| 4× RTX 4090, 24 GB | 🟡 3 sessions | 🟡 7 sessions | no profile yet |
| 1× RTX 4080 Super, 32 GB (modified) | needs 4 cards | ⚫ 1 session | no profile yet |
| 2× RTX 4080 Super, 32 GB (modified) | needs 4 cards | ⚫ 3 sessions | no profile yet |
| 4× RTX 4080 Super, 32 GB (modified) | ⚫ 10 sessions | ⚫ 7 sessions | no profile yet |
| 1× RTX 6000 Ada / L40S / RTX 4090 48 GB | needs 2 cards | ⚫ 1 session | needs 4 cards |
| 2× RTX 6000 Ada / L40S / RTX 4090 48 GB | ⚫ 5 sessions | ⚫ 3 sessions | needs 4 cards |
| 4× RTX 6000 Ada / L40S / RTX 4090 48 GB | ⚫ 25 sessions (TP2×PP2; TP4 ~11) | ⚫ 7 sessions | ⚫ 19 sessions |
| 8× RTX 6000 Ada / L40S / RTX 4090 48 GB | ⚫ 48 sessions (Flash-Next family) | ⚫ 2 servers × 7 sessions (4 cards each) | ⚫ 2 servers × 19 sessions (4 cards each) |
| 1× A30, 24 GB | needs 4 cards | ⚫ 1 session | no profile yet |
| 2× A30, 24 GB | needs 4 cards | ⚫ 3 sessions | no profile yet |
| 4× A30, 24 GB | ⚫ 3 sessions | ⚫ 7 sessions | no profile yet |
| 1× CMP 170HX, 32 GB | needs 3 cards | ⚫ 1 session | no profile yet |
| 2× CMP 170HX, 32 GB | needs 3 cards | ⚫ 4 sessions | no profile yet |
| 4× CMP 170HX, 32 GB | ⚫ 9 sessions | ⚫ 11 sessions | no profile yet |
| 1× A100 40 GB / CMP 170HX 40 GB | needs 4 cards | ⚫ 2 sessions | no profile yet |
| 2× A100 40 GB / CMP 170HX 40 GB | needs 4 cards | ⚫ 6 sessions | no profile yet |
| 4× A100 40 GB / CMP 170HX 40 GB | ⚫ 15 sessions | ⚫ 14 sessions | no profile yet |
| 1× CMP 170HX, 64 GB | needs 2 cards | 🟡 5 sessions | no profile yet |
| 2× CMP 170HX, 64 GB | ⚫ 13 sessions | 🟡 11 sessions | no profile yet |
| 4× CMP 170HX, 64 GB | ⚫ 34 sessions (8 at once; Flash-Next only) | 🟡 25 sessions | no profile yet |
| 1× A100, 80 GB | ⚫ 2 sessions | ⚫ 7 sessions | no profile yet |
| 2× A100, 80 GB | ⚫ 21 sessions | ⚫ 15 sessions | no profile yet |
| 4× A100, 80 GB | ⚫ 55 sessions | ⚫ 32 sessions | no profile yet |

</details>

**Nemotron 3.5 Super VL** serves its native 1,048,576-token context, with the 262K count beside it. It needs four cards (or two servers of four). The 1M counts are
the KV pool divided by 1,048,576; on 4× RTX 3090 (a 1,856,367-token pool) a 1,048,052-token needle came back exact, and
an identical re-send was served with 1,047,936 tokens from the cache, 3.05 s to the first token, with no preemptions.

| Setup | Full 1M conversations | Full 262K conversations |
|---|---|---|
| 4× RTX 3090 | 🟢 1 session | 🟢 5 sessions |
| 8× RTX 3090 | 🟢 2 servers × 1 session (4 cards each) | 🟢 2 servers × 5 sessions (4 cards each) |
| 4× RTX 3090, no P2P | ⚫ 1 session | ⚫ 5 sessions |
| 8× RTX 3090, no P2P | ⚫ 2 servers × 1 session (4 cards each) | ⚫ 2 servers × 5 sessions (4 cards each) |
| 4× RTX A6000 / A40, 48 GB | ⚫ 13 sessions | ⚫ 54 sessions (32 at once) |
| 4× RTX 4090, 24 GB | ⚫ 1 session | 🟡 5 sessions |
| 4× RTX 4080 Super, 32 GB (modified) | ⚫ 1 session | ⚫ 5 sessions |
| 4× RTX 6000 Ada / L40S / RTX 4090 48 GB | ⚫ 1 session | ⚫ 5 sessions |
| 4× A30, 24 GB | ⚫ 1 session | ⚫ 5 sessions |
| 4× CMP 170HX, 32 GB | ⚫ 5 sessions | ⚫ 21 sessions |
| 4× A100 40 GB / CMP 170HX 40 GB | ⚫ 9 sessions | ⚫ 37 sessions (32 at once) |
| 4× CMP 170HX, 64 GB | ⚫ 21 sessions | 🟡 86 sessions (32 at once) |
| 4× A100, 80 GB | ⚫ 29 sessions | ⚫ 119 sessions (32 at once) |

<sub>🟢 tested on our hardware · 🟡 testing: full-model runs passed on cloud-hosted cards (Hy4 Flash and Inkling 2 Mini: on our own 3090s), kernel parity qualification still to run · ⚫ expected to run: the engine's own estimate, not yet run by us.
On 4× RTX 4090 the Flash-Next column's 🟡 is Flash-Next and Swift1.5; Swift1.5-Huihui has not run there (⚫). The Flash-Next column's CMP 170HX 64 GB cells were run on BF16 KV, and the FP8 KV default is untested (⚫). The single RTX 4090 27B row stays ⚫: its full-model run failed on the cloud-hosted cards (262K prefill out of memory at chunk 1024); at the shipped chunk 512 only the 262K and 131K needles have run. Nemotron ran on the cloud-hosted cards in its 262K mode, so the 1M column stays ⚫ there.
"2 servers × 7 sessions" means two separate servers on the cards (`merlin serve --instances 2`). On 8× RTX 3090 with P2P, `merlin serve` picks the tested four-card Flash-Next layout (3 sessions); the 17-session eight-card layout is `--profile fn-octo-3090-tp2pp4` (untested). Without P2P it is the default.
"N sessions (M at once)" means the KV cache holds N full 262K conversations but the server
admits M requests at a time; the rest queue. Without P2P every model runs the same layouts with P2P off (except Qwen4-35B-A3B on two RTX 3090, which needs P2P and has no no-P2P row; on four RTX 3090 it runs the untested `fn-qwen4-35b-quad-3090-nop2p`); on four
RTX 3090s Ornith 1.5 and Flash-Next's PP4 layout are tested that way (Flash-Next's default layout and the 27B were
boot-checked with `--swarm`, 2026-11-01), while Nemotron and the two-card and single-server eight-card setups
are not yet (⚫). The 🟢 8× cells are two separate 4-card servers of a profile tested on four cards, not an 8-card qualification. The 3090 Ti and
RTX A5000 run the RTX 3090 profiles, untested on those cards (⚫). KV cache: FP8 everywhere; Flash-Next and its fine-tunes on sm_80 cards (A30, A100, CMP 170HX)
are untested on FP8 KV (⚫; their pools are engine-fit estimates). On 4× CMP 170HX 64 GB the 27B (one, two and four cards) and Nemotron ran with
FP8 KV, 262K needles exact. Source: the engine's profile registry (`tools/merlin/profiles/`).</sub>

**Hy4 Flash and Inkling 2 Mini.** Their cards and session counts in one table (profiles are listed under [Every profile](#every-profile)).

| Setup | Hy4 Flash | Inkling 2 Mini (experimental) |
|---|---|---|
| 1× RTX 3090 | needs 4 cards | 🟡 one request, no 262K context (164,666-token pool) |
| 2× RTX 3090 | needs 4 cards | 🟡 4 sessions in the pool, 3 held at once in the bench |
| 4× RTX 3090 | 🟡 2 sessions (609,398-token pool) | 🟡 10 sessions in the pool, 3 held at once in the bench |
| 8× RTX 3090 | ⚫ ~13 sessions | no profile yet |
| 1× RTX 6000 Ada / L40S / RTX 4090 48 GB | needs 4 cards | ⚫ ~4 sessions |
| 2× RTX 6000 Ada / L40S / RTX 4090 48 GB | needs 4 cards | ⚫ ~7 sessions |
| 4× RTX 6000 Ada / L40S / RTX 4090 48 GB | ⚫ ~30 sessions | ⚫ ~12 sessions |
| 8× RTX 6000 Ada / L40S / RTX 4090 48 GB | ⚫ ~46 sessions | no profile yet |

Hy4 Flash (text only) starts with `./setup.sh --model hy4flash` or `venv/bin/merlin serve hy4flash`, which pick its row from the
cards they find (four or eight RTX 3090 with P2P, four or eight 48 GB Ada cards). `merlin verify`, `merlin pull hy4flash` and
`merlin doctor --model hy4flash` take it by name too, and `merlin serve hy4flash --instances 2` runs two servers on eight 3090s
(it needs about 280 GiB of host RAM available, each server pinning its own Engram tables; four cards hold one server and the
command refuses with the reason). The lane's own page is [models/hy4flash](../models/hy4flash/README.md). Qwen4-35B-A3B starts with `./setup.sh --model qwen4-35b-a3b` or `venv/bin/merlin serve qwen4-35b-a3b "$HOME/models/qwen4-35b-a3b"` (serve needs the checkpoint folder, or `MERLIN_CHECKPOINT_DIR`; the folder-less form is only for `--dry-run`), which pick the tested four- or two-RTX-3090 row from the cards they find (TP2xPP2 or TP2; both tested rows need working P2P, `nvidia-smi topo -p2p r`: two RTX 3090 without P2P have no Qwen4 row, and four without P2P get the untested `fn-qwen4-35b-quad-3090-nop2p`; tensor parallel above 2 is refused for Qwen4; a three-card host with P2P gets the two-card row and an eight-card host with P2P the four-card row); `--profile` names a 3-card (PP3) or 8-card row. The BF16 n-gram table is `--ple bf16` on setup, `merlin pull` and `merlin verify` (use its own folder, for example `--models-dir "$HOME/models/qwen4-35b-a3b-bf16"`) and `PLE_TABLE=bf16` on `merlin serve` (which has no `--ple bf16`). `merlin pull` writes the verification stamp; for a local copy, `merlin verify "$HOME/models/qwen4-35b-a3b" --checkpoint qwen4-35b-a3b` (with `--ple bf16` for the BF16 pack) silences the "checkpoint shards are unverified" note that every serve prints until a stamp exists. Setup checks available host RAM against 69 GiB (FP8 table) or about 88 GiB (BF16 table) for one two- or four-card server with the table in RAM and the KV host tier off. Reasoning effort is high by default (the Qwen4 section of the profile list below has every row; [Qwen4 page](merlin/qwen4.md)). Inkling 2 Mini starts with `./setup.sh --model inkling2-mini` or `venv/bin/merlin serve inkling2-mini`, which pick the
row by card count (one, two or four RTX 3090: the three testing rows; one, two or four 48 GB Ada cards: the untested rows;
`--profile` names any other). On two or four
cards Inkling 2 Mini serves its native 1,048,576-token context by default since 3.0.2.4 (one 1M request on two cards, two on four; the
sessions in the table are at 262K, and `MAXLEN=262144` serves 262,144 tokens as an optional override, which the KV host tier no longer needs;
see the [hardware matrix](merlin/hardware-matrix.md)). `--swarm` is accepted on Hy4 Flash's four-card 3090 row (16 sessions: tested; 24 untested) and on
Inkling 2 Mini's two- and four-card 3090 rows (24 sessions; tested on four cards, untested on two), experimental and off by default. The Hy4 Flash 3090 pool is the 3.0.2.3
[bench-card](../benchmarks/2026-11-27/) figure, and the Inkling 2 Mini 3090 pools are the 3.0.2.4 re-pinned figures (164,666 / 1,146,340 / 2,971,967 tokens on one, two and four cards; the 3.0.2.3 bench cards read 138,982 / 1,052,074 / 2,747,953 at 262K context); the 48 GB Ada counts, the eight-card Hy4 Flash row and the
Inkling 2 Mini 48 GB figures (marked ~) are estimates, not measured pools.

On four 48 GB Ada cards Flash-Next also has an untested TP4 layout (`--profile fn-4x48g-tp4-sm89`) beside the TP2×PP2
default; on eight, `fn-8x48g-tp2pp4-sm89`.

### Every profile

A profile is one tested or estimated setup of a checkpoint on one kind of hardware: the layout, the KV pin and the
batch limits. `merlin serve` and `./setup.sh` pick one from the GPUs they find; `--profile <id>` forces one, and
`venv/bin/merlin list` prints the same list on your machine. `~N` is the engine's estimate for a profile whose pool
the registry does not record as measured. 🟡 testing: full-model runs passed on cloud-hosted cards of that kind (Hy4 Flash and Inkling 2 Mini: on our own 3090s); kernel parity
qualification is still to run, and on other cards the profile counts as untested.

<details>
<summary><b>Flash-Next, Swift1.5, Swift1.5-Huihui</b>: 69 profiles, 4 tested, 2 testing</summary>

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `fn-sm80-64g-x4-pp4` | 4 x 64 GB sm_80 (CMP 170HX dual-rank), PP4 x TP1, fp8 KV, chunk 2048 | ⚫ untested | ~34 (8 at once) |
| `fn-quad-3090` | 4 x RTX 3090 24 GB, P2P, TP2xPP2+EP (the default profile) | 🟢 tested | 3 |
| `fn-swift1.5-huihui-quad-3090` | swift1.5-huihui on 4 x RTX 3090 24 GB, TP2xPP2+EP | 🟢 tested | 3 |
| `fn-swift1.5-quad-3090` | swift1.5 on 4 x RTX 3090 24 GB, TP2xPP2+EP | 🟢 tested | 3 |
| `fn-quad-3090-seats16` | 4 x RTX 3090 24 GB, P2P, TP2xPP2+EP, 16 seats (opt-in, named only: `--profile fn-quad-3090-seats16`; the 8-seat default stays; `--swarm` refused) | ⚫ untested | ~3 (16 seats; pool unchanged at 924,993 tokens) |
| `fn-swift1.5-quad-3090-seats16` | swift1.5 on 4 x RTX 3090 24 GB, TP2xPP2+EP, 16 seats (opt-in, named only) | ⚫ untested | ~3 (16 seats) |
| `fn-swift1.5-huihui-quad-3090-seats16` | swift1.5-huihui on 4 x RTX 3090 24 GB, TP2xPP2+EP, 16 seats (opt-in, named only) | ⚫ untested | ~3 (16 seats) |
| `fn-quad-24g-sm80` | 4 x 24 GB sm_80 (A30), TP2xPP2+EP, fp8 KV | ⚫ untested | ~3 |
| `fn-swift1.5-huihui-quad-24g-sm80` | swift1.5-huihui: 4 x 24 GB sm_80 (A30), TP2xPP2+EP, fp8 KV | ⚫ untested | ~3 |
| `fn-swift1.5-quad-24g-sm80` | swift1.5: 4 x 24 GB sm_80 (A30), TP2xPP2+EP, fp8 KV | ⚫ untested | ~3 |
| `fn-sm80-32g-x3-pp3` | 3 x 32 GB sm_80 (CMP 170HX single-rank), PP3 x TP1, fp8 KV | ⚫ untested | ~3 |
| `fn-swift1.5-huihui-sm80-32g-x3-pp3` | swift1.5-huihui: 3 x 32 GB sm_80 (CMP 170HX single-rank), PP3 x TP1, fp8 KV | ⚫ untested | ~3 |
| `fn-swift1.5-sm80-32g-x3-pp3` | swift1.5: 3 x 32 GB sm_80 (CMP 170HX single-rank), PP3 x TP1, fp8 KV | ⚫ untested | ~3 |
| `fn-sm80-32g-x4-pp4` | 4 x 32 GB sm_80 (CMP 170HX single-rank), PP4 x TP1, fp8 KV | ⚫ untested | ~9 |
| `fn-swift1.5-huihui-sm80-32g-x4-pp4` | swift1.5-huihui: 4 x 32 GB sm_80 (CMP 170HX single-rank), PP4 x TP1, fp8 KV | ⚫ untested | ~9 |
| `fn-swift1.5-sm80-32g-x4-pp4` | swift1.5: 4 x 32 GB sm_80 (CMP 170HX single-rank), PP4 x TP1, fp8 KV | ⚫ untested | ~9 |
| `fn-sm80-40g-x4-pp4` | 4 x 40 GB sm_80 (CMP 170HX 10 GB SKU / A100 40 GB), PP4 x TP1, fp8 KV | ⚫ untested | ~15 |
| `fn-swift1.5-huihui-sm80-40g-x4-pp4` | swift1.5-huihui: 4 x 40 GB sm_80 (CMP 170HX 10 GB SKU / A100 40 GB), PP4 x TP1, fp8 KV | ⚫ untested | ~15 |
| `fn-swift1.5-sm80-40g-x4-pp4` | swift1.5: 4 x 40 GB sm_80 (CMP 170HX 10 GB SKU / A100 40 GB), PP4 x TP1, fp8 KV | ⚫ untested | ~15 |
| `fn-sm80-64g-x2-pp2` | 2 x 64 GB sm_80 (CMP 170HX dual-rank), PP2 x TP1, fp8 KV | ⚫ untested | ~13 |
| `fn-swift1.5-huihui-sm80-64g-x2-pp2` | swift1.5-huihui: 2 x 64 GB sm_80 (CMP 170HX dual-rank), PP2 x TP1, fp8 KV | ⚫ untested | ~13 |
| `fn-swift1.5-sm80-64g-x2-pp2` | swift1.5: 2 x 64 GB sm_80 (CMP 170HX dual-rank), PP2 x TP1, fp8 KV | ⚫ untested | ~13 |
| `fn-sm80-80g-x1` | 1 x 80 GB sm_80 (A100), single card, fp8 KV | ⚫ untested | ~2 |
| `fn-swift1.5-huihui-sm80-80g-x1` | swift1.5-huihui: 1 x 80 GB sm_80 (A100), single card, fp8 KV | ⚫ untested | ~2 |
| `fn-swift1.5-sm80-80g-x1` | swift1.5: 1 x 80 GB sm_80 (A100), single card, fp8 KV | ⚫ untested | ~2 |
| `fn-sm80-80g-x2-pp2` | 2 x 80 GB sm_80 (A100) without P2P, PP2 x TP1, fp8 KV | ⚫ untested | ~21 |
| `fn-sm80-80g-x2-tp2` | 2 x 80 GB sm_80 (A100), TP2+EP, fp8 KV | ⚫ untested | ~21 |
| `fn-swift1.5-huihui-sm80-80g-x2-pp2` | swift1.5-huihui: 2 x 80 GB sm_80 (A100) without P2P, PP2 x TP1, fp8 KV | ⚫ untested | ~21 |
| `fn-swift1.5-huihui-sm80-80g-x2-tp2` | swift1.5-huihui: 2 x 80 GB sm_80 (A100), TP2+EP, fp8 KV | ⚫ untested | ~21 |
| `fn-swift1.5-sm80-80g-x2-pp2` | swift1.5: 2 x 80 GB sm_80 (A100) without P2P, PP2 x TP1, fp8 KV | ⚫ untested | ~21 |
| `fn-swift1.5-sm80-80g-x2-tp2` | swift1.5: 2 x 80 GB sm_80 (A100), TP2+EP, fp8 KV | ⚫ untested | ~21 |
| `fn-sm80-80g-x4-tp2pp2` | 4 x 80 GB sm_80 (A100), TP2xPP2+EP, fp8 KV | ⚫ untested | ~55 |
| `fn-swift1.5-huihui-sm80-80g-x4-tp2pp2` | swift1.5-huihui: 4 x 80 GB sm_80 (A100), TP2xPP2+EP, fp8 KV | ⚫ untested | ~55 |
| `fn-swift1.5-sm80-80g-x4-tp2pp2` | swift1.5: 4 x 80 GB sm_80 (A100), TP2xPP2+EP, fp8 KV | ⚫ untested | ~55 |
| `fn-quad-3090-nop2p` | 4 x RTX 3090 24 GB, no P2P, the same TP2xPP2+EP launcher; boot-checked with `--swarm` on 4× RTX 3090 without P2P, 2026-11-01 | ⚫ untested | ~3 |
| `fn-quad-3090-nop2p-pp4` | 4 x RTX 3090 24 GB, no P2P, PP4 x TP1 (prefill alternative; TP2xPP2 stays the default) | 🟢 tested | 3 |
| `fn-swift1.5-huihui-quad-3090-nop2p` | swift1.5-huihui on 4 x RTX 3090 24 GB, no P2P, same layout, pin and partition as fn-quad-3090-nop2p | ⚫ untested | ~3 |
| `fn-swift1.5-quad-3090-nop2p` | swift1.5 on 4 x RTX 3090 24 GB, no P2P, same layout, pin and partition as fn-quad-3090-nop2p | ⚫ untested | ~3 |
| `fn-octo-3090-tp2pp4` | 8 x RTX 3090 24 GB, TP2xPP4+EP, max-num-seqs 32 (octo default; P2P on or off) | ⚫ untested | ~17 |
| `fn-octo-3090-tp4pp2` | 8 x RTX 3090 24 GB, TP4xPP2+EP, max-num-seqs 20 (latency alternative; P2P on or off) | ⚫ untested | ~11 |
| `fn-2x48g-pp2-sm86` | 2 x 48 GB sm_86 (RTX A6000 / A40), PP2 x TP1, fp8 KV | ⚫ untested | ~5 |
| `fn-swift1.5-2x48g-pp2-sm86` | swift1.5: 2 x 48 GB sm_86 (RTX A6000 / A40), PP2 x TP1, fp8 KV | ⚫ untested | ~5 |
| `fn-swift1.5-huihui-2x48g-pp2-sm86` | swift1.5-huihui: 2 x 48 GB sm_86 (RTX A6000 / A40), PP2 x TP1, fp8 KV | ⚫ untested | ~5 |
| `fn-4x48g-tp2pp2-sm86` | 4 x 48 GB sm_86 (RTX A6000 / A40), TP2xPP2+EP, fp8 KV | ⚫ untested | ~25 |
| `fn-swift1.5-4x48g-tp2pp2-sm86` | swift1.5: 4 x 48 GB sm_86 (RTX A6000 / A40), TP2xPP2+EP, fp8 KV | ⚫ untested | ~25 |
| `fn-swift1.5-huihui-4x48g-tp2pp2-sm86` | swift1.5-huihui: 4 x 48 GB sm_86 (RTX A6000 / A40), TP2xPP2+EP, fp8 KV | ⚫ untested | ~25 |
| `fn-quad-24g-sm89` | 4 x 24 GB sm_89 (RTX 4090), TP2xPP2+EP, fp8 KV | 🟡 testing | ~3 |
| `fn-quad-24g-sm89-pp4` | 4 x 24 GB sm_89 (RTX 4090), no P2P, PP4 x TP1, fp8 KV (prefill alternative) | ⚫ untested | ~1 |
| `fn-swift1.5-huihui-quad-24g-sm89` | swift1.5-huihui on 4 x 24 GB sm_89 (RTX 4090), same layout, pin and partition as fn-quad-24g-sm89 | ⚫ untested | ~3 |
| `fn-swift1.5-quad-24g-sm89` | swift1.5 on 4 x 24 GB sm_89 (RTX 4090), same layout, pin and partition as fn-quad-24g-sm89 | 🟡 testing | ~3 |
| `fn-quad-32g-sm89` | 4 x 32 GB sm_89 (modified RTX 4080 Super 32 GB), TP2xPP2+EP, fp8 KV | ⚫ untested | ~10 |
| `fn-swift1.5-huihui-quad-32g-sm89` | swift1.5-huihui on 4 x 32 GB sm_89 (RTX 4080 32 GB class), same layout, pin and partition as fn-quad-32g-sm89 | ⚫ untested | ~10 |
| `fn-swift1.5-quad-32g-sm89` | swift1.5 on 4 x 32 GB sm_89 (RTX 4080 32 GB class), same layout, pin and partition as fn-quad-32g-sm89 | ⚫ untested | ~10 |
| `fn-2x48g-pp2-sm89` | 2 x 48 GB sm_89 (RTX 6000 Ada, L40S), PP2 x TP1, fp8 KV | ⚫ untested | ~5 |
| `fn-swift1.5-2x48g-pp2-sm89` | swift1.5 on 2 x 48 GB sm_89 (RTX 4090 48 GB class), same layout, pin and partition as fn-2x48g-pp2-sm89 | ⚫ untested | ~5 |
| `fn-swift1.5-huihui-2x48g-pp2-sm89` | swift1.5-huihui on 2 x 48 GB sm_89 (RTX 4090 48 GB class), same layout, pin and partition as fn-2x48g-pp2-sm89 | ⚫ untested | ~5 |
| `fn-4x48g-tp2pp2-sm89` | 4 x 48 GB sm_89 (RTX 6000 Ada, L40S), TP2xPP2+EP, fp8 KV | ⚫ untested | ~25 |
| `fn-swift1.5-4x48g-tp2pp2-sm89` | swift1.5 on 4 x 48 GB sm_89 (RTX 4090 48 GB class), same layout, pin and partition as fn-4x48g-tp2pp2-sm89 | ⚫ untested | ~25 |
| `fn-swift1.5-huihui-4x48g-tp2pp2-sm89` | swift1.5-huihui on 4 x 48 GB sm_89 (RTX 4090 48 GB class), same layout, pin and partition as fn-4x48g-tp2pp2-sm89 | ⚫ untested | ~25 |
| `fn-quad-20g-sm86` | 4 x 20 GB sm_86 (RTX 3080 20GB, RTX A4500), TP2xPP2+EP, fp8 KV, 1 x 262K pin, static cold-expert offload | ⚫ untested | ~1 |
| `fn-quad-20g-sm89` | 4 x 20 GB sm_89 (RTX 4000 Ada 20GB), TP2xPP2+EP, fp8 KV, 1 x 262K pin, static cold-expert offload | ⚫ untested | ~1 |
| `fn-swift1.5-quad-20g-sm86` | swift1.5 on 4 x 20 GB sm_86 (RTX 3080 20GB, RTX A4500), same layout and pin as fn-quad-20g-sm86 | ⚫ untested | ~1 |
| `fn-swift1.5-quad-20g-sm89` | swift1.5 on 4 x 20 GB sm_89 (RTX 4000 Ada 20GB), same layout and pin as fn-quad-20g-sm89 | ⚫ untested | ~1 |
| `fn-swift1.5-huihui-quad-20g-sm86` | swift1.5-huihui on 4 x 20 GB sm_86 (RTX 3080 20GB, RTX A4500), same layout and pin as fn-quad-20g-sm86 | ⚫ untested | ~1 |
| `fn-swift1.5-huihui-quad-20g-sm89` | swift1.5-huihui on 4 x 20 GB sm_89 (RTX 4000 Ada 20GB), same layout and pin as fn-quad-20g-sm89 | ⚫ untested | ~1 |
| `fn-4x48g-tp4-sm89` | 4 x 48 GB sm_89 (RTX 6000 Ada, L40S, RTX 4090 48 GB), TP4 x PP1, fp8 KV | ⚫ untested | ~11 |
| `fn-8x48g-tp2pp4-sm89` | 8 x 48 GB sm_89 (RTX 6000 Ada, L40S, RTX 4090 48 GB), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~48 |
| `fn-swift1.5-8x48g-tp2pp4-sm89` | swift1.5 on 8 x 48 GB sm_89, same layout, pin and partition as fn-8x48g-tp2pp4-sm89 | ⚫ untested | ~48 |
| `fn-swift1.5-huihui-8x48g-tp2pp4-sm89` | swift1.5-huihui on 8 x 48 GB sm_89, same layout, pin and partition as fn-8x48g-tp2pp4-sm89 | ⚫ untested | ~48 |

</details>

<details>
<summary><b>Qwen3.8-27B, ThinkingCap</b>: 36 profiles, 3 tested, 5 testing</summary>

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `27b-tp1-3090` | Qwen3.8-27B on 1 x RTX 3090 24 GB (TP1, with vision, 2 sequences, 4 MP images) | 🟢 tested | 1 |
| `27b-tp2-3090` | Qwen3.8-27B on 2 x RTX 3090 24 GB (TP2) | 🟢 tested | 3 |
| `27b-tp4-3090` | Qwen3.8-27B on 4 x RTX 3090 24 GB (TP4) | 🟢 tested | 7 |
| `27b-tp1-sm80-24g` | Qwen3.8-27B on 1 x A30 24 GB (sm_80, TP1), estimated pin | ⚫ untested | ~1 |
| `27b-tp2-sm80-24g` | Qwen3.8-27B on 2 x A30 24 GB (sm_80, TP2), estimated pin | ⚫ untested | ~3 |
| `27b-tp4-sm80-24g` | Qwen3.8-27B on 4 x A30 24 GB (sm_80, TP4), estimated pin | ⚫ untested | ~7 |
| `27b-tp1-sm80-32g` | Qwen3.8-27B on 1 x CMP 170HX 32 GB (sm_80, TP1), estimated pin | ⚫ untested | ~1 |
| `27b-tp2-sm80-32g` | Qwen3.8-27B on 2 x CMP 170HX 32 GB (sm_80, TP2), estimated pin | ⚫ untested | ~4 |
| `27b-tp4-sm80-32g` | Qwen3.8-27B on 4 x CMP 170HX 32 GB (sm_80, TP4), estimated pin | ⚫ untested | ~11 |
| `27b-tp1-sm80-40g` | Qwen3.8-27B on 1 x A100 40 GB (sm_80, TP1), estimated pin | ⚫ untested | ~2 |
| `27b-tp2-sm80-40g` | Qwen3.8-27B on 2 x A100 40 GB (sm_80, TP2), estimated pin | ⚫ untested | ~6 |
| `27b-tp4-sm80-40g` | Qwen3.8-27B on 4 x A100 40 GB (sm_80, TP4), estimated pin | ⚫ untested | ~14 |
| `27b-tp1-sm80-64g` | Qwen3.8-27B on 1 x CMP 170HX 64 GB (sm_80, TP1), estimated pin | 🟡 testing | ~5 |
| `27b-tp2-sm80-64g` | Qwen3.8-27B on 2 x CMP 170HX 64 GB (sm_80, TP2), estimated pin | 🟡 testing | ~11 |
| `27b-tp4-sm80-64g` | Qwen3.8-27B on 4 x CMP 170HX 64 GB (sm_80, TP4), estimated pin | 🟡 testing | ~25 |
| `27b-tp1-sm80-80g` | Qwen3.8-27B on 1 x A100 80 GB (sm_80, TP1), estimated pin | ⚫ untested | ~7 |
| `27b-tp2-sm80-80g` | Qwen3.8-27B on 2 x A100 80 GB (sm_80, TP2), estimated pin | ⚫ untested | ~15 |
| `27b-tp4-sm80-80g` | Qwen3.8-27B on 4 x A100 80 GB (sm_80, TP4), estimated pin | ⚫ untested | ~32 |
| `27b-tp2-3090-nop2p` | Qwen3.8-27B on 2 x RTX 3090 24 GB without P2P (TP2) | ⚫ untested | ~3 |
| `27b-tp4-3090-nop2p` | Qwen3.8-27B on 4 x RTX 3090 24 GB without P2P (TP4); boot-checked with `--swarm` on 4× RTX 3090 without P2P, 2026-11-01 | ⚫ untested | ~7 |
| `27b-tp1-sm86-48g` | Qwen3.8-27B on 1 x RTX A6000 / A40 48 GB (sm_86, TP1), estimated pin | ⚫ untested | ~3 |
| `27b-tp2-sm86-48g` | Qwen3.8-27B on 2 x RTX A6000 / A40 48 GB (sm_86, TP2), estimated pin | ⚫ untested | ~8 |
| `27b-tp4-sm86-48g` | Qwen3.8-27B on 4 x RTX A6000 / A40 48 GB (sm_86, TP4), estimated pin | ⚫ untested | ~18 |
| `27b-tp1-sm89-24g` | Qwen3.8-27B on 1 x RTX 4090 24 GB (sm_89, TP1), the 27b-tp1-3090 pins | ⚫ untested | ~1 |
| `27b-tp2-sm89-24g` | Qwen3.8-27B on 2 x RTX 4090 24 GB (sm_89, TP2), the 27b-tp2-3090 pins | 🟡 testing | ~3 |
| `27b-tp4-sm89-24g` | Qwen3.8-27B on 4 x RTX 4090 24 GB (sm_89, TP4), the 27b-tp4-3090 pins | 🟡 testing | ~7 |
| `27b-tp1-sm89-32g` | Qwen3.8-27B on 1 x RTX 4080 32 GB class (modified) (sm_89, TP1), the 27b-tp1-3090 pins | ⚫ untested | ~1 |
| `27b-tp2-sm89-32g` | Qwen3.8-27B on 2 x RTX 4080 32 GB class (modified) (sm_89, TP2), the 27b-tp2-3090 pins | ⚫ untested | ~3 |
| `27b-tp4-sm89-32g` | Qwen3.8-27B on 4 x RTX 4080 32 GB class (modified) (sm_89, TP4), the 27b-tp4-3090 pins | ⚫ untested | ~7 |
| `27b-tp1-sm89-48g` | Qwen3.8-27B on 1 x RTX 4090 48 GB class (modified) (sm_89, TP1), the 27b-tp1-3090 pins | ⚫ untested | ~1 |
| `27b-tp2-sm89-48g` | Qwen3.8-27B on 2 x RTX 4090 48 GB class (modified) (sm_89, TP2), the 27b-tp2-3090 pins | ⚫ untested | ~3 |
| `27b-tp4-sm89-48g` | Qwen3.8-27B on 4 x RTX 4090 48 GB class (modified) (sm_89, TP4), the 27b-tp4-3090 pins | ⚫ untested | ~7 |
| `27b-tp2-sm86-20g` | Qwen3.8-27B on 2 x 20 GB sm_86 (RTX 3080 20GB, RTX A4500; TP2), the 20 GB emulation pin | ⚫ untested | ~2 |
| `27b-tp2-sm89-20g` | Qwen3.8-27B on 2 x 20 GB sm_89 (RTX 4000 Ada 20GB; TP2), the 20 GB emulation pin | ⚫ untested | ~2 |
| `27b-tp4-sm86-20g` | Qwen3.8-27B on 4 x 20 GB sm_86 (RTX 3080 20GB, RTX A4500; TP4), the 20 GB emulation pin | ⚫ untested | ~5 |
| `27b-tp4-sm89-20g` | Qwen3.8-27B on 4 x 20 GB sm_89 (RTX 4000 Ada 20GB; TP4), the 20 GB emulation pin | ⚫ untested | ~5 |

</details>

<details>
<summary><b>Nemotron 3.5 Super VL</b>: 11 profiles, 1 tested, 2 testing</summary>

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `svl-quad-3090` | Nemotron Super VL 120B-A12B (W4A16 + INT4 MTP head) on 4 x RTX 3090 24 GB (TP2 x PP2 + EP, RecoverSSM) | 🟢 tested | 5 |
| `svl-quad-sm80-24g` | Nemotron Super VL 120B-A12B on 4 x A30 24 GB (sm_80), TP2 x PP2 + EP, RecoverSSM, estimated pin | ⚫ untested | ~5 |
| `svl-quad-sm80-32g` | Nemotron Super VL 120B-A12B on 4 x CMP 170HX 32 GB (sm_80), TP2 x PP2 + EP, RecoverSSM, estimated pin | ⚫ untested | ~21 |
| `svl-quad-sm80-40g` | Nemotron Super VL 120B-A12B on 4 x A100 40 GB (sm_80), TP2 x PP2 + EP, RecoverSSM, estimated pin | ⚫ untested | ~37 |
| `svl-quad-sm80-64g` | Nemotron Super VL 120B-A12B on 4 x CMP 170HX 64 GB (sm_80), TP2 x PP2 + EP, RecoverSSM, estimated pin | 🟡 testing | ~86 |
| `svl-quad-sm80-80g` | Nemotron Super VL 120B-A12B on 4 x A100 80 GB (sm_80), TP2 x PP2 + EP, RecoverSSM, estimated pin | ⚫ untested | ~119 |
| `svl-quad-3090-nop2p` | Nemotron Super VL 120B-A12B (W4A16 + INT4 MTP head) on 4 x RTX 3090 24 GB without P2P (TP2 x PP2 + EP, RecoverSSM) | ⚫ untested | ~5 |
| `svl-quad-sm86-48g` | Nemotron Super VL 120B-A12B on 4 x RTX A6000 / A40 48 GB (sm_86), TP2 x PP2 + EP, RecoverSSM, estimated pin | ⚫ untested | ~54 |
| `svl-quad-sm89-24g` | Nemotron Super VL 120B-A12B (W4A16 + INT4 MTP head) on 4 x RTX 4090 24 GB (sm_89), TP2 x PP2 + EP, RecoverSSM, the svl-quad-3090 pin | 🟡 testing | ~5 |
| `svl-quad-sm89-32g` | Nemotron Super VL 120B-A12B (W4A16 + INT4 MTP head) on 4 x RTX 4080 32 GB class (modified) (sm_89), TP2 x PP2 + EP, RecoverSSM, the svl-quad-3090 pin | ⚫ untested | ~5 |
| `svl-quad-sm89-48g` | Nemotron Super VL 120B-A12B (W4A16 + INT4 MTP head) on 4 x RTX 4090 48 GB class (modified) (sm_89), TP2 x PP2 + EP, RecoverSSM, the svl-quad-3090 pin | ⚫ untested | ~5 |

</details>

<details>
<summary><b>Ornith 1.5</b>: 3 profiles, 2 tested</summary>

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `ornith-quad-3090` | Ornith 1.5 122B-A10B (W4A16 + INT4 MTP experts) on 4 x RTX 3090 24 GB with P2P (TP2 x PP2 + EP, RecoverSSM) | 🟢 tested | 3 |
| `ornith-quad-3090-nop2p` | Ornith 1.5 122B-A10B (W4A16 + INT4 MTP experts) on 4 x RTX 3090 24 GB without P2P (TP2 x PP2 + EP, RecoverSSM) | 🟢 tested | 3 |
| `ornith-quad-sm89-48g` | Ornith 1.5 on 4 x 48 GB sm_89 (RTX 6000 Ada, L40S, RTX 4090 48 GB), TP2 x PP2 + EP | ⚫ untested | ~19 |

</details>

<details>
<summary><b>Hy4 Flash</b>: 8 profiles, 5 testing</summary>

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `hy4flash-quad-3090` | Hy4 Flash on 4 x RTX 3090 24 GB with P2P, TP2 x PP2 + EP, DCP2, fp8_ds_mla KV (609,398-token pool measured) | 🟡 testing | 2 |
| `hy4flash-quad-3090-tp4` | Diagnostic: 4 x RTX 3090 24 GB, TP4 (no PP) + EP4, DCP4; no pool figure | ⚫ untested | – |
| `hy4flash-quad-3090-1m` | 1M opt-in, named only: 4 x 24 GB `sm_86` with P2P, TP2 x PP2 + EP, DCP2, two-pool IndexPool, cold experts on both stages, `MERLIN_HY4_ROPE_ON_THE_FLY=1`; 1,057,477-token pool measured on `RTX A5000$` ([card](../models/hy4flash/benchmarks/2026-12-06-quad-3090-1m/BENCH-CARD.md)) | 🟡 testing (`RTX A5000$`) | 3 (`1 x 1M`) |
| `hy4flash-quad-3090-nop2p` | Named only: 4 x 24 GB `sm_86` without P2P, the quad row on NCCL without the three CUDA IPC words; 609,398-token pool and `681 MiB` free floor measured on `RTX A5000$` ([card](../models/hy4flash/benchmarks/2026-12-06-quad-3090-nop2p/BENCH-CARD.md)) | 🟡 testing (`RTX A5000$`) | 2 |
| `hy4flash-quad-3090-seats16` | 16 seats, named only: 4 x 24 GB `sm_86` with P2P, CUDA-graph ladder to 64, KV pin `1.4e9 B` (`533,211` tokens booted on `RTX A5000$`, functional checks passed, **`min_free = 417 MiB < 524 MiB`**; [card](../models/hy4flash/benchmarks/2026-12-06-quad-3090-seats16/BENCH-CARD.md)) | ⚫ untested | 2 |
| `hy4flash-octo-3090` | Hy4 Flash on 8 x RTX 3090 24 GB with P2P, TP4 x PP2 + EP, DCP2, fp8_ds_mla KV | ⚫ untested | ~13 |
| `hy4flash-4x48g-tp2pp2-sm89` | Hy4 Flash W4A16 on 4 x 48 GB `sm_89`, TP2 x PP2 + EP, DCP2, 1M context, `18.0 GB` KV pin (`6,909,442` tokens / `2,322 MiB` free on ECC-on `L40S$`; `4090-48g` / `6000 Ada` untested; [card](../models/hy4flash/benchmarks/2026-12-06-4x48g-tp2pp2-sm89/BENCH-CARD.md)) | 🟡 testing (`L40S$`) | 22 (`6 x 1M`) |
| `hy4flash-8x48g-tp4pp2-sm89` | Hy4 Flash W4A16 on 8 x 48 GB `sm_89`, TP4 x PP2 + EP, DCP2, 1M context, `28.0 GB` KV pin (`10,748,097` tokens / `3,702 MiB` free on ECC-on `L40S$`; `4090-48g` / `6000 Ada` untested; [card](../models/hy4flash/benchmarks/2026-12-06-8x48g-tp4pp2-sm89/BENCH-CARD.md)) | 🟡 testing (`L40S$`) | 35 (`10 x 1M`) |

</details>

<details>
<summary><b>Inkling 2 Mini (experimental)</b>: 12 profiles, 3 testing</summary>

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `inkling2-mini-tp1-spec-3090` | 1 x RTX 3090 24 GB, TP1 resident experts, DSpark (164,666-token pool measured; no 262K context) | 🟡 testing | – |
| `inkling2-mini-tp1-3090` | 1 x RTX 3090 24 GB, TP1 comparison, host embedding | ⚫ untested | – |
| `inkling2-mini-tp1-262k-3090` | 1 x RTX 3090 24 GB, TP1 262K DSpark testing row, host experts | ⚫ untested | – |
| `inkling2-mini-tp2-3090` | 2 x RTX 3090 24 GB with P2P, TP2 + EP (1M context by default; 1,146,340-token pool measured at 1M; 3 x 262K held at once on the 3.0.2.3 card) | 🟡 testing | 4 |
| `inkling2-mini-tp4-3090` | 4 x RTX 3090 24 GB with P2P, TP4 + EP (1M context by default; 2,971,967-token pool measured at 1M and the shipped chunk 4,096; 3 x 262K held at once on the 3.0.2.3 card; 9 by the engine replay) | 🟡 testing | 9 |
| `inkling2-mini-tp2-3090-nop2p`, `inkling2-mini-tp4-3090-nop2p` | Named only: 2 or 4 x RTX 3090 24 GB without P2P, the P2P rows' pin, chunk and 1M context with NCCL carrying the all-reduce | ⚫ untested | 4 / 9 |
| `inkling2-mini-tp2-3090-seats16`, `inkling2-mini-tp4-3090-seats16` | 16 seats, named only: the 8-seat rows' pin and words, CUDA-graph ladder to 128 | ⚫ untested | 4 / 9 |
| `inkling2-mini-tp1-spec-48g-sm89` | 1 x 48 GB sm_89 (L40S, RTX 6000 Ada, modified RTX 4090 48 GB), TP1 resident experts, DSpark | ⚫ untested | ~4 |
| `inkling2-mini-tp2-48g-sm89` | 2 x 48 GB sm_89, TP2 + EP (1M context by default, PCIe all-reduce, as the 3090 row) | ⚫ untested | ~10 |
| `inkling2-mini-tp4-48g-sm89` | 4 x 48 GB sm_89, TP4 + EP (1M context by default, PCIe all-reduce, chunk 4,096, as the 3090 row) | ⚫ untested | ~21 |

</details>

<details open>
<summary><b>Qwen4-35B-A3B</b>: 60 profiles, 2 tested</summary>

Qwen4-35B-A3B has its own 60 profiles at 1, 2, 3, 4 and 8 cards, 1M context where the engine fit allows it, images up to 8 MP on every row. Only the first row (4 x RTX 3090) and `fn-qwen4-35b-2x3090` are tested; the 4 x RTX 3090 pool (4,306,651 tokens at the 262K speed boot, 4,602,528 at the 1M quality boot) and the 2 x RTX 3090 pool (1,564,859 tokens, after the 8 MP re-pin) were read at boot, and every other pool is an estimate. Both tested rows need P2P: there is no two-RTX-3090 row without it. There is no one-card 20 or 24 GB row, and tensor parallel above 2 is refused for Qwen4 (the tested four-card row is TP2xPP2; the untested no-P2P PP4 row is TP1xPP4). Auto-pick prefers the tested rows (a 3 x RTX 3090 host with P2P uses the 2-card row, an 8 x RTX 3090 host with P2P the 4-card row); pass `--profile` for a 3-card (PP3) or 8-card row. DFlash2 (`--spec dflash2`, opt-in, MTP stays the default) is offered only on `fn-qwen4-35b-quad-3090` and `fn-qwen4-35b-2x3090`; `--swarm` is accepted on `fn-qwen4-35b-2x3090` (16 seats, tested), `fn-qwen4-35b-quad-3090` (24 seats, tested) and `-nop2p` (24 seats, untested ⚫, expected to work) and refused on every other Qwen4 row. The sessions column is the estimated KV fit at 262K; the default scheduler cap is 8 requests at once on the quad rows (16 on `-seats16`, 32 on the PP4 row). [Qwen4 page](merlin/qwen4.md).

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `fn-qwen4-35b-quad-3090` | 4 x RTX 3090 24 GB, P2P, TP2xPP2+EP; `--spec dflash2` opt-in (works; its speed gain on four cards is not established); `--swarm` 24 seats, tested (one run on 4 x RTX 3090: 24 seats for 12 rounds plus a concurrent 1M-token session, 1,724 requests, 0 failures, GPU memory floor at least 1.3 GiB) | 🟢 tested | ~16 (8 at once; 24 with `--swarm`) |
| `fn-qwen4-35b-quad-3090-nop2p` | 4 x RTX 3090 24 GB, no P2P, the same TP2xPP2+EP launcher; `--swarm` 24 seats, untested ⚫ (expected to work; the same swarm settings passed on the P2P quad row); no DFlash2 | ⚫ untested | ~16 (8 at once; 24 with `--swarm`) |
| `fn-qwen4-35b-quad-3090-nop2p-pp4` | 4 x RTX 3090 24 GB, no P2P, PP4 x TP1 (named prefill alternative; TP2xPP2 stays the default) | ⚫ untested | ~16 |
| `fn-qwen4-35b-quad-3090-seats16` | 4 x RTX 3090 24 GB, P2P, TP2xPP2+EP, 16 seats at once, 262K context (opt-in; the 8-seat row stays the default) | ⚫ untested | ~16 |
| `fn-qwen4-35b-octo-3090-tp2pp4` | 8 x RTX 3090 24 GB, TP2xPP4+EP, max-num-seqs 32 (octo default; P2P on or off) | ⚫ untested | ~37 |
| `fn-qwen4-35b-2x48g-pp2-sm86` | 2 x 48 GB sm_86 (RTX A6000 / A40), PP2 x TP1, fp8 KV | ⚫ untested | ~18 |
| `fn-qwen4-35b-4x48g-tp2pp2-sm86` | 4 x 48 GB sm_86 (RTX A6000 / A40), TP2xPP2+EP, fp8 KV | ⚫ untested | ~41 |
| `fn-qwen4-35b-quad-24g-sm89` | 4 x 24 GB sm_89 (RTX 4090), TP2xPP2+EP, fp8 KV | ⚫ untested | ~16 |
| `fn-qwen4-35b-quad-24g-sm89-pp4` | 4 x 24 GB sm_89 (RTX 4090), no P2P, PP4 x TP1, fp8 KV (named prefill alternative) | ⚫ untested | ~16 |
| `fn-qwen4-35b-quad-20g-sm86` | 4 x 20 GB sm_86 (RTX 3080 20GB, RTX A4500), TP2xPP2+EP, fp8 KV | ⚫ untested | ~11 |
| `fn-qwen4-35b-quad-20g-sm89` | 4 x 20 GB sm_89 (RTX 4000 Ada 20GB), TP2xPP2+EP, fp8 KV | ⚫ untested | ~11 |
| `fn-qwen4-35b-quad-24g-sm80` | 4 x 24 GB sm_80 (A30), TP2xPP2+EP, fp8 KV | ⚫ untested | ~16 |
| `fn-qwen4-35b-2x48g-pp2-sm89` | 2 x 48 GB sm_89 (L40S, RTX 6000 Ada, modified RTX 4090 48 GB), PP2 x TP1, fp8 KV | ⚫ untested | ~18 |
| `fn-qwen4-35b-4x48g-tp2pp2-sm89` | 4 x 48 GB sm_89 (L40S, RTX 6000 Ada, modified RTX 4090 48 GB), TP2xPP2+EP, fp8 KV | ⚫ untested | ~41 |
| `fn-qwen4-35b-quad-32g-sm89` | 4 x 32 GB sm_89 (modified RTX 4080 Super 32 GB), TP2xPP2+EP, fp8 KV | ⚫ untested | ~24 |
| `fn-qwen4-35b-sm80-80g-x1` | 1 x 80 GB sm_80 (A100), single card, fp8 KV | ⚫ untested | ~17 |
| `fn-qwen4-35b-sm80-80g-x2-tp2` | 2 x 80 GB sm_80 (A100), TP2+EP, fp8 KV | ⚫ untested | ~38 |
| `fn-qwen4-35b-sm80-80g-x2-pp2` | 2 x 80 GB sm_80 (A100) without P2P, PP2 x TP1, fp8 KV | ⚫ untested | ~36 |
| `fn-qwen4-35b-sm80-80g-x4-tp2pp2` | 4 x 80 GB sm_80 (A100), TP2xPP2+EP, fp8 KV | ⚫ untested | ~75 |
| `fn-qwen4-35b-sm80-64g-x2-pp2` | 2 x 64 GB sm_80 (CMP 170HX dual-rank), PP2 x TP1, fp8 KV | ⚫ untested | ~27 |
| `fn-qwen4-35b-sm80-32g-x4-pp4` | 4 x 32 GB sm_80 (CMP 170HX single-rank), PP4 x TP1, fp8 KV | ⚫ untested | ~25 |
| `fn-qwen4-35b-sm80-32g-x3-pp3` | 3 x 32 GB sm_80 (CMP 170HX single-rank), PP3 x TP1, fp8 KV | ⚫ untested | ~17 |
| `fn-qwen4-35b-sm80-40g-x4-pp4` | 4 x 40 GB sm_80 (CMP 170HX 10 GB SKU / A100 40 GB), PP4 x TP1, fp8 KV | ⚫ untested | ~33 |
| `fn-qwen4-35b-sm80-64g-x4-pp4` | 4 x 64 GB sm_80 (CMP 170HX dual-rank), PP4 x TP1, fp8 KV, chunk 2048 | ⚫ untested | ~61 |
| `fn-qwen4-35b-8x48g-tp2pp4-sm89` | 8 x 48 GB sm_89, TP2 x PP4 + EP | ⚫ untested | ~79 |
| `fn-qwen4-35b-2x3090` | 2 x RTX 3090 24 GB, P2P, TP2+EP; `--spec dflash2` opt-in (225.0 against 177.6 tok/s for MTP, +26.7 %; paired GSM8K-100 98 against 99, equal; 8 MP image smoke passed; one run each); `--swarm` 16 seats, tested (one run on 2 x RTX 3090: 16 seats for 12 rounds plus a concurrent 524,288-token session, 1,137 requests, 0 failures, GPU memory floor at least 2.0 GiB) | 🟢 tested | ~5 |
| `fn-qwen4-35b-2x24g-sm89` | 2 x 24 GB sm_89 (RTX 4090), no P2P, TP2+EP, fp8 KV | ⚫ untested | ~5 |
| `fn-qwen4-35b-2x32g-sm89` | 2 x 32 GB sm_89, TP2+EP, fp8 KV | ⚫ untested | ~10 |
| `fn-qwen4-35b-1x32g-sm89` | 1 x 32 GB sm_89, TP1, fp8 KV | ⚫ untested | ~2 |
| `fn-qwen4-35b-1x48g-sm86` | 1 x 48 GB sm_86 (RTX A6000), TP1, fp8 KV | ⚫ untested | ~7 |
| `fn-qwen4-35b-1x48g-sm89` | 1 x 48 GB sm_89 (L40S / RTX 6000 Ada), TP1, fp8 KV | ⚫ untested | ~6 |
| `fn-qwen4-35b-sm80-64g-x1` | 1 x 64 GB sm_80, TP1, fp8 KV | ⚫ untested | ~12 |
| `fn-qwen4-35b-2x20g-sm86` | 2 x 20 GB sm_86 (RTX 3080 20 GB / RTX A4500), TP2+EP, fp8 KV | ⚫ untested | ~3 |
| `fn-qwen4-35b-3x20g-pp3-sm86` | 3 x 20 GB sm_86 (RTX 3080 20 GB / RTX A4500), PP3 x TP1, fp8 KV | ⚫ untested | ~8 |
| `fn-qwen4-35b-8x20g-tp2pp4-sm86` | 8 x 20 GB sm_86 (RTX 3080 20 GB / RTX A4500), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~29 |
| `fn-qwen4-35b-3x24g-pp3-sm86` | 3 x 24 GB sm_86 (RTX 3090 / 3090 Ti / A10 / A5000), PP3 x TP1, fp8 KV | ⚫ untested | ~11 |
| `fn-qwen4-35b-3x48g-pp3-sm86` | 3 x 48 GB sm_86 (RTX A6000 / A40), PP3 x TP1, fp8 KV | ⚫ untested | ~31 |
| `fn-qwen4-35b-8x48g-tp2pp4-sm86` | 8 x 48 GB sm_86 (RTX A6000 / A40), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~89 |
| `fn-qwen4-35b-2x20g-sm89` | 2 x 20 GB sm_89 (RTX 4000 Ada), TP2+EP, fp8 KV | ⚫ untested | ~3 |
| `fn-qwen4-35b-3x20g-pp3-sm89` | 3 x 20 GB sm_89 (RTX 4000 Ada), PP3 x TP1, fp8 KV | ⚫ untested | ~8 |
| `fn-qwen4-35b-8x20g-tp2pp4-sm89` | 8 x 20 GB sm_89 (RTX 4000 Ada), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~29 |
| `fn-qwen4-35b-3x24g-pp3-sm89` | 3 x 24 GB sm_89 (RTX 4090 / L4), PP3 x TP1, fp8 KV | ⚫ untested | ~11 |
| `fn-qwen4-35b-8x24g-tp2pp4-sm89` | 8 x 24 GB sm_89 (RTX 4090 / L4), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~38 |
| `fn-qwen4-35b-3x32g-pp3-sm89` | 3 x 32 GB sm_89 (RTX 4080 32 GB), PP3 x TP1, fp8 KV | ⚫ untested | ~18 |
| `fn-qwen4-35b-8x32g-tp2pp4-sm89` | 8 x 32 GB sm_89 (RTX 4080 32 GB), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~55 |
| `fn-qwen4-35b-3x48g-pp3-sm89` | 3 x 48 GB sm_89 (L40S / RTX 6000 Ada / 4090 48 GB), PP3 x TP1, fp8 KV | ⚫ untested | ~31 |
| `fn-qwen4-35b-sm80-24g-x2-tp2` | 2 x 24 GB sm_80 (A30), TP2+EP, fp8 KV | ⚫ untested | ~5 |
| `fn-qwen4-35b-sm80-24g-x3-pp3` | 3 x 24 GB sm_80 (A30), PP3 x TP1, fp8 KV | ⚫ untested | ~11 |
| `fn-qwen4-35b-sm80-24g-x8-tp2pp4` | 8 x 24 GB sm_80 (A30), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~38 |
| `fn-qwen4-35b-sm80-32g-x1` | 1 x 32 GB sm_80 (CMP 170HX 32 GB), TP1, fp8 KV | ⚫ untested | ~2 |
| `fn-qwen4-35b-sm80-32g-x2-tp2` | 2 x 32 GB sm_80 (CMP 170HX 32 GB), TP2+EP, fp8 KV | ⚫ untested | ~10 |
| `fn-qwen4-35b-sm80-32g-x8-tp2pp4` | 8 x 32 GB sm_80 (CMP 170HX 32 GB), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~55 |
| `fn-qwen4-35b-sm80-40g-x1` | 1 x 40 GB sm_80 (A100 40 GB / CMP 170HX 40 GB), TP1, fp8 KV | ⚫ untested | ~4 |
| `fn-qwen4-35b-sm80-40g-x2-tp2` | 2 x 40 GB sm_80 (A100 40 GB / CMP 170HX 40 GB), TP2+EP, fp8 KV | ⚫ untested | ~14 |
| `fn-qwen4-35b-sm80-40g-x3-pp3` | 3 x 40 GB sm_80 (A100 40 GB / CMP 170HX 40 GB), PP3 x TP1, fp8 KV | ⚫ untested | ~24 |
| `fn-qwen4-35b-sm80-40g-x8-tp2pp4` | 8 x 40 GB sm_80 (A100 40 GB / CMP 170HX 40 GB), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~71 |
| `fn-qwen4-35b-sm80-64g-x3-pp3` | 3 x 64 GB sm_80 (CMP 170HX 64 GB), PP3 x TP1, fp8 KV | ⚫ untested | ~45 |
| `fn-qwen4-35b-sm80-64g-x8-tp2pp4` | 8 x 64 GB sm_80 (CMP 170HX 64 GB), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~123 |
| `fn-qwen4-35b-sm80-80g-x3-pp3` | 3 x 80 GB sm_80 (A100 80 GB), PP3 x TP1, fp8 KV | ⚫ untested | ~58 |
| `fn-qwen4-35b-sm80-80g-x8-tp2pp4` | 8 x 80 GB sm_80 (A100 80 GB), TP2 x PP4 + EP, fp8 KV | ⚫ untested | ~157 |

</details>

## 7. Switch or add a model

One server runs one model. To add another:

```bash
./setup.sh --model ornith1.5      # its own questions and folder; only its checkpoint is downloaded
./setup.sh --model swift1.5       # back again: saved answers, nothing to download
./setup.sh --model qwen4-35b-a3b  # Qwen4-35B-A3B: downloads the pinned pack from Hugging Face and verifies it
./setup.sh --model hy4flash       # Hy4 Flash: picks its four- or eight-card row from the cards it finds
venv/bin/merlin pull 27b          # download and verify only, without serving
```

Answers are kept per model, so one model's folder, port and layout never apply to another.

## 8. When something is wrong

| Symptom | What to do |
|---|---|
| Setup stops with `FAIL` lines | Each line carries its fix; nothing was downloaded. Fix it and run `./setup.sh` again. |
| Unsure the host is ready | `venv/bin/merlin doctor` prints the hardware report: GPUs, P2P, driver, RAM, shared memory, GPU unlock state. |
| Unsure what will start | `venv/bin/merlin serve <model> --dry-run` prints the profile, cards, environment and command. |
| First start seems stuck | It compiles kernels first; wait for the `Ready` line (`/health` answers only after warmup). The first start of each model after upgrading to 3.0.2 compiles again (new torch and Triton caches). |
| `/health` returns 503 | The engine has stalled for 120 s or hit an error; the log has it at ERROR. Restart the server. |
| Filing a bug | `venv/bin/merlin doctor --report` writes one file (hardware report, serve plan, server log tail) with the API key, tokens and auth headers redacted; read it, then attach it. |
| A download broke off | Run `./setup.sh` again. Finished files stay; a file that was only partly downloaded starts over. |
| Checksum check failed | The message names the files: delete them and run `./setup.sh` again to fetch them anew. |
| Qwen4 stops with `tensor parallel N: Qwen4-35B-A3B with tensor parallel > 2 produces wrong output in this release; use TP2 with pipeline parallel` | Drop `--tp` or use `--tp 2` (the four-card row is already TP2 x PP2). |
| Qwen4 stops with `carries the BF16 PLE table` or `serves the BF16 PLE pack, but ... is the FP8 PLE pack` | The pack and `PLE_TABLE` disagree: set `PLE_TABLE=bf16` (`merlin serve` has no `--ple bf16`; `--ple bf16` is for pull, verify and setup) to serve the BF16 pack, or unset it for the FP8 pack. `PLE_TABLE` on any other checkpoint is refused. |
| Qwen4 prints `checkpoint shards are unverified` | Run `venv/bin/merlin verify "$HOME/models/qwen4-35b-a3b" --checkpoint qwen4-35b-a3b` (your folder; add `--ple bf16` for the BF16 pack). `merlin pull` writes the stamp itself. `--swarm` is refused on every Qwen4 row. |
| Slow on cards without P2P | See [Choose your GPUs](#5-choose-your-gpus): several smaller servers may serve you better. |

Every option, the download and verification details, and where each file lives: [SETUP.md](SETUP.md).

## 9. Uninstall

Delete `.merlin/`, `venv/`, `.vllm-cache/` and the `.build-*` files in the checkout, the models folder
(`~/models/<model>` by default), and `~/.cache/uv` if nothing else uses uv. Nothing else was written: no packages,
services, shell profiles or system paths.
