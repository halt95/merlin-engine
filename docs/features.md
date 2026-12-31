# Features

Optional features of the Merlin engine, one short section each. Most are off by default or experimental; with none of their flags set, serving does not change. Per-model limits are on the [model pages](../models/README.md); every flag is also in [serving.md](how-to-serve.md).

## KV RAM cache

`--kv-ram-cache SIZE` (for example `64g`) keeps prefixes the GPU pool evicts in host RAM. A returning session restores from RAM instead of recomputing its prompt: on four RTX 3090, a 262K restore took 1.2-1.4 s against about 45 s to recompute. It adds no GPU context and no simultaneous sessions.

- **Models:** Flash-Next and its Swift variants, Qwen3.8-27B, Ornith 1.5, Hy4 Flash, Hy4.1 Flash, Inkling 2 Mini, the Qwen4-35B-A3B lanes, NemoChonk (default four-card profile only) and Muse Glimmer (two and four RTX 3090). Not Nemotron Super VL.
- **Size:** whole GiB per server, split over the GPU ranks (`64g` on four ranks is 16 GiB each); rounded down per rank. A size too small to hold one 262K restore per rank is refused (the smallest on four RTX 3090 is `8g` for most models and `4g` for NemoChonk). With `--instances N` each server gets SIZE. `--kv-ram-cache 0` turns it off.
- **Memory:** the cache locks its RAM and refuses to start if it cannot. Use `LimitMEMLOCK=infinity` under systemd or `--ulimit memlock=-1` in Docker. Check first: `ulimit -l` must print `unlimited`, or the `CapEff` value in `/proc/self/status` must have bit 14 (`CAP_IPC_LOCK`) set. On rented containers the limit usually cannot be raised: on Vast.ai Docker instances it was 8 MiB, `ulimit -l unlimited` was refused and the `--ulimit`, `--cap-add` and `--privileged` template options were not applied. Rent a VM instance there, or use your own host. Add the size to the host-RAM need in [SETUP.md](SETUP.md).
- **Status:** experimental on Flash-Next (a warning is logged); a session evicted while others prefill heavily may be computed again instead of restored. With DFlash2, Flash-Next needs at least `48g`, on four RTX 3090 with P2P.
- The cache returns the KV values it saved; a unit that cannot be restored is computed again. Beside other requests a reply can differ from run to run even at temperature 0.
- **Counters:** the hit, miss and reuse counters (`SimpleCPU tier` log lines, `vllm:merlin_kv_host_tier_*`) count a request once, at its first admission, as `cached_tokens` does. A request that was preempted and comes back shows only in `readmit_*`, `loaded_tokens` and the `restore_*` counts.
- **Sizing:** the smallest size only lets the cache start. It helps once it holds more tokens than the GPU pool, because until then most of what it keeps is still on the GPUs. Qwen4-35B-A3B with `--swarm` and DFlash2: 48g on two RTX 3090 holds about 1.73M tokens against a 1.48M pool (a little gain); 64g on four holds about 2.11M against a 4.39M pool (little or no gain). Matching the pool on four cards takes about 132g (a linear estimate, not measured). Measured on four RTX 3090 with a deliberately small pool: 131,072-token documents, one request at a time, came back from RAM in 1.5-1.8 s (DFlash2) instead of 11 s computed fresh, with identical replies. A short prompt whose restore point lies past its end is not saved and is computed again; the reply is not affected. Muse Glimmer: `32g` on two RTX 3090, `96g` on four. How much `96g` holds depends on the length of the texts, because every text also keeps the pages of its sliding windows: about 860 texts of 2,500 tokens (measured), or about 300 conversations of 30,000 tokens (calculated).
- **What goes first when it is full (Muse Glimmer):** copies the GPUs still hold, then the oldest texts that were sent only once, then the conversations that came back. `MERLIN_KV_TIER_SCAN_NEWEST_FIRST=1` gives up the newest of the texts sent once instead, the default on the other models: better when more sessions than the cache holds all return in turn, worse when new conversations start among texts nobody sends again.

## NVMe KV cache (experimental)

A third level under the RAM cache: prefixes the RAM cache evicts are kept on a local NVMe drive and restored from there. Off by default; **experimental and not gated on every model**. It needs `--kv-ram-cache`, and is refused on Nemotron Super VL (no RAM cache layer it can sit under) on NemoChonk (its RAM cache has no disk level) and on Muse Glimmer (not proven with this model yet).

```bash
merlin serve flash-next ~/models/flash-next \
  --kv-ram-cache 64g --kv-disk-cache 400g --kv-disk-dir /mnt/nvme/kv
merlin kv-disk check /mnt/nvme/kv --size 400g --ranks 4 --probe   # check a folder first; starts nothing
```

Reads are fast on every NVMe drive (a 262K Qwen4 restore unit of about 3.3 GB reads in under a second). Writes differ: a TLC drive with its own DRAM sustains several GB/s; DRAM-less and QLC drives write fast only until their small cache fills (the one we measured fell from about 3.4 to 0.35 GB/s after 20-30 GiB), then spills fall behind and are kept in RAM only. SATA and rotating disks warn. Network, tmpfs, ramfs and overlay folders are refused.

| Flag | Default | What it does |
|---|---|---|
| `--kv-disk-cache SIZE` | off | disk per server (binary sizes, `400g`); split over ranks, at least 1 GiB per rank; give it at least the size of the RAM cache |
| `--kv-disk-dir PATH` | required | an existing folder on a local drive |
| `--kv-disk-persist on\|off` | `on` | keep the cache across restarts; `off` wipes it at boot and clean shutdown (the files hold your prompts' KV) |
| `--kv-disk-mode rw\|ro` | `rw` | `ro` serves what is on disk and never writes |
| `--kv-disk-write-budget SIZE` | `200g` per day | most the cache writes per UTC day, in total over all ranks; the count survives restarts. Set it from your drive's rated TBW (a 150 TBW drive over 5 years allows about 75 GiB a day) |
| `--kv-disk-write-rate-max SIZE/s` | auto | cap the spill rate, for example `350m/s` |
| `--kv-disk-cache-prune` | off | delete the caches of other models, settings and builds in the folder at boot, except those of a running server (3.0.3.2 or newer). An update starts a new cache and leaves the old one: if that fills the drive, the cache stays off and the ERROR names this flag |
| `--kv-disk-probe` | off | log a short burst write/read probe at boot |
| `--kv-disk-assume-nvme` | off | say the folder is NVMe when a container or VM hides the device type |

The engine variables behind these are `MERLIN_KV_DISK_TIER_GIB` (GiB per rank), `MERLIN_KV_DISK_TIER_DIR`, `MERLIN_KV_DISK_TIER__PERSIST`, `__MODE`, `__WRITE_GIB_PER_DAY`, `__WRITE_RATE_MAX_GBPS`, `__PRUNE` and `__BOOT_PROBE`. A flag wins over an exported variable. `MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S` (no flag; default 30 s, `0` = no limit) limits how long the start may take to read the model's files for the cache: if that takes longer, the cache is off for that start and the ERROR names the variable. `./setup.sh` takes the same flags for that run only and checks the folder before it downloads anything.

Safety: a cache belongs to one model, quantisation, engine build, layout and set of engine settings (picture size, KV scale file, context, drafter, engine switches); change any and a new, empty one starts in the folder. Port, API key, served name, log level, the number of requests at once and the cache sizes don't count. A row that fails its checksum is dropped and recomputed. Files are mode 0600. One server writes to a cache at a time: a second one with the same model and `--kv-disk-dir` runs on its RAM cache alone and says so, so give each its own folder (`--instances` does) or start it with `--kv-disk-mode ro`. If a write fails (a full or failing disk), an ERROR names the cause, writing pauses for 5 s up to 10 minutes and then tries again; requests are not affected. If the tier fails inside the engine the server keeps running on the RAM cache alone and logs an ERROR (`the NVMe tier is OFF for this boot`): look for it after any start with `--kv-disk-cache`. Fused restore and compaction (`MERLIN_KV_DISK_TIER__FUSED*`, `__COMPACT*`) are not available yet, and the engine refuses them. A census line is logged every 60 s, and `/metrics` carries `vllm:merlin_kv_disk_*` counters (used bytes, spills, fills, budget left).

Known limits:

- The cache belongs to the exact weights files: replacing, copying or touching them starts an empty one. A small edit that keeps the file time (`cp -p`, `rsync -a`) can go unnoticed; empty the folder after one. Weights replaced while the server is loading are noticed: the cache is then off for that start.
- After a restart a prompt is restored from disk only if it repeats or continues an earlier prompt; another question about the same text is computed again.
- Each entry of the RAM cache is written to disk once. A conversation that a full disk has dropped is not written again while its copy in RAM lives: it is computed again once RAM has dropped it too, or after a restart. Give the disk more room than the RAM cache.
- A drive that hangs (not one that fails with an error) can hold up every request until it answers. Use a local drive in good health.
- What a write puts on the drive after it has been given up as too slow is not counted in the daily write budget.
- Requests with a LoRA adapter are neither written to disk nor restored from it; the log says so once.
- The cache is refused for weights that don't come from the model's folder or repo (`s3://` addresses, Tensorizer, ModelExpress, the preload daemon's `--load-format ipc_cache`), and it is off for the rest of the run once the weights are changed in a running server (sleep level 2, `reload_weights`, `update_weights`, a function sent to the workers).
- Every changed setting starts a new folder of up to the full `--kv-disk-cache` size, and the limit counts only the folder in use. Nothing is deleted on its own: the start line in the log says whether a cache is used again or which settings made a new one, and names the other folders with their size. If they leave too little room for the new one, the cache is off for that start and an ERROR says why. Delete those that no server uses, or start once with `--kv-disk-cache-prune`.

## Swarm

`--swarm` raises the number of concurrent sessions where the model page lists a swarm cap, with the KV RAM cache switched on at its tested size, unless you give a larger `--kv-ram-cache`. That much host RAM is locked at the start, beside what the model itself keeps in RAM; the figures are for the whole server, not per card:

| Model | Host RAM for `--swarm` |
| --- | --- |
| Flash-Next, Swift1.5, Swift1.5-Huihui (four cards) | 48 GiB |
| Qwen4-35B-A3B and its abliterated and ThinkingCap packs | 48 GiB on two cards, 64 GiB on four |
| Qwen3.8-27B (four cards) | 48 GiB |
| Muse Glimmer (four cards) | 96 GiB |
| Inkling 2 Mini | 24 GiB on two cards, 48 GiB on four |
| NemoChonk (four cards) | 32 GiB |
| Hy4.1 Flash, Hy4 Flash (four cards) | 12 GiB |

The server refuses to start if the RAM isn't there. No setting lowers the amount: a smaller `--kv-ram-cache` is refused with `--swarm`. With less RAM, start without `--swarm`; then the cache is off unless you ask for it, and may be smaller.

Hy4.1 Flash goes from 8 to 16 sessions with a smaller KV pool (about 542,000 tokens instead of 609,398), Flash-Next on four cards from 8 to 24 and the Qwen3.8-27B quad rows from 24 to 32; Qwen4-35B-A3B goes from 24 to 32 on its two- and four-card rows with DFlash2. NemoChonk on four RTX 3090 goes from 8 to 24 sessions (32g RAM cache, a slightly smaller KV pool; see its [model page](../models/nemochonk/README.md#swarm)). Muse Glimmer goes from 8 to 32 on four RTX 3090, with its own cache size of `96g` and a smaller KV pool (6,491,646 tokens). Rows without a cap refuse `--swarm`. Experimental: on Flash-Next with DFlash2 it costs about 5 % at one stream, so use it for eight streams or more; on Inkling 2 Mini it was tested on four cards, and on two with 24 agents, where no step took longer than half a second (2026-12-29).

## Lookup drafting

`MERLIN_SPEC_LOOKUP` proposes draft tokens by looking up text already in the prompt and the output, per step. It is on by default for the Qwen4-35B-A3B lanes with DFlash2 or MTP and off elsewhere; `MERLIN_SPEC_LOOKUP=0` turns it off. Without a drafter it proposes for at most `MERLIN_SPEC_LOOKUP_MAX_BATCH` (default 2) requests per step. Generated tokens are exact: it needs exact rejection sampling and is refused with the older suffix-draft switches.

## Prefill split

On two RTX 3090 with Qwen4-35B-A3B and DFlash2, long prompt steps are split over both cards, so long prompts start about 8 % sooner (8.1 % at 32K, 8.5 % at 131K uncached). Only steps of at least `MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS` (default 2048) are split. Qwen4-35B-A3B does not use it on four cards, with MTP or with `--swarm`. Flash-Next on four RTX 3090 with P2P and MTP splits its long steps over each card pair; together with the wider steps the first token of a cold prompt comes 15 % sooner at 32K and 18 % at 102K than on 3.0.3.3. `MERLIN_QWEN4_HCSP_PREFILL=0` turns it off.

## Pictures on Hy4 Flash and Hy4.1 Flash

Both take pictures on the 4 x RTX 3090 profile, off by default: `VISION=1` for a start, `./setup.sh --vision` to save it. Text is slower with pictures on (about 4 % with one request, 3 to 12 % with eight at once, measured on Hy4.1 Flash). Not together with `--swarm` or the KV RAM cache. Limits and formats: [how to serve](how-to-serve.md#pictures-on-hy4-flash-and-hy41-flash).

## FlashInfer prebuild

`./setup.sh` builds FlashInfer's GPU modules in the background while the model downloads, so the first start does not wait for them. `--no-prebuild` skips it; the first start then builds them itself.

## KV cache events for prompts that end inside a block

With `--kv-events-config` on and `--prefix-match-unit` below the block size (64 tokens on Flash-Next), a prompt that ends inside a block adds a `BlockStored` event for its last unit only: `token_ids` and `block_size` cover that one unit and `parent_block_hash` is the unit before it. That parent is usually not announced: units inside a block get no event of their own, only the block they end up filling does.

A cache mirror (a cache-aware router or proxy) should therefore look entries up by hash instead of following parents. Every `BlockStored` hash, whole blocks included, is the hash of the prompt's unit chain at the end of that entry: hash a new prompt unit by unit and test each hash against the stored set. The parent stays the previous unit because the tail's hash is computed from exactly its `parent_block_hash`, `token_ids` and extra keys.
