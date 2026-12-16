# NVMe KV cache (`--kv-disk-cache`)

> **Experimental, untested until gated.** The NVMe KV cache is opt-in, off by default, and has not been through the release
> gate on every model. Turn it on only where you can afford to find a problem. With none of the flags below set, nothing about
> serving changes.

> **Fused restore and compaction arrive in 3.0.3.1.** The two experimental switches (see "Fused restore and compaction" below)
> (`MERLIN_KV_DISK_TIER__FUSED*` and `MERLIN_KV_DISK_TIER__COMPACT*`) are not available in 3.0.3.0: the launcher and the engine
> refuse them with "... (fused NVMe restore / GDN compaction) is not available in 3.0.3.0; it arrives in 3.0.3.1." Everything else
> on this page works.

The NVMe KV cache is a third level under `--kv-ram-cache`. The GPU pool holds live sessions, the RAM cache holds the prefixes the
GPU evicted, and the NVMe cache holds the prefixes RAM evicted, so a returning session restores from disk instead of recomputing
its prompt. It adds no context and no simultaneous sessions; it only turns more of your history into restores.

What you get depends on how much history you keep and how fast your drive reads. Reads are fast on every NVMe drive (a 262K
Qwen4 restore unit of about 3.3 GB reads in under a second on the drive we measured, 3.0.3.0 release bench), so restores from disk run close to RAM
speed. Writes are the part that differs between drives: see [choosing a KV disk](#choosing-a-kv-disk).

## Quick start

```bash
# 64g of host RAM cache, 400g on a local NVMe drive (an existing folder you own)
merlin serve flash-next ~/models/flash-next \
  --kv-ram-cache 64g --kv-disk-cache 400g --kv-disk-dir /mnt/nvme/kv
```

Check a folder first, without starting anything:

```bash
merlin kv-disk check /mnt/nvme/kv --size 400g --ranks 4          # preflight only
merlin kv-disk check /mnt/nvme/kv --size 400g --ranks 4 --probe  # plus a burst write and read test, 256 MiB
```

`./setup.sh` takes the same `--kv-disk-*` flags (they apply to that run and are not saved in the answers, and setup never asks
about them). It runs the same checks before it downloads anything.

Which models: the families that run `--kv-ram-cache` (Qwen4-35B-A3B and its abliterated lane, Flash-Next, the 27B, Ornith 1.5, Hy4 Flash, Inkling 2 Mini). Super VL has no
RAM cache for the disk cache to sit under, so `--kv-disk-cache` is refused there.

## Flags

Sizes are binary: `400g` = 400 GiB, `1t` = 1024 GiB, a plain `400` is GiB. A size is per server, split over its ranks like
`--kv-ram-cache`; the engine variable is per rank.

| `merlin serve` flag | Engine variable | Default | What it does |
|---|---|---|---|
| `--kv-disk-cache SIZE` | `MERLIN_KV_DISK_TIER_GIB` (GiB per rank) | off (`0`) | Turns the cache on. SIZE is the disk per server, rounded down to whole GiB per rank (at least 1 GiB per rank). Needs `--kv-ram-cache`. `0` = off. |
| `--kv-disk-dir PATH` | `MERLIN_KV_DISK_TIER_DIR` | none, required | An existing folder on a local drive (NVMe recommended). Relative paths are made absolute. |
| `--kv-disk-persist on\|off` | `MERLIN_KV_DISK_TIER__PERSIST` (`1`/`0`) | `on` | Keep the cache across restarts. `off` wipes it at boot and at a clean shutdown (for privacy: the files hold your prompts' KV). |
| `--kv-disk-mode rw\|ro` | `MERLIN_KV_DISK_TIER__MODE` | `rw` | `ro` serves what is on disk and never writes. |
| `--kv-disk-write-budget SIZE` | `MERLIN_KV_DISK_TIER__WRITE_GIB_PER_DAY` (GiB per day, total across all ranks) | `200g` per day | The most the cache writes in a day, summed over every rank. The flag value goes to the engine unchanged; it is not split per rank like the size. The day is the UTC day, and the count survives restarts (see [below](#write-budget-and-drive-wear)). Spills over budget are skipped (the unit stays in RAM only), not queued. Set it from your drive's TBW ([below](#write-budget-and-drive-wear)). |
| `--kv-disk-write-rate-max SIZE/s` | `MERLIN_KV_DISK_TIER__WRITE_RATE_MAX_GBPS` (GiB/s, per server) | auto (`0`) | A cap on the spill write rate, for example `350m/s`. Auto lets the engine measure the drive and back off when write latency climbs. |
| `--kv-disk-cache-prune` | `MERLIN_KV_DISK_TIER__PRUNE` | off | Deletes the other namespaces in the folder at boot (caches of other models or engine builds). Without it they are kept and the boot log warns with their size. |
| `--kv-disk-probe` | `MERLIN_KV_DISK_TIER__BOOT_PROBE` | off | Logs a short burst write and read probe (at most 1 GiB) of the folder at boot. Never runs a sustained phase. |
| `--kv-disk-assume-nvme` | launcher only (not exported) | off | The folder is NVMe although this host cannot show it (a container or VM that hides the device type): records that and drops the unknown-drive warning. The O_DIRECT check still runs. |

Notes:

- The flags win over an exported variable of the same name. A variable no flag names (for example the write budget) still applies.
- `--kv-disk-cache 0` turns the cache off and says so; the other `--kv-disk-*` flags with it are refused.
- A direct launch (no `merlin serve`) uses the variables. The launcher checks them as `merlin serve` checks the flags, and a disk
  variable without the RAM cache, or any disk knob set while `MERLIN_KV_DISK_TIER_GIB` is 0, is refused rather than ignored.
- The flags are runtime-only: they do not change the compile hash, so turning the cache on or off recompiles nothing.
- The engine also reads internal tuning variables (`MERLIN_KV_DISK_TIER__VERIFY`, `__SPILL_WINDOW_GIB`, `__READ_THREADS`,
  `__WRITE_THREADS`, `__FILL_TIMEOUT_S`, `__ALLOW_BUFFERED`, `__NS_SALT`, `__RESERVE_GIB`). They are for tests and diagnosis, are
  checked like the others and are not part of the supported surface.

## Choosing a KV disk

The cache is only as good as the drive under it. Reads are fast on every NVMe drive. What differs is how fast the drive can keep
writing after its fast cache fills.

**Recommended:** a TLC NVMe drive with its own DRAM cache (most "Pro" and "Plus"-class drives, and every enterprise drive),
or an SLC/enterprise drive. These sustain several GB/s of writes, so the cache fills as fast as the RAM tier evicts.

**Works, with limits:** DRAM-less drives (they borrow host RAM through the host memory buffer) and QLC drives. They write at full
speed only into a small fast cache (tens of GiB), then fall to a fraction of that. On the drive we measured (3.0.3.0 release bench), a DRAM-less SN3000,
bursts ran at 3.3 to 3.6 GB/s until about 20 to 30 GiB were written, then settled at about 0.35 GB/s. Reads stayed at about
4.7 to 5.1 GB/s. The cache still works on such a drive, and restores are still fast, but spills fall behind when RAM evicts
quickly. When the spill queue backs up, the engine keeps those units in RAM only; it never blocks the RAM tier or the GPU.

**Warned, and it adapts:** SATA SSDs and rotating disks. The cache starts with a warning, and the spill rate adapts to what the
drive can take (no fixed rate is set). On a SATA SSD restores are slower than NVMe but usually still beat recomputing a long
prompt; on a rotating disk a restore can be slower than recomputing, so measure before you rely on it. The same goes for a drive whose
type the host cannot read.

**Not accepted:** network filesystems, and memory filesystems (tmpfs, ramfs, overlay). They cannot work (latency and locking, no
O_DIRECT, or memory pretending to be a drive), so they are refused.

How to tell what you have:

- `merlin kv-disk check DIR` prints the drive model and, where the host allows it, whether it asks for a host memory buffer (a
  DRAM-less sign; `nvme-cli` needs read access to `/dev/nvmeN`). It also flags model names that look DRAM-less or QLC. A model
  name is a hint, never proof.
- `merlin serve` prints the same warning at start when the drive looks DRAM-less or QLC.
- `merlin kv-disk check DIR --probe` writes and reads up to 1 GiB with O_DIRECT and prints the burst rates and the first and last
  quarter write rates. A burst fits inside every drive's fast cache, so it says nothing about the sustained rate. Nothing here
  runs a sustained write test for you, to spare your drive.

With auto spill rate (the default) the engine measures the achieved write rate per window, raises the spill rate while per-row
write latency stays flat and backs off when it climbs (a cache cliff shows up as a latency step). You do not need to know the
number. `--kv-disk-write-rate-max` exists to hold a drive below what it could do, for example to share it with another job.

### Write budget and drive wear

Every spill is a write. `--kv-disk-write-budget` caps the cache's writes per day as one total across all ranks (default 200 GiB; `--kv-disk-write-budget 200g` on 4 ranks is 200 GiB a day in all, not 200 GiB each). Set it
from the drive's rated endurance (TBW) and how long you want it to last: a drive rated at 600 TBW lasts 5 years at about 300 GiB
of writes per day, so the default 200g leaves a margin; a 150 TBW consumer drive allows about 75 GiB per day over 5 years, so
`--kv-disk-write-budget 50g` is a careful setting. The log and the metrics show the budget left. Read the drive's own wear
counter (`nvme smart-log`, "percentage used") now and then: the budget limits what the cache writes, not what other programs do.

The budget is a per-UTC-day count, not a per-boot allowance: restarting the server does not hand out a fresh day. The bytes
written today are kept in `WRITE-BUDGET.json` in the `merlin-kv` folder of `--kv-disk-dir` (rewritten atomically about every five
seconds while spilling, so a crash can lose a few seconds of the count). At 00:00 UTC the count starts again from zero. If the
file is damaged, or missing while the folder already holds a cache, the boot log warns and counts today's budget as spent: spills
stop until 00:00 UTC (reads still work; delete the file to start the day from zero). The file is per folder, so a model or layout
change does not reset it. `--kv-disk-persist off` wipes the cached units but keeps this file (it holds no KV), so restarting with persist off does not
start the day from zero either. Each server (and each `--instances` folder) counts its own budget.

## What is refused

Everything below is checked before the server starts (by `merlin serve`, by `./setup.sh` before it downloads, and again by the
launcher), with the fix on the same line. A refusal there stops the start. The one case that does not stop the server is a
failure inside the engine at boot, described after the table.

| Refusal | Fix |
|---|---|
| `--kv-disk-cache` without `--kv-ram-cache` (or with it off) | add `--kv-ram-cache SIZE`; the disk cache sits under it |
| a `--kv-disk-*` flag without `--kv-disk-cache SIZE`, or a size without `--kv-disk-dir` | give both |
| a size under 1 GiB per rank | give at least one GiB per rank |
| Super VL (it has no RAM cache to sit under) | not available; drop the flags |
| the folder does not exist, is not a directory, or is not writable | create it on the NVMe drive first (`mkdir -p DIR`) or fix its owner |
| the folder is on tmpfs, ramfs or overlay | pick a folder on a real drive (ext4 or xfs) |
| the folder is on a network filesystem | pick a folder on a local drive (NVMe recommended) |
| free space under the cache plus a 10 GiB spare (a cache already in the folder counts toward its own space) | free space, a larger drive, or a smaller `--kv-disk-cache` |
| the folder does not take O_DIRECT (a 4 KiB aligned write and read back fails) | use a local ext4 or xfs folder |
| a `MERLIN_KV_DISK_TIER__FUSED*` or `__COMPACT*` variable (fused restore, compaction; 3.0.3.1) | unset it; a switch given as `0` passes |
| a bad value (`--kv-disk-mode` not `rw`/`ro`, a budget of 0, a rate without `/s`, a misspelt variable) | the message names the value |

**If the NVMe tier fails inside the engine, the server keeps running and the tier is OFF for the boot.**
The checks above run before the engine starts. The engine then reads the folder itself and can still refuse: a corrupt manifest,
a rank that cannot open its rows, a namespace or format it will not read. When that
happens the engine logs an ERROR (`KV disk tier: namespace=... refused(<reason>) -- the NVMe tier is OFF for this boot; the
host-RAM tier serves alone`), turns the NVMe tier off for that boot and keeps serving from the RAM cache.
Output is never affected, but you asked for a disk cache and are not getting one, so after any start with `--kv-disk-cache` look
for that ERROR line (and for `refused(<reason>)` on the `KV disk tier:` boot line).

Warnings (the server starts): SATA or other non-NVMe SSD; a rotating disk; a drive type the host cannot read (some containers and VMs
hide `/sys` block devices; `--kv-disk-assume-nvme` records that the folder is NVMe); a filesystem other than ext4, xfs, btrfs, f2fs or
zfs; a disk cache smaller than the RAM cache (it adds little); a drive that looks DRAM-less or QLC.

The O_DIRECT check does not need mlock: it uses an ordinary page-aligned buffer, so it works with the default `ulimit -l`. (The RAM
cache itself still needs memlock; see [Host-RAM KV cache](../../models/flash-next/docs/reference.md#host-ram-kv-cache).)
`--dry-run` skips the one check that writes (a 4 KiB probe file in the folder) and says so.

## Fused restore and compaction (3.0.3.1; not available in 3.0.3.0)

Two further parts of the cache have their own switches. In 3.0.3.0 the launcher (`merlin serve`, `./setup.sh`) and the engine refuse
them, and their tuning variables, with one message; only a switch given as `0` (off) passes. They arrive in 3.0.3.1, as environment
variables with no `merlin serve` flag, read strictly, needing `MERLIN_KV_DISK_TIER_GIB` above 0, runtime-only (no recompile). This is
what they will do.

| Engine variable | Default | What it does |
|---|---|---|
| `MERLIN_KV_DISK_TIER__FUSED` | off | Fused restore: the disk read of the head-of-queue request overlaps the upload to the GPU instead of finishing first. `__FUSED_CHUNK_ROWS` (2), `__FUSED_WINDOW` (4) and `__FUSED_MIN_ROWS` (4) tune it. Fills it cannot fuse use the normal path and are counted on the `KV disk tier: fused` line. |
| `MERLIN_KV_DISK_TIER__COMPACT` | off | Stores the recurrent (GDN) state rows without their padding, so a row takes less disk and less write. `__COMPACT_AUDIT` first checks that the padding is empty, `__COMPACT_STRICT` refuses to compact a row where it is not. Rows written without it are still read with it on. Needs a recurrent layer: it refuses at boot otherwise. |

## Safety and persistence

- A cache is tied to a **namespace**: the model files, the quantisation, the KV scales, the drafter, the engine build, the KV
  layout, the parallel layout and the hash seed. Change any of them and the engine starts a new namespace in the same folder; an
  old one is never read. A row that fails its checksum is dropped and the request recomputes, so a wrong row is never used.
- Files hold the KV of your prompts, so they are written mode 0600 in 0700 folders. Use `--kv-disk-persist off` if the cache must
  not outlive the server.
- Kill the server at any point: rows are written to a temporary name and renamed, and the next boot drops anything half-written.
- The cache never changes output: a unit that cannot be restored is recomputed.

## Metrics

The census line is logged every 60 seconds while the counters move:

```
KV disk tier: ns=<ns16> state=<state> used=<GiB>/<cap> GiB units=<n> rows=<n> spills ok=<> late=<> skip_budget=<> fail=<> kept_queue=<> kept_rate=<> fills ok=<> verify_fail=<> timeout=<> restored_units=<> restored_tokens=<> evicted_to_disk=<> bytes_w=<> bytes_r=<> budget_left=<GiB> fill_ms p50/p95=<>/<> read_GBps p50=<> spill_rate=<GB/s> queue=<B> limiter=<state> cliffs=<n>
```

`spill_rate`, `queue` (bytes waiting to spill), `limiter` and `cliffs` (write-latency steps, an SLC cache cliff) show how the drive
is coping; `kept_queue` and `kept_rate` count units kept in RAM only because the spill queue or the rate limiter said no, and
`evicted_to_disk` counts units the RAM cache evicted that still have a copy on disk. The boot line reports `accepted` or `new`
for the namespace, or `refused(<reason>)` when the NVMe cache is off for that boot and the RAM cache serves alone.

Prometheus, on the server's `/metrics` (registered only with the cache on):

| Name | Type | Meaning |
|---|---|---|
| `vllm:merlin_kv_disk_used_bytes` | gauge | bytes on disk (largest rank) |
| `vllm:merlin_kv_disk_units` | gauge | restore units on disk |
| `vllm:merlin_kv_disk_bytes_written_total` | counter | bytes written |
| `vllm:merlin_kv_disk_bytes_read_total` | counter | bytes read |
| `vllm:merlin_kv_disk_spills_total{outcome}` | counter | `ok`, `late`, `skip_budget`, `fail` |
| `vllm:merlin_kv_disk_fills_total{outcome}` | counter | `ok`, `verify_fail`, `fail`, `timeout` |
| `vllm:merlin_kv_disk_restored_tokens_total` | counter | tokens restored from disk |
| `vllm:merlin_kv_disk_fill_seconds{quantile}` | gauge | time to fill one unit, p50 and p95 |
| `vllm:merlin_kv_disk_write_budget_remaining_bytes` | gauge | budget left today |
| `vllm:merlin_kv_disk_spill_rate_bytes_per_second` | gauge | current spill write rate |
| `vllm:merlin_kv_disk_spill_queue_depth` | gauge | units being spilled now |
| `vllm:merlin_kv_disk_units_kept_in_ram_total` | counter | units kept in RAM because the spill window was full or the rate limit said no (`kept_queue` plus `kept_rate`) |
| `vllm:merlin_kv_disk_write_latency_step` | gauge | 1 while the rate limiter sees a write-latency step |
| `vllm:merlin_kv_disk_info{dir,ns,capacity_bytes,mode,write_budget_gib_per_day}` | gauge | configuration, value 1 |

Disk-restored tokens still arrive as `external_kv_transfer` in `vllm:prompt_tokens_by_source`; subtract the
`restored_tokens_total` delta to separate disk from RAM returns.
