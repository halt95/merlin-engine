# Hy4 Flash on 4 or 8 RTX 3090 (and 48 GB Ada)

Hy4 Flash is Tencent's mixture-of-experts model: 220B parameters in total (64B of them Engram n-gram embeddings) with 12B
active per token, a 42-layer backbone with sparse (IndexPool) and sliding-window attention, and a built-in DFly2 drafter.
Merlin serves a W4A16 build of it (text only, vision off) behind one OpenAI-compatible endpoint, with FP8 `fp8_ds_mla`
KV cache, DFly2 speculative decoding, expert parallelism and its Engram tables in pinned host RAM.

> **Status: testing** on four RTX 3090s (`hy4flash-quad-3090`, reference host; kernel parity qualification pending) and
> eight RTX 3090s (`hy4flash-octo-3090`, community bench card on `7 x RTX 3090 + 1 x RTX 3090 Ti`: boot, `5/5` text smoke,
> `3 x 262K` concurrent residency, `1M` needle, and `kl_ppl_gate` passed). The four- and eight-card 48 GB Ada rows
> and named diagnostic/no-P2P/16-seat variants remain untested ⚫, and their KV pools are estimates. `merlin serve hy4flash`,
> `merlin doctor --model hy4flash`, `merlin verify` and `merlin pull hy4flash` take the lane by name, like the other checkpoints
> (see [Serve it](#serve-it)).

Checkpoint: [halt95/Hy4-flash-W4A16-Merlin](https://huggingface.co/halt95/Hy4-flash-W4A16-Merlin), made from
[tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash).

## Run it

```bash
./setup.sh --model hy4flash                 # checks the host, downloads and verifies the pack, picks the row, starts the server
./setup.sh --model hy4flash --engram bf16   # the BF16 Engram pack instead of FP8 (untested on hardware)
```

Setup picks the row from the cards it finds: four RTX 3090 with P2P take `hy4flash-quad-3090`, eight with P2P take
`hy4flash-octo-3090`, and four or eight 48 GB Ada cards take the `-48g` rows below; one or two cards are refused (the model
needs four). Its own flags are `--engram fp8|bf16`, `--models-dir`, `--host`, `--api-key`, `--port`, `--kv-ram-cache` and
`--yes`; the layout is the row's, so `--tp`, `--instances`, `--spec`, `--ple` and `--context` are refused (`merlin serve` takes `--instances`, see below). The server
answers as `hy4flash` on port 8000 (the first boot compiles kernels; the boots of the bench card took 401 to 497 s). By hand, the same row starts with
`venv/bin/python tools/merlin/launch.py --profile hy4flash-quad-3090 -- ~/models/hy4flash`.

## Serve it

Once the pack is in a folder (`./setup.sh` or `merlin pull hy4flash` put it there), `merlin serve` runs the same launcher and
the same rows as setup:

```bash
venv/bin/merlin pull hy4flash --models-dir ~/models/hy4flash         # download and verify only (--engram bf16 for the BF16 pack)
venv/bin/merlin verify ~/models/hy4flash                              # re-hash every file against the pack's checksum list
venv/bin/merlin doctor --model hy4flash                               # the host checks for the row these cards take
venv/bin/merlin serve hy4flash ~/models/hy4flash                      # or just: merlin serve ~/models/hy4flash
```

- **Detection.** A folder whose `config.json` is `hy_v4_flash` (`HYV4FlashForConditionalGeneration`) is named `hy4flash`.
  The default row follows the cards, as in setup: four 3090s with P2P `hy4flash-quad-3090`, eight `hy4flash-octo-3090`, four or
  eight 48 GB sm_89 cards the `-48g` rows. `--profile ID` names any row, including the DIAG, 1M, no-P2P and 16-seat ones (they are
  never picked on their own). One to three cards are refused with the rows' card counts. The BF16 pack needs `ENGRAM=bf16` (the launcher
  checks it against the checkpoint's table dtype).
- **Verify.** The pack's checksum list is [`checkpoint.sha256`](checkpoint.sha256) (FP8 Engram pack, Hugging Face revision
  `45a685b1`) or [`checkpoint-bf16.sha256`](checkpoint-bf16.sha256) (BF16 pack, branch `engram-bf16`, revision `fb3973c7`):
  157 files each, every one at the sha256 the hub states for that revision, the model card and `.gitattributes` left out. `merlin
  verify DIR` hashes all of them against the list for the pack whose `config.json` the folder holds (`--engram fp8|bf16` names
  one) and writes the same `.merlin-verified.json` stamp `merlin pull` and setup write. `merlin pull hy4flash` is the verified
  download of setup, without the engine install or the host checks (`--dry-run` shows the pinned revision and the disk it needs).
- **Doctor.** `merlin doctor --model hy4flash` fails a host whose RAM is below the pack's need (140 GiB available with the FP8
  tables, 198 GiB with BF16; the processes alone with `PLE_STORE=disk`), warns on a memlock limit below the pinned tables, and on a live
  host checks MemAvailable, not just MemTotal. Both `hy4flash-quad-3090` (reference host) and `hy4flash-octo-3090`
  (community bench card) are testing; the remaining named diagnostic/no-P2P/16-seat and 48 GB Ada rows are untested.
- **`--instances N`.** Each server pins its own Engram tables, so N servers need N times the single-server RAM (2 x 140 GiB with
  the FP8 pack) and N disjoint sets of four cards. The 3090 rows need P2P between the cards of each set; the 48 GB Ada rows
  take `p2p: any` and need none. That holds on eight 3090s (`merlin serve hy4flash --instances 2`:
  two `hy4flash-quad-3090` servers on GPUs 0-3 and 4-7, ports 8000 and 8001) or eight 48 GB cards, and on nothing smaller: four
  cards hold one server, and the eight-card row is one server, so `--instances 2` there is refused with the reason (cards, P2P
  on the 3090s, or the host RAM). Two instances are not benched; the serve smoke with two instances has not been run.
- **`--swarm` (experimental).** Accepted on `hy4flash-quad-3090` only (16 seats tested, 24 untested: 16 seats instead of 8, `--swarm` or `SWARM=1`,
  with the KV host cache at 3 GiB per rank and the CUDA-graph capture list capped at 64). The 16-seat arm of the qualification run passed (floor 540 MiB against the 524 MiB bar, `repo_fix` x16 93.8 tok/s, `tool_loop` x16 83.5 tok/s, token comparison 3/3, no eager decode
  batches); the 24-seat arm failed with a 506 MiB floor and an admission stall. The fix for that stall (the host-tier write-back
  re-copying the same blocks and holding admission back) is in this release; 16 seats are proven, and 24 seats have not been run since
  the fix, so 24 stays untested and the cap is 16. Every other row refuses it: the TP4, octo and no-P2P rows carry a provisional cap, and the
  16-seat, 1M and 48 GB rows carry none.
- **Not available.** `--ple int6` and `--spec`: the lane has no PLE table and its drafter is DFly2. `--ple-store disk` maps the Engram
  tables from the pack instead of pinning them.

## Four RTX 3090 without P2P

Setup refuses such a host (`hy4flash-quad-3090` is P2P-on only, and setup refuses before it downloads anything). The untested,
named row `hy4flash-quad-3090-nop2p` is the quad row on NCCL (`NCCL_P2P_DISABLE=1`) without the three CUDA IPC words
(`MERLIN_LATENT_IPC`, `MERLIN_HY4_DCP_IPC`, `MERLIN_HY4_DCP_IPC_INDEXER`); the launcher drops any of them you export, with a note. It is
named-only: `merlin serve`, `merlin doctor` and setup never pick it, with or without `GPUS`, and `P2P=on` on it is refused
(`merlin serve` and `merlin doctor --p2p on` both stop). On a host without P2P, a no-`--profile` run says so and names the row.
Get the pack and start it by name:

```bash
venv/bin/merlin pull hy4flash --models-dir ~/models/hy4flash      # the verified pack (FP8 Engram tables, about 142 GiB)
venv/bin/merlin doctor --model hy4flash --profile hy4flash-quad-3090-nop2p
venv/bin/merlin serve hy4flash ~/models/hy4flash --profile hy4flash-quad-3090-nop2p
```

The 8-seat pin, fit and pool are the P2P row's (609,398 tokens measured with P2P on); there is no P2P-off reading yet. `--swarm`
is refused on it (its host-tier cap is provisional), unlike the P2P quad row, which accepts it.

Host needs: about 142 GiB of disk for the FP8 Engram pack (about 200 GiB with the BF16 one); host RAM with the FP8 tables is
60 GiB pinned and 140 GiB available before the start (BF16: 118 GiB pinned, 198 GiB available). Setup sizes the RAM, locked
memory and disk checks for the pack you chose and prints each failure with its fix before anything is downloaded.

## Rows

| Profile | Hardware and layout | Status | 262K sessions |
|---|---|---|---|
| `hy4flash-quad-3090` | 4 x RTX 3090 24 GB with P2P, TP2 x PP2 + EP, DCP2, fp8_ds_mla KV (609,398-token pool measured) | 🟡 testing | 2 |
| `hy4flash-octo-3090` | 8 x RTX 3090 24 GB with P2P, TP4 x PP2 + EP, DCP2, fp8_ds_mla KV (3,147,661-token pool measured) | 🟡 testing | 10 |
| `hy4flash-4x48g-tp2pp2-sm89` | 4 x 48 GB sm_89 (RTX 6000 Ada, L40S, RTX 4090 48 GB), TP2 x PP2 + EP, DCP2, 1M context | ⚫ untested | ~25 |
| `hy4flash-8x48g-tp4pp2-sm89` | 8 x 48 GB sm_89, TP4 x PP2 + EP, DCP2, 1M context | ⚫ untested | ~39 |
| `hy4flash-quad-3090-tp4` | Diagnostic, named only: 4 x RTX 3090 24 GB, TP4 (no PP) + EP4, DCP4; no pool figure | ⚫ untested | – |
| `hy4flash-quad-3090-1m` | 1M opt-in, named only (`launch.py --profile hy4flash-quad-3090-1m`): 4 x RTX 3090 24 GB, TP2 x PP2 + EP, DCP2, two-pool IndexPool, cold experts on both stages; one 1M session (pool estimate) | ⚫ untested | ~3 |
| `hy4flash-quad-3090-nop2p` | Named only (`launch.py --profile hy4flash-quad-3090-nop2p`): 4 x RTX 3090 24 GB without P2P, the quad row with NCCL and without the three CUDA IPC words; the quad row's pin and fit, takes the quad row's long-prefill workspace, no P2P-off reading | ⚫ untested | 2 |
| `hy4flash-quad-3090-seats16` | 16 seats, named only (`launch.py --profile hy4flash-quad-3090-seats16`): 4 x RTX 3090 24 GB with P2P, CUDA-graph ladder to 64, KV pin lowered to 1.4e9 B for the extra graphs (engine replay: 533,211-token pool, 3 x 131K); takes the quad row's long-prefill workspace; no KV RAM cache cap | ⚫ untested | 2 |

The profiles are in [`tools/merlin/profiles/hy4flash.json`](../../tools/merlin/profiles/hy4flash.json). The four-card row
turns on sixteen decode switches by default in 3.0.2.3 (`NAME=0` turns one off; the list is in the
[CHANGELOG](../../docs/CHANGELOG.md#highlights-1)).

The 262K-session column is the number of 262K requests that fit in the pool. For the eight-card row it is measured at `10` (`8,200,000,000 B // 251,904 = 32,552` blocks, `3,147,661` tokens = `3.00x 1M` or `17 x 128K`): every request holds `648` sliding-window blocks whatever its length, so a 262K request takes `3,164` blocks and a 1M request takes `10,844` blocks. The four- and eight-card 48 GB Ada counts remain estimates.

## Measured (3.0.2.4, `hy4flash-quad-3090`)

From the [3.0.2.4 bench card](../../benchmarks/2026-12-04/Hy4-Flash-BENCH-CARD.md): one session of three boots of the
quad row on 4 x RTX 3090 (previous row, new row, previous row again), one stream and eight agents, thinking on at the served
effort `high`, DFly2 K=3. The row's sparse MLA decode clamp, RoPE cache, fused residual and shared-expert paths and
long-prefill workspace were measured together against the previous row: the tokens are bitwise identical on three prompts and
the 524 MiB floor holds (lowest room 708 MiB).

| figure (3.0.2.4 card driver) | previous row | 3.0.2.4 row | change |
|---|---|---|---|
| one stream, 3,840-token prompt, tok/s | 97.74 | 99.94 | +2.3 % |
| 8 agents, 1,024-token prompts, total tok/s | 182.67 | 225.79 | +23.9 % |
| time to first token, 4,096-token prompt, s | 2.414 | 1.916 | 20.4 % faster |
| time to first token, 32,768-token prompt, s | 16.944 | 14.510 | 14.3 % faster |

The pool is the same 609,398 tokens (2.32 times 262K), and draft acceptance did not change (2.65 against 2.66 tokens per step at 4K).
These figures come from the 3.0.2.4 card's own driver and are not comparable with the 3.0.2.3 figures carried below. The single-push
DCP-IPC combine (no knob) is on in every row that sets `MERLIN_HY4_DCP_IPC=1`, the quad row included (it was on in both arms). Its own speed A/B against the old combine read a loss (decode time per token at 4K up 5.8 %, draft acceptance down 8.3 %, one run); it ships on because its quality gate passed and the figures above were measured with it on. The quad row also computes the RoPE cos/sin on the fly (`MERLIN_HY4_ROPE_ON_THE_FLY=1`; 72-82 MiB per card freed, bitwise the same tokens). The long-prefill workspace needs `MERLIN_HY4_INDEXER_SELECT=1` and no dual-batch overlap (`--enable-dbo`,
`--ubatch-size` above 1); the launcher drops it with a note when either is off.

**Carried from the 3.0.2.3 card, not re-measured on 3.0.2.4** ([3.0.2.3 bench card](../../benchmarks/2026-11-27/Hy4-Flash-BENCH-CARD.md)):
decode 112 / 103 / 109 tok/s at 4K / 130K / 262K, cold prefill 1,478 tok/s at 262K (177.1 s to the first token),
254 tok/s for 8 agents of 16K, GSM8K-200 197 with thinking off, the sessions and needle panel. The 3.0.2.4 card
has the method, the coverage table and what was not run.

## Measured (3.0.2.4, `hy4flash-octo-3090`)

From the [community octo bench card](benchmarks/2026-12-06-octo-3090/BENCH-CARD.md): measured on `7 x RTX 3090 + 1 x RTX 3090 Ti` (`225 W` cap, single-socket EPYC 7532 PCIe Gen4 x8 P2P=on, `8.20 GB` KV pin = `32,552` blocks / `3,147,661` tokens = `3.00x 1M`, `237 s` boot, `0` runtime Triton loads):

- **Quiet speed (`2026-12-05`):** single-stream `c=1` decode `117.4 / 126.3 / 101.1 tok/s` (`no_think`) and `155.3 / 163.5 tok/s` (`high`) at `4K / 32K / 131K` (`18.56–20.02 ms/step`); cold prefill `2,235 / 4,071 / 4,146 / 3,686 tok/s` at `4K / 32K / 100K / 262K`; concurrent `c=4` `359.1` overlap / `345.9` agg `tok/s` (`27.05 ms` gap) and `c=8` `564.5` overlap / `516.6` agg `tok/s` (`35.08 ms` gap; `c=8` `high` `539.9 / 527.9`); `kl_ppl_gate` PASS (`+0.00157%` overall dPPL, `0` high-confidence flips across 4-way empirical controls).
- **Live co-tenant acceptance gates (`2026-12-06`, alongside `4–8` live client requests):** `5/5` text/thinking/tool/streaming smoke PASS, `3 x 262K` simultaneous KV residency PASS (`3/3`, `99.64%` cached re-send, `0` preemptions), true `1,046,011`-token `1M` needle PASS (`0` preemptions), `min_free = 1,545 MiB` quiet / `1,537 MiB` live (`>= 524 MiB` floor).
- **Phase 5 kernel & collective update (`2026-12-07`, [phase5 bench card](benchmarks/2026-12-07-octo-3090-phase5/BENCH-CARD.md)):** adds `MERLIN_HY4_TARGET_ARGMAX=1`, hybrid `MERLIN_HY4_PREFILL_ATTN=1`, skip-OOB paged MQA, `H=8` / `M=24,32` `hy4_bf16_gemm`, and high-occupancy balanced non-pow2 sparse/SWA decode (preserving pow2 split bounds) alongside host FlashInfer PCIe IPC cache retuning: cold prefill reaches `2,538–2,726 / 4,387–4,416 / 4,424–4,467 / 3,957 tok/s` (`4K / 32K / 100K / 262K`), `c=1` decode `18.18–19.54 ms/step`, `c=4` `408.9 ov / 401.6 agg tok/s` (`25.75 ms`), `c=8` `662.4 ov / 625.0 agg tok/s` (`31.32 ms`), `512K / 768K / 1M` needles ALL PASS, `kl_ppl_gate` PASS (`7/7` `moe-nonbitwise`, `dPPL +0.00323%`, `0` flips), and `0` `WARNING` runtime Triton loads (with PR `#34` `logprobs=0` warmup).

## Using it

- Thinking: the served default effort is `high`. The template takes only `high` and `no_think`; send
  `"chat_template_kwargs": {"reasoning_effort": "no_think"}` to turn thinking off for a request.
- Text only: the lane serves no images.
- Context: 262,144 tokens on the four-card 3090 row; 1,048,576 tokens on the eight-card 3090 row (measured, `testing`, `3.00x 1M` pool) and both 48 GB Ada rows (untested).
- Known limits and the measured costs are under [Known limits](../../docs/CHANGELOG.md#known-limits) in the CHANGELOG.

## Licence

The model is under the **Tencent Hy License, Version 1.0**, which is derived from Apache-2.0 and adds commercial terms for
large Model-as-a-Service businesses (Section 10: a separate licence from Tencent above US$50 million of annual gross revenue
or 100 million monthly active users; internal use is outside it). It applies to the checkpoint above as a derivative work. The
licence text and a notice are in [`licenses/`](licenses/); read the licence before you offer the model to others. The
engine is Apache-2.0 (see the root [LICENSE](../../LICENSE)).
