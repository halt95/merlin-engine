# Changelog

## Merlin 3.0.3.0

The engine-side subset; the full list is in the [main changelog](../CHANGELOG.md#merlin-3030). vLLM 0.35.0 (FlashInfer 0.7.6.post1); the native files are rebuilt for it.

The wheel is `vllm-0.35.0+merlin3.0.3.0.89ebf9e7a9-cp313-cp313-linux_x86_64.whl` (135,851,538 bytes, sha256 `1ba953948d3ac92460f5836473671d30963368f1115e40595bf5db520213d006`); release tag `merlin-v3.0.3.0`.

- Rebase onto vLLM 0.35.0: the fork's release line and its pending changes are merged in one pass; the vLLM V1 runner is gone upstream, so its fork hooks live on Model Runner V2.
- KV pool figures re-derived: the registry's engine replay (`tests/merlin_cpu/test_registry_fit_engine_replay.py`) takes the production hybrid page alignment, the DFlash2 drafter's geometry and each Mamba group's prefill checkpoint block, and reproduces every measured pool exactly (Flash-Next quad 886,980). Flash-Next pools run about 4 % lower; the Flash-Next DFlash2 pin holds 495,480 tokens (1 x 262K), not 815,203. `serve.dflash2` carries its own block geometry. Qwen4-35B-A3B KV pins are whole numbers of KV blocks at the 24-seat caps, each read at boot with the image free-memory floor at or above 524 MiB and reproduced exactly by the replay; bytes, blocks and pools per row are in the [main changelog](../CHANGELOG.md#qwen4-35b-a3b-kv-pins-in-3030). 3.0.2.5 read 4,893,354 tokens on the quad (8 seats) and 1,596,516 on the 2x (10 seats). The registry accepts a swarm pin equal to the DFlash2 pin, and the Hy4 pin check accepts a whole KV block multiple.
- Qwen4 long-context prefill: the QSA indexer is split across the tensor-parallel ranks at 65,536 tokens and above (`MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT`, on): 1M-token time to first token 149.5 s on 2x and 79.8 s on quad (the 3.0.3.0 bench card), tokens identical.
- Release bench ([figures](../CHANGELOG.md#3030-release-bench)): Qwen4 default rotated pack, DFlash2, 4 x RTX 3090 284.2 tok/s one stream and 1,192.4 at 8 streams (4K), 2 x 271.3 and 1,060.4; Flash-Next quad 170.7 and 493.8; Hy4 Flash step 24.33 ms against 24.38 with identical tokens; Qwen3.8-27B on 2 x one stream -1.9 % pooled (acceptance -1.1 %, step +0.15 ms), 8 streams -0.2 %.
- Plain chat without tools: tool-call markup stays literal text on the Qwen and Flash-Next lanes; the Inkling lane parses it. `stop_token_ids`: at most 128 per request. Inkling 2 Mini: the loop's post-load step runs.
- NVMe KV cache, experimental, off by default (`--kv-disk-cache` and the `--kv-disk-*` flags; [guide](kv-disk-cache.md)): a third KV level on local NVMe under the RAM cache with a checksummed O_DIRECT row store, paced spill, restore, restart persistence and `vllm:merlin_kv_disk_*` metrics. Fused restore and recurrent-state compaction arrive in 3.0.3.1; the launcher and `check_at_boot` refuse their variables. A tier failure logs an ERROR, turns the tier off for the boot and serves from the RAM cache.
- Qwen4-35B-A3B serves DFlash2 on every row (4,096-token chunk, 24 requests by default on the tested 2x and quad P2P rows, 32 on the quad no-P2P PP4 row and under `--swarm`; 4,096-token chunk under DFlash2, 1,024 under MTP). Flash-Next `fn-quad-3090`: `--spec dflash2 --swarm` is an opt-in (pin 3,628,072,960 B, 173 blocks, 495,480 tokens, KV RAM cache 12 GiB per rank; GitHub #51 by brandon-nuttall).
- Switches: on by default (an exported value wins; `=0` turns each off; [flags table](../CHANGELOG.md#3030-new-flags-and-environment-variables)): `MERLIN_SCRIPT_GUARD=latin` on every serve row (set by the launchers; the engine default stays off; -0.2 % at one stream and -0.8 % at eight on Qwen4 2x), `MERLIN_SPEC_JIT_NOSPEC` (GitHub #26), `MERLIN_SM86_SKINNY_GEMM`, `MERLIN_QWEN4_PLE_GPU_READY`, `MERLIN_QWEN4_HC_PREFILL_FUSED`, `MERLIN_QWEN4_QSA_V_HEADROOM`, and on the Qwen4 2x, quad and TP4 DFlash2 rows `MERLIN_FA2_TRITON_SPLITKV` and `MERLIN_DFLASH_SM86_LINEAR`. Opt-in: `MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK`, `MERLIN_HY4_OCC_KERNELS`, `MERLIN_QWEN4_PLE_CONV_NOSPEC`, `MERLIN_CAUSAL_CONV1D_NOSPEC`, `MERLIN_PCIE_IPC_TUNE_BUS_IDS`, `MERLIN_QWEN35_EAGER`.
- Upstream vLLM ports (Apache-2.0, attribution in each commit): #72920 (fixes #72894), #73831, #72877, #72524.
- Fixes: Qwen4 DFlash2 on PP4 rows boots again; the AOT Inductor cache is keyed per device index and a GDN Dynamo trace no longer reads the aux Stream (Flash-Next quad warm boots); the four-card draft head keeps the split ladder on vLLM 0.35; cold-expert offload skips speculative drafters (GitHub #58, alan-hatch); `P2P=on|off` reaches profile selection with `--profile`.
- A refused configuration exits 78 (EX_CONFIG) from `merlin serve` and `tools/merlin/launch.py`, so `RestartPreventExitStatus=78` stops a systemd restart loop (GitHub #58, alan-hatch); transient failures keep exit 1, 2 and 3. Unit example: [Running under systemd](ENGINE-README.md#running-under-systemd).

## Merlin 3.0.2.5

The engine-side subset; the full list is in the [main changelog](../CHANGELOG.md#merlin-3025). vLLM 0.33.0; no native files change.

The wheel is `vllm-0.33.0+merlin3.0.2.5.ed77c70e36-cp313-cp313-linux_x86_64.whl` (231,651,532 bytes, sha256 `d01f47b5d9294e7e52e00780a947f2be56a6e60013729a66a793935eae647b67`); release tag `merlin-v3.0.2.5`.

- Qwen4-35B-A3B: RadixArk's DFlash2 drafter (K=7) is the default on every Qwen4 profile: the 2x and quad RTX 3090 rows are tested, the other rows carry an untested geometry sized from them (their notes and the hardware matrix say so), with a 4,096-token prefill chunk throughout; `--spec mtp` restores MTP.
- Suffix + DFlash2 hybrid drafter (`MERLIN_QWEN4_SUFFIX_DRAFT`, on; `MERLIN_QWEN4_SUFFIX_WIDE`, off).
- Adaptive DFlash2 verify width (`MERLIN_QWEN4_DFLASH_ADAPTIVE_W`, opt-in; refused above a 2,048 chunk).
- Qwen4 QSA kernels on: `MERLIN_QWEN4_QSA_SPARSE_PREFILL`, `MERLIN_QWEN4_SM86_QSA_DECODE`, `MERLIN_QWEN4_QSA_PAD_ZERO`.
- Exact sampled-verify mask (`MERLIN_SAMPLED_VERIFY_EXACT_MASK`): engine default off, on for the two Qwen4 DFlash2 rows.
- Qwen4 quad 3090 TP4 rows (opt-in; the quad default stays TP2 x PP2): `fn-qwen4-35b-quad-3090-tp4` carries the exact sampled-verify mask; reference-host run, DFlash2 (2026-12-11 reference-host run): one stream at 4K +21.7 %, at 32K +7.0 %, eight streams at 4K -0.6 %, GSM8K equal, pool 2,561,020 against 4,838,984 tokens, 262K fits.
- Qwen4 PLE request path (`MERLIN_QWEN4_PLE_GPU_READY`): engine default off, on for the Qwen4 2x and quad 3090 rows (the launcher row sets it; `=0` turns it off).
- Qwen4 HC prefill fusion (`MERLIN_QWEN4_HC_PREFILL_FUSED`): engine default off, on for the Qwen4 2x and quad 3090 rows (the launcher row sets it; `=0` turns it off). sm8x prefill, probe-gated bit-identical; time to first token -2 % at 32K to 262K on the 2x row.
- Qwen4 tool calls: a literal `</function><function=...>` inside an argument no longer splits the call; credit vllm#73349/#73109 (the parser ends a call only on control tokens).
- Flash-Next/Qwen3.8 tool calls: a literal `</function><function=...>` inside an argument stays argument text (unless followed by `<parameter=`); adjacent-call recovery is kept.
- DFlash2 keeps its prefix cache (`MERLIN_DFLASH_NO_BLOCK_DROP`, on) and captures graphs for seats x (K + 1).
- DFlash drafts near the context limit no longer overwrite earlier draft KV (vLLM #71874).
- Qwen4 decode-step kernels no longer reach the Flash-Next `qwen4_exp` family.
- Hy4 Flash sparse decode and prefill (`MERLIN_HY4_SPARSE_DECODE`, `MERLIN_HY4_SPARSE_PREFILL`; GitHub #21): on for `hy4flash-quad-3090`, output changes.
- `--ple-store disk` keeps the BF16 PLE table resident (`MERLIN_PLE_KEEP`); Hy4 Flash boots again under it.
- Marlin INT4 MoE scales permute by the GEMM K, fixing the opt-in Qwen4 TP4 rows.
- Idle and closed streaming-input sessions release their KV and seat (`MERLIN_STREAMING_IDLE_EVICT`, `MERLIN_STREAMING_CLOSE_RELEASE`).
- The KV host-tier lock refuses an unconstrained container without `MERLIN_KV_HOST_TIER_LOCK_PATH`.

## Merlin 3.0.2.4

The engine-side subset; the full 3.0.2.4 list is in the [main changelog](../CHANGELOG.md#merlin-3024).
The engine stays on vLLM 0.33.0. Two native files changed (`csrc/merlin/topk/topk.cu` and `csrc/cpu/spec_decode_utils.cpp`, plus a `setup.py` package_data line), so the 3.0.2.3 wheel cannot be used with this release.

The wheel is `vllm-0.33.0+merlin3.0.2.4.a322f0ac20-cp313-cp313-linux_x86_64.whl` (231,564,610 bytes, sha256
`e33c7366d9725531d4e34c17923281b89eb9642a5d04c76d6413412bf50416b6`); release tag `merlin-v3.0.2.4`.

- **Qwen4-35B-A3B:** the official Qwen 4 names (`qwen4`, `qwen4_moe`) load on the Flash-Next family: config classes, `qwen4_exp` registry
  entries, qwen4 reasoning and tool parsers, a Qwen 4 chat template for checkpoints that ship none, a dense Qwen4Exp FFN path
  (`VLLM_QWEN4EXP_DENSE_FFN`), the FP8 or BF16 n-gram (PLE) table (`PLE_TABLE=bf16`), the checkpoint's own FP8 KV scales, and a launcher
  refusal of tensor parallel above 2. 60 rows `fn-qwen4-35b-*`; the four- and two-RTX-3090 rows are tested. DFlash2 is an opt-in on the two tested Qwen4 rows (`--spec dflash2`, +26.7 % decode on two RTX 3090 in one run), and `--swarm` is accepted on the two four-card 3090 rows (tested (one run on 4 x RTX 3090: 24 seats for 12 rounds plus a concurrent 1M-token session, 1,724 requests, 0 failures, GPU memory floor at least 1.3 GiB) on the P2P row, untested ⚫ (expected to work; the same swarm settings passed on the P2P quad row) on the no-P2P row).
- **Top-k base alignment (native):** the persistent top-k vector-width choice on views with shifted bases is fixed; the dead
  `MERLIN_FULL_K`, `MERLIN_TIE_DET` and `MERLIN_TIE_RECENT` exports are gone; a soft host budget applies to prompt scores.
- **Eagle prepare kernel (native, upstream vLLM PR 60898 ported):** `token_indices_to_sample` is clamped to the request's first query row
  (CPU path and Triton); defensive, no served-path change on Flash-Next or the 27B.
- **Hy4 Flash:** RoPE cos/sin computed on the fly on the quad and octo rows (bitwise the same tokens, 72-82 MiB per card freed); sparse MLA
  decode clamp under DCP, a RoPE cache, fused residual and shared-expert paths and the long-prefill workspace on the quad row; a single-push,
  double-buffered DCP-IPC combine (A5, no knob; on in every row with `MERLIN_HY4_DCP_IPC=1`); the KV host-tier admission fix (16 seats proven on the quad row, 24 untested).
- **Inkling 2 Mini:** the host KV tier keeps `sconv_tail` and the ring block tables on (the 262K pool stays 1,052,074 tokens), the draft RoPE
  rows are computed per step, the two multi-card rows serve the native 1,048,576-token context by default, and the one-card row pins 3,719,036,928 B of KV (164,666 tokens).

## Merlin 3.0.2.3

The engine-side subset; the full 3.0.2.3 list is in the [main changelog](../CHANGELOG.md#merlin-3023).
The engine stays on vLLM 0.33.0 (torch 2.14.0, Triton 3.8.0, FlashInfer 0.7.2.post1, Transformers 5.20.2), built for
sm_80, sm_86 and sm_89 on CUDA 13.0. The CUDA sources of every lane other than Inkling 2 Mini are the ones 3.0.2.2
shipped; Inkling 2 Mini adds `csrc/inkling2`, and the Rust frontend gains an Inkling renderer. Linux wheels need glibc 2.34
or newer. Compiled files embed their build date, so a rebuild of the same sources is not byte-identical: check a wheel by
its published sha256 (`release/merlin-wheel.sha256`), not by rebuilding it.

The wheel is `vllm-0.33.0+merlin3.0.2.3.9c24ea31fe-cp313-cp313-linux_x86_64.whl` (sha256
`92def9ab93cd1824b01631e25f1d7e15e57aaf199c77e589bdf720721b0ab566`); its version, `0.33.0+merlin3.0.2.3.9c24ea31fe`, carries the release, and the last
part names the commit the compiled libraries were built from.

- **Flash-Next four-card draft head:** the draft decode unpads its batch when a padded CUDA graph falls back to eager,
  and the draft's end-of-step runs in a `finally`; 5 or 7 requests mixing prefill and decode with MTP no longer stop the
  engine (the head is new in this release). `fn-quad-3090` turns the head on (`VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD`, `VLLM_MERLIN_DRAFT_HEAD_KERNEL`), the same
  tokens and acceptance at the same pool. The launcher exports the two switches only when `--spec` is `mtp`, so
  `--spec dflash2` boots on that row with the head on.
- **Inkling 2 Mini:** the model port for sm_86 with Marlin NVFP4/MXFP8 experts, software-E4M3 attention, loop KV
  groups with a per-GPU budget and a host tier for sliding-window and convolution tails, a host embedding table, the
  vision tower, and DSpark drafting. The served image cap is 8,388,608 px on every row and bounds the patch grid; the
  encoder cache is sized from it; a non-square image at the cap is scaled to fit. Vision projections add their bias in the
  GEMM epilogue (no 648 MiB FP32 copy per 8 MP image). `inkling2-mini-tp1-spec-3090` pins the DSpark guard budget in whole
  pool blocks (3,193,176,064 B, 138,982 tokens). `inkling2-mini-tp2-3090` and `inkling2-mini-tp4-3090` pin 12,100,000,000 and
  16,000,000,000 B per card (pools 1,052,074 and 2,747,953 tokens), serve a long-prefill threshold of 512 and up to four images
  per prompt, and take the FlashInfer PCIe all-reduce by default (`MERLIN_INKLING2_PCIE_IPC_AR=0` opts out); the native
  1,048,576-token context is an opt-in at a lower pin (`MAXLEN=1048576` with `KV_BYTES` 11,350,000,000 and 14,950,000,000).
  The target and DSpark graph captures share one stream, and the lane's
  memory accounting, warm-up and dense history apply to Inkling 2 only.
- **Inkling parser:** reasoning hands off to a tool call, an omitted-tools replay and `tool_choice: none` work, and the framed
  JSON tool grammar is parsed (Python and Rust).
- **Hy4 Flash:** padded vocabulary ids (120,818 to 120,831) read the Engram pad; dual-batch overlap and `--ubatch-size`
  are refused with Engram layers; the boot warms the indexer kernels (expansion, paged MQA logits, group selection,
  pipeline post-update) and never stops on a warm-up error; the Engram dtype is read from the safetensors headers;
  `gated_pool_fused` qualifies against an FP64 oracle with bitwise graph replay; Merlin Triton kernels take no unused
  specialisable input (a repo-wide test). New decode switches, all strict `0` or `1`: eight on by default on
  `hy4flash-quad-3090`, eight more on that row, and opt-in fusions and diagnostics (table in the main changelog).
  The row also uses calibrated cold experts on layers 28, 30 and 33 at hot fraction 0.375 and DFly2's
  `use_local_argmax_reduction`. `PLE_STORE=disk` keeps the Engram tables on disk.
- **Hy4 Flash KV RAM cache (candidate):** with DFly2 on the three RTX 3090 rows; sliding-window tails restore at the
  full-attention boundary, restores resume at the chunk grid and verify hashes, lost units are handled; the swarm caps
  are provisional and `--swarm` refuses them; rows without a tier cap refuse the tier. Prefill/decode disaggregation is
  still refused.
- **Boot JIT warm-up:** a serving-shape warm-up pass before ready, a log line for any Triton compile after ready (with its
  specialisation) and a compile count at ready, on Flash-Next, the 27B and Inkling; `MERLIN_PREFILL_JIT_WARMUP=1` adds the
  Mamba2 and GDN prefill warm-ups (opt-in; needs the JIT kernel warm-up).
- **KV RAM cache write-back:** demand-victim predictions are per request and dropped on cancel, predicted victims are copied
  before the backlog drains, a demotion no longer escapes the six-session trace, and transfer-free decode steps skip idle
  tier work. `MERLIN_KV_HOST_TIER__VERIFY_RESTORE=1` (debug, off) verifies restores.
- **Profiles:** sm_80 Flash-Next-family rows default to FP8 KV (pools are engine-fit estimates); untested 48 GB Ada rows;
  the Hy4 Flash TP4 diagnostic row no longer claims a 696,249-token pool (graph capture ran out of memory at
  1,900,000,000 B per card).
- **Multi-node PLE pull:** allowed when the PLE ranks are on node 0.

## Merlin 3.0.2.2

The engine-side subset; the full 3.0.2.2 list is in the [main changelog](../CHANGELOG.md#merlin-3022).
The engine stays on vLLM 0.33.0 (torch 2.14.0, Triton 3.8.0, FlashInfer 0.7.2.post1, Transformers 5.20.2), built for
sm_80, sm_86 and sm_89 on CUDA 13.0, from the same native sources as 3.0.2.1. The wheel is `vllm-0.33.0+merlin3.0.2.2.c56eeed392-cp313-cp313-linux_x86_64.whl`; its
version, `0.33.0+merlin3.0.2.2.c56eeed392`, carries the release, and the last part names the commit the compiled
libraries were built from. Its metadata declares `jinja2 >= 3.1.6` and carries a fixed package description. The CUDA
libraries are the ones 3.0.2.1 shipped, byte for byte; the Rust frontend (`vllm/vllm-rs`) is rebuilt from the same
sources so that `vllm-rs --version` and the `/version` endpoint's `rust_frontend_version` report this release's
version. Compiled files embed their build date, so a rebuild of the same sources is not byte-identical: check a wheel
by its published sha256 (`release/merlin-wheel.sha256`), not by rebuilding it.

- **Qwen3 parser, end-of-output flush:** each of the three hold layers is flushed at most once; a flushed layer stays
  bypassed for the rest of the flush, and a layer that takes items after its flush raises instead of looping.
  `finish()` leaves no half-flushed state.
- **Qwen3 parser, call position:** with `MERLIN_QWEN3_LITERAL_SPANS` on (the default), a call opener (the `<tool_call>`
  token or a bare `<function=` header) starts a call only at the start of the answer, at the start of a line after
  optional whitespace, or right after a call; elsewhere (a blockquote, a list item, mid-sentence) it is text, with
  everything after it. Inside a code fence an opener is always text, also at the end of the output; an opener inside an
  inline code span is held until the span closes and is then text (a real call stays a call when the line, the
  reasoning, the turn or the output ends first). Calls a structural tag constrains keep the opener token as the call
  wherever the grammar placed it; only the Qwen3 parser applies the rule. Added special tokens are ignored in the line
  test, and a special token the engine drops no longer holds back the stream. The boot self-test builds the same
  parser as serving.
- **Content start:** one module (`vllm/merlin/content_start.py`) drops the whitespace between a closing reasoning tag the
  output wrote and the first visible content character, in streamed and non-streamed output, for the delegating
  parser front end and the parser engine alike. Non-streaming content beside tool calls keeps the model's whitespace; a stream holds a whitespace-only run
  until text or the end decides it.
- **Tool grammar:** a forced, required or strict call on the Qwen tool parser is opened and closed by the special-token
  ids resolved from the parser's vocabulary (the text form, with one warning, when they do not resolve cleanly). A
  top-level `maxLength` string on a strict tool is one character-budget rule (`root[max_chars=N]`, which the pinned
  xgrammar 0.2.8 provides) that cannot contain the closing sequence and takes only well-formed UTF-8.
- **Tool grammar, cost bounds:** by default (`VLLM_MERLIN_STRICT_LENGTH_TABLE=1`) the bound is applied from a
  per-tokenizer code-point length table and a per-request tracker instead of the grammar's budget, with masks equal to
  the budgeted grammar's; each whitespace run in a strict call is written once per gap and capped
  (`VLLM_MERLIN_STRICT_WS_CAP`, 64); padded values that can hold whitespace, string-or-null unions, unsplit tools and the
  generic argument object of a required or named tool without a schema are written with one parse per text (the same
  accepted text). A slow-fill guard (`VLLM_MERLIN_STRICT_STALL_GUARD`, on) ends a tool-call request whose mask fills of at
  least 300 ms of CPU time add up to 5000 ms over its last 64 fills, with an error (`Internal server error`); other
  requests continue. Two shapes stay slow and end this way: a pattern that can contain `<` (about 370 ms per fill) and a
  non-empty pattern that can match spaces (about 2 s per fill), measured on the CPU test host.
- **Scheduler:** both KV-capacity paths raise a typed error that the server maps to HTTP 400 with the cause; host-tier
  admission judges a copy before freeing a host row, and a zero total need is exempt from the remeasured reservation.
- **Telemetry:** `kv_cache_capacity_tokens` on `/v1/models` is the engine's KV pool (the minimum over the ranks a
  frontend routes to); `vllm:merlin_scheduler_policy_events_total` is new; the `restore_failed` census event counts with
  the census off, and two duplicate-row census gauges are removed.
- **KV host tier:** the arena lock file is opened safely and waited for at most
  `MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S` seconds (default 900).
- **KV host tier, restore start:** a waiting restore's copy starts on any step a restore slot is free, also
  with every running seat taken, for at most 2 x `N_RESTORE` loads parked ahead of the seats and only while the
  free pool keeps the running requests' one-step headroom; started restores take the next free seats in arrival
  order. Opt-in, off by default (`MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP=1`).
  The restore copy budget is `COPY_CREDITS` rows per restore slot
  (`MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT`, on by default; `0` shares one budget).
  A running seat that frees while the seat-queue head's restore copy is in flight is held for it, one hold at a
  time for at most 3 s, and the pass then only starts restore copies (`MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD=1`,
  off by default). The plans log the three switches and `N_RESTORE` once at start. Measured alone, the restore
  start costs about 1.9 percentage points of hit rate and adds unguarded losses on the 27B at 96 GB with the
  host tier on, so it and the seat hold are opt-in; the per-slot credits cost nothing measurable and are on.
- **KV host tier, defaults:** `MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST` and
  `MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST` are on (was off), `MERLIN_KV_HOST_TIER__MAX_ASSEMBLING` is 8 (was 2) and
  `MERLIN_KV_HOST_TIER__COPY_CREDITS_D` is 64 (was 32); an explicit value wins, `0` turns each switch off and `2` and
  `32` give the earlier counts. The cold-start hold cap stays a third of the GPU pool at any slot count.
  `MERLIN_KV_HOST_TIER__SHARED_ROW_LONE` stays off (experimental): a shared block is copied alone only when its owners'
  union would never fit the host cache.
- **Switches:** `MERLIN_REPACK_RELEASE`, `MERLIN_LOAD_PEAK_LOG` and `MERLIN_QWEN3_LITERAL_SPANS` accept only `0` or `1`.
- **Rejection sampler:** the stable residual (`VLLM_SPEC_STABLE_RESIDUAL`) is on by default; `0` restores the 3.0.2.1
  residual. `MERLIN_SPEC_RESIDUAL_DIAG=1` (off by default) counts the residual draws without changing a token. The
  resample insert kernel launches with one warp (the change of vllm-project/vllm#66048): with the default four, a delayed
  warp could read the incremented sampled-token count and index past the request's logits rows. Sampled tokens are
  unchanged.
- **Diagnostics (off by default, no token or policy change):** `MERLIN_KV_TIER_DIAG=1` logs the host restore lifecycle,
  `never_fit` verdicts and, for a unit given up early and then lost, a `dup_first_unguarded` line naming the lost key and
  the loss site; `VLLM_MERLIN_GRAMMAR_STEP_DIAG=1` writes per-step grammar timings.
- **Preflight, `P2P=ipc`:** peer access and BAR1 are required between the cards of each tensor-parallel group of the
  chosen row, not between every selected pair; `merlin serve` takes `P2P=ipc` into profile selection and may take
  peer-connected groups out of order. `P2P=on` is unchanged.
- **MTP:** the draft step reaches the MTP module, the speculative config reads one module count, and draft layers are
  built at their runtime index when every by-name lookup agrees. Outputs are bit-identical on the 27B and ThinkingCap.
- **Parser self-test:** a warn-only round trip of the served template and parsers runs at boot in a background helper.

## Merlin 3.0.2.1

The engine-side subset; the full 3.0.2.1 list is in the [main changelog](../CHANGELOG.md#merlin-3021).
The engine stays on vLLM 0.33.0 (torch 2.14.0, Triton 3.8.0, FlashInfer 0.7.2.post1, Transformers 5.20.2), built for
sm_80, sm_86 and sm_89 on CUDA 13.0. The wheel version is `0.33.0+merlin.c56eeed392`, and the dependency lock is unchanged.

- **KV host tier, full-tier write-back planning** (halt95/merlin-engine#11): once the tier was full, every write-back
  offer ran the eviction planner, whose candidate index was keyed on the GPU directory version. Every GPU block event
  moved that version, so the whole index was rebuilt at least once per step, and the idle-row walk of the host free queue
  ran several times per failed room check.
  - **The structure is cached:** rows, owners, exclusive rows and their host keys, last use, publication, abandonment
    and admission rank are cached on a structure version that GPU-directory events do not move.
  - **It is updated in place:** each bump names what changed (a unit, its keys or host rows), and only the units those
    reach are re-derived.
  - **The orderings are cached:** the idle ownerless rows, a host row's keys and the lone-mode candidate view, each
    re-validated on use.
  - **The first pass skips settled candidates:** it no longer visits every candidate, and leased flags are re-read only
    for units whose rows moved or whose protection changed.
  - **Plans are the 3.0.2 plans, with one intended change:** the copy queue's pin census is now keyed on (walker step,
    pin version) only. Every waiter pin take, trim, drop, CoW move and grace release moves the version. Before, a
    same-size waiter swap inside one step left the census stale, so a duplicate's GPU twin could be classified from
    stale pins. A seeded churn oracle runs the 3.0.2 planner beside the new one and finds 0 mismatches against that
    fixed queue.
  - **Planner cost counters** (`plancost_*`, observational) join the unit counters.
- **KV host tier fixes:**
  - **Cancel or reset during a plan restore:** when the scheduler cancels or resets a restore with nothing in flight
    (between credit batches, or before the first batch), the restore now publishes a no-DMA receive notice. The worker
    echoes it, the scheduler frees an aborted request's blocks, and a reset request recomputes. The notice is not a copy
    failure, so the host rows it read stay keyed. Before, the load state was dropped silently: the request and its GPU
    blocks leaked, or a reset request waited forever.
  - **Ownerless rows stay reclaimable:**
    - every physical copy of a marked key has its ownership memo refreshed (duplicate host copies of a key are legal);
    - a row re-keyed by a partial supersede leaves its host eviction group, and the listener marks the row
      (`on_host_rekeyed`).

    Both cases had left rows grouped or marked owned, and never idle until a reset.
  - **Supersede across a page boundary:** an older unit is now superseded when each non-endpoint key it holds, and the
    new unit lacks, is a full-attention key on the new request's own hash chain below its boundary. Sliding-window keys
    still need exact containment.
  - **The kept predecessor:** the deepest on-chain prefix (the immediate predecessor) is kept until the turn after
    supersedes it, so a retry, regenerate or fork still restores there. An exactly contained unit at the new boundary
    (a retry of the last turn) no longer cancels that.
    - **Victim order:** the order stays the 3.0.2 order (class, admission segment, last use, uid). A covered-first
      variant was measured and rejected.
    - **New counter:** `units_lost_covered_early` books the evicted kept predecessors among `units_lost`.
  - **Protected-waiter forecast:** a mixed two-tier admission draws one private destination per host restore slot,
    plus its private tails, before the chunk. `evicts_needed` now counts those draws, so a protected waiter's block
    just past the old forecast is no longer reclaimed. Admissions without host restore slots are unchanged.
  - **Auxiliary-output hit limit:** the plan route (`TierPlans.admit`) applies the auxiliary-output connector's
    `max_cache_hit` to every resolve and to the plan-cache signature, as the ordinary lookup does.
  - **Parked restores keep their room:** every new admission leaves the parked async loads the blocks they still need
    to finish their prefill. Ordinary running requests reserve nothing, grow as before and are never preempted for a
    reservation, and a restore beside running work copies when it did. A resumable (streaming-input) session also
    leaves that room when it grows, and preempts itself when the reservation is all it lacks. A loaded prefix that
    cannot take its next block while nothing can free one goes back to the prefix cache and is admitted again (one warning per request).
  - **Smaller fixes:**
    - refused preempt-grace hints are pruned, so a preempted request whose grace was refused (or never asked) no longer leaves its unit hint behind;
    - with a demotion byte cap (`MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB`, default 0 = rows only), the RUNNING lane counts
      this walk's GRACE / PREEMPT picks;
    - a demotion transaction with a missing rank fail-stops past the transfer timeout (now covered by a test).
  - **Census:**
    - the restore-stall detector counts a stall only while restores are wanted (requested, lost to `host_evicted` /
      `missed_copy` / `restore_cap_wait`, or in flight), and the line carries `restore_demand` and `restores_pending`;
    - a returning turn inside the shared-prefix junction is no longer counted as a first turn.
- **Shared-prefix checkpoints (FGPC):**
  - **Default:** on in every generated Flash-Next-family launcher (`--enable-mamba-shared-prefix-checkpoint`). The 27B
    launchers already passed it.
  - **Junction ageing:** junction blocks age in the free queue like any cached block, and each sibling that resumes from
    one touches it. `free_evictable()` / `take_evictable()` return nothing, so the real pop, the admission shadow walk
    and the walker read one order.
  - **Evidence:** the needle panel and output drift at a junction resume match a page-only prefix hit
    (48 of 48 needles on junction, page-only and cold rows; drift 0.0162 / 0.0055 KL against 0.0159 / 0.0119 for a
    page-only hit).
- **`MERLIN_KV_TIER_DIAG=1` (default off, runtime-only):** logs debug lines for:
  - FGPC junction publish, move, pop and reset;
  - each first-turn admission outcome;
  - each eviction plan that takes a host-only unit (victim class, age, stale/live, covered, rows, tokens, plus the
    host-row split by idle-gate state).

  It includes a read-only `live_over_covered` counterfactual. Results with it on and off are identical (tested).
- **Flash-Next long-prefill threshold:** every Flash-Next-family row passes `--long-prefill-token-threshold 512`
  (`LPT`; `LPT=0` = off).
- **Prefill runs (`VLLM_MERLIN_PREFILL_RUNS`, off in the engine; on from every Flash-Next-family launcher row,
  `PREFILL_RUNS=0` = off):** while a session decodes, a long prefill (more than one run of chunks left) advances in runs
  of 16 full chunks, then waits for a decode-only window whose length comes from a decode share (0.30, divided among
  the pending long prefills) and per-step cost constants, counted in scheduled decode rows. One long prefill runs at a
  time; short prefills take whole steps ahead of it while a session slot is free, and are never resized. The window is
  a configured scheduling target counted in decode rounds, not a measured share of time; the decisions depend only on
  the scheduler-visible sequence of arrivals, completions and cache state, not on timers. A step's prefill never
  exceeds the chunk; the launcher sets `--max-num-batched-tokens` to the chunk plus one verify row per session slot
  (1,056 on `fn-quad-3090`). Without a decoding session the schedule is the one of a budget equal to the chunk. The
  engine refuses `VLLM_MERLIN_DECODE_FIRST=1`, `--prefill-schedule-interval` above 1, data parallelism, a scheduled-
  or batched-token budget without the headroom (naming `--max-num-scheduled-tokens` when that is the one short), a
  chunk or a nonzero `--long-prefill-token-threshold` below 256 tokens, a chunk below the drafter's prefill lookahead
  (K tokens for the multi-module MTP head), `--disable-chunked-mm-input`,
  tick costs whose window overflows, and a chunk that does not tile the Mamba block. On the launcher, when `CHUNK` and
  the block size do not tile (neither divides the other) or the block is below the hybrid-state floor, the default
  switches the runs off with a note at start-up and an explicit `PREFILL_RUNS=1` refuses to start. Measured on
  Flash-Next in four runs of the shipped setting on 4 x RTX 3090 with three sessions decoding through a cold prefill:
  those sessions keep 31-38 % of their decode speed during a cold 64K-128K prefill (14-16 % with the 512-token slices
  alone); the cold prompt's first token comes 17-19 % later at 64K, 12-14 % at 128K and 19-24 % at 262K; the p99 gap
  between streamed tokens is 0.40 s in three of the four runs and 0.58 s in one (a client-side reading), against
  0.23-0.35 s without the runs. With no session decoding, three cold 64K prompts sent together reach their first token
  (p95) in 34.5-34.7 s against 28.3-28.9 s. A single session's output, with nothing else running, is token-identical
  to the build without the runs.
- **Static cold-expert offload (opt-in engine feature; on from the row on the 4 × 20 GB Flash-Next rows):**
  - **What it does:** `MERLIN_COLD_EXPERTS=<profile.json>` keeps each named layer's hot routed experts (by routing
    frequency, from a per-checkpoint profile) on the GPU. The full packed master moves to pinned host RAM behind its UVA
    view; shapes, E, block size and workspaces are unchanged.
  - **Kernel path:** `fused_marlin_moe` runs a split layer as two GEMM pairs into one row buffer, then the caller's
    `moe_sum`.
  - **Knobs:** `MERLIN_COLD_EXPERTS_LAYERS` and `MERLIN_COLD_EXPERTS_HOT_FRAC` override the profile's defaults. All
    three are runtime-only (not compile factors), and the MTP drafter's experts stay resident.
  - **Every launcher** checks the profile's format, layers, hot fraction and checkpoint `config.json` hash before boot.
  - **The shipped profile:** `tools/merlin/profiles/expert_hot/flash-next-quad-20g.json`, layers 11, 12, 19, 20 and 37,
    hot fraction 0.5. `tools/merlin/cold_expert_profile.py` builds a profile from a routing capture.
  - **Off switch:** unset, blank or `0` is off in the engine; with it off, `MERLIN_COLD_EXPERTS_LAYERS` and
    `MERLIN_COLD_EXPERTS_HOT_FRAC` are ignored with a warning.
- **Compile-cache guard lock:** a failed move of a faulted compile cache warns that it could not check the cache and
  serves the directory under a shared lock, so other ranks and engines start; an interrupted check releases its lock
  and runs again on the next try.
- **Boot memory on 20 GB cards:**
  - the PP hidden-state and `pp_broadcast` communicators, and the TP PCIe-IPC all-reduce communicator, are created
    before the profile run and KV sizing; their memory is logged;
  - `MERLIN_REPACK_RELEASE` (default on; `0` = stock) synchronises and `empty_cache`s after a module's post-load
    processing once at least 256 MiB is cached;
  - the QSA top-k index buffer is shared across a stage's target layers (the MTP drafter keeps its own);
  - `MERLIN_LOAD_PEAK_LOG=1` (default off) brackets model construction, weight loading and each module's post-load
    processing with peak allocated, reserved and driver-free memory.

  None of these changes weights or numerics.
- **Automatic KV size:** with `--kv-cache-memory-bytes` unset, `determine_available_memory` now also subtracts what
  `initialize_kv_cache` allocates besides the KV (eagerly allocated FlashInfer workspaces, block tables,
  Mamba/RecoverSSM contexts), measured around the minimal-KV bootstrap. This applies when
  `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` is on. The 27B launcher keeps that estimate on for `KV_BYTES=auto`.
  Pinned KV sizes are unchanged.
- **UVA re-offload:** `device_loading_context` also re-offloads a UVA parameter whose storage address moved.
  vllm#62326 rebinds `.data` in `replace_parameter`, so the offload marker survived and the Marlin MoE repack output
  stayed on the GPU.
- **`--cpu-offload-params` by layer name:** `make_layers` records each layer's full name, and `UVAOffloader` matches
  patterns against it. `layers.3.mlp.experts` selects layer 3 only, on the rank that builds it. Placement only.
- **Persistent top-k tail lanes:** the vendored `persistent_topk.cuh` gates Phase 2 on `elem_idx < seq_len` (port of
  vllm#62467), so the padded float4 tail lanes are never collected.
- **Qwen3 parser (`qwen3` and the parsers built on it):**
  - **Name gate (on when the request offers tools):** a `<function=NAME>` header that names a tool the request did not
    offer stays text in its field and does not end reasoning.
  - **Literal spans (`MERLIN_QWEN3_LITERAL_SPANS`, default on; `0` = off):**
    - a CommonMark fence state with the trailing-run rule for an unclosed fence;
    - a tool block in reasoning followed by `</think>` and more output is treated as quoted reasoning.
  - **Unchanged:** `tool_choice="none"`.
- **Launcher defaults:**
  - `27b-tp2-3090` with `P2P=on` applies `NCCL_PROTO=Simple`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` (both owned by
    the mode) and `VLLM_DRAFT_BOUNDED_PLAN`, `VLLM_GDN_DECODE_FASTPATH`, `VLLM_GDN_SHARED_ALIGN_INDEX`,
    `VLLM_TARGET_SEQ_LENS_ASYNC` = 1 (a caller's value is kept);
  - Super VL passes `--default-chat-template-kwargs '{"truncate_history_thinking":false}'`.
- **Registry:**
  - a 20 GiB VRAM class (classes 20/24/32/40/48/64/80, ±7 %, still disjoint);
  - a row may carry `blocked: <reason>`: preflight then fails it, and no launcher is rendered;
  - a Flash-Next row may carry `env` (engine exports and cold-expert defaults; a non-blank caller value wins);
  - `MERLIN_EMULATE_VRAM_CLASS` (test only) is never exported to the engine.
- **Environment registration:** `MERLIN_COLD_EXPERTS*`, `MERLIN_REPACK_RELEASE`, `MERLIN_LOAD_PEAK_LOG`,
  `MERLIN_QWEN3_LITERAL_SPANS` and `MERLIN_KV_TIER_DIAG` are registered in `vllm/merlin/envs.py`, with the same parse as
  their readers, as ignored compile factors.

**Known limitations (open):**
- **The 20 GB rows are evidenced by emulation only** (24 GB cards with 4 GiB held back).
- **`tool_choice="auto"`:** an unfenced example block naming an offered tool, followed by the real call, is still read as
  a call.
- **Not re-run on the final 3.0.2.1 build:** the cold-expert bitwise test, which checks that a split layer equals the
  resident output, passed on a pre-release build on 2026-11-06 (one RTX 3090, random and profile rankings: rows 8,
  split 64, graph 2, and the negative control differed as expected). Identical outputs on the emulated boots are the
  evidence on the final build.

## Merlin 3.0.2

The engine-side subset; the full 3.0.2 list is in the [main changelog](../CHANGELOG.md#merlin-302). The engine moves to
vLLM 0.33.0 (torch 2.14.0, Triton 3.8.0, FlashInfer 0.7.2.post1, Transformers 5.20.2), built for sm_80, sm_86 and sm_89 on
CUDA 13.0; the wheel version is `0.33.0+merlin.665f43d2cf`.

- **FlashInfer 0.7.2.post1 patch series (0001 sm8x FP8 small-query verify tile, 0002 workload plan mode) re-ported** under
  `release/patches/flashinfer-0.7.2.post1/`, with new JIT suffixes (`_sm8x_smallq_072_v1`, `_v2`). Device code and planner
  override are the 0.7.0 lines unchanged. Defaults are as before: the tile is enabled only by
  `FLASHINFER_SM8X_FP8_SMALLQ=cta32`, patch 0002 only by `MERLIN_FLASHINFER_WORKLOAD_TILE=1` at install. GPU proof:
  the live tile proof passed on the 27B TP2 boot (2026-11-04); the knob-off v1-versus-v2 parity check has not been done for 3.0.2.
- **Pipeline parallel with RecoverSSM:** commit-kernel warm-up on every PP rank at boot, a counts-only receive event
  (`VLLM_RECOVERSSM_PP_SPLIT_RECV`, default off), commit-after-propose on the last PP rank (still needs
  `VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE=1`), one align-postprocess launch per distinct input set, and a persistent
  `pp_size + 1` snapshot ring that reuses its storage instead of allocating a clone each step. Bit-identical by construction; the on-versus-off comparison has not been done for 3.0.2.
- **`VLLM_MERLIN_PP_DECODE_BALANCE=1` (default off)** caps decode rows per step at `ceil(decoding / pp_size)`; tokens are
  unchanged.
- **Control tokens:** `--sanitize-control-tokens` (default on) encodes control tokens in chat messages, tools and
  documents as text; `--reject-mm-with-string-template` (default off); `VLLM_MERLIN_EXTRA_CONTROL_TOKENS` (default empty;
  the Ornith launcher sets its six FIM tokens).
- **Per-request refusal at admission:** EngineCore applies the sampler admission limits (bad words, allowed token
  ids, logit bias, stop ids with `min_tokens`) before the scheduler, so a request that reaches the engine by another route
  gets a per-request error instead of ending the step.
- Logprob counts above the vocabulary are rejected at admission (vllm#64291) and pending UTF-8 detokenization is bounded
  (vllm#63667).
- Boot refuses unloaded wNa16 and ModelOpt FP8 scales.
- Held back from 0.33 and pinned: lookahead block hashes (`disable_lookahead_block_hashes=True`), the DFlash/DSpark trailing
  block drop, small-batch split top-p, and the step-keyed RNG default. See the main changelog.
- `--mamba-cache-mode` is deprecated and has no effect on 0.33; the launchers still pass `align`, which logs one warning.
- **Compile-cache fault guard (`VLLM_MERLIN_COMPILE_CACHE_GUARD`, default on; `0` turns it off):** a compile-cache
  directory marked by a sticky CUDA fault is quarantined into `.merlin-quarantine/` beside the cache, so the next boot
  recompiles once, and each AOT compile artifact is verified against its `model.sha256` sidecar.
- **Other new engine switches, all off by default:** `VLLM_MERLIN_DECODE_FIRST=1` (reserves running decoders' tokens
  before a prefill chunk is sized; not proven token-identical), `VLLM_MERLIN_QSA_SCRATCH=reserve|workspace` (reserves the
  QSA indexer's logits scratch during the profile run), `VLLM_FLA_PACKED_DECODE_VERIFY_PARITY=1`,
  `VLLM_SPEC_STABLE_RESIDUAL=1` (changes numerics), `MERLIN_MARLIN_DENSE_CFG` (no entry ships) and
  `MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS` / `MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY`. The main changelog's
  [options table](../CHANGELOG.md#new-flags-and-environment-variables) lists every switch.
- **PLE table on NVMe (experimental):** `--ple-store disk` (on `merlin serve` and `./setup.sh`) reads the Flash-Next
  family's embedding table from the checkpoint's own files through the page cache instead of holding it in host RAM,
  freeing 47.7-47.8 GiB with `--ple fp8` and 38.8-38.9 GiB with `--ple int6` of free memory. `ram` stays the default.
  Temperature-0 output was token for token identical to `ram` (304 of 304 FP8 comparisons, 225 of 225 INT6). Against `ram`
  on 4 x RTX 3090 with one Gen4 NVMe, decode is +1.8 % (FP8) and +2.3 % (INT6) once the table is cached, +9 % and +11 % on
  the first send of a text whose rows are not cached yet, and with a 96g `--kv-ram-cache` the table never fully warms
  (+10-11 % decode at 262K, +15-30 % first token). These figures were measured on the 0.32 tree. On 0.33 the FP8
  table was re-measured for 3.0.2 against `ram`: free memory 47.8 GiB higher, output identical, and decode, warm first
  token and 262K unchanged within run-to-run noise; with the warm-up read off, the first request after a cold start waits
  longer for its first token (+51 % at 10K). Other disks and layouts are untested. The server stops if a table
  file is written, touched, `chmod`ed, linked, moved or removed while it runs. Full figures and limits:
  [How to serve](../how-to-serve.md#the-ple-table-on-nvme-experimental).
- A generation failure the engine marks as transient now returns HTTP 503 instead of 500: a multimodal cache
  miss, and, on setups with those connectors, a KV load failure under `kv_load_failure_policy=fail` or an encoder input
  it can no longer obtain. Shipped lanes recompute on a KV load failure, so that case stays out of reach there. Grammar
  rejection stays 500.
- KV reuse events in full mode no longer raise `IndexError` on a partial hit, and no longer report the partial tail
  under the hash of a full block.
- Super VL rows with P2P on keep vLLM's custom all-reduce and now set `NCCL_PROTO=Simple` instead of `LL`.
  On 4 x RTX 3090 one-stream decode is unchanged; a new 20K prefill runs about 6 % faster and decode during it about
  10 % faster, with identical temperature-0 output, measured on torch 2.13; the torch 2.14 (NCCL 2.30.7) re-measure has not been done for 3.0.2. P2P-off rows, Flash-Next, the 27B and Ornith are unchanged.
- **Ready line:** `merlin serve` prints `Ready: http://HOST:PORT/v1 · model · context · key` (and the Anthropic-compatible
  endpoint) once `/health` answers, with a `starting...` line every minute before it. vLLM keeps the launcher's
  PID and signals; `MERLIN_READY_BANNER=0` turns it off, and the server starts without the line if the launcher
  cannot fork. The line says `https` when the server has `--ssl-keyfile` and `--ssl-certfile`; with `--uds`, `--headless`
  or `--ssl-cert-reqs 2` the watcher cannot ask `/health` and a message says so. `/health` answers only after weight
  load, kernel warmup and CUDA-graph capture (now covered by tests).
- **`merlin doctor --report [FILE] [--log FILE] [--lines N]`** writes one file for bug reports (preflight, the serve
  plan, the server log's last lines; mode 0600, also when the file already exists) with API keys, tokens, passwords,
  auth headers and URL credentials redacted, in shell, JSON and Python-dict forms.
- **[Connect a client](../clients.md):** settings for OpenAI-compatible and Anthropic-compatible clients such as
  opencode, Cline/Roo, Aider and Continue.
- **`tool_choice="none"` no longer loses text on the Qwen-family parsers** (`qwen3`, `qwen3_coder`, `nemotron_v3`,
  and the parsers built on them, which are the ones Merlin's launchers use). The server already returned no tool call in
  this mode, but it dropped any tool-call markup the model wrote and everything inside it, and markup in reasoning could
  end reasoning early. That text now comes back in the field it was written in, stream and non-stream, chat and
  Responses. Other parsers are unchanged: no calls, with the markup removed. Special tokens outside the parser's own
  markup are still removed, as `skip_special_tokens` would. Behaviour you may notice:
  - A request with no tools is `tool_choice="none"` at the API, so plain chat keeps tool markup as text as well, and an
    empty `<tool_call></tool_call>` block now reaches the user as text.
  - A later `<think>` or a repeated `</think>` is kept only when the request offers tools. Plain chat still removes
    them, so a plain-chat answer explaining `</think>` loses the tag; send `tools` with `tool_choice="none"` to keep it.
  - An answer written after a tool block in unclosed reasoning (no `</think>`) stays in `reasoning` when streaming, as
    it already did non-stream. Streaming used to return it as `content`, so a client reading only `content` gets nothing
    for such an output. This was 3 of 2,000 recorded outputs.

**Known limitations (open):**
- With `tool_choice="auto"` (the default when a request sends tools) a model that quotes or explains tool-call markup
  can still have it returned as a real tool call, which an agent harness would then execute. This release does not fix
  that. For an explain-only request, send `tool_choice="none"`.
- `response_format` with thinking on is not covered: a quoted `<tool_call>` in reasoning can start the grammar early,
  which leaves the JSON in `reasoning`.

## Merlin 3.0.1

The engine-side subset; the full 3.0.1 list is in the [main changelog](../CHANGELOG.md#merlin-301).

### Flash-Next opt-ins

- **DFlash2:** `merlin serve <model> <dir> --spec dflash2` or `./setup.sh --spec dflash2`
  selects the drafter on the three Flash-Next-family 4 x 3090 P2P rows with qualified geometry.
  Setup downloads and verifies it; serving takes `DFLASH2_MODEL` or `~/models/flash-next-dflash2`.
  Decode measured +5–18 % versus MTP. At introduction, the DFlash2 pin was 3,468,165,120 B and the pool was
  789,668 tokens. Since Merlin 3.0.2.1, the pin is 3,630,000,000 B and the measured pool with prefill runs on
  is 815,203 tokens (FP32 GDN state, align-mode prefix caching); the engine fits 3 x 262K or 5 x 131K
  sessions, not 6 x 131K. Other rows and the 27B, Super VL and Ornith families refuse it. MTP remains the default.
- **Host-RAM KV cache:** `--kv-ram-cache SIZE` on setup or serve restores evicted prefix KV blocks
  from RAM instead of recomputing them. It adds no GPU context or simultaneous-session capacity.
  SIZE is GiB per server, split into whole GiB per TP x PP rank, in addition to the server's host-RAM
  budget; locked memory must be allowed. The tier is off by default and experimental in 3.0.1 on the Flash-Next
  family (MTP drafter only) and on the 27B and ThinkingCap (RecoverSSM path only). Ornith 1.5 accepts it, untested ⚫;
  Super VL refuses it. On the reference 4 x RTX 3090 host a 262K restore took 1.2–1.4 s, against about 45 s to recompute. Known limits: a 262K session evicted during heavy
  prefill may be recomputed instead of restored (output identical), and host memory grows in steps over the first
  262K requests while the request history fills (bounded: about 70 MiB on Flash-Next, 280 MiB on the 27B).

See the [Flash-Next controls and limits](../../models/flash-next/docs/reference.md#merlin-301-options).

### Install and deployment diagnostics

- Container image tags use the same `SOURCE_REF` that the build verifies. Direct Docker examples,
  like Compose, publish the API on host loopback.
- A failed uv size probe in `setup.sh` reports the URL and an offline/proxy hint before exiting.
- PLE offload warns when either pull-speed control is disabled, including direct `vllm serve` runs
  that omit the launcher's `VLLM_E2_PLE_FAST_IDS=1` and `VLLM_E2_PLE_EARLY_REQUEST=1`.

## Merlin 3.0.0

**Built on vLLM 0.32.0** (upstream commit `5df63a7203`). Merlin 3.0.0 is the public release after v2.5.3.

### Default reasoning effort: medium on every Qwen3.8 checkpoint

- Every Qwen3.8 checkpoint now serves `reasoning_effort: medium` by default: Flash-Next (was `low`), Swift 1.5 and Swift 1.5
  Huihui (were `xhigh`), the 27B (unchanged) and ThinkingCap (was `xhigh`). A request still chooses its own effort
  through `chat_template_kwargs` (`low` / `medium` / `xhigh`). A trailing `--default-chat-template-kwargs` overrides the
  server default on any checkpoint, and `THINKING` does so on the 27B / ThinkingCap launchers. On the reference host, at the
  shipped sampling, `xhigh` drafted fewer tokens per MTP step than `medium`: Flash-Next prose 2.29 vs 2.66 and code 2.35 vs
  3.06; ThinkingCap prose 2.78 vs 3.27 and code 2.65 vs 3.55 (14-25 % fewer). GSM8K-200 with thinking on scored the same or
  better at `medium` (Swift 198 vs 198, Flash-Next 197 vs 197, ThinkingCap 197 vs 195), and `xhigh` writes longer reasoning.

### 27B on one card: 4 MP images

- The 27B / ThinkingCap single-card rows (`serve-1card.sh` and every TP1 hardware row) take images up to 4 MP
  (4,194,304 pixels) and keep the 262K KV pin; the multi-card layouts keep 8 MP. Three output-identical memory settings
  are on by default for these rows only: a 96 MiB FlashInfer workspace (`VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE`), the MTP
  drafter sharing the target's workspace (`MERLIN_SHARE_DRAFT_WORKSPACE`) and the vision rotary applied in place in the
  QKV buffer (`VLLM_MERLIN_VISION_ROTARY_INPLACE`). On an RTX 3090, 4 MP passed at one and two sequences and after a
  262K needle with 558-563 MiB minimum free (bar 524 MiB), with identity and GSM8K-200 194/200; without the settings the
  card ran out of memory at 3 MP.

### One command: setup.sh

- `git clone ... && cd merlin-engine && ./setup.sh` installs and serves. The bootstrap (`setup.sh`) fetches uv and a
  Python 3.13 into `.merlin/` when the host has none and hands over to `tools/merlin/setup_cli.py` (standard library
  only): host checks with the exact fix for each failure (driver R580+, GPUs and P2P through preflight, GCC/G++ >= 13,
  git history, disk against the plan, host RAM for the model), then the questions one at a time with Enter taking the
  recommended answer computed from the inventory (model: Flash-Next on 4 x 24 GB with >= 96 GiB RAM, 27B when the RAM
  or the cards are short; layout: what `merlin serve` picks, `--tp` / `--instances` where the host allows; models
  folder; local or network access with a generated API key; port), every download with its size (wheel, the 222 locked
  packages, the checkpoint from the Hugging Face API or `release/download-sizes.json`), one confirmation, the engine
  from the release wheel through `release/install-env.sh` + `--verify` (about 1.5 minutes), the checkpoint through the
  venv's resumable `hf download` verified against `models/<model>/checkpoint.sha256` with a `.merlin-verified.json`
  marker (no full re-hash while files are unchanged), `merlin doctor`, the endpoint and a curl test, then `merlin serve`
  in the foreground. `./setup.sh` again starts with the saved answers; `git pull && ./setup.sh` reinstalls only when
  the wheel, lock or commit moved and never re-downloads the model; `--reconfigure`, `--yes --model M [--models-dir D
  --host H --api-key K --port P --tp N --instances N --from-source --no-start --dry-run --simulate SPEC]`;
  `merlin pull <model>` downloads and verifies only. Documented in `docs/SETUP.md`; nothing is installed system-wide.
- Setup hardening: answers are kept per model (another model never inherits a folder or layout, and a
  folder holding another checkpoint is refused); the repo-local Python is on PATH for `install-env.sh` (no system
  `python3` needed); the API key lives in `.merlin/api-key` (0600, `.merlin/` 0700), is shown once and never printed
  in commands; uv's archive is checked against its published sha256 and the pinned digest; disk is budgeted per
  filesystem (wheel, uv cache, new and previous venv, the checkpoint's remaining bytes); `--dry-run` fetches and
  writes nothing; every download is pinned to one published revision;
  unknown sizes stay unknown; saved re-runs ask nothing; `--rehash` forces a full hash and the marker's trade-off is
  documented; `merlin pull` needs no GPU and takes only the model and folder; `--tp` labels are real TP sizes; a
  failed reinstall restores the previous venv; a found `gcc-13` / `g++-13` pair is remembered; a no-P2P single-card
  27B pick recommends `--tp 1 --instances N` (setup only); the wheel URL tries the `%2B` and `.` asset names.

### One launcher

- `tools/merlin/launch.py` is the one launcher for every checkpoint and hardware row: it builds the environment and
  `vllm serve` line from the profile registry and runs the shared start-up checks (venv-toolkit `CUDA_HOME`
  default, build-product re-hash, PLE readiness, image cap, topology selection) once. Every `models/<recipe>/serve*.sh`
  and `tools/merlin/launchers/*.sh` is a short shim for it with the same arguments and knobs. 27B / ThinkingCap TP4
  default to RecoverSSM on, with block 1024, chunk 4096, LPT 832 and a 17,923,833,856 B pin (pool 2,012,105 tokens,
  7.68 × 262K); the 8 MP image headroom at chunk 4096 measured 862 MiB lowest free (2026-10-20 release benchmarks). `CHUNK`, `BLOCK_SIZE` and `LPT` are knobs on
  every checkpoint.
- `merlin serve <checkpoint-dir>` identifies the checkpoint, picks the largest tested layout that fits the host (subsets
  of the idle cards on larger or mixed hosts, `--tp`, `--profile`, `--instances N`, free-card hints) and starts through
  the launcher. `scripts/serve-v2.5.sh`, `scripts/serve-v2.sh` and `scripts/build-v2.5.sh` forward to the current
  entry points with a notice (removed in the release after Merlin 3.0.0).
- Card selection follows the host topology: preflight reads `nvidia-smi topo -m` (PCIe switch / host bridge / NUMA
  links, kept in the inventory JSON) and the kernel's NUMA node per card, and `merlin serve` orders cards by tested
  name, model, NUMA node, host bridge, PCIe switch and index. `--instances N` cuts contiguous sets over that order
  (the 4 x 3090 pairs 0,2 / 1,3 stay), fills every card class with its own row (8 x 4090 24 GB + 8 x 4090 48 GB
  -> 16 single-card servers of two rows), keeps 3090 and 3090 Ti sets same-model where the counts allow, and names
  per class what fits when fewer instances do. `--simulate` takes mixed hosts (`8x4090+8x4090-48g`, `2x3090+2x3090ti`),
  up to 32 cards, and `:numa=K` / `:switch=S` / `:p2p=node|switch` topology options.
- Selector review fixes: a 27B / Super VL row qualified with P2P is never picked, recommended or started without it
  (a small-BAR1 card has no peer; the TP1 row and `--tp 1 --instances N` are named), `merlin doctor` honours `GPUS` /
  `CUDA_VISIBLE_DEVICES` and prints `GPUS=` on the start line of a subset; available host memory is MemAvailable
  capped by the cgroup's remaining allowance and the Flash-Next RAM floor follows the layout (an octo = 77 GiB);
  rows that keep the 24 GB pin (sm_89 32 / 48 GB) carry `pin_vram_gib` so an L40S loses nothing; a no-P2P
  multi-card 27B pick prints the measured aggregate note (4 x 170HX) and the `--tp 1 --instances N` command; `--instances`
  sizes by real partition feasibility; free-card hints name only what runs (busy cards apart, `--tp` / `--profile`
  and a `CACHE_ROOT` carried); explicit `GPUS=` order is kept; the launcher banner shows the evaluated label;
  `merlin list [checkpoint] [--arch] [--cards] [--vram]` gains a hardware column.
- The Swift 1.5, Huihui and Super VL 4 x RTX 3090 rows are labelled tested (2026-10-20 release bench cards, after the 2026-10-17 pre-release bench run); registry
  rows for 27B, Super VL, Swift and Huihui on sm_80 (A100 / A30 / CMP 170HX) and sm_86 48 GB (A6000 / A40) are added
  untested with estimated pins, and cards under their VRAM class get a reduced pool instead of a refusal.

### All-reduce on P2P hosts

- Flash-Next rows with P2P on use FlashInfer's PCIe IPC all-reduce for decode-sized messages
  (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`) and NCCL's `Simple` protocol for prefill, with vLLM's custom
  all-reduce off (`--disable-custom-all-reduce`). Earlier releases used custom all-reduce with `NCCL_PROTO=LL`. Super VL,
  P2P-off rows and the 27B profiles are unchanged; a P2P-off launch clears an inherited `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`.

### One engine and seven recipes

- Consolidates the Merlin vLLM fork at the repository root and recipes under [models/](../../models/README.md). Checkpoints remain on Hugging Face.
- Every recipe (Flash-Next, Swift1.5, Swift1.5-Huihui, Qwen3.8-27B, ThinkingCap, Nemotron Super VL, Ornith 1.5) is version 3.0.0.
- New in 3.0.0: [Ornith 1.5](../../models/ornith1.5/README.md) (ornith-ai's Qwen3.5-122B-A10B fine-tune, W4A16 with INT4 MTP experts) on
  4 × RTX 3090: TP2×PP2 + EP, RecoverSSM, MTP K=3 with uniform verify, 3 × 262K resident. Rows `ornith-quad-3090` (with P2P, tested on
  the reference host) and `ornith-quad-3090-nop2p` (tested on a 4 × RTX 3090 host without P2P); `merlin serve ornith1.5 <dir>`.
- Host-resident embedding table: unset `VLLM_HOST_EMBED_TABLE` now also enables it for Qwen3.5 MoE (the Ornith 1.5 engine support;
  set `VLLM_HOST_EMBED_TABLE=0` to keep the table on the GPU).
- Uses the shared [release/install-env.sh](../../release/install-env.sh) path in place of separate engine bundles and per-package patch series. The 0.32 installer and tile tooling are integrated; the 3.0.0 dependency lock was complete with 222 exact pins and SHA-256 hashes, resolved with uv and checked by a dry-run `--require-hashes` install. The CUDA toolkit wheels are the 13.0 series matching torch's cuda-toolkit pin (see "Why the toolkit wheels are 13.0" in [release/install-0.35.md](../../release/install-0.35.md)); the lock is compile-qualified on CPU, and the GPU serve check is pending.
- Ships the engine as one prebuilt wheel for sm_80, sm_86 and sm_89 (`release/build-wheel.sh`). `MERLIN_WHEEL=<wheel> release/install-env.sh <venv>` installs it without compiling; the installer accepts only the wheel named in `release/merlin-wheel.sha256`, built from the checkout's native sources. A source install builds the same three architectures. The separate compiled-ops tarball and the experimental native-Marlin build option are removed.
- Links the [upstream vLLM README](https://github.com/vllm-project/vllm/blob/v0.32.0/README.md) and [vLLM documentation](https://docs.vllm.ai/) from Merlin's root [README](../../README.md), with [NOTICE](../../NOTICE) and [security policy](../../SECURITY.md).

### Engine and launchers

- Rebases the fork onto vLLM 0.32.0 (an upstream release candidate plus five upstream commits of the next release candidate, then the final release's one commit, [a macOS-only socket-family fix](https://github.com/vllm-project/vllm/pull/62177) in the Rust engine-core client). One of them, [the upstream /v1/messages protocol change](https://github.com/vllm-project/vllm/pull/61427), changes a file Merlin also edits (the /v1/messages request protocol); the others touch no Merlin-edited file. Eleven previous backports are supplied by upstream, including prefix-cache/MTP fixes, GDN metadata reuse and the 1× M-RoPE cache.
- Retains the sm_86 FP8 QSA reader, exact-need logits backing, PLE offload, RecoverSSM, cache retention, guard telemetry and persistent top-k.
- Replaces AllSpark with Marlin W8A16 for the Flash-Next INT8 GDN projections. The 0.32 requirements include humming-kernels 0.1.17 and instanttensor ≥ 0.2.2.
- Uses `--kv-cache-memory-bytes` and explicit align-mode Mamba caching. Flash-Next FGPC remains off; 27B FGPC remains on via `--enable-mamba-shared-prefix-checkpoint`.
- Bounds prompt-logprob GPU workspace with a default 256-row logits chunk, down from 1,024, while retaining the Flash-Next 4.1e9-byte KV pin and 924,993-token pool.
- Carries fixes for the padded QSA guard sentinel, DCP/EAGLE prefix-cache keys, RecoverSSM pipeline broadcast, PLE boot and table-format validation, PLE event lifetime/watchdog notification and prefill logits lifetime. Main includes the PLE crash fix, the constant QSA logits workspace and the FlashInfer staging fence; the three fixes passed verification on the reference host (for the staging fence, one stress generator was corrected and the run repeated).
- Changes sequence-parallel startup refusal to a warning. SP remains default-off and has layout-equivalent rounding differences.
- Adds generated 0.32 Swift/Huihui launchers with checkpoint-specific KV scales. A qualification run validated the generated Swift and Huihui launchers on 2026-10-16, measured with the BF16 draft head, the shipped default. Swift and Huihui then passed their Merlin 3.0.0 release bench cards (2026-10-20; Swift also the 2026-10-17 pre-release bench run); both are tested on the reference host. Swift's 27 T=0 outputs matched the Flash-Next quad despite argv differences; Huihui was checked on its own boot, image, and GSM8K run.
- Scores the **full vocabulary** in every Flash-Next MTP drafter; no reduced draft vocabulary is on by default (the reduced-vocabulary table is not shipped; the switch was removed in 3.0.1). The draft lm_head is BF16 only; no lower-precision draft head is offered.
- **`use_local_argmax_reduction` works with the Flash-Next MTP drafter.** `Qwen4ExpMTP` (nvidia and amd) mixes in `LocalArgmaxMixin`, so the flag no longer stops the engine at start-up. Contributed by [brandon-nuttall](https://github.com/brandon-nuttall) in [a pull request to qwen38-flash-next-3090s](https://github.com/halt95/qwen38-flash-next-3090s/pull/1). It is off in every shipped profile: it needs `"draft_sample_method":"greedy"`, which changes how draft tokens are picked, and on the contributor's 7 x 3090 + 1 x 3090 Ti TP2 x PP4 rig it gave +10-20 % 8-way aggregate decode and -8 to -10 % single stream at 4K. On the reference 4 x 3090 Flash-Next layout it gave no gain: 8-way aggregate 459 tok/s with greedy drafting and local argmax, 462 with greedy drafting alone, 483 with the shipped profile.
- Builds target sm_80, sm_86 and sm_89. Reference-host qualification is on RTX 3090; other GPU architectures and eight-card layouts remain untested / community-validated.

- **Fixes a RecoverSSM commit bug in align mode (GDN).** With prefix caching, RecoverSSM and MTP, a window whose accepted tokens crossed a block boundary, while its starting state sat in the block that also received the final state, could store a wrong block-boundary state (the final state was always correct). A later prefix-cache hit restoring that block could then diverge from a cold run. The commit now stores the boundary state and the final state in one traversal. Affects earlier 27B TP2 and Flash-Next releases served with prefix caching; at block size 4,096 and K=3, roughly 1 window in 1,365 could write such a state, and only a prefix hit landing exactly on that block could use it. Upgrading is recommended for deployments that serve with prefix caching.
- **Super VL (Nemotron) ships with RecoverSSM** on the Mamba-2 path; its first-boot front end no longer opens a CUDA context on GPU 0 (the image preprocessor runs eagerly), which returns ~260 MiB to rank 0.
- **Cache-thrash fixes on by default** for hybrid models: cost-aware admission (`VLLM_E2_SCHED_MISS_DEFER_S`, default 120 s) and session-coherent yields. Measured on Flash-Next under 8×131K and 12×80K oversubscription: follow-up reuse 74.7 % and 82.1 %.
- **Cold requests behind cached follow-ups:** a cold request is held back behind waiting prefix-cache hits only when admitting its whole prompt would need a waiting request's pin released or would evict cached blocks a waiting request still needs; otherwise it is admitted at once. A prefix-cache reset that cannot complete keeps the retained follow-up prefixes.
- **Every Flash-Next-family and Qwen3.8-27B-family recipe serves Froggeric's fixed Qwen3.8 template (v22.5)**: Flash-Next, Swift and Huihui now use the template 27B and ThinkingCap already shipped. It accepts system messages after the first turn, so `/v1/messages` keeps coding agents' per-turn notes in place instead of merging them into the leading prompt, which broke the prefix cache (reported against Flash-Next). `CHAT_TEMPLATE=<path>` serves another template; `CHAT_TEMPLATE=` serves the checkpoint's own.
- **Checkpoint-local FP8 KV scales:** a Flash-Next-family checkpoint that ships `qsa_kv_scales.json` beside its weights is served with its own scales (`SCALES=` still overrides), so a new variant of a supported family runs on this release with `merlin serve flash-next <dir>` and no repository update.
- **27B shared-prefix checkpoints (FGPC)** are reworked as evict-first soft junction checkpoints, one per prefix, with no extra blocks held at rest; 27B prefix-hit counts are unchanged.

### Corrected 2026-10-15 measurements

Design-point and cache rows were measured on RTX 3090 GPUs with a pre-release vLLM 0.32 build. The tile ITL and GSM8K rows used a separate 0.32 candidate build. Engine identity checks are described below; these results do not qualify the final release assembly.

| Measurement | Result |
|---|---|
| Flash-Next 6×127K design | 574.5 tok/s aggregate; 10.78 ms/tok per agent; cold prefill 5,423 tok/s; 0 preemptions |
| 27B TP4 14×127K design (RecoverSSM-off line) | 439.5 tok/s aggregate; 31.79 ms/tok per agent; 0 preemptions |
| Flash-Next, MTP off, 32K follow-up | 0.998 cache-hit ratio; TTFT 5.78 → 0.315 s |
| 27B TP2, MTP off, 32K follow-up | 0.9996 cache-hit ratio; TTFT 18.25 → 0.52 s |
| KV pools | Flash-Next 924,993; 27B TP2 826,689 tokens (measured on 0.32; equal to the earlier pools); 27B TP4 2,012,105 tokens with RecoverSSM on (release bench card PASS), was 1,974,072 on the RecoverSSM-off line |
| 27B tile-on ITL at 4K / 32K / 131K | TP2 19.99 / 21.41 / 25.27 ms; TP4 15.83 / 16.62 / 18.37 ms (RecoverSSM-off line) |
| 27B tile-on GSM8K-200 | 192.0/200 mean |

The FlashInfer **0.7.0.post1** sm_86 FP8 small-q verify tile restores 27B TP4 step-time parity with 0.30. It uses `FLASHINFER_SM8X_FP8_SMALLQ=cta32` and the JIT suffix `_sm8x_smallq_070_v1`. The old untiled 0.32 slowdown figures are superseded. The tile patch and install/proof tooling must accompany the 27B launchers.

### Vision

The release cap is **8 MP (8,388,608 pixels)** across the served recipes, replacing the older 4 MP caps (Flash-Next and 27B), except Nemotron Super VL, which keeps its model-native cap of about 3.4 MP.

27B TP2 serves images up to 8 MP. With the vision-peak option on (`VLLM_MERLIN_VISION_PEAK=1`, the TP2 launcher default), the 50-item TP2 stress sweep's worst minimum free was 806 MiB per card (2026-10-15), above the 524 MiB floor. A separate knob OFF/ON identity check matched tokens and logprobs on 6/6 prompts. 27B TP4 (608-690 MiB free across runs: 690 MiB on 2026-10-15, 608 MiB in the 2026-10-16 mini gate) and Flash-Next (902 MiB) meet the target.

Swift1.5's 2026-10-15 window left 902 MiB free on stage 0; its generated launcher's 2026-10-16 8 MP burst after 8K prefill left 544 MiB minimum free (BF16 draft head, the shipped default), 20 MiB above the 524 MiB floor. Huihui's generated launcher independently measured 902 MiB minimum free. The chunked vision encoder is in the engine and inert at ≤8 MP; a larger cap is deferred to separate qualification.

### Evidence and remaining work

The release-candidate engine and then the merged release-candidate engine were temperature-0 token- and logprob-identical to the pre-release reference on four configurations, with 28/28 documents plus four controls per configuration. A fresh install (2026-10-21) and a from-source build (2026-10-22) then passed on the reference host; the container image is not yet qualified.

Native 262K configurations retain their intended numerics. No shipped profile enables YaRN; a YaRN extension set by hand changes numerics versus the 0.30 releases, and past 262K it needs the 3.0.1 drafter fix. Layout changes and SP can change rounding. Prefix-cache thrash under oversubscription and the upstream JSON-form tool-call parser limitation remain. Two-card Flash-Next is not implemented (it would need a host-RAM expert tier); single-card 27B is tested on the reference host (2026-10-21: 4 MP images, one 262K or two 131K sessions).

### Earlier releases

- Flash-Next: [recipe history](../../models/flash-next/CHANGELOG.md) and [v2.5.3](https://github.com/halt95/qwen38-flash-next-3090s/releases/tag/v2.5.3), including the Huihui twin and v2.5.2 guard idle fix.
- Qwen3.8-27B: [recipe history](../../models/qwen38-27b/CHANGELOG.md) and [v1.3.1](https://github.com/halt95/qwen38-27b-3090s/releases/tag/v1.3.1).
- Swift1.5: [recipe history](../../models/swift1.5/CHANGELOG.md) and [v2.5.1-swift1.5](https://github.com/halt95/Swift1.5-qwen38-flash-next-3090s/releases/tag/v2.5.1-swift1.5).

Historical benchmark cards retain their original release dates and toolchains; 0.30 results are not new 0.32 measurements.
