# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Merlin (fork) environment registry, moved out of vllm/envs.py.

Declarations (TYPE_CHECKING), the fork parsers, the fork getters
(MERLIN_ENV), the fork's runtime-only names (MERLIN_IGNORED) and the
derived compile factors. vllm/envs.py merges them with three hook lines:
``environment_variables.update(MERLIN_ENV)``, ``ignored_factors |=
MERLIN_IGNORED`` and ``add_merlin_compile_factors(factors)``. The Python 0/1
switches share one parser (``_e2_strict_switch``) and the determinism toggles
default to ``SHIPPED_KERNEL_TOGGLE_DEFAULTS``. Imports nothing but the
standard library at module level, so vllm.envs can import it first.
"""

import math
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Runtime lookup is outside graphs. Logging adds captured diagnostic ops;
    # its on-only factor is below. Both values are frozen at construction.
    MERLIN_HY4_DFLY_LOOKUP: bool = False
    MERLIN_HY4_ACCEPT_LOG: bool = False
    MERLIN_QWEN4_DSPINE2_PROBE: bool = False
    MERLIN_QWEN4_DSPINE2_ROW_RULE: bool = True
    # Startup-only scratch warmups; AOT: no. CAPTURE: no. Default off.
    MERLIN_PREFILL_JIT_WARMUP: bool = False
    # (from GitHub PR #26 by
    # brandon-nuttall). Spec-decode Triton kernels skip integer
    # specialisation of their batch-size arguments (num_logits,
    # max_num_tokens), so a new batch size never JIT-compiles a variant
    # mid-serve; with MERLIN_PREFILL_JIT_WARMUP the serving warm-up also runs
    # mixed verify + prefill batches. Same math and order. Read at import.
    # Default ON since 3.0.3.0 ("=0" restores the stock kernels).
    # AOT: no (the kernels run outside compiled graphs). CAPTURE: process-local.
    MERLIN_SPEC_JIT_NOSPEC: bool = True
    # Host-side (after vllm#74290, vllm#74289 and the field copy of vllm#74079)
    # metadata reuse. The QSA indexer cache groups share one decode/prefill
    # split, a reused Mamba/GDN cache group builds no CommonAttentionMetadata,
    # and GDN update_block_table copies its fields without dataclasses.replace.
    # Same values either way. Strict 0/1, default off. Read at builder
    # construction and per build_attn_metadata call.
    # AOT/CAPTURE: no -- host work only; MERLIN_IGNORED.
    MERLIN_HOST_METADATA_REUSE: bool = False
    # DFlash/DFlash2/DSpark
    # sliding-window drafters skip the context-K/V projection of prefill rows
    # no draft step or prefix-cache key can read. Target logits unchanged.
    # Default ON; "=0" stores every row (opt-out and
    # the box A/B arm). AOT: no (host-side row selection). CAPTURE: no.
    MERLIN_DFLASH_PREFILL_WINDOW: bool = True
    # Sliding-window layers keep a second
    # prefix-cache end point this many tokens before the prompt's end, so
    # another question on the same text still hits. 0/unset = off; the launcher
    # sets it for Muse Glimmer. Refused on models with recurrent or short-conv
    # groups. Runtime-only: scheduler bookkeeping and drafter row selection.
    # AOT: no. CAPTURE: no.
    MERLIN_KV_PROMPT_TAIL_TOKENS: int = 0
    # Opt-in prompt-length ceiling (tokens,
    # 0 = off) below which Scheduler._mamba_block_aligned_split skips the
    # partial-tail stop so short prompts prefill in one step instead of
    # (N - hash_block_size) + hash_block_size. Shared-prefix junctions and
    # full Mamba block boundaries stay intact. Scheduler-only.
    # AOT: no. CAPTURE: no.
    MERLIN_MAMBA_SKIP_SHORT_TAIL_TOKENS: int = 0
    # Opt-in idle-only coalesce wait in
    # milliseconds (0 = off, hard cap 2.0 ms) in EngineCoreProc._process_input_queue.
    # Applied only when waking from true idle (nothing running, nothing queued,
    # nothing in batch_queue) on an ADD request; ends immediately when a second
    # request arrives. AOT: no. CAPTURE: no.
    MERLIN_IDLE_BATCH_WAIT_MS: float = 0.0
    # (from GitHub PR #27 by
    # brandon-nuttall). The Qwen 4 PLE short-conv kernels skip
    # Triton's integer specialisation of state_idx_stride (1 for contiguous
    # state indices, the block-table width for a strided column view), so a
    # new stride class never JIT-compiles a variant mid-serve. Same math.
    # Read at import. AOT: no (inside the opaque qwen4_exp_nv_ple_short_conv
    # custom op). CAPTURE: process-local.
    MERLIN_QWEN4_PLE_CONV_NOSPEC: bool = False
    # (from GitHub PR #34 by
    # brandon-nuttall). _causal_conv1d_update_kernel (hybrid GDN / Mamba decode)
    # skips Triton's integer specialisation of ``batch``, so a decode batch of 1
    # or a new multiple of 16 never JIT-compiles a variant mid-serve. Same math.
    # Read at import. AOT: no (inside the opaque Mamba/GDN custom op).
    # CAPTURE: process-local.
    MERLIN_CAUSAL_CONV1D_NOSPEC: bool = False
    # The multimodal budget is computed once per start
    # and handed on, and the longest video is computed. Default 0 = every process
    # computes it and searches the length, as before.
    # AOT: no; CAPTURE: no -- the numbers are the same, in MERLIN_IGNORED.
    MERLIN_MM_BUDGET_ONCE: bool = False
    # 1 = the MTP four-card draft
    # head uses the PP group's NCCL communicator instead of building a second
    # one. Default 0. AOT: no; CAPTURE: no -- the exchange stays outside every
    # graph and moves the same tensors, in MERLIN_IGNORED.
    MERLIN_FOUR_CARD_HEAD_PP_COMM: bool = False
    # AOT/CAPTURE: draft graphs include the kernel and pair exchange.
    # Both switches are strict 0/1, default off, and hashed (not ignored).
    VLLM_MERLIN_DRAFT_HEAD_KERNEL: bool = False
    VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD: bool = False
    # Flash-Next / Swift1.5 MTP with the four-card draft head: the FULL
    # draft graphs end before the head and replay in split steps
    # (vllm.merlin.draft_body_graph). Strict 0/1, default off. AOT: no (same
    # compiled modules). CAPTURE: process-local, so it is in MERLIN_IGNORED.
    MERLIN_FOUR_CARD_DRAFT_GRAPHS: bool = False
    # Inkling2 sm86 dense projections. Strict 0/1, default off.
    # AOT/CAPTURE: yes -- changes projection dispatch; keep in compile factors.
    MERLIN_INKLING2_SM86_GEMV: bool = False
    # Inkling2 PCIe IPC all-reduce on
    # P2P-capable TP2/TP4 rows. Strict 0/1, default off. AOT: no -- all-reduce
    # runs inside opaque custom ops; CAPTURE: yes -- swaps the captured
    # collective, so it is in MERLIN_IGNORED and added to compile factors only
    # while on (off keeps the stock key).
    MERLIN_INKLING2_PCIE_IPC_AR: bool = False
    # NVLink-pair all-reduce (TP2 FlashInfer
    # IPC / TP4 pair reduce). Strict 0/1, default off. AOT: no -- all-reduce runs
    # inside opaque custom ops; CAPTURE: yes -- swaps the captured collective, so
    # it is in MERLIN_IGNORED and added to compile factors only while on (off
    # keeps the stock key).
    MERLIN_NVLINK_PAIR_AR: bool = False
    # Path of a calibrated FP8 KV scale sidecar
    # (tools/inkling2_kv_calibrate.py). Empty (default) = unit scale, the stock
    # kernels. AOT: no -- attention runs outside compiled regions; CAPTURE: yes --
    # the scales are kernel launch arguments, so it is in MERLIN_IGNORED and added
    # to compile factors only while set (unset keeps the stock key).
    MERLIN_INKLING2_KV_SCALES: str = ""
    # "pinned" (default) seeds the
    # PCIe IPC all-reduce tune file from the shipped tactic table when its
    # fingerprint matches exactly; "fresh" sets the tune file aside and
    # re-measures. AOT: no; CAPTURE: no -- it picks tactics before graph
    # capture and changes no compiled op, so it is in MERLIN_IGNORED.
    MERLIN_PCIE_IPC_TUNE: str = "pinned"
    # (GitHub PR #20) - 1 = key the PCIe IPC
    # tune file on the group's ordered PCI bus ids too (a slot-reordered group
    # re-tunes instead of loading another order's tactics). Default 0. AOT: no;
    # CAPTURE: no -- tactic choice before capture, in MERLIN_IGNORED.
    MERLIN_PCIE_IPC_TUNE_BUS_IDS: bool = False
    # Start from the recorded kernel tuning in
    # MERLIN_KERNEL_PINS_FILE (vllm/merlin/kernel_pins.py). AOT: yes, the file's
    # digest, only when on. CAPTURE: process-local.
    MERLIN_KERNEL_PINS: bool = False
    MERLIN_KERNEL_PINS_FILE: str = ""
    # Name code by content, not by
    # folder (vllm/merlin/portable_compile_key.py). AOT: yes, only when on.
    MERLIN_PORTABLE_COMPILE_KEY: bool = False
    # 1 = give FlashInfer's PCIe IPC
    # workspace the gloo CPU group, so no TP NCCL communicator is created for
    # its setup. Default 0. AOT: no; CAPTURE: no -- in MERLIN_IGNORED.
    MERLIN_PCIE_IPC_CPU_SETUP: bool = False
    # Opt-in minimum token capacity for
    # FlashInfer's PCIe IPC all-reduce workspace (0 = off, uses the larger of
    # capture_sizes[-1] and eager_decode_tokens). Setting e.g. 512 sizes the
    # IPC workspace to cover short eager prefills while leaving capture sizes,
    # tune_batches and the tune cache key unchanged. AOT: no; CAPTURE: no.
    MERLIN_PCIE_IPC_MAX_TOKENS: int = 0
    # graph/sampler identity, conservatively hashed.
    MERLIN_INKLING2_DRAFT: str = "off"
    # API-server request limits only. AOT: no. CAPTURE: no.
    MERLIN_GENERATIVE_SCORING_MAX_ITEMS: int = 32
    MERLIN_GENERATIVE_SCORING_MAX_TOKENS: int = 32768
    # Lower-peak eager Qwen3 vision tower (exactly "1"; default off).
    # AOT: no -- eager tower dispatch; compiled vision blocks keep the plain path.
    # CAPTURE: no -- metadata-only encoder graphs keep the plain path.
    VLLM_MERLIN_VISION_PEAK: bool = False
    # Prompt scoring runs eagerly after forward, outside AOT and CUDA graphs.
    VLLM_MERLIN_PROMPT_LOGPROBS_CHUNK_SIZE: int = 256
    # API server: /health answers 503 after this many seconds without an
    # EngineCore step while requests are in flight; 0 = off.
    VLLM_MERLIN_HEALTH_STALL_S: int = 120
    # API-server chat rendering: comma-separated added
    # tokens that sanitize_control_tokens also encodes as text in client content,
    # on top of Transformers' own control set. Empty = Transformers' set only.
    # The Ornith launcher sets the six FIM tokens. AOT: no. CAPTURE: no.
    VLLM_MERLIN_EXTRA_CONTROL_TOKENS: str = ""
    # API-server tokenizer shim: accelerate HF fast tokenizers using the hybrid
    # Rust `_rust_merlin_tokenizer` extension (`fastokens` for encode,
    # `tokenizers` v1.0 for decode/DecodeStream, `0.23.x` fallback for offsets
    # and mutations), bypassing `maybe_make_thread_pool` deep-copies.
    # AOT: no. CAPTURE: no.
    VLLM_MERLIN_RUST_TOKENIZER: bool = False
    VLLM_MERLIN_PROMPT_LOGPROBS_TENSOR_BUDGET_MIB: int = 384
    # Host MiB the scheduler lets retained prompt scores occupy at once, counted
    # as the preallocated result of every tensor-parallel rank at pinned-
    # allocator sizes; the bytes return when the scores are handed to the
    # output. A request over what is left waits (scoring requests are served in
    # queue order), one over the whole budget runs alone. The frontend's decoded
    # copy is not counted. 0 = off: the scoring path is unchanged. No compiled
    # or captured operations.
    VLLM_MERLIN_PROMPT_LOGPROBS_HOST_BUDGET_MIB: int = 0
    # AOT: no -- eager tower dispatch, outside compiled decoder regions.
    # CAPTURE: no -- metadata-only encoder graphs keep the plain path.
    # Both controls are runtime-only (MERLIN_IGNORED); A/B arms reuse AOT caches.
    VLLM_MERLIN_VISION_CHUNK_ROWS: int = 8192
    VLLM_MERLIN_VISION_CHUNK_MIN_PIXELS: int = 8_388_608
    VLLM_E2_QSA_LOGITS_GRANULE_MB: int = 0
    # Prefix-cache thrash fixes for hybrid (Mamba/GDN) models, default ON; see
    # vllm/v1/core/cache_thrash.py. Cost-aware admission: seconds a young cold
    # miss may be parked behind waiting resident hits (0 = strict arrival
    # order). Coherent yields: need-sized, session-coherent yields (strict
    # "0"/"1"; "0" restores the old one-pin-at-a-time yields). AOT: no.
    # CAPTURE: no -- scheduler-side admission order and yield policy only.
    VLLM_E2_SCHED_MISS_DEFER_S: int = 120
    VLLM_E2_SCHED_COHERENT_YIELD: bool = True
    # V2 runner + PP + async scheduling: cap the decode rows of one step
    # at ceil(decoding requests / pp_size), deferring the rest by one step, so
    # the pp_size decode microbatches stay balanced instead of keeping the split
    # admission gave them (e.g. 7/1). Strict "0"/"1", default off. AOT: no.
    # CAPTURE: no -- scheduler-side step composition only.
    VLLM_MERLIN_PP_DECODE_BALANCE: bool = False
    # PP decode microbatch trace: every N scheduler steps the
    # async scheduler logs the decode rows each of those steps scheduled (0 for
    # an empty step), so a [8, 0] serial split reads apart from a balanced
    # [4, 4] one. Non-negative decimal integer; 0 (default) records nothing.
    # AOT: no. CAPTURE: no -- a log line from the scheduler's step output only.
    VLLM_MERLIN_PP_DECODE_TRACE: int = 0
    # Strict bounded strings: compile the tag without the character budget and apply
    # the bound from a per-tokenizer length table (vllm/merlin/strict_length_table.py).
    # Strict "0"/"1", default on; masks equal the budgeted grammar's. AOT: no.
    # CAPTURE: no -- engine-core grammar masks only.
    VLLM_MERLIN_STRICT_LENGTH_TABLE: bool = True
    # Per-step grammar timing (vllm/merlin/grammar_step_diag.py): accept, trim and
    # mask fill wall time per request and row, five step timestamps and the GPU gap
    # between forward end and sampling, written as NDJSON. Strict "0"/"1", default
    # off. AOT: no. CAPTURE: no -- host timing and CUDA events outside graphs.
    VLLM_MERLIN_GRAMMAR_STEP_DIAG: bool = False
    # Step timestamps on every rank (vllm/merlin/step_stamps.py): host clock
    # and one CUDA event at six points of a step, for up to this many steps per run,
    # written as NDJSON once the engine is idle. A whole number, default 0 (off).
    # AOT: no. CAPTURE: no -- host clock and CUDA events outside graphs.
    MERLIN_STEP_STAMPS: int = 0
    # Strict tool calls cap every whitespace run their grammar allows at this many
    # characters (vllm/tool_parsers/structural_tag_registry.py): between parameters
    # and in JSON values. A whole number from 1 to 128 (STRICT_WS_CAP_MAX), default
    # 64; the cap bounds the per-request parser memory and fill time of a run, so it
    # cannot be turned off (0 is a boot error). Above 128, xgrammar 0.2.8's masks
    # admit a token its matcher then refuses. AOT: no. CAPTURE: no -- tool-call
    # grammar text only.
    VLLM_MERLIN_STRICT_WS_CAP: int = 64
    # Slow-fill guard (vllm/merlin/strict_stall_guard.py): a tool-call request's
    # mask fills of at least VLLM_MERLIN_STRICT_STALL_FLOOR_MS of CPU count over its
    # last VLLM_MERLIN_STRICT_STALL_WINDOW fills; at VLLM_MERLIN_STRICT_STALL_BUDGET_MS
    # the request ends with an error. Strict "0"/"1", default on. AOT: no.
    # CAPTURE: no -- engine-core timing only.
    VLLM_MERLIN_STRICT_STALL_GUARD: bool = True
    VLLM_MERLIN_STRICT_STALL_FLOOR_MS: int = 300
    VLLM_MERLIN_STRICT_STALL_BUDGET_MS: int = 5000
    VLLM_MERLIN_STRICT_STALL_WINDOW: int = 64
    # Decode-first step budget: running decoders' tokens are
    # reserved before prefill chunks are sized, so a decoder behind a long
    # prefill still gets its step. Strict "0"/"1", default off. AOT: no.
    # CAPTURE: no -- scheduler-side step composition only.
    VLLM_MERLIN_DECODE_FIRST: bool = False
    # Prefill runs (vllm/merlin/prefill_runs.py): while sessions decode, a long
    # prefill advances in runs of CHUNKS full chunks of CHUNK_TOKENS, then
    # yields a decode-only window sized from DECODE_SHARE and the TICK_COSTS
    # constants ("prefill tick ms,decode round ms,fill ticks"). Strict
    # "0"/"1", default off. AOT: no. CAPTURE: no -- scheduler-side step
    # composition only.
    VLLM_MERLIN_PREFILL_RUNS: bool = False
    # Prefill balance (vllm/merlin/prefill_balance.py): inside the prefill
    # runs, on a step with no decoder, the chunk is water-filled across
    # running prefills so a lagging prompt catches up. Strict "0"/"1", default
    # on. AOT: no. CAPTURE: no -- scheduler-side step composition only.
    VLLM_MERLIN_PREFILL_BALANCE: bool = True
    # Minimum long-prefill-threshold slices per chunk required for
    # prefill_balance to activate (integer >= 2, default 8; set 4 to opt in on
    # 2,048-chunk / 512-lpt lanes). Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_PREFILL_BALANCE_MIN_SLICES: int = 8
    VLLM_MERLIN_PREFILL_RUNS_CHUNKS: int = 16
    VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS: int = 1024
    VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE: float = 0.30
    VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS: tuple[float, float, float] = (139.0, 25.0, 1.0)
    # Aging bound of a long prefill kept behind short ones, in run lengths:
    # after N x CHUNKS such steps it takes one run ahead of them. 0 (default):
    # no bound. AOT: no. CAPTURE: no -- scheduler-side step composition only.
    VLLM_MERLIN_PREFILL_RUNS_AGE: int = 0
    # Prompt tokens a step may
    # take while no session decodes (a whole multiple of CHUNK_TOKENS; the
    # budget must hold it). 0 (default): CHUNK_TOKENS on every step. AOT: no.
    # CAPTURE: no -- scheduler-side step composition only.
    VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS: int = 0
    # Compile-cache fault guard, default on; exactly "0" disables. After
    # a sticky CUDA fault the run's compile cache dirs are marked, and the next
    # boot moves a marked dir to .merlin-quarantine/ and recompiles; AOT
    # artifacts carry a sha256 sidecar. AOT: no (never a cache-key factor).
    # CAPTURE: no.
    VLLM_MERLIN_COMPILE_CACHE_GUARD: bool = True
    # QSA indexer selection scratch in the memory-profile run (a port
    # of vllm#60490): off (default) | reserve (one transient
    # allocation of the bound) | workspace (the logits + top-k part lives in
    # the shared MRV2 workspace, which serving then slices) | graph (workspace,
    # and captured decode graphs take their logits there too). KV capacity
    # moves; outputs do not. AOT: no. CAPTURE: graph only (the graphs hold the
    # workspace address, as their MoE caches do); the others never touch capture.
    VLLM_MERLIN_QSA_SCRATCH: str = "off"
    # QSA indexer rotary in FP32 (vllm#73791): "1" gives the indexer an
    # FP32 copy of the trig table (+256 MiB per GPU at 1,048,576 positions; it
    # comes out of free memory under a fixed --kv-cache-memory) and rounds Q/K
    # once. The sines and cosines are the BF16 table's values widened, so they
    # keep its rounding. Changes which blocks are selected: tokens can differ.
    # AOT: no (the indexer is behind an opaque op). CAPTURE: no (the table is
    # built at model init). Runtime-only (MERLIN_IGNORED). Default off.
    VLLM_MERLIN_QSA_ROPE_FP32: bool = False
    # Drafter MoE profile forwards at startup (exactly "0" skips them; any
    # other value runs them). Host-side dummy forwards in the memory-profiling
    # window only: AOT: no. CAPTURE: no. Runtime-only (MERLIN_IGNORED).
    VLLM_SPEC_PROFILE_SHAPES: bool = True
    # Profiling-teardown KV retention check (vllm/v1/worker/gpu/cudagraph_utils.py):
    # "1" turns the boot abort into a warning; default "0" aborts. AOT: no.
    # CAPTURE: no. Runtime-only (MERLIN_IGNORED).
    MERLIN_ALLOW_PROFILING_KV_RETENTION: bool = False
    # Host-RAM KV tier (vllm/merlin/kv_host_tier.py): GiB of host memory PER
    # RANK, 0 = off (the default). A positive value makes the engine configure
    # MerlinKVHostTierConnector (a write-back SimpleCPUOffload) itself. Strict
    # non-negative integer. AOT: no -- the connector's per-layer hooks are
    # no-ops and the tier's KVTransferConfig is left out of the config hash.
    # CAPTURE: no -- no op enters the forward. Runtime-only (MERLIN_IGNORED).
    MERLIN_KV_HOST_TIER_GIB: int = 0
    # Host admission policy for new copies, "off"/"lru" (plain
    # LRU, the default) or "slru" (byte-weighted probation/protected);
    # validated by kv_host_tier_policy.admission_mode. Runtime-only.
    MERLIN_KV_HOST_TIER__ADMISSION: str | None = None
    # NVMe KV tier (vllm/merlin/kv_disk_tier.py): an L3 under the
    # host-RAM tier. GiB of disk PER RANK, 0 = off (the default); needs
    # MERLIN_KV_HOST_TIER_GIB > 0 and MERLIN_KV_DISK_TIER_DIR. The rest are
    # its knobs (``kv_disk_tier.DiskTierConfig``). Runtime-only
    # (MERLIN_IGNORED): scheduler/worker connector bookkeeping and host file
    # I/O; nothing enters the forward, compiled artifacts or graphs.
    MERLIN_KV_DISK_TIER_GIB: int = 0
    MERLIN_KV_DISK_TIER_DIR: str | None = None
    MERLIN_KV_DISK_TIER__PERSIST: bool = True
    MERLIN_KV_DISK_TIER__MODE: str = "rw"
    MERLIN_KV_DISK_TIER__WRITE_GIB_PER_DAY: float = 200.0
    MERLIN_KV_DISK_TIER__WRITE_RATE_MAX_GBPS: float = 0.0
    MERLIN_KV_DISK_TIER__PRUNE: bool = False
    MERLIN_KV_DISK_TIER__BOOT_PROBE: bool = False
    MERLIN_KV_DISK_TIER__VERIFY: bool = True
    MERLIN_KV_DISK_TIER__SPILL_WINDOW_GIB: float = 2.0
    MERLIN_KV_DISK_TIER__READ_THREADS: int = 2
    MERLIN_KV_DISK_TIER__WRITE_THREADS: int = 1
    MERLIN_KV_DISK_TIER__FILL_TIMEOUT_S: float = 30.0
    MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S: float = 30.0
    MERLIN_KV_DISK_TIER__ALLOW_BUFFERED: bool = False
    MERLIN_KV_DISK_TIER__NS_SALT: str | None = None
    MERLIN_KV_DISK_TIER__RESERVE_GIB: float = 16.0
    # fused disk->RAM->GPU restore for the head-of-queue request, and
    # GDN endpoint compaction on disk. Both sub-switches default off, need
    # the disk tier on, and are runtime-only like the rest of the family.
    MERLIN_KV_DISK_TIER__FUSED: bool = False
    MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS: int = 2
    MERLIN_KV_DISK_TIER__FUSED_WINDOW: int = 4
    MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS: int = 4
    MERLIN_KV_DISK_TIER__COMPACT: bool = False
    MERLIN_KV_DISK_TIER__COMPACT_STRICT: bool = False
    MERLIN_KV_DISK_TIER__COMPACT_AUDIT: bool = False
    # Write-back pacing: copy credits, admission escape steps, the
    # restores-in-flight cap and units assembling at once (see the getters).
    # Runtime-only: scheduler-side copy issue.
    MERLIN_KV_HOST_TIER__COPY_CREDITS: int = 32
    MERLIN_KV_HOST_TIER__ESCAPE_STEPS: int = 8
    MERLIN_KV_HOST_TIER__N_RESTORE: int = 2
    MERLIN_KV_HOST_TIER__MAX_ASSEMBLING: int = 8
    # Demotion-direction DMA credits (rows; default 64 when neither this nor
    # COPY_CREDITS is set, else the COPY_CREDITS value) and an optional byte
    # cap per rank in MiB (0 = rows only). Runtime-only: scheduler-side copy
    # issue.
    MERLIN_KV_HOST_TIER__COPY_CREDITS_D: int = 64
    MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB: int = 0
    MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS: int = 0
    # Keep a published successor's predecessor as its fallback restore
    # point (host eviction order only; 0/unset = off). Runtime-only.
    MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY: bool = False
    # A walk-met block owned by more than one restore unit is copied as a
    # lone row; 1 = on, 0/unset = the owners' union as one unit. Runtime-only:
    # scheduler-side write-back selection.
    MERLIN_KV_HOST_TIER__SHARED_ROW_LONE: bool = False
    # Room-plan cap (default 0 = off): at most this many
    # host eviction plans (``UnitTable.plan``) per write-back walk; past it
    # the walk stops and the rest waits for the next step (a lone victim is
    # never dropped for the cap). Runtime-only: scheduler-side write-back
    # selection.
    MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP: int = 0
    # Room plan-ahead (default off): a write-back walk's first short
    # host room for a unit copy plans once for the walk's credit look-ahead,
    # falling back to the copy's own need. Runtime-only: scheduler-side
    # host eviction.
    MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD: bool = False
    # Host eviction takes free-pool duplicates (the GPU still holds every
    # row) before host-only units; 1 = on (the default), 0 = the order
    # without it. Runtime-only: scheduler-side host eviction order.
    MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST: bool = True
    # Host eviction takes a copy whose GPU pages are reused next only when
    # nothing else frees a row, and never for pages reused later; units in
    # progress count a page they share once. 1 = on, 0/unset = off (the
    # default). Acts only with EVICT_DUPLICATES_FIRST on. Runtime-only:
    # scheduler-side host eviction order and write-back selection.
    MERLIN_KV_HOST_TIER__EVICT_NEAR_DUPLICATES_LAST: bool = False
    # Host eviction takes the units requests in the waiting queue will use
    # last, the furthest back first; 1 = on (the default), 0 = the order
    # without it. Runtime-only: scheduler-side host eviction order.
    MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST: bool = True
    # Duplicates first also guards a unit evicted early on its required keys
    # that only the GPU holds (the draw hold, the walk's reach, the forced
    # re-copy), not only on its early-freed keys; 1 = on (the default), 0 =
    # the early keys only. Acts only with EVICT_DUPLICATES_FIRST on.
    # Runtime-only: scheduler-side write-back and admission order.
    MERLIN_KV_HOST_TIER__GUARD_REQUIRED_KEYS: bool = True
    # A waiting restore's copy starts on any step a restore slot is free,
    # bounded by the parked loads ahead of the seats; 1 = on, 0/unset = off
    # (the default). Runtime-only: scheduler-side admission order.
    MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP: bool = False
    # The restore copy budget is COPY_CREDITS rows per restore slot; 1/unset
    # = on (the default), 0 = COPY_CREDITS for all restores. Runtime-only:
    # scheduler-side copy issue.
    MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT: bool = True
    # A freed running seat is held (once, bounded) for the seat-queue head
    # whose restore copy is in flight; 1 = on (acts only with
    # RESTORE_START_ANY_STEP on), 0/unset = off (the default). Runtime-only:
    # scheduler-side admission order.
    MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD: bool = False
    # Seconds a rank waits for the host-wide arena lock before it stops with an
    # error naming the lock file; positive integer, unset = the module default
    # (kv_host_tier.ARENA_LOCK_TIMEOUT_S). Runtime-only: boot-time host wait.
    MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S: int | None = None
    # Shared arena lock file path override (vllm/merlin/kv_host_tier.py);
    # absolute path on storage shared across containers, unset = default
    # /tmp/merlin-kv-host-tier.lock. Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_KV_HOST_TIER_LOCK_PATH: str | None = None
    # Escape hatch allowing the host tier in an unconstrained container without
    # MERLIN_KV_HOST_TIER_LOCK_PATH (single-container hosts only); strict 0/1,
    # default off. Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_KV_HOST_TIER_CONTAINER_OK: bool = False
    # NemoChonk: admit the unvalidated pipeline- / expert-parallel
    # layouts for validation rows (TP only otherwise). Strict 0/1, default off.
    # Boot-time refusal gate only: AOT: no. CAPTURE: no.
    MERLIN_NEMOCHONK_PP_EP: bool = False
    # NemoChonk: sm_8x GDP decode on upstream's FLA Householder
    # expansion instead of the fused sm_86 step (vllm.merlin.nemochonk.gdp_sm86).
    # Strict 0/1, default off. AOT: no (inside the opaque GDP mixer op).
    # CAPTURE: process-local.
    MERLIN_NEMOCHONK_GDP_FLA: bool = False
    # NemoChonk: sm_8x exact no-expansion GDP prefill (query-only
    # chunk_fwd_o + folded loads in vllm.merlin.nemochonk.gdp_prefill_sm86,
    # bit-identical to the FLA expansion). Strict 0/1, default off; the
    # launcher sets it on the 4 x RTX 3090 rows.
    # AOT: no (inside the opaque GDP mixer op). CAPTURE: no (prefill, eager).
    MERLIN_NEMOCHONK_GDP_PREFILL: bool = False
    # NemoChonk DCP=2 decode exchanges, set only by the lane
    # (DCP_COMM=a2a2 / ipc, DCP_SELECT=fused), strict 0/1, default off:
    # QFUSE = the attention query heads ride the indexer candidate all-gather
    # (dcp_qfuse_sm86); IPC = that all-gather (and a stock NCCL a2a combine) on
    # CUDA IPC peer buffers (dcp_ipc_sm86); FUSED_SELECT = the exact candidate
    # re-selection as one Triton kernel (dcp_topk_sm86.select_gathered). All
    # bit-identical to off. AOT: no (inside the opaque indexer / attention ops).
    # CAPTURE: process-local.
    MERLIN_NEMOCHONK_DCP_QFUSE: bool = False
    MERLIN_NEMOCHONK_DCP_IPC: bool = False
    MERLIN_NEMOCHONK_DCP_FUSED_SELECT: bool = False
    # NemoChonk: at a singleton batch (c1) the PP1 target
    # verify rows and the MTP head rows both split their BF16 lm_head over the
    # two PP stages (vllm.merlin.nemochonk.split_head). Needs VLLM_MERLIN_FOUR_
    # CARD_DRAFT_HEAD=1 and --enable-batch-sharded-sampling. Strict 0/1, default
    # off. AOT: no. CAPTURE: no (PP exchanges stay outside the FULL body graphs).
    MERLIN_NEMOCHONK_C1_HEAD: bool = False
    # NemoChonk sm_8x indexer prefill logits kernel: stack (default;
    # the 4 heads of BLOCK_M query rows in one MMA, each key tile loaded and
    # decoded once, the head sum in the BLOCK_M=1 kernel's order: logit bits
    # and top-k equal to rows1 on the 3090, box 12-18), tiled (BLOCK_M rows
    # scored one by one with the BLOCK_M=1 ops) or rows1 (the BLOCK_M=1
    # kernel), both for A/B. AOT: no. CAPTURE: no (prefill, eager).
    MERLIN_NEMOCHONK_IDX_PREFILL: str = "stack"
    # Query rows per program of the stack/tiled indexer prefill: 0 = default
    # (stack 16; tiled autotunes 16/32 on CUDA; 16 under the Triton
    # interpreter), or 1-64 (power of 2).
    MERLIN_NEMOCHONK_IDX_BLOCK_M: int = 0
    # NemoChonk sm_8x indexer prefill under DCP > 1: logits rows as wide
    # as this rank's share of the context, not all of it (same ids; the top-k
    # then selects more rows at a time). Strict 0/1, default off; the launcher
    # sets it on the 4 x RTX 3090 rows. AOT: no. CAPTURE: no (prefill, eager).
    MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH: bool = False
    # NemoChonk MTP on prompt chunks that draft nothing: write the
    # drafter's cache only, skip its index search and attention (same cache
    # bytes). Strict 0/1, default off. AOT: no. CAPTURE: no (prefill, eager).
    MERLIN_NEMOCHONK_MTP_PREFILL_KV: bool = False
    # NemoChonk (from GitHub #67 by brandon-nuttall, Apache-2.0):
    # sm_86 FP16-folded E4M3 indexer scoring bundle (USE_F16=True, ragged
    # BLOCK_N=128, paged slots=1024 / num_stages=3; sparse_mqa num_stages=2 with block_h=64).
    # Strict 0/1, default off. AOT: no (Triton kernels inside opaque custom
    # ops). CAPTURE: process-local.
    MERLIN_NEMOCHONK_INDEXER_F16: bool = False
    # NemoChonk (from GitHub #68 by brandon-nuttall, Apache-2.0):
    # sm_86 FP8 sparse_mqa BLOCK_N=64 when block_h == 64 (changes online
    # softmax tile reduction rounding; requires FP64 + KLD gate).
    # Strict 0/1, default off. AOT: no (Triton kernel inside opaque custom
    # op). CAPTURE: process-local.
    MERLIN_NEMOCHONK_SPARSE_MQA_BN64: bool = False
    # NemoChonk (from GitHub #67 by brandon-nuttall, Apache-2.0): sm_86 top-k fast path
    # (merlin_nemochonk_persistent_topk: full shared-memory escalation before
    # exact_rows_topk_kernel fallback and two-pass prefill_hist_topk_kernel for
    # num_rows >= 64). Strict 0/1, default off. Bit-identical output on
    # NaN-free fp32 scores. AOT: no (opaque indexer op). CAPTURE: process-local.
    MERLIN_NEMOCHONK_TOPK_FAST: bool = False
    # NemoChonk sm_8x indexer decode rows: native ([B, next_n], the
    # default; K tile shared by the MTP verify rows, DCP1 and DCP2) or flat
    # (upstream's one row per query token, the baseline A/B arm). Set by the
    # lane (IDX_DECODE / LEVER1). AOT: no. CAPTURE: process-local (builder).
    MERLIN_NEMOCHONK_IDX_DECODE: str = "native"
    # NemoChonk Lever #6: TP2 paired MoE PCIe IPC all-reduce (6a),
    # fused SM86 wide-residual all-reduce (6b) and side-stream shortcut-MoE
    # overlap (6c). Strict 0/1, default off. On-only compile factors.
    MERLIN_NEMOCHONK_PAIR_REDUCE: bool = False
    MERLIN_NEMOCHONK_FUSED_AR_WIDE: bool = False
    MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP: bool = False
    MERLIN_NEMOCHONK_OVERLAP_PROLOGUE_ONLY: bool = False
    # NemoChonk Lever #5: DCP > 1 in-place draft decode metadata
    # updates in the sm_8x indexer and sparse-MQA builders (bitwise identical
    # to off). Strict 0/1, default off. AOT: no (metadata builders only).
    # CAPTURE: process-local (draft graphs).
    MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS: bool = False
    # NemoChonk Lever #5: standalone post-verify tail CUDA graph
    # and PP0 deferred RecoverSSM commit graphs (bitwise identical to eager).
    # Strict 0/1, default off. AOT: no (post-sampling). CAPTURE: no for the
    # compiled forward graphs (separate process-local tail graphs).
    MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH: bool = False
    # NemoChonk mixed draft widths in one decode batch: with native
    # rows the sm_8x indexer builder keeps every request with q <= next_n as a
    # decode row (padded to the widest) instead of splitting at the first width
    # change (the rest would take the indexer prefill path). Forced on by a
    # dynamic MTP schedule (ADAPTIVE_MTP=1); strict 0/1, default off for fixed
    # K. Set by the lane (MIXED_DECODE_WIDTHS). AOT: no. CAPTURE: process-local
    # (host metadata builder).
    MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS: bool = False
    # NemoChonk: PyTorch frees its unused blocks while 200 MiB of the card are
    # still free, not when an allocation fails (vllm/merlin/nemochonk/memory_cap.py).
    # Strict 0/1, default on; other models never read it. AOT: no. CAPTURE: no
    # (set after capture).
    MERLIN_NEMOCHONK_MEMORY_CAP: bool = True
    # NemoChonk TP2 x PP2: one block size for the prefill's residual buffers,
    # taken once at start-up (same file). Strict 0/1, default on. AOT: no.
    # CAPTURE: no (after capture).
    MERLIN_NEMOCHONK_RESIDUAL_BLOCKS: bool = True
    # Load-time per-channel INT8 Marlin W8A16
    # for NemoChonk dense trunk (GDP + shared/dense FFN) and lm_head, each
    # strict 0/1, default off; on-only compile factors (off keeps base key).
    MERLIN_NEMOCHONK_W8A16_TRUNK: bool = False
    MERLIN_NEMOCHONK_W8A16_LM_HEAD: bool = False
    # INT8 activations (Humming) instead of
    # 16-bit ones for the INT4 / INT8 layers of a Muse Glimmer pack, per layer
    # group (merlin/muse_glimmer_quant.py); each strict 0/1, default off; on-only
    # compile factors (off keeps the base key). A missing kernel stops the start.
    MERLIN_MUSE_INT8_ACT_MLP: bool = False
    MERLIN_MUSE_INT8_ACT_ATTN: bool = False
    MERLIN_MUSE_INT8_ACT_HEAD: bool = False
    # Idle streaming-input sessions release their KV blocks after
    # MERLIN_STREAMING_IDLE_EVICT_S seconds parked (vllm/merlin/streaming_idle.py);
    # strict 0/1, default on. Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_STREAMING_IDLE_EVICT: bool = True
    MERLIN_STREAMING_IDLE_EVICT_S: int = 30
    # A streaming-input session closed by its client (end of input) takes no
    # grace pin: its blocks go back to the pool at the close
    # (vllm/merlin/streaming_idle.py); strict 0/1, default on. Runtime-only:
    # AOT: no. CAPTURE: no.
    MERLIN_STREAMING_CLOSE_RELEASE: bool = True
    # DEBUG ONLY: the tier census (unit directory, proofs, histograms and the
    # per-request "tier return" lines a test run reads); 0/unset = off. The
    # per-rank store-copy timings behind the copy-cost metric
    # (vllm:merlin_kv_host_tier_copy_ms_per_block) are collected whenever the
    # tier is on, whatever this knob says: one pooled CUDA event pair per
    # store batch, with no extra synchronisation.
    # Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_KV_HOST_TIER_CENSUS: bool = False
    # Debug copy-thread synchronization and hashing only. AOT: no. CAPTURE: no.
    MERLIN_KV_HOST_TIER__VERIFY_RESTORE: bool = False
    # DEBUG ONLY: KV tier diagnosis log lines (FGPC junction publish / pop,
    # first-turn cached tokens, host eviction victims with the host row
    # split); 0/unset = off, and nothing else changes. Runtime-only: AOT: no.
    # CAPTURE: no.
    MERLIN_KV_TIER_DIAG: bool = False
    # Twin shadow: a duplicate-key GPU twin shadowed by one other canonical
    # twin is neither copied nor protected; 1 = on (the launcher sets it for
    # Inkling: an agent swarm's shared-prompt twins re-copied each other and
    # stalled the write-back walk), 0/unset = off (every DIRTY twin is copied
    # and protected). Runtime-only: scheduler-side write-back
    # selection and admission. AOT: no. CAPTURE: no.
    MERLIN_KV_TIER_TWIN_SHADOW: bool = False
    # Host eviction under EVICT_DUPLICATES_FIRST, among units used once: 1 = on
    # (the default), newest first after the first reuse, so the head of a flood
    # larger than the host cache is still there when it returns; 0 = oldest first,
    # so a new session keeps its copy among prompts that never come back (the
    # launcher sets it for Muse Glimmer). Runtime-only: scheduler-side host
    # eviction order. AOT: no. CAPTURE: no.
    MERLIN_KV_TIER_SCAN_NEWEST_FIRST: bool = True
    # Host-tier index tuning, both default off. ADMISSION_INDEX:
    # build the shared-prefix admission index (``AdmissionPrefixIndex``); off,
    # admission runs the reference finders. GC_FREEZE: once the scheduler's
    # KV tier is mounted and its first steps ran, ``gc.freeze()`` moves every
    # surviving object to the permanent generation so full collections stop
    # rescanning the tier's long-lived tables, and the gen-2 threshold rises
    # from 10 to 1000. Runtime-only: scheduler-side
    # Python only. AOT: no. CAPTURE: no.
    MERLIN_KV_TIER_ADMISSION_INDEX: bool = False
    MERLIN_KV_TIER_GC_FREEZE: bool = False
    # Host-tier step-cost, all default off:
    # DEFER_CLAIM: defer UnitTable.claim_waiting until a request stays waiting;
    # FAMILY_LOOKUP: 5-family coalesced lookup in kv_tier_lookup._resolve.
    # Runtime-only: scheduler-side Python only. AOT: no. CAPTURE: no.
    MERLIN_KV_TIER_DEFER_CLAIM: bool = False
    MERLIN_KV_TIER_FAMILY_LOOKUP: bool = False
    # Inkling step-cost write-back / planner step-cost switches,
    # all default off (exact reference parity under
    # MERLIN_KV_TIER_STEPCOST_PARITY=1). Runtime-only: scheduler-side
    # Python only. AOT: no. CAPTURE: no.
    MERLIN_KV_TIER_DIRTY_VICTIMS: bool = False
    MERLIN_KV_TIER_WALK_HUB_DIRTY: bool = False
    MERLIN_KV_TIER_INCR_CANDIDATES: bool = False
    MERLIN_KV_TIER_EVENT_SELECT_SKIP: bool = False
    # Inkling answer units: a finished Inkling request also
    # records a host-tier restore unit at the end of its answer, so a
    # follow-up turn restores the answer tokens too (kv_host_tier_answer);
    # 1 = on, 0/unset = off (the 3.0.3.0 stage 8 prompt resend boundary).
    # Runtime-only: scheduler-side keying and unit recording. AOT: no.
    # CAPTURE: no.
    MERLIN_KV_TIER_INKLING_ANSWER_UNITS: bool = False
    # Inkling allocation fast paths, all
    # default off (exact reference parity under
    # MERLIN_KV_TIER_STEPCOST_PARITY=1). Runtime-only: scheduler-side
    # Python only. AOT: no. CAPTURE: no.
    MERLIN_KV_TIER_SCONV_SHARED_BOUNDARIES: bool = False
    MERLIN_KV_TIER_SCONV_ALLOC_PLAN: bool = False
    MERLIN_KV_TIER_RELEASE_FAST: bool = False
    MERLIN_KV_TIER_RUNNING_FAMILY_ALLOC: bool = False
    # DEBUG ONLY: fail the first N restore transfers per rank (0/unset = off).
    # Requires the host tier on. Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_KV_HOST_TIER_FAIL_LOADS: int = 0
    # DEBUG ONLY: fail the first N demotion (store) transfers per rank
    # (0/unset = off). Requires the host tier on. Runtime-only: AOT: no.
    # CAPTURE: no.
    MERLIN_KV_HOST_TIER_FAIL_STORES: int = 0
    # DEBUG ONLY: the global worker ranks (0-3, the rank= of the KV verify
    # lines) the FAIL_LOADS quota applies to, comma separated; unset = every rank
    # (today's behaviour). Needs FAIL_LOADS > 0. Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS: str | None = None
    # DEBUG ONLY: sleep this many ms in the restore copy thread after the
    # first chunk of each restore transfer is submitted (0/unset = off). Requires the
    # host tier on. Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_KV_HOST_TIER_LOAD_DELAY_MS: int = 0
    # DEBUG ONLY: the ranks the restore delay applies to; unset = every
    # rank. Needs LOAD_DELAY_MS > 0. Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS: str | None = None
    # --- 27B lane knobs -------------------
    # Hashed unless listed in MERLIN_IGNORED below.
    VLLM_FLASHINFER_PLAN_CACHE: bool = True
    # Opt-in workload-selected FlashInfer verify tile (default off). Needs
    # the 0001+0002 FlashInfer series (release/install-env.sh with this knob at 1).
    # Hashed only when on (add_merlin_compile_factors): off keeps main's key.
    MERLIN_FLASHINFER_WORKLOAD_TILE: bool = False
    VLLM_GDN_BA_SPLITK: bool = True
    VLLM_DRAFT_SEQ_LENS_NOSYNC: bool = True
    VLLM_DRAFT_SEQ_LENS_VERIFY: bool | None = None
    VLLM_DRAFT_BOUNDED_PLAN: bool = False
    VLLM_DRAFT_BOUNDED_PLAN_VERIFY: bool | None = None
    VLLM_TARGET_SEQ_LENS_ASYNC: bool = False
    VLLM_TARGET_SEQ_LENS_ASYNC_VERIFY: bool | None = None
    # With pipeline stages VLLM_TARGET_SEQ_LENS_ASYNC
    # runs only when this is on too. AOT: no -- host-side lengths for the plans, the same
    # values. CAPTURE: no. Ignored factor. Default off.
    VLLM_TARGET_SEQ_LENS_ASYNC_PP: bool = False
    # GDN (RecoverSSM) host metadata trims, decode steps only. Both are
    # host-side only: the staged buffers keep their addresses and receive the
    # same values, so neither AOT nor capture identity depends on them (ignored
    # factors). Default off.
    VLLM_GDN_SHARED_ALIGN_INDEX: bool = False
    VLLM_GDN_DECODE_FASTPATH: bool = False
    # Opt-in switch (default off)
    # enabling the four interconnect-independent host-sync flags on 27B TP1
    # and no-P2P rows in the launcher. Strict 0/1. Runtime-only (MERLIN_IGNORED).
    MERLIN_27B_HOST_SYNC_ALL_ROWS: bool = False
    # RecoverSSM: enqueue the post-sampling GDN commit (and the mamba align
    # postprocess that consumes it) after the MTP proposal instead of before it,
    # on the same stream. AOT: no -- Python call order after sampling, outside
    # the compiled forward. CAPTURE: no -- not inside any captured graph.
    # Ignored factor, so an A/B flip reuses one AOT cache.
    VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE: bool = False
    # RecoverSSM + PP, non-last ranks: record a second receive event after the
    # sampled-token/count broadcasts so the deferred commit waits only for the
    # counts, not for the drafts (post_update still waits for everything).
    # Same kernels and arguments; reordered only across data-disjoint writers.
    # AOT: no -- eager Python/stream order after sampling. CAPTURE: no.
    # Ignored factor. Default off.
    VLLM_RECOVERSSM_PP_SPLIT_RECV: bool = False
    # RecoverSSM post-sampling commit execution mode
    # (vllm/v1/worker/gpu/model_states/recoverssm_commit_graph.py): "eager"/"0"/unset
    # = the unchanged launch chain, "staged" = staged inputs + eager chain (control
    # arm), "graph"/"1" = staged inputs + a replayed standalone CUDA graph of the same
    # chain. Default only: the worker method set_recoverssm_commit_mode flips it in a
    # running process; the boot value also decides whether the CUDA-graph capture
    # phase captures the commit graphs (not for eager). AOT: no -- read by Python
    # after sampling, outside the compiled forward. CAPTURE: no for the forward
    # graphs; the commit graphs are separate in-process graphs, keyed on the step's
    # tensors, never cached across processes, and bit-identical to the eager chain.
    # Ignored factor, so an A/B flip reuses one AOT cache. Unknown values raise at
    # boot.
    VLLM_RECOVERSSM_COMMIT_GRAPH: str = ""
    # Debug only: assert the source-block ownership invariant on every
    # Mamba2 RecoverSSM commit (a host sync per commit; never for serving).
    # Strict "0"/"1", default off. AOT: no; CAPTURE: no -- a host-side check
    # after the commit. Ignored factor.
    VLLM_RECOVERSSM_CHECK_OWNERSHIP: bool = False
    # --- Opt-in Qwen3.5 MoE / single-card memory knobs (off by default) ----
    # FULL-graph MTP verify on Qwen3.5 MoE / sm_86
    # (v1/qwen35_series.uniform_verify_active). Runtime-only (MERLIN_IGNORED).
    MERLIN_MOE_UNIFORM_VERIFY: bool = False
    # Opt-in FA2 decode plan cache, draft seq_lens
    # no-sync, and target seq_lens async gates for Qwen3.5 MoE / sm_86.
    # All strict 0/1, default off, runtime-only (MERLIN_IGNORED).
    MERLIN_MOE_PLAN_CACHE: bool = False
    MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC: bool = False
    MERLIN_MOE_TARGET_SEQ_LENS_ASYNC: bool = False
    # MTP drafter reuses the target's FlashInfer float workspace
    # (merlin/draft_workspace.py). Runtime-only (MERLIN_IGNORED).
    MERLIN_SHARE_DRAFT_WORKSPACE: bool = False
    # Flash-Next and Qwen4 open only the checkpoint
    # files a process needs. Default 0 = every file, as before.
    # AOT: no; CAPTURE: no -- the loaded weights are the same, in MERLIN_IGNORED.
    MERLIN_SKIP_UNUSED_SHARDS: bool = False
    # Route under-filled FA2 decode / short-query calls to window-relative
    # Triton 3D split-KV (strict 0/1, default OFF; GitHub #50). Attention runs inside a
    # splitting op outside compiled regions (MERLIN_IGNORED).
    MERLIN_FA2_TRITON_SPLITKV: bool = False
    # Route eligible sm_86 draft BF16 linears and draft lm_head (M<=16) to
    # det_linear (strict 0/1, default OFF; GitHub #50). On-only compile factor.
    MERLIN_DFLASH_SM86_LINEAR: bool = False
    # Muse Glimmer 1.5 only, each strict 0/1,
    # default off, tested on RTX 30-series cards only.
    # UNIFORM_VERIFY: FULL CUDA graphs for the DFlash2 verify, as
    # MERLIN_MOE_UNIFORM_VERIFY, on sm_86, sm_89 and sm_80
    # (v1/qwen35_series.py). ADAPTIVE_W: at 3+ running requests one verify
    # width per step (merlin/qwen4_adaptive_w.py; lossless, can change T=0
    # tokens through batch shapes). SUFFIX_DRAFT: at 1-2 running requests, steps
    # that copy earlier text draft from the request's own tokens
    # (merlin/qwen4_suffix_draft.py). All three runtime-only (MERLIN_IGNORED).
    MERLIN_MUSE_UNIFORM_VERIFY: bool = False
    # FULL-graph MTP verify + draft CUDA graphs for
    # Nemotron Super VL (NemotronH_Omni_Reasoning_V3 + RecoverSSM on sm_86).
    # Strict 0/1, default off. Runtime-only (MERLIN_IGNORED).
    MERLIN_NEMOTRON_UNIFORM_VERIFY: bool = False
    # Opt-in RecoverSSM Mamba-2 commit CUDA graph
    # (direct Stage 1 and deferred PP Stage 0, FP32 SSM state preserved,
    # bit-identical to eager commit). Strict 0/1, default off. Runtime-only
    # (MERLIN_IGNORED).
    MERLIN_MAMBA2_COMMIT_GRAPH: bool = False
    # Opt-in sm_86 Q=5 (K=4) Mamba-2 RecoverSSM verify
    # launch config (BLOCK_SIZE_M=16, num_warps=2, num_stages=2). Strict 0/1,
    # default off. Runtime-only (MERLIN_IGNORED; opaque custom op).
    MERLIN_MAMBA2_SM86_Q5_CONFIG: bool = False
    MERLIN_MUSE_ADAPTIVE_W: bool = False
    MERLIN_MUSE_SUFFIX_DRAFT: bool = False
    # SHORT_DRAFT: the drafter runs only the positions the next verify reads
    # (merlin/dflash_short_block.py; needs ADAPTIVE_W; drafts can differ).
    # DRAFT_SHADOW: file for the acceptance measurement of the short passes; slow.
    MERLIN_MUSE_SHORT_DRAFT: bool = False
    # Adaptive width (merlin/qwen4_adaptive_w.py): the width that fills 32 rows
    # per request count; measured step costs "rows:ms,..."; the mode that
    # measures them (cycles the widths, not for serving).
    MERLIN_MUSE_ROWS_32: bool = False
    MERLIN_MUSE_STEP_MS: str = ""
    MERLIN_VIDEO_DECODE_TIMEOUT: int = 0
    MERLIN_MUSE_WIDTH_SWEEP: bool = False
    MERLIN_MUSE_DRAFT_SHADOW: str = ""
    # DRAFT_PROBABILISTIC: opt-in draft_sample_method="probabilistic" for Muse
    # Glimmer + DFlash2 (exact rejection sampling at T>0; ~93 MiB cache at 8
    # seats). Runtime-only (MERLIN_IGNORED).
    MERLIN_MUSE_DRAFT_PROBABILISTIC: bool = False
    # SPARSE_VERIFY: at TP > 1 the verify exchanges each card's best logits
    # instead of all of them, as MERLIN_QWEN4_SPARSE_VERIFY_LOGITS
    # (merlin/qwen4_sparse_verify.py; same tokens). Runtime-only.
    MERLIN_MUSE_SPARSE_VERIFY: bool = False
    # ROPE_ONCE: one rotary table lookup per pass instead of one per layer
    # (merlin/muse_rope_once.py; same values). On-only compile factor.
    MERLIN_MUSE_ROPE_ONCE: bool = False
    # ROPE_ON_THE_FLY: compute Muse Glimmer RoPE cos/sin per step from inv_freq
    # instead of caching a [max_position_embeddings, head_dim] table
    # (merlin/hy4_rope.py; 200 to 220 MiB per card more free on two RTX 3090;
    # replies can differ, as between equal starts). On-only compile factor.
    MERLIN_MUSE_ROPE_ON_THE_FLY: bool = False
    # QK_ROPE_FUSE: QK-norm, query scale and rotary embedding of a layer in one
    # kernel instead of three (merlin/muse_qk_rope_fuse.py). On-only compile factor.
    MERLIN_MUSE_QK_ROPE_FUSE: bool = False
    # QK_ROPE_STORE: that kernel also writes the layer's FP8 KV, same bytes
    # (needs QK_ROPE_FUSE). On-only compile factor.
    MERLIN_MUSE_QK_ROPE_STORE: bool = False
    # DRAFT_WINDOW: the drafter's window attention on FP8 KV with a kernel that
    # needs no host plan, so the drafter gets FULL graphs where the target has
    # them (merlin/muse_draft_window.py; other rounding, drafts can differ).
    MERLIN_MUSE_DRAFT_WINDOW: bool = False
    # SPLIT_FC: each card computes its share of the drafter's fc, one exchange
    # joins them (merlin/dflash_split_fc.py; last bit can differ). Runtime-only.
    MERLIN_MUSE_SPLIT_FC: bool = False
    # FUSE_SILU_ROT: fuse SiluAndMul + post-SiLU FP32 FWHT in MuseGlimmerMLP
    # into one opaque custom op (merlin/muse_glimmer_kernels.py; bit-identical).
    # On-only compile factor.
    MERLIN_MUSE_FUSE_SILU_ROT: bool = False
    # FUSE_BLOCK_END: fuse post-norm + residual add + next pre-norm at Muse
    # decoder block ends into one opaque custom op (merlin/muse_glimmer_kernels.py;
    # bit-identical, preserves un-normed residual for DFlash taps). On-only compile factor.
    MERLIN_MUSE_FUSE_BLOCK_END: bool = False
    # PREFILL_OVERLAP: TP2 copy-engine all-reduce overlapped with 1,024-row halves
    # between undivided attentions during prefill chunks >= MIN_TOKENS
    # (merlin/muse_prefill_overlap.py; decode graphs and compile cache untouched).
    # Strict 0/1, default off. Runtime-only.
    MERLIN_MUSE_PREFILL_OVERLAP: bool = False
    MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS: int = 1024
    # Muse Glimmer prompt attention over a
    # long FP8 KV cache on sm_86, for steps with MIN_KV or more KV tokens. FP16_PV:
    # accumulate PV of one KV tile in FP16 (needs LONG_PREFILL_ATTN). Strict 0/1,
    # default off. Runtime-only: attention runs between the compiled pieces.
    MERLIN_MUSE_LONG_PREFILL_ATTN: bool = False
    MERLIN_MUSE_LONG_PREFILL_MIN_KV: int = 16384
    MERLIN_MUSE_LONG_PREFILL_FP16_PV: bool = False
    # Admit TP2 non-capturing prefill
    # CustomAllreduce above max_size using existing max_size chunking.
    # Strict 0/1, default OFF. On-only compile factor.
    MERLIN_CUSTOM_AR_PREFILL_CHUNK: bool = False
    # VISION_PEAK path: rotate Q/K inside the QKV buffer (no QK copy). Runtime-only.
    # Inert unless VLLM_MERLIN_VISION_PEAK=1 runs the eager tower on the flash-attn
    # ViT backend.
    VLLM_MERLIN_VISION_ROTARY_INPLACE: bool = False
    # -----------------------------------------------------------------------
    # None selects the model/device default; explicit values retain exact "1" parsing.
    # None and False must be distinct compile factors.
    VLLM_HOST_EMBED_TABLE: bool | None = None
    VLLM_PLE_OFFLOAD_READY_TIMEOUT: float = 600.0
    # "1" keys the block-verification acceptance draws and
    # the draft Gumbel noise by round (anchor position + in-round offset)
    # instead of absolute position, which makes rejection_sample_method="block"
    # distribution-exact. Effective only with block verification (a logged
    # no-op otherwise); standard/synthetic keying is never changed. Exactly
    # "0"/"1"; default OFF (byte-identical draws). Read once at rejection
    # sampler and speculator init (static).
    # AOT: no -- the rejection kernels and sample_draft run outside the
    # compiled model regions; Triton keys its own cache on the new constexprs.
    # CAPTURE: yes -- the draft sampler is CAPTURED under FULL draft graphs
    # with the STEP_KEYED constexpr; the keys it reads (positions, the
    # persistent current_draft_step, seeds) are device buffers, so replay needs
    # no host RNG. Frozen at init, graphs never persisted.
    VLLM_SPEC_STEP_KEYED_RNG: bool = False
    # Numerical repair, on by default; 0 restores the plain-float residual.
    VLLM_SPEC_STABLE_RESIDUAL: bool = True

    # DEBUG ONLY: rejection-sampler residual counters and their log line
    # (vllm/merlin/spec_residual_diag.py); 0/unset = off, and the sampled
    # tokens are the same either way. Observe-only torch ops after the
    # rejection kernels, which run eager: AOT: no. CAPTURE: no.
    MERLIN_SPEC_RESIDUAL_DIAG: bool = False
    # Directory for the per-rank JSON dump of those counters ("" = no file).
    # Runtime-only: AOT: no. CAPTURE: no.
    MERLIN_SPEC_RESIDUAL_DIAG_OUT: str = ""
    # --- Flash-Next knobs ---------------------------------------------
    # Registered so compile_factors() hashes them; the read sites still parse
    # and fail closed themselves. Each entry states two identities: AOT (does it
    # change the compiled artifact; the only one compile_factors() keys) and
    # CAPTURE (does it change what a cudagraph bakes in; protected only by not
    # changing it within one process). Where either is not established from the
    # code, the knob is hashed anyway: a spurious miss costs a recompile.
    #
    # COMPILE/CAPTURE FACTORS (hashed):
    # CAPTURE: yes, established -- clip counting allocates persistent per-layer
    # int64 counters and its increment ops are CAPTURED into the cudagraph (see
    # the graph-safety note in models/qwen4_exp/nvidia/qsa.py); unset, those ops
    # are absent. AOT: not established (the QSA forward is a custom op); hashed
    # conservatively.
    VLLM_QSA_KV_CLIP_COUNT: str = ""
    # CAPTURE: yes -- the resolved value is a launch constant baked into the
    # graph at capture (csrc/merlin/topk/persistent_topk.cuh,
    # PersistentTopKParams::exact_medium).
    # AOT: not established. Hashed conservatively.
    # Raw passthrough kept for the compile-cache hash: no behaviour reads it
    # (vllm/v1/worker/e2_toggles.py only logs the raw value), and the
    # medium-path exact restart is fixed on in csrc/merlin/topk/topk.cu. Do
    # not use envs.MERLIN_TOPK_EXACT_MEDIUM to decide behaviour.
    MERLIN_TOPK_EXACT_MEDIUM: str | None = None
    # Dense Qwen4Exp FFN: "1" builds the dense gated MLP on every decoder
    # layer and the MTP layer instead of the routed MoE block
    # (models/qwen4_exp/common/dense_ffn.py). Exactly "0"/"1", default OFF.
    # AOT: yes -- the compiled decoder graph is a different module (dense
    # gate_up/down + the HC-SP gather/reduce-scatter vs FusedMoE), and the
    # config.json that the rest of the hash keys is the same either way.
    # CAPTURE: yes, for the same reason. Hashed as a derived factor
    # (add_merlin_compile_factors) only when "1": the raw entry is in
    # MERLIN_IGNORED so a boot without it keeps its existing AOT key.
    VLLM_QWEN4EXP_DENSE_FFN: bool = False
    #
    # RUNTIME-ONLY (registered for validate_environ + a single cached read):
    # Static K/V scale sidecar: fill_()ed into existing fp32 device buffers
    # after load and before capture, and the kernel does tl.load(k_scale_ptr),
    # so the value is never a constexpr and the graph is identical.
    VLLM_QSA_KV_SCALES: str = ""
    # Guard telemetry: mode raise|warn and the reader poll interval in
    # seconds. counter() returns a real tensor in every mode, so the Triton
    # arguments and the captured graph do not depend on either.
    VLLM_E2_GUARD_MODE: str = "warn"
    VLLM_E2_GUARD_INTERVAL: str = "0.05"
    # Guard counter transport: "mapped" (default; counters in mapped page-locked
    # host memory, read without a D2H copy, fatal counts checked at every step
    # boundary) or "copy" (device counters, side-stream D2H reader).
    VLLM_E2_GUARD_TRANSPORT: str = "mapped"
    # Debug allocator telemetry (poll seconds + output directory).
    VLLM_E2_MEMSTATS: str = "0"
    VLLM_E2_MEMSTATS_DIR: str = ""
    # PLE offload child placement: rewrites CUDA_VISIBLE_DEVICES for the child
    # only (CUDA_VISIBLE_DEVICES is itself an ignored factor).
    VLLM_PLE_OFFLOAD_HOME_DEVICE: str = ""
    # PLE timeouts / deadlines, in seconds.
    VLLM_PLE_PROGRESS_DEADLINE_S: float = 300.0
    # PLE offload process only: compute the n-gram row IDs with NumPy instead
    # of ~50 tiny torch CPU ops (stage-0 graph stall). Same int64
    # arithmetic, same IDs, same rows; read once at import by
    # vllm/models/qwen4_exp/nvidia/ple_pull.py. AOT: no. CAPTURE: no -- the
    # offload process has no CUDA context. Strict "0"/"1", default off.
    VLLM_E2_PLE_FAST_IDS: bool = False
    # Stage-0 GPU worker: issue the PLE request (D2H of the step's PLE inputs +
    # the offload notification) right after prepare_inputs instead of just
    # before the forward, on real batches only. Same bytes, earlier on the
    # stream; dummy/profile/capture forwards keep the late issue, so no graph
    # changes. Read once at import by vllm/v1/worker/gpu/model_runner.py.
    # AOT: no. CAPTURE: no. Strict "0"/"1", default off.
    VLLM_E2_PLE_EARLY_REQUEST: bool = False
    # Stage-0 TP-rank-0 GPU worker: create the PLE D2H-done events with
    # cudaEventBlockingSync, so the request thread sleeps in its
    # event.synchronize() instead of spinning a core for most of the step
    # (a 2 x RTX 3090 profile: 3.5 ms/step of spin on rank0, whose main thread
    # is host-bound). Same request, same bytes; wake-up adds tens of us.
    # Read in vllm/v1/ple_offload/connector.py. AOT: no. CAPTURE: no.
    # Strict "0"/"1", default off.
    VLLM_E2_PLE_BLOCKING_SYNC: bool = False
    # Official Qwen 4 only, stage-0 TP0:
    # the GPU stores a sequence number into a host-mapped word right after the
    # PLE input D2H (cuStreamWriteValue32 on the model stream) and the main
    # thread sends the PLE request at once; the offload process waits on that
    # word before it reads the inputs. Takes rank0's request thread (event
    # sync, GIL, msgpack/zmq hop) off the in-graph PLE flag wait; the thread
    # then only recycles events with blocking sync. Same inputs, same rows,
    # same bytes. Read in vllm/v1/ple_offload/connector.py. AOT: no.
    # CAPTURE: no (eager prepare path only). Strict "0"/"1", default off.
    MERLIN_QWEN4_PLE_GPU_READY: bool = False
    # Official Qwen 4, TP > 1, sampled or
    # greedy spec verify only: each rank takes its shard's exact top-M logits
    # (M = 2 x the batch's largest top_k, >= 8), all-gathers the (id, value)
    # pairs and scatters them into a -inf full-vocab tensor, instead of
    # all-gathering the full-vocab logits. The downstream sampler and rejection
    # path are unchanged; every logit they keep (top-k/top-p or argmax) carries
    # the same value at the same index. Read in vllm/merlin/qwen4_sparse_verify.py.
    # AOT: no. CAPTURE: no (eager sampler path only). Strict "0"/"1", default off.
    MERLIN_QWEN4_SPARSE_VERIFY_LOGITS: bool = False
    # vLLM 0.35 serves
    # Qwen3.5 (Qwen3.8-27B) on CUDA from the eager vllm/models/qwen3_5/nvidia
    # model and auto-enables breakable CUDA graphs with CompilationMode.NONE for
    # it. 0 (default) keeps the 3.0.2.5 path: the torch.compile classes in
    # vllm/model_executor/models/qwen3_5{,_mtp}.py (which carry the fork hooks)
    # and no breakable default. 1 = upstream's eager + breakable path. Read at
    # import / config time. In MERLIN_IGNORED, a compile factor only while on.
    MERLIN_QWEN35_EAGER: bool = False
    # PLE / Hy4 Engram: "ram" (default) or read-only checkpoint maps ("disk").
    # Hy4 selects a different captured pull op, so disk is a derived compile
    # factor below; ram keeps the existing cache key. WARM and DISK_THREADS
    # remain Qwen producer settings (Hy4 warms through ordinary requests).
    VLLM_E2_PLE_STORE: str = "ram"
    VLLM_E2_PLE_WARM: bool = True
    VLLM_E2_PLE_DISK_THREADS: int = 32
    #
    # The tie-determinism toggles are registered and classified in the
    # "determinism toggles" block below.
    MERLIN_TOPK_EXACT_COUNTERS_LOG: int = 0
    # Raw passthrough; runtime-only (ignored factor) and never consulted:
    # readers take the slot count from the build (persistent_topk_exact_counters_slots).
    MERLIN_TOPK_COUNTER_SLOTS: str | None = None
    # Flash-Next family-name aliases, "alias=canonical[,alias=canonical...]"
    # (vllm/flashnext_family.py). Default unset/"" (the resolved name sets are
    # exactly the historical Qwen4Exp literals). flashnext_family is stdlib-only
    # (imported by the config layer and the model registry), so it parses
    # os.environ itself; this entry is the registration, not a second parser.
    # AOT: no. CAPTURE: no -- it only changes which architecture / model_type
    # names resolve to the family at config and registry time; no kernel, op or
    # captured graph depends on it. Runtime-only (ignored_factors).
    VLLM_FLASHNEXT_FAMILY_ALIASES: str = ""
    # Qwen3.5-lineage (dense 27B / MoE) architecture and model_type names,
    # "Name,alias=canonical,-Name" (vllm/qwen35_family.py is the parser and the
    # documentation; docs/merlin/qwen4-27b-day-one.md is the day-one use). Default
    # unset/"": the canonical sets are the historical Qwen3_5* literals plus the
    # default Qwen 4 candidates, which match no shipped checkpoint. qwen35_family
    # is stdlib-only, so it parses os.environ itself; this entry is the
    # registration. AOT: no (ignored_factors), on the same rule as the Flash-Next
    # aliases: it decides which names resolve to the lineage at config and
    # registry time, and registering it must not move the release AOT cache key.
    # An entry changes the compiled graph only for the checkpoint it names, which
    # could not boot as a Qwen3.5-lineage model before; after changing an entry
    # for a checkpoint that already booted, use a fresh VLLM_CACHE_ROOT.
    # CAPTURE: no.
    MERLIN_QWEN35_ARCH_ALIASES: str = ""
    # Per-request script guard: server-wide default for the request
    # fields merlin_script / merlin_script_scope ("" / off / 0 / none = off,
    # 1 / latin = on). It only picks the default sampling mask for a request,
    # so no compiled or captured artifact depends on it: MERLIN_IGNORED, and
    # read through os.environ in vllm/merlin/script_guard.py.
    # CAPTURE: no (the guard predicates on live device state).
    MERLIN_SCRIPT_GUARD: str = ""
    # The model's full name for the built-in chat page, set by the launcher with
    # --ui. AOT: no; CAPTURE: no -- a text on a page, in MERLIN_IGNORED.
    MERLIN_MODEL_TITLE: str = ""
    MERLIN_SPEC_COUNTS_ON_HOST: bool = False
    # min_p in two short launches over blocks of tokens instead of one long one
    # per row (merlin/min_p_split.py); same bits. 0 = the old kernel.
    # Runs in the sampler: no compiled or captured graph depends on it.
    MERLIN_MIN_P_SPLIT: bool = True
    # The buffers of a full draft check go into torch's cache at the end of the start
    # (merlin/verify_buffers.py, official Qwen 4). Memory only: no graph depends on it.
    MERLIN_RESERVE_VERIFY_BUFFERS: bool = True
    # Prompt pieces up to this many tokens run once before READY where the engine keeps smaller
    # graphs (merlin/few_seats_warmup.py). Set by the launcher; no compiled or captured graph changes.
    MERLIN_PROMPT_STEPS_TO: int = 0
    # Listed Humming kernels get another entry name in the GPU code, which NVRTC schedules
    # differently (merlin/humming_ptx_names.py, sm_86 only). Same source, same bits.
    MERLIN_HUMMING_PTX_NAMES: bool = False
    # Exact-size cudaHostAllocMapped UVA allocator + CMA-aware PLE warm-up.
    # Host placement/page-cache only; AOT: no. CAPTURE: no. Runtime-only (MERLIN_IGNORED).
    MERLIN_PINNED_UVA_EXACT: bool = False
    MERLIN_HOST_MEM_SUBTRACT_CMA: bool = False
    # 0 (unset) = the base PLE warm: one reader after READY. N >= 1 = the bounded
    # reader with N threads (1 = serial), finished before READY.
    MERLIN_PLE_WARM_THREADS: int = 0
    # --ple-store disk residency: MERLIN_PLE_KEEP unset = keep the BF16 table
    # resident by a background sweep, 0 = off, 1 = on for any table. MERLIN_PLE_MLOCK=1
    # locks the table instead. Page-cache placement only; runtime-only (MERLIN_IGNORED).
    MERLIN_PLE_KEEP: bool | None = None
    MERLIN_PLE_MLOCK: bool = False
    #
    # --- determinism toggles -----------------------------------------
    # QSA_SORT defaults to the shipped value 1 (SHIPPED_KERNEL_TOGGLE_DEFAULTS
    # is the single source; vllm/env_override.py puts it into the environment
    # at import). It is hashed (not in ignored_factors) because it reaches a
    # capture. The Marlin MoE split-K order and the persistent_topk tie policy
    # (full-K, deterministic ties, most-recent ties) are fixed in C++ and have
    # no environment variable, so they are not registered or hashed here.
    #
    # A Python read site: parsed here and read
    # once at import by models/qwen4_exp/nvidia/ops/qsa_indexer.py, which adds
    # a torch.sort + two torch.where ops to the QSA selection path.
    MERLIN_QSA_SORT: bool = True
    # GDN in_proj_ba GEMM on the shared aux stream, overlapped with
    # in_proj_qkvz. Read at layer build by
    # model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py; CUDA only, and
    # serial under breakable CUDA graph capture. Same kernels, same inputs,
    # disjoint outputs, so the result is bit-identical. CAPTURE: yes (adds a
    # fork/join to the captured graph); default OFF, hashed by
    # compile_factors (not in ignored_factors).
    VLLM_GDN_BA_AUX_STREAM: bool = False
    # Packed GDN decode (VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE) with the
    # numerics of the kernels that verify speculative tokens (vllm#65338:
    # rsqrt L2 norm, 4 warps), so plain decode matches the verify recurrence.
    # Changes plain-decode bits; RecoverSSM lanes never run the packed kernel.
    # Read at layer build by
    # model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py. AOT: no -- the
    # kernel runs inside the opaque qwen_gdn_attention_core op. CAPTURE: yes,
    # in-process only (graphs capture the selected launch). Ignored factor,
    # so an A/B flip reuses one AOT cache. Default OFF.
    VLLM_FLA_PACKED_DECODE_VERIFY_PARITY: bool = False
    # GDN prefill on sm_8x (Triton backend, head size 128): the state scan
    # applies beta and the chunk inverse itself, so the W and U buffers and
    # their kernel go away (vllm/merlin/gdn_inline_wy.py). Changes prefill bits.
    # AOT: no -- the scan runs inside the opaque qwen_gdn_attention_core op, and
    # prefill runs it eagerly. Ignored factor. Read once per process. Strict
    # 0/1, default off.
    MERLIN_GDN_PREFILL_INLINE_WY: bool = False
    #
    # --- persistent_topk kernel switches ------------------------------
    # Same classification as the three raw passthroughs above and registered
    # for the same single reason: compile_factors() is a deny-list, so a name
    # it does not know cannot be hashed, and a Ray deployment that propagates
    # registered variables can otherwise drop an explicitly-disabled switch
    # and leave a worker on the default. Each policy is fixed in
    # csrc/merlin/topk/topk.cu (its *_enabled() getter returns a constant and
    # reads no variable); the value reaches the GPU as a kernel launch
    # argument, so a cudagraph bakes it in.
    # CAPTURE: yes, all three. AOT: not established (these kernels are built
    # into the extension, not by the AOT compiler); hashed conservatively
    # anyway, same rule as above. None is in ignored_factors.
    #
    # Raw passthroughs, so "unset" reads as None here; the kernel ignores the
    # variable either way (EXACT_MEDIUM, EXACT_DECODE and DET_LARGE are on).
    #
    # Take the exact restart on an overflowing MEDIUM row:
    # MERLIN_TOPK_EXACT_MEDIUM, declared once in the cross-change knob block
    # above (same raw passthrough, same hashing).
    # The same restart on an overflowing DECODE row.
    MERLIN_TOPK_EXACT_DECODE: str | None = None
    # Deterministic placement and tie membership on the LARGE path. Always on:
    # det_large_enabled() in csrc/merlin/topk/topk.cu returns a constant (no
    # variable is read), and the value reaches the large-path radix_topk as a
    # launch argument, so a cudagraph bakes it in. CAPTURE: yes. AOT: not
    # established (built into the extension, not by the AOT compiler); hashed
    # conservatively like the switches above.
    MERLIN_TOPK_DET_LARGE: str | None = None
    #
    # MERLIN_TOPK_SORTED_EMIT -- persistent_topk emits every row in the
    # canonical order MERLIN_QSA_SORT imposes (ascending index, padding last as
    # -1), and qsa_indexer.py then skips its Python sort. Same classification
    # as the kernel switches above: sorted_emit_enabled() in
    # csrc/merlin/topk/topk.cu returns a constant, and the value reaches the
    # GPU as a kernel launch argument AND removes three torch ops from the
    # captured sequence, so a cudagraph bakes it in. CAPTURE: yes.
    # AOT: not established for the kernel half; hashed conservatively (a fork
    # env knob must be a compile factor: an os.environ knob that is not
    # registered is not in the cache key). Raw passthrough: Python never parses
    # it to decide anything -- qsa_indexer.py reads the C++ cache through
    # persistent_topk_toggle_state() field 6. Not in ignored_factors.
    MERLIN_TOPK_SORTED_EMIT: str | None = "1"
    #
    # MERLIN_MARLIN_MOE_CFG: per-shape Marlin MoE block_size_m and
    # thread config, chosen among kernels that are already compiled. Unset (the
    # default) = the engine's own heuristic, byte-identical. The raw string is
    # parsed in Python by vllm/merlin/marlin_moe_cfg.py (the single read site and
    # parser; this entry is a passthrough). Syntax and the exactness classes are
    # documented there. IGNORED as a compile factor, see MERLIN_IGNORED.
    MERLIN_MARLIN_MOE_CFG: str | None = None
    # Direct Inkling experts. AOT/CAPTURE: yes; both remain compile factors.
    # Inline JSON table (unset = native auto), and strict 0/1 route fusion.
    MERLIN_INKLING2_MARLIN_CFG: str | None = None
    MERLIN_INKLING2_FUSED_ROUTE: bool = False
    # Qwen4 (NVIDIA) HyperConnection pre chain:
    # SiLU -> up projection -> gate mix in one kernel, used only at token counts
    # an on-device probe proves bit-identical to the unfused chain. Strict 0/1,
    # default on ("0" = the unfused chain). Flash-Next (qwen4_exp) takes it only
    # when set to 1 explicitly.
    # AOT/CAPTURE: yes -- swaps the captured ops; hashed (not ignored).
    MERLIN_QWEN4_HC_FUSED: bool = True
    # Qwen4 (NVIDIA) HyperConnection prefill on
    # sm8x: upstream #66791's fused up-projection + gate-mix kernel for
    # 512 <= M <= 4096 tokens (no [M, 4H] gate round trip), used only after an
    # on-device probe proves it bit-identical to the unfused chain. Strict 0/1,
    # default off. AOT/CAPTURE: yes -- swaps ops a captured graph can contain;
    # hashed (not ignored).
    MERLIN_QWEN4_HC_PREFILL_FUSED: bool = False
    # Qwen4 (NVIDIA) HyperConnection decode on sm8x
    #: MERLIN_QWEN4_HC_SM8X_DOWN runs the merged down+inject projection
    # as upstream #72080's split-K Triton GEMM (+ SiLU) at M <= 64 (K <= 8192;
    # 32 above), on sm_86 with tiles of its own for the RTX 3090 at 8 and 33-64 rows
    # (there it also widens HC_FUSED's up tile, bit-identical);
    # MERLIN_QWEN4_HC_SM8X_SMALL_M runs upstream #72822's CuTe DSL small-M
    # up/gate mix at M <= 31. Neither switch is bit-identical (fp32 summation
    # order / approx sigmoid). Strict 0/1, default off. AOT/CAPTURE: yes --
    # swaps captured ops; hashed (not ignored).
    MERLIN_QWEN4_HC_SM8X_DOWN: bool = False
    MERLIN_QWEN4_HC_SM8X_SMALL_M: bool = False
    # Qwen4Exp decode BF16 linears (Qwen4-35B-A3B
    # and Flash-Next) on SM86 (RTX 3090 / A6000): the CuTe DSL skinny GEMM plans of
    # vllm/merlin/sm86_skinny_gemm.py replace F.linear for the listed local (N, K)
    # shapes and token counts, as upstream vLLM #73057 does on SM80. The skinny
    # kernel accumulates in a different order than cuBLAS, so the output is not
    # bit-identical to F.linear (it is deterministic run to run). Strict 0/1,
    # default off. AOT/CAPTURE: yes -- swaps ops a captured graph contains;
    # hashed (not ignored).
    MERLIN_SM86_SKINNY_GEMM: bool = False
    # Official Qwen4 (qwen4/qwen4_moe) GDN
    # INT8 channelwise small-M (1 <= M <= 16) W8A16 GEMM on sm_80/86/89: the
    # CuTe DSL kernel in
    # vllm/model_executor/kernels/linear/cute_dsl/_w8_skinny_gemm.py (re-port of
    # GitHub #18 by forlayo) replaces Marlin for the planned Qwen4 GDN
    # in_proj_qkvz and out_proj shapes (TP2/PP2xTP2 and TP4). Accumulates in
    # FP32 with a different reduction order than Marlin (deterministic run to
    # run). Strict 0/1, default off. AOT/CAPTURE: yes -- swaps ops a captured
    # graph contains; hashed (not ignored).
    MERLIN_QWEN4_GDN_W8_SMALLM: bool = False
    # Force deterministic non-Stream-K Humming
    # MoE kernels (use_batch_invariant=True on Humming ComputeConfig/heuristics
    # only) without setting global VLLM_BATCH_INVARIANT=1, which aborts GDN
    # startup (#42960). Avoids unordered Stream-K drift (humming#194).
    # Strict 0/1, default on. AOT/CAPTURE: yes; hashed (not ignored).
    MERLIN_HUMMING_FULL_K: bool = True
    # Override get_humming_moe_gemm_type()'s
    # EP default from grouped_contiguous (extra BF16 scatter/unpermute) to
    # indexed when VLLM_HUMMING_MOE_GEMM_TYPE is unset/"auto" and activation
    # format is not BatchedExperts. Strict 0/1, default on.
    # AOT/CAPTURE: yes; hashed (not ignored).
    MERLIN_HUMMING_EP_INDEXED: bool = True
    # Qwen4 GDN layers run in_proj_ba on the
    # aux stream beside in_proj_qkvz (the VLLM_GDN_BA_AUX_STREAM path; same
    # kernels, bit-identical). Strict 0/1, default on ("0" = serial).
    # Flash-Next (qwen4_exp) takes it only when set to 1 explicitly.
    # AOT/CAPTURE: yes -- changes the captured streams; hashed (not ignored).
    MERLIN_QWEN4_GDN_BA_OVERLAP: bool = True
    # Qwen4 MoE align (256 experts, <= 8
    # tokens) in one Triton launch instead of align + count_and_sort; same
    # expert blocks, bit-identical expert outputs. Strict 0/1, default on.
    # AOT/CAPTURE: yes -- swaps captured ops; hashed (not ignored).
    MERLIN_QWEN4_MOE_ALIGN_FUSED: bool = True
    # Opt-in fused MoE align for 512-expert lanes (Flash-Next top-8 and
    # NemoChonk top-10, M <= 8 by default). Separate from the default-on
    # official Qwen4 switch because Flash-Next was kept off
    # default-on Qwen4 switches. Strict 0/1, default off. AOT/CAPTURE: on-only
    # factor (in MERLIN_IGNORED, added in add_merlin_compile_factors when on).
    MERLIN_QWEN4_MOE_ALIGN_FUSED_512: bool = False
    # Opt-in fused 256-expert MoE align for Qwen3.5-MoE / Ornith (top-8,
    # M <= 8, supports EP=2 expert_map). Kept separate from the
    # default-on official Qwen4 switch so Qwen3.5-MoE stays off by default.
    # Strict 0/1, default off. AOT/CAPTURE: on-only factor (in MERLIN_IGNORED,
    # added in add_merlin_compile_factors when on).
    MERLIN_QWEN35_MOE_ALIGN_FUSED: bool = False
    # Optional microbench override for fused align max rows (0 = default 8;
    # capped at 16 because single-CTA _align[(1,)] risks register spills on
    # wider batches such as M=64). Non-negative integer, default 0.
    # AOT/CAPTURE: on-only factor (in MERLIN_IGNORED, added when > 0).
    MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS: int = 0
    # Qwen 4 + DFlash2: at <= 2 running
    # requests, confident self-suffix matches draft the step's K tokens from an
    # n-gram lookup and skip the DFlash2 query pass
    # (vllm/merlin/qwen4_suffix_draft.py). Same engine K, verify width and
    # graphs as plain DFlash2. Strict 0/1, default on; =0 is
    # plain DFlash2.
    # AOT/CAPTURE: no -- the default changes no compiled or captured op;
    # MERLIN_IGNORED, so on and off share the AOT cache (and its autotune).
    MERLIN_QWEN4_SUFFIX_DRAFT: bool = True
    # Official Qwen 4 only: each static QSA
    # V scale of the shipped Qwen4-35B-A3B sidecar is multiplied by its own
    # power of two (x2 / x4, measured at the 1M needle) after load, giving the
    # E4M3 V cache finite extra headroom (up to that factor) before it
    # saturates; dequantized values that are E4M3 normals under both the old
    # and new scale stay bit-identical, the smallest values move into
    # subnormals (vllm/merlin/qwen4_qsa_v_headroom.py). K, the
    # MTP head, other sidecars and Flash-Next keep their scales. Strict 0/1,
    # default on; 0 = the release's scales.
    # AOT/CAPTURE: no -- fill_()ed scale buffers, read by tl.load, never a
    # constexpr (as VLLM_QSA_KV_SCALES); MERLIN_IGNORED.
    MERLIN_QWEN4_QSA_V_HEADROOM: bool = True
    # Opt-in wide mode of the above: suffix
    # steps draft 15 (a 16-wide verify), so the engine K, the step budget and
    # the captured verify widths grow on every step. Token-changing at T=0 (the
    # 16-row verify can change reduction order). Strict 0/1, default off.
    # AOT/CAPTURE: yes -- widens the captured verify widths; an on-only
    # compile factor (off keeps the switch-off key).
    MERLIN_QWEN4_SUFFIX_WIDE: bool = False
    # Qwen 4 + DFlash2 (suffix hybrid, default
    # width): at 3+ running requests the scheduler picks one uniform verify
    # width W per step from {4, 6, K+1} by lagged per-request, per-position
    # acceptance and a step-cost model (vllm/merlin/qwen4_adaptive_w.py); 1-2
    # running always verify the full K+1. The drafter keeps its native K.
    # Token-changing at T=0 (narrower verify rows can change reduction order and
    # what is accepted per step). Strict 0/1, default off.
    # AOT/CAPTURE: no compiled op changes; the extra FULL decode graphs are
    # added at boot (runtime-only, MERLIN_IGNORED: on and off share the AOT
    # cache).
    MERLIN_QWEN4_DFLASH_ADAPTIVE_W: bool = False
    # Optional measured step costs ("rows:ms,rows:ms,...") for Qwen 4 adaptive
    # verify width (e.g. 4-card TP2xPP2) and the sweep mode that measures them
    # (cycles widths per PP half-batch and logs medians; not for serving).
    # Both runtime-only (MERLIN_IGNORED).
    MERLIN_QWEN4_STEP_MS: str = ""
    MERLIN_QWEN4_WIDTH_SWEEP: bool = False
    # Official Qwen 4 QSA prefill
    # launches of >= 256 rows that also pass the kernel's eligibility checks
    # (compress ratio, selection width, page size, group size, head dim, int32
    # block index; grouped_supported in qsa_grouped.py) run the grouped-row
    # sparse attention kernel, others the per-row kernel: 8
    # adjacent rows share each selected K/V block load, exact per-row masks.
    # Same token set per row; FP32 summation order differs (union order,
    # split-K). Strict 0/1, default on; =0 is the per-row kernel.
    # Flash-Next (qwen4_exp) runs it only when "1" is set explicitly.
    # AOT/CAPTURE: yes -- swaps captured ops; hashed (not ignored).
    MERLIN_QWEN4_QSA_SPARSE_PREFILL: bool = True
    # The grouped-row kernel
    # orders each group's union by (request, logical block) instead of by
    # physical KV block, so a prompt's output no longer depends on where the
    # allocator placed its pages (i.e. on what ran before it in the boot).
    # Bit-identical to physical order when pages ascend. Strict 0/1, default
    # on; =0 is the physical-order kernel.
    # AOT/CAPTURE: yes -- a kernel constexpr; hashed (not ignored).
    MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER: bool = True
    # Qwen 4 (official model types) kernel
    # launches, vllm/merlin/qwen4_sm86_kernels.py. Strict 0/1. Default on:
    # SM86_QSA_DECODE, QSA_PAD_ZERO. Default off: GDN_PREFILL,
    # QSA_E4M3_FOLD (they cost 10 % prefill on RTX 3090).
    # GDN_PREFILL: sm_86 chunked-prefill launch configs (same reduction order).
    # SM86_QSA_DECODE: sm_86 QSA E4M3 decode table (changes reduction order).
    # QSA_E4M3_FOLD: the E4M3 decode's x256 in the scalar scales (exact).
    # QSA_PAD_ZERO: QSA zeroes only its padding output rows (exact).
    # Flash-Next (qwen4_exp): SM86_QSA_DECODE, QSA_PAD_ZERO, and (opt-in
    # only) GDN_PREFILL (when K = V = 128) run only when set to 1 in the
    # environment; QSA_E4M3_FOLD never runs there.
    # AOT/CAPTURE: yes -- each changes captured kernels; hashed (not ignored).
    MERLIN_QWEN4_SM86_GDN_PREFILL: bool = False
    MERLIN_QWEN4_SM86_QSA_DECODE: bool = True
    MERLIN_QWEN4_QSA_E4M3_FOLD: bool = False
    MERLIN_QWEN4_QSA_PAD_ZERO: bool = True
    # Six opt-in speed paths, each strict 0/1, default
    # off. FUSED_QSA_PREPARE_SM86: indexer prepare, main QK-norm/RoPE/gate and
    # the FP8 K/V write in one launch on RTX 30 cards (software E4M3 rounding).
    # QSA_INT16_UNPACK: QSA reads its FP8 K/V as byte pairs (ops/qsa_int16.py).
    # DRAFT_SPLITK: the DFlash2 drafter's down_proj split over K; needs
    # MERLIN_DFLASH_SM86_LINEAR=1. SHORT_DRAFT: the causal drafter runs only the
    # positions the next verify reads; needs MERLIN_QWEN4_DFLASH_ADAPTIVE_W=1.
    MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86: bool = False
    MERLIN_QWEN4_QSA_INT16_UNPACK: bool = False
    # Flash-Next (qwen4_exp) QSA decode uint16 FP8-KV unpack. Strict
    # 0/1, default off, decode only, rows 1..128, requires
    # MERLIN_QWEN4_SM86_QSA_DECODE=1. AOT: no; CAPTURE: no -- runs inside the
    # opaque QSA op (MERLIN_IGNORED).
    MERLIN_FN_QSA_INT16_UNPACK: bool = False
    MERLIN_QWEN4_DRAFT_SPLITK: bool = False
    MERLIN_QWEN4_SHORT_DRAFT: bool = False
    # Every model with a tensor-parallel draft top-k / a DFlash2 drafter
    # (merlin/draft_trims.py): one all-gather instead of two for the draft
    # candidates; the mask token's embedding looked up once per draft pass.
    MERLIN_DRAFT_PACKED_TOPK: bool = False
    MERLIN_DFLASH2_ONE_MASK_ROW: bool = False
    # Plain DFlash/DFlash2 lanes skip
    # the EAGLE trailing prefix-cache drop (upstream #54163; the draft context KV
    # is the target hidden state's, not the next token's). Strict 0/1, default
    # on (official Qwen 4 targets only; see SpeculativeConfig.dflash_no_block_drop);
    # =0 restores the drop. AOT/CAPTURE: no --
    # scheduler/KV-manager hit lengths only.
    MERLIN_DFLASH_NO_BLOCK_DROP: bool = True
    # Long-context prefill
    # QSA indexer: each TP rank scores and selects only its share of the
    # chunk's query rows, then the int32 block indices are all-gathered over
    # the TP group (each row is still selected whole on one rank: selections
    # bit-identical). Only when the step's longest context is at least
    # MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT_MIN_LEN tokens (default 65536) and TP > 1;
    # never during CUDA graph capture. Strict 0/1, default ON (1M
    # cold TTFT -17 % on 2x, -16 % on quad, tokens and selections identical;
    # =0 restores the replicated indexer) for the official Qwen 4. Flash-Next
    # (qwen4_exp) reads the same switch but keeps the replicated indexer unless
    # it is set to 1 (not measured there).
    # AOT/CAPTURE: no -- runtime choice inside the opaque QSA op.
    MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT: bool = True
    MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT_MIN_LEN: int = 65536
    # With
    # MERLIN_QWEN4_HCSP_PREFILL=1, start-up runs one decode-sized step first, so
    # the compiled kernels pick their tile size on a decode step and not on a
    # prompt step. Strict 0/1, default off, not measured on serving speed.
    # _TOKENS=0 (default) takes the largest decode step; a positive value must be
    # a decode size. AOT: a factor only when both switches are on (the tile
    # choice is stored with the compiled code). CAPTURE: no.
    MERLIN_QWEN4_HCSP_DECODE_TUNE: bool = False
    MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS: int = 0
    # --enable-hc-sp's HC/PLE
    # sequence-parallel layout on steps of at least
    # MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS tokens only (default 2048; must exceed
    # the largest capture size and decode/verify step), through a second
    # compiled entry with its own model tag; smaller steps (decode, verify,
    # every captured graph) run the unchanged replicated module. Strict 0/1,
    # default off until box-proven; TP>1, sparse-MoE Qwen4Exp, NVIDIA; PP=1
    # unless MERLIN_QWEN4_HCSP_PREFILL_PP=1.
    # AOT: no (the replicated module's graph and key are unchanged; the SP entry
    # caches under its own tag). CAPTURE: no (never at a captured size).
    MERLIN_QWEN4_HCSP_PREFILL: bool = False
    MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS: int = 2048
    # Lets
    # MERLIN_QWEN4_HCSP_PREFILL=1 run at PP>1, each stage splitting its own
    # rows and sending complete ones. Flash-Next (qwen4_exp) only; the official
    # Qwen 4 models stay refused at PP>1. Strict 0/1, default off, not measured.
    # AOT/CAPTURE: no (replicated module unchanged; the SP entry has its own
    # tag, and the cache is per rank and per pipeline size).
    MERLIN_QWEN4_HCSP_PREFILL_PP: bool = False
    # On a prompt chunk that samples
    # and drafts nothing, the final layer (the target's with DFlash2 or without a
    # drafter, the MTP head's own with MTP) writes its K, V and index keys and
    # leaves out its index search, attention and experts, whose result nobody
    # reads. Strict 0/1, default off until box-proven; Qwen4 / Flash-Next, NVIDIA.
    # AOT/CAPTURE: no -- runtime choice inside the opaque QSA and MoE ops, eager
    # prompt steps only.
    MERLIN_QWEN4_FINAL_LAYER_KV: bool = False
    # Prefill QSA
    # indexer scorer with a fused per-row running exact top-512 (packed
    # value/column keys, the persistent_topk order incl. most-recent-wins ties):
    # no fp32 logits round trip. Same scorer launch config as the stock ladder
    # rung; falls back to the stock path when its config does not fit.
    # Strict 0/1, default off; official Qwen 4 only. AOT/CAPTURE: no --
    # runtime choice inside the opaque QSA op.
    MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK: bool = False
    # Long prefill rows of the QSA indexer
    # (Qwen4 and Flash-Next, below sm_90): exact top-512 in one read of the
    # scores, from a sampled cut. Same columns as the stock top-k, ties
    # included. Strict 0/1, default off. AOT/CAPTURE: no -- runtime choice
    # inside the opaque QSA op, eager prefill only.
    MERLIN_QSA_PREFILL_CUT_TOPK: bool = False
    # Identity probe: a
    # directory; each rank appends one line per prefill indexer selection
    # (layer, step, rows, blake2b of the prefill block_indices) to
    # <dir>/qsa-idx-rank<global rank>.txt. Unset/empty = off. Box identity rows
    # only (it copies every selection to the host). AOT/CAPTURE: no.
    MERLIN_QWEN4_QSA_INDEXER_DIGEST_DIR: str = ""
    # Eager MRV2 verify masking. Strict 0/1, engine default off; the Qwen4 2x and quad rows set it on
    # in their profile env (box check: greedy identical, c8 +4.5 %, sampled c1 +1.2 %); other lanes are untested.
    MERLIN_SAMPLED_VERIFY_EXACT_MASK: bool = False
    # NVFP4 TP1 verify routing/initialization. AOT/CAPTURE: yes; restart to change.
    MERLIN_INKLING2_VERIFY: bool = False
    # Exact-shape W8A16 tiles; default OFF.
    MERLIN_MARLIN_DENSE_CFG: str | None = None
    # Static cold-expert offload: profile path (unset, blank or 0 = OFF), optional
    # layer list and hot-fraction overrides. Parsed only by
    # vllm/merlin/cold_experts_plan.py, at load time. IGNORED as compile
    # factors, see MERLIN_IGNORED.
    MERLIN_COLD_EXPERTS: str | None = None
    MERLIN_COLD_EXPERTS_LAYERS: str | None = None
    MERLIN_COLD_EXPERTS_HOT_FRAC: str | None = None
    # Cold-expert batched promotion + bounded GPU prefill staging.
    # AOT: no (opaque vllm.moe_forward custom op + step-boundary adaptive_step).
    # CAPTURE: yes when on (enables in-graph count_decode when adaptive is not
    # explicitly 0; process-local graphs are never persisted). In MERLIN_IGNORED
    # so stock and staging share one AOT compile cache.
    MERLIN_COLD_STAGE: bool = False
    MERLIN_COLD_STAGE_MB: int = 48
    MERLIN_COLD_STAGE_MIN_HITS: int = 8
    MERLIN_COLD_STAGE_MIN_TOKENS: int = 33
    MERLIN_COLD_STAGE_BURST: int = 16
    # Prefill cold-stage host-expert overlap + batched scale gather.
    # AOT: no (eager prefill path inside opaque vllm.moe_forward, M >= 64 only).
    # CAPTURE: no (never fires under CUDA graph capture or on decode steps).
    # In MERLIN_IGNORED so off and on share one AOT compile cache.
    MERLIN_COLD_STAGE_PREFILL_OPT: bool = False
    # Routed-expert hit counter for a cold-expert
    # hot profile (vllm/merlin/expert_hot_counts.py): a directory turns it on
    # (unset, blank or 0 = OFF, nothing bound); MMAX = largest call counted as
    # decode (default 32); POLL_S = dump-request poll period (default 0.5, 0 = no
    # thread). Calibration boots only. Hashed (not IGNORED): the counter adds ops
    # to the forward, so a cache built without it must not be reused.
    MERLIN_EXPERT_HOT_COUNTS: str | None = None
    MERLIN_EXPERT_HOT_MMAX: str | None = None
    MERLIN_EXPERT_HOT_POLL_S: str | None = None
    # WINDOW_STEPS = also count each segment in
    # windows of this many decode calls (0 = off; the calibrator's step-level
    # locality); WINDOWS = rows kept per segment (64, the last absorbs overflow).
    # Hashed: adds ops to the captured forward.
    MERLIN_EXPERT_HOT_WINDOW_STEPS: str | None = None
    MERLIN_EXPERT_HOT_WINDOWS: str | None = None
    # 1 = (with MERLIN_COLD_EXPERTS on) move hot
    # rows between steps toward the experts the current decode window routes to
    # (vllm/merlin/cold_experts.py, adaptive_settings). PERIOD = steps between
    # swap passes (8), SWAPS = max swaps per layer per pass (4), WINDOW = steps
    # between count halvings (64, 0 = never), MARGIN = count lead a cold expert
    # needs over the hot row it replaces (2), MMAX = largest call counted as
    # decode (32). Placement only (outputs unchanged), but the counters add ops
    # to the captured forward: hashed, not IGNORED.
    MERLIN_COLD_EXPERTS_ADAPTIVE: str | None = None
    MERLIN_COLD_EXPERTS_ADAPTIVE_PERIOD: str | None = None
    MERLIN_COLD_EXPERTS_ADAPTIVE_SWAPS: str | None = None
    MERLIN_COLD_EXPERTS_ADAPTIVE_WINDOW: str | None = None
    MERLIN_COLD_EXPERTS_ADAPTIVE_MARGIN: str | None = None
    MERLIN_COLD_EXPERTS_ADAPTIVE_MMAX: str | None = None
    # 1 = capture the Hy4 DFly draft query block
    # as FULL CUDA graphs (vllm/models/hy_v4/nvidia/dfly_speculator.py);
    # unset, blank or 0 = eager (default); anything else is a boot error.
    MERLIN_HY4_DFLY_GRAPHS: str | None = None
    # 1 = skip clearing unused draft-index
    # rows after preparation; the prepared live/padded prefix is fully written.
    # Unset or 0 = stock behavior; anything else (blank too) is a boot error.
    # Strict 0/1 switch, frozen at speculator construction; in MERLIN_IGNORED
    # and added to the compile factors only while on.
    MERLIN_HY4_DFLY_SKIP_UNUSED_CLEAR: bool = False
    # Fixed-buffer copies, strict 0/1, off.
    # AOT/CAPTURE: in MERLIN_IGNORED, a compile factor only while on; freeze
    # before graph capture.
    MERLIN_HY4_ADAPTIVE_GATHER_COPY: bool = False
    MERLIN_HY4_SNAPSHOT_GATHER_COPY: bool = False
    # 1 = compute the Hy4 SWA causal window
    # rows once per forward and copy them into later SWA layers; unset/blank/0 = stock.
    MERLIN_HY4_SWA_WINDOW_REUSE: str | None = None
    # 1 = fused iHC boundaries in the Hy4 Flash decoder
    # layer (vllm/merlin/hy4_ihc_fuse.py): stage2 + rms_norm, rms_norm + ihc_post
    # (+ the next stage1), bit-identical to the stock kernels; unset/blank/0 =
    # stock. Hashed: it changes the captured kernels.
    MERLIN_HY4_FUSE_IHC: str | None = None
    # Strict 0/1, off; captured graph factors only while enabled.
    MERLIN_HY4_CHAIN_INDEXER: bool = False
    MERLIN_HY4_CHAIN_IHC: bool = False
    MERLIN_HY4_CHAIN_MOE: bool = False
    # Small-row pointwise trains only.
    # AOT/CAPTURE: yes; frozen at layer construction; in MERLIN_IGNORED and a
    # compile factor only while on, so an all-off boot keeps the stock key.
    # Each strict 0/1 flag defaults off. All reductions retain stock ATen order.
    MERLIN_HY4_ENGRAM_EPILOGUE: bool = False
    MERLIN_HY4_ENGRAM_LOOKUP_NORM: bool = False
    MERLIN_HY4_ATTN_GATE: bool = False
    # Experimental sm86 BF16 M=4/6 table. Default off.
    # AOT/CAPTURE: yes; the derived on-only factor preserves the off key.
    MERLIN_HY4_BF16_GEMM: bool = False
    # Opt-in SM86 CuTe DSL skinny GEMM for Hy4 / Hy4.1 Flash decode linears
    # (M <= 16, qualified table only, static exclusions). Strict 0/1, default off.
    # AOT/CAPTURE: yes; on-only compile factor preserves the off key.
    MERLIN_HY4_SKINNY_GEMM: bool = False
    # 1 = fused FWHT/FP8 kernel (bitwise) and
    # tile-skipping IndexPool scoring, stable expansion and RoPE.
    MERLIN_HY4_INDEXER_FAST: str | None = None
    # Experimental ratio-four gated pooling; qualify bitwise on the serving stack.
    # Hashed independently of FAST; neither switch implies the other.
    MERLIN_HY4_INDEXER_FAST2: str | None = None
    # 1 = Hy4 decode router gate as one Triton
    # GEMV on the BF16 weight (exact upcast, FP32 FMA accumulation), then the
    # stock fused selection. Changes the FP32 reduction order (accuracy gate:
    # tests/merlin/test_hy4_fused_router_gpu.py, development tree). Default off;
    # hashed.
    MERLIN_HY4_FUSED_ROUTER: str | None = None
    # 1 = the glue around the IndexPool group
    # topk/sort as Triton kernels (vllm/merlin/hy4_group_select.py, bitwise).
    # Hashed: it changes the captured kernels.
    MERLIN_HY4_INDEXER_SELECT: str | None = None
    # Native IndexPool placement experiment.
    MERLIN_HY4_INDEXPAGE: bool = False
    # 1 = Hy4 sparse MLA decode/spec-verify
    # kernel (vllm/merlin/hy4_kernels.py sparse_mla_decode); unset/blank/0 =
    # stock. HEAD_BLOCK = 16 or 32 heads per CTA (unset: 32 when heads >= 32).
    MERLIN_HY4_SPARSE_DECODE: str | None = None
    MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK: str | None = None
    # 1 = include t == 32 (c8 K=3 verify) in
    # sparse_mla's 8-way split-K path (vllm/merlin/hy4_kernels.py) and grow the
    # boot workspace floor to 32 * 8 rows; unset or 0 = stock t < 32 (byte-
    # identical). Lossless (FP32 accumulation/combine), not bitwise at t == 32.
    # Strict 0/1, in MERLIN_IGNORED and added to compile factors only while on.
    MERLIN_HY4_SPARSE_SPLIT_32: bool = False
    # (GitHub PR #21) - with
    # MERLIN_HY4_SPARSE_DECODE=1: the decode kernel on every batch of at most
    # its row cap (spec-verify / FULL graphs under DCP > 1 included), DCP valid
    # counts as lengths, one-SM-wave decode splits, one-wave SWA splits on
    # sparse_mla. Default off; not bitwise vs stock (split count). Strict 0/1,
    # on-only compile factor.
    MERLIN_HY4_SPARSE_DECODE_GRAPHS: bool = False
    # 4, 8, 16, 32 or 64 (default 4): the most
    # query rows the Hy4 SWA layers put on the decode kernel (acts with
    # SPARSE_DECODE=1 and SPARSE_DECODE_GRAPHS=1). Above 4 not bitwise vs the
    # default (other kernel). In MERLIN_IGNORED; compile factor only when not 4.
    MERLIN_HY4_SWA_DECODE_MAX_ROWS: int = 4
    # (GitHub PR #21) - 1 = tiled SWA prefill
    # and compacted single-pass Sparse prefill (hy4_kernels.sparse_mla_prefill)
    # plus their boot warm-up. Default off; BF16-tolerance, not bitwise. Strict
    # 0/1, on-only compile factor.
    MERLIN_HY4_SPARSE_PREFILL: bool = False
    # (GitHub PR #21) - 1 = the folded E4M3 decode
    # (bitwise equal on all 256 codes) in every Hy4 Triton kernel. Default off
    # (on in the hy4flash-quad-3090 profile); strict 0/1, on-only compile factor.
    MERLIN_HY4_E4M3_FOLD: bool = False
    # 1 = the short FP8 E4M3 decode in the Hy4 Triton
    # kernels, by way of FP16 (bitwise equal on all 254 finite codes; wins over
    # MERLIN_HY4_E4M3_FOLD). Default off; strict 0/1, on-only compile factor.
    MERLIN_HY4_E4M3_U16: bool = False
    # 1 = two bytes per read in the prefill unpack and the tiled scorer (the scorer's sums
    # change order). Strict 0/1, default off, on-only compile factor.
    MERLIN_HY4_PREFILL_U16: bool = False
    # 1 = also tune/prepare the LatentMoE latent
    # width on the FlashInfer PCIe IPC all-reduce (the early latent reduce stops
    # falling back to NCCL); unset/blank/0 = stock.
    MERLIN_LATENT_IPC: str | None = None
    # 1 = the Hy4 DCP2 decode query all-gather and
    # out/LSE combine (gather + stock correction + reduce-scatter) on fixed CUDA
    # IPC peer buffers (vllm/merlin/hy4_dcp_ipc.py), bit-identical to the NCCL
    # path; unset or 0 = stock. Strict 0/1. CAPTURE: yes (other kernels in the
    # graphs), so it is in MERLIN_IGNORED and added to the compile factors only
    # while on (off keeps the existing key).
    MERLIN_HY4_DCP_IPC: bool = False
    # S3b: 1 = the compressed-indexer DCP candidate
    # gather on peer buffers too; needs MERLIN_HY4_DCP_IPC=1 (else a boot error at
    # model build). Strict 0/1, IGNORED, a compile factor only while on.
    MERLIN_HY4_DCP_IPC_INDEXER: bool = False
    # (after GitHub #61 by brandon-nuttall) - 1 = the
    # DFly2.1 drafter's TP2 token pick in one kernel on CUDA IPC peer buffers
    # (vllm/merlin/hy4_argmax_ipc.py), same tokens as the NCCL path. Strict 0/1,
    # default off. CAPTURE: yes (draft graphs), a compile factor only while on.
    MERLIN_HY4_ARGMAX_IPC: bool = False
    # Pack independent TP2 sums; off keeps the compile key.
    MERLIN_HY4_PAIR_REDUCE: bool = False
    # 1 = the Hy4 router gate keeps its FP32 weight resident (stock
    # GateLinear storage) instead of upcasting the BF16 weight on every forward
    # (vllm/merlin/hy4_router_gate.py). Same operands, same GEMM, bit-identical;
    # +3 MiB per MoE layer per rank. Strict 0/1, IGNORED, a compile factor only
    # while on (it removes one captured copy kernel per layer).
    MERLIN_HY4_GATE_FP32: bool = False
    # 1 = Hy4 Flash computes RoPE cos/sin per step
    # from inv_freq (vllm/merlin/hy4_rope.py) instead of a max_model_len table,
    # bitwise identical to the cached values; unset or 0 = stock get_rope. Strict
    # 0/1, IGNORED, a compile factor only while on.
    MERLIN_HY4_ROPE_ON_THE_FLY: bool = False
    # 1 = the merge top-k of the fused IndexPool group select
    # (vllm/merlin/hy4_group_select.py) is taken unsorted: its picks are mapped
    # elementwise and then sorted by group id, so the value sort is redundant.
    # One radix sort less per sparse layer. Strict 0/1, IGNORED, a compile factor
    # only while on. Needs MERLIN_HY4_INDEXER_SELECT=1 to have any effect.
    MERLIN_HY4_SELECT_TOPK_UNSORTED: bool = False
    # 1 = SM86 Triton BM=16 BN=64 page-aligned
    # tiled prefill IndexPool MQA scorer (vllm/merlin/hy4_indexer_a2.py);
    # lossless (FP32 accumulation), not bitwise with stock _paged_mqa.
    # Strict 0/1, IGNORED, a compile factor only while on.
    MERLIN_HY4_INDEXER_TILED_SCORER: bool = False
    # 1 = SM86 Triton 2-pass 11-bit coarse-radix /
    # split-CTA local top-k and single-kernel exact bitonic DCP merge + sort
    # (vllm/merlin/hy4_indexer_a2.py); exact lexicographic top-k (bitwise on
    # distinct scores, deterministic smallest-ID tie-breaking on exact ties).
    # Strict 0/1, IGNORED, a compile factor only while on. Needs
    # MERLIN_HY4_INDEXER_SELECT=1 to have any effect.
    MERLIN_HY4_INDEXER_RADIX_SELECT: bool = False
    # Reuse copies without changing GEMMs or norm arithmetic.
    MERLIN_HY4_INDEXER_CAST_REUSE: bool = False
    MERLIN_HY4_ENGRAM_QUERY_PACK: bool = False
    # Unchanged operators; opt-in scheduling and output storage.
    MERLIN_HY4_ROUTER_DOWN_OVERLAP: bool = False
    MERLIN_HY4_MLA_OUTPUT_BUFFER: bool = False
    # 1 = a non-first PP stage computes the token-only half of Flash
    # Engram (hashes, table rows, key/value projections and TP sums, key norms,
    # value signal) before it waits for the previous stage, and its FULL decode
    # graphs read the staged results (vllm/merlin/hy4_engram_early.py). Same
    # operations and operands, bit-identical. Strict 0/1, IGNORED, a compile
    # factor only while on (the captured graph loses those kernels).
    MERLIN_HY4_ENGRAM_EARLY: bool = False
    # 1 = the first PP stage predicts its next four-row input from
    # committed history and counts exact hits (vllm/merlin/hy4_pp0_look.py). A
    # probe for untimed runs: small eager kernels per step and one host read of
    # the counters every 256 steps; no graph, cache or token changes. Strict
    # 0/1, IGNORED (outside every graph).
    MERLIN_HY4_PP0_LOOK_PROBE: bool = False
    # The first PP stage runs its predicted next four-row step
    # while the last stage works (vllm/merlin/hy4_pp_lookahead.py). 0 = off;
    # shadow = run it, always send the ordinary result and count exact hits and
    # byte parity (untimed runs); 1 = after PROVE_HITS parity-checked hits an
    # exact hit sends the predicted step's output instead of running the forward.
    # Read as "off" / "shadow" / "reuse". IGNORED (outside every graph: the same
    # captured graphs are replayed).
    MERLIN_HY4_PP_LOOKAHEAD: str = "off"
    # 1 = a single-request greedy K=3 DFly query reads the vocabulary
    # head twice (2 rows, then 1 + 3 candidate rows) and a third time only when
    # draft 2 was not a candidate (vllm/merlin/hy4_dfly_head_batch.py). Every
    # draft is still the full-vocabulary BF16 argmax on the real previous draft;
    # emitted tokens do not depend on it. Strict 0/1, IGNORED, a compile factor
    # only while on (the draft graph changes).
    MERLIN_HY4_DFLY_HEAD_BATCH: bool = False
    # 1 = SM86 unique-KV SWA prefill GEMM and
    # dense-prefix / union-block DSA prefill (vllm/merlin/hy4_prefill_attn.py);
    # unset or 0 = stock sparse_mla (byte-identical). Lossless (FP32 QK/softmax/
    # sink/LSE and FP32-accumulated PV), not bitwise vs sparse_mla. Strict 0/1,
    # in MERLIN_IGNORED and added to compile factors only while on.
    MERLIN_HY4_PREFILL_ATTN: bool = False
    # 1 = causal multi-row sliding-window MLA
    # decode kernel with uint16 E4M3FN unpack (vllm/merlin/hy4_swa_multirow.py)
    # for 5-64 total query rows (<= 16 rows/req) on Hy4TritonSWAImpl; unset or
    # 0 = stock Hy4TritonSWAImpl path (byte-identical). Strict 0/1, in
    # MERLIN_IGNORED and added to compile factors only while on.
    MERLIN_HY4_SWA_MULTIROW: bool = False
    # (GitHub PR #40 by brandon-nuttall) - 1 =
    # high-occupancy (4-warp, BLOCK_N=16) sparse MLA / SWA decode partials,
    # balanced non-power-of-two split counts, the skip-OOB persistent paged MQA
    # scorer on the sharded fused select, and (with MERLIN_HY4_SPARSE_PREFILL=1)
    # sparse_mla_prefill for large fallback / union slices of
    # MERLIN_HY4_PREFILL_ATTN. Not bitwise vs stock (split boundaries move).
    # Strict 0/1, default off; in MERLIN_IGNORED and added to compile factors
    # only while on (decode graphs capture other split counts and tiles).
    MERLIN_HY4_OCC_KERNELS: bool = False
    # Target greedy vocab-parallel
    # argmax for HYV4FlashForCausalLM (TP > 1). Strict 0/1, default off.
    # AOT: no. CAPTURE: no -- runs eagerly in ModelRunner.sample() outside
    # compiled regions and CUDA graphs. Runtime-only (MERLIN_IGNORED).
    MERLIN_HY4_TARGET_ARGMAX: bool = False
    # Bounded-row adaptive DFly verify
    # width (W in {4, K_max + 1} with B * W <= 32, default off; STEP_MS holds
    # optional measured "rows:ms,..." step costs). AOT: no; CAPTURE: process-
    # local narrow FULL decode graphs only. Runtime-only (MERLIN_IGNORED).
    MERLIN_HY4_ADAPTIVE_K: bool = False
    MERLIN_HY4_ADAPTIVE_K_STEP_MS: str = ""
    # Boot-memory helpers, both around post-load weight processing:
    # MERLIN_REPACK_RELEASE (default on, 0 = stock) empty_caches the allocator
    # after a module's repack (vllm/merlin/repack_release.py);
    # MERLIN_LOAD_PEAK_LOG=1 logs per-module load peaks, a diagnostic
    # (vllm/merlin/load_peak_log.py). Both readers take the value from this
    # registry: exactly "0" or "1", anything else is a boot error. IGNORED as
    # compile factors.
    MERLIN_REPACK_RELEASE: bool = True
    MERLIN_LOAD_PEAK_LOG: bool = False
    # Chunked in-place Marlin WNA16 MoE repack: input MiB per expert chunk,
    # default 64, 0 = the stock whole-layer repack. Read by
    # vllm/merlin/moe_repack_chunk.py at post-load processing; the packed bytes
    # are the stock ones. A non-integer is a boot error. IGNORED as a compile
    # factor.
    MERLIN_MOE_REPACK_CHUNK_MB: int = 64
    # Tokens per Marlin MoE call, default 0
    # (stock: one call per step). A step of more tokens runs the same call over
    # token slices with caches sized for one slice (vllm/merlin/
    # moe_workspace_chunk.py). A non-integer is a boot error. IGNORED as a
    # compile factor.
    MERLIN_MOE_CHUNK_TOKENS: int = 0
    # 1 = the Marlin and Triton MoE
    # experts reserve their activation cache at its real width (N columns, not
    # max(N, K)) in the shared workspace (vllm/merlin/moe_tight_workspace.py).
    # Same kernels, shapes and strides. AOT: no. CAPTURE: only the start address
    # of a buffer that is fixed before capture. 0 (default) = stock. IGNORED.
    MERLIN_MOE_TIGHT_WORKSPACE: bool = False
    # Transform backend of a pack that carries
    # quantization_config.merlin_moe_rotation (vllm/merlin/moe_rotation.py):
    # "auto" (default) = the FP32 Triton butterfly on a CUDA tensor, else the
    # torch FP32 butterfly (bit-identical); "fp32" = the Triton kernel always;
    # "torch" = the torch FP32 butterfly (the reference); "hadacore" = the
    # HadaCore op, opt-in only (BF16 between passes, not the FP32 reference;
    # an error if the op is missing). Any value but unset/"auto" with a pack
    # that carries no record is refused after load. Read on the first rotated
    # MoE call, inside the opaque vllm.moe_forward op. AOT: no; CAPTURE:
    # process-local (read before capture; all backends are launch-only).
    # IGNORED as a compile factor.
    MERLIN_MOE_ROT_BACKEND: str = "auto"
    # Qwen3 tool-call parser literal spans, default on, 0 = off: fenced
    # spans and tool blocks quoted in closed reasoning stay text. Parser-only
    # (vllm/parser/qwen3.py reads it from this registry when the first parser
    # is built, so a change needs a restart; a value other than "0" or "1" is
    # an error there). IGNORED as a compile factor.
    MERLIN_QWEN3_LITERAL_SPANS: bool = True
    # Qwen4 tool-call parser, default off, 1 = as Qwen's own parser:
    # while thinking, only </think> ends the reasoning and a <tool_call> in it
    # is text, never a call; the tool-call grammar starts at </think> as well.
    # 0 = a <tool_call> token ends the reasoning too. Read by
    # vllm/parser/qwen4.py for every parser it builds, in the API server and in
    # the engine core, so both need the same value (they inherit one
    # environment). Strict "0"/"1". IGNORED as a compile factor.
    MERLIN_QWEN4_CALLS_AFTER_THINK: bool = False
    # Per-step suffix lookup drafter across
    # DFlash2, MTP, and no-drafter modes (vllm/merlin/spec_lookup.py). Strict
    # "0"/"1", default off (byte-identical to base). AOT: no; CAPTURE: no in
    # DFlash2/MTP (no-drafter mode keys capture shapes via its synthesized
    # SpeculativeConfig). Runtime-only (MERLIN_IGNORED).
    MERLIN_SPEC_LOOKUP: bool = False
    # No-drafter lookup concurrency cutoff:
    # lookup proposes drafts only while a step has at most this many
    # requests; above it every step is plain width-1 decode. Positive whole
    # number, default 2. Runtime-only (MERLIN_IGNORED): its CUDA-graph shapes
    # reach the cache key through compilation_config. DFlash2/MTP: inert.
    MERLIN_SPEC_LOOKUP_MAX_BATCH: int = 2
    # When several places match equally
    # long, lookup stays on the one the request is copying instead of the newest
    # (vllm/merlin/spec_lookup_matcher.py). Strict "0"/"1", default off.
    # Host-side choice of draft tokens only. AOT: no; CAPTURE: no. Runtime-only
    # (MERLIN_IGNORED). Inert without MERLIN_SPEC_LOOKUP=1.
    MERLIN_SPEC_LOOKUP_KEEP_PLACE: bool = False
    #
    # NOT REGISTERED: MERLIN_TOPK_EXACT_TRAP is a build-time -D define in
    # persistent_topk.cuh, not an environment variable.
    #
    # --- UNAUDITED: host-side knobs with no read site in this tree ----------
    # Names only, one per line, inside the fence; a knob leaves the fence when
    # its AOT and capture identity are written down against its read site.
    # The fence is empty: every host-side knob has its identity written
    # down.
    # --8<-- [start:unaudited-host-side-knobs]
    # --8<-- [end:unaudited-host-side-knobs]


# Compat flag for the 0/1 switch family. False: a value outside {"0", "1"}
# logs one warning naming the knob and the value, then keeps the
# interpretation that knob had before the helper existed, so no served
# behaviour changes. True makes every out-of-set value a boot error.
STRICT_SWITCH_ENFORCE = False

_switch_warned: set[tuple[str, str]] = set()


def _ple_store_value() -> str:
    value = os.getenv("VLLM_E2_PLE_STORE", "ram")
    if value not in ("ram", "disk"):
        raise ValueError(f"VLLM_E2_PLE_STORE must be ram or disk, got {value!r}")
    return value


def _hy4_swa_decode_max_rows() -> int:
    name = "MERLIN_HY4_SWA_DECODE_MAX_ROWS"
    raw = os.getenv(name, "").strip()
    if raw not in ("", "4", "8", "16", "32", "64"):
        raise ValueError(f"{name} must be 4, 8, 16, 32 or 64 (unset: 4), got {raw!r}")
    return int(raw or 4)


def _int_in_range(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name, str(default))
    if not (raw.isascii() and raw.isdigit()) or not low <= int(raw) <= high:
        raise ValueError(
            f"{name} must be a whole number from {low} to {high}, got {raw!r}"
        )
    return int(raw)


STRICT_WS_CAP_MAX = 128


def _strict_ws_cap() -> int:
    raw = os.getenv("VLLM_MERLIN_STRICT_WS_CAP", "64")
    if not (raw.isascii() and raw.isdigit()) or not 1 <= int(raw) <= STRICT_WS_CAP_MAX:
        raise ValueError(
            "VLLM_MERLIN_STRICT_WS_CAP must be a whole number from 1 to "
            f"{STRICT_WS_CAP_MAX} (default 64), got {raw!r}: it caps every "
            "whitespace run a strict tool call may write, which bounds the "
            "per-request parser memory and mask fill time, so it cannot be off"
        )
    return int(raw)


def _pcie_ipc_tune_mode() -> str:
    """``MERLIN_PCIE_IPC_TUNE``: exactly ``pinned`` (default) or ``fresh``."""
    raw = os.environ.get("MERLIN_PCIE_IPC_TUNE")
    if raw is None:
        return "pinned"
    if raw in ("pinned", "fresh"):
        return raw
    raise ValueError(f'MERLIN_PCIE_IPC_TUNE must be "pinned" or "fresh" (or unset), got {raw!r}')


def _moe_rot_backend() -> str:
    """``MERLIN_MOE_ROT_BACKEND``: exactly ``auto`` (default), ``fp32``, ``torch`` or ``hadacore``."""
    raw = os.environ.get("MERLIN_MOE_ROT_BACKEND")
    if raw is None:
        return "auto"
    if raw in ("auto", "fp32", "torch", "hadacore"):
        return raw
    raise ValueError(
        'MERLIN_MOE_ROT_BACKEND must be "auto", "fp32", "torch" or "hadacore" (or unset), '
        f"got {raw!r}"
    )


def _ple_disk_threads() -> int:
    raw = os.getenv("VLLM_E2_PLE_DISK_THREADS", "32")
    if not (raw.isascii() and raw.isdigit()) or int(raw) < 1:
        raise ValueError(f"VLLM_E2_PLE_DISK_THREADS must be a whole number >= 1, got {raw!r}")
    return int(raw)


def _e2_strict_switch(
    name: str,
    default: bool = False,
    *,
    legacy: str = "strict",
    none_if_unset: bool = False,
) -> bool | None:
    """Parse a fork on/off switch; the one parser for every Python 0/1 knob.

    Accepted: exactly ``"0"`` and ``"1"``; unset means ``default`` (``None``
    when ``none_if_unset``, for knobs where unset and explicit 0 differ).
    Anything else is handled per ``STRICT_SWITCH_ENFORCE``: raise when True;
    otherwise warn once and apply the knob's pre-helper reading, ``legacy``:
    ``"strict"`` raises (it always did), ``"int"`` is ``bool(int(raw))``
    (``"2"`` is on, ``"true"`` and ``""`` raise), ``"eq1"`` is
    ``raw == "1"`` (everything else off). An empty value is out of set like
    any other: it never silently means the default.
    """
    raw = os.environ.get(name)
    if raw is None:
        return None if none_if_unset else default
    if raw == "0":
        return False
    if raw == "1":
        return True
    msg = f'{name} must be exactly "0" or "1" (or unset), got {raw!r}'
    if STRICT_SWITCH_ENFORCE or legacy == "strict":
        raise ValueError(msg)
    if (name, raw) not in _switch_warned:
        _switch_warned.add((name, raw))
        import logging

        logging.getLogger(__name__).warning(
            "%s; keeping the legacy reading (%s) for this release, "
            "this becomes a boot error in a later release",
            msg,
            legacy,
        )
    if legacy == "eq1":
        return raw == "1"
    if legacy == "int":
        try:
            return bool(int(raw))
        except ValueError:
            raise ValueError(msg) from None
    raise ValueError(f"unknown legacy reading {legacy!r}")


def _inkling2_draft_mode() -> str:
    from vllm.merlin.inkling2_draft_policy import parse_mode

    return parse_mode(os.getenv("MERLIN_INKLING2_DRAFT", "off"))


def _hy4_pp_lookahead_mode() -> str:
    from vllm.merlin.hy4_pp_lookahead import parse_mode

    return parse_mode(os.getenv("MERLIN_HY4_PP_LOOKAHEAD"))


NEMOCHONK_IDX_PREFILL_MODES = ("stack", "tiled", "rows1")


def _nemochonk_idx_prefill_mode() -> str:
    raw = os.getenv("MERLIN_NEMOCHONK_IDX_PREFILL", "stack").strip().lower()
    if raw not in NEMOCHONK_IDX_PREFILL_MODES:
        raise ValueError(
            "MERLIN_NEMOCHONK_IDX_PREFILL must be one of "
            f"{', '.join(NEMOCHONK_IDX_PREFILL_MODES)}, got {raw!r}"
        )
    return raw


def _nemochonk_idx_block_m() -> int:
    value = _int_in_range("MERLIN_NEMOCHONK_IDX_BLOCK_M", 0, 0, 64)
    if value & (value - 1):
        raise ValueError(
            "MERLIN_NEMOCHONK_IDX_BLOCK_M must be 0 (autotune) or a power of 2 "
            f"up to 64, got {value}"
        )
    return value


NEMOCHONK_IDX_DECODE_MODES = ("native", "flat")


def _nemochonk_idx_decode_mode() -> str:
    raw = os.getenv("MERLIN_NEMOCHONK_IDX_DECODE", "native").strip().lower()
    raw = raw or "native"
    if raw not in NEMOCHONK_IDX_DECODE_MODES:
        raise ValueError(
            "MERLIN_NEMOCHONK_IDX_DECODE must be one of "
            f"{', '.join(NEMOCHONK_IDX_DECODE_MODES)}, got {raw!r}"
        )
    return raw


def _qsa_scratch_mode() -> str:
    raw = os.getenv("VLLM_MERLIN_QSA_SCRATCH", "off").strip().lower()
    if raw not in ("off", "reserve", "workspace", "graph"):
        raise ValueError(
            "VLLM_MERLIN_QSA_SCRATCH must be off, reserve, workspace or graph, "
            f"got {raw!r}"
        )
    return raw


def _prefill_runs_share() -> float:
    """VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE: a decimal in [0, 1); 0 keeps the
    full-chunk cap and drops the decode-only windows."""
    name = "VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE"
    raw = os.environ.get(name)
    if raw is None:
        return 0.30
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not (raw.strip() == raw and math.isfinite(value) and 0.0 <= value < 1.0):
        raise ValueError(f"{name} must be a decimal in [0, 1), got {raw!r}")
    return value


def _prefill_runs_tick_costs() -> tuple[float, float, float]:
    """VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS: "prefill tick ms,decode round
    ms,fill ticks", e.g. "139,25,1"; the first two > 0, the third >= 0."""
    name = "VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS"
    raw = os.environ.get(name)
    if raw is None:
        return (139.0, 25.0, 1.0)
    parts = raw.split(",")
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        values = ()
    if (
        len(values) != 3
        or any(p.strip() != p or not p for p in parts)
        or not all(math.isfinite(v) for v in values)
        or not (values[0] > 0 and values[1] > 0 and values[2] >= 0)
    ):
        raise ValueError(
            f'{name} must be "prefill tick ms,decode round ms,fill ticks" '
            f"(two positive finite numbers and one >= 0), got {raw!r}"
        )
    return values  # type: ignore[return-value]


def _e2_nonneg_int(name: str, default: int = 0) -> int:
    """Parse a fork knob that accepts only a plain non-negative decimal integer.

    Unset means ``default``. Anything else (``""``, ``" 16"``, ``"-1"``,
    ``"1.5"``) is a boot error.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    if not (raw.isascii() and raw.isdigit()):
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return int(raw)


def _e2_nonneg_float(name: str, default: float) -> float:
    """A non-negative finite decimal; unset means ``default``. Anything else
    (``""``, ``"-1"``, ``"nan"``, ``"inf"``) is a boot error."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not raw.isascii() or raw.strip() != raw or not (0.0 <= value < float("inf")):
        raise ValueError(f"{name} must be a non-negative number, got {raw!r}")
    return value


def _idle_batch_wait_ms() -> float:
    """Idle-only request coalesce wait in milliseconds (0 = off, max 2.0)."""
    value = _e2_nonneg_float("MERLIN_IDLE_BATCH_WAIT_MS", 0.0)
    if value > 2.0:
        raise ValueError(
            f"MERLIN_IDLE_BATCH_WAIT_MS must be <= 2.0, got {value!r}"
        )
    return value


def _kv_disk_tier_gib() -> int:
    """NVMe KV tier GiB per rank. On needs the host-RAM tier and a dir."""
    value = _e2_nonneg_int("MERLIN_KV_DISK_TIER_GIB")
    if value:
        if _e2_nonneg_int("MERLIN_KV_HOST_TIER_GIB") == 0:
            raise ValueError(
                "MERLIN_KV_DISK_TIER_GIB requires MERLIN_KV_HOST_TIER_GIB > 0 "
                "(the NVMe tier is an L3 under the host-RAM tier)"
            )
        if not os.environ.get("MERLIN_KV_DISK_TIER_DIR"):
            raise ValueError("MERLIN_KV_DISK_TIER_GIB requires MERLIN_KV_DISK_TIER_DIR")
    return value


def _kv_disk_tier_mode() -> str:
    raw = os.environ.get("MERLIN_KV_DISK_TIER__MODE")
    if raw is None:
        return "rw"
    if raw not in ("rw", "ro"):
        raise ValueError(f"MERLIN_KV_DISK_TIER__MODE must be rw or ro, got {raw!r}")
    return raw


def _kv_disk_tier_sub_switch(name: str) -> bool:
    """A fused restore or compaction 0/1 sub-switch (default off). On without the disk tier
    is a boot error, never a silent off."""
    value = bool(_e2_strict_switch(name, default=False))
    if value and _e2_nonneg_int("MERLIN_KV_DISK_TIER_GIB") == 0:
        raise ValueError(f"{name}=1 requires MERLIN_KV_DISK_TIER_GIB > 0")
    return value


def _kv_host_tier_fault_quota(name: str) -> int:
    value = _e2_nonneg_int(name)
    if value and _e2_nonneg_int("MERLIN_KV_HOST_TIER_GIB") == 0:
        raise ValueError(f"{name} requires MERLIN_KV_HOST_TIER_GIB > 0")
    return value


def kv_host_tier_admission() -> str | None:
    """The host admission policy flag, normalised by
    ``kv_host_tier_policy.admission_mode`` ("off" / "slru"); None when unset.
    A bad value is a boot error."""
    raw = os.environ.get("MERLIN_KV_HOST_TIER__ADMISSION")
    if raw is None:
        return None
    from vllm.merlin.kv_host_tier_policy import admission_mode

    return admission_mode(raw)


def kv_host_tier_arena_lock_timeout_s() -> int | None:
    """Seconds to wait for the host-wide arena lock; None when unset (the
    caller applies ``kv_host_tier.ARENA_LOCK_TIMEOUT_S``). A bad value is a
    boot error."""
    if os.environ.get("MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S") is None:
        return None
    return _e2_positive_int("MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S", 1)


def kv_host_tier_lock_path() -> str | None:
    """Shared arena lock file path override; None when unset. A blank or
    non-absolute path is a boot error."""
    raw = os.environ.get("MERLIN_KV_HOST_TIER_LOCK_PATH")
    if raw is None:
        return None
    if not raw or raw.strip() != raw or not os.path.isabs(raw):
        raise ValueError(
            "MERLIN_KV_HOST_TIER_LOCK_PATH must be an absolute path "
            f"(or unset), got {raw!r}"
        )
    return raw


def kv_host_tier_fail_loads() -> int:
    """Debug fault injection: first N restore transfers per rank, never CUDA chunks.

    Refuse a nonzero setting with the tier off, before any copy is issued.
    """
    return _kv_host_tier_fault_quota("MERLIN_KV_HOST_TIER_FAIL_LOADS")


def kv_host_tier_fail_stores() -> int:
    """Debug fault injection: first N demotion transfers per rank (same rules)."""
    return _kv_host_tier_fault_quota("MERLIN_KV_HOST_TIER_FAIL_STORES")


def _kv_host_tier_rank_list(name: str, needs: str) -> str | None:
    """A debug rank filter: comma-separated non-negative global ranks, returned
    normalised (sorted, unique, "0,2"); None when unset. A bad list, or a filter
    set while ``needs`` (the fault or delay it narrows) is off, is a boot error."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    parts = raw.split(",")
    if not all(p.isascii() and p.isdigit() and len(p) < 4 for p in parts):
        raise ValueError(
            f"{name} must be a comma-separated list of global worker ranks "
            f"(for example 2 or 0,2), got {raw!r}"
        )
    if not _e2_nonneg_int(needs):
        raise ValueError(f"{name} needs {needs} > 0 (it narrows that debug knob)")
    return ",".join(str(r) for r in sorted({int(p) for p in parts}))


def kv_host_tier_fail_loads_ranks() -> str | None:
    """Debug fault injection: the ranks FAIL_LOADS applies to (None = every rank)."""
    return _kv_host_tier_rank_list(
        "MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS", "MERLIN_KV_HOST_TIER_FAIL_LOADS"
    )


def kv_host_tier_load_delay_ms() -> int:
    """Debug: ms slept in the restore copy thread after the first chunk of each
    restore transfer (0/unset = off). At most 600000; needs the tier on."""
    value = _kv_host_tier_fault_quota("MERLIN_KV_HOST_TIER_LOAD_DELAY_MS")
    if value > 600000:
        raise ValueError("MERLIN_KV_HOST_TIER_LOAD_DELAY_MS must be at most 600000")
    return value


def kv_host_tier_load_delay_ranks() -> str | None:
    """Debug: the ranks the restore delay applies to (None = every rank)."""
    return _kv_host_tier_rank_list(
        "MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS", "MERLIN_KV_HOST_TIER_LOAD_DELAY_MS"
    )


def _e2_positive_int(name: str, default: int) -> int:
    value = _e2_nonneg_int(name, default)
    if value == 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _prefill_balance_min_slices() -> int:
    """``MERLIN_PREFILL_BALANCE_MIN_SLICES``: plain integer >= 2, default 8."""
    raw = os.environ.get("MERLIN_PREFILL_BALANCE_MIN_SLICES")
    if raw is None:
        return 8
    if not (raw.isascii() and raw.isdigit()) or int(raw) < 2:
        raise ValueError(
            "MERLIN_PREFILL_BALANCE_MIN_SLICES must be an integer >= 2 "
            f"(default 8), got {raw!r}"
        )
    return int(raw)


# Architectures whose embedding tables the runner moves to pinned host memory
# after loading (VLLM_HOST_EMBED_TABLE, on when unset): host_embed_archs().
# Other architectures never take that path; model code that builds its tables
# on the host itself (the Flash-Next family, DFlash drafters) asks
# host_embed_table_setting() and gets them only on an explicit 1.
def host_embed_archs() -> tuple[str, ...]:
    """Architectures whose embedding shards may live on the host: Qwen3.5,
    Nemotron 3.5 Super VL, Hy4 Flash, Inkling 2 Mini and NemoChonk (text and
    vision; under PP the last stage's copy for the MTP drafter is the same
    module, shared by ``maybe_share_target_embed``)."""
    from vllm import qwen35_family

    return (
        *qwen35_family.gdn_archs(),
        "NemotronH_Omni_Reasoning_V3",  # Nemotron 3.5 Super VL
        "HYV4FlashForCausalLM",
        "Inkling2LoopForConditionalGeneration",
        # Host embedding table
        "MistralLarge5ForCausalLM",
        "MistralLarge5ForConditionalGeneration",
        # Host embedding table
        "MuseGlimmerForCausalLM",
        "MuseGlimmerForConditionalGeneration",
        "HYV4FlashForConditionalGeneration",
    )


# compile_factors() key set (True) only when the dense Qwen4Exp FFN switch is on.
DENSE_FFN_FACTOR = "VLLM_QWEN4EXP_DENSE_FFN"


# Qwen4 builds its tables on the
# host at construction (PinnedHostVocabParallelEmbedding), so it stays out of
# host_embed_archs() (the runner's post-load move) but is on when unset.
def host_embed_builder_default_on() -> tuple[str, ...]:
    """Construction-time table owners whose host table is on when the variable
    is unset: Qwen4 (target and its MTP drafter). ``0`` turns it off."""
    return (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpMTP",
    )


def host_embed_table_setting(architecture: str) -> bool:
    """Resolve VLLM_HOST_EMBED_TABLE for one architecture: the only reader.

    ``host_embed_archs()``: ``1`` is on, ``0`` is off and unset means on (the
    default). Any other architecture: only an explicit ``1`` is on; unset and
    ``0`` are off. Callers pass the architecture of the model that owns the
    table (a drafter passes its own, not its target's).
    """
    # Read through vllm.envs so the value comes from the same (possibly cached)
    # module __getattr__ as every other reader; keep module imports stdlib-only.
    import vllm.envs as envs

    setting = envs.VLLM_HOST_EMBED_TABLE
    if architecture in host_embed_archs() or architecture in host_embed_builder_default_on():
        return True if setting is None else setting
    return setting is True


def host_embed_table_enabled_for_model(architecture: str) -> bool:
    """Whether the runner moves this architecture's tables to the host after
    loading. Only ``host_embed_archs()`` are eligible, an explicit ``1``
    included; the value comes from ``host_embed_table_setting``.
    """
    if architecture not in host_embed_archs():
        return False
    return host_embed_table_setting(architecture)


# Shipped value of each determinism toggle. The registry getters default to
# these and vllm/env_override.py setdefaults them into os.environ at import,
# so there is one table, not two.
SHIPPED_KERNEL_TOGGLE_DEFAULTS: dict[str, str] = {
    "MERLIN_QSA_SORT": "1",
    "MERLIN_TOPK_SORTED_EMIT": "1",
}

MERLIN_ENV: dict[str, Callable[[], Any]] = {
    "MERLIN_HY4_DFLY_LOOKUP": lambda: _e2_strict_switch("MERLIN_HY4_DFLY_LOOKUP"),
    "MERLIN_HY4_ACCEPT_LOG": lambda: _e2_strict_switch("MERLIN_HY4_ACCEPT_LOG"),
    # Acceptance probe, eager only
    "MERLIN_QWEN4_DSPINE2_PROBE": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_DSPINE2_PROBE"
    ),
    # Read by the probe only: 0 cuts the target's selection by position.
    "MERLIN_QWEN4_DSPINE2_ROW_RULE": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_DSPINE2_ROW_RULE", default=True
    ),
    "MERLIN_PREFILL_JIT_WARMUP": lambda: _e2_strict_switch(
        "MERLIN_PREFILL_JIT_WARMUP"
    ),

    "MERLIN_SPEC_JIT_NOSPEC": lambda: _e2_strict_switch(
        "MERLIN_SPEC_JIT_NOSPEC", default=True
    ),
    # Default on, "=0" opts out.
    "MERLIN_DFLASH_PREFILL_WINDOW": lambda: _e2_strict_switch(
        "MERLIN_DFLASH_PREFILL_WINDOW", default=True
    ),
    # Read in vllm/merlin/kv_prompt_tail.py.
    "MERLIN_KV_PROMPT_TAIL_TOKENS": lambda: _e2_nonneg_int(
        "MERLIN_KV_PROMPT_TAIL_TOKENS", 0
    ),
    # Read in Scheduler.__init__.
    "MERLIN_MAMBA_SKIP_SHORT_TAIL_TOKENS": lambda: _e2_nonneg_int(
        "MERLIN_MAMBA_SKIP_SHORT_TAIL_TOKENS", 0
    ),
    # Read in EngineCoreProc.__init__.
    "MERLIN_IDLE_BATCH_WAIT_MS": _idle_batch_wait_ms,

    "MERLIN_QWEN4_PLE_CONV_NOSPEC": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_PLE_CONV_NOSPEC"
    ),
    # Host-side metadata reuse; see the declaration.
    "MERLIN_HOST_METADATA_REUSE": lambda: _e2_strict_switch(
        "MERLIN_HOST_METADATA_REUSE"
    ),

    "MERLIN_CAUSAL_CONV1D_NOSPEC": lambda: _e2_strict_switch(
        "MERLIN_CAUSAL_CONV1D_NOSPEC"
    ),
    # Strict 0/1, default off.
    "MERLIN_MM_BUDGET_ONCE": lambda: _e2_strict_switch("MERLIN_MM_BUDGET_ONCE"),
    "MERLIN_FOUR_CARD_HEAD_PP_COMM": lambda: _e2_strict_switch(
        "MERLIN_FOUR_CARD_HEAD_PP_COMM", default=False
    ),
    "VLLM_MERLIN_DRAFT_HEAD_KERNEL": lambda: _e2_strict_switch(
        "VLLM_MERLIN_DRAFT_HEAD_KERNEL", default=False
    ),
    "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD": lambda: _e2_strict_switch(
        "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD", default=False
    ),
    "MERLIN_FOUR_CARD_DRAFT_GRAPHS": lambda: _e2_strict_switch(
        "MERLIN_FOUR_CARD_DRAFT_GRAPHS", default=False
    ),
    "MERLIN_INKLING2_SM86_GEMV": lambda: _e2_strict_switch(
        "MERLIN_INKLING2_SM86_GEMV", default=False
    ),

    "MERLIN_INKLING2_PCIE_IPC_AR": lambda: _e2_strict_switch(
        "MERLIN_INKLING2_PCIE_IPC_AR", default=False
    ),
    "MERLIN_NVLINK_PAIR_AR": lambda: _e2_strict_switch(
        "MERLIN_NVLINK_PAIR_AR", default=False
    ),

    "MERLIN_INKLING2_KV_SCALES": lambda: os.getenv(
        "MERLIN_INKLING2_KV_SCALES", ""
    ).strip(),

    "MERLIN_PCIE_IPC_TUNE": _pcie_ipc_tune_mode,
    "MERLIN_KERNEL_PINS": lambda: _e2_strict_switch("MERLIN_KERNEL_PINS"),
    "MERLIN_KERNEL_PINS_FILE": lambda: os.getenv("MERLIN_KERNEL_PINS_FILE", "").strip(),
    "MERLIN_PORTABLE_COMPILE_KEY": lambda: _e2_strict_switch(
        "MERLIN_PORTABLE_COMPILE_KEY"
    ),
    "MERLIN_INKLING2_DRAFT": _inkling2_draft_mode,
    # (gh303-20) - tune-file keying before capture only.
    "MERLIN_PCIE_IPC_TUNE_BUS_IDS": lambda: _e2_strict_switch(
        "MERLIN_PCIE_IPC_TUNE_BUS_IDS", default=False
    ),
    "MERLIN_PCIE_IPC_CPU_SETUP": lambda: _e2_strict_switch(
        "MERLIN_PCIE_IPC_CPU_SETUP", default=False
    ),

    "MERLIN_PCIE_IPC_MAX_TOKENS": lambda: _e2_nonneg_int(
        "MERLIN_PCIE_IPC_MAX_TOKENS", 0
    ),
    # Per-request scoring limits; zero cannot disable either guard.
    "MERLIN_GENERATIVE_SCORING_MAX_ITEMS": lambda: _e2_positive_int(
        "MERLIN_GENERATIVE_SCORING_MAX_ITEMS", 32
    ),
    "MERLIN_GENERATIVE_SCORING_MAX_TOKENS": lambda: _e2_positive_int(
        "MERLIN_GENERATIVE_SCORING_MAX_TOKENS", 32768
    ),
    "VLLM_MERLIN_VISION_PEAK": lambda: _e2_strict_switch(
        "VLLM_MERLIN_VISION_PEAK", default=False, legacy="eq1"
    ),
    "VLLM_MERLIN_PROMPT_LOGPROBS_TENSOR_BUDGET_MIB": lambda: _e2_positive_int(
        "VLLM_MERLIN_PROMPT_LOGPROBS_TENSOR_BUDGET_MIB", 384
    ),
    "VLLM_MERLIN_PROMPT_LOGPROBS_HOST_BUDGET_MIB": lambda: _e2_nonneg_int(
        "VLLM_MERLIN_PROMPT_LOGPROBS_HOST_BUDGET_MIB", 0
    ),
    "VLLM_MERLIN_PROMPT_LOGPROBS_CHUNK_SIZE": lambda: _e2_positive_int(
        "VLLM_MERLIN_PROMPT_LOGPROBS_CHUNK_SIZE", 256
    ),
    # 0 disables the /health stall check; negative/malformed values fail closed.
    "VLLM_MERLIN_HEALTH_STALL_S": lambda: _e2_nonneg_int(
        "VLLM_MERLIN_HEALTH_STALL_S", 120
    ),
    "VLLM_MERLIN_EXTRA_CONTROL_TOKENS": lambda: os.environ.get(
        "VLLM_MERLIN_EXTRA_CONTROL_TOKENS", ""
    ),
    "VLLM_MERLIN_RUST_TOKENIZER": lambda: _e2_strict_switch(
        "VLLM_MERLIN_RUST_TOKENIZER", default=False, legacy="eq1"
    ),
    # 0 disables chunking; negative/malformed values fail closed.
    "VLLM_MERLIN_VISION_CHUNK_ROWS": lambda: _e2_nonneg_int(
        "VLLM_MERLIN_VISION_CHUNK_ROWS", default=8192
    ),
    # The execution gate always floors this at today's 8 MP cap.
    "VLLM_MERLIN_VISION_CHUNK_MIN_PIXELS": lambda: _e2_nonneg_int(
        "VLLM_MERLIN_VISION_CHUNK_MIN_PIXELS", default=8_388_608
    ),
    # QSA prefill indexer logits backing granule in MiB (default 0 = off: the
    # logits are allocated at exactly the size each chunk needs). A positive
    # value rounds the allocation up to a multiple of it (16-64 recommended) and
    # reuses one backing for every chunk of a call. Strict non-negative integer.
    "VLLM_E2_QSA_LOGITS_GRANULE_MB": lambda: _e2_nonneg_int(
        "VLLM_E2_QSA_LOGITS_GRANULE_MB"
    ),
    # --- 27B lane knobs ---
    # --- FlashInfer decode-plan cache (fa2/sm_86) ---
    # Single-entry cache that skips fast_decode_plan when the schedule cannot have
    # changed. On by default; VLLM_FLASHINFER_PLAN_CACHE=0 disables it. Registered here
    # (not read from os.environ) so it is part of the compile cache key.
    "VLLM_FLASHINFER_PLAN_CACHE": lambda: _e2_strict_switch(
        "VLLM_FLASHINFER_PLAN_CACHE", default=True, legacy="int"
    ),
    "MERLIN_FLASHINFER_WORKLOAD_TILE": lambda: _e2_strict_switch(
        "MERLIN_FLASHINFER_WORKLOAD_TILE", default=False
    ),
    # --- GDN in_proj_ba split-K (sm_86, small M) ---
    # Triton split-K GEMM for the unquantized GDN in_proj_ba at M <= 16 tokens. On by
    # default; VLLM_GDN_BA_SPLITK=0 keeps cuBLAS. Registered here (not read from
    # os.environ) so it is part of the compile cache key.
    "VLLM_GDN_BA_SPLITK": lambda: _e2_strict_switch(
        "VLLM_GDN_BA_SPLITK", default=True, legacy="int"
    ),
    # --- MTP draft-step seq_lens without a device sync ---
    # Draft step >= 2 takes the previous draft build's CPU seq_lens + 1 instead of a
    # blocking seq_lens.cpu(). On by default; VLLM_DRAFT_SEQ_LENS_NOSYNC=0 disables it.
    # VLLM_DRAFT_SEQ_LENS_VERIFY=1 also syncs, compares, logs mismatches and uses the
    # synced value (diagnostic; off by default). Registered here (not read from
    # os.environ) so both are part of the compile cache key.
    "VLLM_DRAFT_SEQ_LENS_NOSYNC": lambda: _e2_strict_switch(
        "VLLM_DRAFT_SEQ_LENS_NOSYNC", default=True, legacy="int"
    ),
    # None when unset so unset and explicit 0 are distinct compile factors.
    "VLLM_DRAFT_SEQ_LENS_VERIFY": lambda: _e2_strict_switch(
        "VLLM_DRAFT_SEQ_LENS_VERIFY", legacy="int", none_if_unset=True
    ),
    # --- MTP draft decode planned from CPU bounds, no seq_lens sync (draft step 1+) ---
    # Plans the FlashInfer fa2 draft decode from the CPU upper bound on seq_lens when the
    # bounds provably give the same schedule as the true lengths, and writes the true page
    # table on the GPU; otherwise syncs exactly as before. Off by default;
    # VLLM_DRAFT_BOUNDED_PLAN=1 enables it. VLLM_DRAFT_BOUNDED_PLAN_VERIFY=1 also syncs,
    # checks bounds / schedule / page table against the synced lengths, logs mismatches and
    # uses the exact path on a mismatch (diagnostic). Both are host-side builder knobs and
    # are listed in compile_factors' ignored set, so a flip reuses the AOT cache.
    "VLLM_DRAFT_BOUNDED_PLAN": lambda: _e2_strict_switch(
        "VLLM_DRAFT_BOUNDED_PLAN", default=False, legacy="int"
    ),
    # None when unset (diagnostic knob; not a compile factor, see compile_factors).
    "VLLM_DRAFT_BOUNDED_PLAN_VERIFY": lambda: _e2_strict_switch(
        "VLLM_DRAFT_BOUNDED_PLAN_VERIFY", legacy="int", none_if_unset=True
    ),
    # --- Target (verify) FlashInfer build without the seq_lens sync ---
    # Right after post_update the runner enqueues a pinned non-blocking D2H copy of
    # num_computed_tokens + an event; the next verify build waits on that event only (not on
    # the draft steps queued behind it) and computes the EXACT seq_lens on the CPU (same
    # values seq_lens.cpu() returns, so the page table and FlashInfer plan are identical).
    # Off by default; VLLM_TARGET_SEQ_LENS_ASYNC=1 enables it. _VERIFY=1 also syncs, compares
    # against seq_lens.cpu(), logs and uses the synced lengths on a mismatch (diagnostic).
    # Both are registered runtime controls (not read from os.environ) and are excluded from the
    # compile cache key (MERLIN_IGNORED below).
    "VLLM_TARGET_SEQ_LENS_ASYNC": lambda: _e2_strict_switch(
        "VLLM_TARGET_SEQ_LENS_ASYNC", default=False, legacy="int"
    ),
    # None when unset, keeping it distinct from an explicit 0; a runtime control,
    # excluded from the compile cache key (MERLIN_IGNORED).
    "VLLM_TARGET_SEQ_LENS_ASYNC_VERIFY": lambda: _e2_strict_switch(
        "VLLM_TARGET_SEQ_LENS_ASYNC_VERIFY", legacy="int", none_if_unset=True
    ),
    # The same for pipeline stages, beside
    # VLLM_TARGET_SEQ_LENS_ASYNC=1. The last stage takes its snapshot as a single stage does;
    # an earlier stage counts on the CPU and waits only for the rejected-draft counts, which
    # the last stage sends before it drafts (vllm/v1/worker/gpu/target_seq_lens.py).
    "VLLM_TARGET_SEQ_LENS_ASYNC_PP": lambda: _e2_strict_switch(
        "VLLM_TARGET_SEQ_LENS_ASYNC_PP", default=False
    ),
    # See its declaration. Default off.
    "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE": lambda: _e2_strict_switch(
        "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE", default=False, legacy="int"
    ),
    # See its declaration. Default off.
    "VLLM_RECOVERSSM_PP_SPLIT_RECV": lambda: _e2_strict_switch(
        "VLLM_RECOVERSSM_PP_SPLIT_RECV", default=False
    ),
    # --- GDN metadata host trims (see their declaration). Default off. ---
    # VLLM_GDN_SHARED_ALIGN_INDEX=1: the align-mode state-index gather index is
    # computed once per batch and reused by every GDN group (update_block_table)
    # instead of being re-derived per group.
    "VLLM_GDN_SHARED_ALIGN_INDEX": lambda: _e2_strict_switch(
        "VLLM_GDN_SHARED_ALIGN_INDEX", default=False, legacy="int"
    ),
    # VLLM_GDN_DECODE_FASTPATH=1: pure spec-decode FULL-graph batches whose spec
    # rows are a prefix of the batch stage the GDN metadata with slices and
    # fills instead of CPU-mask advanced indexing and H2D copies, and skip the
    # accepted-count work RecoverSSM overrides with ones.
    "VLLM_GDN_DECODE_FASTPATH": lambda: _e2_strict_switch(
        "VLLM_GDN_DECODE_FASTPATH", default=False, legacy="int"
    ),
    # Opt-in switch enabling the
    # four interconnect-independent host-sync flags on 27B TP1 / no-P2P rows.
    "MERLIN_27B_HOST_SYNC_ALL_ROWS": lambda: _e2_strict_switch(
        "MERLIN_27B_HOST_SYNC_ALL_ROWS", default=False
    ),
    # RecoverSSM commit execution mode (see its declaration); runtime only.
    "VLLM_RECOVERSSM_COMMIT_GRAPH": lambda: os.getenv(
        "VLLM_RECOVERSSM_COMMIT_GRAPH", ""
    ).strip(),
    # Debug-only RecoverSSM ownership check (see its declaration).
    "VLLM_RECOVERSSM_CHECK_OWNERSHIP": lambda: _e2_strict_switch(
        "VLLM_RECOVERSSM_CHECK_OWNERSHIP", default=False, legacy="int"
    ),
    # --- end of the 27B lane knobs ---
    # --- Opt-in Qwen3.5 MoE / single-card memory knobs (off by default) ---
    "MERLIN_MOE_UNIFORM_VERIFY": lambda: _e2_strict_switch("MERLIN_MOE_UNIFORM_VERIFY"),
    "MERLIN_MOE_PLAN_CACHE": lambda: _e2_strict_switch(
        "MERLIN_MOE_PLAN_CACHE", default=False
    ),
    "MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC": lambda: _e2_strict_switch(
        "MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC", default=False
    ),
    "MERLIN_MOE_TARGET_SEQ_LENS_ASYNC": lambda: _e2_strict_switch(
        "MERLIN_MOE_TARGET_SEQ_LENS_ASYNC", default=False
    ),
    "MERLIN_SHARE_DRAFT_WORKSPACE": lambda: _e2_strict_switch(
        "MERLIN_SHARE_DRAFT_WORKSPACE"
    ),
    # Strict 0/1, default off.
    "MERLIN_SKIP_UNUSED_SHARDS": lambda: _e2_strict_switch(
        "MERLIN_SKIP_UNUSED_SHARDS"
    ),
    "VLLM_MERLIN_VISION_ROTARY_INPLACE": lambda: _e2_strict_switch(
        "VLLM_MERLIN_VISION_ROTARY_INPLACE"
    ),
    "VLLM_HOST_EMBED_TABLE": lambda: _e2_strict_switch(
        "VLLM_HOST_EMBED_TABLE", legacy="eq1", none_if_unset=True
    ),
    # Timeout for PLE weight loading and TP worker registration.
    "VLLM_PLE_OFFLOAD_READY_TIMEOUT": lambda: float(
        os.getenv("VLLM_PLE_OFFLOAD_READY_TIMEOUT", "600")
    ),
    # Step-keyed block-verification draws; see the declaration.
    "VLLM_SPEC_STEP_KEYED_RNG": lambda: _e2_strict_switch(
        "VLLM_SPEC_STEP_KEYED_RNG", default=False
    ),
    # Reject misspelled boolean values.
    "VLLM_SPEC_STABLE_RESIDUAL": lambda: _e2_strict_switch(
        "VLLM_SPEC_STABLE_RESIDUAL", default=True
    ),
    # Read in vllm/merlin/spec_residual_diag.py.
    "MERLIN_SPEC_RESIDUAL_DIAG": lambda: _e2_strict_switch(
        "MERLIN_SPEC_RESIDUAL_DIAG", default=False
    ),
    "MERLIN_SPEC_RESIDUAL_DIAG_OUT": lambda: os.getenv(
        "MERLIN_SPEC_RESIDUAL_DIAG_OUT", ""
    ).strip(),
    # --- Flash-Next fork knobs; see the TYPE_CHECKING block for
    # which of these are compile/capture factors and which are ignored.
    # Compile/capture factors.
    "VLLM_QSA_KV_CLIP_COUNT": lambda: os.getenv("VLLM_QSA_KV_CLIP_COUNT", "").strip(),
    # Capture-configuration factor, fixed in C++; raw passthrough for the hash.
    "MERLIN_TOPK_EXACT_MEDIUM": lambda: os.getenv("MERLIN_TOPK_EXACT_MEDIUM", None),
    # Dense Qwen4Exp FFN switch; strict "0"/"1", anything else raises.
    "VLLM_QWEN4EXP_DENSE_FFN": lambda: _e2_strict_switch(
        "VLLM_QWEN4EXP_DENSE_FFN", default=False
    ),
    # Runtime only; all of the following are in compile_factors.ignored_factors.
    "VLLM_QSA_KV_SCALES": lambda: os.getenv("VLLM_QSA_KV_SCALES", "").strip(),
    "VLLM_E2_GUARD_MODE": lambda: (
        os.getenv("VLLM_E2_GUARD_MODE", "warn").strip().lower()
    ),
    "VLLM_E2_GUARD_INTERVAL": lambda: os.getenv("VLLM_E2_GUARD_INTERVAL", "0.05"),
    "VLLM_E2_GUARD_TRANSPORT": lambda: (
        os.getenv("VLLM_E2_GUARD_TRANSPORT", "mapped").strip().lower()
    ),
    "VLLM_E2_MEMSTATS": lambda: os.getenv("VLLM_E2_MEMSTATS", "0"),
    "VLLM_E2_MEMSTATS_DIR": lambda: os.getenv("VLLM_E2_MEMSTATS_DIR", ""),
    "VLLM_PLE_OFFLOAD_HOME_DEVICE": lambda: os.getenv(
        "VLLM_PLE_OFFLOAD_HOME_DEVICE", ""
    ).strip(),
    "VLLM_PLE_PROGRESS_DEADLINE_S": lambda: float(
        os.getenv("VLLM_PLE_PROGRESS_DEADLINE_S", "").strip() or "300"
    ),
    # PLE offload process: NumPy n-gram ID path (default off). Strict "0"/"1".
    "VLLM_E2_PLE_FAST_IDS": lambda: _e2_strict_switch(
        "VLLM_E2_PLE_FAST_IDS", default=False
    ),
    # Stage-0 runner: early PLE request after prepare_inputs (default off).
    "VLLM_E2_PLE_EARLY_REQUEST": lambda: _e2_strict_switch(
        "VLLM_E2_PLE_EARLY_REQUEST", default=False
    ),
    # Stage-0 TP0: PLE D2H-done events with blocking sync (default off).
    "VLLM_E2_PLE_BLOCKING_SYNC": lambda: _e2_strict_switch(
        "VLLM_E2_PLE_BLOCKING_SYNC", default=False
    ),
    # Qwen 4 / Flash-Next stage-0 TP0: GPU-written PLE input-ready word (default off).
    "MERLIN_QWEN4_PLE_GPU_READY": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_PLE_GPU_READY", default=False
    ),
    # Official Qwen 4 TP>1 spec verify: sparse top-M target logits (default off).
    "MERLIN_QWEN4_SPARSE_VERIFY_LOGITS": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_SPARSE_VERIFY_LOGITS", default=False
    ),
    # Qwen3.5 on CUDA: 0 = torch.compile path (3.0.2.5), 1 = 0.35 eager + breakable.
    "MERLIN_QWEN35_EAGER": lambda: _e2_strict_switch(
        "MERLIN_QWEN35_EAGER", default=False
    ),
    # PLE and Hy4 Engram table storage. Strict ram|disk.
    "VLLM_E2_PLE_STORE": lambda: _ple_store_value(),
    "VLLM_E2_PLE_WARM": lambda: _e2_strict_switch("VLLM_E2_PLE_WARM", default=True),
    "VLLM_E2_PLE_DISK_THREADS": lambda: _ple_disk_threads(),
    # Seconds between `topk-exact-counters` lines from each GPU worker
    # (0, the default, disables the reader entirely). The line reports the
    # medium-path exact-restart counters; see
    # vllm/models/qwen4_exp/nvidia/ops/topk_counters.py.
    "MERLIN_TOPK_EXACT_COUNTERS_LOG": lambda: int(
        os.getenv("MERLIN_TOPK_EXACT_COUNTERS_LOG", "0")
    ),
    # Fallback slot count for the counter reader on a build WITHOUT the
    # persistent_topk_exact_counters_slots op (pre-tie-determinism). This tree registers
    # that op, so topk_counters.slot_count() never consults the variable here.
    # Raw passthrough: the reader's int(os.getenv(..., "5")) is the parser.
    "MERLIN_TOPK_COUNTER_SLOTS": lambda: os.getenv("MERLIN_TOPK_COUNTER_SLOTS", None),
    # Family-name aliases; raw passthrough, flashnext_family.py is the parser.
    "VLLM_FLASHNEXT_FAMILY_ALIASES": lambda: os.getenv(
        "VLLM_FLASHNEXT_FAMILY_ALIASES", ""
    ),
    # Qwen3.5-lineage names; raw passthrough, qwen35_family.py is the parser.
    "MERLIN_QWEN35_ARCH_ALIASES": lambda: os.getenv("MERLIN_QWEN35_ARCH_ALIASES", ""),
    # Script guard server default; raw passthrough, script_guard.py parses it.
    "MERLIN_SCRIPT_GUARD": lambda: os.getenv("MERLIN_SCRIPT_GUARD", ""),
    "MERLIN_MODEL_TITLE": lambda: os.getenv("MERLIN_MODEL_TITLE", "").strip(),
    # Drafted/verified token counts from the host for plain MTP (vllm/merlin/draft_counts.py).
    "MERLIN_MIN_P_SPLIT": lambda: _e2_strict_switch(
        "MERLIN_MIN_P_SPLIT", default=True
    ),
    "MERLIN_RESERVE_VERIFY_BUFFERS": lambda: _e2_strict_switch(
        "MERLIN_RESERVE_VERIFY_BUFFERS", default=True
    ),
    "MERLIN_PROMPT_STEPS_TO": lambda: _e2_nonneg_int("MERLIN_PROMPT_STEPS_TO"),
    "MERLIN_HUMMING_PTX_NAMES": lambda: _e2_strict_switch("MERLIN_HUMMING_PTX_NAMES"),
    "MERLIN_SPEC_COUNTS_ON_HOST": lambda: _e2_strict_switch(
        "MERLIN_SPEC_COUNTS_ON_HOST", default=False
    ),
    # Exact-size cudaHostAllocMapped UVA allocator + CMA-aware PLE warm-up (runtime-only).
    "MERLIN_PINNED_UVA_EXACT": lambda: _e2_strict_switch(
        "MERLIN_PINNED_UVA_EXACT", default=False
    ),
    "MERLIN_HOST_MEM_SUBTRACT_CMA": lambda: _e2_strict_switch(
        "MERLIN_HOST_MEM_SUBTRACT_CMA", default=False
    ),
    "MERLIN_PLE_WARM_THREADS": lambda: _e2_nonneg_int("MERLIN_PLE_WARM_THREADS", 0),
    # --ple-store disk residency: unset keep = on for the BF16 table only.
    "MERLIN_PLE_KEEP": lambda: _e2_strict_switch("MERLIN_PLE_KEEP", none_if_unset=True),
    "MERLIN_PLE_MLOCK": lambda: _e2_strict_switch("MERLIN_PLE_MLOCK", default=False),
    # Determinism toggle. See the declaration block above for the AOT /
    # capture classification. It is absent from ignored_factors on purpose, so
    # it is hashed into the compile cache key.
    "MERLIN_QSA_SORT": lambda: _e2_strict_switch(
        "MERLIN_QSA_SORT", default=True, legacy="int"
    ),
    # GDN in_proj_ba on the aux stream; see the declaration block above.
    "VLLM_GDN_BA_AUX_STREAM": lambda: _e2_strict_switch(
        "VLLM_GDN_BA_AUX_STREAM", default=False
    ),
    # See the declaration.
    "VLLM_FLA_PACKED_DECODE_VERIFY_PARITY": lambda: _e2_strict_switch(
        "VLLM_FLA_PACKED_DECODE_VERIFY_PARITY", default=False
    ),
    # See the declaration.
    "MERLIN_GDN_PREFILL_INLINE_WY": lambda: _e2_strict_switch(
        "MERLIN_GDN_PREFILL_INLINE_WY", default=False
    ),
    # persistent_topk kernel switches. Raw passthroughs kept for the hash
    # (the C++ policy is fixed and reads none of them); see the declaration block.
    # MERLIN_TOPK_EXACT_MEDIUM is registered once, earlier in this dict.
    "MERLIN_TOPK_EXACT_DECODE": lambda: os.getenv("MERLIN_TOPK_EXACT_DECODE", None),
    "MERLIN_TOPK_DET_LARGE": lambda: os.getenv("MERLIN_TOPK_DET_LARGE", None),
    # In-kernel canonical emission; see the declaration block. Hashed: it
    # changes the captured sequence.
    "MERLIN_TOPK_SORTED_EMIT": lambda: os.getenv(
        "MERLIN_TOPK_SORTED_EMIT",
        SHIPPED_KERNEL_TOGGLE_DEFAULTS["MERLIN_TOPK_SORTED_EMIT"],
    ),
    # Marlin MoE per-shape block size / thread config. Raw
    # passthrough; marlin_moe_cfg.py parses it.
    "MERLIN_MARLIN_MOE_CFG": lambda: os.getenv("MERLIN_MARLIN_MOE_CFG", None),
    "MERLIN_INKLING2_MARLIN_CFG": lambda: os.getenv("MERLIN_INKLING2_MARLIN_CFG"),
    "MERLIN_INKLING2_FUSED_ROUTE": lambda: _e2_strict_switch(
        "MERLIN_INKLING2_FUSED_ROUTE", default=False
    ),
    "MERLIN_QWEN4_HC_FUSED": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_HC_FUSED", default=True
    ),
    "MERLIN_QWEN4_HC_PREFILL_FUSED": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_HC_PREFILL_FUSED", default=False
    ),
    "MERLIN_QWEN4_HC_SM8X_DOWN": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_HC_SM8X_DOWN", default=False
    ),
    "MERLIN_QWEN4_HC_SM8X_SMALL_M": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_HC_SM8X_SMALL_M", default=False
    ),
    "MERLIN_SM86_SKINNY_GEMM": lambda: _e2_strict_switch(
        "MERLIN_SM86_SKINNY_GEMM", default=False
    ),
    "MERLIN_QWEN4_GDN_W8_SMALLM": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_GDN_W8_SMALLM", default=False
    ),
    "MERLIN_HUMMING_FULL_K": lambda: _e2_strict_switch(
        "MERLIN_HUMMING_FULL_K", default=True
    ),
    "MERLIN_HUMMING_EP_INDEXED": lambda: _e2_strict_switch(
        "MERLIN_HUMMING_EP_INDEXED", default=True
    ),
    "MERLIN_QWEN4_GDN_BA_OVERLAP": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_GDN_BA_OVERLAP", default=True
    ),
    "MERLIN_QWEN4_MOE_ALIGN_FUSED": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_MOE_ALIGN_FUSED", default=True
    ),
    "MERLIN_QWEN4_MOE_ALIGN_FUSED_512": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_MOE_ALIGN_FUSED_512", default=False
    ),
    "MERLIN_QWEN35_MOE_ALIGN_FUSED": lambda: _e2_strict_switch(
        "MERLIN_QWEN35_MOE_ALIGN_FUSED", default=False
    ),
    "MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS": lambda: _e2_nonneg_int(
        "MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS", default=0
    ),

    "MERLIN_QWEN4_SUFFIX_DRAFT": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_SUFFIX_DRAFT", default=True
    ),

    "MERLIN_QWEN4_QSA_V_HEADROOM": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_QSA_V_HEADROOM", default=True
    ),
    "MERLIN_QWEN4_SUFFIX_WIDE": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_SUFFIX_WIDE", default=False
    ),

    "MERLIN_QWEN4_DFLASH_ADAPTIVE_W": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_DFLASH_ADAPTIVE_W", default=False
    ),
    "MERLIN_QWEN4_STEP_MS": lambda: os.getenv("MERLIN_QWEN4_STEP_MS", ""),
    "MERLIN_QWEN4_WIDTH_SWEEP": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_WIDTH_SWEEP", default=False
    ),
    "MERLIN_QWEN4_QSA_SPARSE_PREFILL": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_QSA_SPARSE_PREFILL", default=True
    ),
    "MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER", default=True
    ),

    "MERLIN_QWEN4_SM86_GDN_PREFILL": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_SM86_GDN_PREFILL", default=False
    ),
    "MERLIN_QWEN4_SM86_QSA_DECODE": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_SM86_QSA_DECODE", default=True
    ),
    "MERLIN_QWEN4_QSA_E4M3_FOLD": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_QSA_E4M3_FOLD", default=False
    ),
    "MERLIN_QWEN4_QSA_PAD_ZERO": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_QSA_PAD_ZERO", default=True
    ),

    "MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86", default=False
    ),
    "MERLIN_QWEN4_QSA_INT16_UNPACK": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_QSA_INT16_UNPACK", default=False
    ),
    "MERLIN_FN_QSA_INT16_UNPACK": lambda: _e2_strict_switch(
        "MERLIN_FN_QSA_INT16_UNPACK", default=False
    ),
    "MERLIN_QWEN4_DRAFT_SPLITK": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_DRAFT_SPLITK", default=False
    ),
    "MERLIN_QWEN4_SHORT_DRAFT": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_SHORT_DRAFT", default=False
    ),
    "MERLIN_DRAFT_PACKED_TOPK": lambda: _e2_strict_switch(
        "MERLIN_DRAFT_PACKED_TOPK", default=False
    ),
    "MERLIN_DFLASH2_ONE_MASK_ROW": lambda: _e2_strict_switch(
        "MERLIN_DFLASH2_ONE_MASK_ROW", default=False
    ),
    "MERLIN_DFLASH_NO_BLOCK_DROP": lambda: _e2_strict_switch(
        "MERLIN_DFLASH_NO_BLOCK_DROP", default=True
    ),

    "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT", default=True
    ),
    "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT_MIN_LEN": lambda: _e2_nonneg_int(
        "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT_MIN_LEN", 65536
    ),
    "MERLIN_QWEN4_HCSP_DECODE_TUNE": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_HCSP_DECODE_TUNE", default=False
    ),
    "MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS": lambda: _e2_nonneg_int(
        "MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS", 0
    ),
    "MERLIN_QWEN4_HCSP_PREFILL": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_HCSP_PREFILL", default=False
    ),
    "MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS": lambda: _e2_positive_int(
        "MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS", 2048
    ),
    "MERLIN_QWEN4_HCSP_PREFILL_PP": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_HCSP_PREFILL_PP", default=False
    ),
    "MERLIN_QWEN4_FINAL_LAYER_KV": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_FINAL_LAYER_KV", default=False
    ),

    "MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK", default=False
    ),
    "MERLIN_QSA_PREFILL_CUT_TOPK": lambda: _e2_strict_switch(
        "MERLIN_QSA_PREFILL_CUT_TOPK", default=False
    ),
    "MERLIN_QWEN4_QSA_INDEXER_DIGEST_DIR": lambda: os.getenv(
        "MERLIN_QWEN4_QSA_INDEXER_DIGEST_DIR", ""
    ).strip(),
    # (GitHub #50, default off)
    "MERLIN_FA2_TRITON_SPLITKV": lambda: _e2_strict_switch(
        "MERLIN_FA2_TRITON_SPLITKV", default=False
    ),
    # (GitHub #50, default off)
    "MERLIN_DFLASH_SM86_LINEAR": lambda: _e2_strict_switch(
        "MERLIN_DFLASH_SM86_LINEAR", default=False
    ),
    # Verify graphs, draft width
    "MERLIN_MUSE_UNIFORM_VERIFY": lambda: _e2_strict_switch(
        "MERLIN_MUSE_UNIFORM_VERIFY", default=False
    ),
    # Super VL FULL-graph MTP verify (strict 0/1, off)
    "MERLIN_NEMOTRON_UNIFORM_VERIFY": lambda: _e2_strict_switch(
        "MERLIN_NEMOTRON_UNIFORM_VERIFY", default=False
    ),
    # Mamba-2 RecoverSSM commit CUDA graph (strict 0/1, off)
    "MERLIN_MAMBA2_COMMIT_GRAPH": lambda: _e2_strict_switch(
        "MERLIN_MAMBA2_COMMIT_GRAPH", default=False
    ),
    # sm_86 Q=5 Mamba-2 verify launch config (strict 0/1, off)
    "MERLIN_MAMBA2_SM86_Q5_CONFIG": lambda: _e2_strict_switch(
        "MERLIN_MAMBA2_SM86_Q5_CONFIG", default=False
    ),
    "MERLIN_MUSE_ADAPTIVE_W": lambda: _e2_strict_switch(
        "MERLIN_MUSE_ADAPTIVE_W", default=False
    ),
    "MERLIN_MUSE_SUFFIX_DRAFT": lambda: _e2_strict_switch(
        "MERLIN_MUSE_SUFFIX_DRAFT", default=False
    ),
    "MERLIN_MUSE_SPARSE_VERIFY": lambda: _e2_strict_switch(
        "MERLIN_MUSE_SPARSE_VERIFY", default=False
    ),
    "MERLIN_MUSE_ROPE_ONCE": lambda: _e2_strict_switch(
        "MERLIN_MUSE_ROPE_ONCE", default=False
    ),
    "MERLIN_MUSE_ROPE_ON_THE_FLY": lambda: _e2_strict_switch(
        "MERLIN_MUSE_ROPE_ON_THE_FLY", default=False
    ),
    "MERLIN_MUSE_QK_ROPE_FUSE": lambda: _e2_strict_switch(
        "MERLIN_MUSE_QK_ROPE_FUSE", default=False
    ),
    "MERLIN_MUSE_QK_ROPE_STORE": lambda: _e2_strict_switch(
        "MERLIN_MUSE_QK_ROPE_STORE", default=False
    ),
    "MERLIN_MUSE_DRAFT_WINDOW": lambda: _e2_strict_switch(
        "MERLIN_MUSE_DRAFT_WINDOW", default=False
    ),
    "MERLIN_MUSE_SPLIT_FC": lambda: _e2_strict_switch(
        "MERLIN_MUSE_SPLIT_FC", default=False
    ),
    "MERLIN_MUSE_FUSE_SILU_ROT": lambda: _e2_strict_switch(
        "MERLIN_MUSE_FUSE_SILU_ROT", default=False
    ),
    "MERLIN_MUSE_FUSE_BLOCK_END": lambda: _e2_strict_switch(
        "MERLIN_MUSE_FUSE_BLOCK_END", default=False
    ),
    "MERLIN_MUSE_PREFILL_OVERLAP": lambda: _e2_strict_switch(
        "MERLIN_MUSE_PREFILL_OVERLAP", default=False
    ),
    "MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS": lambda: _e2_positive_int(
        "MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS", 1024
    ),

    "MERLIN_MUSE_LONG_PREFILL_ATTN": lambda: _e2_strict_switch(
        "MERLIN_MUSE_LONG_PREFILL_ATTN", default=False
    ),
    "MERLIN_MUSE_LONG_PREFILL_MIN_KV": lambda: _e2_positive_int(
        "MERLIN_MUSE_LONG_PREFILL_MIN_KV", 16384
    ),
    "MERLIN_MUSE_LONG_PREFILL_FP16_PV": lambda: _e2_strict_switch(
        "MERLIN_MUSE_LONG_PREFILL_FP16_PV", default=False
    ),
    "MERLIN_MUSE_SHORT_DRAFT": lambda: _e2_strict_switch(
        "MERLIN_MUSE_SHORT_DRAFT", default=False
    ),
    "MERLIN_MUSE_ROWS_32": lambda: _e2_strict_switch(
        "MERLIN_MUSE_ROWS_32", default=False
    ),
    "MERLIN_MUSE_STEP_MS": lambda: os.getenv("MERLIN_MUSE_STEP_MS", ""),
    # Seconds one clip may take to read, 0 = no end (merlin/video_deadline.py).
    "MERLIN_VIDEO_DECODE_TIMEOUT": lambda: _e2_nonneg_int(
        "MERLIN_VIDEO_DECODE_TIMEOUT"
    ),
    "MERLIN_MUSE_WIDTH_SWEEP": lambda: _e2_strict_switch(
        "MERLIN_MUSE_WIDTH_SWEEP", default=False
    ),
    "MERLIN_MUSE_DRAFT_SHADOW": lambda: os.getenv("MERLIN_MUSE_DRAFT_SHADOW", ""),
    "MERLIN_MUSE_DRAFT_PROBABILISTIC": lambda: _e2_strict_switch(
        "MERLIN_MUSE_DRAFT_PROBABILISTIC", default=False
    ),
    # TP2 chunked prefill CustomAllreduce
    "MERLIN_CUSTOM_AR_PREFILL_CHUNK": lambda: _e2_strict_switch(
        "MERLIN_CUSTOM_AR_PREFILL_CHUNK", default=False
    ),
    "MERLIN_SAMPLED_VERIFY_EXACT_MASK": lambda: _e2_strict_switch(
        "MERLIN_SAMPLED_VERIFY_EXACT_MASK", default=False
    ),
    "MERLIN_INKLING2_VERIFY": lambda: _e2_strict_switch(
        "MERLIN_INKLING2_VERIFY", default=False
    ),
    # Blank/unset is preserved as OFF.
    "MERLIN_MARLIN_DENSE_CFG": lambda: os.getenv("MERLIN_MARLIN_DENSE_CFG", None),
    # Static cold-expert offload: raw passthroughs; cold_experts_plan.py parses them.
    "MERLIN_COLD_EXPERTS": lambda: os.getenv("MERLIN_COLD_EXPERTS", None),
    "MERLIN_COLD_EXPERTS_LAYERS": lambda: os.getenv("MERLIN_COLD_EXPERTS_LAYERS", None),
    "MERLIN_COLD_EXPERTS_HOT_FRAC": lambda: os.getenv("MERLIN_COLD_EXPERTS_HOT_FRAC", None),
    # Cold-expert batched promotion + bounded GPU prefill staging.
    "MERLIN_COLD_STAGE": lambda: _e2_strict_switch("MERLIN_COLD_STAGE", default=False),
    "MERLIN_COLD_STAGE_MB": lambda: _e2_positive_int("MERLIN_COLD_STAGE_MB", 48),
    "MERLIN_COLD_STAGE_MIN_HITS": lambda: _e2_positive_int("MERLIN_COLD_STAGE_MIN_HITS", 8),
    "MERLIN_COLD_STAGE_MIN_TOKENS": lambda: _e2_positive_int("MERLIN_COLD_STAGE_MIN_TOKENS", 33),
    "MERLIN_COLD_STAGE_BURST": lambda: _e2_nonneg_int("MERLIN_COLD_STAGE_BURST", 16),
    "MERLIN_COLD_STAGE_PREFILL_OPT": lambda: _e2_strict_switch(
        "MERLIN_COLD_STAGE_PREFILL_OPT", default=False
    ),

    "MERLIN_EXPERT_HOT_COUNTS": lambda: os.getenv("MERLIN_EXPERT_HOT_COUNTS", None),
    "MERLIN_EXPERT_HOT_MMAX": lambda: os.getenv("MERLIN_EXPERT_HOT_MMAX", None),
    "MERLIN_EXPERT_HOT_POLL_S": lambda: os.getenv("MERLIN_EXPERT_HOT_POLL_S", None),
    "MERLIN_EXPERT_HOT_WINDOW_STEPS": lambda: os.getenv("MERLIN_EXPERT_HOT_WINDOW_STEPS", None),
    "MERLIN_EXPERT_HOT_WINDOWS": lambda: os.getenv("MERLIN_EXPERT_HOT_WINDOWS", None),

    "MERLIN_COLD_EXPERTS_ADAPTIVE": lambda: os.getenv("MERLIN_COLD_EXPERTS_ADAPTIVE", None),
    "MERLIN_COLD_EXPERTS_ADAPTIVE_PERIOD": lambda: os.getenv("MERLIN_COLD_EXPERTS_ADAPTIVE_PERIOD", None),
    "MERLIN_COLD_EXPERTS_ADAPTIVE_SWAPS": lambda: os.getenv("MERLIN_COLD_EXPERTS_ADAPTIVE_SWAPS", None),
    "MERLIN_COLD_EXPERTS_ADAPTIVE_WINDOW": lambda: os.getenv("MERLIN_COLD_EXPERTS_ADAPTIVE_WINDOW", None),
    "MERLIN_COLD_EXPERTS_ADAPTIVE_MARGIN": lambda: os.getenv("MERLIN_COLD_EXPERTS_ADAPTIVE_MARGIN", None),
    "MERLIN_COLD_EXPERTS_ADAPTIVE_MMAX": lambda: os.getenv("MERLIN_COLD_EXPERTS_ADAPTIVE_MMAX", None),

    "MERLIN_HY4_DFLY_GRAPHS": lambda: os.getenv("MERLIN_HY4_DFLY_GRAPHS", None),

    "MERLIN_HY4_DFLY_SKIP_UNUSED_CLEAR": lambda: _e2_strict_switch(
        "MERLIN_HY4_DFLY_SKIP_UNUSED_CLEAR"
    ),

    "MERLIN_HY4_ADAPTIVE_GATHER_COPY": lambda: _e2_strict_switch(
        "MERLIN_HY4_ADAPTIVE_GATHER_COPY"
    ),
    "MERLIN_HY4_SNAPSHOT_GATHER_COPY": lambda: _e2_strict_switch(
        "MERLIN_HY4_SNAPSHOT_GATHER_COPY"
    ),

    "MERLIN_HY4_SWA_WINDOW_REUSE": lambda: os.getenv("MERLIN_HY4_SWA_WINDOW_REUSE", None),

    "MERLIN_HY4_FUSE_IHC": lambda: os.getenv("MERLIN_HY4_FUSE_IHC", None),
    "MERLIN_HY4_CHAIN_INDEXER": lambda: _e2_strict_switch("MERLIN_HY4_CHAIN_INDEXER"),
    "MERLIN_HY4_CHAIN_IHC": lambda: _e2_strict_switch("MERLIN_HY4_CHAIN_IHC"),
    "MERLIN_HY4_CHAIN_MOE": lambda: _e2_strict_switch("MERLIN_HY4_CHAIN_MOE"),

    "MERLIN_HY4_ENGRAM_EPILOGUE": lambda: _e2_strict_switch(
        "MERLIN_HY4_ENGRAM_EPILOGUE"
    ),
    "MERLIN_HY4_ENGRAM_LOOKUP_NORM": lambda: _e2_strict_switch(
        "MERLIN_HY4_ENGRAM_LOOKUP_NORM"
    ),
    "MERLIN_HY4_ATTN_GATE": lambda: _e2_strict_switch("MERLIN_HY4_ATTN_GATE"),
    "MERLIN_HY4_BF16_GEMM": lambda: _e2_strict_switch("MERLIN_HY4_BF16_GEMM"),
    "MERLIN_HY4_SKINNY_GEMM": lambda: _e2_strict_switch("MERLIN_HY4_SKINNY_GEMM"),

    "MERLIN_HY4_INDEXER_FAST": lambda: os.getenv("MERLIN_HY4_INDEXER_FAST", None),
    "MERLIN_HY4_INDEXER_FAST2": lambda: os.getenv("MERLIN_HY4_INDEXER_FAST2", None),

    "MERLIN_HY4_FUSED_ROUTER": lambda: os.getenv("MERLIN_HY4_FUSED_ROUTER", None),
    # Both default off; workspace is hashed.
    "MERLIN_HY4_MEMORY_READBACK": lambda: _e2_strict_switch(
        "MERLIN_HY4_MEMORY_READBACK", default=False
    ),
    "MERLIN_HY4_PREFILL_WORKSPACE": lambda: _e2_strict_switch(
        "MERLIN_HY4_PREFILL_WORKSPACE", default=False
    ),

    "MERLIN_HY4_PREFILL_ATTN": lambda: _e2_strict_switch(
        "MERLIN_HY4_PREFILL_ATTN", default=False
    ),

    "MERLIN_HY4_SWA_MULTIROW": lambda: _e2_strict_switch(
        "MERLIN_HY4_SWA_MULTIROW", default=False
    ),

    "MERLIN_HY4_OCC_KERNELS": lambda: _e2_strict_switch(
        "MERLIN_HY4_OCC_KERNELS", default=False
    ),

    "MERLIN_HY4_INDEXER_SELECT": lambda: os.getenv("MERLIN_HY4_INDEXER_SELECT", None),

    "MERLIN_HY4_INDEXPAGE": lambda: _e2_strict_switch("MERLIN_HY4_INDEXPAGE"),

    "MERLIN_HY4_SPARSE_DECODE": lambda: os.getenv("MERLIN_HY4_SPARSE_DECODE", None),
    "MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK": lambda: os.getenv(
        "MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK", None
    ),

    "MERLIN_HY4_SPARSE_SPLIT_32": lambda: _e2_strict_switch(
        "MERLIN_HY4_SPARSE_SPLIT_32", default=False
    ),
    "MERLIN_HY4_SPARSE_DECODE_GRAPHS": lambda: _e2_strict_switch(
        "MERLIN_HY4_SPARSE_DECODE_GRAPHS", default=False
    ),
    "MERLIN_HY4_SWA_DECODE_MAX_ROWS": lambda: _hy4_swa_decode_max_rows(),
    "MERLIN_HY4_SPARSE_PREFILL": lambda: _e2_strict_switch(
        "MERLIN_HY4_SPARSE_PREFILL", default=False
    ),
    "MERLIN_HY4_E4M3_FOLD": lambda: _e2_strict_switch(
        "MERLIN_HY4_E4M3_FOLD", default=False
    ),
    "MERLIN_HY4_E4M3_U16": lambda: _e2_strict_switch(
        "MERLIN_HY4_E4M3_U16", default=False
    ),
    "MERLIN_HY4_PREFILL_U16": lambda: _e2_strict_switch(
        "MERLIN_HY4_PREFILL_U16", default=False
    ),

    "MERLIN_LATENT_IPC": lambda: os.getenv("MERLIN_LATENT_IPC", None),
    "MERLIN_HY4_PAIR_REDUCE": lambda: _e2_strict_switch("MERLIN_HY4_PAIR_REDUCE"),
    "MERLIN_HY4_GATE_FP32": lambda: _e2_strict_switch("MERLIN_HY4_GATE_FP32"),

    "MERLIN_HY4_ROPE_ON_THE_FLY": lambda: _e2_strict_switch(
        "MERLIN_HY4_ROPE_ON_THE_FLY"
    ),
    "MERLIN_HY4_SELECT_TOPK_UNSORTED": lambda: _e2_strict_switch(
        "MERLIN_HY4_SELECT_TOPK_UNSORTED"
    ),

    "MERLIN_HY4_INDEXER_TILED_SCORER": lambda: _e2_strict_switch(
        "MERLIN_HY4_INDEXER_TILED_SCORER", default=False
    ),
    "MERLIN_HY4_INDEXER_RADIX_SELECT": lambda: _e2_strict_switch(
        "MERLIN_HY4_INDEXER_RADIX_SELECT", default=False
    ),
    "MERLIN_HY4_INDEXER_CAST_REUSE": lambda: _e2_strict_switch(
        "MERLIN_HY4_INDEXER_CAST_REUSE"
    ),
    "MERLIN_HY4_ENGRAM_QUERY_PACK": lambda: _e2_strict_switch(
        "MERLIN_HY4_ENGRAM_QUERY_PACK"
    ),
    "MERLIN_HY4_ENGRAM_EARLY": lambda: _e2_strict_switch("MERLIN_HY4_ENGRAM_EARLY"),
    "MERLIN_HY4_PP0_LOOK_PROBE": lambda: _e2_strict_switch(
        "MERLIN_HY4_PP0_LOOK_PROBE"
    ),
    "MERLIN_HY4_PP_LOOKAHEAD": lambda: _hy4_pp_lookahead_mode(),
    "MERLIN_HY4_DFLY_HEAD_BATCH": lambda: _e2_strict_switch(
        "MERLIN_HY4_DFLY_HEAD_BATCH"
    ),

    "MERLIN_HY4_TARGET_ARGMAX": lambda: _e2_strict_switch(
        "MERLIN_HY4_TARGET_ARGMAX", default=False
    ),
    "MERLIN_HY4_ADAPTIVE_K": lambda: _e2_strict_switch(
        "MERLIN_HY4_ADAPTIVE_K", default=False
    ),
    "MERLIN_HY4_ADAPTIVE_K_STEP_MS": lambda: os.getenv(
        "MERLIN_HY4_ADAPTIVE_K_STEP_MS", ""
    ),
    "MERLIN_HY4_ROUTER_DOWN_OVERLAP": lambda: _e2_strict_switch(
        "MERLIN_HY4_ROUTER_DOWN_OVERLAP"
    ),
    "MERLIN_HY4_MLA_OUTPUT_BUFFER": lambda: _e2_strict_switch(
        "MERLIN_HY4_MLA_OUTPUT_BUFFER"
    ),

    "MERLIN_HY4_DCP_IPC": lambda: _e2_strict_switch("MERLIN_HY4_DCP_IPC"),
    "MERLIN_HY4_DCP_IPC_INDEXER": lambda: _e2_strict_switch(
        "MERLIN_HY4_DCP_IPC_INDEXER"
    ),
    "MERLIN_HY4_ARGMAX_IPC": lambda: _e2_strict_switch("MERLIN_HY4_ARGMAX_IPC"),
    # Boot-memory helpers and the Qwen3 parser literal spans: the
    # one parse for their readers (repack_release.py, load_peak_log.py,
    # parser/qwen3.py). Strict: a value other than "0" or "1" raises.
    "MERLIN_REPACK_RELEASE": lambda: _e2_strict_switch(
        "MERLIN_REPACK_RELEASE", default=True
    ),
    "MERLIN_LOAD_PEAK_LOG": lambda: _e2_strict_switch(
        "MERLIN_LOAD_PEAK_LOG", default=False
    ),
    "MERLIN_MOE_REPACK_CHUNK_MB": lambda: _e2_nonneg_int(
        "MERLIN_MOE_REPACK_CHUNK_MB", 64
    ),

    "MERLIN_MOE_CHUNK_TOKENS": lambda: _e2_nonneg_int("MERLIN_MOE_CHUNK_TOKENS", 0),
    "MERLIN_MOE_TIGHT_WORKSPACE": lambda: _e2_strict_switch(
        "MERLIN_MOE_TIGHT_WORKSPACE", default=False
    ),

    "MERLIN_MOE_ROT_BACKEND": _moe_rot_backend,
    "MERLIN_QWEN3_LITERAL_SPANS": lambda: _e2_strict_switch(
        "MERLIN_QWEN3_LITERAL_SPANS", default=True
    ),
    "MERLIN_QWEN4_CALLS_AFTER_THINK": lambda: _e2_strict_switch(
        "MERLIN_QWEN4_CALLS_AFTER_THINK", default=False
    ),
    # Prefix-cache thrash fixes (default ON). Read in cache_thrash.py.
    "VLLM_E2_SCHED_MISS_DEFER_S": lambda: _e2_nonneg_int(
        "VLLM_E2_SCHED_MISS_DEFER_S", default=120
    ),
    "VLLM_E2_SCHED_COHERENT_YIELD": lambda: _e2_strict_switch(
        "VLLM_E2_SCHED_COHERENT_YIELD", default=True
    ),
    # Balanced PP decode microbatches, default off. Read in
    # async_scheduler.py.
    "VLLM_MERLIN_PP_DECODE_BALANCE": lambda: _e2_strict_switch(
        "VLLM_MERLIN_PP_DECODE_BALANCE", default=False
    ),
    # PP decode microbatch trace, default off. Read in
    # vllm/merlin/pp_decode_trace.py.
    "VLLM_MERLIN_PP_DECODE_TRACE": lambda: _e2_nonneg_int(
        "VLLM_MERLIN_PP_DECODE_TRACE", default=0
    ),
    # Strict bounded strings by length table, default on. Read in
    # vllm/merlin/strict_length_table.py.
    "VLLM_MERLIN_STRICT_LENGTH_TABLE": lambda: _e2_strict_switch(
        "VLLM_MERLIN_STRICT_LENGTH_TABLE", default=True
    ),
    # Per-step grammar timing, default off. Read in
    # vllm/merlin/grammar_step_diag.py.
    "VLLM_MERLIN_GRAMMAR_STEP_DIAG": lambda: _e2_strict_switch(
        "VLLM_MERLIN_GRAMMAR_STEP_DIAG", default=False
    ),
    # Step timestamps, default off. Read in vllm/merlin/step_stamps.py.
    "MERLIN_STEP_STAMPS": lambda: _e2_nonneg_int("MERLIN_STEP_STAMPS", default=0),
    # Strict whitespace cap, 1 to 128, default 64. Read in
    # vllm/tool_parsers/structural_tag_registry.py.
    "VLLM_MERLIN_STRICT_WS_CAP": lambda: _strict_ws_cap(),
    # Slow-fill guard, default on, and its thresholds. Read in
    # vllm/merlin/strict_stall_guard.py.
    "VLLM_MERLIN_STRICT_STALL_GUARD": lambda: _e2_strict_switch(
        "VLLM_MERLIN_STRICT_STALL_GUARD", default=True
    ),
    "VLLM_MERLIN_STRICT_STALL_FLOOR_MS": lambda: _int_in_range(
        "VLLM_MERLIN_STRICT_STALL_FLOOR_MS", 300, 1, 600000
    ),
    "VLLM_MERLIN_STRICT_STALL_BUDGET_MS": lambda: _int_in_range(
        "VLLM_MERLIN_STRICT_STALL_BUDGET_MS", 5000, 50, 3600000
    ),
    "VLLM_MERLIN_STRICT_STALL_WINDOW": lambda: _int_in_range(
        "VLLM_MERLIN_STRICT_STALL_WINDOW", 64, 1, 100000
    ),
    # Decode-first step budget, default off. Read in
    # vllm/merlin/decode_first.py.
    "VLLM_MERLIN_DECODE_FIRST": lambda: _e2_strict_switch(
        "VLLM_MERLIN_DECODE_FIRST", default=False
    ),
    # Prefill runs and their tunables, default off. Read in
    # vllm/merlin/prefill_runs.py.
    "VLLM_MERLIN_PREFILL_RUNS": lambda: _e2_strict_switch(
        "VLLM_MERLIN_PREFILL_RUNS", default=False
    ),
    # Prefill balance, default on. Read in vllm/merlin/prefill_balance.py.
    "VLLM_MERLIN_PREFILL_BALANCE": lambda: _e2_strict_switch(
        "VLLM_MERLIN_PREFILL_BALANCE", default=True
    ),
    "MERLIN_PREFILL_BALANCE_MIN_SLICES": _prefill_balance_min_slices,
    "VLLM_MERLIN_PREFILL_RUNS_CHUNKS": lambda: _e2_positive_int(
        "VLLM_MERLIN_PREFILL_RUNS_CHUNKS", 16
    ),
    "VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS": lambda: _e2_positive_int(
        "VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS", 1024
    ),
    "VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE": lambda: _prefill_runs_share(),
    "VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS": lambda: _prefill_runs_tick_costs(),
    "VLLM_MERLIN_PREFILL_RUNS_AGE": lambda: _e2_nonneg_int(
        "VLLM_MERLIN_PREFILL_RUNS_AGE"
    ),
    "VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS": lambda: _e2_nonneg_int(
        "VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS"
    ),
    # Compile-cache fault guard, default on. Read in
    # vllm/merlin/compile_cache_guard.py.
    "VLLM_MERLIN_COMPILE_CACHE_GUARD": lambda: _e2_strict_switch(
        "VLLM_MERLIN_COMPILE_CACHE_GUARD", default=True
    ),
    # QSA profile reserve mode; parsed here, by _qsa_scratch_mode.
    "VLLM_MERLIN_QSA_SCRATCH": lambda: _qsa_scratch_mode(),
    # QSA indexer FP32 rotary, strict "0"/"1", default off.
    "VLLM_MERLIN_QSA_ROPE_FP32": lambda: _e2_strict_switch(
        "VLLM_MERLIN_QSA_ROPE_FP32"
    ),
    # Same semantics as the former os.environ read: only "0" disables.
    "VLLM_SPEC_PROFILE_SHAPES": lambda: (
        os.getenv("VLLM_SPEC_PROFILE_SHAPES", "1") != "0"
    ),
    "MERLIN_ALLOW_PROFILING_KV_RETENTION": lambda: _e2_strict_switch(
        "MERLIN_ALLOW_PROFILING_KV_RETENTION"
    ),
    # Host-RAM KV tier, GiB per rank (0 = off). Read in vllm/merlin/kv_host_tier.py.
    "MERLIN_KV_HOST_TIER_GIB": lambda: _e2_nonneg_int("MERLIN_KV_HOST_TIER_GIB"),
    # Host admission policy flag; None when unset.
    "MERLIN_KV_HOST_TIER__ADMISSION": kv_host_tier_admission,
    # NVMe KV tier, GiB per rank.
    "MERLIN_KV_DISK_TIER_GIB": lambda: _kv_disk_tier_gib(),
    "MERLIN_KV_DISK_TIER_DIR": lambda: os.environ.get("MERLIN_KV_DISK_TIER_DIR") or None,
    "MERLIN_KV_DISK_TIER__PERSIST": lambda: _e2_strict_switch(
        "MERLIN_KV_DISK_TIER__PERSIST", default=True
    ),
    "MERLIN_KV_DISK_TIER__MODE": lambda: _kv_disk_tier_mode(),
    "MERLIN_KV_DISK_TIER__WRITE_GIB_PER_DAY": lambda: _e2_nonneg_float(
        "MERLIN_KV_DISK_TIER__WRITE_GIB_PER_DAY", 200.0
    ),
    "MERLIN_KV_DISK_TIER__WRITE_RATE_MAX_GBPS": lambda: _e2_nonneg_float(
        "MERLIN_KV_DISK_TIER__WRITE_RATE_MAX_GBPS", 0.0
    ),
    "MERLIN_KV_DISK_TIER__PRUNE": lambda: _e2_strict_switch(
        "MERLIN_KV_DISK_TIER__PRUNE", default=False
    ),
    "MERLIN_KV_DISK_TIER__BOOT_PROBE": lambda: _e2_strict_switch(
        "MERLIN_KV_DISK_TIER__BOOT_PROBE", default=False
    ),
    "MERLIN_KV_DISK_TIER__VERIFY": lambda: _e2_strict_switch(
        "MERLIN_KV_DISK_TIER__VERIFY", default=True
    ),
    "MERLIN_KV_DISK_TIER__SPILL_WINDOW_GIB": lambda: _e2_nonneg_float(
        "MERLIN_KV_DISK_TIER__SPILL_WINDOW_GIB", 2.0
    ),
    "MERLIN_KV_DISK_TIER__READ_THREADS": lambda: _e2_positive_int(
        "MERLIN_KV_DISK_TIER__READ_THREADS", 2
    ),
    "MERLIN_KV_DISK_TIER__WRITE_THREADS": lambda: _e2_positive_int(
        "MERLIN_KV_DISK_TIER__WRITE_THREADS", 1
    ),
    "MERLIN_KV_DISK_TIER__FILL_TIMEOUT_S": lambda: _e2_nonneg_float(
        "MERLIN_KV_DISK_TIER__FILL_TIMEOUT_S", 30.0
    ),
    "MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S": lambda: _e2_nonneg_float(
        "MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S", 30.0
    ),
    "MERLIN_KV_DISK_TIER__ALLOW_BUFFERED": lambda: _e2_strict_switch(
        "MERLIN_KV_DISK_TIER__ALLOW_BUFFERED", default=False
    ),
    "MERLIN_KV_DISK_TIER__NS_SALT": lambda: os.environ.get("MERLIN_KV_DISK_TIER__NS_SALT") or None,
    "MERLIN_KV_DISK_TIER__RESERVE_GIB": lambda: _e2_nonneg_float(
        "MERLIN_KV_DISK_TIER__RESERVE_GIB", 16.0
    ),
    # Fused restore and compaction sub-switches.
    "MERLIN_KV_DISK_TIER__FUSED": lambda: _kv_disk_tier_sub_switch("MERLIN_KV_DISK_TIER__FUSED"),
    "MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS": lambda: _e2_positive_int(
        "MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS", 2
    ),
    "MERLIN_KV_DISK_TIER__FUSED_WINDOW": lambda: _e2_positive_int(
        "MERLIN_KV_DISK_TIER__FUSED_WINDOW", 4
    ),
    "MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS": lambda: _e2_positive_int(
        "MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS", 4
    ),
    "MERLIN_KV_DISK_TIER__COMPACT": lambda: _kv_disk_tier_sub_switch(
        "MERLIN_KV_DISK_TIER__COMPACT"
    ),
    "MERLIN_KV_DISK_TIER__COMPACT_STRICT": lambda: _kv_disk_tier_sub_switch(
        "MERLIN_KV_DISK_TIER__COMPACT_STRICT"
    ),
    "MERLIN_KV_DISK_TIER__COMPACT_AUDIT": lambda: _kv_disk_tier_sub_switch(
        "MERLIN_KV_DISK_TIER__COMPACT_AUDIT"
    ),
    "MERLIN_KV_HOST_TIER__VERIFY_RESTORE": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__VERIFY_RESTORE", default=False
    ),
    "MERLIN_KV_HOST_TIER_CENSUS": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER_CENSUS", default=False
    ),
    # Read in vllm/v1/core/fgpc.py, kv_host_tier_census.py, kv_host_tier_units.py.
    "MERLIN_KV_TIER_DIAG": lambda: _e2_strict_switch("MERLIN_KV_TIER_DIAG", default=False),
    # Read in vllm/v1/core/kv_tier_state.py (BlockTierState.twin_shadow).
    "MERLIN_KV_TIER_TWIN_SHADOW": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_TWIN_SHADOW", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_units.py (UnitTable).
    "MERLIN_KV_TIER_SCAN_NEWEST_FIRST": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_SCAN_NEWEST_FIRST", default=True
    ),
    # Read in vllm/merlin/kv_host_tier_index.py (TierIndexHub construction).
    "MERLIN_KV_TIER_ADMISSION_INDEX": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_ADMISSION_INDEX", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_gc.py (scheduler step hook).
    "MERLIN_KV_TIER_GC_FREEZE": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_GC_FREEZE", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_{units,plans}.py and kv_tier_lookup.py.
    "MERLIN_KV_TIER_DEFER_CLAIM": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_DEFER_CLAIM", default=False
    ),
    "MERLIN_KV_TIER_FAMILY_LOOKUP": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_FAMILY_LOOKUP", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_writeback.py (stage 5 dirty victims).
    "MERLIN_KV_TIER_DIRTY_VICTIMS": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_DIRTY_VICTIMS", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_writeback.py (stage 5 walk hub dirty).
    "MERLIN_KV_TIER_WALK_HUB_DIRTY": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_WALK_HUB_DIRTY", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_units.py (stage 5 incremental _candidates).
    "MERLIN_KV_TIER_INCR_CANDIDATES": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_INCR_CANDIDATES", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_writeback.py (stage 5 event-gated _select).
    "MERLIN_KV_TIER_EVENT_SELECT_SKIP": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_EVENT_SELECT_SKIP", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_answer.py (at mount).
    "MERLIN_KV_TIER_INKLING_ANSWER_UNITS": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_INKLING_ANSWER_UNITS", default=False
    ),
    # Read in vllm/merlin/kv_alloc_fast.py (shared SConv prefix boundaries).
    "MERLIN_KV_TIER_SCONV_SHARED_BOUNDARIES": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_SCONV_SHARED_BOUNDARIES", default=False
    ),
    # Read in vllm/merlin/kv_alloc_fast.py (SConv arithmetic sparse plan).
    "MERLIN_KV_TIER_SCONV_ALLOC_PLAN": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_SCONV_ALLOC_PLAN", default=False
    ),
    # Read in vllm/merlin/kv_alloc_fast.py (unchanged release fast exits).
    "MERLIN_KV_TIER_RELEASE_FAST": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_RELEASE_FAST", default=False
    ),
    # Read in vllm/merlin/kv_alloc_fast.py (class-level running allocation).
    "MERLIN_KV_TIER_RUNNING_FAMILY_ALLOC": lambda: _e2_strict_switch(
        "MERLIN_KV_TIER_RUNNING_FAMILY_ALLOC", default=False
    ),
    "MERLIN_KV_HOST_TIER_FAIL_LOADS": kv_host_tier_fail_loads,
    "MERLIN_KV_HOST_TIER_FAIL_STORES": kv_host_tier_fail_stores,
    "MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS": kv_host_tier_fail_loads_ranks,
    "MERLIN_KV_HOST_TIER_LOAD_DELAY_MS": kv_host_tier_load_delay_ms,
    "MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS": kv_host_tier_load_delay_ranks,
    # Host-tier write-back pacing (copy credits P, admission escape steps,
    # the restores-in-flight cap N_restore, units assembling at once). Read
    # in vllm/merlin/kv_host_tier_writeback.py (GATE_ENVS) and
    # kv_host_tier_retention.RestoresInFlight; the defaults here are the
    # ones they apply.
    "MERLIN_KV_HOST_TIER__COPY_CREDITS": lambda: _e2_positive_int(
        "MERLIN_KV_HOST_TIER__COPY_CREDITS", 32
    ),
    "MERLIN_KV_HOST_TIER__ESCAPE_STEPS": lambda: _e2_positive_int(
        "MERLIN_KV_HOST_TIER__ESCAPE_STEPS", 8
    ),
    "MERLIN_KV_HOST_TIER__N_RESTORE": lambda: _e2_positive_int(
        "MERLIN_KV_HOST_TIER__N_RESTORE", 2
    ),
    "MERLIN_KV_HOST_TIER__MAX_ASSEMBLING": lambda: _e2_positive_int(
        "MERLIN_KV_HOST_TIER__MAX_ASSEMBLING", 8
    ),
    # Per-direction credits. The demotion rows follow an explicitly set
    # COPY_CREDITS and are 64 when neither is set; the byte cap is MiB per
    # rank, 0 = rows only.
    "MERLIN_KV_HOST_TIER__COPY_CREDITS_D": lambda: _e2_positive_int(
        "MERLIN_KV_HOST_TIER__COPY_CREDITS_D",
        _e2_positive_int("MERLIN_KV_HOST_TIER__COPY_CREDITS", 32)
        if "MERLIN_KV_HOST_TIER__COPY_CREDITS" in os.environ
        else 64,
    ),
    "MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB": lambda: _e2_nonneg_int(
        "MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB", 0
    ),
    "MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS": lambda: _e2_nonneg_int(
        "MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS", 0
    ),
    "MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY", default=False
    ),
    "MERLIN_KV_HOST_TIER__SHARED_ROW_LONE": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__SHARED_ROW_LONE", default=False
    ),
    # Read in vllm/merlin/kv_host_tier_writeback.py (room_plan_cap).
    "MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP": lambda: _e2_nonneg_int(
        "MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP", 0
    ),
    "MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD", default=False
    ),
    "MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST", default=True
    ),
    "MERLIN_KV_HOST_TIER__EVICT_NEAR_DUPLICATES_LAST": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__EVICT_NEAR_DUPLICATES_LAST", default=False
    ),
    "MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST", default=True
    ),
    "MERLIN_KV_HOST_TIER__GUARD_REQUIRED_KEYS": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__GUARD_REQUIRED_KEYS", default=True
    ),
    "MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP", default=False
    ),
    "MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT", default=True
    ),
    "MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD", default=False
    ),
    # Wait for the host-wide arena lock, seconds; None when unset. Read in
    # vllm/merlin/kv_host_tier.py (arena_lock_timeout_s).
    "MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S": kv_host_tier_arena_lock_timeout_s,
    # Shared arena lock file path override; None when unset. Read in
    # vllm/merlin/kv_host_tier.py (arena_lock_path).
    "MERLIN_KV_HOST_TIER_LOCK_PATH": kv_host_tier_lock_path,
    # Single-container escape for unconstrained containers without a shared
    # lock path; default off. Read in vllm/merlin/kv_host_tier.py.
    "MERLIN_KV_HOST_TIER_CONTAINER_OK": lambda: _e2_strict_switch(
        "MERLIN_KV_HOST_TIER_CONTAINER_OK", default=False
    ),
    "MERLIN_NEMOCHONK_PP_EP": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_PP_EP", default=False
    ),
    "MERLIN_NEMOCHONK_GDP_FLA": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_GDP_FLA", default=False
    ),
    "MERLIN_NEMOCHONK_GDP_PREFILL": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_GDP_PREFILL", default=False
    ),
    "MERLIN_NEMOCHONK_DCP_QFUSE": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_DCP_QFUSE", default=False
    ),
    "MERLIN_NEMOCHONK_DCP_IPC": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_DCP_IPC", default=False
    ),
    "MERLIN_NEMOCHONK_DCP_FUSED_SELECT": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_DCP_FUSED_SELECT", default=False
    ),
    "MERLIN_NEMOCHONK_C1_HEAD": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_C1_HEAD", default=False
    ),
    "MERLIN_NEMOCHONK_IDX_PREFILL": lambda: _nemochonk_idx_prefill_mode(),
    "MERLIN_NEMOCHONK_IDX_BLOCK_M": lambda: _nemochonk_idx_block_m(),
    "MERLIN_NEMOCHONK_IDX_DECODE": lambda: _nemochonk_idx_decode_mode(),
    "MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH", default=False
    ),
    "MERLIN_NEMOCHONK_MTP_PREFILL_KV": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_MTP_PREFILL_KV", default=False
    ),
    "MERLIN_NEMOCHONK_INDEXER_F16": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_INDEXER_F16", default=False
    ),
    "MERLIN_NEMOCHONK_SPARSE_MQA_BN64": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_SPARSE_MQA_BN64", default=False
    ),
    "MERLIN_NEMOCHONK_TOPK_FAST": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_TOPK_FAST", default=False
    ),
    "MERLIN_NEMOCHONK_PAIR_REDUCE": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_PAIR_REDUCE", default=False
    ),
    "MERLIN_NEMOCHONK_FUSED_AR_WIDE": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_FUSED_AR_WIDE", default=False
    ),
    "MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP", default=False
    ),
    "MERLIN_NEMOCHONK_OVERLAP_PROLOGUE_ONLY": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_OVERLAP_PROLOGUE_ONLY", default=False
    ),
    "MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS", default=False
    ),
    "MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH", default=False
    ),
    "MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS", default=False
    ),
    "MERLIN_NEMOCHONK_MEMORY_CAP": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_MEMORY_CAP", default=True
    ),
    "MERLIN_NEMOCHONK_RESIDUAL_BLOCKS": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_RESIDUAL_BLOCKS", default=True
    ),

    "MERLIN_NEMOCHONK_W8A16_TRUNK": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_W8A16_TRUNK", default=False
    ),
    "MERLIN_NEMOCHONK_W8A16_LM_HEAD": lambda: _e2_strict_switch(
        "MERLIN_NEMOCHONK_W8A16_LM_HEAD", default=False
    ),
    # INT8 activations per layer group
    "MERLIN_MUSE_INT8_ACT_MLP": lambda: _e2_strict_switch(
        "MERLIN_MUSE_INT8_ACT_MLP", default=False
    ),
    "MERLIN_MUSE_INT8_ACT_ATTN": lambda: _e2_strict_switch(
        "MERLIN_MUSE_INT8_ACT_ATTN", default=False
    ),
    "MERLIN_MUSE_INT8_ACT_HEAD": lambda: _e2_strict_switch(
        "MERLIN_MUSE_INT8_ACT_HEAD", default=False
    ),
    # Idle streaming-input session release (known limit 19): on by default; the
    # idle seconds are a positive whole number.
    "MERLIN_STREAMING_IDLE_EVICT": lambda: _e2_strict_switch(
        "MERLIN_STREAMING_IDLE_EVICT", default=True
    ),
    "MERLIN_STREAMING_IDLE_EVICT_S": lambda: _e2_positive_int(
        "MERLIN_STREAMING_IDLE_EVICT_S", 30
    ),
    # A closed streaming-input session takes no grace pin (known limit 19).
    "MERLIN_STREAMING_CLOSE_RELEASE": lambda: _e2_strict_switch(
        "MERLIN_STREAMING_CLOSE_RELEASE", default=True
    ),
    # Per-step lookup across DFlash2/MTP/none.
    "MERLIN_SPEC_LOOKUP": lambda: _e2_strict_switch(
        "MERLIN_SPEC_LOOKUP", default=False
    ),
    # No-drafter lookup proposes only at <= N requests.
    "MERLIN_SPEC_LOOKUP_MAX_BATCH": lambda: _e2_positive_int(
        "MERLIN_SPEC_LOOKUP_MAX_BATCH", 2
    ),
    # Equal matches: stay on the place being copied.
    "MERLIN_SPEC_LOOKUP_KEEP_PLACE": lambda: _e2_strict_switch(
        "MERLIN_SPEC_LOOKUP_KEEP_PLACE", default=False
    ),
}


MERLIN_IGNORED: frozenset[str] = frozenset(
    {
    # Lookup changes eager dispatch only; logging has an on-only factor.
    "MERLIN_HY4_DFLY_LOOKUP",
    "MERLIN_HY4_ACCEPT_LOG",
    # The DSpine2 probe refuses graphs, so nothing compiled depends on it.
    "MERLIN_QWEN4_DSPINE2_PROBE",
    "MERLIN_QWEN4_DSPINE2_ROW_RULE",
    # Host-side metadata reuse: no compiled or captured op.
    "MERLIN_HOST_METADATA_REUSE",
    # Off preserves the stock cache key; on is added below.
    "MERLIN_HY4_CHAIN_INDEXER",
    "MERLIN_HY4_CHAIN_IHC",
    "MERLIN_HY4_CHAIN_MOE",
    # Boot-only work on scratch tensors, outside compiled/captured forwards.
    "MERLIN_PREFILL_JIT_WARMUP",
    # Triton specialisation of eager
    # spec-decode kernels only; no compiled op changes (AOT: no).
    "MERLIN_SPEC_JIT_NOSPEC",
    # Host-side choice of which prefill
    # rows store drafter context K/V; no compiled op changes (AOT: no).
    "MERLIN_DFLASH_PREFILL_WINDOW",
    # Scheduler bookkeeping and the same
    # host-side row choice; no compiled op changes (AOT: no).
    "MERLIN_KV_PROMPT_TAIL_TOKENS",
    # Scheduler-side prefill chunk split
    # only; no compiled or captured op changes (AOT: no, CAPTURE: no).
    "MERLIN_MAMBA_SKIP_SHORT_TAIL_TOKENS",
    # EngineCore input-queue wait only; no
    # compiled or captured op changes (AOT: no, CAPTURE: no).
    "MERLIN_IDLE_BATCH_WAIT_MS",
    # Triton specialisation inside the
    # opaque PLE short-conv custom op; no compiled op changes (AOT: no).
    "MERLIN_QWEN4_PLE_CONV_NOSPEC",
    # Triton specialisation inside
    # the opaque Mamba/GDN custom op; no compiled op changes (AOT: no).
    "MERLIN_CAUSAL_CONV1D_NOSPEC",
    "MERLIN_MM_BUDGET_ONCE",  # startup arithmetic only
    # Prefix-cache hit lengths
    # (scheduler, KV manager, eager Mamba checkpoint metadata); no compiled op.
    "MERLIN_DFLASH_NO_BLOCK_DROP",

    # - chosen at run time inside the opaque QSA op (eager
    # prefill only, never captured); no compiled or captured artifact.
    "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT",
    "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT_MIN_LEN",
    # Raw entries ignored;
    # add_merlin_compile_factors keys them when this and HCSP_PREFILL are on.
    "MERLIN_QWEN4_HCSP_DECODE_TUNE",
    "MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS",
    # On, the replicated module keeps
    # its graph and key; the SP entry compiles under its own model tag.
    "MERLIN_QWEN4_HCSP_PREFILL",
    "MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS",
    "MERLIN_QWEN4_HCSP_PREFILL_PP",
    # Chosen at run time inside the
    # opaque QSA and MoE ops of eager prompt steps; no compiled artifact.
    "MERLIN_QWEN4_FINAL_LAYER_KV",
    # Off keeps every compile key. Two of them change a
    # compiled graph and add an on-only factor below; the other four act inside
    # opaque ops or outside the compiled models.
    "MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86",
    "MERLIN_QWEN4_QSA_INT16_UNPACK",
    "MERLIN_FN_QSA_INT16_UNPACK",
    "MERLIN_QWEN4_DRAFT_SPLITK",
    "MERLIN_QWEN4_SHORT_DRAFT",
    "MERLIN_DRAFT_PACKED_TOPK",
    "MERLIN_DFLASH2_ONE_MASK_ROW",
    "MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK",
    "MERLIN_QSA_PREFILL_CUT_TOPK",  # qsa-cut-topk, chosen the same way
    "MERLIN_QWEN4_QSA_INDEXER_DIGEST_DIR",
    # Attention runs inside a splitting op
    # outside compiled regions.
    "MERLIN_FA2_TRITON_SPLITKV",
    # Draft GEMM routing; off preserves
    # the stock key, on adds an on-only factor.
    "MERLIN_DFLASH_SM86_LINEAR",
    # Off preserves stock key; on adds factor.
    "MERLIN_CUSTOM_AR_PREFILL_CHUNK",
    "MERLIN_MUSE_ROPE_ONCE",
    "MERLIN_MUSE_ROPE_ON_THE_FLY",
    "MERLIN_MUSE_QK_ROPE_FUSE",
    "MERLIN_MUSE_QK_ROPE_STORE",
    "MERLIN_MUSE_FUSE_SILU_ROT",
    "MERLIN_MUSE_FUSE_BLOCK_END",
    # Runtime-only: graph choice, draft
    # width, the logits exchange and the kernel behind the drafter's attention
    # op change no compiled op.
    "MERLIN_MUSE_DRAFT_WINDOW",
    "MERLIN_MUSE_SPLIT_FC",
    "MERLIN_MUSE_SPARSE_VERIFY",
    "MERLIN_MUSE_UNIFORM_VERIFY",
    "MERLIN_NEMOTRON_UNIFORM_VERIFY",
    # Post-sampling Mamba-2 commit CUDA graph (process-local)
    # and opaque-op sm_86 Q=5 verify launch config; neither changes compiled AOT graphs.
    "MERLIN_MAMBA2_COMMIT_GRAPH",
    "MERLIN_MAMBA2_SM86_Q5_CONFIG",
    "MERLIN_MUSE_ADAPTIVE_W",
    "MERLIN_MUSE_SUFFIX_DRAFT",
    "MERLIN_MUSE_SHORT_DRAFT",
    "MERLIN_MUSE_DRAFT_SHADOW",
    "MERLIN_MUSE_ROWS_32",
    "MERLIN_MUSE_STEP_MS",
    "MERLIN_VIDEO_DECODE_TIMEOUT",
    "MERLIN_MUSE_WIDTH_SWEEP",
    "MERLIN_MUSE_PREFILL_OVERLAP",
    "MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS",
    "MERLIN_MUSE_LONG_PREFILL_ATTN",
    "MERLIN_MUSE_LONG_PREFILL_MIN_KV",
    "MERLIN_MUSE_LONG_PREFILL_FP16_PV",
    "MERLIN_MUSE_DRAFT_PROBABILISTIC",
    # On-only compile factors so default off
    # preserves existing AOT cache keys.
    "MERLIN_QWEN4_MOE_ALIGN_FUSED_512",
    "MERLIN_QWEN35_MOE_ALIGN_FUSED",
    "MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS",
    # The default mode changes no compiled or
    # captured op (same K, verify width, graphs and sizing as plain DFlash2), so
    # on and off share the AOT / inductor cache and its runtime autotune picks
    # (a hashed switch would compile and autotune the default boot apart from
    # the switch-off boot: different kernels, different T=0 tokens and speed). The wide mode is an on-only factor, below.
    "MERLIN_QWEN4_SUFFIX_DRAFT",
    "MERLIN_QWEN4_SUFFIX_WIDE",
    # Default-on Humming guards; kept out of the
    # default compile key so non-Humming lanes keep their 3.0.3.1 AOT cache.
    # add_merlin_compile_factors() keys each switch only when explicitly "0".
    "MERLIN_HUMMING_FULL_K",
    "MERLIN_HUMMING_EP_INDEXED",
    # Multiplies the fill_()ed V scale
    # buffers (per layer) before capture; the kernels tl.load them (as VLLM_QSA_KV_SCALES),
    # so on and off share the AOT cache and its autotune.
    "MERLIN_QWEN4_QSA_V_HEADROOM",
    # Runtime-only: the scheduler picks the
    # verify width; the extra FULL decode graphs are added at boot, no compiled
    # op changes, so on and off share the AOT cache.
    "MERLIN_QWEN4_DFLASH_ADAPTIVE_W",
    "MERLIN_QWEN4_STEP_MS",
    "MERLIN_QWEN4_WIDTH_SWEEP",
    # Preserve the flag-off cache key; enabled
    # values are added in add_merlin_compile_factors.
    "MERLIN_HY4_ENGRAM_EPILOGUE",
    "MERLIN_HY4_ENGRAM_LOOKUP_NORM",
    "MERLIN_HY4_ATTN_GATE",
    "MERLIN_HY4_BF16_GEMM",  # on-only compile factor, below
    "MERLIN_HY4_SKINNY_GEMM",  # on-only compile factor, below
    # Preserve the flag-off cache key; the
    # enabled value is added in add_merlin_compile_factors.
    "MERLIN_HY4_DFLY_SKIP_UNUSED_CLEAR",
    # Preserve the flag-off cache key; enabled
    # values are added in add_merlin_compile_factors.
    "MERLIN_HY4_ADAPTIVE_GATHER_COPY",
    "MERLIN_HY4_SNAPSHOT_GATHER_COPY",
    # API-server admission limits; no compiled or captured operations.
    "MERLIN_GENERATIVE_SCORING_MAX_ITEMS",
    "MERLIN_GENERATIVE_SCORING_MAX_TOKENS",
    # Eager MRV2 verify masking runs after model forward.
    "MERLIN_SAMPLED_VERIFY_EXACT_MASK",
    # Eager prompt scoring after forward; no compiled or captured operations.
    "VLLM_MERLIN_PROMPT_LOGPROBS_CHUNK_SIZE",
    # API-server /health watchdog; no compiled or captured operations.
    "VLLM_MERLIN_HEALTH_STALL_S",
    # API-server chat rendering only (sanitize_control_tokens); no compiled or
    # captured operations.
    "VLLM_MERLIN_EXTRA_CONTROL_TOKENS",
    # API-server tokenizer shim only; no compiled or captured operations.
    "VLLM_MERLIN_RUST_TOKENIZER",
    "VLLM_MERLIN_PROMPT_LOGPROBS_TENSOR_BUDGET_MIB",
    # Scheduler-side host admission for retained prompt scores; no compiled or
    # captured operations.
    "VLLM_MERLIN_PROMPT_LOGPROBS_HOST_BUDGET_MIB",
    # AOT: no -- row slicing is eager, outside compiled decoder regions.
    # CAPTURE: no -- encoder graphs omit the grid and keep plain execution.
    "VLLM_MERLIN_VISION_CHUNK_ROWS",
    "VLLM_MERLIN_VISION_CHUNK_MIN_PIXELS",
    # AOT: no -- eager tower dispatch; compiled vision blocks keep the plain path.
    # CAPTURE: no -- encoder graphs omit the grid and keep plain execution.
    "VLLM_MERLIN_VISION_PEAK",
    # AOT: no -- buffer ownership only. CAPTURE: the drafter's graphs record the shared
    # pointer instead of a second buffer; same kernels and shapes.
    "MERLIN_SHARE_DRAFT_WORKSPACE",
    "MERLIN_SKIP_UNUSED_SHARDS",  # which files are read
    # AOT: no -- read only by the FlashInfer metadata builder (cudagraph-support
    # class and reorder threshold), outside compiled regions. CAPTURE: yes, like
    # VLLM_DRAFT_BOUNDED_PLAN.
    "MERLIN_MOE_UNIFORM_VERIFY",
    # Opt-in FA2 decode plan cache, draft seq_lens
    # no-sync, and target seq_lens async gates for Qwen3.5 MoE / sm_86. Host
    # planning / metadata only; nothing compiled or captured reads them.
    "MERLIN_MOE_PLAN_CACHE",
    "MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC",
    "MERLIN_MOE_TARGET_SEQ_LENS_ASYNC",
    # AOT: no -- read by the FlashInfer metadata builder and the V2 graph
    # managers, outside compiled regions. CAPTURE: yes, so the ON value is added
    # back as a compile factor by add_merlin_compile_factors; unset and 0 leave
    # the key exactly as it is without the knob (knob-off parity).
    "MERLIN_FLASHINFER_WORKLOAD_TILE",
    # Same rule: off keeps the key, on is added back
    # by add_merlin_compile_factors.
    "MERLIN_HY4_DCP_IPC",
    "MERLIN_HY4_DCP_IPC_INDEXER",
    "MERLIN_HY4_ARGMAX_IPC",
    # Same rule: off keeps the key, on is added back
    # by add_merlin_compile_factors.
    "MERLIN_INKLING2_PCIE_IPC_AR",
    # Same rule: off keeps the key, on is
    # added back by add_merlin_compile_factors.
    "MERLIN_NVLINK_PAIR_AR",
    # Same rule: unset keeps the key, a named
    # sidecar is added back by add_merlin_compile_factors.
    "MERLIN_INKLING2_KV_SCALES",
    # Tactic choice before capture,
    # no compiled op changes; off and on keep the key.
    "MERLIN_PCIE_IPC_TUNE",
    "MERLIN_PCIE_IPC_TUNE_BUS_IDS",  # same rule
    # Off keeps the key;
    # on, add_merlin_compile_factors adds a digest.
    "MERLIN_KERNEL_PINS",
    "MERLIN_KERNEL_PINS_FILE",
    "MERLIN_PORTABLE_COMPILE_KEY",
    "MERLIN_PCIE_IPC_CPU_SETUP",  # collectives only
    "MERLIN_PCIE_IPC_MAX_TOKENS",  # workspace sizing only
    "MERLIN_HY4_PAIR_REDUCE",
    "MERLIN_HY4_GATE_FP32",  # on-only compile factor, below
    "MERLIN_HY4_INDEXPAGE",  # on-only compile factor, below
    # On-only compile factor, below
    "MERLIN_HY4_ROPE_ON_THE_FLY",
    "MERLIN_HY4_SELECT_TOPK_UNSORTED",  # on-only compile factor, below
    "MERLIN_HY4_INDEXER_TILED_SCORER",  # on-only compile factor, below
    "MERLIN_HY4_INDEXER_RADIX_SELECT",  # on-only compile factor, below
    "MERLIN_HY4_INDEXER_CAST_REUSE",  # on-only compile factor, below
    "MERLIN_HY4_ENGRAM_QUERY_PACK",  # on-only compile factor, below
    "MERLIN_HY4_ENGRAM_EARLY",  # on-only compile factor, below
    # Eager host-side probe on the first PP stage; outside every graph.
    "MERLIN_HY4_PP0_LOOK_PROBE",
    # Host-side PP0 lookahead: replays the stage's captured graphs, outside them.
    "MERLIN_HY4_PP_LOOKAHEAD",
    # Eager post-forward sampling only,
    # outside compiled regions and CUDA graphs.
    "MERLIN_HY4_TARGET_ARGMAX",
    # Scheduler verify-width controller
    # and process-local narrow FULL decode graphs; no compiled op changes.
    "MERLIN_HY4_ADAPTIVE_K",
    "MERLIN_HY4_ADAPTIVE_K_STEP_MS",
    "MERLIN_HY4_DFLY_HEAD_BATCH",  # on-only compile factor, below
    "MERLIN_HY4_ROUTER_DOWN_OVERLAP",  # on-only compile factor, below
    "MERLIN_HY4_MLA_OUTPUT_BUFFER",  # on-only compile factor, below
    "MERLIN_HY4_SPARSE_SPLIT_32",  # on-only compile factor, below
    "MERLIN_HY4_SPARSE_DECODE_GRAPHS",  # on-only compile factor, below
    "MERLIN_HY4_SWA_DECODE_MAX_ROWS",  # compile factor only when not 4, below
    "MERLIN_HY4_SPARSE_PREFILL",  # on-only compile factor, below
    "MERLIN_HY4_E4M3_FOLD",  # on-only compile factor, below
    "MERLIN_HY4_E4M3_U16",  # on-only compile factor, below
    "MERLIN_HY4_PREFILL_U16",  # on-only compile factor, below
    # AOT: no -- eager tower path only. CAPTURE: no -- encoder graphs keep the plain
    # path.
    "VLLM_MERLIN_VISION_ROTARY_INPLACE",
    # --- Flash-Next fork knobs that are runtime-only ------
    # Registering a name in environment_variables makes it a compile
    # factor by default (this function is a deny-list), so every fork knob
    # that cannot change a compiled or captured artifact is listed here
    # with its reason. Hashing them would invalidate the whole AOT cache on
    # a log path, a timeout or a guard-mode flip.
    #
    # Static QSA K/V scales: fill_()ed into existing fp32 device buffers
    # after load and before capture; the kernel reads them with
    # tl.load(k_scale_ptr), never as a constexpr.
    "VLLM_QSA_KV_SCALES",
    # Guard telemetry: counter() returns a real [3] int64 view in every
    # mode, so the Triton arguments and the captured graph are identical;
    # the mode only gates the side reader thread and the check_pending
    # raise, and the interval is that thread's poll cadence.
    "VLLM_E2_GUARD_MODE",
    "VLLM_E2_GUARD_INTERVAL",
    # Transport only moves the counter buffer to mapped host memory: the
    # guarded kernels, their arguments, Triton specialisation (16-byte
    # aligned pointer either way) and the captured graph topology are
    # unchanged; a clean step touches no counter. Not a compile factor.
    "VLLM_E2_GUARD_TRANSPORT",
    # Debug telemetry cadence and output locations.
    "VLLM_E2_MEMSTATS",
    "VLLM_E2_MEMSTATS_DIR",
    # Scheduler-side admission order and yield policy; the scheduler is never
    # compiled and the worker sees ordinary block tables either way, so an A/B
    # flip reuses one AOT cache.
    "VLLM_E2_SCHED_MISS_DEFER_S",
    "VLLM_E2_SCHED_COHERENT_YIELD",
    # Balanced PP decode microbatches: which decode rows a step
    # schedules; shapes stay within the captured batch sizes either way.
    "VLLM_MERLIN_PP_DECODE_BALANCE",
    # PP decode trace: one log line from the scheduler's step
    # output; no compiled shape or kernel changes.
    "VLLM_MERLIN_PP_DECODE_TRACE",
    # Strict length table: engine-core grammar masks only.
    "VLLM_MERLIN_STRICT_LENGTH_TABLE",
    # Grammar step timing: writes a log file; no compiled shape changes.
    "VLLM_MERLIN_GRAMMAR_STEP_DIAG",
    # Step timestamps: writes a file; no compiled shape changes.
    "MERLIN_STEP_STAMPS",
    # Strict whitespace cap: tool-call grammar text only.
    "VLLM_MERLIN_STRICT_WS_CAP",
    # Slow-fill guard: engine-core timing; no compiled shape changes.
    "VLLM_MERLIN_STRICT_STALL_GUARD",
    "VLLM_MERLIN_STRICT_STALL_FLOOR_MS",
    "VLLM_MERLIN_STRICT_STALL_BUDGET_MS",
    "VLLM_MERLIN_STRICT_STALL_WINDOW",
    # Decode-first step budget: how many tokens a prefill chunk takes
    # this step; shapes stay within the captured batch sizes either way.
    "VLLM_MERLIN_DECODE_FIRST",
    # Prefill runs: which rows a step schedules and how large a prefill chunk
    # is (never above --max-num-batched-tokens); shapes stay within the
    # configured budget either way.
    "VLLM_MERLIN_PREFILL_RUNS",
    "VLLM_MERLIN_PREFILL_BALANCE",
    "MERLIN_PREFILL_BALANCE_MIN_SLICES",
    "VLLM_MERLIN_PREFILL_RUNS_CHUNKS",
    "VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS",
    "VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE",
    "VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS",
    "VLLM_MERLIN_PREFILL_RUNS_AGE",
    "VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS",
    # Compile-cache fault guard: where the cache lives and whether it is
    # trusted, never what is compiled; must not move the AOT cache key.
    "VLLM_MERLIN_COMPILE_CACHE_GUARD",
    # QSA profile reserve: eager allocations in the dummy run and the
    # eager selection op; same kernels, shapes and strides; only mode graph is
    # used while a graph is captured, and graphs never outlive the process.
    "VLLM_MERLIN_QSA_SCRATCH",
    # QSA FP32 rotary: picks the dtype of a Triton launch argument behind
    # an opaque op; no torch.compile graph changes, so off and on share AOT keys.
    "VLLM_MERLIN_QSA_ROPE_FP32",
    # Startup profiling only: extra dummy forwards before KV sizing, and the
    # severity of a post-profiling teardown check; neither touches a compiled
    # or captured artifact.
    "VLLM_SPEC_PROFILE_SHAPES",
    "MERLIN_ALLOW_PROFILING_KV_RETENTION",
    # Host telemetry, no graph operations.
    "MERLIN_HY4_MEMORY_READBACK",
    # On-only compile factor, below (off keeps key).
    "MERLIN_HY4_PREFILL_ATTN",
    # On-only compile factor, below (off keeps key).
    "MERLIN_HY4_SWA_MULTIROW",
    # On-only compile factor, below (off keeps key).
    "MERLIN_HY4_OCC_KERNELS",
    # Host-RAM KV tier size: adds a scheduler/worker-side connector whose
    # per-layer hooks are no-ops; the forward, its compiled artifacts and
    # captured graphs are the same with the tier on or off.
    "MERLIN_KV_HOST_TIER_GIB",
    # Host admission policy flag (scheduler-side eviction only).
    "MERLIN_KV_HOST_TIER__ADMISSION",
    # The NVMe KV tier and its knobs: connector
    # bookkeeping and host file I/O only, nothing in the forward.
    "MERLIN_KV_DISK_TIER_GIB",
    "MERLIN_KV_DISK_TIER_DIR",
    "MERLIN_KV_DISK_TIER__PERSIST",
    "MERLIN_KV_DISK_TIER__MODE",
    "MERLIN_KV_DISK_TIER__WRITE_GIB_PER_DAY",
    "MERLIN_KV_DISK_TIER__WRITE_RATE_MAX_GBPS",
    "MERLIN_KV_DISK_TIER__PRUNE",
    "MERLIN_KV_DISK_TIER__BOOT_PROBE",
    "MERLIN_KV_DISK_TIER__VERIFY",
    "MERLIN_KV_DISK_TIER__SPILL_WINDOW_GIB",
    "MERLIN_KV_DISK_TIER__READ_THREADS",
    "MERLIN_KV_DISK_TIER__WRITE_THREADS",
    "MERLIN_KV_DISK_TIER__FILL_TIMEOUT_S",
    "MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S",
    "MERLIN_KV_DISK_TIER__ALLOW_BUFFERED",
    "MERLIN_KV_DISK_TIER__NS_SALT",
    "MERLIN_KV_DISK_TIER__RESERVE_GIB",
    # Fused restore and compaction: worker-side host file I/O and
    # the order of the existing H2D copies; no op enters the forward.
    "MERLIN_KV_DISK_TIER__FUSED",
    "MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS",
    "MERLIN_KV_DISK_TIER__FUSED_WINDOW",
    "MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS",
    "MERLIN_KV_DISK_TIER__COMPACT",
    "MERLIN_KV_DISK_TIER__COMPACT_STRICT",
    "MERLIN_KV_DISK_TIER__COMPACT_AUDIT",
    # Debug census of the tier (scheduler-side bookkeeping and log lines).
    "MERLIN_KV_HOST_TIER_CENSUS",
    # Copy-thread diagnostics only, outside compiled forwards and graph capture.
    "MERLIN_KV_HOST_TIER__VERIFY_RESTORE",
    # Debug diagnosis log lines of the KV tiers (scheduler-side only).
    "MERLIN_KV_TIER_DIAG",
    # Debug copy-thread errors only; no compiled/captured operations.
    "MERLIN_KV_HOST_TIER_FAIL_LOADS",
    "MERLIN_KV_HOST_TIER_FAIL_STORES",
    "MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS",
    "MERLIN_KV_HOST_TIER_LOAD_DELAY_MS",
    "MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS",
    # Write-back pacing: scheduler-side copy issue and admission waits only.
    "MERLIN_KV_HOST_TIER__COPY_CREDITS",
    "MERLIN_KV_HOST_TIER__ESCAPE_STEPS",
    "MERLIN_KV_HOST_TIER__N_RESTORE",
    "MERLIN_KV_HOST_TIER__MAX_ASSEMBLING",
    "MERLIN_KV_HOST_TIER__COPY_CREDITS_D",
    "MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB",
    "MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS",
    # Scheduler-side host eviction order only.
    "MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY",
    # Scheduler-side write-back
    # selection only.
    "MERLIN_KV_HOST_TIER__SHARED_ROW_LONE",
    # Room-plan cap: scheduler-side write-back selection only.
    "MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP",
    # Room plan-ahead: scheduler-side host eviction only.
    "MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD",
    # Scheduler-side host eviction order only (duplicates first).
    "MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST",
    # Scheduler-side host eviction order and
    # write-back selection only.
    "MERLIN_KV_HOST_TIER__EVICT_NEAR_DUPLICATES_LAST",
    # Twin shadow: scheduler-side write-back selection and admission only.
    "MERLIN_KV_TIER_TWIN_SHADOW",
    # Scheduler-side host eviction order only (units used once).
    "MERLIN_KV_TIER_SCAN_NEWEST_FIRST",
    # Host-tier admission index and GC freeze: scheduler-side Python only.
    "MERLIN_KV_TIER_ADMISSION_INDEX",
    "MERLIN_KV_TIER_GC_FREEZE",
    # Host-tier step-cost: scheduler-side Python only.
    "MERLIN_KV_TIER_DEFER_CLAIM",
    "MERLIN_KV_TIER_FAMILY_LOOKUP",
    # Inkling step-cost switches: scheduler-side Python only.
    "MERLIN_KV_TIER_DIRTY_VICTIMS",
    "MERLIN_KV_TIER_WALK_HUB_DIRTY",
    "MERLIN_KV_TIER_INCR_CANDIDATES",
    "MERLIN_KV_TIER_EVENT_SELECT_SKIP",
    # Inkling answer units: scheduler-side keying and unit recording only.
    "MERLIN_KV_TIER_INKLING_ANSWER_UNITS",
    # Inkling allocation fast paths: scheduler-side Python only.
    "MERLIN_KV_TIER_SCONV_SHARED_BOUNDARIES",
    "MERLIN_KV_TIER_SCONV_ALLOC_PLAN",
    "MERLIN_KV_TIER_RELEASE_FAST",
    "MERLIN_KV_TIER_RUNNING_FAMILY_ALLOC",
    # Scheduler-side host eviction order only (waiting last).
    "MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST",
    # Scheduler-side write-back and
    # admission order only (required keys guarded).
    "MERLIN_KV_HOST_TIER__GUARD_REQUIRED_KEYS",
    # Scheduler-side admission order only.
    "MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP",
    # Scheduler-side copy issue only.
    "MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT",
    # Scheduler-side admission order only.
    "MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD",
    # Host-side wait for a lock file at worker start; no compiled or captured
    # operation depends on it.
    "MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S",
    # Boot-time arena lock path and unconstrained-container policy; no compiled
    # or captured operation depends on either.
    "MERLIN_KV_HOST_TIER_LOCK_PATH",
    "MERLIN_KV_HOST_TIER_CONTAINER_OK",
    # NemoChonk PP/EP admission: a boot-time config refusal gate; the
    # layout itself is already in the parallel config's factors.
    "MERLIN_NEMOCHONK_PP_EP",
    # NemoChonk sm_8x GDP decode kernel choice: inside the opaque GDP
    # mixer op (a splitting op), no compiled graph depends on it.
    "MERLIN_NEMOCHONK_GDP_FLA",
    # NemoChonk sm_8x exact no-expansion GDP prefill switch: eager
    # prefill launches inside the opaque GDP mixer op; nothing compiled depends
    # on it.
    "MERLIN_NEMOCHONK_GDP_PREFILL",
    # NemoChonk DCP=2 decode exchange and re-selection choices:
    # inside the opaque indexer / attention ops, bit-identical to off; no
    # compiled graph depends on them.
    "MERLIN_NEMOCHONK_DCP_QFUSE",
    "MERLIN_NEMOCHONK_DCP_IPC",
    "MERLIN_NEMOCHONK_DCP_FUSED_SELECT",
    # Four-card draft head: where the FULL draft graphs end. Capture is
    # per process and the compiled drafter is the same, so A/B arms share one
    # compile.
    "MERLIN_FOUR_CARD_DRAFT_GRAPHS",
    # NemoChonk E1 singleton head split: host-side pair exchanges
    # outside every captured graph (the FULL body graphs end before the head).
    "MERLIN_NEMOCHONK_C1_HEAD",
    # NemoChonk indexer prefill kernel choice and tile size: eager
    # prefill launches inside the opaque indexer op; nothing compiled depends
    # on them.
    "MERLIN_NEMOCHONK_IDX_PREFILL",
    "MERLIN_NEMOCHONK_IDX_BLOCK_M",
    # NemoChonk indexer prefill logits width: host chunk plan and
    # eager launches inside the opaque indexer op, same ids.
    "MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH",
    # NemoChonk cache-only MTP prefill: read per step around the eager
    # draft pass, acted on inside the opaque indexer and attention ops.
    "MERLIN_NEMOCHONK_MTP_PREFILL_KV",
    # NemoChonk's sm_86 FP16-folded E4M3 indexer scoring bundle:
    # Triton kernels launched inside opaque custom ops, outside TorchInductor AOT.
    "MERLIN_NEMOCHONK_INDEXER_F16",
    # NemoChonk's sm_86 FP8 sparse_mqa BLOCK_N=64 tile selection:
    # Triton kernel launched inside an opaque custom op, outside TorchInductor AOT.
    "MERLIN_NEMOCHONK_SPARSE_MQA_BN64",
    # NemoChonk's sm_86 top-k fast path: kernel choice inside
    # the opaque indexer op, bit-identical output on NaN-free fp32 scores.
    "MERLIN_NEMOCHONK_TOPK_FAST",
    # NemoChonk indexer decode rows: attention-metadata layout built
    # on the host for the opaque indexer op (a splitting op); no traced graph
    # depends on it.
    "MERLIN_NEMOCHONK_IDX_DECODE",
    # NemoChonk Lever #6 switches: each is an on-only compile factor, below.
    "MERLIN_NEMOCHONK_PAIR_REDUCE",  # on-only compile factor, below
    "MERLIN_NEMOCHONK_FUSED_AR_WIDE",  # on-only compile factor, below
    "MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP",  # on-only compile factor, below
    "MERLIN_NEMOCHONK_OVERLAP_PROLOGUE_ONLY",  # on-only compile factor, below
    # NemoChonk Lever #5: DCP2 draft metadata builder updates and
    # post-sampling tail / deferred RecoverSSM commit graphs; nothing in the
    # compiled AOT forward artifact depends on either.
    "MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS",
    "MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH",
    # NemoChonk mixed draft widths in one decode batch: which requests
    # the host-side indexer metadata builder keeps as decode rows; no traced
    # graph depends on it (the rows are built outside the compiled model).
    "MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS",
    # NemoChonk cap on PyTorch's cached memory: set after capture, no graph
    # or compiled code depends on it.
    "MERLIN_NEMOCHONK_MEMORY_CAP",
    "MERLIN_NEMOCHONK_RESIDUAL_BLOCKS",  # allocator blocks after capture
    # Raw entries ignored so off/unset keeps the
    # existing AOT key; add_merlin_compile_factors keys each switch when ON.
    "MERLIN_NEMOCHONK_W8A16_TRUNK",
    "MERLIN_NEMOCHONK_W8A16_LM_HEAD",
    # On-only compile factors, below
    "MERLIN_MUSE_INT8_ACT_MLP",
    "MERLIN_MUSE_INT8_ACT_ATTN",
    "MERLIN_MUSE_INT8_ACT_HEAD",
    # Scheduler-side release of idle and closed streaming sessions; no
    # compiled or captured operation depends on any of them.
    "MERLIN_STREAMING_IDLE_EVICT",
    "MERLIN_STREAMING_IDLE_EVICT_S",
    "MERLIN_STREAMING_CLOSE_RELEASE",
    # Placement only: rewrites CUDA_VISIBLE_DEVICES for the PLE offload
    # child, and CUDA_VISIBLE_DEVICES is already ignored above.
    "VLLM_PLE_OFFLOAD_HOME_DEVICE",
    # Timeouts and deadlines, in seconds. VLLM_PLE_OFFLOAD_READY_TIMEOUT
    # is not a compile factor: a launcher may set it (e.g. to 1800),
    # and hashing it would make every boot that changed it
    # miss the AOT cache for no reason.
    "VLLM_PLE_OFFLOAD_READY_TIMEOUT",
    "VLLM_PLE_PROGRESS_DEADLINE_S",
    # MERLIN_TOPK_EXACT_MEDIUM is deliberately NOT here: it is a capture
    # configuration factor and is hashed conservatively.
    # PLE offload process only (no CUDA context there): selects how the
    # host computes n-gram row IDs, not what any kernel or graph runs.
    "VLLM_E2_PLE_FAST_IDS",
    # Eager host ordering of the real-batch PLE request only: capture and
    # dummy forwards keep the late issue, so the compiled artifact and
    # every captured graph are the same with it on or off.
    "VLLM_E2_PLE_EARLY_REQUEST",
    # Host-side wait mode of the PLE request thread's D2H-done events: no
    # stream, kernel or graph changes.
    "VLLM_E2_PLE_BLOCKING_SYNC",
    # Eager PLE request ordering on stage-0 TP0 plus a host-mapped word the
    # offload process polls: no kernel or captured graph changes.
    "MERLIN_QWEN4_PLE_GPU_READY",
    # Eager sampler-path logits exchange (top-M pairs instead of the full-vocab
    # all-gather): outside every compiled artifact and captured graph.
    "MERLIN_QWEN4_SPARSE_VERIFY_LOGITS",
    # Model-class / compile-mode choice for Qwen3.5 on CUDA: off keeps the
    # release cache key, on adds a factor below.
    "MERLIN_QWEN35_EAGER",
    # Raw STORE is replaced by a derived disk-only factor below: Hy4 changes
    # its captured op in disk mode; unset/ram retain the release cache key.
    "VLLM_E2_PLE_STORE",
    "VLLM_E2_PLE_WARM",
    "VLLM_E2_PLE_DISK_THREADS",
    # Which communicator carries the
    # exchange, outside every graph; off and on keep the key.
    "MERLIN_FOUR_CARD_HEAD_PP_COMM",
    # Eager allocation size of the QSA prefill logits (rounded up, reused
    # across chunks). The op runs outside capture, the view handed to the
    # kernel has the same shape, strides and dtype, so no compiled artifact
    # or captured graph depends on it.
    "VLLM_E2_QSA_LOGITS_GRANULE_MB",
    # Step-keyed draws: AOT: no (the rejection
    # kernels and sample_draft are outside the compiled regions). CAPTURE: yes
    # (the FULL draft graphs record the STEP_KEYED draft sampler), but the flag
    # is read once at init, before capture, and graphs are never persisted, so
    # no cross-process artifact depends on it; hashing it would force an AOT
    # miss on every configuration for an RNG-keying A/B.
    "VLLM_SPEC_STEP_KEYED_RNG",
    # Init-frozen Triton constexpr, like RNG.
    # JIT specialization keys it; graphs are not persisted and AOT is unaffected.
    "VLLM_SPEC_STABLE_RESIDUAL",

    # Observe-only counters after the eager rejection kernels, and their dump
    # directory: no compiled code or captured graph reads either.
    "MERLIN_SPEC_RESIDUAL_DIAG",
    "MERLIN_SPEC_RESIDUAL_DIAG_OUT",
    # Logging cadence for an already-compiled kernel's counters: it gates a
    # host-side timer and a snapshot op, and is read by no compiled code, so
    # hashing it would invalidate every compile cache for a log interval.
    "MERLIN_TOPK_EXACT_COUNTERS_LOG",
    # Host-side reader fallback (buffer length for a snapshot op outside
    # capture); dead on a build that answers the _slots query.
    "MERLIN_TOPK_COUNTER_SLOTS",
    # Marlin MoE per-shape block size / thread config. AOT: no. The
    # choice is made in the Python body of fused_marlin_moe, which runs inside
    # the opaque vllm.moe_forward custom op (moe_runner.py: "opaque custom ops is
    # a load-bearing assumption"), so the Inductor/AOT artifact contains no
    # trace of it, and the kernels it selects among are all compiled into the
    # extension already. CAPTURE: yes -- a cudagraph captured for a given M bakes
    # in the block size and launch config -- but the value is fixed for the
    # process, read on every call, and cudagraphs are never persisted, so there
    # is no cross-process artifact to key. Hashing it would only move the
    # release AOT cache key (even when unset) for no protection. Same argument
    # as VLLM_SPEC_STEP_KEYED_RNG above.
    "MERLIN_MARLIN_MOE_CFG",
    # Read inside opaque marlin_gemm;
    # only native launch parameters change, not persisted compiled code.
    # CUDA graphs are process-local; changing the table requires a restart.
    "MERLIN_MARLIN_DENSE_CFG",
    # Static cold-expert offload. AOT: no -- the expert tensors are read
    # only inside the opaque vllm.moe_forward custom op, which Inductor does not
    # trace, and the split changes where expert bytes live, not any compiled
    # graph. CAPTURE: the hot/cold tensors and maps are fixed before capture and
    # graphs are never persisted. Hashing these would give every placement arm
    # its own compile cache (the cross-cache class), which is what this
    # placement path exists to avoid.
    "MERLIN_COLD_EXPERTS",
    "MERLIN_COLD_EXPERTS_LAYERS",
    "MERLIN_COLD_EXPERTS_HOT_FRAC",
    # Cold-expert batched promotion + bounded GPU prefill staging.
    # AOT: no -- prefill staging runs inside the opaque vllm.moe_forward custom op
    # and batched promotion runs at step boundaries in adaptive_step, so no
    # Inductor/AOT artifact contains it. CAPTURE: yes when on -- enables in-graph
    # count_decode (unless MERLIN_COLD_EXPERTS_ADAPTIVE=0), while CUDA graphs are
    # process-local and never persisted. Keeping these out of compile_factors lets
    # stock (MERLIN_COLD_STAGE=0) and staging (MERLIN_COLD_STAGE=1) share one AOT
    # compile cache.
    "MERLIN_COLD_STAGE",
    "MERLIN_COLD_STAGE_MB",
    "MERLIN_COLD_STAGE_MIN_HITS",
    "MERLIN_COLD_STAGE_MIN_TOKENS",
    "MERLIN_COLD_STAGE_BURST",
    "MERLIN_COLD_STAGE_PREFILL_OPT",
    # Repack release: synchronise + empty_cache after a module's
    # post-load processing; frees cached allocator blocks only, before any
    # compile or capture. Weights, kernels and graphs are unchanged.
    "MERLIN_REPACK_RELEASE",
    # Load-peak log: a diagnostic that brackets post-load processing
    # with memory reads and logs them; nothing compiled or captured reads it.
    "MERLIN_LOAD_PEAK_LOG",
    # Chunked MoE repack: how post-load processing walks the experts; the
    # packed weights, kernels and graphs are the stock ones.
    "MERLIN_MOE_REPACK_CHUNK_MB",
    # Token slices inside the fused MoE custom
    # op (opaque to the compiler); graphs at or below the slice size are stock.
    "MERLIN_MOE_CHUNK_TOKENS",
    # How many bytes the same op asks
    # the shared workspace for; the tensors it computes on are the stock ones.
    "MERLIN_MOE_TIGHT_WORKSPACE",
    # Transform backend of a rotated pack, picked
    # inside the opaque fused MoE op; every backend is launch-only.
    "MERLIN_MOE_ROT_BACKEND",
    # Qwen3 parser literal spans: API-server output parsing only; the
    # model forward never sees it.
    "MERLIN_QWEN3_LITERAL_SPANS",
    # Qwen4 parser, calls only after </think>: output parsing and where
    # the tool-call grammar starts; the model forward never sees it.
    "MERLIN_QWEN4_CALLS_AFTER_THINK",
    # --- 27B lane knobs: ignored factors and their reasons. ---
    # RecoverSSM commit order (after vs before the MTP proposal): eager Python
    # call order after sampling; nothing compiled or captured depends on it.
    "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE",
    # PP receive event split: stream order
    # after sampling; nothing compiled or captured depends on it.
    "VLLM_RECOVERSSM_PP_SPLIT_RECV",
    # RecoverSSM commit execution mode: read only after sampling, outside the
    # compiled forward and its capture; the commit graphs it selects are
    # in-process and bit-identical to the eager chain (see its declaration).
    "VLLM_RECOVERSSM_COMMIT_GRAPH",
    # Debug-only ownership assertion: a host-side check after the commit.
    "VLLM_RECOVERSSM_CHECK_OWNERSHIP",
    # GDN metadata host trims: host-side builder work only. The staged
    # buffers keep their addresses and get the same values, and nothing
    # inside the compiled forward or a captured graph reads the flags.
    "VLLM_GDN_SHARED_ALIGN_INDEX",
    "VLLM_GDN_DECODE_FASTPATH",
    # Launcher opt-in switch for
    # the four host-sync flags (all four are already ignored); no compiled or
    # captured op reads it.
    "MERLIN_27B_HOST_SYNC_ALL_ROWS",
    # Selects a Triton launch
    # inside the opaque qwen_gdn_attention_core op; no compiled artefact
    # contains it, and registering it must not move the release AOT cache key.
    "VLLM_FLA_PACKED_DECODE_VERIFY_PARITY",
    # Picks a Triton kernel inside the same
    # opaque op; both arms of an A/B share one compile cache.
    "MERLIN_GDN_PREFILL_INLINE_WY",
    # MTP draft bounded plan: decides on the host whether a draft build plans
    # FlashInfer from CPU bounds (and writes the page table with a Triton kernel
    # outside capture); nothing compiled or captured reads either flag, and
    # registering them must not move the release AOT cache key.
    "VLLM_DRAFT_BOUNDED_PLAN",
    "VLLM_DRAFT_BOUNDED_PLAN_VERIFY",
    # Target seq_lens async snapshot: host-side pinned D2H + event before the drafts; read by the
    # FlashInfer metadata build on the host only -- nothing compiled or captured reads it, and it must not
    # move the release AOT cache key (flags off/on compiled separate artefacts -> token drift).
    "VLLM_TARGET_SEQ_LENS_ASYNC",
    "VLLM_TARGET_SEQ_LENS_ASYNC_VERIFY",
    "VLLM_TARGET_SEQ_LENS_ASYNC_PP",
    # Family-name aliases: resolved to architecture / model_type names at
    # config and registry time; no compiled or captured artifact depends on it.
    "VLLM_FLASHNEXT_FAMILY_ALIASES",
    "MERLIN_QWEN35_ARCH_ALIASES",
    # Dense Qwen4Exp FFN switch: NOT runtime-only. The raw entry is listed
    # here so an unset/"0" boot keeps the existing (Flash-Next) AOT key byte
    # for byte; add_merlin_compile_factors keys it when it is "1".
    "VLLM_QWEN4EXP_DENSE_FFN",
    # Script guard server default: picks a request's default sampling mask only;
    # no compiled or captured artifact depends on it.
    "MERLIN_SCRIPT_GUARD",
    "MERLIN_MODEL_TITLE",  # a text on the chat page
    # Where two statistics are counted; no compiled or captured artifact depends on it.
    "MERLIN_SPEC_COUNTS_ON_HOST",
    # Which of two sampler kernels with the same bits filters min_p; outside
    # every compiled or captured graph.
    "MERLIN_MIN_P_SPLIT",
    # What torch keeps cached at the end of the start; outside every graph.
    "MERLIN_RESERVE_VERIFY_BUFFERS",
    "MERLIN_PROMPT_STEPS_TO",
    # Names of Humming's kernels: Humming's own cache key covers them, and a compiled
    # graph reads the kernels' numbers anew at every start.
    "MERLIN_HUMMING_PTX_NAMES",
    # Exact-size cudaHostAllocMapped UVA allocator + CMA-aware PLE warm-up:
    # host placement and page-cache warm-up only; no compiled or captured op reads them.
    "MERLIN_PINNED_UVA_EXACT",
    "MERLIN_HOST_MEM_SUBTRACT_CMA",
    "MERLIN_PLE_WARM_THREADS",
    # --ple-store disk residency: page-cache placement of the PLE table only.
    "MERLIN_PLE_KEEP",
    "MERLIN_PLE_MLOCK",
    # Per-step suffix lookup drafter; runtime
    # proposal dispatch only (no-drafter mode keys shapes via SpeculativeConfig).
    "MERLIN_SPEC_LOOKUP",
    # No-drafter lookup concurrency cutoff; runtime
    # proposal gate, and the verify graphs' request counts it sets are keyed
    # through compilation_config (cudagraph capture sizes are hashed).
    "MERLIN_SPEC_LOOKUP_MAX_BATCH",
    # Which earlier place lookup copies
    # from; draft token values only, no shape or kernel.
    "MERLIN_SPEC_LOOKUP_KEEP_PLACE",
    # ------------------------------------------------------------------
    }
)


def add_merlin_compile_factors(factors: dict[str, object]) -> None:
    """Add the fork's derived compile factors to ``factors`` (in place)."""
    if MERLIN_ENV["MERLIN_NEMOCHONK_PAIR_REDUCE"]():
        factors["MERLIN_NEMOCHONK_PAIR_REDUCE"] = True
    if MERLIN_ENV["MERLIN_NEMOCHONK_FUSED_AR_WIDE"]():
        factors["MERLIN_NEMOCHONK_FUSED_AR_WIDE"] = True
    if MERLIN_ENV["MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP"]():
        factors["MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP"] = True
    if MERLIN_ENV["MERLIN_NEMOCHONK_OVERLAP_PROLOGUE_ONLY"]():
        factors["MERLIN_NEMOCHONK_OVERLAP_PROLOGUE_ONLY"] = True
    # Distinguish explicit "1" from unset so
    # Flash-Next opt-in A/B runs do not share an AOT cache key with default off.
    for name in ("MERLIN_QWEN4_HC_FUSED", "MERLIN_QWEN4_GDN_BA_OVERLAP"):
        if os.environ.get(name) == "1":
            factors[name] = "1"
    # Opt-in 512-expert align and max-rows override are on-only factors.
    if MERLIN_ENV["MERLIN_QWEN4_MOE_ALIGN_FUSED_512"]():
        factors["MERLIN_QWEN4_MOE_ALIGN_FUSED_512"] = True
    # Opt-in Qwen3.5-MoE 256-expert align is an on-only factor.
    if MERLIN_ENV["MERLIN_QWEN35_MOE_ALIGN_FUSED"]():
        factors["MERLIN_QWEN35_MOE_ALIGN_FUSED"] = True
    align_max_rows = MERLIN_ENV["MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS"]()
    if align_max_rows > 0:
        factors["MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS"] = align_max_rows
    if MERLIN_ENV["MERLIN_HY4_ACCEPT_LOG"]():
        factors["MERLIN_HY4_ACCEPT_LOG"] = True
    if MERLIN_ENV["MERLIN_QWEN35_EAGER"]():
        factors["MERLIN_QWEN35_EAGER"] = True
    if MERLIN_ENV["MERLIN_HY4_PAIR_REDUCE"]():
        factors["MERLIN_HY4_PAIR_REDUCE"] = True
    if MERLIN_ENV["MERLIN_HY4_INDEXPAGE"]():
        factors["MERLIN_HY4_INDEXPAGE"] = True
    if MERLIN_ENV["MERLIN_HY4_GATE_FP32"]():
        factors["MERLIN_HY4_GATE_FP32"] = True
    # Swaps the captured RoPE; only when on.
    if MERLIN_ENV["MERLIN_HY4_ROPE_ON_THE_FLY"]():
        factors["MERLIN_HY4_ROPE_ON_THE_FLY"] = True
    if MERLIN_ENV["MERLIN_HY4_SELECT_TOPK_UNSORTED"]():
        factors["MERLIN_HY4_SELECT_TOPK_UNSORTED"] = True
    for name in (
        "MERLIN_HY4_INDEXER_TILED_SCORER",
        "MERLIN_HY4_INDEXER_RADIX_SELECT",
    ):
        if MERLIN_ENV[name]():
            factors[name] = True
    for name in ("MERLIN_HY4_INDEXER_CAST_REUSE", "MERLIN_HY4_ENGRAM_QUERY_PACK"):
        if MERLIN_ENV[name]():
            factors[name] = True
    if MERLIN_ENV["MERLIN_HY4_ENGRAM_EARLY"]():
        factors["MERLIN_HY4_ENGRAM_EARLY"] = True
    if MERLIN_ENV["MERLIN_HY4_DFLY_HEAD_BATCH"]():
        factors["MERLIN_HY4_DFLY_HEAD_BATCH"] = True
    for name in ("MERLIN_HY4_ROUTER_DOWN_OVERLAP", "MERLIN_HY4_MLA_OUTPUT_BUFFER"):
        if MERLIN_ENV[name]():
            factors[name] = True
    if MERLIN_ENV["MERLIN_HY4_SPARSE_SPLIT_32"]():
        factors["MERLIN_HY4_SPARSE_SPLIT_32"] = True
    for name in (
        "MERLIN_HY4_SPARSE_DECODE_GRAPHS",
        "MERLIN_HY4_SPARSE_PREFILL",
        "MERLIN_HY4_E4M3_FOLD",
        "MERLIN_HY4_E4M3_U16",
        "MERLIN_HY4_PREFILL_U16",
    ):
        if MERLIN_ENV[name]():
            factors[name] = True
    # Changes the kernel a captured graph replays.
    rows = MERLIN_ENV["MERLIN_HY4_SWA_DECODE_MAX_ROWS"]()
    if rows != 4:
        factors["MERLIN_HY4_SWA_DECODE_MAX_ROWS"] = rows
    if MERLIN_ENV["MERLIN_HY4_BF16_GEMM"]():
        factors["MERLIN_HY4_BF16_GEMM"] = True
    if MERLIN_ENV["MERLIN_HY4_SKINNY_GEMM"]():
        factors["MERLIN_HY4_SKINNY_GEMM"] = True
    # Swaps the captured DCP collectives; only when on.
    if MERLIN_ENV["MERLIN_HY4_DCP_IPC"]():
        factors["MERLIN_HY4_DCP_IPC"] = True
    if MERLIN_ENV["MERLIN_HY4_DCP_IPC_INDEXER"]():
        factors["MERLIN_HY4_DCP_IPC_INDEXER"] = True
    if MERLIN_ENV["MERLIN_HY4_ARGMAX_IPC"]():
        factors["MERLIN_HY4_ARGMAX_IPC"] = True
    # Swaps captured TP all-reduces; only when on.
    if MERLIN_ENV["MERLIN_INKLING2_PCIE_IPC_AR"]():
        factors["MERLIN_INKLING2_PCIE_IPC_AR"] = True
    # Swaps captured TP all-reduces; only when on.
    if MERLIN_ENV["MERLIN_NVLINK_PAIR_AR"]():
        factors["MERLIN_NVLINK_PAIR_AR"] = True
    # The scales are baked into the captured launches.
    if MERLIN_ENV["MERLIN_INKLING2_KV_SCALES"]():
        factors["MERLIN_INKLING2_KV_SCALES"] = MERLIN_ENV["MERLIN_INKLING2_KV_SCALES"]()
    if MERLIN_ENV["VLLM_E2_PLE_STORE"]() == "disk":
        factors["VLLM_E2_PLE_STORE"] = "disk"
    # The wide mode widens the engine K and the
    # captured verify widths; only when on (and the hybrid is not switched off).
    if MERLIN_ENV["MERLIN_QWEN4_SUFFIX_WIDE"]() and MERLIN_ENV["MERLIN_QWEN4_SUFFIX_DRAFT"]():
        factors["MERLIN_QWEN4_SUFFIX_WIDE"] = True
    # Workload tile: a conservative capture factor only when on.
    if MERLIN_ENV["MERLIN_FLASHINFER_WORKLOAD_TILE"]():
        factors["MERLIN_FLASHINFER_WORKLOAD_TILE"] = True
    # Changes captured kernels; off keeps the key.
    for name in (
        "MERLIN_HY4_CHAIN_INDEXER",
        "MERLIN_HY4_CHAIN_IHC",
        "MERLIN_HY4_CHAIN_MOE",
        "MERLIN_HY4_ENGRAM_EPILOGUE",
        "MERLIN_HY4_ENGRAM_LOOKUP_NORM",
        "MERLIN_HY4_ATTN_GATE",
    ):
        if MERLIN_ENV[name]():
            factors[name] = True
    # Changes the captured draft step.
    # Off preserves the existing cache key.
    if MERLIN_ENV["MERLIN_HY4_DFLY_SKIP_UNUSED_CLEAR"]():
        factors["MERLIN_HY4_DFLY_SKIP_UNUSED_CLEAR"] = True
    # Changes captured copies; off keeps the key.
    for name in ("MERLIN_HY4_ADAPTIVE_GATHER_COPY", "MERLIN_HY4_SNAPSHOT_GATHER_COPY"):
        if MERLIN_ENV[name]():
            factors[name] = True
    # Swaps eager prefill attention; off keeps the key.
    if MERLIN_ENV["MERLIN_HY4_PREFILL_ATTN"]():
        factors["MERLIN_HY4_PREFILL_ATTN"] = True
    # Swaps captured SWA decode kernels; off keeps the key.
    if MERLIN_ENV["MERLIN_HY4_SWA_MULTIROW"]():
        factors["MERLIN_HY4_SWA_MULTIROW"] = True
    # Other captured decode splits/tiles; off keeps the key.
    if MERLIN_ENV["MERLIN_HY4_OCC_KERNELS"]():
        factors["MERLIN_HY4_OCC_KERNELS"] = True

    # Dense Qwen4Exp FFN: "1" builds a different decoder module from the
    # same config.json, so it keys the AOT cache. Added only when on, so the
    # key of every boot without it (Flash-Next) is unchanged. The strict
    # parser raises on an out-of-set value (fail closed).
    if read_registered(DENSE_FFN_FACTOR):
        factors[DENSE_FFN_FACTOR] = True
    if MERLIN_ENV["MERLIN_DFLASH_SM86_LINEAR"]():
        factors["MERLIN_DFLASH_SM86_LINEAR"] = True
    # On-only: the target passes no Q/K/V/gate to the
    # QSA op; the drafter is traced with its embeddings as an input.
    for name in (
        "MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86",
        "MERLIN_DFLASH2_ONE_MASK_ROW",
    ):
        if MERLIN_ENV[name]():
            factors[name] = True
    # TP2 chunked prefill CustomAllreduce
    if MERLIN_ENV["MERLIN_CUSTOM_AR_PREFILL_CHUNK"]():
        factors["MERLIN_CUSTOM_AR_PREFILL_CHUNK"] = True
    if MERLIN_ENV["MERLIN_MUSE_ROPE_ONCE"]():
        factors["MERLIN_MUSE_ROPE_ONCE"] = True
    if MERLIN_ENV["MERLIN_MUSE_ROPE_ON_THE_FLY"]():
        factors["MERLIN_MUSE_ROPE_ON_THE_FLY"] = True
    if MERLIN_ENV["MERLIN_MUSE_QK_ROPE_FUSE"]():
        factors["MERLIN_MUSE_QK_ROPE_FUSE"] = True
    if MERLIN_ENV["MERLIN_MUSE_QK_ROPE_STORE"]():
        factors["MERLIN_MUSE_QK_ROPE_STORE"] = True
    if MERLIN_ENV["MERLIN_MUSE_FUSE_SILU_ROT"]():
        factors["MERLIN_MUSE_FUSE_SILU_ROT"] = True
    if MERLIN_ENV["MERLIN_MUSE_FUSE_BLOCK_END"]():
        factors["MERLIN_MUSE_FUSE_BLOCK_END"] = True
    # Swaps BF16 linears for Marlin W8A16 ops;
    # keyed only when on so off/unset keeps the existing compile cache key.
    if MERLIN_ENV["MERLIN_NEMOCHONK_W8A16_TRUNK"]():
        factors["MERLIN_NEMOCHONK_W8A16_TRUNK"] = True
    if MERLIN_ENV["MERLIN_NEMOCHONK_W8A16_LM_HEAD"]():
        factors["MERLIN_NEMOCHONK_W8A16_LM_HEAD"] = True
    # Only when the step can run
    # (both switches on): compile and tune afresh instead of loading a cache
    # tuned on a prompt step. Any other setting keeps the existing key.
    if (
        MERLIN_ENV["MERLIN_QWEN4_HCSP_DECODE_TUNE"]()
        and MERLIN_ENV["MERLIN_QWEN4_HCSP_PREFILL"]()
    ):
        factors["MERLIN_QWEN4_HCSP_DECODE_TUNE"] = True
        tune_tokens = MERLIN_ENV["MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS"]()
        if tune_tokens > 0:
            factors["MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS"] = tune_tokens
    # Swaps Marlin for Humming ops; only when on.
    for name in (
        "MERLIN_MUSE_INT8_ACT_MLP",
        "MERLIN_MUSE_INT8_ACT_ATTN",
        "MERLIN_MUSE_INT8_ACT_HEAD",
    ):
        if MERLIN_ENV[name]():
            factors[name] = True
    # Default-on guards; keyed only when explicitly
    # turned off ("0") so unset/"1" preserves the exact 3.0.3.1 compile key on
    # every shipped lane.
    for name in ("MERLIN_HUMMING_FULL_K", "MERLIN_HUMMING_EP_INDEXED"):
        if not MERLIN_ENV[name]():
            factors[name] = False
    if MERLIN_ENV["MERLIN_KERNEL_PINS"]():
        from vllm.merlin.kernel_pins import file_digest

        factors["MERLIN_KERNEL_PINS"] = True
        factors["kernel_pins_file"] = file_digest()
    if MERLIN_ENV["MERLIN_PORTABLE_COMPILE_KEY"]():
        from vllm.merlin.portable_compile_key import cuda_home_factor, tree_digest

        factors["MERLIN_PORTABLE_COMPILE_KEY"] = True
        factors["engine_tree"] = tree_digest()
        factors["CUDA_HOME"] = cuda_home_factor(os.environ.get("CUDA_HOME"))

# Retired MERLIN_* knobs a published release read and this one ignores
# (name -> reason). ``validate_environ`` names them retired instead of
# suggesting a misspelling. The launcher keeps its own
# list of retired names it warns about before a boot; that list may hold
# VLLM_* names too, which the engine reports through vLLM's own
# unknown-variable check.
_FIXED_POLICY = "the policy is fixed in the native code; no variable selects it"
_ALWAYS_ON = "the index is always used; no variable selects it"
MERLIN_RETIRED: dict[str, str] = {
    "MERLIN_FULL_K": _FIXED_POLICY,
    "MERLIN_TIE_DET": _FIXED_POLICY,
    "MERLIN_TIE_RECENT": _FIXED_POLICY,
    "MERLIN_KV_TIER_TOUCH_INDEX": _ALWAYS_ON,
    "MERLIN_KV_TIER_ANCHOR_INDEX": _ALWAYS_ON,
    "MERLIN_QWEN4_TAIL_GRAPH": "removed in Merlin 3.0.3.2; it was off by default and gave no measured gain",
}


# MERLIN_* names read by the Merlin command-line tools (launcher, setup,
# release scripts, container entrypoint), never by the engine. They may sit in
# the same shell as an engine boot, so the engine neither warns about them nor
# calls them misspelt. A CPU test checks that
# every name the tools read or the docs name is here or a registered knob.
MERLIN_TOOL_ONLY: frozenset[str] = frozenset({
    "MERLIN_ALLOW_SERVER_DEV_MODE",
    # The fork-line budget check's base ref, trial-merge mode and scrub escape (a developer check, not shipped).
    "MERLIN_BUDGET_BASE_IS_REF",
    "MERLIN_BUDGET_BASE_REF",
    "MERLIN_BUDGET_REQUIRE_CHECK",
    "MERLIN_BUDGET_SCRUB",
    # The NVMe KV tier's launcher: the name prefix its checks scan for, and the launcher-only "the folder is NVMe" note (never exported).
    "MERLIN_KV_DISK_TIER",
    "MERLIN_KV_DISK_TIER__ASSUME_NVME",
    # The KV RAM cache: the name prefix NemoChonk's launcher checks scan for (never a variable of its own).
    "MERLIN_KV_HOST_TIER",
    "MERLIN_CHECKPOINT_DIR",
    # merlin tune: the file the launcher reports its start into (tools/merlin/kv_tune.py; dropped before the engine starts).
    "MERLIN_TUNE_FACTS",
    # release/tools/publish_interlock.py and release/tools/pre-push-publish-interlock: the publish journal, freeze file, the go,
    # release evidence, publication manifest, check-publication knobs and the hook's own overrides (release tooling, never the engine).
    "MERLIN_CHECK_PUBLICATION_ALLOW",
    "MERLIN_CHECK_PUBLICATION_BIN",
    "MERLIN_CHECK_PUBLICATION_EXTRA_PATTERNS",
    "MERLIN_CHECK_PUBLICATION_IDENTITY",
    "MERLIN_CHECK_PUBLICATION_TZ",
    "MERLIN_OPERATOR_GO",
    "MERLIN_PUBLICATION_MANIFEST",
    "MERLIN_PUBLISH_FREEZE_FILE",
    "MERLIN_PUBLISH_INTERLOCK_FORCE",
    "MERLIN_PUBLISH_INTERLOCK_PY",
    "MERLIN_PUBLISH_INTERLOCK_PYTHON",
    "MERLIN_PUBLISH_JOURNAL",
    "MERLIN_RELEASE_EVIDENCE",
    "MERLIN_EMULATE_VRAM_CLASS",
    "MERLIN_HOME",
    "MERLIN_LIBCUDA",
    "MERLIN_LOG_DIR",
    "MERLIN_MODEL",
    # The launcher's opt-in trial of the Muse Glimmer TP4 speed switches (tools/merlin/muse_speed.py).
    "MERLIN_MUSE_TP4_SPEED_TRIAL",
    # The launcher's NUMA switch: 0 never wraps the engine in numactl --interleave=all, 1 forces it (GitHub discussion #56).
    "MERLIN_NUMA_INTERLEAVE",
    "MERLIN_PLE_PACK_DIR",
    "MERLIN_PLE_BF16_PACK_DIR",
    "MERLIN_PLE_TEST_TABLE",
    "MERLIN_PROFILE",
    "MERLIN_PYTHON",
    "MERLIN_READY_BANNER",
    "MERLIN_RELEASE_VERSION",
    # Inherited serve-lock descriptor passed from the instance parent to its launcher.
    "MERLIN_SERVE_LOCK_FD",
    "MERLIN_SKIP_NATIVE_CHECK",
    "MERLIN_SKIP_PORT_CHECK",
    "MERLIN_SKIP_RAM_CHECK",
    "MERLIN_UV_VERSION",
    "MERLIN_WHEEL",
    # release/build-wheel.sh: the release string carried in the wheel's local version.
    "MERLIN_WHEEL_RELEASE",
    "MERLIN_WHEEL_URL",
})


def unknown_merlin_env_warning(name: str) -> str | None:
    """The boot warning for a MERLIN_* name no getter registers, or None for a
    name only the Merlin tools read (``MERLIN_TOOL_ONLY``)."""
    if name in MERLIN_TOOL_ONLY:
        return None
    why = MERLIN_RETIRED.get(name)
    if why is not None:
        return f"Retired Merlin environment variable detected: {name} is ignored ({why})"
    return (
        f"Unknown Merlin environment variable detected: {name} "
        "(not a registered knob; check the spelling)"
    )


# Knobs read at boot (Platform.validate_environ), so a bad value stops the server
# before it serves rather than failing the first request that reads it.
BOOT_CHECKED = ("VLLM_MERLIN_STRICT_WS_CAP",)


# 3.0.3.0 shipped the NVMe core; fused restore and GDN compaction are parked. The launcher
# refuses these knobs; this is the same refusal for a direct ``vllm serve``. One constant per parked part (tools/merlin/kv_disk.py keeps
# the same two); shipping a part empties its one. Any non-blank value is refused except a 0/1 sub-switch given as "0" (off).
KV_DISK_TIER_PARKED_FUSED = (
    "MERLIN_KV_DISK_TIER__FUSED",
    "MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS",
    "MERLIN_KV_DISK_TIER__FUSED_WINDOW",
    "MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS",
)
KV_DISK_TIER_PARKED_COMPACT = (
    "MERLIN_KV_DISK_TIER__COMPACT",
    "MERLIN_KV_DISK_TIER__COMPACT_STRICT",
    "MERLIN_KV_DISK_TIER__COMPACT_AUDIT",
)
KV_DISK_TIER_PARKED_SWITCHES = (
    "MERLIN_KV_DISK_TIER__FUSED",
    "MERLIN_KV_DISK_TIER__COMPACT",
    "MERLIN_KV_DISK_TIER__COMPACT_STRICT",
    "MERLIN_KV_DISK_TIER__COMPACT_AUDIT",
)
KV_DISK_TIER_PARKED = (
    "{name} (fused NVMe restore / GDN compaction) is not available yet."
)


def check_at_boot() -> None:
    for name in BOOT_CHECKED:
        MERLIN_ENV[name]()
    for name in (*KV_DISK_TIER_PARKED_FUSED, *KV_DISK_TIER_PARKED_COMPACT):
        raw = os.environ.get(name, "").strip()
        if raw != "" and not (raw == "0" and name in KV_DISK_TIER_PARKED_SWITCHES):
            raise ValueError(KV_DISK_TIER_PARKED.format(name=name))


def read_registered(name: str) -> Any:
    """Resolve one registered fork knob through its getter (no module cache)."""
    return MERLIN_ENV[name]()
