# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk Nano 95B-A7B launch plans; stdlib only, no host probes or engine imports.

The lane is Merlin's own profile: the flags come from Merlin's launcher conventions and the standing quality rules,
not from any community recipe. The rules this module enforces on every plan (build and validate_plan):

* the trunk stays BF16 (no ``--quantization`` that lowers it); the one scoped exception is the W8A16 trunk lever (``W8A16_TRUNK``,
  INT8 Marlin from an env switch, KLD-gated), on by default in the pp2tp2 row, off in the tp4 row;
* the KV cache is FP8 on every attention layer (``--kv-cache-dtype fp8_ds_mla``), never INT8, never BF16;
* the recurrent (GDP) state is FP32 (``--mamba-ssm-cache-dtype float32``);
* the MTP draft head keeps its full vocabulary (no reduced draft vocab);
* the vision tower stays resident (``VISION=0`` is an explicit, noted text-only boot for the first box rows).

The KV pin is a box floor, never a margin. The tp4 row's pin is a placeholder marked TO-MEASURE: that row starts only
with ``KV_BYTES=<bytes>`` (a measured pin) or ``POOL_ONLY=1`` (an engine profiling boot that records the resolved pool).
The pp2tp2 row carries the measured pin ``MEASURED_PIN`` (status ``measured``) for its default layout only: a DCP,
PP_PARTITION or VISION change, or SEQS, CHUNK or IMAGES above the row's defaults, needs ``KV_BYTES`` or ``POOL_ONLY=1``
again (DCP_COMM and DCP_SELECT do not).
"""

import json
import os
import re

import nemochonk_gpus as G  # GPU-class rows and the no-P2P mode

MODEL = "nemochonk"
TP4_ROW = "nemochonk-tp4-3090"
PP2TP2_ROW = "nemochonk-pp2tp2-3090"
ROWS = (TP4_ROW, PP2TP2_ROW)
KV_DTYPE = "fp8_ds_mla"  # the engine's FP8 KV layout for the sparse-MQA layers (E4M3 rows + fp32 scales)
STATE_DTYPE = "float32"
SPEC_K = 3
# Concurrency-adaptive MTP depth (c8 lever #1, default off): K=3 at low step batch (B_step <= 2: c1-2 on every
# layout and c1-4 under overlapped PP2) -> K=2 at high step batch (B_step >= 3: c6-8 under overlapped PP2 and c3-8
# under TP4/serial). Kept equal to vllm/merlin/nemochonk/adaptive_mtp.py by CPU parity tests.
ADAPTIVE_MTP_MODES = ("0", "1")
ADAPTIVE_LOW_K = 2
ADAPTIVE_HIGH_K_MAX_BATCH = 2
# Most pipeline stages the switch is admitted with: the sampled-token relay between stages is tested with two.
ADAPTIVE_MTP_MAX_PP = 2
SEATS_CAP = 16  # the largest scheduler cap a row takes; the default is the row's max_num_seqs
SWARM_SEATS_CAP = 24  # under --swarm, on the row with a swarm cap (kv_tier_seqs)
NATIVE_CONTEXT = 1048576  # the model's native context (NoPE attention)
# Served context per row: the default TP2 x PP2 + EP row serves the full native 1M; TP4 stays at 262K
# because its pool (about 0.9M tokens, desk estimate) cannot hold a 1M request.
SERVED_CONTEXT = {TP4_ROW: 262144, PP2TP2_ROW: NATIVE_CONTEXT}
PIN_TO_MEASURE = "TO-MEASURE"
PIN_MEASURED = "measured"
KV_DERIVED_ENV = "KV_BYTES_DERIVED"  # merlin serve sets it (value: the card's shortfall in MiB) beside the KV_BYTES preflight derived for a card smaller than the row's
# The pp2tp2 row's KV pin: 1929 whole blocks x 2,956,800 B, measured on the box on 2026-12-22 with 8 and 16 seats (lowest total minus
# used 932 MiB, memory.free 481 MiB; bars 524 / 200). The memory cap does not arm above about 1936 blocks at 16 seats. Valid for the
# default layout only (see _measured_pin_departures); the validator accepts "measured" for the pp2tp2 row with this exact value.
MEASURED_PIN = 5703667200
# The same layout with the W8A16 trunk and / or the split draft head switched off, keyed (W8A16_TRUNK, SPLIT_HEAD): 2060 blocks
# passed on hardware; 1770 is below the 1820 that passed there. The BF16 trunk with the split head was never run: no pin, so it is refused
# without KV_BYTES or POOL_ONLY=1.
MEASURED_PINS = {("1", "1"): MEASURED_PIN, ("1", "0"): 6091008000, ("0", "0"): 5233536000}
# SPEC=none with the W8A16 trunk: 1750 x 2,956,800 B, 310 of those units less than ("1", "0"). Without the drafter a block takes the same
# memory on both stages, so the whole pin lands on the first pair too, where the drafting setups put 82 % of it. With 6,091,008,000 B
# cards 0 and 1 fell to 478 MiB (total minus used; bar 524) at the first 4,096-token prompts on 2026-12-29, and the memory cap
# (vllm/merlin/nemochonk/memory_cap.py) stayed off, 712 MiB short. This is 874 MiB less: about 1,350 MiB, with the cap and 162 MiB
# to spare, since the memory outside PyTorch differs by about 72 MiB between starts (calculated, not run).
NO_DRAFT_PIN = 5174400000
# Decode context parallelism inside each TP2 pair (DCP2): DCP=2 splits the single KV head's tokens over
# the pair (about 2x the pool). pp2tp2 row only. The default row ships DCP=2 with the measured ship config:
# DCP_COMM=ipc, DCP_SELECT=fused, PP_PARTITION=21,19 and the 1929-block KV pin.
DCP_SIZES = ("0", "2")
DCP_DEFAULT = "2"  # the pp2tp2 row's default; the tp4 row has no DCP and keeps "0" (see build)
DCP_INTERLEAVE = 1
# Attention partial output + LSE combine (upstream MLADCPManager). "ag_rs": LSE all-gather + output reduce-scatter (each
# rank's LSE-corrected contribution is rounded to BF16, then summed). "a2a": one packed all-to-all per attention call
# (contributions summed in FP32, one BF16 rounding). Same math, different rounding points, and NOT
# bounded by one output ulp: under cancellation the gap can be many output ulps (BF16 partials +1 / -1 with weights
# .5001 / .4999: ag_rs rounds both terms to +-0.5 and gives 0, a2a keeps ~0.0002 before its one rounding). So a2a is
# not token-identical by construction and only the greedy-token gate can promote it. The lane default stays ag_rs
# until a measured run shows a2a greedy-token identical to DCP=0 with the numerics bar met (pair check + greedy bar
# prompts); DCP_COMM=a2a is the arm. The default row's comm is DCP_COMM_DEFAULT (ipc, the ship config).
# "a2a2" (phase A) is a2a plus the query heads riding the indexer's candidate all-gather: 2 exchanges per
# attention call instead of 3 (box A/B vs a2a; same combine numerics as a2a).
# "ipc" is a2a2 with both exchanges on CUDA IPC peer buffers (PCIe P2P) instead of NCCL
# (vllm/merlin/nemochonk/dcp_ipc_sm86.py): the same bytes and upstream's a2a pack/unpack kernels, so bitwise a2a2;
# NCCL per call past the decode capacity (box A/B vs a2a2 and a2a).
DCP_COMMS = ("ag_rs", "a2a", "a2a2", "ipc")
DCP_COMM_DEFAULT = "ipc"  # the pp2tp2 row's DCP comm (the ship config); ag_rs stays the first listed comm and an arm
DCP_QFUSE_ENV = "MERLIN_NEMOCHONK_DCP_QFUSE"  # set only by DCP_COMM=a2a2 / ipc
DCP_IPC_ENV = "MERLIN_NEMOCHONK_DCP_IPC"  # set only by DCP_COMM=ipc
# DCP_SELECT=fused: the exact candidate re-selection (union + top-k + id sort) as one Triton kernel per merge
# block (dcp_topk_sm86.select_gathered, bitwise the torch path); "torch" (default) keeps union + torch top-k + sort.
DCP_SELECTS = ("torch", "fused")
DCP_SELECT_DEFAULT = "fused"  # the pp2tp2 row's DCP selection (the ship config); "torch" is the arm
DCP_FUSED_SELECT_ENV = "MERLIN_NEMOCHONK_DCP_FUSED_SELECT"  # set only by DCP_SELECT=fused on a DCP=2 boot
# Lever #6 (default off): SM86 TP2 paired MoE PCIe IPC all-reduce,
# fused PCIe IPC all-reduce + wide-residual, and shortcut-MoE side-stream overlap.
PAIR_REDUCE_ENV = "MERLIN_NEMOCHONK_PAIR_REDUCE"
IDX_LOCAL_WIDTH_ENV = "MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH"
GDP_PREFILL_ENV = "MERLIN_NEMOCHONK_GDP_PREFILL"
# MTP_PREFILL_KV (on where ROW_DEFAULT_LEVERS names it): a prompt chunk that drafts nothing writes the drafter's cache and skips its index search.
MTP_PREFILL_KV_ENV = "MERLIN_NEMOCHONK_MTP_PREFILL_KV"
# INDEXER_F16 (from GitHub #67, default off): sm_86 FP16-folded E4M3 indexer scoring.
INDEXER_F16_ENV = "MERLIN_NEMOCHONK_INDEXER_F16"
# SPARSE_MQA_BN64 (from GitHub #68, default off): sm_86 FP8 sparse_mqa BLOCK_N=64 (block_h == 64; rounding changes, KLD-gated).
SPARSE_MQA_BN64_ENV = "MERLIN_NEMOCHONK_SPARSE_MQA_BN64"
# TOPK_FAST (from GitHub #67, default off): sm_86 top-k fast path (full smem escalation + two-pass prefill search).
TOPK_FAST_ENV = "MERLIN_NEMOCHONK_TOPK_FAST"
FUSED_AR_WIDE_ENV = "MERLIN_NEMOCHONK_FUSED_AR_WIDE"
SHORTCUT_MOE_OVERLAP_ENV = "MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP"
# Lever #5 (default off): DCP2 fused multi-step draft decode graphs, post-verify tail + PP0 deferred
# RecoverSSM commit graphs, and PP1 commit-after-propose overlap on PP2 boots.
DCP_DRAFT_GRAPHS_ENV = "MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS"
POST_VERIFY_TAIL_GRAPH_ENV = "MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH"
# W8A16 trunk (INT8 Marlin on the trunk linears, KLD-gated) and the GDP fused RecoverSSM verify (lever #4, the
# engine reads it from os.environ and it is not a registered env): both strict 0/1 engine switches, default off in the engine.
W8A16_TRUNK_ENV = "MERLIN_NEMOCHONK_W8A16_TRUNK"
# Recorded kernel tuning: KERNEL_PINS=1 starts from KERNEL_PINS_FILE, or from the file shipped for this row, and is
# the default where there is one; PORTABLE_KEY=1 (default off) keys the compile cache on code content instead of the folder. Both strict 0/1.
KERNEL_PINS_ENV, KERNEL_PINS_FILE_ENV = "MERLIN_KERNEL_PINS", "MERLIN_KERNEL_PINS_FILE"
PORTABLE_KEY_ENV = "MERLIN_PORTABLE_COMPILE_KEY"
GDP_FUSED_VERIFY_ENV = "NEMOCHONK_GDP_FUSED_VERIFY"
# The four-card split draft head: each PP pair projects disjoint quarters of the full BF16 vocabulary, and
# a single request's target head is split too. One word, SPLIT_HEAD, sets all three switches; the engine refuses a part.
SPLIT_HEAD_ENVS = ("VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD", "MERLIN_NEMOCHONK_C1_HEAD")
SPLIT_HEAD_FLAG = "--enable-batch-sharded-sampling"
# The levers the launcher row turns on by default (box ladder 12-19, stack 4c09efe254: W8A16 trunk, L4, L5, 6a measured
# good; SPLIT_HEAD, the 4-card draft head, also on; 6b, 6c and the E2 skinny GEMM stay off). Words are launcher words, each is
# a strict 0/1 knob and `WORD=0` is its off word: W8A16_TRUNK, GDP_FUSED_VERIFY, SPLIT_HEAD, C1_L5 (the L5 bundle: DCP_DRAFT_GRAPHS,
# POST_VERIFY_TAIL_GRAPH, PP_COMMIT_AFTER_PROPOSE) and PAIR_REDUCE (6a). Lookup order for a switch: its own word, then its
# bundle word (C1_L5 / C1_L6), then this table, then off. The tp4 row has no default levers.
# IDX_LOCAL_WIDTH: indexer prefill rows as wide as the card's own share of the context, same ids; measured 2026-12-22: cold 1M
# 255.6 -> 205.8 s, more free memory. Its engine name works as the word too. Read under DCP=2 only.
# GDP_PREFILL: GDP prefill without the expanded copies, bit-identical; measured 2026-12-22: cold 32K to 262K -1.3 to -1.6 %, 1M -0.9 %,
# about 98 MiB more free memory. Its engine name works as the word too.
# Two groups from GitHub #67 and GitHub #68 (brandon-nuttall), each measured and switched on as a whole. A name with "GEMM" is an engine
# switch without a launcher word and goes through _row_default_env.
FAST_SEARCH = ("TOPK_FAST", "INDEXER_F16")  # same results
SMALL_KERNELS = ("MERLIN_SM86_SKINNY_GEMM", "NEMOCHONK_MTP_SKINNY_GEMM")  # other rounding, at least as exact
ROW_DEFAULT_LEVERS = {PP2TP2_ROW: (
    "W8A16_TRUNK", "GDP_FUSED_VERIFY", "C1_L5", "PAIR_REDUCE", "SPLIT_HEAD", "IDX_LOCAL_WIDTH", "GDP_PREFILL",
    # 3.0.3.4
    "MTP_PREFILL_KV",
)}
# Engine switches the row starts with; each a strict 0/1, the caller's NAME=0 turns one off (3.0.3.4).
ROW_DEFAULT_ENV = {PP2TP2_ROW: (
    # the exchange between the cards
    "MERLIN_PCIE_IPC_CPU_SETUP",         # The all-reduce is set up on the CPU group
    # kernels
)}
# Rows where --swarm drafts two tokens instead of three from three requests per step on by itself: none; ADAPTIVE_MTP=1 asks for it.
SWARM_ADAPTIVE_ROWS = ()
# PP_DECODE_BALANCE=1 (lever 0): the scheduler caps a step at ceil(decoding / pp) decode rows, so the
# PP2 decode microbatches stay [4, 4] and never settle into [8, 0] (one full batch every other step, the two stages
# serial). It only changes WHICH decode rows a step schedules, never what a request is fed or samples: scheduling-exact.
# Per-row numerics are batch-shape dependent (a 32-token step becomes two 16-token steps, so other graphs and kernel
# configs run), so an A/B run decides whether outputs match (c8 stream hashes, KLD-gated if they do not).
# Default off until the A/B run; PP_DECODE_TRACE=N (1..10000) logs the per-step decode rows every N scheduler steps (a log
# line, nothing else changes; needs the async scheduler like the cap). Both are TP2 x PP2 knobs: the TP4 row has no pipeline stages to balance.
PP_BALANCE_ENV = "VLLM_MERLIN_PP_DECODE_BALANCE"
PP_TRACE_ENV = "VLLM_MERLIN_PP_DECODE_TRACE"
PP_TRACE_MAX = 10000  # a line lists 4 x N ints: bounded
PP_PARTITIONS = ("20,20", "21,19")  # TP2 x PP2 stage splits in the 40 fused blocks: the even split first
PP_PARTITION_DEFAULT = "21,19"  # the pp2tp2 row's split (the ship config); 20,20 has no passing pin
# The KV RAM cache's qualified splits: the even 20,20 (4 GDP groups, 151 restore rows) and the ship split 21,19 (5 GDP
# groups, 152 rows; the stage-group planner's per-stage split). Figures: profiles/nemochonk.json serve.kv_ram_cache.
TIER_PARTITIONS = ("20,20", "21,19")
PP_EP_ENV = "MERLIN_NEMOCHONK_PP_EP"  # the port's override for unsupported PP / EP layouts; never set by the launcher
MAX_IMAGE_PROMPT_TOKENS = 3080  # one 1540 x 1540 image: 3,025 merged embeddings + break/end tokens (vision)
# 72 sub-layers in the checkpoint's layer pattern; the PP split is left to the engine until a measured boot gives one.
# The launcher-only speed batch (lane scan SYNTHESIS.md items 1, 4, 5, Lever 1 and probabilistic drafting):
# SPEED_BATCH=0 is the A arm (none of these speed words); ALLREDUCE, LATENT_IPC, CUDAGRAPH and COMMIT_GRAPH allow
# isolated single-lever A/B boots without changing the quality rules.
ALLREDUCE_MODES = ("ipc", "nccl", "custom")
CUDAGRAPH_MODES = ("full_and_piecewise", "piecewise", "eager")
CUDAGRAPH_FLAG_MAP = {
    "full_and_piecewise": "FULL_AND_PIECEWISE",
    "piecewise": "PIECEWISE",
    "eager": "NONE",
}
COMMIT_GRAPH_MODES = ("graph", "staged", "eager")
# Lever 1's decode-step graph part as one switch: LEVER1=0 rebuilds the pre-lever argv and env on this tree
# (engine-default cudagraph mode, flattened indexer decode rows, no capture or RecoverSSM words), the A0 arm.
LEVER1_MODES = ("0", "1")
# The sm_8x indexer's decode rows (vllm/merlin/nemochonk/indexer_backend_sm86.py): native [B, next_n] (default, K tile
# shared by the MTP verify rows, DCP=0 and DCP=2) or flat (upstream's one row per query token). Set by the lane only.
IDX_DECODE_ENV = "MERLIN_NEMOCHONK_IDX_DECODE"
MIXED_DECODE_ENV = "MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS"  # the MIXED_DECODE_WIDTHS knob
IDX_DECODE_MODES = ("native", "flat")
SPEED_ENV = {
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1",  # pairs with --disable-custom-all-reduce: TP all-reduce on FlashInfer PCIe IPC, not NCCL (the RTX 3090 cards have no NVLink)
    "MERLIN_LATENT_IPC": "1",                       # the 768-wide latent MoE combine (moe_latent_size) rides the same PCIe IPC all-reduce
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "256",     # the sm_8x indexer's prefill logits block, not the 512 MiB default
    "MERLIN_CAUSAL_CONV1D_NOSPEC": "1",             # causal_conv1d update kernel without batch specialisation (boot-to-boot token identity)
}
# RecoverSSM / GDN decode-step graph & fastpath words (GDPRecoverSSMMetadataBuilder inherits GDNRecoverSSMMetadataBuilder).
RECOVERSSM_SPEED_ENV = (
    "VLLM_RECOVERSSM_COMMIT_GRAPH",
    "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE",
    "VLLM_RECOVERSSM_PP_SPLIT_RECV",
    "VLLM_GDN_DECODE_FASTPATH",
    "VLLM_GDN_SHARED_ALIGN_INDEX",
)
KERNEL_CONFIG = '{"persist_triton_autotune":true}'  # persisted Triton autotune (FN's and Ornith's kernel-config word; their GDN/QSA warm-up keys do not apply)
DRAFT_SAMPLE = "probabilistic"                      # the draft samples like the target (T=1): the output distribution stays exact
TESTED_NOTICE = ("Tested on RTX 3090 24 GB: the four-card TP2 x PP2 + EP row with P2P on and off; every other row is untested "
                 "(the three-card, TP4 and other-GPU rows); each row's notes say so.")
# Flags that would lower the trunk's precision; refused whatever their spelling in the extra arguments.
_LOWER_BIT = re.compile(r"int8|int4|w8a16|w8a8|w4a16|fp8|mxfp8|nvfp4|bnb|awq|gptq", re.I)
_INT8_KV = re.compile(r"int8", re.I)

# KV RAM cache (the KV plugin's host-RAM tier). Opt-in with
# merlin serve --kv-ram-cache SIZE (or MERLIN_KV_HOST_TIER_GIB, GiB per rank, for a direct launch), no default size, and
# the same checks whichever way the size arrives. Qualified on one geometry only: the TP2 x PP2 + EP row with DCP=2
# (interleave 1), MTP K=3 with RecoverSSM, draft DCP = the target's, a pinned pool and prefix caching on. Refused: the
# TP4 row, DCP=0 (until a DCP1 box row exists), SPEC=none, POOL_ONLY=1, --swarm and the NVMe level (kv_disk.REFUSED_MODELS).
KV_TIER_ROW = PP2TP2_ROW
KV_TIER_DCP = "2"
KV_TIER_TP, KV_TIER_PP = 2, 2
KV_TIER_QUALIFY_GIB_PER_SERVER = 32  # the qualification size (8 GiB per card on 4 ranks); never applied as a default
KV_TIER_PREFIX = "MERLIN_KV_HOST_TIER"  # every engine knob of the tier starts with it (the size, gates, faults, census)
KV_FAIL_LOADS = "MERLIN_KV_HOST_TIER_FAIL_LOADS"
KV_FAIL_LOADS_RANKS = "MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS"  # debug: the global ranks FAIL_LOADS applies to
KV_LOAD_DELAY_MS = "MERLIN_KV_HOST_TIER_LOAD_DELAY_MS"  # debug: ms slept after a restore's first chunk
KV_LOAD_DELAY_RANKS = "MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS"
# vLLM flags that set the KV geometry or the connector the tier was sized for and is qualified on. With the cache on,
# any of them in the extra arguments is refused, in every spelling argparse takes (underscores, the --no- form, a
# unique prefix, the short forms below): the row's own values come from the launcher's knobs (DCP, PP_PARTITION).
KV_TIER_LOCKED_FLAGS = (
    "--tensor-parallel-size", "--pipeline-parallel-size", "--data-parallel-size", "--enable-expert-parallel",
    "--decode-context-parallel-size", "--prefill-context-parallel-size", "--dcp-kv-cache-interleave-size",
    "--cp-kv-cache-interleave-size", "--block-size", "--mamba-block-size", "--prefix-match-unit",
    "--enable-mamba-shared-prefix-checkpoint", "--enable-extensible-kv-cache", "--num-gpu-blocks-override",
    "--disable-hybrid-kv-cache-manager", "--enable-prefix-caching", "--use-replayssm", "--replayssm-buffer-len",
    "--kv-transfer-config", "--kv-offloading-size", "--kv-offloading-backend", "--kv-sharing-fast-prefill",
    # the conv-state dtype sets the GDP row bytes the restore unit and host_row_bytes were sized on
    # L5; --mamba-ssm-cache-dtype is pinned to FP32 by the lane's own rule)
    "--mamba-cache-dtype",
)
# vLLM's weight-offload flags put model weights in host RAM, which host_ram_need_gib does not count.
# With the cache on they are refused in every spelling (the same matcher as the locked flags); the
# qualification run serves without them.
KV_TIER_HOST_RAM_FLAGS = (
    "--cpu-offload-gb", "--cpu-offload-params", "--offload-backend", "--offload-group-size",
    "--offload-num-in-group", "--offload-prefetch-step", "--offload-params",
)
# vLLM's short spellings of geometry flags (the launcher's SHORT_FLAGS leaves -dcp / -pcp out).
KV_TIER_SHORT = {"-tp": "--tensor-parallel-size", "-pp": "--pipeline-parallel-size", "-dp": "--data-parallel-size",
                 "-dcp": "--decode-context-parallel-size", "-pcp": "--prefill-context-parallel-size",
                 "-ep": "--enable-expert-parallel"}
# The speculative-config keys that move the drafter's KV layout: absent (the engine defaults them to the target's) or
# the target's own value.
KV_TIER_DRAFT_KEYS = {"draft_decode_context_parallel_size": int(KV_TIER_DCP), "draft_tensor_parallel_size": KV_TIER_TP}
# Host RAM one server needs with the cache on (the launcher's RAM gate; the engine checks only its own arenas, before
# load: kv_host_tier.check_knob_fits). Each term is counted once:
#   * the cache's arenas: GiB per rank x TP x PP ranks (mlocked);
#   * the host embedding shards (pinned, cudaHostAlloc; VLLM_HOST_EMBED_TABLE is on when unset for this lane): every
#     PP stage holds one TP-sharded copy of the 262,144 x 3,072 BF16 table (stage 0 the target's, the last stage the
#     copy the MTP drafter shares; test_nemochonk_host_embed.py), so PP x 1.5 GiB per server whatever the TP;
#   * the engine processes (workers + API server, with vLLM's other pinned buffers and the driver's copy staging):
#     measured with the cache off, see ENGINE_PROCS_GIB. That footprint holds the embedding shards, so it replaces the
#     embedding term instead of adding to it. None = not measured: the gate is then a floor and says so.
VOCAB, HIDDEN = 262144, 3072
HOST_EMBED_GIB_PER_STAGE = VOCAB * HIDDEN * 2 / 2**30
# The resident footprint of a real NemoChonk boot of the row with the cache OFF (workers + API server), so it holds the
# embedding shards but not the arenas. Never a margin. Measured on 4 x RTX 3090 on 2026-12-20 as the summed PSS of the
# 7 server processes after the test load: 18.51 GiB, and 17.59 GiB in a second, shorter boot. With 8 GiB per rank the
# same sum was 46.8 to 46.9 GiB, so the gate's 50.5 GiB covers it. A kv_ram_cache status other than "untested" requires
# this figure (validate_registry).
ENGINE_PROCS_GIB: float | None = 18.5


def _adaptive_inert_text(max_num_seqs):
    """ADAPTIVE_MTP=1 at SEQS <= 2 can never select K=2 (a step batch is at most SEQS requests), so the schedule is
    fixed K=3 plus 4 extra capture sizes and a second draft-graph set: refused, never silently a no-op."""
    return (f"ADAPTIVE_MTP=1 does nothing at SEQS={max_num_seqs}: K drops to {ADAPTIVE_LOW_K} only at step batch >= "
            f"{ADAPTIVE_HIGH_K_MAX_BATCH + 1}, which needs SEQS >= {ADAPTIVE_HIGH_K_MAX_BATCH + 1}. Use ADAPTIVE_MTP=0 "
            f"(fixed K={SPEC_K}) or raise SEQS")


def _adaptive_pp_text(pp):
    return (f"ADAPTIVE_MTP=1 is refused with more than {ADAPTIVE_MTP_MAX_PP} pipeline stages (PP{pp}): it is not tested "
            f"there. Use ADAPTIVE_MTP=0 (the default, fixed K={SPEC_K})")


def adaptive_mtp_schedule(max_num_seqs):
    """Approved NemoChonk adaptive MTP schedule: K=3 for B_step <= 2, K=2 for B_step >= 3."""
    n = int(max_num_seqs)
    return [[1, ADAPTIVE_HIGH_K_MAX_BATCH, SPEC_K],
            [ADAPTIVE_HIGH_K_MAX_BATCH + 1, max(n, ADAPTIVE_HIGH_K_MAX_BATCH + 1), ADAPTIVE_LOW_K]]


def adaptive_decode_request_sizes(max_num_seqs, pipeline_parallel_size=1):
    """Exact decode request counts covered under ADAPTIVE_MTP=1 (mirrors adaptive_mtp.py). Under PP only 1..ceil(n/2)
    (a microbatch) and n itself (a ramp-up step) are reachable: fewer graphs on the 14 MiB-headroom stage."""
    n = int(max_num_seqs)
    reqs = set(range(1, min(n, 8) + 1))
    reqs.update(m for m in (10, 12, 14, 16) if m <= n)
    if int(pipeline_parallel_size) > 1:
        cap = -(-n // 2)
        reqs = {m for m in reqs if m <= cap}
    reqs.add(n)
    return sorted(reqs)


def adaptive_capture_sizes(max_num_seqs, base_sizes, pipeline_parallel_size=1):
    """CUDA-graph token capture sizes covering both K=3 (q=4, n<=2) and K=2 (q=3, n<=max_num_seqs)."""
    reqs = adaptive_decode_request_sizes(max_num_seqs, pipeline_parallel_size)
    sizes = set(base_sizes)
    sizes.update(r * (SPEC_K + 1) for r in reqs if r <= ADAPTIVE_HIGH_K_MAX_BATCH)
    sizes.update(r * (ADAPTIVE_LOW_K + 1) for r in reqs)
    return sorted(sizes)


def adaptive_mtp_schedule_refusal(schedule, max_num_seqs=None):
    """Refusal text when ``schedule`` is not None and not the exact approved NemoChonk adaptive K=3/2 schedule."""
    if schedule is None:
        return None
    if not isinstance(schedule, (list, tuple)) or len(schedule) != 2:
        return (f"num_speculative_tokens_per_batch_size must be a 2-range schedule "
                f"[[1, {ADAPTIVE_HIGH_K_MAX_BATCH}, {SPEC_K}], "
                f"[{ADAPTIVE_HIGH_K_MAX_BATCH + 1}, <max_num_seqs>, {ADAPTIVE_LOW_K}]], got {schedule!r}")
    parsed = []
    for entry in schedule:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3 or not all(type(v) is int for v in entry):
            return f"each adaptive MTP schedule entry must be 3 ints (start, end, k), got {entry!r}"
        parsed.append((entry[0], entry[1], entry[2]))
    want_first = (1, ADAPTIVE_HIGH_K_MAX_BATCH, SPEC_K)
    if parsed[0] != want_first:
        return (f"first adaptive MTP range must be {list(want_first)} "
                f"(K={SPEC_K} for step batch <= {ADAPTIVE_HIGH_K_MAX_BATCH}), got {list(parsed[0])}")
    sec_start, sec_end, sec_k = parsed[1]
    min_end = max(max_num_seqs, ADAPTIVE_HIGH_K_MAX_BATCH + 1) if type(max_num_seqs) is int else (
        ADAPTIVE_HIGH_K_MAX_BATCH + 1)
    if sec_start != ADAPTIVE_HIGH_K_MAX_BATCH + 1 or sec_k != ADAPTIVE_LOW_K or not min_end <= sec_end <= SWARM_SEATS_CAP:
        return (f"second adaptive MTP range must be [{ADAPTIVE_HIGH_K_MAX_BATCH + 1}, end, {ADAPTIVE_LOW_K}] "
                f"with {min_end} <= end <= {SWARM_SEATS_CAP}, got {list(parsed[1])}")
    return None


def kv_tier_spec_refusal(spec, max_num_seqs=None):
    """KV-tier speculative-config gate (companion of _validate_kv_ram_cache): allows fixed MTP K=3 or the exact
    approved adaptive K=3/2 schedule, and refuses every other K, method, vocab, KV dtype or schedule."""
    if not isinstance(spec, dict) or not spec:
        return f"empty speculative config is refused: the cache is qualified with MTP K={SPEC_K} (or adaptive K={SPEC_K}/{ADAPTIVE_LOW_K})"
    if spec.get("method") != "mtp" or type(spec.get("num_speculative_tokens")) is not int or spec.get("num_speculative_tokens") != SPEC_K:
        return (f"the final speculative method={spec.get('method')!r} num_speculative_tokens="
                f"{spec.get('num_speculative_tokens')!r} is refused: the cache is qualified with MTP K={SPEC_K} "
                f"(or adaptive K={SPEC_K}/{ADAPTIVE_LOW_K}) only")
    if spec.get("use_heterogeneous_vocab", False) or spec.get("draft_vocab_size") is not None:
        return "reduced draft vocabulary is refused: MTP keeps the full vocabulary"
    if spec.get("kv_cache_dtype") not in (None, KV_DTYPE):
        return f"speculative kv_cache_dtype={spec.get('kv_cache_dtype')!r} is refused: the drafter keeps FP8 KV ({KV_DTYPE})"
    return adaptive_mtp_schedule_refusal(spec.get("num_speculative_tokens_per_batch_size"), max_num_seqs=max_num_seqs)


def validate_registry(reg):
    errors = []
    launch = reg.get("launch", {})
    if launch.get("max_model_len") != SERVED_CONTEXT[PP2TP2_ROW]:
        errors.append(f"NemoChonk lane max_model_len must be {SERVED_CONTEXT[PP2TP2_ROW]} (the default row's)")
    for p in reg["profiles"]:
        pid, s, lay, cap = p["id"], p.get("serve", {}), p.get("layout", {}), p["capacity"]
        if not G.is_core(pid):  # the GPU-class rows (replay pins) have their own rule set
            errors.extend(G.validate_extra_row(p, reg))
            continue
        if pid not in ROWS:
            errors.append(f"{pid}: unknown NemoChonk row (expected {', '.join(ROWS)})")
            continue
        want_tp, want_pp = (4, 1) if pid == TP4_ROW else (2, 2)
        if (lay.get("tp"), lay.get("pp")) != (want_tp, want_pp) or bool(lay.get("ep")) != (want_pp > 1):
            errors.append(f"{pid}: layout must be TP{want_tp} x PP{want_pp}" + (" + EP" if want_pp > 1 else " with EP off"))
        if (s.get("tensor_parallel"), s.get("pipeline_parallel")) != (want_tp, want_pp) or p["match"].get("cards") != 4:
            errors.append(f"{pid}: serve tensor/pipeline parallel must match the layout on 4 cards")
        if (pid == PP2TP2_ROW) != bool(p.get("auto_select")) or (pid == TP4_ROW) != bool(p.get("named_only")):
            errors.append(f"{pid}: {PP2TP2_ROW} is the lane's default (auto_select) and {TP4_ROW} is the named-only secondary")
        want = "tested" if pid == PP2TP2_ROW else "untested"  # the default row passed its checks on 4 x RTX 3090
        if p.get("status") != want:
            errors.append(f"{pid}: status must be {want}")
        if want == "tested" and not p["match"].get("tested_gpu_names"):
            errors.append(f"{pid}: a tested row names its GPU (match.tested_gpu_names)")
        if s.get("kv_cache_dtype") != KV_DTYPE or _INT8_KV.search(str(s.get("kv_cache_dtype"))):
            errors.append(f"{pid}: KV must be {KV_DTYPE} (FP8 on every attention layer; never INT8)")
        if s.get("mamba_ssm_dtype") != STATE_DTYPE:
            errors.append(f"{pid}: the recurrent state must be {STATE_DTYPE}")
        if s.get("trunk") != "bf16":
            errors.append(f"{pid}: the trunk must be bf16 (no online quantisation)")
        if s.get("recoverssm") is not True:
            errors.append(f"{pid}: RecoverSSM must be on (--use-replayssm with MTP)")
        if s.get("spec_k") != SPEC_K or s.get("max_model_len") != SERVED_CONTEXT[pid] or s.get("vision") is not True:
            errors.append(f"{pid}: expected MTP K={SPEC_K}, context {SERVED_CONTEXT[pid]} and the vision tower on")
        seqs = s.get("max_num_seqs")
        if type(seqs) is not int or not 1 <= seqs <= SEATS_CAP:
            errors.append(f"{pid}: max_num_seqs must be 1..{SEATS_CAP}")
        status, provisional = s.get("kv_pin_status"), (s.get("provisional") or [])
        if status == PIN_MEASURED and pid == PP2TP2_ROW:
            if s.get("kv_cache_memory") != MEASURED_PIN or "kv_cache_memory" in provisional:
                errors.append(f"{pid}: a measured pin is exactly kv_cache_memory {MEASURED_PIN} and leaves provisional")
        elif status != PIN_TO_MEASURE or "kv_cache_memory" not in provisional:
            errors.append(f"{pid}: the KV pin is a placeholder: kv_pin_status {PIN_TO_MEASURE} and kv_cache_memory in provisional"
                          + (f" ({PIN_MEASURED} is for {PP2TP2_ROW} only)" if status == PIN_MEASURED else ""))
        if type(s.get("kv_cache_memory")) is not int or s["kv_cache_memory"] <= 0:
            errors.append(f"{pid}: kv_cache_memory must be a positive integer placeholder")
        if (cap.get("estimate") is not True or cap.get("engine_truth_pending") is not True
                or any(cap.get(k) != 0 for k in ("pool_tokens", "fit_131k", "fit_262k", *(("fit_1m",) if pid == PP2TP2_ROW else ())))):
            errors.append(f"{pid}: do not publish an unmeasured pool as engine truth (estimate, engine_truth_pending, zeros)")
        errors += _validate_kv_ram_cache_block(pid, s)
    return errors


def _validate_kv_ram_cache_block(pid, s):
    """The KV RAM cache block: only on the DCP2 row, RAM level, no default size,
    and its figures internally consistent (the restore unit per partition, the floor on the larger one)."""
    kv, errors = s.get("kv_ram_cache"), []
    gate = s.get("kv_tier_seqs")
    if gate is not None and pid != KV_TIER_ROW:
        errors.append(f"{pid}: a swarm cap (kv_tier_seqs) is on {KV_TIER_ROW} only")
    elif isinstance(gate, dict) and not (type(gate.get("max_num_seqs")) is int and gate["max_num_seqs"] <= SWARM_SEATS_CAP):
        errors.append(f"{pid}: kv_tier_seqs.max_num_seqs is at most {SWARM_SEATS_CAP}")
    if pid != KV_TIER_ROW:
        if kv is not None:
            errors.append(f"{pid}: the KV RAM cache is qualified on {KV_TIER_ROW} only")
        return errors
    if not isinstance(kv, dict):
        return errors + [f"{pid}: serve.kv_ram_cache (restore unit and row figures) is required"]
    if kv.get("status") != "untested" and ENGINE_PROCS_GIB is None:
        errors.append(f"{pid}: kv_ram_cache cannot leave untested before ENGINE_PROCS_GIB is measured (a cache-OFF "
                      "boot's resident footprint; the RAM gate is a floor until then)")
    if kv.get("status") != "experimental" or kv.get("levels") != "ram" or kv.get("dcp") != int(KV_TIER_DCP):
        errors.append(f"{pid}: kv_ram_cache stays experimental, RAM level only, DCP {KV_TIER_DCP}")
    if kv.get("qualify_gib_per_server") != KV_TIER_QUALIFY_GIB_PER_SERVER or any(
            k in kv for k in ("default_gib", "default_gib_per_rank", "min_gib_per_rank")):
        errors.append(f"{pid}: kv_ram_cache qualifies at {KV_TIER_QUALIFY_GIB_PER_SERVER}g per server and has no default size")
    page, per_row = kv.get("page_tokens"), kv.get("tokens_per_row")
    if type(page) is not int or page <= 0 or per_row != page * int(KV_TIER_DCP):
        return errors + [f"{pid}: kv_ram_cache tokens_per_row must be page_tokens x DCP {KV_TIER_DCP}"]
    parts = kv.get("partitions") or {}
    if sorted(parts) != sorted(TIER_PARTITIONS):
        return errors + [f"{pid}: kv_ram_cache partitions must be {', '.join(TIER_PARTITIONS)}"]
    for name, part in parts.items():
        rows, row_bytes, groups = part.get("restore_unit_rows"), part.get("host_row_bytes"), part.get("gdp_groups")
        if not all(type(x) is int and x > 0 for x in (rows, row_bytes, groups)):
            errors.append(f"{pid}: kv_ram_cache partition {name} needs positive gdp_groups, restore_unit_rows, host_row_bytes")
            continue
        if rows != -(-262144 // per_row) + groups:
            errors.append(f"{pid}: partition {name}: restore_unit_rows must be ceil(262144 / {per_row}) + {groups} GDP rows")
        if part.get("tokens_per_gib_per_rank") != (1 << 30) // row_bytes * per_row:
            errors.append(f"{pid}: partition {name}: tokens_per_gib_per_rank must be whole rows per GiB x {per_row}")
    if not errors and (kv.get("restore_unit_rows"), kv.get("host_row_bytes")) != (
            max(p["restore_unit_rows"] for p in parts.values()), max(p["host_row_bytes"] for p in parts.values())):
        errors.append(f"{pid}: kv_ram_cache restore_unit_rows / host_row_bytes must be the largest partition's (the floor)")
    return errors


def tier_refusal(why: str) -> str:
    """The text of every NemoChonk KV RAM cache refusal: what is refused, where it works, and the two ways out."""
    return (f"NemoChonk KV RAM cache (merlin serve --kv-ram-cache, or MERLIN_KV_HOST_TIER_GIB): {why}. It works "
            f"on {KV_TIER_ROW} with DCP=2 only: RAM only, opt-in, checked at "
            f"{KV_TIER_QUALIFY_GIB_PER_SERVER}g per server. Turn the cache off (--kv-ram-cache 0, or "
            "MERLIN_KV_HOST_TIER_GIB=0) or serve that geometry")


def host_ram_need_gib(p: dict, tier_gib: int) -> float:
    """Resident host RAM one server of row ``p`` needs with ``tier_gib`` GiB per rank of KV RAM cache: the arenas plus
    the pinned host embedding shards, or the measured engine footprint once there is one (see ENGINE_PROCS_GIB)."""
    lay = p["layout"]
    ranks = int(lay["tp"]) * int(lay["pp"])
    base = ENGINE_PROCS_GIB if ENGINE_PROCS_GIB is not None else int(lay["pp"]) * HOST_EMBED_GIB_PER_STAGE
    return base + max(0, int(tier_gib)) * ranks


def host_ram_text(p: dict, tier_gib: int) -> str:
    """What host_ram_need_gib counts, for the RAM messages."""
    lay = p["layout"]
    ranks = int(lay["tp"]) * int(lay["pp"])
    tier = f"a KV RAM cache of {tier_gib} GiB x {ranks} ranks = {tier_gib * ranks} GiB"
    if ENGINE_PROCS_GIB is not None:
        return f"{tier} + the measured engine footprint {ENGINE_PROCS_GIB:g} GiB"
    return (f"{tier} + {int(lay['pp']) * HOST_EMBED_GIB_PER_STAGE:g} GiB of pinned host embedding shards; "
            f"{RAM_GATE_PARTIAL}")


# While ENGINE_PROCS_GIB is None the RAM gate is a floor, never a "fits" guarantee: every RAM message
# says so in these words.
RAM_GATE_PARTIAL = ("counts the cache arenas + embed shards only; the engine's own memory is not yet measured "
                    "(TO-MEASURE)")


def ram_gate_is_partial() -> bool:
    """True while ENGINE_PROCS_GIB is unmeasured: a passing RAM gate is a WARN (a floor), not an INFO fit."""
    return ENGINE_PROCS_GIB is None


def _locked_flag(arg: str) -> str | None:
    """The KV_TIER_LOCKED_FLAGS name an extra argument sets, in any spelling argparse accepts; None for others."""
    flag = arg.split("=", 1)[0]
    if flag in KV_TIER_SHORT:
        return KV_TIER_SHORT[flag]
    if not flag.startswith("--") or len(flag) <= 2:
        return None
    head = flag.split(".", 1)[0].replace("_", "-")
    if head.startswith("--no-"):
        head = "--" + head[5:]
    for name in KV_TIER_LOCKED_FLAGS + KV_TIER_HOST_RAM_FLAGS:
        if name.startswith(head) and len(head) > 2:  # the full name, or a prefix argparse would expand to it
            return name
    if len(head) > 2 and "--speculative-config".startswith(head) and head != "--speculative-config":
        return "--speculative-config"  # an abbreviation the launcher cannot merge and check: it would replace the JSON
    return None


def _kv_ram_cache(L, p, original, env, notes, *, dcp, draft, pool_only, dcp_comm=""):
    """Resolve the KV RAM cache for this boot. Every tier knob the caller exported is dropped first and only checked
    ones are put back, so a raw MERLIN_KV_HOST_TIER_GIB (or a gate, fault or census knob) never reaches the engine
    unchecked. Returns the GiB per rank (0 = off)."""
    for name in [k for k in env if k.startswith(KV_TIER_PREFIX)]:
        env.pop(name)
    raw = (original.get(L.FN_KV_HOST_TIER) or "").strip()
    tier = L._whole_knob(L.FN_KV_HOST_TIER, raw, raw.isascii() and raw.isdigit() and len(raw) < 6,
                         "a whole number of GiB per rank (0 = off)")
    if tier:
        if p["id"] != KV_TIER_ROW:
            raise L.ConfigRefusal(tier_refusal(f"{p['id']} is refused: the cache runs on {KV_TIER_ROW} only"))
        if not draft:
            raise L.ConfigRefusal(tier_refusal("SPEC=none is refused: without MTP RecoverSSM is off, a recurrent-state "
                                               "path the cache is not qualified on; use SPEC=mtp (the default)"))
        if pool_only == "1":
            raise L.ConfigRefusal(tier_refusal("POOL_ONLY=1 is refused: an unpinned boot runs the extensible KV cache, "
                                               "which no KV RAM cache run has covered; pass the measured pin as "
                                               "KV_BYTES=<bytes>"))
        if dcp != KV_TIER_DCP:
            raise L.ConfigRefusal(tier_refusal(f"DCP={dcp} is refused: the cache works with DCP=2 only; "
                                               "set DCP=2"))
        if dcp_comm == "a2a2":
            raise L.ConfigRefusal(tier_refusal("DCP_COMM=a2a2 is refused: the cache is qualified with DCP_COMM=ipc and "
                                               "DCP_SELECT=fused (the ship config) only; unset DCP_COMM or set "
                                               "DCP_COMM=ipc"))
        L._restore_unit_gate(MODEL, p, tier)
        env[L.FN_KV_HOST_TIER] = str(tier)
        ranks = KV_TIER_TP * KV_TIER_PP
        qualify = KV_TIER_QUALIFY_GIB_PER_SERVER // ranks
        notes.append(f"NemoChonk KV RAM cache: {tier} GiB per rank x {ranks} ranks = {tier * ranks}g per server, RAM "
                     f"only, DCP=2; experimental, tested at {KV_TIER_QUALIFY_GIB_PER_SERVER}g per server "
                     f"({qualify} GiB per rank)")
        if ram_gate_is_partial():  # a passing RAM gate is not a fit
            notes.append(f"note: the NemoChonk host-RAM gate {RAM_GATE_PARTIAL}; passing it does not prove the server "
                         "fits this host")
        if tier != qualify:
            notes.append(f"note: the NemoChonk KV RAM cache was tested at {KV_TIER_QUALIFY_GIB_PER_SERVER}g per "
                         f"server ({qualify} GiB per rank); {tier * ranks}g is outside it")
    # Debug fault injection, the same rule as Flash-Next: a plain non-negative integer, nonzero needs the
    # cache on, loud when active.
    for name in L.FN_KV_HOST_TIER_FAULTS:
        n = (original.get(name) or "").strip()
        quota = L._whole_knob(name, n, n.isascii() and n.isdigit(),
                              "a non-negative whole number of transfers per rank (0 = off)")
        if quota:
            if not tier:
                raise L.ConfigRefusal(f"{name}={n} needs the host-RAM KV tier on ({L.FN_KV_HOST_TIER} > 0); it is a "
                                      "debug knob for the tier's failed-transfer path")
            env[name] = str(quota)
            notes.append(f"WARNING: DEBUG FAULT INJECTION ACTIVE: {name}={quota}: host-tier transfers on each rank "
                         "will FAIL. Fault-injection testing only; never serve with it set.")
    _kv_tier_fault_filters(L, original, env, notes, tier)
    L._kv_tier_gates(original, env)
    census = L._kv_tier_census(original, env)
    if census:
        notes.append(census)
    return tier


def _kv_tier_fault_filters(L, original, env, notes, tier):
    """Debug one-rank faults: a rank filter for FAIL_LOADS and a restore delay with its own rank filter. The
    ranks are the global worker ranks 0-3 of the four-card row. Cache on only, the same rule as the fault quotas;
    blank or 0 = off and not exported; the engine checks the same rules again."""
    ranks_total = KV_TIER_TP * KV_TIER_PP

    def ranks_of(name, needs_name, needs_on):
        raw = (original.get(name) or "").strip()
        if not raw:
            return None
        parts = raw.split(",")
        if not all(x.isascii() and x.isdigit() and int(x) < ranks_total for x in parts):
            raise L.ConfigRefusal(f"{name}={raw!r} must be a comma-separated list of global worker ranks, 0 to "
                                  f"{ranks_total - 1} (for example 2 or 0,2)")
        if not tier:
            raise L.ConfigRefusal(f"{name}={raw} needs the host-RAM KV tier on ({L.FN_KV_HOST_TIER} > 0); it is a "
                                  "debug knob for the tier's failed-transfer path")
        if not needs_on:
            raise L.ConfigRefusal(f"{name}={raw} needs {needs_name} set (it narrows that debug knob)")
        return ",".join(str(r) for r in sorted({int(x) for x in parts}))

    loads_on = bool((env.get(KV_FAIL_LOADS) or "0").strip("0"))
    raw_delay = (original.get(KV_LOAD_DELAY_MS) or "").strip()
    delay = L._whole_knob(KV_LOAD_DELAY_MS, raw_delay, raw_delay.isascii() and raw_delay.isdigit() and
                          len(raw_delay) < 7, "a whole number of milliseconds (0 = off)")
    if delay:
        if not tier:
            raise L.ConfigRefusal(f"{KV_LOAD_DELAY_MS}={raw_delay} needs the host-RAM KV tier on "
                                  f"({L.FN_KV_HOST_TIER} > 0); it is a debug knob for the restore path")
        if delay > 600000:
            raise L.ConfigRefusal(f"{KV_LOAD_DELAY_MS}={delay} must be at most 600000")
        env[KV_LOAD_DELAY_MS] = str(delay)
    loads_ranks = ranks_of(KV_FAIL_LOADS_RANKS, KV_FAIL_LOADS, loads_on)
    delay_ranks = ranks_of(KV_LOAD_DELAY_RANKS, KV_LOAD_DELAY_MS, bool(delay))
    if loads_ranks:
        env[KV_FAIL_LOADS_RANKS] = loads_ranks
        notes.append(f"WARNING: DEBUG FAULT INJECTION: {KV_FAIL_LOADS} applies only to global worker rank(s) "
                     f"{loads_ranks}; the other ranks are untouched. Fault-injection testing only.")
    if delay:
        if delay_ranks:
            env[KV_LOAD_DELAY_RANKS] = delay_ranks
        notes.append(f"WARNING: DEBUG FAULT INJECTION ACTIVE: {KV_LOAD_DELAY_MS}={delay}: restore transfers on "
                     f"{'global worker rank(s) ' + delay_ranks if delay_ranks else 'every rank'} sleep {delay} ms "
                     "after their first chunk is submitted. Fault-injection testing only; never serve with it set.")


def _validate_kv_ram_cache(L, plan, flags):
    """The KV RAM cache on the final merged configuration (extra arguments and speculative overrides included): an
    override that moves the geometry the cache is qualified on is refused, whatever spelling carried it."""
    if not (plan.env.get(L.FN_KV_HOST_TIER) or "0").strip("0"):
        return
    for arg in plan.extra:
        name = _locked_flag(arg)
        if name in KV_TIER_HOST_RAM_FLAGS:
            raise L.ConfigRefusal(tier_refusal(
                f"the extra argument {arg!r} ({name}) is refused with the cache on: weight offload puts model "
                "weights in host RAM, which the RAM gate does not count"))
        if name:
            raise L.ConfigRefusal(tier_refusal(
                f"the extra argument {arg!r} ({name}) is refused with the cache on: it sets the KV geometry or "
                "connector the cache is qualified on; use the launcher's knobs (DCP, PP_PARTITION, KV_BYTES)"))
    want = {"--tensor-parallel-size": str(KV_TIER_TP), "--pipeline-parallel-size": str(KV_TIER_PP),
            "--enable-expert-parallel": "on", "--decode-context-parallel-size": KV_TIER_DCP,
            "--cp-kv-cache-interleave-size": str(DCP_INTERLEAVE), "--use-replayssm": "on"}
    for flag, value in want.items():
        if flags.get(flag) != value:
            raise L.ConfigRefusal(tier_refusal(f"the final {flag} is {flags.get(flag)!r}, not {value!r}"))
    if flags.get("--enable-prefix-caching") == "off":
        raise L.ConfigRefusal(tier_refusal("--no-enable-prefix-caching is refused: the cache restores prefix-cache "
                                           "blocks"))
    if "--kv-cache-memory-bytes" not in flags or flags.get("--enable-extensible-kv-cache") == "on":
        raise L.ConfigRefusal(tier_refusal("an unpinned pool (extensible KV cache) is refused; pass KV_BYTES=<bytes>"))
    for flag in KV_TIER_HOST_RAM_FLAGS:  # never counted by the RAM gate
        if flag in flags:
            raise L.ConfigRefusal(tier_refusal(f"{flag} (weight offload to host RAM) is refused with the cache on"))
    for flag in ("--kv-transfer-config", "--kv-offloading-size", "--kv-offloading-backend",
                 "--dcp-kv-cache-interleave-size", "--prefill-context-parallel-size", "--data-parallel-size"):
        if flag in flags:
            raise L.ConfigRefusal(tier_refusal(f"{flag} is refused with the cache on"))
    spec = json.loads(flags.get("--speculative-config", "{}"))
    # The drafter the cache takes: MTP at K=SPEC_K, or ADAPTIVE_MTP=1's schedule (GitHub #72, brandon-nuttall). The launcher's
    # merge and the lane's MTP rule refuse other values first today; the cache keeps its own check, so it holds if either changes.
    why = kv_tier_spec_refusal(spec, _int_or_one(flags.get("--max-num-seqs")))
    if why:
        raise L.ConfigRefusal(tier_refusal(why))
    for key, value in KV_TIER_DRAFT_KEYS.items():
        if spec.get(key) is not None and spec.get(key) != value:
            raise L.ConfigRefusal(tier_refusal(
                f"speculative {key}={spec.get(key)!r} is refused: the drafter's KV must follow the target's layout "
                f"({value}, or the key left out)"))
    partition = (plan.env.get("VLLM_PP_LAYER_PARTITION") or PP_PARTITIONS[0]).replace(" ", "")
    if partition not in TIER_PARTITIONS:
        raise L.ConfigRefusal(tier_refusal(f"VLLM_PP_LAYER_PARTITION={partition} is refused"))


def _refuse_extra_flags(L, flags):
    """The rule flags in the merged argv: shared by build (no extras yet) and validate_plan (the final argv)."""
    kv = flags.get("--kv-cache-dtype")
    if kv != KV_DTYPE:
        why = " INT8 KV is not an option on this lane;" if kv and _INT8_KV.search(kv) else ""
        raise L.ConfigRefusal(f"NemoChonk serves FP8 KV (--kv-cache-dtype {KV_DTYPE}), got {kv!r};{why} "
                              "the KV cache is never the quality lever")
    quant = flags.get("--quantization")
    if quant is not None and _LOWER_BIT.search(quant):
        raise L.ConfigRefusal(f"NemoChonk keeps the BF16 trunk: --quantization {quant} is refused "
                              "(no online INT8 / W8A16 quantisation of the trunk or lm_head)")
    if flags.get("--dtype") != "bfloat16":
        raise L.ConfigRefusal("NemoChonk requires --dtype bfloat16")
    if flags.get("--mamba-ssm-cache-dtype") != STATE_DTYPE:
        raise L.ConfigRefusal(f"NemoChonk requires --mamba-ssm-cache-dtype {STATE_DTYPE} (FP32 recurrent state)")


def _measured_pin_departures(dcp, partition, vision, seqs, chunk, images, s, dcp_default=DCP_DEFAULT,
                             partition_default=PP_PARTITION_DEFAULT, w8a16=False, swarm_seqs=None):
    """The knobs that take the pool off the measured layout (an empty list on the default layout)."""
    out = []
    if dcp != dcp_default:
        out.append(f"DCP={dcp}")
    if partition != partition_default:
        out.append(f"PP_PARTITION={partition}")
    if vision != "1":
        out.append(f"VISION={vision}")
    if int(seqs) > (swarm_seqs or s["max_num_seqs"]):
        out.append(f"SEQS={seqs}")
    if int(chunk) > G.chunk_limit(s, w8a16):
        why = G.chunk_problem(s, int(chunk), w8a16)
        out.append(f"CHUNK={chunk}" + (f" ({why})" if why else ""))
    if int(images) > s["max_images_per_prompt"]:
        out.append(f"IMAGES={images}")
    return out


def _lever_word(L, row, original, name, bundle=None, engine_name=None):
    """A lever's 0/1 setting and whether the caller said it: its own word, then the engine's name for it, then its bundle
    word, then the row's default-on table (ROW_DEFAULT_LEVERS), then off."""
    for word in (name, engine_name, bundle):
        if word and (original.get(word) or "").strip():
            return _opt_binary_knob(L, original, word), True
    defaults = ROW_DEFAULT_LEVERS.get(row) or G.default_levers(row)  # the measured row's table, then the GPU-class rows' rule
    on = any(w in defaults for w in (name, bundle) if w)
    return ("1" if on else "0"), False


def _swarm_adaptive(L, p, original):
    """Whether --swarm turns ADAPTIVE_MTP on for this start: not beside a word that contradicts it, nor with two seats or fewer."""
    if p["id"] not in SWARM_ADAPTIVE_ROWS or not L.swarm_requested(original):
        return False
    said = lambda name: (original.get(name) or "").strip()  # noqa: E731
    seats = said("SEQS")
    return (said("MIXED_DECODE_WIDTHS") != "0" and said("IDX_DECODE") != "flat" and said("LEVER1") != "0"
            and not (seats.isdigit() and int(seats) <= ADAPTIVE_HIGH_K_MAX_BATCH))


def _row_default_env(L, row, original, env, notes):
    """ROW_DEFAULT_ENV and the engine switches among the row's levers on this start. A caller's 0 or 1 wins."""
    for name in (*ROW_DEFAULT_ENV.get(row, ()), *(n for n in ROW_DEFAULT_LEVERS.get(row, ()) if n.endswith("_GEMM"))):
        value = _opt_binary_knob(L, original, name, "1")
        if value == "0":
            notes.append(f"note: {name}=0 from your environment overrides the {row} row's {name}=1")
        env[name] = value


def _opt_binary_knob(L, original, name, default="0"):
    raw = (original.get(name) or "").strip()
    if raw == "":
        return default
    if raw not in ("0", "1"):
        raise L.ConfigRefusal(f"{name} must be 0 or 1 (got {raw!r})")
    return raw


def _kernel_pins(L, row, original, env, notes, repo):
    """KERNEL_PINS / PORTABLE_KEY. A missing file or one recorded for another profile leaves the pins off, said in the
    notes; the engine checks GPU, torch, CUDA, Triton and engine version itself."""
    if _opt_binary_knob(L, original, "PORTABLE_KEY") == "1":
        env[PORTABLE_KEY_ENV] = "1"
        notes.append(f"note: PORTABLE_KEY=1: the compile cache is keyed on code content, not on the folder ({PORTABLE_KEY_ENV}=1)")
    shipped = repo / "vllm" / "merlin" / "data" / f"kernel_pins_{row}.json"
    # on by default where the release ships a file for the row; KERNEL_PINS=0 tunes on this machine
    if _opt_binary_knob(L, original, "KERNEL_PINS", "1" if shipped.is_file() else "0") != "1":
        return
    path = (original.get("KERNEL_PINS_FILE") or "").strip() or shipped.as_posix()
    try:
        with open(path, encoding="utf-8") as f:
            pins = json.load(f)
        profile = pins.get("profile") if isinstance(pins, dict) else None
    except (OSError, ValueError) as e:
        notes.append(f"note: KERNEL_PINS=1 has no usable tuning file ({path}: {type(e).__name__}): kernels are tuned on this machine")
        return
    if profile != row:
        notes.append(f"note: KERNEL_PINS=1: {path} was recorded for {profile}, not {row}: kernels are tuned on this machine")
        return
    env[KERNEL_PINS_ENV], env[KERNEL_PINS_FILE_ENV] = "1", path
    notes.append(f"note: KERNEL_PINS=1: kernels start from the recorded tuning in {path} ({KERNEL_PINS_ENV}=1)")


def build(L, reg, p, checkpoint, ckpt, env, extra, repo):
    original = dict(env)
    s, lane, lay = p["serve"], reg["launch"], p["layout"]
    notes = [TESTED_NOTICE]
    tp, pp = lay["tp"], lay["pp"]
    for key in ("DRAFT_VOCAB", "REDUCED_DRAFT_VOCAB"):
        if original.get(key):
            raise L.ConfigRefusal("NemoChonk's MTP head uses the full vocabulary: no reduced draft vocab")
    spec_word = (env.get("SPEC") or "mtp").strip()
    if spec_word not in ("mtp", "none"):
        raise L.ConfigRefusal("NemoChonk uses SPEC=mtp (default) or SPEC=none")
    draft = spec_word == "mtp"
    if (env.get("SPEC_K") or str(SPEC_K)) != str(SPEC_K):
        raise L.ConfigRefusal(f"NemoChonk MTP requires SPEC_K={SPEC_K}")
    adaptive_said = (original.get("ADAPTIVE_MTP") or "").strip()
    adaptive_mtp = adaptive_said or ("1" if draft and _swarm_adaptive(L, p, original) else "0")
    if adaptive_mtp not in ADAPTIVE_MTP_MODES:
        raise L.ConfigRefusal(f"ADAPTIVE_MTP must be 0 (default, fixed K={SPEC_K}) or 1 "
                              f"(adaptive K={SPEC_K}/{ADAPTIVE_LOW_K})")
    if adaptive_mtp == "1" and not draft:
        raise L.ConfigRefusal("ADAPTIVE_MTP=1 requires SPEC=mtp (MTP is off under SPEC=none)")
    if not draft:
        notes.append("note: SPEC=none: MTP and RecoverSSM are off for this boot (--use-replayssm needs MTP; a measurement "
                     "boot, not the lane's served default)")
    vision = (env.get("VISION") or "1").strip()
    if vision not in ("0", "1"):
        raise L.ConfigRefusal("VISION must be 1 (default) or 0")
    if vision == "0":
        notes.append("warning: VISION=0 leaves the image limit to the engine's default; it is for measurement boots only, "
                     "not a way to save memory")
    dcp_default = DCP_DEFAULT if (tp, pp, bool(lay.get("ep"))) in G.DCP_DEFAULT_LAYOUTS else "0"  # the engine's DCP2 layouts
    dcp = (env.get("DCP") or dcp_default).strip()
    if dcp not in DCP_SIZES:
        raise L.ConfigRefusal("DCP must be 0 (default, off) or 2 (decode context parallel inside each TP2 pair)")
    if dcp == "2" and dcp_default != "2":
        raise L.ConfigRefusal(f"DCP=2 is the switch of the TP2 x PP2 + EP, TP2 x PP4 + EP and two-card TP2 rows ({PP2TP2_ROW}); "
                              f"{p['id']} has no DCP row")
    no_p2p = p["match"]["p2p"] == "off"
    dcp_comm = (env.get("DCP_COMM") or (G.NO_P2P_DCP_COMM if no_p2p else DCP_COMM_DEFAULT)).strip()
    if no_p2p and dcp_comm not in G.NO_P2P_DCP_COMMS:
        raise L.ConfigRefusal(f"DCP_COMM={dcp_comm}: {p['id']} is a no-P2P row; DCP_COMM must be one of "
                              f"{', '.join(G.NO_P2P_DCP_COMMS)} (ipc needs CUDA peer access; default {G.NO_P2P_DCP_COMM})")
    if dcp_comm not in DCP_COMMS:
        raise L.ConfigRefusal(f"DCP_COMM must be one of {', '.join(DCP_COMMS)}")
    if dcp == "2":
        notes.append("note: DCP=2: the single KV head's tokens split over each TP2 pair")
    # --swarm and PP_DECODE_BALANCE with it: GitHub #71 (brandon-nuttall); SWARM=1 on a row without the block is refused
    # before this builder runs (launch._swarm_prepare).
    swarm = L.swarm_gate(p) if L.swarm_requested(original) else None
    pp_balance_said = env.get("PP_DECODE_BALANCE") or ""
    pp_balance_auto = not pp_balance_said and bool(swarm) and pp > 1
    pp_balance = pp_balance_said.strip() if pp_balance_said else ("1" if pp_balance_auto else "0")
    if pp_balance not in ("0", "1"):
        raise L.ConfigRefusal("PP_DECODE_BALANCE must be 0 (default, off) or 1 (balanced PP decode microbatches)")
    pp_trace = (env.get("PP_DECODE_TRACE") or "0").strip()
    if not (pp_trace.isascii() and pp_trace.isdigit() and int(pp_trace) <= PP_TRACE_MAX):
        raise L.ConfigRefusal(f"PP_DECODE_TRACE must be an integer 0..{PP_TRACE_MAX} (0 = off, N = a log line every N steps)")
    if pp == 1 and (pp_balance == "1" or int(pp_trace) > 0):
        raise L.ConfigRefusal(f"PP_DECODE_BALANCE / PP_DECODE_TRACE are the {PP2TP2_ROW} row's knobs (TP2 x PP2 + EP); "
                              f"{p['id']} has no pipeline stages")
    pool_only = (env.get("POOL_ONLY") or "0").strip()
    if pool_only not in ("0", "1"):
        raise L.ConfigRefusal("POOL_ONLY must be 0 or 1")
    kv_given = (original.get("KV_BYTES") or "").strip()
    # KV_BYTES_DERIVED=<MiB> is set beside KV_BYTES by merlin serve when preflight lowered the pin for a card that many MiB smaller
    # than the row's: that pin is the row's own pin on this card, not the caller's measured one, so the row's pin guards still apply
    # to it. The lane lowers the pin IT chose (whichever trunk and levers) by that shortfall; KV_BYTES only marks the case.
    short_mib = _derived_short_mib(original, p)
    derived = short_mib > 0
    caller_pin = bool(kv_given) and not derived
    if pool_only == "1" and caller_pin:
        raise L.ConfigRefusal("POOL_ONLY=1 omits the pin; unset KV_BYTES")
    if s.get("kv_pin_status") == PIN_TO_MEASURE and pool_only != "1" and not caller_pin:
        raise L.ConfigRefusal(
            f"{p['id']}: the KV pin is {PIN_TO_MEASURE} (pins come from box floors, never margins): pass the measured "
            "pin as KV_BYTES=<bytes>, or POOL_ONLY=1 for an engine profiling boot that records the resolved pool")
    seqs_row = L._session_cap(p, original, notes) if swarm else str(s["max_num_seqs"])
    seqs = L._int_knob(env, "SEQS", True, seqs_row, 2)
    maxlen = L._int_knob(env, "MAXLEN", True, str(s["max_model_len"]), 2)
    default_chunk = s["max_num_batched_tokens"]
    if default_chunk > G.CHUNK_BASE:  # a row that starts at 8,192 counts on the W8A16 trunk's room: without it, 4,096 unless CHUNK is said
        w8_on = _lever_word(L, p["id"], original, "W8A16_TRUNK")[0] == "1"
        fits = G.chunk_limit(s, w8_on)
        if fits < default_chunk and not (original.get("CHUNK") or "").strip():
            notes.append(f"note: this start reads prompts in chunks of {fits} tokens, not the row's {default_chunk}: W8A16_TRUNK=0 keeps larger "
                         f"weights on the cards, and {G.chunk_problem(s, default_chunk, w8_on)}")
            default_chunk = fits
    chunk = L._int_knob(env, "CHUNK", True, str(default_chunk), 2)
    lpt = L._int_knob(env, "LPT", False, str(s.get("long_prefill_token_threshold", 0)), 2)
    pin = L._int_knob(env, "KV_BYTES", True, str(s["kv_cache_memory"]), 2)
    images = L._int_knob(env, "IMAGES", True, str(s["max_images_per_prompt"]), 2)
    if not all(int(x) > 0 for x in (seqs, maxlen, chunk, pin, images)):
        raise L.ConfigRefusal("NemoChonk sizes (SEQS, MAXLEN, CHUNK, KV_BYTES, IMAGES) must be positive")
    seats_cap = SWARM_SEATS_CAP if swarm else SEATS_CAP
    if int(seqs) > seats_cap:
        raise L.ConfigRefusal(f"NemoChonk scheduler cap is {seats_cap} (SEQS={seqs})")
    if adaptive_mtp == "1" and int(seqs) <= ADAPTIVE_HIGH_K_MAX_BATCH:
        raise L.ConfigRefusal(_adaptive_inert_text(int(seqs)))
    if int(maxlen) > NATIVE_CONTEXT:
        raise L.ConfigRefusal(f"NemoChonk MAXLEN is at most the native {NATIVE_CONTEXT} (this row serves {s['max_model_len']})")
    root = repo.as_posix()
    venv = L._abs(L._knob(env, "VENV", f"{root}/venv", True), os.getcwd())
    cache = L._knob(env, "CACHE_ROOT", f"{root}/.vllm-cache", True)
    port = L._knob(env, "PORT", str(lane["port"]), True)
    host = L._knob(env, "HOST", "127.0.0.1", True)
    served = L._knob(env, "SERVED", lane["served"], True)
    env["CUDA_VISIBLE_DEVICES"] = L._knob(
        env, "GPUS", env.get("CUDA_VISIBLE_DEVICES") or p["cuda_visible_devices"], True)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    inherited = L._clear_comm_env(env)
    mode = L._knob(env, "P2P", p["match"]["p2p"], True)
    if mode != p["match"]["p2p"]:
        raise L.ConfigRefusal(f"P2P={mode}: {p['id']} requires P2P={p['match']['p2p']} (the P2P-on and no-P2P (-nop2p) rows are "
                              "separate rows: name the twin with --profile)")
    if mode == "any":  # one card: no GPU-to-GPU traffic at all
        pass
    elif mode == "on":
        env["VLLM_SKIP_P2P_CHECK"], env["NCCL_P2P_LEVEL"], env["NCCL_PROTO"] = "1", "SYS", "Simple"
    else:  # off: the peer paths are switched off by name after the speed and DCP words below (G.apply_no_p2p)
        env["VLLM_SKIP_P2P_CHECK"] = "1"
    speed = (original.get("SPEED_BATCH") or "1").strip()
    if speed not in ("0", "1"):
        raise L.ConfigRefusal("SPEED_BATCH must be 1 (default) or 0 (the A arm: no speed words)")
    allreduce_raw = (original.get("ALLREDUCE") or "").strip().lower()
    allreduce = allreduce_raw or ("ipc" if speed == "1" else "nccl")
    if allreduce not in ALLREDUCE_MODES:
        raise L.ConfigRefusal(f"ALLREDUCE must be one of {', '.join(ALLREDUCE_MODES)} (got {allreduce!r})")
    latent_ipc_raw = (original.get("LATENT_IPC") or "").strip()
    if latent_ipc_raw not in ("", "0", "1"):
        raise L.ConfigRefusal("LATENT_IPC must be 0 or 1")
    if latent_ipc_raw == "1" and allreduce != "ipc":
        raise L.ConfigRefusal("LATENT_IPC=1 requires ALLREDUCE=ipc (768-wide latent MoE combine rides FlashInfer PCIe IPC)")
    latent_ipc = (latent_ipc_raw == "1") if latent_ipc_raw else (allreduce == "ipc")
    lever1 = (original.get("LEVER1") or "1").strip()
    if lever1 not in LEVER1_MODES:
        raise L.ConfigRefusal("LEVER1 must be 1 (default) or 0 (the engine's default graph settings)")
    idx_decode_raw = (original.get("IDX_DECODE") or "").strip().lower()
    if idx_decode_raw and idx_decode_raw not in IDX_DECODE_MODES:
        raise L.ConfigRefusal(f"IDX_DECODE must be one of {', '.join(IDX_DECODE_MODES)} (got {idx_decode_raw!r})")
    if lever1 == "0":
        for knob in ("CUDAGRAPH", "COMMIT_GRAPH", "IDX_DECODE"):
            if (original.get(knob) or "").strip():
                raise L.ConfigRefusal(f"LEVER1=0 is the engine's default graph settings; {knob} is a LEVER1=1 knob")
    idx_decode = idx_decode_raw or ("native" if lever1 == "1" else "flat")
    mixed_raw = (original.get("MIXED_DECODE_WIDTHS") or "").strip()
    if mixed_raw not in ("", "0", "1"):
        raise L.ConfigRefusal(f"MIXED_DECODE_WIDTHS must be 0 or 1 (got {mixed_raw!r})")
    if adaptive_mtp == "1" and mixed_raw == "0":
        raise L.ConfigRefusal("MIXED_DECODE_WIDTHS=0 contradicts ADAPTIVE_MTP=1: adaptive MTP depth mixes q=4 and q=3 in "
                              "one decode batch at every K change, so it forces mixed-width decode rows on; unset the knob "
                              "or use ADAPTIVE_MTP=0")
    if mixed_raw == "1" and not draft:
        raise L.ConfigRefusal("MIXED_DECODE_WIDTHS=1 does nothing with SPEC=none (no draft widths to mix)")
    if mixed_raw == "1" and idx_decode == "flat":
        raise L.ConfigRefusal("MIXED_DECODE_WIDTHS=1 does nothing with LEVER1=0 / IDX_DECODE=flat: upstream's flattened "
                              "rows are one per query token and already take mixed draft widths")
    # ADAPTIVE_MTP=1 forces the switch on; under flat rows there is no width split to fix, so no env is set there.
    mixed_widths = (mixed_raw == "1" or adaptive_mtp == "1") and idx_decode != "flat"
    cudagraph_raw = (original.get("CUDAGRAPH") or "").strip().lower()
    cudagraph = cudagraph_raw or "full_and_piecewise"
    if cudagraph not in CUDAGRAPH_MODES:
        raise L.ConfigRefusal(f"CUDAGRAPH must be one of {', '.join(CUDAGRAPH_MODES)} (got {cudagraph!r})")
    commit_graph_raw = (original.get("COMMIT_GRAPH") or "").strip().lower()
    if commit_graph_raw and commit_graph_raw not in COMMIT_GRAPH_MODES:
        raise L.ConfigRefusal(f"COMMIT_GRAPH must be one of {', '.join(COMMIT_GRAPH_MODES)} (got {commit_graph_raw!r})")
    if commit_graph_raw and not draft:
        raise L.ConfigRefusal("COMMIT_GRAPH requires SPEC=mtp (RecoverSSM is off under SPEC=none)")
    if commit_graph_raw == "graph" and cudagraph == "eager":
        raise L.ConfigRefusal("COMMIT_GRAPH=graph cannot be combined with CUDAGRAPH=eager")
    if draft and lever1 == "1":
        commit_graph = commit_graph_raw or ("graph" if (speed == "1" and cudagraph != "eager") else None)
    else:
        commit_graph = None

    # Lever #6 (default off): bundle knob C1_L6=1 plus per-sub-lever
    # overrides for isolated box A/B arms on TP2 x PP2 + EP.
    for bundle in ("C1_L6", "C1_L5"):
        _opt_binary_knob(L, original, bundle)  # a bad bundle word is refused even when a sub-word overrides it
    pair_reduce, pair_reduce_said = _lever_word(L, p["id"], original, "PAIR_REDUCE", "C1_L6")
    fused_ar_wide, fused_ar_said = _lever_word(L, p["id"], original, "FUSED_AR_WIDE", "C1_L6", FUSED_AR_WIDE_ENV)
    shortcut_overlap, _ = _lever_word(L, p["id"], original, "SHORTCUT_MOE_OVERLAP", "C1_L6")
    if fused_ar_wide == "1" and not fused_ar_said and (allreduce != "ipc" or not latent_ipc):
        fused_ar_wide = "0"  # the row's default needs the PCIe IPC all-reduce, as PAIR_REDUCE below
    if (pair_reduce == "1" or fused_ar_wide == "1") and tp != 2:
        raise L.ConfigRefusal(
            f"PAIR_REDUCE / FUSED_AR_WIDE require TP2 ({PP2TP2_ROW}); {p['id']} has TP{tp}"
        )
    if no_p2p and (pair_reduce == "1" or fused_ar_wide == "1"):  # both ride the PCIe IPC all-reduce, a peer path
        raise L.ConfigRefusal(f"PAIR_REDUCE / FUSED_AR_WIDE need the PCIe IPC all-reduce, a peer path; {p['id']} is a no-P2P row")
    if pair_reduce == "1" and (allreduce != "ipc" or not latent_ipc):
        if pair_reduce_said:
            raise L.ConfigRefusal("PAIR_REDUCE=1 requires ALLREDUCE=ipc and LATENT_IPC=1")
        # The row's default 6a needs the PCIe IPC all-reduce; an A arm that turns that off (SPEED_BATCH=0, ALLREDUCE=nccl
        # / custom, LATENT_IPC=0) leaves 6a off, said in the notes, never a refusal of the arm.
        pair_reduce = "0"
        notes.append("note: PAIR_REDUCE is off for this boot: the row's default 6a needs ALLREDUCE=ipc and LATENT_IPC=1 "
                     f"(this boot has ALLREDUCE={allreduce}, LATENT_IPC={'1' if latent_ipc else '0'})")
    # Lever #5 (default off): single bundle knob C1_L5=1 plus
    # per-sub-lever overrides for isolated box A/B arms.
    dcp_draft_graphs, _ = _lever_word(L, p["id"], original, "DCP_DRAFT_GRAPHS", "C1_L5")
    post_verify_tail, _ = _lever_word(L, p["id"], original, "POST_VERIFY_TAIL_GRAPH", "C1_L5")
    pp_commit_after, _ = _lever_word(L, p["id"], original, "PP_COMMIT_AFTER_PROPOSE", "C1_L5")
    # Trunk W8A16 and the GDP fused verify (lever #4): no bundle, one word each, both engine switches.
    w8a16_trunk, _ = _lever_word(L, p["id"], original, "W8A16_TRUNK")
    split_head, split_head_said = _lever_word(L, p["id"], original, "SPLIT_HEAD")
    if split_head == "1" and (tp, pp) != (2, 2):
        raise L.ConfigRefusal(f"SPLIT_HEAD=1 needs TP2 x PP2 ({PP2TP2_ROW}); {p['id']} has TP{tp} x PP{pp}")
    if split_head == "1" and not (draft and speed == "1"):
        if split_head_said:
            raise L.ConfigRefusal("SPLIT_HEAD=1 needs SPEC=mtp and SPEED_BATCH=1 (it splits the MTP head's sampled drafts)")
        split_head = "0"
        notes.append("note: SPLIT_HEAD is off for this boot: the four-card draft head needs SPEC=mtp and SPEED_BATCH=1")
    said_seats = L._flag_values(extra).get("--max-num-seqs")
    seats = int(seqs) if said_seats is None else L._engine_int(said_seats, False)
    if split_head == "1" and seats is not None and seats < tp:  # VllmConfig._validate_batch_sharded_sampling
        if split_head_said:
            raise L.ConfigRefusal(f"SPLIT_HEAD=1 needs at least {tp} seats (it splits the requests over {tp} cards); this start has {seats}")
        split_head = "0"
        notes.append(f"{L.FEW_SEATS_NOTES[0]}: over all four it needs at least {tp} seats, and this start has {seats}")
    if (split_head == "1" and p["id"] != PP2TP2_ROW and p["id"] not in G.SPLIT_HEAD_PIN_ROWS
            and pool_only != "1" and not caller_pin):
        raise L.ConfigRefusal(f"{p['id']}: this row's KV pin was sized without the split draft head, which takes card memory of its own: "
                              "with SPLIT_HEAD=1 pass KV_BYTES=<bytes> measured with it, or POOL_ONLY=1 for a profiling boot")
    base_pin = int(s["kv_cache_memory"])  # the pin this build chose before any smaller-card lowering
    if (s.get("kv_pin_status") == PIN_MEASURED and pool_only != "1" and not caller_pin
            and (w8a16_trunk, split_head) != ("1", "1")):
        if (w8a16_trunk, split_head) not in MEASURED_PINS:
            raise L.ConfigRefusal(f"{p['id']}: W8A16_TRUNK={w8a16_trunk} with SPLIT_HEAD={split_head} was never run, so it has no KV pin: add "
                                  "SPLIT_HEAD=0, pass KV_BYTES=<bytes>, or use POOL_ONLY=1 for a profiling boot")
        base_pin = NO_DRAFT_PIN if not draft and w8a16_trunk == "1" else MEASURED_PINS[(w8a16_trunk, split_head)]
        pin = str(base_pin)
        notes.append(f"note: W8A16_TRUNK={w8a16_trunk} SPLIT_HEAD={split_head} changes the memory of each card: this boot uses "
                     f"that setup's own KV pin, {pin} B (not {MEASURED_PIN} B)")
    # A swarm launch may carry its own smaller pool: the same bytes come off whichever pin this boot would take.
    if swarm and swarm.get("kv_cache_memory") and pool_only != "1" and not caller_pin:
        base_pin -= int(s["kv_cache_memory"]) - int(swarm["kv_cache_memory"])
        pin = str(base_pin)
        notes.append(f"note: --swarm: the KV pool is {base_pin} B for the added sessions ("
                     f"the pool without --swarm: {s['kv_cache_memory']} B)")
    if derived and pool_only != "1":  # a card smaller than the row's: the chosen pin drops by the shortfall, in whole blocks
        low = G.lowered_pin(p, short_mib * G.MIB, base_pin // G.pin_geometry(p)[1])
        if not low["ok"]:
            raise L.ConfigRefusal(
                f"{p['id']}: this card is {short_mib:,} MiB smaller than the row's, which leaves {low['blocks']:,} blocks "
                f"(~{low['pool_tokens']:,} tokens), less than one {low['ctx']:,}-token request. Use a larger card, or pass "
                "KV_BYTES=<bytes> measured on this card.")
        pin = str(low["pin_bytes"])
    if (p["id"] in G.W8A16_PIN_ROWS and w8a16_trunk != "1" and pool_only != "1" and not caller_pin):
        raise L.ConfigRefusal(
            f"{p['id']}: this row's KV pin counts on the W8A16 trunk; "
            "W8A16_TRUNK=0 would start on a pin the BF16 trunk cannot hold: pass the pin to use as KV_BYTES=<bytes>, or "
            "POOL_ONLY=1 for a profiling boot")
    gdp_fused_verify, _ = _lever_word(L, p["id"], original, "GDP_FUSED_VERIFY")
    idx_local_width, _ = _lever_word(L, p["id"], original, "IDX_LOCAL_WIDTH", IDX_LOCAL_WIDTH_ENV)
    gdp_prefill, _ = _lever_word(L, p["id"], original, "GDP_PREFILL", GDP_PREFILL_ENV)
    mtp_prefill_kv, _ = _lever_word(L, p["id"], original, "MTP_PREFILL_KV", MTP_PREFILL_KV_ENV)
    indexer_f16, _ = _lever_word(L, p["id"], original, "INDEXER_F16", None, INDEXER_F16_ENV)
    sparse_mqa_bn64, _ = _lever_word(L, p["id"], original, "SPARSE_MQA_BN64", None, SPARSE_MQA_BN64_ENV)
    topk_fast, _ = _lever_word(L, p["id"], original, "TOPK_FAST", engine_name=TOPK_FAST_ENV)

    for name, value in SPEED_ENV.items():
        if name in ("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "MERLIN_LATENT_IPC"):
            continue
        if speed == "1":
            env[name] = value
        else:
            env.pop(name, None)  # a stray export never rides into the A arm
    # The indexer's logits cap is card memory every pin counts on (the engine's own default is 512 MiB), so SPEED_BATCH=0 keeps it too.
    env["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = str(s.get("max_logits_mb") or SPEED_ENV["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"])
    if allreduce == "ipc":
        env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
        if latent_ipc:
            env["MERLIN_LATENT_IPC"] = "1"
        else:
            env.pop("MERLIN_LATENT_IPC", None)
    else:
        env.pop("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", None)
        env.pop("MERLIN_LATENT_IPC", None)

    for name in (PAIR_REDUCE_ENV, FUSED_AR_WIDE_ENV, SHORTCUT_MOE_OVERLAP_ENV, W8A16_TRUNK_ENV, GDP_FUSED_VERIFY_ENV,
                 IDX_LOCAL_WIDTH_ENV, GDP_PREFILL_ENV, MTP_PREFILL_KV_ENV, INDEXER_F16_ENV, SPARSE_MQA_BN64_ENV,
                 TOPK_FAST_ENV, *SPLIT_HEAD_ENVS, KERNEL_PINS_ENV,
                 KERNEL_PINS_FILE_ENV, PORTABLE_KEY_ENV):
        env.pop(name, None)  # no stray export leaks into A arm
    _kernel_pins(L, p["id"], original, env, notes, repo)
    _row_default_env(L, p["id"], original, env, notes)
    if split_head == "1":
        for name in SPLIT_HEAD_ENVS:
            env[name] = "1"
        notes.append("note: SPLIT_HEAD=1: the draft head (full vocabulary, BF16) is split over all four cards")
    if w8a16_trunk == "1":
        env[W8A16_TRUNK_ENV] = "1"
        notes.append(
            "note: W8A16_TRUNK=1: the trunk linears run INT8 weights on Marlin (W8A16, MERLIN_NEMOCHONK_W8A16_TRUNK=1); "
            "the draft head, lm_head and KV stay as they are"
        )
    if gdp_fused_verify == "1":
        env[GDP_FUSED_VERIFY_ENV] = "1"
        if "sm_86" in p["match"]["arch"]:
            notes.append(
                "note: GDP_FUSED_VERIFY=1: fused RecoverSSM verify for the GDP layers (NEMOCHONK_GDP_FUSED_VERIFY=1); "
                "stock path where its conditions do not hold"
            )
        else:
            notes.append(
                "note: GDP_FUSED_VERIFY=1 has no effect on this row: the fused RecoverSSM verify runs on sm_86 cards only "
                f"(this row: {', '.join(p['match']['arch'])}), so the stock verify runs"
            )
    if idx_local_width == "1" and dcp == "2":
        env[IDX_LOCAL_WIDTH_ENV] = "1"
        notes.append(
            "note: IDX_LOCAL_WIDTH=1: indexer prefill rows as wide as each card's share of the context, same ids "
            "(MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH=1)"
        )
    if gdp_prefill == "1":
        env[GDP_PREFILL_ENV] = "1"
        notes.append("note: GDP_PREFILL=1: GDP prefill without the expanded copies, bit-identical (MERLIN_NEMOCHONK_GDP_PREFILL=1)")
    if mtp_prefill_kv == "1" and draft:
        env[MTP_PREFILL_KV_ENV] = "1"
        notes.append("note: MTP_PREFILL_KV=1: prompt chunks that draft nothing skip the draft head's index search, same drafts "
                     "(MERLIN_NEMOCHONK_MTP_PREFILL_KV=1)")
    if indexer_f16 == "1":
        env[INDEXER_F16_ENV] = "1"
        notes.append(
            "note: INDEXER_F16=1: sm_86 FP16-folded E4M3 indexer scoring "
            "(MERLIN_NEMOCHONK_INDEXER_F16=1)"
        )
    if sparse_mqa_bn64 == "1":
        env[SPARSE_MQA_BN64_ENV] = "1"
        notes.append(
            "note: SPARSE_MQA_BN64=1: sm_86 FP8 sparse_mqa BLOCK_N=64, only with more than 32 "
            "attention heads per card (MERLIN_NEMOCHONK_SPARSE_MQA_BN64=1; rounding changes, KLD-gated)"
        )
    if topk_fast == "1":
        env[TOPK_FAST_ENV] = "1"
        if "sm_86" in p["match"]["arch"]:
            notes.append(
                "note: TOPK_FAST=1: NemoChonk sm_86 top-k fast path (full smem escalation + two-pass prefill search, "
                "bit-identical on NaN-free fp32 scores, MERLIN_NEMOCHONK_TOPK_FAST=1)"
            )
        else:
            notes.append(
                "note: TOPK_FAST=1 has no effect on this row: the fast top-k path runs on sm_86 cards only "
                f"(this row: {', '.join(p['match']['arch'])}), so the stock merlin_persistent_topk path runs"
            )
    if pair_reduce == "1":
        env[PAIR_REDUCE_ENV] = "1"
        notes.append(
            "note: PAIR_REDUCE=1: TP2 paired MoE PCIe IPC all-reduce (routed [M, 768] + shared [M, 3072], "
            "MERLIN_NEMOCHONK_PAIR_REDUCE=1, bitwise)"
        )
    if fused_ar_wide == "1":
        env[FUSED_AR_WIDE_ENV] = "1"
        notes.append(
            "note: FUSED_AR_WIDE=1: SM86 fused TP2 PCIe IPC all-reduce + wide-residual write/read/RMSNorm "
            "(MERLIN_NEMOCHONK_FUSED_AR_WIDE=1)"
        )
    if shortcut_overlap == "1":
        env[SHORTCUT_MOE_OVERLAP_ENV] = "1"
        notes.append(
            "note: SHORTCUT_MOE_OVERLAP=1: SM86 side-stream routed prologue & shared-expert overlap "
            "(MERLIN_NEMOCHONK_SHORTCUT_MOE_OVERLAP=1, bitwise)"
        )

    # Qwen4 capture rule: non-breakable FULL_AND_PIECEWISE graphs (no breakable-CG overhead). LEVER1=0 sets none
    # of the graph words (the env before the lever); a stray export never rides into it.
    env.pop("VLLM_USE_BREAKABLE_CUDAGRAPH", None)
    if lever1 == "1":
        env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    env[IDX_DECODE_ENV] = idx_decode
    env.pop(MIXED_DECODE_ENV, None)  # a stray export never rides in; only the knob (or ADAPTIVE_MTP=1) sets it
    if mixed_widths:
        env[MIXED_DECODE_ENV] = "1"
    for name in RECOVERSSM_SPEED_ENV:
        env.pop(name, None)  # no stray export rides into SPEED_BATCH=0, SPEC=none or LEVER1=0
    env.pop(DCP_DRAFT_GRAPHS_ENV, None)
    env.pop(POST_VERIFY_TAIL_GRAPH_ENV, None)
    if draft and lever1 == "1":
        if commit_graph is not None:
            env["VLLM_RECOVERSSM_COMMIT_GRAPH"] = commit_graph
        if speed == "1":
            env["VLLM_GDN_DECODE_FASTPATH"] = "1"
            env["VLLM_GDN_SHARED_ALIGN_INDEX"] = "1"
            if pp == 1:
                env["VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE"] = "1"
            else:
                env["VLLM_RECOVERSSM_PP_SPLIT_RECV"] = "1"
                if pp_commit_after == "1":
                    env["VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE"] = "1"
                    notes.append(
                        "note: PP_COMMIT_AFTER_PROPOSE=1: PP1 defers its RecoverSSM commit past draft broadcast "
                        "(VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE=1 alongside VLLM_RECOVERSSM_PP_SPLIT_RECV=1, bitwise)"
                    )
        if dcp == "2" and dcp_draft_graphs == "1" and cudagraph != "eager":
            env[DCP_DRAFT_GRAPHS_ENV] = "1"
            notes.append(
                "note: DCP_DRAFT_GRAPHS=1: fused multi-step MTP draft decode FULL graphs under DCP=2 "
                "(MERLIN_NEMOCHONK_DCP_DRAFT_GRAPHS=1, bitwise)"
            )
        if post_verify_tail == "1" and cudagraph != "eager":
            env[POST_VERIFY_TAIL_GRAPH_ENV] = "1"
            notes.append(
                "note: POST_VERIFY_TAIL_GRAPH=1: post-verify tail CUDA graphs + PP0 deferred RecoverSSM "
                "commit graphs (MERLIN_NEMOCHONK_POST_VERIFY_TAIL_GRAPH=1, bitwise)"
            )

    if speed == "0":
        notes.append("note: SPEED_BATCH=0: the launcher speed words (PCIe IPC all-reduce, latent IPC, indexer logits cap, "
                     "conv1d nospec, RecoverSSM commit graph & decode fastpaths, persisted autotune, probabilistic "
                     "drafting) are off for this boot")
    if allreduce_raw:
        if allreduce == "ipc":
            notes.append("note: ALLREDUCE=ipc: FlashInfer PCIe IPC all-reduce on (pairs with --disable-custom-all-reduce)"
                         + ("; LATENT_IPC=0 (768-wide latent combine on NCCL)" if not latent_ipc else ""))
        elif allreduce == "nccl":
            notes.append("note: ALLREDUCE=nccl: FlashInfer PCIe IPC and built-in custom all-reduce are off (NCCL A/B arm)")
        else:
            notes.append("note: ALLREDUCE=custom: built-in vLLM CustomAllreduce enabled (--disable-custom-all-reduce "
                         "omitted, FlashInfer PCIe IPC off; TP2 PCIe P2P A/B arm, TP4 PCIe falls back to NCCL)")
    elif latent_ipc_raw == "0" and allreduce == "ipc":
        notes.append("note: LATENT_IPC=0: hidden-width PCIe IPC stays on; 768-wide latent MoE combine uses NCCL")
    if cudagraph_raw and cudagraph != "full_and_piecewise":
        notes.append(f"note: CUDAGRAPH={cudagraph}: measurement / A/B arm (lane default is full_and_piecewise)")
    if commit_graph_raw:
        notes.append(f"note: COMMIT_GRAPH={commit_graph}: VLLM_RECOVERSSM_COMMIT_GRAPH={commit_graph}")
    if lever1 == "0":
        notes.append("note: LEVER1=0: the engine's default graph settings (engine-default cudagraph mode, flattened indexer decode "
                     "rows, no capture / RecoverSSM words)")
    elif idx_decode_raw == "flat":
        notes.append("note: IDX_DECODE=flat: upstream's flattened indexer decode rows (one row per query token); "
                     "A/B against the native [B, next_n] rows")

    if mixed_widths:
        notes.append("note: " + ("ADAPTIVE_MTP=1 forces " if adaptive_mtp == "1" else "")
                     + f"MIXED_DECODE_WIDTHS=1 ({MIXED_DECODE_ENV}=1): "
                     "a decode batch that mixes draft widths (q=4 next to q=3) keeps every request as a native decode row "
                     "instead of sending the requests after the first width change down the indexer prefill path")

    comm = L._comm_note(inherited, env, mode)
    if comm:
        notes.append(comm)
    # The port admits TP-only and TP2 x PP2 + EP by itself; its override switch for other layouts is never
    # passed through, so a stray export cannot open an unsupported layout.
    env.pop(PP_EP_ENV, None)
    # Phase A only from DCP_COMM=a2a2 / ipc on a DCP=2 boot, IPC only from ipc: a stray export never rides into
    # the other arms.
    env.pop(DCP_QFUSE_ENV, None)
    env.pop(DCP_IPC_ENV, None)
    if dcp == "2" and dcp_comm in ("a2a2", "ipc"):
        env[DCP_QFUSE_ENV] = "1"
        notes.append(f"note: DCP_COMM={dcp_comm}: the attention query heads ride the indexer candidate all-gather ("
                     "2 exchanges per sparse-attention call)")
    if dcp == "2" and dcp_comm == "ipc":
        env[DCP_IPC_ENV] = "1"
        notes.append("note: DCP_COMM=ipc: that plus both exchanges on CUDA IPC peer buffers (no NCCL on the decode "
                     "path; bitwise a2a2)")
    dcp_select = (env.get("DCP_SELECT") or DCP_SELECT_DEFAULT).strip()
    if dcp_select not in DCP_SELECTS:
        raise L.ConfigRefusal(f"DCP_SELECT must be one of {', '.join(DCP_SELECTS)}")
    env.pop(DCP_FUSED_SELECT_ENV, None)
    if dcp == "2" and dcp_select == "fused":
        env[DCP_FUSED_SELECT_ENV] = "1"
        notes.append("note: DCP_SELECT=fused: the DCP top-k re-selection runs as one Triton kernel per merge block "
                     "(bitwise the torch path)")
    if no_p2p:
        G.apply_no_p2p(env)
        notes.append("note: no-P2P row: NCCL_P2P_DISABLE=1, no SYS level, DCP exchanges on NCCL (a2a2 by default), every peer "
                     "path off by name (FlashInfer PCIe IPC all-reduce, symmetric-memory and FlashInfer all-reduce, DCP IPC and "
                     "the direct DCP exchanges, latent IPC); not run on any box yet")
    elif mode == "any" or tp == 1:  # one card, or TP1 x PP3: no TP all-reduce, so no all-reduce words
        env.pop("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", None)
        env.pop("MERLIN_LATENT_IPC", None)
    # The balance cap and the step trace only from their own words: a stray export never rides into the A arm.
    env.pop(PP_BALANCE_ENV, None)
    env.pop(PP_TRACE_ENV, None)
    if pp_balance == "1":
        env[PP_BALANCE_ENV] = "1"
        if pp_balance_auto:
            notes.append(f"note: PP_DECODE_BALANCE=1 (on with --swarm; PP_DECODE_BALANCE=0 turns it off): a step schedules "
                         f"at most ceil(decoding / {pp}) decode rows so the decode microbatches stay even")
        else:
            notes.append("note: PP_DECODE_BALANCE=1: a step schedules at most ceil(decoding / 2) decode rows so the PP2 decode "
                         "microbatches stay [4, 4]; scheduling-exact, but the batch split changes kernel shapes: A/B "
                         "against PP_DECODE_BALANCE=0, compare c8 outputs")
    if int(pp_trace) > 0:
        env[PP_TRACE_ENV] = str(int(pp_trace))
        notes.append(f"note: PP_DECODE_TRACE={int(pp_trace)}: the scheduler logs the per-step decode rows every "
                     f"{int(pp_trace)} steps ('PP decode trace:' log lines)")
    if adaptive_mtp == "1" and pp > ADAPTIVE_MTP_MAX_PP:
        raise L.ConfigRefusal(_adaptive_pp_text(pp))
    if pp > 1:
        notes.append(f"note: {p['id']} is TP{tp} x PP{pp}{' + EP' if lay.get('ep') else ''}: the stage-boundary wide residual, per-stage GDP state and "
                     "Marlin MXFP4 under EP are covered by the tested 4 x RTX 3090 row only")
    # The TP2 x PP2 row splits 21,19 by default (PP_PARTITION=20,20 is the engine's even split): the heavier stage 0
    # then holds 17 GDP layers and the planner sizes its GDP groups per stage (vllm/merlin/kv_stage_groups.py).
    partition_default = (s.get("pp_partition") or PP_PARTITION_DEFAULT) if pp > 1 else ""  # a GPU-class row names its own split
    partition = (original.get("PP_PARTITION") or partition_default).replace(" ", "")
    if partition and pp == 1:
        raise L.ConfigRefusal(f"PP_PARTITION is a TP2 x PP2 knob; {p['id']} has no pipeline stages")
    if pp > 2:  # three or more stages: any split of the 40 mixer blocks (a split other than the row's changes the pool: KV_BYTES)
        parts = partition.split(",")
        if len(parts) != pp or not all(x.isdigit() and int(x) > 0 for x in parts) or sum(map(int, parts)) != 40:
            raise L.ConfigRefusal(f"PP_PARTITION must name {pp} stage sizes that sum to 40 (got {partition!r})")
    elif partition not in ("",) + PP_PARTITIONS:
        raise L.ConfigRefusal(f"PP_PARTITION must be one of {', '.join(PP_PARTITIONS)} (got {partition!r})")
    if partition and partition != PP_PARTITIONS[0]:
        env["VLLM_PP_LAYER_PARTITION"] = partition
        notes.append(f"note: PP_PARTITION={partition}: uneven stage split (blocks per stage); the row's default is "
                     f"{partition_default} (this row's split), the even split is {PP_PARTITIONS[0]}")
    else:
        env.pop("VLLM_PP_LAYER_PARTITION", None)  # the even split, never an inherited value
    _kv_ram_cache(L, p, original, env, notes, dcp=dcp, draft=draft, pool_only=pool_only,
                  dcp_comm=dcp_comm)  # card
    # Pinned rows read the KV size from the pin; an unpinned (POOL_ONLY=1) boot must reserve the graph pool.
    env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1" if pool_only == "1" else "0"
    env["VLLM_CACHE_ROOT"], env["TRITON_CACHE_DIR"] = cache, f"{cache}/triton"
    master, dist = L.distributed_ports(port)
    env["MASTER_PORT"], env["VLLM_PORT"] = str(master), str(dist)
    for name in ("VLLM_NO_USAGE_STATS", "DO_NOT_TRACK", "HF_HUB_OFFLINE"):
        env[name] = L._knob(env, name, "1", True)
    tree = env.get("TREE") or None
    if tree:
        env["PYTHONPATH"] = tree + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    reasoning, tool = L._parsers(env, "mistral", "mistral", notes)
    args = [
        "--served-model-name", served,
        "--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral",
        "--tensor-parallel-size", str(tp), "--pipeline-parallel-size", str(pp),
    ]
    if allreduce != "custom":
        args.append("--disable-custom-all-reduce")
    args += [
        "--dtype", "bfloat16",
        "--kv-cache-dtype", KV_DTYPE, "--mamba-ssm-cache-dtype", STATE_DTYPE,
        "--max-model-len", maxlen, "--max-num-seqs", seqs, "--max-num-batched-tokens", chunk,
        "--gpu-memory-utilization", str(s.get("gpu_memory_utilization", "0.96")),
        "--enable-chunked-prefill", "--enable-prompt-tokens-details", *tool, *reasoning,
        *L._generation_override(env, lane["generation"], notes),
        "--shutdown-timeout", "60", "--host", host, "--port", port,
    ]
    if vision == "1":
        args += ["--limit-mm-per-prompt", f'{{"image":{images},"video":0}}', "--mm-processor-cache-gb", "0"]
    if lpt is not None and int(lpt) > 0:
        args += ["--long-prefill-token-threshold", lpt]
    if pool_only == "0":
        args += ["--kv-cache-memory-bytes", pin]
    else:
        notes.append("POOL_ONLY=1: engine profiling boot without a byte pin; record the resolved worker pool")
    if lay.get("ep"):
        args.append("--enable-expert-parallel")
    if s.get("prefill_workspace_factor"):  # a tight-memory row: the sparse-MLA prefill workspace in multiples of max_model_len
        args += ["--attention-config", json.dumps({"sparse_mla_prefill_workspace_factor": int(s["prefill_workspace_factor"])})]
    if dcp == "2":
        args += ["--decode-context-parallel-size", "2", "--cp-kv-cache-interleave-size", str(DCP_INTERLEAVE),
                 "--dcp-comm-backend", "a2a" if dcp_comm in ("a2a2", "ipc") else dcp_comm]
    if draft:
        # RecoverSSM on the GDP layers turns on only with --use-replayssm + MTP; the draft
        # layer's KV is FP8 like the rest (the release ships it BF16; the engine refuses any other dtype here).
        spec_cfg = {"method": "mtp", "num_speculative_tokens": SPEC_K, "kv_cache_dtype": KV_DTYPE}
        if speed == "1":
            spec_cfg["draft_sample_method"] = DRAFT_SAMPLE
        if adaptive_mtp == "1":
            spec_cfg["num_speculative_tokens_per_batch_size"] = adaptive_mtp_schedule(int(seqs))
            notes.append(
                f"note: ADAPTIVE_MTP=1: distribution-exact adaptive MTP depth (K={SPEC_K} for step batch <= "
                f"{ADAPTIVE_HIGH_K_MAX_BATCH} [c1-2, and c1-4 overlapped PP2] -> K={ADAPTIVE_LOW_K} for step batch >= "
                f"{ADAPTIVE_HIGH_K_MAX_BATCH + 1} [c6-8 overlapped PP2, c3-8 TP4/serial]; CUDA graphs captured for both K)"
            )
            notes.append(
                "note: ADAPTIVE_MTP=1 adds capture sizes and a second draft-graph set: the pinned pool may not fit; read min "
                "free MiB per card after capture and re-derive the KV pin in whole blocks from that (never a margin)"
            )
        args += ["--use-replayssm", "--speculative-config", json.dumps(spec_cfg)]
        if split_head == "1":
            args.append(SPLIT_HEAD_FLAG)
    if speed == "1":
        args += (["--no-enable-flashinfer-autotune"] if lever1 == "1" else [])
        if p["match"]["arch"] == ["sm_86"]:  # the engine refuses persisted autotune on any other GPU (triton_utils/persisted_autotune.py)
            args += ["--kernel-config", KERNEL_CONFIG]
    # Qwen4 capture rules: explicit cudagraph_mode ("FULL_AND_PIECEWISE") + registry ladder at seats x (K + 1) tokens.
    base_capture = L.R.start_sizes(int(seqs), int(s["max_num_seqs"]), SPEC_K if draft else 0)
    capture_sizes = adaptive_capture_sizes(max(int(seqs), int(s["max_num_seqs"])), base_capture, pp) if (draft and adaptive_mtp == "1") else base_capture
    if swarm:
        capture_sizes = L._swarm_capture(p, capture_sizes, notes)
    if lever1 == "0":
        # The LEVER1=0 word: capture sizes only, the engine's default cudagraph mode.
        comp_cfg = {"cudagraph_capture_sizes": capture_sizes}
    elif cudagraph == "eager":
        args.append("--enforce-eager")
        comp_cfg = {"cudagraph_mode": "NONE", "cudagraph_capture_sizes": []}
    else:
        comp_cfg = {
            "cudagraph_mode": CUDAGRAPH_FLAG_MAP[cudagraph],
            "cudagraph_capture_sizes": capture_sizes,
        }
    args += ["--compilation-config", json.dumps(comp_cfg)]
    pin_status = s.get("kv_pin_status", PIN_TO_MEASURE)
    if pin_status in (PIN_MEASURED, G.PIN_REPLAY) and pool_only != "1" and not caller_pin:
        departures = _measured_pin_departures(dcp, partition, vision, seqs, chunk, images, s, dcp_default, partition_default,
                                              w8a16_trunk == "1", swarm["max_num_seqs"] if swarm else None)
        if departures:
            raise L.ConfigRefusal(
                f"{p['id']}: the {pin_status} KV pin ({s['kv_cache_memory']} B) covers the default layout only; "
                f"{', '.join(departures)} changes the pool: pass KV_BYTES=<bytes> (a measured pin for this layout) "
                "or POOL_ONLY=1 (an engine profiling boot that records the resolved pool)")
    notes.append(f"Concurrency {L._flag_values(extra).get('--max-num-seqs', seqs)} (row default {s['max_num_seqs']}, cap {seats_cap}); KV pin {pin_status}")
    plan = L.Plan(
        MODEL, checkpoint, p, ckpt, env, args, extra, repo, venv, tree, cache,
        L.R.label_text(reg, p), mode, notes=notes, caller_env=original,
    )
    flags = L._flag_values(plan.args)
    _refuse_extra_flags(L, flags)
    for filename in ("params.json", "tekken.json"):
        plan.files.append((os.path.join(ckpt, filename), f"NemoChonk checkpoint missing {filename} (the Mistral-format folder)"))
    return plan


def _int_or_one(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


def _derived_short_mib(env, p):
    """The card shortfall (MiB) merlin serve names in KV_BYTES_DERIVED, when KV_BYTES is exactly the pin that shortfall gives this
    row; else 0: a stale or hand-set marker beside any other KV_BYTES leaves that pin the caller's own."""
    v, kv = (env.get(KV_DERIVED_ENV) or "").strip(), (env.get("KV_BYTES") or "").strip()
    if not (v.isdigit() and int(v) > 0 and kv) or G.pin_geometry(p) is None:
        return 0
    return int(v) if kv == str(G.lowered_pin(p, int(v) * G.MIB)["pin_bytes"]) else 0


def _num(value):
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _flag_ints(args, name):
    return [v for n, v in G.parse_args(args) if n == name]


def _images_of(value):
    """The image count of a --limit-mm-per-prompt value ('{"image":4,"video":0}' or 'image=4')."""
    try:
        data = json.loads(value)
        if isinstance(data, dict):
            return _num(data.get("image"))
    except ValueError:
        pass
    m = re.search(r"image\D*(\d+)", str(value))
    return int(m.group(1)) if m else None


def _factors_of(args):
    """Every sparse-MLA prefill workspace factor the final argv names (JSON object or dotted --attention-config.key=value)."""
    out = []
    for name, value in G.parse_args(args):
        if name == "--attention-config":
            try:
                data = json.loads(value)
            except ValueError:
                continue
            if isinstance(data, dict) and "sparse_mla_prefill_workspace_factor" in data:
                out.append(_num(data["sparse_mla_prefill_workspace_factor"]))
        elif name.startswith("--attention-config.") and name.endswith("sparse_mla_prefill_workspace_factor"):
            out.append(_num(value))
    return out


def _refuse_own_pin_departures(L, plan):
    """The row's own (measured or calculated) pin counts on its context, batch, workspace and parallel layout. The FINAL arguments
    (the last occurrence wins, aliases and ``--flag=value`` forms included) must not exceed them; asked-for changes need a pin the
    caller measured (KV_BYTES) or POOL_ONLY=1."""
    p = plan.profile
    s = p["serve"]
    if s.get("kv_pin_status") not in (PIN_MEASURED, G.PIN_REPLAY):
        return
    kv_given = (plan.caller_env.get("KV_BYTES") or "").strip()
    caller_pin = bool(kv_given) and not _derived_short_mib(plan.caller_env, plan.profile)
    base_flags = G.effective_flags(plan.args)
    if caller_pin or "--kv-cache-memory-bytes" not in base_flags or _flag_ints(plan.extra, "--kv-cache-memory-bytes"):
        return  # a pin the caller named, a profiling boot, or an extra pin of the caller's own
    final = G.effective_flags(plan.args + plan.extra)
    bad = []
    for flag, dflt in (("--tensor-parallel-size", "1"), ("--pipeline-parallel-size", "1"), ("--decode-context-parallel-size", "1"),
                       ("--data-parallel-size", "1"), ("--prefill-context-parallel-size", "1"), ("--enable-expert-parallel", "off"),
                       ("--cp-kv-cache-interleave-size", ""), ("--dcp-kv-cache-interleave-size", "")):
        was, now = base_flags.get(flag, dflt), final.get(flag, dflt)
        if (_num(was) if _num(was) is not None else was) != (_num(now) if _num(now) is not None else now):
            bad.append(f"{flag} {now} (the row runs {was})")
    w8a16 = plan.env.get(W8A16_TRUNK_ENV) == "1"
    swarm = L.swarm_gate(p) if L.swarm_requested(plan.caller_env) else None
    rows = (("--max-model-len", s["max_model_len"], lambda v: L.C.vllm_size(v), "context"),
            ("--max-num-seqs", swarm["max_num_seqs"] if swarm else s["max_num_seqs"], _num, "seats"),
            ("--max-num-batched-tokens", G.chunk_limit(s, w8a16), _num, "chunk"))
    for flag, limit, parse, what in rows:
        got = parse(final[flag]) if flag in final else None
        if got is not None and got > limit:
            why = G.chunk_problem(s, got, w8a16) if what == "chunk" else ""
            bad.append(f"{flag} {got:,} is above the row's {limit:,} ({why or what})")
    if s.get("vision") and "--limit-mm-per-prompt" in final:
        images = _images_of(final["--limit-mm-per-prompt"])
        if images is not None and images > s["max_images_per_prompt"]:
            bad.append(f"--limit-mm-per-prompt image {images} is above the row's {s['max_images_per_prompt']}")
    dotted = [_num(v) for n, v in G.parse_args(plan.args + plan.extra) if n.partition(".")[2].startswith("image")
              and len(n.partition(".")[0]) > 9 and "--limit-mm-per-prompt".startswith(n.partition(".")[0])]
    if any(v is None or v > s["max_images_per_prompt"] for v in dotted):  # vLLM reads --limit-mm-per-prompt.image N after the JSON form
        bad.append(f"--limit-mm-per-prompt.image is above the row's {s['max_images_per_prompt']}")
    for flag in ("--num-gpu-blocks-override", "--block-size"):  # either one replaces the pool the pin was sized for
        if flag in final:
            bad.append(f"{flag} {final[flag]} replaces the row's own KV pool")
    factor = s.get("prefill_workspace_factor") or 2
    top = max([f for f in _factors_of(plan.args + plan.extra) if f is not None] or [0])
    if top > factor:
        bad.append(f"sparse_mla_prefill_workspace_factor {top} is above the row's {factor} (workspace)")
    if bad:
        raise L.ConfigRefusal(
            f"{p['id']}: the {s['kv_pin_status']} KV pin ({s['kv_cache_memory']} B) was sized for the row's own settings, but the "
            "final arguments have " + "; ".join(bad) + ". Pass KV_BYTES=<bytes> measured for them, or POOL_ONLY=1 for a profiling boot.")


def _refuse_host_embed_off(L, plan):
    """VLLM_HOST_EMBED_TABLE=0 (or any value but exactly 1: the engine reads anything else as off) puts the 1.5 GB embedding table
    (split over TP) back on the cards; no row's pin is sized for that."""
    raw = plan.caller_env.get("VLLM_HOST_EMBED_TABLE", plan.env.get("VLLM_HOST_EMBED_TABLE"))
    if raw is None or raw == "1":
        return
    kv_given = (plan.caller_env.get("KV_BYTES") or "").strip()
    if (kv_given and not _derived_short_mib(plan.caller_env, plan.profile)) or (plan.caller_env.get("POOL_ONLY") or "").strip() == "1":
        return
    raise L.ConfigRefusal(
        f"{plan.profile['id']}: VLLM_HOST_EMBED_TABLE={raw} puts the 1.5 GB embedding table (split over TP) back on each card, and "
        "every row's pin is sized with it on the host. Unset it, or pass KV_BYTES=<bytes> measured with it on the card, or POOL_ONLY=1.")


def validate_plan(L, plan):
    """Check the final merged flags (the extra arguments included): the quality rules cannot be argued away."""
    flags = L._flag_values(plan.args + plan.extra)
    _refuse_extra_flags(L, flags)
    _refuse_host_embed_off(L, plan)
    lay = plan.profile["layout"]
    bad = G.layout_lever_problems(plan.env, int(lay["tp"]), int(lay["pp"]), bool(lay.get("ep")))
    if bad:
        raise L.ConfigRefusal(f"{plan.profile['id']}: a speed lever is on at a layout the engine refuses it on: " + "; ".join(bad))
    _refuse_own_pin_departures(L, plan)
    if plan.profile["match"]["p2p"] == "off":  # boot check, fails closed: a no-P2P plan with a peer path still on never starts
        bad = G.no_p2p_problems(plan.env, plan.args + plan.extra)
        if bad:
            raise L.ConfigRefusal(f"{plan.profile['id']} is a no-P2P row and a peer path is still on: " + "; ".join(bad))
    length = L.C.vllm_size(flags["--max-model-len"])
    if not 1 <= length <= NATIVE_CONTEXT:
        raise L.ConfigRefusal(f"NemoChonk context must be in 1..{NATIVE_CONTEXT} (NoPE attention, no auto-YaRN)")
    max_seqs = int(flags["--max-num-seqs"])
    swarm = L.swarm_requested(plan.caller_env) and L.swarm_gate(plan.profile)
    seats_cap = SWARM_SEATS_CAP if swarm else SEATS_CAP
    if not 1 <= max_seqs <= seats_cap:
        raise L.ConfigRefusal(f"NemoChonk concurrency must be in 1..{seats_cap}")
    if plan.caller_env.get("SPEC") == "none" and any(
            L._speculative_config_arg(arg) is not None for arg in plan.extra):
        raise L.ConfigRefusal("SPEC=none cannot be combined with speculative overrides")
    spec = json.loads(flags.get("--speculative-config", "{}"))
    if not isinstance(spec, dict):
        raise L.ConfigRefusal("NemoChonk speculative config must be a JSON object")
    if spec and (spec.get("method") != "mtp" or spec.get("num_speculative_tokens") != SPEC_K
                 or spec.get("use_heterogeneous_vocab", False) or spec.get("draft_vocab_size") is not None):
        raise L.ConfigRefusal(f"NemoChonk requires MTP K={SPEC_K} with the full vocabulary (no reduced draft vocab)")
    said = (plan.caller_env.get("ADAPTIVE_MTP") or "").strip()
    adaptive_asked = said == "1" or (not said and _swarm_adaptive(L, plan.profile, plan.caller_env))
    if adaptive_asked and spec and max_seqs <= ADAPTIVE_HIGH_K_MAX_BATCH:
        raise L.ConfigRefusal(_adaptive_inert_text(max_seqs))
    if adaptive_asked and _int_or_one(flags.get("--pipeline-parallel-size")) > ADAPTIVE_MTP_MAX_PP:
        raise L.ConfigRefusal(_adaptive_pp_text(_int_or_one(flags.get("--pipeline-parallel-size"))))
    if adaptive_asked and _int_or_one(flags.get("--data-parallel-size")) > 1:
        raise L.ConfigRefusal("ADAPTIVE_MTP=1 is refused with data parallelism (--data-parallel-size > 1): upstream drops "
                              "num_speculative_tokens_per_batch_size for an MoE model under DP (ranks could pick different "
                              f"K and deadlock) and would serve fixed K={SPEC_K} without telling anyone")
    if spec and "num_speculative_tokens_per_batch_size" in spec and not adaptive_asked:
        raise L.ConfigRefusal("NemoChonk's dynamic MTP depth (num_speculative_tokens_per_batch_size) is admitted only "
                              f"through ADAPTIVE_MTP=1; the default is fixed K={SPEC_K}")
    if adaptive_asked and spec and "num_speculative_tokens_per_batch_size" not in spec:
        raise L.ConfigRefusal("ADAPTIVE_MTP=1 needs the adaptive schedule in the final speculative config "
                              "(an extra --speculative-config dropped it)")
    if spec and "num_speculative_tokens_per_batch_size" in spec:
        why = adaptive_mtp_schedule_refusal(
            spec.get("num_speculative_tokens_per_batch_size"),
            max_num_seqs=max_seqs,
        )
        if why is not None:
            raise L.ConfigRefusal(
                f"NemoChonk adaptive MTP allows only the approved K={SPEC_K}/{ADAPTIVE_LOW_K} schedule ({why})"
            )
    if spec and spec.get("draft_sample_method", DRAFT_SAMPLE) != DRAFT_SAMPLE:
        raise L.ConfigRefusal(f"NemoChonk's MTP draft samples {DRAFT_SAMPLE} (or the key is left out), "
                              f"got {spec.get('draft_sample_method')!r}")
    if spec and spec.get("kv_cache_dtype") != KV_DTYPE:
        raise L.ConfigRefusal(f"NemoChonk's MTP draft layer keeps FP8 KV (speculative kv_cache_dtype {KV_DTYPE}), "
                              f"got {spec.get('kv_cache_dtype')!r}")
    if spec and flags.get("--use-replayssm") != "on":
        raise L.ConfigRefusal("NemoChonk MTP serves with RecoverSSM: --use-replayssm is required with --speculative-config "
                              "; --no-use-replayssm is refused")
    if flags.get("--async-scheduling") == "off":
        for word, name in ((PP_BALANCE_ENV, "PP_DECODE_BALANCE=1"), (PP_TRACE_ENV, "PP_DECODE_TRACE")):
            if plan.env.get(word) not in (None, "", "0"):
                raise L.ConfigRefusal(f"{name} lives in the async scheduler: --no-async-scheduling would leave it inert")
    if "--kv-cache-dtype-skip-layers" in flags:
        raise L.ConfigRefusal("NemoChonk keeps FP8 KV on every layer: --kv-cache-dtype-skip-layers is refused")
    for key in ("DRAFT_VOCAB", "REDUCED_DRAFT_VOCAB"):
        if plan.caller_env.get(key):
            raise L.ConfigRefusal("NemoChonk's MTP head uses the full vocabulary")
    _validate_kv_ram_cache(L, plan, flags)  # the merged geometry, extra arguments included
