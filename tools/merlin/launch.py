#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The one Merlin launcher: (checkpoint, profile, env overrides) -> ``exec vllm serve``.

    python3 tools/merlin/launch.py --profile <id> [--kv fp8|bf16] [--checkpoint <name>] -- <checkpoint-dir> [extra vllm args]

Every ``models/<m>/serve*.sh`` and every file under ``tools/merlin/launchers/`` is a shim that calls this module with
its profile id; ``merlin serve`` resolves the profile from the hardware and calls it too. The per-profile values come
from ``tools/merlin/profiles/*.json`` (registry.py); the family argv shapes (Flash-Next, 27B, Super VL, Ornith) and the
shared start-up logic (toolchain and CUDA_HOME default, build-product check, PLE readiness, image cap, topology
selection) live here, once.

Standard library only (Python >= 3.10); no GPU needed until ``vllm`` starts. ``SERVE_PRINT_ENV_AND_EXIT=1`` prints
the final platform decision and the vllm flags instead of starting the server (test hook).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import ipaddress
import json
import os
import platform
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_build as NB  # noqa: E402
import kv_disk as KD  # noqa: E402
import ple_store as PS  # noqa: E402
import packcheck  # noqa: E402
import registry as R  # noqa: E402
import context_size as C  # noqa: E402
import hy41_lane as H41  # noqa: E402
import muse_rows  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

# checkpoint name -> (registry model, recipe directory)
CHECKPOINTS: dict[str, tuple[str, str]] = {
    "flash-next": ("flash-next", "models/flash-next"),
    "swift1.5": ("flash-next", "models/swift1.5"),
    "swift1.5-huihui": ("flash-next", "models/swift1.5-huihui"),
    "qwen4-35b-a3b": ("flash-next", "models/qwen4-35b-a3b"),  # rows fn-qwen4-35b-*
    "qwen4-35b-a3b-abliterated": ("flash-next", "models/qwen4-35b-a3b-abliterated"),  # clone of qwen4-35b-a3b: rows fn-qwen4-35b-abliterated-*
    "qwen4-35b-a3b-thinkingcap": ("flash-next", "models/qwen4-35b-a3b-thinkingcap"),  # BottleCap AI ThinkingCap-Qwen4-35B-A3B on P3 recipe: rows fn-qwen4-35b-thinkingcap-*
    "27b": ("27b", "models/qwen38-27b"),
    "27b-thinkingcap": ("27b", "models/thinkingcap"),
    "nemotron-super-vl": ("svl", "models/nemotron-super-vl"),
    "ornith1.5": ("ornith", "models/ornith1.5"),
    "inkling2-mini": ("inkling2-mini", "models/inkling2-mini"),
}
FAMILY = {"flash-next": "flash-next", "27b": "27b", "svl": "svl", "ornith": "ornith",
          "hy4flash": "hy4flash", "inkling2-mini": "inkling2-mini",
          "nemochonk": "nemochonk",
          "muse-glimmer": "muse-glimmer"}
# launch.py-only checkpoints: no recipe folder of the kind CHECKPOINTS names (no models/<dir>/
# serve shims, one checksum list per pack instead: models/hy4flash/checkpoint.sha256 for the FP8 Engram pack and
# checkpoint-bf16.sha256 for the BF16 one). merlin serve / list / verify / pull / doctor take it by name through
# serve_cli.CHECKPOINTS; setup_cli enumerates CHECKPOINTS only, and offers it as its own choice (hy4_setup).
# Only the family is read.
LAUNCH_ONLY_CHECKPOINTS: dict[str, tuple[str, ...]] = {
    "hy4flash": ("hy4flash",),
    "hy4.1flash": ("hy4flash",),  # the same family and rows' settings, its own pack
    "nemochonk": ("nemochonk",),  # a Mistral-format folder, no recipe directory
    "muse-glimmer": ("muse-glimmer",),
}

# The full names on the built-in chat page, the base model first. The API name doesn't tell them apart: Swift 1.5
# answers to Flash-Next's.
MODEL_TITLE_ENV = "MERLIN_MODEL_TITLE"
MODEL_TITLES = {
    "flash-next": "Qwen3.8 Flash-Next",
    "swift1.5": "Qwen3.8 Flash-Next · Swift 1.5",
    "swift1.5-huihui": "Qwen3.8 Flash-Next · Swift 1.5 Huihui",
    "qwen4-35b-a3b": "Qwen4 35B-A3B",
    "qwen4-35b-a3b-abliterated": "Qwen4 35B-A3B · Abliterated",
    "qwen4-35b-a3b-thinkingcap": "Qwen4 35B-A3B · ThinkingCap",
    "27b": "Qwen3.8 27B",
    "27b-thinkingcap": "Qwen3.8 27B · ThinkingCap",
    "nemotron-super-vl": "Nemotron 3.5 Super VL 120B-A12B",
    "ornith1.5": "Ornith 1.5 122B-A10B",
    "inkling2-mini": "Inkling 2 Mini",
    "hy4flash": "Hy4 Flash",
    "hy4.1flash": "Hy4.1 Flash",
    "nemochonk": "NemoChonk Nano 95B-A7B",
    "muse-glimmer": "Muse Glimmer 1.5 30B",
}

# Family constants: values no profile or checkpoint has ever varied (the engine's CLI contract per family).
FN_GENERATION = '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0}'
CKPT_SCALES = "qsa_kv_scales.json"  # Flash-Next family: a checkpoint's own FP8 KV scales, next to its weights
VERIFIED_MARKER = ".merlin-verified.json"  # written by ./setup.sh and merlin pull after hashing every file (setup_cli)
FN_CHAT_TEMPLATE = "models/qwen38-27b/templates/froggeric-qwen-v22.5.jinja"  # shared with 27B / ThinkingCap
# The recipe's template for an official Qwen 4 checkpoint that ships no Jinja template (a
# native-only one): the Qwen4Exp checkpoint template with Qwen 4's thinking switches (thinking, reasoning_effort=off)
QWEN4_CHAT_TEMPLATE = "models/flash-next/templates/qwen4-chat.jinja"
QWEN4_COMPAT_DIR = "tokenizer-compat"  # an official Qwen 4 checkpoint's Hugging Face tokenizer + Jinja template
QWEN4_REASONING_EFFORT = "high"  # the Qwen 4 lanes' served default
QWEN4_ABLITERATED = "qwen4-35b-a3b-abliterated"  # huihui-ai/Huihui-Qwen4-35B-A3B-abliterated on our rotated W4A16 recipe: a clone of qwen4-35b-a3b
# A local folder of the Huihui pack is named by a distinctive shipped file, not by a marker: the Huihui pack has the vanilla pack's
# architecture and shapes (the FP8 packs' config.json is byte for byte the same), but ships a top-level merges.txt (the BPE merges; the vanilla pack keeps its tokenizer files only under
# tokenizer-compat/). The folder is the Huihui pack when the sha256 of that top-level file is the one in the shipped list
# models/qwen4-35b-a3b-abliterated/checkpoint.sha256 (and in the BF16-PLE list: the PLE variant changes no tokenizer file).
# merges.txt is the most stable of the four such files (chat_template.jinja, tokenizer.json, vocab.json, merges.txt): nobody edits it,
# and it is small enough to hash on every serve and verify (tokenizer.json is tens of MB; a chat template is edited by users).
ABLITERATED_MARKER_FILE = "merges.txt"
ABLITERATED_MARKER_SHA256 = "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd"
# Every PUBLISHED Huihui pack is told apart by the sha256 of a small top-level file that its checksum list carries and the
# vanilla lists never do; any one match names the Huihui lane. The R3 pack, a pack the Merlin builder makes from the Huihui source
# (it copies every non-weight file of the source over) and a plain Hugging Face Huihui folder carry the top-level merges.txt. The
# older published packs (3.0.2.6, the main and ple-bf16 revisions) have no top-level merges.txt but their own scale table and
# QUANT-NOTE.json (vanilla's table is 73fa53f813ee).
ABLITERATED_PACK_SIGNATURES = (
    ("qsa_kv_scales.json", "984cfb63cc82c488fc79d783fdf3b18b65f2c653dfa1de7ecb6e37c9fa11b1e9"),
    ("QUANT-NOTE.json", "911cebeb0e99039a110e382d6fd7ffeb3698bc0b4c89fdc674ef25b3baa40bc2"),
    (ABLITERATED_MARKER_FILE, ABLITERATED_MARKER_SHA256),
)
# The vanilla pack's own top-level tokenizer_config.json (the R3 Huihui pack ships Qwen's instead, 316eca80). A folder with this
# file and no Huihui signature is positively the vanilla pack; a folder with neither is unknown and is named with a warning.
VANILLA_PACK_TOKENIZER_CONFIG_SHA256 = "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"
QWEN4_THINKINGCAP = "qwen4-35b-a3b-thinkingcap"  # bottlecapai/ThinkingCap-Qwen4-35B-A3B on Merlin's P3 rotated W4A16 recipe
THINKINGCAP_SOURCE_REVISION = "debbacbf319359d7ba2ec924da7dce4d4ffe44cf"  # pinned HF source commit (Apache-2.0)
# ThinkingCap pack signatures (filename, 64-hex sha256): TC's own calibrated qsa_kv_scales.json (the vanilla
# pack's is 73fa53f813ee, the Huihui pack's 984cfb63cc82), because HF publication strips QUANT-NOTE.json. Local builds are
# also identified by QUANT-NOTE.json / qsa_kv_scales.provenance.json.
THINKINGCAP_PACK_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("qsa_kv_scales.json", "7abedad8f81d44ac264e689e0ee00028ff3201c92dc3c711bb8e38b07b195be3"),
)
# flash-next.json checkpoints that are Qwen 4 (rows fn-qwen4-35b-*, fn-qwen4-35b-abliterated-* and fn-qwen4-35b-thinkingcap-*)
QWEN4_CHECKPOINTS = frozenset({"qwen4-35b-a3b", QWEN4_ABLITERATED, QWEN4_THINKINGCAP})
QWEN4_35B_A3B_RECIPE = "qwen4-35b-a3b"
QWEN4_ABLITERATED_SCALES = "models/qwen4-35b-a3b-abliterated/scales/qsa_kv_scales.json"  # the Huihui pack's table: a byte copy of the vanilla one, sha256 73fa53f813ee
QWEN4_THINKINGCAP_SCALES = "models/qwen4-35b-a3b-thinkingcap/scales/qsa_kv_scales.json"  # TC's own calibrated QSA table, sha256 7abedad8f81d (the pack carries the same bytes)
QWEN4_35B_A3B_SCALES = "models/qwen4-35b-a3b/scales/qsa_kv_scales.json"  # the pack's table, in the tree
QWEN4_MAX_TP = 4  # TP4 needs the TP4 Marlin scale permutation fix; TP4 with EP off passed GSM8K-300 against TP2 x PP2 on 4 x RTX 3090. Above 4 is not supported.
QWEN4_TP_REFUSAL = ("Qwen4-35B-A3B with tensor parallel > 4 has never run; "
                    "use TP4 (expert parallelism off) or TP2 with pipeline parallel")
QWEN4_EP_TP4_REFUSAL = ("Qwen4-35B-A3B with tensor parallel > 2 and expert parallelism on has no row; use a TP4 row with "
                        "expert parallelism off (fn-qwen4-35b-quad-3090-tp4 and the other *-tp4 rows: --tp 4 or "
                        "--profile, with no --enable-expert-parallel), or TP2 with pipeline parallel")


def qwen4_tp_refusal(tp: Any) -> str | None:
    """The refusal text for a Qwen4-35B-A3B launch at tensor parallel above 2 (``tp`` an int or its text), else None."""
    try:
        n = int(str(tp).strip())
    except ValueError:
        return None  # not a number: the engine's own argument check refuses it
    return f"tensor parallel {n}: {QWEN4_TP_REFUSAL}" if n > QWEN4_MAX_TP else None
FN_KERNEL_CONFIG = '{"qsa_warmup_use_serving_bounds":true,"reuse_gdn_prefill_warmup":true,"persist_triton_autotune":true}'
FN_UNSET = (
    "VLLM_PLE_CPU_OFFLOAD VLLM_PLE_TEST_FAULT VLLM_PLE_TEST_FAULT_GATE VLLM_PLE_TEST_FAULT_LOG "
    "VLLM_QSA_KV_CLIP_COUNT VLLM_E2_MEMSTATS VLLM_E2_MEMSTATS_DIR VLLM_PLE_PROGRESS_DEADLINE_S PYTORCH_CUDA_ALLOC_CONF"
).split()
B27_INDUCTOR = '{"test_configs.force_filter_reduction_configs":true,"dynamic_scale_rblock":false}'
B27_GENERATION = FN_GENERATION
# Ornith 1.5: sampling comes from the checkpoint's generation_config (T 0.6 / top_p 0.95 / top_k 20); only the penalties are set
ORN_GENERATION = '{"presence_penalty":0.0,"repetition_penalty":1.0}'
ORN_KERNEL_CONFIG = '{"reuse_gdn_prefill_warmup":true,"persist_triton_autotune":true}'
ORN_KERNEL_CONFIG_NOT_SM86 = '{"reuse_gdn_prefill_warmup":true}'  # the engine refuses persisted autotune off sm_86
# Flash-Next host memory: the ~48 GiB n-gram table + ~4.2 GiB pinned embeddings per server.
FN_RAM_QUALIFIED_KB = 96468992  # 92 GiB MemTotal floor for the qualified 96 GB class, allowing kernel reservations
FN_RAM_FLOOR_KB = 72351744  # ~69 GiB resident floor (its PLE-table term is the FP8 one: preflight.FN_PLE_TABLE_GIB)
# From a capped-host check on the reference host for an earlier release (systemd scope memory.max, swap 0, KV RAM
# cache off): 64 GiB was killed at boot, 72 and 76 GiB booted and passed 262K identity + needle, so the floor lies in
# (64, 72]; 72 GiB is the tested minimum. Re-check after changes that move host memory.
FN_RAM_TESTED_MIN_GIB = 72
# The FP8 table term inside FN_RAM_FLOOR_KB (preflight.FN_PLE_TABLE_GIB): a checkpoint with a PLE_OPT_IN_TABLES table
# (INT6 g32, --ple int6) swaps it for that table's size; the floor and its other terms are unchanged.
FN_PLE_FP8_GIB = 47.68
FN_SHM_MIN_KB = 1048576
FN_KV_HOST_TIER = "MERLIN_KV_HOST_TIER_GIB"  # host-RAM KV tier, GiB per rank (engine knob; merlin serve --kv-ram-cache sets it)
# The KV RAM cache ships as experimental on the Flash-Next family.
FN_KV_TIER_EXPERIMENTAL = ("WARNING: KV RAM cache on Flash-Next is experimental: a session evicted under heavy "
                           "concurrent prefill may recompute (output identical)")
# The 27B KV RAM cache (TP1 / TP2 / TP4, ThinkingCap, no-P2P twins) is experimental as well.
KV_TIER_EXPERIMENTAL_27B = ("WARNING: KV RAM cache on the 27B is experimental: a session evicted under heavy "
                            "concurrent prefill may recompute (output identical)")
FN_MARLIN_MOE_CFG = "MERLIN_MARLIN_MOE_CFG"  # per-shape Marlin MoE kernel choice; the engine parses it (vllm/merlin/marlin_moe_cfg.py)
FN_PREFILL_JIT_WARMUP = "MERLIN_PREFILL_JIT_WARMUP"  # prefill/serving-shape JIT warm-up registry; the engine reads it
# Host-placement / PLE-warm opt-ins, all off by default; the engine reads them (vllm/merlin/envs.py).
FN_HOST_SWITCHES = ("MERLIN_PINNED_UVA_EXACT", "MERLIN_HOST_MEM_SUBTRACT_CMA")  # 0 or 1
FN_PLE_WARM_THREADS = "MERLIN_PLE_WARM_THREADS"  # whole number: 0 = the base warm, N >= 1 = bounded warm done before READY
# --ple-store disk residency, 0 or 1: MERLIN_PLE_KEEP (unset = on for the BF16 table), MERLIN_PLE_MLOCK (off).
FN_PLE_KEEP_SWITCHES = ("MERLIN_PLE_KEEP", "MERLIN_PLE_MLOCK")
FN_LPT_DEFAULT = "512"  # Flash-Next --long-prefill-token-threshold default; LPT=0 = off
# Flash-Next prefill runs (vllm/merlin/prefill_runs.py), on by default; PREFILL_RUNS=0 = off. The decode share and the
# per-step cost constants were measured on fn-quad-3090 (A/B runs, 2026-11-11); the other rows use the same values, except
# that SPEC=dflash2 takes the DFlash2 tuple the profile carries (base.spec_tick_costs), at the chunk it was measured at.
FN_PREFILL_RUNS = "VLLM_MERLIN_PREFILL_RUNS"
FN_PREFILL_RUNS_SHARE = "0.30"
FN_PREFILL_RUNS_LAUNCHER = (FN_PREFILL_RUNS, "VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS")  # set by the launcher only
FN_PREFILL_RUNS_TICK_COSTS = "VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS"
FN_PREFILL_RUNS_TUNABLES = ("VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE", "VLLM_MERLIN_PREFILL_RUNS_CHUNKS",
                            FN_PREFILL_RUNS_TICK_COSTS)  # an exported value passes through, with a note
FN_PREFILL_RUNS_IDLE = "VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS"  # wider steps while nobody decodes, opt-in
FN_PREFILL_BALANCE = "VLLM_MERLIN_PREFILL_BALANCE"
# Static cold-expert offload: profile path + optional layer / hot-fraction overrides; vllm/merlin/cold_experts_plan.py
FN_COLD_EXPERTS = ("MERLIN_COLD_EXPERTS", "MERLIN_COLD_EXPERTS_LAYERS", "MERLIN_COLD_EXPERTS_HOT_FRAC")
# Expert hot-count counter (diagnostic, off unless MERLIN_EXPERT_HOT_COUNTS names an output path): passed through the
# MERLIN_ strip verbatim so a skew-capture run boots with the counter on.
FN_HOT_COUNTS = ("MERLIN_EXPERT_HOT_COUNTS", "MERLIN_EXPERT_HOT_MMAX", "MERLIN_EXPERT_HOT_POLL_S", "MERLIN_EXPERT_HOT_WINDOW_STEPS",
                 "MERLIN_EXPERT_HOT_WINDOWS")
# Cold-expert batched promotion + bounded GPU prefill staging (vllm/merlin/cold_stage.py), default OFF. On, it is
# a deliberate MERLIN_ knob like the offload it rides on: the stage knobs, and on Flash-Next (which strips every other
# MERLIN_ export) the adaptive-hot tunables the promotion reads, pass through.
FN_COLD_STAGE = (
    "MERLIN_COLD_STAGE",
    "MERLIN_COLD_STAGE_MB",
    "MERLIN_COLD_STAGE_MIN_HITS",
    "MERLIN_COLD_STAGE_MIN_TOKENS",
    "MERLIN_COLD_STAGE_BURST",
)
FN_COLD_ADAPTIVE = (
    "MERLIN_COLD_EXPERTS_ADAPTIVE",
    "MERLIN_COLD_EXPERTS_ADAPTIVE_PERIOD",
    "MERLIN_COLD_EXPERTS_ADAPTIVE_SWAPS",
    "MERLIN_COLD_EXPERTS_ADAPTIVE_WINDOW",
    "MERLIN_COLD_EXPERTS_ADAPTIVE_MARGIN",
    "MERLIN_COLD_EXPERTS_ADAPTIVE_MMAX",
)
# Row words that drive the MTP drafter only (four-card draft head)
FN_MTP_ONLY_ENV = ("VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD", "VLLM_MERLIN_DRAFT_HEAD_KERNEL",
                   "MERLIN_FOUR_CARD_DRAFT_GRAPHS", "MERLIN_FOUR_CARD_HEAD_PP_COMM",  # both work on that head
                   "MERLIN_SPEC_COUNTS_ON_HOST")  # counts plain MTP drafts
# The memory settings fn-quad-3090's KV pin was measured with: under SPEC=dflash2 or SPEC=none a row
# with the four-card draft head keeps the launcher's defaults for them. DFlash2 takes them with more context than usual: with
# score buffers of 256 MiB a 1M start ran out of memory under eight requests (2026-12-27).
FN_HEAD_ROW_POOL_WORDS = ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "VLLM_E2_QSA_LOGITS_GRANULE_MB", "PYTORCH_CUDA_ALLOC_CONF")
# These rows take the same settings with more context than usual only, under every drafter: the memory is short there by
# calculation, and on an older build the allocator setting made TP4 12 to 27 % slower.
FN_LONG_POOL_WORD_ROWS = ("fn-octo-3090-tp4pp2", "fn-swift1.5-octo-3090-tp4pp2", "fn-swift1.5-huihui-octo-3090-tp4pp2")
FN_POOL_WORD_VALUES = ("64", "64", "expandable_segments:True")
# MERLIN_COLD_EXPERTS values that mean off: the engine's OFF_VALUES (cold_experts_plan.py), held here so turning the
# offload off never needs the engine's sources; a CPU test keeps the two equal.
COLD_EXPERTS_OFF = ("", "0")
QWEN3_LITERAL_SPANS = "MERLIN_QWEN3_LITERAL_SPANS"  # Qwen3 parser literal spans (default on); the parser reads it
# Qwen4 parser: calls count only after </think> (engine default off); on for Qwen4-35B-A3B and both of its variants
QWEN4_CALLS_AFTER_THINK = "MERLIN_QWEN4_CALLS_AFTER_THINK"
QWEN4_CALLS_AFTER_THINK_ON = frozenset({"qwen4-35b-a3b", "qwen4-35b-a3b-abliterated", "qwen4-35b-a3b-thinkingcap"})
# DEBUG ONLY host-tier fault injection: fail the first N restore / demotion transfers per rank so a fault-injection
# test can drive the failed-transfer path (vllm/merlin/kv_host_tier_faults.py). Never for serving: passed only when nonzero and
# only with the tier on, with a loud note.
FN_KV_HOST_TIER_FAULTS = ("MERLIN_KV_HOST_TIER_FAIL_LOADS", "MERLIN_KV_HOST_TIER_FAIL_STORES")
# Debug one-rank faults (the NemoChonk lane reads them, other families strip them): the global ranks FAIL_LOADS
# applies to, a restore delay in ms and its ranks. Refused unless the tier is on, like the fault quotas.
FN_KV_HOST_TIER_FAULT_RANKS = ("MERLIN_KV_HOST_TIER_FAIL_LOADS_RANKS", "MERLIN_KV_HOST_TIER_LOAD_DELAY_MS",
                               "MERLIN_KV_HOST_TIER_LOAD_DELAY_RANKS")
# The host-tier pacing knobs and the debug census (vllm/merlin/kv_host_tier_writeback.GATE_ENVS + the census switch);
# passed through with the tier on only. The engine validates the integers; the census takes exactly 0 or 1. The
# admission flag (kv_host_tier_policy.admission_mode) takes a mode name, default off.
FN_KV_HOST_TIER_ADMISSION = "MERLIN_KV_HOST_TIER__ADMISSION"
FN_KV_HOST_TIER_ADMISSION_MODES = ("0", "off", "lru", "slru")
FN_KV_HOST_TIER_LOCK_PATH = "MERLIN_KV_HOST_TIER_LOCK_PATH"
FN_KV_HOST_TIER_CONTAINER_OK = "MERLIN_KV_HOST_TIER_CONTAINER_OK"
FN_KV_HOST_TIER_GATES = ("MERLIN_KV_HOST_TIER__COPY_CREDITS", "MERLIN_KV_HOST_TIER__ESCAPE_STEPS",
                         "MERLIN_KV_HOST_TIER__N_RESTORE", "MERLIN_KV_HOST_TIER__MAX_ASSEMBLING",
                         FN_KV_HOST_TIER_ADMISSION, "MERLIN_KV_HOST_TIER__COPY_CREDITS_D",
                         "MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB",
                         # Opt-in cap on distinct copy-source blocks (0 = off).
                         "MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS",
                         # The fallback-boundary switch: exactly 0 or 1 (0 = off).
                         "MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY",
                         # Shared row copied alone: 0 or 1 (unset = off).
                         "MERLIN_KV_HOST_TIER__SHARED_ROW_LONE",
                         # Debug raw-byte restore verification: exactly 0 or 1.
                         "MERLIN_KV_HOST_TIER__VERIFY_RESTORE",
                         # Duplicates-first host eviction: 0 or 1 (unset = on).
                         "MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST",
                         # Copies the GPU reuses next evicted last: 0 or 1 (unset = off).
                         "MERLIN_KV_HOST_TIER__EVICT_NEAR_DUPLICATES_LAST",
                         # Waiting-last host eviction: 0 or 1 (unset = on).
                         "MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST",
                         # Required keys guarded: 0 or 1 (unset = on).
                         "MERLIN_KV_HOST_TIER__GUARD_REQUIRED_KEYS",
                         # Restore start with seats full: 0 or 1 (unset = off).
                         "MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP",
                         # Restore credits per slot: 0 or 1 (unset = on).
                         "MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT",
                         # Restore seat hold: 0 or 1 (unset = off).
                         "MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD",
                         # Room-plan cap: eviction plans per write-back walk (0 = off).
                         "MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP",
                         # Room plan-ahead: 0 or 1 (unset = off).
                         "MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD",
                         # Seconds a rank waits for the host-wide arena lock (positive whole number).
                         "MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S",
                         # The host-wide lock file on storage every container shares,
                         # and the single-container acknowledgement (0 or 1) that keeps the /tmp lock.
                         FN_KV_HOST_TIER_LOCK_PATH, FN_KV_HOST_TIER_CONTAINER_OK)
FN_KV_HOST_TIER_CENSUS = "MERLIN_KV_HOST_TIER_CENSUS"
# Debug diagnosis log lines of the KV tiers (FGPC junctions, first turns, host eviction victims): passed through when 1.
FN_KV_TIER_DIAG = "MERLIN_KV_TIER_DIAG"
# Debug rejection-sampler residual counters and their per-rank JSON directory:
# passed through when the switch is 1.
SPEC_RESIDUAL_DIAG = "MERLIN_SPEC_RESIDUAL_DIAG"
SPEC_RESIDUAL_DIAG_OUT = "MERLIN_SPEC_RESIDUAL_DIAG_OUT"
FN_WORKLOAD_TILE = "MERLIN_FLASHINFER_WORKLOAD_TILE"  # the opt-in FlashInfer prefill tile; not used on Flash-Next
FN_QWEN35_EAGER = "MERLIN_QWEN35_EAGER"  # vLLM 0.35 eager path of the Qwen3.8-27B / Qwen3.5 lanes; not used on Flash-Next
# Every knob that is refused unless the tier is on: a layout pass that plans with the tier off leaves them out.
FN_KV_HOST_TIER_NEEDS_ON = (*FN_KV_HOST_TIER_FAULTS, *FN_KV_HOST_TIER_FAULT_RANKS, *FN_KV_HOST_TIER_GATES,
                            FN_KV_HOST_TIER_CENSUS)
# Every family: an SSE comment line (": keep-alive") every 15 s while a stream sends
# nothing (queued, a long prefill, between tokens), under the 30-60 s read timeouts of
# common proxies. The engine's own default is 0 (off); a
# trailing "--sse-keep-alive-interval 0" turns it off again (extra args come last, win).
SSE_KEEP_ALIVE_S = 15
# Ornith's non-special FIM added tokens, encoded as text in client
# content by sanitize_control_tokens (the engine copy is vllm/merlin/control_tokens.py ORNITH_FIM_CONTROL_TOKENS).
ORNITH_FIM_CONTROL_TOKENS = (
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
)
HOOK_VARS = (
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "VLLM_SKIP_P2P_CHECK", "VLLM_PP_LAYER_PARTITION",
    "NCCL_P2P_LEVEL", "NCCL_P2P_DISABLE", "NCCL_PROTO", "NCCL_ALGO", "VLLM_QSA_KV_SCALES",
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "VLLM_WSL2_ENABLE_PIN_MEMORY",
)
# The interconnect settings a profile's P2P mode decides. Every multi-card
# builder clears the whole set first and then sets its mode's values, so a variable exported in the caller's shell
# (an earlier P2P=off run, an A/B) can neither contradict the reported mode nor turn on IPC all-reduce.
P2P_COMM_VARS = (
    "NCCL_P2P_DISABLE", "NCCL_P2P_LEVEL", "NCCL_PROTO", "NCCL_ALGO", "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
)
# Opt-in switch enabling the four
# interconnect-independent host-sync flags on TP1 and no-P2P 27B rows.
HOST_SYNC_ALL_ROWS_ENV = "MERLIN_27B_HOST_SYNC_ALL_ROWS"
HOST_SYNC_27B_VARS = (
    "VLLM_DRAFT_BOUNDED_PLAN",
    "VLLM_GDN_DECODE_FASTPATH",
    "VLLM_GDN_SHARED_ALIGN_INDEX",
    "VLLM_TARGET_SEQ_LENS_ASYNC",
)
# Rows that start with the switch on unless the caller sets it; one behind a "#" still waits for its box run.
HOST_SYNC_DEFAULT_ROWS: tuple[str, ...] = (
    # "27b-tp1-3090",  # stays off: measured, no gain on one card
    "27b-tp2-3090-nop2p",
    # "27b-tp4-3090-nop2p",  # stays off: this row has no run of its own
)
# VLLM_SERVER_DEV_MODE registers vllm's dev routers (/collective_rpc, sleep,
# cache reset) outside the API-key prefixes; an inherited value is dropped unless this launcher knob is exactly 1.
DEV_MODE_OPT_IN = "MERLIN_ALLOW_SERVER_DEV_MODE"


def _clear_comm_env(env: dict[str, str]) -> dict[str, str]:
    """Pop every P2P_COMM_VARS entry; return the inherited values."""
    return {v: env.pop(v) for v in P2P_COMM_VARS if v in env}


def _comm_note(inherited: dict[str, str], env: dict[str, str], mode: str | None, skip: tuple[str, ...] = ()) -> str | None:
    """A note naming the inherited interconnect settings the profile's mode replaced or dropped."""
    changed = [f"{v}={inherited[v]!r}" for v in P2P_COMM_VARS
               if v in inherited and v not in skip and env.get(v) != inherited[v]]
    if not changed:
        return None
    return (f"note: inherited {', '.join(changed)} not used: the profile's P2P={mode} mode sets the NCCL / IPC "
            "environment")


# Exit code of a deliberate refusal: the launcher or `merlin serve` rejected the configuration (an unqualified row or
# flag combination, a knob out of range, a geometry or qualification gate) before loading anything. The same inputs
# refuse again, so a supervisor must not restart it: systemd's RestartPreventExitStatus=78 (docs/SETUP.md, "Running
# under systemd"). 78 is EX_CONFIG from sysexits.h; it collides with no code the launcher, Python, argparse (2) or
# vLLM (1) uses. Transient failures (port in use, lock held, tree or toolchain missing, host RAM short, file errors)
# keep their own codes, 1 and 2.
EXIT_CONFIG_REFUSED = 78
REFUSAL_NOTE = "this is a configuration refusal; restarting will not help"


def refusal_text(msg: object) -> str:
    """``msg`` with the restart note on a last line of its own; the message text is kept as is (once only)."""
    text = str(msg)
    if REFUSAL_NOTE in text:
        return text
    note = f"{REFUSAL_NOTE} (exit {EXIT_CONFIG_REFUSED})"
    return f"{text}\n{note}" if text else note


class LaunchError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(refusal_text(msg) if code == EXIT_CONFIG_REFUSED else msg)
        self.code = code


class ConfigRefusal(LaunchError):
    """A deliberate refusal of the configuration (exit EXIT_CONFIG_REFUSED): retrying cannot help."""

    def __init__(self, msg: str):
        super().__init__(msg, EXIT_CONFIG_REFUSED)


@dataclass
class Plan:
    model: str
    checkpoint: str  # checkpoint name
    profile: dict[str, Any]
    ckpt: str  # checkpoint directory
    env: dict[str, str]
    args: list[str]  # the vllm flags between the checkpoint and the extra args
    extra: list[str]
    repo: Path
    venv: str
    tree: str | None
    cache_root: str
    status: str
    p2p_mode: str | None = None
    prefix: list[str] = field(default_factory=list)  # topology launch prefix (numactl ...), selector on only
    notes: list[str] = field(default_factory=list)  # stderr notes produced while resolving defaults
    files: list[tuple[str, str]] = field(default_factory=list)  # (path, refusal message) checked before exec
    scales_recipe: str | None = None  # Flash-Next: the checkpoint name whose recipe FP8 KV scales are in use
    topo: dict[str, Any] = field(default_factory=dict)  # Flash-Next: AUTO_TOPO decision inputs
    caller_env: dict[str, str] = field(default_factory=dict)  # the environment as the caller gave it
    engram: str | None = None  # Hy4 Flash: the Engram table variant served (fp8 or bf16, the ENGRAM knob)
    numa: list[str] = field(default_factory=list)  # ``numactl --interleave=all`` on a multi-node host (see numa_decision)
    off_recipe: list[str] = field(default_factory=list)  # extra flags that replace a value the row was qualified with

    @property
    def family(self) -> str:
        return FAMILY[self.model]

    def argv(self) -> list[str]:
        # the topology selector's numactl (--physcpubind/--preferred) is a placement choice of its own: it replaces
        # the interleave prefix, never nests under it
        return [*(self.prefix or self.numa), f"{self.venv}/bin/vllm", "serve", self.ckpt, *self.args, *self.extra]


# NUMA (GitHub discussion #56): on a host with more than one NUMA node holding memory, the engine's host-RAM tables
# (PLE, n-gram) sit on whichever node touched them first and the far cards read them across the socket link. Starting
# the engine under ``numactl --interleave=all`` spread them over every memory controller: +2-7 % decode, prefill
# unchanged, on a cross-NUMA 2x A30 host. The launcher does it by itself when it can; MERLIN_NUMA_INTERLEAVE=0 opts
# out and =1 forces it (and fails when numactl is missing).
NUMA_ENV = "MERLIN_NUMA_INTERLEAVE"
NUMA_NODE_ROOT = "/sys/devices/system/node"
NUMA_CPU_ONLINE = "/sys/devices/system/cpu/online"
NUMA_MAPS = "/proc/self/numa_maps"
NUMA_INTERLEAVE_PREFIX = ["numactl", "--interleave=all"]


def _int_list(text: str) -> list[int] | None:
    """``0-3,8,10-11`` (a kernel cpu or node list) as sorted ids; None when malformed. An empty list is []."""
    out: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        lo, dash, hi = part.partition("-")
        if not (lo.isascii() and lo.isdigit() and (not dash or (hi.isascii() and hi.isdigit()))):
            return None
        a, b = int(lo), int(hi) if dash else int(lo)
        if b < a or b - a > 1 << 16:
            return None
        out.update(range(a, b + 1))
    return sorted(out)


def numa_nodes(root: str | None = None, read: Callable[[str], str | None] | None = None,
               listdir: Callable[[str], list[str] | None] | None = None) -> list[int]:
    """The NUMA nodes of this host that hold memory: node ids from ``<root>/online`` (else the ``node<N>`` folders),
    each kept when its ``meminfo`` reports ``MemTotal`` above 0. CPU-only nodes do not count; [] when the host has no
    NUMA information (not Linux, no CONFIG_NUMA). ``read`` / ``listdir`` stand in for the file system (preflight's
    probe passes its own, so a fake /sys tree reads the same way)."""
    root = NUMA_NODE_ROOT if root is None else root
    read = _read_text if read is None else read
    ids = _int_list(read(f"{root}/online") or "")
    if not ids:
        try:
            names = listdir(root) if listdir is not None else os.listdir(root)
        except OSError:
            names = None
        ids = sorted(int(m.group(1)) for n in names or [] if (m := re.fullmatch(r"node(\d+)", n)))
    out = []
    for n in ids:
        m = re.search(r"(?m)^Node\s+\d+\s+MemTotal:\s+(\d+)\s*kB", read(f"{root}/node{n}/meminfo") or "")
        if m and int(m.group(1)) > 0:
            out.append(n)
    return out


def numa_caller_placement(maps_path: str | None = None, online_path: str | None = None, affinity: set[int] | None = None) -> str | None:
    """What the caller's own ``numactl`` / ``taskset`` already did to this process, or None when nothing is set: a
    memory policy other than the default (``numactl --interleave/--membind/--preferred``, shown by the kernel in the
    first line of numa_maps) or a CPU affinity narrower than the online CPUs (``taskset``, ``--physcpubind``,
    ``--cpunodebind``). Both are inherited through exec, so they show on this process although numactl is not in the
    process tree."""
    policy = re.match(r"\S+\s+(\S+)", (_read_text(NUMA_MAPS if maps_path is None else maps_path) or "").partition("\n")[0])
    if policy and policy.group(1) not in ("default",):
        return f"a memory policy ({policy.group(1)})"
    cpus = _int_list(_read_text(NUMA_CPU_ONLINE if online_path is None else online_path) or "")
    if affinity is None:
        try:
            affinity = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            return None
    if cpus and affinity and not set(cpus) <= set(affinity):
        return f"a CPU affinity ({len(affinity)} of {len(cpus)} CPUs)"
    return None


def _numactl_error(path: str) -> str | None:
    """Why ``numactl --interleave=all`` cannot run here, or None when it can: a container whose seccomp profile
    blocks set_mempolicy (Docker's default without ``--cap-add SYS_NICE``) makes numactl exit before the engine
    starts, so the launcher asks once with a command that does nothing."""
    try:
        r = subprocess.run([path, *NUMA_INTERLEAVE_PREFIX[1:], "true"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as e:
        return str(e) or type(e).__name__
    if r.returncode == 0:
        return None
    return ((r.stderr or r.stdout).strip().splitlines() or [f"exit {r.returncode}"])[0]


@dataclass
class NumaDecision:
    nodes: list[int]  # the nodes holding memory
    mode: str  # "single", "off", "interleave", "caller", "no-numactl", "refused"
    prefix: list[str] = field(default_factory=list)  # the argv prefix when mode is "interleave"
    note: str | None = None  # the plan note ("warning: ..." when numactl is missing); None on a single-node host


def numa_decision(environ: dict[str, str], root: str | None = None, which: Callable[..., str | None] | None = None,
                  placement: str | None | bool = True, nodes: list[int] | None = None) -> NumaDecision:
    """Whether the engine starts under ``numactl --interleave=all``. ``placement``: True reads the caller's placement
    from this process (numa_caller_placement), a string or None stands in for it; ``nodes`` replaces the read of
    the host's NUMA nodes (preflight's probe has them already). Raises LaunchError for a
    MERLIN_NUMA_INTERLEAVE other than 0 or 1, and for =1 without numactl."""
    raw = (environ.get(NUMA_ENV) or "").strip()
    if raw not in ("", "0", "1"):
        raise ConfigRefusal(f"{NUMA_ENV}={raw!r}: expected 0 (never interleave) or 1 (force it on); unset leaves it to the "
                            "launcher, which interleaves when more than one NUMA node holds memory")
    nodes = numa_nodes(root) if nodes is None else nodes
    n = len(nodes)
    word = f"{n} node" + ("" if n == 1 else "s")
    if raw == "0":
        return NumaDecision(nodes, "off", [], f"NUMA: {word}, interleave off ({NUMA_ENV}=0)" if n > 1 else None)
    if n <= 1 and raw != "1":
        return NumaDecision(nodes, "single")
    found = (shutil.which if which is None else which)("numactl", path=environ.get("PATH") or None)
    if not found:
        if raw == "1":
            raise ConfigRefusal(f"{NUMA_ENV}=1 asks for numactl --interleave=all but numactl is not on PATH; install it "
                                "(apt install numactl, dnf install numactl) or unset the variable")
        return NumaDecision(nodes, "no-numactl", [], (
            f"warning: NUMA: {n} nodes hold memory but numactl is not installed, so the engine's host-RAM tables stay on "
            "one node's memory controller. Interleaving them over every node measured +2-7 % decode on a cross-NUMA "
            "2x A30 host with prefill unchanged (GitHub discussion #56). Install it with `apt install numactl` "
            f"(`dnf install numactl`), or set {NUMA_ENV}=0 to silence this; continuing without it"))
    caller = numa_caller_placement() if placement is True else (placement or None)
    if caller:
        return NumaDecision(nodes, "caller", [], f"NUMA: {word}, {caller} is already set on the launcher, so engine "
                            "memory is not interleaved (the caller's numactl / taskset is kept, not wrapped again)")
    why = _numactl_error(found)
    if why:
        if raw == "1":
            raise ConfigRefusal(f"{NUMA_ENV}=1: numactl --interleave=all does not run here ({why}); in a container add "
                                "--cap-add SYS_NICE, or unset the variable")
        return NumaDecision(nodes, "refused", [], (
            f"warning: NUMA: {n} nodes hold memory but numactl --interleave=all does not run here ({why}); the engine "
            f"starts without it (in a container, --cap-add SYS_NICE allows it; {NUMA_ENV}=0 silences this)"))
    forced = " (forced)" if raw == "1" else ""
    return NumaDecision(nodes, "interleave", list(NUMA_INTERLEAVE_PREFIX),
                        f"NUMA: {word}, engine memory interleaved{forced} (numactl --interleave=all; {NUMA_ENV}=0 turns it off)")


# PLE table formats besides the shipped FP8 (text_config.ple_embedding_dtype -> table GiB in the offload process).
# INT6 g32 is the `--ple int6` opt-in table (the route for smaller hosts): a checkpoint carrying it boots without a
# test switch. merlin serve / setup refuse --ple int6 where its pack is not available (setup_cli.int6_reason). The
# BF16 reference and INT8-row tables are test tables, never shipped: launch refuses them unless
# MERLIN_PLE_TEST_TABLE names the checkpoint's exact format.
PLE_OPT_IN_TABLES = {"int6_g32": 38.74}
PLE_TEST_TABLES = {"bfloat16": 95.37, "int8_row": 48.28}


def ple_store_of(env: dict[str, str]) -> str:
    """PLE_STORE (``--ple-store``): PLE / Hy4 Engram storage, ram (default) or disk."""
    store = env.get(PS.STORE_ENV) or "ram"
    if store not in PS.STORES:
        raise ConfigRefusal(f"{PS.STORE_ENV}={store!r}: use ram or disk")
    return store


def ple_table_gib(ple: str | None, cfg: dict[str, Any] | None = None) -> float:
    """Host RAM of the checkpoint's PLE table (``ple_embedding_dtype``), the figure the RAM floor counts: the opt-in
    and test tables at their own size, the FP8 default otherwise, each scaled to the checkpoint's own table shape
    (``cfg``, its config.json: Qwen4-35B-A3B's FP8 table is 19.07 GiB, not Flash-Next's 47.68; qwen4-day1)."""
    scale = ple_fp8_gib_of_config(cfg) / FN_PLE_FP8_GIB
    gib = {**PLE_OPT_IN_TABLES, **PLE_TEST_TABLES}.get(ple or "", FN_PLE_FP8_GIB)
    if scale != 1 and ple == "bfloat16":
        rows, width = ple_table_rows(cfg)  # the BF16 table from its real shape: 2 bytes per element
        return round(rows * width * 2 / 2**30, 2)
    return gib if scale == 1 else round(gib * scale, 2)
# Flash-Next-family checkpoints whose FP8 PLE shards are the INT6 pack's but whose INT6 boot failed a quality gate:
# refused with the reason by merlin serve / setup / pull (setup_cli.int6_reason) and here, so a recipe shim or a
# hand-built overlay cannot boot one either.
PLE_INT6_UNQUALIFIED = {"swift1.5-huihui": "its MTP acceptance with the INT6 table falls below the qualification bar"}
# The checkpoints whose FP8 PLE shards the family's BF16 PLE pack replaces: --ple bf16 /
# PLE_TABLE=bf16 serves the overlay setup builds over the FP8 checkpoint (setup_cli.bf16_reason re-checks the shard hashes)
PLE_BF16_MODELS = ("flash-next", "swift1.5", "swift1.5-huihui")


def int6_unqualified_reason(checkpoint: str | None) -> str | None:
    """The refusal for an INT6 PLE table on ``checkpoint``, or None when INT6 is not refused for it."""
    if checkpoint in PLE_INT6_UNQUALIFIED:
        return f"INT6 PLE is not qualified for {checkpoint}: {PLE_INT6_UNQUALIFIED[checkpoint]}; serve it with --ple fp8"
    return None
# The reduced MTP draft vocabulary (REDUCED_DRAFT_VOCAB / DRAFT_VOCAB) is gone: a value in the environment is refused
# rather than ignored, so a stale shell cannot believe it is serving a reduced head.
REDUCED_DRAFT_VOCAB_REMOVED = "reduced draft vocabulary was removed in Merlin 3.0.1; the MTP drafter uses the full vocabulary"

RETIRED_KNOBS = {  # read by nothing; a value in the environment is a stale shell, say so
    "VLLM_E2_GUARD_IDLE": "guard idle parking is built in (v2.5.2)",
    "VLLM_E2_PLE_PULL_TRANSPORT": "the pull transport is the only PLE transport",
    "VLLM_E2_SIDE_CACHE_LAYOUT": "the side-cache layout is always on",
    "VLLM_E2_MAMBA_RETAIN_CHECKPOINT": "checkpoint retention is always on",
    "VLLM_MROPE_CACHE_1X": "the 1x M-RoPE cache is automatic for images",
    "VLLM_SPEC_DRAFT_UNDER_TARGET_TOPK": "removed in Merlin 3.0.1; it was off by default and measured slower",
    "MERLIN_QWEN4_TAIL_GRAPH": "removed in Merlin 3.0.3.2; it was off by default and gave no measured gain",
}
# MERLIN_ engine opt-outs that merlin serve / setup must not strip (the engine validates the value itself).
FN_ENGINE_PASSTHROUGH = (
    "MERLIN_QWEN4_HC_FUSED", "MERLIN_QWEN4_HC_PREFILL_FUSED", "MERLIN_SM86_SKINNY_GEMM", "MERLIN_QWEN4_GDN_BA_OVERLAP", "MERLIN_QWEN4_MOE_ALIGN_FUSED", "MERLIN_QWEN4_QSA_SPARSE_PREFILL", "MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER", "MERLIN_DFLASH_NO_BLOCK_DROP", "MERLIN_SAMPLED_VERIFY_EXACT_MASK",
    "MERLIN_QWEN4_GDN_W8_SMALLM",  # qwen4-gdn-w8-smallm
    "MERLIN_HOST_METADATA_REUSE",  # host-metadata-reuse: one indexer split per step, no unused Mamba metadata, default 0
    "MERLIN_HUMMING_FULL_K", "MERLIN_HUMMING_EP_INDEXED",  # humming-p0-guards
    "MERLIN_FA2_TRITON_SPLITKV", "MERLIN_DFLASH_SM86_LINEAR",
    "MERLIN_FOUR_CARD_HEAD_PP_COMM",  # four-card-head-pp-comm: draft head on the PP group's communicator, default 0
    "MERLIN_QWEN4_SUFFIX_DRAFT", "MERLIN_QWEN4_SUFFIX_WIDE", "MERLIN_QWEN4_DFLASH_ADAPTIVE_W",
    "MERLIN_QWEN4_STEP_MS", "MERLIN_QWEN4_WIDTH_SWEEP",
    "MERLIN_QWEN4_QSA_V_HEADROOM",  # qwen4-qsa-v-headroom
    "MERLIN_QWEN4_HC_SM8X_DOWN", "MERLIN_QWEN4_HC_SM8X_SMALL_M",  # qwen4-hc-sm8x (opt-in)
    "MERLIN_QWEN4_HCSP_DECODE_TUNE", "MERLIN_QWEN4_HCSP_DECODE_TUNE_TOKENS",  # qwen4-hcsp-decode-tune (opt-in)
    "MERLIN_QWEN4_PLE_GPU_READY",  # qwen4-ple-gpu-ready
    "MERLIN_MOE_TIGHT_WORKSPACE",  # moe-tight-workspace: MoE activation cache at its real width, default 0
    "MERLIN_QWEN4_SPARSE_VERIFY_LOGITS",  # qwen4-sparse-verify
    "MERLIN_FOUR_CARD_DRAFT_GRAPHS",  # fn-draft-graphs: draft graphs with the four-card head, default 0
    # qwen4-qsa-prefill-split / qwen4-qsa-prefill-fused-topk
    "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT", "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT_MIN_LEN", "MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK",
    "MERLIN_QWEN4_QSA_INDEXER_DIGEST_DIR",  # selection digests for the identity check
    "MERLIN_QWEN4_HCSP_PREFILL", "MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS", "MERLIN_QWEN4_HCSP_PREFILL_PP",  # qwen4-hcsp-prefill (on by default on the 2 x 3090 Qwen4 rows)
    "MERLIN_QWEN4_FINAL_LAYER_KV",  # qwen4-final-layer-kv: prompt chunks nobody reads, default 0
    # q4-sm86-kernels
    "MERLIN_QWEN4_SM86_GDN_PREFILL", "MERLIN_QWEN4_SM86_QSA_DECODE", "MERLIN_QWEN4_QSA_E4M3_FOLD", "MERLIN_QWEN4_QSA_PAD_ZERO",
    "MERLIN_GDN_PREFILL_INLINE_WY",  # gdn-inline-wy: GDN prefill scan without the W/U buffers, default off
    # qwen4-1828 (opt-in, all off by default)
    "MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86", "MERLIN_QWEN4_QSA_INT16_UNPACK", "MERLIN_QWEN4_DRAFT_SPLITK",
    "MERLIN_FN_QSA_INT16_UNPACK",  # Flash-Next QSA uint16 unpack (default off)
    "MERLIN_QWEN4_SHORT_DRAFT", "MERLIN_DRAFT_PACKED_TOPK", "MERLIN_DFLASH2_ONE_MASK_ROW",
    "MERLIN_STREAMING_IDLE_EVICT", "MERLIN_STREAMING_IDLE_EVICT_S", "MERLIN_STREAMING_CLOSE_RELEASE",
    "VLLM_MERLIN_PREFILL_BALANCE",  # c2overlap: the prefill runs' cohort balance (default on; 0 = off)
    "MERLIN_PCIE_IPC_TUNE_BUS_IDS",  # pcie-ipc-tune-bus-ids (GitHub PR #20): tune-file keying, default 0
    "MERLIN_PCIE_IPC_CPU_SETUP",  # pcie-ipc-cpu-setup: IPC setup on the CPU group, default 0
    # Flash-Next short prompts, all three off by default (0): prompts up to this length run in one step, a wait of at
    # most 2 ms for a second request after idling, room for this many tokens in the IPC workspace
    "MERLIN_MAMBA_SKIP_SHORT_TAIL_TOKENS", "MERLIN_IDLE_BATCH_WAIT_MS", "MERLIN_PCIE_IPC_MAX_TOKENS",
    # gh26 (GitHub PR #26): spec-decode kernels without batch-size specialisation
    "MERLIN_SPEC_JIT_NOSPEC",
    "MERLIN_KV_PROMPT_TAIL_TOKENS",  # kv-prompt-tail: second kept prefix-cache end point, default 0; the Muse rows set it
    "MERLIN_DFLASH_PREFILL_WINDOW",  # dflash-prefill-window: drafter prefill pruning, default 1; 0 = opt-out / A/B arm
    "MERLIN_SKIP_UNUSED_SHARDS",  # qwen4-unused-weights: only the checkpoint files a process needs, default 0 = every file
    # gh27 (GitHub PR #27): PLE short-conv kernels without state_idx_stride specialisation
    "MERLIN_QWEN4_PLE_CONV_NOSPEC",
    # GitHub PR #34: causal_conv1d update kernel without batch specialisation
    "MERLIN_CAUSAL_CONV1D_NOSPEC",
    "MERLIN_MM_BUDGET_ONCE",  # mm-budget-once: picture budget computed once per start, default 0 = in every process
    # kernel-pins / portable-compile-key: recorded kernel tuning, compile cache keyed on content; both default 0
    "MERLIN_KERNEL_PINS", "MERLIN_KERNEL_PINS_FILE", "MERLIN_PORTABLE_COMPILE_KEY",
    "MERLIN_HY4_OCC_KERNELS",  # hy4-occ-kernels (GitHub PR #40): Hy4 high-occupancy decode / skip-OOB scorer, default 0
    "MERLIN_HY4_SKINNY_GEMM",  # hy4-skinny-gemm: opt-in SM86 CuTe DSL skinny GEMM, default 0
    "MERLIN_HY4_ARGMAX_IPC",  # hy4-argmax-ipc (GitHub #61): the Hy4.1 drafter's token pick over P2P memory, default 0; on by default on hy4.1flash-quad-3090
    "MERLIN_HY4_ADAPTIVE_K", "MERLIN_HY4_ADAPTIVE_K_STEP_MS",  # hy41-adaptive-k: bounded-row Hy4.1 DFly adaptive verify width, default 0
    "MERLIN_KV_TIER_INKLING_ANSWER_UNITS",  # kv-tier-answer-units: Inkling answer-token host-tier units, default 0
    # 24-agent swarm test: host-tier admission index and scheduler GC freeze, both default 0
    "MERLIN_KV_TIER_ADMISSION_INDEX", "MERLIN_KV_TIER_GC_FREEZE",
    "MERLIN_QSA_PREFILL_CUT_TOPK",  # qsa-cut-topk (opt-in)
    # INKSWARM24 step-cost: host-tier step-cost switches, all default 0
    "MERLIN_KV_TIER_DEFER_CLAIM", "MERLIN_KV_TIER_FAMILY_LOOKUP",
    # Inkling step-cost write-back / planner step-cost switches, all default 0
    "MERLIN_KV_TIER_DIRTY_VICTIMS", "MERLIN_KV_TIER_WALK_HUB_DIRTY",
    "MERLIN_KV_TIER_INCR_CANDIDATES", "MERLIN_KV_TIER_EVENT_SELECT_SKIP",
    "MERLIN_SCRIPT_GUARD",  # script-guard-serve: server-wide Latin-script guard; build() also checks and defaults it
    "MERLIN_SPEC_COUNTS_ON_HOST",  # draft-counts-host: drafted/verified token counts from the host for plain MTP; strict 0/1 read by the engine, default 0
    "MERLIN_SPEC_LOOKUP",  # shared per-step lookup drafter (DFlash2, MTP, no-drafter); strict 0/1 read by the engine; engine default off, the launcher defaults it on for Qwen4-35B-A3B DFlash2 / MTP plans, MERLIN_SPEC_LOOKUP=0 opts out
    "MERLIN_SPEC_LOOKUP_MAX_BATCH",  # lookup-cutoff: no-drafter lookup proposes only at <= N requests; the plan's CUDA graphs follow it
    "MERLIN_SPEC_LOOKUP_KEEP_PLACE",  # lookup-keep-place: of equally long matches, copy from the place already being copied; engine default off
    "MERLIN_MIN_P_SPLIT",  # split-min-p: 0 = the old min_p kernel; engine default on
    "MERLIN_RESERVE_VERIFY_BUFFERS",  # verify-buffers: 0 = Qwen4 reserves its draft check's buffers as the steps grow; engine default on
    "MERLIN_HUMMING_PTX_NAMES",  # humming-ptx-names: 1 = listed Humming kernels (Muse) under a name that NVRTC builds differently on sm_86; no gain worth it in the model, engine default off
    "MERLIN_PREFILL_BALANCE_MIN_SLICES",  # prefill-balance-slices: smallest slice count the balance starts at, default 8
    "MERLIN_QWEN4_MOE_ALIGN_FUSED_512", "MERLIN_QWEN4_MOE_ALIGN_MAX_ROWS",  # Expert align for 512 experts, default off
    "MERLIN_QWEN35_MOE_ALIGN_FUSED",  # Opt-in 256-expert fused align for Qwen3.5-MoE / Ornith, default off
    "MERLIN_QWEN4_DSPINE2_PROBE", "MERLIN_QWEN4_DSPINE2_ROW_RULE",  # DSpine2 acceptance probe on Qwen4, default off
    "MERLIN_STEP_STAMPS",  # step-stamps: host and GPU times of a step on every rank, default 0
)
# Knobs a user's shell may carry that the Flash-Next profile sets itself (or leaves at the engine default):
# dropped on top of MERLIN_* and FN_UNSET so a stale export cannot change a qualified profile.
FN_RESET_EXTRA = ("VLLM_DRAFT_BOUNDED_PLAN", "VLLM_MERLIN_VISION_PEAK", "VLLM_GDN_BA_AUX_STREAM", "VLLM_E2_GUARD_TRANSPORT")

# Script guard: off unless the user exports MERLIN_SCRIPT_GUARD=latin, which masks CJK, Hiragana, Katakana and Hangul
# tokens on the whole server. A request may turn it on or off for itself with vllm_xargs merlin_script: "latin" | "off".
SCRIPT_GUARD_ENV = "MERLIN_SCRIPT_GUARD"
SCRIPT_GUARD_OFF_WORDS = ("0", "off", "none", "false")  # the engine's explicit-off words
SCRIPT_GUARD_ON_WORDS = ("1", "latin")


def _script_guard_final(environ: dict[str, str], plan: "Plan") -> None:
    """The caller's MERLIN_SCRIPT_GUARD on every lane, checked here so a typo fails at start-up; unset is off."""
    raw = environ.get(SCRIPT_GUARD_ENV, "")
    norm = raw.strip().lower()
    if not norm:
        plan.env.pop(SCRIPT_GUARD_ENV, None)
        return
    if norm not in SCRIPT_GUARD_OFF_WORDS + SCRIPT_GUARD_ON_WORDS:
        raise ConfigRefusal(
            f"{SCRIPT_GUARD_ENV}={raw!r} is not a script guard word: use latin (or 1) to mask CJK, Hiragana, Katakana "
            "and Hangul tokens, or off (0, none, false) to leave them unmasked")
    plan.env[SCRIPT_GUARD_ENV] = raw
    if norm in SCRIPT_GUARD_ON_WORDS:
        plan.notes.append(
            f"note: script guard ON ({SCRIPT_GUARD_ENV}=latin): CJK, Hiragana, Katakana and Hangul tokens are masked in the "
            "thinking and the answer. Turn it off for one request with vllm_xargs {\"merlin_script\": \"off\"}")


def distributed_ports(port: str) -> tuple[int, int]:
    """MASTER_PORT / VLLM_PORT for one server from its HTTP PORT (vLLM also takes VLLM_PORT + 1).

    PORT 8000..8355 maps to 29500+d / 30000+100d (the values the shipped profiles use). Any other PORT p, with r = p % 10000:
    below 20000 -> 20000+r / 40000+2r; 20000..39999 -> 10000+r / 40000+2r; 40000 and up -> 20000+r / 30000+2(p % 5000).
    Each band lies outside the HTTP range it serves, so the three ports never meet the HTTP port, and consecutive
    PORTs (``merlin serve --instances``) get disjoint sets; all stay below 65536.
    """
    try:
        p = int(port)
    except ValueError:
        raise ConfigRefusal(f"PORT must be a whole number (got '{port}')") from None
    if not 1024 <= p <= 65535:
        raise ConfigRefusal(f"PORT must be between 1024 and 65535 (got {p})")
    d, r = p - 8000, p % 10000
    if 0 <= d < 356:
        return 29500 + d, 30000 + d * 100
    if p < 20000:
        return 20000 + r, 40000 + 2 * r
    if p < 40000:
        return 10000 + r, 40000 + 2 * r
    return 20000 + r, 30000 + 2 * (p % 5000)


# Gate knobs the engine takes as 0 = rows only (``_e2_nonneg_int``); every other whole-number gate is a positive count
# (``_e2_positive_int``), so 0 is refused here as the engine would at boot.
FN_KV_HOST_TIER_GATES_NONNEG = ("MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB",
                                "MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS",
                                "MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP")
# On/off gate knobs: exactly 0 or 1, as the engine's _e2_strict_switch takes them.
FN_KV_HOST_TIER_GATES_SWITCH = ("MERLIN_KV_HOST_TIER__VERIFY_RESTORE",
                                "MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY",
                                "MERLIN_KV_HOST_TIER__SHARED_ROW_LONE",
                                "MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST",
                                "MERLIN_KV_HOST_TIER__EVICT_NEAR_DUPLICATES_LAST",
                                "MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST",
                                "MERLIN_KV_HOST_TIER__GUARD_REQUIRED_KEYS",
                                "MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP",
                                "MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT",
                                "MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD", "MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD",
                                FN_KV_HOST_TIER_CONTAINER_OK)


def _kv_tier_gates(environ_in: dict[str, str], env: dict[str, str]) -> None:
    """The host-tier pacing knobs, the same on every family: blank = unset (not exported), a value is
    checked as the engine checks it (the admission mode name; positive whole numbers, the byte cap may be 0) so a typo
    fails before the boot, and needs the tier on (``FN_KV_HOST_TIER`` already resolved into ``env``)."""
    for name in FN_KV_HOST_TIER_GATES:
        n = (environ_in.get(name) or "").strip()
        if not n:
            env.pop(name, None)
            continue
        if name == FN_KV_HOST_TIER_ADMISSION:
            if n.lower() not in FN_KV_HOST_TIER_ADMISSION_MODES:
                raise ConfigRefusal(f"{name} must be one of {', '.join(FN_KV_HOST_TIER_ADMISSION_MODES)} (got {n!r})")
        elif name == FN_KV_HOST_TIER_LOCK_PATH:
            if not (n.startswith("/") and os.path.basename(n)):
                raise ConfigRefusal(f"{name} must be the absolute path of a lock file on storage shared by every "
                                    f"container on the host (got {n!r})")
        elif name in FN_KV_HOST_TIER_GATES_SWITCH:
            if n not in ("0", "1"):
                raise ConfigRefusal(f"{name} must be 0 or 1 (got {n!r})")
        elif name in FN_KV_HOST_TIER_GATES_NONNEG:
            _whole_knob(name, n, n.isascii() and n.isdigit(), "a non-negative whole number")
        elif not _whole_knob(name, n, n.isascii() and n.isdigit(), "a positive whole number"):
            raise ConfigRefusal(f"{name} must be a positive whole number, got {n!r}")
        if FN_KV_HOST_TIER not in env:
            raise ConfigRefusal(f"{name}={n} needs the host-RAM KV tier on ({FN_KV_HOST_TIER} > 0)")
        env[name] = n


def _restore_unit_gate(model: str, p: dict[str, Any], tier_gib: int, spec: str | None = None) -> None:
    """Refuse a KV RAM cache too small for one 262K restore unit on this row before anything loads (the engine would
    refuse it at init, after the weights are in). ``spec`` sizes the unit on the drafter's KV geometry (GitHub #49)."""
    ranks = int(p["match"]["cards"])
    minimum = R.restore_unit_min_gib_per_rank(model, p, ranks, spec=spec)
    if tier_gib < minimum:
        raise ConfigRefusal(f"{FN_KV_HOST_TIER}={tier_gib} GiB per rank cannot hold one 262K restore unit on {p['id']}; it "
                            f"needs at least {minimum} GiB per rank (merlin serve --kv-ram-cache {minimum * ranks}g). "
                            f"Increase {FN_KV_HOST_TIER} or set it to 0 to disable the KV RAM cache.")


def _spec_residual_diag(environ_in: dict[str, str], env: dict[str, str]) -> None:
    """The rejection-sampler residual counters, the same on every family: 1 is
    exported (with the dump directory when one is given), 0 or blank exports
    neither, anything else is refused before the boot."""
    diag = (environ_in.get(SPEC_RESIDUAL_DIAG) or "").strip()
    if diag not in ("", "0", "1"):
        raise ConfigRefusal(
            f"{SPEC_RESIDUAL_DIAG} must be 0 or 1 (got {diag!r})"
        )
    out = (environ_in.get(SPEC_RESIDUAL_DIAG_OUT) or "").strip()
    env.pop(SPEC_RESIDUAL_DIAG, None)
    env.pop(SPEC_RESIDUAL_DIAG_OUT, None)
    if diag == "1":
        env[SPEC_RESIDUAL_DIAG] = "1"
        if out:
            env[SPEC_RESIDUAL_DIAG_OUT] = out


def _kv_tier_census(environ_in: dict[str, str], env: dict[str, str]) -> str | None:
    """The debug census, the same on every family: 0 or blank is not exported, 1 needs the tier on (``FN_KV_HOST_TIER`` already
    resolved into ``env``), anything else is refused. Returns the note for an active census. The diagnosis lines knob
    (``FN_KV_TIER_DIAG``) rides along: 1 is exported (tier on or off), 0 or blank is not, anything else is refused."""
    diag = (environ_in.get(FN_KV_TIER_DIAG) or "").strip()
    if diag not in ("", "0", "1"):
        raise ConfigRefusal(f"{FN_KV_TIER_DIAG} must be 0 or 1 (got {diag!r})")
    if diag == "1":
        env[FN_KV_TIER_DIAG] = "1"
    else:
        env.pop(FN_KV_TIER_DIAG, None)
    census = (environ_in.get(FN_KV_HOST_TIER_CENSUS) or "").strip()
    if census not in ("", "0", "1"):
        raise ConfigRefusal(f"{FN_KV_HOST_TIER_CENSUS} must be 0 or 1 (got {census!r})")
    if census != "1":
        env.pop(FN_KV_HOST_TIER_CENSUS, None)
        return None
    if FN_KV_HOST_TIER not in env:
        raise ConfigRefusal(f"{FN_KV_HOST_TIER_CENSUS}=1 needs the host-RAM KV tier on ({FN_KV_HOST_TIER} > 0)")
    env[FN_KV_HOST_TIER_CENSUS] = "1"
    return f"note: {FN_KV_HOST_TIER_CENSUS}=1: the tier census (debug bookkeeping and log lines) is on"


def _kv_disk_ranks(p: dict[str, Any]) -> int:
    lay = p.get("layout")
    if lay:
        return max(1, int(lay.get("tp", 1)) * int(lay.get("pp", 1)))
    return max(1, int((p.get("match") or {}).get("cards", 1)))  # the 27B rows carry no layout block: TP = the cards


def _kv_disk_tier_final(model: str, p: dict[str, Any], environ: dict[str, str], plan: "Plan") -> None:
    """The NVMe KV cache knobs (``MERLIN_KV_DISK_TIER*``), the same on every family. Unset or blank
    knobs change nothing and print nothing. A set knob is checked as the engine reads it and passed through; the cache needs the RAM
    tier on (``FN_KV_HOST_TIER`` as the family resolved it) and is refused on Super VL and NemoChonk (kv_disk.REFUSED_MODELS; Inkling 2 Mini is allowed). Families that pass their
    environment through would hand an unchecked value to the engine, so every such name is dropped first and the checked ones re-added."""
    for k in [k for k in plan.env if k.startswith(KD.PREFIX)]:
        plan.env.pop(k)
    raw_ram = (plan.env.get(FN_KV_HOST_TIER) or "").strip()
    try:
        res = KD.validate_env(environ, model=model, ranks=_kv_disk_ranks(p),
                              ram_gib_per_rank=int(raw_ram) if raw_ram.isascii() and raw_ram.isdigit() else 0)
    except KD.KvDiskError as e:
        raise ConfigRefusal(str(e)) from None
    if res is None:
        return
    plan.env.update(res.engine_env)
    plan.notes.extend(res.notes)


def _kv_disk_host_check(plan: "Plan") -> None:
    """the host refusals for the NVMe KV cache folder (local NVMe, filesystem, free space, an
    O_DIRECT check that does not need mlock), run before anything starts. Nothing when the cache is off."""
    if not (plan.env.get(KD.GIB_ENV) or "").strip():
        return
    res = KD.validate_env(plan.caller_env, model=plan.model, ranks=_kv_disk_ranks(plan.profile),
                          ram_gib_per_rank=int(plan.env.get(FN_KV_HOST_TIER) or 0))
    if res is None:
        return
    rep = KD.host_check(res)
    for w in rep.warnings:
        print(f"WARNING: KV disk cache: {w}", file=sys.stderr)
    if rep.failures:
        raise LaunchError("KV disk cache (merlin serve --kv-disk-cache): " + " | ".join(rep.failures), 1)


def warn_retired(env: dict[str, str]) -> None:
    for k, why in RETIRED_KNOBS.items():
        if k in env:
            print(f"note: {k}={env[k]!r} is a retired knob and is ignored ({why})", file=sys.stderr)


# --------------------------------------------------------------------------------------------
# Checkpoint-owned chat template, sampling defaults and parsers (Qwen 4 day one, docs/how-to-serve.md)
# --------------------------------------------------------------------------------------------
QWEN4_DOC = "docs/how-to-serve.md"
# Qwen4-35B-A3B (the qwen4-35b-a3b recipe): its own page and the rows that have run (4 x and 2 x RTX 3090)
QWEN4_35B_DOC = "models/qwen4-35b-a3b/README.md"
QWEN4_35B_TESTED = "tested on 4 x and 2 x RTX 3090"
QWEN4_ROUTES = ("27b", "flash-next")  # QWEN4_ROUTE values: the recipe an unrecognised Qwen 4 checkpoint is served with


def _config_names(cfg: dict[str, Any]) -> str:
    return str(cfg.get("model_type", "")) + " " + " ".join(cfg.get("architectures") or [])


# The Flash-Next (Qwen4Exp) family's exact names (vllm/flashnext_family.py): a substring match would also take a renamed
# Qwen 4 class such as Qwen4ExperimentalForConditionalGeneration away from QWEN4_ROUTE.
FN_ARCHS = frozenset({"Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4ExpMTP"})
FN_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_exp_text", "qwen4_exp_mtp"})


def is_flash_next_config(cfg: dict[str, Any]) -> bool:
    """Qwen4Exp lineage (Flash-Next family) by config.json's exact model_type / architectures (or its text config's
    model_type)."""
    text = cfg.get("text_config")
    types = {cfg.get("model_type"), text.get("model_type") if isinstance(text, dict) else None}
    return bool(types & FN_MODEL_TYPES) or any(a in FN_ARCHS for a in (cfg.get("architectures") or []))


# The official Qwen 4 names (transformers PR 51678; vllm/flashnext_family.py BUILTIN_ALIASES):
# Qwen4Exp modeling, so the Flash-Next family; dense Qwen 4 swaps the MoE block for a dense MLP and drops PLE.
QWEN4_MOE_NAMES = frozenset({"qwen4_moe", "qwen4_moe_text", "Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration"})
QWEN4_DENSE_NAMES = frozenset({"qwen4", "qwen4_text", "Qwen4ForCausalLM", "Qwen4ForConditionalGeneration"})


def _cfg_names(cfg: dict[str, Any]) -> set[str]:
    text = cfg.get("text_config")
    return {str(cfg.get("model_type", "")), *(cfg.get("architectures") or []),
            str(text.get("model_type", "")) if isinstance(text, dict) else ""} - {""}


def official_qwen4_kind(cfg: dict[str, Any] | None) -> str | None:
    """"moe" / "dense" for a config.json whose model types and architectures are all official Qwen 4 names (of one
    kind), else None. A config that also names the Flash-Next canonical (qwen4_exp) lineage is Flash-Next, and one
    that mixes in any other name (say Qwen4ExperimentalForConditionalGeneration) is not the official model."""
    if not isinstance(cfg, dict) or is_flash_next_config(cfg):
        return None
    names = _cfg_names(cfg)
    if names and names <= QWEN4_MOE_NAMES:
        return "moe"
    if names and names <= QWEN4_DENSE_NAMES:
        return "dense"
    return None


# Qwen4-35B-A3B's text shapes (config.json): the qwen4-35b-a3b checkpoint and its rows
QWEN4_35B_A3B_SHAPES = {"num_hidden_layers": 40, "num_experts": 256, "num_experts_per_tok": 8, "hidden_size": 2048}


def is_qwen4_35b_a3b(cfg: dict[str, Any] | None) -> bool:
    """True for an official Qwen 4 MoE config.json with Qwen4-35B-A3B's shapes (40 layers, 256 experts top-8, hidden
    2048), read from text_config or the top level of a text-only one."""
    if official_qwen4_kind(cfg) != "moe":
        return False
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    return all(text.get(k) == v for k, v in QWEN4_35B_A3B_SHAPES.items())


def is_unrecognised_qwen4(cfg: dict[str, Any]) -> bool:
    """A Qwen-4-named config.json (model_type or architectures) outside the Flash-Next (qwen4_exp) lineage and outside
    the official Qwen 4 names: no recipe in this release was qualified on it, so neither its lineage nor its template
    is known."""
    return ("qwen4" in _config_names(cfg).lower() and not is_flash_next_config(cfg)
            and official_qwen4_kind(cfg) is None)


_MTP_WEIGHT = re.compile(r"(^|\.)mtp\.")


def _tensor_names(ckpt: str) -> set[str] | None:
    """The checkpoint's tensor names from model.safetensors.index.json, else from a single model.safetensors header;
    None when neither is readable (no shard is read beyond its JSON header)."""
    d = Path(ckpt)
    try:
        with open(d / "model.safetensors.index.json", encoding="utf-8") as f:
            wm = json.load(f).get("weight_map")
        if isinstance(wm, dict):
            return set(wm)
    except (OSError, ValueError, AttributeError):
        pass
    try:
        with open(d / "model.safetensors", "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= 100 * 2**20:
                return None
            head = json.loads(f.read(n))
        return {k for k in head if k != "__metadata__"} if isinstance(head, dict) else None
    except (OSError, ValueError):
        return None


# A quantised payload tensor and the scale tensor that dequantises it travel together. A checkpoint that carries the
# payload without its scale loads (default_loader tracks loaded weights only for unquantised models) and serves wrong
# output, so the launcher refuses it from the tensor names alone (index or one header; no shard bytes are read).
_QUANT_PAYLOADS = (  # (payload suffix, accepted scale suffixes)
    ("weight_packed", ("weight_scale", "weight_scale_inv")),  # compressed-tensors int4/int8 packed, NVFP4/MXFP4
    ("qweight", ("scales",)),                                  # GPTQ / AWQ / AutoRound
)


def quant_scale_problems(names: set[str]) -> list[str]:
    """Payload tensors in ``names`` that have no scale tensor beside them (sorted ``<payload>: no <scale>`` lines).
    Only the packed-payload names are checked: a plain ``.weight`` may be BF16, so its absent scale proves nothing."""
    bad = []
    for n in names:
        for payload, scales in _QUANT_PAYLOADS:
            if n == payload or n.endswith(("." + payload, "_" + payload)):
                stem = n[: len(n) - len(payload)]
                if not any(stem + sc in names for sc in scales):
                    bad.append(f"{n}: no {' / '.join(stem + sc for sc in scales)}")
                break
    return sorted(bad)


# Two vendor layouts the suffix table above never matches (it keys on ``weight_packed`` / ``qweight``).
# Inkling-2-Mini ships stacked expert payloads ``model.llm.layers.N.mlp.experts.{w13,w2}_weight`` with ``<payload>_scale``
# beside them (NVFP4 experts also ``_amax`` and ``_outer_scale_denominator``), and names the precision of each payload
# in hf_quant_config.json ``model.parameter_groups`` (compute_dtype nvfp4 / mxfp8; every other tensor is unquantised).
# That group list is the gate: a checkpoint without it is not checked, and the BF16 reference export (it keeps the
# hf_quant_config.json but drops the expert scales on purpose) is exempt through ``text_config.merlin_bf16_experts``.
_VENDOR_EXPERT_SCALES = {  # compute_dtype -> scale tensor suffixes the stacked expert payload needs
    "nvfp4": ("_scale", "_amax", "_outer_scale_denominator"),
    "mxfp8": ("_scale",),
}


def _read_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _vendor_expert_payloads(ckpt: str) -> dict[str, str]:
    """{expert payload tensor: compute_dtype} for a vendor-quantised Inkling checkpoint, else {}."""
    d = Path(ckpt)
    qc = _read_json(d / "hf_quant_config.json")
    groups = qc.get("model", {}).get("parameter_groups") if isinstance(qc, dict) and isinstance(qc.get("model"), dict) else None
    if not isinstance(groups, list):
        return {}
    cfg = _read_json(d / "config.json")
    text = cfg.get("text_config") if isinstance(cfg, dict) else None
    if isinstance(text, dict) and text.get("merlin_bf16_experts"):
        return {}
    out: dict[str, str] = {}
    for g in groups:
        fmt = g.get("compute_dtype") if isinstance(g, dict) else None
        tensors = g.get("tensors") if isinstance(g, dict) else None
        if fmt in _VENDOR_EXPERT_SCALES and isinstance(tensors, list):
            out.update({t: fmt for t in tensors if isinstance(t, str)})
    return out


def vendor_expert_scale_problems(names: set[str], payloads: dict[str, str]) -> list[str]:
    """Stacked expert payloads that hf_quant_config.json declares quantised and the index lists, without their scale
    tensors (sorted ``<payload>: no <scale>`` lines). A declared payload absent from ``names`` is not judged here."""
    bad = []
    for name, fmt in payloads.items():
        if name in names:
            missing = [name + sc for sc in _VENDOR_EXPERT_SCALES[fmt] if name + sc not in names]
            if missing:
                bad.append(f"{name}: no {' / '.join(missing)}")
    return sorted(bad)


def _modelopt_nvfp4(ckpt: str) -> bool:
    """config.json ``quantization_config`` or a ModelOpt hf_quant_config.json ``quantization`` block declares NVFP4."""
    d = Path(ckpt)
    cfg = _read_json(d / "config.json")
    qc = _read_json(d / "hf_quant_config.json")
    blocks = [cfg.get("quantization_config") if isinstance(cfg, dict) else None,
              qc.get("quantization") if isinstance(qc, dict) else None]
    return any(isinstance(b, dict) and str(b.get("quant_algo", "")).upper() == "NVFP4"
               and str(b.get("quant_method", "modelopt")).lower() == "modelopt" for b in blocks)


def modelopt_nvfp4_problems(names: set[str]) -> list[str]:
    """ModelOpt NVFP4 linears carry a per-block ``weight_scale`` and a per-tensor ``weight_scale_2`` (the global scale);
    one without the other dequantises to garbage. Keyed on ``weight_scale`` because a plain ``.weight`` may be BF16."""
    return sorted(f"{n}: no {n}_2" for n in names if n.endswith(".weight_scale") and n + "_2" not in names)


def check_quant_scales_present(ckpt: str) -> None:
    """Refuse (rc 78) a local checkpoint whose index or header lists a packed quantised payload without its scale
    tensor. Quiet when the names cannot be read (a hub id, no index): the engine's post-load scale checks
    (vllm/merlin/quant_scales.py) still run on the values."""
    names = _tensor_names(ckpt)
    if not names:
        return
    bad = quant_scale_problems(names)
    if _modelopt_nvfp4(ckpt):
        bad += modelopt_nvfp4_problems(names)
    payloads = _vendor_expert_payloads(ckpt)
    if payloads:
        bad += vendor_expert_scale_problems(names, payloads)
    bad = sorted(bad)
    if bad:
        shown = "; ".join(bad[:3]) + (f"; ... {len(bad)} in all" if len(bad) > 3 else "")
        raise ConfigRefusal(
            f"incomplete quantised checkpoint {ckpt}: {len(bad)} packed tensor(s) have no scale tensor ({shown}). "
            "The engine would load it silently and serve wrong output. Re-download or re-run the quantiser; "
            "`merlin verify` checks a release checkpoint.")


def checkpoint_mtp_modules(ckpt: str, cfg: dict[str, Any] | None) -> tuple[int, str]:
    """(MTP modules the checkpoint can serve, why when 0). The count is the one the engine
    plans and loads with (vllm/flashnext_family.mtp_layer_count: mtp_num_hidden_layers, else num_nextn_predict_layers,
    in the text config or at the top level); it needs MTP weights too (``mtp.*`` tensors) when the tensor names are
    readable. transformers' Qwen 4 configs declare no MTP head, so a Qwen 4 checkpoint without one serves SPEC=none."""
    if not isinstance(cfg, dict):
        return 0, "no readable config.json"
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    declared = {f"{where}{k}": scope[k] for where, scope in (("", cfg), ("text_config.", text))
                for k in ("mtp_num_hidden_layers", "num_nextn_predict_layers") if scope.get(k) is not None}
    for k, v in declared.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ConfigRefusal(f"{ckpt}: config.json {k}={v!r} is not an MTP module count (a whole number >= 0)")
    if len(set(declared.values())) > 1:
        raise ConfigRefusal(f"{ckpt}: config.json declares conflicting MTP module counts ({declared})")
    count = next(iter(declared.values()), 0)
    if count == 0:
        return 0, ("config.json declares no MTP head (no mtp_num_hidden_layers / num_nextn_predict_layers)"
                   if not declared else f"config.json declares 0 MTP modules ({', '.join(declared)})")
    names = _tensor_names(ckpt)
    if names is not None and not any(_MTP_WEIGHT.search(n) for n in names):
        return 0, f"config.json declares {count} MTP module(s) but the checkpoint has no mtp.* weights"
    return count, ""


def _read_config(ckpt: str) -> dict[str, Any] | None:
    try:
        with open(Path(ckpt) / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return None
    return cfg if isinstance(cfg, dict) else None


def _json_has_template(path: Path) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and bool(data.get("chat_template"))


def has_ckpt_template(ckpt: str) -> bool:
    """The checkpoint ships a chat template: chat_template.jinja, a chat_template.json, or a ``chat_template`` entry in
    tokenizer_config.json / processor_config.json."""
    d = Path(ckpt)
    if (d / "chat_template.jinja").is_file() or (d / "tokenizer-compat" / "chat_template.jinja").is_file():
        return True  # an official Qwen 4 checkpoint keeps its Jinja template in tokenizer-compat/
    return any(_json_has_template(d / f) for f in ("chat_template.json", "tokenizer_config.json", "processor_config.json"))


def _use_ckpt_template(env: dict[str, str], ckpt: str, notes: list[str]) -> bool:
    """USE_CKPT_TEMPLATE=1: serve the checkpoint's own chat template and generation_config instead of the recipe's
    (Froggeric v22.5 + the Qwen3.8 sampling). Unset, it is on only for an unrecognised Qwen 4 checkpoint that ships a
    chat template, with a note (one without keeps the recipe's, with a note); USE_CKPT_TEMPLATE=0 keeps the recipe's.
    USE_CKPT_TEMPLATE=1 on a checkpoint without a template is honoured with a warning (chat requests then fail). An
    explicit CHAT_TEMPLATE / GENERATION_OVERRIDE still wins either way."""
    v = env.get("USE_CKPT_TEMPLATE", "")
    if v not in ("", "0", "1"):
        raise ConfigRefusal(f"USE_CKPT_TEMPLATE must be 1 or 0 (got '{v}')")
    if v:
        if v == "1" and not has_ckpt_template(ckpt) and not env.get("CHAT_TEMPLATE"):
            notes.append(f"warning: USE_CKPT_TEMPLATE=1 but {ckpt} ships no chat template (chat_template.jinja / .json, or "
                         "chat_template in tokenizer_config.json / processor_config.json): chat requests will fail "
                         "unless CHAT_TEMPLATE=<path> is set")
        return v == "1"
    cfg = _read_config(ckpt)
    if cfg is not None and official_qwen4_kind(cfg):
        # Froggeric v22.5 + the Qwen3.8 sampling are Qwen3.8's; a Qwen 4 checkpoint brings its own
        if not has_ckpt_template(ckpt):
            notes.append(f"note: {ckpt} is a Qwen 4 checkpoint ({_config_names(cfg).strip()}) that ships no Jinja chat "
                         f"template: serving Merlin's Qwen 4 template ({QWEN4_CHAT_TEMPLATE}) and the recipe's sampling "
                         f"defaults (CHAT_TEMPLATE=<path> serves another; see {QWEN4_DOC})")
            return False
        notes.append(f"note: {ckpt} is a Qwen 4 checkpoint ({_config_names(cfg).strip()}): serving its own chat template "
                     f"and generation_config (USE_CKPT_TEMPLATE=0 keeps the recipe's; see {QWEN4_DOC})")
        return True
    if cfg is None or not is_unrecognised_qwen4(cfg):
        return False
    if not has_ckpt_template(ckpt):
        notes.append(f"note: {ckpt} is a Qwen 4 checkpoint this release does not recognise ({_config_names(cfg).strip()}) "
                     "but it ships no chat template: keeping the recipe's chat template and sampling defaults "
                     f"(USE_CKPT_TEMPLATE=1 forces the checkpoint's; see {QWEN4_DOC})")
        return False
    head = (f"{ckpt} is a Qwen 4 checkpoint this release does not recognise ({_config_names(cfg).strip()}): "
            "serving its own chat template and generation_config (USE_CKPT_TEMPLATE=0 keeps the recipe's)")
    if env.get("REASONING_PARSER") and env.get("TOOL_CALL_PARSER"):
        notes.append(f"note: {head}; the reasoning/tool parsers are the ones REASONING_PARSER / TOOL_CALL_PARSER name "
                     f"(see {QWEN4_DOC})")
        return True
    # The recipe's parsers are Qwen3's and read Qwen3's switch (enable_thinking). A Qwen 4 template turns
    # thinking off with ``thinking`` or reasoning_effort, which they do not read: said as a warning, with its effect.
    notes.append(f"warning: {head}, but the reasoning/tool parsers stay the recipe's (Qwen3's) unless REASONING_PARSER / "
                 "TOOL_CALL_PARSER are set. They do not read a Qwen 4 template's thinking switch: a request that turns "
                 "thinking off with thinking=false gets its whole answer back as reasoning, with no content. If the "
                 f"template is Qwen 4's, set REASONING_PARSER=qwen4 TOOL_CALL_PARSER=qwen4 (see {QWEN4_DOC})")
    return True


# The parser and sampling knobs below read an empty value as unset (the recipe's default), so a variable a wrapper
# exports empty never turns a feature off; turning one off takes the explicit value ``none``. The notes state only what
# the launcher itself did with the recipe's flags; they do not predict what the server makes of the final argv.
# CHAT_TEMPLATE= is the exception that predates them: its empty value has always meant the checkpoint's own template.
KNOB_OFF = "none"


def _empty_note(env: dict[str, str], name: str, notes: list[str]) -> None:
    if env.get(name) == "":
        notes.append(f"note: {name} is empty: treated as unset")


def _generation_override(env: dict[str, str], default: str, notes: list[str]) -> list[str]:
    """GENERATION_OVERRIDE: unset or empty = the recipe's sampling defaults (``default``), ``none`` = the launcher
    passes no --override-generation-config, else a JSON object passed to --override-generation-config."""
    _empty_note(env, "GENERATION_OVERRIDE", notes)
    gen = _knob(env, "GENERATION_OVERRIDE", default, True)
    if gen == KNOB_OFF:
        if default:
            notes.append("note: GENERATION_OVERRIDE=none: the launcher left out the recipe's "
                         "--override-generation-config")
        return []
    if gen == "":
        return []
    try:
        ok = isinstance(json.loads(gen), dict)
    except ValueError:
        ok = False
    if not ok:
        raise ConfigRefusal(f"GENERATION_OVERRIDE must be {KNOB_OFF} or a JSON object (got '{gen}')")
    return ["--override-generation-config", gen]


_PARSER_NAME = re.compile(r"[A-Za-z0-9_.-]+")


def _parsers(env: dict[str, str], reasoning: str, tool: str, notes: list[str]) -> tuple[list[str], list[str]]:
    """REASONING_PARSER / TOOL_CALL_PARSER: unset or empty = the recipe's parser, ``none`` = no parser
    (TOOL_CALL_PARSER=none also drops --enable-auto-tool-choice), else that vLLM parser name (``hf`` reads the
    checkpoint's own response_template). Returns (reasoning flags, tool flags)."""
    for name in ("REASONING_PARSER", "TOOL_CALL_PARSER"):
        _empty_note(env, name, notes)
    r = _knob(env, "REASONING_PARSER", reasoning, True)
    t = _knob(env, "TOOL_CALL_PARSER", tool, True)
    for name, v in (("REASONING_PARSER", r), ("TOOL_CALL_PARSER", t)):
        if not _PARSER_NAME.fullmatch(v):
            raise ConfigRefusal(f"{name} must be {KNOB_OFF} or a vLLM parser name (got '{v}')")
    if r == KNOB_OFF:
        notes.append("note: REASONING_PARSER=none: the launcher left out the recipe's --reasoning-parser")
    if t == KNOB_OFF:
        notes.append("note: TOOL_CALL_PARSER=none: the launcher left out the recipe's --tool-call-parser and "
                     "--enable-auto-tool-choice")
    r, t = ("" if v == KNOB_OFF else v for v in (r, t))
    return (["--reasoning-parser", r] if r else []), (["--enable-auto-tool-choice", "--tool-call-parser", t] if t else [])


def _knob(env: dict[str, str], name: str, default: str, assign: bool, keep_empty: bool = False) -> str:
    """Read an env knob with bash's semantics: ``assign`` = ``NAME=${NAME:-default}`` (an exported variable keeps its
    export with the resolved value), else inline ``${NAME:-default}`` (environment untouched); ``keep_empty`` =
    ``${NAME-default}`` (set-but-empty stays empty)."""
    present = name in env
    raw = env.get(name)
    if raw is None or (raw == "" and not keep_empty):
        val = default
    else:
        val = raw
    if assign and present:
        env[name] = val
    return val


def _chosen_cards(env: dict[str, str]) -> str:
    """The cards the caller named: GPUS, else CUDA_VISIBLE_DEVICES, else nothing."""
    return (env.get("GPUS") or "").strip() or (env.get("CUDA_VISIBLE_DEVICES") or "").strip()


def _digits(v: str) -> bool:
    """ASCII decimal digits only: superscript two (U+00B2) and other Unicode digits pass str.isdigit() but int()
    refuses them."""
    return v != "" and v.isascii() and v.isdigit()


def _small_whole(v: str) -> int | None:
    """``v`` as an int when it is ASCII digits that int() converts (not over Python's digit limit), else None."""
    if not _digits(v):
        return None
    try:
        return int(v)
    except ValueError:
        return None


def _whole_knob(name: str, raw: str, well_formed: bool, what: str) -> int:
    """A stripped whole-number knob: 0 when blank. A malformed value, or one int() refuses (over Python's
    4300-digit limit, or a digit character it cannot convert), is a LaunchError, never a traceback."""
    if not raw:
        return 0
    try:
        if not well_formed:
            raise ValueError
        return int(raw)
    except ValueError:
        shown = raw if len(raw) <= 40 else f"{raw[:20]}...({len(raw)} characters)"
        raise ConfigRefusal(f"{name} must be {what}, got {shown!r}") from None


# --------------------------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------------------------
def load_profile(
    model: str, profile_id: str, kv: str | None = None, kv_dtype: str | None = None, checkpoint: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # The rows as this checkpoint serves them, before any check or KV variant
    reg = R.with_kv_dtype(R.for_checkpoint(R.load_registry(model), checkpoint), kv_dtype)
    if kv_dtype is not None and kv == "bf16":
        raise R.ProfileError("KV_DTYPE=fp8 conflicts with --kv bf16; unset KV_DTYPE for BF16")
    p = R.get_profile(reg, profile_id)
    if kv:
        dtype = {v: k for k, v in R.KV_TAG.items()}[kv]
        p = R.variant_profile(p, dtype)
    return reg, p


def _hy41_checks(p: dict, checkpoint: str, ckpt, environ: dict, repo: Path) -> None:
    """refuse the other Hy4 Flash version's pack or expert list, and Hy4.1's missing BF16 table
    pack."""
    problem = H41.pack_problem(_read_config(ckpt) if ckpt else None, checkpoint, ckpt)
    if problem:
        raise ConfigRefusal(problem)
    if checkpoint == H41.CHECKPOINT and (environ.get(HY4_ENGRAM_ENV) or "").strip().lower() not in ("", *H41.ENGRAMS):
        raise ConfigRefusal(f"{H41.TITLE} has FP8 Engram tables only: {HY4_ENGRAM_ENV}=bf16 (--engram bf16) is not offered")
    if checkpoint == H41.CHECKPOINT and ckpt and hy4_ckpt_engram(ckpt) == "bf16":  # Tencent's own BF16 folder
        raise ConfigRefusal(f"{ckpt} has BF16 Engram tables, and {H41.TITLE} is served with FP8 tables only: convert it "
                            f"(tools/merlin/hy41_testpack.py) or use our pack {H41.FOLDER}")
    knobs, _ = _row_cold_experts(p, environ, repo)
    path = (knobs.get(FN_COLD_EXPERTS[0]) or "").strip()
    if path in COLD_EXPERTS_OFF:
        return
    refusal = H41.expert_list_problem(path, checkpoint)
    if refusal:
        raise ConfigRefusal(refusal)


def default_checkpoint(model: str, profile: dict[str, Any]) -> str:
    if model == "flash-next":
        return profile.get("checkpoint") or "flash-next"
    return {
        "27b": "27b",
        "svl": "nemotron-super-vl",
        "ornith": "ornith1.5",
        "hy4flash": H41.of_row(profile),
        "inkling2-mini": "inkling2-mini",
        "nemochonk": "nemochonk",
        "muse-glimmer": "muse-glimmer",
    }[model]


def build(
    model: str,
    profile_id: str,
    ckpt: str,
    environ: dict[str, str],
    extra: list[str] | None = None,
    kv: str | None = None,
    checkpoint: str | None = None,
    repo: Path | None = None,
    status: str | None = None,
) -> Plan:
    """Resolve env + argv for one profile from the registry and the caller's environment. ``status`` is the label
    merlin serve evaluated on the actual cards (``untested`` for a tested row on other names or without P2P); the
    registry row's own status otherwise.

    Pure apart from the directory-existence reads behind the Flash-Next VENV / CACHE_ROOT fallbacks and the read of the
    checkpoint's config.json, metadata and sampled expert bytes for qrecipe rotation checks.
    Nothing is executed and nothing is written. The host checks (tree, venv, toolchain, topology, files) run in ``run``.
    """
    repo = Path(repo or REPO)
    try:
        reg, p = load_profile(model, profile_id, kv, environ.get("KV_DTYPE"), checkpoint)
    except R.ProfileError as e:
        raise ConfigRefusal(str(e)) from None
    blocked = R.blocked_reason(p)
    if blocked:
        raise ConfigRefusal(f"profile {p.get('variant_of') or p['id']} is blocked and does not start: {blocked}")
    checkpoint = checkpoint or default_checkpoint(model, p)
    known = {**CHECKPOINTS, **LAUNCH_ONLY_CHECKPOINTS}
    if checkpoint not in known or known[checkpoint][0] != model:
        raise ConfigRefusal(f"checkpoint {checkpoint!r} does not belong to the {model} registry")
    if model == "flash-next" and (p.get("checkpoint") or "flash-next") != checkpoint:
        raise ConfigRefusal(f"profile {profile_id} serves {p.get('checkpoint') or 'flash-next'}, not {checkpoint}")
    if model == "hy4flash" and H41.of_row(p) != checkpoint:
        raise ConfigRefusal(f"profile {profile_id} serves {H41.of_row(p)}, not {checkpoint}")
    env = dict(environ)
    env.pop(EMULATE_VRAM_CLASS, None)  # merlin serve's hardware matching only: never reaches the engine
    extra = list(extra or [])
    for arg in extra:
        flag = arg.split("=", 1)[0].replace("_", "-")
        # argparse also accepts any unique prefix of these (--tokens, --skip-tok); a shorter one is ambiguous and vllm serve refuses it
        for name in ("--skip-tokenizer-init", "--tokens-only"):
            if len(flag) > 2 and flag.startswith("--") and name.startswith(flag):
                raise ConfigRefusal(f"{name} is unsupported by Merlin: tokenizer initialization is required "
                                    "to validate prompt token IDs; remove this flag from the extra arguments")
    _refuse_video_not_served(model, environ)
    vision_notes: list[str] = []
    vision = False
    if model == "hy4flash":
        _hy41_checks(p, checkpoint, ckpt, environ, repo)
        _hy4_validate_kv_tier(env)
        vision = _hy4_vision(p, environ, env, ckpt, vision_notes, extra)
    # --swarm (SWARM=1): checked before any builder runs, on every family; sets the KV RAM cache when unset
    swarm_note = _swarm_prepare(p, env) if swarm_requested(env) else None
    # The other families pass the caller's MERLIN_ exports to the engine as they are, the cold-expert knobs included:
    # read them with the Flash-Next rules (off = unset, blank or 0, with leftover overrides ignored and noted; a profile
    # must parse and match this checkpoint's config.json) so a Flash-Next profile fails here, not at weight load.
    ce_notes: list[str] = vision_notes
    if model != "flash-next":
        # A hy4flash row's env cold-expert default (the TP4 DIAG
        # row) applies unless the caller sets MERLIN_COLD_EXPERTS, as on the Flash-Next rows
        ce_knobs, ce_row_note = (
            _row_cold_experts(p, environ, repo, vision) if model == "hy4flash" else (environ, None)
        )
        _cold_experts_env(ce_knobs, env, ce_notes, ckpt, repo)
        if ce_row_note and env.get(FN_COLD_EXPERTS[0]):
            ce_notes.append(ce_row_note)
        _cold_stage_env(environ, env, ce_notes, include_adaptive=False)
        # A tested or testing hy4flash row's own default set is the measured one
        # (the bench card's figures); a set the caller names, or an untested row's default, is not
        if env.get(FN_COLD_EXPERTS[0]):
            if model != "hy4flash":
                ce_notes.append(f"{FN_COLD_EXPERTS[0]}: static cold-expert offload has not been measured on the {model} lane")
            elif not (ce_row_note and p.get("status") in ("tested", "testing")):
                whose = (f"the {p['id']} row's default set" if ce_row_note else "this cold-expert set")
                ce_notes.append(f"{FN_COLD_EXPERTS[0]}: {whose} has not been measured (only a tested or testing "
                                "row's default set has)")
        if model == "hy4flash":
            _row_hy4_speed_defaults(p, environ, env, ce_notes, extra)
            # The engine refuses MERLIN_HY4_ENGRAM_EARLY with the disk
            # store at model init (hy4_engram_early.check_supported), and every production row defaults it to 1: drop
            # the row's default here, refuse a caller's own =1 up front.
            if ple_store_of(environ) == "disk":
                early = "MERLIN_HY4_ENGRAM_EARLY"
                if (environ.get(early) or "").strip() == "1":
                    raise ConfigRefusal(
                        f"{early}=1 does not work with --ple-store disk (the engine refuses it at init): "
                        f"export {early}=0 or use --ple-store ram")
                if env.get(early) not in (None, "", "0"):
                    ce_notes.append(
                        f"note: {early}={env[early]} from the {p['id']} row is off under --ple-store disk "
                        "(the engine does not support the early Engram stage with a disk table; "
                        "about 0.35 ms/step slower)")
                env[early] = "0"
    if model == "flash-next":
        plan = _build_flash_next(reg, p, checkpoint, ckpt, env, extra, repo)
    elif model == "27b":
        plan = _build_27b(reg, p, checkpoint, ckpt, env, extra, repo)
    elif model == "ornith":
        plan = _build_ornith(reg, p, checkpoint, ckpt, env, extra, repo)
    elif model == "inkling2-mini":
        import inkling2_lane

        plan = inkling2_lane.build(sys.modules[__name__], reg, p, checkpoint, ckpt, env, extra, repo)
    elif model == "nemochonk":
        import nemochonk_lane

        plan = nemochonk_lane.build(sys.modules[__name__], reg, p, checkpoint, ckpt, env, extra, repo)
    elif model == "hy4flash":
        plan = _build_hy4flash(reg, p, checkpoint, ckpt, env, extra, repo)
    elif model == "muse-glimmer":
        plan = _build_muse_glimmer(reg, p, checkpoint, ckpt, env, extra, repo)
    else:
        plan = _build_svl(reg, p, checkpoint, ckpt, env, extra, repo)
    _kv_disk_tier_final(model, p, environ, plan)
    _join_freed_blocks(plan, environ)
    # vLLM's dev routers sit outside the API-key prefixes
    plan.env.pop("VLLM_SERVER_DEV_MODE", None)
    plan.env.pop(DEV_MODE_OPT_IN, None)
    dev_mode = environ.get("VLLM_SERVER_DEV_MODE")  # read from the caller: Flash-Next strips every MERLIN_ export
    if environ.get(DEV_MODE_OPT_IN) == "1":
        plan.env["VLLM_SERVER_DEV_MODE"] = "1"
        plan.notes.append(f"warning: {DEV_MODE_OPT_IN}=1: VLLM_SERVER_DEV_MODE=1 registers vllm's dev routes "
                          "(/collective_rpc, sleep, cache reset) without API-key protection; for a trusted host only")
    elif dev_mode is not None:
        plan.notes.append(f"note: inherited VLLM_SERVER_DEV_MODE={dev_mode!r} dropped: its dev routes are not covered by "
                          f"the API key; set {DEV_MODE_OPT_IN}=1 to keep them on purpose")
    warning = R.sm80_fp8_warning(model, p)
    if warning:
        plan.notes.append(warning)
    if model != "flash-next" and "GUARD" in environ:
        plan.notes.append(
            f"GUARD={environ['GUARD']!r} is ignored on the {model} lane; GUARD is only honoured on Flash-Next"
        )
    if swarm_note:
        plan.notes.append(swarm_note)
    if swarm_requested(environ) and _swarm_spec(p, environ) == "dflash2" and (untested := swarm_dflash2_untested_note(p)):
        plan.notes.append(untested)
    plan.notes.extend(ce_notes)
    plan.env.pop(SWARM_ENV, None)  # a launcher knob, not the engine's
    _script_guard_final(environ, plan)  # script-guard-serve: every lane, after each builder's own env strip
    _merge_speculative_config(plan)
    _four_card_head_seats(plan, environ)
    _few_seats_steps(plan)
    _refuse_lossy_acceptance(plan)
    _fn_prefill_runs_final(plan)  # after the merge: the speculative config the engine will read
    plan.args += ["--sse-keep-alive-interval", str(SSE_KEEP_ALIVE_S)]
    decimal = C.decimal_note(_flag_values(plan.args + plan.extra).get("--max-model-len") or "")
    if decimal:  # only a length the user typed carries a suffix; no row does
        plan.notes.append(decimal)
    try:
        default_length = p["serve"].get("max_model_len") or (reg.get("base") or reg.get("launch", {})).get("max_model_len", 0)
        if model == "inkling2-mini":  # (no RoPE)
            inkling2_lane.validate_plan(sys.modules[__name__], plan)
        elif model == "nemochonk":  # (NoPE attention, no RoPE)
            nemochonk_lane.validate_plan(sys.modules[__name__], plan)
        else:
            C.apply(plan, _flag_values(plan.args + plan.extra), _flag_values(plan.extra), default_length)
    except ValueError as e:
        raise ConfigRefusal(str(e)) from None
    _note_extra_overrides(plan)
    shown = (R.LABEL_TESTED, R.LABEL_TESTING, R.LABEL_UNTESTED)
    if status in shown and not p.get("fp8_opt_in"):
        plan.status = R.label_text(reg, p, status)
    numa = numa_decision(environ)  # multi-node host: the engine starts under numactl --interleave=all (GitHub #56)
    plan.numa = numa.prefix
    if numa.note:
        plan.notes.append(numa.note)
    cfg = _read_config(plan.ckpt)
    refusal = int5_experts_refusal(cfg) or moe_rotation_refusal(cfg, environ, _flag_values(plan.args + plan.extra))
    if not refusal and _moe_rotation_record(cfg) is not None:
        refusal = rotated_config_refusal(MOE_ROT_KEY, plan.args + plan.extra)
    if refusal:
        raise ConfigRefusal(refusal)
    try:
        note = packcheck.check_rotation(Path(plan.ckpt), cfg or {}, _moe_rotation_record(cfg))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ConfigRefusal(f"MoE rotation pack check failed for {plan.ckpt}: {exc}. "
                            "Restore the config, build files and expert shards from the same build.") from None
    if note:
        plan.notes.append(note)
    try:
        note = packcheck.check_dense_rotation(Path(plan.ckpt), cfg or {})
        refusal = None
        if packcheck.dense_rotation_record(cfg or {}) is not None:
            refusal = rotated_config_refusal(packcheck.DENSE_ROT_KEY, plan.args + plan.extra)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ConfigRefusal(f"dense rotation pack check failed for {plan.ckpt}: {exc}. "
                            "Restore config.json and QUANT-NOTE.json from the same build.") from None
    if refusal:
        raise ConfigRefusal(refusal)
    if note and packcheck.muse_pack_gap(cfg or {}):  # the pack that ships is known by its config and checksums
        plan.notes.append(note)
    _model_title(checkpoint, cfg, environ, plan)
    return plan


def _model_title(checkpoint: str, cfg: dict[str, Any] | None, environ: dict[str, str], plan: Plan) -> None:
    """The model's full name for the chat page, with ``--ui`` only. Nothing, so that the page shows the API name,
    when the user named the model or the checkpoint is served with a recipe that wasn't made for it."""
    plan.env.pop(MODEL_TITLE_ENV, None)
    if _flag_values(plan.args + plan.extra).get("--ui", "off") == "off":
        return
    named = any((environ.get(k) or "").strip() for k in ("SERVED", "MODEL_NAME")) or "--served-model-name" in _flag_values(plan.extra)
    own = checkpoint in QWEN4_CHECKPOINTS and is_qwen4_35b_a3b(cfg)
    foreign = is_unrecognised_qwen4(cfg or {}) or (official_qwen4_kind(cfg) is not None and not own)
    if not named and not foreign:
        plan.env[MODEL_TITLE_ENV] = MODEL_TITLES[checkpoint]


# A pack whose config.json carries quantization_config.merlin_moe_rotation (experts
# Hadamard-rotated, vllm/merlin/moe_rotation.py) serves only with its online rotation; the engine refuses every other
# case after load (verify_loaded_model). These are the cases the launcher can tell from config.json, the caller's
# environment and the flags, refused before anything loads (exit 78).
MOE_ROT_KEY = "merlin_moe_rotation"
MOE_ROT_ENV = "MERLIN_MOE_ROT_BACKEND"


def _moe_rotation_record(cfg: dict[str, Any] | None) -> Any:
    for c in (cfg or {}, (cfg or {}).get("text_config") or {}):
        qc = c.get("quantization_config") if isinstance(c, dict) else None
        if isinstance(qc, dict) and MOE_ROT_KEY in qc:
            return qc[MOE_ROT_KEY]
    return None


def int5_experts_refusal(cfg: dict[str, Any] | None) -> str | None:
    """The refusal text for a Qwen4 pack with INT5 experts; None for every other pack."""
    for c in (cfg or {}, (cfg or {}).get("text_config") or {}):
        qc = c.get("quantization_config") if isinstance(c, dict) else None
        groups = qc.get("config_groups") if isinstance(qc, dict) else None
        if not isinstance(groups, dict) or not str((cfg or {}).get("model_type", "")).startswith("qwen4_moe"):
            continue
        for name, group in groups.items():
            if isinstance(group, dict) and (group.get("weights") or {}).get("num_bits") == 5:
                return (f"config.json quantization_config.config_groups.{name} has INT5 weights; this version serves "
                        "Qwen4 packs with INT4 experts only")
    return None


def moe_rotation_refusal(cfg: dict[str, Any] | None, environ: dict[str, str], flags: dict[str, str]) -> str | None:
    """The refusal text for a rotated pack this launch cannot serve, or for a rotation backend forced on a pack
    without the record; None when the launch is fine."""
    rec = _moe_rotation_record(cfg)
    forced = environ.get(MOE_ROT_ENV)
    if rec is None:
        if forced not in (None, "", "auto"):
            return (f"{MOE_ROT_ENV}={forced!r} asks for the MoE Hadamard rotation, but this checkpoint's "
                    f"quantization_config has no {MOE_ROT_KEY} record (its experts are not rotated); unset it")
        return None
    if forced not in (None, "", "auto", "fp32", "torch", "hadacore"):
        return f"{MOE_ROT_ENV}={forced!r}: use auto (default), fp32, torch or hadacore"
    if not isinstance(rec, dict) or rec.get("version") != 1 or rec.get("kind", "local_hadamard") != "local_hadamard" \
            or rec.get("transform", "sylvester_orthonormal") != "sylvester_orthonormal":
        return (f"config.json {MOE_ROT_KEY} is not a version-1 local_hadamard / sylvester_orthonormal record; this "
                "engine cannot serve its rotation")
    post = rec.get("post") or {}
    try:
        tp_max = int(post.get("tp_max", 1)) if post.get("block") else 0
        tp = int(str(flags.get("--tensor-parallel-size", "1")).strip())
    except (TypeError, ValueError):
        return None  # not a number: the engine's own checks refuse it
    ep = flags.get("--enable-expert-parallel", "off").lower() not in ("off", "false", "0", "no")
    if tp_max and not ep and tp > tp_max:
        return (f"tensor parallel {tp}: this rotated pack's post-SwiGLU block {post.get('block')} was built for "
                f"TP <= {tp_max} ({MOE_ROT_KEY}.post.tp_max); serve it at TP <= {tp_max} or use a pack rotated with "
                "a smaller block")
    return None


def _names_quant_config(value: str) -> bool:
    """Whether a JSON argument has a quantization_config key at any depth."""
    def has_key(v: Any) -> bool:
        if isinstance(v, dict):
            return "quantization_config" in v or any(map(has_key, v.values()))
        return isinstance(v, list) and any(map(has_key, v))

    try:
        return has_key(json.loads(value))
    except ValueError:
        return False  # not JSON


def rotated_config_refusal(key: str, args: list[str]) -> str | None:
    """The refusal text when a rotated pack is launched with a flag that can replace the config its rotation record
    ``key`` is in: --hf-config-path, --hf-overrides on quantization_config (both also shortened, as argparse allows), or
    a --config file, which can set either. The engine reads the record from the replaced config, finds none, and serves
    the rotated weights without the rotation: wrong output, no error.

    Arguments are read one by one, not as flag and value: the engine takes dotted options out of the line first, so a
    value can belong to a flag further left. With an --hf-overrides present, that JSON key in any free-standing argument
    refuses."""
    # the engine splits -OX into --optimization-level X, and X can be a flag
    args = [(a[3:] if a[2] == "=" else a[2:]) if a.startswith("-O") and a != "-O" else a for a in args]
    if any(a.partition("=")[0] == "--config" for a in args):
        return (f"extra --config: a config file can replace the config that holds this rotated pack's {key} record; "
                "pass its flags on the command line")
    flags = [flag for a in args for flag in _flag_values([a])]
    overrides = [f for f in flags if f.startswith("--hf-o")]
    # the engine reads a trailing + as "a list"
    bad = [f for f in overrides if "quantization_config" in f.replace("-", "_").rstrip("+").split(".")]
    values = [a for a in args if not a.startswith("-")]
    values += [a.partition("=")[2] for a in args if any(f.startswith("--hf-o") for f in _flag_values([a]))]
    if overrides and any(map(_names_quant_config, values)):
        bad += overrides
    bad += [f for f in flags if f.startswith("--hf-c")]
    if bad:
        return (f"{bad[0]} can replace the config that holds this rotated pack's {key} record; the output would be "
                "wrong without it. Remove the flag")
    return None


def _speculative_config_arg(arg: str) -> tuple[str, str | None] | None:
    """``(dotted key path, inline value or None)`` when ``arg`` is a spelling vLLM reads as --speculative-config
    (underscores for dashes, the -sc short form, ``=value``, and the dotted ``--speculative-config.KEY value`` form,
    where the path is ``KEY``); None for any other argument."""
    name, eq, value = arg.partition("=")
    if name.startswith("--"):
        head, dot, tail = name.partition(".")
        name = head.replace("_", "-") + dot + tail
    base, _dot, path = name.partition(".")
    if base == "-sc" or base == "--speculative-config":
        return path, (value if eq else None)
    if not eq and arg.startswith("-sc{"):  # the short form with its JSON attached
        return "", arg[3:]
    return None


_HUMAN_INT = re.compile(r"(\d+(?:\.\d+)?)([kKmMgGtT])")
_HUMAN_DECIMAL = {"k": 10**3, "m": 10**6, "g": 10**9, "t": 10**12}
_HUMAN_BINARY = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}


def _dotted_value(raw: str) -> Any:
    """A dotted ``--speculative-config.KEY`` value as vLLM reads it (vllm/utils/argparse_utils.py): JSON when it
    parses, else a human-readable integer (``256K`` = 262144, ``25.6k`` = 25600; no decimals with a binary suffix),
    else the plain string."""
    try:
        return json.loads(raw)
    except ValueError:
        pass
    m = _HUMAN_INT.fullmatch(raw.strip())
    if m:
        number, suffix = m.groups()
        if suffix in _HUMAN_DECIMAL:
            return int(float(number) * _HUMAN_DECIMAL[suffix])
        if "." not in number:
            return int(number) * _HUMAN_BINARY[suffix]
        return raw
    try:
        return int(raw.strip())
    except ValueError:
        return raw


class SpecKeyClash(ConfigRefusal):
    """One speculative setting given twice, in two spellings with two values."""


def _spec_keys(given: dict[str, Any]) -> dict[str, Any]:
    """``given`` with its top-level keys spelled as the engine reads them: it turns dashes into underscores
    (vllm/engine/arg_utils.py ``create_speculative_config``), so a check on the underscore spelling alone would miss
    ``rejection-sample-method``."""
    out: dict[str, Any] = {}
    for key, value in given.items():
        name = key.replace("-", "_")
        if name in out and out[name] != value:
            raise SpecKeyClash(f"--speculative-config gives {name} twice with different values ({out[name]!r} and "
                               f"{value!r}); keep one")
        out[name] = value
    return out


# Families in which pictures of rising size used up the free memory (Inkling's lane sets the same itself).
JOIN_FREED_BLOCKS = {"ornith"}
JOIN_FREED_DFLASH2_ROWS = {f"fn-qwen4-35b-{pack}quad-3090" for pack in ("", "abliterated-", "thinkingcap-")}  # not with MTP
ALLOC_ENV, JOINED = "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"


def _join_freed_blocks(plan: Plan, environ: dict[str, str]) -> None:
    """PyTorch joins freed blocks that lie side by side. Without it each larger picture takes a new set of blocks and the free
    memory falls until an allocation fails and PyTorch gives everything back. PyTorch's own memory must not be shared between
    processes then, so vLLM's custom all-reduce has to be off: FlashInfer's exchange over PCIe takes its buffers from
    cudaMalloc, and the RAM cache copies by address. A caller's own value stays."""
    joins = plan.family in JOIN_FREED_BLOCKS or (plan.profile["id"] in JOIN_FREED_DFLASH2_ROWS
                                                 and plan.env.get("SPEC") == "dflash2")
    if not joins or "--disable-custom-all-reduce" not in plan.args + plan.extra:
        return
    if mine := (environ.get(ALLOC_ENV) or "").strip():
        plan.env[ALLOC_ENV] = mine
        return
    if _names_connector(plan.extra):  # the engine refuses the two together (vllm/config/vllm.py)
        plan.env.pop(ALLOC_ENV, None)
        plan.notes.append(f"note: {ALLOC_ENV} is left unset because --kv-transfer-config names a KV connector; large pictures "
                          "of different sizes in a row can then leave less GPU memory free")
        return
    plan.env[ALLOC_ENV] = JOINED


def _config_flag(flags: dict[str, str], name: str) -> dict | None:
    """The JSON object given for ``name``, {} without the flag, None for anything else (vLLM also takes ``--compilation-config 3``)."""
    try:
        value = json.loads(flags.get(name) or "{}")
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


# what the two functions below say; merlin serve --dry-run shows it on every family
FEW_SEATS_NOTES = ("note: the draft head runs on the last two cards only", "note: the start also runs prompt pieces")
FOUR_CARD_HEAD_SEATS = 8  # SPLIT_CAP in vllm/merlin/four_card_draft_head_plan.py


def _four_card_head_seats(plan: Plan, environ: dict[str, str]) -> None:
    """The four-card draft head starts with MTP only from 8 seats on: the engine wants a draft graph of 8 requests
    (``check_request_ladder``) and ends the start otherwise. Below that the profile's head and the two switches that work on
    it stay off; the draft-head kernel also works without it and stays. A head the caller switched on stays, with the
    engine's error. NemoChonk's head needs as many seats as cards in a pair
    (nemochonk_lane.py); the one of a DFlash2 drafter takes any number."""
    head, flags = FN_MTP_ONLY_ENV[0], _flag_values(plan.args + plan.extra)
    seats = _engine_int(flags.get("--max-num-seqs") or "", False)
    if (plan.family not in ("flash-next", "ornith") or plan.env.get(head) != "1" or (environ.get(head) or "").strip()
            or seats is None or seats >= FOUR_CARD_HEAD_SEATS
            or (_config_flag(flags, "--speculative-config") or {}).get("method") != "mtp"):
        return
    for name in (head, "MERLIN_FOUR_CARD_DRAFT_GRAPHS", "MERLIN_FOUR_CARD_HEAD_PP_COMM"):
        if not (environ.get(name) or "").strip():
            plan.env.pop(name, None)
    plan.notes.append(f"{FEW_SEATS_NOTES[0]}: over all four it needs at least "
                      f"{FOUR_CARD_HEAD_SEATS} seats, and this start has {seats}")


PROMPT_STEPS_ENV = "MERLIN_PROMPT_STEPS_TO"


def _few_seats_steps(plan: Plan) -> None:
    """With recoverSSM the engine keeps no prompt graph above seats x (drafts + 1) tokens, whatever the list says. A start
    with fewer seats than the profile's own then runs the pieces between once before it is ready
    (vllm/merlin/few_seats_warmup.py). A start with the row's own seats (without --swarm) or more stays as it is."""
    flags = _flag_values(plan.args + plan.extra)
    seats = _engine_int(flags.get("--max-num-seqs") or "", False)
    drafts = (_config_flag(flags, "--speculative-config") or {}).get("num_speculative_tokens")
    graphs = _config_flag(flags, "--compilation-config")
    # without drafts recoverSSM is off and the engine keeps the whole list
    if (plan.family not in ("flash-next", "27b", "ornith", "svl", "nemochonk") or not seats or type(drafts) is not int or drafts < 1
            or seats < 1 or graphs is None or "--enforce-eager" in plan.args + plan.extra):
        return
    sizes = graphs.get("prefill_cudagraph_capture_token_sizes") or graphs.get("cudagraph_capture_sizes")
    if sizes and not (isinstance(sizes, list) and all(type(n) is int for n in sizes)):
        return
    srv = plan.profile["serve"]
    own = int(srv["max_num_seqs"])
    if _config_flag(flags, "--speculative-config").get("method") == "dflash":
        own = int((srv.get("qwen4_dflash2") or {}).get("max_num_seqs") or own)
    top = min(max(sizes or [own * (drafts + 1)]), own * (drafts + 1))
    if seats >= own or seats * (drafts + 1) >= top:
        return
    plan.env[PROMPT_STEPS_ENV] = str(top)
    plan.notes.append(f"{FEW_SEATS_NOTES[1]} of up to {top} tokens once, because it has {seats} seat{'s' * (seats > 1)}, so that no kernel "
                      "is compiled while serving; the first start can take a few minutes longer, later ones use the cache")


def _merge_speculative_config(plan: Plan) -> None:
    """Merge extra speculative settings into the recipe's JSON, retaining the recipe's method, K and omitted draft
    fields. Every spelling vLLM accepts is merged and checked: --speculative-config / --speculative_config / -sc with
    a JSON object (as ``X value`` or ``X=value``), and the dotted ``--speculative-config.KEY value`` form, which vLLM
    applies after the JSON forms."""
    flag = "--speculative-config"
    if flag not in plan.args or not any(_speculative_config_arg(a) is not None for a in plan.extra):
        return
    pos = plan.args.index(flag) + 1
    spec = json.loads(plan.args[pos])
    extra: list[str] = []
    objects: list[str] = []
    dotted: dict[str, Any] = {}
    i = 0
    while i < len(plan.extra):
        arg = plan.extra[i]
        i += 1
        parsed = _speculative_config_arg(arg)
        if parsed is None:
            extra.append(arg)
            continue
        path, raw = parsed
        if raw is None:
            raw = plan.extra[i] if i < len(plan.extra) else ""
            i += 1
        if not path:
            objects.append(raw)
            continue
        if path.endswith("+"):  # vLLM's list form: comma-separated strings
            path, value = path[:-1], raw.split(",")
        else:
            value = _dotted_value(raw)
        keys = path.split(".")
        if not all(keys):
            raise ConfigRefusal(f"{arg}: not a valid {flag}.KEY argument; use SPEC_K / --spec for launcher settings")
        node = dotted
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[keys[-1]] = value
    if dotted:
        objects.append(json.dumps(dotted))
    for raw in objects:
        try:
            user = json.loads(raw)
            if not isinstance(user, dict):
                raise ValueError("expected a JSON object")
            json.dumps(user, allow_nan=False)  # json.loads also accepts non-JSON NaN / Infinity; refuse those.
        except ValueError as e:
            raise ConfigRefusal(f"{flag} must be a valid JSON object ({e}); "
                                "use SPEC_K / --spec for launcher settings") from None
        user = _spec_keys(user)
        if "method" in user and user["method"] != spec["method"]:
            raise ConfigRefusal(f"{flag} cannot change method from {spec['method']!r} to {user['method']!r}; "
                                "use SPEC_K / --spec for launcher settings")
        if "num_speculative_tokens" in user and user["num_speculative_tokens"] != spec["num_speculative_tokens"]:
            raise ConfigRefusal(
                f"{flag} cannot change num_speculative_tokens from {spec['num_speculative_tokens']!r} "
                f"to {user['num_speculative_tokens']!r}; use SPEC_K on configurable 27B profiles or the recipe's K "
                "so CUDA-graph capture sizes stay in sync")
        for key, value in user.items():
            if key in spec and spec[key] != value:
                plan.notes.append(f"note: {flag} overrides {key}: {spec[key]!r} -> {value!r}")
        spec.update(user)
    plan.args[pos] = json.dumps(spec, separators=(",", ":"))
    plan.extra = extra


# Acceptance rules that change what the model says (vllm/config/speculative.py): FLy accepts tokens the model would
# not have sampled, 'synthetic' accepts by a fixed rate. Both are for measurements with `vllm serve`.
LOSSY_ACCEPTANCE = ("fly", "synthetic")


def _refuse_lossy_acceptance(plan: Plan) -> None:
    """Refuse a draft acceptance rule that does not keep the model's own output distribution."""
    alias = next((a.partition("=")[0] for a in plan.extra if _speculative_config_alias(a)), None)
    if alias:
        raise ConfigRefusal(f"extra {alias}: an abbreviation the engine reads as --speculative-config, which the launcher "
                            "does not merge or check; spell it --speculative-config")
    spec: dict[str, Any] = {}
    if "--speculative-config" in plan.args:  # extras are already merged into it
        spec = json.loads(plan.args[plan.args.index("--speculative-config") + 1])
    else:
        try:
            spec = _extra_speculative_config(plan.extra) or {}
        except SpecKeyClash:
            raise
        except ConfigRefusal:
            return  # not a JSON object: the engine refuses it
    method = spec.get("rejection_sample_method")
    if method in LOSSY_ACCEPTANCE:
        raise ConfigRefusal(f"rejection_sample_method {method!r} changes the model's output, so merlin serve does not "
                            "run it: drop it (the default 'standard' is exact) or use 'block'; for a measurement, "
                            "start the engine with vllm serve")


# vLLM flags a launcher knob owns: an extra copy after `--` wins (vLLM keeps the last) but skips the knob's checks.
KNOB_FOR_FLAG = {"--max-model-len": "MAXLEN", "--max-num-seqs": "SEQS", "--max-num-batched-tokens": "CHUNK",
                 "--long-prefill-token-threshold": "LPT"}
# vLLM's short spellings of flags the recipes set (vllm/engine/arg_utils.py).
SHORT_FLAGS = {"-tp": "--tensor-parallel-size", "-pp": "--pipeline-parallel-size", "-dp": "--data-parallel-size",
               "-q": "--quantization", "-ep": "--enable-expert-parallel"}


def _flag_values(args: list[str]) -> dict[str, str]:
    """``--flag value`` and ``--flag=value`` pairs under the name vLLM resolves them to (underscores read as dashes
    up to the first dot, the short spellings expanded); a bare ``--x`` / ``--no-x`` is x on / off. The last one wins,
    as in vLLM."""
    out: dict[str, str] = {}
    for i, arg in enumerate(args):
        flag, eq, value = arg.partition("=")
        if flag.startswith("--"):
            head, dot, tail = flag.partition(".")
            flag = head.replace("_", "-") + dot + tail
        elif flag in SHORT_FLAGS:
            flag = SHORT_FLAGS[flag]
        else:
            continue
        if eq:
            out[flag] = value
        elif i + 1 < len(args) and not (args[i + 1].startswith("--") or args[i + 1].partition("=")[0] in SHORT_FLAGS):
            out[flag] = args[i + 1]  # a value, possibly negative
        elif flag.startswith("--no-"):
            out["--" + flag[5:]] = "off"
        else:
            out[flag] = "on"
    return out


# The recipe values a row's label (tested, in testing, untested) was given for: memory geometry, layout and the
# graphs captured. An extra flag that replaces one is named beside the label in the launch banner.
QUALIFIED_FLAGS = frozenset({
    "--kv-cache-memory-bytes", "--kv-cache-dtype", "--gpu-memory-utilization", "--block-size", "--max-num-seqs",
    "--max-model-len", "--max-num-batched-tokens", "--long-prefill-token-threshold", "--tensor-parallel-size",
    "--pipeline-parallel-size", "--enable-expert-parallel", "--compilation-config", "--quantization"})


def _note_extra_overrides(plan: Plan) -> None:
    """Note every extra flag that overrides a value the recipe set. The launch is unchanged: an extra
    --max-model-len is how a YaRN launch is often written, so this informs rather than refuses."""
    recipe = _flag_values(plan.args)
    for flag, value in _flag_values(plan.extra).items():
        if flag in recipe and recipe[flag] != value:
            if flag in QUALIFIED_FLAGS:
                plan.off_recipe.append(flag)
            knob = KNOB_FOR_FLAG.get(flag)
            plan.notes.append(f"note: extra {flag} {value} overrides the recipe's {recipe[flag]}"
                              + (f"; {knob}={value} sets it with the launcher's checks" if knob else ""))


def _abs(path: str, cwd: str) -> str:
    return path if os.path.isabs(path) else f"{cwd}/{path}"


def _default_dir(notes: list[str], var: str, static: str, old: str, advice: str) -> str:
    if not os.path.exists(static) and os.path.exists(old):
        notes.append(f"note: {var} defaults to {static}, which does not exist; using the legacy directory {old} for now. The legacy names are")
        notes.append(f"      read through Merlin 3.0.x only: {advice}.")
        return old
    return static


def cache_root_for(
    model: str, env: dict[str, str], repo: Path | None = None, notes: list[str] | None = None,
) -> str:
    """The cache root the family will pass to vLLM; doctor uses the same defaults and override precedence."""
    if model == "27b" and env.get("VLLM_CACHE_ROOT"):  # an empty override is unset, not the filesystem root
        return env["VLLM_CACHE_ROOT"]
    if env.get("CACHE_ROOT"):
        return env["CACHE_ROOT"]
    root = (repo or REPO).as_posix()
    if model == "flash-next":
        return _default_dir(
            notes if notes is not None else [], "CACHE_ROOT", f"{root}/.vllm-cache", f"{root}/.vllm-cache-v2.5",
            "rename it to .vllm-cache (the cache is keyed by hash, so it carries over)")
    return f"{root}/.vllm-cache"


def check_cache_links(cache_root: str) -> None:
    """Refuse dangling cache links before workers load weights; missing directories and valid links are fine."""
    root = Path(os.path.expanduser(cache_root))
    for path in (*reversed(root.parents), root, root / "torch_compile_cache"):
        if path.is_symlink() and not path.exists():
            raise LaunchError(
                f"VLLM_CACHE_ROOT={cache_root}: dangling cache symlink {path} -> {os.readlink(path)}; "
                "restore the target or replace the symlink with a real directory before starting, or set CACHE_ROOT "
                "to a fresh directory (also unset VLLM_CACHE_ROOT if it was explicitly set)", 1)


def _img_cap(env: dict[str, str], default: int) -> str:
    v = env.get("IMG_CAP_PX") or str(default)
    if not _digits(v) or v.startswith("0"):
        raise ConfigRefusal(f"IMG_CAP_PX must be a whole number of pixels, got '{v}'")
    if len(v) > 10 or int(v) < 65536:
        raise ConfigRefusal(f"IMG_CAP_PX must be between 65536 (the shortest_edge floor) and 9999999999 pixels, got {v}")
    return v


def _max_pixels_27b(v: str) -> None:
    if v == "":
        return
    if v.startswith("0") or not _digits(v):
        raise ConfigRefusal("MAX_PIXELS must be empty or a canonical decimal pixel count (no leading zero, digits only)")
    if len(v) > 8 or int(v) < 65536 or int(v) > 33554432:
        raise ConfigRefusal(f"MAX_PIXELS must be between 65536 and 33554432 (got {v})")


# ---------------------------------------------------------------------------------------------------------------
# Session caps: concurrency is decoupled from the KV RAM cache. Every row serves its profile's ``max_num_seqs`` whether or not the cache is
# on. A row that has a tested high-concurrency cap (``serve.kv_tier_seqs``: the cap, and the GiB per rank of KV RAM cache
# it was qualified with) gets it only when asked for: ``merlin serve --swarm`` / ``SWARM=1``. An exported SEQS wins.
# ---------------------------------------------------------------------------------------------------------------
SWARM_ENV = "SWARM"
CAP_NOTE_PREFIXES = ("note: concurrency ", "WARNING: concurrency ", "WARNING: SEQS=", "WARNING: --max-num-seqs ")  # what _session_cap writes


def is_cap_note(note: str) -> bool:
    return note.startswith(CAP_NOTE_PREFIXES)


UNTESTED_SWARM = "untested \u26ab (expected to work)"  # what the notes say about a row whose swarm cap no qualification run has covered


def swarm_tested(p: dict) -> bool:
    """True when a qualification run covered this row at its swarm cap (``kv_tier_seqs.status`` = tested); a gate without the field, or
    marked untested, is not: the notes then say so."""
    gate = swarm_gate(p)
    return bool(gate) and gate.get("status") == R.LABEL_TESTED


def _dflash2_geo_key(p: dict) -> str:
    """The row's DFlash2 geometry block: ``qwen4_dflash2`` on a Qwen4-35B-A3B checkpoint, ``dflash2`` on any other
    Flash-Next row (GitHub #51)."""
    return "qwen4_dflash2" if p.get("checkpoint") in QWEN4_CHECKPOINTS else "dflash2"


def swarm_dflash2_gate(p: dict) -> dict | None:
    """the swarm launch's own DFlash2 block of a row (``serve.qwen4_dflash2.swarm`` on a
    Qwen4-35B-A3B row, ``serve.dflash2.swarm`` on another Flash-Next row, GitHub #51): its KV pin, a qualification
    ``status`` and a basis, or None."""
    return (((p.get("serve") or {}).get(_dflash2_geo_key(p)) or {}).get("swarm")) or None


def swarm_dflash2_tested(p: dict) -> bool:
    """True when a qualification run covered ``--swarm`` with ``--spec dflash2`` on this row (``status`` tested)."""
    gate = swarm_dflash2_gate(p)
    return bool(gate) and gate.get("status") == R.LABEL_TESTED and bool(swarm_gate(p))


def swarm_dflash2_ok(p: dict) -> bool:
    """True when ``--swarm`` with ``--spec dflash2`` (and DFlash2 with the KV RAM cache) may launch on this row: a qualification
    run covered it (``status`` tested), or the row has a swarm cap and a DFlash2 swarm block, which then launches labelled
    untested: the Qwen4-35B-A3B rows and the Swift1.5 rows, which take both from their base. A row without a swarm cap or a
    DFlash2 swarm block stays refused."""
    if swarm_dflash2_tested(p):
        return True
    if p["id"].startswith("muse-glimmer-"):  # DFlash2 is the lane's only drafter
        return bool(swarm_gate(p))
    return (bool(swarm_dflash2_gate(p)) and bool(swarm_gate(p))
            and bool(((p.get("serve") or {}).get(_dflash2_geo_key(p)) or {}).get("kv_cache_memory")))


def _swarm_spec(p: dict, env: dict[str, str]) -> str:
    """The drafter a launch of this row serves: the exported SPEC, else the row's default (DFlash2 on the Qwen4 rows)."""
    return (env.get("SPEC") or "").strip() or (row_default_spec(p) if p.get("checkpoint") in QWEN4_CHECKPOINTS else "mtp")


def swarm_dflash2_untested_note(p: dict) -> str | None:
    """The warning a DFlash2 swarm launch carries on a row whose DFlash2 swarm block no qualification run has covered; None
    when it is tested."""
    if swarm_dflash2_tested(p) or not swarm_dflash2_ok(p) or not swarm_dflash2_gate(p):
        return None  # a row without a DFlash2 block of its own says so in the cap's note (Muse Glimmer)
    gate = swarm_dflash2_gate(p)
    return (f"WARNING: --swarm with SPEC=dflash2 on {p['id']}: {UNTESTED_SWARM} on this row; the DFlash2 swarm pin "
            f"({int(gate['kv_cache_memory']):,} B, serve.{_dflash2_geo_key(p)}.swarm status {gate.get('status')}) is an "
            "accounting row no qualification run has covered yet")


def dflash2_tier_min_gib(p: dict) -> int | None:
    """the GiB per rank of KV RAM cache SPEC=dflash2 is allowed with on this row, at the
    default concurrency as under --swarm: the size its swarm qualification ran at (``kv_tier_seqs.min_gib_per_rank``), only
    where ``swarm_dflash2_ok``; None = DFlash2 + the cache stays refused."""
    return int(swarm_gate(p)["min_gib_per_rank"]) if swarm_dflash2_ok(p) else None


def dflash2_tier_refusal(p: dict, gib: int) -> str:
    """The refusal for SPEC=dflash2 with a KV RAM cache under the size its Qwen4 row was qualified with."""
    need, ranks = dflash2_tier_min_gib(p), int(p["match"]["cards"])
    return (f"the KV RAM cache ({FN_KV_HOST_TIER}={gib}) with SPEC=dflash2 on {p['id']}: DFlash2 was qualified with the cache at "
            f"{need} GiB per rank = {need * ranks}g on {ranks} ranks, and this launch has {gib} GiB per rank = {gib * ranks}g. Give "
            f"--kv-ram-cache {need * ranks}g or more ({FN_KV_HOST_TIER}={need} or more for a direct launch), turn the cache off "
            f"(--kv-ram-cache 0, or {FN_KV_HOST_TIER}=0), or use --spec mtp")


def row_default_spec(p: dict) -> str:
    """the drafter a row serves when the caller names none: its
    ``serve.default_spec`` (``dflash2`` on every Qwen4-35B-A3B row), else ``mtp``. SPEC=mtp
    (--spec mtp) always selects MTP; only a Qwen4-35B-A3B row can carry the field (the registry check)."""
    return (p.get("serve") or {}).get("default_spec") or "mtp"


def swarm_dflash2_refusal(p: dict) -> str:
    """The refusal for --swarm with SPEC=dflash2 on a row that has not been qualified for it."""
    gate = swarm_dflash2_gate(p)
    if gate:
        return (f"--swarm (SWARM=1) with SPEC=dflash2 (--spec dflash2): {p['id']} carries a DFlash2 swarm pin "
                f"({int(gate['kv_cache_memory']):,} B) but no qualification run has covered it yet "
                f"(serve.{_dflash2_geo_key(p)}.swarm status {gate['status']}). Drop --swarm (or unset SWARM), or use --spec mtp "
                "(the default)")
    return ("--swarm (SWARM=1) with SPEC=dflash2 (--spec dflash2): the KV RAM cache the swarm cap needs is qualified "
            "with MTP only. Drop --swarm (or unset SWARM), or use --spec mtp (the default)")


def swarm_gate(p: dict) -> dict | None:
    """The row's swarm cap block (``max_num_seqs``, ``min_gib_per_rank``), or None when the row has no qualified swarm cap
    (none, or a provisional one: unmeasured on its family)."""
    if str(p.get("id", "")).startswith("muse-glimmer-") and not muse_swarm(str(p["id"])):
        return None
    gate = p["serve"].get("kv_tier_seqs") or None
    if gate and gate.get("status") == R.SWARM_PROVISIONAL:
        return None
    return gate


def swarm_size_basis(p: dict) -> str:
    """How the swarm cap got its KV RAM cache size: a Muse Glimmer row's is calculated until a run covers it."""
    return "calculated for" if p["id"].startswith("muse-glimmer-") and not swarm_tested(p) else "tested at"


def swarm_provisional(p: dict) -> bool:
    """True when the row carries a provisional swarm cap: borrowed and unmeasured on this family, so --swarm refuses it."""
    gate = p["serve"].get("kv_tier_seqs") or {}
    return gate.get("status") == R.SWARM_PROVISIONAL


def swarm_rows() -> list[tuple[str, int, int, int]]:
    """(profile id, swarm cap, GiB per rank of KV RAM cache it needs, ranks) of every row with a qualified swarm cap."""
    out = []
    for model in ("flash-next", "27b", "svl", "ornith", "inkling2-mini", "hy4flash", "nemochonk"):
        for p in R.load_registry(model)["profiles"]:
            gate = swarm_gate(p)
            if gate:
                out.append((p["id"], int(gate["max_num_seqs"]), int(gate["min_gib_per_rank"]), int(p["match"]["cards"])))
    return out


def _swarm_provisional_names() -> set[str]:
    """Profile ids with a provisional swarm cap, and the models whose every swarm cap is provisional."""
    names: set[str] = set()
    for model in ("flash-next", "27b", "svl", "ornith", "inkling2-mini", "hy4flash", "nemochonk"):
        gated = [p for p in R.load_registry(model)["profiles"] if p["serve"].get("kv_tier_seqs")]
        prov = {p["id"] for p in gated if swarm_provisional(p)}
        names |= prov
        if gated and len(prov) == len(gated):
            names.add(model)
    return names


def swarm_not_qualified(pid: str) -> str:
    """The refusal for --swarm on a row (or model) with no qualified swarm cap, naming only the rows that have one."""
    if pid.startswith("muse-glimmer"):
        if not muse_swarm(pid):
            return f"--swarm (SWARM=1): swarm mode is {muse_swarm_not_yet()}. Drop --swarm to serve {pid} at its default cap"
        return (f"--swarm (SWARM=1): {pid} has no swarm cap: its KV pool holds fewer than 32 sessions, or was not "
                "calculated yet. Drop --swarm to serve it at its default cap")
    groups: dict[tuple[int, int], list[str]] = {}
    for r, cap, need, ranks in swarm_rows():
        groups.setdefault((cap, need * ranks), []).append(r)
    rows = "; ".join(f"{', '.join(ids)} ({cap} sessions with the KV RAM cache at {total}g)" for (cap, total), ids in groups.items())
    if pid in _swarm_provisional_names():
        why = (f"the swarm cap on {pid} is provisional: it is unmeasured on this family (a starting allocation "
               "borrowed from another lane, not a qualified cap)")
    else:
        why = f"{pid} has no qualified swarm cap"
    if pid.startswith("nemochonk-"):
        if not any(r[0].startswith("nemochonk-") for r in swarm_rows()):  # the row's swarm block is still provisional
            return f"--swarm (SWARM=1): --swarm is not offered for NemoChonk yet. Drop --swarm to serve {pid} at its default cap"
        why += " (NemoChonk has --swarm on nemochonk-pp2tp2-3090 only: four RTX 3090 24 GB with P2P)"
    return (f"--swarm (SWARM=1): {why}. Rows that have one: {rows}. Drop --swarm to serve "
            f"{pid} at its default cap, or choose one of those rows (--profile / --tp)")


def swarm_cache_refusal(p: dict, gib: int) -> str:
    """The refusal for --swarm with a KV RAM cache under the size the swarm cap was qualified with (never raised)."""
    gate, ranks = swarm_gate(p), int(p["match"]["cards"])
    cap, need = int(gate["max_num_seqs"]), int(gate["min_gib_per_rank"])
    have = f"{gib} GiB per rank = {gib * ranks}g on {ranks} ranks" if gib else "the cache off (0 GiB per rank)"
    return (f"--swarm (SWARM=1): the {cap}-session cap needs the KV RAM cache at {need} GiB per rank = "
            f"{need * ranks}g on {ranks} ranks (the size it was {swarm_size_basis(p)}), and this launch has {have}; the cache is not raised for you. Give "
            f"--kv-ram-cache {need * ranks}g or more ({FN_KV_HOST_TIER}={need} or more for a direct launch), or drop "
            f"--swarm: the default cap is {p['serve']['max_num_seqs']}")


def swarm_requested(env: dict[str, str]) -> bool:
    """SWARM=1 (merlin serve --swarm, or exported): the one swarm decision. Unset, blank or 0 is off; anything else is refused."""
    v = (env.get(SWARM_ENV) or "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ConfigRefusal(f"SWARM must be 1 (merlin serve --swarm) or 0, got {v!r}")


def _tier_gib(environ_in: dict[str, str]) -> int:
    """The KV RAM cache GiB per rank as exported. A malformed value is refused by the tier check itself; here it is 0."""
    raw = (environ_in.get(FN_KV_HOST_TIER) or "").strip()
    return int(raw) if raw.isascii() and raw.isdigit() and len(raw) < 6 else 0


def _swarm_prepare(p: dict, env: dict[str, str]) -> str | None:
    """--swarm on this row: refused when the row has no swarm cap or the KV RAM cache is under the size the cap was
    qualified with (it is never raised for the user); with the cache unset it is set to that size (``env`` is updated,
    the note returned). The builders then read the cache from ``env`` like any exported one."""
    gate = swarm_gate(p)
    if not gate:
        raise ConfigRefusal(swarm_not_qualified(p["id"]))
    if _swarm_spec(p, env) == "dflash2" and not swarm_dflash2_ok(p):
        raise ConfigRefusal(swarm_dflash2_refusal(p))
    cap, need, ranks = int(gate["max_num_seqs"]), int(gate["min_gib_per_rank"]), int(p["match"]["cards"])
    raw = (env.get(FN_KV_HOST_TIER) or "").strip()
    if not raw:
        env[FN_KV_HOST_TIER] = str(need)
        return (f"note: --swarm: the KV RAM cache was not set, so it is {need} GiB per rank = {need * ranks}g on {ranks} "
                f"ranks, the size the {cap}-session cap was {swarm_size_basis(p)} (--kv-ram-cache SIZE sets another size, at least "
                f"{need * ranks}g)")
    if raw.isascii() and raw.isdigit() and len(raw) < 6 and int(raw) < need:
        raise ConfigRefusal(swarm_cache_refusal(p, int(raw)))
    return None


def swarm_launch_status(p: dict, spec: str | None = None) -> tuple[str, str]:
    """(status, evidence) of a ``--swarm`` launch of this row with drafter ``spec`` (None = the row's default): the same
    drafter-aware status ``cap_report`` uses (a Qwen4-35B-A3B launch drafting with DFlash2 reads its DFlash2 swarm block,
    ``swarm_dflash2_tested``; any other the swarm tier, ``swarm_tested``). ``status`` is "tested" or "untested";
    ``evidence`` is the first sentence of that block's basis ("" when it has none)."""
    df2 = p.get("checkpoint") in QWEN4_CHECKPOINTS and (spec or _swarm_spec(p, {})).strip() == "dflash2"
    block = (swarm_dflash2_gate(p) if df2 else swarm_gate(p)) or {}
    tested = swarm_dflash2_tested(p) if df2 else swarm_tested(p)
    basis = str(block.get("basis") or "").strip()
    first = re.split(r"(?<=[a-z0-9)])\. ", basis, maxsplit=1)[0].rstrip(".") if basis else ""
    return (R.LABEL_TESTED if tested else "untested"), first


def cap_report(p: dict, swarm: bool, seqs: str, gib: int, spec: str | None = None,
               extra_flag: bool = False) -> tuple[str, list[str]]:
    """The session cap that applies on this row and the notes saying which and why (default / swarm / SEQS).
    ``seqs`` is the exported SEQS ("" when unset), or with ``extra_flag`` the --max-num-seqs given after ``--``, ``gib`` the KV RAM cache in GiB per rank (0 = off), ``spec`` the
    launch's drafter (None = the row's default, ``_swarm_spec``). A Qwen4-35B-A3B swarm launch drafting with DFlash2 takes
    its tested/untested status from the DFlash2 swarm block (``swarm_dflash2_tested``), not the MTP tier
    (``kv_tier_seqs.status``). Pure; the launcher prints the notes at boot, ``merlin serve --dry-run`` and setup show them."""
    row = int(p["serve"]["max_num_seqs"])
    gate = swarm_gate(p)
    if not gate:
        return str(row), []
    cap, need, ranks = int(gate["max_num_seqs"]), int(gate["min_gib_per_rank"]), int(p["match"]["cards"])
    size = f"{need} GiB per rank = {need * ranks}g on {ranks} ranks"
    df2 = p.get("checkpoint") in QWEN4_CHECKPOINTS and (spec or _swarm_spec(p, {})).strip() == "dflash2"
    tested = swarm_dflash2_tested(p) if df2 else swarm_tested(p)
    n = _small_whole(seqs.strip())
    asked = "--max-num-seqs after --" if extra_flag else "exported SEQS"
    if swarm:
        if n is not None:
            if n > cap:
                return str(cap), [f"WARNING: concurrency {n} ({asked} wins over --swarm's {cap}): above even the swarm "
                                  f"cap, the most that was tested; the default cap is {row}"]
            return str(cap), [f"note: concurrency {n} ({asked} wins over --swarm's {cap}; the default cap "
                              f"is {row})"]
        cache = (f"{gib} GiB per rank = {gib * ranks}g on {ranks} ranks, the size the cap was {swarm_size_basis(p)}" if gib == need
                 else f"{gib} GiB per rank = {gib * ranks}g on {ranks} ranks, above the {need * ranks}g the cap was {swarm_size_basis(p)}")
        return str(cap), [f"WARNING: concurrency {cap} (--swarm, experimental):{'' if tested else ' ' + UNTESTED_SWARM + ' on this row;'} "
                          f"the default cap is {row}; the KV RAM cache is {cache}"]
    if n is not None:
        if n > row:
            how = (f"{cap} is qualified only with --swarm (the KV RAM cache at {size} or more, experimental)" if tested else
                   f"{cap} is available only with --swarm ({UNTESTED_SWARM} on this row; the KV RAM cache at {size} or more, experimental)")
            word = f"--max-num-seqs {n}" if extra_flag else f"SEQS={n}"
            return str(row), [f"WARNING: {word} is above the default cap {row}; {how}"]
        return str(row), []
    cache = f"; the KV RAM cache ({gib} GiB per rank) does not raise it" if gib else ""
    return str(row), [f"note: concurrency {row} (default{cache}); --swarm raises it to {cap} (experimental"
                      f"{'' if tested else '; ' + UNTESTED_SWARM + ' on this row'}; needs the KV RAM cache at {size} or more)"]


def _session_cap(p: dict, environ_in: dict[str, str], notes: list[str], extra: list[str] | None = None) -> str:
    """The row's sequence cap: its profile's ``max_num_seqs``, or the swarm cap (``kv_tier_seqs``) under SWARM=1. The KV RAM
    cache never changes it. An exported SEQS wins either way (``_shape_knobs`` applies it); the notes say which cap
    applies and why. A --max-num-seqs in ``extra`` (the flags after ``--``) wins over both, so the notes state that one."""
    flag = _flag_values(extra or []).get("--max-num-seqs")
    cap, said = cap_report(p, swarm_requested(environ_in), (environ_in.get("SEQS") or "") if flag is None else flag,
                           _tier_gib(environ_in), _swarm_spec(p, environ_in), extra_flag=flag is not None)
    notes.extend(said)
    return cap


def _shape_knobs(env: dict[str, str], seqs_row: str, maxlen_row: str, code: int, notes: list[str]) -> tuple[str, str]:
    """SEQS / MAXLEN on a qualified Flash-Next or 27B row: unset -> the row's value; a value must be a whole number
    from 1, and one off the row says so (the row's KV pin was measured at its shape)."""
    seqs = _int_knob(env, "SEQS", True, seqs_row, code) or seqs_row
    maxlen = _int_knob(env, "MAXLEN", True, maxlen_row, code) or maxlen_row
    for name, v in (("SEQS", seqs), ("MAXLEN", maxlen)):
        if int(v) < 1:
            raise ConfigRefusal(f"{name} must be a whole number from 1 (got '{v}')")
    if int(seqs) != int(seqs_row):
        notes.append(f"note: SEQS={seqs} is off the qualified row ({seqs_row}): its KV pin was measured at {seqs_row} "
                     "sequences; the CUDA-graph capture sizes cover SEQS")
    if int(maxlen) > int(maxlen_row):
        notes.append(f"note: MAXLEN={maxlen} is above the row's {maxlen_row}-token context; "
                     "auto-YaRN resolves from config.json unless an explicit --hf-overrides is supplied")
    elif int(maxlen) != int(maxlen_row):
        notes.append(f"note: MAXLEN={maxlen} is off the qualified row ({maxlen_row})")
    return seqs, maxlen


def _seqs_capture(sizes: list[int], seqs: str, seqs_row: str, k: int, k_row: int | None = None, own: str | None = None) -> list[int]:
    """CUDA-graph capture sizes for SEQS: the row's own list at its own SEQS, else the shipped ladder for SEQS x (k + 1)
    decode tokens (vLLM keeps an explicit list as given, so a row's list off its SEQS has dead or missing sizes).
    ``k_row`` is the K the row's list was sized for (None: trust it for any k). A step with a larger k (a Qwen 4
    DFlash2 K=7 at the row's own SEQS: 8 x 8 = 64 tokens against a K=3 list topping at 32) gets the ladder for
    SEQS x (k + 1): above the top capture size a step runs eager and the PCIe IPC all-reduce workspace, sized from
    the capture list, falls back to NCCL. Fewer SEQS than ``own``, the seats this row has
    by itself without --swarm (None: ``seqs_row``), take that start's list (``R.start_sizes``)."""
    fits, own = k_row is None or k <= k_row, own or seqs_row
    return R.start_sizes(int(seqs), int(own), k, *(sizes if fits and int(n) == int(seqs_row) else None for n in (seqs, own)))


def _swarm_capture(p: dict, capture: list[int], notes: list[str]) -> list[int]:
    """The capture list of a swarm launch: the sizes up to the row's ``kv_tier_seqs.capture_cap`` (the top the swarm row was
    qualified with); a row without the field keeps its list."""
    gate = swarm_gate(p) or {}
    top = gate.get("capture_cap")
    if not top or max(capture) <= int(top):
        return capture
    kept = [s for s in capture if s <= int(top)]
    notes.append(f"note: --swarm: the CUDA-graph capture list stops at {kept[-1]} (the size the {gate['max_num_seqs']}-session cap was "
                 f"qualified with); a decode batch above {kept[-1]} tokens runs eager")
    return kept


def _q4_dflash2_seats(p: dict, q4dfl: dict | None, spec_method: str) -> dict:
    """the profile the session cap is read from: under SPEC=dflash2 a Qwen4-35B-A3B
    row whose DFlash2 geometry names its own ``max_num_seqs`` (the 2 x 3090 and quad rows: 24) serves that
    many sequences by default; the MTP lane, --swarm (its own cap) and an exported SEQS are unchanged. The capture list
    follows SEQS (SEQS x (K + 1)) and the step budget 1024 + SEQS x (K + 1), as for any SEQS off the row's 8."""
    seats = (q4dfl or {}).get("max_num_seqs") if spec_method == "dflash2" else None
    if not seats:
        return p
    return {**p, "serve": {**p["serve"], "max_num_seqs": int(seats)}}


def _q4_dflash2_chunk(q4dfl: dict | None, spec_method: str, environ_in: dict[str, str]) -> int | None:
    """the default prefill chunk (CHUNK): under SPEC=dflash2 a Qwen4-35B-A3B row whose
    DFlash2 geometry names its own ``chunk`` (the 2 x 3090 row: 4096, measured on that row; the quad row: 4096) prefills in that many tokens a step; the MTP lane
    keeps the row's 1024, --swarm (its own pin, not measured at this chunk) and an exported CHUNK are unchanged. The step
    budget follows CHUNK (CHUNK + SEQS x (K + 1) with the prefill runs, 4096 + 24 x 8 = 4288 on the 24-seat 3090 rows), and the capture list
    (SEQS x (K + 1) = 192) stays below it."""
    chunk = (q4dfl or {}).get("chunk") if spec_method == "dflash2" and not swarm_requested(environ_in) else None
    return int(chunk) if chunk else None


def _int_knob(env: dict[str, str], name: str, assign: bool, default: str | None, code: int) -> str | None:
    """CHUNK / BLOCK_SIZE / LPT style knobs: unset -> default (None = no flag); a value must be a whole number."""
    v = _knob(env, name, default or "", assign) if default is not None else env.get(name, "")
    if v == "":
        return None
    if _small_whole(v) is None:
        shown = v if len(v) <= 40 else f"{v[:20]}...({len(v)} characters)"
        raise ConfigRefusal(f"{name} must be a whole number (got '{shown}')")
    return v


def _guard_mode(env: dict[str, str]) -> None:
    # GUARD takes precedence even when set empty (invalid); otherwise the inherited mode, then warn.
    if "GUARD" in env:
        mode = env["GUARD"]
    else:
        mode = env.get("VLLM_E2_GUARD_MODE", "warn")
    env["VLLM_E2_GUARD_MODE"] = mode
    if mode.strip().lower() not in ("raise", "warn"):
        raise ConfigRefusal(f"VLLM_E2_GUARD_MODE must be raise|warn, got {mode.strip().lower()!r}")
    interval = env.get("VLLM_E2_GUARD_INTERVAL")
    if interval is not None:
        try:
            value = float(interval)
        except ValueError:
            value = float("nan")
        if value != value or value in (float("inf"), float("-inf")) or value <= 0:
            raise ConfigRefusal(f"VLLM_E2_GUARD_INTERVAL must be a finite number > 0, got {interval!r}")


FN_FAMILY_NAMES = "flash-next, swift1.5, swift1.5-huihui, qwen4-35b-a3b, qwen4-35b-a3b-abliterated, qwen4-35b-a3b-thinkingcap"
# the drafter a model outside that family runs instead (the refusals name it; MTP head unless listed)
OWN_DRAFTER = {"inkling2-mini": "its DSpark drafter", "hy4flash": "its DFly2 drafter", "hy4.1flash": "its DFly2.1 drafter"}


def own_drafter(name: str | None) -> str:
    return OWN_DRAFTER.get(name or "", "its MTP head")


def _spec_mtp_only(env: dict[str, str], who: str) -> None:
    """A checkpoint outside the Flash-Next family runs its own MTP head: SPEC=mtp (or unset) is that, anything else is
    refused instead of being ignored (DFlash2 is a Flash-Next-family drafter)."""
    spec = env.get("SPEC") or "mtp"
    if spec == "dflash2":
        raise ConfigRefusal(f"DFlash2 is only available for the Flash-Next family ({FN_FAMILY_NAMES}); {who} uses its MTP head")
    if spec != "mtp":
        raise ConfigRefusal(f"SPEC must be mtp for {who} (its MTP head is its only drafter), got '{spec}' "
                            "(from the exported SPEC variable: unset it for the default)")


def _fn_dflash2_k(env: dict[str, str], dfl: dict | None, draft: str | None, notes: list[str]) -> int:
    """The draft tokens per step of Flash-Next with DFlash2: the row's own (serve.dflash2.num_speculative_tokens, 3
    without one), or DFLASH2_K up to what the drafter's block holds (its config's block_size less the anchor; 7 when the config
    can't be read)."""
    default = int((dfl or {}).get("num_speculative_tokens") or R.MTP_K)
    k = int(_int_knob(env, "DFLASH2_K", False, str(default), 1))
    dcfg = (_read_config(draft) if draft else None) or {}
    block = int((dcfg.get("dflash_config") or {}).get("block_size") or dcfg.get("block_size") or 8)
    if not 1 <= k < block:
        raise ConfigRefusal(f"DFLASH2_K must be 1..{block - 1} on Flash-Next (the drafter's block is {block}), got {k}")
    if k != default:
        notes.append(f"note: DFLASH2_K={k} overrides the row's K={default} (an A/B arm)")
    return k


def _fn_dflash2_untested(p: dict, dfl: dict) -> str:
    """What a start with DFlash2 says on a Flash-Next row whose DFlash2 pool is calculated (serve.dflash2.status)."""
    pp = int(p["layout"]["pp"])
    stages = "" if pp == 2 else (f" Flash-Next with DFlash2 has never run with {'one stage' if pp == 1 else f'{pp} stages'}, only with the "
                                 "model split into two.")
    return (f"WARNING: SPEC=dflash2 on {p['id']} is untested: its KV pool ({dfl['pool_tokens']:,} tokens) is calculated and has not run on "
            f"these cards.{stages} If a start runs out of memory, set KV_BYTES below {dfl['kv_cache_memory']}, or use --spec mtp")


def _q4_dflash2_k(env: dict[str, str], geo: dict, draft: str | None, ckpt_cfg: dict | None, notes: list[str],
                  row_default: bool = False) -> int:
    """the draft tokens per step for a Qwen4-35B-A3B DFlash2 row: the geometry's K (block 8
    = anchor + 7) or DFLASH2_K for an A/B arm. A readable drafter config.json is checked against the target: the
    DFlash2 layout, a block that holds K + 1 positions, and tap layers inside the target's layers."""
    default = int(geo["num_speculative_tokens"])
    k = int(_int_knob(env, "DFLASH2_K", False, str(default), 1))
    dcfg = _read_config(draft) if draft else None
    if dcfg is not None:
        dfl = dcfg.get("dflash_config") or {}
        block = int(dfl.get("block_size") or dcfg.get("block_size") or 0)
        if "DFlash2DraftModel" not in (dcfg.get("architectures") or []):
            raise ConfigRefusal(f"DFLASH2_MODEL={draft} is not a DFlash2 drafter (architectures "
                                f"{dcfg.get('architectures')}); expected {geo['draft']}")
        if block and k + 1 > block:
            raise ConfigRefusal(f"DFLASH2_K={k} needs a block of {k + 1}; the drafter's block is {block}")
        text = (ckpt_cfg or {}).get("text_config") or ckpt_cfg or {}
        layers = text.get("num_hidden_layers")
        ids = dfl.get("target_layer_ids") or []
        if layers and ids and max(ids) + 1 >= layers:
            raise ConfigRefusal(f"the drafter taps layers {ids}; their attention inputs are layers {[i + 1 for i in ids]}, "
                                f"past the target's {layers} layers")
        if text.get("hidden_size") and dcfg.get("hidden_size") != text.get("hidden_size"):
            raise ConfigRefusal(f"the drafter's hidden_size {dcfg.get('hidden_size')} is not the target's "
                                f"{text.get('hidden_size')}")
    if not 1 <= k <= 15:
        raise ConfigRefusal(f"DFLASH2_K must be 1..15, got {k}")
    if k != default:
        notes.append(f"note: DFLASH2_K={k} overrides the row's K={default} (an A/B arm; the drafter was trained on "
                     f"block {default + 1})")
    # Every Qwen4 row serves it by default
    lead = "this row's default drafter" if row_default else "opt-in"
    state = (f"{lead}; measured once on the reference host, see models/qwen4-35b-a3b/README.md" if geo.get("status") == "tested"
             else f"{lead} and untested")
    notes.append(f"note: SPEC=dflash2 on Qwen4-35B-A3B is {state}: {geo['draft']} at "
                 f"{geo['draft_revision'][:12]}; target KV stays {geo.get('target_kv', 'fp8_e4m3')}, the draft KV is BF16")
    return k


# The engine's wide-mode suffix draft width (vllm/merlin/qwen4_suffix_draft.py
# SUFFIX_MAX_DRAFT and SUFFIX_MAX_RUNNING; tests/merlin_cpu/test_qwen4_suffix_draft.py keeps the copies equal) and the
# switches. The default mode (MERLIN_QWEN4_SUFFIX_DRAFT on, the engine default) drafts the DFlash2 K and changes no plan.
QWEN4_SUFFIX_SWITCH = "MERLIN_QWEN4_SUFFIX_DRAFT"
QWEN4_SUFFIX_WIDE_SWITCH = "MERLIN_QWEN4_SUFFIX_WIDE"
QWEN4_ADAPTIVE_W_SWITCH = "MERLIN_QWEN4_DFLASH_ADAPTIVE_W"
QWEN4_ADAPTIVE_W_MAX_CHUNK = 2048  # the adaptive verify width's extra graphs run out of memory on a 32K prompt above this chunk
QWEN4_SUFFIX_MAX_DRAFT = 15
# MERLIN_SPEC_LOOKUP=1 on a no-drafter (SPEC=none) plan makes the engine synthesize a lookup-only
# speculative config of this fixed K (vllm/merlin/spec_lookup_config.py NO_DRAFTER_LOOKUP_K; a test pins the two together).
# Every sequence then schedules 1 + K tokens, though the plan carries no --speculative-config. The engine reads the switch
# strictly ("1" is on).
SPEC_LOOKUP_SWITCH = "MERLIN_SPEC_LOOKUP"
SPEC_LOOKUP_NO_DRAFTER_K = 4
# lookup-cutoff: no-drafter lookup proposes drafts only while a step has at most this many requests
# (vllm/merlin/spec_lookup_config.py DEFAULT_LOOKUP_MAX_BATCH; a test pins the two together). Above it every step is plain
# width-1 decode, so the plan's width-1 graphs are the lookup-off plan's and the width-1 + K graphs stop at N requests.
SPEC_LOOKUP_MAX_BATCH = "MERLIN_SPEC_LOOKUP_MAX_BATCH"
SPEC_LOOKUP_DEFAULT_MAX_BATCH = 2


def _spec_lookup_no_drafter_k(environ_in: dict[str, str], spec_method: str) -> int:
    """The verify width K the engine adds to a SPEC=none plan with MERLIN_SPEC_LOOKUP=1 (0 otherwise: the plan is unchanged)."""
    if spec_method == "none" and environ_in.get(SPEC_LOOKUP_SWITCH) == "1":
        return SPEC_LOOKUP_NO_DRAFTER_K
    return 0


def _qwen4_lookup_default(p: dict, env: dict[str, str], environ_in: dict[str, str], ckpt: str, notes: list[str]) -> None:
    """Lookup drafting ships enabled on the Qwen4-35B-A3B lanes only (the registry's
    qwen4-35b-a3b / qwen4-35b-a3b-abliterated rows and any official Qwen 4 MoE checkpoint),
    under DFlash2 and MTP. The engine's own default stays off, so every other lane is untouched. Nothing is defaulted when
    the caller exports MERLIN_SPEC_LOOKUP (=0 opts out, any other value reaches the engine's strict check), names
    SPEC=none (the identity reference), or opts into the suffix hybrid (MERLIN_QWEN4_SUFFIX_DRAFT=1) or the wide suffix
    (MERLIN_QWEN4_SUFFIX_WIDE=1): the engine refuses those beside lookup, and an explicit choice is never overridden.
    The lookup drafter replaces the suffix hybrid under DFlash2, so the hybrid is switched off with it (the engine
    refuses both on); a caller's own MERLIN_QWEN4_SUFFIX_DRAFT=0 is kept. The concurrency cutoff (N=2) applies to the
    no-drafter plan only (MERLIN_SPEC_LOOKUP_MAX_BATCH)."""
    if SPEC_LOOKUP_SWITCH in environ_in:
        return
    if (environ_in.get(QWEN4_SUFFIX_SWITCH) or "").strip() == "1" or (environ_in.get(QWEN4_SUFFIX_WIDE_SWITCH) or "").strip() == "1":
        return
    spec = (env.get("SPEC") or "mtp").strip()
    if spec not in ("dflash2", "mtp"):
        return
    if p.get("checkpoint") not in QWEN4_CHECKPOINTS and official_qwen4_kind(_read_config(ckpt)) != "moe":
        return
    env[SPEC_LOOKUP_SWITCH] = environ_in[SPEC_LOOKUP_SWITCH] = "1"
    if spec == "dflash2" and QWEN4_SUFFIX_SWITCH not in environ_in:
        environ_in[QWEN4_SUFFIX_SWITCH] = "0"
    notes.append(f"note: {p['id']} serves with lookup drafting by default ({SPEC_LOOKUP_SWITCH}=1"
                 f"{f', {QWEN4_SUFFIX_SWITCH}=0: lookup replaces the suffix hybrid' if spec == 'dflash2' else ''});"
                 f" {SPEC_LOOKUP_SWITCH}=0 turns it off")


HCSP_SWITCH, HCSP_MIN_TOKENS = "MERLIN_QWEN4_HCSP_PREFILL", "MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS"
HCSP_DEFAULT_MIN_TOKENS = 2048  # the engine's own default threshold
HCSP_DEFAULT_ROWS = ("fn-qwen4-35b-2x3090", "fn-qwen4-35b-abliterated-2x3090", "fn-qwen4-35b-thinkingcap-2x3090")


# New engine switches of 3.0.3.4 by row: on, or behind a "#" while their box run is still to come. Row id -> {switch: value}.
# The caller's own value wins; the way back is 0, for the row limit 4.
WAITING_SWITCHES: dict[str, dict[str, str]] = {
    "fn-quad-3090": {
        # "MERLIN_GDN_PREFILL_INLINE_WY": "1",  # fewer buffers in the recurrent layers for long prompts
        # "MERLIN_QWEN4_HC_FUSED": "1",  # hyper-connections in one kernel; only with its limit of 16 rows
        # "MERLIN_QWEN4_MOE_ALIGN_FUSED_512": "1",  # expert align in one launch
        # "MERLIN_FN_QSA_INT16_UNPACK": "1",  # works beside MERLIN_QWEN4_SM86_QSA_DECODE=1 only
    },
    "hy4.1flash-quad-3090": {
        "MERLIN_HY4_SWA_DECODE_MAX_ROWS": "32",  # up to 32 query rows of the window layers on the decode kernel
        "MERLIN_COLD_STAGE_PREFILL_OPT": "1",  # experts from host RAM are staged while the card computes
        "MERLIN_HY4_SKINNY_GEMM": "1",  # kernels for the small matrix products
    },
}
WAITING_SWITCHES["hy4.1flash-quad-3090-nop2p"] = dict(WAITING_SWITCHES["hy4.1flash-quad-3090"])  # none of them goes over P2P
# The drafter's token pick between two cards over P2P memory (GitHub #61 by brandon-nuttall): same tokens, with P2P only.
WAITING_SWITCHES["hy4.1flash-quad-3090"]["MERLIN_HY4_ARGMAX_IPC"] = "1"
# The same for a start with --swarm only: without it a step doesn't reach the 33 rows this kernel starts at.
SWARM_SWITCHES: dict[str, dict[str, str]] = {
    "hy4.1flash-quad-3090": {"MERLIN_HY4_SWA_MULTIROW": "1"},  # 33 to 64 query rows of the window layers in one pass
    # Hy4 Flash keeps the --swarm start of 3.0.3.3: the faster long prompts need memory its full KV pool doesn't leave.
    # They are values of the profile, so _row_hy4_speed_defaults takes these instead.
    "hy4flash-quad-3090": dict.fromkeys(("MERLIN_COLD_STAGE", "MERLIN_HY4_INDEXER_TILED_SCORER", "MERLIN_HY4_INDEXER_RADIX_SELECT",
                                         "MERLIN_HY4_PREFILL_ATTN", "MERLIN_HY4_OCC_KERNELS", "MERLIN_HY4_PREFILL_U16"), "0"),
}


class SwitchGroup(NamedTuple):
    """Switches that were measured together and go on together."""

    switches: dict[str, str]
    not_with: tuple[str, ...] = ()  # the caller's own vLLM flags that leave the group out


SVL_GRAPHS = SwitchGroup({"MERLIN_NEMOTRON_UNIFORM_VERIFY": "1"}, ("--compilation-config", "--enforce-eager"))
# Without VLLM_MERLIN_PP_DECODE_BALANCE: with it a step took 6 % longer with four requests, without it 8 % less (2026-12-26).
SVL_SPEED = SwitchGroup({
    "MERLIN_SPEC_COUNTS_ON_HOST": "1", "MERLIN_CAUSAL_CONV1D_NOSPEC": "1",
    "MERLIN_PREFILL_JIT_WARMUP": "1", "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE": "1", "VLLM_RECOVERSSM_PP_SPLIT_RECV": "1",
    "MERLIN_MAMBA2_COMMIT_GRAPH": "1", "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1", "MERLIN_PCIE_IPC_CPU_SETUP": "1"})
SVL_FOUR_DRAFTS = SwitchGroup({"SPEC_K": "4", "DRAFT_SAMPLE": "probabilistic", "MERLIN_MAMBA2_SM86_Q5_CONFIG": "1"},
                              ("--speculative-config",))
ORNITH_WAITS = SwitchGroup({
    "MERLIN_MOE_PLAN_CACHE": "1", "VLLM_FLASHINFER_PLAN_CACHE": "1",
    "MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC": "1", "VLLM_DRAFT_SEQ_LENS_NOSYNC": "1", "MERLIN_MOE_TARGET_SEQ_LENS_ASYNC": "1",
    "VLLM_TARGET_SEQ_LENS_ASYNC": "1", "VLLM_TARGET_SEQ_LENS_ASYNC_PP": "1", "VLLM_RECOVERSSM_COMMIT_GRAPH": "graph",
    "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE": "1", "VLLM_RECOVERSSM_PP_SPLIT_RECV": "1"})
ORNITH_HEAD = SwitchGroup({
    "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD": "1", "VLLM_MERLIN_DRAFT_HEAD_KERNEL": "1", "MERLIN_FOUR_CARD_DRAFT_GRAPHS": "1"},
    ("--speculative-config", "--compilation-config", "--enforce-eager", "--enable-lora"))
# Row id -> its groups; one behind a "#" still waits for its box run.
SWITCH_GROUPS: dict[str, tuple[SwitchGroup, ...]] = {
    "svl-quad-3090": (
        SVL_GRAPHS,  # complete CUDA graphs for the check of the drafts and for the drafter
        SVL_SPEED,  # counts on the host, commit graph, all-reduce over PCIe; measured with SVL_GRAPHS
        # SVL_FOUR_DRAFTS,  # up to four drafts, drawn by probability; measured with both
    ),
    "ornith-quad-3090": (
        ORNITH_WAITS,  # same tokens: fewer waits between CPU and GPU
        ORNITH_HEAD,  # the draft head on all four cards, with its graphs; measured with ORNITH_WAITS
    ),
}
# A default switch goes on only while another word has one of these values ("" = unset): the engine or the launcher
# refuses the pair otherwise, or the switch would do nothing.
GROUP_NEEDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "MERLIN_NEMOTRON_UNIFORM_VERIFY": ("UNIFORM_VERIFY", ("", "1")),
    "MERLIN_SPEC_COUNTS_ON_HOST": ("MERLIN_SPEC_LOOKUP", ("", "0")),
    "MERLIN_MAMBA2_COMMIT_GRAPH": ("VLLM_RECOVERSSM_COMMIT_GRAPH", ("", "1", "staged", "graph")),
    "MERLIN_PCIE_IPC_CPU_SETUP": ("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", ("1",)),
    "DRAFT_SAMPLE": ("SPEC_K", ("4",)),
    "MERLIN_MAMBA2_SM86_Q5_CONFIG": ("SPEC_K", ("4",)),
    "VLLM_FLASHINFER_PLAN_CACHE": ("MERLIN_MOE_PLAN_CACHE", ("1",)),
    "VLLM_DRAFT_SEQ_LENS_NOSYNC": ("MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC", ("1",)),
    "MERLIN_MOE_TARGET_SEQ_LENS_ASYNC": ("UV", ("", "1")),
    "VLLM_TARGET_SEQ_LENS_ASYNC": ("MERLIN_MOE_TARGET_SEQ_LENS_ASYNC", ("1",)),
    "VLLM_TARGET_SEQ_LENS_ASYNC_PP": ("VLLM_TARGET_SEQ_LENS_ASYNC", ("1",)),
    "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD": ("VLLM_MERLIN_DRAFT_HEAD_KERNEL", ("1",)),
    "MERLIN_FOUR_CARD_DRAFT_GRAPHS": ("VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD", ("1",)),
}


def switch_group_defaults(row: str, environ_in: dict[str, str], extra: list[str]) -> dict[str, str]:
    """What SWITCH_GROUPS sets for this start: nothing the caller set, nothing with P2P=off, and nothing that
    GROUP_NEEDS or the caller's own vLLM flags rule out."""
    given = {k: v.strip() for k, v in environ_in.items() if v.strip()}
    if not SWITCH_GROUPS.get(row) or given.get("P2P") == "off":
        return {}
    flags = {f.split(".")[0] for f in _flag_values(extra)}
    out: dict[str, str] = {}
    for group in SWITCH_GROUPS[row]:
        if not flags & set(group.not_with):
            out.update({k: v for k, v in group.switches.items() if k not in given})
    while drop := [k for k in out if k in GROUP_NEEDS
                   and {**out, **given}.get(GROUP_NEEDS[k][0], "") not in GROUP_NEEDS[k][1]]:
        for k in drop:
            del out[k]
    return out


def switch_group_notes(row: str, environ_in: dict[str, str], extra: list[str]) -> list[str]:
    """One note per group of SWITCH_GROUPS that only the caller's own vLLM flags leave out."""
    on = switch_group_defaults(row, environ_in, [])
    flags = {f.split(".")[0] for f in _flag_values(extra)}
    return [f"note: {' and '.join(sorted(flags & set(g.not_with)))} after -- leaves out {row}'s faster default "
            f"({', '.join(k for k in g.switches if k in on)})"
            for g in SWITCH_GROUPS.get(row, ()) if flags & set(g.not_with) and on.keys() & g.switches.keys()]


# Qwen4 on two RTX 3090, for the profile and the finetunes that follow it: one entry per box run, empty until the run passed.
QWEN4_TWO_CARD_SWITCHES: dict[str, dict[str, str]] = {
    # run qwen4: the sparse attention prepared in one kernel, its FP8 KV read two bytes at a time at 16 to 64 rows
    "qwen4": {"MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86": "1", "MERLIN_QWEN4_QSA_INT16_UNPACK": "1"},
    # the same run, with the DFlash2 drafter only: candidates in one exchange, the mask token embedded once
    "qwen4:dflash2": {"MERLIN_DRAFT_PACKED_TOPK": "1", "MERLIN_DFLASH2_ONE_MASK_ROW": "1"},
}
# Qwen4 on four RTX 3090 with DFlash2: the draft length follows the acceptance. It needs this row's own step times
# ("rows:ms,rows:ms", run q4sweep), prompt steps of 2,048 tokens and the older hybrid drafter instead of lookup. "" = off.
QWEN4_ADAPTIVE_ROWS = ("fn-qwen4-35b-quad-3090", "fn-qwen4-35b-abliterated-quad-3090", "fn-qwen4-35b-thinkingcap-quad-3090")
QWEN4_ADAPTIVE_STEP_MS = ""
# The same profiles, one entry per box run like QWEN4_TWO_CARD_SWITCHES. Run qwen4q, with the DFlash2 drafter only:
# its candidates in one exchange, the mask token embedded once.
QWEN4_FOUR_CARD_SWITCHES: dict[str, dict[str, str]] = {
    "qwen4q:dflash2": {"MERLIN_DRAFT_PACKED_TOPK": "1", "MERLIN_DFLASH2_ONE_MASK_ROW": "1"},
    # off with the MTP drafter, which read long prompts more slowly with it (2026-12-30), and without one (the same prompt steps); DFlash2 keeps it
    "qwen4mtp:mtp": {"MERLIN_QWEN4_HC_SM8X_DOWN": "0"},
    "qwen4none:none": {"MERLIN_QWEN4_HC_SM8X_DOWN": "0"},
}


def _qwen4_adaptive_default(reg: dict, p: dict, env: dict[str, str], environ_in: dict[str, str], notes: list[str]) -> None:
    """All of it or nothing: a caller's word for one of the settings, or --swarm, keeps today's start."""
    ours = {"CHUNK": str(QWEN4_ADAPTIVE_W_MAX_CHUNK), QWEN4_SUFFIX_SWITCH: "1", QWEN4_ADAPTIVE_W_SWITCH: "1",
            "MERLIN_QWEN4_STEP_MS": QWEN4_ADAPTIVE_STEP_MS}
    if (not QWEN4_ADAPTIVE_STEP_MS or p["id"] not in QWEN4_ADAPTIVE_ROWS or not _follows_base(reg, p, QWEN4_ADAPTIVE_ROWS[0])
            or (env.get("SPEC") or "mtp") != "dflash2" or swarm_requested(environ_in)
            or any((environ_in.get(k) or "").strip() for k in (*ours, SPEC_LOOKUP_SWITCH, QWEN4_SUFFIX_WIDE_SWITCH, "DFLASH2_K"))):
        return
    env.update(ours)
    environ_in.update(ours)
    notes.append(f"note: {p['id']} drafts as many tokens as the acceptance allows ({QWEN4_ADAPTIVE_W_SWITCH}=1, prompt steps of "
                 f"{QWEN4_ADAPTIVE_W_MAX_CHUNK} tokens); {QWEN4_ADAPTIVE_W_SWITCH}=0 turns it off")


def _waiting_switches(p: dict, environ_in: dict[str, str], reg: dict | None = None, drafter: str = "") -> dict[str, str]:
    """What WAITING_SWITCHES, with --swarm SWARM_SWITCHES and on Qwen4's profiles QWEN4_TWO_CARD_SWITCHES or
    QWEN4_FOUR_CARD_SWITCHES turn on."""
    on = {**WAITING_SWITCHES.get(p["id"], {}), **(SWARM_SWITCHES.get(p["id"], {}) if swarm_requested(environ_in) else {})}
    for rows, runs in ((HCSP_DEFAULT_ROWS, QWEN4_TWO_CARD_SWITCHES), (QWEN4_ADAPTIVE_ROWS, QWEN4_FOUR_CARD_SWITCHES)):
        if reg is not None and p["id"] in rows and _follows_base(reg, p, rows[0]):
            for run, switches in runs.items():
                if run.partition(":")[2] in ("", drafter):
                    on.update(switches)
    return {k: v for k, v in on.items() if not (environ_in.get(k) or "").strip()}


# Flash-Next on four RTX 3090 with P2P and the MTP drafter: wider prompt steps while nobody decodes, and those steps
# split over each card pair. "" / False = off by default. The first row is the base; a finetune gets both only while it
# follows the base's env as well (_follows_base).
FN_LONG_PROMPT_ROWS = ("fn-quad-3090", "fn-swift1.5-quad-3090", "fn-swift1.5-huihui-quad-3090")
FN_IDLE_DEFAULT = "2048"
FN_HCSP_PP_DEFAULT = True
# Whether a start with more context than the row's usual one gets both as well. They need about 200 MiB more per card, and a
# prompt beyond 262,144 tokens needs that memory itself: serve.kv_cache_memory_long is the pin that leaves room for both.
FN_LONG_CONTEXT_WIDE = True
# Extra vLLM flags that size the steps themselves: with one of them the wider step stays off.
FN_STEP_FLAGS = ("--enable-chunked-prefill", "--no-enable-chunked-prefill", "--long-prefill-token-threshold-adaptive",
                 "--block-size", "--compilation-config", "-cc")
# With --swarm and the MTP drafter these rows keep their own KV pool as well; a finetune's again only while it follows
# the base's env. The other rows, and a start with more context than usual, take serve.kv_cache_memory_unmeasured with --swarm.
FN_SWARM_POOL_ROWS = FN_LONG_PROMPT_ROWS


def _names_connector(extra: list[str]) -> bool:
    return any(a.split("=", 1)[0].replace("_", "-") == "--kv-transfer-config" for a in extra)


# The KV pins of 3.0.3.3's Qwen4 rows with 21,19: with DFlash2 the split is 20,20 since 3.0.3.4 and the pool larger
QWEN4_PINS_BEFORE_2020 = {"kv_cache_memory": 15061745664, "kv_blocks": 1197, "swarm": 14118027264}
# Flash-Next's DFlash2 pin of 3.0.3.3, on the profiles that had DFlash2 there
FN_DFLASH2_PIN_BEFORE = 3628072960
FN_DFLASH2_ROWS_BEFORE = ("fn-quad-3090", "fn-swift1.5-quad-3090", "fn-swift1.5-huihui-quad-3090",
                          "fn-swift1.5-quad-3090-nop2p", "fn-swift1.5-huihui-quad-3090-nop2p")
# The profiles that go back to that pin when a start replaces a setting their pool was sized with. Flash-Next without P2P has had
# DFlash2 only since 3.0.3.4: it has the layout and the pin of its two variants, so the same smaller pool.
FN_DFLASH2_ROWS_SMALLER = (*FN_DFLASH2_ROWS_BEFORE, "fn-quad-3090-nop2p")


def _other_split(environ_in: dict[str, str], own: list[int]) -> str | None:
    """The caller's PP_PARTITION where it isn't the split ``own`` that the row's KV pool was sized with."""
    mine = (environ_in.get("PP_PARTITION") or "").strip()
    return mine if mine and mine != ",".join(map(str, own)) else None


def _larger_chunk(environ_in: dict[str, str], own: int) -> str | None:
    """Why a KV pool sized with prompt steps of ``own`` tokens doesn't fit: the caller's CHUNK is larger. None otherwise."""
    mine = (environ_in.get("CHUNK") or "").strip()
    return f"CHUNK={mine} is more than the profile's {own}" if _digits(mine) and int(mine) > int(own) else None


def _pool_word_lost(p: dict[str, Any], environ_in: dict[str, str], extra: list[str]) -> str | None:
    """Why this start goes without a memory setting, the split or the prompt step of the row that its KV pool was sized with,
    or None. Its pool is then ``serve.kv_cache_memory_unmeasured``, the one before those."""
    if larger := _larger_chunk(environ_in, p["serve"]["max_num_batched_tokens"]):
        return larger
    if len(p["layout"].get("partition") or ()) > 1 and (split := _other_split(environ_in, p["layout"]["partition"])):
        return f"PP_PARTITION={split} replaces the split {','.join(map(str, p['layout']['partition']))}"
    head = "MERLIN_FOUR_CARD_HEAD_PP_COMM"  # =0 brings the draft head's own communicator back, on the rows whose pool was sized without it
    if R.row_env(p).get(head) == "1" and (environ_in.get(head) or "").strip() not in ("", "1"):
        return f"your {head}={environ_in[head].strip()} replaces the profile's 1"
    return _memory_word_lost(R.row_env(p), environ_in, extra)


def _holds_context(p: dict[str, Any], spec: str, pin: int, chunk: str | None, size: int) -> bool:
    """Whether one request of ``size`` tokens fits a KV pool of ``pin`` bytes per card, as the context check counts it."""
    flags = {"--kv-cache-memory-bytes": str(pin), "--use-replayssm": "on", "--max-num-batched-tokens": chunk or "0"}
    try:
        return size <= C.one_request_limit(argparse.Namespace(profile=p, caller_env={"SPEC": spec}), flags)
    except ValueError:
        return True  # the check itself says what is wrong


def _memory_word_lost(row: dict[str, str], environ_in: dict[str, str], extra: list[str]) -> str | None:
    """Why the start goes without one of the memory settings in the row's environment, or None."""
    for k, v in zip(FN_HEAD_ROW_POOL_WORDS, FN_POOL_WORD_VALUES):
        mine = (environ_in.get(k) or "").strip()
        if row.get(k) != v or mine == v:
            continue
        if k == "PYTORCH_CUDA_ALLOC_CONF":
            if not mine and _names_connector(extra):
                return "--kv-transfer-config names a KV connector"
            if mine and "expandable_segments:true" not in mine.lower():
                return f"your {k} has no {v}"
        elif mine and not (_digits(mine) and 0 < int(mine) < int(v)):
            return f"your {k}={mine} replaces the profile's {v}"
    return None


def _follows_base(reg: dict, p: dict, base_id: str) -> bool:
    """Whether a finetune's row starts with its base's env. One with an "env" line of its own in profiles/flash-next.json keeps
    the settings it was tested with, so it doesn't get the base's newer launcher defaults either."""
    return p["id"] == base_id or R.row_env(p) == R.row_env(R.get_profile(reg, base_id))


def _fn_step_flags_fit(extra: list[str], need: int, lpt: str | None) -> bool:
    """Whether the caller's extra vLLM flags leave room for a step of ``need`` tokens and change nothing else about the steps."""
    flags = _flag_values(extra)
    for name in ("--max-num-batched-tokens", "--max-num-scheduled-tokens"):
        if name in flags and (_engine_int(flags[name], True) or 0) < need:
            return False
    return (flags.get("--long-prefill-token-threshold", lpt) == lpt
            and not any(x.split("=")[0] in FN_STEP_FLAGS for x in extra))


def _fn_decode_step(extra: list[str], seqs: int, k: int) -> int:
    """The verify rows of a full batch as the step budget is checked with them later: the caller's own --max-num-seqs counts
    before the profile's."""
    return (_engine_int(_flag_values(extra).get("--max-num-seqs", ""), False) or seqs) * (1 + k)


HCSP_PP_SWITCH = "MERLIN_QWEN4_HCSP_PREFILL_PP"


def _fn_long_prompt_defaults(reg: dict, p: dict, environ_in: dict[str, str], extra: list[str], spec_method: str, chunk: str | None,
                             lpt: str | None, runs: bool, decode_step: int, longer: int | None, notes: list[str]) -> None:
    """Both only in the start they were measured in: a caller's own step size, slice length, prefill balance, --swarm
    or a flag that sizes the steps keeps them off, because the engine refuses some of those beside them. An exported
    switch always wins."""
    if (p["id"] not in FN_LONG_PROMPT_ROWS or not _follows_base(reg, p, FN_LONG_PROMPT_ROWS[0]) or spec_method != "mtp" or not runs
            or chunk != str(p["serve"]["max_num_batched_tokens"])
            or lpt != FN_LPT_DEFAULT or swarm_requested(environ_in)
            or any((environ_in.get(k) or "").strip() for k in ("MERLIN_PREFILL_BALANCE_MIN_SLICES", FN_PREFILL_BALANCE))
            or not _fn_step_flags_fit(extra, int(FN_IDLE_DEFAULT or 0) + decode_step, lpt)):
        return
    said = lambda name: (environ_in.get(name) or "").strip()  # noqa: E731
    if longer and not FN_LONG_CONTEXT_WIDE:
        if not said(FN_PREFILL_RUNS_IDLE):
            notes.append(f"note: context {longer:,}: the prompt steps keep {chunk} tokens, because long prompts need the memory that wider ones take")
        return
    if FN_IDLE_DEFAULT and not said(FN_PREFILL_RUNS_IDLE):
        environ_in[FN_PREFILL_RUNS_IDLE] = FN_IDLE_DEFAULT
        notes.append(f"note: {p['id']} takes up to {FN_IDLE_DEFAULT} prompt tokens per step while nobody decodes, by default; "
                     f"{FN_PREFILL_RUNS_IDLE}=0 turns it off")
    widest, least = said(FN_PREFILL_RUNS_IDLE), said(HCSP_MIN_TOKENS) or str(HCSP_DEFAULT_MIN_TOKENS)
    if (not FN_HCSP_PP_DEFAULT or said(HCSP_SWITCH) or said(HCSP_PP_SWITCH) or not widest.isdigit()
            or not least.isdigit() or int(widest) < int(least) or decode_step >= int(least)
            or any(x.split("=")[0] in ("--enable-hc-sp", "--enable-dbo", "--ubatch-size") for x in extra)
            or environ_in.get("VLLM_BATCH_INVARIANT", "0").strip() not in ("", "0")):
        return
    environ_in[HCSP_SWITCH] = environ_in[HCSP_PP_SWITCH] = "1"
    notes.append(f"note: {p['id']} splits those steps over each card pair by default ({HCSP_SWITCH}=1, {HCSP_PP_SWITCH}=1); "
                 f"{HCSP_SWITCH}=0 turns it off")


def _qwen4_hcsp_default(reg: dict, p: dict, environ_in: dict[str, str], extra: list[str], spec_method: str, chunk: str | None,
                        decode_step: int, notes: list[str]) -> None:
    """qwen4-hcsp-prefill: long prompt steps share the hyper-connection work between both cards by default on the
    2 x 3090 Qwen4 rows under DFlash2, the setup it was measured on (first token about 8 % sooner at 32K and 131K). The
    engine refuses the switch at PP > 1 and when no prompt step reaches its threshold, or a decode step does: the MTP and
    --swarm chunks (1,024), a small CHUNK and a very high SEQS therefore keep it off. An exported switch always wins."""
    if HCSP_SWITCH in environ_in or p["id"] not in HCSP_DEFAULT_ROWS or spec_method != "dflash2":
        return
    if any(x.split("=")[0] in ("--enable-hc-sp", "--enable-dbo", "--ubatch-size", "--compilation-config", "-cc") for x in extra):
        return  # the engine refuses the first three beside the switch; a caller's capture sizes may reach the threshold
    if environ_in.get("VLLM_BATCH_INVARIANT", "0").strip() not in ("", "0"):
        return  # the engine refuses the switch beside batch-invariant mode
    raw = (environ_in.get(HCSP_MIN_TOKENS) or str(HCSP_DEFAULT_MIN_TOKENS)).strip()
    if not raw.isdigit() or chunk is None or int(chunk) < int(raw) or decode_step >= int(raw):
        return
    environ_in[HCSP_SWITCH] = "1"
    notes.append(f"note: {p['id']} splits long prompt steps over both cards by default ({HCSP_SWITCH}=1); {HCSP_SWITCH}=0 turns it off")
    # the compiled kernels are tuned at a decode size as well: only beside the split, so it goes on here
    if _follows_base(reg, p, HCSP_DEFAULT_ROWS[0]):
        environ_in.setdefault("MERLIN_QWEN4_HCSP_DECODE_TUNE", "1")


def _engine_cudagraph_rules(repo: Path):
    """The engine's CUDA-graph size rules (vllm/merlin/cudagraph_sizes.py, standard library only), read from ``repo``,
    else this checkout."""
    import importlib.util
    path = Path(repo) / "vllm/merlin/cudagraph_sizes.py"
    if not path.is_file():
        path = REPO / "vllm/merlin/cudagraph_sizes.py"
    try:
        spec = importlib.util.spec_from_file_location("_merlin_cudagraph_sizes", path)
        rules = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = rules
        spec.loader.exec_module(rules)
    except OSError as e:
        raise LaunchError(f"cannot read the engine's CUDA-graph size rule {path} ({e})", 2) from None
    return rules


def _spec_lookup_cutoff(environ_in: dict[str, str], k: int, seqs: str, repo: Path) -> int | None:
    """lookup-cutoff: the no-drafter lookup concurrency cutoff N (MERLIN_SPEC_LOOKUP_MAX_BATCH, a positive whole number,
    default SPEC_LOOKUP_DEFAULT_MAX_BATCH) of a lookup-only plan (``k`` > 0), or None when it changes no graph: no lookup,
    N >= SEQS, or an engine tree whose rules predate the cutoff."""
    if not k:
        return None
    raw = environ_in.get(SPEC_LOOKUP_MAX_BATCH)
    if raw is not None and not (raw.isascii() and raw.isdigit() and int(raw) >= 1):
        raise ConfigRefusal(f"{SPEC_LOOKUP_MAX_BATCH} must be a positive whole number (requests), got '{raw}'")
    n = SPEC_LOOKUP_DEFAULT_MAX_BATCH if raw is None else int(raw)
    if n >= int(seqs) or not hasattr(_engine_cudagraph_rules(repo), "lookup_cutoff_capture"):
        return None
    return n


def _spec_lookup_capture(capture: list[int], k: int, seqs: str, budget: str, repo: Path,
                         cutoff: int | None = None) -> tuple[list[int], tuple[list[int], list[int]] | None]:
    """The capture list the engine records for a lookup-only plan, and None or the (prefill token sizes,
    decode request sizes) pair the plan states with it. The engine does not capture an explicit list as given: it rounds
    each size up to whole requests at the decode widths 1 and 1 + K and captures every request count at both widths (32
    graphs from the 17 a SEQS=24 list names). The plan declares that list, settled so the engine keeps it unchanged, by the
    engine's own rule (``_engine_cudagraph_rules``): the memory plan counts every graph and the argv lists what is captured.
    A plan without the lookup (``k`` 0) is unchanged.

    lookup-cutoff: with a cutoff (``cutoff``, from ``_spec_lookup_cutoff``) ``capture`` is the lookup-off list. The width-1
    graphs keep its request counts and the prefill graphs its sizes (above the cutoff every step is plain decode and pads to
    the lookup-off graph); the width-1 + K graphs run at ``cutoff`` requests or fewer and add only their token counts. The
    plan states the prefill and decode sizes beside the recorded list, so the engine feeds no rounding back."""
    if not k:
        return capture, None
    rules = _engine_cudagraph_rules(repo)
    if cutoff is not None:
        recorded, decode = rules.lookup_cutoff_capture(capture, k, cutoff, int(seqs), int(budget))
        return recorded, (sorted({s for s in capture if s <= int(budget)}), decode)
    return rules.settled_capture_sizes(
        capture, rules.lookup_decode_query_lens(1 + k, k, int(seqs)), int(seqs), int(budget)), None


QWEN4_SUFFIX_MAX_RUNNING = 2


def _q4_suffix_k(environ_in: dict[str, str], q4dfl: dict | None, spec_method: str, k: int, notes: list[str]) -> int:
    """the engine's draft width K of a Qwen4-35B-A3B SPEC=dflash2 plan. The default
    hybrid (MERLIN_QWEN4_SUFFIX_DRAFT on, the engine default) drafts the DFlash2 K on suffix steps: ``k`` unchanged, so
    the plan is the plain DFlash2 plan. Only the opt-in wide mode (MERLIN_QWEN4_SUFFIX_WIDE=1 with the hybrid not
    switched off) raises num_speculative_tokens to 15 (a 16-wide verify), so the step budget, the CUDA-graph capture
    list and the hybrid-state floor are sized from 15 (the plan's --speculative-config keeps the row's K; the engine
    widens it). Any other plan returns ``k`` unchanged. The engine reads both switches strictly ("1" is on)."""
    if (q4dfl is None or spec_method != "dflash2" or environ_in.get(QWEN4_SUFFIX_WIDE_SWITCH) != "1"
            or environ_in.get(QWEN4_SUFFIX_SWITCH, "1") != "1"):
        return k
    if k >= QWEN4_SUFFIX_MAX_DRAFT:
        return k  # the engine refuses K >= 15 with the switch on; its message names it
    notes.append(f"note: {QWEN4_SUFFIX_WIDE_SWITCH}=1: the engine verifies {QWEN4_SUFFIX_MAX_DRAFT + 1} tokens per sequence "
                 f"(suffix drafts at <= {QWEN4_SUFFIX_MAX_RUNNING} running requests, DFlash2 K={k} above): the step budget, "
                 f"the capture list and the hybrid-state floor are sized for {QWEN4_SUFFIX_MAX_DRAFT + 1} rows")
    return QWEN4_SUFFIX_MAX_DRAFT


def dflash2_rows(reg: dict) -> list[str]:
    """The profile rows with a qualified DFlash2 geometry (serve.dflash2: PP split, chunk, KV pin)."""
    return [q["id"] for q in reg["profiles"] if (q.get("serve") or {}).get("dflash2")]


def dflash2_override_warnings(profile: dict, env: dict[str, str]) -> list[str]:
    """Geometry overrides stay available for A/B runs, but carry no DFlash2 qualification."""
    dfl = profile["serve"].get("dflash2")
    if env.get("SPEC") != "dflash2" or not dfl:
        return []
    # GitHub #51: a swarm launch with a covered DFlash2 swarm block qualifies that block's pin, not the standalone one
    kv_pin = (swarm_dflash2_gate(profile)["kv_cache_memory"]
              if swarm_requested(env) and swarm_dflash2_ok(profile) else dfl["kv_cache_memory"])
    qualified = {"PP_PARTITION": ",".join(map(str, dfl["partition"])), "KV_BYTES": str(kv_pin)}
    return [
        f"SPEC=dflash2: {key}={env[key]} overrides qualified {key}={value}; untested geometry may fail the "
        "8 MP image floor or change the qualified token pool"
        for key, value in qualified.items() if env.get(key) and env[key] != value
    ]


# The Flash-Next family's checkpoint shapes (Flash-Next's own values are the defaults, so a
# Flash-Next checkpoint or a plan without a readable config.json gets exactly the shipped figures)
FN_SHAPES = {
    "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4, "hidden_size": 2560, "hc_count": 4, "ple_conv_kernel_size": 4, "ngram_size": 3,
    "num_key_value_heads": 2, "head_dim": 256, "heads_per_ngram": 8, "ngram_vocab_size_base": 20000000,
    "ple_embed_dim": 2560,
}


def fn_shapes(cfg: dict[str, Any] | None) -> dict[str, int]:
    """The Flash-Next-family shapes the launcher sizes with, read from a checkpoint's config.json (text_config, or the
    top level of a text-only one); a missing or non-integer key keeps Flash-Next's value."""
    text = (cfg.get("text_config") if isinstance(cfg, dict) and isinstance(cfg.get("text_config"), dict) else cfg) or {}
    out = dict(FN_SHAPES)
    for key in out:
        v = text.get(key)
        if type(v) is int and v > 0:
            out[key] = v
    ple = text.get("ple_layer_ids")
    # a config that names no PLE layers and no PLE dtype has no table (check_ple_table's PLE_NONE); one that names the
    # table's dtype (or no config at all) is the Flash-Next one-layer table
    out["ple_layers"] = len(ple) if isinstance(ple, list) else (1 if not text or "ple_embedding_dtype" in text else 0)
    return out


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def ple_table_rows(cfg: dict[str, Any] | None) -> tuple[int, int]:
    """(rows, width) of a checkpoint's PLE n-gram table as the engine lays it out (qwen4_exp ngram_embedding
    _make_vocab_layout): per PLE layer d, n-gram heads h = heads_per_ngram x (ngram_size - 1), head k's vocabulary is
    the (d x h + k + 1)-th prime above ngram_vocab_size_base - 1, the layer's rows rounded up to
    make_ngram_vocab_size_divisible_by; width = ple_embed_dim / h. Qwen4-35B-A3B: 160,003,584 x 128 (its checkpoint's
    128 BF16 shards of 1,250,028 x 128 sum to exactly this; qwen4-day1)."""
    s = fn_shapes(cfg)
    text = (cfg.get("text_config") if isinstance(cfg, dict) and isinstance(cfg.get("text_config"), dict) else cfg) or {}
    div = text.get("make_ngram_vocab_size_divisible_by")
    div = div if type(div) is int and div > 0 else 1
    heads = s["heads_per_ngram"] * (s["ngram_size"] - 1)
    rows, prime = 0, s["ngram_vocab_size_base"] - 1
    for _ in range(s["ple_layers"]):
        layer = 0
        for _ in range(heads):
            prime += 1
            while not _is_prime(prime):
                prime += 1
            layer += prime
        rows += -(-layer // div) * div
    return rows, s["ple_embed_dim"] // heads


def ple_fp8_gib_of_config(cfg: dict[str, Any] | None) -> float:
    """Host RAM of a checkpoint's FP8 PLE table (1 byte per element of ple_table_rows); a Flash-Next config (or none)
    keeps Flash-Next's measured 47.68 GiB. Qwen4-35B-A3B: 160,003,584 x 128 B = 19.07 GiB (its BF16 table 38.15)."""
    s = fn_shapes(cfg)
    if s["ple_layers"] == 0:
        return 0.0
    if s["ple_layers"] == 1 and all(
            s[k] == FN_SHAPES[k] for k in ("ngram_vocab_size_base", "ple_embed_dim", "heads_per_ngram", "ngram_size")):
        return FN_PLE_FP8_GIB
    rows, width = ple_table_rows(cfg)
    return round(rows * width / 2**30, 2)


def _flash_next_min_block(tp: int, fp8: bool, k: int, cfg: dict[str, Any] | None = None) -> int:
    """Hybrid page floor for the pinned Flash-Next family, without importing the engine, from the checkpoint's shapes
    (``cfg``, its config.json; Flash-Next's when None)."""
    s = fn_shapes(cfg)
    # qwen4_exp/nvidia/model.py: BF16 conv + FP32 GDN state / RecoverSSM record, sharded by TP;
    # the BF16 PLE conv is replicated.
    conv_dim = 2 * s["linear_num_key_heads"] * s["linear_key_head_dim"] + s["linear_num_value_heads"] * s["linear_value_head_dim"]
    vh, kd, vd = s["linear_num_value_heads"], s["linear_key_head_dim"], s["linear_value_head_dim"]
    gdn = (2 * conv_dim * (s["linear_conv_kernel_dim"] - 1 + k) + 4 * vh * kd * vd) // tp
    if k:
        gdn += 4 * vh * (k + 1) * (kd + vd + 1) // tp
    ple = 2 * s["hidden_size"] * s["hc_count"] * ((s["ple_conv_kernel_size"] - 1) * s["ngram_size"] + k) if s["ple_layers"] else 0
    # FullAttentionSpec: K + V, the KV heads (replicated above their count), head_dim.
    token_bytes = 2 * max(1, s["num_key_value_heads"] // tp) * s["head_dim"] * (1 if fp8 else 2)
    # QSA's backend requires a multiple of 16 (platforms/interface.py:_align_hybrid_block_size).
    return 16 * ((max(gdn, ple) + 16 * token_bytes - 1) // (16 * token_bytes))


def _fn_prefill_runs(env: dict[str, str], environ_in: dict[str, str], extra: list[str], chunk: str, block: str,
                     floor: int, notes: list[str], lpt: str | None = None) -> bool:
    """Whether the Flash-Next prefill runs are on (PREFILL_RUNS: unset or blank = 1, the default; 0 = off).

    A long cold prompt alternates with the running sessions in runs of full CHUNK-token steps and decode-only windows
    instead of sharing every step. The default steps aside, with a note, when the chunk cannot tile the block (an
    explicit BLOCK_SIZE that CHUNK does not divide, or one below the hybrid floor that the engine raises); PREFILL_RUNS=1
    refuses those instead. Combinations the engine refuses fail here first, naming the knob to change."""
    knob = (env.get("PREFILL_RUNS") or "").strip()
    if knob not in ("", "0", "1"):
        raise ConfigRefusal(f"PREFILL_RUNS must be 1 (on, the default) or 0 (off), got '{knob}'")
    if knob == "0":
        return False
    b, q = int(block), int(chunk)
    why = fix = None
    if b < floor:
        why = f"BLOCK_SIZE={block} is below the hybrid-state floor {floor} (the engine picks the block)"
        fix = f"set BLOCK_SIZE to at least {floor}, with CHUNK dividing it or a whole multiple of it"
    elif b % q and q % b:
        why = f"CHUNK={chunk} does not tile the {block}-token block"
        fix = "use a CHUNK that divides BLOCK_SIZE or is a whole multiple of it"
    if why:
        if knob == "1":
            raise ConfigRefusal(f"PREFILL_RUNS=1: {why}; {fix}, or PREFILL_RUNS=0")
        sliced = f"long prompts are sliced at {lpt} tokens (LPT)" if lpt else "long prompts are not sliced (LPT=0)"
        notes.append(f"note: prefill runs off: {why}; {sliced} (PREFILL_RUNS=0 silences this)")
        return False
    if (environ_in.get("VLLM_MERLIN_DECODE_FIRST") or "").strip() == "1":
        raise ConfigRefusal("VLLM_MERLIN_DECODE_FIRST=1 cannot be combined with the prefill runs, on by default on "
                            "Flash-Next: set PREFILL_RUNS=0 to use it (experimental), or unset "
                            "VLLM_MERLIN_DECODE_FIRST")
    interval = _flag_values(extra).get("--prefill-schedule-interval")
    if interval not in (None, "1"):
        raise ConfigRefusal(f"--prefill-schedule-interval {interval} cannot be combined with the prefill runs, on by "
                            "default on Flash-Next: set PREFILL_RUNS=0 to use the interval, or drop the flag")
    return True


def _engine_int(value: str, readable: bool) -> int | None:
    """``value`` as the engine's argument parser reads it, or None where the parser refuses it: ``int()`` for
    --max-num-seqs (so ``+12`` is 12), and for the token budgets also the ``k/m/g/t`` (x1000) and ``K/M/G/T`` (x1024)
    suffixes of ``human_readable_int`` (vllm/utils/argparse_utils.py; ``1K`` is 1024)."""
    try:
        v = value.strip()
        m = re.fullmatch(r"(\d+(?:\.\d+)?)([kKmMgGtT])", v) if readable else None
        if m is None:
            return int(v)
        number, suffix = m.groups()
        if suffix.islower():
            return int(float(number) * 10 ** (3 * ("kmgt".index(suffix) + 1)))
        return int(number) * 2 ** (10 * ("KMGT".index(suffix) + 1))
    except (ValueError, OverflowError):
        return None


# Smallest per-request prefill cap the prefill runs accept (CHUNK and a nonzero LPT); the engine's own floor is
# vllm/merlin/prefill_runs.py MIN_PREFILL_TOKENS (a test keeps the two equal).
FN_PREFILL_RUNS_MIN_TOKENS = 256
# vllm/merlin/prefill_balance.py MIN_SLICES (a test keeps the two equal): the balance acts from this many LPT per CHUNK.
FN_PREFILL_BALANCE_SLICES = 8
# Every engine setting the prefill runs' start-up check reads: flag -> (argparse dest, how the engine parses it).
FN_PREFILL_RUNS_FLAGS = {
    "--max-num-batched-tokens": ("max_num_batched_tokens", "tokens"),
    "--max-num-scheduled-tokens": ("max_num_scheduled_tokens", "tokens"),
    "--max-num-seqs": ("max_num_seqs", "int"),
    "--prefill-schedule-interval": ("prefill_schedule_interval", "int"),
    "--data-parallel-size": ("data_parallel_size", "int"),
    "--long-prefill-token-threshold": ("long_prefill_token_threshold", "int"),
    "--long-prefill-token-threshold-adaptive": ("long_prefill_token_threshold_adaptive", "bool"),
    "--enable-chunked-prefill": ("enable_chunked_prefill", "bool"),
    "--disable-chunked-mm-input": ("disable_chunked_mm_input", "bool"),
    "--block-size": ("block_size", "int"),
    "--mamba-block-size": ("mamba_block_size", "int"),
    "--speculative-config": ("speculative_config", "spec"),
}
FN_PREFILL_RUNS_ADVICE = ("drop the extra flag and set CHUNK (the prefill chunk), SEQS / --swarm (the sequence slots) or "
                          "LPT instead, or PREFILL_RUNS=0 to turn the prefill runs off")
_SERVE_PARSER: list = []  # [(parser, defaults) or None], built on first use


def _engine_serve_parser():
    """vLLM's own ``vllm serve`` argument parser and its defaults, or None where the engine does not import (the
    launcher then resolves the flags itself and refuses every spelling it cannot resolve)."""
    if not _SERVE_PARSER:
        try:
            from vllm.entrypoints.common.cli_args import make_arg_parser
            from vllm.utils.argparse_utils import FlexibleArgumentParser
            parser = FlexibleArgumentParser()
            serve = parser.add_subparsers(dest="subparser").add_parser("serve")
            make_arg_parser(serve)
            _SERVE_PARSER.append((serve, vars(serve.parse_args([]))))
        except Exception:  # noqa: BLE001 - any import or construction failure: the launcher's own resolution
            _SERVE_PARSER.append(None)
    return _SERVE_PARSER[0]


def _fn_prefill_runs_extra(extra: list[str]) -> dict[str, object]:
    """The settings of FN_PREFILL_RUNS_FLAGS the extra flags change, by argparse dest, as the engine reads them."""
    if any(a == "--config" or a.startswith("--config=") for a in extra):
        raise ConfigRefusal("extra --config: a config file can set the step budgets and cadence the prefill runs are "
                            f"sized from, which the launcher does not read; pass those flags on the command line, "
                            f"{FN_PREFILL_RUNS_ADVICE}")
    dests = {d for d, _ in FN_PREFILL_RUNS_FLAGS.values()}
    engine = _engine_serve_parser()
    if engine is not None:
        parser, defaults = engine
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parsed = vars(parser.parse_args(list(extra)))
        except SystemExit:
            parsed = None  # the engine refuses these flags at start-up anyway; resolve the runs' flags below
        if parsed is not None:
            return {d: v for d, v in parsed.items() if d in dests and v != defaults.get(d)}
    # No engine here (or flags its parser refuses): resolve exact spellings (underscores, =, the short forms) and
    # refuse anything argparse could expand to one of these flags (an abbreviation).
    names = set(FN_PREFILL_RUNS_FLAGS) | {"--no-" + f[2:] for f, (_, kind) in FN_PREFILL_RUNS_FLAGS.items()
                                           if kind == "bool"}
    for arg in extra:
        head = arg.partition("=")[0]
        if head.startswith("--"):
            name = head.partition(".")[0].replace("_", "-")
            if len(name) > 2 and name not in names and any(f.startswith(name) for f in names):
                raise ConfigRefusal(f"extra {head}: an abbreviation of {', '.join(sorted(f for f in names if f.startswith(name)))}, "
                                    f"which the prefill runs are sized from; spell the flag out, {FN_PREFILL_RUNS_ADVICE}")
    out: dict[str, object] = {}
    given = _flag_values(extra)
    for flag, (dest, kind) in FN_PREFILL_RUNS_FLAGS.items():
        if flag not in given:
            continue
        raw = given[flag]
        if kind == "bool":
            value: object = {"on": True, "off": False}.get(raw)
        elif kind == "spec":
            value = raw
        else:
            value = _engine_int(raw, kind == "tokens")
        if value is None:
            raise ConfigRefusal(f"extra {flag} {raw!r}: not a value the engine accepts; {FN_PREFILL_RUNS_ADVICE}")
        out[dest] = value
    return out


def _speculative_config_alias(arg: str) -> bool:
    """An abbreviation argparse would expand to --speculative-config (never the exact spelling or its forms)."""
    if not arg.startswith("--") or _speculative_config_arg(arg) is not None:
        return False
    name = arg.partition("=")[0].partition(".")[0].replace("_", "-")
    return len(name) > 2 and "--speculative-config".startswith(name)


def _extra_speculative_config(extra: list[str]) -> dict | None:
    """The speculative config the exact extra spellings give, as vLLM combines them (JSON objects in order, then the
    dotted keys), or None when there are none."""
    objects: list[str] = []
    dotted: dict[str, Any] = {}
    seen = False
    i = 0
    while i < len(extra):
        parsed = _speculative_config_arg(extra[i])
        i += 1
        if parsed is None:
            continue
        seen = True
        path, raw = parsed
        if raw is None:
            raw = extra[i] if i < len(extra) else ""
            i += 1
        if not path:
            objects.append(raw)
            continue
        value: Any = raw.split(",") if path.endswith("+") else _dotted_value(raw)
        node = dotted
        keys = path.rstrip("+").split(".")
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[keys[-1]] = value
    if not seen:
        return None
    spec: dict[str, Any] = {}
    for raw in objects:
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = None
        if not isinstance(obj, dict):
            raise ConfigRefusal(f"extra --speculative-config {raw!r} is not a JSON object: the prefill runs' step budget "
                                f"cannot be sized from it; {FN_PREFILL_RUNS_ADVICE}")
        spec.update(_spec_keys(obj))
    spec.update(_spec_keys(dotted))
    return spec


def _longer_context(extra: list[str], maxlen: str, usual: int) -> int | None:
    """The start's context if it is longer than ``usual``. An unreadable size is refused with its own sentence later."""
    try:
        size = C.vllm_size(_flag_values(extra).get("--max-model-len") or maxlen)
    except ValueError:
        return None
    return size if size > usual else None


def _long_context_pin(srv: dict[str, Any], environ_in: dict[str, str], extra: list[str], longer: int | None, usual: int,
                      notes: list[str]) -> str:
    """The row's KV pin, or ``serve.kv_cache_memory_long`` where the context is longer than ``usual``: a prompt beyond it
    needs more working memory beside the pool. The caller's own pin always wins."""
    pin, given = srv["kv_cache_memory"], _flag_values(extra)
    long_pin = srv.get("kv_cache_memory_long")
    if not longer or not long_pin or (environ_in.get("KV_BYTES") or "").strip() or "--kv-cache-memory-bytes" in given:
        return str(pin)
    notes.append(f"note: context {longer:,} is longer than {usual:,}: KV pin {long_pin} B instead of {pin} B, because long prompts "
                 "need more memory beside the KV pool; KV_BYTES sets another one")
    return str(long_pin)


def pin_at_context(plan: Plan, size: int, flags: dict[str, str]) -> str:
    """The KV pin this start gets with a context of ``size``. ``plan`` was built without it: setup asks before the
    checkpoint is there, and a longer context can't be built without its config.json."""
    srv, env, pin = plan.profile["serve"], plan.caller_env, flags.get("--kv-cache-memory-bytes")
    usual = srv.get("max_model_len") or 262144
    if (env.get("SPEC") or "mtp") != "mtp" or pin != str(srv.get("kv_cache_memory")) or (env.get("KV_BYTES") or "").strip():
        return pin
    if swarm_requested(env) and srv.get("kv_cache_memory_unmeasured"):  # not measured there with the larger pools
        srv = {**srv, "kv_cache_memory_long": srv["kv_cache_memory_unmeasured"]}
    return _long_context_pin(srv, env, [], size if size > usual else None, usual, [])


# Qwen4: 1M positions x 64 x 4 bytes on every card, beside the KV pool, which is a fixed size
QWEN4_ROPE_FP32, QWEN4_ROPE_FP32_BYTES = "VLLM_MERLIN_QSA_ROPE_FP32", 256 << 20


def _qwen4_rope_pin(p: dict[str, Any], env: dict[str, str], environ_in: dict[str, str], extra: list[str], geo: dict[str, Any] | None,
                    pin: str, notes: list[str]) -> str:
    """The profile's KV pin less the whole KV blocks the exact position table needs, if the caller turned it on. The
    caller's own pin stays as it is."""
    if (env.get(QWEN4_ROPE_FP32) or "").strip() != "1" or p.get("checkpoint") not in QWEN4_CHECKPOINTS:
        return pin
    if (environ_in.get("KV_BYTES") or "").strip() or "--kv-cache-memory-bytes" in _flag_values(extra):
        notes.append(f"note: {QWEN4_ROPE_FP32}=1 needs {QWEN4_ROPE_FP32_BYTES >> 20} MiB per card beside your KV size")
        return pin
    srv = p["serve"]
    block = geo["kv_cache_memory"] // geo["kv_blocks"] if geo else srv["kv_cache_memory"] // p["capacity"]["kv_blocks"]
    block -= block % (256 << 10)  # a KV block is a multiple of 256 KiB; a pin may hold a part of one more
    less = -(-QWEN4_ROPE_FP32_BYTES // block)
    notes.append(f"note: {QWEN4_ROPE_FP32}=1: KV pin {int(pin) - less * block} B instead of {pin} B, {less} KV blocks less for "
                 f"its table of {QWEN4_ROPE_FP32_BYTES >> 20} MiB per card")
    return str(int(pin) - less * block)


def _fn_idle_chunk(env: dict[str, str], chunk: int) -> int:
    """The prompt tokens a step may take while no session decodes; 0 = off, the default."""
    raw = (env.get(FN_PREFILL_RUNS_IDLE) or "").strip()
    if raw in ("", "0"):
        return 0
    if not _digits(raw) or int(raw) <= chunk or int(raw) % chunk:
        raise ConfigRefusal(f"{FN_PREFILL_RUNS_IDLE}={raw!r} must be a whole multiple of CHUNK={chunk} and larger than it, "
                            "or 0 (off, the default)")
    return int(raw)


def _fn_prefill_runs_final(plan: Plan) -> None:
    """With the prefill runs on: validate the settings the engine will read, after the extra flags and the
    speculative-config merge, against the runs' start-up check (vllm/merlin/prefill_runs.py ``refusals``). Raises the
    budget by the drafting slots when the merged speculative config drafts in parallel. Refuses, naming the knob and
    PREFILL_RUNS=0, what the engine would refuse."""
    if plan.env.get(FN_PREFILL_RUNS) != "1":
        return
    advice = FN_PREFILL_RUNS_ADVICE
    chunk = int(plan.env["VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS"])
    floor = FN_PREFILL_RUNS_MIN_TOKENS
    if chunk < floor:
        raise ConfigRefusal(f"CHUNK={chunk} is below the prefill runs' {floor}-token floor for the per-step prefill cap: "
                            f"raise CHUNK, or PREFILL_RUNS=0")
    user = _fn_prefill_runs_extra(plan.extra)
    # Exact spellings were merged into the recipe's config (or, with no recipe config, pass through and are resolved
    # here); only an abbreviation of the flag escapes both.
    user_spec = _extra_speculative_config(plan.extra)
    alias = [a.partition("=")[0] for a in plan.extra if _speculative_config_alias(a)]
    if alias or ("speculative_config" in user and user_spec is None):
        raise ConfigRefusal(f"extra {alias[0] if alias else 'flag'}: an abbreviation the engine reads as "
                            "--speculative-config, which the launcher does not merge or check; spell it "
                            f"--speculative-config, or {advice}")
    recipe = _flag_values(plan.args)
    interval = user.get("prefill_schedule_interval", 1)
    if interval != 1:
        raise ConfigRefusal(f"--prefill-schedule-interval {interval} (from the extra flags) cannot be combined with the "
                            "prefill runs, on by default on Flash-Next: set PREFILL_RUNS=0 to use the interval, or drop "
                            "the flag")
    for dest, bad, why in (("data_parallel_size", lambda v: v > 1, "data parallelism"),
                           ("enable_chunked_prefill", lambda v: v is False, "chunked prefill off"),
                           ("disable_chunked_mm_input", lambda v: v is True, "--disable-chunked-mm-input")):
        if dest in user and bad(user[dest]):
            raise ConfigRefusal(f"{why} (from the extra flags) cannot be combined with the prefill runs; {advice}")
    lpt = user.get("long_prefill_token_threshold", int(recipe.get("--long-prefill-token-threshold", "0")))
    if 0 < lpt < floor:
        raise ConfigRefusal(f"LPT / --long-prefill-token-threshold {lpt} is below the prefill runs' {floor}-token floor "
                            f"for a per-request prefill cap: set LPT={floor} or more, LPT=0, or PREFILL_RUNS=0")
    block = user.get("mamba_block_size") or user.get("block_size") or int(recipe["--block-size"])
    if block % chunk and chunk % block:
        raise ConfigRefusal(f"the block size {block} (from the extra flags) does not tile CHUNK={chunk}: set BLOCK_SIZE "
                            f"instead, or PREFILL_RUNS=0")
    # The step budget holds the widest step: CHUNK, or the idle chunk when it is on.
    idle, widest, word = _fn_idle_chunk(plan.env, chunk), chunk, "CHUNK"
    if idle:
        widest, word = idle, FN_PREFILL_RUNS_IDLE
        if block % idle and idle % block:
            raise ConfigRefusal(f"{FN_PREFILL_RUNS_IDLE}={idle} does not tile the {block}-token block: use a value that "
                                "divides it or is a whole multiple of it, or 0")
        if (lpt and chunk >= FN_PREFILL_BALANCE_SLICES * lpt
                and (plan.env.get(FN_PREFILL_BALANCE) or "1").strip() != "0"):
            raise ConfigRefusal(f"{FN_PREFILL_RUNS_IDLE}={idle} and the prefill balance (on at CHUNK={chunk} with LPT={lpt}) "
                                f"both size the steps without a decoder: set {FN_PREFILL_RUNS_IDLE}=0 or "
                                f"{FN_PREFILL_BALANCE}=0")
    # The speculative config the engine reads: the recipe's with the extra spellings merged in, or (no recipe config,
    # SPEC=none) the extra spellings themselves, which pass through to the engine.
    spec = json.loads(recipe["--speculative-config"]) if "--speculative-config" in recipe else (user_spec or {})
    if spec and not isinstance(spec.get("num_speculative_tokens"), int):
        raise ConfigRefusal("an extra --speculative-config without a whole num_speculative_tokens: the prefill runs' "
                            f"step budget cannot be sized from it; give num_speculative_tokens, or {advice}")
    k = int(spec.get("num_speculative_tokens", 0))
    if not spec and plan.env.get(SPEC_LOOKUP_SWITCH) == "1":
        k = SPEC_LOOKUP_NO_DRAFTER_K  # the engine synthesizes the lookup-only config (no drafting slots)
    # Every method verifies 1 + K tokens per decode row (the formula below). Drafting slots per row
    # (SpeculativeConfig.max_num_new_slots_for_drafting): 0 for MTP, EAGLE, n-gram and DFlash; parallel drafting
    # K - 1; a draft model 1, or K with parallel drafting. The prefill lookahead is 0 for n-gram, 1 for EAGLE-family
    # drafters, K for multi-module MTP: always at most K, far below the 256-token chunk floor.
    method, parallel = spec.get("method"), bool(spec.get("parallel_drafting"))
    if method in ("dflash", "dspark") or not k:
        drafting = 0
    elif method == "draft_model":
        drafting = k if parallel else 1
    else:
        drafting = k - 1 if parallel else 0
    seqs = int(recipe["--max-num-seqs"])
    budget = int(recipe["--max-num-batched-tokens"])
    sized = widest + seqs * (1 + k) + (seqs + 1) * drafting
    if sized > budget:
        budget = sized
        pos = plan.args.index("--max-num-batched-tokens") + 1
        plan.notes.append(f"note: the speculative config ({k} tokens, {drafting} drafting slots per row) sizes the "
                          f"prefill runs' step budget to {budget}")
        plan.args[pos] = str(budget)
    n = user.get("max_num_seqs", seqs)
    batched = user.get("max_num_batched_tokens", budget)
    scheduled = user.get("max_num_scheduled_tokens") or batched
    if min(n, batched, scheduled) < 1:
        raise ConfigRefusal(f"extra step budget or sequence slots below 1; {advice}")
    need = widest + n * (1 + k)
    need_input = need + (n + 1) * drafting
    if scheduled < need or batched < need_input:
        raise ConfigRefusal(
            f"the prefill runs need --max-num-batched-tokens of at least {need_input} and --max-num-scheduled-tokens "
            f"of at least {need} tokens ({word} {widest} + {n} sequence slots x {1 + k}"
            + (f" + {n + 1} x {drafting} drafting slots" if drafting else "")
            + f"); after the extra flags they are {batched} and {scheduled}: {advice}")


def _fn_prefill_runs_env(env: dict[str, str], environ_in: dict[str, str], extra: list[str], runs: bool, chunk: str,
                         seqs: str, k: int, notes: list[str],
                         spec_ticks: tuple[int, tuple[float, float, float]] | None = None) -> str:
    """The engine's step budget (--max-num-batched-tokens) and the prefill runs exports.

    On: CHUNK stays the prefill chunk and the budget gains one verify row per sequence (seqs x (1 + k) tokens), so
    decode rows never shrink a chunk (1024 + 8 x 4 = 1056 on fn-quad-3090). Off: the budget is CHUNK and none of the
    prefill runs variables reach the engine, as before the runs existed.

    spec_ticks: the selected drafter's measured tick costs from the profile as (chunk they were measured at, costs)
    (DFlash2 only; None for MTP and SPEC=none, which keep the engine default). The first cost is one full-chunk step,
    so they are exported only when the effective CHUNK equals the measured one, and only when the caller has not
    exported VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS, which always wins; the note says which source the engine got.

    An exported idle chunk (FN_PREFILL_RUNS_IDLE) takes CHUNK's place in the budget: it is the widest step."""
    for name in FN_PREFILL_RUNS_LAUNCHER:
        mine = environ_in.get(name)
        if mine is not None and (not runs or mine != {FN_PREFILL_RUNS: "1"}.get(name, chunk)):
            notes.append(f"note: {name}={mine!r} from your environment dropped: PREFILL_RUNS and CHUNK set it")
        env.pop(name, None)
    if not runs:
        for name in (*FN_PREFILL_RUNS_TUNABLES, FN_PREFILL_RUNS_IDLE):
            env.pop(name, None)
        return chunk
    env.pop(FN_PREFILL_RUNS_IDLE, None)
    idle = _fn_idle_chunk(environ_in, int(chunk))
    if idle:
        env[FN_PREFILL_RUNS_IDLE] = str(idle)
        notes.append(f"note: {FN_PREFILL_RUNS_IDLE}={idle}: steps take up to {idle} prompt tokens while no session decodes, "
                     f"{chunk} otherwise; experimental, and the wider step needs more working memory beside the KV pool")
    budget = str(max(int(chunk), idle) + int(seqs) * (1 + k))
    env[FN_PREFILL_RUNS] = "1"
    env["VLLM_MERLIN_PREFILL_RUNS_CHUNK_TOKENS"] = chunk
    for name in FN_PREFILL_RUNS_TUNABLES:
        mine = (environ_in.get(name) or "").strip()
        measured = spec_ticks if spec_ticks and name == FN_PREFILL_RUNS_TICK_COSTS else None
        profile = ",".join(repr(v) for v in measured[1]) if measured else None
        if mine:
            notes.append(f"note: {name}={mine!r} from your environment overrides the prefill runs' default"
                         + (f" (the SPEC=dflash2 profile value {profile} is not used)" if profile else ""))
            env[name] = mine
        elif measured and int(chunk) != measured[0]:
            notes.append(f"note: the measured SPEC=dflash2 tick costs ({profile}) apply only at CHUNK={measured[0]}; "
                         f"CHUNK={chunk} here, so the engine default {name} is in use and the decode window is not "
                         f"calibrated for this chunk (export {name} to set your own)")
            env.pop(name, None)
        elif profile:
            notes.append(f"note: {name}={profile} from the SPEC=dflash2 profile values, measured at CHUNK={measured[0]} "
                         "(a longer decode window during a long ingest, so the cold first token comes about 18 to 19 "
                         f"percent later; MTP is unchanged); export {name} to override")
            env[name] = profile
        else:
            env.pop(name, None)
    env.setdefault("VLLM_MERLIN_PREFILL_RUNS_DECODE_SHARE", FN_PREFILL_RUNS_SHARE)
    return budget


# Test / emulation only: merlin serve matches every card as this VRAM class (GiB), e.g. 20 on 24 GB cards holding 4 GiB of
# ballast for the shipped-row gate. Down only; selection only: nothing in the engine argv or env changes (the gate passes
# its own --gpu-memory-utilization). Unset or blank = off.
# The Hy4 words that ride CUDA IPC peer buffers: a P2P-off row (hy4flash-quad-3090-nop2p) carries and passes none of them.
HY4_IPC_WORDS = ("MERLIN_LATENT_IPC", "MERLIN_HY4_DCP_IPC", "MERLIN_HY4_DCP_IPC_INDEXER", "MERLIN_HY4_ARGMAX_IPC")
EMULATE_VRAM_CLASS = "MERLIN_EMULATE_VRAM_CLASS"


def emulated_vram_class(environ: dict, vram_mibs: list[int]) -> tuple[int, str] | None:
    """(class GiB, loud note) when MERLIN_EMULATE_VRAM_CLASS is set, None when off. A value that is not one of the VRAM
    classes, or above a card's own class (emulating up), is a LaunchError."""
    raw = (environ.get(EMULATE_VRAM_CLASS) or "").strip()
    if not raw:
        return None
    if not (raw.isascii() and raw.isdigit()) or int(raw) not in R.VRAM_CLASSES:
        raise ConfigRefusal(f"{EMULATE_VRAM_CLASS}={raw!r}: use one of the VRAM classes "
                            f"{', '.join(map(str, R.VRAM_CLASSES))} (GiB), or unset it")
    cls = int(raw)
    real = [R.vram_class(m / 1024) or m / 1024 for m in vram_mibs]
    if not real:
        raise ConfigRefusal(f"{EMULATE_VRAM_CLASS}={cls}: no GPU to emulate")
    if any(cls > r for r in real):
        raise ConfigRefusal(f"{EMULATE_VRAM_CLASS}={cls}: emulation goes down only; these cards are "
                            f"{', '.join(sorted({f'{r:g}' for r in real}))} GiB")
    sizes = " + ".join(sorted({f"{r:g}" for r in real}))
    return cls, (f"EMULATION: treating {len(real)} x {sizes} GiB cards as {cls} GiB class ({EMULATE_VRAM_CLASS}={cls}) - "
                 "not a supported configuration")


class _DboAction(argparse.BooleanOptionalAction):
    """vLLM's ``EnableDisableAction`` (vllm/utils/argparse_utils.py), copied: ``--enable-x`` also answers to
    ``--disable-x`` (the inverse) and ``--no-enable-x``; the last one given wins."""

    _inverse_prefixes = {"--enable-": "--disable-", "--disable-": "--enable-"}

    def __init__(self, option_strings, dest, *args, **kwargs):
        super().__init__(option_strings, dest, *args, **kwargs)
        inverses = [inverse + opt.removeprefix(prefix) for opt in option_strings
                    for prefix, inverse in self._inverse_prefixes.items() if opt.startswith(prefix)]
        negated = {opt for opt in self.option_strings if opt not in option_strings}
        self.negative_option_strings = negated | set(inverses)
        self.option_strings = [*self.option_strings, *inverses]

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, option_string not in self.negative_option_strings)


class _DboParser(argparse.ArgumentParser):
    def error(self, message):  # argparse would exit; the launcher reports it
        raise argparse.ArgumentError(None, message)


# One vLLM option that shares a leading stem with each real option below, so that an abbreviation which is
# ambiguous in vLLM's parser (--u, --e, --en, --enable-, --d, --disable-, --no-enable-, ...) is ambiguous here and an
# abbreviation vLLM resolves (--ubatch-s, --enable-d, --disable-d, --no-enable-d) resolves to the same flag.
# tests/merlin_cpu/test_hy4_logits_cap.py checks every prefix against the engine's own parser.
_DBO_STEM_NEIGHBOURS = ("--uds", "--enable-auto-tool-choice", "--disable-auto-tool-choice",
                        "--no-enable-auto-tool-choice")


def _dbo_fallback_parser() -> argparse.ArgumentParser:
    """The options vLLM declares for dual-batch overlap (``--enable-dbo``, ``--ubatch-size``), built the way vLLM
    builds them, with argparse's own abbreviation and ``int`` handling."""
    parser = _DboParser(add_help=False, allow_abbrev=True, exit_on_error=False)
    parser.add_argument("--enable-dbo", action=_DboAction, default=False)
    parser.add_argument("--ubatch-size", type=int, default=1)
    for name in _DBO_STEM_NEIGHBOURS:
        parser.add_argument(name, action="store_true")
    return parser


def _flexible_args(extra: list[str]) -> list[str]:
    """What vLLM's ``FlexibleArgumentParser`` does to the argv before argparse sees it: underscores in the flag name
    (up to the first ``.``) become dashes."""
    out = []
    for arg in extra:
        if arg.startswith("--"):
            key, eq, value = arg.partition("=")
            head, dot, tail = key[2:].partition(".")
            arg = "--" + head.replace("_", "-") + dot + tail + eq + value
        out.append(arg)
    return out


def _extra_dbo_by_hand(extra: list[str]) -> bool:
    """The engine's DBO resolution without the engine: the same argparse options (last of --enable-dbo / --disable-dbo
    wins, ``--ubatch-size`` read by ``int``, abbreviations as argparse resolves them), then ParallelConfig.use_ubatching
    = enable_dbo or ubatch_size above 1. A --config file is not read: refused. A flag vLLM's parser refuses is refused."""
    if any(a == "--config" or a.startswith("--config=") for a in extra):
        raise ConfigRefusal("extra --config: a config file can set --enable-dbo / --ubatch-size, which the launcher "
                            "cannot read here (the engine does not import); pass those flags on the command line")
    try:
        parsed, _ = _dbo_fallback_parser().parse_known_args(_flexible_args(extra))
    except (argparse.ArgumentError, ValueError) as err:
        raise ConfigRefusal(f"extra flags: vLLM's parser refuses them ({err}); fix the dual-batch flags") from err
    return bool(parsed.enable_dbo) or parsed.ubatch_size > 1


def _extra_dbo(extra: list[str]) -> bool:
    """True when the extra vllm args turn on dual-batch overlap, as vLLM resolves them: ParallelConfig.use_ubatching is
    enable_dbo or ubatch_size above 1. With the engine importable its own ``vllm serve`` parser decides (last of
    --enable-dbo / --disable-dbo wins, --config files expand, abbreviations resolve); otherwise, and for spellings that
    parser refuses, the launcher's own resolution of the exact spellings."""
    engine = _engine_serve_parser()
    if engine is not None:
        parser, _ = engine
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parsed = vars(parser.parse_args(list(extra)))
        except (SystemExit, Exception):  # noqa: BLE001 - refused flags or an unreadable --config: resolve by hand
            parsed = None
        if parsed is not None and "enable_dbo" in parsed and "ubatch_size" in parsed:
            return bool(parsed["enable_dbo"]) or int(parsed["ubatch_size"] or 0) > 1
    return _extra_dbo_by_hand(extra)


def _row_hy4_speed_defaults(p: dict, environ_in: dict, env: dict, notes: list[str],
                            extra: list[str] | None = None) -> None:
    """a hy4flash row's speed-flag defaults
    (registry ROW_HY4_SPEED): each applies unless the caller exports
    the name; a non-blank caller value wins, so NAME=0 opts out of one flag. The
    row's MERLIN_COLD_EXPERTS_ADAPTIVE and MERLIN_COLD_STAGE apply only with the cold-expert offload on
    (they work on the offload's experts; without one they have nothing to do; _cold_stage_env has dropped and noted a
    caller's own MERLIN_COLD_STAGE then). The row's capacity words
    (registry ROW_HY4_CAPACITY, the 1M opt-in row) apply the same way."""
    swarm = SWARM_SWITCHES.get(p["id"], {}) if swarm_requested(env) else {}
    for k, v in R.row_env(p).items():
        if k not in R.ROW_HY4_SPEED + R.ROW_HY4_CAPACITY:
            continue
        v = swarm.get(k, v)
        if not env.get(FN_COLD_EXPERTS[0]) and (k == FN_COLD_STAGE[0] or k == "MERLIN_COLD_EXPERTS_ADAPTIVE" and k not in environ_in):
            continue
        mine = (environ_in.get(k) or "").strip()
        if mine and mine != v:
            notes.append(f"note: {k}={mine!r} from your environment overrides the {p['id']} row's {k}={v}")
        env[k] = mine or v

    # The long-prefill workspace needs INDEXER_SELECT=1 and serial
    # execution (no DBO); the engine refuses to build the indexer otherwise. An inherited row value is dropped when
    # a prerequisite is off (same parent/child pattern as the DCP IPC below); a caller's own =1 is a LaunchError.
    ws = "MERLIN_HY4_PREFILL_WORKSPACE"
    env.pop(HY4_WS_DROPPED, None)
    if env.get(ws) == "1":
        missing = None
        if env.get("MERLIN_HY4_INDEXER_SELECT") != "1":
            missing = "MERLIN_HY4_INDEXER_SELECT=1"
        elif _extra_dbo(extra or []):
            missing = "serial execution (no --enable-dbo / --ubatch-size above 1)"
        if missing:
            if (environ_in.get(ws) or "").strip():
                raise ConfigRefusal(f"{ws}=1 requires {missing}")
            env[ws] = "0"
            env[HY4_WS_DROPPED] = "1"  # read and removed by _build_hy4flash (the cap below)
            notes.append(f"note: {ws}=1 from the {p['id']} row is dropped: it requires {missing}")

    # Disabling the parent drops its inherited child.
    ipc = "MERLIN_HY4_DCP_IPC"
    indexer_ipc = "MERLIN_HY4_DCP_IPC_INDEXER"
    for name in (ipc, indexer_ipc):
        if name in env:
            value = env[name].strip()
            if not value:
                del env[name]
            elif value in ("0", "1"):
                env[name] = value
            else:
                raise ConfigRefusal(f"{name} must be 0 or 1, got {env[name]!r}")
    if env.get(ipc, "0") == "0" and env.get(indexer_ipc) == "1":
        if (environ_in.get(indexer_ipc) or "").strip():
            raise ConfigRefusal(f"{indexer_ipc}=1 requires {ipc}=1")
        env[indexer_ipc] = "0"


def _row_cold_experts(p: dict, environ_in: dict, repo: Path, vision: bool = False) -> tuple[dict, str | None]:
    """The cold-expert knobs for ``_cold_experts_env``: the caller's, over the row's ``env`` defaults (the row's profile
    is relative to the repo). A caller's MERLIN_COLD_EXPERTS replaces the row's profile, and blank or 0 turns the offload
    off; a caller's non-blank layer / hot-fraction value replaces the row's. With pictures on the split is HY4_VISION_COLD
    for every list, the caller's included: the list gives the order only. Returns (knobs, origin note or None)."""
    row = {k: v for k, v in R.row_env(p).items() if k in FN_COLD_EXPERTS}
    own = (environ_in.get(FN_COLD_EXPERTS[0]) or "").strip()
    if vision and own not in COLD_EXPERTS_OFF:  # the caller's list, the vision split
        knobs = dict(environ_in)
        for k, v in HY4_VISION_COLD.items():
            knobs[k] = (environ_in.get(k) or "").strip() or v
        data = H41.expert_list(own)
        ranking = data.get("ranking") if data else None
        if isinstance(ranking, dict):  # an unreadable list is the engine checker's to name
            split = [x.strip() for x in knobs[FN_COLD_EXPERTS[1]].split(",") if x.strip()]
            missing = [x for x in split if x not in ranking]
            if missing:
                raise ConfigRefusal(f"{FN_COLD_EXPERTS[0]}: {own} has no expert order for layer {', '.join(missing)}, which "
                                    f"the split with pictures needs (layers {knobs[FN_COLD_EXPERTS[1]]}); give a list that "
                                    "ranks them, unset it for the row's own, or serve with VISION=0")
        return knobs, None
    if not row.get(FN_COLD_EXPERTS[0]) or FN_COLD_EXPERTS[0] in environ_in:
        return environ_in, None  # no row default, or the caller decides (a path, or blank / 0 = off)
    # The row's profile from ``repo``, else from this
    # checkout (as _cold_experts_plan_module reads the checker)
    rel = row[FN_COLD_EXPERTS[0]]
    # The BF16 Engram pack has its own config.json, so the
    # row's profile has a sibling bound to it (same expert counts; the experts are identical)
    if (environ_in.get(HY4_ENGRAM_ENV) or "").strip().lower() == "bf16" and rel.endswith(".json"):
        alt = rel[: -len(".json")] + "-bf16.json"
        if (Path(repo) / alt).is_file() or (REPO / alt).is_file():
            rel = alt
    if vision:  # the tower's room; a caller's own value still wins below
        row.update(HY4_VISION_COLD)
    where = Path(repo) / rel
    knobs = {FN_COLD_EXPERTS[0]: str(where if where.is_file() else REPO / rel)}
    for k in FN_COLD_EXPERTS[1:]:
        knobs[k] = (environ_in.get(k) or "").strip() or row.get(k, "")
    return knobs, (f"{FN_COLD_EXPERTS[0]}: the {p['id']} row's default (export {FN_COLD_EXPERTS[0]}=0 to turn the offload "
                   "off, or a profile path to replace it)")


def _cold_experts_plan_module(repo: Path):
    """The engine's own cold-expert profile module (standard library only), for a profile that is on: the launcher
    validates it exactly as the engine will. Read from ``repo``, else from this checkout."""
    import importlib.util
    path = Path(repo) / "vllm/merlin/cold_experts_plan.py"
    if not path.is_file():
        path = REPO / "vllm/merlin/cold_experts_plan.py"
    try:
        spec = importlib.util.spec_from_file_location("_merlin_cold_experts_plan", path)
        plan_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = plan_mod  # dataclasses resolve annotations through sys.modules
        spec.loader.exec_module(plan_mod)
    except OSError as e:
        raise LaunchError(f"{FN_COLD_EXPERTS[0]}: cannot read the profile checker {path} ({e})", 2) from None
    return plan_mod


def _cold_experts_env(environ_in: dict, env: dict, notes: list, ckpt, repo: Path) -> None:
    """Off (unset, blank or 0, the engine's reading) needs nothing but this module: the knobs are not exported, and an
    override left set while off is ignored with a note. A profile is validated with the engine's module."""
    prof, layers, frac = ((environ_in.get(k) or "").strip() for k in FN_COLD_EXPERTS)
    if prof in COLD_EXPERTS_OFF:
        for k in FN_COLD_EXPERTS:
            env.pop(k, None)
        ignored = [k for k, v in zip(FN_COLD_EXPERTS[1:], (layers, frac)) if v]
        if ignored:
            notes.append(f"note: {' and '.join(ignored)} set but {FN_COLD_EXPERTS[0]} is off (unset, blank or 0): "
                         "ignored and not exported")
        return
    plan_mod = _cold_experts_plan_module(repo)
    path = str(Path(prof).expanduser().resolve())
    probe = {FN_COLD_EXPERTS[0]: path, FN_COLD_EXPERTS[1]: layers, FN_COLD_EXPERTS[2]: frac}
    try:
        st = plan_mod.settings_from_env(probe)
        status = plan_mod.check_checkpoint(st.profile, str(ckpt) if ckpt else None)
    except plan_mod.ProfileError as e:
        raise ConfigRefusal(f"{FN_COLD_EXPERTS[0]}: {e}") from None
    for k, v in probe.items():
        if v:
            env[k] = v
    notes.append(f"{FN_COLD_EXPERTS[0]}: static cold-expert offload, layers {','.join(map(str, st.layers))}, "
                 f"hot_frac {st.hot_frac:g}, profile {path} ({_COLD_EXPERTS_STATUS.get(status, status)})")


def _cold_stage_env(environ_in: dict, env: dict, notes: list, *, include_adaptive: bool) -> None:
    """Cold-expert staging. Off (MERLIN_COLD_STAGE unset, blank or 0) touches nothing: the plan is the one
    without this knob. On with the cold-expert offload on, the caller's stage knobs (and, on Flash-Next, the
    adaptive-hot tunables, which that builder otherwise strips) are exported; on with the offload off, they are
    dropped and noted. A value the engine rejects (not 0 or 1) is exported as it is, so it fails at boot."""
    if (environ_in.get(FN_COLD_STAGE[0]) or "").strip() in COLD_EXPERTS_OFF:
        return
    names = FN_COLD_STAGE + (FN_COLD_ADAPTIVE if include_adaptive else ())
    if not env.get(FN_COLD_EXPERTS[0]):
        for k in names:
            env.pop(k, None)
        notes.append(f"note: {FN_COLD_STAGE[0]} set but {FN_COLD_EXPERTS[0]} is off: ignored and not exported")
        return
    exported = []
    for k in names:
        v = (environ_in.get(k) or "").strip()
        if v:
            env[k] = v
            exported.append(f"{k}={v}")
        else:
            env.pop(k, None)
    notes.append(f"{FN_COLD_STAGE[0]}: cold-expert staging on ({' '.join(exported)})")


# what the note says for each result of the engine's checkpoint check of the hot-expert profile
_COLD_EXPERTS_STATUS = {
    "ok": "matches the checkpoint",
    "placeholder": "not tied to a checkpoint",
    "unknown": "checked against the checkpoint at boot: no local config.json to compare yet",
}


def _q4_drafter_fix(checkpoint: str, draft_repo: str) -> str:
    """how to get the drafter a DFlash2-default row needs, and the opt-out."""
    return (f"fetch {draft_repo} with `merlin pull {checkpoint} --spec dflash2` (or `./setup.sh --model {checkpoint}`) and "
            f"set DFLASH2_MODEL to its folder, or serve the MTP head with SPEC=mtp (--spec mtp); it is never switched to MTP "
            f"for you")


def _build_flash_next(reg, p, checkpoint, ckpt, env, extra, repo: Path) -> Plan:
    environ_in = dict(env)
    base = dict(reg["base"])
    ck = reg.get("checkpoints", {}).get(p.get("checkpoint", "flash-next"), {})
    base.update(ck)
    lay, srv, ic = p["layout"], p["serve"], p["interconnect"]
    fp8 = srv["kv_cache_dtype"] == "fp8_e4m3"
    root = repo.as_posix()
    here = f"{root}/models/flash-next"  # the vanilla release assets (scales/, topo_select.py)
    cwd = os.getcwd()
    notes: list[str] = []
    # A row that carries serve.default_spec = dflash2 (the Qwen4-35B-A3B
    # rows, every one since 3.0.3.0) serves DFlash2 when the caller names no drafter; SPEC=mtp (--spec mtp) selects MTP.
    # The drafter is never swapped for MTP behind the caller's back: a missing one fails below, naming the pull command.
    spec_defaulted = False
    if not env.get("SPEC") and p.get("checkpoint") in QWEN4_CHECKPOINTS and row_default_spec(p) == "dflash2":
        env["SPEC"] = environ_in["SPEC"] = "dflash2"
        spec_defaulted = True
        notes.append(f"note: {p['id']} serves DFlash2 by default (SPEC=dflash2); SPEC=mtp (--spec mtp) selects the MTP head")
    _qwen4_adaptive_default(reg, p, env, environ_in, notes)  # before the lookup drafter, which it replaces
    _qwen4_lookup_default(p, env, environ_in, ckpt, notes)
    # SPEC=dflash2 on a profile with a qualified DFlash2 geometry (serve.dflash2: PP split, chunk, KV pin) takes it as
    # its defaults; KV_BYTES / CHUNK / PP_PARTITION still override.
    # A Qwen4-35B-A3B row takes SPEC=dflash2 only from its own serve.qwen4_dflash2
    # geometry (RadixArk's block-8 drafter, an opt-in box A/B setting); the Flash-Next serve.dflash2 rules never apply.
    q4dfl = None
    if (env.get("SPEC") or "mtp") == "dflash2" and p.get("checkpoint") in QWEN4_CHECKPOINTS:
        q4dfl = srv.get("qwen4_dflash2")
        if q4dfl is None:
            rows = [q["id"] for q in reg["profiles"] if (q.get("serve") or {}).get("qwen4_dflash2")]
            raise ConfigRefusal(f"SPEC=dflash2: {p['id']} has no Qwen4-35B-A3B DFlash2 geometry (serve.qwen4_dflash2); "
                                f"rows with one: {', '.join(rows)}. Use SPEC=mtp (the default) here")
    dfl = (srv.get("dflash2") or None) if (env.get("SPEC") or "mtp") == "dflash2" and q4dfl is None else None
    if (env.get("SPEC") or "mtp") == "dflash2" and dfl is None and q4dfl is None:
        # the MTP pin is too high for the DFlash2 drafter (3.63e9 vs 4.1e9 B on 4 x 3090): no boot on the MTP geometry
        raise ConfigRefusal(f"SPEC=dflash2: {p['id']} ({srv['kv_cache_dtype']} KV) has no "
                            f"qualified DFlash2 geometry (its KV pin is the MTP one); DFlash2 rows: {', '.join(dflash2_rows(reg))}. "
                            "Use SPEC=mtp (the default) here")
    # A swarm launch (SWARM=1) of a row whose swarm cap carries its own KV pin
    # (serve.kv_tier_seqs.kv_cache_memory) takes that pin: the 24-seat step's serve-time transients on the last PP stage
    # (QSA selection logits, sampler and MTP rows) do not fit under the 8-seat pin (a 24-seat run went OOM in
    # the QSA prefill selection on PP stage 1). KV_BYTES still overrides; a row without the field keeps its pin.
    swarm_pin = ((swarm_gate(p) or {}).get("kv_cache_memory")
                 if swarm_requested(environ_in) and dfl is None and q4dfl is None else None)
    if swarm_requested(environ_in) and (q4dfl is not None or dfl is not None) and swarm_dflash2_ok(p):
        # The DFlash2 swarm step (SEQS x (K + 1) rows, the drafter's graphs) has its own
        # pin (a Flash-Next row's serve.dflash2.swarm too, GitHub #51)
        swarm_pin = swarm_dflash2_gate(p)["kv_cache_memory"]
    why = None
    if q4dfl is not None and "partition" in q4dfl:
        if split := _other_split(environ_in, q4dfl["partition"]):
            why = f"PP_PARTITION={split} replaces the split {','.join(map(str, q4dfl['partition']))}"
        else:
            why = _larger_chunk(environ_in, _q4_dflash2_chunk(q4dfl, "dflash2", environ_in) or srv["max_num_batched_tokens"])
    if why:
        now, before = swarm_pin or q4dfl["kv_cache_memory"], QWEN4_PINS_BEFORE_2020
        swarm_pin = swarm_pin and before["swarm"]
        q4dfl = {**q4dfl, "kv_cache_memory": before["kv_cache_memory"], "kv_blocks": before["kv_blocks"]}
        if not (environ_in.get("KV_BYTES") or "").strip() and "--kv-cache-memory-bytes" not in _flag_values(extra):
            notes.append(f"note: {p['id']}: KV pin {swarm_pin or q4dfl['kv_cache_memory']} B instead of {now} B, because {why}: "
                         "the larger pool was sized with the profile's; KV_BYTES sets another one")
    unmeasured_pin = srv.get("kv_cache_memory_unmeasured") if dfl is None and q4dfl is None else None
    if swarm_requested(environ_in):
        own_pool = ((env.get("SPEC") or "mtp") == "mtp" and p["id"] in FN_SWARM_POOL_ROWS
                    and _follows_base(reg, p, FN_SWARM_POOL_ROWS[0]))
        swarm_pin = swarm_pin or (None if own_pool else unmeasured_pin)
    kv_bytes = _knob(env, "KV_BYTES", str(swarm_pin or (dfl or q4dfl or srv)["kv_cache_memory"]), assign=False)
    if swarm_pin and not (environ_in.get("KV_BYTES") or "").strip():
        notes.append(f"note: --swarm: KV pin {swarm_pin} B (the row's swarm pin; {(dfl or q4dfl or srv)['kv_cache_memory']} B without "
                     "--swarm)")
    if not _digits(kv_bytes):
        raise ConfigRefusal(f"KV_BYTES must be integer bytes (got {kv_bytes})")
    tree = env.get("TREE") or root
    venv = env.get("VENV") or _default_dir(
        notes, "VENV", f"{root}/venv", f"{root}/venv-v2.5",
        f"rebuild with release/install-env.sh {root}/venv, which creates that environment")
    cache_root = cache_root_for("flash-next", env, repo, notes)
    tree, venv = _abs(tree, cwd), _abs(venv, cwd)
    for var, val in (("TREE", tree), ("VENV", venv)):
        if var in env:
            env[var] = val
    # pure knobs first: refuse bad settings before any host access
    # A row may carry its own served image cap (serve.img_cap_px: Qwen 4's 1- and 2-card rows
    # serve 4 MP, as the 27B TP1 row); IMG_CAP_PX still overrides it
    img_cap_px = _img_cap(env, srv.get("img_cap_px", base["img_cap_px_default"]))
    videos, video_kwargs, video_args = _qwen_video_settings(env, notes, img_cap_px)
    draft_head = env.get("DRAFT_HEAD") or R.DRAFT_HEAD_DEFAULT
    if draft_head not in ("bf16", "int8", "int4"):
        raise ConfigRefusal(f"DRAFT_HEAD must be bf16 (the draft head stays BF16), got '{draft_head}'")
    draft_spec = "" if draft_head == "bf16" else f',"draft_lm_head_quant":"{draft_head}"'
    if (env.get("REDUCED_DRAFT_VOCAB") or "0") != "0" or env.get("DRAFT_VOCAB"):
        raise ConfigRefusal(f"{REDUCED_DRAFT_VOCAB_REMOVED} (unset REDUCED_DRAFT_VOCAB and DRAFT_VOCAB)")
    # SPEC=dflash2: incoai's DFlash2 block-diffusion drafter (block 4 = 3 draft tokens,
    # the same verify width as MTP K=3) in place of the MTP head. BF16 draft and BF16
    # draft KV: with FP8, RTX 30 cards are left with FlashInfer, which gives this drafter no complete
    # CUDA graph, and the engine's graph guard (vllm/v1/e2_guards.py) refuses the start; the drafter
    # reads so little KV that FP8 would gain next to nothing. MTP is the default unless the row names dflash2.
    # SPEC=none: no drafter at all, a greedy reference for comparing drafters (never for serving).
    spec_method = env.get("SPEC") or "mtp"
    if spec_method not in ("mtp", "dflash2", "none"):
        raise ConfigRefusal(f"SPEC must be mtp (default), dflash2 or none, got '{spec_method}' "
                            "(from the exported SPEC variable: unset it for the default)")
    # A Qwen 4 checkpoint gets MTP only when it has an MTP head (config count + mtp.* weights);
    # dense Qwen 4 builds no MoE layer, so the row's expert parallelism is dropped (the engine refuses EP on it)
    ckpt_cfg = _read_config(ckpt)
    qwen4_kind = official_qwen4_kind(ckpt_cfg)
    # Qwen4-35B-A3B runs at TP1, TP2 and TP4 (TP4 with expert parallelism off, the qualified layout, or on from its own opt-in
    # TP4+EP row): the row's layout and a --tensor-parallel-size / -tp passed through to the engine (the last one wins, as in
    # vLLM) are refused above TP4, and the effective layout (the row's TP and EP after the passed-through -tp /
    # --[no-]enable-expert-parallel / -ep) with expert parallelism on above TP2 is refused unless it is that row's own layout
    if qwen4_kind == "moe" or p.get("checkpoint") in QWEN4_CHECKPOINTS:
        passed = _flag_values(extra)
        eff_tp = passed.get("--tensor-parallel-size", lay["tp"])
        for tp_value in (lay["tp"], eff_tp):
            refusal = qwen4_tp_refusal(tp_value)
            if refusal:
                raise ConfigRefusal(f"{p['id']}: {refusal}")
        eff_ep = bool(lay["ep"])
        if "--enable-expert-parallel" in passed:
            eff_ep = passed["--enable-expert-parallel"].lower() not in ("off", "false", "0", "no")
        try:
            eff_tp_n = int(str(eff_tp).strip())
        except ValueError:
            eff_tp_n = 0  # not a number: the engine's own argument check refuses it
        if eff_ep and eff_tp_n > 2:
            raise ConfigRefusal(f"{p['id']}: {QWEN4_EP_TP4_REFUSAL} (effective TP{eff_tp_n} with expert parallelism on)")
    no_mtp_head = False
    if qwen4_kind is not None or (ckpt_cfg is not None and is_unrecognised_qwen4(ckpt_cfg)):
        mtp_modules, why = checkpoint_mtp_modules(ckpt, ckpt_cfg)
        if mtp_modules == 0 and spec_method == "mtp":
            if env.get("SPEC"):
                raise ConfigRefusal(f"SPEC=mtp: {ckpt} has no MTP head ({why}); unset SPEC (no speculative decoding is "
                                    "then used for it) or set SPEC=none")
            spec_method, no_mtp_head = "none", True
            notes.append(f"note: {ckpt} has no MTP head ({why}): no speculative decoding (the row's MTP config is left "
                         f"out); see {QWEN4_DOC}")
    if qwen4_kind == "dense" and lay["ep"]:
        lay = dict(lay, ep=False)
        notes.append(f"note: dense Qwen 4 builds no MoE layer: the {p['id']} row's expert parallelism is left out "
                     f"(TP{lay['tp']} x PP{lay['pp']} without --enable-expert-parallel)")
    if spec_method == "none" and unmeasured_pin and not (environ_in.get("KV_BYTES") or "").strip():
        kv_bytes = str(unmeasured_pin)
    dflash2_model = None
    if spec_method == "dflash2":
        if env.get("DRAFT_HEAD"):
            raise ConfigRefusal("DRAFT_HEAD applies to the MTP head only, not SPEC=dflash2")
        dflash2_model = env.get("DFLASH2_MODEL")
        if not dflash2_model:
            draft_repo = q4dfl["draft"] if q4dfl else "incoai/Qwen3.8-Flash-Next-DFlash2"
            if spec_defaulted:
                raise ConfigRefusal(f"{p['id']} serves DFlash2 by default and DFLASH2_MODEL is not set: {_q4_drafter_fix(checkpoint, draft_repo)}")
            raise ConfigRefusal(f"SPEC=dflash2 needs DFLASH2_MODEL=<local dir of {draft_repo}>")
        dflash2_model = _abs(dflash2_model, cwd)
    spec_k = R.MTP_K
    if q4dfl is not None and spec_method == "dflash2":
        spec_k = _q4_dflash2_k(env, q4dfl, dflash2_model, ckpt_cfg, notes, row_default=row_default_spec(p) == "dflash2")
    elif spec_method == "dflash2":
        spec_k = _fn_dflash2_k(env, dfl, dflash2_model, notes)
        if (dfl or {}).get("status") == "untested":
            notes.append(_fn_dflash2_untested(p, dfl))
    engine_k = _q4_suffix_k(environ_in, q4dfl, spec_method, spec_k, notes)
    lookup_k = _spec_lookup_no_drafter_k(environ_in, spec_method)  # 0 unless SPEC=none with MERLIN_SPEC_LOOKUP=1
    warm = env.get("WARM") or str(p["warm"])
    if warm not in ("0", "1"):
        raise ConfigRefusal(f"WARM must be 1 (default) or 0, got '{warm}'")
    chunk = _int_knob(env, "CHUNK", False, str(_q4_dflash2_chunk(q4dfl, spec_method, environ_in)
                                                                 or (dfl or srv)["max_num_batched_tokens"]), 1)
    if (q4dfl is not None and spec_method == "dflash2" and q4dfl.get("chunk") and environ_in.get(QWEN4_ADAPTIVE_W_SWITCH) == "1"
            and chunk is not None and int(chunk) > QWEN4_ADAPTIVE_W_MAX_CHUNK):
        raise ConfigRefusal(f"{QWEN4_ADAPTIVE_W_SWITCH}=1 is opt-in and not supported together with the {chunk} prefill chunk "
                            f"(CHUNK={chunk}; out of memory on 32K prompts) on {p['id']}: set CHUNK={QWEN4_ADAPTIVE_W_MAX_CHUNK} "
                            "when enabling it")
    block = _int_knob(env, "BLOCK_SIZE", False, str(base.get("block_size", 4096)), 1)
    if env.get("BLOCK_SIZE"):
        minimum = _flash_next_min_block(lay["tp"], fp8, lookup_k if spec_method == "none" else engine_k, ckpt_cfg)
        if int(block) < minimum:
            # The floor comes from hand-copied checkpoint dimensions: a note, never a refusal.
            notes.append(f"note: BLOCK_SIZE={block} is below {minimum}, the estimated hybrid-state floor for Flash-Next "
                         f"({srv['kv_cache_dtype']} KV, TP{lay['tp']}, SPEC={spec_method}); the engine raises it to fit "
                         "if needed. Unset BLOCK_SIZE for the shipped default.")
    # Flash-Next long-prefill cap: 512 by default (GitHub #6 item 1): a long cold
    # prefill does not hold back new turns and live decoders. LPT=0 turns the cap off.
    lpt = _int_knob(env, "LPT", False, FN_LPT_DEFAULT, 1)
    if lpt == "0":
        lpt = None
    runs = _fn_prefill_runs(env, environ_in, extra, chunk, block,
                            _flash_next_min_block(lay["tp"], fp8, lookup_k if spec_method == "none" else engine_k, ckpt_cfg), notes,
                            lpt)
    q4_row = _q4_dflash2_seats(p, q4dfl, spec_method)
    seqs, maxlen = _shape_knobs(env, _session_cap(q4_row, environ_in, notes, extra),
                                str(srv.get("max_model_len", base["max_model_len"])), 1, notes)  # (a 1M row)
    longer = _longer_context(extra, maxlen, base["max_model_len"])
    given_pool = bool((environ_in.get("KV_BYTES") or "").strip()) or "--kv-cache-memory-bytes" in _flag_values(extra)
    before = why = None  # the smaller pool (3.0.3.3's), and why this start gets it
    if not given_pool and spec_method == "mtp" and unmeasured_pin:
        before, why = int(unmeasured_pin), _pool_word_lost(p, environ_in, extra)
    elif not given_pool and dfl and p["id"] in FN_DFLASH2_ROWS_SMALLER and kv_bytes == str(dfl["kv_cache_memory"]):
        before = FN_DFLASH2_PIN_BEFORE
        why = (_larger_chunk(environ_in, dfl["max_num_batched_tokens"])
               or (_memory_word_lost(R.row_env(p), environ_in, extra) if longer else None))
    if why and longer and not _holds_context(p, spec_method, before, chunk, longer):
        notes.append(f"note: {p['id']}: {why}, but the KV pool of {before} B that goes with it holds no request of {longer:,} tokens, so "
                     "the larger one stays; if the cards run out of memory, choose a shorter context")
        why = None
    if why and kv_bytes != str(before):
        notes.append(f"note: {p['id']}: KV pin {before} B instead of {kv_bytes} B, because {why}: the larger pool was "
                     "sized with the profile's; KV_BYTES sets another one")
        kv_bytes = str(before)
    if spec_method == "mtp" and not why and kv_bytes == str(srv["kv_cache_memory"]):
        # --swarm with a longer context was not measured with the larger pools
        pins = {**srv, "kv_cache_memory_long": unmeasured_pin} if unmeasured_pin and swarm_requested(environ_in) else srv
        kv_bytes = _long_context_pin(pins, environ_in, extra, longer, base["max_model_len"], notes)
    kv_bytes = _qwen4_rope_pin(p, env, environ_in, extra, q4dfl if spec_method == "dflash2" else None, kv_bytes, notes)
    _qwen4_hcsp_default(reg, p, environ_in, extra, spec_method, chunk, int(seqs) * (1 + engine_k), notes)  # qwen4-hcsp-prefill default
    _fn_long_prompt_defaults(reg, p, environ_in, extra, spec_method, chunk, lpt, runs, _fn_decode_step(extra, int(seqs), engine_k), longer, notes)
    # topology mode (the selector itself runs in the host phase)
    auto_topo = env.get("AUTO_TOPO", "0")
    if auto_topo in ("0", ""):
        topo_on = False
    elif auto_topo in ("1", "strict"):
        topo_on = True
    else:
        notes.append(f"topo: note: AUTO_TOPO='{auto_topo}' is not 0, 1 or strict; the selector stays off")
        topo_on = False

    env["PYTHONPATH"] = tree
    env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
    # platform: GPUs, interconnect, layout
    modes = ic["modes"]
    switch = len(modes) > 1
    p2p_mode: str | None = None
    if switch:
        p2p_mode = env.get("P2P") or ic["default"]
        if p2p_mode not in modes:  # name the row's own modes
            named = [m for m in R.P2P_MODES if m in modes]
            raise ConfigRefusal(f"P2P must be {', '.join(named[:-1])} or {named[-1]} for {p['id']}, got '{p2p_mode}'")
    elif len(p["cuda_visible_devices"].split(",")) > 1:
        p2p_mode = next(iter(modes))
        if env.get("P2P") == "ipc" and "ipc" not in modes:  # opt-in, never ignored
            raise ConfigRefusal(f"P2P must be {p2p_mode} for {p['id']}, got 'ipc'")
    mode = modes[p2p_mode] if p2p_mode else next(iter(modes.values()))
    if topo_on and (p2p_mode or "on") != "on":
        # Four-card rows keep the selector; other
        # card counts take the generic ordering (tools/merlin/topo_order.py)
        notes.append(f"topo: note: AUTO_TOPO requires P2P on; ignored for {p['id']} (P2P {p2p_mode or 'n/a'})")
        topo_on = False

    def platform_env(e: dict[str, str]) -> None:
        e["CUDA_VISIBLE_DEVICES"] = _chosen_cards(e) or p["cuda_visible_devices"]
        e["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if p2p_mode:  # the mode's exports below decide the whole set
            _clear_comm_env(e)
        for var in mode.get("unset", []):
            e.pop(var, None)
        for k, v in mode.get("exports", {}).items():
            e[k] = str(v)

    comm_inherited = {v: env[v] for v in P2P_COMM_VARS if v in env} if p2p_mode else {}
    platform_env(env)
    comm_note = _comm_note(comm_inherited, env, p2p_mode)
    if comm_note:
        notes.append(comm_note)
    # The rows' partitions split Flash-Next's 48 layers; a Qwen 4 checkpoint with another
    # depth gets the engine's even split unless PP_PARTITION names one that sums to its own layer count
    layers = sum(lay["partition"]) if lay["pp"] > 1 else 0
    ckpt_layers = (ckpt_cfg.get("text_config") or ckpt_cfg).get("num_hidden_layers") if isinstance(ckpt_cfg, dict) else None
    even_split = False
    if lay["pp"] > 1 and qwen4_kind is not None and isinstance(ckpt_layers, int) and ckpt_layers != layers:
        layers = ckpt_layers
        even_split = not env.get("PP_PARTITION")
        if even_split:
            notes.append(f"note: this Qwen 4 checkpoint has {ckpt_layers} layers, not the {sum(lay['partition'])} the "
                         f"{p['id']} row's PP partition splits: the engine's even split is used (PP_PARTITION=<counts> "
                         f"summing to {ckpt_layers} names another)")
    if lay["pp"] > 1 and not even_split:
        # PP_PARTITION: per-stage layer counts (e.g. 24,24) for a layout A/B; default = the profile's partition.
        # A Qwen4 row's DFlash2 geometry may name a split of its own; the MTP head keeps the layout's.
        own = dfl or (q4dfl if q4dfl is not None and "partition" in q4dfl else lay)
        partition = env.get("PP_PARTITION") or ",".join(str(x) for x in own["partition"])
        parts = partition.split(",")
        if len(parts) != lay["pp"] or not all(_digits(x) and int(x) > 0 for x in parts) or (
                sum(map(int, parts)) != layers):
            raise ConfigRefusal(f"PP_PARTITION must be {lay['pp']} positive layer counts summing to "
                                f"{layers} (got '{partition}')")
        env["VLLM_PP_LAYER_PARTITION"] = partition
    else:
        env.pop("VLLM_PP_LAYER_PARTITION", None)
    tile = (environ_in.get(FN_WORKLOAD_TILE) or "").strip()
    if tile not in ("", "0"):  # stripped below with every other MERLIN_ export; say so rather than drop it silently
        notes.append(f"note: {FN_WORKLOAD_TILE}={tile!r} is ignored on Flash-Next; the Flash-Next profiles serve "
                     "with the FlashInfer tile they were qualified with")
    eager = (environ_in.get(FN_QWEN35_EAGER) or "").strip()
    if eager not in ("", "0"):  # stripped below too, so name it
        notes.append(f"note: {FN_QWEN35_EAGER}={eager!r} is ignored on Flash-Next; it selects vLLM 0.35's eager path "
                     "on the Qwen3.8-27B and Qwen3.5 lanes only")
    # With clips on, the time limit per clip that _video_media_env resolved (the
    # default or the caller's own) stays: without it the engine reads 0 = no limit
    stays = "MERLIN_VIDEO_DECODE_TIMEOUT" if videos else None
    for v in [k for k in env if k.startswith("MERLIN_") and k != stays] + FN_UNSET:
        env.pop(v, None)
    # The host-RAM KV tier size (GiB per rank, 0 = off; the engine reads it) is a deliberate MERLIN_ knob, set by
    # merlin serve --kv-ram-cache: it passes through, checked, and only when on.
    tier = (environ_in.get(FN_KV_HOST_TIER) or "").strip()
    tier_gib = _whole_knob(FN_KV_HOST_TIER, tier, tier.isdigit(), "a whole number of GiB per rank (0 = off)")
    if tier_gib:
        # the tier is qualified with MTP only: with DFlash2 the host arena fills with draft-window pages and units are
        # lost to missed copies, so it pins host RAM for no restore.
        # Except a Qwen 4 row a qualification run has covered (swarm_dflash2_ok), with or
        # without --swarm, at the size it was qualified with or more
        # (a Flash-Next row's serve.dflash2.swarm block counts the same way, GitHub #51)
        if spec_method == "dflash2" and not ((q4dfl is not None or dfl is not None) and swarm_dflash2_ok(p)):
            raise ConfigRefusal(f"the KV RAM cache ({FN_KV_HOST_TIER}={tier_gib}, from merlin serve --kv-ram-cache, --swarm or an "
                                f"exported {FN_KV_HOST_TIER}) with SPEC=dflash2: the KV RAM cache is qualified with MTP only; "
                                f"use SPEC=mtp (--spec mtp{'' if spec_defaulted else ', the default'}) or turn the cache off (--kv-ram-cache 0, "
                                f"or {FN_KV_HOST_TIER}=0)")
        if spec_method == "dflash2" and tier_gib < dflash2_tier_min_gib(p):
            raise ConfigRefusal(dflash2_tier_refusal(p, tier_gib))
        _restore_unit_gate("flash-next", p, tier_gib, spec=spec_method)
        env[FN_KV_HOST_TIER] = str(tier_gib)
        notes.append(FN_KV_TIER_EXPERIMENTAL if checkpoint not in QWEN4_CHECKPOINTS
                     else FN_KV_TIER_EXPERIMENTAL.replace("on Flash-Next", "on Qwen4-35B-A3B"))
        if spec_method == "dflash2" and dfl is not None and not swarm_dflash2_tested(p) and not swarm_requested(environ_in):
            notes.append(f"WARNING: the KV RAM cache with SPEC=dflash2 on {p['id']}: {UNTESTED_SWARM} on this row; the pair ran on "
                         "fn-quad-3090 only")  # with --swarm, swarm_dflash2_untested_note says it
    # The Marlin MoE config is another deliberate MERLIN_ knob: passed verbatim when set, the engine validates it.
    moe_cfg = (environ_in.get(FN_MARLIN_MOE_CFG) or "").strip()
    if moe_cfg:
        env[FN_MARLIN_MOE_CFG] = moe_cfg
    # The JIT warm-up registry switch (default off) is a deliberate MERLIN_ knob: 0 or 1 passes through,
    # blank is not exported (the engine default, off), anything else fails before the boot.
    jit_warm = (environ_in.get(FN_PREFILL_JIT_WARMUP) or "").strip()
    if jit_warm not in ("", "0", "1"):
        raise ConfigRefusal(f"{FN_PREFILL_JIT_WARMUP}={jit_warm!r}: use 1 (on) or 0 (off, the default)")
    if jit_warm:
        env[FN_PREFILL_JIT_WARMUP] = jit_warm
    # The host-placement and PLE-warm opt-ins (default off) are deliberate MERLIN_ knobs too: a set value is
    # checked and passed through, blank is not exported (the engine default, off), anything else fails before the boot.
    for host_switch in FN_HOST_SWITCHES:
        raw_switch = (environ_in.get(host_switch) or "").strip()
        if raw_switch not in ("", "0", "1"):
            raise ConfigRefusal(f"{host_switch}={raw_switch!r}: use 1 (on) or 0 (off, the default)")
        if raw_switch:
            env[host_switch] = raw_switch
    raw_warm = (environ_in.get(FN_PLE_WARM_THREADS) or "").strip()
    if raw_warm:
        env[FN_PLE_WARM_THREADS] = str(_whole_knob(FN_PLE_WARM_THREADS, raw_warm, _digits(raw_warm),
                                                    "a whole number of warm threads (0 = the base warm)"))
    # The PLE disk residency switches: 0 or 1 passes through, blank is not exported (the engine default),
    # anything else fails before the boot.
    for keep_switch in FN_PLE_KEEP_SWITCHES:
        raw_switch = (environ_in.get(keep_switch) or "").strip()
        if raw_switch not in ("", "0", "1"):
            raise ConfigRefusal(f"{keep_switch}={raw_switch!r}: use 1 (on) or 0 (off)")
        if raw_switch:
            env[keep_switch] = raw_switch
    # The Qwen3 parser literal spans (default on) are a deliberate MERLIN_ knob too: 0 or 1 passes through,
    # blank is not exported (the parser default, on), anything else fails before the boot (stripped silently, a
    # user's 0 would serve on).
    spans = (environ_in.get(QWEN3_LITERAL_SPANS) or "").strip()
    if spans not in ("", "0", "1"):
        raise ConfigRefusal(f"{QWEN3_LITERAL_SPANS}={spans!r}: use 1 (on, the default) or 0 (off)")
    if spans:
        env[QWEN3_LITERAL_SPANS] = spans
    # The Qwen4 parser's rule for a call written while thinking: the caller's
    # 0 or 1 passes through on every row, blank takes the row's default, anything else fails before the boot.
    after_think = (environ_in.get(QWEN4_CALLS_AFTER_THINK) or "").strip()
    if after_think not in ("", "0", "1"):
        raise ConfigRefusal(f"{QWEN4_CALLS_AFTER_THINK}={after_think!r}: use 1 (on) or 0 (off)")
    if not after_think and p.get("checkpoint") in QWEN4_CALLS_AFTER_THINK_ON:
        after_think = "1"
    if after_think:
        env[QWEN4_CALLS_AFTER_THINK] = after_think
    # The dense Marlin config is forwarded only when a table is given.
    dense_cfg = (environ_in.get("MERLIN_MARLIN_DENSE_CFG") or "").strip()
    if dense_cfg:
        env["MERLIN_MARLIN_DENSE_CFG"] = dense_cfg
        notes.append("MERLIN_MARLIN_DENSE_CFG: experimental per-shape table active")
    # Static cold-expert offload is a deliberate MERLIN_ knob too: the profile is validated here (format, layers,
    # hot fraction, checkpoint config.json hash when the profile names one) so a typo fails before the boot, and the
    # absolute path is exported. Unset, blank or 0 = off (the engine's reading); an override left set while off is
    # ignored with a note.
    # A row with an ``env`` cold-expert default (the 4 x 20 GB rows) serves it unless the caller sets MERLIN_COLD_EXPERTS.
    ce_knobs, ce_note = _row_cold_experts(p, environ_in, repo)
    _cold_experts_env(ce_knobs, env, notes, ckpt, repo)
    if ce_note and env.get(FN_COLD_EXPERTS[0]):
        notes.append(ce_note)
    _cold_stage_env(environ_in, env, notes, include_adaptive=True)
    # Debug-only exception: the host-tier fault-injection knobs pass through so a fault-injection test
    # reaches the engine. Same rule as the engine (plain non-negative integer; nonzero needs the tier
    # on), checked here so a typo fails before the boot; blank or 0 = off and not exported; a loud note when active.
    for name in FN_KV_HOST_TIER_FAULTS:
        n = (environ_in.get(name) or "").strip()
        quota = _whole_knob(name, n, n.isascii() and n.isdigit(),
                            "a non-negative whole number of transfers per rank (0 = off)")
        if quota:
            if FN_KV_HOST_TIER not in env:
                raise ConfigRefusal(f"{name}={n} needs the host-RAM KV tier on ({FN_KV_HOST_TIER} > 0); it is a debug "
                                    "knob for the tier's failed-transfer path")
            env[name] = str(quota)
            what = "restore" if name.endswith("_LOADS") else "demotion"
            notes.append(f"WARNING: DEBUG FAULT INJECTION ACTIVE: {name}={quota}: the first {quota} host-tier {what} "
                         "transfers on each rank will FAIL. Fault-injection testing only; never serve with it set.")
    # The tier's pacing knobs and debug census reach the engine like the tier size (an exception to the MERLIN_
    # strip above). Tier on only.
    _kv_tier_gates(environ_in, env)
    census_note = _kv_tier_census(environ_in, env)
    _spec_residual_diag(environ_in, env)
    if census_note:
        notes.append(census_note)
    # Preserve scoring limits verbatim, including invalid values for the engine's positive-integer validation.
    for name in ("MERLIN_GENERATIVE_SCORING_MAX_ITEMS", "MERLIN_GENERATIVE_SCORING_MAX_TOKENS"):
        if name in environ_in:
            env[name] = environ_in[name]
    # Deliberate engine opt-outs among the MERLIN_ exports stripped above: passed through verbatim when set, so the
    # engine's own strict 0/1 check sees the value (a launcher-side drop made MERLIN_QWEN4_HC_FUSED=0 a dead opt-out).
    for name in FN_ENGINE_PASSTHROUGH + FN_HOT_COUNTS:
        if name in environ_in:
            env[name] = environ_in[name]
    for v in FN_RESET_EXTRA:
        if v in env:
            notes.append(f"note: {v}={env[v]!r} dropped: the Flash-Next profile sets its own value (or the engine default) for it")
            env.pop(v)
    env["VLLM_PLE_OFFLOAD_READY_TIMEOUT"] = "1800"
    env["VLLM_PLE_OFFLOAD_HOME_DEVICE"] = env.get("PLE_HOME") or "0"
    env["VLLM_HOST_EMBED_TABLE"] = "1"
    env["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
    files: list[tuple[str, str]] = []
    scales_recipe: str | None = None
    # Froggeric v22.5 on every Qwen profile: it accepts non-leading system messages, so /v1/messages
    # keeps a coding agent's per-turn notes in place (the checkpoint template refuses them and vLLM merges them into the
    # leading prompt, which breaks the prefix cache). CHAT_TEMPLATE overrides; empty serves the checkpoint's own template.
    # USE_CKPT_TEMPLATE=1 (default for an unrecognised Qwen 4 checkpoint) serves its own template and sampling defaults.
    ckpt_tpl = _use_ckpt_template(environ_in, ckpt, notes)
    # A Qwen 4 checkpoint gets the qwen4 parsers (Qwen3 grammar + Qwen 4's thinking switches)
    # and, when it ships no Jinja template (or USE_CKPT_TEMPLATE=0), Merlin's Qwen 4 template, never Froggeric's Qwen3.8
    qwen4_ckpt = official_qwen4_kind(_read_config(ckpt)) is not None or p.get("checkpoint") in QWEN4_CHECKPOINTS
    recipe_tpl = f"{root}/{QWEN4_CHAT_TEMPLATE if qwen4_ckpt else FN_CHAT_TEMPLATE}"
    # An official Qwen 4 checkpoint's reference tokenizer is remote code (a tiktoken encoder,
    # never run: no --trust-remote-code); its conventional Hugging Face tokenizer and Jinja template are in
    # tokenizer-compat/, which is what is served (the tokenizer always, the template unless CHAT_TEMPLATE names one)
    compat = Path(ckpt) / QWEN4_COMPAT_DIR
    tokenizer_args: list[str] = []
    ckpt_default = ""
    if qwen4_ckpt and (compat / "tokenizer_config.json").is_file():
        tokenizer_args = ["--tokenizer", str(compat)]
        if (compat / "chat_template.jinja").is_file():
            ckpt_default = str(compat / "chat_template.jinja")
        notes.append(f"note: serving the checkpoint's {QWEN4_COMPAT_DIR}/ tokenizer"
                     f"{' and chat template' if ckpt_default and ckpt_tpl else ''} (its reference tokenizer is remote "
                     f"code and is not run); see {QWEN4_DOC}")
    tpl = _knob(env, "CHAT_TEMPLATE", ckpt_default if ckpt_tpl else recipe_tpl, True, keep_empty=True)
    template_args = ["--chat-template", tpl] if tpl else []
    if tpl:
        files.append((tpl, f"chat template missing: {tpl} (CHAT_TEMPLATE=<path>, or CHAT_TEMPLATE= for the checkpoint's own)"))
    # Qwen 4 lanes default to effort high (Qwen 4 has xhigh / high / low / off, no
    # medium); a checkpoint row names its own (qwen4-35b-a3b: high), Qwen3.8 lanes keep medium
    effort = base.get("reasoning_effort", R.REASONING_EFFORT_DEFAULT)
    if qwen4_ckpt and "reasoning_effort" not in ck:
        effort = QWEN4_REASONING_EFFORT
    qwen4_parsers = ("qwen4", "qwen4")
    if qwen4_ckpt:
        reasoning_args, tool_args = _parsers(env, *qwen4_parsers, notes)
    else:
        reasoning_args, tool_args = _parsers(env, "qwen3", "qwen3_coder", notes)
    if fp8:
        # SCALES wins; then the checkpoint's own sidecar (a variant ships its scales with its weights); then the recipe's
        own = Path(ckpt) / CKPT_SCALES
        if not env.get("SCALES") and own.is_file():
            notes.append(f"note: FP8 KV scales from the checkpoint: {own.as_posix()}")
        scales = env.get("SCALES") or (own.as_posix() if own.is_file() else
                                       f"{root}/{ck['scales']}" if ck else f"{here}/{base['scales']}")
        env["VLLM_QSA_KV_SCALES"] = scales
        # the recipe's scales were calibrated on its own weights: host_phase checks the directory is that checkpoint
        scales_recipe = None if env.get("SCALES") or own.is_file() else checkpoint
        if not env.get("SCALES") and not Path(ckpt).is_dir() and (checkpoint in QWEN4_CHECKPOINTS
                                                                   or p.get("checkpoint") in QWEN4_CHECKPOINTS):
            # no checkpoint folder yet (a dry run): the Qwen4 packs ship qsa_kv_scales.json inside the checkpoint
            # (checkpoint.sha256 lists it), so there is no repo sidecar to report missing
            scales = env["VLLM_QSA_KV_SCALES"] = own.as_posix()
            notes.append(f"note: FP8 KV scales from the checkpoint's {CKPT_SCALES} (shipped inside the Qwen4 pack)")
        else:
            files.append((scales, f"scales sidecar missing: {scales} (without it FP8 KV runs at scale 1.0)"))
    env["VLLM_CACHE_ROOT"] = cache_root
    warm_args: list[str] = []
    if warm == "1":
        env["TRITON_CACHE_DIR"] = f"{cache_root}/triton"
        warm_args = ["--kernel-config", FN_KERNEL_CONFIG]
    # no phone-home, like the other families: the vLLM usage reporter posts to stats.vllm.ai unless opted out
    env["VLLM_NO_USAGE_STATS"] = _knob(env, "VLLM_NO_USAGE_STATS", "1", True)
    env["DO_NOT_TRACK"] = _knob(env, "DO_NOT_TRACK", "1", True)
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    for k in ("MERLIN_QSA_SORT", "MERLIN_TOPK_SORTED_EMIT"):
        env[k] = "1"
    _guard_mode(env)
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    env["VLLM_E2_PLE_FAST_IDS"] = "1"
    env["VLLM_E2_PLE_EARLY_REQUEST"] = "1"
    # Only the launcher's knob picks the store: a stale engine export cannot, and a RAM plan is unchanged by this feature.
    store = ple_store_of(environ_in)
    env.pop("VLLM_E2_PLE_STORE", None)
    # The disk store maps the FP8, INT6 and (Qwen 4's PLE_TABLE=bf16 pack) BF16 tables
    if store == "disk":
        env["VLLM_E2_PLE_STORE"] = store
        env["VLLM_E2_PLE_WARM"] = _knob(env, "PLE_WARM", "1", True)
        if env["VLLM_E2_PLE_WARM"] not in ("0", "1"):
            raise ConfigRefusal(f"PLE_WARM={env['VLLM_E2_PLE_WARM']!r}: use 0 or 1")
        notes.append(PS.EXPERIMENTAL_NOTE)
    else:
        env.pop("VLLM_E2_PLE_WARM", None)
        env.pop("VLLM_E2_PLE_DISK_THREADS", None)
    # One constant 256 MiB QSA prefill-logits block (granule = cap): exact-size per-chunk blocks ratchet the
    # allocator reserve towards the card wall at 262K.
    env["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = "256"
    env["VLLM_E2_QSA_LOGITS_GRANULE_MB"] = "256"
    if env.get("COUNTERS", "0") == "1":
        env["MERLIN_TOPK_EXACT_COUNTERS_LOG"] = "30"
        # The caller's read interval wins (the reading lags the counter by up to two intervals, so a short run
        # sets a short one, e.g. 10); qsa.py refuses a value that is not a finite positive number of seconds.
        env["VLLM_QSA_KV_CLIP_COUNT"] = (environ_in.get("VLLM_QSA_KV_CLIP_COUNT") or "").strip() or "300"
    # The row's own engine exports (``env``, e.g. the 4 x 20 GB rows' 64 MiB logits caps, NCCL buffer and allocator
    # settings) replace the launcher defaults above; a non-blank value in the caller's environment still wins.
    head_row = q4dfl is None and FN_MTP_ONLY_ENV[0] in R.row_env(p)
    # the engine refuses expandable segments beside a KV connector (vllm/config/vllm.py): such a start keeps the default allocator
    connector = _names_connector(extra)
    pool_words = spec_method == "mtp" or bool(dfl and longer)
    row_words = R.row_env(p)
    if longer and p["id"] in FN_LONG_POOL_WORD_ROWS:
        row_words |= zip(FN_HEAD_ROW_POOL_WORDS, FN_POOL_WORD_VALUES)
    for k, v in row_words.items():
        if k in FN_COLD_EXPERTS or (head_row and not pool_words and k in FN_HEAD_ROW_POOL_WORDS):
            continue
        if connector and k == "PYTORCH_CUDA_ALLOC_CONF" and not (environ_in.get(k) or "").strip():
            kept = not given_pool and kv_bytes == str((dfl or srv)["kv_cache_memory"])
            notes.append(f"note: {p['id']}: {k} is left unset because --kv-transfer-config names a KV connector"
                         + (". The KV pool keeps its size; if the cards run out of memory, KV_BYTES makes it smaller" if kept else ""))
            continue
        mine = (environ_in.get(k) or "").strip()
        if mine and mine != v:
            notes.append(f"note: {k}={mine!r} from your environment overrides the {p['id']} row's {k}={v}")
        env[k] = mine or v
    env.update(_waiting_switches(p, environ_in, reg, spec_method))
    # A Qwen4 DFlash2 row's own engine words (serve.qwen4_dflash2.env: the DFlash2
    # step-time switches a box A/B adopted) apply under SPEC=dflash2 only; a non-blank value in the caller's environment wins.
    # Flash-Next serve.dflash2.env applies the same way under SPEC=dflash2 only.
    for k, v in (((q4dfl or dfl) or {}).get("env") or {}).items():
        mine = (environ_in.get(k) or "").strip()
        if mine and mine != v:
            notes.append(f"note: {k}={mine!r} from your environment overrides the {p['id']} DFlash2 row's {k}={v}")
        env[k] = mine or v
    # The four-card draft head needs the MTP drafter: under SPEC=dflash2 or
    # SPEC=none the row's MTP-only words are dropped (the engine refuses them without MTP); a caller's own value still wins.
    # A Qwen4 DFlash2 lane is exempt: the engine's four-card head serves the plain DFlash2 drafter (GitHub #50).
    if spec_method != "mtp" and q4dfl is None:
        for k in FN_MTP_ONLY_ENV:
            if not (environ_in.get(k) or "").strip():
                env.pop(k, None)
    env.pop("VLLM_DRAFT_VOCAB_FILE", None)
    env.pop("VLLM_DRAFT_VOCAB_SHA256", None)
    names = (env.get("MODEL_NAME") or base["served_names"]).split()
    if spec_method == "none":
        spec = None
        if not no_mtp_head:
            notes.append("note: SPEC=none, no speculative decoding (identity reference only)")
    elif dflash2_model is not None:
        files.append((f"{dflash2_model}/config.json", f"DFlash2 draft missing: {dflash2_model} (DFLASH2_MODEL)"
                      + (f"; {p['id']} serves DFlash2 by default: {_q4_drafter_fix(checkpoint, q4dfl['draft'])}"
                         if spec_defaulted and q4dfl else "")))
        spec = json.dumps({
            "method": "dflash", "model": dflash2_model, "num_speculative_tokens": spec_k,
            "draft_sample_method": "probabilistic", "kv_cache_dtype": "auto",
        }, separators=(",", ":"))
        notes.append(f"note: SPEC=dflash2, draft {dflash2_model} (block {spec_k + 1}, BF16 draft KV)")
    else:
        spec = f'{{"method":"mtp","num_speculative_tokens":{R.MTP_K},"draft_sample_method":"probabilistic"{draft_spec}}}'
    # The row's list is the MTP K=3 ladder (registry rule); a DFlash2 K above it
    # (Qwen 4's K=7) needs graphs up to SEQS x (K + 1) or c5-8 runs eager
    # lookup-cutoff: with a cutoff the lookup verify width runs at <= N requests, so the list is the lookup-off one
    lookup_cut = _spec_lookup_cutoff(environ_in, lookup_k if spec is None else 0, seqs, repo)
    capture = _seqs_capture(srv["capture_sizes"], seqs, str(srv["max_num_seqs"]),
                            (0 if lookup_cut else lookup_k) if spec is None else spec_k, R.MTP_K, str(q4_row["serve"]["max_num_seqs"]))
    if engine_k > spec_k:
        # The 16-wide suffix verify runs at <= 2 sequences (2 x 16 = 32 tokens, inside
        # the 8-seat list's top of 64): a list below that (SEQS < 4) gains the sizes up to it, else it is unchanged
        capture = sorted(set(capture) | set(R.capture_sizes_for(min(int(seqs), QWEN4_SUFFIX_MAX_RUNNING), engine_k)))
    # SPEC=none keeps the MTP lane's budget (the reference boots the same step size); DFlash2 verifies K tokens too
    try:
        # the profile's DFlash2 tick costs are Flash-Next's drafter: a Qwen 4 DFlash2 row keeps the engine default
        spec_ticks = None if q4dfl is not None else R.spec_tick_costs(reg, spec_method)
    except R.ProfileError as e:
        raise ConfigRefusal(str(e)) from None
    # The budget holds the engine's verify width (1024 + 8 x 16 = 1152 with the switch on)
    # SPEC=none with the lookup drafter verifies 1 + 4 tokens per sequence (the MTP-K budget holds 1 + 3)
    budget = _fn_prefill_runs_env(env, environ_in, extra, runs, chunk, seqs, max(engine_k, lookup_k), notes, spec_ticks)
    capture, capture_split = _spec_lookup_capture(capture, lookup_k if spec is None else 0, seqs, budget, repo, lookup_cut)
    # lookup-cutoff: the prefill and decode sizes beside the recorded list (only a lookup-only plan with a cutoff)
    split_json = "" if capture_split is None else (
        ',"prefill_cudagraph_capture_token_sizes":[' + ",".join(map(str, capture_split[0]))
        + '],"decode_cudagraph_capture_request_sizes":[' + ",".join(map(str, capture_split[1])) + "]")
    args = [
        "--served-model-name", *names,
        "--host", env.get("HOST") or "127.0.0.1", "--port", env.get("PORT") or str(base.get("port", 8000)),
        "--tensor-parallel-size", str(lay["tp"]), "--pipeline-parallel-size", str(lay["pp"]),
    ]
    if lay["ep"]:
        args.append("--enable-expert-parallel")
    if mode.get("disable_custom_all_reduce"):
        args.append("--disable-custom-all-reduce")
    if spec is not None:
        args += ["--speculative-config", spec]
    args += [
        "--max-model-len", maxlen, "--max-num-seqs", seqs,
        "--max-num-batched-tokens", budget,
        "--gpu-memory-utilization", str(base["gpu_memory_utilization"]),
        "--kv-cache-memory-bytes", kv_bytes, "--kv-cache-dtype", srv["kv_cache_dtype"],
        "--limit-mm-per-prompt", f'{{"image":42,"video":{videos}}}', "--mm-processor-cache-gb", "0",
        "--mm-processor-kwargs", _qwen_mm_kwargs(img_cap_px, video_kwargs), *video_args,
        "--compilation-config",
        '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[' + ",".join(map(str, capture)) + "]" + split_json + "}",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
    ]
    if lpt is not None:
        args += ["--long-prefill-token-threshold", lpt]
    args += [
        "--no-enable-flashinfer-autotune",
        *tool_args, *reasoning_args,
        *_generation_override(env, "" if ckpt_tpl else FN_GENERATION, notes),
        *warm_args,
        *template_args, *tokenizer_args,
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": True, "reasoning_effort": effort}),
        "--shutdown-timeout", "60",
        "--block-size", block, "--use-replayssm",
        "--prefix-match-unit", "64",
        # FGPC: a sibling session's first turn resumes from the shared-prefix junction behind a shared system prompt.
        "--enable-mamba-shared-prefix-checkpoint",
    ]
    # Restore points: a row's serve.prefix_cache_retention_interval (fn-quad-3090) keeps one Mamba checkpoint per
    # interval instead of one per block; the engine refuses an interval that is not a multiple of the block size.
    rp = srv.get("prefix_cache_retention_interval")
    if rp:
        if int(block) > 0 and int(rp) % int(block) == 0:
            args += ["--prefix-cache-retention-interval", str(rp)]
        else:
            notes.append(f"note: BLOCK_SIZE={block} does not divide the row's prefix_cache_retention_interval {rp}: "
                         "--prefix-cache-retention-interval left off")
    # The GDN recurrent state dtype comes from the checkpoint's mamba_ssm_dtype alone; without it vLLM falls back to the
    # model dtype (bf16). Every served Flash-Next checkpoint declares float32: hold a new one to that.
    try:
        with open(os.path.join(ckpt, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        cfg = None
    if isinstance(cfg, dict) and "mamba_ssm_dtype" not in cfg and "mamba_ssm_dtype" not in (cfg.get("text_config") or {}):
        args += ["--mamba-ssm-cache-dtype", "float32"]
        notes.append("note: the checkpoint's config.json has no mamba_ssm_dtype; GDN state runs float32 like every served "
                     "Flash-Next checkpoint (--mamba-ssm-cache-dtype float32), not the bf16 model-dtype fallback")
    plan = Plan("flash-next", checkpoint, p, ckpt, env, args, extra, repo, venv, tree, cache_root,
                R.label_text(reg, p), p2p_mode, notes=notes, files=files,
                scales_recipe=scales_recipe)
    if topo_on and int(p["match"]["cards"]) != 4:
        plan.topo = {
            "on": True,
            "mode": "multi",
            "strict": auto_topo == "strict",
            "tp": int(lay["tp"]),
            "pp": int(lay["pp"]),
            "dcp": 1,
            "heavy_pp_stage": int(lay["pp"]) - 1 if spec_method != "none" and int(lay["pp"]) > 1 else None,
        }
    else:
        plan.topo = {"on": topo_on, "strict": auto_topo == "strict", "platform_env": platform_env, "here": here}
    plan.caller_env = dict(environ_in)
    plan.notes += [f"WARNING: {w}" for w in dflash2_override_warnings(p, environ_in)]
    return plan


def _vision_prefill_guard(plan: Plan) -> None:
    """Refuse whole-image scheduling with a cap that can split an image."""
    # Avoid parsing unrelated extra flags unless whole-image scheduling is requested.
    if not any(
        len(flag) > 2 and "--disable-chunked-mm-input".startswith(flag)
        for a in plan.extra
        for flag in (a.partition("=")[0].replace("_", "-"),)
    ):
        return
    user = _fn_prefill_runs_extra(plan.args + plan.extra)
    if user.get("disable_chunked_mm_input") is not True:
        return
    lpt = user.get("long_prefill_token_threshold", 0)
    if lpt > 0:
        raise ConfigRefusal(
            f"--disable-chunked-mm-input cannot be combined with LPT / --long-prefill-token-threshold {lpt}: "
            "an image longer than the cap can stall scheduling; remove --disable-chunked-mm-input "
            "or set LPT=0 (and remove any extra threshold override)"
        )


def _build_27b(reg, p, checkpoint, ckpt, env, extra, repo: Path) -> Plan:
    _spec_mtp_only(env, checkpoint or "27b")
    environ_in = dict(env)
    L = reg["launch"]
    shape = L["shapes"][p["launch_shape"]]
    ck = L["checkpoints"][checkpoint]
    srv = p["serve"]
    cwd = os.getcwd()
    root = repo.as_posix()
    here = f"{root}/models/qwen38-27b"
    port = _knob(env, "PORT", str(L["port"]), True)
    host = _knob(env, "HOST", "127.0.0.1", True)
    served = _knob(env, "SERVED", ck["served"], True)
    venv = _abs(_knob(env, "VENV", f"{root}/venv", True), cwd)
    if "VENV" in env:
        env["VENV"] = venv
    gpus = _knob(env, "GPUS", env.get("CUDA_VISIBLE_DEVICES") or shape["gpus"], True)
    kv_bytes = _knob(env, "KV_BYTES", str(srv["kv_cache_memory"]), True)
    lpt = _knob(env, "LPT", str(shape["lpt"]), True)
    if not _digits(lpt):
        raise ConfigRefusal(f"LPT must be a whole number of tokens (0 turns the cap off; got '{lpt}')")
    if shape.get("spec_k_fixed"):
        spec_k = str(srv["spec_k"])
        if "SPEC_K" in env:
            env["SPEC_K"] = spec_k
    else:
        spec_k = _knob(env, "SPEC_K", str(srv["spec_k"]), True)
    max_pixels = _knob(env, "MAX_PIXELS", str(shape.get("max_pixels", L["max_pixels"])), True, keep_empty=True)
    if shape.get("vision_peak"):
        env["VLLM_MERLIN_VISION_PEAK"] = _knob(env, "VLLM_MERLIN_VISION_PEAK", "1", True, keep_empty=True)
    levers = shape.get("image_levers")
    if levers:  # one card: the image headroom settings (output-identical; each env variable overrides)
        env["VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE"] = _knob(
            env, "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", str(levers["flashinfer_workspace_bytes"]), True
        )
        env["MERLIN_SHARE_DRAFT_WORKSPACE"] = _knob(env, "MERLIN_SHARE_DRAFT_WORKSPACE", "1", True)
        env["VLLM_MERLIN_VISION_ROTARY_INPLACE"] = _knob(env, "VLLM_MERLIN_VISION_ROTARY_INPLACE", "1", True)
    # USE_CKPT_TEMPLATE=1 (default for an unrecognised Qwen 4 checkpoint): its own chat template and sampling defaults
    notes: list[str] = []
    ckpt_tpl = _use_ckpt_template(env, ckpt, notes)
    chat_template = _knob(env, "CHAT_TEMPLATE", "" if ckpt_tpl else f"{here}/{L['chat_template']}", True, keep_empty=True)
    reasoning_args, tool_args = _parsers(env, "qwen3", "qwen3_coder", notes)
    thinking = _knob(env, "THINKING", ck["thinking"], True)
    if ck.get("export_thinking"):  # the ThinkingCap wrappers export THINKING before forwarding
        env["THINKING"] = thinking
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    # A pinned KV size needs no CUDA-graph estimate. KV_BYTES=auto sizes the pool from the memory profile, which
    # must then count the graphs' memory, or the pool takes the graphs' share and the KV allocation runs out.
    if kv_bytes != "auto":
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
    p2p_mode = None
    dropped_disable = None
    comm_note = None
    if shape.get("p2p_switch"):
        # a no-P2P row (27b-tp2/tp4-3090-nop2p) defaults to P2P off; the others default to on and take P2P=on|off
        p2p_mode = _knob(env, "P2P", "off" if p["match"].get("p2p") == "off" else "on", True)
        comm_inherited = _clear_comm_env(env)  # the mode decides the set
        if p2p_mode == "on":
            env["VLLM_SKIP_P2P_CHECK"] = "1"
            env["NCCL_P2P_LEVEL"] = "SYS"
            dropped_disable = comm_inherited.get("NCCL_P2P_DISABLE")  # an inherited =1 would contradict P2P=on
        elif p2p_mode == "off":
            env["VLLM_SKIP_P2P_CHECK"] = "1"
            env["NCCL_P2P_DISABLE"] = "1"
        else:
            raise ConfigRefusal(f"P2P must be on or off (got '{p2p_mode}')")
        if p2p_mode == "on":
            # The row's measured P2P=on settings (27b-tp2-3090: the P2P decode settings). Set after the clear,
            # so the interconnect pair is the mode's own; the engine knobs keep a caller's value.
            for var, val in p.get("p2p_on_env", {}).items():
                env[var] = val if var in P2P_COMM_VARS else _knob(env, var, val, True)
        # On P2P=on the general note skips NCCL_P2P_DISABLE; the
        # dropped-value note further down names it.
        comm_note = _comm_note(comm_inherited, env, p2p_mode, skip=("NCCL_P2P_DISABLE",) if p2p_mode == "on" else ())
    # Opt-in switch enabling only the
    # four interconnect-independent host-sync flags on TP1 and no-P2P 27B rows.
    host_sync_raw = environ_in.get(HOST_SYNC_ALL_ROWS_ENV)
    if host_sync_raw is not None and host_sync_raw not in ("0", "1"):
        raise ConfigRefusal(
            f"{HOST_SYNC_ALL_ROWS_ENV} must be exactly '0' or '1' (or unset), got {host_sync_raw!r}"
        )
    if host_sync_raw is None and p["id"] in HOST_SYNC_DEFAULT_ROWS and p2p_mode != "on":
        host_sync_raw = env[HOST_SYNC_ALL_ROWS_ENV] = "1"
    if host_sync_raw == "1":
        host_sync_env = p.get("host_sync_env", {})
        if host_sync_env and not (shape.get("p2p_switch") and p2p_mode == "on"):
            applied = False
            for var, val in host_sync_env.items():
                if var not in HOST_SYNC_27B_VARS or var in P2P_COMM_VARS:
                    continue
                env[var] = _knob(env, var, val, True)
                applied = True
            if applied:
                notes.append(
                    f"{HOST_SYNC_ALL_ROWS_ENV}=1: enabled the four host-sync flags on {p['id']}"
                    + (f" (P2P={p2p_mode})" if p2p_mode is not None else "")
                )
    smallq = _knob(env, "FLASHINFER_SM8X_FP8_SMALLQ", "cta32", True, keep_empty=True)
    env["FLASHINFER_SM8X_FP8_SMALLQ"] = smallq
    if smallq not in ("", "0", "cta32"):
        raise ConfigRefusal(f"FLASHINFER_SM8X_FP8_SMALLQ must be empty, 0 or cta32 (got '{smallq}')")
    env["VLLM_NO_USAGE_STATS"] = _knob(env, "VLLM_NO_USAGE_STATS", "1", True)
    env["DO_NOT_TRACK"] = _knob(env, "DO_NOT_TRACK", "1", True)
    env["HF_HUB_OFFLINE"] = _knob(env, "HF_HUB_OFFLINE", "1", True)

    def commit_env() -> None:
        env["VLLM_RECOVERSSM_COMMIT_GRAPH"] = _knob(env, "VLLM_RECOVERSSM_COMMIT_GRAPH", "graph", True, keep_empty=True)
        env["VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE"] = _knob(env, "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE", "1", True, keep_empty=True)

    if shape["rssm_commit_env"] == "always":
        commit_env()
    rssm: list[str] = []
    if shape.get("recoverssm_fixed"):
        env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        rssm = ["--use-replayssm", "--mamba-backend", "triton"]
    else:
        default = "1" if srv["recoverssm"] else "0"
        rs = _knob(env, "RECOVERSSM", default, True)
        if rs == "1":
            env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
            if shape["rssm_commit_env"] == "when_on":
                commit_env()
            rssm = ["--use-replayssm", "--mamba-backend", "triton"]
        elif rs != "0":
            raise ConfigRefusal(f"RECOVERSSM must be {default} (default) or {'0' if default == '1' else '1'} (got '{rs}')")
    # The host-RAM KV tier (merlin serve --kv-ram-cache): checked like Flash-Next's, and only on the RecoverSSM path
    # the engine qualifies it for (vllm/merlin/kv_host_tier.py).
    # ASCII digits only, and int() guarded: superscript two (U+00B2) passes isdigit() but int() refuses it, and so
    # does a value over Python's 4300-digit limit; either is a LaunchError, never a traceback (as on Flash-Next).
    tier = (environ_in.get(FN_KV_HOST_TIER) or "").strip()
    tier_gib = 0
    if tier:
        try:
            if not (tier.isascii() and tier.isdigit()):
                raise ValueError
            tier_gib = int(tier)
        except ValueError:
            shown = tier if len(tier) <= 40 else f"{tier[:20]}...({len(tier)} characters)"
            raise ConfigRefusal(f"{FN_KV_HOST_TIER} must be a whole number of GiB per rank (0 = off), got {shown!r}") from None
    if tier_gib > 0:
        if not rssm:
            raise ConfigRefusal(f"{FN_KV_HOST_TIER}={tier_gib}: the KV RAM cache is qualified on the 27B's RecoverSSM path "
                                "only; drop RECOVERSSM=0 or set the cache to 0 (off)")
        _restore_unit_gate("27b", p, tier_gib)
        env[FN_KV_HOST_TIER] = str(tier_gib)
    else:
        env.pop(FN_KV_HOST_TIER, None)
    # The pacing knobs: checked as on Flash-Next (the 27B passes its environment through, so a blank export reached the
    # engine's strict parser and failed the boot).
    _kv_tier_gates(environ_in, env)
    # The debug census: checked as on Flash-Next.
    census_note = _kv_tier_census(environ_in, env)
    _spec_residual_diag(environ_in, env)
    extra_flags: list[str] = []
    if chat_template:
        extra_flags += ["--chat-template", chat_template]
    _max_pixels_27b(max_pixels)
    videos, video_kwargs, video_args = _qwen_video_settings(env, notes, max_pixels)
    mm_kwargs = _qwen_mm_kwargs(max_pixels, video_kwargs)
    if mm_kwargs:
        extra_flags += ["--mm-processor-kwargs", mm_kwargs, *video_args]
    if spec_k not in ("1", "3", "4"):
        raise ConfigRefusal("SPEC_K must be 1, 3 or 4 (the measured values; 4 is the default)")
    if shape.get("spec_k_fixed"):
        capture = srv["capture_sizes"]
    else:
        capture = srv["capture_sizes"] if spec_k == "4" else shape["capture_sizes_k_other"]
    lpt_flags = [] if lpt == "0" else ["--long-prefill-token-threshold", lpt]
    kvf = [] if kv_bytes == "auto" else ["--kv-cache-memory-bytes", kv_bytes]
    chunk = _int_knob(env, "CHUNK", True, str(srv["max_num_batched_tokens"]), 2)
    block = _int_knob(env, "BLOCK_SIZE", True, str(srv["block_size"]) if "block_size" in srv else None, 2)
    seqs, maxlen = _shape_knobs(env, _session_cap(p, environ_in, notes, extra), str(L["max_model_len"]), 2, notes)
    capture = _seqs_capture(capture, seqs, str(srv["max_num_seqs"]), int(spec_k))
    args = [
        "--served-model-name", served,
        "--tensor-parallel-size", str(srv["tensor_parallel"]), "--attention-backend", "FLASHINFER",
        "--max-model-len", maxlen, "--gpu-memory-utilization", "0.96",
        "--kv-cache-dtype", srv.get("kv_cache_dtype", "fp8_e4m3"), *kvf, "--mamba-ssm-cache-dtype", "float16",
        "--max-num-seqs", seqs, "--max-num-batched-tokens", chunk,
        "--enable-prefix-caching", "--enable-prompt-tokens-details", *lpt_flags,
        "--prefix-match-unit", "16", "--enable-mamba-shared-prefix-checkpoint", *rssm,
    ]
    if block is not None:
        args += ["--block-size", block]
    if shape.get("disable_custom_all_reduce"):
        args.append("--disable-custom-all-reduce")
    args += [
        "--speculative-config", f'{{"method":"mtp","num_speculative_tokens":{spec_k},"draft_sample_method":"probabilistic"}}',
        "--compilation-config",
        '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[' + ",".join(map(str, capture))
        + '],"inductor_compile_config":' + B27_INDUCTOR + "}",
        *_generation_override(env, "" if ckpt_tpl else B27_GENERATION, notes),
        "--default-chat-template-kwargs", thinking,
        *reasoning_args, *tool_args,
    ]
    if shape.get("cpu_offload_visual_gb"):
        args += ["--cpu-offload-gb", str(shape["cpu_offload_visual_gb"]), "--cpu-offload-params", "visual"]
    args += [
        "--limit-mm-per-prompt", f'{{"image":{shape["images_per_prompt"]},"video":{videos}}}', "--mm-processor-cache-gb", "0",
        *extra_flags,
        "--host", host, "--port", port, "--shutdown-timeout", "60",
    ]
    # Keep this install's caches separate from a user's old global cache; explicit vLLM / Triton overrides still win.
    cache_root = cache_root_for("27b", env, repo)
    env["VLLM_CACHE_ROOT"] = cache_root
    if not env.get("TRITON_CACHE_DIR"):
        env["TRITON_CACHE_DIR"] = f"{cache_root}/triton"
    plan = Plan("27b", checkpoint, p, ckpt, env, args, extra, repo, venv, None, cache_root,
                R.label_text(reg, p), p2p_mode, notes=notes)
    _vision_prefill_guard(plan)
    plan.caller_env = environ_in
    if env.get(FN_KV_HOST_TIER):
        plan.notes.append(KV_TIER_EXPERIMENTAL_27B)
    if census_note:
        plan.notes.append(census_note)
    if comm_note:
        plan.notes.append(comm_note)
    if dropped_disable is not None:
        plan.notes.append(f"note: NCCL_P2P_DISABLE={dropped_disable!r} dropped: P2P=on; on a host without peer-to-peer "
                          "set P2P=off (merlin serve picks the no-P2P row)")
    return plan


def _svl_uniform_verify_cfg(
    environ_in: dict[str, str],
    env: dict[str, str],
    p: dict,
    seqs: str,
    chunk: str,
    spec_k: int,
) -> list[str]:
    """opt-in FULL-graph MTP verify + draft CUDA
    graphs on Super VL (OFF by default; default plan stays byte-identical).

    Accepts UNIFORM_VERIFY=0|1 or MERLIN_NEMOTRON_UNIFORM_VERIFY=0|1 and
    CG_SIZES=compact|exact|engine|<comma-list>. When enabled, defaults to the
    compact split ladder (6 decode request sizes + 8 prefill token sizes at
    SEQS=9, K=3) and VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 so Stage 0 and
    Stage 1 clear the 524 MiB free floor without shrinking the pinned KV pool.
    """
    uv_raw = (environ_in.get("UNIFORM_VERIFY") or "").strip()
    env_uv_raw = (environ_in.get("MERLIN_NEMOTRON_UNIFORM_VERIFY") or "").strip()
    if uv_raw not in ("", "0", "1"):
        raise ConfigRefusal(f"UNIFORM_VERIFY must be 0 or 1 (got {uv_raw!r})")
    if env_uv_raw not in ("", "0", "1"):
        raise ConfigRefusal(
            f"MERLIN_NEMOTRON_UNIFORM_VERIFY must be 0 or 1 (got {env_uv_raw!r})"
        )
    if uv_raw and env_uv_raw and uv_raw != env_uv_raw:
        raise ConfigRefusal(
            f"UNIFORM_VERIFY={uv_raw} conflicts with "
            f"MERLIN_NEMOTRON_UNIFORM_VERIFY={env_uv_raw}"
        )
    uv = "1" if "1" in (uv_raw, env_uv_raw) else "0"

    cg_raw = (environ_in.get("CG_SIZES") or "").strip()
    if uv == "0":
        if "MERLIN_NEMOTRON_UNIFORM_VERIFY" in environ_in and env_uv_raw == "":
            env.pop("MERLIN_NEMOTRON_UNIFORM_VERIFY", None)
        mode = cg_raw
    else:
        if p["match"].get("arch") != ["sm_86"]:
            raise ConfigRefusal(
                f"UNIFORM_VERIFY=1 is qualified only on sm_86 profiles (got {p['id']})"
            )
        env["MERLIN_NEMOTRON_UNIFORM_VERIFY"] = "1"
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = _knob(
            env, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "0", True
        )
        mode = cg_raw or "compact"

    if mode in ("", "engine"):
        return []
    if not _digits(seqs) or int(seqs) < 1:
        raise ConfigRefusal(f"SEQS must be a positive integer (got {seqs!r})")
    seqs_int = int(seqs)
    chunk_int = int(chunk)
    max_tok = min(seqs_int * (spec_k + 1), chunk_int)
    if mode == "compact":
        decode_reqs = [n for n in (1, 2, 4, 6, 8) if n < seqs_int] + [seqs_int]
        # with fewer seats the prompt sizes of the profile's own start stay (R.start_sizes)
        top = min(max(seqs_int, int(p["serve"]["max_num_seqs"])) * (spec_k + 1), chunk_int)
        prefill_toks = [t for t in (1, 2, 4, 8, 12, 16, 24) if t < top] + [top]
        cfg = json.dumps(
            {
                "prefill_cudagraph_capture_token_sizes": prefill_toks,
                "decode_cudagraph_capture_request_sizes": decode_reqs,
            },
            separators=(",", ":"),
        )
        return ["--compilation-config", cfg]
    if mode == "exact":
        decode_reqs = list(range(1, seqs_int + 1))
        prefill_toks = sorted(
            {
                *range(1, min(seqs_int, max_tok) + 1),
                *(
                    n * (spec_k + 1)
                    for n in range(1, seqs_int + 1)
                    if n * (spec_k + 1) <= max_tok
                ),
            }
        )
        cfg = json.dumps(
            {
                "prefill_cudagraph_capture_token_sizes": prefill_toks,
                "decode_cudagraph_capture_request_sizes": decode_reqs,
            },
            separators=(",", ":"),
        )
        return ["--compilation-config", cfg]
    parts = [part.strip() for part in mode.split(",")]
    if not parts or any(not p_ or p_.startswith("0") or not _digits(p_) for p_ in parts):
        raise ConfigRefusal(
            "CG_SIZES must be compact, exact, engine, or a comma-separated list "
            f"of positive integers (got {mode!r})"
        )
    sizes = sorted({int(p_) for p_ in parts})
    if sizes[-1] > chunk_int:
        raise ConfigRefusal(
            f"CG_SIZES entry {sizes[-1]} exceeds max_num_batched_tokens={chunk_int}"
        )
    cfg = json.dumps({"cudagraph_capture_sizes": sizes}, separators=(",", ":"))
    return ["--compilation-config", cfg]


_SVL_PART1_STRICT_SWITCHES = (
    "VLLM_MERLIN_PP_DECODE_BALANCE",
    "MERLIN_SPEC_COUNTS_ON_HOST",
    "MERLIN_CAUSAL_CONV1D_NOSPEC",
    "MERLIN_PREFILL_JIT_WARMUP",
    "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE",
    "VLLM_RECOVERSSM_PP_SPLIT_RECV",
    "MERLIN_MAMBA2_COMMIT_GRAPH",
)


def _svl_part1_switches(
    environ_in: dict[str, str],
    env: dict[str, str],
    p2p_mode: str,
    p2p_args: list[str],
    row: str,
) -> tuple[str, ...]:
    """Part 1 (token-preserving) opt-in switches for
    Super VL: 3.0.3.4 runtime hygiene, PP balance, RecoverSSM commit path
    (commit-after-propose, PP split-recv, Mamba-2 commit CUDA graph), and
    FlashInfer PCIe IPC all-reduce (+ MERLIN_PCIE_IPC_CPU_SETUP).

    All switches stay OFF/unset by default so the shipped svl-quad-3090 plan is
    100% unchanged when no opt-in knobs are set. Completely independent of
    Part 2 (SPEC_K / DRAFT_SAMPLE / MERLIN_SPEC_LOOKUP).
    """
    for sw in _SVL_PART1_STRICT_SWITCHES:
        if sw in environ_in:
            raw = environ_in[sw].strip()
            if raw not in ("", "0", "1"):
                raise ConfigRefusal(f"{sw} must be 0 or 1 (got {environ_in[sw]!r})")
            if raw == "":
                env.pop(sw, None)
            else:
                env[sw] = raw

    cg_raw = (environ_in.get("VLLM_RECOVERSSM_COMMIT_GRAPH") or "").strip().lower()
    if cg_raw not in ("", "0", "1", "eager", "staged", "graph"):
        raise ConfigRefusal(
            "VLLM_RECOVERSSM_COMMIT_GRAPH must be eager, staged, graph, 0, or 1 "
            f"(got {environ_in['VLLM_RECOVERSSM_COMMIT_GRAPH']!r})"
        )
    if cg_raw:
        env["VLLM_RECOVERSSM_COMMIT_GRAPH"] = cg_raw
    elif "VLLM_RECOVERSSM_COMMIT_GRAPH" in environ_in:
        env.pop("VLLM_RECOVERSSM_COMMIT_GRAPH", None)

    if env.get("MERLIN_MAMBA2_COMMIT_GRAPH") == "1":
        if cg_raw in ("0", "eager"):
            raise ConfigRefusal(
                "MERLIN_MAMBA2_COMMIT_GRAPH=1 conflicts with "
                f"VLLM_RECOVERSSM_COMMIT_GRAPH={cg_raw!r}; set graph or staged"
            )
        if not cg_raw:
            env["VLLM_RECOVERSSM_COMMIT_GRAPH"] = "graph"

    ipc_raw = (
        environ_in.get("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC") or ""
    ).strip()
    if ipc_raw not in ("", "0", "1"):
        raise ConfigRefusal(
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC must be 0 or 1 "
            f"(got {environ_in['VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC']!r})"
        )
    cpu_setup_raw = (environ_in.get("MERLIN_PCIE_IPC_CPU_SETUP") or "").strip()
    if cpu_setup_raw not in ("", "0", "1"):
        raise ConfigRefusal(
            "MERLIN_PCIE_IPC_CPU_SETUP must be 0 or 1 "
            f"(got {environ_in['MERLIN_PCIE_IPC_CPU_SETUP']!r})"
        )

    # All-reduce over PCIe is measured on svl-quad-3090 with P2P alone. Anywhere else a value left in the shell is
    # dropped, with a note, as on every other model.
    ipc_row = row == "svl-quad-3090" and p2p_mode == "on"
    ipc_on = ipc_raw == "1" and ipc_row
    if ipc_on:
        env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
        if "--disable-custom-all-reduce" not in p2p_args:
            p2p_args.append("--disable-custom-all-reduce")

    if cpu_setup_raw == "1" and not ipc_row:
        env.pop("MERLIN_PCIE_IPC_CPU_SETUP", None)
    elif cpu_setup_raw == "1":
        if not ipc_on:
            raise ConfigRefusal(
                "MERLIN_PCIE_IPC_CPU_SETUP=1 requires "
                "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 on Super VL"
            )
        env["MERLIN_PCIE_IPC_CPU_SETUP"] = "1"
    elif cpu_setup_raw == "0":
        env["MERLIN_PCIE_IPC_CPU_SETUP"] = "0"
    elif "MERLIN_PCIE_IPC_CPU_SETUP" in environ_in:
        env.pop("MERLIN_PCIE_IPC_CPU_SETUP", None)

    alloc_conf = (environ_in.get("PYTORCH_CUDA_ALLOC_CONF") or "").strip()
    if (
        ipc_row
        and not ipc_on
        and "expandable_segments:true" in alloc_conf.lower()
    ):
        raise ConfigRefusal(
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True cannot be used "
            "while stock custom all-reduce is active on Super VL; enable "
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 or P2P=off"
        )

    return ("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",) if ipc_on else ()


def _svl_part2_mtp_cfg(
    environ_in: dict[str, str],
    env: dict[str, str],
    p: dict,
    srv: dict,
) -> tuple[int, str]:
    """Part 2 (drafts, may change the tokens; beside the complete CUDA graphs)
    opt-in knobs for Super VL: SPEC_K (1..4, default 3), sm_86 Q=5 verify
    config (MERLIN_MAMBA2_SM86_Q5_CONFIG), DRAFT_SAMPLE=greedy|probabilistic,
    and MERLIN_SPEC_LOOKUP.

    All knobs stay OFF/default unless explicitly requested, and never toggle
    any Part 1 switch.
    """
    spec_k = _knob(env, "SPEC_K", str(srv["spec_k"]), True)
    if spec_k not in ("1", "2", "3", "4"):
        raise ConfigRefusal(f"SPEC_K must be 1..4 on Super VL (got {spec_k!r})")
    spec_k_int = int(spec_k)

    q5_raw = (environ_in.get("MERLIN_MAMBA2_SM86_Q5_CONFIG") or "").strip()
    if q5_raw not in ("", "0", "1"):
        raise ConfigRefusal(
            "MERLIN_MAMBA2_SM86_Q5_CONFIG must be 0 or 1 "
            f"(got {environ_in['MERLIN_MAMBA2_SM86_Q5_CONFIG']!r})"
        )
    if q5_raw == "1":
        if p["match"].get("arch") != ["sm_86"]:
            raise ConfigRefusal(
                "MERLIN_MAMBA2_SM86_Q5_CONFIG=1 is qualified only on sm_86 "
                f"profiles (got {p['id']})"
            )
        if spec_k_int != 4:
            raise ConfigRefusal(
                "MERLIN_MAMBA2_SM86_Q5_CONFIG=1 requires SPEC_K=4 (Q=5) on "
                f"Super VL (got SPEC_K={spec_k_int})"
            )
        env["MERLIN_MAMBA2_SM86_Q5_CONFIG"] = "1"
    elif q5_raw == "0":
        env["MERLIN_MAMBA2_SM86_Q5_CONFIG"] = "0"
    elif "MERLIN_MAMBA2_SM86_Q5_CONFIG" in environ_in:
        env.pop("MERLIN_MAMBA2_SM86_Q5_CONFIG", None)

    draft_sample = (environ_in.get("DRAFT_SAMPLE") or "").strip()
    if draft_sample not in ("", "greedy", "probabilistic"):
        raise ConfigRefusal(
            "DRAFT_SAMPLE must be greedy or probabilistic on Super VL "
            f"(got {draft_sample!r})"
        )
    if draft_sample == "probabilistic":
        spec_cfg = (
            f'{{"method":"mtp","num_speculative_tokens":{spec_k_int},'
            '"draft_sample_method":"probabilistic"}'
        )
    else:
        spec_cfg = f'{{"method":"mtp","num_speculative_tokens":{spec_k_int}}}'

    lookup_raw = (environ_in.get("MERLIN_SPEC_LOOKUP") or "").strip()
    if lookup_raw not in ("", "0", "1"):
        raise ConfigRefusal(
            "MERLIN_SPEC_LOOKUP must be 0 or 1 "
            f"(got {environ_in['MERLIN_SPEC_LOOKUP']!r})"
        )
    if lookup_raw == "1":
        if env.get("MERLIN_SPEC_COUNTS_ON_HOST") == "1":
            raise ConfigRefusal(
                "MERLIN_SPEC_LOOKUP=1 cannot be combined with "
                "MERLIN_SPEC_COUNTS_ON_HOST=1 (lookup drafts leave slots empty; "
                "set MERLIN_SPEC_COUNTS_ON_HOST=0 or unset it)"
            )
        env["MERLIN_SPEC_LOOKUP"] = "1"
    elif lookup_raw == "0":
        env["MERLIN_SPEC_LOOKUP"] = "0"
    elif "MERLIN_SPEC_LOOKUP" in environ_in:
        env.pop("MERLIN_SPEC_LOOKUP", None)

    return spec_k_int, spec_cfg


def _build_svl(reg, p, checkpoint, ckpt, env, extra, repo: Path) -> Plan:
    _spec_mtp_only(env, "nemotron-super-vl")
    asked = dict(env)
    env.update(switch_group_defaults(p["id"], asked, extra))
    environ_in = dict(env)
    L = reg["launch"]
    srv = p["serve"]
    cwd = os.getcwd()
    root = repo.as_posix()
    gpus = _knob(env, "GPUS", env.get("CUDA_VISIBLE_DEVICES") or p.get("cuda_visible_devices", "0,1,2,3"), True)
    port = _knob(env, "PORT", str(L["port"]), True)
    host = _knob(env, "HOST", "127.0.0.1", True)
    served = _knob(env, "SERVED", L["served"], True)
    venv = _abs(_knob(env, "VENV", f"{root}/venv", True), cwd)
    if "VENV" in env:
        env["VENV"] = venv
    cache_root = _knob(env, "CACHE_ROOT", f"{root}/.vllm-cache", True)
    kv_bytes = _knob(env, "KV_BYTES", str(srv["kv_cache_memory"]), True)
    mnbt = _knob(env, "MNBT", str(srv["max_num_batched_tokens"]), True)
    chunk = _int_knob(env, "CHUNK", True, mnbt, 2)
    seqs = _knob(env, "SEQS", str(srv["max_num_seqs"]), True)
    maxlen = _knob(env, "MAXLEN", str(L["max_model_len"]), True)
    blk = _knob(env, "BLOCK", str(srv["block_size"]), True)
    block = _int_knob(env, "BLOCK_SIZE", True, blk, 2)
    lpt = _int_knob(env, "LPT", True, None, 2)
    partition = _knob(env, "PP_PARTITION", ",".join(map(str, p["layout"]["partition"])), True, keep_empty=True)
    max_pixels = _knob(env, "MAX_PIXELS", "", True, keep_empty=True)
    if max_pixels != "":
        if max_pixels.startswith("0") or not _digits(max_pixels):
            raise ConfigRefusal("MAX_PIXELS must be empty or a canonical decimal pixel count (digits only, no leading zero)")
        if len(max_pixels) > 10 or int(max_pixels) < 8388608:
            raise ConfigRefusal(f"MAX_PIXELS must be >= 8388608 (the 8 MP floor) (got {max_pixels})")
    if not _digits(kv_bytes) or int(kv_bytes) < 1073741824:
        raise ConfigRefusal(f"KV_BYTES must be integer bytes >= 1 GiB (never a util fraction): {kv_bytes}")
    if not re.fullmatch(r"|[0-9][^,]*,[0-9].*", partition):
        raise ConfigRefusal(f"PP_PARTITION must be empty or 'n,m' layer counts (got '{partition}')")
    # The host-RAM KV tier is not qualified on Super VL, which passes its environment through: an
    # active tier, census or pacing setting is refused before the boot; inactive ones (0 or blank) are not exported.
    tier = (environ_in.get(FN_KV_HOST_TIER) or "").strip()
    if tier and not (tier.isascii() and tier.isdigit() and not tier.strip("0")):
        shown = tier if len(tier) <= 40 else f"{tier[:20]}...({len(tier)} characters)"
        raise ConfigRefusal(f"{FN_KV_HOST_TIER}={shown!r}: the KV RAM cache is not qualified on Super VL; set it to 0 "
                            "(off) or leave it unset")
    env.pop(FN_KV_HOST_TIER, None)
    _kv_tier_gates(environ_in, env)
    _kv_tier_census(environ_in, env)
    _spec_residual_diag(environ_in, env)
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # a no-P2P row (svl-quad-3090-nop2p) defaults to P2P off; the others default to on and take P2P=on|off
    p2p_mode = _knob(env, "P2P", "off" if p["match"].get("p2p") == "off" else "on", True)
    p2p_args: list[str] = []
    svl_comm_inherited = _clear_comm_env(env)  # the mode decides the set
    if p2p_mode == "on":
        # Super VL keeps custom all-reduce (the hybrid all-reduce changed its temperature-0 output) with NCCL Simple for
        # the messages NCCL carries: on 4x3090 Simple matches LL on one-stream decode, is faster than LL on a new long
        # prefill and on decode during it (torch 2.13 qualification), and keeps temperature-0 output identical.
        env["NCCL_P2P_LEVEL"], env["NCCL_PROTO"], env["VLLM_SKIP_P2P_CHECK"] = "SYS", "Simple", "1"
    elif p2p_mode == "off":
        env["VLLM_SKIP_P2P_CHECK"], env["NCCL_P2P_DISABLE"] = "1", "1"
        p2p_args = ["--disable-custom-all-reduce"]
    else:
        raise ConfigRefusal(f"P2P must be on or off (got '{p2p_mode}')")
    # Part 1 (token-preserving) and Part 2 (beside the complete CUDA graphs
    # MTP draft/token-trajectory) opt-in switches, both OFF by default.
    svl_comm_skip = _svl_part1_switches(environ_in, env, p2p_mode, p2p_args, p["id"])
    spec_k_int, spec_cfg = _svl_part2_mtp_cfg(environ_in, env, p, srv)
    env["VLLM_CACHE_ROOT"] = cache_root
    env["TRITON_CACHE_DIR"] = f"{cache_root}/triton"
    master, dist = distributed_ports(port)
    env["MASTER_PORT"], env["VLLM_PORT"] = str(master), str(dist)
    env["VLLM_NO_USAGE_STATS"] = _knob(env, "VLLM_NO_USAGE_STATS", "1", True)
    env["DO_NOT_TRACK"] = _knob(env, "DO_NOT_TRACK", "1", True)
    env["HF_HUB_OFFLINE"] = _knob(env, "HF_HUB_OFFLINE", "1", True)
    env["TRANSFORMERS_OFFLINE"] = _knob(env, "TRANSFORMERS_OFFLINE", "1", True)
    if partition:
        env["VLLM_PP_LAYER_PARTITION"] = partition
    if max_pixels:
        env["VLLM_MAX_IMAGE_PIXELS"] = max_pixels
    tree = env.get("TREE") or None
    if tree:
        env["PYTHONPATH"] = tree + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    lpt_flags = [] if lpt is None else ["--long-prefill-token-threshold", lpt]
    parser_notes: list[str] = switch_group_notes(p["id"], asked, extra)
    reasoning_args, tool_args = _parsers(env, "nemotron_v3", "qwen3_coder", parser_notes)
    videos, video_args = _svl_video_settings(env, parser_notes)
    uv_args = _svl_uniform_verify_cfg(
        environ_in, env, p, seqs, chunk, spec_k_int
    )
    args = [
        "--served-model-name", served, "--trust-remote-code",
        "--tensor-parallel-size", str(p["layout"]["tp"]), "--pipeline-parallel-size", str(p["layout"]["pp"]),
        *(["--enable-expert-parallel"] if p["layout"].get("ep") else []),
        "--max-model-len", maxlen, "--max-num-seqs", seqs, "--max-num-batched-tokens", chunk, *lpt_flags,
        "--kv-cache-dtype", L["kv_cache_dtype_flag"] if srv.get("kv_cache_dtype", "fp8_e4m3") == "fp8_e4m3" else srv["kv_cache_dtype"],
        "--kv-cache-memory-bytes", kv_bytes, "--gpu-memory-utilization", "0.96",
        "--mamba-ssm-cache-dtype", "float32", "--attention-backend", "FLASHINFER",
        "--block-size", block, "--enable-prefix-caching", "--prefix-match-unit", blk,
        "--use-replayssm", "--mamba-backend", "triton",
        "--speculative-config", spec_cfg,
        *reasoning_args, "--enable-prompt-tokens-details",
        # The template strips past turns' thinking by default (truncate_history_thinking=True), so every new user turn
        # re-renders the history and forks the cached prefix (34.2 % of the reusable prefix lost per new turn vs 6.9 %
        # with it off). Keep history thinking; a request's chat_template_kwargs still overrides it.
        "--default-chat-template-kwargs", '{"truncate_history_thinking":false}',
        *tool_args,  # the checkpoint card's vLLM recipe: nemotron_v3 / qwen3_coder
        "--limit-mm-per-prompt", f'{{"image":1,"video":{videos}}}', "--mm-processor-cache-gb", "0", *video_args,
        *uv_args, *p2p_args, "--host", host, "--port", port,
    ]
    plan = Plan("svl", checkpoint, p, ckpt, env, args, extra, repo, venv, tree, cache_root, R.label_text(reg, p), p2p_mode)
    _vision_prefill_guard(plan)
    plan.caller_env = asked
    plan.notes.extend(parser_notes)
    comm_note = _comm_note(svl_comm_inherited, env, p2p_mode, skip=svl_comm_skip)
    if comm_note:
        plan.notes.append(comm_note)
    return plan


def _build_ornith(reg, p, checkpoint, ckpt, env, extra, repo: Path) -> Plan:
    """Ornith 1.5 (Qwen3.5-122B-A10B MoE fine-tune): TP2 x PP2 + EP, FP8 KV, MTP with RecoverSSM on Model Runner V2, the
    checkpoint's own chat template and sampling. Needs the engine's Qwen3.5-MoE RecoverSSM / host-embed / uniform-verify
    support in this engine."""
    _spec_mtp_only(env, "ornith1.5")
    asked = dict(env)
    env.update(switch_group_defaults(p["id"], asked, extra))
    environ_in = dict(env)
    notes: list[str] = switch_group_notes(p["id"], asked, extra)
    L = reg["launch"]
    srv = p["serve"]
    cwd = os.getcwd()
    root = repo.as_posix()
    gpus = _knob(env, "GPUS", env.get("CUDA_VISIBLE_DEVICES") or p.get("cuda_visible_devices", "0,1,2,3"), True)
    port = _knob(env, "PORT", str(L["port"]), True)
    host = _knob(env, "HOST", "127.0.0.1", True)
    served = _knob(env, "SERVED", L["served"], True)
    venv = _abs(_knob(env, "VENV", f"{root}/venv", True), cwd)
    if "VENV" in env:
        env["VENV"] = venv
    cache_root = _knob(env, "CACHE_ROOT", f"{root}/.vllm-cache", True)
    kv_bytes = _knob(env, "KV_BYTES", str(srv["kv_cache_memory"]), True)
    chunk = _int_knob(env, "CHUNK", True, str(srv["max_num_batched_tokens"]), 2)
    seqs, maxlen = _shape_knobs(env, str(srv["max_num_seqs"]), str(L["max_model_len"]), 2, notes)
    spec_k_default = int(srv["spec_k"])
    spec_k = _knob(env, "SPEC_K", str(spec_k_default), True)
    if spec_k not in ("2", "3"):
        raise ConfigRefusal(f"SPEC_K must be 2 or 3 on ornith (default 3) (got '{spec_k}')")
    capture = _seqs_capture(L["capture_sizes"], seqs, str(srv["max_num_seqs"]), int(spec_k), k_row=spec_k_default)
    block = _int_knob(env, "BLOCK_SIZE", True, str(srv["block_size"]), 2)
    lpt = _int_knob(env, "LPT", True, None, 2)
    partition = _knob(env, "PP_PARTITION", ",".join(map(str, p["layout"]["partition"])), True, keep_empty=True)
    max_pixels = _knob(env, "MAX_PIXELS", str(srv["image_max_pixels"]), True)
    uv = _knob(env, "UV", "1" if srv.get("uniform_verify") else "0", True)
    if not _digits(max_pixels) or max_pixels.startswith("0") or len(max_pixels) > 10 or int(max_pixels) < 8388608:
        raise ConfigRefusal(f"MAX_PIXELS must be a pixel count >= 8388608 (the 8 MP floor) (got {max_pixels})")
    videos, video_kwargs, video_args = _qwen_video_settings(env, notes, max_pixels)
    if not _digits(kv_bytes) or int(kv_bytes) < 1073741824:
        raise ConfigRefusal(f"KV_BYTES must be integer bytes >= 1 GiB (never a util fraction): {kv_bytes}")
    if block is None or int(block) < 4608:
        raise ConfigRefusal(f"BLOCK_SIZE must be >= 4608 (the engine needs >= 4512 at fp32 SSM state) (got {block})")
    stages = p["layout"]["pp"]
    if partition and not (re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", partition) and partition.count(",") == stages - 1
                          and sum(map(int, partition.split(","))) == 48):
        raise ConfigRefusal(f"PP_PARTITION must be empty or {'two' if stages == 2 else stages} layer counts that sum to 48, "
                            f"e.g. {','.join(map(str, p['layout']['partition']))} (got '{partition}')")
    if uv not in ("0", "1"):
        raise ConfigRefusal(f"UV must be 1 or 0 (got '{uv}')")
    for _sw in (
        "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD",
        "VLLM_MERLIN_DRAFT_HEAD_KERNEL",
        "MERLIN_FOUR_CARD_DRAFT_GRAPHS",
        "MERLIN_QWEN35_MOE_ALIGN_FUSED",
        "MERLIN_MOE_PLAN_CACHE",
        "MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC",
        "MERLIN_MOE_TARGET_SEQ_LENS_ASYNC",
        "VLLM_FLASHINFER_PLAN_CACHE",
        "VLLM_DRAFT_SEQ_LENS_NOSYNC",
        "VLLM_TARGET_SEQ_LENS_ASYNC",
        "VLLM_TARGET_SEQ_LENS_ASYNC_PP",
        "VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE",
        "VLLM_RECOVERSSM_PP_SPLIT_RECV",
    ):
        if _sw in environ_in:
            _val = environ_in[_sw]
            if _val not in ("", "0", "1"):
                raise ConfigRefusal(f"{_sw} must be 0 or 1 (got '{_val}')")
            if _val == "":
                env.pop(_sw, None)
            else:
                env[_sw] = _val
    if "VLLM_RECOVERSSM_COMMIT_GRAPH" in environ_in:
        _cg = environ_in["VLLM_RECOVERSSM_COMMIT_GRAPH"]
        if _cg not in ("", "0", "1", "eager", "staged", "graph", "off"):
            raise ConfigRefusal(
                f"VLLM_RECOVERSSM_COMMIT_GRAPH must be graph, staged, eager, off, 1, 0 or empty (got '{_cg}')"
            )
        if _cg == "":
            env.pop("VLLM_RECOVERSSM_COMMIT_GRAPH", None)
        elif _cg == "off":
            env["VLLM_RECOVERSSM_COMMIT_GRAPH"] = "eager"
        else:
            env["VLLM_RECOVERSSM_COMMIT_GRAPH"] = _cg
    exported_uv = environ_in.get("MERLIN_MOE_UNIFORM_VERIFY")
    if exported_uv and exported_uv != uv:  # the engine name is overwritten below; UV is the launcher's knob
        notes.append(f"warning: MERLIN_MOE_UNIFORM_VERIFY={exported_uv} is ignored: the launcher sets it from UV={uv} "
                     "(the profile default unless UV is set); set UV instead")
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    required = p["match"]["p2p"]
    row_p2p = "off" if required == "any" else required
    p2p_mode = _knob(env, "P2P", row_p2p, True)
    if required != "any" and p2p_mode in ("on", "off") and p2p_mode != row_p2p:
        other = "ornith-quad-3090" if p2p_mode == "on" else "ornith-quad-3090-nop2p"
        raise ConfigRefusal(f"P2P={p2p_mode} does not match {p['id']} (qualified with P2P {row_p2p}; its KV pin was measured on that "
                            f"interconnect): use --profile {other}")
    ornith_comm_inherited = _clear_comm_env(env)  # the mode decides the set
    if p2p_mode == "on":
        env["VLLM_SKIP_P2P_CHECK"], env["NCCL_P2P_LEVEL"], env["NCCL_PROTO"] = "1", "SYS", "Simple"
        env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
    elif p2p_mode == "off":
        env["NCCL_P2P_DISABLE"] = "1"
        env.pop("VLLM_SKIP_P2P_CHECK", None)
    else:
        raise ConfigRefusal(f"P2P must be on or off (got '{p2p_mode}')")
    comm_note = _comm_note(ornith_comm_inherited, env, p2p_mode)
    if comm_note:
        notes.append(comm_note)
    # The host-RAM KV tier (merlin serve --kv-ram-cache), an untested opt-in on Ornith: parsed as on the 27B, and held to
    # the restore-unit minimum, which falls back to 4 GiB per server because no Ornith row records its KV block count.
    # Ornith always runs RecoverSSM on Model Runner V2 in align mode, the path the engine accepts it on
    # (vllm/merlin/kv_host_tier.py). ASCII digits only, and int() guarded, as in the 27B builder: superscript two
    # (U+00B2) passes isdigit() but int() refuses it, and so does a value over Python's 4300-digit limit; either is a
    # LaunchError, never a traceback.
    tier = (environ_in.get(FN_KV_HOST_TIER) or "").strip()
    tier_gib = 0
    if tier:
        try:
            if not (tier.isascii() and tier.isdigit()):
                raise ValueError
            tier_gib = int(tier)
        except ValueError:
            shown = tier if len(tier) <= 40 else f"{tier[:20]}...({len(tier)} characters)"
            raise ConfigRefusal(f"{FN_KV_HOST_TIER} must be a whole number of GiB per rank (0 = off), got {shown!r}") from None
    if tier_gib > 0:
        _restore_unit_gate("ornith", p, tier_gib)
        env[FN_KV_HOST_TIER] = str(tier_gib)
    else:
        env.pop(FN_KV_HOST_TIER, None)
    # The pacing knobs and the debug census: checked as on the other families (Ornith passes its environment through
    # like the 27B).
    _kv_tier_gates(environ_in, env)
    census_note = _kv_tier_census(environ_in, env)
    _spec_residual_diag(environ_in, env)
    if census_note:
        notes.append(census_note)
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
    env["MERLIN_MOE_UNIFORM_VERIFY"] = uv
    # The six non-special FIM added tokens join the
    # sanitize_control_tokens control set, so client text cannot supply their ids
    env["VLLM_MERLIN_EXTRA_CONTROL_TOKENS"] = ",".join(ORNITH_FIM_CONTROL_TOKENS)
    env["VLLM_CACHE_ROOT"] = cache_root
    env["TRITON_CACHE_DIR"] = f"{cache_root}/triton"
    master, dist = distributed_ports(port)
    env["MASTER_PORT"], env["VLLM_PORT"] = str(master), str(dist)
    env["VLLM_NO_USAGE_STATS"] = _knob(env, "VLLM_NO_USAGE_STATS", "1", True)
    env["DO_NOT_TRACK"] = _knob(env, "DO_NOT_TRACK", "1", True)
    env["HF_HUB_OFFLINE"] = _knob(env, "HF_HUB_OFFLINE", "1", True)
    if partition:
        env["VLLM_PP_LAYER_PARTITION"] = partition
    else:
        env.pop("VLLM_PP_LAYER_PARTITION", None)  # PP_PARTITION="" = the engine's even split, never an inherited value
    tree = env.get("TREE") or None
    if tree:  # launcher convention (as for Super VL): the tree goes first, an inherited PYTHONPATH stays behind it
        env["PYTHONPATH"] = tree + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    lpt_flags = [] if lpt is None else ["--long-prefill-token-threshold", lpt]
    reasoning_args, tool_args = _parsers(env, "qwen3", "qwen3_coder", notes)
    args = [
        "--served-model-name", served,
        "--tensor-parallel-size", str(p["layout"]["tp"]), "--pipeline-parallel-size", str(p["layout"]["pp"]),
        "--disable-custom-all-reduce",
        "--max-model-len", maxlen, "--max-num-seqs", seqs, "--max-num-batched-tokens", chunk, *lpt_flags,
        "--gpu-memory-utilization", "0.96", "--kv-cache-memory-bytes", kv_bytes,
        "--kv-cache-dtype", srv.get("kv_cache_dtype", "fp8_e4m3"), "--block-size", block,
        "--limit-mm-per-prompt", f'{{"image":{L["images_per_prompt"]},"video":{videos}}}', "--mm-processor-cache-gb", "0",
        "--mm-processor-kwargs", _qwen_mm_kwargs(max_pixels, video_kwargs), *video_args,
        "--enable-prefix-caching", "--prefix-match-unit", str(srv["prefix_match_unit"]),
        "--enable-prompt-tokens-details", "--no-enable-flashinfer-autotune",
        *tool_args, *reasoning_args,
        *_generation_override(env, ORN_GENERATION, notes), "--kernel-config",
        ORN_KERNEL_CONFIG if p["match"]["arch"] == ["sm_86"] else ORN_KERNEL_CONFIG_NOT_SM86,
        "--mamba-backend", "triton", "--shutdown-timeout", "60",
    ]
    if p["layout"].get("ep"):
        args.append("--enable-expert-parallel")
    args += [
        "--speculative-config", f'{{"method":"mtp","num_speculative_tokens":{spec_k},"draft_sample_method":"probabilistic"}}',
        "--use-replayssm",
        "--compilation-config", '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":['
        + ",".join(map(str, capture)) + "]}",
        "--host", host, "--port", port,
    ]
    plan = Plan("ornith", checkpoint, p, ckpt, env, args, extra, repo, venv, tree, cache_root, R.label_text(reg, p), p2p_mode,
                notes=notes)
    plan.caller_env = asked
    return plan


# The hy4flash lane
HY4_LAYERS = 42  # HYV4FlashConfig.num_hidden_layers; PP_PARTITION must sum to it
# private TP-local pinned host tables
HY4_ENGRAM_CONFIG = '{"cpu_offload":true,"dp_shared_memory":false}'
# the text lane of a checkpoint naming the VL class
HY4_ARCH_OVERRIDE = '{"architectures":["HYV4FlashForCausalLM"]}'
# Pictures: the text model plus a resident, TP-sharded tower on the last
# PP stage. ONE place says what a row does with pictures, its serve.vision: absent = the row has none, false = it takes
# them with VISION=1, true = on unless VISION=0 (_hy4_vision).
HY4_VISION_ARCH_OVERRIDE = '{"architectures":["HYV4FlashForConditionalGeneration"]}'
HY4_VISION_ENV = "VISION"
HY4_VISION_ON = "_MERLIN_HY4_VISION"  # launcher-internal marker, never reaches the plan env
# The tower takes the room of 975 MiB of experts per card of the last stage: with pictures on this split
# replaces the row's (measured on 4 x RTX 3090 at the row's KV pin: 696 / 696 / 792 / 792 MiB least free).
HY4_VISION_COLD = {"MERLIN_COLD_EXPERTS_LAYERS": "25,26,27,28,30,32,33,34", "MERLIN_COLD_EXPERTS_HOT_FRAC": "0.625"}
HY4_IMAGES_PER_PROMPT = 42  # as on every vision lane
HY4_ENCODER_CACHE_TOKENS = 4096  # the engine raises it to one picture of the largest size
HY4_MIN_MAX_PIXELS, HY4_MAX_PIXELS = 262144, 8388608  # the engine's default is the upper one (vision_utils.IMAGE_PIXELS)
# DFly2 is on by default: the drafter's weights ship in
# the target checkpoint (BF16 draft head; no int8 drafter variant), K from SPEC_K within
# the engine's range (DFlyConfig resolve_num_speculative_tokens). DFLY=0 turns it off.
# HY4_DFLY_K: the default num_speculative_tokens, set from a DFly K sweep
# 3 since 3.0.2.2 (5 before)
HY4_DFLY_K = 3
# Row id -> the longest draft of a start that picks its drafts per step
# (MERLIN_HY4_ADAPTIVE_K). A row that isn't here keeps the fixed HY4_DFLY_K. The line waits for its box run.
HY4_ADAPTIVE_DRAFTS: dict[str, int] = {
    # "hy4.1flash-quad-3090": 5,
}
HY4_ADAPTIVE_K_SWITCH = "MERLIN_HY4_ADAPTIVE_K"
# The IndexPool logits cap (MiB) on the hy4flash rows
HY4_LOGITS_CAP_ENV = "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"
HY4_LOGITS_CAP_MB = "64"
HY4_QUAD_ROW = "hy4flash-quad-3090"
HY4_WS_DROPPED = "_MERLIN_HY4_PREFILL_WORKSPACE_DROPPED"  # launcher-internal marker, never reaches the plan env
HY4_UNALIASED_CAP_MB = "16"  # the quad row's cap before the prefill workspace (ROW_HY4_LOGITS_CAP)
# The served default effort: the Hy4 chat
# template accepts only no_think / high, and the hy_v4 reasoning parser defaults to
# high (vllm/reasoning/hy_v4_reasoning_parser.py DEFAULT_REASONING_EFFORT).
HY4_REASONING_EFFORT = "high"
# Tencent recommends temperature 0.9 and top_p 1, with nothing that cuts the tail. The model gives single Chinese words a
# small chance in English text, and over a few thousand tokens one gets drawn. min_p leaves out every token with less
# than a tenth of the best token's probability; the pack's own temperature and top_p stay. A request's own value wins.
HY4_GENERATION = '{"min_p":0.1}'
HY4_DFLY_K_RANGE = (1, 16)  # the engine's num_speculative_tokens range for method dfly
# The static cold-expert offload on hy4flash
# (vllm/merlin/cold_experts.py): MERLIN_COLD_EXPERTS + _LAYERS / _HOT_FRAC as on
# Flash-Next, plus COLD_STAGE = the PP stage the named layers must sit on (default:
# the last, which carries DFly2 and the lm head). The repo's placeholder profile has a
# uniform (identity) ranking: Hy4's aux-free balancing bias leaves no ranking to read
# from the checkpoint.
HY4_COLD_PROFILE = "tools/merlin/profiles/expert_hot/hy4flash-uniform.json"
HY4_COLD_STAGE = "COLD_STAGE"
HY4_DENSE_LAYERS = (0,)  # HYV4FlashConfig's mlp_layer_types default: layer 0 is dense
HY4_EXPERTS = 512
HY4_TOPK = 16
# One routed expert's packed W4 weights (scales stay on the GPU): w13 1536 x 3072 +
# w2 1536 x 1536 at half a byte; the row buffer is [CHUNK x top-k, latent 1536] bf16.
HY4_EXPERT_PACKED_BYTES = (1536 * 3072 + 1536 * 1536) // 2
HY4_EXPERT_SCALE_BYTES = (1536 // 128) * (3072 + 1536) * 2
HY4_ROUTED_LATENT = 1536
# Two Hy4 Flash packs: FP8 Engram tables (the default)
# and BF16 Engram tables. ENGRAM=fp8|bf16 names the one served; the checkpoint's
# safetensors table dtype must agree. Config is only a pre-download fallback.
# Match the engine's dtype-based allocation;
# the knob is a launcher check and never reaches the engine.
HY4_ENGRAM_ENV = "ENGRAM"
HY4_ENGRAM_DEFAULT = "fp8"
# GiB of Engram tables pinned in host RAM, all four tables over every rank's part:
# 660,006,416 rows (engram_layer_head_vocab_sizes summed over the four Engram layers) of
# 96 values (engram_n_embed_per_ngram 768 / 8 heads). FP8: 96 E4M3 bytes + one BF16
# scale = 98 B per row, 64,680,628,768 B (60.24 GiB, as the FP8 pack measured). BF16:
# 96 x 2 = 192 B per row, 126,721,231,872 B (118.02 GiB).
HY4_ENGRAM_GIB = {"fp8": 60.0, "bf16": 118.0}
# Host RAM available before the start: the 4-card FP8 boots needed 140 GiB (the tables
# plus about 18 GiB of engine processes and the load's own peak); another variant adds
# its tables' difference from FP8 to that measured need.
HY4_RAM_AVAIL_MIN_GIB = 140.0
HY4_ENGINE_PROCS_GIB = 18.0


# GiB of host RAM the offloaded experts hold, as measured. The KV RAM cache is set
# up after the weights are loaded, so with it the need is the larger of the start-up figure and tables + engine processes +
# experts + cache, not their sum. Read on 4 x RTX 3090 with experts of eight
# layers in host RAM: 100 GiB for the whole server (three layers: 85). None would add the cache on top of the start-up figure.
HY4_COLD_HOST_GIB: float | None = 23.0


def hy4_ram_need_gib(engram: str = HY4_ENGRAM_DEFAULT, tier_total_gib: int = 0) -> float:
    """Host RAM a hy4flash server needs available for the ``engram`` variant: the measured
    FP8 need moved by the tables' size difference (never under tables + engine
    processes), plus the KV RAM cache when asked."""
    tables = HY4_ENGRAM_GIB[engram]
    measured = HY4_RAM_AVAIL_MIN_GIB + tables - HY4_ENGRAM_GIB[HY4_ENGRAM_DEFAULT]
    start = max(measured, tables + HY4_ENGINE_PROCS_GIB)
    if HY4_COLD_HOST_GIB is None or not tier_total_gib:
        return start + tier_total_gib
    return max(start, tables + HY4_ENGINE_PROCS_GIB + HY4_COLD_HOST_GIB + tier_total_gib)


# Inspect metadata, never load table payloads.
def _hy4_tensor_engram(ckpt) -> str | None:
    if not ckpt:
        return None
    root = Path(ckpt)
    index = root / "model.safetensors.index.json"

    def is_table(name):
        return re.fullmatch(
            r"model\.layers\.\d+\.(?:engram|engram_layer)\."
            r"multi_head_embedding\.embedding\.weight", name
        ) is not None

    def fallback(why):
        # Partial download / planning: table metadata is absent or incomplete,
        # so the config.json flag decides until the weights are present.
        print(f"WARN engram: {why} in {ckpt}; judging the Engram pack by "
              "config.json engram_fp8_embedding until the table weights are "
              "present", file=sys.stderr)
        return None

    try:
        if index.exists():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if not isinstance(weight_map, dict):
                raise ValueError("weight_map must be an object")
            files = {}
            for name, filename in weight_map.items():
                if is_table(name):
                    # Bare file names only: never follow an index outside the
                    # checkpoint (paths are not resolved: HF snapshot files are
                    # symlinks into ../../blobs and stay valid).
                    if (not isinstance(filename, str)
                            or not filename.endswith(".safetensors")
                            or "/" in filename or "\\" in filename
                            or filename.startswith(".")):
                        raise ValueError(
                            f"invalid Engram shard name {filename!r} for {name}")
                    files.setdefault(root / filename, set()).add(name)
            if not files:
                return fallback("the index names no Engram table weights")
            missing = sorted(p.name for p in files if not p.exists())
            if missing:
                return fallback(
                    f"Engram table shard(s) {', '.join(missing)} not downloaded yet")
        else:
            files = {path: None for path in sorted(root.glob("*.safetensors"))}
            if not files:
                return None  # pre-download planning: retain the config fallback

        dtypes = set()
        for path, names in files.items():
            with path.open("rb") as f:
                prefix = f.read(8)
                size = int.from_bytes(prefix, "little")
                if len(prefix) != 8 or not 0 < size <= 100_000_000:
                    raise ValueError(f"{path.name}: invalid safetensors header length")
                raw = f.read(size)
                if len(raw) != size:
                    raise ValueError(f"{path.name}: truncated safetensors header")
            header = json.loads(raw)
            if not isinstance(header, dict):
                raise ValueError(f"{path.name}: header must be an object")
            if names is None:
                names = {name for name in header if is_table(name)}
            for name in names:
                dtype = header[name]["dtype"]
                if dtype not in ("BF16", "F8_E4M3"):
                    raise ValueError(f"{name}: unsupported Engram dtype {dtype!r}")
                dtypes.add(dtype)
        if not dtypes:
            return fallback("no Engram table weights in the safetensors headers")
        if len(dtypes) != 1:
            raise ValueError("mixed Engram table dtypes")
        return "bf16" if dtypes == {"BF16"} else "fp8"
    except (OSError, ValueError, KeyError, TypeError, RecursionError,
            MemoryError) as exc:
        raise LaunchError(f"Cannot inspect Engram safetensors in {ckpt}: {exc}", 2) from exc


def hy4_ckpt_engram(ckpt) -> str | None:
    """Table dtype from safetensors; config is a pre-download fallback only."""
    have = _hy4_tensor_engram(ckpt)
    if have is not None:
        return have
    cfg = _read_config(str(ckpt)) if ckpt else None
    if cfg is None:
        return None
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    flag = cfg.get("engram_fp8_embedding", text.get("engram_fp8_embedding"))
    return "fp8" if flag is True else "bf16"


def hy4_engram(environ: dict[str, str], ckpt) -> str:
    """ENGRAM (unset or blank = fp8), checked against
    the checkpoint's table dtype (config fallback before download). Refuses (rc 2) any other value and a
    variant the checkpoint does not carry."""
    raw = (environ.get(HY4_ENGRAM_ENV) or "").strip()
    want = raw.lower() or HY4_ENGRAM_DEFAULT
    if want not in HY4_ENGRAM_GIB:
        shown = raw if len(raw) <= 40 else f"{raw[:20]}...({len(raw)} characters)"
        raise ConfigRefusal(
            f"{HY4_ENGRAM_ENV} must be fp8 (the FP8 Engram pack, the default) or bf16 "
            f"(the BF16 Engram pack), got {shown!r}",
        )
    have = hy4_ckpt_engram(ckpt)
    if have is not None and have != want:
        said = f"{HY4_ENGRAM_ENV}={want}" + ("" if raw else " (the default)")
        raise ConfigRefusal(
            f"{said} serves the {want.upper()} Engram pack, but {ckpt} is the "
            f"{have.upper()} Engram pack (checkpoint metadata): "
            f"set {HY4_ENGRAM_ENV}={have}, or point at the {want.upper()} pack",
        )
    return want


def _hy4_memory_warnings(engram: str, read=None, *, store="ram", name="Hy4 Flash") -> list[str]:
    """the host RAM and memlock checks sized for the
    variant served, as warnings (the installer's checks are the refusals): MemAvailable
    under hy4_ram_need_gib, and a memlock limit under the variant's Engram tables."""
    def _read(path):
        try:
            with open(path, encoding="utf-8") as f:
                return f.read()
        except OSError:
            return None

    read = read or _read
    if store == "disk":
        return [PS.EXPERIMENTAL_NOTE]  # no measured disk boot floor yet
    out: list[str] = []
    need = hy4_ram_need_gib(engram)
    tables = HY4_ENGRAM_GIB[engram]
    m = re.search(r"(?m)^MemAvailable:\s*(\d+)\s*kB", read("/proc/meminfo") or "")
    if m and int(m.group(1)) / 1048576 < need:
        out.append(
            f"WARNING: host memory available now is {int(m.group(1)) // 1048576} GiB "
            f"(MemAvailable); {name} with the {engram.upper()} Engram tables needs "
            f"~{need:.0f} GiB (tables ~{tables:.0f} GiB pinned + engine processes); the "
            "load is expected to be OOM-killed"
        )
    try:
        import resource
    except ImportError:  # no such limit on this platform
        return out
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft == resource.RLIM_INFINITY:
        return out
    cap = re.search(r"(?m)^CapEff:\s*([0-9a-fA-F]+)", read("/proc/self/status") or "")
    if cap and (int(cap.group(1), 16) >> 14) & 1:  # CAP_IPC_LOCK
        return out
    if soft < tables * 2**30:
        out.append(
            f"WARNING: the memlock limit is {soft / 2**30:.2f} GiB; the {engram.upper()} "
            f"Engram tables (~{tables:.0f} GiB) are pinned in host RAM (ulimit -l "
            "unlimited; systemd LimitMEMLOCK=infinity; docker --ulimit memlock=-1)"
        )
    return out


def hy4_stage_bounds(partition: list[int] | None, pp: int) -> list[tuple[int, int]]:
    """[start, stop) decoder layers per PP stage: the explicit partition, else the
    engine's even split (get_pp_indices: the remainder goes to the stages before the
    last)."""
    counts = list(partition) if partition else [HY4_LAYERS // pp] * pp
    if not partition:
        for i in range(2, HY4_LAYERS % pp + 2):
            counts[-i] += 1
    out, at = [], 0
    for n in counts:
        out.append((at, at + n))
        at += n
    return out


def _hy4_dense_layers(ckpt) -> tuple[int, ...]:
    """The checkpoint's dense decoder layers (config.json mlp_layer_types, top level or
    text_config), else the config default (layer 0)."""
    try:
        cfg = json.loads((Path(ckpt) / "config.json").read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return HY4_DENSE_LAYERS
    kinds = cfg.get("mlp_layer_types") or (cfg.get("text_config") or {}).get("mlp_layer_types")
    if not isinstance(kinds, list):
        return HY4_DENSE_LAYERS
    return tuple(i for i, k in enumerate(kinds) if k == "dense")


def hy4_cold_freed_bytes(n_layers: int, hot_frac: float, local_experts: int, chunk: int) -> int:
    """GPU bytes the split frees per rank: the cold experts' packed weights, less the
    hot scale copies and the shared [CHUNK x top-k, latent] bf16 row buffer
    (cold_experts.py; hot count as in cold_experts_plan.plan_layer)."""
    hot = max(0, min(int(round(hot_frac * local_experts)), local_experts))
    cold = local_experts - hot
    rows = chunk * HY4_TOPK * HY4_ROUTED_LATENT * 2
    return n_layers * (cold * HY4_EXPERT_PACKED_BYTES - hot * HY4_EXPERT_SCALE_BYTES) - rows


def hy4_pictures_line(serve: dict, on: bool) -> str:
    """one line for start messages, merlin serve and doctor: whether pictures are on and how to
    switch them. ``serve`` is the row's serve block; not part of any start plan."""
    if on:
        return "pictures: on (VISION=0 serves text only)"
    if "vision" in serve:
        return "pictures: off, text only; VISION=1 switches them on (./setup.sh --vision)"
    return "pictures: off, this row takes text only (the 4 x RTX 3090 row takes pictures)"


def _hy4_vision(p: dict, environ_in: dict, env: dict, ckpt, notes: list[str], extra: list[str]) -> bool:
    """whether this start takes pictures: the row's ``serve.vision``, or VISION=1 / 0 from the
    caller. A row without the key takes none. Where they don't fit, the row's own default stands down to text with a
    WARNING and VISION=1 is refused. Sets the HY4_VISION_ON marker for the builder."""
    env.pop(HY4_VISION_ENV, None)  # a launcher knob, not the engine's
    env.pop(HY4_VISION_ON, None)
    raw = (environ_in.get(HY4_VISION_ENV) or "").strip()
    if raw not in ("", "0", "1"):
        raise ConfigRefusal(f"{HY4_VISION_ENV} must be 1 (pictures on) or 0 (text only), got {raw[:40]!r}")
    srv, lay = p["serve"], p["layout"]
    if "vision" not in srv:
        if raw == "1":
            raise ConfigRefusal(f"{HY4_VISION_ENV}=1: pictures can't be turned on: {p['id']} takes text only "
                                "(the 4 x RTX 3090 row takes pictures)")
        return False
    if raw == "0" or not (raw or srv["vision"]):
        if raw and srv.get("vision"):
            notes.append(f"note: {HY4_VISION_ENV}=0: text only")
        return False
    why = None
    flags = _flag_values(extra)  # the same two limits when they come as vLLM flags
    maxlen, seqs = (_small_whole(flags.get(flag) or (environ_in.get(k) or "").strip() or str(srv[row]))
                    for k, row, flag in (("MAXLEN", "max_model_len", "--max-model-len"),
                                         ("SEQS", "max_num_seqs", "--max-num-seqs")))
    if (int(lay["tp"]), int(lay["pp"]), p["match"]["p2p"]) != (2, 2, "on"):
        why = "they need the layout of four cards with P2P on (TP2 x PP2)"
    elif swarm_requested(environ_in) or (environ_in.get(FN_KV_HOST_TIER) or "0").strip() not in ("", "0"):
        why = "they don't fit beside --swarm or the KV RAM cache"
    elif seqs is None or seqs > 8:
        why = "they fit with at most 8 sessions (SEQS)"
    elif maxlen is None or maxlen > 262144:
        why = "they fit up to 262,144 tokens of context (MAXLEN)"
    elif (environ_in.get(FN_COLD_EXPERTS[0], "on") or "").strip() in COLD_EXPERTS_OFF:
        why = f"they need experts in host RAM ({FN_COLD_EXPERTS[0]} is off)"
    elif ckpt and (Path(ckpt) / "config.json").is_file():
        from hy4_vision import validate_pack

        try:
            notes += validate_pack(Path(ckpt))
        except ValueError as error:
            why = str(error)
    if why:
        if raw == "1":
            raise ConfigRefusal(f"{HY4_VISION_ENV}=1: pictures can't be turned on: {why}")
        notes.append(f"WARNING: pictures are off, this server takes text only: {why}")
        return False
    env[HY4_VISION_ON] = "1"
    return True


def _hy4_validate_kv_tier(env: dict[str, str]) -> None:
    """Validate the host-tier size and swarm spelling before sizing the row."""
    swarm_requested(env)
    tier = (env.get(FN_KV_HOST_TIER) or "").strip()
    if tier and not (tier.isascii() and tier.isdigit() and len(tier) <= 6):
        shown = tier if len(tier) <= 40 else f"{tier[:20]}...({len(tier)} characters)"
        raise ConfigRefusal(
            f"{FN_KV_HOST_TIER} must be a whole number of GiB per rank (0 = off), "
            f"got {shown!r}",
        )


def _hy4_cold_experts(environ_in, env, parts, pp, tp, ep, chunk, ckpt, repo, notes, row_stages=None) -> None:
    """Hold the named cold-expert layers to one PP stage and to MoE layers. The
    generic check (_cold_experts_env, before the builder) has validated and exported
    the profile and knobs already; off = nothing exported, COLD_STAGE then ignored.
    a row's layout.cold_stages (row_stages) lets its layers
    sit on each of those stages; an exported COLD_STAGE still holds them to one."""
    stage_raw = (environ_in.get(HY4_COLD_STAGE) or "").strip()
    if not (env.get(FN_COLD_EXPERTS[0]) or "").strip():
        if stage_raw:
            notes.append(f"note: {HY4_COLD_STAGE} set but {FN_COLD_EXPERTS[0]} is off: ignored")
        return
    if stage_raw and not (stage_raw.isascii() and stage_raw.isdigit() and int(stage_raw) < pp):
        raise ConfigRefusal(f"{HY4_COLD_STAGE} must be a PP stage 0..{pp - 1} (got {stage_raw!r})")
    stages = [int(stage_raw)] if stage_raw else sorted(row_stages or [pp - 1])
    st = _cold_experts_plan_module(repo).settings_from_env(env)
    bounds = hy4_stage_bounds([int(x) for x in parts] if parts else None, pp)
    dense = sorted(set(st.layers) & set(_hy4_dense_layers(ckpt)))
    if dense:
        raise ConfigRefusal(f"{FN_COLD_EXPERTS[1]}: layer(s) {','.join(map(str, dense))} are dense "
                            "(no routed experts to offload)")
    off = [x for x in st.layers if not any(bounds[s][0] <= x < bounds[s][1] for s in stages)]
    if off:
        if len(stages) == 1:
            lo, hi = bounds[stages[0]]
            raise ConfigRefusal(f"{FN_COLD_EXPERTS[1]}: layer(s) {','.join(map(str, off))} are not on PP{stages[0]} "
                                f"(layers {lo}-{hi - 1} at this partition; {HY4_COLD_STAGE} picks the stage)")
        where = ", ".join(f"PP{s} {bounds[s][0]}-{bounds[s][1] - 1}" for s in stages)
        raise ConfigRefusal(f"{FN_COLD_EXPERTS[1]}: layer(s) {','.join(map(str, off))} are not on the row's cold "
                            f"stages ({where} at this partition)")
    local = HY4_EXPERTS // tp if ep else HY4_EXPERTS
    for stage in stages:
        mine = [x for x in st.layers if bounds[stage][0] <= x < bounds[stage][1]]
        if not mine:
            continue
        freed = hy4_cold_freed_bytes(len(mine), st.hot_frac, local, int(chunk))
        if not ep:
            freed = None  # TP-sharded experts: the per-expert size above does not apply
        notes.append(f"note: hy4flash cold experts on PP{stage}: layers {','.join(map(str, mine))} at hot "
                     f"{st.hot_frac:g}" + ("" if freed is None else
                                            f", about {freed / 2**20:.0f} MiB freed per PP{stage} rank "
                                            "(net of the row buffer)"))

# Marlin MoE token slice on the hy4flash lane, an
# opt-in candidate (not bit-identical, prefill cost unmeasured): with
# MERLIN_MOE_CHUNK_TOKENS=512 exported the topk-16 caches are sized for 512 tokens
# instead of the whole CHUNK (2048: 288 MiB per rank -> 78 MiB). Unset or 0 is the
# stock path, the default.
HY4_MOE_CHUNK_TOKENS = 0


def hy4_query_gather_bytes(
    chunk: int, attention_heads: int, tp: int, dcp: int, bytes_per_head: int
) -> int:
    """Transient bytes of one sparse layer's DCP query all-gather at prefill: forced
    sparse MQA gathers the chunk's queries over the DCP group, [chunk, heads / TP *
    DCP, 576] bf16."""
    return chunk * (attention_heads // tp) * dcp * bytes_per_head


def hy4_adaptive_drafts(row: str, seats: int, env: dict[str, str], extra: list[str], vision: bool = False) -> int:
    """The longest draft when this start adapts its drafts by default (HY4_ADAPTIVE_DRAFTS), or 0 for the fixed draft
    length. The caller's SPEC_K, MERLIN_HY4_ADAPTIVE_K or draft length in --speculative-config wins. The width follows
    the acceptance up to 32 rows per step, 8 requests: --swarm and more seats keep the fixed length, and so do images
    and EAGER=1, which nobody measured with it."""
    given = lambda name: (env.get(name) or "").strip()  # noqa: E731
    if given("SPEC_K") or given(HY4_ADAPTIVE_K_SWITCH) or given("DFLY") == "0" or given("EAGER") == "1" or vision:
        return 0
    wanted = _flag_values(extra).get("--max-num-seqs") or given("SEQS") or str(seats)
    if swarm_requested(env) or not _digits(wanted) or int(wanted) > seats:
        return 0
    try:
        spec = _spec_keys(_extra_speculative_config(extra) or {})
    except LaunchError:
        return 0  # refused later, with its reason
    if any(key.startswith("num_speculative_tokens") for key in spec):
        return 0
    return HY4_ADAPTIVE_DRAFTS.get(row, 0)


def _build_hy4flash(reg, p, checkpoint, ckpt, env, extra, repo: Path) -> Plan:

    """Hy4 Flash (HYV4FlashForCausalLM): TP x PP2 + EP with DCP2 over the TP pair,
    fp8_ds_mla KV, Engram and the token embedding in host RAM, the hy_v4 parsers. A
    launch.py --profile lane: hy4flash-quad-3090 is testing (full-model runs passed, pool
    measured), the TP4 and 8-card rows are untested (pool estimates). DFly2
    (method dfly, K = SPEC_K, default HY4_DFLY_K) is on by default; DFLY=0 turns it
    off. The KV RAM cache and --swarm preserve the same DFly2 settings.
    An extra --speculative-config merges into the lane's
    (_merge_speculative_config: no method or K change)."""
    ws_dropped = env.pop(HY4_WS_DROPPED, None) == "1"  # the launcher dropped the row's prefill workspace
    vision = env.pop(HY4_VISION_ON, None) == "1"
    environ_in = dict(env)
    notes: list[str] = []
    L = reg["launch"]
    srv = p["serve"]
    lay = p["layout"]
    cwd = os.getcwd()
    root = repo.as_posix()
    # DFLY: unset or 1 = on, 0 = off. SPEC_K and an
    # extra --speculative-config need DFly2 on; an abbreviation of the flag is never
    # merged or checked, so it is refused.
    dfly_raw = (environ_in.get("DFLY") or "").strip()
    if dfly_raw not in ("", "0", "1"):
        raise ConfigRefusal(
            f"DFLY must be 1 ({H41.drafter(checkpoint)} on, the default) or 0 (off), got {dfly_raw!r}"
        )
    alias = next(
        (a.partition("=")[0] for a in extra if _speculative_config_alias(a)), None
    )
    if alias:
        raise ConfigRefusal(
            f"extra {alias}: an abbreviation the engine reads as --speculative-config, "
            "which the launcher does not merge or check; spell it --speculative-config "
            "(DFly2 is on by default, SPEC_K sets K)",
        )
    # A launcher knob, checked against config.json;
    # the engine reads the tables' dtype from the checkpoint
    engram = hy4_engram(environ_in, ckpt)
    env.pop(HY4_ENGRAM_ENV, None)
    store = ple_store_of(environ_in)
    env.pop("VLLM_E2_PLE_STORE", None)
    if store == "disk":
        env["VLLM_E2_PLE_STORE"] = "disk"
        notes.append(
            "note: Hy4 Engram disk maps: no pinned table copy; cold page faults "
            "can increase TTFT/decode until requests warm the page cache"
        )
    if engram != HY4_ENGRAM_DEFAULT and store == "ram":
        notes.append(
            f"note: {HY4_ENGRAM_ENV}={engram}: the {engram.upper()} Engram tables, "
            f"~{HY4_ENGRAM_GIB[engram]:.0f} GiB pinned in host RAM (~"
            f"{hy4_ram_need_gib(engram):.0f} GiB available needed); not benched yet"
        )
    # Preserve the per-rank arena request.
    tier_gib = int((environ_in.get(FN_KV_HOST_TIER) or "0").strip() or "0")
    if tier_gib:
        if not p["serve"].get("kv_tier_seqs"):
            tier_rows = ", ".join(q["id"] for q in reg["profiles"]
                                  if q["serve"].get("kv_tier_seqs") and H41.of_row(q) == checkpoint)
            raise ConfigRefusal(
                f"{FN_KV_HOST_TIER}={tier_gib}: the host-RAM KV tier is not available on {p['id']} "
                f"(the row carries no KV tier cap, kv_tier_seqs). Set it to 0 or unset it, or use a Hy4 row "
                f"that carries one: {tier_rows}.")
        _restore_unit_gate("hy4flash", p, tier_gib)
        env[FN_KV_HOST_TIER] = str(tier_gib)
        notes.append("note: Hy4 KV RAM cache: hardware qualification pending")
    else:
        env.pop(FN_KV_HOST_TIER, None)
    # DFly2 on unless DFLY=0
    user_spec = any(_speculative_config_arg(a) is not None for a in extra)
    spec_k_set = (environ_in.get("SPEC_K") or "") != ""
    if dfly_raw == "0" and (spec_k_set or user_spec):
        raise ConfigRefusal(
            f"DFLY=0 turns {H41.drafter(checkpoint)} off: drop SPEC_K and --speculative-config, "
            "or unset DFLY",
        )
    dfly = dfly_raw != "0"
    dfly_k = 0
    adaptive = hy4_adaptive_drafts(p["id"], int(srv["max_num_seqs"]), environ_in, extra, vision)
    if adaptive:
        env[HY4_ADAPTIVE_K_SWITCH] = "1"
    if dfly:
        k_raw = _knob(env, "SPEC_K", str(adaptive or HY4_DFLY_K), True)
        lo, hi = H41.DFLY_K_RANGE if checkpoint == H41.CHECKPOINT else HY4_DFLY_K_RANGE
        dfly_k = _small_whole(k_raw) if len(k_raw) < 6 else None
        if dfly_k is None or not lo <= dfly_k <= hi:
            shown = (
                k_raw
                if len(k_raw) <= 40
                else f"{k_raw[:20]}...({len(k_raw)} characters)"
            )
            raise ConfigRefusal(
                f"SPEC_K must be a whole number from {lo} to {hi} on {checkpoint} "
                f"(the {H41.drafter(checkpoint)} draft length; {HY4_ADAPTIVE_DRAFTS.get(p['id'], HY4_DFLY_K)} is the default), "
                f"got {shown!r}",
            )
        # the merge after the build refuses a K change and a malformed object; name
        # the method here
        if user_spec:
            try:
                given = _extra_speculative_config(extra) or {}
            except LaunchError:
                given = {}  # not a JSON object: _merge_speculative_config refuses it
            method = given.get("method", "dfly")
            if method != "dfly":
                raise ConfigRefusal(
                    f"--speculative-config method {method!r}: {checkpoint} drafts with "
                    f"{H41.drafter(checkpoint)} only (method 'dfly', on by default; the engine refuses any "
                    "other method). Drop the method, or DFLY=0 for no drafter",
                )
    _kv_tier_gates(environ_in, env)
    census_note = _kv_tier_census(environ_in, env)
    if census_note:
        notes.append(census_note)
    tp, pp = int(lay["tp"]), int(lay["pp"])
    dcp, interleave = (
        int(srv["decode_context_parallel_size"]),
        int(srv["cp_kv_cache_interleave_size"]),
    )
    cards = tp * pp
    gpus = _knob(
        env,
        "GPUS",
        env.get("CUDA_VISIBLE_DEVICES") or ",".join(map(str, range(cards))),
        True,
    )
    port = _knob(env, "PORT", str(L["port"]), True)
    host = _knob(env, "HOST", "127.0.0.1", True)
    served = _knob(env, "SERVED", L.get("checkpoints", {}).get(checkpoint, {}).get("served", L["served"]), True)
    venv = _abs(_knob(env, "VENV", f"{root}/venv", True), cwd)
    if "VENV" in env:
        env["VENV"] = venv
    cache_root = _knob(env, "CACHE_ROOT", f"{root}/.vllm-cache", True)
    # 16 sessions need more working memory on the last stage: a row may give --swarm its own pin
    swarm_pin = (swarm_gate(p) or {}).get("kv_cache_memory") if swarm_requested(environ_in) else None
    kv_bytes = _knob(env, "KV_BYTES", str(swarm_pin or srv["kv_cache_memory"]), True)
    if swarm_pin and not (environ_in.get("KV_BYTES") or "").strip():
        notes.append(f"note: --swarm: KV pin {swarm_pin} B (the row's swarm pin; {srv['kv_cache_memory']} B without --swarm)")
    chunk = _int_knob(env, "CHUNK", True, str(srv["max_num_batched_tokens"]), 2)
    # Per-row long-prefill cap; unset/blank uses the row, LPT=0 disables it.
    # This does not enable Flash-Next's prefill runs or change the DCP chunk budget.
    lpt = _int_knob(env, "LPT", False, str(srv.get("long_prefill_token_threshold", 0)), 2)
    # Report the candidate cap only on tier boots.
    cap = _session_cap(p, environ_in, notes, extra) if tier_gib else str(srv["max_num_seqs"])
    seqs, maxlen = _shape_knobs(env, cap, str(srv["max_model_len"]), 2, notes)
    capture = _seqs_capture(L["capture_sizes"], seqs, str(srv["max_num_seqs"]), 0)
    # The row's list is sized spec-off: cover SEQS x (K
    # + 1) decode tokens
    if dfly:
        capture = R.start_sizes(int(seqs), int(srv["max_num_seqs"]), dfly_k)
    # The swarm launch keeps the capture list at the row's qualified top (HY4SWARM24R: 64);
    # a batch above it runs eager. Off the swarm path (SWARM unset or 0) the list is untouched.
    if tier_gib and swarm_requested(environ_in):
        capture = _swarm_capture(p, capture, notes)
    block = _int_knob(env, "BLOCK_SIZE", True, str(srv["block_size"]), 2)
    partition = _knob(
        env, "PP_PARTITION", ",".join(map(str, lay["partition"])), True, keep_empty=True
    )
    eager = _knob(env, "EAGER", "0", True)
    if not _digits(kv_bytes) or int(kv_bytes) < 1073741824:
        raise ConfigRefusal(
            "KV_BYTES must be integer bytes >= 1 GiB (never a util fraction): "
            f"{kv_bytes}",
        )
    if len(gpus.split(",")) != cards:
        raise ConfigRefusal(
            f"GPUS must name {cards} cards for TP{tp} x PP{pp} (got '{gpus}')"
        )
    if tp % dcp:
        raise ConfigRefusal(f"DCP{dcp} must divide TP{tp}")
    # The DCP interleave must divide the block (vllm validate_block_size).
    if block is None or int(block) < interleave or int(block) % interleave:
        raise ConfigRefusal(
            f"BLOCK_SIZE must be a multiple of the DCP interleave {interleave} "
            f"(got {block})",
        )
    parts = partition.split(",") if partition else []
    if partition and not (len(parts) == pp and all(_small_whole(x) for x in parts)
                          and sum(map(int, parts)) == HY4_LAYERS):
        raise ConfigRefusal(
            f"PP_PARTITION must be empty or {pp} positive layer counts that sum to "
            f"{HY4_LAYERS}, e.g. 21,21 (got '{partition}')",
        )
    if eager not in ("0", "1"):
        raise ConfigRefusal(f"EAGER must be 1 or 0 (got '{eager}')")
    if int(chunk) < int(seqs):
        raise ConfigRefusal(f"CHUNK={chunk} must be at least SEQS={seqs}")
    # Named layers on one stage, MoE layers only
    _hy4_cold_experts(environ_in, env, parts, pp, tp, bool(lay.get("ep")), chunk, ckpt, repo, notes,
                      lay.get("cold_stages"))
    # Forced sparse MQA under DCP gathers each sparse layer's chunk queries (transient,
    # one layer at a time): the row's CHUNK keeps it inside the stage-1 margin; the
    # ceiling is the 302 MB-at-8K figure the fit names.
    gather = hy4_query_gather_bytes(
        int(chunk), L["sparse_attention_heads"], tp, dcp, L["mla_query_bytes_per_head"]
    )
    if gather > L["max_query_gather_bytes"]:
        raise ConfigRefusal(
            f"CHUNK={chunk} gathers {gather / 1e6:.0f} MB of queries per sparse layer "
            f"under DCP{dcp}; the lane's ceiling is "
            f"{L['max_query_gather_bytes'] / 1e6:.0f} MB (lower CHUNK)",
        )
    if int(chunk) != int(srv["max_num_batched_tokens"]):
        notes.append(
            f"note: CHUNK={chunk} is off the row ({srv['max_num_batched_tokens']}): "
            f"the DCP query gather is {gather / 1e6:.0f} MB per sparse layer at this "
            "chunk, outside the fit estimate"
        )
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # (GitHub PR #20) - AUTO_TOPO=1|strict orders
    # the GPUs for TP x PP (x DCP) locality; unset/0 = the caller's order.
    auto_topo = (env.get("AUTO_TOPO") or "0").strip()
    hy4_topo_on = auto_topo in ("1", "strict")
    if auto_topo not in ("0", "", "1", "strict"):
        notes.append(f"topo: note: AUTO_TOPO={auto_topo!r} is not 0, 1 or strict; the selector stays off")
    required = p["match"]["p2p"]
    p2p_mode = _knob(env, "P2P", "off" if required == "any" else required, True)
    if required == "on" and p2p_mode != "on":
        raise ConfigRefusal(f"P2P={p2p_mode}: {p['id']} is P2P-on only")
    if required == "off" and p2p_mode != "off":
        raise ConfigRefusal(f"P2P={p2p_mode}: {p['id']} is P2P-off only (its P2P sibling carries the IPC words)")
    comm_inherited = _clear_comm_env(env)
    if p2p_mode == "on":
        env["VLLM_SKIP_P2P_CHECK"], env["NCCL_P2P_LEVEL"], env["NCCL_PROTO"] = "1", "SYS", "Simple"
        env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
    elif p2p_mode == "off":
        env["NCCL_P2P_DISABLE"] = "1"
        if required == "off":
            # a P2P-off row is NCCL-only: the three words that ride CUDA IPC peer buffers never reach its engine,
            # whatever the caller exported (the row itself carries none)
            for name in HY4_IPC_WORDS:
                if name in env:
                    mine = (env.pop(name) or "").strip()
                    if mine not in ("", "0"):
                        notes.append(f"note: {name}={mine!r} dropped: {p['id']} is P2P-off, so its collectives run on NCCL "
                                     "(the IPC words need peer access)")
    else:
        raise ConfigRefusal(f"P2P must be on or off (got {p2p_mode!r})")
    comm_note = _comm_note(comm_inherited, env, p2p_mode)
    if comm_note:
        notes.append(comm_note)
    # Model Runner V2: its DeepSeek-V4.1 model state supplies the Engram lookback ids
    # the Flash hash needs on every stage that owns an Engram layer.
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
    # The IndexPool scoring logits of one prefill step
    # are rows x (local groups) FP32: 64 MiB at 130K, 128 MiB at 262K at chunk 1024,
    # under the engine's 512 MiB default cap. 64 MiB scores a longer context in more
    # row slices instead (same per-token selection: slice bounds are equal on every
    # DCP rank), so the prefill transient stops growing with context. A non-blank
    # export wins.
    # A row may carry its own cap (registry ROW_HY4_LOGITS_CAP; the quad row's is 16: the slices are row
    # blocks of the same per-token selection, only more of them). No row value = the default above.
    row_cap = (R.row_env(p).get(HY4_LOGITS_CAP_ENV) or "").strip()
    mine = (environ_in.get(HY4_LOGITS_CAP_ENV) or "").strip()
    if mine and mine != (row_cap or HY4_LOGITS_CAP_MB):
        notes.append(f"note: {HY4_LOGITS_CAP_ENV}={mine} from your environment replaces the "
                     + (f"{p['id']} row's {row_cap}" if row_cap else f"hy4flash default {HY4_LOGITS_CAP_MB}"))
    # The quad row's 64 MiB cap is sound only with the aliased workspace
    # (zero extra VRAM). When the launcher dropped the inherited workspace (its prerequisites are off) and the caller
    # named no cap, the quad row keeps the 16 MiB cap it had before the workspace.
    if ws_dropped and not mine and not row_cap and p["id"] in (HY4_QUAD_ROW, H41.ROW_PREFIX + "quad-3090"):
        row_cap = HY4_UNALIASED_CAP_MB
        notes.append(f"note: {HY4_LOGITS_CAP_ENV}={row_cap} on the {p['id']} row: the prefill workspace is off, so the "
                     f"cap goes back to {row_cap} MiB (the {HY4_LOGITS_CAP_MB} MiB cap needs the workspace's aliasing)")
    env[HY4_LOGITS_CAP_ENV] = mine or row_cap or HY4_LOGITS_CAP_MB
    env.update(_waiting_switches(p, environ_in))
    if env.get("MERLIN_COLD_STAGE") != "1" and not (environ_in.get("MERLIN_COLD_STAGE_PREFILL_OPT") or "").strip():
        env.pop("MERLIN_COLD_STAGE_PREFILL_OPT", None)  # nothing is staged
    # Opt-in: only an exported value is passed on
    # (checked here so a typo fails before the boot); unset = the stock path
    moe_chunk = (env.get("MERLIN_MOE_CHUNK_TOKENS") or "").strip()
    if moe_chunk or "MERLIN_MOE_CHUNK_TOKENS" in env:
        moe_chunk = moe_chunk or str(HY4_MOE_CHUNK_TOKENS)
        if not (moe_chunk.isascii() and moe_chunk.isdigit()) or len(moe_chunk) > 6:
            raise ConfigRefusal(
                "MERLIN_MOE_CHUNK_TOKENS must be a whole number of tokens (0 = one MoE "
                f"call per step), got {moe_chunk[:40]!r}",
            )
        env["MERLIN_MOE_CHUNK_TOKENS"] = moe_chunk
    env["VLLM_CACHE_ROOT"] = cache_root
    env["TRITON_CACHE_DIR"] = f"{cache_root}/triton"
    master, dist = distributed_ports(port)
    env["MASTER_PORT"], env["VLLM_PORT"] = str(master), str(dist)
    env["VLLM_NO_USAGE_STATS"] = _knob(env, "VLLM_NO_USAGE_STATS", "1", True)
    env["DO_NOT_TRACK"] = _knob(env, "DO_NOT_TRACK", "1", True)
    env["HF_HUB_OFFLINE"] = _knob(env, "HF_HUB_OFFLINE", "1", True)
    if partition:
        env["VLLM_PP_LAYER_PARTITION"] = partition
    else:
        # PP_PARTITION="" = the engine's even split, never an inherited value
        env.pop("VLLM_PP_LAYER_PARTITION", None)
    tree = env.get("TREE") or None
    if tree:
        env["PYTHONPATH"] = tree + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
    vision_args: list[str] = []
    if vision:
        vision_args = [
            "--mm-encoder-tp-mode", "weights",
            "--limit-mm-per-prompt", f'{{"image":{HY4_IMAGES_PER_PROMPT},"video":0}}', "--mm-processor-cache-gb", "0",
            "--encoder-cache-size", str(HY4_ENCODER_CACHE_TOKENS),
        ]
        max_pixels = _knob(env, "MAX_PIXELS", "", True)
        if max_pixels:
            if len(max_pixels) > 10 or not HY4_MIN_MAX_PIXELS <= (_small_whole(max_pixels) or 0) <= HY4_MAX_PIXELS:
                raise ConfigRefusal(f"MAX_PIXELS must be {HY4_MIN_MAX_PIXELS} to {HY4_MAX_PIXELS} pixels (got {max_pixels[:40]!r})")
            vision_args += ["--mm-processor-kwargs", f'{{"max_pixels":{max_pixels}}}']
        notes.append(f"note: pictures on, up to {int(max_pixels or HY4_MAX_PIXELS) / 1e6:.1f} megapixels, {HY4_IMAGES_PER_PROMPT} "
                     f"per prompt; more experts sit in host RAM for them: text is up to 15 % slower with eight requests at once")
    reasoning_args, tool_args = _parsers(env, "hy_v4", "hy_v4", notes)
    args = [
        "--served-model-name", served,
        "--hf-overrides", HY4_VISION_ARCH_OVERRIDE if vision else HY4_ARCH_OVERRIDE,
        *vision_args,
        "--tensor-parallel-size", str(tp), "--pipeline-parallel-size", str(pp),
        "--decode-context-parallel-size", str(dcp),
        "--cp-kv-cache-interleave-size", str(interleave),
        "--disable-custom-all-reduce",
        "--max-model-len", maxlen, "--max-num-seqs", seqs,
        "--max-num-batched-tokens", chunk,
        "--gpu-memory-utilization", "0.96", "--kv-cache-memory-bytes", kv_bytes,
        "--kv-cache-dtype", srv["kv_cache_dtype"], "--block-size", block,
        # Engram tables in pinned host RAM; the token embedding follows the runner's
        # host-embed default for HYV4FlashForCausalLM (on unless
        # VLLM_HOST_EMBED_TABLE=0: vllm/merlin/envs.py host_embed_archs).
        "--engram-config", HY4_ENGRAM_CONFIG,
        "--enable-prompt-tokens-details",
        *tool_args, *reasoning_args,
        *_generation_override(env, HY4_GENERATION, notes),
        "--default-chat-template-kwargs",
        json.dumps(
            {"reasoning_effort": HY4_REASONING_EFFORT}, separators=(",", ":")
        ),
        "--shutdown-timeout", "60",
    ]
    if lay.get("ep"):
        args.append("--enable-expert-parallel")
    # Extra speculative settings merge into it
    # (_merge_speculative_config)
    if dfly:
        # The row's extra DFly2 settings (3.0.2.3
        # quad: use_local_argmax_reduction) after method
        # and K; a caller's --speculative-config still merges over them.
        row_spec = dict(srv.get("dfly_spec") or {})
        if {"method", "num_speculative_tokens"} & row_spec.keys():
            raise ConfigRefusal(
                f"{p['id']}: serve.dfly_spec may not set the method or K"
            )
        args += [
            "--speculative-config",
            json.dumps(
                {"method": "dfly", "num_speculative_tokens": dfly_k, **row_spec},
                separators=(",", ":"),
            ),
        ]
    if eager == "1":
        args.append("--enforce-eager")
        notes.append(
            "note: EAGER=1: CUDA graphs off (the DCP collectives under graph capture "
            "are untested on this lane)"
        )
    else:
        args += [
            "--compilation-config",
            '{"cudagraph_capture_sizes":[' + ",".join(map(str, capture)) + "]}",
        ]
    if lpt is not None and int(lpt) > 0:
        args += ["--long-prefill-token-threshold", lpt]
    args += ["--host", host, "--port", port]

    if p.get("status") == "testing":
        fit = f"{p['id']} is testing (KV pool measured); "
    elif "pool_tokens" in p["capacity"]:
        fit = f"{p['id']} is untested on hardware (KV pool is an estimate); "
    else:
        fit = f"{p['id']}: {p['capacity']['basis']} "
    draft = f"{H41.drafter(checkpoint)} on, K={dfly_k}" if dfly else f"{H41.drafter(checkpoint)} off"
    if adaptive:
        draft += f" at most, fewer where they don't pay (SPEC_K={HY4_DFLY_K} fixes the length)"
    notes.append(f"note: {fit}{draft}")
    plan = Plan(
        "hy4flash",
        checkpoint,
        p,
        ckpt,
        env,
        args,
        extra,
        repo,
        venv,
        tree,
        cache_root,
        R.label_text(reg, p),
        p2p_mode,
        notes=notes,
        engram=engram,
    )
    if srv.get("vision", False):
        _vision_prefill_guard(plan)  # includes the final extra-argument threshold
    if hy4_topo_on and cards > 1 and p2p_mode == "on":
        plan.topo = {
            "on": True,
            "mode": "multi",
            "strict": auto_topo == "strict",
            "tp": tp,
            "pp": pp,
            "dcp": dcp,
            "heavy_pp_stage": pp - 1 if dfly and pp > 1 else None,
        }
    elif hy4_topo_on:
        plan.notes.append(f"topo: note: AUTO_TOPO skipped for {p['id']} (cards={cards}, P2P={p2p_mode})")
    # build() applies _fn_prefill_runs_final after the speculative-config merge:
    # when runs are enabled, CHUNK and nonzero LPT must meet its 256-token floor.
    plan.caller_env = environ_in
    return plan


# The effort of a request that names none: low, medium, high or xhigh (the chat template's own default). The model page's
# "Reasoning effort" names it too.
MUSE_REASONING_EFFORT = "medium"
# --kv-ram-cache and --swarm on Muse Glimmer: each is offered on the rows its own test on the cards passed on, and
# refused on every other row. --swarm needs the cache and a row with a swarm cap.
MUSE_KV_RAM_CACHE_ROWS = ("muse-glimmer-2x3090", "muse-glimmer-quad-3090")
MUSE_SWARM_ROWS = tuple(muse_rows.SWARM_TESTED)
# True offers --kv-ram-cache and --swarm on every row (the tests of the rows that are not offered yet set it).
MUSE_KV_RAM_CACHE = False
MUSE_NOT_YET = "not offered on Muse Glimmer yet with this profile"


def muse_kv_ram_cache(pid: str) -> bool:
    """True when the row ``pid`` offers the KV RAM cache."""
    return MUSE_KV_RAM_CACHE or pid in MUSE_KV_RAM_CACHE_ROWS


def muse_swarm(pid: str) -> bool:
    """True when the row ``pid`` offers swarm mode, where it has a cap."""
    return MUSE_KV_RAM_CACHE or pid in MUSE_SWARM_ROWS


def muse_swarm_not_yet() -> str:
    """Why a Muse Glimmer row that does not offer swarm mode refuses it."""
    if MUSE_SWARM_ROWS:
        return f"not offered on this Muse Glimmer profile, only on {', '.join(MUSE_SWARM_ROWS)}"
    return "not offered on Muse Glimmer yet"


def _muse_pack(ckpt: str, own_pool: bool) -> bool:
    """True when ``ckpt`` is the Muse Glimmer pack the rows are sized for. Another one is refused unless the caller sets the
    KV pool himself: heavier weights run the cards out of memory after minutes of loading."""
    cfg = _read_json(Path(ckpt) / "config.json")
    if not isinstance(cfg, dict):
        return False  # nothing to read: the engine says so itself
    if lost := packcheck.muse_lost_rotation(cfg):
        raise ConfigRefusal(f"{ckpt}: {lost}. Without it the pack loads and answers wrongly. Restore config.json "
                            "(`merlin verify` checks every file)")
    gap = packcheck.muse_pack_gap(cfg)
    if gap and not own_pool:
        raise ConfigRefusal(f"{ckpt} is not the pack {packcheck.MUSE_PACK_NAME} that the Muse Glimmer profiles are sized for: {gap}. "
                            "Serve that pack, or set the KV pool yourself (KV_BYTES=<bytes per card>)")
    return gap is None


def muse_drafter_stray(where: Path) -> str | None:
    """The sentence for a mask_embedding.pt in the drafter's folder. The pinned drafter has none, its checksum list doesn't name
    it, and the engine loads any it finds over the drafter's own mask token (qwen3_dflash._read_mask_embedding)."""
    stray = where / "mask_embedding.pt"
    return f"{stray} doesn't belong to the DFlash2 drafter, and the engine would load it. Delete that file" if stray.exists() else None


def _hub_snapshot(repo_id: str, revision: str, env: dict[str, str]) -> Path:
    """The folder of Hugging Face's cache that an offline engine reads ``repo_id`` from, whether it exists or not: the commit
    that refs/<revision> names, or ``revision`` itself when it is a commit. Reads the disk only, never the network."""
    user = env.get("HOME") or os.path.expanduser("~")
    home = env.get("HF_HOME") or os.path.join(env.get("XDG_CACHE_HOME") or os.path.join(user, ".cache"), "huggingface")
    hub = env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE") or os.path.join(home, "hub")
    if hub == "~" or hub.startswith("~/"):
        hub = user + hub[1:]
    cache = Path(hub) / ("models--" + repo_id.replace("/", "--"))
    try:
        commit = revision if re.fullmatch(r"[0-9a-f]{40}", revision) else (cache / "refs" / revision).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        commit = ""
    return cache / "snapshots" / (commit or revision)


def _muse_drafter_files(drafter: str, repo_id: str, env: dict[str, str], cwd: str, revision: str = "main") -> list[tuple[str, str]]:
    """The drafter's files a start needs, each with the sentence for a missing one (Plan.files, checked before the engine).
    ``repo_id`` instead of a folder is the drafter in Hugging Face's cache: the engine starts offline and finds it only there."""
    where = Path(_abs(drafter, cwd))
    if drafter == repo_id and not where.is_dir():
        where = _hub_snapshot(repo_id, revision, env)
        said = f"the DFlash2 drafter {repo_id} is not on this machine"
    else:
        said = f"no DFlash2 drafter in {where}"
    if stray := muse_drafter_stray(where):
        raise ConfigRefusal(stray)
    fix = ("`merlin pull muse-glimmer --models-dir <folder of the pack>` or ./setup.sh --model muse-glimmer downloads it beside the pack; "
           "DFLASH2_MODEL=<folder> names another place, SPEC=none serves without a drafter")
    return [(str(where / name), f"{said} ({name} missing). {fix}") for name in ("config.json", "model.safetensors")]


def _muse_step_tokens(chunk: str, extra: list[str]) -> int:
    """The step budget the engine gets: CHUNK, or the --max-num-batched-tokens after ``--`` that goes before it (also
    shortened, as argparse reads it, and as 8k or 8K). 0 for a value the engine refuses."""
    flag, words = "--max-num-batched-tokens", []
    for arg in extra:
        name, eq, value = arg.partition("=")
        name = name.replace("_", "-")
        words.append(flag + eq + value if name.startswith("--max-num-b") and flag.startswith(name) else arg)
    given = _flag_values(words).get(flag)
    return (_small_whole(chunk) if given is None else _engine_int(given, True)) or 0


# Extra vLLM flags that change the KV cache's format or who writes it (muse_speed.Setup.plain_kv).
MUSE_KV_FLAGS = ("--kv-cache-dtype", "--attention-backend", "--attention-config", "-ac")


def _muse_speed_switches(env: dict[str, str], p: dict, setup: Any, notes: list[str]) -> int:
    """The row's speed switches (tools/merlin/muse_speed.py) and the caller's, into ``env``. Returns the MiB per card of their
    CUDA graphs and buffers that the row's pin has no room for."""
    import muse_speed as V

    base_row = p["serve"].get("speed_switches") or {}
    trial_raw = env.pop(V.TP4_TRIAL_ENV, None) or ""
    caller = {name: env.pop(var) for name, var in V.VARIABLES.items() if env.get(var) is not None}
    try:
        row, trial_note = V.apply_tp4_trial(base_row, trial_raw, setup)
        on, dropped = V.resolve(row, caller, setup)
    except ValueError as e:
        raise ConfigRefusal(f"{e}. Nothing started") from None
    if trial_note:
        notes.append(f"note: {trial_note}")
    notes += [f"note: {d}" for d in dropped]
    env.update({V.VARIABLES[n]: v for n, v in on.items()})  # off = unset, as a start that never heard of the switch
    if (caller.get("DRAFT_WINDOW") or "").strip() == "0" and "SHORT_DRAFT" in on:
        env[V.VARIABLES["DRAFT_WINDOW"]] = "0"  # beside SHORT_DRAFT the engine tells 0 from unset
    if on:
        # A row of cards that never ran says so, and how to take one switch out.
        never_ran = "; untested in this setup, <NAME>=0 in front of the start command turns one off" if p.get("untested_label") else ""
        notes.append("note: speed switches on: " + " ".join(f"{V.VARIABLES[n]}={v}" for n, v in on.items()) + never_ran)
    return max(0, V.graph_mib(on, setup.chunk) - V.graph_mib(base_row))


def _muse_int8_activations(env: dict[str, str], ckpt: str, notes: list[str], shipped: bool = False) -> None:
    """INT8 instead of 16-bit activations, by part of the model. ``MUSE_INT8_ACT`` = off, mlp or all; unset, the pack that
    ships (``shipped``) runs muse_speed.INT8_ACTIVATIONS and any other none. MERLIN_MUSE_INT8_ACT_MLP / _ATTN / _HEAD = 0 or 1
    decide for one part. A pack whose weights can't take them is refused here, before the engine reads 20 GB to say the same."""
    import muse_speed as V

    word = (env.pop("MUSE_INT8_ACT", None) or "").strip().lower()
    if word and word not in V.INT8_PARTS:
        raise ConfigRefusal(f"MUSE_INT8_ACT must be off, mlp or all (got {word!r})")
    parts = V.INT8_PARTS[word or (V.INT8_ACTIVATIONS if shipped else "off")]
    if parts and not word:
        notes.append(f"note: INT8 activations in the {', '.join(parts)} (the default for this pack; MUSE_INT8_ACT=off runs 16-bit ones)")
    cfg = _read_json(Path(ckpt) / "config.json")
    for name, (part, _) in packcheck.MUSE_INT8_SWITCHES.items():
        raw = (env.pop(name, None) or "").strip()  # off = unset, as a start that never heard of the switch
        if not raw and part in parts:
            if not word:
                env[name] = "1"
                continue
            raw = "1"
        if raw not in ("", "0", "1"):
            raise ConfigRefusal(f"{name} must be 0 or 1 (got {raw!r})")
        if raw != "1":
            continue
        if isinstance(cfg, dict):
            gap = packcheck.muse_int8_act_gap(cfg, name)
            if gap:
                raise ConfigRefusal(f"{name}=1 (INT8 activations in the {part}) needs symmetric INT4 or INT8 weights in groups "
                                    f"of 128, and {gap} ({ckpt}). Drop {name} or serve a pack that has them")
        else:
            notes.append(f"note: {name}=1: no config.json to read in {ckpt}, so the engine decides at start whether the pack "
                         "can do it")
        env[name] = "1"
        notes.append(f"note: {name}=1: the {part} runs INT8 activations (experimental: changes the answers slightly; a "
                     "missing kernel stops the start)")


# Video defaults and pre-launch decoder check
MUSE_VIDEO_LIMIT_DEFAULT = 1
MUSE_VIDEO_FRAMES_DEFAULT = 32
MUSE_VIDEO_DECODE_BYTES_DEFAULT = "1073741824"  # 32 x 4K RGB (796,262,400 B) + ~8 x 8-MP images; refuses 8K
MUSE_VIDEO_DOWNLOAD_MB_DEFAULT = "1024"  # 5-min 4K up to ~28 Mbit/s
MUSE_VIDEO_FETCH_TIMEOUT_DEFAULT = "120"  # seconds per attempt (vLLM default 30)
# A "clip" can be a playlist text that names other files: FFmpeg then reads those from the server's disk. With an empty
# protocol list it opens nothing beside the bytes it was given.
MUSE_VIDEO_CAPTURE_OPTIONS = "protocol_whitelist;none"
MUSE_VIDEO_DECODE_TIMEOUT_DEFAULT = "300"  # seconds to read one clip; 5 min in 4K took up to 21 s alone, eight run at once


def _muse_video_settings(env: dict[str, str], notes: list[str], spare: int | None = 0) -> tuple[int, list[str], str]:
    """Resolve Muse Glimmer video settings (VIDEOS_PER_PROMPT, VIDEO_MAX_FRAMES) and media env defaults.

    Uses flat ``{"num_frames": N, "return_metadata": true}`` in ``--mm-processor-kwargs``: transformers 5.20.2
    ignores nested ``videos_kwargs`` in ``ProcessorMixin.from_pretrained`` (leaving the 600-frame / 76,800-token
    startup cap) and requires ``return_metadata=True`` in ``MuseGlimmerProcessor.replace_video_token``.
    ``spare``: bytes per card the caller's own pool leaves below the row's; None when it isn't known here.
    """
    raw_videos = _knob(env, "VIDEOS_PER_PROMPT", str(MUSE_VIDEO_LIMIT_DEFAULT), True).strip()
    videos = _small_whole(raw_videos)
    if videos is None:
        raise ConfigRefusal(f"VIDEOS_PER_PROMPT must be a non-negative integer on muse-glimmer, got {raw_videos!r}")
    if videos == 0:
        notes.append("note: VIDEOS_PER_PROMPT=0: video input is off")
        return 0, [], "video off"

    raw_frames = _knob(env, "VIDEO_MAX_FRAMES", str(MUSE_VIDEO_FRAMES_DEFAULT), True).strip()
    frames = _small_whole(raw_frames)
    if frames is None or frames < 2:
        raise ConfigRefusal(f"VIDEO_MAX_FRAMES must be an integer >= 2 on muse-glimmer, got {raw_frames!r}")
    if videos > MUSE_VIDEO_LIMIT_DEFAULT:
        notes.append(f"note: VIDEOS_PER_PROMPT={videos}: more than 1 clip per request raises host RAM and encoder load")
    if frames > MUSE_VIDEO_FRAMES_DEFAULT:
        tokens = -(-frames // 2) * 256
        need = (tokens - 4096) * 6656 * 2
        more = f"VIDEO_MAX_FRAMES={frames}: the encoder keeps {tokens:,} tokens per clip instead of 4,096, at least " \
               f"{-(-need >> 20)} MiB more on each card"
        if spare is not None and spare < need:  # the row's pool leaves room for 32 frames, no more
            raise ConfigRefusal(f"{more}, and the KV pool leaves no room for that. Set a pool that is smaller than the profile's by "
                                f"at least that much (KV_BYTES=<bytes per card>), or at most {MUSE_VIDEO_FRAMES_DEFAULT} frames")
        notes.append(f"note: {more}; KV_BYTES has to leave room for it")
    if frames % 2:
        notes.append(
            f"note: VIDEO_MAX_FRAMES={frames} is odd: two frames make one picture, the last frame is a picture of its own"
        )

    _video_media_env(env)
    mm_args = [
        "--mm-processor-kwargs",
        json.dumps({"num_frames": frames, "return_metadata": True}, separators=(",", ":")),
        "--media-io-kwargs",
        json.dumps({"video": {"num_frames": frames}}, separators=(",", ":")),  # no fps: a short clip uses all of them
    ]
    note = (
        f"video on ({videos} per request, up to {frames} frames, "
        f"{env['VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES']} B decode cap, "
        f"{env['VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB']} MiB download cap)"
    )
    return videos, mm_args, note


def _video_media_env(env: dict[str, str]) -> None:
    """What a server that takes clips sets: size and time limits (the caller's own win) and a reader that opens no file."""
    env["VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"] = _knob(
        env, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", MUSE_VIDEO_DECODE_BYTES_DEFAULT, True
    )
    env["VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB"] = _knob(
        env, "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", MUSE_VIDEO_DOWNLOAD_MB_DEFAULT, True
    )
    env["VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB"] = _knob(
        env, "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", MUSE_VIDEO_DOWNLOAD_MB_DEFAULT, True
    )
    env["VLLM_VIDEO_FETCH_TIMEOUT"] = _knob(
        env, "VLLM_VIDEO_FETCH_TIMEOUT", MUSE_VIDEO_FETCH_TIMEOUT_DEFAULT, True
    )
    env["MERLIN_VIDEO_DECODE_TIMEOUT"] = _knob(
        env, "MERLIN_VIDEO_DECODE_TIMEOUT", MUSE_VIDEO_DECODE_TIMEOUT_DEFAULT, True
    )
    # A protocol list from the caller's environment would open the server's files to every request again: always none.
    options = [o for o in env.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "").split("|")
               if o.strip() and o.split(";", 1)[0].strip() != "protocol_whitelist"]
    env["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join([*options, MUSE_VIDEO_CAPTURE_OPTIONS])


# Clips on Super VL and the lanes with Qwen's vision tower, off until their memory is measured
QWEN_VIDEO_FRAMES_MAX = 768  # the most their frame reader takes (vllm/multimodal/video.py, Qwen3VLVideoBackend)
QWEN_VIDEO_PIXELS_MAX = 25_165_824  # the checkpoints' own limit for one clip, all its frames together
SVL_VIDEO_FRAMES_MAX = 768  # our limit, the same as for the Qwen lanes; the engine itself has none
SVL_VIDEO_PICTURE_TOKENS = 279  # two frames of a clip, any shape up to 32:1 (256 when square)
SVL_IMAGE_TOKENS = 3328  # the largest picture: 13,312 patches, four to a token
# The families whose launcher sets no clips up, and why. Muse Glimmer has its own settings above.
VIDEO_NOT_SERVED = {
    "nemochonk": "the checkpoint takes pictures only",
    "inkling2-mini": "the checkpoint's processor takes pictures only",
    "hy4flash": "it is not set up on Hy4 Flash or Hy4.1 Flash",
}


def _refuse_video_not_served(model: str, environ: dict[str, str]) -> None:
    """VIDEOS_PER_PROMPT on a family that ignores it is refused, so nobody waits for clips that never work."""
    asked = (environ.get("VIDEOS_PER_PROMPT") or "").strip()
    if model in VIDEO_NOT_SERVED and asked not in ("", "0"):
        raise ConfigRefusal(f"VIDEOS_PER_PROMPT={asked[:40]}: Merlin takes no video on this model ({VIDEO_NOT_SERVED[model]}). "
                            "Unset it to start the server")


def _video_counts(env: dict[str, str], most: int) -> tuple[int, int]:
    """Clips per request (VIDEOS_PER_PROMPT, default 0 = off) and frames per clip (VIDEO_MAX_FRAMES, 2 to ``most``) where
    video is off by default."""
    raw = _knob(env, "VIDEOS_PER_PROMPT", "0", True).strip() or "0"
    videos = _small_whole(raw)
    if videos is None:
        raise ConfigRefusal(f"VIDEOS_PER_PROMPT must be a whole number (0 = no video), got {raw[:40]!r}")
    if videos == 0:
        return 0, 0
    raw_frames = _knob(env, "VIDEO_MAX_FRAMES", str(MUSE_VIDEO_FRAMES_DEFAULT), True).strip()
    frames = _small_whole(raw_frames)
    if frames is None or not 2 <= frames <= most:
        raise ConfigRefusal(f"VIDEO_MAX_FRAMES must be a whole number from 2 to {most}, got {raw_frames[:40]!r}")
    return videos, frames


def _svl_video_settings(env: dict[str, str], notes: list[str]) -> tuple[int, list[str]]:
    """Clips on Super VL: how many per request and the ``--media-io-kwargs`` flag. Off is the default and leaves argv and
    environment as they are.

    ``num_frames`` is both the frames read from a clip and what the engine sizes its encoder memory for
    (NanoNemotronVLProcessingInfo._max_video_tokens): without it that would be a clip as long as the whole context,
    1,048,576 tokens or 8 GiB. Two frames make one picture of at most 279 tokens. Calculated from the code, not measured.
    """
    videos, frames = _video_counts(env, SVL_VIDEO_FRAMES_MAX)
    if videos == 0:
        return 0, []
    _video_media_env(env)
    if videos > MUSE_VIDEO_LIMIT_DEFAULT:
        notes.append(f"note: VIDEOS_PER_PROMPT={videos}: more than 1 clip per request raises host RAM and encoder load")
    pictures = -(-frames // 2)
    more = max(0, pictures * SVL_VIDEO_PICTURE_TOKENS - SVL_IMAGE_TOKENS) * 4096 * 2  # BF16, hidden size 4096
    if frames > MUSE_VIDEO_FRAMES_DEFAULT:
        notes.append(f"note: VIDEO_MAX_FRAMES={frames}: the encoder keeps up to {-(-more >> 20)} MiB more per card than for a "
                     "picture; KV_BYTES has to leave room for it")
    notes.append(
        f"note: video on, not tested on this model yet: {videos} per request, {frames} frames spread evenly over a clip make "
        f"{pictures} pictures of about 0.26 MP, no sound; "
        f"{env['VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES']} B decode cap, {env['VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB']} MiB download cap")
    # OpenCV by name: the time limit for a clip (MERLIN_VIDEO_DECODE_TIMEOUT) exists for this decoder only
    reader = {"backend": "opencv", "num_frames": frames}
    return videos, ["--media-io-kwargs", json.dumps({"video": reader}, separators=(",", ":"))]


def _qwen_video_settings(env: dict[str, str], notes: list[str], cap: str) -> tuple[int, dict[str, Any], list[str]]:
    """Clips on the Qwen lanes: how many per request, what ``--mm-processor-kwargs`` gets on top and the
    ``--media-io-kwargs`` flag. Off is the default and leaves argv and environment as they are.

    The frame reader of these checkpoints takes two frames per second, up to 768, and ignores ``num_frames``: a clip of
    five minutes would be 600 frames. The same number as its lower and upper limit spreads that many evenly over any clip,
    and a clip with fewer frames gives all it has. ``num_frames`` says the same to vLLM's general reader, which a folder
    without video_preprocessor_config.json gets. ``do_sample_frames`` off: otherwise Hugging Face's processor thins out a
    clip of which every frame was read a second time.

    ``cap``: the lane's pixels for one picture ("" = the checkpoint's own limits). For a clip it holds for all frames
    together, and two frames make one picture of the model. So 32 frames take at most half the tokens of the largest
    picture, and the engine sizes its encoder memory for the picture as before: calculated from the code, not measured. A
    clip that needs more than that picture (a narrow strip in some hundred frames) is refused by the engine (400).
    """
    videos, frames = _video_counts(env, QWEN_VIDEO_FRAMES_MAX)
    if videos == 0:
        return 0, {}, []
    pixels = int(cap) if cap else QWEN_VIDEO_PIXELS_MAX
    if pixels > QWEN_VIDEO_PIXELS_MAX:
        raise ConfigRefusal(f"VIDEOS_PER_PROMPT={videos}: the picture cap of {pixels} pixels would also hold for a clip, and these "
                            f"checkpoints take at most {QWEN_VIDEO_PIXELS_MAX}. Lower the cap or leave video off")
    _video_media_env(env)
    if videos > MUSE_VIDEO_LIMIT_DEFAULT:
        notes.append(f"note: VIDEOS_PER_PROMPT={videos}: more than 1 clip per request raises host RAM and encoder load")
    notes.append(
        f"note: video on, not tested on this model yet: {videos} per request, {frames} frames spread evenly over a clip make "
        f"{-(-frames // 2)} pictures of about {pixels / frames / 1e6:.2f} MP, no sound; "
        f"{env['VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES']} B decode cap, {env['VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB']} MiB download cap")
    # OpenCV by name: the time limit for a clip (MERLIN_VIDEO_DECODE_TIMEOUT) exists for this decoder only
    reader = {"backend": "opencv", "num_frames": frames, "min_frames": frames, "max_frames": frames}
    return videos, {"do_sample_frames": False}, ["--media-io-kwargs", json.dumps({"video": reader}, separators=(",", ":"))]


def _qwen_mm_kwargs(cap: str, more: dict[str, Any]) -> str:
    """The Qwen lanes' ``--mm-processor-kwargs`` value; "" when there is nothing to say."""
    size = {"size": {"longest_edge": int(cap), "shortest_edge": 65536}} if cap else {}
    return json.dumps({**size, **more}, separators=(",", ":")) if cap or more else ""


def muse_check_video_decoder(plan: Plan) -> None:
    """Verify the selected video decoder imports in ``plan.venv`` before launching the engine."""
    merged = _flag_values([*plan.args, *plan.extra])
    try:
        limit = json.loads(merged.get("--limit-mm-per-prompt") or "")
    except ValueError:
        return
    if not isinstance(limit, dict):
        return
    try:
        video_limit = int(limit.get("video") or 0)
    except (TypeError, ValueError):
        return
    if video_limit <= 0:
        return

    backend = (plan.env.get("VLLM_VIDEO_LOADER_BACKEND") or "opencv").strip().lower()
    raw_io = merged.get("--media-io-kwargs") or ""
    try:
        io_cfg = json.loads(raw_io) if raw_io else {}
    except ValueError:
        io_cfg = {}
    if isinstance(io_cfg, dict) and isinstance(io_cfg.get("video"), dict):
        vcfg = io_cfg["video"]
        backend = str(vcfg.get("video_backend") or vcfg.get("backend") or backend).strip().lower()

    if backend == "opencv":
        mod = "cv2"
        fix = "install opencv-python-headless in that environment or start with VIDEOS_PER_PROMPT=0 to disable video"
    elif backend == "torchcodec":
        mod = "torchcodec"
        fix = "install torchcodec with system FFmpeg or use VLLM_VIDEO_LOADER_BACKEND=opencv (or VIDEOS_PER_PROMPT=0)"
    else:
        return

    cp = _venv_python(plan.venv, f"import {mod}")
    if cp.returncode != 0:
        raise LaunchError(
            f"Video decoding ({backend}) requires `{mod}`, which failed to import in {plan.venv}; {fix}.",
            1,
        )


def _build_muse_glimmer(reg, p, checkpoint, ckpt, env, extra, repo: Path) -> Plan:
    """Muse Glimmer 1.5 (MuseGlimmerForConditionalGeneration): dense 52L
    transformer with FP8 KV, 1M ctx, host-RAM BF16 embed_tokens, 524 MiB 8-MP
    image floor policy, and pure-BF16 DFlash2 K=15 default drafter."""
    environ_in = dict(env)
    for name in ("SEQS", "LPT"):  # "+8" is a whole number too
        if env.get(name, "").startswith("+") and _digits(env[name][1:]):
            env[name] = env[name][1:]
    notes: list[str] = []
    L = reg["launch"]
    srv = p["serve"]
    lay = p["layout"]
    cwd = os.getcwd()
    tp, pp = int(lay["tp"]), int(lay["pp"])
    partition_list = lay.get("partition") or []
    partition = (env.get("PP_PARTITION") or "").strip() or (
        ",".join(map(str, partition_list)) if partition_list else ""
    )
    served = _knob(env, "SERVED", L["served"], True)
    host = _knob(env, "HOST", "127.0.0.1", True)
    port = _knob(env, "PORT", str(L["port"]), True)
    maxlen = _knob(env, "MAXLEN", str(srv["max_model_len"]), True)
    # --swarm: the row's swarm cap and its smaller pin (serve.kv_tier_seqs)
    seqs = _knob(env, "SEQS", _session_cap(p, environ_in, notes) if swarm_gate(p) else str(srv["max_num_seqs"]), True)
    chunk = _knob(env, "CHUNK", str(srv["max_num_batched_tokens"]), True)
    if _small_whole(seqs) is None or not int(seqs):
        raise ConfigRefusal(f"SEQS must be a whole number from 1 on (got '{seqs[:40]}')")
    lpt = _int_knob(env, "LPT", True, str(srv.get("long_prefill_token_threshold", 0)), 2)
    swarm_pin = swarm_gate(p)["kv_cache_memory"] if swarm_requested(environ_in) and swarm_gate(p) else None
    kv_bytes = _knob(env, "KV_BYTES", str(swarm_pin or srv["kv_cache_memory"]), True)
    # merlin serve lowers the pool itself for cards that report less memory (KV_BYTES_AUTO): that is no choice of the caller's
    # and no spare memory. It has taken off what more speed switches need, too.
    given = (environ_in.get("KV_BYTES") or "").strip()
    derived = bool(given) and given == (environ_in.get("KV_BYTES_AUTO") or "").strip()
    own_pool = bool(given) and not derived or "--kv-cache-memory-bytes" in _flag_values(extra)
    shipped = _muse_pack(ckpt, own_pool)
    if swarm_pin and not (environ_in.get("KV_BYTES") or "").strip():
        notes.append(f"note: --swarm: KV pin {swarm_pin} B (the row's swarm pin; {srv['kv_cache_memory']} B without --swarm)")
    block = _knob(env, "BLOCK_SIZE", str(srv["block_size"]), True)
    venv = _abs(_knob(env, "VENV", f"{repo.as_posix()}/venv", True), cwd)  # as every lane: <checkout>/venv
    if "VENV" in env:
        env["VENV"] = venv
    cache_root = _knob(env, "CACHE_ROOT", str(Path(cwd) / ".merlin-cache"), False)
    eager = (env.get("EAGER") or "").strip()

    spec = (env.get("SPEC") or "").strip().lower() or str(
        srv.get("default_spec", "dflash2")
    )
    if spec not in ("dflash2", "none"):
        raise ConfigRefusal(
            f"SPEC={spec!r}: muse-glimmer supports 'dflash2' (default) or 'none'"
        )
    spec_k = _small_whole(_knob(env, "SPEC_K", str(srv.get("spec_k", 15)), True))
    drafter = (
        env.get("DFLASH2_MODEL") or srv.get("drafter") or L.get("drafter") or ""
    ).strip()
    if spec == "dflash2" and (spec_k is None or spec_k < 1):
        raise ConfigRefusal(f"SPEC_K must be a positive integer on muse-glimmer, got {spec_k!r}")
    # One step verifies SEQS x (K + 1) rows (8 x 16 = 128). Above the top capture size it runs without a CUDA graph.
    capture = R.start_sizes(int(seqs), int(srv["max_num_seqs"]), int(spec_k) if spec == "dflash2" else 0)

    # The interconnect settings of the other RTX 3090 lanes. Without them NCCL stages every all-reduce through host
    # memory, and vLLM's own all-reduce (it reads the peer card, slow over PCIe) takes the messages below 8 MiB.
    p2p_mode = _knob(env, "P2P", "off" if p["match"]["p2p"] == "any" else p["match"]["p2p"], True)
    ipc_ar = _knob(env, "MUSE_IPC_AR", "1", True)
    if p2p_mode not in ("on", "off") or ipc_ar not in ("0", "1"):
        raise ConfigRefusal(f"P2P must be on or off and MUSE_IPC_AR 0 or 1 (got {p2p_mode!r}, {ipc_ar!r})")
    if p2p_mode == "on" and p["match"]["p2p"] == "off":
        same = {k: v for k, v in p["match"].items() if k in ("arch", "cards", "vram_gib")}
        other = next((q["id"] for q in reg["profiles"] if q["match"]["p2p"] == "on" and same.items() <= q["match"].items()
                      and all(q["layout"][k] == p["layout"][k] for k in ("tp", "pp"))), None)
        raise ConfigRefusal(f"P2P=on: {p['id']} is for cards without P2P"
                            + (f"; use --profile {other}" if other else "") + ", or leave P2P unset")
    comm_inherited = _clear_comm_env(env)
    env["VLLM_SKIP_P2P_CHECK"] = "1"
    if p2p_mode == "on":
        env["NCCL_P2P_LEVEL"], env["NCCL_PROTO"] = "SYS", "Simple"
        if ipc_ar == "1":
            env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
    else:
        env["NCCL_P2P_DISABLE"] = "1"
    comm_note = _comm_note(comm_inherited, env, p2p_mode)
    if comm_note:
        notes.append(comm_note)

    draft_kv = (env.get("MUSE_DRAFT_KV") or "").strip()
    if draft_kv not in ("", "bf16"):
        raise ConfigRefusal(f"MUSE_DRAFT_KV must be bf16 or unset (got {draft_kv!r})")
    import muse_speed as V

    overlap_min = _small_whole((env.get("MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS") or "").strip() or "1024")
    more_graphs = _muse_speed_switches(env, p, V.Setup(
        arch=p["match"]["arch"][0], tp=tp, pp=pp, p2p=p2p_mode == "on", drafter=spec == "dflash2",
        spec_k=int(spec_k or 0), draft_kv=draft_kv or "fp8", chunk=_muse_step_tokens(chunk, extra), overlap_min=overlap_min or 0,
        rot_backend=(env.get("MERLIN_MOE_ROT_BACKEND") or "").strip() or "auto",
        plain_kv=not any(x.split("=")[0] in MUSE_KV_FLAGS or x.startswith("--attention-config.") for x in extra)), notes)
    if more_graphs and not own_pool and not derived:
        import muse_rows as M

        row_block = max(M.block_bytes(tuple(lay.get("partition") or (M.LAYERS,)), tp))
        blocks = (int(kv_bytes) - (more_graphs << 20)) // row_block
        longest = M.context_of(blocks, tp, pp)
        if not longest:
            raise ConfigRefusal(f"{p['id']}: these cards have no room for the CUDA graphs and buffers of the speed switches beside a KV pool. "
                                "Drop the switches, or set the pool yourself (KV_BYTES=<bytes per card>)")
        kv_bytes = str(blocks * row_block)
        notes.append(f"note: KV pin {kv_bytes} B, {more_graphs} MiB less for the CUDA graphs and buffers of these speed switches")
        if not (environ_in.get("MAXLEN") or "").strip() and int(maxlen) > longest:
            maxlen = str(longest)
            notes.append(f"note: context {maxlen} tokens: a longer one doesn't fit that pool")

    # The KV RAM cache (merlin serve --kv-ram-cache), off by default: checked as on the other families.
    tier = (environ_in.get(FN_KV_HOST_TIER) or "").strip()
    tier_gib = _whole_knob(FN_KV_HOST_TIER, tier, tier.isascii() and tier.isdigit(),
                           "a whole number of GiB per rank (0 = off)") if tier else 0
    if tier_gib:
        if not muse_kv_ram_cache(p["id"]):
            raise ConfigRefusal(f"--kv-ram-cache ({FN_KV_HOST_TIER}={tier_gib}): the KV RAM cache is {MUSE_NOT_YET}. Drop it; the "
                                "prefix cache on the cards works without it")
        _restore_unit_gate("muse-glimmer", p, tier_gib, spec=spec)
        # The cache copies everything at once, so up to about 1.6 pools it mostly keeps what the cards already hold (measured on
        # two RTX 3090: 8 GiB per card beside a pool of 7.6 gave back 1 of 5 texts, 16 GiB all 5): said, not refused.
        need = int(kv_bytes) * 8 // 5 if kv_bytes.isdigit() and "--kv-cache-memory-bytes" not in _flag_values(extra) else 0
        if tier_gib << 30 < need:
            helps = int(p["match"]["cards"]) * -(-need >> 30)
            notes.append(f"note: --kv-ram-cache: {tier_gib} GiB per card beside a KV pool of {int(kv_bytes) / 2**30:.1f} GiB per card "
                         f"mostly keeps what the cards already hold. It helps from about {helps}g")
        env[FN_KV_HOST_TIER] = str(tier_gib)
        # Two GPU pages can hold the same tokens, for example after the same prompt twice at once. Without this rule each of the
        # two is due for RAM again as soon as the other one was copied, over and over. 0 turns it off.
        shadow = _knob(env, "MERLIN_KV_TIER_TWIN_SHADOW", "1", True)
        if shadow not in ("0", "1"):
            raise ConfigRefusal(f"MERLIN_KV_TIER_TWIN_SHADOW must be 1 (default with the KV RAM cache) or 0 (off), got {shadow!r}")
        env["MERLIN_KV_TIER_TWIN_SHADOW"] = shadow
        # Texts used once leave RAM oldest first. The engine's default keeps the oldest of them once one text has come back,
        # so with a full cache a new session was gone before its second turn (2 of 32 found with --swarm). 1 brings that back.
        newest = _knob(env, "MERLIN_KV_TIER_SCAN_NEWEST_FIRST", "0", True)
        if newest not in ("0", "1"):
            raise ConfigRefusal(f"MERLIN_KV_TIER_SCAN_NEWEST_FIRST must be 0 (default with the KV RAM cache) or 1, got {newest!r}")
        env["MERLIN_KV_TIER_SCAN_NEWEST_FIRST"] = newest
    else:
        env.pop(FN_KV_HOST_TIER, None)
    _kv_tier_gates(environ_in, env)
    census_note = _kv_tier_census(environ_in, env)
    if census_note:
        notes.append(census_note)

    env["VLLM_CACHE_ROOT"] = cache_root
    env["TRITON_CACHE_DIR"] = f"{cache_root}/triton"
    master, dist = distributed_ports(port)
    env["MASTER_PORT"], env["VLLM_PORT"] = str(master), str(dist)
    if cards := _chosen_cards(env):  # else the first ones, as many as the layout needs
        env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"] = cards, "PCI_BUS_ID"
    env["VLLM_NO_USAGE_STATS"] = _knob(env, "VLLM_NO_USAGE_STATS", "1", True)
    env["DO_NOT_TRACK"] = _knob(env, "DO_NOT_TRACK", "1", True)
    # Set, not left to the default: unset puts Muse's embedding table in host RAM, but the drafter's two selector
    # tables (197 MiB on every card) follow only an explicit 1.
    env["VLLM_HOST_EMBED_TABLE"] = _knob(env, "VLLM_HOST_EMBED_TABLE", "1", True)
    # Row env defaults (e.g. MERLIN_PINNED_UVA_EXACT=1 for host embeddings); a non-blank caller value wins.
    for k, v in R.row_env(p).items():
        if k not in R.ROW_MUSE_ENV:
            continue
        mine = (environ_in.get(k) or "").strip()
        if mine and mine != v:
            notes.append(f"note: {k}={mine!r} from your environment overrides the {p['id']} row's {k}={v}")
        env[k] = mine or v
    # Another question on the same text hits the prefix cache (vllm/merlin/kv_prompt_tail.py). All rows.
    env["MERLIN_KV_PROMPT_TAIL_TOKENS"] = _knob(
        env, "MERLIN_KV_PROMPT_TAIL_TOKENS", str(L.get("prompt_tail_tokens", 0)), True)
    _muse_int8_activations(env, ckpt, notes, shipped)
    # With pipeline stages 8 answers may run as 7 and 1. The cap evens them out: on four RTX 3090 65.3 -> 60.1 ms per step
    # at 8 requests, nothing changed at 1 and 4, no memory (measured in one start). 0 turns it off.
    if pp > 1:
        balance = _knob(env, "VLLM_MERLIN_PP_DECODE_BALANCE", "1", True)
        if balance not in ("0", "1"):
            raise ConfigRefusal(f"VLLM_MERLIN_PP_DECODE_BALANCE must be 1 (default with pipeline stages) or 0 (off), got {balance!r}")
        env["VLLM_MERLIN_PP_DECODE_BALANCE"] = balance
    env["HF_HUB_OFFLINE"] = _knob(env, "HF_HUB_OFFLINE", "1", True)
    if partition:
        env["VLLM_PP_LAYER_PARTITION"] = partition
    else:
        env.pop("VLLM_PP_LAYER_PARTITION", None)
    tree = env.get("TREE") or None
    if tree:
        env["PYTHONPATH"] = tree + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )

    own_pin = _flag_values(extra).get("--kv-cache-memory-bytes", kv_bytes)  # the flag wins, as in vLLM
    whole = int(kv_bytes) if derived else int(swarm_pin or srv["kv_cache_memory"])
    spare = 0 if not own_pool else whole - int(own_pin) if own_pin.isdigit() else None
    videos, video_mm_args, video_note = _muse_video_settings(env, notes, spare)
    reasoning_args, tool_args = _parsers(
        env, L["reasoning_parser"], L["tool_call_parser"], notes
    )
    args = [
        "--served-model-name", served,
        "--tensor-parallel-size", str(tp),
        "--pipeline-parallel-size", str(pp),
        "--max-model-len", maxlen,
        "--max-num-seqs", seqs,
        "--max-num-batched-tokens", chunk,
        "--gpu-memory-utilization", "0.96",
        "--kv-cache-memory-bytes", kv_bytes,
        "--kv-cache-dtype", srv["kv_cache_dtype"],
        "--block-size", block,
        "--disable-custom-all-reduce",
        # As on every vision lane. Video defaults to 1 clip/req with 32 frames (4,096 tokens max, matching one 8-MP
        # image); without the num_frames cap the engine profiles a 76,800-token video at start and runs out of memory
        # on 24 GB cards. No pixel cap here: Muse's image processor ignores size.longest_edge and caps at
        # max_image_tokens (4,096 in the checkpoint; an 8-MP image is scaled down to it).
        "--limit-mm-per-prompt", json.dumps({"image": 42, "video": videos}, separators=(",", ":")),
        "--mm-processor-cache-gb", "0",
        *video_mm_args,
        "--enable-prompt-tokens-details",
        *tool_args,
        *reasoning_args,
        "--default-chat-template-kwargs", json.dumps({"reasoning_effort": MUSE_REASONING_EFFORT}, separators=(",", ":")),
        "--shutdown-timeout", "60",
    ]
    if spec == "dflash2":
        # vLLM's SpeculativeConfig expects method="dflash" for both DFlash and DFlash2 drafters.
        spec_cfg: dict[str, Any] = {
            "method": "dflash",
            "model": drafter,
            "num_speculative_tokens": spec_k,
        }
        # Unset, the drafter inherits the target's FP8 KV; on RTX 30-series cards that leaves only FlashInfer, whose
        # non-causal path has no full CUDA graph, so the drafter gets partial ones. bf16 is what the Qwen4 lane serves.
        if draft_kv:
            spec_cfg["kv_cache_dtype"] = "auto"
        args += ["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))]
    if eager == "1":
        args.append("--enforce-eager")
    else:
        args += [
            "--compilation-config",
            '{"cudagraph_capture_sizes":[' + ",".join(map(str, capture)) + "]}",
        ]
    if lpt is not None and int(lpt) > 0:
        args += ["--long-prefill-token-threshold", lpt]
    args += ["--host", host, "--port", port]
    import muse_rows as M

    how = ("the swarm pin, measured on these cards with 32 sessions" if swarm_pin and swarm_tested(p) and not more_graphs else
           "calculated, nothing was read on these cards" if p["id"] not in M.READ or swarm_pin or more_graphs else
           "read under load on these cards with these speed switches" if V.PINS.get(p["id"]) else
           "a start value: read under load on these cards with the pack before" if p["id"] in M.LOADED_PINS else
           "from the memory read on these cards with the pack before")
    pool = " (KV_BYTES)" if own_pool else " (less than the profile's, for these cards' memory)" if derived else f" ({how})"
    notes.append(
        f"note: {p['id']} is " + ("tested on RTX 3090; " if p["status"] == "tested" else "untested (engine_truth_pending: true); ") +
        f"FP8 KV {kv_bytes} B per card{pool}, host-RAM embed_tokens, 524 MiB 8-MP image floor, {video_note}, "
        + (f"BF16 DFlash2 K={spec_k} ({drafter})" if spec == "dflash2" else "spec decode off")
    )
    try:
        revision = (_extra_speculative_config(extra) or {}).get("revision")
    except ConfigRefusal:
        revision = None  # not a JSON object: _merge_speculative_config refuses it
    repo_id = srv.get("drafter") or L.get("drafter") or ""
    plan = Plan(
        "muse-glimmer",
        checkpoint,
        p,
        ckpt,
        env,
        args,
        extra,
        repo,
        venv,
        tree,
        cache_root,
        R.label_text(reg, p),
        p2p_mode,
        notes=notes,
        files=_muse_drafter_files(drafter, repo_id, environ_in, cwd, str(revision or "main")) if spec == "dflash2" else [],
    )
    plan.caller_env = environ_in
    return plan

# --------------------------------------------------------------------------------------------
# Host phase: checks, toolchain, topology, then exec
# --------------------------------------------------------------------------------------------
def _say(msg: str) -> None:
    print(msg, flush=True)


def _venv_python(venv: str, code: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([f"{venv}/bin/python", "-c", code, *args], capture_output=True, text=True)


def _verify_products(tree: str) -> None:
    sums = f"{tree}/.build-products.sha256"
    if not os.path.isfile(f"{tree}/.build-products") or not (os.path.isfile(sums) and os.path.getsize(sums) > 0):
        raise LaunchError(f"TREE={tree} has no verified build products (release/install-env.sh)", 1)
    try:
        NB.verify_hashes(Path(tree), Path(sums))
    except (OSError, ValueError) as error:
        raise LaunchError(f"TREE={tree}: build products changed since release/install-env.sh verified them", 1) from error


def _installed_engine(tree: str, venv: str, env: dict[str, str] | None = None) -> dict:
    """Use the serving interpreter and environment, without the -c current-directory import entry. The server starts
    as the VENV/bin/vllm script, so its directory comes first on the import path unless PYTHONSAFEPATH is set: the
    query puts it there too (nothing is imported from it)."""
    code = (
        "import csv,json,os,runpy,sys\n"
        "from pathlib import Path\n"
        "ns=runpy.run_path(sys.argv[1])\n"
        "if os.path.isfile(sys.argv[4]) and not os.environ.get('PYTHONSAFEPATH'):\n"
        "    sys.path.insert(0,os.path.dirname(os.path.realpath(sys.argv[4])))\n"
        "try:\n"
        "    result=ns['installed_engine'](Path(sys.argv[2]),Path(sys.argv[3]))\n"
        "except ns['BuildError'] as error:\n"
        "    result={'error':str(error),'remedy':error.remedy}\n"
        "except (OSError,ValueError,TypeError,AttributeError,csv.Error) as error:\n"
        "    result={'kind':'unknown','gap':'installed metadata is unreadable: '+str(error)}\n"
        "print(json.dumps(result))\n"
    )
    try:
        cp = subprocess.run(
            [f"{venv}/bin/python", "-P", "-c", code, str(Path(NB.__file__).resolve()), tree, venv, f"{venv}/bin/vllm"],
            env=env, capture_output=True, text=True, timeout=30,
        )
        result = json.loads(cp.stdout) if cp.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        result = None
    if not isinstance(result, dict):
        return {"kind": "unknown", "gap": "installed engine metadata could not be read"}
    if "error" in result:
        remedy = result.get("remedy")
        raise NB.BuildError(str(result["error"]), remedy if isinstance(remedy, str) and remedy else "run ./setup.sh")
    return result


_FLASHINFER_STATE_GAPS = {
    "pristine": "the FlashInfer patch (VENV has the unpatched FlashInfer release files)",
    None: "the FlashInfer patch (VENV's FlashInfer files match no authenticated patch state)",
}


def _verify_native(tree: str, venv: str, env: dict[str, str] | None = None) -> dict:
    """Check installed provenance for every family; Python-only updates still pass.

    Returns what the serving interpreter will import (empty under MERLIN_SKIP_NATIVE_CHECK=1)."""
    if os.environ.get("MERLIN_SKIP_NATIVE_CHECK") == "1":
        _say("merlin: warning: MERLIN_SKIP_NATIVE_CHECK=1 skips native source and FlashInfer checks; "
             "native modules were not checked against a build record; "
             "stale native code may fail or serve incorrectly; run ./setup.sh to record build provenance")
        return {}
    try:
        imported = _installed_engine(tree, venv, env)
        wheel = imported.get("kind") == "wheel"
        gaps = NB.verify_native(Path(tree), imported.get("native") if wheel else None, imported.get("kind"))
        if imported.get("kind") == "source":
            _check_source_modules(tree, imported, gaps)
        if imported.get("kind") not in ("source", "wheel"):
            gap = f"imported engine metadata unavailable ({imported.get('gap', 'unknown metadata')})"
            if not any("native modules were not checked against a build record" in item for item in gaps):
                gap = "native modules were not checked against a build record for the imported engine; " + gap
            gaps.append(gap)
        sums = Path(tree) / ".build-flashinfer.sha256"
        if not sums.is_file():
            if (Path(tree) / ".build-native").is_file():
                raise NB.BuildError("installed FlashInfer patch record is missing")
            if not wheel:
                gaps.append("FlashInfer patch identity (no FlashInfer patch record)")
            elif imported.get("flashinfer_unverified"):
                gaps.append(_unverified_flashinfer(imported["flashinfer_unverified"]))
            elif not imported.get("flashinfer"):
                gaps.append("the FlashInfer patch (FlashInfer is not importable from VENV)")
            else:
                # A pip-only venv has no patch record: compare its FlashInfer files with the authenticated table.
                state = NB.flashinfer_state(Path(imported["flashinfer"]))
                if state not in ("v1", "v2"):
                    gaps.append(_FLASHINFER_STATE_GAPS.get(state, _FLASHINFER_STATE_GAPS[None]))
        else:
            cp = _venv_python(venv, 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
            if cp.returncode or not cp.stdout.strip():
                raise NB.BuildError(f"cannot read VENV={venv} purelib: {cp.stderr.strip()}")
            purelib = Path(cp.stdout.strip())
            NB.verify_flashinfer(purelib, sums)
            gap = _served_flashinfer_gap(imported, purelib, sums)
            if gap:
                gaps.append(gap)
        serving_env = os.environ if env is None else env
        external = _external_rust_frontend(serving_env)
        if external is not None:
            gap = _external_rust_frontend_gap(external, serving_env, venv, _trusted_frontend_hashes(tree, imported))
            if gap:
                gaps.append(gap)
        if gaps:
            _say("merlin: warning: could not verify: " + "; ".join(gaps)
                 + "; run ./setup.sh to record build provenance")
        return imported
    except (OSError, ValueError) as error:
        remedy = getattr(error, "remedy", "run ./setup.sh")
        raise LaunchError(
            f"TREE={tree}: {error}; {remedy}. "
            "For an intentionally unverified install (native edits, build leftovers, copied trees or Git access "
            "restrictions), MERLIN_SKIP_NATIVE_CHECK=1 skips native source and FlashInfer checks "
            "(stale native code may fail or serve incorrectly).", 1) from error


def _unverified_flashinfer(reason: str) -> str:
    return f"which FlashInfer the engine will import ({reason})"


def _served_flashinfer_gap(imported: dict, purelib: Path, sums: Path) -> str | None:
    """The patch record describes VENV's FlashInfer. When the serving interpreter imports another copy (for example
    one earlier on PYTHONPATH or beside bin/vllm), check the recorded targets at that copy; name it if they do not
    match, and name what it would import when that is not one package directory (a module, an archive)."""
    if imported.get("flashinfer_unverified"):
        return _unverified_flashinfer(imported["flashinfer_unverified"])
    served = imported.get("flashinfer")
    if not served:
        return None  # nothing found by the serving query (or no query result): VENV's copy was verified above
    package = Path(served)
    if package.resolve() == (purelib / "flashinfer").resolve():
        return None
    try:
        if package.name != "flashinfer":
            raise NB.BuildError(f"{package} is not a flashinfer package directory")
        NB.verify_flashinfer(package.parent, sums)
    except (OSError, ValueError):
        return (f"the FlashInfer patch (the serving interpreter imports FlashInfer from {package}, not VENV's "
                "recorded copy, and its files do not match .build-flashinfer.sha256)")
    return None


def _external_rust_frontend(env) -> str | None:
    """The Rust frontend executable the serving environment selects instead of the packaged one, or None. Mirrors
    the engine's resolution (VLLM_USE_RUST_FRONTEND, VLLM_RUST_FRONTEND_PATH) without importing it."""
    try:
        enabled = bool(int(env.get("VLLM_USE_RUST_FRONTEND", "0")))
    except ValueError:
        return None  # the engine rejects the value itself
    raw = env.get("VLLM_RUST_FRONTEND_PATH", "auto")
    if not enabled or not raw or raw.lower() in ("auto", "1", "true"):
        return None  # off, or the packaged frontend (checked with the engine's native products)
    return raw


def _trusted_frontend_hashes(tree: str, imported: dict) -> set[str]:
    """sha256 values of Rust frontends already verified: the installed wheel's RECORD entry, and the product record's
    entry (the host phase verifies every product hash before this check)."""
    trusted = set()
    if imported.get("kind") == "wheel" and isinstance(imported.get("frontend_sha256"), str):
        trusted.add(imported["frontend_sha256"].lower())
    sums = Path(tree) / ".build-products.sha256"
    if sums.is_file():
        frontend = NB._wheel_helper()["FRONTEND"]
        for line in sums.read_text(encoding="utf-8").splitlines():
            fields = line.split(None, 1)
            if len(fields) == 2 and fields[1].lstrip("*").strip() == frontend:
                trusted.add(fields[0].lower())
    return trusted


def _serving_path(cuda_home: str, venv: str, path: str) -> str:
    """The PATH the engine is started with: the CUDA tools, then the venv's bin, then the caller's PATH."""
    return f"{cuda_home}/bin:{venv}/bin:" + path


def _final_path(env, venv: str) -> str:
    """The PATH _toolchain will give the engine (it runs later in the host phase), from the environment as it is now."""
    cuda_home = env.get("CUDA_HOME")
    if not cuda_home:
        cp = _venv_python(venv, 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
        lines = cp.stdout.strip().splitlines() if cp.returncode == 0 else []
        if not lines:
            return f"{venv}/bin:" + env.get("PATH", "")  # _toolchain refuses the start without a purelib
        cuda_home = lines[-1] + "/nvidia/cu13"
    return _serving_path(cuda_home, venv, env.get("PATH", ""))


def _external_rust_frontend_gap(raw: str, env, venv: str, trusted: set[str]) -> str | None:
    """Check the selected external frontend against verified hashes; name it in the warning if none matches."""
    if os.sep in raw or (os.altsep and os.altsep in raw):
        candidates = [Path(raw)]
    else:  # the engine starts it as a command: a bare name is looked up on the PATH the engine will have
        candidates = [Path(d or ".") / raw for d in _final_path(env, venv).split(":")]
    found = next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
    label = f"the Rust frontend {raw} selected by VLLM_RUST_FRONTEND_PATH"
    if found is None:
        return f"{label} (no executable file found there)"
    try:
        digest = hashlib.sha256(found.read_bytes()).hexdigest()
    except OSError as error:
        return f"{label} ({found} is unreadable: {error})"
    if digest in trusted:
        return None
    return (f"{label} ({found.resolve()}: not the packaged {NB._wheel_helper()['FRONTEND']}, and no verified product "
            "hash records it)")


_BUILD_RECORDS = (".build-products.sha256", ".build-products", ".build-native", ".build-source")


def _check_source_modules(tree: str, imported: dict, gaps: list[str]) -> None:
    """For an engine imported from TREE: each required extension the serving interpreter resolves must be a file the
    product record hashes, and the Rust frontend must be hashed too, or named as unverified."""
    modules = imported.get("modules")
    sums = Path(tree) / ".build-products.sha256"
    recorded: set[str] = set()
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            fields = line.split(None, 1)
            if len(fields) == 2:
                recorded.add(fields[1].lstrip("*").strip())
        for module, path in (modules or {}).items():
            if path is not None and path not in recorded:
                stem = module.rsplit(".", 1)[-1]
                hashed = sorted(p for p in recorded if p.rsplit("/", 1)[-1].split(".", 1)[0] == stem)
                raise NB.BuildError(
                    f"{module}: the serving interpreter would import {path}, which .build-products.sha256 does not "
                    f"hash (it hashes {', '.join(hashed) or 'no file for this module'})")
    frontend = NB._wheel_helper()["FRONTEND"]
    if (Path(tree) / frontend).is_file() and frontend not in recorded:
        gaps.append(f"the Rust frontend {frontend} (no product hash records it)")


def _flash_next_engine_source(plan: Plan) -> None:
    """Flash-Next puts its checkout first on PYTHONPATH unless TREE is given. A record-less checkout in which none of
    the compiled engine modules resolves is only the launcher: serve the engine installed in VENV instead (as every
    other family does), so the same checkout and venv give the same result. With no engine in VENV either, the
    checkout stays and _refuse_unbuilt_tree names the cause."""
    if plan.family != "flash-next" or plan.caller_env.get("TREE") or plan.env.get("PYTHONPATH") is None:
        return
    tree = plan.tree or plan.repo.as_posix()
    if any((Path(tree) / name).exists() for name in _BUILD_RECORDS):
        return
    try:
        probe = _installed_engine(tree, plan.venv, plan.env)
    except (OSError, ValueError):
        return  # _verify_native reports it
    modules = probe.get("modules")
    if probe.get("kind") != "source" or not modules or any(path is not None for path in modules.values()):
        return
    installed = {k: v for k, v in plan.env.items() if k != "PYTHONPATH"}
    try:
        found = _installed_engine(tree, plan.venv, installed)
    except (OSError, ValueError):
        found = {"kind": "wheel"}  # an installed engine whose metadata refuses: _verify_native reports it
    if found.get("kind") == "source" or found.get("gap") in (
        "no installed engine import location", "installed engine metadata could not be read",
    ):
        return
    plan.env.pop("PYTHONPATH")
    plan.tree = None


def _refuse_unbuilt_tree(tree: str, repo: Path, imported: dict) -> None:
    """Flash-Next imports the engine from TREE. A record-less TREE in which none of the required compiled extensions
    resolves (in the serving interpreter, any extension suffix) was never built, and vLLM would otherwise fail later
    without naming the cause."""
    modules = imported.get("modules")
    if imported.get("kind") != "source" or not modules:
        return
    if any((Path(tree) / name).exists() for name in _BUILD_RECORDS):
        return  # recorded installs are judged by their records
    if any(path is not None for path in modules.values()):
        return
    msg = (f"TREE={tree} is not a built tree: none of the compiled engine modules ({', '.join(modules)}) can be "
           "imported from it, and it has no build records; run ./setup.sh (release/install-env.sh builds them or "
           "installs the release wheel)")
    if os.path.exists(f"{repo.as_posix()}/vllm-v2.5"):
        msg += (f"\n       ({repo.as_posix()}/vllm-v2.5 is an older build of the v2.5.1 source and is not used; "
                "see release/install-env.sh)")
    raise LaunchError(msg, 1)


def _check_shadow(tree: str) -> None:
    pwd_vllm = os.path.join(os.getcwd(), "vllm")
    if not os.path.isdir(pwd_vllm):
        return
    real = os.path.realpath(pwd_vllm)
    if real == os.path.realpath(os.path.join(tree, "vllm")):
        return
    if real == os.path.realpath(tree) and not os.path.exists(os.path.join(tree, "__init__.py")):
        return
    raise LaunchError(
        f"refusing to start: {pwd_vllm} would shadow {tree}/vllm.\n"
        "  The registry-inspection child puts the current directory before PYTHONPATH on sys.path, so that copy\n"
        "  would be imported instead of the built tree. Start the server from a directory without a vllm/ beside it,\n"
        "  or pass TREE=<that checkout> if it really is the built tree.", 1)


def nvcc_release(cuda_home: str) -> str | None:
    try:
        out = subprocess.run([f"{cuda_home}/bin/nvcc", "--version"], capture_output=True, text=True).stdout
    except OSError:
        return None
    m = re.search(r"release (\d+\.\d+),", out)
    return m.group(1) if m else None


def check_inherited_cuda_home(cuda_home: str) -> None:
    """A CUDA_HOME from the caller's shell replaces the venv's locked CUDA 13.0 toolkit; JIT kernels built with
    another major version do not load against torch's CUDA 13 build."""
    rel = nvcc_release(cuda_home)
    if rel is None:
        _say(f"merlin: warning: CUDA_HOME={cuda_home} (from the environment) has no working nvcc; "
             "unset CUDA_HOME to use the venv's locked toolkit")
    elif rel.split(".")[0] != "13":
        raise LaunchError(
            f"CUDA_HOME={cuda_home} (from the environment) is CUDA {rel}; this engine needs a CUDA 13 toolkit. "
            "Unset CUDA_HOME to use the venv's locked toolkit.", 1)


def _toolchain(plan: Plan, full: bool) -> None:
    """CUDA_HOME default = the venv's locked CUDA 13.0 toolkit (release/install-0.35.md); ``full`` adds the
    first-serve checks of the Flash-Next recipe (CC or cc, CXX or c++, ninja, Python.h, nvcc, libcudart, nvcc-vs-driver).
    The venv's bin follows the CUDA tools on PATH: the lock installs Ninja there."""
    env, venv = plan.env, plan.venv
    if not env.get("CUDA_HOME"):
        cp = _venv_python(venv, 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
        if cp.returncode != 0:
            raise LaunchError(f"VENV={venv}: cannot read the venv's purelib for the CUDA_HOME default ({cp.stderr.strip()})", 1)
        env["CUDA_HOME"] = cp.stdout.strip().splitlines()[-1] + "/nvidia/cu13"
    else:
        check_inherited_cuda_home(env["CUDA_HOME"])
    cuda_home = env["CUDA_HOME"]
    env["PATH"] = _serving_path(cuda_home, venv, env.get("PATH", ""))
    if not full:
        return
    import shutil

    for t in (env.get("CC") or "cc", env.get("CXX") or "c++", "ninja"):
        if shutil.which(t, path=env["PATH"]) is None:
            raise LaunchError(f"first serve needs {t} (Debian/Ubuntu: apt install gcc g++ ninja-build)", 1)
    cp = _venv_python(
        venv,
        'import os,sys,sysconfig; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()["include"],"Python.h")) else 1)',
    )
    if cp.returncode != 0:
        raise LaunchError(
            "first serve needs the Python 3.13 headers: Triton compiles a C module against Python.h (Debian 13, or Ubuntu "
            "with the deadsnakes PPA: apt install python3.13-dev; uv and pyenv Pythons ship Python.h; the venv must come "
            "from that interpreter)", 1)
    nvcc = f"{cuda_home}/bin/nvcc"
    if not os.access(nvcc, os.X_OK):
        raise LaunchError(f"no nvcc at CUDA_HOME={cuda_home} (release/install-env.sh installs the CUDA 13.0 compiler wheels)", 1)
    if not os.path.exists(f"{cuda_home}/lib64/libcudart.so"):
        raise LaunchError(f"{cuda_home}/lib64/libcudart.so missing (release/install-env.sh creates the lib64 links)", 1)
    nv_rel = nvcc_release(cuda_home)
    if not nv_rel:
        raise LaunchError(f"could not read a CUDA release from `{nvcc} --version` (see its error above)", 1)
    min_drv = "13.0" if nv_rel.split(".")[0] == "13" else nv_rel
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, env=env).stdout
    except OSError:
        smi = ""
    dm = re.search(r"CUDA (?:UMD )?Version: *(\d+\.\d+)", smi)
    if not dm:
        _say("note: could not read the driver's CUDA version from nvidia-smi; the nvcc-versus-driver check is skipped")
        return
    drv = dm.group(1)
    if tuple(map(int, drv.split("."))) < tuple(map(int, min_drv.split("."))):
        raise LaunchError(
            f"nvcc at {cuda_home} is CUDA {nv_rel} but the driver supports CUDA {drv}; this toolkit requires CUDA {min_drv} or later.\n"
            "  Upgrade the driver or set CUDA_HOME to a compatible toolkit (see release/install-0.35.md).", 1)


_TOPO_VAL = r"([A-Za-z0-9_@%+=:,./-]+|'[^']*'(\"'\"'[^']*')*)"
_TOPO_LINES = [
    r"# topo_select v1 status=(ok|legacy) reason=[A-Za-z0-9_.-]+",
    rf"export CUDA_VISIBLE_DEVICES={_TOPO_VAL}",
    rf"export CUDA_DEVICE_ORDER={_TOPO_VAL}",
    rf"export VLLM_SKIP_P2P_CHECK={_TOPO_VAL}",
    rf"(export NCCL_P2P_LEVEL={_TOPO_VAL}|unset NCCL_P2P_LEVEL)",
    rf"(export NCCL_PROTO={_TOPO_VAL}|unset NCCL_PROTO)",
    r"export TOPO_LAUNCH_PREFIX=('numactl --physcpubind=[0-9,-]+ --preferred=[0-9]+ --'|'')",
    rf"export TOPO_DECISION_JSON={_TOPO_VAL}",
]


def _topo_env_file(path: str) -> list[str] | None:
    """The selector's env file must be exactly its 8-line format; anything else means 'do not source it'."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().split("\n")
    except OSError:
        return None
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != len(_TOPO_LINES):
        return None
    for ln, pat in zip(lines, _TOPO_LINES):
        if not re.fullmatch(pat, ln):
            return None
    return lines


def _apply_topo_lines(env: dict[str, str], lines: list[str]) -> str:
    prefix = ""
    for ln in lines[1:]:
        if ln.startswith("unset "):
            env.pop(ln[6:], None)
            continue
        name, val = ln[7:].split("=", 1)
        val = shlex.split(val)[0] if val.startswith("'") else val
        env[name] = val
        if name == "TOPO_LAUNCH_PREFIX":
            prefix = val
    return prefix


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError, AttributeError):
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            pass


def _load_topo_order():
    """``topo_order`` (and through it the preflight parser), loaded only when generic AUTO_TOPO runs:
    the launcher also runs from trees without topo_order.py / preflight.py."""
    # (GitHub PR #20)
    import topo_order

    return topo_order


def _topology(plan: Plan) -> None:
    """The AUTO_TOPO selector integration (models/flash-next/README.md)."""
    t = plan.topo
    env = plan.env
    plan.prefix = []
    if not t.get("on"):
        return
    if t.get("mode") == "multi":  # (GitHub PR #20)
        raw_gpus = (env.get("CUDA_VISIBLE_DEVICES") or "").strip()
        try:
            TO = _load_topo_order()
        except ImportError:
            ordered, info = raw_gpus, {"reordered": False, "reason": "topo_order_unavailable"}
        else:
            ordered, info = TO.detect_gpu_order(
                raw_gpus,
                tp=int(t["tp"]),
                pp=int(t["pp"]),
                dcp=int(t.get("dcp", 1)),
                heavy_pp_stage=t.get("heavy_pp_stage"),
            )
        reason = info.get("reason", "")
        if reason not in ("reordered", "kept_input", "trivial_or_duplicate"):
            if t.get("strict"):
                _say(f"topo: multi-GPU ordering unavailable ({reason}); AUTO_TOPO=strict refuses to guess")
                raise LaunchError("", 1)
            _say(f"topo: note: multi-GPU ordering unavailable ({reason}); keeping CUDA_VISIBLE_DEVICES={raw_gpus}")
            return
        env["CUDA_VISIBLE_DEVICES"] = ordered
        env["TOPO_DECISION_JSON"] = json.dumps(
            {"mode": "multi", "input": raw_gpus, "ordered": ordered, **info}, sort_keys=True
        )
        verb = "reordered CUDA_VISIBLE_DEVICES " + raw_gpus + " ->" if info.get("reordered") else "kept CUDA_VISIBLE_DEVICES="
        _say(f"topo: {verb} {ordered} (TP={t['tp']} PP={t['pp']} DCP={t.get('dcp', 1)})")
        return
    snapshot: dict[str, str | None] = {}
    for v in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "VLLM_SKIP_P2P_CHECK", "NCCL_P2P_LEVEL", "NCCL_PROTO", "PLE_HOME"):
        # An inherited NCCL setting is not a caller choice the selector honours
        caller = None if v in P2P_COMM_VARS else plan.caller_env.get(v)
        snapshot[v] = caller
        if caller is not None:
            env[f"TOPO_CALLER_SET_{v}"], env[f"TOPO_CALLER_{v}"] = "1", caller
        else:
            env[f"TOPO_CALLER_SET_{v}"] = "0"
    env["TOPO_LAUNCH_PREFIX"] = ""
    env["TOPO_DECISION_JSON"] = ""
    timeout = 20
    raw = env.get("TOPO_TIMEOUT", "")
    if raw != "":
        if re.fullmatch(r"[1-9][0-9]{0,2}", raw):
            if int(raw) <= 600:
                timeout = int(raw)
            else:
                _say(f"topo: note: TOPO_TIMEOUT={raw} is above 600 s; using 20")
        else:
            _say(f"topo: note: TOPO_TIMEOUT='{raw}' is not a whole number of seconds from 1 to 600; using 20")

    def legacy(fallback: bool) -> None:
        if fallback:
            cvd = snapshot["CUDA_VISIBLE_DEVICES"]
            if cvd is None or cvd.strip() == "":
                env.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                env["CUDA_VISIBLE_DEVICES"] = cvd
            env["TOPO_LAUNCH_PREFIX"] = ""
            env["TOPO_DECISION_JSON"] = ""
            plan.prefix = []
        t["platform_env"](env)

    def unavailable(why: str) -> None:
        if t["strict"]:
            _say(f"topo: {why}; AUTO_TOPO=strict refuses to start without a selector decision (AUTO_TOPO=1 falls back to the legacy settings)")
            raise LaunchError("", 1)
        _say(f"topo: {why}, using legacy settings")
        legacy(True)

    # the platform block ran in build() with the caller's CUDA_VISIBLE_DEVICES; the selector decides from the snapshot
    try:
        # like mktemp(1): honour TMPDIR when set; unset or empty uses the system temp directory
        fd, tmp = tempfile.mkstemp(dir=os.environ.get("TMPDIR") or None)
        os.close(fd)
    except OSError:
        unavailable("could not create a temporary file for the selector")
        return
    try:
        sel_env = dict(env)
        sel_env["TOPO_TIMEOUT"] = str(timeout)
        for v, val in snapshot.items():  # the selector sees the caller's values, not our defaults
            if val is None:
                sel_env.pop(v, None)
            else:
                sel_env[v] = val
        cmd = [f"{plan.venv}/bin/python", f"{t['here']}/topo_select.py", "--env-out", tmp, "--json-dir", f"{plan.cache_root}/topology"]
        rc = 0
        try:
            # its own process group, so the watchdog ends the selector AND anything it spawned (as `timeout` does)
            proc = subprocess.Popen(cmd, env=sel_env, start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout + 5)
            except subprocess.TimeoutExpired:
                _signal_group(proc, 15)
                try:
                    proc.wait(timeout=5)
                    rc = 124
                except subprocess.TimeoutExpired:
                    _signal_group(proc, 9)
                    proc.wait()
                    rc = 137
        except OSError:
            rc = 127
        if rc == 3:
            raise LaunchError("", 1)  # strict mode refused to guess; the selector already put its reason on stderr
        if rc != 0:
            unavailable(f"selector unavailable (rc={rc})")
            return
        lines = _topo_env_file(tmp)
        if lines is None:
            unavailable("selector unavailable (rc=0, unusable env file)")
            return
        plan.prefix = shlex.split(_apply_topo_lines(env, lines))
        if plan.prefix and plan.numa:
            _say(f"NUMA: the topology selector's {' '.join(plan.prefix[:1])} placement is used; "
                 "engine memory is not interleaved on top of it")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _cgroup_bytes(path: str) -> int | None:
    """A cgroup memory file as an integer; None when missing, ``max``, or a limit so large it means unlimited."""
    v = (_read_text(path) or "").strip()
    n = _small_whole(v)
    if n is None or n >= 1 << 60:
        return None
    return n


# (mount, limit, usage, memory.stat key of the reclaimable page cache) for cgroup v2 and v1; preflight.CGROUP_MEMORY_SETS
_CGROUP_MEMORY_SETS = (
    ("/sys/fs/cgroup", "memory.max", "memory.current", "inactive_file"),
    ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
)


def _cgroup_memory_dirs(mount: str, limit_file: str) -> list[str]:
    """This process's memory cgroup and every level above it under ``mount``, the mount last: the same rule as
    preflight.cgroup_memory_dirs (from /proc/self/cgroup, so a systemd MemoryMax on a unit or scope is seen; just the
    mount when that file is unreadable or names the root or a path that is not a cgroup under the mount)."""
    v2 = mount == "/sys/fs/cgroup"
    rel = None
    for ln in (_read_text("/proc/self/cgroup") or "").splitlines():
        parts = ln.strip().split(":", 2)
        if len(parts) != 3:
            continue
        if (v2 and parts[0] == "0" and parts[1] == "") or (not v2 and "memory" in parts[1].split(",")):
            rel = parts[2]
            break
    segs = [x for x in (rel or "").split("/") if x and x not in (".", "..")]
    dirs = [mount + "/" + "/".join(segs[:i]) for i in range(len(segs), 0, -1)]
    if not dirs or (_read_text(f"{dirs[0]}/{limit_file}") is None and _read_text(f"{dirs[0]}/cgroup.procs") is None):
        return [mount]
    return dirs + [mount]


def _cgroup_stat_bytes(path: str, key: str) -> int | None:
    """One ``key value`` line of a cgroup memory.stat; None when the file or the key is missing."""
    try:
        with open(path, encoding="utf-8") as f:
            m = re.search(rf"(?m)^{re.escape(key)}\s+(\d+)\s*$", f.read())
    except OSError:
        return None
    return int(m.group(1)) if m else None


def _qwen4_bf16_asked(caller_env: dict[str, str]) -> bool:
    """PLE_TABLE=bf16: a Qwen 4 BF16 PLE pack or a Flash-Next BF16 overlay (check_ple_table refuses the knob elsewhere)."""
    return (caller_env.get(PLE_TABLE_ENV) or "").strip().lower() == "bf16"


# The Qwen4-35B-A3B BF16 table (128 shards of 1,250,028 x 128 BF16), for a page-cache
# figure when there is no config.json to size it from
QWEN4_BF16_PLE_GIB = 38.15


def ple_cache_warn_gib(caller_env: dict[str, str], cfg: dict[str, Any] | None) -> float:
    """--ple-store disk: the page cache to warn below (above the resident floor). A BF16 table (PLE_TABLE=bf16) needs its
    whole size to stay warm (38.15 GiB on Qwen4-35B-A3B, 95.37 on Flash-Next); every other table keeps PS.CACHE_WARN_GIB."""
    if not _qwen4_bf16_asked(caller_env):
        return PS.CACHE_WARN_GIB
    return ple_table_gib("bfloat16", cfg) if cfg else QWEN4_BF16_PLE_GIB


def check_ple_store(plan: Plan, ple: str) -> None:
    """``--ple-store disk``: the tables it can read, and a warning (only that) on storage setup would not offer."""
    if plan.env.get("VLLM_E2_PLE_STORE") != "disk":
        return
    # A BF16 table chosen with PLE_TABLE=bf16 (check_ple_table: Qwen 4's pack or a
    # Flash-Next BF16 overlay) is served from disk; a table booted with MERLIN_PLE_TEST_TABLE is not
    if ple in PLE_TEST_TABLES and not (ple == "bfloat16" and _qwen4_bf16_asked(getattr(plan, "caller_env", None) or {})):
        raise ConfigRefusal(f"--ple-store disk serves the FP8, INT6 g32 and BF16 (PLE_TABLE=bf16) tables only, not the {ple} test table: "
                            "use --ple-store ram")
    _say(PS.DISK_WARNING)  # One line whenever the table is on disk
    for text in PS.storage_warnings(plan.ckpt):
        _say(f"WARNING: {text}")


def _host_memory_warnings(workers: int = 4, tier_gib: int = 0, ple_gib: float = FN_PLE_FP8_GIB,
                          cache_gib: float = PS.CACHE_WARN_GIB) -> str | None:
    # Warns on the live memory reading; host_phase refuses on the one reading that
    # cannot recover, a host RAM (MemTotal or the cgroup limit) under the resident floor, with the returned text.
    # merlin serve refuses on the same reading (serve_cli.py). ``workers`` = TP x PP of the layout: the resident floor
    # is the measured four-worker figure plus ~2 GiB per worker above four, plus the KV host tier's arena of
    # ``tier_gib`` per rank when it is on (preflight.ram_floor_gib; the qualified 96 GB is for the tier off), with the
    # FP8 table term swapped for ``ple_gib`` (the checkpoint's table: INT6 g32 is 38.74 GiB; 0 under --ple-store disk).
    tier_kb = max(0, tier_gib) * workers * 1048576
    floor_kb = FN_RAM_FLOOR_KB + max(0, workers - 4) * 2097152 + tier_kb - int(round((FN_PLE_FP8_GIB - ple_gib) * 1048576))
    floor_gib = floor_kb // 1048576
    tier_s = (f" + a KV host tier of {tier_gib} GiB x {workers} ranks = {tier_kb // 1048576} GiB" if tier_kb else "")
    mem_kb: int | None = None
    avail_kb: int | None = None
    refusal: str | None = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    mem_kb = int(ln.split()[1])
                elif ln.startswith("MemAvailable:"):
                    avail_kb = int(ln.split()[1])
    except (OSError, ValueError):
        pass
    # MemAvailable capped by what every cgroup level from this process's own up to the root has left:
    # max - (current - inactive_file), the reclaimable page cache taken out of the usage; MemTotal lowered to the
    # smallest limit on the way. The same rule as preflight.mem_available_mib / host_ram_mib (kept inline: the
    # launcher runs from trees without preflight.py)
    for mount, lim_name, use_name, key in _CGROUP_MEMORY_SETS:
        for d in _cgroup_memory_dirs(mount, lim_name):
            lim, use = _cgroup_bytes(f"{d}/{lim_name}"), _cgroup_bytes(f"{d}/{use_name}")
            if lim is not None:
                lim_kb = lim // 1024
                if mem_kb is None or lim_kb < mem_kb:
                    mem_kb = lim_kb
            if lim is not None and use is not None:
                use = max(0, use - (_cgroup_stat_bytes(f"{d}/memory.stat", key) or 0))
                left_kb = max(0, lim - use) // 1024
                if avail_kb is None or left_kb < avail_kb:
                    avail_kb = left_kb
    # ``cache_gib``: the page cache to keep warm under --ple-store disk (ple_cache_warn_gib: the whole BF16 table for
    # Qwen 4's PLE_TABLE=bf16 pack)
    if ple_gib == 0 and mem_kb is not None and floor_kb <= mem_kb < floor_kb + cache_gib * 1048576:
        _say(f"WARNING: host RAM (MemTotal or the cgroup limit) is {mem_kb // 1048576} GiB: with --ple-store disk that leaves under "
             f"{cache_gib:g} GiB of page cache for the n-gram table above the ~{floor_gib} GiB floor; decode and prefill slow down")
    if mem_kb is not None and ple_gib == 0 and mem_kb < floor_kb:
        # computed: the measured RAM-mode floor less the table; a disk boot was measured on a 152 GiB host, none on a capped one
        _say(f"WARNING: host RAM (MemTotal or the cgroup limit) is {mem_kb // 1048576} GiB (computed resident floor with the "
             f"n-gram table on disk ~{floor_gib} GiB for {workers} workers: ~4.2 GiB pinned embeddings + workers{tier_s}).")
        _say(f"         Below the ~{floor_gib} GiB resident floor the model load is expected to OOM.")
        refusal = (f"host RAM (MemTotal or the cgroup limit) is {mem_kb // 1048576} GiB, below the computed ~{floor_gib} GiB resident "
                   f"floor for {workers} workers{tier_s} with the n-gram table on disk: the model load is expected to be OOM-killed "
                   "during the boot. Raise the memory limit or add RAM"
                   + (", or lower --kv-ram-cache" if tier_kb else "") + ".")
    elif mem_kb is not None and ple_gib != 0 and (mem_kb < FN_RAM_QUALIFIED_KB + tier_kb or mem_kb < floor_kb):
        _say(f"WARNING: host RAM (MemTotal or the cgroup limit) is {mem_kb // 1048576} GiB; the qualified configuration is 96 GB"
             + (f" plus the KV host tier ({tier_kb // 1048576} GiB)" if tier_kb else ""))
        _say(f"         (measured resident floor ~{floor_gib} GiB for {workers} workers: ~{ple_gib:.0f} GiB n-gram table + ~4.2 GiB pinned "
             f"embeddings + workers{tier_s}).")
        if mem_kb < floor_kb:
            _say(f"         Below the ~{floor_gib} GiB resident floor the model load is expected to OOM.")
            refusal = (f"host RAM (MemTotal or the cgroup limit) is {mem_kb // 1048576} GiB, below the ~{floor_gib} GiB resident "
                       f"floor for {workers} workers{tier_s}: the model load would be OOM-killed minutes into the boot "
                       f"(four workers, tier off: 64 GiB was OOM-killed, {FN_RAM_TESTED_MIN_GIB} GiB is the tested minimum). "
                       "Raise the memory limit or add RAM"
                       + (", or lower --kv-ram-cache" if tier_kb else "")
                       + (", serve the FP8 table (--ple fp8, the default), or read this one from NVMe (--ple-store disk)"
                          if ple_gib > FN_PLE_FP8_GIB * 1.5 else "") + ".")  # Flash-Next's BF16 table
    if avail_kb is not None and avail_kb < floor_kb and (mem_kb is None or mem_kb >= floor_kb):
        _say(f"WARNING: host memory available now is {avail_kb // 1048576} GiB (MemAvailable, capped by what the cgroup has left), "
             f"below the ~{floor_gib} GiB resident floor for {workers} workers{tier_s}")
        _say("         (another Merlin server or a large page-cache user?); the model load is expected to OOM.")
    try:
        st = os.statvfs("/dev/shm")
        shm_kb = st.f_bavail * st.f_frsize // 1024  # free, not the mount's total size
    except (OSError, AttributeError):
        shm_kb = None
    if shm_kb is not None and shm_kb < FN_SHM_MIN_KB:
        _say(f"WARNING: /dev/shm is {shm_kb // 1024} MB; the PLE transport needs >= 1 GB (docker run --shm-size=8g, compose shm_size: 8g)")
    return refusal


def banner(plan: Plan) -> None:
    """The resolved values a launch trusts from the environment, printed before anything runs."""
    env = plan.env
    host, port = effective_host_port(plan.args, plan.extra)
    print(
        f"merlin launch: {plan.checkpoint} profile {plan.profile.get('variant_of') or plan.profile['id']} [{plan.status}"
        # The label is the row's; say when extra flags serve another recipe
        + (f"; not this launch: extra {', '.join(plan.off_recipe)} replaced the row's value" if plan.off_recipe else "") + "] "
        f"cards {env.get('CUDA_VISIBLE_DEVICES', '<unset>')} -> http://{host}:{port}; VENV={plan.venv} "
        f"TREE={plan.tree or '(installed engine)'} CACHE_ROOT={plan.cache_root}"
        + (f" SCALES={env['VLLM_QSA_KV_SCALES']}" if env.get("VLLM_QSA_KV_SCALES") else ""),
        file=sys.stderr,
    )


def check_scales_provenance(plan: Plan) -> None:
    """FP8 KV scales against the checkpoint and RoPE they run with. Recipe scales: see ``_check_recipe_scales``.
    Any scales with a ``<stem>.provenance.json`` beside them (tools/qsa_calibrate.py merge writes it): a warning when
    it names another checkpoint's config.json. Every scales file: a warning when the launch serves YaRN and the scales
    were not calibrated under YaRN (YaRN's attention scaling raises post-RoPE K past a native calibration; the
    magnitude is unmeasured)."""
    scales = plan.env.get("VLLM_QSA_KV_SCALES", "")
    if not scales:
        return
    d = Path(plan.ckpt)
    if plan.scales_recipe:
        _check_recipe_scales(plan)
    sp = Path(scales)
    prov_file = sp.with_name(sp.stem + ".provenance.json")
    try:
        prov = json.loads(prov_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prov = None
    if not isinstance(prov, dict):
        prov = None
    cfg = d / "config.json"
    if prov and prov.get("config_sha256") and cfg.is_file() and prov["config_sha256"] != _sha256_file(cfg):
        print(f"WARN scales: {scales} were calibrated on {prov.get('model') or 'another checkpoint'} ({prov_file.name}), "
              f"whose config.json differs from {d}'s; calibrate this checkpoint with tools/qsa_calibrate.py", file=sys.stderr)
    # the recipes' scales are native-RoPE calibrations (262K); others say so only through their provenance file
    rope = prov.get("rope") if prov else "native" if plan.scales_recipe else None
    mml = [plan.extra[i + 1] for i, a in enumerate(plan.extra[:-1]) if a == "--max-model-len"]
    mml += [a.split("=", 1)[1] for a in plan.extra if a.startswith("--max-model-len=")]
    # The checkpoint's own native context (Qwen 4: 1,048,576, no YaRN); 262,144 otherwise
    native = 262144
    try:
        ccfg = json.loads(cfg.read_text(encoding="utf-8")) if cfg.is_file() else {}
        text = ccfg.get("text_config") if isinstance(ccfg.get("text_config"), dict) else ccfg
        rs = text.get("rope_scaling") or {}
        mpe = text.get("max_position_embeddings")
        if isinstance(mpe, int) and mpe > native and not (isinstance(rs, dict) and rs.get("rope_type") == "yarn"):
            native = mpe
    except (OSError, ValueError, AttributeError):
        pass
    yarn = any("yarn" in a for a in plan.extra) or any((_small_whole(x) or 0) > native for x in mml)
    if yarn and rope != "yarn":
        how = "without YaRN" if rope else "with unrecorded RoPE (no provenance file)"
        print(f"WARN scales: this launch serves YaRN but the FP8 KV scales {scales} were calibrated {how}; YaRN raises "
              f"post-RoPE K, so K can clip at FP8. Recalibrate under the same override: tools/qsa_calibrate.py serve "
              f"--max-model-len <N> -- --hf-overrides '<the YaRN override>'", file=sys.stderr)


def _recipe_list(name: str, repo: Path, caller_env: dict[str, str]) -> Path:
    """The checksum list the folder is verified against: the recipe's, or a Qwen 4 BF16 PLE pack's own (PLE_TABLE=bf16)."""
    import setup_cli

    if name in QWEN4_CHECKPOINTS and _qwen4_ple_variant(caller_env) == "bf16":
        return setup_cli.qwen4_bf16_list(name, repo)
    return setup_cli.checksum_list(name, repo)


def _is_overlay(d: Path) -> bool:
    """A PLE overlay folder (INT6 or BF16) is recognised by its own marker (ple_pack.OVERLAY_MARKER), never by a name suffix: only its
    base and pack carry verified markers."""
    import ple_pack

    return (d / ple_pack.OVERLAY_MARKER).is_file()


def _marker_current(name: str, d: Path, repo: Path, caller_env: dict[str, str]) -> bool:
    """True when ``d`` is verified as ``name`` right now, by the check ``merlin serve`` and ``merlin verify`` apply:
    setup_cli.marker_ok (marker model, checksum-list hash, exact file set, every file's size and mtime), or, for an INT6
    overlay, setup_cli.overlay_reason (its base and pack markers and the generated files). Stat only, no shard bytes.
    Any error, a malformed marker included, is 'not current' (fail closed)."""
    import setup_cli

    try:
        if _is_overlay(d):
            return setup_cli.overlay_reason(name, d, repo) is None
        lst = _recipe_list(name, repo, caller_env)
        sums = setup_cli.parse_checksums(lst)[0] if lst.is_file() else {}
        return bool(sums) and setup_cli.marker_ok(d, name, sums, setup_cli.sha256_file(lst))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, setup_cli.SetupError):
        return False  # fail closed: an unreadable or malformed marker or list must never pass


def _verify_once(name: str, d: Path, repo: Path, caller_env: dict[str, str]) -> list[str]:
    """Option C: hash the folder once against the recipe's checksum list (an INT6 overlay: its FP8
    base and its pack, then the overlay's links and generated files), which writes the verified marker so later launches
    only stat. Returns the problems (empty = verified). A read-only folder verifies and warns that the marker cannot be
    written (every launch then rehashes). Files that are missing or whose config.json differs are reported before any
    hashing: a different model is refused in seconds, not after 115 GiB."""
    import ple_pack
    import setup_cli

    def say(line: str) -> None:
        print(f"merlin: {line}", file=sys.stderr, flush=True)

    try:
        if _is_overlay(d):
            m = ple_pack.read_overlay_marker(d)
            if not isinstance(m, dict) or m.get("model") != name:
                return [f"{d} is not the {setup_cli.overlay_label(m)} overlay of {name}"]
            base, pack = Path(str(m.get("base"))), Path(str(m.get("pack")))
            kind = setup_cli.marker_kind(m)
            targets = [(base, setup_cli.checksum_list(name, repo), name),
                       (pack, setup_cli.pack_list(repo, kind), ple_pack.PACKS[kind].marker_model)]
        else:
            targets = [(d, _recipe_list(name, repo, caller_env), name)]
        for folder, lst, model in targets:
            if not lst.is_file():
                return [f"{lst} is missing from this release: {folder} cannot be verified"]
            sums = setup_cli.parse_checksums(lst)[0]
            if not sums:
                return [f"{lst} lists no files: {folder} cannot be verified"]
            missing = sorted(n for n in sums if not (folder / n).is_file())
            if missing:
                return [f"{n}: missing" for n in missing]
            cfg = folder / "config.json"
            if "config.json" in sums and setup_cli.sha256_file(cfg) != sums["config.json"]:
                return ["config.json: sha256 differs (a different model)"]
            total = sum((folder / n).stat().st_size for n in sums)
            say(f"verifying {folder} once against {lst.name}: hashing {len(sums)} files, {total / 2**30:.1f} GiB; this "
                f"happens on the first start of a hand-downloaded folder only, can take minutes, and is cached in "
                f"{VERIFIED_MARKER}")
            try:
                ok, bad = setup_cli.verify_checkpoint(folder, lst, say=say, model=model)
            except setup_cli.MarkerWriteError as e:
                # every file matched; only the marker write failed (disk full, odd mount): verified, so continue
                print(f"WARN scales: {e}; every launch will rehash this folder until the marker can be written",
                      file=sys.stderr)
                continue
            except OSError as e:
                # a read error while hashing means the weights were NOT verified: fail closed
                return [f"{folder}: verification could not complete ({e}); fix the read error or run merlin verify there"]
            if not ok:
                return bad
            if not setup_cli.marker_ok(folder, model, sums, setup_cli.sha256_file(lst)):
                print(f"WARN scales: {folder} is read-only: it verified, but {VERIFIED_MARKER} cannot be written there, so every "
                      "launch rehashes it (copy it to a writable folder, or run merlin verify there)", file=sys.stderr)
        if _is_overlay(d):
            probs = ple_pack.overlay_problems(d, setup_cli.overlay_sources(name, targets[0][0], targets[1][0], repo, kind))
            if probs:
                return [f"{setup_cli.overlay_label(m)} overlay {d} is stale: {'; '.join(probs[:3])}"]
        return []
    except (ValueError, setup_cli.SetupError) as e:
        return [f"verification could not run: {e}"]
    except OSError as e:  # reading the list or the folder failed: nothing was verified, so fail closed
        return [f"verification could not run: could not read {d} ({e})"]


def _plain_bf16_qwen4_base(name: str, d: Path) -> bool:
    """``d`` is a stock BF16 Qwen4-35B-A3B folder under one of the two Qwen4-35B-A3B recipes (vanilla
    ``qwen4-35b-a3b``, or the Huihui clone ``qwen4-35b-a3b-abliterated``): config.json is the official Qwen 4 MoE with that
    model's shapes (is_qwen4_35b_a3b) and declares no quantisation (a pack's weights are quantised). The two official configs
    are byte for byte the same, so the config cannot say which model this is: the RECIPE the user selected (``name``) does,
    and the table is that recipe's registry ``scales`` path (the two files are byte-identical)."""
    if name not in (QWEN4_35B_A3B_RECIPE, QWEN4_ABLITERATED):
        return False
    cfg = _read_config(str(d))
    if not is_qwen4_35b_a3b(cfg):
        return False
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    return not (cfg.get("quantization_config") or text.get("quantization_config"))


def _check_recipe_scales(plan: Plan) -> None:
    """Recipe FP8 KV scales only on the checkpoint they were calibrated on. The folder must be VERIFIED as
    the recipe's checkpoint: a current marker (``./setup.sh`` or ``merlin pull`` writes it; ``_marker_current``). The
    recipe's own scales file in the folder no longer stands in for that: it identifies the sidecar, not the weights next
    to it. When the folder claims to be the recipe's checkpoint (it holds the recipe's scales file, its config.json
    matches, or it is an INT6 overlay) and the marker is missing or stale, the launcher verifies it itself, once
    (``_verify_once``: a progress line, then the marker is written), and refuses only when a file really differs.
    A folder whose config.json matches no revision of the recipe and holds none of its files is refused as uncalibrated
    without hashing. SCALES= (the recipe's own file included, as an explicit choice) or a qsa_kv_scales.json next to
    the weights bypasses all of it (``scales_recipe`` is then None)."""
    name = plan.scales_recipe
    d = Path(plan.ckpt)
    scales = plan.env.get("VLLM_QSA_KV_SCALES", "")
    lst = _sha_list(plan.repo, name)
    fix = (f"calibrate this checkpoint with tools/qsa_calibrate.py and pass SCALES=<file> (or put it next to the weights "
           f"as {CKPT_SCALES})")
    if not lst:
        print(f"WARN scales: no checkpoint.sha256 for {name}; FP8 KV scales {scales} are not checked against {d}", file=sys.stderr)
        return
    if _marker_current(name, d, plan.repo, plan.caller_env):
        return
    own = {h for f, h in lst.items() if f.endswith(".json") and "scales" in f}
    sidecar = any(f.is_file() and _sha256_file(f) in own for f in d.glob("*scales*.json"))
    cfg = d / "config.json"
    cfg_matches = cfg.is_file() and lst.get("config.json") == _sha256_file(cfg)
    if sidecar or cfg_matches or _is_overlay(d):
        bad = _verify_once(name, d, plan.repo, plan.caller_env)
        if not bad:
            return
        # A matching config.json or scales file does not identify the weights;
        # refuse rather than serve another checkpoint's calibration unannounced
        raise LaunchError(
            f"unverified: {d} claims to be {name} but its weights are not verified as {name}: "
            f"{'; '.join(bad[:4])}{f'; ... {len(bad)} in all' if len(bad) > 4 else ''}. Neither the scales file nor "
            f"config.json alone tells {name} from its siblings, and the FP8 KV scales {scales} were calibrated on {name}. "
            f"If this is {name}, run merlin pull / ./setup.sh to repair it, or accept the recipe's scales explicitly "
            f"with SCALES={scales}; for a fine-tune, {fix}.", 1)
    if _plain_bf16_qwen4_base(name, d):
        # The stock Hugging Face BF16 Qwen4-35B-A3B has no pack, marker or sidecar to verify; refusing it left no
        # FP8-KV way to serve it without a hand-copied sidecar. FP8 KV stays on, on the in-tree table of the SELECTED recipe
        # (``scales`` is that recipe's registry path: qwen4-35b-a3b's, or qwen4-35b-a3b-abliterated's).
        # The two files are byte-identical (sha256 73fa53f813ee): the table the Merlin packs ship, calibrated on vanilla
        # Qwen4-35B-A3B (same architecture, shapes and activations up to weight quantisation). The launcher says so. It
        # never drops to BF16 KV.
        print(f"WARN scales: {d} is the plain Hugging Face BF16 {name} (official Qwen 4 config, no quantization_config, "
              f"no {CKPT_SCALES} beside the weights): serving FP8 KV on the shipped table {scales}, which ships with the Merlin "
              f"{name} pack and was calibrated on vanilla Qwen4-35B-A3B. Fine-tune users: run tools/qsa_calibrate.py to make your own scales, then {fix}",
              file=sys.stderr)
        return
    raise ConfigRefusal(
        f"uncalibrated: {d} is not a {name} checkpoint (its config.json differs from "
        f"{CHECKPOINTS[name][1]}/checkpoint.sha256), so the FP8 KV scales {scales}, calibrated on {name}, do not "
        f"apply to it. {fix[0].upper() + fix[1:]}.")


PLE_NONE = "none"  # check_ple_table: a checkpoint without PLE layers has no table
# A Qwen 4 pack ships its PLE n-gram table as FP8 (the default) or BF16 (the
# opt-in, the Hy4 Engram pattern): PLE_TABLE=bf16 names the BF16 one, and the checkpoint's table must agree. The knob is
# a launcher check; the engine serves the dtype the checkpoint stores.
PLE_TABLE_ENV = "PLE_TABLE"
PLE_TABLE_VARIANTS = {"fp8": "float8_e4m3fn", "bf16": "bfloat16"}


def _qwen4_ple_variant(caller_env: dict[str, str]) -> str:
    """PLE_TABLE (unset or blank = fp8); any other value refuses (rc 2)."""
    raw = (caller_env.get(PLE_TABLE_ENV) or "").strip()
    want = raw.lower() or "fp8"
    if want not in PLE_TABLE_VARIANTS:
        shown = raw if len(raw) <= 40 else f"{raw[:20]}...({len(raw)} characters)"
        raise ConfigRefusal(f"{PLE_TABLE_ENV} must be fp8 (the FP8 PLE pack, the default) or bf16 (the BF16 PLE pack, "
                            f"Qwen 4 and the Flash-Next family), got {shown!r}")
    return want


def check_ple_table(ckpt: str, caller_env: dict[str, str], checkpoint: str | None = None) -> str:
    """The checkpoint's PLE table format: the shipped FP8, the INT6 g32 opt-in table (refused for a ``checkpoint`` name
    in PLE_INT6_UNQUALIFIED), or a test table the caller opted into by name."""
    # the key must sit INSIDE text_config (the engine reads its text config; a top-level copy does nothing)
    cfg = None
    try:
        with open(os.path.join(ckpt, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        # The dtype from the same config object as ple_layer_ids (a text-only config.json
        # carries both at the top level)
        ple = text.get("ple_embedding_dtype")
        if not text.get("ple_layer_ids") and "ple_embedding_dtype" not in text:
            # No PLE layers and no PLE dtype named (a dense Qwen 4, or a
            # Qwen 4 MoE without PLE): there is no table to check
            print("PLE table: none (config.json has no PLE layers)", file=sys.stderr)
            return PLE_NONE
    except (OSError, ValueError, AttributeError):
        ple = None
    # Qwen 4's FP8 (default) / BF16 (PLE_TABLE=bf16) PLE packs
    qwen4_ck = isinstance(cfg, dict) and official_qwen4_kind(cfg) is not None or checkpoint in QWEN4_CHECKPOINTS
    fn_ck = not qwen4_ck and checkpoint in PLE_BF16_MODELS
    asked = bool((caller_env.get(PLE_TABLE_ENV) or "").strip())
    variant = _qwen4_ple_variant(caller_env) if qwen4_ck or (fn_ck and asked) else None
    if variant is None and asked:
        raise ConfigRefusal(f"{PLE_TABLE_ENV} applies to the Qwen 4 checkpoints and to {', '.join(PLE_BF16_MODELS)} only (their "
                            "FP8 / BF16 PLE tables); unset it")
    if fn_ck and ple == "bfloat16" and caller_env.get("MERLIN_PLE_TEST_TABLE") != ple:
        gib = ple_table_gib(ple, cfg)
        if variant == "bf16":
            print(f"PLE table: BF16 ({PLE_TABLE_ENV}=bf16, the opt-in; FP8 is the default), host RAM ~{gib} GiB for the "
                  "table alone", file=sys.stderr)
            return ple
        raise ConfigRefusal(f"{ckpt} carries the BF16 PLE table: serve it with --ple bf16 ({PLE_TABLE_ENV}=bf16; host RAM ~{gib} GiB "
                            f"for the table, against ~{FN_PLE_FP8_GIB} GiB for the FP8 default), or point at the FP8 checkpoint")
    if fn_ck and asked and ple is not None and ple != PLE_TABLE_VARIANTS[variant]:
        want = "BF16" if variant == "bf16" else "FP8"
        raise ConfigRefusal(f"{PLE_TABLE_ENV}={variant} serves the {want} PLE table, but {ckpt} carries {ple} "
                            f"(text_config.ple_embedding_dtype): "
                            + ("point at the BF16 overlay (<checkpoint>-bf16) that setup or merlin pull --ple bf16 builds, or "
                               f"unset {PLE_TABLE_ENV}" if variant == "bf16" else f"unset {PLE_TABLE_ENV}, or point at the FP8 checkpoint"))
    if qwen4_ck and ple in (None, "bfloat16") and (ple == "bfloat16" or _ple_table_dtype(ckpt) == "BF16"):
        gib, fp8_gib = ple_table_gib("bfloat16", cfg), ple_table_gib("float8_e4m3fn", cfg)
        if variant == "bf16":
            print(f"PLE table: BF16 ({PLE_TABLE_ENV}=bf16, the opt-in; FP8 is the default), host RAM ~{gib} GiB for the "
                  "table alone", file=sys.stderr)
            return "bfloat16"
        raise ConfigRefusal(f"{ckpt} carries the BF16 PLE table (the BF16 pack): set {PLE_TABLE_ENV}=bf16 to serve it (host "
                            f"RAM ~{gib} GiB for the table, against ~{fp8_gib} GiB for the FP8 default pack), or point at the "
                            "FP8 pack")
    if ple == "float8_e4m3fn":
        if variant == "bf16":
            raise ConfigRefusal(f"{PLE_TABLE_ENV}=bf16 serves the BF16 PLE pack, but {ckpt} is the FP8 PLE pack "
                                f"(text_config.ple_embedding_dtype): unset {PLE_TABLE_ENV} (fp8 is the default), or point at "
                                "the BF16 pack")
        return ple
    if ple in PLE_OPT_IN_TABLES:
        why = int6_unqualified_reason(checkpoint)
        if why:
            raise ConfigRefusal(why)
        print(f"PLE table: ple_embedding_dtype={ple} (the --ple int6 opt-in, not the FP8 default), host RAM "
              f"~{PLE_OPT_IN_TABLES[ple]} GiB for the table alone", file=sys.stderr)
        return ple
    if ple in PLE_TEST_TABLES and caller_env.get("MERLIN_PLE_TEST_TABLE") == ple:
        print(f"Test table: PLE table ple_embedding_dtype={ple} (MERLIN_PLE_TEST_TABLE); not a shipped format, "
              f"host RAM ~{PLE_TEST_TABLES[ple]} GiB for the table alone", file=sys.stderr)
        return ple
    hint = f" (a {ple} test table boots only with MERLIN_PLE_TEST_TABLE={ple})" if ple in PLE_TEST_TABLES else ""
    where = "ple_embedding_dtype (text-only config.json)" if isinstance(cfg, dict) and "text_config" not in cfg \
        else "text_config.ple_embedding_dtype"
    # make-e1-config.py only names the dtype of a table that is already FP8; it converts nothing
    stored = _ple_table_dtype(ckpt)
    if stored == "F8_E4M3":
        fix = (f"the table's tensors are FP8 already: run models/flash-next/make-e1-config.py {ckpt} to declare it "
               "(it edits config.json only)")
    else:
        what = f"a {stored} PLE table" if stored else "a PLE table that is not declared FP8"
        qwen4 = isinstance(cfg, dict) and (official_qwen4_kind(cfg) is not None or is_unrecognised_qwen4(cfg))
        fix = (f"this checkpoint has {what}; the Flash-Next rows serve the FP8 PLE table only, and setup does not convert "
               "one (models/flash-next/make-e1-config.py edits config.json and does not convert a table)"
               + (f". A Qwen 4 BF16 PLE pack is served with {PLE_TABLE_ENV}=bf16 (see {QWEN4_DOC})" if qwen4 else
                  f". Serving a BF16 PLE table is a known limit of this release (see {QWEN4_DOC})"))
    raise ConfigRefusal(f"config.json lacks {where} = float8_e4m3fn{hint}: {fix}")


def _ple_table_dtype(ckpt: str) -> str | None:
    """The stored dtype (safetensors spelling, e.g. BF16 / F8_E4M3) of the checkpoint's PLE n-gram table, read from
    the JSON header of the shard that holds it; None when no header names one."""
    d = Path(ckpt)
    shards: list[str] = []
    try:
        with open(d / "model.safetensors.index.json", encoding="utf-8") as f:
            wm = json.load(f).get("weight_map") or {}
        shards = sorted({v for k, v in wm.items() if "ple_embedding.ngram_embedding" in k})
    except (OSError, ValueError, AttributeError):
        shards = ["model.safetensors"]
    for shard in shards[:1]:
        try:
            with open(d / shard, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 0 < n <= 100 * 2**20:
                    return None
                head = json.loads(f.read(n))
        except (OSError, ValueError):
            return None
        for k, v in head.items() if isinstance(head, dict) else ():
            if "ple_embedding.ngram_embedding" in k and isinstance(v, dict):
                return v.get("dtype")
    return None


UNLISTED_SHOWN = 8


def _auto_map_names(node: Any, inside: bool = False) -> list[str]:
    """Every string under an ``auto_map`` key, at any depth (a value is a name, or a list of names and nulls)."""
    if isinstance(node, dict):
        return [n for k, v in node.items() for n in _auto_map_names(v, inside or k == "auto_map")]
    if isinstance(node, list):
        return [n for v in node for n in _auto_map_names(v, inside)]
    return [node] if inside and isinstance(node, str) else []


def _checkpoint_files(root: Path) -> tuple[list[str], list[str]]:
    """(every file below ``root`` as a relative path, linked folders followed once; the folders that cannot be listed)."""
    files: list[str] = []
    unread: list[str] = []
    seen: set[str] = set()
    failed = lambda e: unread.append(Path(e.filename).relative_to(root).as_posix())  # noqa: E731
    for top, dirs, names in os.walk(root, onerror=failed, followlinks=True):
        real = os.path.realpath(top)
        if real in seen:  # a link loop, or a second link to the same folder
            dirs.clear()
            continue
        seen.add(real)
        dirs.sort()
        files += [(Path(top) / n).relative_to(root).as_posix() for n in names]
    return sorted(files), unread


def check_remote_code(ckpt: str, pinned: Path) -> None:
    """Super VL loads its config and processor with --trust-remote-code, which runs the checkpoint's Python files:
    every one of them, in any folder and however ``.py`` is capitalised, must match the reviewed hash list, and an
    ``auto_map`` in any top-level JSON file may name only ``<module>.<Class>`` of a listed module. A folder that cannot
    be listed is refused. JSON digests are not compared, so an edited config.json still starts. A file that neither this
    list nor the checkpoint.sha256 beside it names is reported."""
    want: dict[str, str] = {}
    with open(pinned, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                digest, name = ln.split(None, 1)
                want[name.strip()] = digest
    root = Path(ckpt)
    files, unread = _checkpoint_files(root)
    if unread:
        raise ConfigRefusal(
            f"{root / unread[0]} cannot be listed, so its files cannot be checked against {pinned.name}; this checkpoint "
            "runs its code with --trust-remote-code, so make the folder readable before serving")
    for rel in files:
        if rel.lower().endswith(".py") and want.get(rel) != _sha256_file(root / rel):
            raise ConfigRefusal(
                f"{root / rel} does not match the reviewed remote code ({pinned.name}); this checkpoint runs it with "
                "--trust-remote-code, so re-download the checkpoint before serving")
    for name in files:
        if "/" in name or not name.lower().endswith(".json"):
            continue
        try:
            cfg = json.loads((root / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # nothing transformers could read either
        for target in _auto_map_names(cfg):
            # also refuses "<repository>--<module>.<Class>", transformers' form for code fetched from another repository
            module = re.fullmatch(r"(\w+)\.\w+", target)
            if module is None or f"{module[1]}.py" not in want:
                raise ConfigRefusal(
                    f"{root / name}: auto_map {target!r} is not <module>.<Class> of a module in {pinned.name} (it could "
                    "load unreviewed code, or code from another repository); re-download the checkpoint before serving")
    listed = pinned.with_name("checkpoint.sha256")
    if not listed.is_file():
        return
    known = set(want)
    for ln in listed.read_text(encoding="utf-8").splitlines():
        parts = ln.split(None, 1)
        if len(parts) == 2 and not ln.startswith("#"):
            known.add(parts[1].strip().lstrip("*").removeprefix("./"))
    # Not listed on purpose: the model card and its images, the upload's own list, and dot files (.gitattributes, the
    # download cache, setup's verified marker).
    extra = [rel for rel in files
             if rel not in known and rel not in ("README.md", "SHA256SUMS") and not rel.startswith("assets/")
             and not any(part.startswith(".") for part in rel.split("/"))]
    if extra:
        more = f", and {len(extra) - UNLISTED_SHOWN} more" if len(extra) > UNLISTED_SHOWN else ""
        print(f"WARN checkpoint: {len(extra)} entries in {root} are not on {listed.name}: "
              f"{', '.join(extra[:UNLISTED_SHOWN])}{more}", file=sys.stderr)


def in_wsl(uname: str | None = None) -> bool:
    """WSL, by vLLM's own predicate (``vllm.platforms.interface.in_wsl``: "microsoft" anywhere in ``platform.uname()``)."""
    if uname is None:
        uname = " ".join(platform.uname())
    return "microsoft" in uname.lower()


def wsl_pin_memory(env: dict[str, str], family: str, uname: str | None = None) -> None:
    """On WSL2 vLLM turns pinned host memory off unless VLLM_WSL2_ENABLE_PIN_MEMORY=1, and the host-resident embedding
    tables need it: set it for the 27B, Super VL and Ornith (one embedding table per rank). Flash-Next can
    pin far more (its UVA PLE path), against WDDM's pinned-memory limit, so it is only told how. A caller's value wins."""
    if not in_wsl(uname) or "VLLM_WSL2_ENABLE_PIN_MEMORY" in env:
        return
    if family == "flash-next":
        print("note: WSL2: pinned host memory is off (vLLM's WSL default) and Flash-Next's host-resident embeddings need "
              "it; VLLM_WSL2_ENABLE_PIN_MEMORY=1 turns it on, but Windows limits pinned memory and Flash-Next can pin "
              "tens of GiB. Untested on WSL2", file=sys.stderr)
        return
    env["VLLM_WSL2_ENABLE_PIN_MEMORY"] = "1"
    print("note: WSL2: VLLM_WSL2_ENABLE_PIN_MEMORY=1 (pinned host memory for the embedding table; WSL2 is untested for "
          "this engine)", file=sys.stderr)


def ple_dtype_ok(cfg: dict) -> bool:
    """The FP8 PLE table check, applied only to a checkpoint that has PLE layers.

    The engine reads its text config (``text_config``, or the top level for a text-only config.json) and builds
    PLE only on ``ple_layer_ids`` (transformers turns a missing or null value into ``[]``). A config with
    PLE layers, or one that names a ``ple_embedding_dtype`` at all, must carry ``float8_e4m3fn``; a config with
    neither (a dense Qwen4Exp-style model without PLE) has no table to check.
    """
    text = cfg.get("text_config")
    if not isinstance(text, dict):
        text = cfg
    if not text.get("ple_layer_ids") and "ple_embedding_dtype" not in text:
        return True
    return text.get("ple_embedding_dtype") == "float8_e4m3fn"


def check_default_p2p(plan: Plan, probe: Callable[[list[int]], tuple[str, list[int]]] | None = None) -> None:
    """Look at the cards before a Flash-Next start takes P2P=on from the row's default. merlin serve reads the cards and
    passes P2P itself; a direct start (a launcher shim, launch.py) reached this default unchecked.

    - A card that the driver reports peer access for but whose BAR1 is under 1 GiB: refused, NCCL hangs at warmup.
    - No peer access, or only between some pairs (stock GeForce driver, WSL, containers): a warning. The start works:
      the PCIe IPC all-reduce checks peer access and falls back, and NCCL uses shared memory on such a pair.

    An explicit P2P=... is the caller's choice and is never probed; an unreadable driver view starts as before."""
    if plan.family != "flash-next" or plan.p2p_mode != "on" or (plan.caller_env.get("P2P") or "").strip():
        return
    raw = plan.env.get("CUDA_VISIBLE_DEVICES") or ""
    cards = [x.strip() for x in raw.split(",") if x.strip()]
    if any(x.startswith("GPU-") for x in cards):  # nvidia-smi's matrix is by index; CUDA takes a UUID's first digits too
        listed = [x.split(", ") for x in (_smi(["--query-gpu=index,uuid", "--format=csv,noheader"]) or "").splitlines()]
        cards = [next((r[0] for r in listed if len(r) == 2 and r[1].startswith(x)), x) for x in cards]
    try:
        gpus = [int(x) for x in cards]
    except ValueError:
        return  # a card the driver does not list by that name (or a MIG slice)
    if len(gpus) < 2:
        return
    state, small = (probe or _probe_default_p2p)(gpus)
    row = plan.profile["id"]
    modes = (plan.profile.get("interconnect") or {}).get("modes") or {}
    if small:
        ways = []
        if "off" in modes:
            ways.append("P2P=off serves it with NCCL over shared memory")
        if "ipc" in modes:
            ways.append("P2P=ipc needs peer access and 1 GiB of BAR1 inside each tensor-parallel group only")
        ways.append("P2P=on starts it as it is, if NCCL's P2P is known to work on this host")
        raise ConfigRefusal(
            f"{row} defaults to P2P=on, and the driver reports peer access for GPU(s) {', '.join(map(str, small))} "
            f"although their BAR1 is under {PEER_BAR1_MIN_MIB} MiB: NCCL hangs at warmup on such a pair. "
            + "; ".join(ways) + ". merlin serve reads the cards and chooses the row and mode itself.")
    if state in ("off", "partial"):
        lacking = "no peer access" if state == "off" else "peer access between some pairs only"
        print(f"WARNING: {row} defaults to P2P=on, but the driver reports {lacking} among GPUs {raw} (nvidia-smi topo "
              "-p2p r). It starts, slower: pairs without it go through shared memory. "
              + ("P2P=off is the row's mode for such a host; " if "off" in modes else "")
              + "merlin serve reads the cards and chooses the row and mode itself.", file=sys.stderr)


def host_phase(plan: Plan) -> None:
    """Every check that touches the host; raises LaunchError instead of starting."""
    for n in plan.notes:
        print(n, file=sys.stderr)
    if plan.model == "hy4flash":
        print(hy4_pictures_line(plan.profile["serve"], "--mm-encoder-tp-mode" in plan.args), file=sys.stderr)
    _flash_next_engine_source(plan)
    banner(plan)
    check_default_p2p(plan)
    warn_retired(plan.caller_env)
    wsl_pin_memory(plan.env, plan.family)
    env, venv = plan.env, plan.venv
    check_cache_links(env["VLLM_CACHE_ROOT"])
    fam = plan.family
    ple = None
    tree = plan.tree or plan.repo.as_posix()
    # Every family uses the same migration path. Existing/modern product records
    # still fail closed; a completely record-less install reaches the warning.
    if (Path(tree) / ".build-products.sha256").exists() or (Path(tree) / ".build-native").exists():
        _verify_products(tree)
    if not os.access(f"{venv}/bin/python", os.X_OK):
        raise LaunchError("Merlin is not installed here yet.\n  What to do: run `./setup.sh` in the Merlin folder.\n"
                          f"  Details: VENV={venv} has no bin/python (release/install-env.sh creates it)", 1)
    imported = _verify_native(tree, venv, env)
    check_quant_scales_present(plan.ckpt)
    if fam == "flash-next":
        _refuse_unbuilt_tree(tree, plan.repo, imported)
        marker = plan.profile.get("checkpoint") and R.load_registry("flash-next")["checkpoints"][plan.profile["checkpoint"]].get("checkpoint_marker")
        if marker and not os.path.isfile(os.path.join(plan.ckpt, marker)):
            raise LaunchError("That folder does not hold this model.\n  What to do: give the folder with its files, or run "
                              "`./setup.sh`, which downloads them.\n"
                              f"  Details: wrong checkpoint: missing {marker} in {plan.ckpt}", 1)
        ple = check_ple_table(plan.ckpt, plan.caller_env, plan.checkpoint)
        check_ple_store(plan, ple)
        check_scales_provenance(plan)
        _check_shadow(tree)
        _toolchain(plan, full=True)
        _topology(plan)
    else:
        if fam == "svl":
            check_remote_code(plan.ckpt, plan.repo / CHECKPOINTS["nemotron-super-vl"][1] / "remote-code.sha256")
        _toolchain(plan, full=False)
        if fam == "hy4flash" and plan.topo.get("on"):
            _topology(plan)
    for path, msg in plan.files:
        if not os.path.isfile(path):
            raise LaunchError(msg, 1)
    _kv_disk_host_check(plan)
    if fam == "inkling2-mini":
        import inkling2_lane

        inkling2_lane.check_kv_scales(sys.modules[__name__], plan)
    if fam == "flash-next":
        lay = plan.profile.get("layout") or {}
        # the KV host tier as the Flash-Next env builder passed it (set only when on, already checked)
        refusal = _host_memory_warnings(int(lay.get("tp", 1)) * int(lay.get("pp", 1)) if lay else 4,
                                        int(env.get(FN_KV_HOST_TIER) or 0),
                                        0.0 if env.get("VLLM_E2_PLE_STORE") == "disk" else ple_table_gib(ple, _read_config(plan.ckpt)),
                                        ple_cache_warn_gib(plan.caller_env, _read_config(plan.ckpt)))
        if refusal and os.environ.get("MERLIN_SKIP_RAM_CHECK") != "1":  # =1 keeps the warning only
            refusal = ("This PC (or its container) has too little memory (RAM) for this model.\n  What to do: add RAM or raise the "
                       "container's memory limit; with a RAM cache, use a smaller `--kv-ram-cache`.\n  Details: " + refusal)
            raise LaunchError(refusal, 1)
    if fam == "hy4flash":  # sized for the variant served
        for w in _hy4_memory_warnings(plan.engram or HY4_ENGRAM_DEFAULT,
                                      store=env.get("VLLM_E2_PLE_STORE", "ram"), name=H41.title(H41.of_row(plan.profile))):
            print(w, file=sys.stderr)
    if fam in ("muse-glimmer", "flash-next", "27b", "ornith", "svl"):  # qwen-video
        muse_check_video_decoder(plan)
    if fam in ("svl", "ornith", "hy4flash", "inkling2-mini", "nemochonk", "muse-glimmer"):
        os.makedirs(env["VLLM_CACHE_ROOT"], exist_ok=True)
        os.makedirs(env["TRITON_CACHE_DIR"], exist_ok=True)


_BIND_FLAGS = (("--host", 4), ("--port", 5), ("--api-key", 7))  # (flag, shortest prefix argparse accepts: --ho, --por, --api-k)


def _bind_flag(token: str) -> str | None:
    """The bind flag (--host, --port, --api-key) an argv token names, as ``vllm serve``'s argparse resolves it:
    underscores read as dashes, and any unambiguous prefix (``--hos``, ``--por``, ``--api-k``). None for any other flag."""
    name = token.partition("=")[0]
    if not name.startswith("--") or "." in name:
        return None
    name = name.replace("_", "-")
    for flag, shortest in _BIND_FLAGS:
        if len(name) >= shortest and flag.startswith(name):
            return flag
    return None


def _config_file_tokens(seq: list[str]) -> tuple[list[str], str | None]:
    """The argv tokens a ``--config FILE`` in ``seq`` expands to in vLLM (its own mapping: ``key: value`` becomes
    ``--key value``, a list one flag with each item), and the file's path when it could not be read here (missing, not
    YAML, PyYAML absent): the launcher then cannot see the host, port or key it sets."""
    path = None
    for i, a in enumerate(seq):
        if a == "--config" and i + 1 < len(seq):
            path = seq[i + 1]
        elif a.startswith("--config="):
            path = a[len("--config="):]
    if path is None:
        return [], None
    try:
        import yaml  # the engine's own dependency; absent only outside its venv

        with open(path, encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if not isinstance(loaded, dict):
            raise ValueError("not a mapping")
    except Exception:  # noqa: BLE001 - whatever stops the read: report the file as unread
        return [], path
    out: list[str] = []
    for key, value in loaded.items():
        if isinstance(value, bool):
            continue  # a bare switch or its --no- form: never a bind flag
        out.append("--" + str(key))
        if isinstance(value, list):
            out.extend(str(item) for item in value)
        elif isinstance(value, dict):
            out.append(json.dumps(value))
        else:
            out.append(str(value))
    return out, None


@dataclass
class _Bind:
    host: str = "127.0.0.1"
    port: int = 8000
    host_given: bool = False  # --host named by the profile or the caller (a config file does not count)
    api_keys: list[str] | None = None  # the last --api-key's values, or None when no --api-key flag
    unread_config: str | None = None  # a --config file that could not be read here


def _scan_bind(seqs: list[list[str]]) -> _Bind:
    """The host, port and API key vllm will use from argv sequences in precedence order (later wins, as in vLLM:
    a --config file's settings first, then the profile's flags, then the caller's extra flags)."""
    out = _Bind()
    for k, seq in enumerate(seqs):
        i = 0
        while i < len(seq):
            flag = _bind_flag(seq[i])
            if flag is None:
                i += 1
                continue
            if "=" in seq[i]:
                values, i = [seq[i].partition("=")[2]], i + 1
            elif flag == "--api-key":  # nargs="+": every following token up to the next flag
                j = i + 1
                while j < len(seq) and not seq[j].startswith("-"):
                    j += 1
                values, i = seq[i + 1:j], j
            elif i + 1 < len(seq):
                values, i = [seq[i + 1]], i + 2
            else:
                values, i = [], i + 1
            if not values:
                continue
            if flag == "--host":
                out.host = values[0]
                out.host_given = out.host_given or k > 0
            elif flag == "--port":
                v = _small_whole(values[0])
                out.port = out.port if v is None else v
            else:
                out.api_keys = values
    return out


def _bind(args: list[str], extra: list[str]) -> _Bind:
    config_tokens, unread = _config_file_tokens([*args, *extra])
    out = _scan_bind([config_tokens, args, extra])
    out.unread_config = unread
    return out


def effective_host_port(args: list[str], extra: list[str]) -> tuple[str, int]:
    """The host and port vllm will bind: a ``--config`` file's, overridden by the profile's flags, overridden by extra
    args (they come last and win). Flags are read as vLLM's parser reads them (``--host=x``, ``--hos x``, ``--host_x``)."""
    found = _bind(args, extra)
    return found.host, found.port


def port_free(host: str, port: int) -> bool:
    """Whether ``host``:``port`` can be bound now, over IPv4 or IPv6 as the host resolves. False when the port is taken;
    LaunchError when the host is not an address this machine can bind."""
    import errno
    import socket

    h = host.strip("[]")
    try:
        if h in ("", "0.0.0.0"):
            family, addr = socket.AF_INET, ("", port)
        else:
            family, _, _, _, addr = socket.getaddrinfo(h, port, type=socket.SOCK_STREAM)[0]
    except (socket.gaierror, UnicodeError) as e:
        raise LaunchError(f"--host {host}: not a resolvable address ({e})", 2) from None
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(addr)
        except OSError as e:
            if e.errno == errno.EADDRINUSE:
                return False
            raise LaunchError(f"--host {host} --port {port}: cannot bind ({e.strerror or e})", 2) from None
    return True


def print_hook(plan: Plan) -> None:
    env = plan.env
    _say("SERVE_PRINT_ENV_AND_EXIT:")
    _say(f"PROFILE={plan.profile.get('variant_of') or plan.profile['id']}"
         + (f"/kv-{R.KV_TAG[plan.profile['serve']['kv_cache_dtype']]}" if plan.profile.get("variant_of") else ""))
    _say(f"STATUS={plan.status}")
    if plan.p2p_mode:
        _say(f"P2P={plan.p2p_mode}")
    for var in HOOK_VARS:
        _say(f"{var}={env.get(var, '<unset>')}")
    _say(f"TOPO_LAUNCH_PREFIX={env.get('TOPO_LAUNCH_PREFIX', '')}")
    _say(f"TOPO_DECISION_JSON={env.get('TOPO_DECISION_JSON', '')}")
    _say("EXEC_ARGV_PREFIX:" + "".join(f" [{w}]" for w in plan.prefix))
    if plan.numa:  # only on a multi-node host (numa_decision); the line is absent otherwise
        _say("NUMA_PREFIX:" + "".join(f" [{w}]" for w in plan.numa))
    if plan.extra:  # the exec appends these after ARGV, and the last copy wins
        _say("EXTRA_ARGV:" + "".join(f" [{w}]" for w in plan.extra))
    _say("ARGV:")
    for a in plan.args:
        _say(a)


_LOOPBACK_IPS = (ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address("::1"))


def _bind_ip(host: Any) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """``host`` as an IP address, or None for a name (``localhost``), an empty or a malformed value. An IPv6 literal
    may carry a URL's brackets (``[::1]``); a bracketed IPv4 address is malformed."""
    if not isinstance(host, str):
        return None
    if host.startswith("[") and host.endswith("]") and ":" in host:
        host = host[1:-1]
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def is_loopback(host: Any) -> bool:
    """Whether a bind on ``host`` may serve without an API key: only the literal loopback addresses 127.0.0.1 and ::1
    (any spelling of ::1, such as ``0:0:0:0:0:0:0:1`` or ``[::1]``). The one rule setup and the launcher share. Not
    ``localhost`` (a name: the resolver decides what it binds; setup saves it as 127.0.0.1), not the rest of 127/8,
    not ``::ffff:127.0.0.1`` (an IPv4-mapped bind depends on the socket's dual-stack setting), not a scoped ``::1%if``:
    each of those needs a key like any other address."""
    return _bind_ip(host) in _LOOPBACK_IPS


def is_wildcard(host: Any) -> bool:
    """Whether a bind on ``host`` listens on every address of this machine: ``0.0.0.0`` (IPv4) or ``::`` (IPv6), in
    any spelling."""
    ip = _bind_ip(host)
    return ip is not None and ip.is_unspecified


def unauthenticated_exposure(host: str, env: dict[str, str], args: list[str], extra: list[str]) -> str:
    """A warning when the API listens beyond loopback with no key; empty otherwise. Inside a container the
    in-container bind (HOST=0.0.0.0) is expected and the published port decides the exposure, which the launcher
    cannot see, so the container wording names the port mapping instead of HOST."""
    found = _bind(args, extra)
    # vLLM's own rule (its serve middleware): the --api-key values when given, else VLLM_API_KEY; an empty value is no key.
    keys = found.api_keys if found.api_keys is not None else [env.get("VLLM_API_KEY") or ""]
    has_key = any(keys)
    if found.unread_config and not found.host_given and not has_key:
        return (f"merlin: warning: --config {found.unread_config} could not be read here (missing, not YAML, or PyYAML "
                "absent): the host it may set is not checked, and a non-loopback host serves every client without "
                "authentication unless a key is set; pass --host and --api-key on the command line")
    if is_loopback(host) or has_key:
        return ""
    if os.path.exists("/.dockerenv"):
        return (f"merlin: warning: no API key inside a container (HOST={host}): every client that can reach the "
                "published port is served without authentication; publish it on loopback only "
                "(docker run -p 127.0.0.1:8000:8000, as container/README.md shows) or set VLLM_API_KEY (bearer key)")
    return (f"merlin: warning: HOST={host} serves every client that can reach this host without authentication; "
            "set VLLM_API_KEY (bearer key) or HOST=127.0.0.1")


def _last_flag(seq: list[str], name: str) -> str | None:
    """The value of ``name`` in vllm's argv, in any spelling vllm accepts (``--x_y v``, ``--x-y=v``, short flags); the
    last one wins, as in vllm's parser."""
    return _flag_values(seq).get(name)


def _ready_scheme(seq: list[str]) -> str:
    """https when vllm gets both a key and a cert file (its own rule), else http."""
    return "https" if _last_flag(seq, "--ssl-keyfile") and _last_flag(seq, "--ssl-certfile") else "http"


def _no_ready_probe(seq: list[str]) -> str | None:
    """Why the watcher cannot ask /health (a unix socket, no API server, client certificates required), or None."""
    if _last_flag(seq, "--uds"):
        return "the server listens on a unix socket"
    if _flag_values(seq).get("--headless", "off") != "off":
        return "--headless runs no API server"
    reqs = _last_flag(seq, "--ssl-cert-reqs")
    try:
        required = reqs is not None and int(reqs) == 2
    except ValueError:
        required = False
    if _ready_scheme(seq) == "https" and required:
        return "the server requires client certificates"
    return None


def _server_base(seq: list[str], host: str, port: int) -> str:
    """The server's address as a client writes it, without a path."""
    shown = host if not (is_wildcard(host) or host == "") else "<this-host>"
    shown = f"[{shown}]" if ":" in shown and not shown.startswith("[") else shown  # an IPv6 literal, as a URL needs it
    return f"{_ready_scheme(seq)}://{shown}:{port}"


def chat_page_url(seq: list[str], host: str, port: int) -> str | None:
    """The built-in chat page's address when vllm serves it (``--ui``), else None."""
    return f"{_server_base(seq, host, port)}/chat" if _flag_values(seq).get("--ui", "off") != "off" else None


def open_chat_page(url: str, host: str) -> bool:
    """Open the page in the user's browser: only for a local server started from a terminal of this machine's desktop
    (not over ssh, not into a log). Never a failure: the Ready lines name the address either way."""
    desktop = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if not desktop or os.environ.get("SSH_CONNECTION") or not is_loopback(host) or not sys.stdout.isatty():
        return False
    opener = shutil.which("xdg-open")
    if opener is None:
        return False
    try:  # its own session: Ctrl+C on the server leaves the browser alone
        subprocess.Popen([opener, url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return False
    return True


def ready_banner(plan: Plan, host: str, port: int) -> list[str]:
    """The Ready lines: the URL, model, context and key as vllm actually serves them (the profile's flags with the
    caller's overrides), never stored in a profile. The key itself is never printed."""
    seq = [*plan.args, *plan.extra]
    served = _last_flag(seq, "--served-model-name") or plan.ckpt
    ctx = _last_flag(seq, "--max-model-len") or "the model's default"
    if ctx.strip().startswith("-"):  # -1: the engine fits the length at boot; the watcher reads it from /v1/models
        ctx = FITTED_CONTEXT
    key_file = plan.repo / ".merlin" / "api-key"
    given = _last_flag(seq, "--api-key") or plan.env.get("VLLM_API_KEY") or os.environ.get("VLLM_API_KEY")
    try:
        saved = key_file.read_text().strip() if key_file.is_file() else None
    except OSError:
        saved = None
    if not given:
        key = "no API key"
    elif saved and given.strip() == saved:  # setup's key (.merlin/api-key, 0600)
        key = f"key in {key_file}"
    else:
        key = "API key required (the one you set)"
    base = _server_base(seq, host, port)
    lines = [f"Ready: {base}/v1 \u00b7 model {served} \u00b7 context {ctx} \u00b7 {key}",
             f"  Anthropic-compatible endpoint: {base}/v1/messages (same model and key)"]
    chat = chat_page_url(seq, host, port)
    if chat:
        lines.insert(1, f"  Chat page: {chat}" + (" (it asks for the API key)" if given else ""))
    if plan.p2p_mode == "ipc":  # say which interconnect is serving
        lines.append("  Interconnect: P2P=ipc (NCCL over shared memory, FlashInfer PCIe-IPC all-reduce)")
    return lines


FITTED_CONTEXT = "the engine's fitted length"  # the Ready line's context under --max-model-len -1 until /v1/models answers
READY_POLL_S = 2.0  # how often the watcher asks /health
READY_NOTE_S = 60.0  # a "still starting" line this often until Ready
READY_GIVE_UP_S = 4 * 3600.0  # the watcher stops quietly after this (a first boot with cold caches takes well under it)


def _health_ok(url: str) -> bool:
    import ssl
    import urllib.request

    # our own server: never through an http_proxy from the environment, and by IP, so no cert name to match
    handlers: list[Any] = [urllib.request.ProxyHandler({})]
    if url.startswith("https:"):
        handlers.append(urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))
    try:
        with urllib.request.build_opener(*handlers).open(url, timeout=2) as r:  # noqa: S310 - the local server's own /health
            return r.status == 200
    except OSError:
        return False


def _pid_alive(pid: int) -> bool:
    """True while ``pid`` runs. A zombie counts as gone: a caller that reads the server's output to EOF before reaping
    it (subprocess.run with capture) would otherwise wait on the watcher's copy of the pipe for READY_GIVE_UP_S."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return True


def served_context(url: str, key: str | None = None) -> int | None:
    """The max_model_len the server reports on /v1/models (``url`` is its /health URL), or None when it cannot be read.
    The frontend holds the engine's fitted value, so this is the real length under --max-model-len -1."""
    import json
    import ssl
    import urllib.request

    handlers: list[Any] = [urllib.request.ProxyHandler({})]
    if url.startswith("https:"):
        handlers.append(urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))
    req = urllib.request.Request(url.rsplit("/health", 1)[0] + "/v1/models")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.build_opener(*handlers).open(req, timeout=5) as r:  # noqa: S310 - the local server's own API
            n = json.load(r)["data"][0]["max_model_len"]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None
    return n if type(n) is int and n > 0 else None


def watch_ready(url: str, lines: list[str], server_pid: int, *, clock=None, sleep=None, ok=_health_ok,
                alive=_pid_alive, say=_say, context=None, progress=None) -> bool:
    """Poll ``url`` until the server answers, then print ``lines``. vllm only listens once engine init (weight load,
    kernel warmup, CUDA-graph capture) has returned, so the first 200 means ready. Stops quietly when the server
    exits or after READY_GIVE_UP_S. True when Ready was printed. ``context(url)`` gives the served length that replaces
    FITTED_CONTEXT in the first line (an auto-fitted --max-model-len -1); when it returns None the placeholder stays.
    ``progress`` (start_progress.Progress) names the step and the remaining time: a line at every new step as well."""
    import time

    clock, sleep = clock or time.monotonic, sleep or time.sleep
    start = last = clock()
    while clock() - start < READY_GIVE_UP_S:
        if not alive(server_pid):
            return False
        if ok(url):
            secs = int(clock() - start)
            if context is not None and f"context {FITTED_CONTEXT}" in lines[0]:
                served = context(url)
                if served:
                    lines = [lines[0].replace(f"context {FITTED_CONTEXT}", f"context {served}"), *lines[1:]]
            say(f"merlin: {lines[0]} (started in {secs // 60}m{secs % 60:02d}s)")
            for extra in lines[1:]:
                say(f"merlin: {extra}")
            return True
        now = clock()
        new_step = progress is not None and progress.advance(now - start)
        if new_step or now - last >= READY_NOTE_S:
            secs = int(now - start)
            what = progress.text(now - start) if progress is not None else "weights, kernel warmup, CUDA graphs"
            say(f"merlin: starting... {secs // 60}m{secs % 60:02d}s ({what}; Ready prints here)")
            last = now
        sleep(READY_POLL_S)
    return False


def hold_as_pid1_orphan(server_pid: int, *, alive=_pid_alive, sleep=None) -> bool:
    """When the launcher is PID 1 (a container without an init), the orphaned watcher is re-parented to vllm, which never
    reaps it: exiting would leave a zombie for the container's life. So it stays, idle, until the server is gone."""
    import time

    if server_pid != 1:
        return False
    while alive(server_pid):
        (sleep or time.sleep)(30.0)
    return True


SUPERVISOR_PID_ENV = "_MERLIN_SUPERVISOR_PID"


def _bind_instance_to_supervisor() -> None:
    """An --instances supervisor killed with SIGKILL cannot run _stop_instances."""
    parent = os.environ.pop(SUPERVISOR_PID_ENV, None)
    if parent is None or not sys.platform.startswith("linux"):
        return

    import ctypes
    import signal

    # PR_SET_PDEATHSIG survives the exec into vllm. Never signal a stored PID.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, int(signal.SIGKILL), 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    if os.getppid() != int(parent):  # lost the supervisor before prctl
        os._exit(1)


SERVE_LOCK = "serve.lock"  # .merlin/serve.lock: shared by every server of a checkout, exclusive while setup installs
SERVE_LOCK_FD_ENV = "MERLIN_SERVE_LOCK_FD"  # an --instances child: the descriptor number its parent passed (pass_fds)
_SERVE_LOCK_FD: int | None = None  # this process's shared hold (inheritable: it survives the exec into vllm)


def _adopt_inherited_serve_lock(path: Path) -> int | None:
    """The descriptor an ``--instances`` parent handed this process, when it is still open on ``path`` (same device
    and inode); None otherwise. The variable is removed either way, so nothing started from here inherits the claim.
    An unknown descriptor is left alone: it is not ours to close."""
    raw = os.environ.pop(SERVE_LOCK_FD_ENV, None)
    if raw is None:
        return None
    try:
        fd = int(raw)
        held, there = os.fstat(fd), os.stat(path)
    except (ValueError, OSError):
        return None
    if fd < 0 or (held.st_dev, held.st_ino) != (there.st_dev, there.st_ino):
        return None
    return fd


def hold_serve_lock(repo: str | Path) -> int | None:
    """Take a shared ``flock`` on ``<repo>/.merlin/serve.lock`` for this server's life, so ``./setup.sh`` refuses to
    move or delete the venv under it. The descriptor is inheritable: the exec into vllm keeps it, and the kernel
    drops the lock when the server exits however it exits. vllm's own engine and worker processes need no lock of
    their own: they live and die with the API server, which holds this one. An ``--instances`` child adopts the
    descriptor its parent passed (``MERLIN_SERVE_LOCK_FD``) instead of opening a second one, so the ready watcher's
    close drops every copy it inherited. An install holding it exclusively stops the start (LaunchError). A filesystem
    or platform without ``flock`` never blocks serving: no lock, one note; a checkout this user cannot write (a
    read-only image) gets no lock and no note, since ``./setup.sh`` cannot install there either.
    Returns the descriptor, or None when no lock is held."""
    global _SERVE_LOCK_FD
    if _SERVE_LOCK_FD is not None:
        return _SERVE_LOCK_FD
    try:
        import fcntl
    except ImportError:  # not Linux: only the CPU tests get here
        return None
    import errno

    path = Path(repo) / ".merlin" / SERVE_LOCK
    fd = _adopt_inherited_serve_lock(path)
    if fd is None:
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as e:
            if e.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
                _say(f"merlin: note: no serve lock ({path}: {e}); ./setup.sh cannot tell this server is running")
            return None
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise LaunchError(f"./setup.sh is installing the engine in this checkout ({path} is held); wait for it to "
                          "finish, then start the server again", 1) from None
    except OSError as e:  # ENOLCK and friends (some NFS / overlay mounts)
        os.close(fd)
        _say(f"merlin: note: no serve lock ({path}: {e}); ./setup.sh cannot tell this server is running")
        return None
    os.set_inheritable(fd, True)
    _SERVE_LOCK_FD = fd
    return fd


def release_serve_lock() -> None:
    """Drop this process's hold (a start that fails before the exec)."""
    global _SERVE_LOCK_FD
    if _SERVE_LOCK_FD is not None:
        fd, _SERVE_LOCK_FD = _SERVE_LOCK_FD, None
        os.close(fd)


def start_ready_watcher(plan: Plan, host: str, port: int) -> int | None:
    """Fork the side watcher just before vllm replaces this process: vllm keeps
    this PID and its signals; the watcher only prints. MERLIN_READY_BANNER=0 turns it off. In the parent, returns the
    PID of the intermediate child (already reaped; the watcher is its grandchild), or None when off or unsupported."""
    if plan.env.get("MERLIN_READY_BANNER", os.environ.get("MERLIN_READY_BANNER", "1")) == "0" or not hasattr(os, "fork"):
        return None
    seq = [*plan.args, *plan.extra]
    why = _no_ready_probe(seq)
    if why:
        _say(f"merlin: no Ready line ({why}); the server is up when its log says 'Application startup complete'")
        return None
    probe = {"0.0.0.0": "127.0.0.1", "::": "::1", "": "127.0.0.1"}.get(host, host)
    netloc = f"[{probe}]:{port}" if ":" in probe else f"{probe}:{port}"
    url = f"{_ready_scheme(seq)}://{netloc}/health"
    lines = ready_banner(plan, host, port)
    server_pid = os.getpid()
    import start_progress

    progress = start_progress.begin(plan)
    if progress is not None:
        _say(progress.opening())
    sys.stdout.flush()
    sys.stderr.flush()
    # Double fork: the intermediate child exits at once and is reaped here, so the watcher is re-parented away from
    # vllm (which never reaps it) and leaves no zombie behind the server; as PID 1 it holds instead, see hold_as_pid1_orphan.
    try:
        pid = os.fork()
        if pid:
            os.waitpid(pid, 0)
            return pid
    except OSError as e:  # fork refused, or SIGCHLD ignored so there is nothing to reap: the server must still start
        _say(f"merlin: warning: no Ready line ({e}); the server starts anyway")
        if progress is not None:
            progress.close(False)
        return None
    try:  # pragma: no cover - the forked children
        if _SERVE_LOCK_FD is not None:  # the watcher must not keep the serve lock after the server is gone
            os.close(_SERVE_LOCK_FD)
        if os.fork():
            os._exit(0)
        import signal

        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C stops vllm; the watcher then sees it gone and exits
        key = _last_flag(seq, "--api-key") or plan.env.get("VLLM_API_KEY") or os.environ.get("VLLM_API_KEY")
        chat = chat_page_url(seq, host, port)
        ready = watch_ready(url, lines, server_pid, context=lambda u: served_context(u, key), progress=progress)
        if progress is not None:
            progress.close(ready)
        if ready and chat:
            open_chat_page(chat, host)
        hold_as_pid1_orphan(server_pid)
    finally:
        os._exit(0)


def run(plan: Plan) -> int:
    if os.environ.get("SERVE_PRINT_ENV_AND_EXIT", "0") == "1":
        host_phase(plan)
        print_hook(plan)
        return 0
    # Before host_phase: an install that starts while the host checks run must find this server already holding it.
    hold_serve_lock(plan.repo)
    plan.env.pop(SERVE_LOCK_FD_ENV, None)  # vllm and what it starts never claim the parent's descriptor
    try:
        return _run_locked(plan)
    except BaseException:
        release_serve_lock()
        raise


def _run_locked(plan: Plan) -> int:
    host_phase(plan)
    host, port = effective_host_port(plan.args, plan.extra)
    unauth = unauthenticated_exposure(host, plan.env, plan.args, plan.extra)
    if unauth:
        _say(unauth)
    if not is_loopback(host):
        _say(f"merlin: warning: HOST={host}: VLLM_API_KEY/--api-key does not guard /invocations "
             "(SageMaker generation) or ops routes (/metrics, /version, /health, /ping). "
             "Keep HOST=127.0.0.1 behind an authenticating reverse proxy or restrict network access; "
             "see docs/SETUP.md for API-key scope and client multimodal UUID limits.")
    # MERLIN_SKIP_PORT_CHECK=1 (exactly 1) skips this check: the escape hatch for a port probe that misreads a
    # free port (some container network setups); vLLM still fails cleanly if the port is really taken.
    if os.environ.get("MERLIN_SKIP_PORT_CHECK") != "1" and not port_free(host, port):
        raise LaunchError(
            f"Port {port} is taken by another program (often a model server that is still running).\n"
            f"  What to do: stop that program, or use another port: put PORT={port + 1} before your command.\n"
            f"  Details: port {port} on {host} is already in use (the Flash-Next / Super VL / Ornith default is 8000, the 27B "
            f"default 8100)", 2)
    argv = plan.argv()
    start_ready_watcher(plan, host, port)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvpe(argv[0], argv, plan.env)
    return 0  # pragma: no cover


# --------------------------------------------------------------------------------------------
# Checkpoint identification (merlin serve ./ckpt with no name)
# --------------------------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_list(repo: Path, name: str) -> dict[str, str]:
    path = repo / CHECKPOINTS[name][1] / "checkpoint.sha256"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"([0-9a-fA-F]{64})\s+\*?(.+)$", ln.strip())
        if m:
            out[m.group(2).strip()] = m.group(1).lower()
    return out


def _thinkingcap_sidecar(d: Path) -> str | None:
    """Identify a local ThinkingCap-Qwen4-35B-A3B pack from its small provenance sidecars."""
    for fname in ("QUANT-NOTE.json", "qsa_kv_scales.provenance.json"):
        f = d / fname
        try:
            if not f.is_file() or f.stat().st_size > 65536:
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if fname == "QUANT-NOTE.json":
            prov = data.get("provenance")
            if isinstance(prov, dict) and (
                prov.get("source_revision") == THINKINGCAP_SOURCE_REVISION
                or "thinkingcap" in str(prov.get("source_repo", "")).lower()
            ):
                return fname
        else:
            model = str(data.get("model", "")).lower()
            if "tc-qwen4-35b-a3b" in model or "thinkingcap-qwen4-35b-a3b" in model or THINKINGCAP_SOURCE_REVISION[:8] in model:
                return fname
    return None


def _qwen4_35b_pack_kind(d: Path) -> tuple[str, str | None]:
    """Tell a Qwen4-35B-A3B folder's pack apart from config.json-identical ones: ("thinkingcap", file) when a
    top-level file hashes to one of THINKINGCAP_PACK_SIGNATURES or a small provenance sidecar names ThinkingCap, ("huihui", file)
    when a top-level file hashes to one of ABLITERATED_PACK_SIGNATURES, ("vanilla", file) when the vanilla pack's
    tokenizer_config.json is there, else ("unknown", None). Only small top-level files are hashed."""
    for name, want in THINKINGCAP_PACK_SIGNATURES:
        f = d / name
        if f.is_file() and _sha256_file(f) == want:
            return "thinkingcap", name
    sidecar = _thinkingcap_sidecar(d)
    if sidecar is not None:
        return "thinkingcap", sidecar
    for name, want in ABLITERATED_PACK_SIGNATURES:
        f = d / name
        if f.is_file() and _sha256_file(f) == want:
            return "huihui", name
    f = d / "tokenizer_config.json"
    if f.is_file() and _sha256_file(f) == VANILLA_PACK_TOKENIZER_CONFIG_SHA256:
        return "vanilla", f.name
    return "unknown", None


def identify_checkpoint(
    ckpt: str, repo: Path | None = None, environ: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Name the checkpoint in ``ckpt`` from config.json and the recipes' checkpoint.sha256 lists.

    Returns (name, notes). Small listed files are hashed to tell apart recipes whose config.json agrees; no safetensors
    shard is ever hashed. Raises LaunchError when the directory is not a Merlin checkpoint or stays ambiguous.

    A Qwen-4-named config.json outside the Flash-Next (qwen4_exp) lineage is never guessed: QWEN4_ROUTE=27b (dense,
    Qwen3.5 lineage) or QWEN4_ROUTE=flash-next (Qwen4Exp lineage) names the recipe, else this refuses
    (docs/how-to-serve.md). Passing the checkpoint name instead of a directory skips this.
    """
    repo = Path(repo or REPO)
    environ = os.environ if environ is None else environ
    d = Path(ckpt)
    notes: list[str] = []
    try:  # an INT6 PLE overlay (tools/merlin/ple_pack.py) names its model: its config.json and index are generated
        with open(d / ".merlin-overlay.json", encoding="utf-8") as f:
            ov = json.load(f).get("model")
        if ov in CHECKPOINTS:
            return ov, notes
    except (OSError, ValueError, AttributeError):
        pass
    try:
        with open(d / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as e:
        raise LaunchError(f"{ckpt} does not look like a model folder.\n  What to do: give the folder with the model files, "
                          "or name the model: `venv/bin/merlin serve flash-next <folder>`.\n"
                          f"  Details: no readable config.json ({e}); pass the checkpoint name (merlin list)", 2)
    names = {str(cfg.get("model_type", "")), *(cfg.get("architectures") or [])}
    # Load the shared stdlib-only parser without importing vllm and its GPU dependencies.
    family_py = repo / "vllm" / "flashnext_family.py"
    if not family_py.is_file():  # a recipe-only tree (no engine sources): use this checkout's parser
        family_py = REPO / "vllm" / "flashnext_family.py"
    try:
        # The env aliases only: the official Qwen 4 names are handled by official_qwen4_kind below, and a renamed
        # Qwen 4 class (say Qwen4ExperimentalFor...) next to an official model_type must stay unrecognised.
        aliases = runpy.run_path(str(family_py))["aliases"]()
    except ValueError as e:
        raise ConfigRefusal(str(e)) from e
    qwen4_kind = official_qwen4_kind(cfg)
    if qwen4_kind is not None:
        # An official Qwen 4 folder is named from its config.json, not from a checksum list: the
        # Flash-Next recipe serves it, untested (QWEN4_DOC)
        route = environ.get("QWEN4_ROUTE", "").strip()
        if route and route != "flash-next":
            raise ConfigRefusal(
                f"{ckpt}: QWEN4_ROUTE={route}, but this is an official Qwen 4 {qwen4_kind} checkpoint "
                f"({_config_names(cfg).strip()}): Qwen 4 is the Qwen4Exp lineage (transformers PR 51678: hyper-connections, "
                "QSA indexed attention), served by the flash-next recipe, not the Qwen3.5-lineage 27b one. Unset "
                f"QWEN4_ROUTE (or set it to flash-next); see {QWEN4_DOC}")
        if qwen4_kind == "moe" and is_qwen4_35b_a3b(cfg):
            # Qwen4-35B-A3B has its own rows (fn-qwen4-35b-*), sized on its shapes
            kind, signed = _qwen4_35b_pack_kind(d)  # top level only: both packs carry tokenizer-compat/merges.txt
            if kind == "thinkingcap":  # a ThinkingCap-Qwen4-35B-A3B pack: same shapes, its own lane
                tc_sig = dict(THINKINGCAP_PACK_SIGNATURES).get(signed or "")
                why = f"{signed} (sha256 {tc_sig[:12]})" if tc_sig else f"{signed} provenance"
                notes.append(f"note: {ckpt} carries ThinkingCap-Qwen4-35B-A3B's {why}: "
                             f"the {QWEN4_THINKINGCAP} recipe (fn-qwen4-35b-thinkingcap-*: same geometry and whole-block KV pins as "
                             f"qwen4-35b-a3b, marked untested until box validation). FP8 KV scales: the checkpoint's own qsa_kv_scales.json, "
                             f"else {QWEN4_THINKINGCAP_SCALES}; see {QWEN4_35B_DOC}")
                return QWEN4_THINKINGCAP, notes
            if kind == "huihui":  # a published Huihui pack: same shapes, its own lane
                notes.append(f"note: {ckpt} carries the Huihui pack's {signed} (sha256 {dict(ABLITERATED_PACK_SIGNATURES)[signed][:12]}): "
                             f"the {QWEN4_ABLITERATED} recipe (the qwen4-35b-a3b lane on fn-qwen4-35b-abliterated-*: the same rows "
                             f"and values, qualified by identity with the vanilla pack). FP8 KV scales: the checkpoint's own qsa_kv_scales.json, else (a "
                             f"plain BF16 Huihui folder) the tree's {QWEN4_ABLITERATED_SCALES} with a warning; see {QWEN4_35B_DOC}")
                if signed == ABLITERATED_MARKER_FILE and not (d / "tokenizer-compat").is_dir():
                    # a plain Hugging Face folder: Huihui forked Qwen's tokenizer files, so a plain vanilla BF16 folder would match too
                    notes.append(f"warning: {ckpt} has no tokenizer-compat/ (a plain Hugging Face folder) and is named {QWEN4_ABLITERATED} only because "
                                 f"its merges.txt matches the Huihui pack's; Qwen's own tokenizer files may be the same bytes. If this is the vanilla "
                                 f"BF16 model, name it: merlin serve qwen4-35b-a3b {ckpt}")
                return QWEN4_ABLITERATED, notes
            if kind == "unknown":
                notes.append(f"warning: {ckpt} could not be told apart from the Huihui abliterated or ThinkingCap packs (config.json is identical, and none "
                             f"of the Huihui pack's shipped files [{', '.join(n for n, _ in ABLITERATED_PACK_SIGNATURES)}], ThinkingCap provenance/signatures, "
                             f"or the vanilla pack's tokenizer_config.json matched): serving it as qwen4-35b-a3b. "
                             f"If it is Huihui, name it: merlin serve {QWEN4_ABLITERATED} {ckpt}; "
                             f"if it is ThinkingCap, name it: merlin serve {QWEN4_THINKINGCAP} {ckpt}")
            notes.append(f"note: {ckpt} is Qwen4-35B-A3B ({_config_names(cfg).strip()}): the qwen4-35b-a3b recipe (the "
                         "Flash-Next recipe on its own rows, fn-qwen4-35b-*, sized on Qwen 4's shapes; the rows are "
                         f"{QWEN4_35B_TESTED}, every other row untested: the row's own status is on its profile line). FP8 KV "
                         f"scales: the checkpoint's own qsa_kv_scales.json, else (a plain BF16 checkpoint) the tree's {QWEN4_35B_A3B_SCALES} "
                         f"with a warning (Flash-Next's are refused); see {QWEN4_35B_DOC}")
            return "qwen4-35b-a3b", notes
        notes.append(f"note: {ckpt} is an official Qwen 4 {qwen4_kind} checkpoint ({_config_names(cfg).strip()}): serving it "
                     "with the flash-next recipe (Qwen4Exp lineage; untested on Qwen 4 weights). The recipe's FP8 KV "
                     "scales and capacity pins are Flash-Next's: calibrate (SCALES=<file>, or qsa_kv_scales.json next "
                     f"to the weights) and size with KV_BYTES=auto; see {QWEN4_DOC}")
        if qwen4_kind == "dense":
            notes.append("note: dense Qwen 4 (dense MLP, no PLE): no Flash-Next row was sized for it; its rows' host-RAM "
                         "and VRAM figures do not carry over")
        return "flash-next", notes
    names = {aliases.get(n, n).lower() for n in names}
    mt = " ".join(names)
    if "hy_v4_flash" in names or any(n.startswith("hyv4flash") for n in names):  # Hy4 Flash (hy_v4_flash, HYV4Flash*)
        version = H41.pack_version(cfg)  # 4.0 and 4.1 differ in their drafter settings only
        if version == "unknown":
            raise ConfigRefusal(H41.pack_problem(cfg, H41.BASE, ckpt))
        return version or "hy4flash", notes
    if "muse_glimmer" in names or any(n.startswith("museglimmer") for n in names):
        return "muse-glimmer", notes
    if "nemotron" in mt.lower():
        return "nemotron-super-vl", notes
    if "qwen3_5_moe" in mt.lower():
        # one Qwen3.5-MoE recipe (Ornith 1.5): name it only when config.json is the release's, byte for byte
        want = _sha_list(repo, "ornith1.5").get("config.json")
        if want and _sha256_file(d / "config.json") == want:
            return "ornith1.5", notes
        raise ConfigRefusal(f"{ckpt}: a Qwen3.5-MoE checkpoint that is not the release's Ornith 1.5 pack (its config.json differs from "
                            "models/ornith1.5/checkpoint.sha256); pass the checkpoint name to serve it with that recipe (merlin list)")
    if names & {"qwen4_exp", "qwen4_exp_text", "qwen4expforcausallm", "qwen4expforconditionalgeneration"}:
        family = "flash-next"
    elif is_unrecognised_qwen4(cfg):
        route = environ.get("QWEN4_ROUTE", "").strip()
        if route not in QWEN4_ROUTES:
            why = f"QWEN4_ROUTE='{route}' is not one of {', '.join(QWEN4_ROUTES)}" if route else "QWEN4_ROUTE is unset"
            raise ConfigRefusal(
                f"{ckpt}: unknown model family (model_type {cfg.get('model_type')!r}, architectures "
                f"{cfg.get('architectures')!r}): a Qwen 4 checkpoint this release does not recognise, no Merlin recipe yet, "
                f"and {why}: set QWEN4_ROUTE=27b (dense, Qwen3.5 lineage: the 27B recipes) or QWEN4_ROUTE=flash-next "
                "(Qwen4Exp lineage), or pass the checkpoint name, or pass --profile/--model explicitly (merlin list); see "
                f"{QWEN4_DOC}")
        notes.append(f"note: QWEN4_ROUTE={route}: serving the unrecognised Qwen 4 checkpoint with the {route} recipe "
                     f"(not qualified on it; see {QWEN4_DOC})")
        return route, notes
    elif any(n.startswith("qwen3_5") for n in names):
        family = "27b"
    else:
        raise ConfigRefusal(f"{ckpt}: unknown model family (model_type {cfg.get('model_type')!r}, "
                            f"architectures {cfg.get('architectures')!r}); new model family: no Merlin recipe yet, "
                            "pass --profile/--model explicitly (merlin list)")
    # The Qwen 4 pack is named from its config.json above; its checksum list never competes
    cands = [n for n, (model, _) in CHECKPOINTS.items() if model == family and n not in QWEN4_CHECKPOINTS]
    if (d / "EDITED_TENSORS.txt").is_file() and "swift1.5-huihui" in cands:
        return "swift1.5-huihui", notes
    cands = [c for c in cands if c != "swift1.5-huihui"]
    # score by the listed small files that exist, then by their hashes
    lists = {c: _sha_list(repo, c) for c in cands}
    small = {c: {f: h for f, h in lst.items() if not f.endswith(".safetensors")} for c, lst in lists.items()}
    present = {c: {f for f in files if (d / f).is_file()} for c, files in small.items()}
    best = max((len(present[c]) / max(len(small[c]), 1), c) for c in cands)[0] if cands else 0
    top = [c for c in cands if small[c] and len(present[c]) / len(small[c]) == best and best > 0]
    if len(top) == 1:
        return top[0], notes
    if not top:
        raise ConfigRefusal(f"{ckpt}: none of the recipes' checkpoint.sha256 lists matches this directory; pass the name (merlin list)")
    hashed: dict[str, str] = {}
    for c in top:
        for fname in sorted(present[c]):
            if fname not in hashed:
                hashed[fname] = _sha256_file(d / fname)
    match = [c for c in top if all(small[c][f] == hashed[f] for f in present[c])]
    if len(match) == 1:
        return match[0], notes
    hint = "thinkingcap" in d.resolve().name.lower()
    if {"27b", "27b-thinkingcap"} <= set(top):
        pick = "27b-thinkingcap" if hint else "27b"
        notes.append(f"note: 27b and 27b-thinkingcap share every small file; taking {pick} from the directory name "
                     "(pass 27b or 27b-thinkingcap to be explicit)")
        return pick, notes
    raise ConfigRefusal(f"{ckpt}: ambiguous between {', '.join(sorted(match or top))}; pass the checkpoint name")


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
# The rows --p2p-probe chooses between, by the cards' peer access (P2P-on row,
# no-P2P row). models/ornith1.5/serve.sh uses it instead of pinning the P2P-on row.
P2P_PROBE_TWINS = {
    "ornith-quad-3090": ("ornith-quad-3090", "ornith-quad-3090-nop2p"),
    "ornith-quad-3090-nop2p": ("ornith-quad-3090", "ornith-quad-3090-nop2p"),
}


PEER_BAR1_MIN_MIB = 1024  # preflight.BAR1_MIN_MIB: a card below 1 GiB BAR1 hangs NCCL warmup on any P2P pair


def _smi(args: list[str]) -> str | None:
    try:
        cp = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return cp.stdout if cp.returncode == 0 else None


def _p2p_ok_pairs(text: str) -> set[tuple[int, int]] | None:
    """The (row, col) pairs ``nvidia-smi topo -p2p r`` reports OK; None when no matrix row parsed (the launcher stays
    standalone, so this mirrors preflight.parse_p2p_pairs)."""
    pairs: set[tuple[int, int]] = set()
    seen = False
    for line in text.splitlines():
        m = re.match(r"\s*GPU(\d+)\s+(.*)$", line)
        if not m:
            continue
        toks = m.group(2).split()
        if any(re.fullmatch(r"GPU\d+", t) for t in toks):
            continue  # the header row
        seen = True
        row = int(m.group(1))
        pairs |= {(row, col) for col, tok in enumerate(toks) if col != row and tok.upper() == "OK"}
    return pairs if seen else None


def _small_bar1(text: str) -> set[int]:
    """GPU indices (nvidia-smi order) whose BAR1 total is under PEER_BAR1_MIN_MIB, from ``nvidia-smi -q -d MEMORY``."""
    small = set()
    for i, block in enumerate(re.split(r"(?m)^GPU\s+[0-9A-Fa-f:.]+\s*$", text)[1:]):
        m = re.search(r"BAR1 Memory Usage\s*\n\s*Total\s*:\s*(\d+)\s*MiB", block)
        if m and int(m.group(1)) < PEER_BAR1_MIN_MIB:
            small.add(i)
    return small


def peer_access(gpus: list[int], topo: str | None, memory: str | None) -> str:
    """on / off / partial among ``gpus`` from the two nvidia-smi reports; unknown when the matrix is unreadable."""
    ok = _p2p_ok_pairs(topo) if topo else None
    if ok is None:
        return "unknown"
    small = _small_bar1(memory or "")
    ok = {(a, b) for a, b in ok if a not in small and b not in small}
    ok |= {(b, a) for a, b in ok}
    states = [(a, b) in ok for a in gpus for b in gpus if a != b]
    return "on" if states and all(states) else "off" if not any(states) else "partial"


def _probe_peer_access(gpus: list[int]) -> str:
    """The driver's peer access among ``gpus`` (on / off / partial / unknown), read as preflight reads it: nvidia-smi
    topo -p2p r, with BAR1 under 1 GiB counting as no peer."""
    topo = _smi(["topo", "-p2p", "r"])
    if topo is None:  # missing, failing or hanging (30 s): no second call
        return "unknown"
    return peer_access(gpus, topo, _smi(["-q", "-d", "MEMORY"]))


def _probe_default_p2p(gpus: list[int]) -> tuple[str, list[int]]:
    """What check_default_p2p needs: the driver's own peer access among ``gpus`` (on / off / partial / unknown, BAR1 not
    counted) and the cards it reports a peer for although their BAR1 is under 1 GiB."""
    topo = _smi(["topo", "-p2p", "r"])
    pairs = _p2p_ok_pairs(topo) if topo else None
    if pairs is None:
        return "unknown", []
    peers = {g for pair in pairs if set(pair) <= set(gpus) for g in pair}
    small = _small_bar1(_smi(["-q", "-d", "MEMORY"]) or "") if peers else set()
    return peer_access(gpus, topo, None), sorted(peers & small)


def select_p2p_twin(profile_id: str, environ: dict[str, str],
                    probe: Callable[[list[int]], str] = _probe_peer_access) -> tuple[str, str]:
    """The P2P-on or no-P2P twin of ``profile_id`` for this host, and a note saying why. An explicit P2P=on|off
    picks the matching row; otherwise the cards' peer access does: on -> the P2P row, off or partial -> the no-P2P
    row, unreadable -> refuse (set P2P=on or P2P=off)."""
    if profile_id not in P2P_PROBE_TWINS:
        raise ConfigRefusal(f"--p2p-probe is only for {', '.join(sorted(P2P_PROBE_TWINS))} (got {profile_id})")
    on_row, off_row = P2P_PROBE_TWINS[profile_id]
    want = (environ.get("P2P") or "").strip()
    if want in ("on", "off"):
        row = on_row if want == "on" else off_row
        return row, f"p2p: P2P={want} set: serving {row}"
    if want:
        raise ConfigRefusal(f"P2P must be on or off (got '{want}')")
    raw = environ.get("GPUS") or environ.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3"
    try:
        gpus = [int(x) for x in raw.split(",") if x.strip()]
    except ValueError:
        raise ConfigRefusal(f"--p2p-probe needs numeric GPU indices in GPUS / CUDA_VISIBLE_DEVICES (got '{raw}'); "
                            "set P2P=on or P2P=off instead") from None
    state = probe(gpus)
    if state == "on":
        return on_row, f"p2p: peer access on among GPUs {raw}: serving {on_row}"
    if state in ("off", "partial"):
        return off_row, f"p2p: peer access {state} among GPUs {raw}: serving {off_row}"
    raise LaunchError(f"could not read peer access among GPUs {raw} (nvidia-smi topo -p2p r); set P2P=on (serves "
                      f"{on_row}) or P2P=off (serves {off_row})", 2)


def main(argv: list[str] | None = None) -> int:
    _bind_instance_to_supervisor()
    ap = argparse.ArgumentParser(prog="launch.py", description=__doc__.split("\n\n")[0])

    ap.add_argument(
        "--model",
        choices=("flash-next", "27b", "svl", "ornith", "hy4flash", "inkling2-mini", "nemochonk", "muse-glimmer"),
        help="registry (default: the profile's)",
    )
    ap.add_argument("--profile", required=True, help="profile id (tools/merlin/profiles/*.json)")
    ap.add_argument("--kv", choices=("fp8", "bf16"), help="KV variant of the profile")
    ap.add_argument("--ple-store", choices=PS.STORES,
                    help="PLE / Hy4 Engram table storage (default: ram)")
    ap.add_argument("--checkpoint", choices=[*CHECKPOINTS, *LAUNCH_ONLY_CHECKPOINTS], help="checkpoint name (default: the profile's)")
    ap.add_argument("--status",
                    choices=(R.LABEL_TESTED, R.LABEL_TESTING, R.LABEL_UNTESTED),
                    help="the label merlin serve evaluated on these cards (default: the registry row's)")
    ap.add_argument("--p2p-probe", action="store_true",
                    help="serve the P2P-on or no-P2P twin of --profile by the cards' peer access (or P2P=on|off)")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="[--] <checkpoint-dir> [extra vllm args]")
    a = ap.parse_args(argv)
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    model = a.model or ("27b" if a.profile.startswith("27b-") else "svl" if a.profile.startswith("svl-")
                        else "ornith" if a.profile.startswith("ornith-")

                        else "hy4flash" if a.profile.startswith(("hy4flash-", H41.ROW_PREFIX))
                        else "inkling2-mini" if a.profile.startswith("inkling2-mini-")
                        else "nemochonk" if a.profile.startswith("nemochonk-")
                        else "muse-glimmer" if a.profile.startswith("muse-glimmer-")
                        else "flash-next")
    # <checkpoint-dir> positional, or MODEL= from the environment (then every argument is an extra vllm arg)
    if rest and not rest[0].startswith("-"):
        ckpt, extra = rest[0], rest[1:]
    else:
        env_model, env_dir = os.environ.get("MODEL"), os.environ.get("MERLIN_CHECKPOINT_DIR")
        if env_model and env_dir and os.path.realpath(env_model) != os.path.realpath(env_dir):
            # merlin serve verifies MERLIN_CHECKPOINT_DIR; serving another folder from MODEL would load what it did not check.
            # Compared resolved (a symlink alias of the same folder is the same folder; a ".." through a link is not).
            print(refusal_text(f"launch.py: MODEL={env_model} and MERLIN_CHECKPOINT_DIR={env_dir} name different folders; set one"),
                  file=sys.stderr)
            return EXIT_CONFIG_REFUSED
        ckpt, extra = (os.path.realpath(env_model) if env_model and env_dir else env_model or env_dir or ""), rest
    if not ckpt:
        print(refusal_text(f"usage: launch.py --profile {a.profile} -- <checkpoint-dir> [extra vllm args]   (or MODEL=<dir>)"),
              file=sys.stderr)
        return EXIT_CONFIG_REFUSED
    try:
        profile = a.profile
        if a.p2p_probe:
            profile, why = select_p2p_twin(profile, dict(os.environ))
            print(why, file=sys.stderr)
        launch_env = dict(os.environ)
        if a.ple_store is not None:
            if model not in ("flash-next", "hy4flash"):
                raise ConfigRefusal("--ple-store applies to Flash-Next and Hy4 Flash")
            launch_env[PS.STORE_ENV] = a.ple_store
        plan = build(model, profile, ckpt, launch_env, extra, a.kv, a.checkpoint, status=a.status)
        repo = getattr(plan, "repo", None)
        # Report this start to a running tune, or apply the size it saved
        if os.environ.get("MERLIN_TUNE_FACTS") or (repo and (repo / ".merlin" / "tuned.json").is_file()):
            import kv_tune

            plan = kv_tune.at_launch(plan, launch_env, lambda e: build(model, profile, ckpt, e, extra, a.kv, a.checkpoint,
                                                                       status=a.status))
        return run(plan)
    except LaunchError as e:
        if str(e):
            print(str(e), flush=True)
        return e.code
    except R.ProfileError as e:  # an unknown or blocked profile: the registry refuses it every time
        print(refusal_text(f"launch: {e}"), file=sys.stderr)
        return EXIT_CONFIG_REFUSED


if __name__ == "__main__":
    R.safe_stdio()
    sys.exit(main())
