# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk GPU coverage beyond the 3090 rows: the no-P2P mode, the rule set for the
replay-pinned rows and the completeness lists. Stdlib only; ``nemochonk_lane`` calls into it.

No-P2P mode (``match.p2p == "off"``): every GPU-to-GPU path that needs CUDA peer access is switched off by name, and
``no_p2p_problems`` fails the plan closed if one is still on. What is left is NCCL on shared-memory / host transport.

DCP on a no-P2P row is ``a2a2`` (NCCL, not ``ag_rs``): a2a2 sums the DCP partials in FP32 with one BF16 rounding and is
bitwise the ship config's ``ipc`` combine (both exchanges, same bytes: box pair check bd0b4b954e), so a no-P2P row serves the
same numerics as the measured row; ``ag_rs`` rounds each rank's contribution to BF16 first (7f0c69 KLD 0.000795 vs a2a
0.000864 both pass, but a different rounding point) and needs three exchanges per attention call instead of two. Fused
selection stays on: it is one Triton kernel on each rank's own candidates and needs no peer. Upstream's direct DCP exchanges
(symmetric-memory a2a, query gather, KV gather) are peer-buffer paths even without the IPC switch, so they are forced off.
"""

import json
import os
import re

# Exact values every no-P2P plan exports. Each is a path that maps a peer GPU's memory or uses multicast / IPC buffers.
NO_P2P_ENV = {
    "NCCL_P2P_DISABLE": "1",                          # NCCL: no P2P transport (shared memory / host instead)
    "VLLM_SKIP_P2P_CHECK": "1",                       # the custom all-reduce's probe is skipped (it is disabled by flag anyway)
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "0",    # FlashInfer PCIe IPC all-reduce (maps every TP peer)
    "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",               # torch symmetric-memory all-reduce (default ON upstream)
    "VLLM_ALLREDUCE_USE_FLASHINFER": "0",             # FlashInfer trtllm / mnnvl all-reduce (default ON upstream)
    "VLLM_USE_NCCL_SYMM_MEM": "0",                    # NCCL symmetric-memory all-reduce / all-gather
    "VLLM_USE_DIRECT_DCP_A2A": "0",                   # upstream's direct DCP combine (peer buffers)
    "VLLM_USE_DIRECT_DCP_Q_GATHER": "0",              # direct DCP query gather
    "VLLM_USE_DIRECT_DCP_KV_GATHER": "0",             # direct DCP KV gather
    "MERLIN_NEMOCHONK_DCP_IPC": "0",                  # the lane's DCP exchanges on CUDA IPC peer buffers
    "MERLIN_LATENT_IPC": "0",                         # the 768-wide latent combine on the IPC all-reduce
    "MERLIN_HY4_PAIR_REDUCE": "0",                    # packed pair reduction on the IPC workspace (Hy4 path; off by name)
    "VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL": "0",       # fused all-reduce + wide residual (needs peer / multicast buffers)
}
# Exports that must be absent: they would put NCCL back on a peer transport or force an algorithm tuned for P2P.
NO_P2P_ABSENT = ("NCCL_P2P_LEVEL", "NCCL_PROTO", "NCCL_ALGO", "MERLIN_NEMOCHONK_PAIR_REDUCE", "MERLIN_NEMOCHONK_FUSED_AR_WIDE")
NO_P2P_DCP_COMM = "a2a2"
NO_P2P_DCP_COMMS = ("ag_rs", "a2a", "a2a2")  # NCCL combines; ``ipc`` needs peer access and is refused
CORE_ROWS = ("nemochonk-tp4-3090", "nemochonk-pp2tp2-3090")  # the rows that stay as measured / as placeholders (golden test)

PIN_REPLAY = "replay"
REPLAY_BASIS = "engine replay only, not measured"
# Standard served contexts, largest first: a row serves the largest one its replayed pool holds (at least one request).
CONTEXTS = (1048576, 524288, 262144, 131072, 65536, 32768)
# Layouts the engine admits today with no engine change (pp_ep.check_layout): TP-only, and TP2 x PP2 + EP.
ADMITTED = ((1, 1, False), (2, 1, False), (4, 1, False), (2, 2, True), (1, 3, False), (2, 4, True), (4, 2, True))
# DCP2 is the default where the engine admits it (merlin_verify.DCP_LAYOUTS: TP2 x PP2 + EP, TP2 x PP4 + EP, TP2 x PP1 with EP off);
# TP4 x PP2 would be DCP4, which stays refused (the fused select sorts 8,192 keys in registers; the IPC combine is two-rank).
DCP_DEFAULT_LAYOUTS = ((2, 2, True), (2, 4, True), (2, 1, False))
# The stage split each layout's rows name (the "21,19" split is the measured 4 x 3090 row's and belongs to TP2 x PP2 only).
PARTITIONS = {(2, 2, True): ("20,20", "21,19"), (1, 3, False): ("14,14,12",), (2, 4, True): ("10,10,10,10",), (4, 2, True): ("20,20",)}
BLOCK_TOKENS = 896


def apply_no_p2p(env):
    """Export the no-P2P set into ``env`` (after the speed words and the DCP words, so it wins over both)."""
    for name in NO_P2P_ABSENT:
        env.pop(name, None)
    env.update(NO_P2P_ENV)


def no_p2p_problems(env, args):
    """Why this plan is not a no-P2P plan; empty when every peer path is off. ``args`` is the final argv (extras included);
    it is judged by its effective values (the last occurrence wins, aliases, ``--flag=value`` and ``--no-`` forms)."""
    flags = effective_flags(args)
    out = [f"{k}={env.get(k)!r}, expected {v!r}" for k, v in NO_P2P_ENV.items() if env.get(k) != v]
    out += [f"{k} is exported ({env[k]!r}); a no-P2P plan leaves it unset" for k in NO_P2P_ABSENT if k in env]
    if flags.get("--disable-custom-all-reduce") != "on":
        why = ("a later --no-disable-custom-all-reduce or =false switches it back on" if "--disable-custom-all-reduce" in flags
               else "the flag is missing")
        out.append(f"--disable-custom-all-reduce is not in effect ({why}); the custom all-reduce maps peer buffers")
    comm = flags.get("--dcp-comm-backend")
    if comm is not None and comm not in NO_P2P_DCP_COMMS[:2]:
        out.append(f"--dcp-comm-backend {comm} (a no-P2P plan uses an NCCL combine: ag_rs or a2a)")
    if "--all2all-backend" in flags:
        out.append("--all2all-backend: an expert all-to-all backend with peer buffers is not a no-P2P path")
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# Effective arguments: the engine's parser keeps the LAST occurrence of a flag, accepts ``--flag=value``, underscores for dashes,
# short aliases, ``--no-<flag>`` for a boolean and any unambiguous prefix of a flag. The guards judge what the engine will run.
SHORT_ALIASES = {"-tp": "--tensor-parallel-size", "-pp": "--pipeline-parallel-size", "-dp": "--data-parallel-size",
                 "-dcp": "--decode-context-parallel-size", "-pcp": "--prefill-context-parallel-size",
                 "-ep": "--enable-expert-parallel", "-q": "--quantization"}
# Flags the guards read (a prefix of one of these, at least 5 characters after the dashes and naming only it, is it).
GUARDED_FLAGS = (
    "--disable-custom-all-reduce", "--dcp-comm-backend", "--all2all-backend", "--max-model-len", "--max-num-seqs",
    "--max-num-batched-tokens", "--limit-mm-per-prompt", "--attention-config", "--tensor-parallel-size",
    "--pipeline-parallel-size", "--decode-context-parallel-size", "--data-parallel-size", "--prefill-context-parallel-size",
    "--enable-expert-parallel", "--num-gpu-blocks-override", "--block-size", "--kv-cache-memory-bytes", "--cp-kv-cache-interleave-size", "--dcp-kv-cache-interleave-size",
)
BOOL_FLAGS = ("--disable-custom-all-reduce", "--enable-expert-parallel")  # take no value: a following word is never theirs
_FALSE_WORDS = ("0", "false", "off", "no", "")


def _flag_name(flag):
    head, dot, tail = flag.partition(".")
    return head.replace("_", "-") + dot + tail


def _resolve(flag):
    """The flag's full name when it is a guarded flag or a unique prefix of one, else None."""
    if flag in GUARDED_FLAGS:
        return flag
    if "." not in flag and len(flag) >= 7:
        hits = [g for g in GUARDED_FLAGS if g.startswith(flag)]
        if len(hits) == 1:
            return hits[0]
    return None


def parse_args(args):
    """Every flag in the argv in order as (name, value): booleans give 'on' / 'off', ``--no-x`` gives x 'off'."""
    args = [str(a) for a in args]
    out = []
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        flag, eq, value = arg.partition("=")
        if flag.startswith("--"):
            flag = _flag_name(flag)
        elif flag in SHORT_ALIASES:
            flag = SHORT_ALIASES[flag]
        else:
            continue
        neg = False
        name = _resolve(flag)
        if name is None and flag.startswith("--no-"):
            name = _resolve("--" + flag[5:])
            neg = name is not None
            if name is None:
                name = "--" + flag[5:]
                neg = True
        if name is None:
            name = flag
        if name in BOOL_FLAGS:
            on = value.strip().lower() not in _FALSE_WORDS if eq else True
            out.append((name, "on" if on != neg else "off"))
        elif eq:
            out.append((name, "off" if neg and value == "" else value))
        elif i < len(args) and not (args[i].startswith("--") or args[i].partition("=")[0] in SHORT_ALIASES):
            out.append((name, args[i]))
            i += 1
        else:
            out.append((name, "off" if neg else "on"))
    return out


def effective_flags(args):
    """name -> value with the last occurrence winning (the engine's rule)."""
    return dict(parse_args(args))


# Launcher levers a GPU-class row turns on by default (coordinator, 12-19): the sm_86 TP2 x PP2 rows are the measured 3090 row's
# class, so they carry its four (the no-P2P ones without PAIR_REDUCE, which needs the PCIe IPC all-reduce). Every other arch and
# layout carries none, except the 2 x 32 GB rows, which cannot hold the model without the W8A16 trunk, and the one sm_80 row below.
LEVERS_P2P = ("W8A16_TRUNK", "GDP_FUSED_VERIFY", "C1_L5", "PAIR_REDUCE")
LEVERS_NOP2P = ("W8A16_TRUNK", "GDP_FUSED_VERIFY", "C1_L5")
# The one sm_80 row a user ran with levers on (4 x A100-PCIE-80GB, P2P on): the four that ran there, split draft head included. No
# GDP_FUSED_VERIFY: its kernel runs on sm_86 only. No other sm_80 or sm_89 row, nor this row's no-P2P twin, has been run with them.
A100_80G_X4_ROW = "nemochonk-sm80-80g-x4-tp2pp2"
LEVERS_A100_80G_X4 = ("W8A16_TRUNK", "C1_L5", "PAIR_REDUCE", "SPLIT_HEAD")
CHUNK_8192_ROWS = frozenset({A100_80G_X4_ROW})  # rows that start with a prefill chunk of 8,192
SPLIT_HEAD_PIN_ROWS = frozenset({A100_80G_X4_ROW})  # rows whose KV pin rests on a reading with the split draft head on
# The no-P2P 4 x 3090 row also takes IDX_LOCAL_WIDTH and GDP_PREFILL: measured on the P2P row, and inside one card it is the same kernels on the
# same GPU. Not on the other DCP2 rows: how many rows a top-k launch holds depends on the GPU, and none of them has been timed.
# Rows that cannot hold the model without the W8A16 trunk: 2 x 32 GB (TP2) and 3 x 24 GB (TP1 x PP3), P2P on or off, every arch the
# registry names for them; and the no-P2P 4 x 3090 row and the 4 x 20 GB sm_86 rows, whose pins were read with that trunk. A pattern over the row ids, so
# a missing or added twin changes nothing here.
W8A16_ROWS = re.compile(r"^nemochonk-sm(80|86|89)-(32g-x2-tp2|24g-x3-tp1pp3)(-nop2p)?$|^nemochonk-sm86-20g-x4-tp2pp2(-nop2p)?$|^nemochonk-pp2tp2-3090-nop2p$")


class _PinRows:
    """The rows whose pin counts on the W8A16 trunk, as a pattern: ``id in W8A16_PIN_ROWS`` is the pattern match (so a row added
    to or missing from the registry needs no edit here); iterating lists the registry's rows that match."""

    def __contains__(self, row):
        return isinstance(row, str) and bool(W8A16_ROWS.match(row))

    def __iter__(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles", "nemochonk.json")
        with open(path, encoding="utf-8") as f:
            return iter([p["id"] for p in json.load(f)["profiles"] if p["id"] in self])

    def __bool__(self):
        return True


W8A16_PIN_ROWS = _PinRows()  # the lane refuses W8A16_TRUNK=0 on these without KV_BYTES or POOL_ONLY=1


def default_levers(row):
    if re.match(r"^nemochonk-sm86-\d+g-x4-tp2pp2$", row) or row == "nemochonk-pp2tp2-3090":
        return LEVERS_P2P
    if row == "nemochonk-pp2tp2-3090-nop2p":
        return (*LEVERS_NOP2P, "IDX_LOCAL_WIDTH", "GDP_PREFILL")
    if re.match(r"^nemochonk-sm86-\d+g-x4-tp2pp2-nop2p$", row):
        return LEVERS_NOP2P
    if row == A100_80G_X4_ROW:
        return LEVERS_A100_80G_X4
    if W8A16_ROWS.match(row):
        return ("W8A16_TRUNK",)
    return ()


# The largest prefill chunk of the 80 GB rows (CHUNK=8192; the 4-card P2P row's default, the others start at 4,096). A row that lists ``serve.chunk_8192`` says, for its tightest card, the MiB the
# larger chunk adds, the MiB its KV pin leaves free at the default chunk and the MiB that must stay free (tests/merlin_cpu/nemochonk_rows_gen.py);
# ``bf16_mib`` where those count on the W8A16 trunk: what W8A16_TRUNK=0 takes off the free memory.
CHUNK_MAX, CHUNK_BASE = 8192, 4096


def _chunk_free(c, w8a16):
    return c["free_mib"] - (0 if w8a16 else c.get("bf16_mib", 0))


def chunk_limit(s, w8a16):
    """The largest CHUNK a row's own KV pin holds: 8,192 where the room is there, else the row's default, at most 4,096."""
    c = s.get("chunk_8192")
    fits = bool(c) and _chunk_free(c, w8a16) - c["extra_mib"] >= c["floor_mib"]
    return CHUNK_MAX if fits else min(s["max_num_batched_tokens"], CHUNK_BASE)


def chunk_problem(s, chunk, w8a16):
    """Why CHUNK above the row's limit is refused on its own pin, in MiB where the row has the figures ('' when there is nothing to add)."""
    c = s.get("chunk_8192")
    if not c or chunk <= chunk_limit(s, w8a16):
        return ""
    if chunk_limit(s, w8a16) == CHUNK_MAX:
        return f"the largest chunk worked out for this card size is {CHUNK_MAX:,}"
    return (f"a chunk of {CHUNK_MAX:,} needs up to {c['extra_mib']:,} MiB more on a card, this row's KV pin leaves about {_chunk_free(c, w8a16):,} MiB free "
            f"(calculated) and {c['floor_mib']:,} MiB must stay free, so keep CHUNK={chunk_limit(s, w8a16)}")


# Speed levers proven on the 4-card TP2 x PP2 lane only; the engine refuses each at another layout
# (vllm/models/mistral/mistral_large5/merlin_verify.py, _LAYOUT_LEVERS). The launcher checks them first, so a plan never reaches the engine
# refusal: (env name, layouts it is proven on).
LAYOUT_LEVERS = (
    ("MERLIN_NEMOCHONK_PAIR_REDUCE", "TP2", lambda tp, pp, ep: tp == 2),
    ("VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD", "TP2 x PP2 + EP", lambda tp, pp, ep: (tp, pp, ep) == (2, 2, True)),
    ("MERLIN_NEMOCHONK_C1_HEAD", "TP2 x PP2 + EP", lambda tp, pp, ep: (tp, pp, ep) == (2, 2, True)),
)


def layout_lever_problems(env, tp, pp, ep):
    """Levers switched on at a layout they were not proven on (empty when none)."""
    return [f"{name}=1 is proven on {where} only (this plan is TP{tp} x PP{pp}{' + EP' if ep else ''})"
            for name, where, ok in LAYOUT_LEVERS if str(env.get(name, "0")).strip() == "1" and not ok(tp, pp, ep)]


def layout_of(p):
    lay = p["layout"]
    return (int(lay["tp"]), int(lay["pp"]), bool(lay.get("ep")))


def is_core(pid):
    return pid in CORE_ROWS


def validate_extra_row(p, reg):
    """Registry rules for a replay-pinned GPU-class row (every row that is not one of the two core rows)."""
    pid, s, lay, cap, m = p["id"], p.get("serve", {}), p.get("layout", {}), p.get("capacity", {}), p.get("match", {})
    errs = []
    if not pid.startswith("nemochonk-"):
        return [f"{pid}: not a NemoChonk row id"]
    key = layout_of(p) if {"tp", "pp"} <= set(lay) else None
    if key not in ADMITTED:
        errs.append(f"{pid}: layout {key} is not one the engine admits without engine work ({ADMITTED})")
        return errs
    tp, pp, ep = key
    cards = tp * pp
    if m.get("cards") != cards or (s.get("tensor_parallel"), s.get("pipeline_parallel")) != (tp, pp):
        errs.append(f"{pid}: match.cards and serve parallel sizes must match the layout ({cards} cards)")
    want_p2p = {"any"} if cards == 1 else {"on", "off"}
    if m.get("p2p") not in want_p2p:
        errs.append(f"{pid}: match.p2p must be one of {sorted(want_p2p)}")
    if (m.get("p2p") == "off") != pid.endswith("-nop2p"):
        errs.append(f"{pid}: a no-P2P row (match.p2p off) carries the -nop2p suffix, and only it")
    if p.get("status") != ("tested" if pid in TESTED_ROWS else "untested"):
        errs.append(f"{pid}: a row is tested exactly when TESTED_ROWS names it")
    if tuple(m.get("tested_gpu_names", ())) != TESTED_ROWS.get(pid, ()):
        errs.append(f"{pid}: match.tested_gpu_names must be {list(TESTED_ROWS.get(pid, ()))}")
    if s.get("kv_cache_dtype") != "fp8_ds_mla" or s.get("mamba_ssm_dtype") != "float32" or s.get("trunk") != "bf16":
        errs.append(f"{pid}: FP8 KV (fp8_ds_mla), FP32 recurrent state and the BF16 trunk are not options")
    if s.get("recoverssm") is not True or s.get("spec_k") != 3 or s.get("vision") is not True:
        errs.append(f"{pid}: RecoverSSM on, MTP K=3 and the vision tower resident are not options")
    if s.get("max_model_len") not in CONTEXTS:
        errs.append(f"{pid}: max_model_len must be one of the standard contexts {CONTEXTS}")
    seqs = s.get("max_num_seqs")
    if type(seqs) is not int or not 1 <= seqs <= 16:
        errs.append(f"{pid}: max_num_seqs must be 1..16")
    if type(s.get("prefill_workspace_factor")) is not int or s["prefill_workspace_factor"] < 2:
        errs.append(f"{pid}: prefill_workspace_factor is an integer >= 2 (the engine's minimum; the pin assumes the row's value)")
    if s.get("max_logits_mb") not in (64, 128, 256):
        errs.append(f"{pid}: max_logits_mb must be 64, 128 or 256 (the indexer logits block the pin assumes)")
    if pp > 1 and s.get("pp_partition") not in PARTITIONS[key]:
        errs.append(f"{pid}: a TP{tp} x PP{pp} row names its split in serve.pp_partition (one of {PARTITIONS[key]})")
    if pp == 1 and "pp_partition" in s:
        errs.append(f"{pid}: pp_partition is a pipeline-parallel key")
    c8 = s.get("chunk_8192")
    if type(s.get("max_num_batched_tokens")) is not int or not (
            256 <= s["max_num_batched_tokens"] <= CHUNK_BASE or (s["max_num_batched_tokens"] == CHUNK_MAX and pid in CHUNK_8192_ROWS and c8)):
        errs.append(f"{pid}: max_num_batched_tokens must be 256..{CHUNK_BASE} ({CHUNK_MAX} only on {', '.join(sorted(CHUNK_8192_ROWS))}, with serve.chunk_8192)")
    if c8 is not None and not (isinstance(c8, dict) and set(c8) - {"bf16_mib"} == {"extra_mib", "free_mib", "floor_mib"}
                               and all(type(x) is int and x > 0 for x in c8.values())):
        errs.append(f"{pid}: serve.chunk_8192 is extra_mib, free_mib, floor_mib and bf16_mib where it applies (positive integers)")
    if type(s.get("max_images_per_prompt")) is not int or not 1 <= s["max_images_per_prompt"] <= 4:
        errs.append(f"{pid}: max_images_per_prompt must be 1..4")
    if not {"prefill_workspace_factor", "max_logits_mb"} <= set(s.get("provisional") or []):
        errs.append(f"{pid}: prefill_workspace_factor and max_logits_mb are provisional (replay, not measured)")
    if s.get("kv_pin_status") != PIN_REPLAY or "kv_cache_memory" not in (s.get("provisional") or []):
        errs.append(f"{pid}: kv_pin_status must be {PIN_REPLAY!r} with kv_cache_memory provisional (not measured)")
    if "sized_for_mib" in s and (type(s["sized_for_mib"]) is not int or s["sized_for_mib"] <= 0):
        errs.append(f"{pid}: serve.sized_for_mib is the card memory in MiB the pin was sized for (a positive integer)")
    blocks, block_bytes, pin = s.get("kv_blocks"), s.get("kv_block_bytes"), s.get("kv_cache_memory")
    if not all(type(x) is int and x > 0 for x in (blocks, block_bytes, pin)) or pin != blocks * block_bytes:
        errs.append(f"{pid}: the pin must be whole blocks: kv_cache_memory == kv_blocks x kv_block_bytes")
    if REPLAY_BASIS not in str(s.get("provisional_basis", "")) or REPLAY_BASIS not in str(cap.get("basis", "")):
        errs.append(f"{pid}: the pin and capacity basis must say '{REPLAY_BASIS}'")
    if cap.get("estimate") is not True or cap.get("engine_truth_pending") is not True:
        errs.append(f"{pid}: capacity is an estimate with engine_truth_pending")
    if type(cap.get("pool_tokens")) is not int or cap["pool_tokens"] <= 0:
        errs.append(f"{pid}: capacity.pool_tokens is the replay's pool (a positive integer)")
    if (cap.get("fit_1m") or 0) < (1 if s.get("max_model_len") == 1048576 else 0) or (cap.get("fit_32k") or 0) < 1:
        errs.append(f"{pid}: the served context must fit once (fit_1m at 1M) and at least one 32K request must fit")
    if "named_only" in p and p["named_only"] is not True:
        errs.append(f"{pid}: named_only must be true when present")
    return errs


# ---------------------------------------------------------------------------------------------------------------------------
# Real card memory decides: a pin was sized for one card size; a smaller card gets the pin lowered by
# the shortfall, in whole blocks of the row's widest stage stride, or a refusal when one request at the served context no
# longer fits. A row may carry its own ``serve.sized_for_mib``; without it the size comes from this table (the smallest card of
# the class as nvidia-smi reports it: preflight.KNOWN_CARDS).
ROW_PREFIX = "nemochonk-"
MEASURED_ROW = "nemochonk-pp2tp2-3090"
MIB = 1 << 20
SIZED_FOR_MIB = {
    ("sm_80", 24): 24576, ("sm_86", 24): 24576, ("sm_89", 24): 24564,
    ("sm_86", 20): 20470, ("sm_89", 20): 20475,
    ("sm_80", 32): 32768, ("sm_89", 32): 32760,
    ("sm_80", 40): 40960,
    ("sm_86", 48): 46068, ("sm_89", 48): 46068,
    ("sm_80", 64): 65536, ("sm_80", 80): 81920,
}
# The measured row carries no replay figures in the registry (its capacity block holds zeros: not engine truth): its 1929 whole
# blocks x 2,956,800 B (measured) and the pool the engine printed at that pin (3,393,797 tokens; used only to scale the
# pool when a smaller card lowers the pin).
MEASURED_BLOCKS, MEASURED_BLOCK_BYTES, MEASURED_REPLAY_POOL_TOKENS = 1929, 2956800, 3393797
MEASURED_STRIDES = (2424576, 2956800)  # stage 0 and stage 1, as the engine prints them at boot


# Rows beside the default one that passed their checks on hardware, with the GPU names they were tested on.
TESTED_ROWS = {
    "nemochonk-pp2tp2-3090-nop2p": ("RTX 3090$",),
    "nemochonk-sm86-24g-x8-tp4pp2": ("RTX 3090$", "RTX 3090 Ti$"),
    "nemochonk-sm86-24g-x8-tp2pp4": ("RTX 3090$", "RTX 3090 Ti$"),
    "nemochonk-sm86-20g-x4-tp2pp2": ("RTX 3080$",),
    "nemochonk-sm86-20g-x4-tp2pp2-nop2p": ("RTX 3080$",),
}  # the 3 x 3090 row ran too, but three-card rows stay untested


def is_row(p):
    return str(p.get("id", "")).startswith(ROW_PREFIX)


_BASIS_CARD = re.compile(r"card size ([\d,]+) MiB")


def sized_for_mib(p):
    """The card memory (MiB) this row's pin was sized for: ``serve.sized_for_mib`` when the row carries it, else the card size
    its generated basis names ("card size N MiB"), else the class table (core rows carry neither)."""
    s = p.get("serve", {})
    if type(s.get("sized_for_mib")) is int and s["sized_for_mib"] > 0:
        return s["sized_for_mib"]
    m = _BASIS_CARD.search(str(s.get("provisional_basis", "")))
    if m:
        return int(m.group(1).replace(",", ""))
    m = p["match"]
    sizes = [SIZED_FOR_MIB[(a, m["vram_gib"])] for a in m["arch"] if (a, m["vram_gib"]) in SIZED_FOR_MIB]
    return min(sizes) if sizes else int(m["vram_gib"]) * 1024


def pin_geometry(p):
    """(blocks, bytes per block, replay pool tokens, served context) of a row with a measured or replay pin; None for a
    TO-MEASURE placeholder (that row starts only on the caller's KV_BYTES / POOL_ONLY=1)."""
    s, cap = p["serve"], p["capacity"]
    if p["id"] == MEASURED_ROW:
        return MEASURED_BLOCKS, MEASURED_BLOCK_BYTES, MEASURED_REPLAY_POOL_TOKENS, s["max_model_len"]
    if s.get("kv_pin_status") == PIN_REPLAY and s.get("kv_blocks") and s.get("kv_block_bytes") and cap.get("pool_tokens"):
        return s["kv_blocks"], s["kv_block_bytes"], cap["pool_tokens"], s["max_model_len"]
    return None


_BASIS_STRIDES = re.compile(r"per-stage strides ([\d, ]+) B")


def stage_strides(p):
    """Bytes of card memory one block takes on each pipeline stage, from the row's generated basis; the 4 x 3090 rows' are measured."""
    m = _BASIS_STRIDES.search(str(p["serve"].get("provisional_basis", "")))
    if m:
        return tuple(int(x.replace(",", "")) for x in re.findall(r"\d{1,3}(?:,\d{3})+", m[1]))
    return MEASURED_STRIDES


def lowered_pin(p, short_bytes, base_blocks=None):
    """The row's pin lowered by ``short_bytes`` per card, in whole blocks. A block frees less memory on a light stage than on the
    widest one, so the blocks to drop are counted on the lightest stage (``base_blocks``: the pin to start from
    in blocks, when it is not the row's own, e.g. the BF16-trunk pin). ``ok`` is False when the lowered pool holds no request
    of the served context (pool scaled linearly from the row's replay pool)."""
    blocks0, per_block, pool, ctx = pin_geometry(p)
    base = base_blocks or blocks0
    light = min(stage_strides(p))
    nb = max(0, base - -(-short_bytes // light))
    pool_new = pool * nb // blocks0
    need_blocks = -(-ctx * blocks0 // pool)  # fewest blocks whose scaled pool holds one served-context request
    return {"ok": nb >= need_blocks and nb >= 1, "blocks": nb, "block_bytes": per_block, "pin_bytes": nb * per_block,
            "pool_tokens": pool_new, "ctx": ctx, "need_blocks": need_blocks,
            "max_short_mib": max(0, (base - need_blocks) * light // MIB)}


def card_pin(p, card_mib):
    """What a card of ``card_mib`` MiB gets on this row: None when the card is as big as the row was sized for (or the row has
    no calculated pin), else the lowered pin (``lowered_pin`` plus the card figures)."""
    if pin_geometry(p) is None:
        return None
    sized = sized_for_mib(p)
    short = sized - int(card_mib)
    if short <= 0:
        return None
    out = lowered_pin(p, short * MIB)
    out.update(sized_mib=sized, card_mib=int(card_mib), short_mib=short, min_card_mib=sized - out["max_short_mib"])
    return out
