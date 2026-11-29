# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling 2 Mini launch plans; stdlib only, no host probes or engine imports."""

import json
import os


MODEL = "inkling2-mini"
TP1_SPEC = "inkling2-mini-tp1-spec-3090"
ADA_TP1_SPEC = "inkling2-mini-tp1-spec-48g-sm89"
RESIDENT_TP1_ROWS = (TP1_SPEC,)
# The two multi-card 3090 rows with release bench cards (2026-11-27); the one-card row above is the third.
TP_TESTING_ROWS = ("inkling2-mini-tp2-3090", "inkling2-mini-tp4-3090")
TESTING_ROWS = (TP1_SPEC,) + TP_TESTING_ROWS
LONG_TP1_ROW = "inkling2-mini-tp1-262k-3090"
# The rows ./setup.sh and merlin serve pick without --profile (one per card count and class).
AUTO_ROWS = TESTING_ROWS + (ADA_TP1_SPEC, "inkling2-mini-tp2-48g-sm89", "inkling2-mini-tp4-48g-sm89")
PCIE_IPC_AR_ENV = "MERLIN_INKLING2_PCIE_IPC_AR"
# The checkpoint's native context: 1M is opt-in on the TP2/TP4 rows (MAXLEN=1048576, KV_BYTES lowered).
NATIVE_CONTEXT = 1048576
# The served default of every TP2 / TP4 row: 1M is an opt-in (MAXLEN=1048576, KV_BYTES lowered).
SERVED_CONTEXT = 262144
IMG_CAP_PX_FLOOR = 8388608
UNTESTED = (
    "Inkling 2 Mini: untested on hardware; KV bytes are boot proposals, "
    "not measured pins. Pool, host-tier restore and swarm qualification pending."
)
TESTING = (
    "Inkling 2 Mini: testing on one RTX 3090 (full-model runs passed; kernel parity "
    "qualification pending); the KV pin is the measured guard budget. Other cards and "
    "layouts, host-tier restore and swarm qualification pending."
)
TESTING_TP = (
    "Inkling 2 Mini: testing on RTX 3090 cards (full-model runs passed; kernel parity "
    "qualification pending); the KV pin is the per-card pin the bench card measured. Other "
    "cards and layouts, host-tier restore and swarm qualification pending."
)


def validate_registry(reg):
    errors = []
    launch = reg.get("launch", {})
    if launch.get("reasoning_effort") != "medium":
        errors.append("Inkling lane effort must default to medium")
    img_cap = launch.get("img_cap_px_default")
    if type(img_cap) is not int or img_cap < IMG_CAP_PX_FLOOR:
        errors.append(
            f"Inkling lane img_cap_px_default must be at least {IMG_CAP_PX_FLOOR} (8 MP)"
        )
    for p in reg["profiles"]:
        s, layout, cap = p.get("serve", {}), p.get("layout", {}), p["capacity"]
        tp = layout.get("tp")
        resident_tp1 = p["id"] in RESIDENT_TP1_ROWS
        # The 262K TP1 testing row alone places expert layers on host memory.
        long_tp1 = p["id"] == LONG_TP1_ROW
        host = bool(s.get("additional_config", {}).get("inkling2_host_expert_layers"))
        if host != long_tp1 or (long_tp1 and tp != 1):
            errors.append(f"{p['id']}: host expert layers belong to {LONG_TP1_ROW} only")
        if p["id"] == TP1_SPEC:
            expected_len = -1
        elif tp in (2, 4):
            expected_len = SERVED_CONTEXT
        else:
            expected_len = 262144 if long_tp1 or p["id"] == ADA_TP1_SPEC else 131072
        expected_seqs = 1 if resident_tp1 or long_tp1 else 8
        guard = s.get("dspark_guard")
        if resident_tp1 and (guard is None or s.get("max_num_batched_tokens") != 512):
            errors.append(f"{p['id']}: expected a DSpark guard budget and chunk 512")
        if p["id"] == ADA_TP1_SPEC and (guard is None or s.get("max_num_batched_tokens") != 2048):
            errors.append(f"{p['id']}: expected a DSpark guard budget and chunk 2048")
        if guard is not None and p["id"] != TP1_SPEC and guard.get("estimate") is not True:
            errors.append(f"{p['id']}: a guard budget not read on a box must be marked estimate")
        if guard is not None:
            errors += guard_pin_errors(p)
        if (tp not in (1, 2, 4) or layout.get("pp") != 1
                or p["match"]["cards"] != tp or s.get("tensor_parallel") != tp):
            errors.append(f"{p['id']}: expected TP1, TP2 or TP4 with PP1")
        # The three 3090 bench-card rows are testing; every other row stays untested. Setup and merlin serve pick
        # AUTO_ROWS by card count (the 48 GB Ada rows as the other lanes' untested 48 GB rows); the rest are named.
        status = "testing" if p["id"] in TESTING_ROWS else "untested"
        if p["status"] != status or p.get("auto_select") is not (p["id"] in AUTO_ROWS):
            errors.append(f"{p['id']}: keep {status} and auto_select {str(p['id'] in AUTO_ROWS).lower()}")
        if (s.get("kv_cache_dtype") != "fp8_e4m3" or s.get("spec_k") != 7
                or s.get("max_num_seqs") != expected_seqs
                or s.get("max_model_len") != expected_len):
            errors.append(f"{p['id']}: invalid FP8/K=7/concurrency/context contract")
        max_images = s.get("max_images_per_prompt")
        if type(max_images) is not int or max_images < 1:
            errors.append(f"{p['id']}: max_images_per_prompt must be a positive integer")
        gate = s.get("kv_tier_seqs", {})
        if (gate.get("max_num_seqs") != 24 or gate.get("status") != "provisional"
                or gate.get("min_gib_per_rank") != s.get("kv_ram_cache_min_gib_per_rank")):
            errors.append(f"{p['id']}: invalid provisional swarm contract")
        if p["id"] in TP_TESTING_ROWS:
            errors += tp_measured_errors(p)
        elif cap.get("estimate") is not True:
            errors.append(f"{p['id']}: untested rows keep capacity marked estimate")
        elif cap.get("engine_truth_pending") is False:
            # Engine figures at the row's own pin: whole pool blocks of the guard reading.
            blocks, pool = cap.get("kv_blocks"), cap.get("pool_tokens")
            block = (guard or {}).get("pool_block_bytes")
            if (type(blocks) is not int or type(pool) is not int or blocks <= 0 or pool <= 0
                    or type(block) is not int or blocks * block != s.get("kv_cache_memory")
                    or cap.get("fit_131k", 0) * 131072 > pool
                    or cap.get("fit_262k", 0) * 262144 > pool):
                errors.append(f"{p['id']}: engine pool figures must match the pin's whole blocks")
        elif (cap.get("engine_truth_pending") is not True
                or any(cap.get(k) != 0 for k in ("pool_tokens", "fit_131k", "fit_262k"))):
            errors.append(f"{p['id']}: do not publish an unmeasured pool as engine truth")
        if "estimated" in cap:
            errors += estimated_pool_errors(p)
        errors += native_context_errors(p)
    return errors


def tp_measured_errors(p):
    """A 3090 TP2 or TP4 row with a bench card: the pool the engine read back at the row's pin, not an
    estimate. Fits are the pool in whole requests of each length; no guard budget (that is the TP1 DSpark guard)."""
    pid, cap, s = p["id"], p["capacity"], p["serve"]
    errors = []
    if cap.get("estimate") is not False or cap.get("engine_truth_pending") is not False:
        errors.append(f"{pid}: a row with a bench card carries a measured capacity (estimate false, engine truth in)")
    pool = cap.get("pool_tokens")
    if type(pool) is not int or pool <= 0:
        errors.append(f"{pid}: pool_tokens must be the engine's positive pool")
    else:
        for key, length in (("fit_131k", 131072), ("fit_262k", 262144)):
            if cap.get(key) != pool // length:
                errors.append(f"{pid}: {key} must be the pool in whole {length}-token requests ({pool // length})")
    if "estimated" in cap or "dspark_guard" in s:
        errors.append(f"{pid}: a measured row carries neither estimated figures nor a TP1 guard budget")
    if "kv_cache_memory" in (s.get("provisional") or []):
        errors.append(f"{pid}: the measured KV pin is no longer provisional")
    return errors


def native_context_errors(p):
    """A TP2 / TP4 row serves 262,144 tokens and states how many native 1,048,576-token requests its pool
    holds (the 1M opt-in note): capacity.fit_1m (an engine reading, with its basis) or capacity.estimated.fit_1m
    (an estimate), in whole requests of the pool. Rows on one card carry neither."""
    pid, cap, s = p["id"], p["capacity"], p["serve"]
    est = cap.get("estimated") or {}
    if p["layout"].get("tp") not in (2, 4):
        if "fit_1m" in cap or "fit_1m" in est:
            return [f"{pid}: fit_1m belongs to TP2 / TP4 rows (the 1M opt-in)"]
        return []
    if "estimated" in cap:
        fit, pool = est.get("fit_1m"), est.get("pool_tokens")
        if ("fit_1m" in cap or type(fit) is not int or type(pool) is not int
                or fit != pool // NATIVE_CONTEXT):
            return [f"{pid}: capacity.estimated.fit_1m must be the estimated pool in whole "
                    f"{NATIVE_CONTEXT}-token requests"]
        if fit < 1:
            return [f"{pid}: the estimated pool does not hold one {NATIVE_CONTEXT}-token request"]
        return []
    fit, pool = cap.get("fit_1m"), cap.get("pool_tokens")
    if type(fit) is not int or fit < 1 or not cap.get("fit_1m_basis"):
        return [f"{pid}: a TP2 / TP4 row needs a positive capacity.fit_1m and its fit_1m_basis (the 1M opt-in note)"]
    if type(pool) is int and pool > 0 and fit != pool // NATIVE_CONTEXT:
        return [f"{pid}: fit_1m must be the pool in whole {NATIVE_CONTEXT}-token requests "
                f"({pool // NATIVE_CONTEXT})"]
    return []


def estimated_pool_errors(p):
    """Sizing estimates for a row with no engine reading: kept apart from the pool
    fields (which stay zero while the engine truth is pending) and checked against the pin."""
    pid, cap, s = p["id"], p["capacity"], p["serve"]
    est = cap["estimated"]
    if cap.get("engine_truth_pending") is not True:
        return [f"{pid}: capacity.estimated is for rows whose engine truth is pending"]
    errors = []
    for key in ("pool_tokens", "fit_131k", "fit_262k"):
        if type(est.get(key)) is not int or est[key] <= 0:
            errors.append(f"{pid}: capacity.estimated.{key} must be a positive integer")
    if not est.get("basis"):
        errors.append(f"{pid}: capacity.estimated needs its basis")
    blocks, block = est.get("kv_blocks"), (s.get("dspark_guard") or {}).get("pool_block_bytes")
    if blocks is not None and (type(blocks) is not int or type(block) is not int
                               or blocks * block != s.get("kv_cache_memory")):
        errors.append(f"{pid}: estimated kv_blocks must be the pin's whole pool blocks")
    return errors


def guard_applies(p):
    """The DSpark TP1 guard (vllm/merlin/dspark_memory.py) sizes every TP1 row: DSpark is the default."""
    return p["layout"]["tp"] == 1


def guard_pin_errors(p):
    """The pin must fit the row's measured DSpark guard budget, rounded down to
    whole pool blocks the way the planner sizes the pool (available // bytes_per_block)."""
    s, pid = p["serve"], p["id"]
    guard = s.get("dspark_guard") or {}
    budget, block, pin = guard.get("budget_bytes"), guard.get("pool_block_bytes"), s.get("kv_cache_memory")
    if not all(type(x) is int and x > 0 for x in (budget, block, pin)):
        return [f"{pid}: dspark_guard needs positive budget_bytes and pool_block_bytes"]
    if pin > budget:
        return [f"{pid}: KV pin {pin} exceeds the DSpark guard budget {budget}"]
    if pin != budget // block * block:
        return [f"{pid}: KV pin {pin} is not the guard budget in whole pool blocks "
                f"({budget // block * block})"]
    return []


def build(L, reg, p, checkpoint, ckpt, env, extra, repo):
    original = dict(env)
    s, lane = p["serve"], reg["launch"]
    notes = [(TESTING if p["id"] == TP1_SPEC else TESTING_TP) if p["status"] == "testing" else UNTESTED]
    tp = p["layout"]["tp"]
    resident_tp1 = p["id"] in RESIDENT_TP1_ROWS
    swarm = L.swarm_requested(env)
    gate = s["kv_tier_seqs"]
    if swarm and not L.swarm_gate(p):
        # The Inkling cap is provisional (unmeasured on this family): --swarm is refused until a row qualifies it.
        raise L.LaunchError(L.swarm_not_qualified(p["id"]), 2)
    raw_tier = (env.get(L.FN_KV_HOST_TIER) or "").strip()
    if swarm and not raw_tier:
        raw_tier = str(gate["min_gib_per_rank"])
    tier = L._whole_knob(
        L.FN_KV_HOST_TIER, raw_tier,
        raw_tier.isascii() and raw_tier.isdigit(), "whole GiB per rank (0 = off)",
    )
    minimum = s["kv_ram_cache_min_gib_per_rank"]
    if (swarm and tier < minimum) or (tier and tier < minimum):
        raise L.LaunchError(
            f"Inkling KV RAM cache needs the provisional {minimum} GiB per rank "
            f"({minimum * tp}g per server); this floor is untested", 2)
    if tier:
        env[L.FN_KV_HOST_TIER] = str(tier)
        notes.append(f"KV RAM cache: {tier} GiB per rank; restore and hit rate untested")
    else:
        env.pop(L.FN_KV_HOST_TIER, None)
    L._kv_tier_gates(original, env)
    census = L._kv_tier_census(original, env)
    if census:
        notes.append(census)
    L._spec_residual_diag(original, env)
    img_cap_px = L._img_cap(env, lane["img_cap_px_default"])
    cap = gate["max_num_seqs"] if swarm else (
        s["max_num_seqs"] if resident_tp1 else 8)
    default_seqs = cap if swarm else s["max_num_seqs"]
    seqs = L._int_knob(env, "SEQS", True, str(default_seqs), 2)
    maxlen = L._knob(env, "MAXLEN", str(s["max_model_len"]), True)
    if maxlen != "-1" or not resident_tp1:
        maxlen = L._int_knob({"MAXLEN": maxlen}, "MAXLEN", True, None, 2)
    chunk = L._int_knob(env, "CHUNK", True, str(s["max_num_batched_tokens"]), 2)
    # Per-row long-prefill cap; unset/blank uses the row, LPT=0 disables it.
    lpt = L._int_knob(env, "LPT", False, str(s.get("long_prefill_token_threshold", 0)), 2)
    pin = L._int_knob(env, "KV_BYTES", True, str(s["kv_cache_memory"]), 2)
    images = L._int_knob(env, "IMAGES", True, str(s["max_images_per_prompt"]), 2)
    if (not all(int(x) > 0 for x in (seqs, chunk, pin, images))
            or (int(maxlen) <= 0 and not (resident_tp1 and maxlen == "-1"))):
        raise L.LaunchError("Positive sizes required; testing TP1 MAXLEN=-1 enables auto-fit", 2)
    if int(seqs) > cap:
        raise L.LaunchError(f"Inkling cap is {cap}", 2)
    if env.get("SPEC") not in (None, "", "dspark", "none"):
        raise L.LaunchError("Inkling uses SPEC=dspark (default) or SPEC=none", 2)
    draft = env.get("SPEC") != "none"
    if (env.get("SPEC_K") or "7") != "7":
        raise L.LaunchError("Inkling DSpark requires SPEC_K=7", 2)
    host_embed = (env.get("VLLM_HOST_EMBED_TABLE") or "1").strip()
    if host_embed != "1":
        raise L.LaunchError("Inkling lane rows require VLLM_HOST_EMBED_TABLE=1", 2)
    env["VLLM_HOST_EMBED_TABLE"] = "1"
    pool_only = (env.get("POOL_ONLY") or "0").strip()
    if pool_only not in ("0", "1"):
        raise L.LaunchError("POOL_ONLY must be 0 or 1", 2)
    if pool_only == "1" and original.get("KV_BYTES"):
        raise L.LaunchError("POOL_ONLY=1 omits the pin; unset KV_BYTES", 2)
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
    required_p2p = p["match"]["p2p"]
    # TP2/TP4 default to P2P=on (the 3090 rows require it); an "any" row (48 GB Ada)
    # also takes P2P=off, which merlin serve sets from the cards' detected peer access.
    default_p2p = "off" if tp == 1 or required_p2p == "off" else "on"
    mode = L._knob(env, "P2P", default_p2p, True)
    if mode not in ("on", "off"):
        raise L.LaunchError(f"P2P must be on or off (got {mode!r})", 2)
    if tp > 1 and required_p2p == "on" and mode != "on":
        raise L.LaunchError(f"P2P={mode}: {p['id']} requires P2P=on", 2)
    if tp > 1 and mode == "off":
        env["NCCL_P2P_DISABLE"] = "1"
        env.pop("VLLM_SKIP_P2P_CHECK", None)
    # The row's env default (registry ROW_INK_SPEED) applies unless the caller exports the name; PCIE_IPC_AR=0 opts out.
    row_ipc_ar = L.R.row_env(p).get(PCIE_IPC_AR_ENV, "")
    raw_ipc_ar = (original.get(PCIE_IPC_AR_ENV) or "").strip() or row_ipc_ar
    if row_ipc_ar and raw_ipc_ar != row_ipc_ar:
        notes.append(f"note: {PCIE_IPC_AR_ENV}={raw_ipc_ar!r} from your environment overrides the {p['id']} row's {PCIE_IPC_AR_ENV}={row_ipc_ar}")
    if raw_ipc_ar not in ("", "0", "1"):
        raise L.LaunchError(f"{PCIE_IPC_AR_ENV} must be 0 or 1", 2)
    # Exported only where it acts: on TP1 or P2P=off it would change the compile key for nothing.
    env.pop(PCIE_IPC_AR_ENV, None)
    if raw_ipc_ar == "1":
        if tp in (2, 4) and mode == "on":
            env[PCIE_IPC_AR_ENV] = "1"
            env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
            env["VLLM_SKIP_P2P_CHECK"] = "1"
            env["NCCL_P2P_LEVEL"] = "SYS"
            env["NCCL_PROTO"] = "Simple"
            if tp == 2:
                notes.append(
                    f"{PCIE_IPC_AR_ENV}=1: FlashInfer PCIe IPC all-reduce enabled "
                    "(TP2: same sums as NCCL except the sign of an exact-zero sum; "
                    "NCCL is the fallback)"
                )
            else:
                notes.append(
                    f"{PCIE_IPC_AR_ENV}=1: FlashInfer PCIe IPC all-reduce enabled "
                    "(TP4: not bitwise vs NCCL, needs separate qualification; "
                    "NCCL is the fallback)"
                )
        elif tp in (2, 4):
            notes.append(
                f"{PCIE_IPC_AR_ENV}=1: forced off because P2P=off "
                "(requires P2P=on; using NCCL without P2P)"
            )
        else:
            notes.append(
                f"{PCIE_IPC_AR_ENV}=1: no-op on TP{tp} (requires P2P-capable TP2/TP4)"
            )
    comm = L._comm_note(inherited, env, mode)
    if comm:
        notes.append(comm)
    env.pop("VLLM_PP_LAYER_PARTITION", None)
    env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    # Off only for byte-pinned rows: an unpinned (POOL_ONLY=1) boot sizes KV
    # from the util fit and must reserve the CUDA graph pool, or TP>1 ranks
    # are left with MiB free and the first sample step's all-gather OOMs.
    # The TP1 guard rows (a dspark_guard pin) keep it on, the unlocked 48 GB Ada TP1 row included.
    estimate = (tp == 1 and s.get("dspark_guard") is not None) or pool_only == "1"
    env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1" if estimate else "0"
    if p["id"] == LONG_TP1_ROW:
        # The 262K pin requires the bounded conv allocator.
        env["VLLM_INKLING2_SCONV_TAIL"] = "1"
    env["VLLM_CACHE_ROOT"], env["TRITON_CACHE_DIR"] = cache, f"{cache}/triton"
    master, dist = L.distributed_ports(port)
    env["MASTER_PORT"], env["VLLM_PORT"] = str(master), str(dist)
    for name in ("VLLM_NO_USAGE_STATS", "DO_NOT_TRACK", "HF_HUB_OFFLINE"):
        env[name] = L._knob(env, name, "1", True)
    tree = env.get("TREE") or None
    if tree:
        env["PYTHONPATH"] = tree + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    reasoning, tool = L._parsers(env, "inkling", "inkling", notes)
    args = [
        "--served-model-name", served,
        "--tensor-parallel-size", str(tp), "--pipeline-parallel-size", "1",
        "--disable-custom-all-reduce", "--dtype", "bfloat16",
        "--quantization", "inkling2", "--kv-cache-dtype", "fp8_e4m3",
        "--block-size", str(s["block_size"]),
        "--max-model-len", maxlen, "--max-num-seqs", seqs,
        "--max-num-batched-tokens", chunk,
        "--gpu-memory-utilization",
        "0.97" if resident_tp1 else str(s.get("gpu_memory_utilization", "0.90")),
        "--enable-prefix-caching", "--enable-chunked-prefill",
        "--limit-mm-per-prompt", f'{{"image":{images},"video":0}}',
        "--mm-processor-cache-gb", "0",
        "--mm-processor-kwargs",
        f'{{"size":{{"longest_edge":{img_cap_px},"shortest_edge":65536}}}}',
        "--enable-prompt-tokens-details", *tool, *reasoning,
        "--default-chat-template-kwargs",
        json.dumps({"reasoning_effort": lane["reasoning_effort"]}),
        "--shutdown-timeout", "60", "--host", host, "--port", port,
    ]
    if lpt is not None and int(lpt) > 0:
        args += ["--long-prefill-token-threshold", lpt]
    if s.get("additional_config"):
        args += ["--additional-config", json.dumps(s["additional_config"])]
    if pool_only == "0":
        args += ["--kv-cache-memory-bytes", pin]
    else:
        notes.append("POOL_ONLY=1: engine profiling boot without a byte pin; record the resolved worker pool")
    if tp > 1:
        args.append("--enable-expert-parallel")
    if draft:
        args += ["--speculative-config", json.dumps({
            "method": "dspark", "model": ckpt, "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic", "kv_cache_dtype": "bfloat16",
        })]
    args += ["--compilation-config", json.dumps({
        "cudagraph_capture_sizes": L.R.capture_sizes_for(int(seqs), 7 if draft else 0),
    })]
    notes.append(f"Concurrency {seqs}; default {s['max_num_seqs']}; cap 8; swarm cap 24 is untested")
    plan = L.Plan(
        MODEL, checkpoint, p, ckpt, env, args, extra, repo, venv, tree, cache,
        L.R.label_text(reg, p), mode, notes=notes, caller_env=original,
    )
    # Inkling serves images: as on the Hy4 vision rows, a prefill cap with
    # --disable-chunked-mm-input can stall an image longer than the cap.
    L._vision_prefill_guard(plan)
    for filename in ("config.json", "hf_quant_config.json", "model.safetensors.index.json"):
        plan.files.append((os.path.join(ckpt, filename), f"Inkling checkpoint missing {filename}"))
    if draft:
        plan.files.append((os.path.join(ckpt, "mtp.safetensors"), "Inkling DSpark needs mtp.safetensors"))
    return plan


def validate_plan(L, plan):
    """Check the final merged flags; Inkling has relative bias, never auto-YaRN."""
    flags = L._flag_values(plan.args + plan.extra)
    for flag, want in (("--kv-cache-dtype", "fp8_e4m3"), ("--dtype", "bfloat16"),
                       ("--quantization", "inkling2")):
        if flags.get(flag) != want:
            raise L.LaunchError(f"Inkling lane requires {flag} {want}", 2)
    # Profiles choose defaults; the checkpoint supports this native limit.
    limit = NATIVE_CONTEXT
    auto = (plan.profile["id"] in RESIDENT_TP1_ROWS
            and flags["--max-model-len"] == "-1")
    length = 1 if auto else L.C.vllm_size(flags["--max-model-len"])
    cap = 24 if L.swarm_requested(plan.caller_env) else 8
    if not 1 <= length <= limit:
        raise L.LaunchError(f"Inkling row context must be in 1..{limit}; no auto-YaRN", 2)
    if not 1 <= int(flags["--max-num-seqs"]) <= cap:
        raise L.LaunchError(f"Inkling row concurrency must be in 1..{cap}", 2)
    if plan.caller_env.get("SPEC") == "none" and any(
            L._speculative_config_arg(arg) is not None for arg in plan.extra):
        raise L.LaunchError("SPEC=none cannot be combined with speculative overrides", 2)
    spec = json.loads(flags.get("--speculative-config", "{}"))
    if not isinstance(spec, dict):
        raise L.LaunchError("Inkling speculative config must be a JSON object", 2)
    if spec and (spec.get("method") != "dspark" or spec.get("num_speculative_tokens") != 7
                 or spec.get("kv_cache_dtype") != "bfloat16"
                 or spec.get("draft_sample_method") != "probabilistic"
                 or spec.get("use_heterogeneous_vocab", False)):
        raise L.LaunchError("Inkling requires DSpark K=7, probabilistic, BF16 KV and full vocabulary", 2)
    for key in ("DRAFT_VOCAB", "REDUCED_DRAFT_VOCAB"):
        if plan.caller_env.get(key):
            raise L.LaunchError("Inkling DSpark uses the full vocabulary", 2)
