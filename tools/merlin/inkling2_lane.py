# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling 2 Mini launch plans; stdlib only, no host probes or engine imports."""

import json
import os
import sys


MODEL = "inkling2-mini"
TP1_SPEC = "inkling2-mini-tp1-spec-3090"
ADA_TP1_SPEC = "inkling2-mini-tp1-spec-48g-sm89"
RESIDENT_TP1_ROWS = (TP1_SPEC,)
# The two multi-card 3090 rows with release bench cards (2026-11-27); the one-card row above is the third.
TP_TESTING_ROWS = ("inkling2-mini-tp2-3090", "inkling2-mini-tp4-3090")
TESTING_ROWS = (TP1_SPEC,) + TP_TESTING_ROWS
# The only rows whose swarm cap may be anything but provisional (open to --swarm); every other row refuses it.
SWARM_UNTESTED_ROWS = TP_TESTING_ROWS
SWARM_TESTED_ROWS = ("inkling2-mini-tp4-3090", "inkling2-mini-tp2-3090")  # 24 agents ran to the end on both (two cards: 2026-12-29)
LONG_TP1_ROW = "inkling2-mini-tp1-262k-3090"
# The no-P2P siblings of the two multi-card 3090 rows: the same layout and pin with the interconnect off (NCCL), untested.
NOP2P_ROWS = tuple(f"{r}-nop2p" for r in TP_TESTING_ROWS)
# The named-only 16-seat variants of the same two rows: the same pin and words with max_num_seqs 16, untested.
SEATS16_ROWS = tuple(f"{r}-seats16" for r in TP_TESTING_ROWS)
SEATS16 = 16
# The rows ./setup.sh and merlin serve pick without --profile (one per card count and class; a P2P-off host gets the -nop2p row).
AUTO_ROWS = TESTING_ROWS + (ADA_TP1_SPEC, "inkling2-mini-tp2-48g-sm89", "inkling2-mini-tp4-48g-sm89")
PCIE_IPC_AR_ENV = "MERLIN_INKLING2_PCIE_IPC_AR"
# PyTorch joins freed blocks that lie side by side. Without it each larger picture takes a new set of blocks, none of them fits the
# next size, and the free memory falls until PyTorch gives everything back. No P2P path of this lane shares PyTorch's own memory
# (--disable-custom-all-reduce below).
ALLOC_ENV, ALLOC_VALUE = "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
PINNED_UVA_EXACT_ENV = "MERLIN_PINNED_UVA_EXACT"
# Calibrated FP8 KV scales: the launcher word and the engine knob it sets. Unset = unit scale, nothing changes.
KV_SCALES_WORD = "KV_SCALES"
KV_SCALES_ENV = "MERLIN_INKLING2_KV_SCALES"
KV_SCALES_MODULE = "vllm/merlin/inkling2_kv_scales.py"
# The checkpoint's native context, the served default of every TP2 / TP4 row (it superseded the earlier 262K
# default: the served pins now hold 1M with the image floor).
NATIVE_CONTEXT = 1048576
SERVED_CONTEXT = NATIVE_CONTEXT
# The documented override: MAXLEN=262144 on any TP2 / TP4 row. A host-tier boot no longer needs it: the ring block tables
# stay on with the tier (keeps_sconv_tail), so the 1M default serves with the tier on.
OVERRIDE_CONTEXT = 262144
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
# The provisional note of a row with a bench card: its KV pin is measured, only the host KV tier minimum is still provisional.
MEASURED_PIN_BASIS = ("The KV pin is measured (bench card); the host KV tier minimum per rank is still a provisional "
                      "starting allocation.")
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
        expected_seqs = 1 if resident_tp1 or long_tp1 else SEATS16 if p["id"] in SEATS16_ROWS else 8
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
        if (gate.get("max_num_seqs") != 24
                or gate.get("status") not in (("provisional", "untested") + (("tested",) if p["id"] in SWARM_TESTED_ROWS else ())
                                         if p["id"] in SWARM_UNTESTED_ROWS else ("provisional",))
                or gate.get("min_gib_per_rank") != s.get("kv_ram_cache_min_gib_per_rank")):
            errors.append(f"{p['id']}: invalid provisional swarm contract")
        if p["id"] in TESTING_ROWS:
            errors += measured_pin_errors(p)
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
    errors += ada_sibling_errors(reg)
    errors += row_flip_errors(reg)
    return errors


# The 48 GB Ada TP2 / TP4 rows are untested estimates that take their 3090 siblings' launch words.
ADA_SIBLINGS = {"inkling2-mini-tp2-48g-sm89": "inkling2-mini-tp2-3090", "inkling2-mini-tp4-48g-sm89": "inkling2-mini-tp4-3090"}
SIBLING_WORDS = ("long_prefill_token_threshold", "max_num_batched_tokens", "max_model_len", "max_num_seqs", "max_images_per_prompt")


# Row words a sibling may lack: measured on the 3090 row only, so its Ada and 16-seat siblings start without them.
OWN_ROW_WORDS = ("MERLIN_KV_PROMPT_TAIL_TOKENS",)


def _shared_env(p):
    return {k: v for k, v in (p.get("env") or {}).items() if k not in OWN_ROW_WORDS}


def ada_sibling_errors(reg):
    by_id = {p["id"]: p for p in reg["profiles"]}
    errors = []
    for ada, sib in ADA_SIBLINGS.items():
        if ada not in by_id or sib not in by_id:
            continue
        a, b = by_id[ada], by_id[sib]
        if _shared_env(a) != _shared_env(b):
            errors.append(f"{ada}: env must equal its 3090 sibling {sib}'s ({b.get('env')})")
        for key in SIBLING_WORDS:
            if a["serve"].get(key) != b["serve"].get(key):
                errors.append(f"{ada}: serve.{key} must equal its 3090 sibling {sib}'s ({b['serve'].get(key)})")
    return errors


def row_flip_errors(reg):
    """The no-P2P and 16-seat rows: a -nop2p row is its 3090 sibling with the interconnect off (match.p2p off, no env: the PCIe all-reduce word
    needs peer access) and a -seats16 row is its sibling with max_num_seqs 16 (match.p2p on, the sibling's env); every other launch
    word equals the sibling's."""
    by_id = {p["id"]: p for p in reg["profiles"]}
    errors = []
    for rows, flip in ((NOP2P_ROWS, "nop2p"), (SEATS16_ROWS, "seats16")):
        for pid in rows:
            sib_id = pid[:-len(flip) - 1]
            if pid not in by_id or sib_id not in by_id:
                errors.append(f"{pid}: the row and its sibling {sib_id} must both be in the registry")
                continue
            a, b = by_id[pid], by_id[sib_id]
            want_p2p = "off" if flip == "nop2p" else "on"
            if a["match"].get("p2p") != want_p2p:
                errors.append(f"{pid}: match.p2p must be {want_p2p}")
            if flip == "nop2p" and PCIE_IPC_AR_ENV in (a.get("env") or {}):
                errors.append(f"{pid}: a no-P2P row may not set {PCIE_IPC_AR_ENV} (needs peer access)")
            if flip == "seats16" and _shared_env(a) != _shared_env(b):
                errors.append(f"{pid}: env must equal its sibling {sib_id}'s ({b.get('env')})")
            for key in SIBLING_WORDS + ("kv_cache_memory", "kv_cache_dtype", "spec_k", "block_size"):
                if key == "max_num_seqs" and flip == "seats16":
                    continue
                if a["serve"].get(key) != b["serve"].get(key):
                    errors.append(f"{pid}: serve.{key} must equal its sibling {sib_id}'s ({b['serve'].get(key)})")
            if a["layout"] != b["layout"] or a.get("cuda_visible_devices") != b.get("cuda_visible_devices"):
                errors.append(f"{pid}: layout and cuda_visible_devices must equal its sibling {sib_id}'s")
            if a.get("auto_select") is not False or a.get("named_only") is not True:
                errors.append(f"{pid}: a {flip} row is named-only (auto_select false, named_only true: no automatic path picks it)")
    return errors


def tp_measured_errors(p):
    """A 3090 TP2 or TP4 row with a bench card: the pool the engine read back at the row's pin, not an
    estimate. A fit may not exceed the pool in whole requests of its length (the fixed sliding-window and conv
    part of a request takes more than that at 131,072 tokens; the exact figure is the engine replay in
    tests/merlin_cpu/test_registry_fit_engine_replay.py); no guard budget (that is the TP1 DSpark guard)."""
    pid, cap, s = p["id"], p["capacity"], p["serve"]
    errors = []
    if cap.get("estimate") is not False or cap.get("engine_truth_pending") is not False:
        errors.append(f"{pid}: a row with a bench card carries a measured capacity (estimate false, engine truth in)")
    pool = cap.get("pool_tokens")
    if type(pool) is not int or pool <= 0:
        errors.append(f"{pid}: pool_tokens must be the engine's positive pool")
    else:
        for key, length in (("fit_131k", 131072), ("fit_262k", 262144)):
            if type(cap.get(key)) is not int or cap[key] > pool // length:
                errors.append(f"{pid}: {key} must be an integer not above the pool in whole {length}-token requests ({pool // length})")
    if "estimated" in cap or "dspark_guard" in s:
        errors.append(f"{pid}: a measured row carries neither estimated figures nor a TP1 guard budget")
    return errors


def measured_pin_errors(p):
    """A row with a bench card (TP1 spec, TP2, TP4 on the 3090): the pin is the measured one, so neither the provisional
    list nor its note may present it as provisional (doctor and serve print that note as a WARN at every start)."""
    s, errors = p["serve"], []
    if "kv_cache_memory" in (s.get("provisional") or []):
        errors.append(f"{p['id']}: the measured KV pin is no longer provisional")
    if s.get("provisional") and s.get("provisional_basis") != MEASURED_PIN_BASIS:
        errors.append(f"{p['id']}: a bench-card row's provisional note says the KV pin is measured ({MEASURED_PIN_BASIS!r})")
    return errors


def native_context_errors(p):
    """A TP2 / TP4 row serves the native 1,048,576 tokens and states how many such requests its pool holds
    (the 1M default's note): capacity.fit_1m (an engine reading, with its basis) or capacity.estimated.fit_1m
    (an estimate), in whole requests of the pool. Rows on one card carry neither."""
    pid, cap, s = p["id"], p["capacity"], p["serve"]
    est = cap.get("estimated") or {}
    if p["layout"].get("tp") not in (2, 4):
        if "fit_1m" in cap or "fit_1m" in est:
            return [f"{pid}: fit_1m belongs to TP2 / TP4 rows (the 1M default)"]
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
        return [f"{pid}: a TP2 / TP4 row needs a positive capacity.fit_1m and its fit_1m_basis (the 1M default's note)"]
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


# inkswarm-defaults (INKSWARM24 box arm F): the 12 host-tier step-cost switches the engine reads (default off in
# vllm/merlin/envs.py, which stays so for every other lane). An Inkling plan with the KV RAM cache on (--swarm, or a
# --kv-ram-cache / MERLIN_KV_HOST_TIER_GIB > 0) exports each as 1 unless the caller exports it (0 wins; blank = unset).
HOST_TIER_STEP_COST_WORDS = (
    "MERLIN_KV_TIER_GC_FREEZE",  # vllm/merlin/kv_host_tier_gc.py:49
    "MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD",  # vllm/merlin/kv_host_tier_writeback.py:309
    "MERLIN_KV_TIER_FAMILY_LOOKUP",  # vllm/merlin/kv_tier_lookup.py:552
    "MERLIN_KV_TIER_DIRTY_VICTIMS",  # vllm/merlin/kv_host_tier_writeback.py:700
    "MERLIN_KV_TIER_WALK_HUB_DIRTY",  # vllm/merlin/kv_host_tier_writeback.py:701
    "MERLIN_KV_TIER_INCR_CANDIDATES",  # vllm/merlin/kv_host_tier_units.py:420
    "MERLIN_KV_TIER_EVENT_SELECT_SKIP",  # vllm/merlin/kv_host_tier_writeback.py:703
    "MERLIN_KV_TIER_SCONV_SHARED_BOUNDARIES",  # vllm/merlin/kv_alloc_fast.py:80
    "MERLIN_KV_TIER_SCONV_ALLOC_PLAN",  # vllm/merlin/kv_alloc_fast.py:84
    "MERLIN_KV_TIER_RELEASE_FAST",  # vllm/merlin/kv_alloc_fast.py:88
    "MERLIN_KV_TIER_RUNNING_FAMILY_ALLOC",  # vllm/merlin/kv_alloc_fast.py:92
    "MERLIN_KV_TIER_TWIN_SHADOW",  # vllm/v1/core/kv_tier_state.py (a duplicate block is not copied twice)
)


def build(L, reg, p, checkpoint, ckpt, env, extra, repo):
    original = dict(env)
    s, lane = p["serve"], reg["launch"]
    notes = [(TESTING if p["id"] == TP1_SPEC else TESTING_TP) if p["status"] == "testing" else UNTESTED]
    tp = p["layout"]["tp"]
    resident_tp1 = p["id"] in RESIDENT_TP1_ROWS
    swarm = L.swarm_requested(env)
    gate = s["kv_tier_seqs"]
    if swarm and not L.swarm_gate(p):
        # A provisional Inkling cap is unmeasured on this family: --swarm is refused until the row's cap is untested (INKSWARM24) or qualified.
        raise L.ConfigRefusal(L.swarm_not_qualified(p["id"]))
    raw_tier = (env.get(L.FN_KV_HOST_TIER) or "").strip()
    if swarm and not raw_tier:
        raw_tier = str(gate["min_gib_per_rank"])
    tier = L._whole_knob(
        L.FN_KV_HOST_TIER, raw_tier,
        raw_tier.isascii() and raw_tier.isdigit(), "whole GiB per rank (0 = off)",
    )
    minimum = s["kv_ram_cache_min_gib_per_rank"]
    if (swarm and tier < minimum) or (tier and tier < minimum):
        raise L.ConfigRefusal(
            f"Inkling KV RAM cache needs the provisional {minimum} GiB per rank "
            f"({minimum * tp}g per server); this floor is untested")
    if tier:
        env[L.FN_KV_HOST_TIER] = str(tier)
        notes.append(f"KV RAM cache: {tier} GiB per rank; restore and hit rate untested")
    else:
        env.pop(L.FN_KV_HOST_TIER, None)
    L._kv_tier_gates(original, env)
    if tier:  # inkswarm-defaults (INKSWARM24): the host tier's step-cost fixes ship on; the engine defaults stay off
        on = [k for k in HOST_TIER_STEP_COST_WORDS if not (original.get(k) or "").strip()]
        env.update(dict.fromkeys(on, "1"))
        if on:
            notes.append(f"KV RAM cache step-cost fixes on by default ({len(on)} of {len(HOST_TIER_STEP_COST_WORDS)} switches); "
                         "export a word as 0 to turn it off")
    census = L._kv_tier_census(original, env)
    if census:
        notes.append(census)
    L._spec_residual_diag(original, env)
    img_cap_px = L._img_cap(env, lane["img_cap_px_default"])
    row_cap = max(8, int(s["max_num_seqs"]))  # the scheduler cap: 8, or 16 on the -seats16 rows
    cap = gate["max_num_seqs"] if swarm else (s["max_num_seqs"] if resident_tp1 else row_cap)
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
        raise L.ConfigRefusal("Positive sizes required; testing TP1 MAXLEN=-1 enables auto-fit")
    if int(seqs) > cap:
        raise L.ConfigRefusal(f"Inkling cap is {cap}")
    if env.get("SPEC") not in (None, "", "dspark", "none"):
        raise L.ConfigRefusal("Inkling uses SPEC=dspark (default) or SPEC=none")
    draft = env.get("SPEC") != "none"
    if (env.get("SPEC_K") or "7") != "7":
        raise L.ConfigRefusal("Inkling DSpark requires SPEC_K=7")
    host_embed = (env.get("VLLM_HOST_EMBED_TABLE") or "1").strip()
    if host_embed != "1":
        raise L.ConfigRefusal("Inkling lane rows require VLLM_HOST_EMBED_TABLE=1")
    env["VLLM_HOST_EMBED_TABLE"] = "1"
    pool_only = (env.get("POOL_ONLY") or "0").strip()
    if pool_only not in ("0", "1"):
        raise L.ConfigRefusal("POOL_ONLY must be 0 or 1")
    if pool_only == "1" and original.get("KV_BYTES"):
        raise L.ConfigRefusal("POOL_ONLY=1 omits the pin; unset KV_BYTES")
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
        raise L.ConfigRefusal(f"P2P must be on or off (got {mode!r})")
    if tp > 1 and required_p2p == "on" and mode != "on":
        raise L.ConfigRefusal(f"P2P={mode}: {p['id']} requires P2P=on")
    if tp > 1 and required_p2p == "off" and mode != "off":
        raise L.ConfigRefusal(f"P2P={mode}: {p['id']} requires P2P=off (the P2P rows are inkling2-mini-tp{tp}-3090 and -seats16)")
    if tp > 1 and mode == "off":
        env["NCCL_P2P_DISABLE"] = "1"
        env.pop("VLLM_SKIP_P2P_CHECK", None)
    # The row's env default (registry ROW_INK_SPEED) applies unless the caller exports the name; PCIE_IPC_AR=0 opts out.
    row_ipc_ar = L.R.row_env(p).get(PCIE_IPC_AR_ENV, "")
    raw_ipc_ar = (original.get(PCIE_IPC_AR_ENV) or "").strip() or row_ipc_ar
    if row_ipc_ar and raw_ipc_ar != row_ipc_ar:
        notes.append(f"note: {PCIE_IPC_AR_ENV}={raw_ipc_ar!r} from your environment overrides the {p['id']} row's {PCIE_IPC_AR_ENV}={row_ipc_ar}")
    if raw_ipc_ar not in ("", "0", "1"):
        raise L.ConfigRefusal(f"{PCIE_IPC_AR_ENV} must be 0 or 1")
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
    # Row env host-RAM exact-size pinned UVA allocator; a non-blank caller value wins (0 opts out).
    row_exact = L.R.row_env(p).get(PINNED_UVA_EXACT_ENV, "")
    raw_exact = (original.get(PINNED_UVA_EXACT_ENV) or "").strip() or row_exact
    if row_exact and raw_exact != row_exact:
        notes.append(f"note: {PINNED_UVA_EXACT_ENV}={raw_exact!r} from your environment overrides the {p['id']} row's {PINNED_UVA_EXACT_ENV}={row_exact}")
    if raw_exact not in ("", "0", "1"):
        raise L.ConfigRefusal(f"{PINNED_UVA_EXACT_ENV} must be 0 or 1")
    if raw_exact:
        env[PINNED_UVA_EXACT_ENV] = raw_exact
    else:
        env.pop(PINNED_UVA_EXACT_ENV, None)
    if not (original.get(ALLOC_ENV) or "").strip():  # a caller's own setting stays as it is
        if L._names_connector(extra):  # the engine refuses the two together (vllm/config/vllm.py)
            env.pop(ALLOC_ENV, None)
            notes.append(f"note: {ALLOC_ENV} is left unset because --kv-transfer-config names a KV connector; "
                         "large pictures of different sizes in a row can then leave less GPU memory free")
        else:
            env[ALLOC_ENV] = ALLOC_VALUE
    # Row env prompt tail: pages kept for a second question on the same text; a caller's value wins, 0 turns it off.
    tail_env = L.R.ROW_INK_TAIL
    row_tail = L.R.row_env(p).get(tail_env, "")
    if row_tail:
        mine = (original.get(tail_env) or "").strip()
        if mine and mine != row_tail:
            notes.append(f"note: {tail_env}={mine!r} from your environment overrides the {p['id']} row's {tail_env}={row_tail}")
        env[tail_env] = mine or row_tail
    # KV_SCALES=<sidecar> (or the engine knob itself) turns on the calibrated FP8 KV scales; host_phase checks the
    # sidecar's provenance against the checkpoint (check_kv_scales). Unset keeps the plan byte-identical.
    raw_scales = (original.get(KV_SCALES_WORD) or original.get(KV_SCALES_ENV) or "").strip()
    env.pop(KV_SCALES_ENV, None)
    env.pop(KV_SCALES_WORD, None)  # a launcher word, not the engine's
    scales_file = None
    if raw_scales:
        scales_file = L._abs(raw_scales, os.getcwd())
        env[KV_SCALES_ENV] = scales_file
        notes.append(f"KV scales: calibrated FP8 KV scales from {scales_file}; untested until its box A/B against unit scale passes")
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
        "cudagraph_capture_sizes": L.R.start_sizes(int(seqs), int(s["max_num_seqs"]), 7 if draft else 0),
    })]
    notes.append(f"Concurrency {L._flag_values(extra).get('--max-num-seqs', seqs)}; default {s['max_num_seqs']}; cap {row_cap}; swarm cap 24 is {'tested' if gate.get('status') == 'tested' else 'untested'}")
    plan = L.Plan(
        MODEL, checkpoint, p, ckpt, env, args, extra, repo, venv, tree, cache,
        L.R.label_text(reg, p), mode, notes=notes, caller_env=original,
    )
    # Inkling serves images: as on the Hy4 vision rows, a prefill cap with
    # --disable-chunked-mm-input can stall an image longer than the cap.
    L._vision_prefill_guard(plan)
    for filename in ("config.json", "hf_quant_config.json", "model.safetensors.index.json"):
        plan.files.append((os.path.join(ckpt, filename), f"Inkling checkpoint missing {filename}"))
    if scales_file:
        plan.files.append((scales_file, f"{KV_SCALES_WORD}={scales_file}: no such KV scales file (tools/inkling2_kv_calibrate.py writes it)"))
    if draft:
        plan.files.append((os.path.join(ckpt, "mtp.safetensors"), "Inkling DSpark needs mtp.safetensors"))
    return plan


def validate_plan(L, plan):
    """Check the final merged flags; Inkling has relative bias, never auto-YaRN."""
    flags = L._flag_values(plan.args + plan.extra)
    for flag, want in (("--kv-cache-dtype", "fp8_e4m3"), ("--dtype", "bfloat16"),
                       ("--quantization", "inkling2")):
        if flags.get(flag) != want:
            raise L.ConfigRefusal(f"Inkling lane requires {flag} {want}")
    # Profiles choose defaults; the checkpoint supports this native limit.
    limit = NATIVE_CONTEXT
    auto = (plan.profile["id"] in RESIDENT_TP1_ROWS
            and flags["--max-model-len"] == "-1")
    length = 1 if auto else L.C.vllm_size(flags["--max-model-len"])
    cap = 24 if L.swarm_requested(plan.caller_env) else max(8, int(plan.profile["serve"]["max_num_seqs"]))
    if not 1 <= length <= limit:
        raise L.ConfigRefusal(f"Inkling row context must be in 1..{limit}; no auto-YaRN")
    if not 1 <= int(flags["--max-num-seqs"]) <= cap:
        raise L.ConfigRefusal(f"Inkling row concurrency must be in 1..{cap}")
    if plan.caller_env.get("SPEC") == "none" and any(
            L._speculative_config_arg(arg) is not None for arg in plan.extra):
        raise L.ConfigRefusal("SPEC=none cannot be combined with speculative overrides")
    spec = json.loads(flags.get("--speculative-config", "{}"))
    if not isinstance(spec, dict):
        raise L.ConfigRefusal("Inkling speculative config must be a JSON object")
    if spec and (spec.get("method") != "dspark" or spec.get("num_speculative_tokens") != 7
                 or spec.get("kv_cache_dtype") != "bfloat16"
                 or spec.get("draft_sample_method") != "probabilistic"
                 or spec.get("use_heterogeneous_vocab", False)):
        raise L.ConfigRefusal("Inkling requires DSpark K=7, probabilistic, BF16 KV and full vocabulary")
    for key in ("DRAFT_VOCAB", "REDUCED_DRAFT_VOCAB"):
        if plan.caller_env.get(key):
            raise L.ConfigRefusal("Inkling DSpark uses the full vocabulary")


def _scales_module(L, plan):
    """``vllm/merlin/inkling2_kv_scales.py`` loaded by path: stdlib only, so the launcher needs no engine import."""
    import importlib.util

    path = os.path.join(str(plan.repo), KV_SCALES_MODULE)
    spec = importlib.util.spec_from_file_location("inkling2_kv_scales", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_kv_scales(L, plan):
    """Refuse a KV scale sidecar that does not belong to this checkpoint (a host check: it reads the weight files'
    sizes). The engine repeats the check at load; this one fails before the weights are read. A TP difference
    only warns."""
    path = plan.env.get(KV_SCALES_ENV)
    if not path:
        return
    mod = _scales_module(L, plan)
    try:
        sc = mod.load_sidecar(path)
        warnings = mod.check_provenance(sc, plan.ckpt, "fp8_e4m3", plan.profile["layout"]["tp"])
    except mod.KVScalesError as e:
        raise L.LaunchError(f"{KV_SCALES_WORD}: {e}", 1) from None
    for w in warnings:
        print(f"WARN {KV_SCALES_WORD}: {w}", file=sys.stderr)
