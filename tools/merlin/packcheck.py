# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Pre-load rotation provenance for qrecipe packs, using only the standard library.

Trust the builder's QUANT-NOTE and ledger as a pair. qrecipe audits the
packed projections against the transformed source at build time. Here we
check for a misplaced config or swapped expert shards, not hostile manifests
or arbitrary corruption (use the release checksums for full verification).
"""

import hashlib
import json
import re
from pathlib import Path


def _check_layer(root: Path, layer: int, ledger: dict, weights: dict) -> None:
    # qrecipe pack.digest hashes contiguous I32 codes then BF16 scales.
    # Sample expert zero in every layer, including both rotation sites.
    name = f"experts-layer{layer:02d}.safetensors"
    with (root / name).open("rb") as shard:
        size = int.from_bytes(shard.read(8), "little")
        if not 0 < size <= 16 * 1024**2:
            raise ValueError(f"invalid header length in {name}")
        header = json.loads(shard.read(size))
        for part in ("gate", "up", "down"):
            stem = f"model.language_model.layers.{layer}.mlp.experts.0.{part}_proj"
            digest = hashlib.sha256()
            for suffix, dtype in (("weight_packed", "I32"), ("weight_scale", "BF16")):
                key = f"{stem}.{suffix}"
                if weights[key] != name or header[key]["dtype"] != dtype:
                    raise ValueError(f"expected {key} in {name} as {dtype}")
                start, end = header[key]["data_offsets"]
                if not 0 <= start < end or end - start > 8 * 1024**2:
                    raise ValueError(f"invalid tensor range for {key}")
                shard.seek(8 + size + start)
                data = shard.read(end - start)
                if len(data) != end - start:
                    raise ValueError(f"truncated {key} in {name}")
                digest.update(data)
            if digest.hexdigest() != ledger[stem]:
                raise ValueError(f"{stem} weights differ from the rotated build in qrecipe-ledger.json")


def check_rotation(root: Path, cfg: dict, record: dict | None) -> str | None:
    """Return a legacy note, or raise on contradictory build evidence."""
    note_path = root / "QUANT-NOTE.json"
    ledger_path = root / "qrecipe-ledger.json"
    legacy = "MoE rotation not verifiable (no qrecipe build evidence)" if record is not None else None
    has_ledger = ledger_path.exists()
    if not has_ledger and not note_path.exists():
        return legacy
    if has_ledger and not note_path.exists():  # build evidence without its note: fail closed
        raise ValueError("qrecipe-ledger.json is present but QUANT-NOTE.json is missing; keep both build files together")
    # Other quantisers also use QUANT-NOTE.json.
    try:
        note = json.loads(note_path.read_bytes())
    except (OSError, ValueError):
        if not has_ledger:  # another tool's note, or a damaged one, and no ledger to check against
            return legacy
        raise
    if not has_ledger and (not isinstance(note, dict) or note.get("stage") not in ("p3", "r4")):
        return legacy
    rotation = note.get("rotation")
    if rotation is None:
        if record is not None:
            raise ValueError("config requests MoE rotation but QUANT-NOTE.json reports unrotated experts")
        return None
    if record is None:
        raise ValueError("QUANT-NOTE.json reports rotated experts but config.json lacks merlin_moe_rotation")

    count = cfg.get("text_config", cfg)["num_hidden_layers"]
    post = record.get("post", {})
    if (record.get("pre", {}).get("block", 0) != rotation["pre_block"]
            or post.get("block", 0) != rotation["post_block"]
            or (post and (post["tp_max"] != rotation["tp_max"] or post["signs"]["seed"] != rotation["seed"]))):
        raise ValueError("merlin_moe_rotation parameters differ from QUANT-NOTE.json")
    if not 0 < count <= 1024 or record.get("layers", "all") not in ("all", list(range(count))):
        raise ValueError("qrecipe rotated every layer but merlin_moe_rotation layer coverage differs")

    if not has_ledger:  # a published pack may drop the ledger: nothing contradicts the record
        return "MoE rotation not verifiable (no qrecipe-ledger.json)"
    ledger = json.loads(ledger_path.read_bytes())
    weights = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    for layer in range(count):
        _check_layer(root, layer, ledger, weights)
    return None


# One module name per INT8-activation switch, as the pack's config spells it
MUSE_INT8_SWITCHES = {
    "MERLIN_MUSE_INT8_ACT_MLP": ("MLP", ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")),
    "MERLIN_MUSE_INT8_ACT_ATTN": ("attention", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                                "self_attn.gate_proj", "self_attn.o_proj")),
    "MERLIN_MUSE_INT8_ACT_HEAD": ("output head", ("lm_head",)),
}


# The Muse Glimmer pack that ships: the only place in the code that spells it (release/download-sizes.json has its repository).
MUSE_PACK_NAME = "Muse-Glimmer-1.5-30B-W4A16-Merlin"


def muse_pack_gap(cfg: dict) -> str | None:
    """Why this isn't the Muse Glimmer pack the rows are sized for (INT4 MLP, attention and output head, symmetric, groups of
    128, with the record of its input rotations), or None. Another pack's weights don't fit beside the rows' KV pools."""
    quant = next(iter(_muse_quant_configs(cfg) or []), None)
    if not quant:
        return "its weights are not quantised"
    for switch, (part, modules) in MUSE_INT8_SWITCHES.items():
        if why := muse_int8_act_gap(cfg, switch):
            return why.replace("this pack's ", "its ")
        name = modules[0] if modules[0] == "lm_head" else f"model.language_model.layers.0.{modules[0]}"
        bits = next(g["weights"]["num_bits"] for g in quant["config_groups"].values() if _muse_target(g.get("targets"), name))
        if bits != 4:
            return f"its {part} is INT{bits}"
    return muse_lost_rotation(cfg)


ATTN_HEAD_ROT_KEY = "merlin_attn_head_rotation"


def muse_lost_rotation(cfg: dict) -> str | None:
    """A Muse Glimmer pack of this kind has two records of its input rotations, for the MLP and for attention and head. With one
    of them gone from config.json it loads cleanly and answers wrongly: which one is missing, or None."""
    quant = next(iter(_muse_quant_configs(cfg) or []), None) or {}
    int4_head_or_attention = any(_muse_target(g.get("targets"), name) for g in (quant.get("config_groups") or {}).values()
                                 for name in ("lm_head", "model.language_model.layers.0.self_attn.q_proj"))
    if not int4_head_or_attention and ATTN_HEAD_ROT_KEY not in quant:
        return None  # another kind of pack
    lost = [k for k in (DENSE_ROT_KEY, ATTN_HEAD_ROT_KEY) if not isinstance(quant.get(k), dict)]
    return f"config.json lacks {' and '.join(lost)}, the record of its input rotations" if lost else None


def _muse_target(targets: object, name: str) -> bool:
    for t in targets if isinstance(targets, list) else ():
        if not isinstance(t, str):
            continue
        if t.startswith("re:"):
            try:
                hit = re.match(t[3:], name)
            except re.error:
                hit = None
        else:
            hit = t == name or name.endswith("." + t) or (t == "Linear" and name != "lm_head")
        if hit:
            return True
    return False


def muse_int8_act_gap(cfg: dict, switch: str) -> str | None:
    """Why a Muse Glimmer pack can't run ``switch`` (INT8 activations need symmetric INT4 or INT8 weights in groups of
    128, vllm/merlin/muse_glimmer_quant.py), or None. The engine checks every layer again while it loads them."""
    part, modules = MUSE_INT8_SWITCHES[switch]
    quant = next(iter(_muse_quant_configs(cfg) or []), None) or {}
    groups = [g for g in (quant.get("config_groups") or {}).values() if isinstance(g, dict)]
    for module in modules:
        name = module if module == "lm_head" else f"model.language_model.layers.0.{module}"
        group = next((g for g in groups if _muse_target(g.get("targets"), name)), None)
        if group is None or _muse_target(quant.get("ignore"), name):
            return f"this pack's {part} is BF16"
        w = group.get("weights") or {}
        if (w.get("num_bits") not in (4, 8) or w.get("type", "int") != "int" or w.get("symmetric") is not True
                or w.get("strategy") != "group" or w.get("group_size") != 128 or w.get("actorder")):
            return (f"this pack's {part} has another weight format ({w.get('num_bits')} bits {w.get('type', 'int')}, "
                    f"strategy {w.get('strategy')}, group size {w.get('group_size')}, symmetric {w.get('symmetric')}, "
                    f"actorder {w.get('actorder')})")
        if group.get("input_activations"):
            return f"this pack's config sets input_activations for its {part} itself"
    return None


DENSE_ROT_KEY = "merlin_dense_rotation"


def _muse_quant_configs(cfg: dict) -> list[dict] | None:
    """The quantization_config blocks of a Muse Glimmer config in the order the engine reads them; None: not Muse."""
    levels = (cfg, cfg.get("text_config") or {})
    if not any(str(c.get("model_type") or "").startswith("muse_glimmer") for c in levels):
        return None
    return [c["quantization_config"] for c in levels if isinstance(c.get("quantization_config"), dict)]


def dense_rotation_record(cfg: dict) -> dict | None:
    return next((q[DENSE_ROT_KEY] for q in _muse_quant_configs(cfg) or [] if DENSE_ROT_KEY in q), None)


def check_dense_rotation(root: Path, cfg: dict) -> str | None:
    """Muse Glimmer packs: the build note and quantization_config.merlin_dense_rotation must agree.

    A rotated pack served without its record loads cleanly and answers wrongly, and the engine cannot see it. Returns
    a note when a quantised pack has no build note to check, or raises on contradictory build evidence."""
    configs = _muse_quant_configs(cfg)
    if configs is None:
        return None
    record = dense_rotation_record(cfg)
    unknown = "dense rotation not verifiable (no QUANT-NOTE.json from the Muse builder)" if configs else None
    note_path = root / "QUANT-NOTE.json"
    if not note_path.exists():
        return unknown
    try:
        note = json.loads(note_path.read_bytes())
    except ValueError:
        if not configs:
            return None
        raise ValueError("QUANT-NOTE.json is damaged, so this quantised pack's rotation cannot be checked") from None
    rotation = note.get("rotation") if isinstance(note, dict) else None
    ours = isinstance(rotation, dict) and {"pre_block", "post_block", "tp_max", "seed"} <= rotation.keys()
    if not ours and not (isinstance(note, dict) and note.get("stage") == "muse-r5new"):
        return unknown  # other quantisers also use QUANT-NOTE.json
    if rotation is None:
        if record is not None:
            raise ValueError(f"config requests {DENSE_ROT_KEY} but QUANT-NOTE.json reports an unrotated MLP")
        return None
    if record is None:
        raise ValueError(f"QUANT-NOTE.json reports a rotated MLP but config.json lacks {DENSE_ROT_KEY}")
    post = record.get("post") or {}
    if ((record.get("pre") or {}).get("block", 0) != rotation["pre_block"]
            or post.get("block", 0) != rotation["post_block"]
            or (post and (post["tp_max"] != rotation["tp_max"] or post["signs"]["seed"] != rotation["seed"]))):
        raise ValueError(f"{DENSE_ROT_KEY} parameters differ from QUANT-NOTE.json")
    count = (cfg.get("text_config") or cfg)["num_hidden_layers"]
    if record.get("layers", "all") not in ("all", list(range(count))):
        raise ValueError(f"the build rotated every layer but {DENSE_ROT_KEY} layer coverage differs")
    return None
