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
