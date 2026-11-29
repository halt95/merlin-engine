#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Prepare a local checkpoint without changing its source; never downloads or launches.
Body quantisation is a separate, separately reviewed step.
--ple-fp8 converts
only BF16/FP16/FP32 PLE tables, using ONE scale per logical table across its shards.
No READY here is evidence of model quality or hardware qualification.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import shutil
import struct

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = runpy.run_path(str(ROOT / "vllm/merlin/qwen4_contract.py"))
MANIFEST = "day0-manifest.json"
PLE = re.compile(r"(.+\.ple\.ple_embedding\.ngram_embedding)(?:\.shard_[0-9]+)?\.weight$")
BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2, "BF16": 2,
         "F16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8,
         "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def member(root, name):
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
        raise ValueError(f"unsafe checkpoint path: {name!r}")
    return root / p


def header(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"truncated safetensors: {path}")
        size = struct.unpack("<Q", raw)[0]
        if not 2 <= size <= 64 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header length: {path}")
        h = json.loads(stream.read(size))
    intervals = []
    data_size = Path(path).stat().st_size - 8 - size
    for key, desc in h.items():
        if key == "__metadata__":
            continue
        a, b = desc["data_offsets"]
        shape = desc["shape"]
        if any(type(n) is not int or n < 0 for n in shape):
            raise ValueError(f"invalid shape for {key}")
        width = BYTES.get(desc["dtype"])
        if width is None or not 0 <= a <= b <= data_size or b - a != math.prod(shape) * width:
            raise ValueError(f"invalid tensor payload for {key}")
        intervals.append((a, b))
    end = 0
    for a, b in sorted(intervals):
        if a != end:
            raise ValueError(f"gapped or overlapping tensor payloads: {path}")
        end = b
    if end != data_size:
        raise ValueError(f"unclaimed safetensors payload: {path}")
    return h, 8 + size


def index(root):
    path = root / "model.safetensors.index.json"
    if path.is_file():
        wm = read_json(path)["weight_map"]
    else:
        h, _ = header(root / "model.safetensors")
        wm = {k: "model.safetensors" for k in h if k != "__metadata__"}
    if not isinstance(wm, dict) or not wm:
        raise ValueError("empty weight map")
    grouped = {}
    for key, filename in wm.items():
        member(root, filename)
        grouped.setdefault(filename, set()).add(key)
    if {p.relative_to(root).as_posix() for p in root.rglob("*.safetensors")} != set(grouped):
        raise ValueError("weight index and checkpoint shard files disagree")
    for filename, keys in grouped.items():
        h, _ = header(member(root, filename))
        if set(h) - {"__metadata__"} != keys:
            raise ValueError(f"index/header mismatch: {filename}")
    return wm


def chunks(path, key):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as stream:
        view = stream.get_slice(key)
        shape = view.get_shape()
        rows = max(1, 1048576 // max(1, math.prod(shape[1:])))
        for start in range(0, shape[0], rows):
            yield view[start:start + rows].float()


def ple_scales(root, wm):
    import torch

    maxima = {}
    for key, filename in wm.items():
        match = PLE.fullmatch(key)
        if match is None:
            continue
        h, _ = header(member(root, filename))
        if h[key]["dtype"] not in ("BF16", "F16", "F32") or len(h[key]["shape"]) != 2:
            raise ValueError(f"PLE conversion requires a floating-point matrix: {key}")
        base = match[1]
        maxima.setdefault(base, 0.0)
        for values in chunks(member(root, filename), key):
            if not bool(torch.isfinite(values).all()):
                raise ValueError(f"non-finite PLE source: {key}")
            maxima[base] = max(maxima[base], float(values.abs().max()))
    if not maxima:
        raise ValueError("--ple-fp8 found no recognised PLE weights")
    return {base: max(n / 448.0, torch.finfo(torch.float32).tiny) if n else 1.0
            for base, n in maxima.items()}


def rewrite_shard(source, dest, scales):
    import torch

    old, start = header(source)
    new, offset = {}, 0
    if "__metadata__" in old:
        new["__metadata__"] = old["__metadata__"]
    ordered = sorted((k for k in old if k != "__metadata__"),
                     key=lambda k: old[k]["data_offsets"][0])
    for key in ordered:
        desc = copy.deepcopy(old[key])
        converted = PLE.fullmatch(key) is not None
        size = math.prod(desc["shape"]) if converted else desc["data_offsets"][1] - desc["data_offsets"][0]
        if converted:
            desc["dtype"] = "F8_E4M3"
        desc["data_offsets"] = [offset, offset + size]
        offset += size
        new[key] = desc
    encoded = json.dumps(new, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with dest.open("xb") as output, source.open("rb") as original:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        for key in ordered:
            match = PLE.fullmatch(key)
            if match:
                for values in chunks(source, key):
                    packed = (values / scales[match[1]]).clamp(-448, 448).to(torch.float8_e4m3fn)
                    output.write(packed.contiguous().view(torch.uint8).numpy().tobytes())
            else:
                a, b = old[key]["data_offsets"]
                original.seek(start + a)
                left = b - a
                while left:
                    block = original.read(min(left, 8 * 1024 * 1024))
                    if not block:
                        raise ValueError("source truncated during conversion")
                    output.write(block)
                    left -= len(block)


def check_mtp_index(config, wm, family):
    count = CONTRACT["text_config"](config).get("mtp_num_hidden_layers", 0)
    names = set()
    for raw_name in wm:
        name = raw_name
        for prefix in ("model.language_model.", "language_model."):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        if name.startswith("model.mtp."):
            name = name.removeprefix("model.")
        if name.startswith("mtp."):
            if family == "qwen35" and name != raw_name:
                raise ValueError(f"the Qwen3.5 MTP loader requires a bare mtp. prefix: {raw_name}")
            names.add(name)
    if not count:
        if names:
            raise ValueError("MTP weights with no declared modules")
        return
    projections = ("fc",) if family == "qwen35" else ("fc_embedding", "fc_hidden")
    payloads = ("weight", "weight_packed", "qweight")
    if any(not any(f"mtp.{p}.{suffix}" in names for suffix in payloads) for p in projections):
        raise ValueError("MTP projection layout does not match the selected lineage")
    modules = {n.split(".")[2] for n in names if n.startswith("mtp.layers.")}
    if modules != {str(i) for i in range(count)}:
        raise ValueError("MTP module weights disagree with the declared count")
    if family == "qwen4exp" and CONTRACT["text_config"](config).get("indexer_n_heads"):
        if any(not any(n.startswith(f"mtp.layers.{i}.self_attn.indexer.") for n in names)
               for i in range(count)):
            raise ValueError("MTP without a QSA indexer needs a reviewed dense-attention head")


def prepare(source, out, family, repo, revision, ple_fp8=False):
    source, out = Path(source).resolve(), Path(out).resolve()
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or not repo.startswith("Qwen/"):
        raise ValueError("supply the official Qwen repo and its immutable 40-hex revision")
    if source == out or source in out.parents or out in source.parents:
        raise ValueError("source and output must be separate trees")
    raw = read_json(source / "config.json")
    cfg = CONTRACT["canonical_config"](raw, family)
    wm = index(source)
    check_mtp_index(cfg, wm, family)
    scales = ple_scales(source, wm) if ple_fp8 else {}
    # New output only. An interrupted conversion stays incomplete, without a manifest.
    out.mkdir(parents=True, exist_ok=False)
    source_hashes = {}
    assets = [p for p in source.iterdir() if p.is_file() and
              p.suffix in (".json", ".jinja", ".model", ".txt", ".md", ".tiktoken", ".bpe")]
    for directory in ("additional_chat_templates", "chat_templates"):
        assets.extend(p for p in (source / directory).glob("*.jinja") if p.is_file())
    for p in assets:
        name = p.relative_to(source).as_posix()
        source_hashes[name] = sha(p)
        if name not in ("config.json", "model.safetensors.index.json", MANIFEST, "day0-launch.json", "source-config.json"):
            dest = member(out, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    for filename in sorted(set(wm.values())):
        src, dest = member(source, filename), member(out, filename)
        source_hashes[filename] = sha(src)
        dest.parent.mkdir(parents=True, exist_ok=True)
        h, _ = header(src)
        if any(PLE.fullmatch(k) for k in h) and scales:
            rewrite_shard(src, dest, scales)
        else:
            shutil.copyfile(src, dest)
        if sha(src) != source_hashes[filename]:
            raise ValueError(f"source changed during preparation: {filename}")
    if scales:
        import torch
        from safetensors.torch import save_file

        names = {base + ".weight_scale": torch.tensor([scale], dtype=torch.float32)
                 for base, scale in scales.items()}
        if set(names) & set(wm):
            raise ValueError("source already has PLE scales")
        filename = "ple-fp8-scales.safetensors"
        save_file(names, str(out / filename))
        wm.update({key: filename for key in names})
        CONTRACT["text_config"](cfg)["ple_embedding_dtype"] = "float8_e4m3fn"
    write_json(out / "source-config.json", raw)
    write_json(out / "config.json", cfg)
    total = sum(sum(d["data_offsets"][1] - d["data_offsets"][0]
                    for k, d in header(member(out, name))[0].items() if k != "__metadata__")
                for name in set(wm.values()))
    write_json(out / "model.safetensors.index.json", {"metadata": {"total_size": total}, "weight_map": wm})
    launch = read_json(ROOT / "tools/merlin/templates/qwen4-day0.json")
    args = launch.pop("smoke_args")
    graph_args = launch.pop("qwen4exp_args")
    launch["env"] = {"HF_HUB_OFFLINE": "1"}
    if family == "qwen4exp":
        args.remove("--enforce-eager")  # the engine's graph guard remains in force
        args += graph_args
        launch["env"].update(VLLM_USE_V2_MODEL_RUNNER="1", VLLM_USE_BREAKABLE_CUDAGRAPH="0")
    launch["argv"] = ["vllm", "serve", str(out), *args]
    text = CONTRACT["text_config"](cfg)
    launch["argv"][launch["argv"].index("--max-model-len") + 1] = str(min(4096, text["max_position_embeddings"]))
    launch["mtp_usable_in_align"] = text.get("mtp_num_hidden_layers", 0) == 1
    if launch["mtp_usable_in_align"]:
        launch["mtp_argv"] = [*launch["argv"], "--speculative-config", json.dumps(launch["mtp"])]
    launch["family"] = family
    write_json(out / "day0-launch.json", launch)
    files = {p.relative_to(out).as_posix(): sha(p) for p in out.rglob("*") if p.is_file()}
    write_json(out / MANIFEST, {
        "schema": 1, "status": "prepared-unqualified", "repo": repo, "revision": revision,
        "source_files": source_hashes, "files": files, "ple_global_scales": scales,
        "body_quantisation": "unchanged; body quantisation is a separate gate",
    })
    verify(out)


def verify(root):
    root = Path(root)
    manifest = read_json(root / MANIFEST)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(manifest["files"]) | {MANIFEST}:
        raise ValueError("unlisted or missing artifact files")
    for name, digest in manifest["files"].items():
        if sha(member(root, name)) != digest:
            raise ValueError(f"artifact hash mismatch: {name}")
    index(root)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--family", required=True, choices=("qwen35", "qwen4exp"))
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--ple-fp8", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("root")
    a = ap.parse_args(argv)
    try:
        if a.command == "prepare":
            prepare(a.source, a.out, a.family, a.repo, a.revision, a.ple_fp8)
        else:
            verify(a.root)
    except (ValueError, OSError, KeyError) as exc:
        ap.error(str(exc))
    print("PASS artifact integrity; runtime and quality remain unqualified")


if __name__ == "__main__":
    main()
