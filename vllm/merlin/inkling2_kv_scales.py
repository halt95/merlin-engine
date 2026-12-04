# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Calibrated FP8 KV scales for Inkling 2: the sidecar, its provenance and the engine loader.

Inkling's E4M3 KV cache stores the post-conv K (L2-clipped) and V (RMS-normed) at unit scale. A sidecar gives each
attention KV cache one K and one V scale: the store writes ``round_e4m3(x / scale)`` and the attention kernels read
``decode(byte) * scale``. ``tools/inkling2_kv_calibrate.py`` writes the sidecar; the engine reads it only when
``MERLIN_INKLING2_KV_SCALES`` names one (the launcher word ``KV_SCALES=``). Without it nothing here runs and the unit-scale
kernels launch unchanged.

The sidecar carries its provenance and the engine refuses one that does not belong to the boot (the "stale verified
marker" lesson: a marker that names a model but is not bound to its files is worthless). A sidecar is bound to the
checkpoint's config, quantisation config, weight index and the byte size of every target weight file, to the store
revision (the clip/norm/conv/encode semantics that produced the stored values), to the FP8 KV dtype and to the exact set
of KV cache names it was calibrated on. Any mismatch raises ``KVScalesError``; only a TP-size difference is a warning
(the scale is a max over all KV heads, so it does not depend on the TP split beyond floating-point noise).

This module is stdlib only so the launcher and the calibration tool can load it by path without importing the engine.
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

ENV = "MERLIN_INKLING2_KV_SCALES"
FORMAT = "inkling2-kv-scales/1"
# Bump when the stored K/V values change meaning (clip, norm, conv, encode): a sidecar from another revision is stale.
STORE_REVISION = 1
KV_DTYPE = "fp8_e4m3"
FP8_KV_DTYPES = ("fp8", "fp8_e4m3")
E4M3_MAX = 448.0
DEFAULT_MARGIN = 1.10
# K is L2-clipped and V RMS-normed before the store, so amax * margin / 448 stays far below 1; a larger scale is corruption.
MAX_SCALE = 1.0
CKPT_FILES = ("config.json", "hf_quant_config.json", "model.safetensors.index.json")


class KVScalesError(ValueError):
    """A sidecar that is malformed, or does not belong to this checkpoint, KV dtype or layer set."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_fingerprint(ckpt) -> dict:
    """What a sidecar is bound to: small files by hash, weight files by name and byte size (a hash of 300+ GB is
    not a boot-time check; a replaced weight file of identical size also needs its config or index to match)."""
    d = Path(ckpt)
    if not d.is_dir():
        raise KVScalesError(f"checkpoint {ckpt!r} is not a directory: cannot verify the KV scales against it")
    fp: dict = {}
    for name in CKPT_FILES:
        f = d / name
        fp[name.replace(".", "_").replace("-", "_") + "_sha256"] = sha256_file(f) if f.is_file() else None
    if fp["config_json_sha256"] is None:
        raise KVScalesError(f"{d} has no config.json")
    index = d / "model.safetensors.index.json"
    if index.is_file():
        try:
            names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise KVScalesError(f"{index} is unreadable: {e}") from None
    else:
        names = ["model.safetensors"]
    sizes = []
    for n in names:
        try:
            sizes.append((n, (d / n).stat().st_size))
        except OSError:
            raise KVScalesError(f"weight file {d / n} is missing") from None
    fp["weight_files"] = len(sizes)
    fp["weight_bytes"] = sum(s for _, s in sizes)
    fp["weight_sizes_sha256"] = hashlib.sha256("".join(f"{n} {s}\n" for n, s in sizes).encode()).hexdigest()
    return fp


def layers_digest(layers: dict) -> str:
    return hashlib.sha256(json.dumps(layers, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def scale_from_absmax(absmax: float, margin: float) -> float:
    return absmax * margin / E4M3_MAX


def build_sidecar(absmax: dict, margin: float, checkpoint: dict, calibration: dict) -> dict:
    """``absmax``: KV cache name -> (k_absmax, v_absmax), already merged over every TP rank."""
    if not (math.isfinite(margin) and 1.0 <= margin <= 2.0):
        raise KVScalesError(f"margin {margin} outside [1.0, 2.0]")
    if not absmax:
        raise KVScalesError("no layers to write")
    layers = {}
    for name in sorted(absmax):
        k, v = (float(x) for x in absmax[name])
        if not (math.isfinite(k) and math.isfinite(v) and k > 0.0 and v > 0.0):
            raise KVScalesError(f"non-finite or non-positive absmax on {name}: k={k} v={v}")
        layers[name] = {
            "k_scale": scale_from_absmax(k, margin),
            "v_scale": scale_from_absmax(v, margin),
            "k_absmax": k,
            "v_absmax": v,
        }
    return {
        "format": FORMAT,
        "store_revision": STORE_REVISION,
        "kv_cache_dtype": KV_DTYPE,
        "margin": margin,
        "e4m3_max": E4M3_MAX,
        "checkpoint": checkpoint,
        "calibration": calibration,
        "layers_sha256": layers_digest(layers),
        "layers": layers,
    }


@dataclass(frozen=True)
class Sidecar:
    path: str
    doc: dict
    scales: dict  # KV cache name -> (k_scale, v_scale)
    warnings: list = field(default_factory=list)


def _bad(path, why):
    raise KVScalesError(f"{path}: {why}")


def parse_sidecar(raw, path="<sidecar>") -> Sidecar:
    """Structure only: schema, finite positive scales, internal consistency. Does not know the checkpoint."""
    if not isinstance(raw, dict):
        _bad(path, "not a JSON object")
    if raw.get("format") != FORMAT:
        _bad(path, f"format {raw.get('format')!r} is not {FORMAT!r}")
    layers = raw.get("layers")
    if not isinstance(layers, dict) or not layers:
        _bad(path, "no layers")
    for key in ("checkpoint", "calibration"):
        if not isinstance(raw.get(key), dict):
            _bad(path, f"no {key} provenance")
    margin = raw.get("margin")
    if type(margin) not in (int, float) or not (math.isfinite(margin) and 1.0 <= margin <= 2.0):
        _bad(path, f"margin {margin!r} outside [1.0, 2.0]")
    if raw.get("layers_sha256") != layers_digest(layers):
        _bad(path, "layers do not match layers_sha256 (edited after calibration)")
    scales = {}
    for name, entry in layers.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            _bad(path, f"layer {name!r} is not an object")
        vals = []
        for field_name in ("k_scale", "v_scale"):
            v = entry.get(field_name)
            if type(v) not in (int, float) or not math.isfinite(v) or not 0.0 < v <= MAX_SCALE:
                _bad(path, f"{name}.{field_name} = {v!r} is not a finite scale in (0, {MAX_SCALE}]")
            vals.append(float(v))
        for amax_name, scale in (("k_absmax", vals[0]), ("v_absmax", vals[1])):
            a = entry.get(amax_name)
            if type(a) not in (int, float) or not math.isfinite(a) or a <= 0.0:
                _bad(path, f"{name}.{amax_name} = {a!r} is not a finite positive absmax")
            if not math.isclose(scale_from_absmax(a, margin), scale, rel_tol=1e-6):
                _bad(path, f"{name}: scale does not follow absmax * margin / {E4M3_MAX:g}")
        scales[name] = (vals[0], vals[1])
    return Sidecar(str(path), raw, scales)


def load_sidecar(path) -> Sidecar:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise KVScalesError(f"cannot read KV scales {path}: {e}") from None
    except ValueError as e:
        raise KVScalesError(f"KV scales {path} is not valid JSON: {e}") from None
    return parse_sidecar(raw, path)


def check_provenance(sc: Sidecar, ckpt, kv_cache_dtype: str, tp: int | None = None) -> list:
    """Refuse a sidecar that does not belong to this checkpoint and KV dtype; return warnings for what only differs
    harmlessly. The layer-name set is checked by the loader (``LayerScales``) because only the model knows it."""
    doc, path = sc.doc, sc.path
    if doc.get("store_revision") != STORE_REVISION:
        _bad(path, f"stale: calibrated for store revision {doc.get('store_revision')!r}, this engine stores revision "
                   f"{STORE_REVISION} (the clip/norm/encode semantics changed): recalibrate")
    if doc.get("kv_cache_dtype") != KV_DTYPE or kv_cache_dtype not in FP8_KV_DTYPES:
        _bad(path, f"calibrated for {doc.get('kv_cache_dtype')!r} KV; this boot's KV cache dtype is {kv_cache_dtype!r}")
    want, have = doc["checkpoint"], checkpoint_fingerprint(ckpt)
    for key, now in have.items():
        if want.get(key) != now:
            _bad(path, f"mismatch: {key} was {want.get(key)!r} at calibration, is {now!r} in {ckpt}: this sidecar was "
                       f"calibrated on a different or changed checkpoint; recalibrate with tools/inkling2_kv_calibrate.py")
    warnings = []
    cal_tp = doc["calibration"].get("tp")
    if tp is not None and cal_tp is not None and cal_tp != tp:
        warnings.append(f"KV scales calibrated at TP{cal_tp}, served at TP{tp}: the scale is a max over all KV heads, so "
                        "it is valid, but a TP-matched calibration is the one the A/B ran")
    return warnings


@dataclass
class LayerScales:
    """The process-wide state of one engine boot: the loaded sidecar and which KV cache names asked for a scale."""

    sidecar: Sidecar
    used: set = field(default_factory=set)

    def take(self, name: str) -> tuple:
        try:
            pair = self.sidecar.scales[name]
        except KeyError:
            raise KVScalesError(
                f"{self.sidecar.path}: no scale for KV cache {name!r} (sidecar has {len(self.sidecar.scales)} layers): "
                "the layer set changed since calibration; recalibrate") from None
        self.used.add(name)
        return pair

    def finish(self) -> None:
        unused = sorted(set(self.sidecar.scales) - self.used)
        if unused:
            raise KVScalesError(
                f"{self.sidecar.path}: {len(unused)} sidecar layer(s) match no KV cache of this model "
                f"(first: {unused[0]!r}): the layer set changed since calibration; recalibrate")


_STATE: dict = {"key": None, "scales": None}


def reset() -> None:
    _STATE.update(key=None, scales=None)


def active_path() -> str:
    from vllm.merlin.envs import read_registered

    return (read_registered(ENV) or "").strip()


def engine_scales(vllm_config, path: str | None = None):
    """The ``LayerScales`` of this boot, or None when no sidecar is named (the unit-scale path, untouched)."""
    path = active_path() if path is None else path
    if not path:
        return None
    cache = vllm_config.cache_config.cache_dtype
    model = vllm_config.model_config.model
    tp = vllm_config.parallel_config.tensor_parallel_size
    key = (os.path.abspath(path), str(model), cache, tp)
    if _STATE["key"] == key:
        return _STATE["scales"]
    sc = load_sidecar(path)
    warnings = check_provenance(sc, model, cache, tp)
    ls = LayerScales(Sidecar(sc.path, sc.doc, sc.scales, warnings))
    _STATE.update(key=key, scales=ls)
    if warnings:
        import logging

        for w in warnings:
            logging.getLogger(__name__).warning("Inkling2 KV scales: %s", w)
    return ls


def layer_scales(vllm_config, names) -> dict | None:
    """``{KV cache name: (k_scale, v_scale)}`` for one attention layer's caches; None without a sidecar. A pair of
    exactly (1.0, 1.0) is kept: the kernels treat a unit pair as unscaled."""
    ls = engine_scales(vllm_config)
    if ls is None:
        return None
    return {n: ls.take(n) for n in names}


def finish(vllm_config) -> None:
    """After every layer is built: refuse a sidecar naming caches the model does not have."""
    ls = engine_scales(vllm_config)
    if ls is not None:
        ls.finish()
