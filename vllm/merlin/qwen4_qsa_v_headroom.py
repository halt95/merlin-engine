# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""``MERLIN_QWEN4_QSA_V_HEADROOM`` (strict 0/1, default 1; 0 = the release's scales).

Official Qwen 4 (``qwen4`` / ``qwen4_moe``) only: after the static QSA K/V
scales sidecar is applied, each local QSA layer's V scale is multiplied by its
own power of two from ``QWEN4_35B_A3B_V_HEADROOM``. K scales, the MTP head and
the Flash-Next ``qwen4_exp`` family are untouched.

Why: the shipped Qwen 4 scales are ``1.10 x absmax / 448`` of one calibration
run (``tools/qsa_calibrate.py``: a 31-word synthetic text up to 255K tokens,
text only). V is a plain projection (no norm, no RoPE), so its per-tensor
maximum is a sample maximum: longer and different prompts reach past it, and
the E4M3 write saturates there (measured at the 1M needle: 42,329 V clips on
all 10 QSA layers, 323 at <= 255K). The factors below give finite headroom
(``2**n`` times the release ceiling), not a guarantee: a value past
``448 * 2**n * s`` still saturates.

The factors: the smallest power of two that keeps each layer's measured 1M
peak (``|v| / (448 s)``, max over both TP ranks of the release run,
cross-checked against a run at x8) at or under 0.8 of the E4M3
ceiling. Smaller factors leave more of the release's values bit-identical
(below).

Why a power of two costs nothing above the bottom of the range: E4M3 is a
floating-point format. With the scale ``s`` multiplied by ``2**n``, a value
``x`` quantizes as ``RN(x / (2**n s))``, which equals ``RN(x / s) / 2**n``
whenever both ``x / s`` and ``x / (2**n s)`` are E4M3 normals; dequantized,
the two give the same number. So every V element in that shared normal range,
``2**(n-6) s <= |x| <= 448 s``, dequantizes bit-identically to the release
(the stored E4M3 bytes differ, the dequantized values do not); the
elements above ``448 s`` are stored without saturating (up to
``448 * 2**n * s``); only the elements below ``2**(n-6) s`` move into E4M3
subnormals (or deeper into them), with an absolute error of at most
``2**(n-10) s``.

The table is bound to the shipped pack: a layer gets its factor only when its
sidecar V scale equals the one the peaks were measured against. Any other
sidecar (a recalibration, a scaled test sidecar, another Qwen 4 size)
keeps its scales, with a log line.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable, Mapping

import torch

logger = logging.getLogger(__name__)

SWITCH = "MERLIN_QWEN4_QSA_V_HEADROOM"

#: Qwen4-35B-A3B, shipped ``qsa_kv_scales.json`` (sha256 73fa53f8...):
#: QSA layer index -> (the sidecar's v_scale, V headroom factor).
#: Release 1M V peak / ceiling (max of TP0/TP1) -> peak with the factor:
#:   3: 2.513 -> x4 0.63    7: 1.252 -> x2 0.63   11: 0.909 -> x2 0.46
#:  15: 1.021 -> x2 0.51   19: 2.002 -> x4 0.50   23: 1.632 -> x4 0.41
#:  27: 1.796 -> x4 0.45   31: 1.697 -> x4 0.42   35: 1.064 -> x2 0.53 (x8 run)
#:  39: 1.257 -> x2 0.63
QWEN4_35B_A3B_V_HEADROOM: dict[int, tuple[float, float]] = {
    3: (0.010435267857142858, 4.0),
    7: (0.018491908482142858, 2.0),
    11: (0.2111607142857143, 2.0),
    15: (0.08962053571428573, 2.0),
    19: (0.06690848214285715, 4.0),
    23: (0.11417410714285715, 4.0),
    27: (0.10066964285714286, 4.0),
    31: (0.05064174107142858, 4.0),
    35: (0.051562500000000004, 2.0),
    39: (0.026855468750000003, 2.0),
}
#: Qwen4-35B-A3B-abliterated (halt95/Qwen4-35B-A3B-abliterated-W4A16-Merlin, the abliterated rotated pack), same layout as the table above:
#: QSA layer index -> (the pack's sidecar v_scale, V headroom factor). The pack ships the same qsa_kv_scales.json as the default
#: pack (sha256 73fa53f8..., one sidecar, the V scales are bit-identical), so this lane takes the default lane's table.
#: The factors are the default pack's 1M V peaks; no 1M V peak was measured on the abliterated weights.
QWEN4_35B_A3B_ABLITERATED_V_HEADROOM: dict[int, tuple[float, float]] = dict(QWEN4_35B_A3B_V_HEADROOM)
#: ThinkingCap-Qwen4-35B-A3B (halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin), its own calibrated qsa_kv_scales.json (sha256 7abedad8...):
#: QSA layer index -> (the pack's sidecar v_scale, V headroom factor). The factors are the default pack's; no 1M V peak was measured
#: on ThinkingCap's weights. Calculated with the default pack's peaks on these scales, every layer stays at or under 0.66 of the ceiling.
QWEN4_35B_A3B_THINKINGCAP_V_HEADROOM: dict[int, tuple[float, float]] = {
    3: (0.01005161830357143, 4.0),
    7: (0.018491908482142858, 2.0),
    11: (0.2111607142857143, 2.0),
    15: (0.0908482142857143, 2.0),
    19: (0.0758091517857143, 4.0),
    23: (0.1166294642857143, 4.0),
    27: (0.10987723214285715, 4.0),
    31: (0.04972098214285715, 4.0),
    35: (0.04972098214285715, 2.0),
    39: (0.027008928571428576, 2.0),
}
#: Every published Qwen4-35B-A3B pack's table; a pack takes the first one whose V scales it matches on every layer.
#: tests/merlin_cpu/test_qwen4_qsa_v_headroom.py holds each models/qwen4*/scales file against these.
V_HEADROOM_TABLES: tuple[dict[int, tuple[float, float]], ...] = (
    QWEN4_35B_A3B_V_HEADROOM, QWEN4_35B_A3B_ABLITERATED_V_HEADROOM, QWEN4_35B_A3B_THINKINGCAP_V_HEADROOM)
#: Relative tolerance of the sidecar match (the host copy is a Python float of
#: the JSON value; the device tensor is fp32).
_SCALE_RTOL = 1e-6
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.attn$")


def _is_power_of_two(x: float) -> bool:
    return math.isfinite(x) and x > 0.0 and math.frexp(x)[0] == 0.5


assert all(_is_power_of_two(f) and f >= 1.0
           for tab in V_HEADROOM_TABLES for _, f in tab.values())


def switch_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_QSA_V_HEADROOM)


def _host_v_scale(layer: torch.nn.Module) -> float:
    v = getattr(layer, "_v_scale", None)
    if not isinstance(v, torch.Tensor) or v.numel() != 1:
        raise ValueError(f"{getattr(layer, 'layer_name', layer)!r}._v_scale must be an existing scalar tensor")
    return float(getattr(layer, "_v_scale_float", v.item()))


def v_headroom_factors(model_type: str, layers: Iterable[torch.nn.Module], names: Iterable[str], *,
                       on: bool | None = None,
                       table: Mapping[int, tuple[float, float]] = QWEN4_35B_A3B_V_HEADROOM) -> dict[str, float]:
    """Per-layer V scale multipliers for the QSA layers ``names`` (those the
    sidecar was applied to on this rank). Empty (the release's scales) when the
    switch is off, the model is not an official Qwen 4, or any of the layers'
    sidecar V scales differs from ``table`` (another pack)."""
    from vllm.flashnext_family import is_official_qwen4_model_type

    if on is None:
        on = switch_on()
    if not on:
        return {}
    if not is_official_qwen4_model_type(model_type):
        logger.info("%s=1 applies to official Qwen 4 models only; model_type %r keeps its V scales",
                    SWITCH, model_type)
        return {}
    wanted = set(names)
    by_name = {getattr(layer, "layer_name", None): layer for layer in layers}
    misses: list[str] = []
    for tab in V_HEADROOM_TABLES if table is QWEN4_35B_A3B_V_HEADROOM else (table,):
        factors = _match_table(tab, wanted, by_name, misses)
        if factors is not None:
            return factors
    logger.info("%s=1: %s is not in the measured Qwen4-35B-A3B table; every V scale stays as the sidecar sets it", SWITCH, misses[0])
    return {}


def _match_table(table: Mapping[int, tuple[float, float]], wanted: set[str], by_name: Mapping,
                 misses: list[str]) -> dict[str, float] | None:
    """The factors of ``table`` for ``wanted`` when every layer's sidecar V scale is the table's, else None (the layer goes to ``misses``)."""
    factors: dict[str, float] = {}
    for name in sorted(wanted):
        m = _LAYER_RE.search(name)
        entry = table.get(int(m.group(1))) if m else None
        layer = by_name.get(name)
        if layer is None:
            raise ValueError(f"V headroom: layer not found on this rank: {name!r}")
        v = _host_v_scale(layer)
        if entry is None or not math.isclose(v, entry[0], rel_tol=_SCALE_RTOL, abs_tol=0.0):
            misses.append(f"{name} (v_scale {v!r})")
            return None
        factors[name] = entry[1]
    return factors


def describe_v_headroom(factors: Mapping[str, float]) -> str:
    parts = []
    for name, f in sorted(factors.items(), key=lambda kv: int(_LAYER_RE.search(kv[0]).group(1))):
        parts.append(f"{_LAYER_RE.search(name).group(1)} x{f:g}")
    return f"V scale headroom per layer {', '.join(parts)} ({SWITCH}=1)"


def apply_v_headroom(layers: Iterable[torch.nn.Module], factors: Mapping[str, float]) -> list[str]:
    """Multiply ``_v_scale`` (and its host copy ``_v_scale_float``) of each QSA
    layer named in ``factors`` by its factor (1 leaves the layer untouched).

    Call right after the sidecar is applied: after weight loading, before
    profiling, warmup and cudagraph capture (the kernels read the scale
    tensors; the fused SM89+ prepare reads the host float). Returns the
    layer names changed, sorted.
    """
    for name, f in factors.items():
        if not (f >= 1.0 and _is_power_of_two(f)):
            raise ValueError(f"V headroom for {name} must be a power of two >= 1, got {f!r}")
    wanted = {n for n, f in factors.items() if f != 1.0}
    if not wanted:
        return []
    done: list[str] = []
    with torch.no_grad():
        for layer in layers:
            name = getattr(layer, "layer_name", None)
            if name not in wanted:
                continue
            host = _host_v_scale(layer)
            f = factors[name]
            layer._v_scale.mul_(f)
            layer._v_scale_float = host * f
            done.append(name)
    missing = sorted(wanted - set(done))
    if missing:
        raise ValueError(f"V headroom: layer(s) not found on this rank: {missing}")
    return sorted(done)
