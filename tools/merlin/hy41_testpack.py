#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""hy41_testpack: tencent/Hy4.1-flash-INT4 -> Merlin Hy4 Flash W4A16 pack layout.

Converts Tencent's published INT4 checkpoint (rev 2e1120e7a5, 132 shards,
215,403,528,260 B, 2,213 tensors) into the exact layout of our published Hy4 4.0
pack (halt95/Hy4-flash-W4A16-Merlin) with zero re-quantization of routed experts:
  - Routed experts: pure byte split of gate_up_proj_packed/scale [512,3072,*]
    (rows 0..1535 -> gate_proj, rows 1536..3071 -> up_proj) and down_proj_packed/scale
    into per-expert .weight_packed (I32) and .weight_scale (BF16), plus
    .weight_shape (I32 [2]) in model-expert-shapes.safetensors.
  - Non-expert FP8 (q_b_proj, o_proj, linear_gate layers 1..41): copied unchanged.
  - 4 n-gram tables BF16 [~165.0M, 96]: converted in row blocks to FP8 E4M3 rows +
    .weight_scale_inv BF16 [rows] (engram_fp8_embedding: true); peak RAM <= 8 GiB
    with 2 workers.
  - Drafter (model.dfly_layers.*): NEVER taken from the INT4 repo (Tencent's FP8
    drafter and private FP8 lm_head are dropped). Taken from tencent/Hy4.1-flash
    (rev 0db369642c550cab91645d0c4a6bc1739da2ac0c) model-00132-of-00132.safetensors
    (1,704,241,544 B, 91 tensors).
      --dfly int4 (default): W4A16 g128 RTN for layers q_b/linear_gate/o_proj/FFN
                             and mtp_fusion.eh_proj; logit_correction.*, gate,
                             gate1, gate2 and confidence_head ([1, 3200]) stay BF16.
      --dfly none:           main model alone (no drafter shard, no dfly_w4a16).
      --dfly bf16:           all 91 drafter tensors stay BF16.
  - config.json: sourced from tencent/Hy4.1-flash (NOT the INT4 repo), with
    compressed-tensors quantization_config placed in text_config.
  - lm_head.weight: checked by sha256 against BF16 repo shard 65; taken from
    INT4 shard 65 if identical, else from BF16 shard 65.

Reuses core helpers of the Hy4 rounding converter (ShardWriter, rtn_quant,
pack_int32, engram_fp8_rows, EngramStats, quant_config, write_config_and_index,
download, lfs_meta, job_hash, --stream, verify_shard, cmd_checksum).

Requires only Python stdlib + torch + numpy (no safetensors/huggingface_hub).
Never initializes CUDA. Anonymous HF downloads only (no HF_TOKEN sent).

Subcommands:
  plan                 inspect headers, verify lm_head sha256, estimate disk/RAM
  pack                 build the pack (resumable, --stream/--delete-src safe)
  verify               completeness, shapes, scales, 200 random experts, 1000 n-gram rows
  checksum             SHA256SUMS + PULL-MANIFEST.json
  uniform-profile      write a merlin-cold-experts/1 uniform profile with config_sha256
  check-hot-transfer   (a) score a reference profile (e.g. 4.0) on new engine counts
  check-hot-split-half (b) split-half stability check on engine counts
  check-hot-pack       (c) score test pack's profile on another pack's short count (2 pp bar)
"""

from __future__ import annotations

import os

# Must happen before torch is ever imported so CUDA is never initialized.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import math
import multiprocessing as mp
import random
import re
import shutil
import signal
import struct
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

VERSION = "hy41_convert 1.0 (2026-12-24)"
GROUP = 128
STATE_DIR = ".hy41_testpack"
SHAPES_SHARD = "model-expert-shapes.safetensors"
HF_BASE = os.environ.get("HF_ENDPOINT", "https://huggingface.co")

DEFAULT_INT4_REPO = "tencent/Hy4.1-flash-INT4"
DEFAULT_INT4_REV = "2e1120e7a523a05f1092f066e565e0b55c6e887b"
DEFAULT_BF16_REPO = "tencent/Hy4.1-flash"
DEFAULT_BF16_REV = "0db369642c550cab91645d0c4a6bc1739da2ac0c"
DFLY_BF16_SHARD = "model-00132-of-00132.safetensors"
DFLY_BF16_SHARD_SIZE = 1704241544
DFLY_BF16_SHARD_SHA256 = "0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172"
LM_HEAD_SHARD = "model-00065-of-00132.safetensors"
LM_HEAD_BF16_SHARD_SIZE = 1048577792
LM_HEAD_BF16_SHARD_SHA256 = "dbba8970f9bc3b0d58b3ac85817d8bc643263994570b0640fb8f48c231c3ae99"

# Disk pre-check defaults for full Hy4.1 conversion (bytes).
DISK_FULL_NO_DELETE_BYTES = 370 * 10**9
DISK_FULL_DELETE_BYTES = 165 * 10**9
DISK_FULL_THRESHOLD_BYTES = 100 * 10**9

DTYPE_SIZE = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I32": 4,
    "I64": 8,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}

# ---------------------------------------------------------------- tensor classes
INT4_EXPERT_PACKED_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)_packed$"
)
INT4_EXPERT_SCALE_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)_scale$"
)
DFLY_PREFIX = "model.dfly_layers."
DFLY_PRIVATE_LM_HEAD_RE = re.compile(r"^model\.dfly_layers\.lm_head(?:\.|$)")
DFLY_LAYER_Q_RE = re.compile(
    r"^model\.dfly_layers\.\d+\."
    r"(self_attn\.(q_b_proj|linear_gate|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
)
DFLY_FUSION_Q_RE = re.compile(r"^model\.dfly_layers\.mtp_fusion\.eh_proj\.weight$")
ENGRAM_TABLE_RE = re.compile(
    r"^model\.layers\.(\d+)\.engram_layer\.multi_head_embedding\.embedding\.weight$"
)
ENGRAM_FP8_MAX = 448.0  # float8_e4m3fn max finite
ENGRAM_FMT = "fp8-e4m3-row (per-row BF16 scale, #68296 engram_fp8_embedding)"
# 524,288 rows: ~96 MiB BF16 input, ~1.4-1.8 GiB peak working set per worker ->
# <= ~3.6 GiB with 2 workers (well below the 8 GiB limit).
ENGRAM_CHUNK_ROWS = 1 << 19
ENGRAM_ROW_REL_MAX = 0.08
COPY_CHUNK_BYTES = 64 << 20
EXPERT_SPLIT_CHUNK = 32

# Cold-expert profile format (matches vllm/merlin/cold_experts_plan.py).
PROFILE_FORMAT = "merlin-cold-experts/1"
COUNTS_FORMAT = "merlin-expert-hot-counts/1"

SUBCLASS_RULES = [
    (re.compile(r"engram_layer\.multi_head_embedding"), "engram_table"),
    (re.compile(r"engram_layer\.lookup_table"), "engram_lookup"),
    (re.compile(r"engram_layer\."), "engram_proj_norm"),
    (re.compile(r"^model\.embed_tokens"), "embedding"),
    (re.compile(r"^lm_head"), "lm_head"),
    (re.compile(r"^vit\."), "vit"),
    (re.compile(r"^model\.dfly_layers\.logit_correction\."), "dfly_logit_correction"),
    (re.compile(r"^model\.dfly_layers\."), "dfly"),
    (re.compile(r"compressed_indexer"), "indexer"),
    (re.compile(r"shared_experts"), "shared_expert"),
    (re.compile(r"routed_expert_(up|down)_proj"), "latent_proj"),
    (re.compile(r"mlp\.gate\.(weight|e_score_correction_bias)"), "router"),
    (re.compile(r"hc_(attn|mlp)_layer|hc_head"), "ihc"),
    (
        re.compile(
            r"self_attn\.(q_a_proj|kv_a_proj_with_mqa|kv_b_proj|q_b_proj|o_proj|linear_gate)"
        ),
        "mla_proj",
    ),
    (re.compile(r"^model\.layers\.0\.mlp\.(gate|up|down)_proj"), "dense_ffn_l0"),
    (re.compile(r"(norm|sink)"), "norm_sink"),
]


def subclass(name: str) -> str:
    for rx, lab in SUBCLASS_RULES:
        if rx.search(name):
            return lab
    return "other"


def dfly_quantised(name: str, fusion_bf16: bool = False) -> bool:
    """True iff a Hy4.1 drafter BF16 tensor should be quantized under --dfly int4.

    logit_correction.*, mtp_fusion.gate/gate1/gate2, confidence_head.*, kv_a/kv_b/q_a,
    norms, and sinks MUST stay BF16.
    """
    if DFLY_LAYER_Q_RE.match(name):
        return True
    return bool(DFLY_FUSION_Q_RE.match(name)) and not fusion_bf16


def quant_config(
    dfly_variant: str,
    fp8_scale_name: str = "weight_scale",
    fusion_bf16: bool = False,
) -> dict:
    """compressed-tensors quantization_config matching 4.0, extended only for 4.1 drafter.

    Placed in text_config (where Hy4 4.0 and Tencent's FP8 repo keep it).
    For --dfly none and --dfly bf16, dfly_w4a16 is omitted completely.
    """

    def int_group(bits: int, targets: list[str]) -> dict:
        return {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": targets,
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": GROUP,
                "num_bits": bits,
                "observer": "minmax",
                "observer_kwargs": {},
                "strategy": "group",
                "symmetric": True,
                "type": "int",
            },
        }

    def fp8_group(targets: list[str]) -> dict:
        return {
            "format": "float-quantized",
            "output_activations": None,
            "targets": targets,
            "weights": {
                "num_bits": 8,
                "type": "float",
                "strategy": "block",
                "block_structure": [128, 128],
                "symmetric": True,
                "dynamic": False,
                "group_size": None,
                "observer": "minmax",
                "observer_kwargs": {},
                "actorder": None,
            },
            "input_activations": {
                "num_bits": 8,
                "type": "float",
                "strategy": "group",
                "group_size": 128,
                "symmetric": True,
                "dynamic": True,
                "observer": None,
                "observer_kwargs": {},
                "actorder": None,
                "block_structure": None,
            },
        }

    groups = {
        "routed_experts_w4a16": int_group(
            4,
            [
                r"re:.*\.mlp\.experts\.(\d+\.)?(gate_proj|up_proj|down_proj|gate_up_proj)$",
                r"re:.*\.mlp\.experts\..*\.(gate_proj|up_proj|down_proj)$",
            ],
        ),
        "attn_fp8_block128": fp8_group(
            [
                r"re:^(?!.*(vit|visual|vision)).*(?<![A-Za-z_])layers\.([1-9]|[1-3][0-9]|4[01])\.self_attn\.(q_b_proj|o_proj|linear_gate)$"
            ]
        ),
    }
    if dfly_variant == "int4":
        dfly_t = [
            r"re:^(.*\.)?dfly_layers\.\d+\.(self_attn\.(q_b_proj|linear_gate|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
        ]
        if not fusion_bf16:
            dfly_t.append(r"re:^(.*\.)?dfly_layers\.mtp_fusion\.eh_proj$")
        groups["dfly_w4a16"] = int_group(4, dfly_t)

    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "quantization_status": "compressed",
        "config_groups": groups,
        "kv_cache_scheme": None,
        "global_compression_ratio": None,
        "sparsity_config": {},
        "transform_config": None,
        "ignore": [
            "lm_head",
            r"re:.*embed_tokens.*",
            r"re:^(.*\.)?(vit|visual|vision_tower|vision_model)\..*",
            r"re:.*engram_layer.*",
            r"re:.*shared_experts.*",
            r"re:.*(compressed_indexer|\.indexer\.).*",
            r"re:.*routed_expert_(up|down)_proj$",
            r"re:.*\.mlp\.gate$",
            r"re:.*self_attn\.(q_a_proj|kv_a_proj_with_mqa|kv_b_proj)$",
            r"re:^(.*\.)?(?<!dfly_)layers\.0\.(self_attn|mlp)\..*",
            r"re:.*confidence_head.*",
            r"re:.*logit_correction.*",
        ],
        "hy41_convert": {
            "version": VERSION,
            "method": (
                "experts+attn copied from tencent/Hy4.1-flash-INT4; "
                "engram FP8 row-scaled; drafter from tencent/Hy4.1-flash BF16"
            ),
            "dfly_variant": dfly_variant,
            "dfly_fusion_bf16": fusion_bf16,
            "fp8_scale_name": fp8_scale_name,
        },
    }


def apply_nice(level: int) -> None:
    if level and hasattr(os, "nice"):
        try:
            os.nice(level)
        except OSError:
            pass


# ---------------------------------------------------------------- safetensors I/O
def read_header(path: str | Path) -> tuple[dict, dict | None]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    base = 8 + n
    meta = h.pop("__metadata__", None)
    out = {}
    for k, v in h.items():
        a, b = v["data_offsets"]
        out[k] = {
            "dtype": v["dtype"],
            "shape": v["shape"],
            "start": base + a,
            "nbytes": b - a,
        }
    return out, meta


def nbytes_of(dtype: str, shape: list[int] | tuple[int, ...]) -> int:
    return DTYPE_SIZE[dtype] * math.prod(shape)


class ShardWriter:
    """Streams tensors into a safetensors file whose header is fixed up front (order = spec order)."""

    def __init__(self, path: str | Path, specs: list, metadata: dict | None = None):
        self.path, self.specs = Path(path), list(specs)
        hdr, off = {}, 0
        for name, dtype, shape in self.specs:
            nb = nbytes_of(dtype, shape)
            hdr[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [off, off + nb],
            }
            off += nb
        hdr["__metadata__"] = dict(metadata or {"format": "pt"})
        raw = json.dumps(hdr, separators=(",", ":")).encode()
        raw += b" " * ((8 - len(raw) % 8) % 8)
        self.total = 8 + len(raw) + off
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "wb")
        self.f.write(struct.pack("<Q", len(raw)))
        self.f.write(raw)
        self.i = 0

    def write(self, name: str, data) -> None:
        exp_name, dtype, shape = self.specs[self.i]
        if name != exp_name:
            raise RuntimeError(f"writer order: got {name}, expected {exp_name}")
        mv = memoryview(data).cast("B")
        if mv.nbytes != nbytes_of(dtype, shape):
            raise RuntimeError(
                f"writer size: {name} {mv.nbytes} != {nbytes_of(dtype, shape)}"
            )
        self.f.write(mv)
        self.i += 1

    def write_parts(self, name: str, parts) -> None:
        """Same as write() for data arriving in pieces (large passthrough / chunked tensors)."""
        exp_name, dtype, shape = self.specs[self.i]
        if name != exp_name:
            raise RuntimeError(f"writer order: got {name}, expected {exp_name}")
        n = 0
        for b in parts:
            self.f.write(b)
            n += len(b)
        if n != nbytes_of(dtype, shape):
            raise RuntimeError(f"writer size: {name} {n} != {nbytes_of(dtype, shape)}")
        self.i += 1

    def close(self) -> None:
        if self.i != len(self.specs):
            raise RuntimeError(
                f"writer: {self.i}/{len(self.specs)} tensors written to {self.path}"
            )
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        if self.path.stat().st_size != self.total:
            raise RuntimeError(
                f"writer: size {self.path.stat().st_size} != {self.total}"
            )


def read_bytes(f, start: int, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    f.seek(start)
    mv, got = memoryview(buf), 0
    while got < nbytes:
        n = f.readinto(mv[got:])
        if not n:
            raise IOError(f"short read at {start + got}")
        got += n
    return buf


# ---------------------------------------------------------------- quantisation (torch, CPU only)
def _torch():
    import torch

    return torch


TORCH_DTYPE: dict = {}


def tdtype(name: str):
    torch = _torch()
    if not TORCH_DTYPE:
        TORCH_DTYPE.update(
            {
                "BF16": torch.bfloat16,
                "F16": torch.float16,
                "F32": torch.float32,
                "I32": torch.int32,
                "I64": torch.int64,
                "U8": torch.uint8,
                "I8": torch.int8,
            }
        )
        if hasattr(torch, "float8_e4m3fn"):
            TORCH_DTYPE["F8_E4M3"] = torch.float8_e4m3fn
    return TORCH_DTYPE[name]


def rtn_quant(w, bits: int, group: int = GROUP, scale_dtype: str = "BF16", ct_bitexact: bool = False):
    """Symmetric minmax RTN along the last dim."""
    torch = _torch()
    *lead, N, K = w.shape
    if K % group:
        raise ValueError(f"K={K} not a multiple of group {group}")
    sdt = tdtype(scale_dtype)
    x = w.float().reshape(*lead, N, K // group, group)
    qmax, qmin = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
    amax = x.abs().amax(-1, keepdim=True)
    s = (amax / ((qmax - qmin) / 2.0)).to(sdt)
    s = torch.where(
        s == 0, torch.tensor(torch.finfo(sdt).eps, dtype=sdt, device=s.device), s
    )
    if ct_bitexact:
        q = (
            torch.round(w.reshape(*lead, N, K // group, group) / s.to(w.dtype))
            .clamp_(qmin, qmax)
            .float()
        )
    else:
        q = torch.round(x / s.float()).clamp_(qmin, qmax)
    d = q * s.float() - x
    err = (d * d).sum(-1).double().sum(dim=(-2, -1))
    ref = (x * x).sum(-1).double().sum(dim=(-2, -1))
    return (
        q.to(torch.int8).reshape(*lead, N, K),
        s.reshape(*lead, N, K // group),
        err,
        ref,
    )


def pack_int32(q, bits: int):
    """compressed_tensors pack_to_int32 (packed_dim=1)."""
    torch = _torch()
    pf = 32 // bits
    *lead, N, K = q.shape
    if K % pf:
        raise ValueError("K not a multiple of the pack factor")
    u = (q.to(torch.int32) + (1 << (bits - 1))).reshape(*lead, N, K // pf, pf)
    out = torch.zeros((*lead, N, K // pf), dtype=torch.int32, device=q.device)
    for j in range(pf):
        out |= u[..., j] << (j * bits)
    return out


def unpack_int32(p, bits: int, K: int):
    torch = _torch()
    pf = 32 // bits
    mask = (1 << bits) - 1
    parts = [((p >> (j * bits)) & mask) for j in range(pf)]
    u = torch.stack(parts, dim=-1).reshape(*p.shape[:-1], p.shape[-1] * pf)[..., :K]
    return (u - (1 << (bits - 1))).to(torch.int8)


def engram_fp8_rows(x):
    """[n, D] float -> (E4M3 [n, D], BF16 scale [n]): the #68296 engram_fp8_embedding layout.

    One scale per row, scale = bf16(amax / 448) (1 for an all-zero row),
    codes = clamp(x / scale, +-448) rounded to E4M3.
    """
    torch = _torch()
    xf = x.float()
    s = (xf.abs().amax(-1) / ENGRAM_FP8_MAX).to(torch.bfloat16)
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = (
        (xf / s.float().unsqueeze(-1))
        .clamp_(-ENGRAM_FP8_MAX, ENGRAM_FP8_MAX)
        .to(torch.float8_e4m3fn)
    )
    return q, s


class EngramStats:
    """Error of the FP8 table against its BF16 source, accumulated chunk by chunk (float64 sums)."""

    HIST_MAX, HIST_BINS = 0.2, 20000

    def __init__(self):
        self.n = self.rows = self.zero_rows = 0
        self.sx2 = self.se2 = self.sax = self.sae = self.row_rel_sum = 0.0
        self.max_ae = self.row_rel_max = 0.0
        self.over = 0
        self.hist = None

    def update(self, x, deq):
        torch = _torch()
        xf, df = x.float(), deq.float()
        e = df - xf
        self.n += xf.numel()
        self.rows += xf.shape[0]
        self.sx2 += float(xf.square().sum(dtype=torch.float64))
        self.se2 += float(e.square().sum(dtype=torch.float64))
        self.sax += float(xf.abs().sum(dtype=torch.float64))
        self.sae += float(e.abs().sum(dtype=torch.float64))
        self.max_ae = max(self.max_ae, float(e.abs().max()) if e.numel() else 0.0)
        xn = xf.norm(dim=-1)
        live = xn > 0
        self.zero_rows += int((~live).sum())
        rel = e.norm(dim=-1)[live] / xn[live]
        if rel.numel():
            self.row_rel_sum += float(rel.sum(dtype=torch.float64))
            self.row_rel_max = max(self.row_rel_max, float(rel.max()))
            self.over += int((rel > self.HIST_MAX).sum())
            h = torch.histc(
                rel.clamp_max(self.HIST_MAX),
                bins=self.HIST_BINS,
                min=0.0,
                max=self.HIST_MAX,
            ).cpu()
            self.hist = h if self.hist is None else self.hist + h

    def result(self) -> dict:
        live = self.rows - self.zero_rows
        p99 = None
        if self.hist is not None and live:
            c = self.hist.double().cumsum(0)
            i = int((c >= 0.99 * float(c[-1])).nonzero()[0])
            p99 = (i + 1) * self.HIST_MAX / self.HIST_BINS
        rel = math.sqrt(self.se2 / self.sx2) if self.sx2 > 0 else 0.0
        return {
            "rows": self.rows,
            "elements": self.n,
            "zero_rows": self.zero_rows,
            "max_abs_err": self.max_ae,
            "mean_abs_err": self.sae / max(1, self.n),
            "mean_abs_value": self.sax / max(1, self.n),
            "rel_abs_err": self.sae / self.sax if self.sax > 0 else 0.0,
            "rel_l2": rel,
            "snr_db": (10 * math.log10(self.sx2 / self.se2)) if self.se2 > 0 else None,
            "row_rel_l2_mean": self.row_rel_sum / live if live else 0.0,
            "row_rel_l2_p99": p99,
            "row_rel_l2_max": self.row_rel_max,
        }


# ---------------------------------------------------------------- plan
class Op:
    """One logical source tensor -> output tensor(s).

    kind: copy | expert_split | engram_fp8 | fp8copy | int | dfly_copy
    src:  "int4" | "bf16"
    """

    __slots__ = (
        "kind",
        "src",
        "src_file",
        "name",
        "dtype",
        "shape",
        "outs",
        "fmt",
        "cls",
        "aux",
    )

    def __init__(
        self, kind, src, src_file, name, dtype, shape, outs, fmt, cls, aux=None
    ):
        self.kind, self.src, self.src_file, self.name = kind, src, src_file, name
        self.dtype, self.shape, self.outs, self.fmt, self.cls, self.aux = (
            dtype,
            shape,
            outs,
            fmt,
            cls,
            aux or {},
        )

    def to_json(self) -> dict:
        return {
            "kind": self.kind,
            "src": self.src,
            "src_file": self.src_file,
            "name": self.name,
            "dtype": self.dtype,
            "shape": self.shape,
            "outs": self.outs,
            "fmt": self.fmt,
            "cls": self.cls,
            "aux": self.aux,
        }

    @staticmethod
    def from_json(d: dict) -> "Op":
        return Op(
            d["kind"],
            d["src"],
            d["src_file"],
            d["name"],
            d["dtype"],
            d["shape"],
            d["outs"],
            d["fmt"],
            d["cls"],
            d["aux"],
        )


def int_outs(name: str, shape: list[int], bits: int, with_shape: bool = True) -> list:
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    N, K = shape
    o = [
        [base + ".weight_packed", "I32", [N, K * bits // 32]],
        [base + ".weight_scale", "BF16", [N, K // GROUP]],
    ]
    if with_shape:
        o.append([base + ".weight_shape", "I32", [2]])
    return o


def load_headers_dir(d: str | Path) -> tuple[dict, dict]:
    d = Path(d)
    idx = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
    out = {}
    for f in sorted(set(idx["weight_map"].values())):
        out[f], _ = read_header(d / f)
    return out, idx


def headers_from_fixture(path: str | Path) -> dict:
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for f, t in c.items():
        out[f] = {}
        for k, v in t.items():
            if isinstance(v, dict):
                out[f][k] = {
                    "dtype": v["dtype"],
                    "shape": v["shape"],
                    "start": v.get("start"),
                    "nbytes": v.get("nbytes", nbytes_of(v["dtype"], v["shape"])),
                }
            else:
                out[f][k] = {"dtype": v[0], "shape": v[1], "start": None, "nbytes": v[2]}
    return out


def _index_headers(hdrs: dict) -> dict[str, tuple[str, dict]]:
    idx = {}
    for f, t in hdrs.items():
        for name, meta in t.items():
            if name in idx:
                raise ValueError(f"tensor {name} in two shards ({idx[name][0]}, {f})")
            idx[name] = (f, meta)
    return idx


def dfly_ops(bf16_dfly_hdrs: dict, variant: str, opts: dict) -> list[Op]:
    """Build drafter ops from the BF16 drafter shard(s).

    variant: "int4" | "bf16" | "none"
    """
    if variant == "none":
        return []
    ops = []
    for f in sorted(bf16_dfly_hdrs):
        for name, v in sorted(bf16_dfly_hdrs[f].items()):
            if not name.startswith(DFLY_PREFIX):
                continue
            if DFLY_PRIVATE_LM_HEAD_RE.match(name):
                raise ValueError(
                    f"BF16 drafter shard {f} unexpectedly contains private head {name}"
                )
            dt, shp = v["dtype"], v["shape"]
            if variant == "int4" and dfly_quantised(name, opts.get("fusion_bf16", False)):
                if dt != "BF16" or len(shp) != 2:
                    raise ValueError(f"{name}: expected 2-D BF16, got {dt}{shp}")
                ops.append(
                    Op(
                        "int",
                        "bf16",
                        f,
                        name,
                        dt,
                        shp,
                        int_outs(name, shp, 4, with_shape=True),
                        "w4a16-g128-sym",
                        "dfly",
                        {"bits": 4},
                    )
                )
            else:
                ops.append(
                    Op(
                        "dfly_copy",
                        "bf16",
                        f,
                        name,
                        dt,
                        shp,
                        [[name, dt, shp]],
                        "passthrough-" + dt.lower(),
                        subclass(name),
                    )
                )
    return ops


def build_plan(
    int4_hdrs: dict,
    bf16_dfly_hdrs: dict,
    opts: dict,
    lm_head_bf16_file: str | None = None,
) -> dict:
    """Build conversion plan: output_shard -> {"ops": [...], "link": src_file|None}.

    lm_head_bf16_file: if set (lm_head sha256 check failed or forced), read
    lm_head.weight from that shard in the BF16 root instead of the INT4 root.
    """
    all_int4 = _index_headers(int4_hdrs)
    # Track expert scales and FP8 scales consumed by another op in the same/other shard.
    consumed_scales: set[str] = set()
    for name, (f, v) in all_int4.items():
        if name.startswith(DFLY_PREFIX):
            continue
        if INT4_EXPERT_PACKED_RE.match(name):
            sc_name = name[: -len("_packed")] + "_scale"
            if sc_name not in all_int4:
                raise ValueError(f"expert tensor {name} missing companion {sc_name}")
            consumed_scales.add(sc_name)
        elif v["dtype"] == "F8_E4M3" and name.endswith(".weight"):
            base = name[: -len("weight")]
            sc_name = (
                base + "weight_scale"
                if (base + "weight_scale") in all_int4
                else base + "weight_scale_inv"
            )
            if sc_name not in all_int4:
                raise ValueError(f"FP8 tensor {name} missing companion scale")
            consumed_scales.add(sc_name)

    scale_out_name = opts.get("fp8_scale_name", "weight_scale")
    weight_shape = opts.get("weight_shape", True)
    jobs: dict = {}
    shapes_specs: list = []

    for f in sorted(int4_hdrs):
        ops: list[Op] = []
        for name in sorted(int4_hdrs[f]):
            v = int4_hdrs[f][name]
            if name.startswith(DFLY_PREFIX):
                # Drop Tencent's FP8 drafter and model.dfly_layers.lm_head completely.
                continue
            if name in consumed_scales:
                continue
            dt, shp = v["dtype"], v["shape"]
            m = INT4_EXPERT_PACKED_RE.match(name)
            if m:
                if dt != "I32" or len(shp) != 3:
                    raise ValueError(
                        f"expert packed tensor {name} is {dt}{shp}, expected I32 3-D"
                    )
                sc_name = name[: -len("_packed")] + "_scale"
                sc_file, sc_meta = all_int4[sc_name]
                if sc_meta["dtype"] != "BF16" or len(sc_meta["shape"]) != 3:
                    raise ValueError(
                        f"expert scale tensor {sc_name} is {sc_meta['dtype']}{sc_meta['shape']}, "
                        "expected BF16 3-D"
                    )
                E, R, K_packed = shp
                K_full = K_packed * 8
                K_groups = sc_meta["shape"][2]
                if sc_meta["shape"][:2] != [E, R] or K_groups * GROUP != K_full:
                    raise ValueError(
                        f"{name} {shp} vs {sc_name} {sc_meta['shape']} mismatch "
                        f"(expected [{E}, {R}, {K_full // GROUP}])"
                    )
                pre = name.rsplit(".", 1)[0]
                fused = m.group(2) == "gate_up_proj"
                if fused and R % 2:
                    raise ValueError(f"{name}: odd fused rows {R}")
                projs = (
                    [("gate_proj", 0, R // 2), ("up_proj", R // 2, R)]
                    if fused
                    else [("down_proj", 0, R)]
                )
                outs = []
                for e in range(E):
                    for p, a, b in projs:
                        outs.append([f"{pre}.{e}.{p}.weight_packed", "I32", [b - a, K_packed]])
                        outs.append([f"{pre}.{e}.{p}.weight_scale", "BF16", [b - a, K_groups]])
                        if weight_shape:
                            shapes_specs.append(
                                [f"{pre}.{e}.{p}.weight_shape", "I32", [2], [b - a, K_full]]
                            )
                ops.append(
                    Op(
                        "expert_split",
                        "int4",
                        f,
                        name,
                        dt,
                        shp,
                        outs,
                        "w4a16-g128-sym (byte copy from INT4)",
                        "routed_expert",
                        {
                            "projs": projs,
                            "scale_src": sc_name,
                            "scale_file": sc_file,
                            "K_full": K_full,
                        },
                    )
                )
            elif ENGRAM_TABLE_RE.match(name):
                if dt != "BF16" or len(shp) != 2:
                    raise ValueError(f"Engram table {name} is {dt}{shp}, expected BF16 2-D")
                scale = name[: -len("weight")] + "weight_scale_inv"
                outs = [[name, "F8_E4M3", shp], [scale, "BF16", [shp[0]]]]
                ops.append(Op("engram_fp8", "int4", f, name, dt, shp, outs, ENGRAM_FMT, "engram_table"))
            elif dt == "F8_E4M3" and name.endswith(".weight"):
                base = name[: -len("weight")]
                sc_name = (
                    base + "weight_scale"
                    if (base + "weight_scale") in all_int4
                    else base + "weight_scale_inv"
                )
                sc_file, sc_meta = all_int4[sc_name]
                N, K = shp
                if sc_meta["shape"] != [-(-N // 128), -(-K // 128)]:
                    raise ValueError(
                        f"{name}: FP8 scale {sc_meta['shape']} != block-128 grid"
                    )
                outs = [
                    [name, "F8_E4M3", shp],
                    [base + scale_out_name, sc_meta["dtype"], sc_meta["shape"]],
                ]
                ops.append(
                    Op(
                        "fp8copy",
                        "int4",
                        f,
                        name,
                        dt,
                        shp,
                        outs,
                        "fp8-e4m3-block128 (byte copy)",
                        subclass(name),
                        {"scale_src": sc_name, "scale_file": sc_file},
                    )
                )
            elif name == "lm_head.weight" and lm_head_bf16_file is not None:
                ops.append(
                    Op(
                        "copy",
                        "bf16",
                        lm_head_bf16_file,
                        name,
                        dt,
                        shp,
                        [[name, dt, shp]],
                        "passthrough-bf16 (from BF16 repo fallback)",
                        "lm_head",
                    )
                )
            else:
                ops.append(
                    Op(
                        "copy",
                        "int4",
                        f,
                        name,
                        dt,
                        shp,
                        [[name, dt, shp]],
                        "passthrough-" + dt.lower(),
                        subclass(name),
                    )
                )
        if not ops:
            continue
        all_copy = (
            all(o.kind == "copy" and o.src == "int4" for o in ops)
            and len(ops) == len(int4_hdrs[f])
        )
        jobs[f] = {"ops": ops, "link": f if all_copy else None}

    variant = opts["dfly"]
    dops = dfly_ops(bf16_dfly_hdrs, variant, opts)
    if dops:
        jobs[f"model-dfly-{variant}.safetensors"] = {"ops": dops, "link": None}
    if shapes_specs:
        jobs[SHAPES_SHARD] = {"ops": [], "link": None, "shapes": shapes_specs}
    return jobs


def job_specs(job: dict) -> list[tuple[str, str, list[int]]]:
    if "shapes" in job:
        return [(n, d, s) for n, d, s, _ in job["shapes"]]
    return [(n, d, s) for op in job["ops"] for n, d, s in op.outs]


def job_src_files(job: dict) -> list[tuple[str, str]]:
    """List of (src_kind, filename) pairs required to build this job."""
    out: dict[tuple[str, str], None] = {}
    for op in job["ops"]:
        out[(op.src, op.src_file)] = None
        if op.aux.get("scale_file"):
            out[(op.src, op.aux["scale_file"])] = None
    if job.get("link"):
        out[("int4", job["link"])] = None
    return list(out)


def job_hash(out_file: str, job: dict, opts: dict) -> str:
    h = hashlib.sha256()
    h.update(
        json.dumps(
            [
                out_file,
                VERSION,
                opts.get("ct_bitexact", False),
                opts.get("fp8_scale_name", "weight_scale"),
                opts.get("fusion_bf16", False),
            ]
        ).encode()
    )
    if "shapes" in job:
        h.update(json.dumps(job["shapes"]).encode())
    for op in job["ops"]:
        h.update(json.dumps(op.to_json(), sort_keys=True).encode())
    return h.hexdigest()[:16]


def plan_summary(jobs: dict, int4_hdrs: dict) -> dict:
    by_fmt: dict = {}
    by_cls: dict = {}
    out_bytes = link_bytes = total_tensors = 0
    for of, job in jobs.items():
        specs = job_specs(job)
        nb = sum(nbytes_of(d, s) for _, d, s in specs)
        total_tensors += len(specs)
        if job.get("link"):
            link_bytes += nb
        else:
            out_bytes += nb
        for op in job["ops"]:
            o = sum(nbytes_of(d, s) for _, d, s in op.outs)
            a = by_fmt.setdefault(op.fmt, [0, 0, 0])
            a[0] += len(op.outs)
            a[1] += math.prod(op.shape)
            a[2] += o
            c = by_cls.setdefault(op.cls, [0, 0, 0])
            c[0] += len(op.outs)
            c[1] += math.prod(op.shape)
            c[2] += o
        if "shapes" in job:
            n_sh = len(job["shapes"])
            sb = sum(nbytes_of(d, s) for _, d, s, _ in job["shapes"])
            by_cls["expert_weight_shape"] = [n_sh, n_sh * 2, sb]
    src_bytes = sum(v["nbytes"] for t in int4_hdrs.values() for v in t.values())
    dropped_dfly = sum(
        1 for t in int4_hdrs.values() for k in t if k.startswith(DFLY_PREFIX)
    )
    return {
        "int4_source_bytes": src_bytes,
        "int4_dropped_dfly_tensors": dropped_dfly,
        "output_tensors": total_tensors,
        "output_bytes": out_bytes + link_bytes,
        "new_output_bytes": out_bytes,
        "linked_output_bytes": link_bytes,
        "jobs": len(jobs),
        "linked_jobs": sum(1 for j in jobs.values() if j.get("link")),
        "by_format": by_fmt,
        "by_class": by_cls,
    }


def estimate_peak_ram_bytes(workers: int, engram_chunk_rows: int) -> dict:
    """Calculate peak RAM for concurrent n-gram conversion (the dominant phase)."""
    D = 96
    max_rows = 165_008_942
    bf16_in = engram_chunk_rows * D * 2
    fp32_work = engram_chunk_rows * D * 4 * 4  # xf, xf/s, deq, err
    fp8_out = engram_chunk_rows * D * 1
    scales_acc = max_rows * 2  # ~315 MiB worst-case largest table
    runtime = 450 << 20  # Python + torch CPU allocator overhead
    per_worker = bf16_in + fp32_work + fp8_out + scales_acc + runtime
    return {
        "engram_chunk_rows": engram_chunk_rows,
        "per_worker_bytes_calc": per_worker,
        "total_bytes_calc": per_worker * max(1, workers),
        "components_per_worker_mib": {
            "bf16_in": round(bf16_in / (1 << 20), 1),
            "fp32_working_set": round(fp32_work / (1 << 20), 1),
            "fp8_out": round(fp8_out / (1 << 20), 1),
            "accumulated_scales_max": round(scales_acc / (1 << 20), 1),
            "python_torch_runtime_est": round(runtime / (1 << 20), 1),
        },
    }


# ---------------------------------------------------------------- worker I/O
class SrcFiles:
    def __init__(self, roots: dict[str, str]):
        self.roots, self.fh, self.hdr = roots, {}, {}

    def header(self, kind: str, f: str) -> dict:
        key = (kind, f)
        if key not in self.hdr:
            self.hdr[key] = read_header(Path(self.roots[kind]) / f)[0]
        return self.hdr[key]

    def handle(self, kind: str, f: str):
        key = (kind, f)
        if key not in self.fh:
            self.fh[key] = open(Path(self.roots[kind]) / f, "rb", buffering=0)
        return self.fh[key]

    def raw(self, kind: str, f: str, name: str, lo: int | None = None, hi: int | None = None) -> bytearray:
        h = self.header(kind, f)[name]
        start, nb = h["start"], h["nbytes"]
        if lo is not None:
            row = nb // h["shape"][0]
            start, nb = start + lo * row, (hi - lo) * row
        return read_bytes(self.handle(kind, f), start, nb)

    def raw_parts(self, kind: str, f: str, name: str, piece: int = COPY_CHUNK_BYTES):
        h = self.header(kind, f)[name]
        fh = self.handle(kind, f)
        for off in range(0, h["nbytes"], piece):
            yield read_bytes(fh, h["start"] + off, min(piece, h["nbytes"] - off))

    def tensor(self, kind: str, f: str, name: str, lo: int | None = None, hi: int | None = None):
        torch = _torch()
        h = self.header(kind, f)[name]
        shp = list(h["shape"])
        if lo is not None:
            shp[0] = hi - lo
        buf = self.raw(kind, f, name, lo, hi)
        return torch.frombuffer(buf, dtype=tdtype(h["dtype"])).reshape(shp)

    def close(self) -> None:
        for fh in self.fh.values():
            fh.close()
        self.fh.clear()


def _np_bytes(t) -> bytes:
    """Raw little-endian bytes of a CPU tensor, any dtype (bf16/fp8 via integer views)."""
    torch = _torch()
    t = t.contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    elif t.dtype not in (
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
    ):
        t = t.view(torch.uint8)
    return t.numpy().tobytes()


def link_or_copy(src: str | Path, dst: str | Path, mode: str) -> None:
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
        return
    shutil.copyfile(src, dst)


def run_job(args) -> dict:
    """Worker entry: build one output shard. Returns a done-record dict."""
    out_file, job_json, roots, out_dir, opts, threads, nice = args
    apply_nice(nice)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    torch = _torch()
    if threads:
        torch.set_num_threads(threads)
    t0 = time.time()
    out_dir = Path(out_dir)
    tmp = out_dir / STATE_DIR / "tmp" / (out_file + ".partial")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    job = {"ops": [Op.from_json(o) for o in job_json["ops"]], "link": job_json.get("link")}
    if "shapes" in job_json:
        job["shapes"] = job_json["shapes"]
    specs = job_specs(job)
    errs, bytes_in = [], 0
    engram_stats: dict = {}

    if job["link"]:
        src = Path(roots["int4"]) / job["link"]
        dst = out_dir / out_file
        if dst.exists():
            dst.unlink()
        link_or_copy(src, dst, opts.get("link_mode", "hardlink"))
        sz = dst.stat().st_size
        return {
            "out_file": out_file,
            "bytes_out": sz,
            "bytes_in": 0,
            "linked": True,
            "errors": [],
            "seconds": time.time() - t0,
            "size": sz,
        }

    sf = SrcFiles(roots)
    w = ShardWriter(tmp, specs, {"format": "pt", "producer": VERSION})
    try:
        if "shapes" in job:
            for n, d, s, val in job["shapes"]:
                w.write(n, struct.pack("<2i", *val))
        for op in job["ops"]:
            if op.kind in ("copy", "dfly_copy"):
                w.write_parts(op.name, sf.raw_parts(op.src, op.src_file, op.name))
                bytes_in += nbytes_of(op.dtype, op.shape)
            elif op.kind == "fp8copy":
                b1 = sf.raw(op.src, op.src_file, op.name)
                sc_hdr = sf.header(op.src, op.aux["scale_file"])[op.aux["scale_src"]]
                b2 = sf.raw(op.src, op.aux["scale_file"], op.aux["scale_src"])
                bytes_in += len(b1) + len(b2)
                s = torch.frombuffer(bytearray(b2), dtype=tdtype(sc_hdr["dtype"]))
                if not torch.isfinite(s.float()).all() or (s.float() <= 0).any():
                    raise RuntimeError(f"{op.name}: FP8 scale not finite/positive")
                w.write(op.outs[0][0], b1)
                w.write(op.outs[1][0], b2)
            elif op.kind == "expert_split":
                # Pure byte copy with new order: no dequantization, no rounding.
                E, R, K_packed = op.shape
                sc_name = op.aux["scale_src"]
                sc_file = op.aux["scale_file"]
                pre = op.name.rsplit(".", 1)[0]
                p_hdr = sf.header(op.src, op.src_file)[op.name]
                s_hdr = sf.header(op.src, sc_file)[sc_name]
                p_row_bytes = K_packed * DTYPE_SIZE["I32"]
                s_row_bytes = s_hdr["shape"][2] * DTYPE_SIZE["BF16"]
                p_exp_bytes = R * p_row_bytes
                s_exp_bytes = R * s_row_bytes
                chunk = max(1, int(opts.get("expert_chunk") or EXPERT_SPLIT_CHUNK))
                projs = op.aux["projs"]
                for lo in range(0, E, chunk):
                    hi = min(E, lo + chunk)
                    p_buf = memoryview(sf.raw(op.src, op.src_file, op.name, lo, hi))
                    s_buf = memoryview(sf.raw(op.src, sc_file, sc_name, lo, hi))
                    bytes_in += p_buf.nbytes + s_buf.nbytes
                    for i, e in enumerate(range(lo, hi)):
                        p_base = i * p_exp_bytes
                        s_base = i * s_exp_bytes
                        for pname, a, b in projs:
                            p_slice = p_buf[p_base + a * p_row_bytes : p_base + b * p_row_bytes]
                            s_slice = s_buf[s_base + a * s_row_bytes : s_base + b * s_row_bytes]
                            # Sanity check scales finite & > 0 (zero-copy view).
                            sv = torch.frombuffer(
                                bytearray(s_slice), dtype=torch.bfloat16
                            ).float()
                            if not torch.isfinite(sv).all() or (sv <= 0).any():
                                raise RuntimeError(
                                    f"{pre}.{e}.{pname}: expert scale not finite/positive"
                                )
                            w.write(f"{pre}.{e}.{pname}.weight_packed", p_slice)
                            w.write(f"{pre}.{e}.{pname}.weight_scale", s_slice)
            elif op.kind == "engram_fp8":
                N, D = op.shape
                step = max(1, int(opts.get("engram_chunk_rows") or ENGRAM_CHUNK_ROWS))
                st, scales = EngramStats(), []

                def fp8_rows(op=op, N=N, step=step, st=st, scales=scales):
                    for lo in range(0, N, step):
                        hi = min(N, lo + step)
                        x = sf.tensor(op.src, op.src_file, op.name, lo, hi)
                        if not torch.isfinite(x).all():
                            raise RuntimeError(
                                f"{op.name}: non-finite BF16 rows in [{lo}, {hi})"
                            )
                        q, s = engram_fp8_rows(x)
                        st.update(x, q.float() * s.float().unsqueeze(-1))
                        scales.append(s.cpu())
                        out_b = _np_bytes(q)
                        del x, q, s
                        yield out_b

                w.write_parts(op.outs[0][0], fp8_rows())
                w.write(op.outs[1][0], _np_bytes(torch.cat(scales)))
                bytes_in += N * D * 2
                engram_stats[op.name] = st.result()
                errs.append([op.name, op.fmt, engram_stats[op.name]["rel_l2"]])
            elif op.kind == "int":
                bits = op.aux["bits"]
                x = sf.tensor(op.src, op.src_file, op.name)
                bytes_in += x.numel() * 2
                q, s, e2, r2 = rtn_quant(
                    x, bits, ct_bitexact=opts.get("ct_bitexact", False)
                )
                p = pack_int32(q, bits)
                base = op.outs[0][0][: -len(".weight_packed")]
                errs.append(
                    [base, op.fmt, float((e2 / r2).sqrt()) if float(r2) > 0 else 0.0]
                )
                w.write(op.outs[0][0], _np_bytes(p))
                w.write(op.outs[1][0], _np_bytes(s))
                w.write(op.outs[2][0], struct.pack("<2i", *op.shape))
            else:
                raise RuntimeError(f"unknown op kind: {op.kind}")
        w.close()
    except BaseException:
        try:
            w.f.close()
        except Exception:
            pass
        raise
    finally:
        sf.close()
    final = out_dir / out_file
    os.replace(tmp, final)
    rec = {
        "out_file": out_file,
        "bytes_out": final.stat().st_size,
        "bytes_in": bytes_in,
        "linked": False,
        "errors": errs,
        "seconds": time.time() - t0,
        "size": final.stat().st_size,
    }
    if engram_stats:
        rec["engram_stats"] = engram_stats
    return rec


# ---------------------------------------------------------------- HF download (anonymous, pinned rev)
def hf_url(repo: str, rev: str, f: str) -> str:
    return f"{HF_BASE}/{repo}/resolve/{rev}/{f}"


def _req(url: str, headers: dict | None = None, timeout: int = 120):
    """Strictly anonymous HTTP request (never attaches HF_TOKEN)."""
    h = {"User-Agent": "hy41_testpack/1.0"}
    h.update(headers or {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)


def remote_header(repo: str, rev: str, f: str) -> dict:
    for attempt in range(5):
        try:
            n = struct.unpack(
                "<Q", _req(hf_url(repo, rev, f), {"Range": "bytes=0-7"}).read(8)
            )[0]
            h = json.loads(
                _req(hf_url(repo, rev, f), {"Range": f"bytes=8-{7 + n}"}).read()
            )
            base = 8 + n
            h.pop("__metadata__", None)
            return {
                k: {
                    "dtype": v["dtype"],
                    "shape": v["shape"],
                    "start": base + v["data_offsets"][0],
                    "nbytes": v["data_offsets"][1] - v["data_offsets"][0],
                }
                for k, v in h.items()
            }
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _head_noredirect(url: str, timeout: int = 60):
    """Anonymous HEAD without following redirect so X-Linked-* headers can be read."""
    h = {"User-Agent": "hy41_testpack/1.0"}
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        return opener.open(
            urllib.request.Request(url, headers=h, method="HEAD"), timeout=timeout
        ).headers
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            return e.headers
        raise


def lfs_meta(repo: str, rev: str, f: str) -> tuple[str | None, int | None]:
    """(sha256, size) of an LFS file from the hub itself at pinned `rev`."""
    sha = size = None
    for attempt in range(5):
        try:
            hd = _head_noredirect(hf_url(repo, rev, f))
            et = (hd.get("X-Linked-Etag") or "").strip('"')
            if re.fullmatch(r"[0-9a-f]{64}", et):
                sha = et
                sz = hd.get("X-Linked-Size")
                size = int(sz) if sz and sz.isdigit() else None
            break
        except Exception:
            if attempt == 4:
                break
            time.sleep(2**attempt)
    if sha is None:
        d = os.path.dirname(f)
        try:
            url = f"{HF_BASE}/api/models/{repo}/tree/{rev}" + (f"/{d}" if d else "")
            items = json.loads(_req(url).read())
            for it in items:
                if it.get("path") == f and isinstance(it.get("lfs"), dict):
                    oid = str(it["lfs"].get("oid") or it["lfs"].get("sha256") or "")
                    if re.fullmatch(r"[0-9a-f]{64}", oid):
                        sha, size = oid, it["lfs"].get("size")
        except Exception:
            pass
    return sha, (int(size) if size is not None else None)


def download(
    repo: str,
    rev: str,
    f: str,
    dst: str | Path,
    chunk: int = 16 << 20,
    verify_sha: bool = True,
    expected_sha: str | None = None,
    expected_size: int | None = None,
    max_attempts: int = 8,
) -> int:
    """Single-stream anonymous download with resume and sha256 verification."""
    dst = Path(dst)
    if dst.exists():
        if verify_sha and expected_sha:
            got = sha256_file(dst)
            if got != expected_sha:
                raise IOError(
                    f"existing file {dst} sha256 mismatch: {got} != {expected_sha}"
                )
        return dst.stat().st_size
    part = dst.with_name(dst.name + ".part")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if expected_sha is not None:
        want_sha, want_size = expected_sha, expected_size
    elif verify_sha:
        want_sha, want_size = lfs_meta(repo, rev, f)
    else:
        want_sha, want_size = None, expected_size
    if verify_sha and want_sha is None and f.endswith(".safetensors"):
        raise IOError(
            f"no LFS sha256 for {repo}@{rev}/{f}; refusing an unverified shard"
        )
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            have = part.stat().st_size if part.exists() else 0
            if want_size is not None and have > want_size:
                part.unlink()
                have = 0
            sha = hashlib.sha256()
            if have and verify_sha:
                with open(part, "rb") as fh:
                    for b in iter(lambda: fh.read(chunk), b""):
                        sha.update(b)
            r = _req(
                hf_url(repo, rev, f),
                {"Range": f"bytes={have}-"} if have else None,
                timeout=300,
            )
            with open(part, "ab") as out:
                for b in iter(lambda: r.read(chunk), b""):
                    out.write(b)
                    if verify_sha:
                        sha.update(b)
            got = part.stat().st_size
            if want_size is not None and got != want_size:
                if got > want_size:
                    part.unlink()
                raise IOError(f"size mismatch for {f}: {got} != {want_size}")
            if want_sha is not None and sha.hexdigest() != want_sha:
                part.unlink()
                raise IOError(
                    f"sha256 mismatch for {f}: {sha.hexdigest()} != {want_sha}"
                )
            os.replace(part, dst)
            return dst.stat().st_size
        except Exception as e:
            if attempt == attempts - 1:
                raise
            print(f"[fetch] {f}: {e}; retry {attempt + 1}", flush=True)
            time.sleep(min(60, 2**attempt))
    raise IOError(f"download failed for {f}")


def repo_files(repo: str, rev: str) -> list[str]:
    d = json.loads(_req(f"{HF_BASE}/api/models/{repo}/tree/{rev}").read())
    return [it["path"] for it in d if isinstance(it, dict) and it.get("type") == "file"]


def sha256_file(p: str | Path, chunk: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb", buffering=0) as fh:
        buf = bytearray(chunk)
        mv = memoryview(buf)
        while True:
            n = fh.readinto(mv)
            if not n:
                break
            h.update(mv[:n])
    return h.hexdigest()


def _sha256_local_tensor(path: str | Path, name: str, chunk: int = 64 << 20) -> tuple[str, dict]:
    hdr, _ = read_header(path)
    if name not in hdr:
        raise KeyError(f"{name} not in {path}")
    info = hdr[name]
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as fh:
        fh.seek(info["start"])
        rem = info["nbytes"]
        buf = bytearray(min(chunk, max(1, rem)))
        mv = memoryview(buf)
        while rem > 0:
            take = min(rem, len(buf))
            n = fh.readinto(mv[:take])
            if not n:
                raise IOError(f"short read hashing {name} in {path}")
            h.update(mv[:n])
            rem -= n
    return h.hexdigest(), info


def _sha256_remote_tensor(
    repo: str, rev: str, f: str, name: str, chunk: int = 64 << 20
) -> tuple[str, dict]:
    hdr = remote_header(repo, rev, f)
    if name not in hdr:
        raise KeyError(f"{name} not in {repo}@{rev}/{f}")
    info = hdr[name]
    h = hashlib.sha256()
    start = info["start"]
    end = start + info["nbytes"]
    pos = start
    while pos < end:
        hi = min(end, pos + chunk) - 1
        data = _req(
            hf_url(repo, rev, f),
            {"Range": f"bytes={pos}-{hi}"},
            timeout=300,
        ).read()
        if len(data) != (hi - pos + 1):
            raise IOError(f"short range read for {repo}@{rev}/{f} [{pos}-{hi}]")
        h.update(data)
        pos = hi + 1
    return h.hexdigest(), info


def check_lm_head_match(
    int4_src: Path | None,
    bf16_src: Path | None,
    int4_repo: str | None,
    int4_rev: str,
    bf16_repo: str | None,
    bf16_rev: str,
    int4_lm_file: str = LM_HEAD_SHARD,
    bf16_lm_file: str = LM_HEAD_SHARD,
    local_only: bool = False,
) -> dict:
    """Compare sha256 of lm_head.weight raw bytes between INT4 and BF16 repos."""
    int4_p = (int4_src / int4_lm_file) if int4_src else None
    bf16_p = (bf16_src / bf16_lm_file) if bf16_src else None

    try:
        if int4_p and int4_p.exists():
            h1, m1 = _sha256_local_tensor(int4_p, "lm_head.weight")
            src1 = str(int4_p)
        elif not local_only and int4_repo:
            h1, m1 = _sha256_remote_tensor(int4_repo, int4_rev, int4_lm_file, "lm_head.weight")
            src1 = f"{int4_repo}@{int4_rev}/{int4_lm_file}"
        else:
            return {"status": "skipped", "reason": "INT4 lm_head shard unavailable"}

        if bf16_p and bf16_p.exists():
            h2, m2 = _sha256_local_tensor(bf16_p, "lm_head.weight")
            src2 = str(bf16_p)
        elif not local_only and bf16_repo:
            h2, m2 = _sha256_remote_tensor(bf16_repo, bf16_rev, bf16_lm_file, "lm_head.weight")
            src2 = f"{bf16_repo}@{bf16_rev}/{bf16_lm_file}"
        else:
            return {"status": "skipped", "reason": "BF16 lm_head shard unavailable"}
    except Exception as e:
        return {"status": "error", "reason": str(e)}

    meta_ok = (m1["dtype"] == m2["dtype"] and m1["shape"] == m2["shape"] and m1["nbytes"] == m2["nbytes"])
    match = meta_ok and (h1 == h2)
    return {
        "status": "match" if match else "mismatch",
        "int4_source": src1,
        "bf16_source": src2,
        "int4_sha256": h1,
        "bf16_sha256": h2,
        "dtype": m1["dtype"],
        "shape": m1["shape"],
        "nbytes": m1["nbytes"],
        "use_bf16_fallback": not match,
    }


# ---------------------------------------------------------------- config / index / tensor counts
def write_config_and_index(
    cfg_src: str | Path,
    out: str | Path,
    jobs: dict,
    variant: str,
    opts: dict,
    extra_files: list[tuple[Path, str]] | None = None,
) -> dict:
    """Write config.json (sourced from BF16 repo) and recomputed model.safetensors.index.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(cfg_src).read_text(encoding="utf-8"))
    qc = quant_config(
        variant,
        opts.get("fp8_scale_name", "weight_scale"),
        opts.get("fusion_bf16", False),
    )
    cfg.pop("quantization_config", None)
    tc = cfg.setdefault("text_config", {})
    tc["quantization_config"] = qc
    tc["engram_fp8_embedding"] = True
    (out / "config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    wm, total = {}, 0
    for of, job in jobs.items():
        for n, d, s in job_specs(job):
            if n in wm:
                raise RuntimeError(f"duplicate output tensor {n}")
            wm[n] = of
            total += nbytes_of(d, s)
    idx = {
        "metadata": {"total_size": total, "producer": VERSION},
        "weight_map": dict(sorted(wm.items())),
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps(idx, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    for src_p, dst_name in extra_files or []:
        dst_p = out / dst_name
        if src_p.is_file() and not dst_p.exists():
            shutil.copyfile(src_p, dst_p)
    return idx


def tensor_class_counts(pack_dir: str | Path) -> dict:
    """Group all output tensors by (digits->N name, dtype)."""
    pack_dir = Path(pack_dir)
    idx = json.loads(
        (pack_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    classes: dict[tuple[str, str], dict] = {}
    total_tensors = total_bytes = 0
    for f in shards:
        hdr, _ = read_header(pack_dir / f)
        for name, info in hdr.items():
            if name not in wm:
                continue
            cname = re.sub(r"\d+", "N", name)
            dt = info["dtype"]
            key = (cname, dt)
            ent = classes.setdefault(
                key, {"name": cname, "dtype": dt, "count": 0, "bytes": 0, "shapes": set()}
            )
            ent["count"] += 1
            ent["bytes"] += info["nbytes"]
            ent["shapes"].add(tuple(info["shape"]))
            total_tensors += 1
            total_bytes += info["nbytes"]
    out_classes = []
    for (_, _), ent in sorted(classes.items()):
        out_classes.append(
            {
                "name": ent["name"],
                "dtype": ent["dtype"],
                "count": ent["count"],
                "bytes": ent["bytes"],
                "shapes": [list(s) for s in sorted(ent["shapes"])],
            }
        )
    return {
        "tensors": total_tensors,
        "bytes": total_bytes,
        "classes": out_classes,
    }


def write_manifest(out: Path, jobs: dict, done: dict, lm_head_check: dict | None = None) -> dict:
    errs, eng = {}, {}
    for rec in done.values():
        for name, fmt, rel in rec.get("errors", []):
            errs[name] = rel
        eng.update(rec.get("engram_stats") or {})
    with open(out / "hy41-manifest.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for of, job in jobs.items():
            for op in job["ops"]:
                row = {
                    "name": op.name,
                    "src": op.src,
                    "src_file": op.src_file,
                    "src_dtype": op.dtype,
                    "src_shape": op.shape,
                    "class": op.cls,
                    "format": op.fmt,
                    "out_shard": of,
                    "out_tensors": len(op.outs),
                }
                if op.kind == "engram_fp8" and op.name in eng:
                    row["engram_fp8_error"] = eng[op.name]
                elif op.kind == "int":
                    base = op.outs[0][0][: -len(".weight_packed")]
                    if base in errs:
                        row["rel_rms"] = errs[base]
                fh.write(json.dumps(row) + "\n")
            if "shapes" in job:
                fh.write(
                    json.dumps(
                        {
                            "name": "(weight_shape tensors)",
                            "count": len(job["shapes"]),
                            "out_shard": of,
                            "format": "I32[2]",
                        }
                    )
                    + "\n"
                )
    summary = {
        "version": VERSION,
        "quantised_drafter_tensors": sum(
            1 for job in jobs.values() for op in job["ops"] if op.kind == "int"
        ),
        "lm_head_check": lm_head_check,
    }
    if eng:
        summary["engram_fp8"] = {"format": ENGRAM_FMT, "tables": dict(sorted(eng.items()))}
    return summary


def write_checksums(dirs: list[Path], src_dir: Path | None = None, source_repo: str = DEFAULT_INT4_REPO, jobs: int = 8) -> dict:
    """Write SHA256SUMS per dir + PULL-MANIFEST.json in dirs[0]."""
    main_dir = dirs[0]
    tasks = []
    for d in dirs:
        for f in sorted(os.listdir(d)):
            p = d / f
            if (
                p.is_file()
                and f not in ("SHA256SUMS", "PULL-MANIFEST.json")
                and not f.endswith((".partial", ".part"))
            ):
                tasks.append((d, f))
    main_files = {f for d, f in tasks if d == main_dir}
    entries: dict[str, dict] = {}

    def one(df):
        d, f = df
        p = d / f
        origin, ref = "pack", None
        if d != main_dir and f in main_files and os.path.samefile(p, main_dir / f):
            origin, ref = "link", f
        elif src_dir is not None and (src_dir / f).exists() and os.path.samefile(p, src_dir / f):
            origin, ref = "source", f
        digest = None if origin == "link" else sha256_file(p)
        return d, f, {"size": p.stat().st_size, "sha256": digest, "origin": origin, "ref": ref}

    with cf.ThreadPoolExecutor(max(1, jobs)) as ex:
        for d, f, e in ex.map(one, tasks):
            entries.setdefault(d.name, {})[f] = e
    for d in dirs:
        e = entries.get(d.name, {})
        lines = []
        for f, v in sorted(e.items()):
            sha = v["sha256"] or entries[main_dir.name][v["ref"]]["sha256"]
            v["sha256"] = sha
            lines.append(f"{sha}  {f}\n")
        (d / "SHA256SUMS").write_text("".join(lines), encoding="utf-8", newline="\n")
    man = {
        "version": VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "main": main_dir.name,
        "dirs": entries,
        "bytes_pack": sum(
            v["size"] for e in entries.values() for v in e.values() if v["origin"] == "pack"
        ),
        "bytes_source": sum(
            v["size"] for e in entries.values() for v in e.values() if v["origin"] == "source"
        ),
        "source_repo": source_repo,
    }
    (main_dir / "PULL-MANIFEST.json").write_text(
        json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return man


def check_disk_space(
    target_dir: Path,
    need_bytes: int,
    label: str = "",
) -> tuple[int, int]:
    probe = target_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    tag = f" ({label})" if label else ""
    print(
        f"[disk]{tag} free={free / 1e9:.2f} GB, required={need_bytes / 1e9:.2f} GB "
        f"at {probe}",
        flush=True,
    )
    if free < need_bytes:
        raise SystemExit(
            f"ERROR: insufficient disk space at {probe}: "
            f"{free / 1e9:.2f} GB free < {need_bytes / 1e9:.2f} GB required"
        )
    return free, need_bytes


def parse_stop_at(v: str | None) -> float | None:
    if not v:
        return None
    if re.fullmatch(r"\d{9,}(\.\d+)?", v):
        return float(v)
    if re.fullmatch(r"\d{1,2}:\d{2}", v):
        h, m = map(int, v.split(":"))
        now = time.localtime()
        t = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, h, m, 0, 0, 0, -1))
        return t if t > time.time() else t + 86400
    return time.mktime(time.strptime(v, "%Y-%m-%dT%H:%M"))


# ---------------------------------------------------------------- verify
def verify_shard(args) -> tuple[str, int, int, list[str]]:
    """Verify one shard."""
    out, f, entries, check_values = args
    torch = _torch()
    fails = []
    hdr, _ = read_header(Path(out) / f)
    keys = set(hdr)
    want = set(entries)
    for n in sorted(want - keys):
        fails.append(f"{f}: indexed tensor {n} absent")
    for n in sorted(keys - want):
        fails.append(f"{f}: unindexed tensor {n}")
    size = sum(v["nbytes"] for v in hdr.values())
    starts = sorted((v["start"], v["nbytes"]) for v in hdr.values())
    pos = starts[0][0] if starts else 0
    for s, nb in starts:
        if s != pos:
            fails.append(f"{f}: data hole/overlap at {s}")
            break
        pos += nb
    if starts and Path(out, f).stat().st_size != pos:
        fails.append(f"{f}: file size {Path(out, f).stat().st_size} != data end {pos}")
    groups = 0
    with open(Path(out) / f, "rb") as fh:
        for n, v in hdr.items():
            if DFLY_PRIVATE_LM_HEAD_RE.match(n):
                fails.append(f"{f}: forbidden private drafter head {n} present")
            if n.endswith(".weight_packed"):
                base = n[: -len(".weight_packed")]
                if "logit_correction" in base or "confidence_head" in base or re.search(
                    r"mtp_fusion\.gate\d*$", base
                ):
                    fails.append(f"{n}: must remain BF16, found weight_packed")
                sc = hdr.get(base + ".weight_scale")
                if sc is None:
                    fails.append(f"{n}: no weight_scale in the same shard")
                    continue
                if v["dtype"] != "I32" or sc["dtype"] not in ("BF16", "F16", "F32"):
                    fails.append(f"{n}: dtype {v['dtype']}/{sc['dtype']}")
                N, P = v["shape"][-2], v["shape"][-1]
                G = sc["shape"][-1]
                bits = 4 if G * GROUP == P * 8 else (8 if G * GROUP == P * 4 else None)
                if bits is None or sc["shape"][:-1] != v["shape"][:-1]:
                    fails.append(
                        f"{n}: packed {v['shape']} vs scale {sc['shape']}: "
                        f"group count does not match K/{GROUP}"
                    )
                groups += math.prod(sc["shape"])
                if check_values:
                    s = torch.frombuffer(
                        read_bytes(fh, sc["start"], sc["nbytes"]),
                        dtype=tdtype(sc["dtype"]),
                    ).float()
                    if not torch.isfinite(s).all():
                        fails.append(f"{n}: non-finite scale")
                    elif (s <= 0).any():
                        fails.append(f"{n}: non-positive scale")
                ws = hdr.get(base + ".weight_shape")
                if ws is not None and check_values and bits is not None:
                    val = list(struct.unpack("<2i", bytes(read_bytes(fh, ws["start"], 8))))
                    if val != [N, P * (32 // bits)]:
                        fails.append(
                            f"{base}.weight_shape {val} != [{N}, {P * (32 // bits)}]"
                        )
            elif n.endswith(".weight_shape"):
                pass
            elif v["dtype"] == "F8_E4M3" and ENGRAM_TABLE_RE.match(n):
                sc = hdr.get(n[: -len("weight")] + "weight_scale_inv")
                if sc is None:
                    fails.append(
                        f"{n}: FP8 Engram table without weight_scale_inv in the same shard"
                    )
                    continue
                if (
                    len(v["shape"]) != 2
                    or sc["dtype"] != "BF16"
                    or sc["shape"] != v["shape"][:1]
                ):
                    fails.append(
                        f"{n}: FP8 Engram table {v['shape']} with scale "
                        f"{sc['dtype']}{sc['shape']}, expected BF16 [{v['shape'][0]}]"
                    )
                elif check_values:
                    nb, bad = sc["nbytes"], False
                    for off in range(0, nb, 64 << 20):
                        s = torch.frombuffer(
                            read_bytes(fh, sc["start"] + off, min(64 << 20, nb - off)),
                            dtype=torch.bfloat16,
                        ).float()
                        bad |= bool(not torch.isfinite(s).all() or (s <= 0).any())
                    if bad:
                        fails.append(f"{n}: FP8 Engram row scale not finite/positive")
            elif v["dtype"] == "F8_E4M3":
                base = n[: -len("weight")]
                sc = hdr.get(base + "weight_scale") or hdr.get(base + "weight_scale_inv")
                if sc is None:
                    fails.append(f"{n}: FP8 weight without scale")
                    continue
                N, K = v["shape"]
                if sc["shape"] != [-(-N // 128), -(-K // 128)]:
                    fails.append(f"{n}: FP8 scale {sc['shape']} != block-128 grid")
                if check_values:
                    s = torch.frombuffer(
                        read_bytes(fh, sc["start"], sc["nbytes"]),
                        dtype=tdtype(sc["dtype"]),
                    ).float()
                    if not torch.isfinite(s).all() or (s <= 0).any():
                        fails.append(f"{n}: FP8 scale not finite/positive")
    return f, size, groups, fails


def stream_check(out_dir: Path, of: str, job: dict, roots: dict[str, str]) -> list[str]:
    """Check one finished output shard while its source shards are still on disk."""
    if job.get("link"):
        s = Path(roots["int4"]) / job["link"]
        if s.exists() and s.stat().st_size != (out_dir / of).stat().st_size:
            return [f"{of}: linked shard size differs from its source"]
        return []
    _, _, _, fails = verify_shard((str(out_dir), of, [n for n, _, _ in job_specs(job)], True))
    srcf, outf = SrcFiles(roots), SrcFiles({"out": str(out_dir)})
    try:
        for op in job["ops"]:
            if op.kind == "expert_split":
                E, R, _ = op.shape
                sc_name, sc_file = op.aux["scale_src"], op.aux["scale_file"]
                pre = op.name.rsplit(".", 1)[0]
                for e in sorted({0, E - 1}):
                    pw = srcf.raw(op.src, op.src_file, op.name, e, e + 1)
                    sw = srcf.raw(op.src, sc_file, sc_name, e, e + 1)
                    p_row = len(pw) // R
                    s_row = len(sw) // R
                    for pname, a, b in op.aux["projs"]:
                        base = f"{pre}.{e}.{pname}"
                        got_p = outf.raw("out", of, base + ".weight_packed")
                        got_s = outf.raw("out", of, base + ".weight_scale")
                        if bytes(got_p) != bytes(pw[a * p_row : b * p_row]):
                            fails.append(f"{base}.weight_packed byte mismatch vs source")
                        if bytes(got_s) != bytes(sw[a * s_row : b * s_row]):
                            fails.append(f"{base}.weight_scale byte mismatch vs source")
            elif op.kind == "engram_fp8":
                fails += engram_row_check(srcf, outf, op, of, rows=64)
    finally:
        srcf.close()
        outf.close()
    return fails


def engram_row_check(srcf: SrcFiles, outf: SrcFiles, op: Op, of: str, rows: int = 256) -> list[str]:
    """First, middle and last `rows` rows of an FP8 Engram table match engram_fp8_rows byte-for-byte."""
    torch = _torch()
    N, _ = op.shape
    scale = op.outs[1][0]
    fails = []
    for lo in sorted({0, max(0, N // 2 - rows // 2), max(0, N - rows)}):
        hi = min(N, lo + rows)
        x = srcf.tensor(op.src, op.src_file, op.name, lo, hi)
        q_got = outf.raw("out", of, op.name, lo, hi)
        s_got = outf.raw("out", of, scale, lo, hi)
        q_ref, s_ref = engram_fp8_rows(x)
        if bytes(q_got) != _np_bytes(q_ref):
            fails.append(f"{op.name}[{lo}:{hi}]: FP8 codes differ from recomputed engram_fp8_rows")
        if bytes(s_got) != _np_bytes(s_ref):
            fails.append(f"{scale}[{lo}:{hi}]: BF16 row scales differ from recomputed engram_fp8_rows")
        del x, q_ref, s_ref
    return fails


def spot_check_experts(
    out_dir: Path,
    int4_src: Path,
    wm: dict,
    sample_count: int = 200,
    seed: int = 1234,
) -> tuple[int, list[str]]:
    """Verify `sample_count` random (layer, expert, proj) entries are byte-identical to source."""
    rng = random.Random(seed)
    sidx = json.loads((int4_src / "model.safetensors.index.json").read_text(encoding="utf-8"))[
        "weight_map"
    ]
    candidates = []
    srcf = SrcFiles({"int4": str(int4_src)})
    outf = SrcFiles({"out": str(out_dir)})
    fails: list[str] = []
    checked = 0
    try:
        for name, f in sorted(sidx.items()):
            m = INT4_EXPERT_PACKED_RE.match(name)
            if not m:
                continue
            sc_name = name[: -len("_packed")] + "_scale"
            if sc_name not in sidx:
                fails.append(f"source missing {sc_name}")
                continue
            E, R, _ = srcf.header("int4", f)[name]["shape"]
            pre = name.rsplit(".", 1)[0]
            projs = (
                [("gate_proj", 0, R // 2), ("up_proj", R // 2, R)]
                if m.group(2) == "gate_up_proj"
                else [("down_proj", 0, R)]
            )
            for e in range(E):
                candidates.append((f, name, sidx[sc_name], sc_name, pre, e, R, projs))
        if not candidates:
            return 0, fails
        picks = rng.sample(candidates, min(sample_count, len(candidates)))
        for pf, pname, sf_, sname, pre, e, R, projs in picks:
            pw = srcf.raw("int4", pf, pname, e, e + 1)
            sw = srcf.raw("int4", sf_, sname, e, e + 1)
            p_row = len(pw) // R
            s_row = len(sw) // R
            for proj, a, b in projs:
                base = f"{pre}.{e}.{proj}"
                gp = outf.raw("out", wm[base + ".weight_packed"], base + ".weight_packed")
                gs = outf.raw("out", wm[base + ".weight_scale"], base + ".weight_scale")
                ep = pw[a * p_row : b * p_row]
                es = sw[a * s_row : b * s_row]
                if bytes(gp) != bytes(ep):
                    fails.append(f"spot expert {base}.weight_packed byte mismatch vs INT4 source")
                if bytes(gs) != bytes(es):
                    fails.append(f"spot expert {base}.weight_scale byte mismatch vs INT4 source")
            checked += 1
    finally:
        srcf.close()
        outf.close()
    return checked, fails


def spot_check_engram(
    out_dir: Path,
    int4_src: Path,
    wm: dict,
    sample_rows: int = 1000,
    seed: int = 5678,
) -> tuple[int, list[str]]:
    """Recompute `sample_rows` random n-gram rows across all tables and check byte equality."""
    rng = random.Random(seed)
    sidx = json.loads((int4_src / "model.safetensors.index.json").read_text(encoding="utf-8"))[
        "weight_map"
    ]
    tables = [(n, f) for n, f in sorted(sidx.items()) if ENGRAM_TABLE_RE.match(n)]
    if not tables:
        return 0, []
    srcf = SrcFiles({"int4": str(int4_src)})
    outf = SrcFiles({"out": str(out_dir)})
    fails: list[str] = []
    checked = 0
    try:
        per_table = max(1, sample_rows // len(tables))
        extra = sample_rows - per_table * len(tables)
        for ti, (name, sf_) in enumerate(tables):
            k = per_table + (1 if ti < extra else 0)
            of = wm.get(name)
            scale_name = name[: -len("weight")] + "weight_scale_inv"
            if not of or scale_name not in wm:
                fails.append(f"engram table {name} or {scale_name} missing in pack")
                continue
            N, _ = srcf.header("int4", sf_)[name]["shape"]
            rows = sorted(rng.sample(range(N), min(k, N)))
            for r in rows:
                x = srcf.tensor("int4", sf_, name, r, r + 1)
                q_got = outf.raw("out", of, name, r, r + 1)
                s_got = outf.raw("out", wm[scale_name], scale_name, r, r + 1)
                q_ref, s_ref = engram_fp8_rows(x)
                if bytes(q_got) != _np_bytes(q_ref):
                    fails.append(f"spot engram {name}[{r}]: FP8 bytes mismatch")
                if bytes(s_got) != _np_bytes(s_ref):
                    fails.append(f"spot engram {scale_name}[{r}]: BF16 scale mismatch")
                checked += 1
    finally:
        srcf.close()
        outf.close()
    return checked, fails


# ---------------------------------------------------------------- hot-list helpers (reuse cold_expert_profile.py logic)
def _load_counts_segments(
    counts_dir: str | Path,
    model: str | None = None,
    skip: tuple[str, ...] = ("boot",),
    sum_ranks: bool = False,
) -> tuple[int, int, list[dict], dict[int, list[set[int]]]]:
    """Load engine counter segments preserving per-segment counts for split-half checks.

    Returns (E, K, segments, owner_groups), where each item in `segments` is:
      {"seq": int, "segment": str, "dec": {layer: [int]*E}, "pre": {layer: [int]*E}, "steps": int}
    """
    files = sorted(glob.glob(os.path.join(str(counts_dir), "seg-*-rank*-pid*.json")))
    if not files:
        raise SystemExit(f"no counter segments in {counts_dir}")
    docs = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("format") != COUNTS_FORMAT:
            raise SystemExit(f"{f}: not a {COUNTS_FORMAT} segment")
        if d.get("segment") in skip:
            continue
        docs.append(d)
    if not docs:
        raise SystemExit(f"every segment in {counts_dir} is skipped ({', '.join(skip)})")
    layer_counts: dict[str, set[int]] = defaultdict(set)
    for d in docs:
        for row in d["layers"]:
            layer_counts[row["model"]].add(int(row["layer"]))
    if model is None:
        model = max(sorted(layer_counts), key=lambda m: len(layer_counts[m]))
    elif model not in layer_counts:
        raise SystemExit(f"model {model!r} not in the segments ({sorted(layer_counts)})")
    E = K = None
    per: dict[tuple[int, str], dict[int, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    owners: dict[int, dict[int, frozenset[int]]] = defaultdict(dict)
    for d in docs:
        key = (int(d["seq"]), str(d["segment"]))
        rank = int(d["rank"])
        for row in d["layers"]:
            if row["model"] != model:
                continue
            e, k = int(row["experts"]), int(row["topk"])
            if (E, K) not in ((None, None), (e, k)):
                raise SystemExit(f"segments disagree on experts/top-k: {E}/{K} vs {e}/{k}")
            E, K = e, k
            layer = int(row["layer"])
            per[key][layer][rank] = row
            owners[layer][rank] = frozenset(int(x) for x in row["local"])
    segments = []
    for (seq, seg_name), by_layer in sorted(per.items()):
        dec: dict[int, list[int]] = {}
        pre: dict[int, list[int]] = {}
        steps = 0
        for layer, by_rank in sorted(by_layer.items()):
            rows = [by_rank[r] for r in sorted(by_rank)]
            same = all(
                r["step"] == rows[0]["step"] and r["prefill"] == rows[0]["prefill"]
                for r in rows[1:]
            )
            if not same and not sum_ranks:
                raise SystemExit(
                    f"segment {seq}-{seg_name} layer {layer}: ranks {sorted(by_rank)} "
                    "counted different routing; a sequence-parallel MoE needs --sum-ranks"
                )
            use = rows if (sum_ranks and not same) else rows[:1]
            dec[layer] = [sum(int(r["step"][e]) for r in use) for e in range(E)]
            pre[layer] = [sum(int(r["prefill"][e]) for r in use) for e in range(E)]
            steps = max(steps, sum(int(r["decode_calls"]) for r in use))
        segments.append(
            {"seq": seq, "segment": seg_name, "dec": dec, "pre": pre, "steps": steps}
        )
    groups = {}
    for layer, by_rank in owners.items():
        sets = list(dict.fromkeys(by_rank[r] for r in sorted(by_rank)))
        groups[layer] = [set(x) for x in sets] if sets else None
    return E, K, segments, groups


def _aggregate_segments(segments: list[dict], E: int) -> tuple[dict, dict, int]:
    dec = defaultdict(lambda: [0] * E)
    pre = defaultdict(lambda: [0] * E)
    steps = 0
    for s in segments:
        steps += s["steps"]
        for layer, vals in s["dec"].items():
            d = dec[layer]
            for e in range(E):
                d[e] += vals[e]
        for layer, vals in s["pre"].items():
            p = pre[layer]
            for e in range(E):
                p[e] += vals[e]
    return dict(dec), dict(pre), steps


def _ranking(dec: dict, pre: dict, layer: int, E: int) -> list[int]:
    d, p = dec.get(layer, [0] * E), pre.get(layer, [0] * E)
    return sorted(range(E), key=lambda e: (-d[e], -p[e], e))


def _hot_set(rank: list[int], groups: list[set[int]] | None, E: int, frac: float) -> set[int]:
    owned = groups or [set(range(E))]
    hot: set[int] = set()
    for g in owned:
        mine = [e for e in rank if e in g]
        hot.update(mine[: int(round(frac * len(mine)))])
    return hot


def _hit_rate(freq: list[int], hot: set[int]) -> float | None:
    total = sum(freq)
    if not total:
        return None
    return 1.0 - sum(freq[e] for e in range(len(freq)) if e not in hot) / total


def _score_profile_on_counts(
    profile: dict,
    dec: dict,
    pre: dict,
    groups: dict,
    E: int,
    hot_frac: float,
    layers: list[int] | None = None,
) -> dict:
    """Compare a given profile's ranking vs the counts' own ranking at `hot_frac`."""
    use_layers = layers if layers is not None else sorted(dec)
    per_layer = {}
    ref_hits, own_hits, drops = [], [], []
    for layer in use_layers:
        if layer not in dec:
            continue
        p_rank = profile["ranking"].get(str(layer))
        if p_rank is None:
            continue
        own_rank = _ranking(dec, pre, layer, E)
        g = groups.get(layer)
        h_ref = _hit_rate(dec[layer], _hot_set(p_rank, g, E, hot_frac))
        h_own = _hit_rate(dec[layer], _hot_set(own_rank, g, E, hot_frac))
        if h_ref is None or h_own is None:
            continue
        drop_pp = (h_own - h_ref) * 100.0
        per_layer[str(layer)] = {
            "profile_hit": round(h_ref, 5),
            "own_hit": round(h_own, 5),
            "drop_pp": round(drop_pp, 3),
        }
        ref_hits.append(h_ref)
        own_hits.append(h_own)
        drops.append(drop_pp)
    mean_ref = sum(ref_hits) / len(ref_hits) if ref_hits else 0.0
    mean_own = sum(own_hits) / len(own_hits) if own_hits else 0.0
    return {
        "hot_frac": hot_frac,
        "layers_scored": len(per_layer),
        "mean_profile_hit": round(mean_ref, 5),
        "mean_own_hit": round(mean_own, 5),
        "mean_drop_pp": round((mean_own - mean_ref) * 100.0, 3),
        "max_drop_pp": round(max(drops) if drops else 0.0, 3),
        "per_layer": per_layer,
    }


def _parse_layers_arg(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


# ---------------------------------------------------------------- subcommands
def cmd_plan(a) -> int:
    apply_nice(a.nice)
    int4_src = Path(a.int4_src) if a.int4_src else None
    bf16_src = Path(a.bf16_src) if a.bf16_src else None

    if a.int4_headers:
        int4_hdrs = headers_from_fixture(a.int4_headers)
    elif int4_src and (int4_src / "model.safetensors.index.json").exists():
        int4_hdrs, _ = load_headers_dir(int4_src)
    elif not a.local_only:
        idx = json.loads(
            _req(hf_url(a.int4_repo, a.int4_rev, "model.safetensors.index.json")).read()
        )
        files = sorted(set(idx["weight_map"].values()))
        with cf.ThreadPoolExecutor(max(1, a.fetch_jobs)) as ex:
            int4_hdrs = dict(
                zip(files, ex.map(lambda f: remote_header(a.int4_repo, a.int4_rev, f), files))
            )
    else:
        raise SystemExit("plan needs --int4-src or --int4-headers when --local-only is set")

    if a.bf16_headers:
        bf16_dfly_hdrs = headers_from_fixture(a.bf16_headers)
    elif bf16_src and (bf16_src / DFLY_BF16_SHARD).exists():
        bf16_dfly_hdrs = {DFLY_BF16_SHARD: read_header(bf16_src / DFLY_BF16_SHARD)[0]}
    elif not a.local_only:
        bf16_dfly_hdrs = {
            DFLY_BF16_SHARD: remote_header(a.bf16_repo, a.bf16_rev, DFLY_BF16_SHARD)
        }
    else:
        raise SystemExit(
            f"plan needs --bf16-src containing {DFLY_BF16_SHARD} or --bf16-headers"
        )

    lm_check = check_lm_head_match(
        int4_src=int4_src,
        bf16_src=bf16_src,
        int4_repo=a.int4_repo,
        int4_rev=a.int4_rev,
        bf16_repo=a.bf16_repo,
        bf16_rev=a.bf16_rev,
        local_only=a.local_only or a.skip_lm_head_check,
    )
    use_bf16_lm = a.force_bf16_lm_head or bool(lm_check.get("use_bf16_fallback"))
    variant = a.dfly.split(",")[0].strip()
    opts = {
        "dfly": variant,
        "fp8_scale_name": a.fp8_scale_name,
        "weight_shape": not a.no_weight_shape,
        "fusion_bf16": a.dfly_fusion_bf16,
    }
    jobs = build_plan(
        int4_hdrs,
        bf16_dfly_hdrs,
        opts,
        lm_head_bf16_file=LM_HEAD_SHARD if use_bf16_lm else None,
    )
    summ = plan_summary(jobs, int4_hdrs)
    summ["dfly_variant"] = variant
    summ["lm_head_check"] = lm_check
    summ["disk_estimate_gb"] = {
        "without_delete_src": round(DISK_FULL_NO_DELETE_BYTES / 1e9, 1)
        if summ["output_bytes"] > DISK_FULL_THRESHOLD_BYTES
        else round((summ["int4_source_bytes"] + summ["output_bytes"]) / 1e9, 3),
        "with_delete_src": round(DISK_FULL_DELETE_BYTES / 1e9, 1)
        if summ["output_bytes"] > DISK_FULL_THRESHOLD_BYTES
        else round(summ["output_bytes"] / 1e9, 3),
    }
    summ["peak_ram_estimate"] = estimate_peak_ram_bytes(a.workers, a.engram_chunk_rows)
    print(json.dumps(summ, indent=2))
    return 0


def _create_none_variant(main_out: Path, none_out: Path, link_mode: str) -> None:
    """Create a hard-linked --dfly none folder without drafter shard/index/dfly_w4a16."""
    none_out.mkdir(parents=True, exist_ok=True)
    idx = json.loads((main_out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    keep_wm = {}
    keep_shards = set()
    for n, f in sorted(wm.items()):
        if n.startswith(DFLY_PREFIX) or f.startswith("model-dfly-"):
            continue
        keep_wm[n] = f
        keep_shards.add(f)
    total = 0
    for f in sorted(keep_shards):
        dst = none_out / f
        if dst.exists() and not os.path.samefile(dst, main_out / f):
            dst.unlink()
        if not dst.exists():
            link_or_copy(
                main_out / f, dst, "hardlink" if link_mode != "symlink" else "symlink"
            )
        hdr, _ = read_header(dst)
        total += sum(v["nbytes"] for n, v in hdr.items() if n in keep_wm)
    cfg = json.loads((main_out / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config") or cfg
    qc = tc.get("quantization_config") or {}
    groups = qc.get("config_groups") or {}
    groups.pop("dfly_w4a16", None)
    if "hy41_convert" in qc:
        qc["hy41_convert"]["dfly_variant"] = "none"
    (none_out / "config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    none_idx = {
        "metadata": {"total_size": total, "producer": VERSION},
        "weight_map": keep_wm,
    }
    (none_out / "model.safetensors.index.json").write_text(
        json.dumps(none_idx, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    for fn in os.listdir(main_out):
        if (
            fn.endswith((".safetensors", ".part", ".partial"))
            or fn in ("config.json", "model.safetensors.index.json", "SHA256SUMS", "PULL-MANIFEST.json")
        ):
            continue
        sp = main_out / fn
        if sp.is_file() and not (none_out / fn).exists():
            shutil.copyfile(sp, none_out / fn)


def cmd_pack(a) -> int:
    t_start = time.time()
    apply_nice(a.nice)
    int4_src = Path(a.int4_src)
    bf16_src = Path(a.bf16_src)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    int4_src.mkdir(parents=True, exist_ok=True)
    bf16_src.mkdir(parents=True, exist_ok=True)
    (out / STATE_DIR / "done").mkdir(parents=True, exist_ok=True)

    variants = [v.strip() for v in a.dfly.split(",") if v.strip()]
    for v in variants:
        if v not in ("int4", "none", "bf16"):
            raise SystemExit(f"unknown --dfly variant {v!r} (expected int4, none, bf16)")
    main_variant = variants[0]
    if a.stream:
        a.delete_src = True
    if a.delete_src and a.link_mode == "symlink":
        raise SystemExit("--delete-src with --link-mode symlink would leave dangling links")

    # 1. Fetch/load BF16 config.json and INT4 index.json.
    if not (bf16_src / "config.json").exists():
        if a.local_only:
            raise SystemExit(f"missing {bf16_src / 'config.json'} (--local-only)")
        download(a.bf16_repo, a.bf16_rev, "config.json", bf16_src / "config.json", verify_sha=False)
    if not (int4_src / "model.safetensors.index.json").exists():
        if a.local_only:
            raise SystemExit(f"missing {int4_src / 'model.safetensors.index.json'} (--local-only)")
        download(
            a.int4_repo,
            a.int4_rev,
            "model.safetensors.index.json",
            int4_src / "model.safetensors.index.json",
            verify_sha=False,
        )

    idx = json.loads((int4_src / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_files = sorted(set(idx["weight_map"].values()))

    # 2. Load/cache INT4 headers.
    hdr_cache = out / STATE_DIR / "int4-headers.json"
    if hdr_cache.exists():
        int4_hdrs = json.loads(hdr_cache.read_text(encoding="utf-8"))
    else:
        int4_hdrs = {}
        for f in shard_files:
            if (int4_src / f).exists():
                int4_hdrs[f] = read_header(int4_src / f)[0]
        rest = [f for f in shard_files if f not in int4_hdrs]
        if rest:
            if a.local_only:
                raise SystemExit(
                    f"{len(rest)} INT4 shards missing in {int4_src} (first {rest[0]}); --local-only set"
                )
            with cf.ThreadPoolExecutor(max(1, a.fetch_jobs)) as ex:
                for f, h in zip(
                    rest, ex.map(lambda fn: remote_header(a.int4_repo, a.int4_rev, fn), rest)
                ):
                    int4_hdrs[f] = h
        hdr_cache.write_text(json.dumps(int4_hdrs), encoding="utf-8")

    # 3. Ensure BF16 drafter shard is present (unless only --dfly none).
    needs_dfly_shard = any(v in ("int4", "bf16") for v in variants)
    bf16_dfly_hdrs: dict = {}
    if needs_dfly_shard:
        dfly_p = bf16_src / DFLY_BF16_SHARD
        if not dfly_p.exists():
            if a.local_only:
                raise SystemExit(f"missing {dfly_p} (--local-only)")
            exp_sha = DFLY_BF16_SHARD_SHA256 if a.bf16_repo == DEFAULT_BF16_REPO and a.bf16_rev == DEFAULT_BF16_REV else None
            exp_sz = DFLY_BF16_SHARD_SIZE if exp_sha else None
            download(
                a.bf16_repo,
                a.bf16_rev,
                DFLY_BF16_SHARD,
                dfly_p,
                verify_sha=not a.no_sha,
                expected_sha=exp_sha,
                expected_size=exp_sz,
            )
        bf16_dfly_hdrs[DFLY_BF16_SHARD] = read_header(dfly_p)[0]

    # 4. Verify lm_head.weight matches between INT4 and BF16 repos (fallback to BF16 if not).
    lm_check = check_lm_head_match(
        int4_src=int4_src,
        bf16_src=bf16_src,
        int4_repo=a.int4_repo,
        int4_rev=a.int4_rev,
        bf16_repo=a.bf16_repo,
        bf16_rev=a.bf16_rev,
        local_only=a.local_only or a.skip_lm_head_check,
    )
    use_bf16_lm = a.force_bf16_lm_head or bool(lm_check.get("use_bf16_fallback"))
    print(f"[lm_head] {lm_check}", flush=True)
    if use_bf16_lm and not (bf16_src / LM_HEAD_SHARD).exists():
        if a.local_only:
            raise SystemExit(f"lm_head fallback needs {bf16_src / LM_HEAD_SHARD} (--local-only)")
        exp_sha = LM_HEAD_BF16_SHARD_SHA256 if a.bf16_repo == DEFAULT_BF16_REPO and a.bf16_rev == DEFAULT_BF16_REV else None
        exp_sz = LM_HEAD_BF16_SHARD_SIZE if exp_sha else None
        download(
            a.bf16_repo,
            a.bf16_rev,
            LM_HEAD_SHARD,
            bf16_src / LM_HEAD_SHARD,
            verify_sha=not a.no_sha,
            expected_sha=exp_sha,
            expected_size=exp_sz,
        )

    # 5. Build plan for main variant + any extra drafter variants (e.g. bf16).
    opts = {
        "dfly": main_variant,
        "fp8_scale_name": a.fp8_scale_name,
        "weight_shape": not a.no_weight_shape,
        "fusion_bf16": a.dfly_fusion_bf16,
        "ct_bitexact": a.ct_bitexact,
        "expert_chunk": a.expert_chunk,
        "engram_chunk_rows": a.engram_chunk_rows,
        "link_mode": a.link_mode,
    }
    jobs = build_plan(
        int4_hdrs,
        bf16_dfly_hdrs,
        opts,
        lm_head_bf16_file=LM_HEAD_SHARD if use_bf16_lm else None,
    )
    summ = plan_summary(jobs, int4_hdrs)
    ram = estimate_peak_ram_bytes(a.workers, a.engram_chunk_rows)
    print(
        f"[plan] {summ['jobs']} shards ({summ['linked_jobs']} linked), "
        f"{summ['output_tensors']} tensors, {summ['output_bytes'] / 1e9:.2f} GB out "
        f"({summ['new_output_bytes'] / 1e9:.2f} GB new + {summ['linked_output_bytes'] / 1e9:.2f} GB linked), "
        f"dropped {summ['int4_dropped_dfly_tensors']} INT4 dfly tensors | "
        f"peak RAM est {ram['total_bytes_calc'] / (1 << 30):.2f} GiB (calculated)",
        flush=True,
    )
    if a.dry_run:
        print(json.dumps(summ, indent=2))
        return 0

    # 6. Disk space pre-check (refuse to start if short).
    if not a.skip_disk_check:
        if a.disk_need_gb is not None:
            need_bytes = int(a.disk_need_gb * 1e9)
        elif summ["output_bytes"] > DISK_FULL_THRESHOLD_BYTES:
            need_bytes = DISK_FULL_DELETE_BYTES if a.delete_src else DISK_FULL_NO_DELETE_BYTES
        else:
            missing_src_bytes = sum(
                sum(v["nbytes"] for v in int4_hdrs[f].values())
                for f in shard_files
                if not (int4_src / f).exists()
            )
            need_bytes = summ["new_output_bytes"] + missing_src_bytes
        check_disk_space(
            out,
            need_bytes,
            label="delete-src" if a.delete_src else "keep-src",
        )

    # Extra drafter variant dirs (excluding "none" which is hard-linked at end).
    all_jobs = dict(jobs)
    dest_of = {k: out for k in jobs}
    extra_bf16_dir: Path | None = None
    extra_bf16_jobs: dict = {}
    if "bf16" in variants[1:]:
        extra_bf16_dir = out.parent / f"{out.name}-dfly-bf16"
        extra_bf16_dir.mkdir(parents=True, exist_ok=True)
        o2 = dict(opts, dfly="bf16")
        extra_bf16_jobs = {
            k: j
            for k, j in build_plan(
                int4_hdrs,
                bf16_dfly_hdrs,
                o2,
                lm_head_bf16_file=LM_HEAD_SHARD if use_bf16_lm else None,
            ).items()
            if k.startswith("model-dfly-")
        }
        all_jobs.update(extra_bf16_jobs)
        dest_of.update({k: extra_bf16_dir for k in extra_bf16_jobs})

    # 7. Resume check (plan hash + file size done-records).
    done, todo = {}, []
    for of, job in all_jobs.items():
        hsh = job_hash(of, job, opts)
        rec_p = out / STATE_DIR / "done" / (of + ".json")
        if rec_p.exists():
            rec = json.loads(rec_p.read_text(encoding="utf-8"))
            fin = dest_of[of] / of
            if (
                rec.get("hash") == hsh
                and fin.exists()
                and fin.stat().st_size == rec.get("size")
                and (rec.get("verified") or not a.stream)
            ):
                done[of] = rec
                continue
        todo.append((of, job, hsh))
    print(f"[resume] {len(done)} shards already done, {len(todo)} to build", flush=True)

    # Order jobs: source order in --stream mode, biggest first otherwise.
    order = {f: i for i, f in enumerate(shard_files)}
    if a.stream:
        todo.sort(
            key=lambda t: (
                min(
                    (order.get(f, 10**9) for k, f in job_src_files(t[1]) if k == "int4"),
                    default=10**9,
                ),
                t[0],
            )
        )
    else:
        todo.sort(
            key=lambda t: -sum(nbytes_of(d, s) for _, d, s in job_specs(t[1]))
        )

    # 8. Track which INT4 source files are needed by remaining jobs (for safe --delete-src).
    int4_users: dict[str, set[str]] = {}
    int4_users_all: dict[str, set[str]] = {}
    int4_need: list[str] = []
    for of, job, _ in todo:
        for kind, f in job_src_files(job):
            if kind == "int4":
                int4_users.setdefault(f, set()).add(of)
                int4_users_all.setdefault(f, set()).add(of)
                if f not in int4_need:
                    int4_need.append(f)

    sdir = out / STATE_DIR / "stream"
    if a.stream:
        sdir.mkdir(parents=True, exist_ok=True)
        need_set = set(int4_need)
        for f in shard_files:
            if f not in need_set and (int4_src / f).exists():
                (int4_src / f).unlink()
                (sdir / (f + ".json")).write_text(
                    json.dumps({"deleted": time.time(), "at": "resume cleanup"})
                )
        widest = max(
            (sum(1 for k, _ in job_src_files(j) if k == "int4") for _, j, _ in todo),
            default=0,
        )
        if widest > a.max_inflight:
            raise SystemExit(
                f"--max-inflight {a.max_inflight} < {widest} INT4 shards needed by one output"
            )

    missing_int4 = [f for f in int4_need if not (int4_src / f).exists()]
    if missing_int4 and a.local_only:
        raise SystemExit(
            f"{len(missing_int4)} INT4 shards missing (first {missing_int4[0]}); --local-only set"
        )

    ready: dict = {}
    live = {f for f in int4_need if (int4_src / f).exists()}
    to_fetch = list(missing_int4)
    max_inf = a.max_inflight if a.stream else 1 << 30
    fetch_ex = cf.ThreadPoolExecutor(max(1, a.fetch_jobs)) if missing_int4 else None
    stop = {"now": False, "why": None}
    stop_at = parse_stop_at(a.stop_at)
    stop_after = int(os.environ.get("HY41_STOP_AFTER_JOBS", "0") or 0)

    def pump():
        while fetch_ex is not None and to_fetch and len(live) < max_inf and not stop["now"]:
            f = to_fetch.pop(0)
            ready[f] = fetch_ex.submit(
                download, a.int4_repo, a.int4_rev, f, int4_src / f, 16 << 20, not a.no_sha
            )
            live.add(f)

    def on_term(*_):
        stop["now"], stop["why"] = True, "SIGTERM"
        print("[stop] SIGTERM: finishing in-flight shards, then exiting", flush=True)

    if a.stream:
        signal.signal(signal.SIGTERM, on_term)
        (out / STATE_DIR / "pack.pid").write_text(f"{os.getpid()}\n")

    if fetch_ex is not None:
        pump()
        try:
            for f in repo_files(a.bf16_repo, a.bf16_rev):
                if (
                    not f.endswith(".safetensors")
                    and f != "config.json"
                    and not (bf16_src / f).exists()
                ):
                    download(a.bf16_repo, a.bf16_rev, f, bf16_src / f, verify_sha=False)
        except Exception as e:
            print(f"[fetch] side files: {e}", flush=True)

    def src_ready(job: dict) -> bool:
        for kind, f in job_src_files(job):
            if kind == "bf16":
                if not (bf16_src / f).exists():
                    return False
                continue
            fu = ready.get(f)
            if fu is None and not (int4_src / f).exists():
                return False
            if fu is not None and not fu.done():
                return False
            if fu is not None:
                fu.result()
        return True

    roots = {"int4": str(int4_src), "bf16": str(bf16_src)}
    workers = max(1, int(a.workers))
    threads = max(1, int(a.threads))
    print(
        f"[run] {workers} workers x {threads} threads, nice={a.nice}, "
        f"engram_chunk_rows={a.engram_chunk_rows}, stream={a.stream}, delete_src={a.delete_src}",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    t_run = time.time()
    b_in = b_out = 0
    pending: dict = {}
    remaining = list(todo)
    jobs_this_run = 0

    with cf.ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        while remaining or pending:
            if not stop["now"]:
                if stop_at and time.time() >= stop_at:
                    stop["now"], stop["why"] = True, f"--stop-at {a.stop_at}"
                elif stop_after and jobs_this_run >= stop_after:
                    stop["now"], stop["why"] = True, f"HY41_STOP_AFTER_JOBS={stop_after}"
                if stop["now"]:
                    print(
                        f"[stop] {stop['why']}: waiting for {len(pending)} in-flight shards",
                        flush=True,
                    )
            if stop["now"] and not pending:
                break
            pump()
            while remaining and len(pending) < workers and not stop["now"]:
                pick = next((i for i, t in enumerate(remaining) if src_ready(t[1])), None)
                if pick is None:
                    break
                of, job, hsh = remaining.pop(pick)
                jj = {"ops": [op.to_json() for op in job["ops"]], "link": job.get("link")}
                if "shapes" in job:
                    jj["shapes"] = job["shapes"]
                fu = pool.submit(
                    run_job, (of, jj, roots, str(dest_of[of]), opts, threads, a.nice)
                )
                pending[fu] = (of, hsh)
            if not pending:
                time.sleep(0.5)
                continue
            fin, _ = cf.wait(list(pending), timeout=5.0, return_when=cf.FIRST_COMPLETED)
            for fu in fin:
                of, hsh = pending.pop(fu)
                rec = fu.result()
                rec["hash"] = hsh
                jobs_this_run += 1
                if a.stream:
                    fails = stream_check(dest_of[of], of, all_jobs[of], roots)
                    if fails:
                        for x in fails[:20]:
                            print("STREAM VERIFY FAIL", x, flush=True)
                        raise SystemExit(
                            f"{of}: output check failed; its source shards are kept"
                        )
                    rec["verified"] = True
                (out / STATE_DIR / "done" / (of + ".json")).write_text(
                    json.dumps(rec), encoding="utf-8"
                )
                done[of] = rec
                b_in += rec["bytes_in"]
                b_out += 0 if rec["linked"] else rec["bytes_out"]
                el = max(1e-6, time.time() - t_run)
                what = "linked" if rec["linked"] else f"{rec['bytes_out'] / 1e9:.2f} GB"
                print(
                    f"[done] {of} {what} in {rec['seconds']:.1f}s | "
                    f"{len(done)}/{len(all_jobs)} | in {b_in / el / 1e9:.2f} GB/s "
                    f"out {b_out / el / 1e9:.2f} GB/s",
                    flush=True,
                )
                if a.delete_src:
                    for f, users in list(int4_users.items()):
                        users.discard(of)
                        if not users and (int4_src / f).exists():
                            if a.stream:
                                (sdir / (f + ".json")).write_text(
                                    json.dumps(
                                        {
                                            "deleted": time.time(),
                                            "after": sorted(int4_users_all.get(f, ())),
                                        }
                                    ),
                                    encoding="utf-8",
                                )
                            (int4_src / f).unlink()
                            live.discard(f)

    if stop["now"]:
        print(
            f"[stop] stopped ({stop['why']}): {len(done)}/{len(all_jobs)} done, "
            f"{len(remaining)} left; rerun to resume",
            flush=True,
        )
        if fetch_ex:
            fetch_ex.shutdown(wait=False, cancel_futures=True)
        return 3
    if fetch_ex:
        fetch_ex.shutdown()

    # 9. Finalize config.json, model.safetensors.index.json, side files, manifests.
    extra: list[tuple[Path, str]] = []
    seen_extra: set[str] = set()
    for base_dir in (bf16_src, int4_src):
        for fn in os.listdir(base_dir):
            if (
                fn in seen_extra
                or fn.endswith((".safetensors", ".part", ".partial"))
                or fn in ("config.json", "model.safetensors.index.json")
            ):
                continue
            p = base_dir / fn
            if p.is_file():
                extra.append((p, fn))
                seen_extra.add(fn)

    write_config_and_index(bf16_src / "config.json", out, jobs, main_variant, opts, extra)
    summary = write_manifest(out, jobs, done, lm_head_check=lm_check)
    counts = tensor_class_counts(out)
    (out / "hy41-tensor-counts.json").write_text(
        json.dumps(counts, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    summary["tensor_counts"] = {"tensors": counts["tensors"], "bytes": counts["bytes"]}
    summary["seconds_total"] = round(time.time() - t_start, 1)
    summary["plan"] = summ
    summary["peak_ram_estimate"] = ram
    summary["options"] = opts

    out_dirs = [out]
    if "none" in variants[1:]:
        none_dir = Path(a.none_out) if a.none_out else out.parent / f"{out.name}-dfly-none"
        _create_none_variant(out, none_dir, a.link_mode)
        (none_dir / "hy41-tensor-counts.json").write_text(
            json.dumps(tensor_class_counts(none_dir), indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"[ok] --dfly none variant: {none_dir}", flush=True)
        out_dirs.append(none_dir)

    if extra_bf16_dir is not None:
        vjobs = {k: j for k, j in jobs.items() if not k.startswith("model-dfly-")}
        vjobs.update(extra_bf16_jobs)
        for k in vjobs:
            if k in extra_bf16_jobs:
                continue
            dst = extra_bf16_dir / k
            if dst.exists() and not os.path.samefile(dst, out / k):
                dst.unlink()
            if not dst.exists():
                link_or_copy(
                    out / k, dst, "hardlink" if a.link_mode != "symlink" else "symlink"
                )
        write_config_and_index(
            bf16_src / "config.json",
            extra_bf16_dir,
            vjobs,
            "bf16",
            dict(opts, dfly="bf16"),
            [(out / fn, fn) for _, fn in extra if (out / fn).is_file()],
        )
        (extra_bf16_dir / "hy41-tensor-counts.json").write_text(
            json.dumps(tensor_class_counts(extra_bf16_dir), indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"[ok] --dfly bf16 variant: {extra_bf16_dir}", flush=True)
        out_dirs.append(extra_bf16_dir)

    (out / "hy41-summary.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    if not a.no_checksum:
        write_checksums(out_dirs, src_dir=int4_src, source_repo=a.int4_repo, jobs=a.checksum_jobs)
    print(
        f"[ok] packed {counts['tensors']} tensors ({counts['bytes'] / 1e9:.2f} GB) "
        f"into {out} in {summary['seconds_total'] / 60:.1f} min",
        flush=True,
    )
    return 0


def cmd_verify(a) -> int:
    apply_nice(a.nice)
    out = Path(a.out)
    idx = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    fails: list[str] = []
    tc = cfg.get("text_config") or {}
    qc = tc.get("quantization_config") or cfg.get("quantization_config")
    if not qc or qc.get("quant_method") != "compressed-tensors":
        fails.append("config: missing compressed-tensors quantization_config")
    if cfg.get("dfly_has_own_lm_head") is True:
        fails.append("config: dfly_has_own_lm_head must be false")
    if not tc.get("engram_fp8_embedding"):
        fails.append("config: text_config.engram_fp8_embedding must be true")
    for n in wm:
        if DFLY_PRIVATE_LM_HEAD_RE.match(n):
            fails.append(f"index: forbidden private drafter head {n}")

    by_file: dict[str, list[str]] = {}
    for n, f in wm.items():
        by_file.setdefault(f, []).append(n)
    total = groups = 0
    workers = max(1, min(len(by_file), a.workers))
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for _, size, g, fl in ex.map(
            verify_shard,
            [(str(out), f, ns, not a.headers_only) for f, ns in sorted(by_file.items())],
        ):
            total += size
            groups += g
            fails += fl
    if idx.get("metadata", {}).get("total_size") != total:
        fails.append(
            f"index total_size {idx.get('metadata', {}).get('total_size')} != header sum {total}"
        )

    # Check expert weight_shape shard against packed shapes.
    if SHAPES_SHARD in by_file and not a.headers_only:
        sh, _ = read_header(out / SHAPES_SHARD)
        packed_hdr: dict = {}
        for pf in set(wm[n[: -len(".weight_shape")] + ".weight_packed"] for n in sh):
            packed_hdr.update(read_header(out / pf)[0])
        with open(out / SHAPES_SHARD, "rb") as fh:
            for n, v in sh.items():
                val = list(struct.unpack("<2i", bytes(read_bytes(fh, v["start"], 8))))
                p = packed_hdr[n[: -len(".weight_shape")] + ".weight_packed"]["shape"]
                if val != [p[0], p[1] * 8]:
                    fails.append(f"{n} = {val}, packed {p}")

    # Coverage vs INT4 source (if provided).
    experts_checked = engram_rows_checked = 0
    if a.int4_src:
        int4_src = Path(a.int4_src)
        sidx = json.loads(
            (int4_src / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
        for n in sidx:
            if n.startswith(DFLY_PREFIX):
                continue
            m = INT4_EXPERT_PACKED_RE.match(n)
            if m:
                pre = n.rsplit(".", 1)[0]
                probe = f"{pre}.0.{'gate_proj' if m.group(2) == 'gate_up_proj' else 'down_proj'}.weight_packed"
                if probe not in wm:
                    fails.append(f"coverage: expert {n} not in pack")
            elif INT4_EXPERT_SCALE_RE.match(n):
                continue
            elif n.endswith(".weight_scale_inv"):
                base = n[: -len("weight_scale_inv")]
                if (base + "weight_scale") not in wm and n not in wm:
                    fails.append(f"coverage: scale {n} missing")
            elif n not in wm:
                fails.append(f"coverage: {n} missing")
        if not a.headers_only:
            experts_checked, fl = spot_check_experts(
                out, int4_src, wm, a.sample_experts, a.seed
            )
            fails += fl
            engram_rows_checked, fl = spot_check_engram(
                out, int4_src, wm, a.sample_engram_rows, a.seed + 1
            )
            fails += fl

    # Optional drafter coverage check vs BF16 shard 132.
    if a.bf16_src:
        dfly_p = Path(a.bf16_src) / DFLY_BF16_SHARD
        if dfly_p.exists():
            dh, _ = read_header(dfly_p)
            has_dfly = any(n.startswith(DFLY_PREFIX) for n in wm)
            if has_dfly:
                for n in dh:
                    if DFLY_PRIVATE_LM_HEAD_RE.match(n):
                        continue
                    base = n[: -len(".weight")] if n.endswith(".weight") else n
                    if n not in wm and (base + ".weight_packed") not in wm:
                        fails.append(f"coverage: BF16 drafter {n} missing")

    report = {
        "tensors": len(wm),
        "shards": len(by_file),
        "bytes": total,
        "scale_groups": groups,
        "experts_checked": experts_checked,
        "engram_rows_checked": engram_rows_checked,
        "n_failures": len(fails),
        "failures": fails[:500],
        "version": VERSION,
    }
    (out / "hy41-verify.json").write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    for x in fails[:40]:
        print("VERIFY FAIL", x, flush=True)
    print(
        f"[verify] {len(wm)} tensors in {len(by_file)} shards, {total / 1e9:.2f} GB, "
        f"{experts_checked} experts + {engram_rows_checked} n-gram rows checked, "
        f"failures={len(fails)}",
        flush=True,
    )
    if fails:
        return 1
    print("[verify] OK", flush=True)
    return 0


def cmd_checksum(a) -> int:
    apply_nice(a.nice)
    t0 = time.time()
    dirs = [Path(a.out)] + [Path(v) for v in (a.variant or [])]
    src = Path(a.src) if a.src else None
    man = write_checksums(dirs, src_dir=src, source_repo=a.source_repo, jobs=a.jobs)
    nfiles = sum(len(e) for e in man["dirs"].values())
    print(
        f"[sha] {nfiles} files hashed in {time.time() - t0:.1f}s; "
        f"pack {man['bytes_pack'] / 1e9:.2f} GB, source {man['bytes_source'] / 1e9:.2f} GB",
        flush=True,
    )
    return 0


def cmd_uniform_profile(a) -> int:
    """Write a merlin-cold-experts/1 uniform profile tied to this pack's config_sha256."""
    cfg_path = Path(a.config)
    raw = cfg_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    cfg = json.loads(raw)
    tc = cfg.get("text_config", cfg)
    L = int(a.num_layers or tc.get("num_hidden_layers", 42))
    E = int(a.num_experts or tc.get("n_routed_experts", 512))
    K = int(a.top_k or tc.get("num_experts_per_tok", 16))
    first_moe = int(tc.get("first_k_dense_replace", 1))
    layers = _parse_layers_arg(a.layers) or [L - 2, L - 1]
    for lay in layers:
        if lay < first_moe or lay >= L:
            raise SystemExit(f"default layer {lay} out of MoE range [{first_moe}, {L - 1}]")
    if not 0.0 <= a.hot_frac < 1.0:
        raise SystemExit("--hot-frac must be in [0, 1)")
    ident = list(range(E))
    profile = {
        "format": PROFILE_FORMAT,
        "num_layers": L,
        "num_experts": E,
        "top_k": K,
        "checkpoint": {"name": a.name, "config_sha256": sha},
        "source": {
            "tool": f"{VERSION} uniform-profile",
            "note": (
                "Identity order placeholder tied to this pack's config.json sha256. "
                "Replace with tools/merlin/cold_expert_profile.py output once engine "
                "expert counts exist."
            ),
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "default": {"layers": layers, "hot_frac": a.hot_frac},
        "ranking": {str(lay): ident for lay in range(first_moe, L)},
    }
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(profile, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(
        f"UNIFORM PROFILE {out_p}: {L - first_moe} layers, {E} experts, "
        f"default={layers} hot_frac={a.hot_frac}, config_sha256={sha[:12]}",
        flush=True,
    )
    return 0


def cmd_check_hot_transfer(a) -> int:
    """(a) Hit rate of a reference profile (e.g. 4.0) on new engine counts."""
    skip = tuple(x for x in a.skip.split(",") if x)
    E, K, segments, groups = _load_counts_segments(a.counts_dir, a.model, skip, a.sum_ranks)
    dec, pre, steps = _aggregate_segments(segments, E)
    prof = json.loads(Path(a.profile).read_text(encoding="utf-8"))
    res = _score_profile_on_counts(
        prof, dec, pre, groups, E, a.hot_frac, _parse_layers_arg(a.layers)
    )
    res.update(
        {
            "check": "hot_transfer",
            "reference_profile": str(a.profile),
            "counts_dir": str(a.counts_dir),
            "segments": len(segments),
            "decode_steps": steps,
            "num_experts": E,
            "top_k": K,
        }
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_check_hot_split_half(a) -> int:
    """(b) Split-half check: list from one half of segments scored on the other half."""
    skip = tuple(x for x in a.skip.split(",") if x)
    E, K, segments, groups = _load_counts_segments(a.counts_dir, a.model, skip, a.sum_ranks)
    if len(segments) < 2:
        raise SystemExit(f"split-half needs >= 2 non-skipped segments, got {len(segments)}")
    if a.split == "alternate":
        half_a = [s for i, s in enumerate(segments) if i % 2 == 0]
        half_b = [s for i, s in enumerate(segments) if i % 2 == 1]
    else:
        mid = len(segments) // 2
        half_a, half_b = segments[:mid], segments[mid:]
    dec_a, pre_a, steps_a = _aggregate_segments(half_a, E)
    dec_b, pre_b, steps_b = _aggregate_segments(half_b, E)
    layers = _parse_layers_arg(a.layers)
    prof_a = {"ranking": {str(l): _ranking(dec_a, pre_a, l, E) for l in dec_a}}
    prof_b = {"ranking": {str(l): _ranking(dec_b, pre_b, l, E) for l in dec_b}}
    a_on_b = _score_profile_on_counts(prof_a, dec_b, pre_b, groups, E, a.hot_frac, layers)
    b_on_a = _score_profile_on_counts(prof_b, dec_a, pre_a, groups, E, a.hot_frac, layers)
    res = {
        "check": "hot_split_half",
        "counts_dir": str(a.counts_dir),
        "split": a.split,
        "half_a_segments": [f"{s['seq']:04d}-{s['segment']}" for s in half_a],
        "half_b_segments": [f"{s['seq']:04d}-{s['segment']}" for s in half_b],
        "half_a_steps": steps_a,
        "half_b_steps": steps_b,
        "hot_frac": a.hot_frac,
        "a_on_b": a_on_b,
        "b_on_a": b_on_a,
        "mean_drop_pp": round((a_on_b["mean_drop_pp"] + b_on_a["mean_drop_pp"]) / 2.0, 3),
    }
    print(json.dumps(res, indent=2))
    return 0


def cmd_check_hot_pack(a) -> int:
    """(c) Hit rate of test pack's list on another pack's short count; 2 pp bar at 37.5%."""
    skip = tuple(x for x in a.skip.split(",") if x)
    E, K, segments, groups = _load_counts_segments(a.counts_dir, a.model, skip, a.sum_ranks)
    dec, pre, steps = _aggregate_segments(segments, E)
    prof = json.loads(Path(a.profile).read_text(encoding="utf-8"))
    res = _score_profile_on_counts(
        prof, dec, pre, groups, E, a.hot_frac, _parse_layers_arg(a.layers)
    )
    passed = res["mean_drop_pp"] <= a.max_drop_pp
    res.update(
        {
            "check": "hot_pack_bar",
            "profile": str(a.profile),
            "counts_dir": str(a.counts_dir),
            "segments": len(segments),
            "decode_steps": steps,
            "limit_drop_pp": a.max_drop_pp,
            "verdict": "PASS" if passed else "RECOUNT",
            "passed": passed,
        }
    )
    print(json.dumps(res, indent=2))
    return 0 if passed else 1


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_repo_args(p):
        p.add_argument("--int4-repo", default=DEFAULT_INT4_REPO)
        p.add_argument("--int4-rev", default=DEFAULT_INT4_REV)
        p.add_argument("--bf16-repo", default=DEFAULT_BF16_REPO)
        p.add_argument("--bf16-rev", default=DEFAULT_BF16_REV)
        p.add_argument("--local-only", action="store_true", help="forbid all network access")
        p.add_argument("--nice", type=int, default=10)

    def add_fmt_args(p):
        p.add_argument(
            "--dfly",
            default="int4",
            help="drafter form(s): int4 (default), none, bf16; comma list emits siblings",
        )
        p.add_argument("--dfly-fusion-bf16", action="store_true", help="keep mtp_fusion.eh_proj BF16")
        p.add_argument(
            "--fp8-scale-name", default="weight_scale", choices=["weight_scale", "weight_scale_inv"]
        )
        p.add_argument("--no-weight-shape", action="store_true")
        p.add_argument("--force-bf16-lm-head", action="store_true")
        p.add_argument("--skip-lm-head-check", action="store_true")

    p = sub.add_parser("plan", help="inspect headers, check lm_head sha256, estimate disk/RAM")
    add_repo_args(p)
    add_fmt_args(p)
    p.add_argument("--int4-src", help="local INT4 repo folder")
    p.add_argument("--bf16-src", help="local BF16 repo folder (config.json + shard 132)")
    p.add_argument("--int4-headers", help="optional headers JSON fixture")
    p.add_argument("--bf16-headers", help="optional BF16 drafter headers JSON fixture")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--engram-chunk-rows", type=int, default=ENGRAM_CHUNK_ROWS)
    p.add_argument("--fetch-jobs", type=int, default=8)
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("pack", help="build the Merlin Hy4.1 test pack")
    add_repo_args(p)
    add_fmt_args(p)
    p.add_argument("--int4-src", required=True, help="local INT4 source dir (downloaded into if missing)")
    p.add_argument("--bf16-src", required=True, help="local BF16 dir (config.json + shard 132)")
    p.add_argument("--out", required=True, help="output pack dir")
    p.add_argument("--none-out", help="output dir for --dfly none when combined with int4")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--expert-chunk", type=int, default=EXPERT_SPLIT_CHUNK)
    p.add_argument("--engram-chunk-rows", type=int, default=ENGRAM_CHUNK_ROWS)
    p.add_argument("--fetch-jobs", type=int, default=8)
    p.add_argument("--checksum-jobs", type=int, default=4)
    p.add_argument("--no-sha", action="store_true", help="skip sha256 check on downloads")
    p.add_argument("--no-checksum", action="store_true", help="skip writing SHA256SUMS at end")
    p.add_argument("--delete-src", action="store_true", help="delete INT4 source shard once all consumers finish")
    p.add_argument("--stream", action="store_true", help="bounded in-flight fetch + verify + delete-src")
    p.add_argument("--max-inflight", type=int, default=3)
    p.add_argument("--stop-at", help="stop cleanly before starting new shards (HH:MM, ISO, or epoch)")
    p.add_argument("--link-mode", default="hardlink", choices=["hardlink", "symlink", "copy"])
    p.add_argument("--ct-bitexact", action="store_true")
    p.add_argument("--skip-disk-check", action="store_true")
    p.add_argument("--disk-need-gb", type=float, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_pack)

    p = sub.add_parser("verify", help="verify pack completeness, scales, experts and n-gram rows")
    p.add_argument("--out", required=True)
    p.add_argument("--int4-src", help="INT4 source dir for coverage + byte/row spot checks")
    p.add_argument("--bf16-src", help="BF16 dir containing shard 132 for drafter coverage")
    p.add_argument("--sample-experts", type=int, default=200)
    p.add_argument("--sample-engram-rows", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--headers-only", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--nice", type=int, default=10)
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("checksum", help="write SHA256SUMS + PULL-MANIFEST.json")
    p.add_argument("--out", required=True)
    p.add_argument("--variant", action="append")
    p.add_argument("--src", help="source dir (hardlinked files marked origin=source)")
    p.add_argument("--source-repo", default=DEFAULT_INT4_REPO)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--nice", type=int, default=10)
    p.set_defaults(fn=cmd_checksum)

    p = sub.add_parser("uniform-profile", help="write uniform cold-expert profile with config_sha256")
    p.add_argument("--config", required=True, help="pack config.json")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="Hy4.1-flash-INT4-testpack")
    p.add_argument("--layers", help="default layers (comma list; default: last two MoE layers)")
    p.add_argument("--hot-frac", type=float, default=0.25)
    p.add_argument("--num-layers", type=int, default=0)
    p.add_argument("--num-experts", type=int, default=0)
    p.add_argument("--top-k", type=int, default=0)
    p.set_defaults(fn=cmd_uniform_profile)

    def add_hot_args(p):
        p.add_argument("--counts-dir", required=True)
        p.add_argument("--model", help="model class in counts segments")
        p.add_argument("--skip", default="boot")
        p.add_argument("--sum-ranks", action="store_true")
        p.add_argument("--layers", help="comma list of layers to score (default: all counted)")
        p.add_argument("--hot-frac", type=float, default=0.375)

    p = sub.add_parser("check-hot-transfer", help="(a) hit rate of reference list on new counts")
    add_hot_args(p)
    p.add_argument("--profile", required=True, help="reference profile JSON (e.g. 4.0)")
    p.set_defaults(fn=cmd_check_hot_transfer)

    p = sub.add_parser("check-hot-split-half", help="(b) split-half stability check on counts")
    add_hot_args(p)
    p.add_argument("--split", default="alternate", choices=["alternate", "contiguous"])
    p.set_defaults(fn=cmd_check_hot_split_half)

    p = sub.add_parser("check-hot-pack", help="(c) test pack list on another pack's short count (2 pp bar)")
    add_hot_args(p)
    p.add_argument("--profile", required=True, help="test pack profile JSON")
    p.add_argument("--max-drop-pp", type=float, default=2.0)
    p.set_defaults(fn=cmd_check_hot_pack)

    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
