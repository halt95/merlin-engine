# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 read-only safetensors tables. Only gathered bytes leave the mappings.

Never cudaHostRegister a file map: ordinary file-backed pages are not a portable
GPU faulting/UVA source; pinning all of them also defeats reclaimable storage.
Only the small anonymous staging ring in engram_pull.py is pinned.
"""

import json
import mmap
import os
import sys

import numpy as np
import torch
from torch import nn

from vllm.models.hy_v4_flash.hashing import head_range
from vllm.models.qwen4_exp.nvidia.ple_file_table import (
    PleTableFileError,
    read_header,
)


def validate_disk_load(load):
    if (
        load.load_format not in ("auto", "safetensors")
        or load.safetensors_load_strategy not in (None, "lazy")
        or load.model_loader_extra_config
    ):
        raise PleTableFileError(
            "Hy4 --ple-store disk requires ordinary lazy safetensors loading "
            "(auto/safetensors); dummy, streaming, eager, and custom loaders "
            "are unsupported"
        )


class FlashFileTable:
    """One complete, unsharded weight tensor and optional BF16 row scales.

    Accept the current zero-based .engram_layer and legacy one-based .engram
    names. Packed, split-row, duplicate and mixed naming layouts refuse at boot.
    The normal lazy weight loader may map these tensors too; it never copies them.
    """

    def __init__(self, checkpoint, layer_index, rows, dim):
        self.layer_index, self.rows, self.dim = layer_index, rows, dim
        self._files = {}
        self.parts = {}
        self._views = {}
        if sys.platform != "linux" or sys.byteorder != "little":
            raise PleTableFileError("Hy4 --ple-store disk needs little-endian Linux")
        if not os.path.isdir(checkpoint):
            raise PleTableFileError("Hy4 --ple-store disk needs a local checkpoint")
        prefixes = (
            f"model.layers.{layer_index}.engram_layer.multi_head_embedding.embedding.",
            f"model.layers.{layer_index + 1}.engram.multi_head_embedding.embedding.",
        )
        try:
            index = os.path.join(checkpoint, "model.safetensors.index.json")
            if os.path.isfile(index):
                with open(index, encoding="utf-8") as source:
                    weights = json.load(source)["weight_map"]
            else:
                weights = {}
                for filename in sorted(os.listdir(checkpoint)):
                    if not filename.endswith(".safetensors"):
                        continue
                    fd = os.open(os.path.join(checkpoint, filename), os.O_RDONLY)
                    try:
                        header, _ = read_header(filename, fd)
                        for name in header:
                            if name in weights and name.startswith(prefixes):
                                raise PleTableFileError("Duplicate Hy4 table tensor")
                            weights[name] = filename
                    finally:
                        os.close(fd)
            names = [name for name in weights if name.startswith(prefixes)]
            if sum(any(name.startswith(p) for name in names) for p in prefixes) != 1:
                raise PleTableFileError("Missing or mixed Hy4 table naming layout")
            for name in names:
                prefix = next(p for p in prefixes if name.startswith(p))
                leaf = name[len(prefix):]
                if leaf not in ("weight", "weight_scale_inv") or leaf in self.parts:
                    raise PleTableFileError("Unsupported or duplicate Hy4 table layout")
                path = os.path.realpath(os.path.join(checkpoint, weights[name]))
                if path not in self._files:
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        header, start = read_header(path, fd)
                        st = os.fstat(fd)
                        end = max(
                            v["data_offsets"][1]
                            for k, v in header.items() if k != "__metadata__"
                        )
                        if start + end != st.st_size:
                            raise PleTableFileError("Truncated Hy4 safetensors file")
                        mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                        mapping.madvise(mmap.MADV_RANDOM)
                        self._files[path] = (
                            fd, mapping, header, start,
                            (st.st_size, st.st_mtime_ns, st.st_ctime_ns),
                        )
                    except BaseException:
                        os.close(fd)
                        raise
                fd, mapping, header, start, _ = self._files[path]
                info = header[name]
                dtype, shape = info["dtype"], info["shape"]
                if leaf == "weight":
                    if dtype not in ("BF16", "F8_E4M3") or shape != [rows, dim]:
                        raise PleTableFileError("Unsupported Hy4 weight dtype/shape")
                    width = dim * (2 if dtype == "BF16" else 1)
                    self.dtype = (
                        torch.bfloat16 if dtype == "BF16" else torch.float8_e4m3fn
                    )
                else:
                    if dtype != "BF16" or shape != [rows]:
                        raise PleTableFileError("Unsupported Hy4 row-scale dtype/shape")
                    width = 2
                lo, hi = info["data_offsets"]
                if not 0 <= lo < hi <= len(mapping) - start or hi - lo != rows * width:
                    raise PleTableFileError("Invalid Hy4 table byte extent")
                self._views[leaf] = np.ndarray(
                    (rows, width), dtype=np.uint8, buffer=mapping, offset=start + lo
                )
                self.parts[leaf] = (tuple(shape), dtype)
            if "weight" not in self.parts:
                raise PleTableFileError("Missing Hy4 Engram weight")
            self.fp8 = self.dtype == torch.float8_e4m3fn
            if ("weight_scale_inv" in self.parts) != self.fp8:
                raise PleTableFileError(
                    "Hy4 FP8 needs BF16 row scales; BF16 forbids them"
                )
            self.weight_bytes = dim * (1 if self.fp8 else 2)
            self.row_bytes = self.weight_bytes + (2 if self.fp8 else 0)
        except BaseException as error:
            self.close()
            if isinstance(error, PleTableFileError):
                raise
            raise PleTableFileError(
                f"Unsupported Hy4 --ple-store disk checkpoint: {error}"
            ) from error

    def gather(self, indices, output, vocab_start, vocab_end):
        """CPU int64 [tokens, local heads] -> U8 [tokens, heads * row_bytes].

        np.take writes into the supplied staging slot, including its strided
        weight/scale subviews. No conversion, writable map or full-table copy.
        Clamping matches the RAM CPU gather; forward masks unowned hashes.
        """
        self._check_files()
        if indices.device.type != "cpu" or indices.dtype != torch.int64:
            raise ValueError("Hy4 disk gather requires CPU int64 hashes")
        if output.device.type != "cpu" or output.dtype != torch.uint8:
            raise ValueError("Hy4 disk gather requires CPU byte staging")
        local = np.clip(
            indices.numpy() - vocab_start, 0, vocab_end - vocab_start - 1
        ) + vocab_start
        target = output.numpy().reshape(*indices.shape, self.row_bytes)
        np.take(
            self._views["weight"], local, axis=0,
            out=target[..., :self.weight_bytes], mode="clip",
        )
        if self.fp8:
            np.take(
                self._views["weight_scale_inv"], local, axis=0,
                out=target[..., self.weight_bytes:], mode="clip",
            )

        self._check_files()  # refuse changed bytes before publishing, like

    def _check_files(self):
        for fd, _, _, _, saved in self._files.values():
            st = os.fstat(fd)
            if (st.st_size, st.st_mtime_ns, st.st_ctime_ns) != saved:
                raise PleTableFileError("Hy4 table file changed while serving")

    def close(self):
        self._views.clear()
        for fd, mapping, _, _, _ in self._files.values():
            mapping.close()
            os.close(fd)
        self._files.clear()


class FlashDiskEmbedding(nn.Module):
    """Metadata parameters satisfy the existing load/verification contract."""

    def __init__(self, sizes, dim, *, table, tp_size=1, rank=0):
        super().__init__()
        if table.rows != sum(sizes) or table.dim != dim:
            raise PleTableFileError("Hy4 table does not match the hash-head layout")
        self.table, self.dim, self.tp_size = table, dim, tp_size
        self.head_start, self.head_end = head_range(sizes, tp_size, rank)
        self.vocab_start = sum(sizes[:self.head_start])
        self.vocab_end = sum(sizes[:self.head_end])
        self.n_hash_cols = len(sizes)
        self.fp8 = table.fp8
        self.embedding = nn.Module()
        self.embedding.weight = nn.Parameter(
            torch.empty(0, dtype=table.dtype, device="cpu"), requires_grad=False
        )
        self.embedding.register_parameter("weight_scale_inv", None)
        if self.fp8:
            self.embedding.weight_scale_inv = nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device="cpu"), requires_grad=False
            )
        self.pull = None
        self.rank = rank
        self._loaded = set()

    def initialize_pull(self, max_tokens, device):
        if device.type == "cuda":
            from .engram_pull import FlashDiskPull

            self.pull = FlashDiskPull(self, max_tokens, device)

    def host_bytes(self):
        return 0  # Table bytes: mmap, never anonymous or pinned.

    def load_weight(self, leaf, value):
        if leaf in self._loaded:
            raise PleTableFileError("Hy4 disk weight reload requires a server restart")
        expected = self.table.parts.get(leaf)
        dtype = "F8_E4M3" if value.dtype == torch.float8_e4m3fn else "BF16"
        if (
            expected != (tuple(value.shape), dtype)
            or value.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        ):
            raise PleTableFileError("Hy4 loader and mapped table metadata disagree")
        self._loaded.add(leaf)
        # Deliberately no value access/copy, including the FP8 per-row scales.

    def forward(self, hashes):
        indices = hashes[:, self.head_start:self.head_end].long().contiguous()
        n, heads = indices.shape
        if indices.is_cuda:
            if self.pull is None:
                raise RuntimeError(
                    "Hy4 disk staging was not initialized before capture"
                )
            packed = self.pull(indices)
        else:
            packed = torch.empty(
                (n, heads * self.table.row_bytes), dtype=torch.uint8, device="cpu"
            )
            self.table.gather(indices, packed, self.vocab_start, self.vocab_end)
        packed = packed.reshape(n, heads, self.table.row_bytes)
        rows = packed[..., :self.table.weight_bytes].contiguous().view(self.table.dtype)
        result = rows.float()
        if self.fp8:
            # A copy also aligns a BF16 scale after an odd-width FP8 row.
            scales = packed[..., self.table.weight_bytes:].clone(
                memory_format=torch.contiguous_format
            )
            scales = scales.view(torch.bfloat16).reshape(n, heads)
            result = result * scales.float().unsqueeze(-1)
        owned = (indices >= self.vocab_start) & (indices < self.vocab_end)
        return result.masked_fill(~owned.unsqueeze(-1), 0)
