# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Quantised attention and output head for Muse Glimmer, and INT8 activations.

The checkpoint's own ``quantization_config`` decides the weights: a config group
that names ``self_attn.{q,k,v,output_gate}_proj``, ``self_attn.o_proj`` or
``lm_head`` loads them as symmetric INT4 or INT8 in groups of 128. Without such a
group nothing changes. Any other format is refused while the model is built, and
a checkpoint whose tensors don't fit its config while loading: vLLM itself doesn't
report weights that a quantised checkpoint leaves out.

The same pack runs with 16-bit activations (default, vLLM's own kernel choice:
Marlin) or INT8 activations on Humming, by layer group:
``MERLIN_MUSE_INT8_ACT_MLP``, ``_ATTN``, ``_HEAD``. vLLM replaces INT8 activations
by 16-bit ones without an error when the weights are grouped (humming/schema.py,
"prefer wna16 for groupwise"), so these layers forbid that fallback, compile their
kernels while the weights load and read the activation type from the compiled
kernels. Anything else than INT8 stops the start.

INT8 activations have one scale per row of the matmul's input. o_proj and
down_proj read only their card's part of the row, so each card has its own scale:
the largest value of a part is never above that of the row, so the step is never
coarser than with one scale for the whole row, and no exchange is needed.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable, Iterator
from typing import Any

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.merlin.humming_ptx_names import report as report_names
from vllm.merlin.muse_glimmer_kernels import (
    DENSE_ROTATION_KIND,
    DENSE_ROTATION_TRANSFORM,
    DenseRotationError,
    _is_pow2,
    _require_nonneg_int,
    _require_pos_int,
    dense_rotate,
    rotation_record_of_hf_config,
)
from vllm.model_executor.kernels.linear.mixed_precision.humming import (
    HummingLinearKernel,
)

logger = init_logger(__name__)

SWITCHES = {
    "MLP": "MERLIN_MUSE_INT8_ACT_MLP",
    "attention": "MERLIN_MUSE_INT8_ACT_ATTN",
    "output head": "MERLIN_MUSE_INT8_ACT_HEAD",
}
BF16 = "bf16"
INT = "int"
_GROUP_SIZE = 128
_FUSED = ("q_proj", "k_proj", "v_proj", "output_gate_proj")
_MLP_FUSED = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}
_PARTS = ("weight_packed", "weight_scale")
_ATTN_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.self_attn\."
    r"(q_proj|k_proj|v_proj|output_gate_proj|gate_proj|qkvg_proj|o_proj)\.(\w+)$"
)
_MLP_RE = re.compile(  # the drafter's names start with "layers."
    r"\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|gate_up_proj|down_proj)\.(\w+)$"
)
_HEAD_RE = re.compile(r"(?:^|\.)lm_head\.(\w+)$")


def weight_format(layer: Any, where: str) -> str:
    """``BF16`` or ``INT`` (symmetric INT4 / INT8, groups of 128); else raises."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsWNA16,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    method = getattr(layer, "quant_method", None)
    if isinstance(method, (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)):
        return BF16
    scheme = getattr(layer, "scheme", None)
    if (
        isinstance(scheme, CompressedTensorsWNA16)
        and scheme.num_bits in (4, 8)
        and scheme.symmetric
        and scheme.strategy == "group"
        and scheme.group_size == _GROUP_SIZE
        and scheme.actorder is None
    ):
        return INT
    found = type(scheme if scheme is not None else method).__name__
    if isinstance(scheme, CompressedTensorsWNA16):
        found += (
            f"(num_bits={scheme.num_bits}, symmetric={scheme.symmetric}, "
            f"strategy={scheme.strategy}, group_size={scheme.group_size}, "
            f"actorder={scheme.actorder})"
        )
    raise ValueError(
        f"Muse Glimmer {where} must be BF16 or symmetric INT4 / INT8 in groups of "
        f"{_GROUP_SIZE}; the checkpoint's config asks for {found}"
    )


# --- input rotation ---------------------------------------------------------

ROTATION_KEY = "merlin_attn_head_rotation"
_ROTATED = ("qkvg", "o_proj", "lm_head")


@dataclasses.dataclass(frozen=True)
class AttnHeadRotation:
    """Validated ``quantization_config.merlin_attn_head_rotation`` record: Hadamard
    block of the input of q/k/v/gate, of o_proj and of the output head, 0 = none.
    The matmul's input is rotated right before it; the stored weight is ``W R``."""

    qkvg: int
    o_proj: int
    lm_head: int
    valid_tp: tuple[int, ...]
    layers: frozenset[int]
    hidden_size: int
    attention_size: int

    @classmethod
    def from_config(cls, record: object) -> AttnHeadRotation:
        def fail(what: str) -> DenseRotationError:
            return DenseRotationError(f"{ROTATION_KEY}{what}")

        def whole_numbers(name: str, value: object) -> list[int]:
            if not isinstance(value, list) or not all(type(v) is int for v in value):
                raise fail(f".{name} must be a list of whole numbers")
            return value

        if not isinstance(record, dict):
            raise fail(f" must be an object, got {type(record).__name__}")
        want = {
            "version": 1,
            "kind": DENSE_ROTATION_KIND,
            "transform": DENSE_ROTATION_TRANSFORM,
        }
        for key, value in want.items():
            if record.get(key) != value:
                raise fail(f".{key} {record.get(key)!r} is not {value!r}")
        blocks: dict[str, int] = {}
        for name in _ROTATED:
            part = record.get(name)
            if not isinstance(part, dict) or "block" not in part:
                raise fail(f".{name} needs a block (0 = not rotated)")
            block = _require_nonneg_int(f"{ROTATION_KEY}.{name}.block", part["block"])
            if block and not _is_pow2(block):
                raise fail(f".{name}.block {block} is not a power of two")
            blocks[name] = block
        known = {
            "": {*want, *_ROTATED, "layers", "hidden_size", "attention_size"},
            "qkvg": {"block"},
            "o_proj": {"block", "tp_max", "valid_tp"},
            "lm_head": {"block"},
        }
        for name, fields in known.items():  # an ignored field could change the answer
            unknown = set(record[name] if name else record) - fields
            if unknown:
                raise fail(f" {name}: unknown fields {sorted(unknown)}")
        return cls(
            **blocks,
            valid_tp=tuple(
                whole_numbers("o_proj.valid_tp", record["o_proj"].get("valid_tp"))
            ),
            layers=frozenset(whole_numbers("layers", record.get("layers"))),
            hidden_size=_require_pos_int(
                f"{ROTATION_KEY}.hidden_size", record.get("hidden_size")
            ),
            attention_size=_require_pos_int(
                f"{ROTATION_KEY}.attention_size", record.get("attention_size")
            ),
        )

    @classmethod
    def of_hf_config(cls, hf_config: object) -> AttnHeadRotation | None:
        record = rotation_record_of_hf_config(hf_config, ROTATION_KEY)
        return None if record is None else cls.from_config(record)

    def validate(
        self, num_layers: int, hidden_size: int, attention_size: int, tp_size: int
    ) -> None:
        if (self.hidden_size, self.attention_size) != (hidden_size, attention_size):
            raise DenseRotationError(
                f"{ROTATION_KEY} was built for hidden_size {self.hidden_size} and "
                f"attention_size {self.attention_size}, the model has {hidden_size} "
                f"and {attention_size}"
            )
        if self.layers != frozenset(range(num_layers)):
            raise DenseRotationError(
                f"{ROTATION_KEY}.layers must name all {num_layers} decoder layers"
            )
        for name in ("qkvg", "lm_head"):
            if (block := getattr(self, name)) and hidden_size % block:
                raise DenseRotationError(
                    f"{ROTATION_KEY}.{name}.block {block} doesn't divide {hidden_size}"
                )
        local = attention_size // tp_size
        if self.o_proj and (tp_size not in self.valid_tp or local % self.o_proj):
            raise DenseRotationError(
                f"{ROTATION_KEY}.o_proj.block {self.o_proj} is for TP {self.valid_tp}, "
                f"got TP{tp_size} with {local} inputs per card"
            )


def rotation_block(rotation: AttnHeadRotation | None, name: str, fmt: str) -> int:
    """Block of one matmul's input. Quantized weights need the record: a pack served
    without its rotation loads cleanly and answers wrongly."""
    if rotation is not None:
        return getattr(rotation, name)
    if fmt == INT:
        raise DenseRotationError(
            f"Muse Glimmer: {name} is quantized, but the checkpoint's config has no "
            f"{ROTATION_KEY}"
        )
    return 0


# --- output head ------------------------------------------------------------


def _rotated_head_method(method: Any, block: int) -> Any:
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsLinearMethod,
    )

    class RotatedHeadMethod(CompressedTensorsLinearMethod):
        """Rotates the hidden states right before a rotated head. It is the head's own
        method, so whoever uses the head goes through it, the drafter included: a
        drafter without the rotation would give right answers and useless drafts."""

        def __init__(self) -> None:
            super().__init__(method.quantization_config)
            self.supports_pre_processed_weights = method.supports_pre_processed_weights
            self.rotation = block

        def apply(
            self, layer: Any, x: torch.Tensor, bias: torch.Tensor | None = None
        ) -> torch.Tensor:
            return super().apply(layer, dense_rotate(x, self.rotation), bias=bias)

    return RotatedHeadMethod()


def prepare_head(
    lm_head: Any, quant_config: Any, prefix: str, rotation: AttnHeadRotation | None
) -> None:
    """Checks the output head's format and installs its activations and rotation."""
    get_scheme_dict = getattr(quant_config, "get_scheme_dict", None)
    asked = get_scheme_dict(lm_head, prefix) if get_scheme_dict else None
    if asked and asked.get("weights") and getattr(lm_head, "scheme", None) is None:
        # vLLM swallows the error for a head and goes on without the scheme.
        try:
            quant_config.get_scheme(layer=lm_head, layer_name=prefix)
        except ValueError as e:
            cause: Exception | None = e
        else:
            cause = None
        raise ValueError(
            "Muse Glimmer: the checkpoint's config quantizes the output head, but "
            "vLLM has no scheme for it"
        ) from cause
    lm_head.merlin_format = weight_format(lm_head, "output head")
    set_activations({"lm_head": lm_head}, "output head")
    block = rotation_block(rotation, "lm_head", lm_head.merlin_format)
    if not block:
        return
    if lm_head.merlin_format != INT:
        raise DenseRotationError(
            f"{ROTATION_KEY}.lm_head.block is {block}, but the output head is BF16"
        )
    lm_head.quant_method = _rotated_head_method(lm_head.quant_method, block)


def describe_head(lm_head: Any) -> str:
    block = getattr(lm_head.quant_method, "rotation", 0)
    return f"{_describe(lm_head, 'lm_head')}, {_rotated(block)}"


def report_draft_head(draft_model: Any, target_lm_head: Any) -> None:
    """Start log: the drafter's head, its precision and whether it is rotated."""
    if getattr(target_lm_head, "merlin_format", None) is None:
        return  # not Muse Glimmer
    head = draft_model.lm_head
    whose = "the target's" if head is target_lm_head else "its own"
    logger.info("Muse Glimmer drafter: %s output head, %s", whose, describe_head(head))


# --- INT8 activations -------------------------------------------------------


def compiled_activations(
    layer_config: Any, compute_config: str, device: torch.device
) -> list[str]:
    """Compiles Humming's kernels for this layer and names what they multiply.

    The forward pass asks for the same key, so nothing is compiled twice."""
    from humming.kernel.humming import HummingKernel

    table = HummingKernel.prepare_kernels(
        layer_config.to_str(), compute_config, None, device
    )
    found = set()
    for kernel_id in table.view(-1, 4)[:, 2].tolist():
        k = HummingKernel._id2kernel[kernel_id]
        ops = set(re.findall(r"mma\.sync[\w.]*", k.mma_op_class.to_cpp_str()))
        exact = (
            str(k.a_dtype) == str(k.mma_a_dtype) == "int8"
            and ops
            and all(".s8.s8" in op for op in ops)
            and not k.use_int_weight_scale  # would round the weight scales
        )
        found.add(
            "int8"
            if exact
            else f"{k.a_dtype} activations, {sorted(ops)}, "
            f"rounded weight scales: {bool(k.use_int_weight_scale)}"
        )
    return sorted(found)


class MuseInt8ActKernel(HummingLinearKernel):
    """Humming with INT8 activations, one scale per row, or no start at all."""

    allow_input_schema_fallback = False
    where = ""
    switch = ""
    proven = False

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        device = getattr(layer, self.w_q_name).device
        try:
            super().process_weights_after_loading(layer)
            found = compiled_activations(self.layer_config, self.compute_config, device)
        except torch.OutOfMemoryError:
            raise  # says nothing about the kernel
        except Exception as e:
            raise RuntimeError(
                f"{self.switch}=1: Humming has no kernel with INT8 activations for "
                f"{self.where}. Set {self.switch}=0 for 16-bit activations"
            ) from e
        if found != ["int8"]:
            raise RuntimeError(
                f"{self.switch}=1: the kernels compiled for {self.where} don't run "
                f"INT8 activations but {found}"
            )
        self.proven = True


def use_int8_activations(layer: Any, group: str, where: str) -> None:
    """Moves one INT4 / INT8 layer from the 16-bit kernel to INT8 activations."""
    switch = SWITCHES[group]
    if weight_format(layer, where) != INT:
        raise ValueError(
            f"{switch}=1 needs INT4 or INT8 weights, but the checkpoint's {where} is BF16"
        )
    old = layer.scheme.kernel
    if old is None:
        raise ValueError(f"{switch}=1 can't be combined with VLLM_BATCH_INVARIANT")
    config = dataclasses.replace(old.config, act_type=torch.int8)
    for ok, why in (
        MuseInt8ActKernel.is_supported(),
        MuseInt8ActKernel.can_implement(config),
    ):
        if not ok:
            raise ValueError(f"{switch}=1 can't run {where}: {why}")
    kernel = MuseInt8ActKernel(
        config, w_q_param_name="weight_packed", w_s_param_name="weight_scale"
    )
    kernel.where, kernel.switch = where, switch
    layer.scheme.kernel = kernel
    layer._parameters.pop("w_zp", None)  # Marlin's empty zero point
    # vLLM asked the 16-bit kernel; Humming can't take another process's weights.
    layer.quant_method.supports_pre_processed_weights = False


def _int8_wanted(group: str) -> bool:
    return {
        "MLP": envs.MERLIN_MUSE_INT8_ACT_MLP,
        "attention": envs.MERLIN_MUSE_INT8_ACT_ATTN,
        "output head": envs.MERLIN_MUSE_INT8_ACT_HEAD,
    }[group]


def set_activations(layers: dict[str, Any], group: str) -> None:
    """``layers`` = name -> linear layer of one group. 16-bit unless switched on."""
    if _int8_wanted(group):
        for where, layer in layers.items():
            use_int8_activations(layer, group, where)


# --- what runs, one log line per layer group ----------------------------------


def _describe(layer: Any, where: str) -> str:
    scheme = getattr(layer, "scheme", None)
    if scheme is None:
        return f"{str(layer.params_dtype).removeprefix('torch.')} weights and activations"
    if not hasattr(scheme, "num_bits") or not hasattr(scheme, "kernel"):
        return f"{type(scheme).__name__}, activations as vLLM chooses"  # vendor MLPs
    fmt, kernel = scheme.num_bits, scheme.kernel
    if isinstance(kernel, MuseInt8ActKernel):
        if not kernel.proven:
            raise RuntimeError(f"{kernel.switch}=1: {where} was never compiled")
        return f"INT{fmt} weights, INT8 activations (Humming, compiled kernels read)"
    name = type(kernel).__name__ if kernel is not None else "batch-invariant matmul"
    return f"INT{fmt} weights, 16-bit activations ({name})"


def _rotated(block: int) -> str:
    return f"input rotated in blocks of {block}" if block else "input not rotated"


def report(groups: dict[str, dict[str, Any]], blocks: dict[str, int]) -> list[str]:
    """Logs what every layer group of this card runs, after the weights are ready.
    ``blocks``: layer name -> Hadamard block its forward pass uses (the head knows its own)."""
    lines = []
    for group, layers in groups.items():
        kinds: dict[str, list[str]] = {}
        for where, layer in layers.items():
            kind = _describe(layer, where)
            if group != "output head":
                kind = f"{kind}, {_rotated(blocks[where])}"
            kinds.setdefault(kind, []).append(where)
        if _int8_wanted(group) and any(
            "INT8 activations" not in kind for kind in kinds
        ):
            raise RuntimeError(f"{SWITCHES[group]}=1, but {group} runs {kinds}")
        for kind, names in kinds.items():
            if group == "output head":
                kind = describe_head(layers[names[0]])
            lines.append(f"Muse Glimmer {group}: {kind}, {len(names)} matmuls per step")
    for line in lines:
        logger.info(line)
    report_names()
    return lines


# --- checkpoint against config --------------------------------------------------


class QuantWeightCheck:
    """Refuses attention and head tensors that don't fit the format of the layers, and a
    pack that lacks codes or scales of the attention, the MLP or the head."""

    def __init__(self, layers: Iterable[torch.nn.Module], lm_head: Any):
        # Layers of other pipeline stages have no attention here; their rank checks them.
        self.formats: dict[tuple[int, str], str] = {}
        self.packed_mlp: list[str] = []
        for i, layer in enumerate(layers):
            for name, fmt in getattr(
                getattr(layer, "self_attn", None), "merlin_formats", {}
            ).items():
                self.formats[i, name] = fmt
            # The MLP may have any format; one with packed codes needs all of them.
            for name, parts in _MLP_FUSED.items():
                proj = getattr(getattr(layer, "mlp", None), name, None)
                if hasattr(proj, "weight_packed"):
                    self.packed_mlp += [f"layers.{i}.mlp.{p}" for p in parts]
        self.head = getattr(lm_head, "merlin_format", None)
        self.seen: set[str] = set()

    def filter(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in weights:
            if m := _ATTN_RE.search(name):
                layer, proj, part = int(m[1]), m[2], m[3]
                proj = "output_gate_proj" if proj == "gate_proj" else proj
                module = "o_proj" if proj == "o_proj" else "qkvg_proj"
                fmt = self.formats.get((layer, module))
                self._check(name, part, fmt, f"{module} of layer {layer}")
                for p in _FUSED if proj == "qkvg_proj" else (proj,):
                    self.seen.add(f"layers.{layer}.self_attn.{p}.{part}")
            elif m := _MLP_RE.search(name):
                for p in _MLP_FUSED.get(m[2], (m[2],)):
                    self.seen.add(f"layers.{m[1]}.mlp.{p}.{m[3]}")
            elif m := _HEAD_RE.search(name):
                self._check(name, m[1], self.head, "the output head")
                self.seen.add(f"lm_head.{m[1]}")
            yield name, tensor

    @staticmethod
    def _check(name: str, part: str, fmt: str | None, what: str) -> None:
        if fmt == INT and part == "weight":
            raise ValueError(
                f"Muse Glimmer: {name!r} is a plain weight, but the checkpoint's "
                f"config says {what} is quantized"
            )
        if fmt == BF16 and (
            part.startswith("weight_") or part.endswith(("_scale", "_scale_inv"))
        ):
            raise ValueError(
                f"Muse Glimmer: {name!r} is a quantized tensor, but the checkpoint's "
                f"config leaves {what} BF16"
            )

    def finish(self) -> None:
        """Every quantized projection of this card must have got codes and scales."""
        want = [
            f"layers.{i}.self_attn.{p}.{part}"
            for (i, module), fmt in self.formats.items()
            if fmt == INT
            for p in (_FUSED if module == "qkvg_proj" else (module,))
            for part in _PARTS
        ]
        want += [f"{proj}.{part}" for proj in self.packed_mlp for part in _PARTS]
        if self.head == INT:
            want += [f"lm_head.{part}" for part in _PARTS]
        missing = [name for name in want if name not in self.seen]
        if missing:
            raise ValueError(
                f"Muse Glimmer: the checkpoint lacks {len(missing)} quantized tensors, "
                f"first {missing[0]}"
            )
