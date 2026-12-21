# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantized embedding method for compressed-tensors.

Adds dequant-on-lookup support for a pack-quantized `VocabParallelEmbedding`
(2-8 bit INT, channel- or group-quantized). Only the gathered token rows are
unpacked and dequantized, so the packed weight is never densified.
"""

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy

from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    dequantize_mxfp4_e8m0,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

__all__ = [
    "CompressedTensorsEmbeddingMxfp4",
    "CompressedTensorsEmbeddingWNA16Int",
]


@triton.jit
def _dequant_gather_kernel(
    ids_ptr,
    packed_ptr,
    scale_ptr,
    out_ptr,
    hidden,
    packed_cols,
    num_groups,
    NUM_BITS: tl.constexpr,
    PACK_FACTOR: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather embedding rows by token id, unpack int32-packed INT weights, and
    dequantize to `out` dtype in one pass (no int8 intermediate)."""
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = col < hidden
    tid = tl.load(ids_ptr + row).to(tl.int64)

    packed_idx = col // PACK_FACTOR
    shift = (col % PACK_FACTOR) * NUM_BITS
    packed = tl.load(
        packed_ptr + tid * packed_cols + packed_idx, mask=col_mask, other=0
    )
    q = ((packed >> shift) & ((1 << NUM_BITS) - 1)) - (1 << (NUM_BITS - 1))

    if GROUP_SIZE == 0:  # channel: one scale per row
        scale = tl.load(scale_ptr + tid)
    else:  # group: one scale per (row, group)
        grp = col // GROUP_SIZE
        scale = tl.load(scale_ptr + tid * num_groups + grp, mask=col_mask, other=0.0)

    out = q.to(tl.float32) * scale.to(tl.float32)
    tl.store(
        out_ptr + row * hidden + col, out.to(out_ptr.dtype.element_ty), mask=col_mask
    )


def _dequant_gather_triton(
    ids: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    hidden: int,
    num_bits: int,
) -> torch.Tensor:
    n = ids.numel()
    out = torch.empty(n, hidden, dtype=weight_scale.dtype, device=weight_packed.device)
    num_groups = weight_scale.shape[1]
    group_size = 0 if num_groups == 1 else hidden // num_groups
    block = min(triton.next_power_of_2(hidden), 1024)
    grid = (n, triton.cdiv(hidden, block))
    _dequant_gather_kernel[grid](
        ids,
        weight_packed,
        weight_scale,
        out,
        hidden,
        weight_packed.shape[1],
        num_groups,
        NUM_BITS=num_bits,
        PACK_FACTOR=32 // num_bits,
        GROUP_SIZE=group_size,
        BLOCK=block,
    )
    return out


class CompressedTensorsEmbeddingWNA16Int(QuantizeMethodBase):
    def __init__(self, weight_quant: QuantizationArgs):
        self.num_bits = weight_quant.num_bits
        self.pack_factor = 32 // self.num_bits
        self.strategy = weight_quant.strategy
        self.group_size = weight_quant.group_size
        self.is_group = (
            self.strategy == QuantizationStrategy.GROUP.value
            and self.group_size is not None
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs["weight_loader"]
        # Embedding weight is [num_embeddings(vocab), embedding_dim(hidden)];
        # vocab is the output (partitioned) dim, hidden is the input dim.
        vocab_pp = sum(output_partition_sizes)
        hidden = input_size_per_partition
        layer.hidden_size = hidden

        weight_packed = PackedvLLMParameter(
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=self.pack_factor,
            weight_loader=weight_loader,
            data=torch.empty(vocab_pp, hidden // self.pack_factor, dtype=torch.int32),
        )

        if self.is_group:
            assert hidden % self.group_size == 0
            weight_scale = GroupQuantScaleParameter(
                output_dim=0,
                input_dim=1,
                weight_loader=weight_loader,
                data=torch.empty(
                    vocab_pp, hidden // self.group_size, dtype=params_dtype
                ),
            )
        else:
            weight_scale = ChannelQuantScaleParameter(
                output_dim=0,
                weight_loader=weight_loader,
                data=torch.empty(vocab_pp, 1, dtype=params_dtype),
            )

        weight_shape = BasevLLMParameter(
            data=torch.empty(2, dtype=torch.int64), weight_loader=weight_loader
        )

        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_shape", weight_shape)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        ids = input_.reshape(-1).contiguous()
        hidden = layer.hidden_size
        deq = _dequant_gather_triton(
            ids, layer.weight_packed, layer.weight_scale, hidden, self.num_bits
        )
        return deq.reshape(*input_.shape, hidden)

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError(
            "CompressedTensorsEmbeddingWNA16Int supports embedding lookup only"
        )


@triton.jit
def _dequant_gather_mxfp4_kernel(
    ids_ptr,
    packed_ptr,
    scale_ptr,
    out_ptr,
    hidden,
    packed_cols,
    num_groups,
    BLOCK: tl.constexpr,
):
    """Gather embedding rows by token id, unpack MXFP4 (E2M1) bytes and E8M0
    group-32 scales, and write dequantized rows directly to `out_ptr`."""
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = col < hidden
    tid = tl.load(ids_ptr + row).to(tl.int64)

    byte_idx = col >> 1
    shift = (col & 1) << 2
    raw = tl.load(
        packed_ptr + tid * packed_cols + byte_idx, mask=col_mask, other=0
    ).to(tl.uint32)
    nib = (raw >> shift) & 0xF
    mag = nib & 0x7
    exp = mag >> 1
    mant = mag & 0x1
    # Exact E2M1 decode: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign in bit 3.
    mant_f = mant.to(tl.float32) * 0.5
    val_mag = tl.where(
        exp == 0,
        mant_f,
        (1.0 + mant_f) * (1 << tl.maximum(exp - 1, 0)).to(tl.float32),
    )
    val = tl.where((nib & 0x8) != 0, -val_mag, val_mag)

    grp = col >> 5
    s_u8 = tl.load(scale_ptr + tid * num_groups + grp, mask=col_mask, other=0).to(
        tl.uint32
    )
    # Exact E8M0 -> fp32: 0 -> 2^-127 (0x00400000), 255 -> qNaN, else s << 23.
    scale_bits = tl.where(
        s_u8 == 0,
        0x00400000,
        tl.where(s_u8 == 255, 0x7FC00000, s_u8 << 23),
    ).to(tl.uint32)
    scale_f32 = scale_bits.to(tl.float32, bitcast=True)

    out = val * scale_f32
    tl.store(
        out_ptr + row * hidden + col,
        out.to(out_ptr.dtype.element_ty),
        mask=col_mask,
    )


def _mxfp4_embedding_gather_impl(
    ids: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    hidden: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    n = ids.numel()
    if n == 0:
        return torch.empty((0, hidden), dtype=out_dtype, device=weight_packed.device)
    if not weight_packed.is_cuda:
        return dequantize_mxfp4_e8m0(
            weight_packed[ids], weight_scale[ids], out_dtype
        )
    out = torch.empty((n, hidden), dtype=out_dtype, device=weight_packed.device)
    num_groups = weight_scale.shape[1]
    block = min(triton.next_power_of_2(hidden), 1024)
    grid = (n, triton.cdiv(hidden, block))
    _dequant_gather_mxfp4_kernel[grid](
        ids,
        weight_packed,
        weight_scale,
        out,
        hidden,
        weight_packed.shape[1],
        num_groups,
        BLOCK=block,
        num_warps=4,
    )
    return out


def _mxfp4_embedding_gather_fake(
    ids: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    hidden: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return torch.empty(
        (ids.numel(), hidden), dtype=out_dtype, device=weight_packed.device
    )


direct_register_custom_op(
    op_name="mxfp4_embedding_gather",
    op_func=_mxfp4_embedding_gather_impl,
    fake_impl=_mxfp4_embedding_gather_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


class CompressedTensorsEmbeddingMxfp4(QuantizeMethodBase):
    """Zero-dequant MXFP4 (E2M1 + E8M0 group-32) VocabParallelEmbedding.

    Keeps the embedding table packed as uint8 (`weight_packed` + `weight_scale`)
    and dequantizes only the gathered token rows on the fly via Triton, saving
    ~966 MiB/GPU at TP=2 on Muse Glimmer 1.5 (vocab=202048, hidden=6656).
    """

    def __init__(self, weight_quant: QuantizationArgs):
        self.group_size = weight_quant.group_size or 32
        if self.group_size != 32:
            raise ValueError(
                f"CompressedTensorsEmbeddingMxfp4 requires group_size=32, "
                f"got {self.group_size}"
            )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs["weight_loader"]
        vocab_pp = sum(output_partition_sizes)
        hidden = input_size_per_partition
        if hidden % self.group_size != 0:
            raise ValueError(
                f"Embedding hidden_size {hidden} must be divisible by "
                f"group_size {self.group_size}"
            )
        layer.hidden_size = hidden
        layer.params_dtype = params_dtype

        weight_packed = PackedvLLMParameter(
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=2,
            weight_loader=weight_loader,
            data=torch.empty(vocab_pp, hidden // 2, dtype=torch.uint8),
        )
        weight_scale = GroupQuantScaleParameter(
            output_dim=0,
            input_dim=1,
            weight_loader=weight_loader,
            data=torch.empty(vocab_pp, hidden // self.group_size, dtype=torch.uint8),
        )
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        ids = input_.reshape(-1).contiguous()
        hidden = layer.hidden_size
        deq = torch.ops.vllm.mxfp4_embedding_gather(
            ids,
            layer.weight_packed,
            layer.weight_scale,
            hidden,
            layer.params_dtype,
        )
        return deq.reshape(*input_.shape, hidden)

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError(
            "CompressedTensorsEmbeddingMxfp4 supports embedding lookup only"
        )
