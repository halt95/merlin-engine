# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The HunYuan team.
"""#68296 ViT/projector image path, using TP and resident BF16 weights."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear, QKVParallelLinear, RowParallelLinear,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader


def _trim_large_image_cache(device: torch.device, patch_count: int) -> None:
    # 2048 x 2048 at patch size 16 fits the regular allocator reuse path.
    if patch_count <= 16_384 or device.type != "cuda":
        return
    with torch.cuda.device(device):
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.empty_cache()


def _trim_encoder_cache(device: torch.device) -> None:
    """Release cached allocator segments after PP vision encoding completes."""
    if device.type != "cuda":
        return
    with torch.cuda.device(device):
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.empty_cache()


def _add_position_embedding(x: torch.Tensor, interpolated: torch.Tensor) -> torch.Tensor:
    """``x + interpolated.flatten(2).transpose(1, 2).to(x.dtype)``, bit for bit,
    without the extra copies: the FP32 interpolation result is dropped as soon as
    its cast exists, and the add writes into ``x``. Both forms run the same
    elementwise add on the same two ``x.dtype`` operands (an add has no reduction
    order: each output element is the rounded sum of the two input elements), so
    the bytes are identical; only where the result lands changes. Callers pass the
    interpolation result directly so this holds its only reference. At 32,768
    patches the peak drops from x + 144 MiB FP32 + 72 MiB cast + 72 MiB sum to
    x + 144 + 72, and nothing is left behind but x."""
    cast = interpolated.flatten(2).transpose(1, 2).to(x.dtype)
    del interpolated
    return x.add_(cast)


def _add_position_embedding_chunked(
    x: torch.Tensor,
    pos: torch.Tensor,
    h: int,
    w: int,
    edge: int,
    mode: str,
    chunks: int = 4,
) -> torch.Tensor:
    """Channel-chunked position embedding interpolation + in-place add.

    Bilinear interpolation is strictly independent per channel, so splitting the
    channel axis into ``chunks`` slices produces bit-identical output to a full
    ``F.interpolate`` call while cutting the FP32 + BF16 transient at 32,768
    patches from 216 MiB to 54 MiB (162 MiB saved). Each slice keeps the full
    table's channels-last layout (an 18 MiB copy): PyTorch picks the
    interpolation routine by layout, and the two differ in the last bit.
    """
    channels = pos.shape[1]
    step = channels // chunks
    scale = ((h + 0.1) / edge, (w + 0.1) / edge)
    for start in range(0, channels, step):
        stop = min(start + step, channels)
        interp = F.interpolate(
            pos[:, start:stop].contiguous(memory_format=torch.channels_last),
            scale_factor=scale, mode=mode, align_corners=False,
        )
        cast = interp.flatten(2).transpose(1, 2).to(x.dtype)
        del interp
        x[:, :, start:stop].add_(cast)
        del cast
    return x


class HY4VisionBlock(nn.Module):
    def __init__(self, config, prefix):
        super().__init__()
        d, heads = config.hidden_size, config.num_attention_heads
        self.head_dim = d // heads
        self.heads = heads // get_tensor_model_parallel_world_size()
        self.input_layernorm = nn.LayerNorm(d, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(d, eps=config.rms_norm_eps)
        self.self_attn = nn.Module()
        self.self_attn.qkv = QKVParallelLinear(
            d, self.head_dim, heads, bias=True, quant_config=None,
            prefix=f"{prefix}.self_attn.qkv",
        )
        self.self_attn.o_proj = RowParallelLinear(
            d, d, bias=True, quant_config=None, prefix=f"{prefix}.self_attn.o_proj",
        )
        self.mlp = nn.Module()
        self.mlp.dense_h_to_4h = ColumnParallelLinear(
            d, config.intermediate_size, bias=True, quant_config=None,
            prefix=f"{prefix}.mlp.dense_h_to_4h",
        )
        self.mlp.dense_4h_to_h = RowParallelLinear(
            config.intermediate_size, d, bias=True, quant_config=None,
            prefix=f"{prefix}.mlp.dense_4h_to_h",
        )

    def forward(self, x, *, inplace: bool = False):
        # Release intermediates as soon as their
        # last reader returns and update owned tensors in place (bit-identical).
        normed = self.input_layernorm(x)
        qkv = self.self_attn.qkv(normed)[0]
        del normed
        q, k, v = [
            item.reshape(1, -1, self.heads, self.head_dim).transpose(1, 2)
            for item in qkv.chunk(3, -1)
        ]
        if x.is_cuda:
            # Never materialize an N x N attention matrix at 8 MP.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(q, k, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        del qkv, q, k, v
        out = out.transpose(1, 2).reshape(1, x.shape[1], -1)
        proj = self.self_attn.o_proj(out)[0]
        del out
        if inplace and proj.dtype == x.dtype and proj.shape == x.shape:
            x.add_(proj)
        else:
            x = x + proj
        del proj
        normed = self.post_attention_layernorm(x)
        hidden = self.mlp.dense_h_to_4h(normed)[0]
        del normed
        if inplace and not torch.is_grad_enabled():
            torch.ops.aten.gelu_(hidden)
        else:
            hidden = F.gelu(hidden)
        down = self.mlp.dense_4h_to_h(hidden)[0]
        del hidden
        if inplace and down.dtype == x.dtype and down.shape == x.shape:
            return x.add_(down)
        return x + down


class HY4VisionTower(nn.Module):
    def __init__(self, config, prefix="visual"):
        super().__init__()
        self.config = config
        self.loaded_parts = {}
        self._cpu_outputs = False
        if (config.patch_size != 16 or config.spatial_merge_size != 2
                or config.projector_type != "rmsnorm_mlp_adapter"
                or config.hidden_act != "gelu" or config.use_2d_rope
                or config.cat_extra_token or not config.use_image_newline_token):
            raise ValueError("Unsupported Hy4 image tower configuration")
        tp = get_tensor_model_parallel_world_size()
        if config.num_attention_heads % tp or config.intermediate_size % tp:
            raise ValueError("Vision heads and MLP width must divide TP")
        d, hidden = config.hidden_size, config.hidden_size * 4
        if config.perceive_intermediate_size is not None:
            hidden = config.perceive_intermediate_size
        self.embeddings = nn.Module()
        self.embeddings.patch_embedding = nn.Conv2d(3, d, 16, stride=16)
        edge = config.max_image_size // 16
        self.embeddings.position_embedding = nn.Embedding(
            edge * edge + 1, d, dtype=torch.float32,
        )
        self.layers = nn.ModuleList([
            HY4VisionBlock(config, f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        ])
        self.perceive = nn.Module()
        self.perceive.norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.perceive.proj = nn.Sequential(
            nn.Conv2d(d, hidden, 2, stride=2), nn.GELU(),
            nn.Conv2d(hidden, config.out_hidden_size, 1),
        )
        self.perceive.image_newline = nn.Parameter(torch.empty(config.out_hidden_size))

    def forward(self, pixels, grids):
        config = self.config
        weight = self.embeddings.patch_embedding.weight
        output, offset = [], 0
        edge = config.max_image_size // 16
        for t, h, w in grids:
            if t != 1 or min(h, w) <= 0 or h % 2 or w % 2:
                raise ValueError("Invalid image patch grid")
            count = h * w

            image = pixels[offset:offset + count]
            if image.shape != (count, 768):
                raise ValueError("Pixels do not match the image patch grid")
            # Round on the host before H2D so the GPU only sees patch-weight dtype.
            if image.device.type == "cpu":
                image = image.to(dtype=weight.dtype)
            image = image.to(weight)
            offset += count
            x = self.embeddings.patch_embedding(
                image.reshape(-1, 3, 16, 16)
            ).reshape(1, count, config.hidden_size)
            # The BF16 patch copy is dead after the convolution (48 MiB at 8 MP).
            del image
            pos = self.embeddings.position_embedding.weight[1:].float()
            pos = pos.reshape(1, edge, edge, config.hidden_size).permute(0, 3, 1, 2)
            if count > 16_384 and config.hidden_size % 4 == 0:
                x = _add_position_embedding_chunked(
                    x, pos, h, w, edge, config.interpolate_mode,
                )
            else:
                x = _add_position_embedding(x, F.interpolate(
                    pos, scale_factor=((h + 0.1) / edge, (w + 0.1) / edge),
                    mode=config.interpolate_mode, align_corners=False,
                ))
            del pos

            # Release unused patch/interpolation segments before the ViT.
            _trim_large_image_cache(x.device, count)
            inplace = not torch.is_grad_enabled()
            for layer in self.layers:
                x = layer(x, inplace=inplace)

            # Release unused ViT segments before the projector allocates.
            _trim_large_image_cache(x.device, count)
            x = self.perceive.norm(x).reshape(1, h, w, config.hidden_size)
            x = x.permute(0, 3, 1, 2).contiguous()
            # In-place GELU inside perceive.proj.
            if (
                inplace
                and isinstance(self.perceive.proj, nn.Sequential)
                and len(self.perceive.proj) == 3
                and type(self.perceive.proj[1]) is nn.GELU
            ):
                x = self.perceive.proj[0](x)
                torch.ops.aten.gelu_(x, approximate=self.perceive.proj[1].approximate)
                x = self.perceive.proj[2](x)
            else:
                x = self.perceive.proj(x)
            newline = self.perceive.image_newline.to(x.dtype).reshape(1, -1, 1, 1)
            x = torch.cat((x, newline.expand(1, -1, h // 2, 1)), dim=-1)
            emb = x.flatten(2).transpose(1, 2).reshape(-1, config.out_hidden_size)
            del x
            if self._cpu_outputs and emb.device.type != "cpu":
                emb = emb.cpu().contiguous()
            output.append(emb)
        if offset != pixels.shape[0]:
            raise ValueError("Unused image patches")
        return tuple(output)

    def load_weights(self, weights):
        # AutoWeightsLoader can revisit the tower after intervening text weights.
        params, loaded = dict(self.named_parameters()), set()
        for name, value in weights:
            shard = None
            for leaf, part in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")):
                if f".self_attn.{leaf}." in name:
                    name = name.replace(f".{leaf}.", ".qkv.")
                    shard = part
                    break
            if name not in params:
                raise ValueError(f"Unknown Hy4 vision weight: {name}")
            seen = self.loaded_parts.setdefault(name, set())
            if shard in seen:
                raise ValueError(f"Duplicate Hy4 vision weight: {name}/{shard}")
            seen.add(shard)
            parameter = params[name]
            loader = getattr(parameter, "weight_loader", default_weight_loader)
            if shard is None:
                loader(parameter, value)
            else:
                loader(parameter, value, shard)
            loaded.add(name)
        return loaded

    def verify_loaded_parts(self):
        # Whole-parameter coverage is checked by the enclosing model loader.
        for name, seen in self.loaded_parts.items():
            if ".qkv." in name and seen != {"q", "k", "v"}:
                raise ValueError(f"Incomplete Hy4 vision QKV: {name}")
