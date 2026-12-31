# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Inference-only MuseGlimmer multimodal model for vLLM.

Native port of the MuseGlimmer text decoder (`MuseGlimmerForCausalLM`). The text
stack is a Gemma2 derivative with the
following MuseGlimmer-specific deltas, each of which is handled explicitly here:

  * SiLU-gated MLP (`hidden_activation="silu"`), not Gemma's gelu-tanh.
  * Scaleless RMSNorm on the token embeddings (no sqrt(hidden) scaling).
  * Per-layer sandwich RMSNorms with a baked `+1` weight offset
    (`x * (1 + w)`), matching Gemma, but with distinct eps for the
    pre/post norms (`rms_norm_eps` vs `post_norm_eps`).
  * QK-norm (weightless, fp32) applied *before* RoPE, followed by a query
    pre-scale of `qk_scale_factor / sqrt(head_dim)`.
  * A per-head sigmoid attention output gate.
  * iRoPE layout: NoPE layers use full attention, RoPE layers use sliding
    window attention. RoPE is applied NEOX-style (`is_neox_style=True`):
    the HF converter (`convert_muse_glimmer_weights_to_hf.py`, 20260806+) permutes
    q/k into the half-split (NEOX) layout via `_permute_for_rope` so they
    pair with `rotate_half` — matching the reference's interleaved rotation
    on the *native* (unpermuted) weights. Serving the permuted HF weights with
    `is_neox_style=False` scrambles q/k and causes token-repetition collapse.
  * Final logits are pre-scaled by `output_multiplier` and then tanh
    soft-capped at `final_logit_softcapping`.
  * Untied lm_head.

The vision path supports variable-resolution images and temporally patched
videos. It mirrors the checkpoint's native vision encoder, including sparse
block attention, 2-D RoPE, pixel-shuffle downsampling, and the two-layer
adapter/projection stack.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from itertools import islice
from typing import Annotated, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature, MuseGlimmerConfig, MuseGlimmerProcessor

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed import (
    divide,
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.merlin import muse_qk_rope_fuse, muse_rope_once
from vllm.merlin.hy4_rope import (
    OnTheFlyRotaryEmbedding,
    get_muse_rope,
    muse_rope_on_the_fly_enabled,
    rope_forward_scope,
    share_hy4_rope_inv_freq,
)
from vllm.merlin.muse_glimmer_kernels import (
    MAX_FUSED_BLOCK_END_COLS,
    DenseRotation,
    dense_rotate,
    dense_rotation_record_of_hf_config,
    fused_gemma_block_end,
    resolve_dense_rotation,
    sigmoid_mul,
    silu_and_mul_rotate,
)
from vllm.merlin.muse_glimmer_quant import (
    AttnHeadRotation,
    QuantWeightCheck,
    prepare_head,
    report,
    rotation_block,
    set_activations,
    weight_format,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention, MMEncoderAttention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    StackedColumnParallelLinear,
    adjust_block_scale_shard,
    adjust_marlin_shard,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    BlockQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from vllm.model_executor.utils import copy_weight_
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import (
    ImageSize,
    MultiModalDataItems,
    VideoProcessorItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.renderers import TokenizeParams
from vllm.sequence import IntermediateTensors
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d

from .interfaces import (
    EagleModelMixin,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from .vision import get_fp8_padded_hidden_size, is_vit_use_data_parallel

logger = init_logger(__name__)


def _text_config(config):
    """MuseGlimmer checkpoints may nest the text config under `text_config`
    (multimodal `MuseGlimmerConfig`) or expose it directly
    (`MuseGlimmerTextConfig`)."""
    return getattr(config, "text_config", config)


def _muse_glimmer_has_vision(config) -> bool:
    return hasattr(config, "vision_config")


IMAGE_TOKEN = "<|patch|>"
VIDEO_TOKEN = "<|video|>"


class MuseGlimmerImagePixelInputs(TensorSchema):
    """Dimensions:
    - np: Total number of patches over all images
    - cps: Temporal patch size * channels * patch size * patch size
    - ni: Number of images
    """

    type: Literal["pixel_values"]
    pixel_values: Annotated[torch.Tensor, TensorShape("np", "cps")]
    image_grid_thw: Annotated[torch.Tensor, TensorShape("ni", 3)]


class MuseGlimmerVideoPixelInputs(TensorSchema):
    """Dimensions:
    - np: Total number of patches over all videos
    - ctps: Temporal patch size * channels * patch size * patch size
    - nv: Number of videos
    """

    type: Literal["pixel_values_videos"]
    pixel_values_videos: Annotated[torch.Tensor, TensorShape("np", "ctps")]
    video_grid_thw: Annotated[torch.Tensor, TensorShape("nv", 3)]


class MuseGlimmerProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        if not _muse_glimmer_has_vision(self.get_hf_config()):
            return {}
        return {"image": None, "video": None}

    def get_default_tok_params(self) -> TokenizeParams:
        return super().get_default_tok_params().with_kwargs(add_special_tokens=False)

    def get_hf_processor(self, **kwargs: object) -> MuseGlimmerProcessor:
        return self.ctx.get_hf_processor(MuseGlimmerProcessor, **kwargs)

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        processor = self.get_hf_processor()
        image_processor = processor.image_processor
        video_processor = processor.video_processor
        num_frames = self.get_num_frames_with_most_features(
            seq_len, mm_counts.get("video", 0)
        )
        return {
            "image": int(image_processor.max_image_tokens),
            "video": (
                num_frames
                // int(video_processor.temporal_patch_size)
                * int(video_processor.max_video_frame_tokens)
            ),
        }

    def get_image_size_with_most_features(self) -> ImageSize:
        image_processor = self.get_hf_processor().image_processor
        grid_size = math.isqrt(int(image_processor.max_image_tokens))
        side = (
            int(image_processor.patch_size)
            * int(image_processor.merge_size)
            * grid_size
        )
        return ImageSize(width=side, height=side)

    def get_num_frames_with_most_features(self, seq_len: int, num_videos: int) -> int:
        video_processor = self.get_hf_processor().video_processor
        num_videos = max(num_videos, 1)
        groups = max(
            1,
            seq_len // num_videos // int(video_processor.max_video_frame_tokens),
        )
        temporal_patch_size = int(video_processor.temporal_patch_size)
        # An odd frame count leaves the last frame a group of its own
        max_groups = max(1, -(-self._max_video_frames() // temporal_patch_size))
        return min(groups, max_groups) * temporal_patch_size

    def _max_video_frames(self) -> int:
        """Frames kept of one clip: the server's ``num_frames`` (--mm-processor-kwargs), else the checkpoint's 600.

        The encoder cache is sized for one such clip. HF's processor object keeps the checkpoint's number whatever the
        server sets, and 600 frames are 76,800 tokens: room for 18 large images, about 1 GiB, on every card.
        """
        merged = self.ctx.get_merged_mm_kwargs({})
        scope = merged.get("videos_kwargs")
        frames = merged.get("num_frames")
        if frames is None and isinstance(scope, Mapping):
            frames = scope.get("num_frames")
        if type(frames) is int and frames > 0:
            return frames
        return int(self.get_hf_processor().video_processor.num_frames)


class MuseGlimmerDummyInputsBuilder(BaseDummyInputsBuilder[MuseGlimmerProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return IMAGE_TOKEN * mm_counts.get("image", 0) + VIDEO_TOKEN * mm_counts.get(
            "video", 0
        )

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        processor = self.info.get_hf_processor()
        video_processor = processor.video_processor
        image_width, image_height = self.info.get_image_size_with_most_features()
        video_grid = math.isqrt(int(video_processor.max_video_frame_tokens))
        video_size = (
            int(video_processor.patch_size)
            * int(video_processor.merge_size)
            * video_grid
        )
        return {
            "image": self._get_dummy_images(
                width=image_width,
                height=image_height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": self._get_dummy_videos(
                width=video_size,
                height=video_size,
                num_frames=self.info.get_num_frames_with_most_features(
                    seq_len, mm_counts.get("video", 0)
                ),
                num_videos=mm_counts.get("video", 0),
                overrides=mm_options.get("video"),
            ),
        }


# Real times of the frames
def _video_frame_times(items: object, item_idx: int) -> list[float]:
    """Second of the clip each sampled frame is from; empty when the metadata doesn't say."""
    metadata = items.metadata if isinstance(items, VideoProcessorItems) else None
    if not isinstance(metadata, list) or not metadata[item_idx]:
        return []
    fps = metadata[item_idx].get("fps")
    indices = metadata[item_idx].get("frames_indices")
    if indices is None or not fps or not fps > 0:
        return []
    return [float(index) / float(fps) for index in indices]


class MuseGlimmerMultiModalProcessor(
    BaseMultiModalProcessor[MuseGlimmerProcessingInfo]
):
    # With a processor cache the missing videos are parsed again, without their metadata
    def _get_cache_missing_items(self, cache, mm_data_items, mm_hashes):
        is_cached, missing = super()._get_cache_missing_items(
            cache, mm_data_items, mm_hashes
        )
        videos, left = mm_data_items.get("video"), missing.get("video")
        if isinstance(left, VideoProcessorItems) and isinstance(videos.metadata, list):
            left.metadata = [
                metadata
                for metadata, hit in zip(videos.metadata, is_cached["video"])
                if not hit
            ]
        return is_cached, missing

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        # vLLM samples video frames before processing
        hf_kwargs = {**hf_kwargs, "do_sample_frames": False}
        # Hugging Face's replace_video_token reads the metadata without asking for it
        if hf_data.get("videos"):
            hf_kwargs["return_metadata"] = True
        return super()._call_hf_processor(hf_data, hf_kwargs)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        image_grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3)))
        video_grid_thw = hf_inputs.get("video_grid_thw", torch.empty((0, 3)))
        return dict(
            pixel_values=MultiModalFieldConfig.flat_from_sizes(
                "image", image_grid_thw.prod(-1)
            ),
            image_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
            pixel_values_videos=MultiModalFieldConfig.flat_from_sizes(
                "video", video_grid_thw.prod(-1)
            ),
            video_grid_thw=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        config = self.info.get_hf_config()
        merge_length = config.vision_config.merge_size**2
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()

        placeholder = {
            "image": vocab[IMAGE_TOKEN],
            "video": vocab[VIDEO_TOKEN],
        }
        image_start_id = vocab["<|image_start|>"]
        image_end_id = vocab["<|image_end|>"]
        video_start_id = vocab["<|vid_start|>"]
        video_end_id = vocab["<|vid_end|>"]
        video_separator_id = vocab["<|vid_frame_separator|>"]

        def image_replacement(item_idx: int) -> PromptUpdateDetails:
            grid_thw = out_mm_kwargs["image"][item_idx]["image_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)
            num_tokens = int(grid_thw.prod()) // merge_length
            replacement = (
                [image_start_id] + [config.image_token_id] * num_tokens + [image_end_id]
            )
            return PromptUpdateDetails.select_token_id(
                replacement, config.image_token_id
            )

        def video_replacement(item_idx: int) -> PromptUpdateDetails:
            grid_thw = out_mm_kwargs["video"][item_idx]["video_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)
            num_groups = int(grid_thw[0])
            tokens_per_group = int(grid_thw[1:].prod()) // merge_length

            video_processor = processor.video_processor
            temporal_patch_size = int(video_processor.temporal_patch_size)
            sampling_fps = float(video_processor.fps)
            if sampling_fps <= 0:
                raise ValueError("MuseGlimmer video fps must be positive")

            # Real times, as Hugging Face's replace_video_token
            times = _video_frame_times(mm_items.get("video"), item_idx)
            times = times[::temporal_patch_size]

            replacement = [video_start_id]
            for group_idx in range(num_groups):
                timestamp = group_idx * temporal_patch_size / sampling_fps
                if times:
                    timestamp = times[min(group_idx, len(times) - 1)]
                replacement.extend(
                    tokenizer.encode(
                        f"Time: {timestamp:.1f}s", add_special_tokens=False
                    )
                )
                replacement.extend([config.video_token_id] * tokens_per_group)
                replacement.append(
                    video_separator_id if group_idx < num_groups - 1 else video_end_id
                )
            return PromptUpdateDetails.select_token_id(
                replacement, config.video_token_id
            )

        return [
            PromptReplacement(
                modality="image",
                target=[placeholder["image"]],
                replacement=image_replacement,
            ),
            PromptReplacement(
                modality="video",
                target=[placeholder["video"]],
                replacement=video_replacement,
            ),
        ]


# Patches per block where the vision tower works on each patch alone
_VISION_BLOCK = 4096


class MuseGlimmerVisionAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("MuseGlimmer vision hidden size must divide num heads")

        self.total_num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.use_data_parallel = is_vit_use_data_parallel(num_heads)
        self.tp_size = (
            1 if self.use_data_parallel else get_tensor_model_parallel_world_size()
        )
        self.num_heads = divide(num_heads, self.tp_size)

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=self.head_dim,
            total_num_heads=num_heads,
            total_num_kv_heads=num_heads,
            bias=True,
            prefix=f"{prefix}.qkv_proj",
            disable_tp=self.use_data_parallel,
        )
        self.o_proj = RowParallelLinear(
            input_size=hidden_size,
            output_size=hidden_size,
            bias=True,
            prefix=f"{prefix}.o_proj",
            disable_tp=self.use_data_parallel,
        )
        self.attn = MMEncoderAttention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            scale=self.head_dim**-0.5,
            prefix=f"{prefix}.attn",
        )
        self.apply_rotary_emb = ApplyRotaryEmb(
            enforce_enable=True,
            is_neox_style=True,
            enable_fp32_compute=True,
        )

    # Takes the block's norm along: its output (48 MiB for the largest image)
    # is freed as soon as it is projected, which a caller's argument is not
    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
        norm: nn.Module | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states if norm is None else norm(hidden_states))
        qkv = qkv.view(
            hidden_states.shape[0],
            3,
            self.num_heads,
            self.head_dim,
        )
        # FP32 rotation, each patch alone: in blocks, two copies of 96 MiB (two
        # cards, largest image) become two of 24. FP32 goes in, so no BF16 copy is made in between
        rotated = qkv.new_empty((2, qkv.shape[0], self.num_heads, self.head_dim))
        for start in range(0, qkv.shape[0], _VISION_BLOCK):
            block = slice(start, start + _VISION_BLOCK)
            rotated[:, block] = self.apply_rotary_emb(
                qkv[block, :2]
                .transpose(0, 1)
                .to(torch.float32, memory_format=torch.contiguous_format),
                rotary_pos_emb_cos[block],
                rotary_pos_emb_sin[block],
            )
        query, key = rotated.unsqueeze(1).unbind(0)
        value = qkv[:, 2].unsqueeze(0)
        del qkv, rotated

        output = self.attn(
            query=query,
            key=key,
            value=value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        del query, key, value
        output = output.reshape(hidden_states.shape[0], -1)
        output, _ = self.o_proj(output)
        return output


class MuseGlimmerVisionMLP(nn.Module):
    # Split over the cards like the tower's attention; nn.Linear held it whole on each
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        prefix: str = "",
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        self.c_fc = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=True,
            gather_output=False,
            prefix=f"{prefix}.c_fc",
            disable_tp=disable_tp,
        )
        self.c_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=True,
            prefix=f"{prefix}.c_proj",
            disable_tp=disable_tp,
        )

    # GELU in place: a second copy of this layer was 140 MiB
    def forward(
        self, hidden_states: torch.Tensor, norm: nn.Module | None = None
    ) -> torch.Tensor:
        hidden_states, _ = self.c_fc(hidden_states if norm is None else norm(hidden_states))
        hidden_states, _ = self.c_proj(torch._C._nn.gelu_(hidden_states))
        return hidden_states


class MuseGlimmerVisionBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.attn = MuseGlimmerVisionAttention(
            hidden_size,
            num_heads,
            prefix=f"{prefix}.attn",
        )
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.mlp = MuseGlimmerVisionMLP(
            hidden_size,
            intermediate_size,
            prefix=f"{prefix}.mlp",
            disable_tp=self.attn.use_data_parallel,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        flattened = hidden_states.view(batch_size * seq_len, hidden_size)
        # Added in place: the caller's tensor is the encoder's own
        flattened += self.attn(
            flattened,
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
            cu_seqlens,
            max_seqlen,
            sequence_lengths,
            norm=self.ln_1,
        )
        flattened += self.mlp(flattened, norm=self.ln_2)
        return flattened.view(batch_size, seq_len, hidden_size)


class MuseGlimmerVisionEncoder(nn.Module):
    def __init__(self, config: MuseGlimmerConfig, prefix: str = "") -> None:
        super().__init__()
        out_hidden_size = config.out_hidden_size
        config = config.vision_config
        hidden_size = config.hidden_size
        patch_dim = config.patch_temporal * 3 * config.patch_size**2
        self.hidden_size = hidden_size
        self.patch_size = config.patch_size
        self.patch_temporal = config.patch_temporal
        self.merge_size = config.merge_size
        self.pos_emb_height = config.pos_emb_height
        self.pos_emb_width = config.pos_emb_width
        self.head_dim = hidden_size // config.num_attention_heads
        self.layer_types = list(config.layer_types)
        if len(self.layer_types) != config.num_hidden_layers:
            raise ValueError(
                "MuseGlimmer vision layer_types must match num_hidden_layers"
            )
        if self.head_dim % 4:
            raise ValueError("MuseGlimmer vision head dimension must be divisible by 4")

        self.conv1_linear = nn.Linear(patch_dim, hidden_size, bias=False)
        self.positional_embedding_vlm = nn.Parameter(
            torch.zeros(config.pos_emb_height * config.pos_emb_width, hidden_size)
        )
        self.ln_pre = nn.LayerNorm(hidden_size)
        self.transformer = nn.ModuleList(
            [
                MuseGlimmerVisionBlock(
                    hidden_size,
                    config.num_attention_heads,
                    config.intermediate_size,
                    prefix=f"{prefix}.transformer.{layer_idx}",
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        vision_attention = self.transformer[0].attn
        self.tp_size = vision_attention.tp_size
        self.attn_backend = vision_attention.attn.attn_backend
        self.fp8_padded_hidden_size = get_fp8_padded_hidden_size(
            config.num_attention_heads, self.head_dim
        )
        self.ln_post = nn.LayerNorm(hidden_size)

        expected_output = hidden_size * self.merge_size**2
        if out_hidden_size != expected_output:
            raise ValueError(
                f"MuseGlimmer out_hidden_size={out_hidden_size} does not match "
                f"pixel-shuffle output {expected_output}"
            )

    def warm_rotary_kernel(self) -> int:
        """Launch the rotation once per Triton specialization an image can reach, before serving.

        Triton builds a kernel anew when an integer argument stops being a multiple of 16. The start encodes
        128 x 128 patches only; 90 x 180 (an image twice as wide as high) has 16,200, and its kernel was compiled
        and loaded in the middle of the first such request. Grids are even in both directions, so 4 and 16
        patches cover every image."""
        attn = self.transformer[0].attn
        for patches in (4, 16):
            shape = (patches, attn.num_heads, attn.head_dim)
            table = torch.zeros(
                patches, attn.head_dim // 2, dtype=torch.float32, device=self.conv1_linear.weight.device
            )
            x = torch.zeros((2, *shape), dtype=self.conv1_linear.weight.dtype, device=table.device)
            attn.apply_rotary_emb(x, table, table)
        return 2

    def _make_2d_rope(
        self, height: torch.Tensor, width: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial_dim = self.head_dim // 2
        inv_freq = 1.0 / (
            10000.0
            ** (
                torch.arange(
                    0, spatial_dim, 2, dtype=torch.float32, device=height.device
                )
                / spatial_dim
            )
        )
        freq_w = torch.outer(width, inv_freq)
        freq_h = torch.outer(height, inv_freq)
        freqs = torch.cat([freq_w, freq_h], dim=-1)
        return torch.cos(freqs), torch.sin(freqs)

    def _get_pos_emb_layout(
        self, grid_height: int, grid_width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        # Matches the trainer reference, which samples the position grid with
        # `meshgrid(pos_h, pos_w, indexing="xy")`: height and width swap roles.
        grid_height, grid_width = grid_width, grid_height
        h_grid = (np.arange(grid_height, dtype=np.float32) + np.float32(0.5)) * (
            np.float32(self.pos_emb_height / grid_height)
        ) - np.float32(0.5)
        w_grid = (np.arange(grid_width, dtype=np.float32) + np.float32(0.5)) * (
            np.float32(self.pos_emb_width / grid_width)
        ) - np.float32(0.5)
        h_floor = np.floor(h_grid).astype(np.int64)
        w_floor = np.floor(w_grid).astype(np.int64)
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.astype(np.float32)
        w_frac = w_grid - w_floor.astype(np.float32)

        h_floor_valid = (h_floor >= 0) & (h_floor < self.pos_emb_height)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil < self.pos_emb_height)
        w_floor_valid = (w_floor >= 0) & (w_floor < self.pos_emb_width)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil < self.pos_emb_width)
        h_floor = h_floor.clip(0, self.pos_emb_height - 1)
        h_ceil = h_ceil.clip(0, self.pos_emb_height - 1)
        w_floor = w_floor.clip(0, self.pos_emb_width - 1)
        w_ceil = w_ceil.clip(0, self.pos_emb_width - 1)

        h_floor_offset = h_floor * self.pos_emb_width
        h_ceil_offset = h_ceil * self.pos_emb_width
        indices = np.stack(
            [
                (h_floor_offset[:, None] + w_floor[None, :]).reshape(-1),
                (h_floor_offset[:, None] + w_ceil[None, :]).reshape(-1),
                (h_ceil_offset[:, None] + w_floor[None, :]).reshape(-1),
                (h_ceil_offset[:, None] + w_ceil[None, :]).reshape(-1),
            ]
        )
        weights = np.stack(
            [
                (
                    (1 - h_frac)[:, None]
                    * (1 - w_frac)[None, :]
                    * (h_floor_valid[:, None] & w_floor_valid[None, :])
                ).reshape(-1),
                (
                    (1 - h_frac)[:, None]
                    * w_frac[None, :]
                    * (h_floor_valid[:, None] & w_ceil_valid[None, :])
                ).reshape(-1),
                (
                    h_frac[:, None]
                    * (1 - w_frac)[None, :]
                    * (h_ceil_valid[:, None] & w_floor_valid[None, :])
                ).reshape(-1),
                (
                    h_frac[:, None]
                    * w_frac[None, :]
                    * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
                ).reshape(-1),
            ]
        )
        return indices, weights

    def _get_pos_emb(
        self, grid_height: int, grid_width: int, device: torch.device
    ) -> torch.Tensor:
        indices, weights = self._get_pos_emb_layout(grid_height, grid_width)
        # In blocks of patches. At once, the largest image (16,384 patches) needed 384 MiB
        # in FP32 and 192 MiB in BF16 here, more than the rest of the tower. Every patch is computed as before.
        table = self.positional_embedding_vlm
        return torch.cat(
            [
                (table[block] * weight[..., None]).sum(0).to(table.dtype)
                for block, weight in zip(
                    async_tensor_h2d(indices, device=device).split(2048, dim=1),
                    async_tensor_h2d(weights, device=device).split(2048, dim=1),
                )
            ]
        )

    def _get_pixel_shuffle_order(self, grid_height: int, grid_width: int) -> np.ndarray:
        factor = self.merge_size
        order = np.arange(grid_height * grid_width).reshape(
            grid_height // factor, factor, grid_width // factor, factor
        )
        return order.transpose(0, 2, 1, 3).reshape(-1)

    def _pixel_shuffle_downsample(
        self, hidden_states: torch.Tensor, order: torch.Tensor
    ) -> torch.Tensor:
        factor_sq = self.merge_size**2
        return (
            hidden_states[order]
            .view(-1, factor_sq, self.hidden_size)
            .permute(0, 2, 1)
            .contiguous()
            .view(-1, self.hidden_size * factor_sq)
        )

    def _get_sparse_permutation(
        self, grid_height: int, grid_width: int
    ) -> tuple[np.ndarray, list[int]]:
        block_height = self.pos_emb_height
        block_width = self.pos_emb_width
        padded_height = math.ceil(grid_height / block_height) * block_height
        padded_width = math.ceil(grid_width / block_width) * block_width
        indices = np.arange(grid_height * grid_width).reshape(grid_height, grid_width)
        indices = np.pad(
            indices,
            ((0, padded_height - grid_height), (0, padded_width - grid_width)),
            constant_values=-1,
        )
        indices = indices.reshape(
            padded_height // block_height,
            block_height,
            padded_width // block_width,
            block_width,
        )
        indices = indices.transpose(0, 2, 1, 3).reshape(-1)
        valid = (indices != -1).reshape(-1, block_height * block_width)
        return indices[indices != -1], valid.sum(axis=1).tolist()

    def _get_attention_metadata(
        self,
        seq_lens: Sequence[int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        cu_seqlens_np = np.concatenate(
            [
                np.zeros(1, dtype=np.int32),
                np.asarray(seq_lens, dtype=np.int32).cumsum(dtype=np.int32),
            ]
        )
        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            self.attn_backend,
            cu_seqlens_np,
            device,
        )
        max_seqlen = torch.tensor(
            MMEncoderAttention.compute_max_seqlen(
                self.attn_backend,
                cu_seqlens_np,
            ),
            dtype=torch.int32,
        )
        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            self.attn_backend,
            cu_seqlens_np,
            self.hidden_size,
            self.tp_size,
            device,
            fp8_padded_hidden_size=self.fp8_padded_hidden_size,
        )
        return cu_seqlens, max_seqlen, sequence_lengths

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        device = self.conv1_linear.weight.device
        dtype = self.conv1_linear.weight.dtype
        has_sparse_layers = any(
            layer_type != "full_attention" for layer_type in self.layer_types
        )

        # Each temporal group of an image or video is encoded independently
        grids = [
            (grid_height, grid_width)
            for num_groups, grid_height, grid_width in grid_thw.tolist()
            for _ in range(num_groups)
        ]
        global_seq_lens = [
            grid_height * grid_width for grid_height, grid_width in grids
        ]
        layouts: dict[
            tuple[int, int],
            tuple[
                np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, list[int]] | None
            ],
        ] = {}
        heights: list[np.ndarray] = []
        widths: list[np.ndarray] = []
        shuffle_orders: list[np.ndarray] = []
        window_orders: list[np.ndarray] = []
        sparse_seq_lens: list[int] = []
        offset = 0
        for grid in grids:
            grid_height, grid_width = grid
            if grid_height % self.merge_size or grid_width % self.merge_size:
                raise ValueError(
                    "MuseGlimmer vision grid must be divisible by the merge size"
                )
            if grid not in layouts:
                rows, cols = np.divmod(np.arange(grid_height * grid_width), grid_width)
                layouts[grid] = (
                    rows + 1,
                    cols + 1,
                    self._get_pixel_shuffle_order(grid_height, grid_width),
                    self._get_sparse_permutation(grid_height, grid_width)
                    if has_sparse_layers
                    else None,
                )
            height, width, shuffle_order, sparse_layout = layouts[grid]
            heights.append(height)
            widths.append(width)
            shuffle_orders.append(offset + shuffle_order)
            if sparse_layout is not None:
                window_order, seq_lens = sparse_layout
                window_orders.append(offset + window_order)
                sparse_seq_lens.extend(seq_lens)
            offset += grid_height * grid_width

        pixel_values = pixel_values.to(device=device, dtype=dtype)
        # Per group: one matmul over the whole call is not bit-identical on all GPUs.
        hidden_states = torch.cat(
            [
                self.conv1_linear(patches)
                for patches in pixel_values.split(global_seq_lens)
            ]
        )
        # Added in place and freed; it was held through all 50 layers
        for grid in layouts:
            pos_emb = self._get_pos_emb(*grid, device).to(dtype)
            for other, part in zip(grids, hidden_states.split(global_seq_lens)):
                if other == grid:
                    part += pos_emb
        del pos_emb, part  # the view would keep the patches of the whole call alive
        hidden_states = self.ln_pre(hidden_states)
        rotary_pos_emb_cos, rotary_pos_emb_sin = self._make_2d_rope(
            async_tensor_h2d(np.concatenate(heights).astype(np.float32), device=device),
            async_tensor_h2d(np.concatenate(widths).astype(np.float32), device=device),
        )

        inverse = None
        if has_sparse_layers:
            window_order = np.concatenate(window_orders)
            permutation = async_tensor_h2d(window_order, device=device)
            inverse_order = np.empty_like(window_order)
            inverse_order[window_order] = np.arange(len(window_order))
            inverse = async_tensor_h2d(inverse_order, device=device)
            hidden_states = hidden_states[permutation]
            rotary_pos_emb_cos = rotary_pos_emb_cos[permutation]
            rotary_pos_emb_sin = rotary_pos_emb_sin[permutation]

        hidden_states = hidden_states.unsqueeze(0)
        global_attention_metadata = self._get_attention_metadata(
            global_seq_lens,
            device,
        )
        sparse_attention_metadata = (
            self._get_attention_metadata(sparse_seq_lens, device)
            if sparse_seq_lens
            else None
        )
        for layer_type, block in zip(self.layer_types, self.transformer):
            attention_metadata = (
                global_attention_metadata
                if layer_type == "full_attention"
                else sparse_attention_metadata
            )
            if attention_metadata is None:
                raise ValueError("MuseGlimmer sparse attention metadata is missing")
            hidden_states = block(
                hidden_states,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                *attention_metadata,
            )

        hidden_states = hidden_states.squeeze(0)
        if inverse is not None:
            hidden_states = hidden_states[inverse]
        hidden_states = self.ln_post(hidden_states)
        return self._pixel_shuffle_downsample(
            hidden_states,
            async_tensor_h2d(np.concatenate(shuffle_orders), device=device),
        )


class MuseGlimmerVisionAdapter(nn.Module):
    def __init__(self, config: MuseGlimmerConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(
            config.out_hidden_size, config.projector_hidden_size, bias=False
        )
        self.c_proj = nn.Linear(
            config.projector_hidden_size, config.projector_hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.c_proj(F.gelu(self.c_fc(hidden_states))))


class MuseGlimmerMLP(nn.Module):
    _fuse_silu_rot: bool = False

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        dense_rotation: DenseRotation | None = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_activation != "silu":
            raise ValueError(
                f"MuseGlimmer uses `silu` as the hidden activation; "
                f"got `{hidden_activation}`."
            )
        self.act_fn = SiluAndMul()
        # Opt-in dense R3 Hadamard rotation;
        # inert (zero overhead) when checkpoint carries no merlin_dense_rotation.
        self.dense_rotation = dense_rotation
        # Lever 6: fused SiluAndMul + post-FWHT
        import vllm.envs as envs

        self._fuse_silu_rot = bool(envs.MERLIN_MUSE_FUSE_SILU_ROT) and (
            dense_rotation is not None and bool(dense_rotation.post_block)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Opt-in pre/post dense R3 FWHT
        rot = self.dense_rotation
        if rot is not None and rot.pre_block:
            x = dense_rotate(x, rot.pre_block)
        gate_up, _ = self.gate_up_proj(x)
        if self._fuse_silu_rot and rot is not None and rot.post_block:
            # Lever 6 fused SiLU+mul+FWHT
            x = silu_and_mul_rotate(gate_up, rot.post_block)
        else:
            x = self.act_fn(gate_up)
            # post-SiLU dense R3 FWHT
            if rot is not None and rot.post_block:
                x = dense_rotate(x, rot.post_block)
        x, _ = self.down_proj(x)
        return x


# Fused QKV + attention output-gate GEMM
class MuseGlimmerQKVGateParallelLinear(QKVParallelLinear):
    """Fused column-parallel projection stacking ``[q, k, v, output_gate]``.

    Avoids reading identical ``hidden_states`` twice per layer (52 extra GEMM
    launches and activation reads/step) while loading standard HF
    ``q_proj``/``k_proj``/``v_proj``/``output_gate_proj`` (or legacy
    ``self_attn.gate_proj``) weights transparently. ``q`` and ``g`` shard by
    ``tp_rank``; ``k`` and ``v`` replicate across ``num_kv_head_replicas`` when
    ``tp_size > total_num_kv_heads``.
    """

    shard_ids: tuple[str, ...] = ("q", "k", "v", "g")

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        return_bias: bool = True,
        disable_tp: bool = False,
        v_head_size: int | None = None,
    ) -> None:
        # Mirror QKVParallelLinear.__init__ with a fourth output slice for gate.
        self.hidden_size = hidden_size
        self.head_size = head_size
        self.v_head_size = v_head_size if v_head_size is not None else head_size
        self.total_num_heads = total_num_heads
        if total_num_kv_heads is None:
            total_num_kv_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        tp_size = get_tensor_model_parallel_world_size() if not disable_tp else 1
        self.num_heads = divide(self.total_num_heads, tp_size)
        if tp_size >= self.total_num_kv_heads:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
        else:
            self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        self.output_sizes = [
            self.num_heads * self.head_size * tp_size,  # q_proj
            self.num_kv_heads * self.head_size * tp_size,  # k_proj
            self.num_kv_heads * self.v_head_size * tp_size,  # v_proj
            self.num_heads * self.head_size * tp_size,  # output_gate_proj
        ]
        StackedColumnParallelLinear.__init__(
            self,
            input_size=self.hidden_size,
            output_size=sum(self.output_sizes),
            bias=bias,
            gather_output=False,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=return_bias,
            disable_tp=disable_tp,
        )

    def _get_shard_offset_mapping(self, loaded_shard_id: str) -> int | None:
        q_size = self.num_heads * self.head_size
        k_size = self.num_kv_heads * self.head_size
        v_size = self.num_kv_heads * self.v_head_size
        return {
            "q": 0,
            "k": q_size,
            "v": q_size + k_size,
            "g": q_size + k_size + v_size,
            "total": 2 * q_size + k_size + v_size,
        }.get(loaded_shard_id)

    def _get_shard_size_mapping(self, loaded_shard_id: str) -> int | None:
        q_size = self.num_heads * self.head_size
        return {
            "q": q_size,
            "k": self.num_kv_heads * self.head_size,
            "v": self.num_kv_heads * self.v_head_size,
            "g": q_size,
        }.get(loaded_shard_id)

    def _fused_shard_offsets(self) -> list[tuple[str, int, int]]:
        q_total = self.total_num_heads * self.head_size
        k_total = self.total_num_kv_heads * self.head_size
        v_total = self.total_num_kv_heads * self.v_head_size
        return [
            ("q", 0, q_total),
            ("k", q_total, k_total),
            ("v", q_total + k_total, v_total),
            ("g", q_total + k_total + v_total, q_total),
        ]

    def _load_fused_module_from_checkpoint(
        self, param: BasevLLMParameter, loaded_weight: torch.Tensor
    ) -> None:
        for shard_id, shard_offset, shard_size in self._fused_shard_offsets():
            if isinstance(param, BlockQuantScaleParameter):
                weight_block_size = getattr(self, "weight_block_size", None)
                shard_size, shard_offset = adjust_block_scale_shard(
                    weight_block_size, shard_size, shard_offset
                )
            elif (
                isinstance(param, (PackedColumnParameter, PackedvLLMParameter))
                and param.packed_dim == param.output_dim
            ):
                shard_size, shard_offset = param.adjust_shard_indexes_for_packing(
                    shard_size=shard_size, shard_offset=shard_offset
                )
            loaded_weight_shard = loaded_weight.narrow(
                param.output_dim, shard_offset, shard_size
            )
            self.weight_loader_v2(param, loaded_weight_shard, shard_id)

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ) -> None:
        # QKVG is BF16 or INT4 / INT8 with group
        # scales; refuse a PerTensorScaleParameter instead of silently broadcasting it.
        if isinstance(param, PerTensorScaleParameter):
            raise ValueError(
                "MuseGlimmerQKVGateParallelLinear takes BF16 or group-scaled weights "
                "and refuses quantized PerTensorScaleParameter"
            )
        if loaded_shard_id is None:
            if type(param) in (RowvLLMParameter, BasevLLMParameter):
                param.load_qkv_weight(loaded_weight=loaded_weight)
                return
            self._load_fused_module_from_checkpoint(param, loaded_weight)
            return
        if loaded_shard_id != "g":
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
            return
        self.validate_shard_id(loaded_shard_id, param)
        shard_offset = self._get_shard_offset_mapping("g")
        shard_size = self._get_shard_size_mapping("g")
        assert shard_offset is not None and shard_size is not None
        if isinstance(param, BlockQuantScaleParameter):
            weight_block_size = getattr(self, "weight_block_size", None)
            shard_size, shard_offset = adjust_block_scale_shard(
                weight_block_size, shard_size, shard_offset
            )
        # Gate shards identically to Q (indexed directly by tp_rank).
        param.load_qkv_weight(
            loaded_weight=loaded_weight,
            num_heads=1,
            shard_id="q",
            shard_offset=shard_offset,
            shard_size=shard_size,
        )

    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ) -> None:
        self.validate_shard_id(loaded_shard_id, param)
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        needs_scalar_to_array = getattr(param, "needs_scalar_to_array", False)

        if loaded_shard_id is None:
            if output_dim is None:
                if needs_scalar_to_array:
                    if loaded_weight.ndim != 0:
                        assert loaded_weight.shape[0] == 1
                        loaded_weight = loaded_weight[0]
                    param_data = param_data[0]
                assert param_data.shape == loaded_weight.shape
                copy_weight_(param_data, loaded_weight)
                return
            packed_dim = getattr(param, "packed_dim", None)
            for shard_id, shard_offset, shard_size in self._fused_shard_offsets():
                if isinstance(param, BlockQuantScaleParameter):
                    weight_block_size = getattr(self, "weight_block_size", None)
                    shard_size, shard_offset = adjust_block_scale_shard(
                        weight_block_size, shard_size, shard_offset
                    )
                if packed_dim == output_dim:
                    shard_size = round(shard_size // param.packed_factor)
                    shard_offset = round(shard_offset // param.packed_factor)
                    shard_size, shard_offset = adjust_marlin_shard(
                        param, shard_size, shard_offset
                    )
                loaded_weight_shard = loaded_weight.narrow(
                    output_dim, shard_offset, shard_size
                )
                self.weight_loader(param, loaded_weight_shard, shard_id)
            return

        if loaded_shard_id != "g":
            super().weight_loader(param, loaded_weight, loaded_shard_id)
            return

        if output_dim is not None:
            shard_offset = self._get_shard_offset_mapping("g")
            shard_size = self._get_shard_size_mapping("g")
            assert shard_offset is not None and shard_size is not None
            if isinstance(param, BlockQuantScaleParameter):
                weight_block_size = getattr(self, "weight_block_size", None)
                shard_size, shard_offset = adjust_block_scale_shard(
                    weight_block_size, shard_size, shard_offset
                )
            packed_dim = getattr(param, "packed_dim", None)
            if packed_dim == output_dim:
                shard_size = round(shard_size // param.packed_factor)
                shard_offset = round(shard_offset // param.packed_factor)
                shard_size, shard_offset = adjust_marlin_shard(
                    param, shard_size, shard_offset
                )
            is_sharded_weight = getattr(param, "is_sharded_weight", False)
            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            if not is_sharded_weight:
                loaded_weight = loaded_weight.narrow(
                    output_dim, self.tp_rank * shard_size, shard_size
                )
        elif needs_scalar_to_array:
            if loaded_weight.ndim != 0:
                assert loaded_weight.shape[0] == 1
                loaded_weight = loaded_weight[0]
            param_data = param_data[3]
        assert param_data.shape == loaded_weight.shape
        copy_weight_(param_data, loaded_weight)


class MuseGlimmerAttention(nn.Module):
    _fuse_qk_rope: bool = False
    _store_kv: bool = False

    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        rotation: AttnHeadRotation | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = extract_layer_index(prefix)

        tp_size = get_tensor_model_parallel_world_size()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # MuseGlimmer overrides Gemma2's query_pre_attn_scalar scaling with the
        # standard 1/sqrt(head_dim). The query is *additionally* pre-scaled by
        # scale_query_by after QK-norm (see forward).
        self.scaling = self.head_dim**-0.5

        # iRoPE: layers with a zero RoPE theta are NoPE
        self.use_rope = bool(config.layer_rope_theta[self.layer_idx])

        # Weightless, computed in fp32, applied per head over head_dim.
        self.qk_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)
        self.scale_query_by = config.qk_scale_factor

        # Fused [q, k, v, output_gate] GEMM
        self.qkvg_proj = MuseGlimmerQKVGateParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkvg_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # output_gate_proj fused into qkvg_proj

        # BF16, or INT4 / INT8 g128 when the
        # checkpoint's config says so; Hadamard blocks of the two inputs, 0 = none.
        self.merlin_formats = {
            "qkvg_proj": weight_format(self.qkvg_proj, f"{prefix}.qkvg_proj"),
            "o_proj": weight_format(self.o_proj, f"{prefix}.o_proj"),
        }
        set_activations(
            {f"{prefix}.qkvg_proj": self.qkvg_proj, f"{prefix}.o_proj": self.o_proj},
            "attention",
        )
        # Rotated inputs, 0 = none
        formats = self.merlin_formats
        self.rotate_in = rotation_block(rotation, "qkvg", formats["qkvg_proj"])
        self.rotate_out = rotation_block(rotation, "o_proj", formats["o_proj"])

        # Opt-in on-the-fly RoPE
        if not self.use_rope:
            self.rotary_emb = None
        elif muse_rope_on_the_fly_enabled():
            self.rotary_emb = get_muse_rope(
                self.head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=config.rope_parameters,
                is_neox_style=True,
                layer_rope_theta=config.layer_rope_theta[self.layer_idx],
            )
        else:
            self.rotary_emb = get_rope(
                self.head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=config.rope_parameters,
                # HF converter permutes q/k to NEOX (half-split)
                # layout via _permute_for_rope
                is_neox_style=True,
            )

        is_sliding = config.layer_types[self.layer_idx] == "sliding_attention"
        sliding_window = config.sliding_window if is_sliding else None
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            logits_soft_cap=None,  # MuseGlimmer sets attn_logit_softcapping = None
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )
        # QK-norm, RoPE and KV store in one kernel
        self._fuse_qk_rope = muse_qk_rope_fuse.takes(self)
        self._store_kv = self._fuse_qk_rope and muse_qk_rope_fuse.stores(self)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        cos_sin: torch.Tensor | None = None,  # muse_rope_once
    ) -> torch.Tensor:
        # Split (qkv, gate) first so
        # q, k, v = qkv.split(...) stays compatible with MuseGlimmerQkRopeCacheFusionPass.
        if self.rotate_in:
            hidden_states = dense_rotate(hidden_states, self.rotate_in)
        qkvg, _ = self.qkvg_proj(hidden_states)
        if self._fuse_qk_rope:
            output, _ = self.o_proj(self.attend_from_qkvg(positions, qkvg, cos_sin))
            return output
        qkv, gate = qkvg.split(
            [self.q_size + 2 * self.kv_size, self.q_size], dim=-1
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # QK-norm over head_dim, fp32, applied BEFORE RoPE; then pre-scale q.
        q = q.reshape(-1, self.head_dim)
        q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by
        k = k.reshape(-1, self.head_dim)
        k = self.qk_norm(k).reshape(-1, self.kv_size)
        q = q.to(v.dtype)
        k = k.to(v.dtype)

        if self.rotary_emb is not None and cos_sin is not None:
            q, k = muse_rope_once.rotate(cos_sin, q, k, self.head_dim, True)
        elif self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)

        # Fused sigmoid(gate) * attn_output
        attn_output = sigmoid_mul(gate, attn_output)
        if self.rotate_out:
            attn_output = dense_rotate(attn_output, self.rotate_out)

        output, _ = self.o_proj(attn_output)
        return output

    # Row-wise QKVg projection for prefill overlap
    def project_qkvg(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.rotate_in:
            hidden_states = dense_rotate(hidden_states, self.rotate_in)
        qkvg, _ = self.qkvg_proj(hidden_states)
        return qkvg

    # Undivided attention from assembled QKVg
    def attend_from_qkvg(
        self,
        positions: torch.Tensor,
        qkvg: torch.Tensor,
        cos_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, gate = qkvg.split(
            [self.q_size + 2 * self.kv_size, self.q_size], dim=-1
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self._store_kv:
            attn_output = muse_qk_rope_fuse.attend(self, positions, qkvg, v, cos_sin)
        elif self._fuse_qk_rope:
            q, k = muse_qk_rope_fuse.fused_qk(self, positions, qkvg, cos_sin)
            attn_output = self.attn(q, k, v)
        else:
            q = q.reshape(-1, self.head_dim)
            q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by
            k = k.reshape(-1, self.head_dim)
            k = self.qk_norm(k).reshape(-1, self.kv_size)
            q = q.to(v.dtype)
            k = k.to(v.dtype)

            if self.rotary_emb is not None and cos_sin is not None:
                q, k = muse_rope_once.rotate(cos_sin, q, k, self.head_dim, True)
            elif self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)

            attn_output = self.attn(q, k, v)
        attn_output = sigmoid_mul(gate, attn_output)
        if self.rotate_out:
            attn_output = dense_rotate(attn_output, self.rotate_out)
        return attn_output


class MuseGlimmerDecoderLayer(nn.Module):
    _fuse_block_end: bool = False

    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        dense_rotation: DenseRotation | None = None,
        attn_rotation: AttnHeadRotation | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = MuseGlimmerAttention(
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            rotation=attn_rotation,
        )
        # Checked for this card's shard
        layer_dense_rotation = None
        if dense_rotation is not None:
            tp_size = get_tensor_model_parallel_world_size()
            layer_dense_rotation = resolve_dense_rotation(
                dense_rotation,
                layer_name=f"{prefix}.mlp",
                hidden_size=config.hidden_size,
                intermediate_local=divide(config.intermediate_size, tp_size),
                tp_size=tp_size,
            )
        self.mlp = MuseGlimmerMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_activation=config.hidden_activation,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            dense_rotation=layer_dense_rotation,
        )
        # 16-bit or INT8 activations
        set_activations(
            {
                f"{prefix}.mlp.gate_up_proj": self.mlp.gate_up_proj,
                f"{prefix}.mlp.down_proj": self.mlp.down_proj,
            },
            "MLP",
        )
        # Sandwich norms with baked +1 offset. Pre-norms use rms_norm_eps; the
        # post-norms use the (typically smaller) post_norm_eps.
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.post_norm_eps
        )
        self.pre_feedforward_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.post_norm_eps
        )
        # Lever 6: fused block-end norms
        import vllm.envs as envs

        self._fuse_block_end = bool(envs.MERLIN_MUSE_FUSE_BLOCK_END)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        cos_sin: torch.Tensor | None = None,
        pre_normed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Gemma2-style sandwich, replicated explicitly (matches HF MuseGlimmer).
        residual = hidden_states
        attn_in = (
            pre_normed
            if pre_normed is not None
            else self.input_layernorm(hidden_states)
        )
        attn_out = self.self_attn(
            positions=positions, hidden_states=attn_in, cos_sin=cos_sin
        )
        if self._fuse_block_end:
            mlp_in, residual = fused_gemma_block_end(
                attn_out,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                self.pre_feedforward_layernorm.weight,
                self.pre_feedforward_layernorm.variance_epsilon,
            )
        else:
            hidden_states = self.post_attention_layernorm(attn_out)
            residual = residual + hidden_states
            mlp_in = self.pre_feedforward_layernorm(residual)
        mlp_out = self.mlp(mlp_in)
        hidden_states = self.post_feedforward_layernorm(mlp_out)
        hidden_states = residual + hidden_states
        return hidden_states, residual

    # Fuse MLP block end with next layer input norm
    def forward_fused_end(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        cos_sin: torch.Tensor | None,
        pre_normed: torch.Tensor | None,
        next_input_layernorm: GemmaRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = hidden_states
        attn_in = (
            pre_normed
            if pre_normed is not None
            else self.input_layernorm(hidden_states)
        )
        attn_out = self.self_attn(
            positions=positions, hidden_states=attn_in, cos_sin=cos_sin
        )
        mlp_in, residual = fused_gemma_block_end(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm.variance_epsilon,
        )
        mlp_out = self.mlp(mlp_in)
        next_normed, hidden_states = fused_gemma_block_end(
            mlp_out,
            residual,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.variance_epsilon,
            next_input_layernorm.weight,
            next_input_layernorm.variance_epsilon,
        )
        return hidden_states, residual, next_normed


@support_torch_compile
class MuseGlimmerModel(nn.Module, EagleModelMixin):
    # Transport DFlash/EAGLE3 aux hidden
    # state taps across PP stages via IntermediateTensors.
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = _text_config(vllm_config.model_config.hf_config)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        # Validate opt-in dense R3 rotation
        # eagerly at model build so malformed records fail closed.
        raw_dense_rot = dense_rotation_record_of_hf_config(
            vllm_config.model_config.hf_config
        )
        self.dense_rotation = (
            DenseRotation.from_config(raw_dense_rot)
            if raw_dense_rot is not None
            else None
        )
        # Input rotation of attention and head
        self.attn_rotation = AttnHeadRotation.of_hf_config(
            vllm_config.model_config.hf_config
        )
        if self.attn_rotation is not None:
            self.attn_rotation.validate(
                config.num_hidden_layers,
                config.hidden_size,
                config.num_attention_heads * config.head_dim,
                get_tensor_model_parallel_world_size(),
            )
        # Each table only on the pipeline stage that reads it. A target table on the
        # last stage would also keep the DFlash loader from loading the drafter's copy, and vLLM shares none across stages.
        self.embed_tokens: VocabParallelEmbedding | PPMissingLayer
        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = PPMissingLayer()
        # MuseGlimmer normalizes token embeddings with a weightless RMSNorm instead of
        # Gemma's sqrt(hidden_size) multiplier.
        self.embed_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MuseGlimmerDecoderLayer(
                # Wire dense_rotation into MLP
                config,
                cache_config,
                quant_config,
                prefix=prefix,
                dense_rotation=self.dense_rotation,
                attn_rotation=self.attn_rotation,
            ),
            prefix=f"{prefix}.layers",
        )
        # Alias byte-identical inv_freq
        # buffers across OnTheFlyRotaryEmbedding layers (no-op when off).
        self._has_otf_rope = any(
            isinstance(
                getattr(getattr(layer, "self_attn", None), "rotary_emb", None),
                OnTheFlyRotaryEmbedding,
            )
            for layer in self.layers
        )
        if self._has_otf_rope:
            share_hy4_rope_inv_freq(self)
        # One rotary lookup per pass, off by
        # default: the first layer here that rotates (all share one table)
        self.rope_layer: int | None = None
        if muse_rope_once.switched_on() or self._has_otf_rope:
            self.rope_layer = next(
                (
                    i
                    for i in range(self.start_layer, self.end_layer)
                    if config.layer_rope_theta[i]
                ),
                None,
            )
        # Says in the log what the fused kernel covers
        muse_qk_rope_fuse.report(config, self.start_layer, self.end_layer)
        # Lever 6: opt-in fused SiLU+FWHT and block-end norms
        import vllm.envs as envs

        self._fuse_silu_rot: bool = bool(envs.MERLIN_MUSE_FUSE_SILU_ROT)
        self._fuse_block_end: bool = bool(envs.MERLIN_MUSE_FUSE_BLOCK_END)
        local_layers = [
            layer
            for layer in self.layers
            if isinstance(layer, MuseGlimmerDecoderLayer)
        ]
        if self._fuse_silu_rot:
            fused_mlp = [lyr for lyr in local_layers if lyr.mlp._fuse_silu_rot]
            if fused_mlp:
                from vllm.merlin import moe_rotation

                rot_backend = moe_rotation._backend_setting()
                if rot_backend not in ("auto", "fp32"):
                    raise ValueError(
                        f"MERLIN_MUSE_FUSE_SILU_ROT=1 requires MERLIN_MOE_ROT_BACKEND "
                        f"in ('auto', 'fp32'), got {rot_backend!r}"
                    )
                blocks = sorted(
                    {
                        lyr.mlp.dense_rotation.post_block
                        for lyr in fused_mlp
                        if lyr.mlp.dense_rotation is not None
                    }
                )
                logger.info_once(
                    "MERLIN_MUSE_FUSE_SILU_ROT=1 active: %d Muse decoder MLP layers "
                    "fuse SiluAndMul + FP32 FWHT (post_block=%s)",
                    len(fused_mlp),
                    str(blocks),  # log-once arguments must be hashable
                )
            else:
                logger.info_once(
                    "MERLIN_MUSE_FUSE_SILU_ROT=1 inactive: no Muse decoder MLP layer "
                    "on this stage has post-SiLU rotation"
                )
        if self._fuse_block_end:
            if config.hidden_size > MAX_FUSED_BLOCK_END_COLS:
                raise ValueError(
                    f"MERLIN_MUSE_FUSE_BLOCK_END=1 requires hidden_size <= "
                    f"{MAX_FUSED_BLOCK_END_COLS}, got {config.hidden_size}"
                )
            logger.info_once(
                "MERLIN_MUSE_FUSE_BLOCK_END=1 active: %d Muse decoder layers fuse "
                "block-end norms (%d attn + %d mlp transitions)",
                len(local_layers),
                len(local_layers),
                max(len(local_layers) - 1, 0),
            )
        # Final norm: weight-as-scale, no offset.
        self.norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=torch.float32
        )
        # MuseGlimmerDecoderLayer overwrites
        # residual = hidden_states on entry (explicit Gemma2 sandwich residual),
        # so residual is dead across PP stages; send only hidden_states (+ aux taps).
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)  # residual is set below
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
        residual = None  # overwritten by first layer
        cos_sin = None
        # Scope per-step RoPE cos/sin reuse
        rope_scope = (
            rope_forward_scope(positions)
            if getattr(self, "_has_otf_rope", False)
            else nullcontext()
        )
        with rope_scope:
            if self.rope_layer is not None:
                rope = self.layers[self.rope_layer].self_attn.rotary_emb
                cos_sin = muse_rope_once.lookup(rope, positions, hidden_states)
            aux_hidden_states = self._maybe_add_hidden_state(
                [], self.start_layer, hidden_states, None
            )
            normed_in: torch.Tensor | None = None
            for layer_idx, layer in enumerate(
                islice(self.layers, self.start_layer, self.end_layer),
                start=self.start_layer,
            ):
                if (
                    getattr(self, "_fuse_block_end", False)
                    and layer_idx + 1 < self.end_layer
                    and isinstance(self.layers[layer_idx + 1], MuseGlimmerDecoderLayer)
                ):
                    hidden_states, residual, normed_in = layer.forward_fused_end(
                        positions,
                        hidden_states,
                        residual,
                        cos_sin,
                        normed_in,
                        self.layers[layer_idx + 1].input_layernorm,
                    )
                else:
                    hidden_states, residual = layer(
                        positions, hidden_states, residual, cos_sin, normed_in
                    )
                    normed_in = None
                self._maybe_add_hidden_state(
                    aux_hidden_states, layer_idx + 1, hidden_states, None
                )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                # Relay hidden_states and DFlash aux taps only
                {
                    "hidden_states": hidden_states,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )
        hidden_states = self.norm(hidden_states)
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states


@MULTIMODAL_REGISTRY.register_processor(
    MuseGlimmerMultiModalProcessor,
    info=MuseGlimmerProcessingInfo,
    dummy_inputs=MuseGlimmerDummyInputsBuilder,
)
class MuseGlimmerForCausalLM(
    nn.Module, SupportsLoRA, SupportsMultiModal, SupportsPP, SupportsEagle3
):
    # Weight-name normalization. Two checkpoint conventions are supported:
    #
    #   * HF MuseGlimmer export (``convert_muse_glimmer_weights_to_hf.py``): the
    #     multimodal ``MuseGlimmerConfig`` prefixes the language model with
    #     ``model.language_model.``; the per-layer sandwich norms are already
    #     named ``input_layernorm`` / ``post_attention_layernorm`` /
    #     ``pre_feedforward_layernorm`` / ``post_feedforward_layernorm``.
    #
    #   * Legacy HF export (an earlier checkpoint convention): uses ``model.``
    #     and a different sandwich-norm naming where ``post_attn_norm`` is the
    #     true post-attention norm and ``post_attention_layernorm`` is actually
    #     the pre-feedforward norm. We remap those to MuseGlimmer's names.
    #
    # CONVENTION DISAMBIGUATION (critical): the two checkpoint families use
    # DIFFERENT sandwich-norm names, and they must not be conflated:
    #
    #   * Canonical MuseGlimmer export (current
    #     ``convert_muse_glimmer_weights_to_hf.py`` — what partners ship):
    #     keys are ``model.language_model.layers.N.*`` and
    #     the norms are ALREADY named ``input_layernorm`` /
    #     ``post_attention_layernorm`` / ``pre_feedforward_layernorm`` /
    #     ``post_feedforward_layernorm``. No norm rename needed — pass through.
    #
    #   * Legacy HF export (an earlier checkpoint convention): keys are
    #     ``model.layers.N.*`` and the sandwich norms are
    #     named ``input_layernorm`` / ``post_attention_layernorm`` (this one is
    #     actually the PRE-feedforward norm) / ``post_attn_norm`` (the true
    #     post-attention norm) / ``post_ffn_norm``. These must be remapped.
    #
    # The unambiguous discriminator is the PREFIX: legacy keys start with
    # ``model.layers.`` while canonical keys start with
    # ``model.language_model.layers.``. ``orig_to_new_regex`` runs BEFORE the
    # prefix strip (see WeightsMapper._map_name_with_shard), so we anchor the
    # legacy renames on ``^model\.layers\.`` — they fire ONLY on legacy keys and
    # leave canonical/partner checkpoints untouched. Rule order within the regex
    # dict matters: the ``post_attention_layernorm`` -> ``pre_feedforward_...``
    # rule must precede the ``post_attn_norm`` -> ``post_attention_layernorm``
    # rule so the latter's output is not re-captured by the former (regex rules
    # apply as a single forward pass).
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            "model.vision_tower.patch_embedder.position_embedding_table.weight": (
                "model.vision_tower.positional_embedding_vlm"
            ),
            "model.vision_tower.layers.": "model.vision_tower.transformer.",
            ".norm1.": ".ln_1.",
            ".norm2.": ".ln_2.",
            ".attn.proj.": ".attn.o_proj.",
            ".mlp.fc1.": ".mlp.c_fc.",
            ".mlp.fc2.": ".mlp.c_proj.",
            ".self_attn.gate_proj": ".self_attn.output_gate_proj",
        },
        orig_to_new_prefix={
            "model.rotary_emb.": None,
            "model.language_model.": "model.",
            "language_model.": "model.",
            "model.vision_tower.patch_embedder.patch_embedding.": (
                "model.vision_tower.conv1_linear."
            ),
            "model.vision_tower.": "vision_encoder.",
            "vision_tower.": "vision_encoder.",
            "model.vision_encoder.": "vision_encoder.",
            "model.vision_adapter.fc1.": "model.vision_adapter.c_fc.",
            "model.vision_adapter.fc2.": "model.vision_adapter.c_proj.",
            "model.vision_adapter.": "vision_adapter.",
            "model.vision_projection.": "vision_projection.",
            "model.perception_emb_norm.": "perception_emb_norm.",
        },
        orig_to_new_stacked={
            # Fuse decoder self_attn q/k/v/output_gate
            # into qkvg_proj; keep vision_encoder.*.attn q/k/v on qkv_proj.
            ".self_attn.q_proj": (".self_attn.qkvg_proj", "q"),
            ".self_attn.k_proj": (".self_attn.qkvg_proj", "k"),
            ".self_attn.v_proj": (".self_attn.qkvg_proj", "v"),
            ".self_attn.output_gate_proj": (".self_attn.qkvg_proj", "g"),
            ".attn.q_proj": (".attn.qkv_proj", "q"),
            ".attn.k_proj": (".attn.qkv_proj", "k"),
            ".attn.v_proj": (".attn.qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    packed_modules_mapping = {
        "qkvg_proj": ["q_proj", "k_proj", "v_proj", "output_gate_proj"],
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_TOKEN
        if modality.startswith("video"):
            return VIDEO_TOKEN
        raise ValueError(f"Unsupported MuseGlimmer modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        text_config = _text_config(config)
        quant_config = vllm_config.quant_config
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.has_vision = _muse_glimmer_has_vision(config)

        with self._mark_language_model(vllm_config):
            self.model = MuseGlimmerModel(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "model"),
            )
        # TP2 copy-engine prefill overlap (off by default)
        from vllm.merlin.muse_prefill_overlap import maybe_create_prefill_overlap

        self._prefill_overlap = maybe_create_prefill_overlap(vllm_config, self.model)

        self.vision_encoder: MuseGlimmerVisionEncoder | None
        self.vision_adapter: MuseGlimmerVisionAdapter | None
        self.perception_emb_norm: RMSNorm | None
        if self.has_vision:
            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.vision_encoder = MuseGlimmerVisionEncoder(
                    config,
                    prefix=maybe_prefix(prefix, "vision_encoder"),
                )
                self.vision_adapter = MuseGlimmerVisionAdapter(config)
                self.vision_projection = nn.Linear(
                    config.projector_hidden_size,
                    text_config.hidden_size,
                    bias=False,
                )
                self.perception_emb_norm = RMSNorm(
                    text_config.hidden_size,
                    eps=text_config.rms_norm_eps,
                    has_weight=False,
                )
        else:
            self.vision_encoder = None
            self.vision_adapter = None
            self.vision_projection = None
            self.perception_emb_norm = None

        # 2.5 GiB in BF16, read by the last pipeline stage only
        self.lm_head: ParallelLMHead | PPMissingLayer
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                text_config.vocab_size,
                text_config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            # Format, activations, input rotation
            prepare_head(
                self.lm_head,
                quant_config,
                maybe_prefix(prefix, "lm_head"),
                self.model.attn_rotation,
            )
        else:
            self.lm_head = PPMissingLayer()
        self.output_multiplier = text_config.output_multiplier
        self.final_logit_softcapping = text_config.final_logit_softcapping
        self.logits_processor = LogitsProcessor(text_config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.configure_mm_token_handling(
            text_config.vocab_size,
            [
                getattr(config, "image_token_id", 200092),
                getattr(config, "video_token_id", 200091),
            ],
        )

    def process_weights_after_loading(self) -> None:
        """Runs after every layer's own: logs what this card's matmuls really run."""
        layers = {
            i: x
            for i, x in enumerate(self.model.layers)
            if isinstance(x, MuseGlimmerDecoderLayer)
        }
        report(
            {
                "MLP": {
                    f"layers.{i}.mlp.{n}": getattr(x.mlp, n)
                    for i, x in layers.items()
                    for n in ("gate_up_proj", "down_proj")
                },
                "attention": {
                    f"layers.{i}.self_attn.{n}": getattr(x.self_attn, n)
                    for i, x in layers.items()
                    for n in ("qkvg_proj", "o_proj")
                },
                "output head": (
                    {"lm_head": self.lm_head}
                    if isinstance(self.lm_head, ParallelLMHead)
                    else {}
                ),
            },
            {
                f"layers.{i}.{n}": block
                for i, x in layers.items()
                for n, block in (
                    ("mlp.gate_up_proj", getattr(x.mlp.dense_rotation, "pre_block", 0)),
                    ("mlp.down_proj", getattr(x.mlp.dense_rotation, "post_block", 0)),
                    ("self_attn.qkvg_proj", x.self_attn.rotate_in),
                    ("self_attn.o_proj", x.self_attn.rotate_out),
                )
            },
        )

    def _parse_and_validate_image_input(
        self,
        **kwargs: object,
    ) -> MuseGlimmerImagePixelInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            return None
        return MuseGlimmerImagePixelInputs(
            type="pixel_values",
            pixel_values=pixel_values,
            image_grid_thw=kwargs.pop("image_grid_thw", None),
        )

    def _parse_and_validate_video_input(
        self,
        **kwargs: object,
    ) -> MuseGlimmerVideoPixelInputs | None:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        if pixel_values_videos is None:
            return None
        return MuseGlimmerVideoPixelInputs(
            type="pixel_values_videos",
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=kwargs.pop("video_grid_thw", None),
        )

    def _encode_pixel_values(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if (
            self.vision_encoder is None
            or self.vision_adapter is None
            or self.vision_projection is None
            or self.perception_emb_norm is None
        ):
            raise ValueError("This MuseGlimmer checkpoint has no vision tower")
        features = self.vision_encoder(pixel_values, grid_thw)
        features = self.vision_adapter(features)
        features = self.vision_projection(features)
        features = self.perception_emb_norm(features)
        merge_length = self.vision_encoder.merge_size**2
        return features.split((grid_thw.prod(-1) // merge_length).tolist())

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        video_input = self._parse_and_validate_video_input(**kwargs)

        embeddings: list[torch.Tensor] = []
        for key in kwargs:
            if key == "pixel_values" and image_input is not None:
                embeddings.extend(
                    self._encode_pixel_values(
                        image_input["pixel_values"], image_input["image_grid_thw"]
                    )
                )
            elif key == "pixel_values_videos" and video_input is not None:
                embeddings.extend(
                    self._encode_pixel_values(
                        video_input["pixel_values_videos"],
                        video_input["video_grid_thw"],
                    )
                )
        return embeddings

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # TP2 copy-engine prefill overlap
        overlap = getattr(self, "_prefill_overlap", None)
        if overlap is not None and overlap.should_overlap(
            input_ids, inputs_embeds, intermediate_tensors
        ):
            return overlap.forward(
                self.model, input_ids, positions, intermediate_tensors, inputs_embeds
            )
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        return self.finish_logits(logits)

    # Also run on the few kept logits of a
    # sparse verify (vllm/merlin/qwen4_sparse_verify.py)
    sparse_verify_env = "MERLIN_MUSE_SPARSE_VERIFY"

    def finish_logits(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits * self.output_multiplier
        if self.final_logit_softcapping is not None:
            cap = self.final_logit_softcapping
            logits = cap * torch.tanh(logits / cap)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        # The tensors must fit the config, none missing
        check = QuantWeightCheck(self.model.layers, self.lm_head)
        loaded = loader.load_weights(
            check.filter(weights), mapper=self.hf_to_vllm_mapper
        )
        check.finish()
        return loaded

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefix in multimodal models"""
        return MultiModelKeys.from_string_field(
            language_model="model",
            connector=["vision_adapter.", "vision_projection."],
            tower_model="vision_encoder.",
        )
