# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image-only port of #68296 HYV4VL processing."""

import json
import math
from dataclasses import replace
from functools import cached_property
from pathlib import Path

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TV
from transformers.feature_extraction_utils import BatchFeature

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import ImageSize, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder, BaseMultiModalProcessor, BaseProcessingInfo,
    PromptReplacement, PromptUpdateDetails,
)

from .vision_utils import (
    IMAGE_END, IMAGE_MIN_PIXELS, IMAGE_PAD, IMAGE_PIXELS, IMAGE_PLACEHOLDER,
    IMAGE_START, image_tokens, resize_shape,
)

logger = init_logger(__name__)

# Hy4 Flash and Hy4.1 Flash: processor_config.json, image_mean / image_std.
IMAGE_MEAN = IMAGE_STD = (0.5, 0.5, 0.5)


def pack_image_settings(root):
    """The pack's own ``min_pixels``, ``image_mean`` and ``image_std``.

    Hy4 Flash ships them in processor_config.json, nested under
    ``image_processor``; preprocessor_config.json is the older flat form. The
    upper limit is ours (``IMAGE_PIXELS``), above the pack's 4,194,304.
    """
    values = {}
    for name in ("processor_config.json", "preprocessor_config.json"):
        path = Path(root) / name
        if path.is_file():
            values = json.loads(path.read_text(encoding="utf-8"))
            values = values.get("image_processor") or values
            break
    missing = [key for key in ("image_mean", "image_std") if not values.get(key)]
    if missing:
        logger.warning_once(
            "Hy4 pictures: the model folder has no %s (processor_config.json); "
            "using the published Hy4 Flash values.", " or ".join(missing),
        )
    mean = tuple(map(float, values.get("image_mean") or IMAGE_MEAN))
    std = tuple(map(float, values.get("image_std") or IMAGE_STD))
    if len(mean) != 3 or len(std) != 3 or min(std) <= 0:
        raise ValueError(f"Invalid image_mean / image_std: {mean} / {std}")
    minimum = values.get("min_pixels")
    if minimum is None:
        minimum = (values.get("size") or {}).get("shortest_edge", IMAGE_MIN_PIXELS)
    return {"min_pixels": int(minimum), "image_mean": mean, "image_std": std}


def preprocess_images(
    images, *, min_pixels=IMAGE_MIN_PIXELS, max_pixels=IMAGE_PIXELS,
    image_mean=IMAGE_MEAN, image_std=IMAGE_STD,
):
    """RGB, bicubic, the pack's normalization, row-major 16x16 patches."""
    patches, grids = [], []
    mean = torch.tensor(image_mean).reshape(3, 1, 1)
    std = torch.tensor(image_std).reshape(3, 1, 1)
    for image in images:
        image = image.convert("RGB")
        h, w = resize_shape(image.height, image.width, min_pixels, max_pixels)
        rgb = TV.pil_to_tensor(image)
        rgb = TV.resize(rgb, [h, w], InterpolationMode.BICUBIC, antialias=True)
        rgb = (rgb.float() / 255.0 - mean) / std
        patches.append(
            rgb.reshape(3, h // 16, 16, w // 16, 16)
            .permute(1, 3, 0, 2, 4).reshape(-1, 768)
        )
        grids.append((1, h // 16, w // 16))
    return BatchFeature({
        "pixel_values": torch.cat(patches) if patches else torch.empty((0, 768)),
        "image_grid_thw": torch.tensor(grids, dtype=torch.long).reshape(-1, 3),
    })


ONLY_PICTURES = (
    "Hy4 Flash takes pictures as pictures only: ready-made features, embeddings "
    "and pictures named by an id alone are not accepted."
)


class OwnPictures(MultiModalKwargsItems):
    """What this processor made of pictures. Nothing decoded from a request is one."""


class HY4ImageParser(MultiModalDataParser):
    def _parse_image_data(self, data):
        if (
            data is None or isinstance(data, dict) or self.is_embeddings(data)
            or (isinstance(data, (list, tuple)) and any(item is None for item in data))
        ):
            raise VLLMValidationError(ONLY_PICTURES, parameter="multi_modal_data")
        return super()._parse_image_data(data)


class HY4ProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self):
        return {"image": None}

    def get_supported_mm_processor_kwargs(self):
        return {"images_kwargs": {"min_pixels", "max_pixels"}}

    def get_data_parser(self):
        return HY4ImageParser()

    def get_hf_processor(self, **kwargs):
        return preprocess_images

    @cached_property
    def defaults(self):
        return pack_image_settings(self.ctx.model_config.model)

    def options(self, kwargs):
        resolved = self._merge_and_resolve_mm_processor_kwargs(kwargs)
        options = {**self.defaults, **resolved.get("images_kwargs", {})}
        if kwargs and "max_pixels" in options:
            self.refuse_more_pixels(options["max_pixels"])
        return options

    def refuse_more_pixels(self, asked):
        """The encoder's memory is measured at the server's own limit: a request
        may ask for less than that, not for more."""
        limit = self.options({}).get("max_pixels", IMAGE_PIXELS)
        # "not <=" also refuses NaN, which JSON can carry and no ">" ever catches.
        if not isinstance(asked, (int, float)) or not asked <= limit:
            raise VLLMValidationError(
                f"max_pixels must be a number up to {limit}, this server's own limit for a picture.",
                parameter="mm_processor_kwargs", value=asked,
            )

    def get_image_size_with_most_features(self):
        options = self.options({})
        cells = int(options.get("max_pixels", IMAGE_PIXELS)) // 1024
        if cells < 1:
            raise ValueError("max_pixels cannot hold a merged patch")
        # Include the newline column and every allowed aspect ratio.
        candidates = []
        for h in range(1, math.isqrt(cells * 200) + 1):
            w = min(cells // h, h * 200)
            if w and h <= 200 * w:
                candidates.append((h * (w + 1), h, w))
        _, h, w = max(candidates)
        return ImageSize(height=h * 32, width=w * 32)

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        size = self.get_image_size_with_most_features()
        return {"image": image_tokens((1, size.height // 16, size.width // 16))}


class HY4DummyInputsBuilder(BaseDummyInputsBuilder[HY4ProcessingInfo]):
    def get_dummy_text(self, mm_counts):
        return IMAGE_PLACEHOLDER * mm_counts.get("image", 0)

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        size = self.info.get_image_size_with_most_features()
        return {"image": self._get_dummy_images(
            width=size.width, height=size.height,
            num_images=mm_counts.get("image", 0), overrides=mm_options.get("image"),
        )}


class HY4MultiModalProcessor(BaseMultiModalProcessor[HY4ProcessingInfo]):
    def apply(self, inputs, timing_ctx):
        output = super().apply(inputs, timing_ctx)
        output["mm_kwargs"] = OwnPictures(output["mm_kwargs"])
        return output

    @staticmethod
    def refuse_foreign_input(prompt_input):
        """The frontend asks for every prompt with pictures, whatever route it took:
        finished features carry tensors, field settings and a content hash that a
        client chose, and share batches and caches with everyone else's."""
        if not isinstance(prompt_input["mm_kwargs"], OwnPictures):
            raise VLLMValidationError(ONLY_PICTURES, parameter="features")

    def _get_mm_hashes(self, inputs):
        """The content names a picture. A client's own id for it does not: the same
        id on another picture would show the first one's."""
        return super()._get_mm_hashes(replace(inputs, mm_uuid_items=None))

    def _call_hf_processor(self, hf_data, hf_kwargs):
        return preprocess_images(hf_data.get("images", []), **self.info.options(hf_kwargs))

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        grid = hf_inputs.get("image_grid_thw", torch.empty((0, 3), dtype=torch.long))
        return {
            "pixel_values": MultiModalFieldConfig.flat_from_sizes("image", grid.prod(-1)),
            "image_grid_thw": MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        }

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        # The whole placeholder is the target, so a single marker written as
        # text (in a message, a tool result, a file) never takes a picture.
        def replacement(index):
            grid = out_mm_kwargs["image"][index]["image_grid_thw"].data.tolist()
            return PromptUpdateDetails.select_token_id(
                [IMAGE_START] + [IMAGE_PAD] * image_tokens(grid) + [IMAGE_END],
                IMAGE_PAD,
            )
        return [PromptReplacement(
            modality="image", target=[IMAGE_START, IMAGE_PAD, IMAGE_END],
            replacement=replacement,
        )]
