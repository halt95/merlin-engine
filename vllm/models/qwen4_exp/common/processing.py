# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The Qwen4Exp multimodal processor without remote code.

The official Qwen 4 checkpoints name ``processing_qwen4.Qwen4VLProcessor`` in their processor_config.json (an
``auto_map`` entry that only loads with trust_remote_code). The image and video processors behind it are the stock
transformers classes the checkpoint's own preprocessor_config.json / video_preprocessor_config.json name
(Qwen2VLImageProcessorFast, which this transformers serves as
Qwen2VLImageProcessor; Qwen3VLVideoProcessor), and the vision tokens are the Qwen3-VL ones, so vLLM builds a
Qwen3VLProcessor from those JSON files and the served tokenizer (the checkpoint's tokenizer-compat/ tokenizer). No
checkpoint Python is imported or run.
"""

import json
import os
import threading
from typing import Any

# keys of the checkpoint's processor JSON that name classes or remote code, not processor settings
_CLASS_KEYS = frozenset({"processor_class", "auto_map", "image_processor_type", "video_processor_type",
                         "feature_extractor_type", "_processor_class"})
IMAGE_JSON = "preprocessor_config.json"
VIDEO_JSON = "video_preprocessor_config.json"
_LOCK = threading.Lock()
_CACHE: dict[tuple, Any] = {}


def _settings(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    return {k: v for k, v in raw.items() if k not in _CLASS_KEYS}


def needs_local_processor(model_dir: str) -> bool:
    """True when ``model_dir`` is a local checkpoint whose processor needs remote code (an ``auto_map`` in its
    processor_config.json or preprocessor_config.json) and which carries the image processor JSON to build from."""
    if not os.path.isdir(model_dir) or not os.path.isfile(os.path.join(model_dir, IMAGE_JSON)):
        return False
    for name in ("processor_config.json", IMAGE_JSON):
        try:
            with open(os.path.join(model_dir, name), encoding="utf-8") as f:
                if "auto_map" in json.load(f):
                    return True
        except (OSError, ValueError, TypeError):
            continue
    return False


def build_qwen4_processor(model_dir: str, tokenizer: Any) -> Any:
    """A Qwen3VLProcessor over the checkpoint's own image / video processor settings and ``tokenizer``; cached per
    (checkpoint dir, tokenizer object)."""
    key = (os.path.realpath(model_dir), id(tokenizer))
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None and hit.tokenizer is tokenizer:
            return hit
    from transformers.models.qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl import Qwen3VLProcessor, Qwen3VLVideoProcessor

    image = _settings(os.path.join(model_dir, IMAGE_JSON))
    if image is None:
        raise ValueError(f"{model_dir}: no readable {IMAGE_JSON} to build the Qwen 4 image processor from")
    video = _settings(os.path.join(model_dir, VIDEO_JSON))
    if video is None:
        # no video settings: the image patching words, Qwen3VLVideoProcessor's own defaults otherwise
        video = {k: image[k] for k in ("patch_size", "temporal_patch_size", "merge_size", "image_mean", "image_std")
                 if k in image}
    proc = Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(**image), tokenizer=tokenizer,
                            video_processor=Qwen3VLVideoProcessor(**video),
                            chat_template=getattr(tokenizer, "chat_template", None))
    with _LOCK:
        _CACHE[key] = proc
    return proc
