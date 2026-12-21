# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# From vLLM PR #75326 (lazy exports); the models it exports are ported from
# mistral/Mistral5-NemoChonk-Preview @16916ca8d8 (Apache-2.0). See NOTICE.
"""Mistral Large 5 (ML5) models. Exports load lazily, so that importing the
quantization config does not import the models."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nvidia.model import (
        MistralLarge5ForCausalLM,
        MistralLarge5ForConditionalGeneration,
    )
    from .nvidia.mtp import MistralLarge5MTP

__all__ = [
    "MistralLarge5ForCausalLM",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5MTP",
]


def __getattr__(name: str):
    if name in __all__:
        module = "mtp" if name == "MistralLarge5MTP" else "model"
        return getattr(import_module(f"{__name__}.nvidia.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
