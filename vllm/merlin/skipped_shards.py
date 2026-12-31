# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Startup check for checkpoint files that a model's ``is_unused_checkpoint_weight``
left out.

A model with ``_strict_weights_track`` is checked after loading, quantized or not. A
parameter that stayed without a value and could have come from a file that was left out
stops the start: the filter was wrong. A parameter that is in none of those files (a
user's own pack without a harmless tensor) is only named in a warning.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from torch import nn

from vllm.logger import init_logger
from vllm.merlin.envs import read_registered

logger = init_logger(__name__)


SWITCH = "MERLIN_SKIP_UNUSED_SHARDS"


def skip_unused_shards() -> bool:
    """``MERLIN_SKIP_UNUSED_SHARDS``, off by default: every file is read, as before."""
    return bool(read_registered(SWITCH))


def file_filter(model: nn.Module) -> Callable[[str], bool] | None:
    """The model's own filter for the loader. Switched off, the models whose filter
    this switch controls have none, so the loader doesn't even open the headers."""
    if getattr(model, "_strict_weights_track", False) and not skip_unused_shards():
        return None
    return getattr(model, "is_unused_checkpoint_weight", None)


class MissingWeightsError(ValueError):
    """Parameters without a value after loading: ``names``, and those of them that a
    file left out as unused could have filled: ``left_out``."""

    def __init__(self, text: str, names: set[str], left_out: set[str]) -> None:
        super().__init__(text)
        self.names = names
        self.left_out = left_out


def tensor_names(files: Iterable[str]) -> set[str]:
    """The tensor names in the headers of these safetensors files."""
    from safetensors import safe_open

    names: set[str] = set()
    for path in files:
        with safe_open(path, framework="pt") as f:
            names.update(f.keys())
    return names


def missing_in_skipped(
    model: nn.Module, missing: set[str], skipped: Iterable[str]
) -> set[str]:
    """The names in *missing* that a tensor in *skipped* could have filled.

    *skipped* holds checkpoint names. They are brought to the model's names the way
    its loader does it (``map_checkpoint_weight_name`` or ``hf_to_vllm_mapper``), then
    matched by exact name, by module (weight and scales of one layer), by packed
    projection and by expert table.
    """
    packed: dict[str, set[str]] = {}
    for owner in (model, getattr(model, "language_model", None)):
        mapping = getattr(owner, "packed_modules_mapping", None)
        if isinstance(mapping, dict):
            for packed_name, parts in mapping.items():
                for part in parts:
                    packed.setdefault(part, set()).add(packed_name)

    remap = getattr(model, "map_checkpoint_weight_name", None)
    mapper = getattr(model, "hf_to_vllm_mapper", None)

    exact: set[str] = set()
    modules: set[str] = set()
    experts: set[str] = set()
    for raw in skipped:
        if callable(remap):
            name = remap(raw)
            names = [] if name is None else [name]
        else:
            names = [raw] if mapper is None else mapper.apply_list([raw])
        for name in names:
            parts = name.split(".")
            candidates = {name}
            for i, part in enumerate(parts):
                for packed_name in packed.get(part, ()):
                    candidates.add(".".join([*parts[:i], packed_name, *parts[i + 1 :]]))
            for candidate in candidates:
                exact.add(candidate)
                if "." in candidate:
                    modules.add(candidate.rsplit(".", 1)[0])
                if ".experts." in candidate:
                    experts.add(candidate.split(".experts.", 1)[0])

    found: set[str] = set()
    for name in missing:
        module = name.rpartition(".")[0]
        if (
            name in exact
            or (module and module in modules)
            or (".experts." in name and name.split(".experts.", 1)[0] in experts)
        ):
            found.add(name)
    return found


def missing_weights_error(
    model: nn.Module, names: set[str], skipped_files: Iterable[str]
) -> MissingWeightsError:
    """The error for parameters without a value. It names the switch when a file that
    this module's filter left out could have filled one of them."""
    text = f"Following weights were not initialized from checkpoint: {names}"
    left_out: set[str] = set()
    if skipped_files and getattr(model, "_strict_weights_track", False):
        left_out = missing_in_skipped(model, names, tensor_names(skipped_files))
        if left_out:
            text += (
                f". {sorted(left_out)} are in files that were left out as unused; "
                f"{SWITCH}=0 reads every file"
            )
    return MissingWeightsError(text, names, left_out)


def verify_loaded(model: nn.Module) -> None:
    """The model's own check of what no parameter shows, once after the whole load."""
    verify = getattr(model, "verify_loaded_weights", None)
    if verify is not None and skip_unused_shards():
        verify()


def check_loaded(
    loader: Any,
    model: nn.Module,
    loaded_weights: set[str] | None,
    *,
    quantized: bool,
) -> None:
    """Check a model that asks for it with ``_strict_weights_track``."""
    if (
        loaded_weights is None
        or not getattr(model, "_strict_weights_track", False)
        or not skip_unused_shards()
    ):
        return
    try:
        loader.track_weights_loading(model, loaded_weights, quantized=quantized)
    except MissingWeightsError as error:
        if error.left_out:
            raise
        logger.warning(
            "Following weights were not initialized from checkpoint (none of them "
            "is in a file that was left out): %s",
            sorted(error.names),
        )
