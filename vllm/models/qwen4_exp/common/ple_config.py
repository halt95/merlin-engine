# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Config readings shared by the Qwen4Exp PLE code (standard library only)."""

from typing import Any


def ple_eos_token_id(config: Any) -> int:
    """The n-gram context's EOS id: ``eos_token_id``, or its first entry when the
    config lists several (transformers' Qwen 4 PLE takes ``eos_token_id[0]``)."""
    eos = getattr(config, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        if not eos:
            raise ValueError("eos_token_id must be set when PLE layers are enabled")
        eos = eos[0]
    if eos is None or isinstance(eos, bool):
        raise ValueError("eos_token_id must be set when PLE layers are enabled")
    return int(eos)
