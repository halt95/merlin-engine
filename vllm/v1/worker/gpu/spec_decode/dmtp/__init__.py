# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Composite DMTP speculator package (lazy speculator import for non-GPU processes)."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import DMTPSpeculator

__all__ = ["DMTPSpeculator"]


def __getattr__(name: str) -> Any:
    if name == "DMTPSpeculator":
        from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import DMTPSpeculator

        return DMTPSpeculator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
