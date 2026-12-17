# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
from typing import Any

from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig


class DMTPSpeculatorConfig(DFlash2SpeculatorConfig):
    """DMTP speculator config (1-step native MTP prefix + 6-slot DFlash2)."""

    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dmtp.speculator.DMTPSpeculator"
    )
    # Embedded causal MTP QSA layer writes KV at position i depending on token i+1.
    draft_kv_depends_on_lookahead = True
    # DMTP runs a causal MTP stage alongside DFlash2 and does not support
    # prefill_context_kv_only.
    projects_context_kv = False

    @property
    def num_query_tokens(self) -> int:
        # DMTP runs an 8-token query block (anchor A, T1, and 6 mask slots) even
        # though sample_from_anchor=True.
        return self.num_speculative_tokens + 1

    def hash_factors(self) -> list[Any]:
        return ["dmtp"]
