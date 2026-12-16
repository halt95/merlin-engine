# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""MERLIN_SPEC_JIT_NOSPEC (from GitHub PR #26
by brandon-nuttall).

Triton specialises an integer argument on ``== 1`` and on divisibility by 16,
so a spec-decode kernel whose batch-size argument (``num_logits``,
``max_num_tokens``) takes a new class of value mid-serve JIT-compiles a fresh
variant on the serving path. With the switch on (the default since 3.0.3.0;
``MERLIN_SPEC_JIT_NOSPEC=0`` turns it off) those arguments are listed in
``do_not_specialize``: one binary per kernel, same arithmetic and order.
Read once, at kernel-module import (decorators run then).
"""

from __future__ import annotations


def on() -> bool:
    from vllm import envs

    return bool(envs.MERLIN_SPEC_JIT_NOSPEC)


def nospec(*names: str) -> list[str]:
    """``names`` with the switch on, else an empty list (the stock kernels)."""
    return list(names) if on() else []


def conv1d_nospec(*names: str) -> list[str]:
    """MERLIN_CAUSAL_CONV1D_NOSPEC (from GitHub PR #34 by
    brandon-nuttall): ``names`` with that switch on, else an empty list."""
    from vllm import envs

    return list(names) if envs.MERLIN_CAUSAL_CONV1D_NOSPEC else []
