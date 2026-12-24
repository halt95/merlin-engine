# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch

from vllm.utils.import_utils import resolve_obj_by_qualname

# Keep this light: vllm.config imports the speculator configs in this package.
if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    from vllm.v1.worker.gpu.states import RequestState


def init_speculator(
    vllm_config: "VllmConfig",
    device: torch.device,
    req_states: "RequestState",
):
    """Build the speculator named by `speculative_config.speculator_config`.

    The speculator is constructed with `(vllm_config, device)`, plus
    `req_states` if its constructor accepts it.
    """
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    speculator_config = speculative_config.speculator_config
    qualname = _merlin_speculator_override(
        vllm_config, speculator_config.speculator_class
    )
    if qualname is None:
        raise NotImplementedError(f"{speculative_config.method} is not supported yet.")
    speculator_cls = resolve_obj_by_qualname(qualname)
    if not (
        isinstance(speculator_cls, type) and issubclass(speculator_cls, BaseSpeculator)
    ):
        raise TypeError(
            f"speculator_class '{qualname}' of {type(speculator_config).__name__} "
            f"must be a subclass of {BaseSpeculator.__module__}."
            f"{BaseSpeculator.__qualname__}."
        )
    # BaseSpeculator doesn't define the constructor signature.
    factory = cast(Callable[..., "BaseSpeculator"], speculator_cls)
    if "req_states" in inspect.signature(factory).parameters:
        return factory(vllm_config, device, req_states=req_states)
    return factory(vllm_config, device)


# r3025-rc runtime speculator swaps, re-expressed on the 0.35 speculator_class
# resolution: each swaps in a subclass of the configured speculator.
_DFLASH2 = "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
_HY4_DFLY = "vllm.models.hy_v4.HYV4DFlySpeculator"
_INKLING2_DSPARK = "vllm.models.inkling2.speculator.Inkling2DSparkSpeculator"


def _merlin_speculator_override(vllm_config, qualname: str | None) -> str | None:
    if qualname == _DFLASH2:
        # Suffix steps beside DFlash2.
        from vllm.merlin import qwen4_suffix_draft

        if qwen4_suffix_draft.active(vllm_config):
            return "vllm.merlin.qwen4_suffix_speculator.Qwen4SuffixDFlash2Speculator"
    elif qualname == _HY4_DFLY:

        import vllm.envs as envs

        if envs.MERLIN_HY4_ACCEPT_LOG or envs.MERLIN_HY4_DFLY_LOOKUP:
            return "vllm.merlin.hy4_accept_runtime.HY4AcceptanceSpeculator"
    elif qualname == _INKLING2_DSPARK:

        import vllm.envs as envs

        if envs.MERLIN_INKLING2_DRAFT != "off":
            return "vllm.merlin.inkling2_draft.Inkling2SpeedSpeculator"
    return qualname
