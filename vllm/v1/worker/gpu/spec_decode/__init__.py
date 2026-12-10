# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.config.speculative import XPRESS_ARCHITECTURES

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState


def init_speculator(
    vllm_config: VllmConfig,
    device: torch.device,
    req_states: "RequestState",
):
    """Build the speculator for this config."""
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    if speculative_config.method == "extract_hidden_states":
        from vllm.v1.worker.gpu.spec_decode.extract_hidden_states import (
            ExtractHiddenStatesSpeculator,
        )

        return ExtractHiddenStatesSpeculator(vllm_config, device)
    elif speculative_config.method == "dflash":
        architectures = speculative_config.draft_model_config.architectures
        if any(arch in XPRESS_ARCHITECTURES for arch in architectures):
            from vllm.v1.worker.gpu.spec_decode.xpress.speculator import (
                XPressSpeculator,
            )

            return XPressSpeculator(vllm_config, device)
        if "LiLiCorrDraftModel" in architectures:
            from vllm.v1.worker.gpu.spec_decode.lilicorr.speculator import (
                LiLiCorrSpeculator,
            )

            return LiLiCorrSpeculator(vllm_config, device)
        if speculative_config.is_dmtp():
            from vllm.v1.worker.gpu.spec_decode.dmtp.speculator import (
                DMTPSpeculator,
            )

            return DMTPSpeculator(vllm_config, device)
        if {"DFlash2DraftModel", "DFlash2BeamDraftModel"}.intersection(architectures):
            # Suffix steps beside DFlash2.
            from vllm.merlin import qwen4_suffix_draft

            if qwen4_suffix_draft.active(vllm_config):
                from vllm.merlin.qwen4_suffix_speculator import (
                    Qwen4SuffixDFlash2Speculator,
                )

                return Qwen4SuffixDFlash2Speculator(vllm_config, device, req_states)
            from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
                DFlash2Speculator,
            )

            return DFlash2Speculator(vllm_config, device)
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
            DFlashSpeculator,
        )

        return DFlashSpeculator(vllm_config, device)
    elif speculative_config.method == "dfly":
        from vllm.models.hy_v4.nvidia.dfly_speculator import HYV4DFlySpeculator


        import vllm.envs as envs

        if envs.MERLIN_HY4_ACCEPT_LOG or envs.MERLIN_HY4_DFLY_LOOKUP:
            from vllm.merlin.hy4_accept_runtime import HY4AcceptanceSpeculator

            return HY4AcceptanceSpeculator(vllm_config, device, req_states)
        return HYV4DFlySpeculator(vllm_config, device)
    elif speculative_config.method == "dspark":

        if (
            speculative_config.draft_model_config.hf_config.model_type
            == "inkling2_dspark"
        ):

            import vllm.envs as envs

            if envs.MERLIN_INKLING2_DRAFT != "off":
                from vllm.merlin.inkling2_draft import Inkling2SpeedSpeculator

                return Inkling2SpeedSpeculator(vllm_config, device, req_states)
            from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

            return Inkling2DSparkSpeculator(vllm_config, device)
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
            DSparkSpeculator,
        )

        return DSparkSpeculator(vllm_config, device)
    elif speculative_config.use_gemma4_mtp():
        from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import (
            Gemma4Speculator,
        )

        return Gemma4Speculator(vllm_config, device)
    elif speculative_config.use_multi_module_mtp():
        from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
            MultiModuleMTPSpeculator,
        )

        return MultiModuleMTPSpeculator(vllm_config, device)
    elif speculative_config.method == "mtp":
        from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

        return MTPSpeculator(vllm_config, device)
    elif speculative_config.use_eagle():
        from vllm.v1.worker.gpu.spec_decode.eagle.speculator import (
            EagleSpeculator,
        )

        return EagleSpeculator(vllm_config, device)
    elif speculative_config.uses_draft_model():
        from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
            StandaloneARSpeculator,
        )

        return StandaloneARSpeculator(vllm_config, device)
    elif speculative_config.use_ngram():
        from vllm.v1.worker.gpu.spec_decode.ngram.speculator import (
            NgramGPUSpeculator,
        )

        return NgramGPUSpeculator(vllm_config, device, req_states)
    else:
        raise NotImplementedError(f"{speculative_config.method} is not supported yet.")
