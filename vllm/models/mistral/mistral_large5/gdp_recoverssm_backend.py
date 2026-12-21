# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Attention backend for NemoChonk GDP layers under RecoverSSM.

The GDN RecoverSSM builder unchanged (spec rows, checkpoint-only state
indices, accepted counts of one, commit metadata, align mode, PP deferral,
commit graphs); only the commit context folds GDP's replay record
(`gdp_recoverssm.GDPRecoverSSMCommitContext`). The metadata type stays
`GDNRecoverSSMMetadata`, so the worker's commit path and the commit-graph
planner treat GDP groups exactly as GDN ones."""

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.recoverssm_utils import (
    recoverssm_binding_signature,
)
from vllm.v1.attention.backends.gdn_recoverssm import (
    GDNRecoverSSMAttentionBackend,
    GDNRecoverSSMMetadataBuilder,
    _check_context_binding,
)

logger = init_logger(__name__)


class GDPRecoverSSMMetadataBuilder(GDNRecoverSSMMetadataBuilder):
    def _get_context(self):
        fc = self.vllm_config.compilation_config.static_forward_context
        if self._context is not None:
            live = [fc[name].kv_cache[1] for name in self.layer_names]
            _check_context_binding(self._context, live, self._context_binding)
            return self._context
        from vllm.models.mistral.mistral_large5.gdp_recoverssm import (
            GDPRecoverSSMCommitContext,
        )

        layers = [fc[name] for name in self.layer_names]
        self._context = GDPRecoverSSMCommitContext.create(
            layers,
            spec_query_len=1 + self.num_spec,
            max_num_reqs=self.vllm_config.scheduler_config.max_num_seqs,
        )
        self._context_binding = recoverssm_binding_signature(
            [layer.kv_cache[1] for layer in layers]
        )
        logger.info(
            "GDP RecoverSSM commit context: %d layers, spec_query_len %d, "
            "%d Householder updates per token",
            len(layers),
            1 + self.num_spec,
            self._context.num_householder,
        )
        return self._context


class GDPRecoverSSMAttentionBackend(GDNRecoverSSMAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDP_RECOVERSSM"

    @staticmethod
    def get_builder_cls() -> type[GDPRecoverSSMMetadataBuilder]:
        return GDPRecoverSSMMetadataBuilder
