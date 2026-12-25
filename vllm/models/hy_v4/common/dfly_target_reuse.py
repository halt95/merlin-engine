# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""DFly reuse of the target's sparse-layer KV and top-k indices.

Upstream #68296 ``hy_v4/nvidia/dfly_target_reuse.py`` with the Merlin deltas:

- hy4-dcp: split cache. The draft reads the TP-sharded (DCP) target cache
  through the same DCP path the target uses; nothing is replicated. That holds
  because the draft attention is built by the same factory (equal
  ``MLAAttentionSpec``, ``dcp_sharded`` included), runs at the target's DCP
  size and rank (checked per aliased pair, ``check_dcp_alias``), writes its
  query block through the target group's DCP-aware slot mapping (the
  speculator), and reads global per-request positions that the impl filters
  to local slots. The draft layer's spec is taken under the draft's
  VllmConfig.
- hy4-pp: a target layer that is not on this stage, or an SWA layer, is
  refused by name.
- hy4-dfly-snapshot-rows: the target index layers snapshot each request's
  last K + 1 rows only (``dfly_snapshot.py``), not the whole token batch.
"""

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.merlin.hy4_kvshard import validate_dfly_kv_alias
from vllm.model_executor.models.utils import PPMissingLayer

# (pure torch; lives beside the Flash attention)
from vllm.models.hy_v4.nvidia.dfly_snapshot import (
    snapshot_rows,
    source_snapshot_rows,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, MLAAttentionSpec
from vllm.v1.worker.utils import customize_attention_spec

from .dfly_inputs import build_dfly_reuse_indices

if TYPE_CHECKING:
    from vllm.models.hy_v4.nvidia.attention import HYV4MLAAttention
    from vllm.models.hy_v4.nvidia.dfly import HYV4DFlyForCausalLM


def check_dcp_alias(source_mla: nn.Module, dest_mla: nn.Module) -> None:
    """a draft layer may alias a target layer only at the
    same DCP layout."""
    s_impl, d_impl = getattr(source_mla, "impl", None), getattr(dest_mla, "impl", None)
    for attr in ("dcp_world_size", "dcp_rank"):
        s, d = (
            getattr(s_impl, attr, 1 if attr == "dcp_world_size" else 0),
            getattr(d_impl, attr, 1 if attr == "dcp_world_size" else 0),
        )
        if s != d:
            raise ValueError(
                f"DFly draft and target KV layer differ in {attr} ({d} vs {s}); a "
                "replicated draft cannot read a DCP-sharded target cache"
            )
    if (getattr(source_mla, "dcp_manager", None) is None) != (
        getattr(dest_mla, "dcp_manager", None) is None
    ):
        raise ValueError("DFly draft and target must both run the DCP gather/combine")
    # The shared-cache guard: sink layout, replication, gather/combine.
    validate_dfly_kv_alias(source_mla, dest_mla)


def storage_spec(mla_attn: nn.Module, vllm_config: VllmConfig) -> MLAAttentionSpec:
    spec = mla_attn.get_kv_cache_config(vllm_config).spec
    if not isinstance(spec, MLAAttentionSpec):
        raise ValueError("DFly requires MLA KV cache specs")
    customized_spec = customize_attention_spec(
        mla_attn.get_attn_backend(), spec, mla_attn.layer_name
    )
    if not isinstance(customized_spec, MLAAttentionSpec):
        raise ValueError("DFly backend must preserve the MLA KV cache spec")
    return replace(
        customized_spec,
        topk_buffer_width=None,
        is_index_group_leader=False,
    )


class HYV4DFlyTargetReuse:
    def __init__(
        self,
        target: nn.Module,
        draft: "HYV4DFlyForCausalLM",
        vllm_config: VllmConfig,
        attention_cls: type["HYV4MLAAttention"],
        draft_vllm_config: VllmConfig | None = None,
    ):
        config = draft.config
        if vllm_config.cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8_ds_mla",
        ):
            raise ValueError("DFly requires BF16 or fp8_ds_mla MLA KV cache")
        language_model = (
            target.get_language_model()
            if hasattr(target, "get_language_model")
            else target
        )
        target_layers = language_model.model.layers
        self.index_layers: dict[int, HYV4MLAAttention] = {}
        self.layer_pairs: list[tuple[HYV4MLAAttention, HYV4MLAAttention]] = []
        self.aliases: dict[str, str] = {}
        self.draft = draft
        self.config = config

        def target_attention(index: int) -> "HYV4MLAAttention":
            if isinstance(target_layers[index], PPMissingLayer):
                raise ValueError(
                    f"DFly target layer {index} must be on the last pipeline stage"
                )
            attn = getattr(target_layers[index], "self_attn", None)
            if not isinstance(attn, attention_cls):

                raise ValueError(
                    f"DFly target layer {index} is not a local HYV4 MLA layer "
                    "(is it on this pipeline stage?)"
                )
            if getattr(attn, "is_window_layer", False):
                raise ValueError(f"DFly target layer {index} must be sparse, not SWA")
            return attn

        for index in config.target_index_layer:
            attn = target_attention(index)
            if (
                attn.indexer is None
                or attn.skip_topk
                or attn.topk_indices_buffer is None
            ):
                raise ValueError(
                    f"DFly target index layer {index} must run its own indexer"
                )
            if attn.topk_indices_buffer.shape[-1] != config.target_index_topk:
                raise ValueError(
                    f"DFly target index layer {index} has incompatible top-k width"
                )
            self.index_layers[index] = attn
        draft_config = draft_vllm_config or vllm_config
        for layer, index in zip(draft.model.layers, config.target_kv_layers):
            source, dest = target_attention(index), layer.self_attn
            if type(source.rotary_emb) is not type(dest.rotary_emb):
                raise ValueError(f"DFly target KV layer {index} uses incompatible RoPE")
            if source.num_local_heads != dest.num_local_heads:
                raise ValueError("DFly target and draft must use matching attention TP")
            if storage_spec(source.mla_attn, vllm_config) != storage_spec(
                dest.mla_attn, draft_config
            ):
                raise ValueError(
                    f"DFly target KV layer {index} has incompatible cache spec"
                )
            supports_sink = getattr(
                source.mla_attn.get_attn_backend(), "supports_sink", None
            )
            if (
                getattr(source, "learnable_sink", False)
                and supports_sink is not None
                and not supports_sink()
            ):
                raise ValueError("DFly target backend must apply its learnable sink")
            check_dcp_alias(source.mla_attn, dest.mla_attn)
            self.layer_pairs.append((source, dest))
            self.aliases[dest.mla_attn.layer_name] = source.mla_attn.layer_name
        if len(set(self.aliases.values())) != len(self.aliases):
            raise ValueError("DFly needs a distinct target KV layer per draft layer")
        # One stacked snapshot buffer, so one launch builds every draft layer's
        # indices; each draft layer reads the slot of its target index layer.
        index_layer_ids = list(self.index_layers)
        first = next(iter(self.index_layers.values())).topk_indices_buffer
        assert first is not None
        # hy41-dfly21 - each request's last
        # K + 1 target rows (the source row is query_end - num_rejected - 1 with
        # num_rejected <= K, even when sample_from_anchor sets query_width = K).
        spec = vllm_config.speculative_config
        min_snapshot_width = (
            spec.num_speculative_tokens + 1
            if spec is not None and spec.num_speculative_tokens is not None
            else draft.model.query_width
        )
        self.snapshot_width = max(draft.model.query_width, min_snapshot_width)
        self.snapshots = torch.full(
            (
                len(index_layer_ids),
                snapshot_rows(vllm_config.scheduler_config, self.snapshot_width),
                first.shape[-1],
            ),
            -1,
            dtype=first.dtype,
            device=first.device,
        )
        for slot, index in enumerate(index_layer_ids):
            self.index_layers[index].topk_snapshot = self.snapshots[slot]
            self.index_layers[index].topk_snapshot_width = self.snapshot_width
        self.layer_snapshot_slots = torch.tensor(
            [index_layer_ids.index(i) for i in config.target_index_layer],
            dtype=torch.int32,
            device=first.device,
        )
        self._set_storage_aliases(True)

    def _set_storage_aliases(self, enabled: bool) -> None:
        """Toggle the KV-sharing alias on the draft layers.

        The alias makes KV cache allocation bind each draft layer to its target
        layer's storage, but MLA also skips the KV write for sharing layers. The
        draft must write its query block KV, so the alias is only kept while the
        KV cache is being allocated and bound.
        """
        for source, dest in self.layer_pairs:
            dest.mla_attn.kv_sharing_target_layer_name = (
                source.mla_attn.layer_name if enabled else None
            )

    def validate_groups(self, config: KVCacheConfig) -> None:
        self._set_storage_aliases(True)
        groups = {
            name: i
            for i, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }
        for draft, target in self.aliases.items():
            if draft not in groups or groups[draft] != groups.get(target):
                raise ValueError(
                    f"DFly alias {draft} and {target} must share a KV group"
                )

    def validate_storage(self) -> None:
        for source, dest in self.layer_pairs:
            a, b = source.mla_attn.kv_cache, dest.mla_attn.kv_cache
            if isinstance(a, (list, tuple)):
                a, b = a[0], b[0]
            if (
                a.numel() == 0
                or a.data_ptr() != b.data_ptr()
                or a.shape != b.shape
                or a.stride() != b.stride()
                or a.dtype != b.dtype
            ):
                raise ValueError(
                    "DFly query and target KV must alias the same local layout"
                )
        self._set_storage_aliases(False)

    def update_indices(
        self,
        active: torch.Tensor,
        source_rows: torch.Tensor,
        anchors: torch.Tensor,
        padded_batch: int,
        target_query_start_loc: torch.Tensor,
    ) -> None:
        # The target source row's snapshot row
        rows = source_snapshot_rows(
            source_rows,
            target_query_start_loc,
            padded_batch,
            self.snapshot_width,
            self.snapshots.shape[1],
        )
        build_dfly_reuse_indices(
            self.draft.model.topk_indices,
            self.snapshots,
            self.layer_snapshot_slots,
            active,
            rows,
            anchors,
            self.config.target_index_topk,
            self.draft.model.local_window,
            self.draft.model.query_width,
            padded_batch,
        )
