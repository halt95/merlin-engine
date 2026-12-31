# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""DSpine2 in the engine's draft step: an eager acceptance probe.

Follows `DSpine2Speculator` in vLLM pull request #76908 (by lcz479). Merlin's
parts: token-position selections with a count column, E4M3 KV with the target's
scales, state slots behind RecoverSSM, sharded vocabulary, probe counters."""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.merlin.dspine2_draft import VocabShard
from vllm.merlin.dspine2_spec import DSpine2Shape
from vllm.merlin.dspine2_target_reads import (
    GDNHistory,
    anchor_rows,
    committed_state_slots,
    read_kv_rows,
    select_positions,
    strongest_first,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

logger = logging.getLogger(__name__)
_LOG_EVERY = 64  # draft steps between two counter lines


class DSpine2Speculator(DraftModelSpeculator):
    _speculator_name = "DSpine2"
    # The recurrent state must be committed before the draft step reads it.
    reads_target_state = True

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        self.shape = shape = DSpine2Shape()
        self.qsa: dict[int, nn.Module] = {}
        self.gdn: dict[int, nn.Module] = {}
        self.selected: dict[int, torch.Tensor] = {}
        self.hooks: list[Any] = []
        self.row_rule = envs.MERLIN_QWEN4_DSPINE2_ROW_RULE
        self.group: dict[int, int] = {}
        # Rows without a request use the extra slot, never a live one.
        self.history = GDNHistory(
            shape.gdn_layers, self.max_num_reqs + 1, shape.hidden_size, device
        )
        self.steps = 0
        self.dropped = torch.zeros((), dtype=torch.int64, device=device)
        self.drafted = torch.zeros((), dtype=torch.int64, device=device)
        self.timers: list[tuple[Any, Any]] = []

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        self.history.reset(req_index)

    def reset_state(self) -> None:
        self.history.reset()

    def shutdown(self) -> None:
        for hook in self.hooks:
            hook.remove()
        for attention in self.qsa.values():
            attention.indexer.keep_query = False
            attention.indexer.last_query = None
        self.hooks.clear()
        super().shutdown()

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        language = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        decoder = getattr(language, "model", language)
        if tuple(decoder.aux_hidden_state_layers) != self.shape.aux_layers:
            raise ValueError(f"DSpine2 needs taps at layers {self.shape.aux_layers}")
        if decoder.dflash_tap != "block_input":
            raise ValueError("DSpine2 needs the target_hidden_tap 'block_input'")
        self.qsa = {i: decoder.layers[i].self_attn for i in self.shape.qsa_layers}
        self.gdn = {i: decoder.layers[i].linear_attn for i in self.shape.gdn_layers}

        head = get_target_lm_head(target_model, language)
        if not isinstance(
            head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ):
            raise ValueError("The DSpine2 probe does not support: a quantised head")
        model = get_model(
            vllm_config=self.vllm_config,
            model_config=self.draft_model_config,
            load_config=get_draft_load_config(self.vllm_config),
        )
        tp = get_tp_group()
        vocab = VocabShard(
            # The target may keep its embedding shard in host memory.
            decoder.embed_tokens.weight.detach().to(self.device),
            head.weight.detach(),
            vocab_size=self.shape.vocab_size,
            tp_rank=tp.rank_in_group,
            tp_size=tp.world_size,
            reduce=tp.all_reduce if tp.world_size > 1 else None,
        )
        model.bind(vocab, self.device)
        for layer, attention in self.qsa.items():
            attention.indexer.keep_query = self.row_rule
            self.hooks.append(attention.register_forward_hook(self._keep(layer)))
        return model

    def _keep(self, layer: int) -> Any:
        """Copy a layer's selection before the next layer overwrites the buffer."""

        def hook(module: nn.Module, args: Any, output: Any) -> None:
            # Token positions, then one count column.
            rows = module.topk_indices_buffer[:, :-1]
            if layer not in self.selected:
                self.selected[layer] = torch.empty_like(rows)
            self.selected[layer].copy_(rows)

        return hook

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int],
    ) -> None:
        del kernel_block_sizes
        if not self.vllm_config.cache_config.use_recoverssm:
            raise ValueError("The DSpine2 probe does not support: RecoverSSM off")
        self.model_state, self.kv_cache_config = model_state, kv_cache_config
        self.block_tables = block_tables
        self.target_input_buffers = target_input_buffers
        self.target_attn_groups = target_attn_groups
        self.attn_groups = []
        self.attn_cg_support = None
        self.supports_decode_metadata_update = False
        for layer, attention in self.qsa.items():
            found = [
                gid
                for gid, group in enumerate(kv_cache_config.kv_cache_groups)
                if attention.layer_name in group.layer_names
            ]
            if len(found) != 1:
                raise ValueError(f"DSpine2 finds no single KV group for layer {layer}")
            self.group[layer] = found[0]

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if cudagraph_mode != CUDAGraphMode.NONE:
            raise ValueError("The DSpine2 probe does not support: graphs")

    def capture(self) -> None:
        return

    def _read_kv(self, num_reqs: int) -> Any:
        def reader(
            layer: int, positions: torch.Tensor, counts: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            attention, gid = self.qsa[layer], self.group[layer]
            return read_kv_rows(
                attention.kv_cache,
                self.block_tables.input_block_tables[gid][:num_reqs],
                positions,
                counts,
                int(self.block_tables.block_sizes[gid]),
                head_dim=self.shape.qsa_head_dim,
                k_scale=attention._k_scale_float,
                v_scale=attention._v_scale_float,
            )

        return reader

    def _profile(self, n: int) -> torch.Tensor:
        """The same work on zeros; runs before the KV pools exist."""
        shape = self.shape
        hidden = torch.zeros((n, shape.hidden_size), device=self.device).bfloat16()
        ids = torch.zeros(n, device=self.device, dtype=torch.long)
        rows = (n, shape.k_sel, self.model.local_kv_heads, shape.qsa_head_dim)
        zero = torch.zeros(rows, device=self.device)
        tokens, _ = self.model.forward_draft_step(
            anc_tok=ids,
            anc_pos=ids,
            valid_prev=ids.bool(),
            h_prev=hidden,
            aux_prev=hidden[:, None].expand(-1, 5, -1),
            qsa_sel_positions=dict.fromkeys(shape.qsa_layers, ids),
            qsa_sel_counts=dict.fromkeys(shape.qsa_layers, ids),
            qsa_kv_reader=lambda *_: (zero, zero),
            gdn_ssm_pools={},
            gdn_state_slots=dict.fromkeys(shape.gdn_layers, ids),
            gdn_bnd_x=dict.fromkeys(shape.gdn_layers, hidden[:, None].expand(-1, 3, -1)),
            gdn_bnd_valid=ids.bool()[:, None].expand(-1, 3),
        )
        return tokens

    @torch.no_grad()
    def propose(
        self,
        input_batch: Any,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: Any = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        n, shape = input_batch.num_reqs, self.shape
        if num_speculative_tokens not in (None, self.num_speculative_steps):
            raise ValueError("The DSpine2 probe does not support: other than 7 drafts")
        if not n:
            return self.draft_tokens[:0]
        if dummy_run or is_profile or skip_attn_for_dummy_run:
            return self._profile(n)
        if aux_hidden_states is None or len(aux_hidden_states) != len(shape.aux_layers):
            raise RuntimeError("DSpine2: the target returned the wrong number of taps")
        timer = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        timer[0].record()

        taps = dict(zip(shape.aux_layers, aux_hidden_states))
        index = input_batch.idx_mapping[:n].long()
        slots = index.masked_fill(index < 0, self.max_num_reqs)
        last, accepted = anchor_rows(n, input_batch.query_start_loc, num_rejected)
        accepted = accepted.masked_fill(index < 0, 0)
        length = (input_batch.seq_lens[:n].long() - num_rejected[:n]).clamp_min(0)
        live = (accepted > 0) & (num_sampled[:n] > 0) & (length > 0)

        positions, counts = {}, {}
        for layer in shape.qsa_layers:
            selected = self.selected[layer][last]
            if self.row_rule:
                indexer = self.qsa[layer].indexer
                keys = indexer.compressed_key_cache
                selected = strongest_first(
                    selected[:, : indexer.token_topk],
                    indexer.last_query[last],
                    keys.kv_cache,
                    attn_metadata[keys.prefix].block_table[:n],
                    indexer.compress_ratio,
                )
            positions[layer], counts[layer], dropped = select_positions(
                selected, length, shape.k_sel, shape.w_loc
            )
            self.dropped += (dropped * live).sum()
        states, state_slots = {}, {}
        for layer, gdn in self.gdn.items():
            states[layer] = gdn.kv_cache[1]
            if states[layer].dtype != torch.float32:
                raise ValueError(
                    "The DSpine2 probe does not support: recurrent state not in FP32"
                )
            state_slots[layer] = committed_state_slots(attn_metadata[gdn.prefix], n)
        # Prompt chunks advance the history too.
        self.history.update(slots, last, accepted, taps)

        anchor = last_sampled[index.clamp_min(0)].reshape(n).long()
        tokens, _ = self.model.forward_draft_step(
            anc_tok=anchor.masked_fill(~live, 0),
            anc_pos=length,
            valid_prev=live,
            h_prev=last_hidden_states[last].bfloat16(),
            aux_prev=torch.stack(
                [taps[i][last] for i in shape.feature_layers], dim=1
            ).bfloat16(),
            qsa_sel_positions=positions,
            qsa_sel_counts=counts,
            qsa_kv_reader=self._read_kv(n),
            gdn_ssm_pools=states,
            gdn_state_slots=state_slots,
            gdn_bnd_x={i: rows[slots] for i, rows in self.history.rows.items()},
            gdn_bnd_valid=self.history.valid[slots],
        )
        self.drafted += live.sum()
        timer[1].record()
        self.timers.append(timer)
        self.steps += 1
        if self.steps % _LOG_EVERY == 0:
            self._log()
        return tokens.masked_fill(~live[:, None], -1)

    def _log(self) -> None:
        self.timers[-1][1].synchronize()
        times = sorted(a.elapsed_time(b) for a, b in self.timers)
        self.timers.clear()
        logger.info(
            "DSpine2 probe: steps=%d drafts=%d cut_rows=%d row_rule=%d "
            "draft_ms_median=%.2f",
            self.steps,
            int(self.drafted),
            int(self.dropped),
            self.row_rule,
            times[len(times) // 2],
        )
