# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Draft maths of DSpine2 for Qwen4-35B-A3B, eager, BF16.

Source: vLLM pull request #76908 (`qwen4_dspine2.py`, by lcz479), which follows
Tencent/DSpine (https://github.com/Tencent/DSpine, Apache-2.0).

Changed by Merlin: plain PyTorch without engine imports; the vocabulary tables
stay sharded over the tensor-parallel ranks (`VocabShard`) instead of a full
copy per rank; the MLPs are sharded; the attention and recurrent-state readers
work on all positions and heads at once; the shortlist is an exact top-k.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.merlin.dspine2_spec import DSpine2Shape

Sum = Callable[[torch.Tensor], torch.Tensor]


class VocabShard:
    """The target's embedding and LM head, one contiguous token range per rank.

    ``reduce`` sums a tensor over the ranks. Every lookup by token ID is
    answered by the rank that owns the row; the others add zeros."""

    def __init__(
        self,
        embed: torch.Tensor,
        head: torch.Tensor,
        *,
        vocab_size: int,
        tp_rank: int = 0,
        tp_size: int = 1,
        reduce: Sum | None = None,
    ) -> None:
        if embed.shape != head.shape or embed.ndim != 2:
            raise ValueError(
                "DSpine2 needs embedding and LM head shards of one shape, got "
                f"{tuple(embed.shape)} and {tuple(head.shape)}"
            )
        for name, table in (("embedding", embed), ("LM head", head)):
            if table.dtype != torch.bfloat16:
                raise ValueError(f"DSpine2 needs a BF16 target {name}")
        if embed.shape[0] * tp_size < vocab_size:
            raise ValueError("The vocabulary shards do not cover the vocabulary")
        self.start = tp_rank * embed.shape[0]
        rows = max(0, min(embed.shape[0], vocab_size - self.start))
        self.embed, self.head = embed[:rows], head[:rows]
        self.rows, self.vocab_size = rows, vocab_size
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.reduce: Sum = reduce if reduce is not None else (lambda x: x)
        if tp_size > 1 and reduce is None:
            raise ValueError("DSpine2 needs a reduction for more than one rank")

    def _local(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = ids.long() - self.start
        owned = (local >= 0) & (local < self.rows)
        return local.clamp(0, max(self.rows - 1, 0)), owned

    def take(self, table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Rows ``ids`` of ``table`` on every rank (exact: one owner, else 0)."""
        local, owned = self._local(ids)
        return self.reduce(table[local].masked_fill_(~owned[..., None], 0))

    def scores(self, states: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """FP32 dot products of ``states`` [n, h] with head rows ``ids`` [n, k]."""
        local, owned = self._local(ids)
        out = torch.einsum("nh,nkh->nk", states.float(), self.head[local].float())
        return self.reduce(out.masked_fill_(~owned, 0))

    def expected(self, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """This rank's part of sum_k probs[n, k] * embedding[ids[n, k]]."""
        local, owned = self._local(ids)
        return torch.einsum("nk,nkh->nh", probs * owned, self.embed[local].float())

    def topk(self, states: torch.Tensor, k: int) -> torch.Tensor:
        """Token IDs of the k best full-vocabulary scores per row."""
        n = states.shape[0]
        values = states.new_full((n, k), -torch.inf, dtype=torch.float32)
        ids = torch.zeros((n, k), dtype=torch.int64, device=states.device)
        if self.rows:
            top = F.linear(states, self.head).float().topk(min(k, self.rows))
            values[:, : top.values.shape[1]] = top.values
            ids[:, : top.values.shape[1]] = top.indices + self.start
        if self.tp_size == 1:
            return ids
        # One slot per rank, so the sum is a gather.
        all_values = values.new_zeros((self.tp_size, n, k))
        all_ids = ids.new_zeros((self.tp_size, n, k))
        all_values[self.tp_rank], all_ids[self.tp_rank] = values, ids
        all_values, all_ids = self.reduce(all_values), self.reduce(all_ids)
        best = all_values.transpose(0, 1).flatten(1).topk(k).indices
        return all_ids.transpose(0, 1).flatten(1).gather(1, best)


def _rms(states: torch.Tensor, min_variance: float) -> torch.Tensor:
    variance = states.float().square().mean(-1, keepdim=True)
    return variance.clamp_min(min_variance).sqrt()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary embedding of [n, heads, d] with [n, d / 2] angles, in FP32."""
    a, b = x.float().chunk(2, dim=-1)
    cos, sin = cos[:, None], sin[:, None]
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def _mlp(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    # Match the checkpoint's FP32 SwiGLU before rounding for the down projection.
    gate, up = F.linear(x, gate_up).float().chunk(2, dim=-1)
    act = F.silu(gate) * up
    return F.linear(act.to(x.dtype), down)


def _sublayer_conv(
    x: torch.Tensor, projection: torch.Tensor, base: torch.Tensor, side: int
) -> torch.Tensor:
    """Apply the prepare (0) or finish (1) half of a DFlash2 kernel."""
    # Only proposal rows enter the convolution. The anchor is external.
    _, width, hidden = x.shape
    taps, group_size = 2, 16
    groups = hidden // group_size
    delta = projection.reshape(-1, 2, taps, groups)[:, side]
    kernel = base.view(2, taps, hidden)[side]
    blocks = x.unflatten(-1, (groups, group_size))
    delta = delta.view(-1, width, taps, groups, 1).float()
    kernel = kernel.view(taps, groups, group_size).float()
    out = (kernel[0] + delta[:, :, 0]) * blocks
    # The first proposal row has no predecessor.
    previous = F.pad(blocks[:, :-1], (0, 0, 0, 0, 1, 0))
    out = out + (kernel[1] + delta[:, :, 1]) * previous
    return out.flatten(-2).to(x.dtype)


def _gdn_conv(
    x: torch.Tensor, boundary: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Causal four-tap convolution over Q or packed QKV, followed by SiLU."""
    history = torch.where(valid.bool().unsqueeze(-1), boundary, 0.0)
    rows = torch.cat((history, x), dim=1).float()
    w = weight.float()
    out = rows[:, 3:] * w[:, 3]
    for tap in (2, 1, 0):
        out += rows[:, tap : tap + x.shape[1]] * w[:, tap]
    return F.silu(out)


def _normalize_head(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


class _DraftWeights(dict[str, torch.Tensor]):
    """Use the packing code as the checkpoint schema, including shared weights."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        device: torch.device,
        tp_size: int = 1,
        tp_rank: int = 0,
    ):
        super().__init__()
        self.pending = weights.copy()
        self.device = device
        self.tp_size = tp_size
        self.tp_rank = tp_rank

    def _take(self, name: str) -> torch.Tensor:
        if name not in self.pending:
            raise ValueError(f"Missing DSpine2 checkpoint weight: {name}")
        return self.pending.pop(name)

    def __missing__(self, name: str) -> torch.Tensor:
        self[name] = self._take(name).to(self.device)
        return self[name]

    def shard(
        self, name: str, *, dim: int = 0, widths: tuple[int, ...] = (), kv: bool = False
    ) -> torch.Tensor:
        """Copy local sections straight from the checkpoint into the TP shard."""
        weight = self._take(name)
        # QSA has two KV heads. Ranks sharing a head load the same shard.
        size = min(2, self.tp_size) if kv else self.tp_size
        rank = self.tp_rank // (self.tp_size // size)
        widths = widths or (weight.size(dim),)
        if sum(widths) != weight.size(dim) or any(w % size for w in widths):
            raise ValueError(
                f"Invalid TP partition for {name}: {widths} across {size} ranks"
            )
        if size == 1:
            return weight.to(self.device).contiguous()
        parts = [part.chunk(size, dim)[rank] for part in weight.split(widths, dim)]
        return torch.cat(parts, dim).to(self.device).contiguous()

    def check_complete(self) -> None:
        if self.pending:
            raise ValueError(
                f"Unexpected DSpine2 checkpoint weights: {sorted(self.pending)}"
            )


class DSpine2Draft(nn.Module):
    """Weights and one draft step; the engine wiring lives in the speculator."""

    def __init__(self, shape: DSpine2Shape) -> None:
        super().__init__()
        self.shape = shape
        self.num_proposals = shape.block_size - 1
        self.hidden_size, self.vocab_size = shape.hidden_size, shape.vocab_size
        self.eps, self.rope_theta = shape.rms_norm_eps, shape.rope_theta
        self._raw_state: dict[str, torch.Tensor] = {}
        self._packed = False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        raw: dict[str, torch.Tensor] = {}
        for name, tensor in weights:
            name = name.removeprefix("model.")
            if name in raw:
                raise ValueError(f"Duplicate DSpine2 checkpoint weight: {name}")
            raw[name] = tensor.detach()
        self._raw_state = raw
        return set(raw)

    def _validate_codebook(self, raw: dict[str, torch.Tensor]) -> None:
        core_ids = raw["bridge.core_ids"]
        cluster_ids = raw["bridge.cluster_token_ids"]
        cluster_valid = raw["bridge.cluster_valid_mask"]
        cluster_novel = raw["bridge.cluster_is_novel"]
        if core_ids.dtype != torch.int64 or core_ids.shape != (8192,):
            raise ValueError("DSpine2 bridge.core_ids must be int64[8192].")
        if (core_ids < 0).any() or (core_ids >= self.vocab_size).any():
            raise ValueError("DSpine2 core token ID outside target vocabulary.")
        if (cluster_ids >= self.vocab_size).any():
            raise ValueError("DSpine2 cluster token ID outside target vocabulary.")
        if torch.unique(core_ids).numel() != 8192:
            raise ValueError("DSpine2 bridge.core_ids must contain 8192 unique IDs.")
        if cluster_ids.shape != (1024, 256) or cluster_ids.dtype != torch.int32:
            raise ValueError(
                "DSpine2 bridge.cluster_token_ids must be int32[1024, 256]."
            )
        valid = cluster_ids >= 0
        if cluster_valid.shape != cluster_ids.shape or not torch.equal(
            cluster_valid.bool(), valid
        ):
            raise ValueError(
                "DSpine2 bridge.cluster_valid_mask must equal cluster_token_ids >= 0."
            )
        in_core = torch.isin(cluster_ids.clamp_min(0), core_ids)
        expected_novel = valid & ~in_core
        if cluster_novel.shape != cluster_ids.shape or not torch.equal(
            cluster_novel.bool(), expected_novel
        ):
            raise ValueError(
                "DSpine2 bridge.cluster_is_novel must equal valid & ~in_core."
            )
        for name in ("bridge.centroids_raw", "bridge.centroids_unit"):
            if raw[name].shape != (1024, self.hidden_size):
                raise ValueError(f"DSpine2 {name} has an invalid shape.")
            if not torch.isfinite(raw[name]).all():
                raise ValueError(f"DSpine2 {name} contains non-finite values.")

    @torch.no_grad()
    def bind(self, vocab: VocabShard, device: torch.device) -> None:
        """Take this rank's part of the loaded weights; ``vocab`` is shared."""
        if self._packed:
            return
        tp_rank, tp_size = vocab.tp_rank, vocab.tp_size
        if tp_size < 1 or 16 % tp_size:
            raise ValueError(f"DSpine2 needs a TP size that divides 16, got {tp_size}")
        if vocab.vocab_size != self.vocab_size or vocab.embed.shape[1] != self.hidden_size:
            raise ValueError("DSpine2 and target vocabulary tables differ in shape")
        self.vocab, self.reduce = vocab, vocab.reduce
        if not self._raw_state:
            raise RuntimeError("DSpine2 draft weights were not loaded.")
        raw = _DraftWeights(self._raw_state, device, tp_size, tp_rank)
        shard = raw.shard
        self._validate_codebook(raw)

        def bf16(name: str) -> torch.Tensor:
            return raw[name].to(torch.bfloat16).contiguous()

        def packed(prefix: str, *projections: str) -> torch.Tensor:
            return torch.cat([bf16(f"{prefix}.{proj}.weight") for proj in projections])

        self.tp_size = tp_size
        self.local_q_heads = self.local_k_heads = 16 // tp_size
        self.local_kv_heads = max(1, 2 // tp_size)
        self.group_size = self.local_q_heads // self.local_kv_heads
        self.local_v_heads = 32 // tp_size

        core_ids = raw["bridge.core_ids"]
        self.emb_core = vocab.take(vocab.embed, core_ids)
        self.lm_head_core = vocab.take(vocab.head, core_ids)
        self.cluster_token_ids = raw["bridge.cluster_token_ids"]
        self.cluster_is_novel = raw["bridge.cluster_is_novel"].bool()

        def scaled(name: str, scale: torch.Tensor) -> torch.Tensor:
            return (raw[name].float() * scale.float()).bfloat16().contiguous()

        self.aux_norm_w5 = torch.stack(
            [bf16(f"aux_fusion.norms.{i}.weight") for i in range(5)]
        )
        self.aux_down_w = bf16("aux_fusion.down.weight")
        self.aux_up_w = bf16("aux_fusion.up.weight")
        self.mtp_ew = bf16("mtp_slot0.enorm.weight")
        self.mtp_hw = bf16("mtp_slot0.hnorm.weight")
        self.mtp_eh_w = scaled(
            "mtp_slot0.eh_proj.weight", raw["mtp_slot0.gate"][:, None]
        )
        self.si_ew = bf16("slot_init.enorm.weight")
        self.si_hw = bf16("slot_init.hnorm.weight")
        self.si_down_w = bf16("slot_init.down.weight")
        self.si_up = bf16("slot_init.up")
        self.si_embed = bf16("slot_init.slot_embed")
        self.ctx_proj_w = bf16("context_proj.weight")
        self.ctx_norm_w = bf16("context_norm.weight")
        probs_5x6 = F.softmax(raw["layer_fusion_weights"].float(), dim=-1)
        self.probs_5x6_t = probs_5x6.t().to(torch.bfloat16).contiguous()
        self.w_ctx_inject_5_t = torch.stack(
            [
                scaled(
                    f"layers.{i}.ctx_inject_proj.weight",
                    raw[f"layers.{i}.ctx_inject_gate"][:, None],
                ).t()
                for i in range(5)
            ]
        )
        frequencies = torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64
        self.rope_inv_freq = 1.0 / (self.rope_theta**frequencies)

        self.layers: list[dict[str, Any]] = []
        for li in range(5):
            p = f"layers.{li}"
            qp = f"{p}.qsa_reader"
            wq = shard(f"{qp}.q_proj.weight")
            wk = shard(f"{qp}.k_proj.weight", kv=True)
            wv = shard(f"{qp}.v_proj.weight", kv=True)
            q_scale = shard(f"{qp}.q_scale").view(self.local_q_heads, 256)

            gdn: dict[str, Any] | None = None
            mode = self.shape.gdn_modes[li]
            target_lid = self.shape.gdn_layer_map[li]
            if mode != "none" and target_lid is not None:
                gp = f"{p}.gdn_reader"
                cp = f"{p}.clsm_gate"
                gq = shard(f"{gp}.q_proj.weight")
                gz = shard(f"{gp}.in_proj_z.weight")
                conv_q = shard(f"{gp}.conv_q_weight").bfloat16()
                gdn = {
                    "mode": mode,
                    "target_lid": target_lid,
                    "w_q": gq,
                    "norm_w": bf16(f"{gp}.norm.weight"),
                    "out_proj": shard(f"{gp}.out_proj.weight", dim=1),
                    "gate_base_scale": raw[f"{cp}.base_scale"].float(),
                    "gate_h_down_w": bf16(f"{cp}.h_down.weight"),
                    "gate_s_down_w": shard(
                        f"{cp}.s_down.weight", dim=1, widths=(16, 16)
                    ).float(),
                    "gate_s_down_b": raw[f"{cp}.s_down.bias"].float(),
                    "gate_up_w": bf16(f"{cp}.gate_up.weight"),
                }
                if mode == "readonly":
                    gdn["w_z"] = gz
                    gdn["conv_w"] = conv_q
                else:
                    # K and V have 16 and 32 heads respectively, each 128 wide.
                    widths = (16 * 128, 32 * 128)
                    gkv = shard(f"{gp}.kv_proj.weight", widths=widths)
                    ga = shard(f"{gp}.in_proj_a.weight")
                    gb = shard(f"{gp}.in_proj_b.weight")
                    gdn["w_kvzab"] = torch.cat((gkv, gz, ga, gb))
                    gdn["w_qkv_bnd"] = torch.cat((gq, gkv))
                    ckv = shard(f"{gp}.conv_kv_weight", widths=widths)
                    gdn["conv_w"] = torch.cat((conv_q, ckv.bfloat16()))
                    gdn["dt_bias"] = shard(f"{gp}.dt_bias").float()
                    gdn["A_log"] = shard(f"{gp}.A_log").float()

            self.layers.append(
                {
                    "qsa_lid": self.shape.qsa_layers[li],
                    "in_norm_w": bf16(f"{p}.input_layernorm.weight"),
                    "post_norm_w": bf16(f"{p}.post_attention_layernorm.weight"),
                    # FP32 bases keep the DFlash2 tensor fallback in FP32.
                    "attn_conv_base": bf16(f"{p}.attn_conv.base_kernel").float(),
                    "attn_conv_proj": bf16(f"{p}.attn_conv.kernel_projection.weight"),
                    "mlp_conv_base": bf16(f"{p}.mlp_conv.base_kernel").float(),
                    "mlp_conv_proj": bf16(f"{p}.mlp_conv.kernel_projection.weight"),
                    "qsa_w_qkv": torch.cat((wq, wk, wv)),
                    "qsa_o_proj": shard(f"{qp}.o_proj.weight", dim=1),
                    "qsa_q_norm_1p": 1 + raw[f"{qp}.q_norm.weight"].float(),
                    "qsa_k_norm_1p": 1 + raw[f"{qp}.k_norm.weight"].float(),
                    # The authors' kernels round this factor to BF16 too.
                    "qsa_q_scale_1p": (1 + q_scale.float()).bfloat16().float(),
                    "qsa_sink": shard(f"{qp}.sink_logits").float(),
                    "qsa_oadapt_down": bf16(f"{qp}.o_adapt_down.weight"),
                    "qsa_oadapt_up": bf16(f"{qp}.o_adapt_up.weight"),
                    "gdn": gdn,
                    "mlp_w_gu": torch.cat(
                        [shard(f"{p}.mlp.{x}_proj.weight") for x in ("gate", "up")]
                    ).bfloat16(),
                    "mlp_down": shard(f"{p}.mlp.down_proj.weight", dim=1).bfloat16(),
                }
            )
        self.final_norm_w = bf16("norm.weight")

        positions = torch.arange(self.num_proposals, device=device)
        dist = (positions[:, None] - positions).clamp_min(0).float()

        def alibi(heads: int) -> torch.Tensor:
            slopes = [-0.25 * 2 ** (i / (heads - 1)) for i in range(heads)]
            return (
                torch.tensor(slopes, device=device, dtype=torch.float32)[:, None, None]
                * dist
            )

        self.qsp_alibi = alibi(8)

        def scaled_hop(proj: str, scales: str, hop: int) -> torch.Tensor:
            return scaled(f"bridge.{proj}.{hop}.weight", raw[f"bridge.{scales}"][hop])

        self.qsp_hops: list[dict[str, Any]] = []
        for hop in range(4):
            # Each hop combines shared projections with hop-specific weights.
            rgd = packed("bridge", f"read_gate.{hop}", f"read_down.{hop}")
            hn = packed("bridge", "pfx_q", "gate_q", f"ctx_mods.{hop}")
            en = packed(
                "bridge", "pfx_k", "pfx_v", "adj_v", "gate_e", f"steer_e_projs.{hop}"
            )
            beta = 0.5 + 11.5 * raw["bridge.raw_inv_temp"][hop].float().sigmoid()
            self.qsp_hops.append(
                {
                    "read_norm_w": bf16(f"bridge.read_norms.{hop}.weight"),
                    "w_read_gd": rgd,
                    "read_up_w": scaled_hop("read_up", "read_res_scales", hop),
                    "router_w": bf16(f"bridge.cluster_routers.{hop}.weight"),
                    "beta": beta,
                    "emb_norm_w": bf16(f"bridge.emb_norms.{hop}.weight"),
                    "state_norm_w": bf16(f"bridge.state_norms.{hop}.weight"),
                    "w_hn_all": hn,
                    "w_en_all": en,
                    "gate_bias": raw["bridge.gate_biases"][hop].float().contiguous(),
                    "rec_bias": raw["bridge.rec_gate_biases"][max(0, hop - 1)]
                    .float()
                    .contiguous(),
                    "write_proj": bf16(f"bridge.write_projs.{hop}.weight"),
                    "write_scale": raw["bridge.write_scales"][hop].float(),
                    "steer_out": scaled_hop("steer_out_projs", "steer_scales", hop),
                }
            )
        self.innov_norm_w = bf16("bridge.innov_norm.weight")
        self.spine_norm_w = bf16("bridge.spine_norm.weight")
        self.innov_down_w = bf16("bridge.innov_down.weight")
        self.innov_up_w = bf16("bridge.innov_up.weight")

        self.tail_hn_w = bf16("tail_corrector.h_norm.weight")
        self.tail_en_w = bf16("tail_corrector.embed_norm.weight")
        self.tail_ln_w = bf16("tail_corrector.lm_norm.weight")
        self.tail_w_gu = packed("tail_corrector", "gate_proj", "up_proj")
        self.tail_down_w = bf16("tail_corrector.down_proj.weight")
        self.tail_pfx_norm_w = bf16("tail_corrector.pfx_norm.weight")
        self.tail_w_qkv = packed("tail_corrector", "pfx_q", "pfx_k", "pfx_v")
        self.tail_pfx_o_w = bf16("tail_corrector.pfx_o.weight")
        self.tail_alibi = alibi(16)

        raw.check_complete()
        self._raw_state.clear()
        self._packed = True

    def _qsa_attention(
        self,
        lp: dict[str, Any],
        hn_conv: torch.Tensor,
        q_steer: torch.Tensor | None,
        anc_pos: torch.Tensor,
        qsa_sel_positions: dict[int, torch.Tensor],
        qsa_sel_counts: dict[int, torch.Tensor],
        qsa_kv_reader: Callable[
            [int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
        ],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c, bsz, hidden = hn_conv.shape
        n_rows = c * bsz
        n_qh = self.local_q_heads
        n_kvh = self.local_kv_heads
        g_per_kv = self.group_size
        q_cols = n_qh * 512
        kv_cols = n_kvh * 512

        w_qkv = lp["qsa_w_qkv"]
        if q_steer is None:
            q_src, kv_src = F.linear(hn_conv, w_qkv).split((q_cols, kv_cols), dim=-1)
        else:
            w_q, w_kv = w_qkv.split((q_cols, kv_cols))
            q_src = F.linear(hn_conv + q_steer, w_q)
            kv_src = F.linear(hn_conv + 0.5 * q_steer, w_kv)

        q_raw = q_src.reshape(n_rows, n_qh, 512)
        q_vec_raw = q_raw[..., :256].float()
        gate = q_raw[..., 256:].to(torch.bfloat16)
        # Projection rows are [K0, K1, ..., V0, V1, ...].
        k_vec_raw, v_blk = kv_src.reshape(n_rows, 2, n_kvh, 256).unbind(1)

        q_norm = _rmsnorm(q_vec_raw, lp["qsa_q_norm_1p"], self.eps).to(torch.bfloat16)
        k_norm = _rmsnorm(k_vec_raw, lp["qsa_k_norm_1p"], self.eps).to(torch.bfloat16)

        positions = (
            anc_pos[:, None] + torch.arange(bsz, device=anc_pos.device)
        ).reshape(n_rows)
        # QSA rotates only the first 64 channels of each 256-wide head.
        angles = positions.float()[:, None] * self.rope_inv_freq
        cos, sin = angles.cos(), angles.sin()
        for states in (q_norm, k_norm):
            states[..., :64] = _rotate(states[..., :64], cos, sin)
        q = (q_norm.float() * lp["qsa_q_scale_1p"][None]).to(torch.bfloat16)
        q = q.reshape(c, bsz, n_qh, 256)
        k_blk = k_norm.reshape(c, bsz, n_kvh, 256)
        v_blk = v_blk.reshape(c, bsz, n_kvh, 256)
        gate = gate.reshape(c, bsz, n_qh, 256)

        qsa_lid = lp["qsa_lid"]
        sel_positions = qsa_sel_positions[qsa_lid]
        sel_counts = qsa_sel_counts[qsa_lid]
        k_hist, v_hist = qsa_kv_reader(qsa_lid, sel_positions, sel_counts)
        k_hist, v_hist = k_hist.float(), v_hist.float()
        k_blk, v_blk = k_blk.float(), v_blk.float()
        columns = torch.arange(k_hist.shape[1], device=q.device)
        padding = columns >= sel_counts[:, None, None, None]
        sink = lp["qsa_sink"].float()

        # Target rows: every proposal row sees all of them.
        query = q.view(c, bsz, n_kvh, g_per_kv, 256).float()
        far = torch.einsum("cbhgd,ckhd->cbhgk", query, k_hist) * 0.0625
        far = far.masked_fill_(padding[:, None], -torch.inf)
        pre = far.logsumexp(-1)
        # Without any target row the weights are undefined; their mass is zero.
        far = far.softmax(-1).masked_fill_(pre.isneginf()[..., None], 0)
        history = torch.einsum("cbhgk,ckhd->cbhgd", far, v_hist)
        # Rows of this block: only the row itself and earlier ones.
        near = torch.einsum("cbhgd,ckhd->cbhgk", query, k_blk) * 0.0625
        future = torch.ones(bsz, bsz, dtype=torch.bool, device=q.device).triu(1)
        near = near.masked_fill_(future[None, :, None, None], -torch.inf)
        block = near.logsumexp(-1)
        local = torch.einsum("cbhgk,ckhd->cbhgd", near.softmax(-1), v_blk)

        pre, block = pre.flatten(2), block.flatten(2)
        kv = torch.logaddexp(pre, block)
        total = torch.logaddexp(kv, sink)
        mixed = (pre - total).exp()[..., None] * history.flatten(2, 3)
        mixed += (block - total).exp()[..., None] * local.flatten(2, 3)
        out = (mixed * gate.float().sigmoid()).bfloat16()
        # The GDN gate reads the sink's share and the mass before the sink.
        stats = torch.cat(((sink - kv).sigmoid(), (0.1 * kv).tanh()), dim=-1)
        return F.linear(out.flatten(2), lp["qsa_o_proj"]), stats.flatten(0, 1)

    def _gdn_reader(
        self,
        lp: dict[str, Any],
        hn_conv: torch.Tensor,
        q_steer: torch.Tensor | None,
        qkv_bnd: torch.Tensor,
        bnd_valid: torch.Tensor,
        ssm_pool: torch.Tensor | None,
        state_slot: torch.Tensor,
        valid_prev: torch.Tensor,
    ) -> torch.Tensor:
        gd = lp["gdn"]
        assert gd is not None
        c, bsz, _ = hn_conv.shape
        n_hk = self.local_k_heads
        n_hv = self.local_v_heads
        k_dim = n_hk * 128
        v_dim = n_hv * 128
        mode = gd["mode"]

        q_in = hn_conv if q_steer is None else hn_conv + q_steer
        q = F.linear(q_in, gd["w_q"])
        k = v = decay = beta = None
        if mode == "readonly":
            z = F.linear(hn_conv, gd["w_z"])
        else:
            kv, z, a, b = F.linear(hn_conv, gd["w_kvzab"]).split(
                (k_dim + v_dim, v_dim, n_hv, n_hv), dim=-1
            )
            q = torch.cat((q, kv), dim=-1)
            decay = -gd["A_log"].exp() * F.softplus(a.float() + gd["dt_bias"])
            beta = b.float().sigmoid()

        # Convolve all projected channels once, before sharing each Q/K head
        # between two V heads. The three boundary rows are read-only.
        projected = _gdn_conv(q, qkv_bnd, bnd_valid, gd["conv_w"])
        q = _normalize_head(projected[..., :k_dim].unflatten(-1, (n_hk, 128)))
        if mode != "readonly":
            k = _normalize_head(
                projected[..., k_dim : 2 * k_dim].unflatten(-1, (n_hk, 128))
            )
            v = projected[..., 2 * k_dim :].unflatten(-1, (n_hv, 128))
        z = z.unflatten(-1, (n_hv, 128))

        scale = 128.0**-0.5
        # Two V heads share each Q/K head.
        q = q.repeat_interleave(2, dim=2)
        state = None
        if ssm_pool is not None:
            valid = valid_prev & (state_slot > 0)
            state = ssm_pool[state_slot.clamp_min(0).long()].float()  # [c, hv, V, K]
            state = torch.where(valid[:, None, None, None], state, 0.0)

        def read(vectors: torch.Tensor) -> torch.Tensor:
            if state is None:
                return vectors.new_zeros((c, bsz, n_hv, 128))
            return torch.einsum("cshk,chvk->cshv", vectors, state)

        o_s = read(q) * scale
        if mode != "readonly":
            assert k is not None and v is not None
            assert decay is not None and beta is not None
            k = k.repeat_interleave(2, dim=2)
            cg = decay.cumsum(dim=1).transpose(1, 2)  # [c, hv, s]
            grown = cg.exp()[..., None]
            pd = (cg[..., :, None] - cg[..., None, :]).exp().tril(-1)
            eye = torch.eye(bsz, device=q.device)
            kh, qh, vh = (x.transpose(1, 2) for x in (k, q * scale, v))
            b = beta.transpose(1, 2)[..., None]
            lower = (kh @ kh.mT) * b * pd
            two = lower @ lower
            # (I + L)^-1 for a strictly lower 7 x 7 L: the series ends at L^7.
            inverse = (eye - lower) @ (eye + two) @ (eye + two @ two)
            delta = inverse @ ((vh - read(k).transpose(1, 2) * grown) * b)
            intra = ((qh @ kh.mT) * (pd + eye)) @ delta
            o_s = o_s * grown.transpose(1, 2) + intra.transpose(1, 2)

        rows = o_s * torch.rsqrt(o_s.square().mean(-1, keepdim=True) + self.eps)
        out = (rows * gd["norm_w"].float() * z.float().sigmoid()).bfloat16()
        return F.linear(out.flatten(-2), gd["out_proj"])

    def _qsp_hop(
        self,
        hop: int,
        h: torch.Tensor,
        raw_e_a: torch.Tensor,
        u_prev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hv = self.qsp_hops[hop]
        c, bsz, hidden = h.shape
        snd = bsz - 1
        n_snd = c * snd
        # The six senders are positions 0..5; their predictions fill positions
        # 1..6 after the anchor is prepended.
        hq_n = _rmsnorm(h[:, :-1], hv["read_norm_w"], self.eps)
        sender = hq_n.reshape(n_snd, hidden)
        h_q = sender + _mlp(sender, hv["w_read_gd"], hv["read_up_w"])

        core = F.linear(h_q, self.lm_head_core)
        clusters = F.linear(h_q, hv["router_w"]).topk(2).indices
        ids = self.cluster_token_ids[clusters].flatten(1).clamp_min(0).long()
        novel = self.cluster_is_novel[clusters].flatten(1)
        dynamic = self.vocab.scores(h_q, ids)
        dynamic.masked_fill_(~novel, -1.0e9)

        logits = torch.cat((core.float(), dynamic), dim=-1) * hv["beta"]
        probs = logits.softmax(-1).bfloat16().float()
        p_core, p_dyn = probs.split((core.size(-1), ids.size(-1)), dim=-1)
        pred = p_core @ self.emb_core.float()
        pred += self.reduce(self.vocab.expected(p_dyn, ids))
        e_in = torch.cat(
            (raw_e_a[:, None], pred.view(c, snd, hidden).bfloat16()), dim=1
        )

        en_all = F.linear(_rmsnorm(e_in, hv["emb_norm_w"], self.eps), hv["w_en_all"])
        hn_all = F.linear(_rmsnorm(h, hv["state_norm_w"], self.eps), hv["w_hn_all"])

        q, gate_q, context = hn_all.float().chunk(3, dim=-1)
        k, v, adjacent, gate_e, steer = en_all.chunk(5, dim=-1)
        q = q.view(c, bsz, 8, 64)
        k = k.float().view_as(q)
        v = v.float().view_as(q)

        # Keep Tencent's online softmax order, batching all queries that
        # can see each successive key. No future key enters the accumulator.
        agg = torch.zeros_like(q)
        maximum = q.new_full((c, bsz, 8), -1.0e30)
        denom = torch.zeros_like(maximum)
        for j in range(bsz):
            score = (q[:, j:] * k[:, j : j + 1]).sum(-1) * 0.125
            score += self.qsp_alibi[:, j:, j].T
            prev = maximum[:, j:]
            new = torch.maximum(prev, score)
            scale, prob = (prev - new).exp(), (score - new).exp()
            agg[:, j:] = (
                agg[:, j:] * scale[..., None] + prob[..., None] * v[:, j : j + 1]
            )
            denom[:, j:] = denom[:, j:] * scale + prob
            maximum[:, j:] = new
        prefix = (agg / denom[..., None]).flatten(-2)
        gate = torch.sigmoid(gate_q + gate_e.float() + hv["gate_bias"])
        u_next = gate * (prefix + adjacent.float())
        if hop > 0:
            assert u_prev is not None
            u_next = hv["rec_bias"].sigmoid() * u_prev + u_next
        u_mod = (u_next * (1.0 + context.tanh())).bfloat16()
        steer_in = torch.cat((steer, u_next.bfloat16()), dim=-1)
        wproj = F.linear(u_mod, hv["write_proj"])
        rms = _rms(h, min_variance=1e-30)
        h_wb = (h.float() + rms * hv["write_scale"] * wproj.float()).to(torch.bfloat16)
        q_steer = F.linear(steer_in, hv["steer_out"])
        return h_wb, e_in, u_next, q_steer

    @torch.no_grad()
    def forward_draft_step(
        self,
        *,
        anc_tok: torch.Tensor,
        anc_pos: torch.Tensor,
        valid_prev: torch.Tensor,
        h_prev: torch.Tensor,
        aux_prev: torch.Tensor,
        qsa_sel_positions: dict[int, torch.Tensor],
        qsa_sel_counts: dict[int, torch.Tensor],
        qsa_kv_reader: Callable[
            [int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
        ],
        gdn_ssm_pools: dict[int, torch.Tensor],
        gdn_state_slots: dict[int, torch.Tensor],
        gdn_bnd_x: dict[int, torch.Tensor],
        gdn_bnd_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._packed:
            raise RuntimeError("DSpine2 draft model is not packed/bound.")
        c = anc_tok.shape[0]
        bsz = self.num_proposals
        hidden = self.hidden_size
        eps = self.eps
        n_rows = c * bsz

        # Entry and five-layer target context.
        raw_e_a = self.vocab.take(self.vocab.embed, anc_tok)
        aux_cat = _rmsnorm(aux_prev, self.aux_norm_w5, eps).reshape(c, 5 * hidden)
        aux_cat = torch.where(valid_prev[:, None], aux_cat, 0.0)
        aux_lat = F.silu(F.linear(aux_cat, self.aux_down_w).float()).to(torch.bfloat16)
        h_fused = (h_prev.float() + F.linear(aux_lat, self.aux_up_w).float()).to(
            torch.bfloat16
        )
        mtp_e = _rmsnorm(raw_e_a, self.mtp_ew, eps)
        si_e = _rmsnorm(raw_e_a, self.si_ew, eps)
        h_mtp = _rmsnorm(h_fused, self.mtp_hw, eps)
        h_si = _rmsnorm(h_fused, self.si_hw, eps)
        h_mtp = torch.where(valid_prev[:, None], h_mtp, 0.0)
        h_si = torch.where(valid_prev[:, None], h_si, 0.0)
        mtp_delta = F.linear(torch.cat((mtp_e, h_mtp), dim=-1), self.mtp_eh_w)
        si_lat = F.silu(
            F.linear(torch.cat((si_e, h_si), dim=-1), self.si_down_w).float()
        ).to(torch.bfloat16)
        tail_delta = (
            torch.bmm(si_lat.view(c, 6, 512).transpose(0, 1), self.si_up)
            .transpose(0, 1)
            .contiguous()
        )

        anc_rms = _rms(raw_e_a, min_variance=1e-6)
        taps6 = torch.cat((aux_prev, h_prev[:, None]), dim=1)
        taps6 = taps6 * valid_prev[:, None, None]
        base_ctx = F.linear(taps6.reshape(c, 6 * hidden), self.ctx_proj_w)
        res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), self.probs_5x6_t).permute(
            2, 0, 1
        )
        raw_ctx_5 = (base_ctx.unsqueeze(0) + res_ctx_5).contiguous().view(5 * c, hidden)
        ctx5_n = _rmsnorm(raw_ctx_5, self.ctx_norm_w, eps).view(5, c, hidden)
        all_ctx_deltas = torch.bmm(ctx5_n, self.w_ctx_inject_5_t)

        anchor = torch.where(valid_prev[:, None], raw_e_a + mtp_delta, raw_e_a)
        slot_emb = self.si_embed.float()
        slots = torch.where(
            valid_prev[:, None, None], slot_emb + tail_delta.float(), slot_emb
        )
        tail = (anc_rms[:, None] * slots).bfloat16()
        h = torch.cat((anchor[:, None], tail), dim=1)

        q_steer = u_spine = e_in_last = None
        for li, lp in enumerate(self.layers):
            h = torch.where(
                valid_prev[:, None, None], h + all_ctx_deltas[li, :, None], h
            )
            hn = _rmsnorm(h, lp["in_norm_w"], eps)
            ak = F.linear(hn, lp["attn_conv_proj"])
            hn_conv = _sublayer_conv(hn, ak, lp["attn_conv_base"], 0)
            ao, qsa_stats = self._qsa_attention(
                lp,
                hn_conv,
                q_steer,
                anc_pos,
                qsa_sel_positions,
                qsa_sel_counts,
                qsa_kv_reader,
            )
            gd = lp["gdn"]
            if gd is None:
                if self.tp_size > 1:
                    ao = self.reduce(ao)
            else:
                target_lid = gd["target_lid"]
                qkv_bnd = F.linear(
                    gdn_bnd_x[target_lid],
                    gd["w_q"] if gd["mode"] == "readonly" else gd["w_qkv_bnd"],
                )
                go = self._gdn_reader(
                    lp,
                    hn_conv,
                    q_steer,
                    qkv_bnd,
                    gdn_bnd_valid,
                    gdn_ssm_pools.get(target_lid),
                    gdn_state_slots[target_lid],
                    valid_prev,
                )
                s_lat = F.linear(qsa_stats, gd["gate_s_down_w"])
                if self.tp_size > 1:
                    # Reduce both projections and the gate statistics together.
                    partial = torch.cat(
                        (
                            ao.view(n_rows, hidden).float(),
                            go.view(n_rows, hidden).float(),
                            s_lat,
                        ),
                        dim=1,
                    )
                    merged = self.reduce(partial)
                    ao_part, go_part, s_lat = merged.split(
                        (hidden, hidden, s_lat.shape[1]), dim=1
                    )
                    ao = ao_part.bfloat16().view(c, bsz, hidden)
                    go = go_part.bfloat16().view(c, bsz, hidden)
                s_lat = s_lat + gd["gate_s_down_b"]
            ao = ao + F.linear(
                F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"]
            )
            if gd is not None:
                lat_g = F.silu(
                    F.linear(
                        hn_conv.reshape(n_rows, hidden), gd["gate_h_down_w"]
                    ).float()
                    + s_lat
                ).to(torch.bfloat16)
                dyn_g = F.linear(lat_g, gd["gate_up_w"]).view(c, bsz, hidden)
                th = torch.tanh(dyn_g.float())
                gated = (go * (gd["gate_base_scale"][None] + 0.5 * th)).to(
                    torch.bfloat16
                )
                ao = (ao + gated).to(torch.bfloat16)

            h = h + _sublayer_conv(ao, ak, lp["attn_conv_base"], 1)
            hn = _rmsnorm(h, lp["post_norm_w"], eps)
            mk = F.linear(hn, lp["mlp_conv_proj"])
            hn_conv = _sublayer_conv(hn, mk, lp["mlp_conv_base"], 0)
            mo = self.reduce(_mlp(hn_conv, lp["mlp_w_gu"], lp["mlp_down"]))
            h = h + _sublayer_conv(mo, mk, lp["mlp_conv_base"], 1)
            if li < len(self.qsp_hops):
                h, e_in_last, u_spine, q_steer = self._qsp_hop(li, h, raw_e_a, u_spine)

        h_raw = _rmsnorm(h, self.final_norm_w, eps)
        k = self.shape.pass1_topk
        p1_cand_ids = self.vocab.topk(h_raw.reshape(n_rows, hidden), k)
        p1_cand_ids = p1_cand_ids.view(c, bsz, k)

        # Greedy CausalTailCorrector walk.
        cur_tok = anc_tok.long()
        out_toks = torch.empty((c, bsz), device=anc_tok.device, dtype=torch.int64)
        k_tail = torch.empty(
            (c, 16, bsz, 128), device=anc_tok.device, dtype=torch.float32
        )
        v_tail = torch.empty_like(k_tail)
        # The b8 checkpoint always runs four QSP hops before the tail.
        assert e_in_last is not None and u_spine is not None
        spine = _rmsnorm(u_spine.bfloat16(), self.spine_norm_w, eps)
        for s in range(bsz):
            e = self.vocab.take(self.vocab.embed, cur_tok)
            w = self.vocab.take(self.vocab.head, cur_tok)
            diff = _rmsnorm(e - e_in_last[:, s], self.innov_norm_w, eps)
            innov = torch.cat((diff, spine[:, s]), dim=-1)
            in_lat = F.silu(F.linear(innov, self.innov_down_w).float()).bfloat16()
            h_base = h_raw[:, s] + F.linear(in_lat, self.innov_up_w)
            cat = torch.cat(
                (
                    _rmsnorm(h_base, self.tail_hn_w, eps),
                    _rmsnorm(e, self.tail_en_w, eps),
                    _rmsnorm(w, self.tail_ln_w, eps),
                ),
                dim=-1,
            )

            m = h_base + _mlp(cat, self.tail_w_gu, self.tail_down_w)
            mn = _rmsnorm(m, self.tail_pfx_norm_w, eps)
            qkv = F.linear(mn, self.tail_w_qkv).view(c, 3, 16, 128).float()
            q_t, k_t, v_t = qkv.unbind(1)
            k_tail[:, :, s] = k_t
            v_tail[:, :, s] = v_t
            scores = torch.einsum("chd,chjd->chj", q_t, k_tail[:, :, : s + 1]) * (
                128.0**-0.5
            )
            probs = (scores + self.tail_alibi[:, s, : s + 1]).softmax(-1)
            ao_t = (
                torch.einsum("chj,chjd->chd", probs, v_tail[:, :, : s + 1])
                .flatten(1)
                .bfloat16()
            )
            x = m + F.linear(ao_t, self.tail_pfx_o_w)
            cids = p1_cand_ids[:, s].long()
            scores = self.vocab.scores(x, cids)
            cur_tok = cids.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)
            out_toks[:, s] = cur_tok

        return out_toks, p1_cand_ids
