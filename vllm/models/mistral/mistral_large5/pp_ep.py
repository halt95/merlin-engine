# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk pipeline + expert parallel plan: TP2 x PP2 + EP.

Merlin-owned. The model code keeps its upstream PP hooks (``make_layers`` over
the 40 fused mixer blocks, the 3-stream wide residual carried across the stage
boundary as one ``[tokens, streams * hidden]`` intermediate tensor); this
module holds the layout rules, the stage split, the expert placement and the
per-card memory plan, so the model file only needs small hooks.

Layout (operator's target, the Nemotron Super VL ``svl-quad-3090`` shape):

* TP2 inside each NVLinked pair, PP2 across the pairs (PCIe), EP on: each
  stage's 512 routed experts split 256 + 256 over its two TP ranks (the EP
  group is the stage's TP group, DP=1), N stays whole (4096) per expert;
* stage split over the 40 blocks (72 sublayers): **20 + 20**. Both stages then
  hold 4 sparse-attention + 16 GDP blocks (the packed hybrid row keeps the same
  4:1 state-to-attention ratio on every stage), 14 MoE + 2 dense FFN blocks;
* stage 0 adds the embedding (and the vision tower once ported); the last
  stage adds the readout, final norm, lm_head, a second embedding copy for the
  MTP drafter (``spec_decode_needs_target_embed``) and the MTP layer with its
  own sparse-attention KV.

Everything here is pure Python over config values and checkpoint header
metadata (name, dtype, shape): no weights and no device are touched.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import regex as re

NUM_RESIDUAL_STREAMS_KEY = "hidden_states"
# The admitted PP/EP layouts; anything else stays refused (MERLIN_NEMOCHONK_PP_EP=1
# admits it for a validation row only). TP2 x PP2 is the 4-card lane; TP2 x PP4
# and TP4 x PP2 are Flash-Next's octo (8-card) layouts, 4 and 2 stages, EP on
# each stage's whole TP group. TP1 x PP3 is three cards and TP1 x PP4 is four:
# expert parallel is a size-1 group at TP1, so each is the same layout with or
# without the switch.
ADMITTED_PP_EP_LAYOUTS = (
    (2, 2, True),
    (2, 4, True),
    (4, 2, True),
    (1, 3, False),
    (1, 3, True),
    (1, 4, False),
    (1, 4, True),
)  # (tp, pp, expert_parallel)
# Block counts per stage, by PP size: the split with the lightest heaviest card
# (header sizes, pp_ep.stage_memory_plan; searched over every split): 20+20
# for PP2 at TP2 and TP4, 10 x 4 for PP4 at TP2 (two attention + eight GDP
# blocks on every stage). PP3 14,14,12: 9 / 11 / 8 MoE blocks (+ the MTP bank on
# the last stage) and 3 / 3 / 2 attention layers (+ the MTP attention layer on
# the last stage), so every stage holds 3 attention KV layers; vLLM's own even
# split would be 13,14,13 (4 attention KV layers on the last stage).
DEFAULT_PARTITION = {2: (20, 20), 3: (14, 14, 12), 4: (10, 10, 10, 10)}
# What bounds the tensor parallel size (config values of the checkpoint): the
# 16 sparse-attention and vision heads, the 24 GDP heads, the 4096-wide experts
# and shared experts. TP must divide all of them: 1, 2, 4, 8.
TP_DIVIDES = {
    "sparse-attention heads": 16,
    "vision heads": 16,
    "GDP heads": 24,
    "expert width": 4096,
    "dense FFN width": 12288,
}

DTYPE_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
}

# Sparse attention KV per token per attention layer on every TP rank (the
# single KV head is replicated): K 256 + V 256 E4M3 + 4 fp32 scales = 528 B,
# plus the indexer row (128 E4M3 + 4-byte scale) = 132 B (KERNEL-TABLE.md).
ATTN_KV_BYTES_PER_TOKEN = 528
INDEXER_BYTES_PER_TOKEN = 132

_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT = re.compile(r"(?:^|\.)experts\.(\d+)\.")
# The router gate only (layers.N.gate.weight, mtp_layers.N.gate.weight, ...mlp.gate.weight). A bare suffix test on "gate.weight" also
# matched the GDP output gate wo_gate.weight, which the engine splits by TP inside wqkv_gate (nvidia/gdp.py).
_ROUTER_GATE = re.compile(r"(?:^|\.)gate\.weight$")
_VISION = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


# ----------------------------------------------------------------- layout


def layout_key(tp: int, pp: int, ep: bool) -> tuple[int, int, bool]:
    return (int(tp), int(pp), bool(ep))


def tp_problems(tp: int) -> list[str]:
    """What the checkpoint's shapes do not divide at tensor parallel size ``tp``
    (empty when every TP-split dimension divides)."""
    if tp < 1:
        return [f"TP{tp} is not a size"]
    return [
        f"{what} ({n}) are not divisible by TP{tp}"
        for what, n in TP_DIVIDES.items()
        if n % tp
    ]


def check_layout(tp: int, pp: int, ep: bool) -> str | None:
    """None when (tp, pp, ep) is a layout the port serves; else the reason.

    Tensor parallel alone (PP1, no EP) is the validated text path at any TP
    that divides the heads (1, 2, 4, 8). The PP/EP layouts implemented are
    ``ADMITTED_PP_EP_LAYOUTS`` (TP2 x PP2, TP2 x PP4, TP4 x PP2, each + EP, plus
    TP1 x PP3 and TP1 x PP4); PP without EP at TP2 and up, EP without PP and other sizes stay refused until they have
    their own box rows.
    """
    key = layout_key(tp, pp, ep)
    if pp == 1 and not ep:
        problems = tp_problems(tp)
        if problems:
            return "; ".join(problems)
        return None
    if key in ADMITTED_PP_EP_LAYOUTS:
        return None
    what = []
    if pp > 1:
        what.append(f"pipeline parallel PP{pp}")
    if ep:
        what.append("expert parallel")
    return (
        f"{' + '.join(what)} at TP{tp} is not validated; the implemented "
        "PP/EP layouts are TP2 x PP2, TP2 x PP4 and TP4 x PP2, each + EP, "
        "plus TP1 x PP3 and TP1 x PP4"
    )


# ------------------------------------------------------------ stage split


def block_kinds(pattern: str) -> list[tuple[str, str]]:
    """(mixer, ffn) per fused block: mixer 'M' GDP or '*' attention, ffn 'E' MoE,
    '-' dense or '' none (same grouping as ``parse_hybrid_layer_pattern``)."""
    blocks: list[tuple[str, str]] = []
    for idx, sym in enumerate(pattern):
        if sym in "M*":
            blocks.append((sym, ""))
        elif sym in "E-" and blocks and blocks[-1][1] == "":
            blocks[-1] = (blocks[-1][0], sym)
        else:
            raise ValueError(f"bad symbol {sym!r} at {idx} in {pattern!r}")
    return blocks


def sublayer_blocks(pattern: str) -> list[int]:
    out, block = [], -1
    for sym in pattern:
        if sym in "M*":
            block += 1
        out.append(block)
    return out


def parse_partition(value: str | None, num_blocks: int, pp: int) -> tuple[int, ...]:
    """The per-stage block counts: VLLM_PP_LAYER_PARTITION if set (validated as
    ``get_pp_indices`` does), else Merlin's default for this PP size."""
    if value:
        try:
            counts = tuple(int(x) for x in value.split(","))
        except ValueError as err:
            raise ValueError(
                f"VLLM_PP_LAYER_PARTITION={value!r} is not integers"
            ) from err
        if len(counts) != pp or sum(counts) != num_blocks or min(counts) <= 0:
            raise ValueError(
                f"VLLM_PP_LAYER_PARTITION={value!r}: NemoChonk needs {pp} positive "
                f"block counts summing to {num_blocks} (72 sublayers fuse into "
                f"{num_blocks} blocks; the default is "
                f"{','.join(map(str, DEFAULT_PARTITION.get(pp, ())))})"
            )
        return counts
    if pp == 1:
        return (num_blocks,)
    if pp not in DEFAULT_PARTITION or sum(DEFAULT_PARTITION[pp]) != num_blocks:
        raise ValueError(f"no NemoChonk default partition for PP{pp}/{num_blocks}")
    return DEFAULT_PARTITION[pp]


def stage_ranges(counts: Sequence[int]) -> list[tuple[int, int]]:
    """[start, end) block range per stage."""
    out, start = [], 0
    for c in counts:
        out.append((start, start + c))
        start += c
    return out


@dataclass
class StageContents:
    stage: int
    start: int
    end: int
    attention: int = 0
    gdp: int = 0
    moe: int = 0
    dense: int = 0
    first: bool = False
    last: bool = False

    @property
    def blocks(self) -> int:
        return self.end - self.start


def stage_contents(pattern: str, counts: Sequence[int]) -> list[StageContents]:
    kinds = block_kinds(pattern)
    out = []
    ranges = stage_ranges(counts)
    for stage, (start, end) in enumerate(ranges):
        sc = StageContents(
            stage, start, end, first=stage == 0, last=stage == len(ranges) - 1
        )
        for mixer, ffn in kinds[start:end]:
            sc.attention += mixer == "*"
            sc.gdp += mixer == "M"
            sc.moe += ffn == "E"
            sc.dense += ffn == "-"
        out.append(sc)
    return out


def stage_of_block(block: int, counts: Sequence[int]) -> int:
    for stage, (start, end) in enumerate(stage_ranges(counts)):
        if start <= block < end:
            return stage
    raise IndexError(f"block {block} outside {sum(counts)} blocks")


def checkpoint_stages(
    name: str,
    pattern: str,
    counts: Sequence[int],
    *,
    mtp: bool,
) -> frozenset[int]:
    """The PP stages that load a consolidated checkpoint tensor.

    ``tok_embeddings`` loads on stage 0 and, with the MTP drafter, also on the
    last stage (the drafter's input embedding); trunk sublayers load on the
    stage that owns their block; the readout, final norm and lm_head on the
    last stage; ``mtp_*`` on the last stage when the drafter is on (else
    nowhere); the vision tower on stage 0.
    """
    last = len(counts) - 1
    if name.startswith(_VISION):
        return frozenset({0})
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return frozenset({0, last} if mtp else {0})
    if name in ("norm.weight", "output.weight", "wide_residual_readout.read_logit"):
        return frozenset({last})
    if name.startswith("mtp_"):
        return frozenset({last}) if mtp else frozenset()
    match = _LAYER.match(name)
    if match is None:
        raise KeyError(f"unplaced checkpoint tensor {name!r}")
    block = sublayer_blocks(pattern)[int(match.group(1))]
    return frozenset({stage_of_block(block, counts)})


# --------------------------------------------------------- expert placement


def expert_placement(
    num_experts: int, ep_size: int, strategy: str = "linear"
) -> list[list[int]]:
    """Global expert ids held by each EP rank, from vLLM's own
    ``determine_expert_map`` (the map the FusedMoE weight loader uses to skip
    non-local experts and Marlin uses to route)."""
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
    )

    out = []
    for rank in range(ep_size):
        local, expert_map, _ = determine_expert_map(
            ep_size, rank, num_experts, strategy
        )
        if expert_map is None:
            out.append(list(range(num_experts)))
            continue
        ids = [g for g in range(num_experts) if int(expert_map[g]) >= 0]
        assert len(ids) == local, (rank, len(ids), local)
        # Local slot k must hold global id ids[k] in order.
        assert [int(expert_map[g]) for g in ids] == list(range(local))
        out.append(ids)
    return out


def check_expert_cover(placement: Sequence[Sequence[int]], num_experts: int) -> None:
    seen: dict[int, int] = {}
    for rank, ids in enumerate(placement):
        for g in ids:
            if g in seen:
                raise AssertionError(f"expert {g} on ranks {seen[g]} and {rank}")
            seen[g] = rank
    missing = sorted(set(range(num_experts)) - set(seen))
    if missing:
        raise AssertionError(f"experts with no rank: {missing[:8]}")


def marlin_ep_problems(
    *, latent: int = 768, expert_hidden: int = 4096, tp: int = 2, ep: bool = True
) -> list[str] | None:
    """Marlin MXFP4 tile check for the local expert GEMMs, through the sm_86
    kernel module of KERNEL-TABLE.md row 11 (``vllm.merlin.nemochonk.
    moe_mxfp4_marlin_sm86.check_marlin_mxfp4_moe_shape``).
    Under EP each expert keeps N whole; without EP TP splits N. Returns None
    when that module is not in this tree yet."""
    try:
        from vllm.merlin.nemochonk.moe_mxfp4_marlin_sm86 import (
            check_marlin_mxfp4_moe_shape,
        )
    except ImportError:
        return None
    n_local = expert_hidden if ep else expert_hidden // tp
    return check_marlin_mxfp4_moe_shape(n_local, latent, 1)


# ------------------------------------------------------------- memory plan


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def tensor_bytes_per_card(
    name: str, dtype: str, shape: Sequence[int], *, tp: int, ep_size: int
) -> float:
    """Bytes one card holds for a checkpoint tensor at TP ``tp`` with routed
    experts split over ``ep_size`` ranks (1 = no EP, TP splits N instead).

    Served precision: BF16 trunk from the stored BF16 weights, so the F32
    ``qscale_weight`` MXFP8 fake-quant scales are dropped; packed MXFP4 experts
    stay U8. Replicated on every rank: norms, wide-residual logits, the router,
    the latent down/up projections, the sparse-attention K/V (1 KV head), the
    indexer and the GDP per-head scalars' norms. Everything else splits by TP.
    """
    if name.endswith(".qscale_weight") or name.endswith(".qscale_act"):
        return 0.0
    nbytes = _numel(shape) * DTYPE_BYTES[dtype]
    if _EXPERT.search(name):
        # One expert's tensor: held whole by its EP rank (probability 1/ep),
        # or N-split by TP without EP.
        return nbytes / ep_size if ep_size > 1 else nbytes / tp
    replicated = (
        len(shape) <= 1
        or ".indexer." in name
        or _ROUTER_GATE.search(name)
        or name.endswith("router_biases")
        or "routed_expert_down_proj" in name
        or "routed_expert_up_proj" in name
        or name.endswith(("_norm.weight", "norm.weight"))
        or "_connection." in name
    )
    if replicated:
        return float(nbytes)
    # Sparse attention: 1 KV head of dim 256 is replicated under TP.
    if re.search(r"attention\.w[kv]\.weight$", name) and int(shape[0]) == 256:
        return float(nbytes)
    return nbytes / tp


@dataclass
class StagePlan:
    stage: int
    contents: StageContents
    weight_bytes: float = 0.0
    parts: dict[str, float] = field(default_factory=dict)
    kv_bytes_per_token: int = 0
    attn_layers_with_kv: int = 0
    gdp_state_bytes_per_seq: int = 0
    # The RecoverSSM replay record each GDP page also holds under --use-replayssm
    # (``gdp_replay_bytes``); kept apart so ``gdp_state_bytes_per_seq`` is unchanged.
    gdp_replay_bytes_per_seq: int = 0

    def add(self, part: str, nbytes: float) -> None:
        self.weight_bytes += nbytes
        self.parts[part] = self.parts.get(part, 0.0) + nbytes


def _part_of(name: str) -> str:
    if name.startswith(_VISION):
        return "vision"
    if name.startswith("mtp_"):
        return "mtp"
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "embed"
    if name == "output.weight":
        return "lm_head"
    if _EXPERT.search(name):
        return "experts"
    return "trunk"


def gdp_state_bytes(
    *,
    key_heads: int = 24,
    key_dim: int = 128,
    value_heads: int = 24,
    value_dim: int = 64,
    householder: int = 3,
    conv_kernel: int = 4,
    num_spec: int = 3,
    tp: int = 2,
    conv_bytes: int = 2,
    ssm_bytes: int = 4,
) -> int:
    """One GDP layer's per-sequence state on one TP rank (shapes as
    ``MistralGDPAttention.state_shape``): FP32 recurrent [Hv/tp, Dv, Dk] plus
    the conv window over q, the Householder keys and values."""
    k = key_heads * key_dim
    v = value_heads * value_dim
    conv_dim = k + householder * (k + v)
    conv = (conv_dim // tp) * (conv_kernel - 1 + num_spec) * conv_bytes
    ssm = (value_heads // tp) * value_dim * key_dim * ssm_bytes
    return conv + ssm


def gdp_replay_bytes(
    *,
    value_heads: int = 24,
    key_dim: int = 128,
    value_dim: int = 64,
    householder: int = 3,
    num_spec: int = 3,
    tp: int = 2,
) -> int:
    """One GDP layer's RecoverSSM replay record per sequence on one TP rank
    (``gdp_recoverssm.recoverssm_bytes_per_request``: 110,784 B at TP2, 55,392 B
    at TP4 for K=3). It joins the state page when the GDP layers run
    RecoverSSM; ``gdp_state_bytes`` does not include it."""
    from vllm.models.mistral.mistral_large5.gdp_recoverssm import gdp_replay_width

    return (value_heads // tp) * (num_spec + 1) * gdp_replay_width(
        householder, key_dim, value_dim
    ) * 4


def stage_memory_plan(
    tensors: Mapping[str, tuple[str, Sequence[int]]],
    pattern: str,
    *,
    tp: int = 2,
    pp: int = 2,
    ep: bool = True,
    partition: str | None = None,
    mtp: bool = True,
    vision: bool = True,
    num_spec: int = 3,
    host_embed: bool = False,
) -> list[StagePlan]:
    """Per-card weight bytes and KV/state rates for each PP stage, from the
    checkpoint header metadata ``{name: (dtype, shape)}``. ``host_embed``
    leaves the embedding tables out (they live in pinned host memory when
    VLLM_HOST_EMBED_TABLE is on, the default for NemoChonk)."""
    counts = parse_partition(partition, len(block_kinds(pattern)), pp)
    contents = stage_contents(pattern, counts)
    plans = [StagePlan(sc.stage, sc) for sc in contents]
    ep_size = tp if ep else 1
    for name, (dtype, shape) in tensors.items():
        if name.startswith(_VISION) and not vision:
            continue
        if host_embed and _part_of(name) == "embed":
            continue
        nbytes = tensor_bytes_per_card(name, dtype, shape, tp=tp, ep_size=ep_size)
        for stage in checkpoint_stages(name, pattern, counts, mtp=mtp):
            plans[stage].add(_part_of(name), nbytes)
    per_layer_kv = ATTN_KV_BYTES_PER_TOKEN + INDEXER_BYTES_PER_TOKEN
    state = gdp_state_bytes(num_spec=num_spec if mtp else 0, tp=tp)
    replay = gdp_replay_bytes(num_spec=num_spec, tp=tp) if mtp else 0
    for plan in plans:
        layers = plan.contents.attention + (1 if (mtp and plan.contents.last) else 0)
        plan.attn_layers_with_kv = layers
        plan.kv_bytes_per_token = layers * per_layer_kv
        plan.gdp_state_bytes_per_seq = plan.contents.gdp * state
        if mtp:
            plan.gdp_replay_bytes_per_seq = plan.contents.gdp * replay
    return plans


def intermediate_width(hidden_size: int, num_streams: int) -> int:
    """Columns of the one PP intermediate tensor: every residual stream."""
    return hidden_size * num_streams


def env_partition() -> str | None:
    return os.environ.get("VLLM_PP_LAYER_PARTITION") or None


def default_partition_env(num_blocks: int, pp: int) -> str | None:
    """The VLLM_PP_LAYER_PARTITION value that makes ``make_layers`` build
    Merlin's default split for this PP size, or None when nothing has to be
    set: the variable is already set, there is no Merlin default, or the
    engine's own even split is the default (PP2: 20,20)."""
    if env_partition() or pp not in DEFAULT_PARTITION:
        return None
    default = DEFAULT_PARTITION[pp]
    if sum(default) != num_blocks:
        return None
    from vllm.distributed.utils import get_pp_indices

    bounds = (get_pp_indices(num_blocks, r, pp) for r in range(pp))
    even = tuple(end - start for start, end in bounds)
    return None if even == default else ",".join(map(str, default))


def stage_split_problem(
    num_blocks: int, rank: int, pp: int, planned: Sequence[int] | None = None
) -> str | None:
    """None when the block range ``make_layers`` gives PP rank ``rank`` is the
    one the memory plan and the KV groups assume (``parse_partition``); else
    the reason. The default of PP3 differs from vLLM's even split, so a rank
    that did not see the default (another node, a cached environment) would
    build different layers than the plan sized. ``planned`` is the split the
    engine chose, carried in the config; without it, this process's own."""
    from vllm.distributed.utils import get_pp_indices

    counts = tuple(planned or parse_partition(env_partition(), num_blocks, pp))
    want = stage_ranges(counts)[rank]
    got = tuple(get_pp_indices(num_blocks, rank, pp))
    if got == want:
        return None
    default = ",".join(map(str, counts))
    return (
        f"PP rank {rank} of {pp} would build blocks {got[0]}-{got[1] - 1} but "
        f"the NemoChonk plan is blocks {want[0]}-{want[1] - 1}; set "
        f"VLLM_PP_LAYER_PARTITION={default} on every node"
    )


def _compositions(total: int, parts: int):
    """Every way to write ``total`` as ``parts`` positive integers, in order."""
    if parts == 1:
        yield (total,)
        return
    for first in range(1, total - parts + 2):
        for rest in _compositions(total - first, parts - 1):
            yield (first, *rest)


def partition_search(
    tensors: Mapping[str, tuple[str, Sequence[int]]],
    pattern: str,
    *,
    tp: int,
    pp: int,
    ep: bool,
    mtp: bool = True,
    vision: bool = True,
    host_embed: bool = False,
) -> list[tuple[float, tuple[int, ...]]]:
    """Every split of the blocks over ``pp`` stages as (heaviest stage's weight
    bytes per card, block counts), lightest first. Weights come from one
    ``stage_memory_plan`` with a stage per block: the first stage's tower and
    embedding and the last stage's head, MTP layer and embedding copy are
    taken out of their blocks and added to the stage that holds them."""
    n = len(block_kinds(pattern))
    singles = stage_memory_plan(
        tensors,
        pattern,
        tp=tp,
        pp=n,
        ep=ep,
        partition=",".join(["1"] * n),
        mtp=mtp,
        vision=vision,
        host_embed=host_embed,
    )
    first_extra = sum(singles[0].parts.get(k, 0.0) for k in ("vision", "embed"))
    last_extra = sum(singles[-1].parts.get(k, 0.0) for k in ("lm_head", "mtp", "embed"))
    blocks = [p.weight_bytes for p in singles]
    blocks[0] -= first_extra
    blocks[-1] -= last_extra
    prefix = [0.0]
    for w in blocks:
        prefix.append(prefix[-1] + w)
    out = []
    for counts in _compositions(n, pp):
        weights, start = [], 0
        for stage, count in enumerate(counts):
            w = prefix[start + count] - prefix[start]
            if stage == 0:
                w += first_extra
            if stage == pp - 1:
                w += last_extra
            weights.append(w)
            start += count
        out.append((max(weights), counts))
    out.sort()
    return out


def describe(plans: Iterable[StagePlan]) -> str:
    gib = 2**30
    lines = []
    for p in plans:
        c = p.contents
        parts = ", ".join(f"{k} {v / gib:.2f}" for k, v in sorted(p.parts.items()))
        lines.append(
            f"stage {p.stage} blocks {c.start}-{c.end - 1} ({c.attention} attn, "
            f"{c.gdp} GDP, {c.moe} MoE, {c.dense} dense): weights "
            f"{p.weight_bytes / gib:.2f} GiB/card [{parts}]; KV "
            f"{p.kv_bytes_per_token} B/token/card ({p.attn_layers_with_kv} attn "
            f"layers); GDP state {p.gdp_state_bytes_per_seq / 2**20:.1f} MiB/seq/card"
            + (
                f" (+ replay {p.gdp_replay_bytes_per_seq / 2**20:.1f})"
                if p.gdp_replay_bytes_per_seq
                else ""
            )
        )
    return "\n".join(lines)
