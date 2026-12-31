# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""What each model family needs on a card: one set of facts per family, shared by its variants.

gpu_plan.py calculates from them, gpu_plan_compare.py holds the result against every written profile. All sizes are GiB per card.
``taken`` is, for every pipeline stage, all of a card that isn't KV, with the 524 MiB that must stay free: the weights by part (added
up from the headers of the published packs) and what the engine needs to work (from the readings behind the profiles).
Muse's facts are in muse_rows.py, its switches in muse_speed.py."""

from __future__ import annotations

import dataclasses
from typing import Callable

GIB = 1 << 30
FLOOR = 524 / 1024
M1, K256 = 1 << 20, 1 << 18


@dataclasses.dataclass(frozen=True)
class Facts:
    layers: int
    #: (TP, PP) by number of cards, the first that fits is taken; ``no_p2p``: where cards without P2P take others
    layouts: dict[int, tuple[tuple[int, int], ...]]
    #: (tp, pp, split, requests at once, card GiB, few) -> GiB of each stage; None: this layout has no figure. ``few``: the settings for little memory
    taken: Callable[..., tuple[float, ...] | None]
    #: (tokens, tp, split) -> KV blocks one request holds; None: not recorded for this length
    request: Callable[..., int | None]
    #: (tp, split) -> bytes of one KV block on each stage, or one size for all; not recorded: the pool is counted in MiB
    block: Callable[..., tuple[int, ...]] = lambda tp, split: (1 << 20,)
    context: int = K256
    least: int = 1 << 17  # the shortest context worth starting
    seats: int = 8
    usable: float = 1.0  # the share of the card the engine may fill
    no_p2p: dict[int, tuple[tuple[int, int], ...]] = dataclasses.field(default_factory=dict)
    few: Callable[[int, int], tuple[int, int]] | None = None  # (tp, pp) -> requests at once and longest context with the settings for little memory
    #: (TP, PP, GB of the class) -> the pool read on such a setup, where the calculation gives more
    read: dict[tuple[int, int, int], float] = dataclasses.field(default_factory=dict)
    needs_p2p: tuple[str, ...] = ()  # speed switches that do nothing or fail on cards without P2P
    needs_sm86: tuple[str, ...] = ()  # speed switches whose kernels exist for the RTX 30 generation only


SEAT = 0.05  # per request above 8: 16 more took 0.8 GiB on two RTX 3090 (Qwen4, 12-13)


def _by_part(body: float, layers: int, first: float, last: float, work: Callable[[int, int], float | None], seat: float = 0) -> Callable[..., tuple[float, ...] | None]:
    """``body``: all layers; ``first``: the vision tower, whole on every card of the first stage; ``last``: lm_head and drafter."""

    def taken(tp, pp, split, seats, gib, few=False):
        if (more := work(tp, pp)) is None:
            return None
        stages = [body * n / layers / tp + more + seat * max(seats - 8, 0) for n in split]
        stages[0] += first
        stages[-1] += last / tp
        return tuple(stages)

    return taken


def _pages(every: int) -> Callable[..., tuple[int]]:
    """A block holds 4,096 tokens of the full-attention layers of the stage that has the most (every fourth layer, and the drafter's
    one on the last stage), but at least of a third of its other layers: 2 MiB per KV head, 2 heads split over TP, and 0.25 MiB."""

    def block(tp, split):
        most, first = 0, 0
        for i, n in enumerate(split):
            full = sum(x % 4 == 3 for x in range(first, first + n)) + (i == len(split) - 1)
            most, first = max(most, full, -(-(n - full) // 3)), first + n
        return (most * (17 if tp == 1 else 9) << 18,)

    return block


def _requests(sizes: dict[tuple[int, int], int]) -> Callable[..., int | None]:
    """(tokens, TP) -> blocks, as the engine counted them; TP 0: the same on every layout."""
    return lambda n, tp, split: sizes.get((n, tp), sizes.get((n, 0)))


def _hy4(tp, pp, split, seats, gib, few=False):
    """Experts 72.07 and the other layers 7.66 GiB, lm_head 0.69; vision and drafter are in the work. Four 24 GB cards keep 2.59 GiB of
    experts per card in host RAM; from 44 GiB on all are on the cards. Eight cards: read by a user."""
    work = {(2, 2): 4.82, (4, 2): 6.23, (4, 1): 4.73}
    got = _by_part(79.73, 42, 0, 0.69, lambda tp, pp: work.get((tp, pp)))(tp, pp, split, 8, gib)
    return tuple(x - 2.59 for x in got) if got and gib < 40 and tp * pp == 4 else got


# NemoChonk per card and stage, by the engine's own plan over the checkpoint's header. Whole model: experts 44.63 GiB, the other layers 6.31,
# vision 3.11, drafter 1.74, lm_head 1.50. _8BIT: with the 8-bit trunk (W8A16_TRUNK), which the two tightest layouts start with.
NEMO_WEIGHTS = {
    (1, (40,)): (57.29,), (2, (40,)): (28.85,), (1, (14, 14, 12)): (19.69, 19.61, 18.0), (2, (21, 19)): (15.28, 13.57), (2, (20, 20)): (14.39, 14.46),
    (2, (10, 10, 10, 10)): (7.21, 7.18, 7.18, 7.29), (4, (20, 20)): (7.29, 7.34)}
NEMO_WEIGHTS_8BIT = {(2, (40,)): (27.46,), (1, (14, 14, 12)): (18.71, 18.72, 17.1)}


def _nemochonk_few(tp, pp):
    return 2, {(2, 1): 1 << 16, (1, 1): 1 << 17}.get((tp, pp), K256)


def _nemochonk(tp, pp, split, seats, gib, few=False):
    """The work is from the runs on four (TP2 x PP2) and three (TP1 x PP3) RTX 3090, less or more for the prefill and logits buffers of these
    settings, as in tests/merlin_cpu/nemochonk_fit_replay.py. 1 GiB stays free for cards nobody read (half of it in the two tightest layouts);
    on 80 GB cards a user read 3 GiB more than these runs give."""
    slim = NEMO_WEIGHTS_8BIT.get((tp, split)) if few else None
    weights = slim or NEMO_WEIGHTS.get((tp, split))
    if weights is None:
        return None
    first, last = (4.15 if slim else 4.09, 4.45) if tp > 1 else (3.13, 4.46)
    context = _nemochonk_few(tp, pp)[1] if few else M1
    logits = 0.251 if not few else 0.063 if (tp, pp) == (2, 1) else 0.126
    keys = context * (8 if tp == 2 else 16) * 132 / GIB + (0 if tp == 2 else context * 2048 / GIB)  # TP2 splits the rows over its cards (DCP)
    more = keys + logits - (1.28 if tp > 1 else 1.14) + FLOOR + (0.5 if slim else 1) + (2.2 if gib >= 80 else 0)
    work = [last] if pp == 1 else [first, *[last if tp > 1 else first] * (pp - 2), last]
    return tuple(w + x + more for w, x in zip(weights, work))


NEMO_BLOCKS = {(1, (40,)): (10_264_320,), (2, (40,)): (5_322_240,), (1, (14, 14, 12)): (3_421_440,), (2, (21, 19)): (2_424_576, 2_956_800),
               (2, (20, 20)): (2_956_800,), (2, (10, 10, 10, 10)): (1_774_080,), (4, (20, 20)): (1_478_400,)}


FLASH_LAYOUTS = {1: ((1, 1),), 2: ((2, 1), (1, 2)), 3: ((1, 3),), 4: ((2, 2), (1, 4), (4, 1)), 8: ((2, 4), (4, 2))}
FACTS: dict[str, Facts] = {
    # The 2.75 GiB of work were read on four RTX 3090 and hold the 524 MiB.
    "flash-next": Facts(48, FLASH_LAYOUTS, _by_part(65.52, 48, 0.5, 1.76, lambda tp, pp: 2.75, SEAT), lambda n, tp, split: -(-n // 4096) + 10,
                        _pages(4), no_p2p={2: ((1, 2),), 4: ((1, 4), (2, 2))}, read={(2, 2, 24): 3.8145}),
    # One stage: an 8-megapixel image needs 0.8 GiB more; two RTX 3080 20 GB were left with 63 MiB without it (GitHub #43).
    "qwen4-35b-a3b": Facts(40, FLASH_LAYOUTS, _by_part(18.114, 40, 0.559, 2.533, lambda tp, pp: 2.75 + FLOOR + (0.8 if pp == 1 and tp < 4 else 0), SEAT),
                           lambda n, tp, split: -(-n // 4096) + 14, _pages(4), M1,
                           read={(2, 1, 20): 5.1, (2, 1, 24): 8.798, (2, 2, 24): 15.0425, (4, 1, 24): 14.3335},
                           needs_sm86=("MERLIN_SM86_SKINNY_GEMM",)),
    # Layers 11.82, lm_head and drafter 0.82, vision 0.86 (one card keeps 1 GiB of it in host RAM); the embedding table is in host RAM.
    "27b": Facts(64, {1: ((1, 1),), 2: ((2, 1),), 4: ((4, 1),)},
                 _by_part(11.82, 64, 0.86, 0.82, lambda tp, pp: {1: 0.52, 2: 2.12, 4: 2.33}[tp]), lambda n, tp, split: -(-n // K256) * (262 if tp == 4 else 283),
                 lambda tp, split: ({1: 33_423_360, 2: 16_711_680, 4: 8_912_896}[tp],), usable=0.96, read={(2, 1, 20): 8.7315, (4, 1, 20): 10.8825}),
    # Experts 54.14, the other layers 8.68, vision 1.57, lm_head and drafter 2.47. Requests in MiB.
    "svl": Facts(88, {4: ((2, 2),)}, _by_part(62.82, 88, 1.57, 2.47, lambda tp, pp: 2.59), _requests({(M1, 0): 1447, (K256, 0): 482}), context=M1,
                 usable=0.96, read={(2, 2, 24): 2.5, (2, 2, 64): 40.875}),
    # Experts 55.69, the other layers 5.66, vision 0.84, lm_head and drafter 2.78. Requests in MiB.
    "ornith": Facts(48, {4: ((2, 2),)}, _by_part(61.35, 48, 0.84, 2.78, lambda tp, pp: 3.88), _requests({(K256, 0): 996}), read={(2, 2, 24): 3.3125}),
    "hy4flash": Facts(42, {4: ((2, 2),), 8: ((4, 2),)}, _hy4, _requests({(M1, 0): 10_844, (K256, 0): 2732}), lambda tp, split: (251_904 if len(split) > 1 else 1 << 20,), M1,
                      read={(2, 2, 24): 1.49},
                      needs_p2p=("MERLIN_LATENT_IPC", "MERLIN_HY4_DCP_IPC", "MERLIN_HY4_DCP_IPC_INDEXER")),
    # Layers 15.87, vision 0.59, lm_head and drafter 1.46. Requests in MiB; one card: twice those of two, and as read with one request.
    "inkling2-mini": Facts(24, {1: ((1, 1),), 2: ((2, 1),), 4: ((4, 1),)}, _by_part(15.87, 24, 0.59, 1.46, lambda tp, pp: {1: 3.3, 2: 3.49, 4: 4.18}[tp]),
                           _requests({(M1, 2): 10_549, (K256, 2): 2876, (M1, 4): 5384, (K256, 1): 5752, (1 << 17, 1): 2824}), context=M1,
                           needs_p2p=("MERLIN_INKLING2_PCIE_IPC_AR",)),
    # A request holds one block per page and two for each group of state layers.
    "nemochonk": Facts(40, {1: ((1, 1),), 2: ((2, 1),), 3: ((1, 3),), 4: ((2, 2),), 8: ((2, 4), (4, 2))}, _nemochonk,
                       lambda n, tp, split: -(-n // {1: 1728, 2: 1792, 4: 448}[tp]) + 2 * {(21, 19): 5, (14, 14, 12): 6}.get(split, 4),
                       lambda tp, split: NEMO_BLOCKS.get((tp, split), (1 << 20,)), context=M1, least=1 << 16, few=_nemochonk_few,
                       read={(2, 2, 20): 0.9913, (2, 2, 80): 56.361}, needs_p2p=("PAIR_REDUCE",), needs_sm86=("GDP_FUSED_VERIFY",)),
}
