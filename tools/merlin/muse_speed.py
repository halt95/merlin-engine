# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer 1.5: the speed switches each row starts with, and what every switch needs.

    python tools/merlin/muse_speed.py    # every row with its switches, KV pin and context; exit 1 if one can't start

To change a default: edit ROWS, PINS, UNTESTED_ON or INT8_ACTIVATIONS, run ``python tools/merlin/muse_rows.py --write`` (the
pools make room for the graphs) and this file. A caller's own setting of a switch, 0 or 1, always goes before the table.

The launcher (``apply``) refuses a setting that can't work and says what is missing. A default whose basis the caller
took away (another drafter KV, SPEC=none, another switch at 0) is dropped with a note. Standard library only."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, NamedTuple

# Name in the table -> the engine's variable. MERLIN_MUSE_FUSE_BLOCK_END has no place here: on a card its results aren't
# bit-identical to the unfused ones.
VARIABLES = {
    "UNIFORM_VERIFY": "MERLIN_MUSE_UNIFORM_VERIFY",
    "SEQ_LENS_ASYNC": "VLLM_TARGET_SEQ_LENS_ASYNC",
    "DRAFT_WINDOW": "MERLIN_MUSE_DRAFT_WINDOW",
    "SPLIT_FC": "MERLIN_MUSE_SPLIT_FC",
    "ROPE_ONCE": "MERLIN_MUSE_ROPE_ONCE",
    "ROPE_ON_THE_FLY": "MERLIN_MUSE_ROPE_ON_THE_FLY",
    "SPARSE_VERIFY": "MERLIN_MUSE_SPARSE_VERIFY",
    "FUSE_SILU_ROT": "MERLIN_MUSE_FUSE_SILU_ROT",
    "ADAPTIVE_W": "MERLIN_MUSE_ADAPTIVE_W",
    "SHORT_DRAFT": "MERLIN_MUSE_SHORT_DRAFT",
    "ROWS_32": "MERLIN_MUSE_ROWS_32",
    "STEP_MS": "MERLIN_MUSE_STEP_MS",  # "rows:ms,rows:ms,...", the only one that isn't 0 or 1
    "PREFILL_OVERLAP": "MERLIN_MUSE_PREFILL_OVERLAP",
    "SM86_LINEAR": "MERLIN_DFLASH_SM86_LINEAR",  # the drafter's BF16 linears on RTX 30 cards
    # 3.0.3.4
    "SEQ_LENS_ASYNC_PP": "VLLM_TARGET_SEQ_LENS_ASYNC_PP",  # SEQ_LENS_ASYNC with pipeline stages
    "PACKED_TOPK": "MERLIN_DRAFT_PACKED_TOPK",             # the draft's candidates in one exchange
    "ONE_MASK_ROW": "MERLIN_DFLASH2_ONE_MASK_ROW",         # the mask token embedded once per draft pass
    "QK_ROPE_FUSE": "MERLIN_MUSE_QK_ROPE_FUSE",            # norm, scale and rotation in one kernel
    "QK_ROPE_STORE": "MERLIN_MUSE_QK_ROPE_STORE",          # and the FP8 KV write with them
}

# THE TABLE. Row id -> what it starts with, for example {"UNIFORM_VERIFY": "1", "STEP_MS": "16:20.5,32:24"}. {} = all off.
ROWS: dict[str, dict[str, str]] = {
    "muse-glimmer-2x3090": {
        "UNIFORM_VERIFY": "1", "SEQ_LENS_ASYNC": "1", "DRAFT_WINDOW": "1", "SPLIT_FC": "1",
        "ROPE_ONCE": "1", "SPARSE_VERIFY": "1", "FUSE_SILU_ROT": "1", "SM86_LINEAR": "1",
        "ADAPTIVE_W": "1", "SHORT_DRAFT": "1", "ROWS_32": "1",
        "STEP_MS": "24:23.91,32:24.73,48:29.88,64:35.16,128:60.22",
        # not PACKED_TOPK and ONE_MASK_ROW: no difference in speed measured (steps 0.1 to 1.7 % shorter, within the spread
        # between equal starts, 2026-12-27)
        # not QK_ROPE_FUSE with QK_ROPE_STORE, here and on four cards: steps 1.4 % shorter, but the KLD against the BF16 model
        # rises from 0.03025 to 0.03078 (24 texts, 95 % interval of the difference +0.00003 to +0.00103, measured 2026-12-28)
        # not ROPE_ON_THE_FLY: 200 to 220 MiB more free per card, no gain in speed (2026-12-27); why its replies differed is open
    },
    "muse-glimmer-quad-3090": {
        "UNIFORM_VERIFY": "1", "DRAFT_WINDOW": "1", "SPLIT_FC": "1",
        "ROPE_ONCE": "1", "SPARSE_VERIFY": "1", "FUSE_SILU_ROT": "1", "SM86_LINEAR": "1",
        "ADAPTIVE_W": "1", "SHORT_DRAFT": "1", "ROWS_32": "1",
        # 3.0.3.4: these two in together or out together. With two stages the first one does nothing alone.
        "SEQ_LENS_ASYNC": "1",
        "SEQ_LENS_ASYNC_PP": "1",
        "PACKED_TOPK": "1",
        "ONE_MASK_ROW": "1",
    },
    # Untested, so as every calculated row (UNTESTED_ON). TP4_SPEED_SWITCHES has the others.
    "muse-glimmer-quad-3090-tp4": {"SPLIT_FC": "1"},
}
# Opt-in switch and the 11 non-overlap speed switches compatible with sm_86 TP4/PP1.
# PREFILL_OVERLAP stays excluded (TP2 only); STEP_MS stays out until swept on TP4.
TP4_TRIAL_ENV = "MERLIN_MUSE_TP4_SPEED_TRIAL"
TP4_SPEED_SWITCHES: dict[str, str] = {
    "UNIFORM_VERIFY": "1", "SEQ_LENS_ASYNC": "1", "DRAFT_WINDOW": "1", "SPLIT_FC": "1",
    "ROPE_ONCE": "1", "SPARSE_VERIFY": "1", "FUSE_SILU_ROT": "1", "SM86_LINEAR": "1",
    "ADAPTIVE_W": "1", "SHORT_DRAFT": "1", "ROWS_32": "1",
}
# The row's KV pin in bytes per card, read under load with exactly what ROWS turns on for it, in a start that compiles and not
# only with a filled compile cache: a compiling start keeps about 510 MiB more on two RTX 3090. 0: calculated, the pin without
# switches less graph_mib.
PINS: dict[str, int] = {
    "muse-glimmer-2x3090": 8_178_679_808,
    "muse-glimmer-quad-3090": 14_860_697_600,
    "muse-glimmer-quad-3090-tp4": 0,  # unmeasured; never invent a pin
}
# Every other row (calculated, never run) starts as in 3.0.3.3, with the same KV pool and context, and of the switches of
# the RTX 3090 row with its layout turns on only what leaves more room on the cards than without it. SPLIT_FC: each card reads its
# share of one weight of the drafter, 211 MiB less with TP2 and 317 with TP4; a chunk of 2,048 tokens takes 13 of them for a moment.
# The other switches are for the caller to turn on. Those with CUDA graphs then take their memory from the pool, and the launcher
# says how much. The small ones have no graph and no lasting buffer, but they aren't free: on two RTX 3090 ROPE_ONCE, SPARSE_VERIFY
# and FUSE_SILU_ROT together left 236 MiB less in a start where both cards compile (834 instead of 1,072, 2026-12-23).
UNTESTED_ON = frozenset({"SPLIT_FC"})


def calculated(arch: str, tp: int, pp: int) -> dict[str, str]:
    row = "muse-glimmer-quad-3090" + ("" if pp > 1 else "-tp4") if pp > 1 or tp == 4 else "muse-glimmer-2x3090"
    return {n: v for n, v in ROWS[row].items() if n in UNTESTED_ON}


# Which parts of the model run INT8 activations with the pack that ships, on every row: "mlp", "all" (attention and output
# head too) or "off". A caller's MUSE_INT8_ACT goes before it.
INT8_ACTIVATIONS = "all"
INT8_PARTS = {"off": (), "0": (), "mlp": ("MLP",), "all": ("MLP", "attention", "output head")}

# Switches that add CUDA graphs beyond those of UNIFORM_VERIFY: one per verify width and the drafter's own.
MORE_GRAPHS = frozenset({"DRAFT_WINDOW", "ADAPTIVE_W", "SHORT_DRAFT", "ROWS_32"})
UNIFORM_MIB, ALL_GRAPHS_MIB = 698, 1638  # per card: read on two RTX 3090 (12-23); calculated, 17 target graphs instead of 8
# The drafter's partial CUDA graphs, where its attention has no complete ones (no DRAFT_WINDOW). Read on four RTX 3090 with TP4
# (2026-12-24): 66 per card less in the start, 16 less under load; the start sets the limit.
PARTIAL_DRAFT_MIB = 72
CHUNK, ROW_BYTES = 2048, 6656 * 2  # muse_rows.CHUNK; one token's hidden state in BF16 (muse_rows.HIDDEN)
NARROW_WIDTH, MAX_PP = 6, 4  # vllm/merlin/qwen4_adaptive_w.py MUSE_NARROW_WIDTHS, MUSE_MAX_PP
# The cards that get the full verify graphs: vllm/v1/qwen35_series.py uniform_verify_active. sm_89 and sm_80 are untested.
FULL_VERIFY_CARDS = ("sm_80", "sm_86", "sm_89")


class Setup(NamedTuple):
    """What a start is made of, as far as the switches ask."""

    arch: str
    tp: int
    pp: int
    p2p: bool = True
    drafter: bool = True
    spec_k: int = 15
    draft_kv: str = "fp8"  # or bf16 (MUSE_DRAFT_KV)
    chunk: int = CHUNK
    overlap_min: int = 1024
    rot_backend: str = "auto"
    window_off: bool = False  # the caller set DRAFT_WINDOW to 0 himself
    plain_kv: bool = True  # FP8 KV and the row's attention backend: no extra vLLM flag changes either


def _needs_drafter(s: Setup, on: set[str]) -> str | None:
    return None if s.drafter else "needs the DFlash2 drafter, and SPEC=none is set"


def _uniform(s: Setup, on: set[str]) -> str | None:
    if s.arch in FULL_VERIFY_CARDS:
        return None
    return f"works on RTX 30, RTX 40 and A100 class cards ({', '.join(FULL_VERIFY_CARDS)}) only, these are {s.arch}"


def _with(other: str) -> Callable[[Setup, set[str]], str | None]:
    return lambda s, on: None if other in on else f"needs {VARIABLES[other]}=1"


def _rope_on_the_fly(s: Setup, on: set[str]) -> str | None:
    if on & {"ROPE_ONCE", "QK_ROPE_FUSE"}:
        return None
    return f"needs {VARIABLES['ROPE_ONCE']}=1 or MERLIN_MUSE_QK_ROPE_FUSE=1"


def _window(s: Setup, on: set[str]) -> str | None:
    return None if s.draft_kv == "fp8" else "needs FP8 KV in the drafter; drop MUSE_DRAFT_KV"


def _several_cards(s: Setup, on: set[str]) -> str | None:
    return None if s.tp > 1 else "needs a layout that splits each layer over at least two cards (TP2 or TP4)"


def _adaptive(s: Setup, on: set[str]) -> str | None:
    if s.pp > MAX_PP:
        return f"works with up to {MAX_PP} pipeline stages, this row has {s.pp}"
    return None if s.spec_k >= NARROW_WIDTH else f"needs SPEC_K of at least {NARROW_WIDTH}, it is {s.spec_k}"


def _short(s: Setup, on: set[str]) -> str | None:
    if s.draft_kv == "fp8" and s.window_off:
        return f"needs the drafter's window attention; drop {VARIABLES['DRAFT_WINDOW']}=0 or set MUSE_DRAFT_KV=bf16"
    return None


def _stages(s: Setup, on: set[str]) -> str | None:
    return None if s.pp > 1 else "is for layouts with pipeline stages"


def _stages_too(s: Setup, on: set[str]) -> str | None:
    if s.pp == 1 or "SEQ_LENS_ASYNC_PP" in on:
        return None
    return f"needs {VARIABLES['SEQ_LENS_ASYNC_PP']}=1 with pipeline stages, this row has {s.pp}"


def _plain_kv(s: Setup, on: set[str]) -> str | None:
    return None if s.plain_kv else "needs the row's own FP8 KV cache and attention backend; drop the extra vLLM flag that changes them"


def _silu(s: Setup, on: set[str]) -> str | None:
    return None if s.rot_backend in ("auto", "fp32") else f"needs MERLIN_MOE_ROT_BACKEND unset, auto or fp32, it is {s.rot_backend}"


def _sm86(s: Setup, on: set[str]) -> str | None:
    return None if s.arch == "sm_86" else f"works on RTX 30 cards (sm_86) only, this row is for {s.arch}"


def _overlap(s: Setup, on: set[str]) -> str | None:
    if s.tp != 2 or s.pp != 1:
        return f"works on two cards (TP2) only, this row is TP{s.tp}" + (f" x PP{s.pp}" if s.pp > 1 else "")
    if not s.p2p:
        return "needs P2P between the cards, and P2P is off"
    if s.overlap_min < 2 or s.chunk < s.overlap_min:
        return (f"needs CHUNK of at least MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS (2 or more), they are {s.chunk} and "
                f"{s.overlap_min}")
    return None


# Per switch, in order: the first sentence that comes back is the reason it can't run.
NEEDS: dict[str, tuple[Callable[[Setup, set[str]], str | None], ...]] = {
    "UNIFORM_VERIFY": (_needs_drafter, _uniform),
    "SEQ_LENS_ASYNC": (_needs_drafter, _uniform, _with("UNIFORM_VERIFY"), _stages_too),
    "DRAFT_WINDOW": (_needs_drafter, _window),
    "SPLIT_FC": (_needs_drafter, _several_cards),
    "ROPE_ONCE": (),
    "ROPE_ON_THE_FLY": (_rope_on_the_fly,),
    "SPARSE_VERIFY": (_needs_drafter, _several_cards),
    "FUSE_SILU_ROT": (_silu,),
    "ADAPTIVE_W": (_needs_drafter, _adaptive),
    "SHORT_DRAFT": (_needs_drafter, _adaptive, _uniform, _with("ADAPTIVE_W"), _with("UNIFORM_VERIFY"), _short),
    "ROWS_32": (_needs_drafter, _adaptive, _with("ADAPTIVE_W")),
    "STEP_MS": (_needs_drafter, _adaptive, _with("ADAPTIVE_W")),
    "PREFILL_OVERLAP": (_overlap,),
    "SM86_LINEAR": (_needs_drafter, _sm86),
    "SEQ_LENS_ASYNC_PP": (_needs_drafter, _uniform, _stages, _with("SEQ_LENS_ASYNC")),
    "PACKED_TOPK": (_needs_drafter, _several_cards),
    "ONE_MASK_ROW": (_needs_drafter,),
    "QK_ROPE_FUSE": (),
    "QK_ROPE_STORE": (_with("QK_ROPE_FUSE"), _plain_kv),
}


def gap(name: str, s: Setup, on: set[str]) -> str | None:
    """Why switch ``name`` can't run on ``s`` beside the switches ``on``, or None."""
    return next((why for check in NEEDS[name] if (why := check(s, on))), None)


def step_ms_problem(text: str) -> str | None:
    """The engine's own rule (qwen4_adaptive_w.parse_step_ms): at least two points, rows rising, times above 0."""
    try:
        points = [(int(r), float(ms)) for r, ms in (p.split(":") for p in text.split(","))]
    except ValueError:
        return "must be rows:ms,rows:ms,..."
    rows = [r for r, _ in points]
    good = len(points) > 1 and rows == sorted(set(rows)) and rows[0] > 0 and all(0 < ms < float("inf") for _, ms in points)
    return None if good else "needs at least two points, rows rising, times above 0"


def defaults(pid: str, arch: str, tp: int, pp: int, p2p: bool) -> dict[str, str]:
    """What the row starts with. On a calculated row only what its cards, layout and P2P mode can run."""
    if pid in ROWS:
        return dict(ROWS[pid])
    return _usable(calculated(arch, tp, pp), Setup(arch, tp, pp, p2p))


def _usable(on: dict[str, str], here: Setup) -> dict[str, str]:
    on = dict(on)
    while bad := [n for n in on if gap(n, here, set(on))]:
        for n in bad:
            del on[n]
    return on


def apply_tp4_trial(row: dict[str, str], raw: str, s: Setup) -> tuple[dict[str, str], str | None]:
    """Apply ``TP4_SPEED_SWITCHES`` when ``MERLIN_MUSE_TP4_SPEED_TRIAL=1`` on sm_86 TP4/PP1."""
    value = raw.strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{TP4_TRIAL_ENV} must be 0 or 1 (got {raw!r})")
    if value != "1":
        return row, None
    if s.arch != "sm_86" or s.tp != 4 or s.pp != 1:
        raise ValueError(
            f"{TP4_TRIAL_ENV}=1 is for sm_86 TP4 PP1 only "
            f"(this row is {s.arch} TP{s.tp}" + (f" x PP{s.pp}" if s.pp > 1 else "") + ")"
        )
    return (
        {**row, **TP4_SPEED_SWITCHES},
        f"{TP4_TRIAL_ENV}=1: enabling the 11 unpinned TP4 speed switches "
        "(calculated VRAM reserve until box KV pin is measured)",
    )


# What PREFILL_OVERLAP holds per token of a chunk, on two cards: _OverlapWorkspace (Q and gate 2,048 wide, K and V 128, norm and
# two send buffers of half a chunk each), and a copy of each of the layers the drafter reads.
OVERLAP_ROW, DRAFTER_LAYERS = 2 * (2 * 2048 + 2 * 128) + 3 * ROW_BYTES // 2, 5


def overlap_mib(chunk: int = CHUNK) -> int:
    """MiB per card that PREFILL_OVERLAP (vllm/merlin/muse_prefill_overlap.py) holds for a whole chunk: the receive buffer
    (two halves and 256 bytes of flags), its fixed buffers and the drafter's layers, in the driver's 2 MiB pages. The rest of
    its memory pool, about 180 MiB at 2,048 (calculated), comes out of the free room."""
    rows = (chunk + 1) // 2 * 2
    half = -(-(rows // 2 * ROW_BYTES) // 256) * 256
    held = rows * (OVERLAP_ROW + DRAFTER_LAYERS * ROW_BYTES)
    return sum(-(-n // (2 << 20)) * 2 for n in (2 * half + 256, held))


def graph_mib(on: Any, chunk: int = CHUNK) -> int:
    """MiB per card that the CUDA graphs and buffers of these switches take from the KV pool."""
    on = {n for n in on if not isinstance(on, dict) or on[n] not in ("", "0")}
    graphs = ALL_GRAPHS_MIB if MORE_GRAPHS & on else UNIFORM_MIB if "UNIFORM_VERIFY" in on else 0
    drafter = 0 if "DRAFT_WINDOW" in on else PARTIAL_DRAFT_MIB
    return graphs + drafter + (overlap_mib(chunk) if "PREFILL_OVERLAP" in on else 0)


def resolve(row: dict[str, str], caller: dict[str, str], s: Setup) -> tuple[dict[str, str], list[str]]:
    """(switches that are on, dropped defaults with their reason). ``caller``: the caller's own settings by table name.
    Raises ValueError with the sentence for the user."""
    mine: dict[str, str] = {}
    for name, raw in caller.items():
        value = raw.strip()
        if name == "STEP_MS":
            if value in ("", "0"):
                mine[name] = "0" if value else ""
            elif why := step_ms_problem(value):
                raise ValueError(f"{VARIABLES[name]}={raw!r} {why}")
            else:
                mine[name] = value
        elif value not in ("", "0", "1"):
            raise ValueError(f"{VARIABLES[name]} must be 0 or 1 (got {raw!r})")
        else:
            mine[name] = value
    asked = {n: v for n, v in mine.items() if v not in ("", "0")}
    on = {**{n: v for n, v in row.items() if v not in ("", "0") and mine.get(n, "") != "0"}, **asked}
    s = s._replace(window_off=mine.get("DRAFT_WINDOW") == "0")
    dropped = []
    while bad := {n: why for n in on if n not in asked and (why := gap(n, s, set(on)))}:
        for n, why in bad.items():
            del on[n]
            dropped.append(f"{VARIABLES[n]} is on by default on this row and off in this start: it {why}")
    for n in asked:
        if why := gap(n, s, set(on)):
            raise ValueError(f"{VARIABLES[n]}={asked[n]} {why}")
    return {n: on[n] for n in VARIABLES if n in on}, dropped


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import registry as R

    bad = 0
    for p in R.load_registry("muse-glimmer")["profiles"]:
        arch, lay, srv = p["match"]["arch"][0], p["layout"], p["serve"]
        p2p = p["match"]["p2p"] == "on"
        row = defaults(p["id"], arch, lay["tp"], lay["pp"], p2p)
        try:
            _, dropped = resolve(row, {}, Setup(arch, lay["tp"], lay["pp"], p2p, chunk=int(srv["max_num_batched_tokens"])))
        except ValueError as e:
            dropped = [str(e)]
        if srv.get("speed_switches", {}) != row:
            dropped.append("profiles/muse-glimmer.json is older than this table: run python tools/merlin/muse_rows.py --write")
        bad += bool(dropped)
        words = " ".join(n if v == "1" else f"{n}={v}" for n, v in row.items()) or "all off"
        print(f"{p['id']:38} pin {srv['kv_cache_memory']:>14,}  context {srv['max_model_len']:>9,}  {words}" + "".join(f"\n    CAN'T START: {d}" for d in dropped))
    _, tp4_dropped = resolve(TP4_SPEED_SWITCHES, {}, Setup("sm_86", 4, 1, True))
    if "PREFILL_OVERLAP" in TP4_SPEED_SWITCHES:
        tp4_dropped.append("PREFILL_OVERLAP must stay excluded from TP4_SPEED_SWITCHES (TP2 only)")
    if tp4_dropped:
        bad += 1
        print("TP4_SPEED_SWITCHES" + "".join(f"\n    CAN'T START: {d}" for d in tp4_dropped))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
