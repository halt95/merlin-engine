# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""CPU dispatch and warmup coverage for QSA sparse attention."""

#: Device capabilities (major * 10 + minor) with their own upstream tuning
#: table (vllm#57273). Every other capability, sm_8x included, takes the
#: default table.
QSA_TUNED_CAPABILITIES = (90, 120)

#: Pseudo-capability of the Qwen 4 sm_86 E4M3 decode table
#: (MERLIN_QWEN4_SM86_QSA_DECODE). QSA dispatch passes it
#: only on sm_86 in a Qwen 4 process with the switch on. It is deliberately
#: not a device capability value: a plain 86 keeps meaning "sm_86, default
#: table" for every other caller.
QSA_SM86_QWEN4_CAPABILITY = 860
#: Largest base_programs (rows x KV heads) the sm_86 table covers: the decode
#: and verify batches (Qwen 4 TP2: 8 query heads and 1 KV head per rank, so
#: base_programs = rows = batch x tokens per request).
QSA_SM86_QWEN4_MAX_PROGRAMS = 512
#: Pipeline stages of every sm_86 table launch (1: the E4M3 byte decode keeps
#: the register file full; see qsa_launch.py for the 2-stage spill).
QSA_SM86_QWEN4_NUM_STAGES = 1

# (max base_programs, block_n, target_splits, num_warps). The default table
# runs 1 warp from 25 to 256 programs (c8 MTP, 32 rows: 173 us per launch and
# 255 registers on the 2026-12-04 2x3090 profile). Each entry here uses 4 warps
# and sizes the split count so rows x splits stays >= 128 CTAs (82 SMs).
# Starting points; a microbenchmark sweep of the neighbourhood picked the
# entries. BLOCK_N and the split count
# set the softmax reduction order, so these launches are not bit-identical to
# the default table.
_SM86_QWEN4_FP8_DECODE = (
    (8, 64, 32, 4),
    (24, 64, 16, 4),
    (32, 64, 8, 4),
    (64, 64, 4, 4),
    (128, 64, 2, 4),
    (512, 64, 1, 4),
)


def _select_sm86_qwen4_config(base_programs: int) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) of the Qwen 4 sm_86 E4M3 decode table."""
    for limit, block_n, splits, warps in _SM86_QWEN4_FP8_DECODE:
        if base_programs <= limit:
            return block_n, splits, warps
    raise ValueError("base_programs beyond the sm_86 Qwen 4 decode table")


def sm86_qwen4_launches() -> frozenset[tuple[int, int, int]]:
    """Every (block_n, target_splits, num_warps) the sm_86 table can select."""
    return frozenset((b, s, w) for _, b, s, w in _SM86_QWEN4_FP8_DECODE)


def _select_sm120_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) retuned on sm_120 (RTX PRO 6000
    Blackwell), split by cache dtype: bf16 and fp8 favour different configs on
    sm_120, most visibly on the large-prefill region. Each entry is the fastest
    config that stays correct on its own path; the main win is more warps.

    Copied verbatim from the upstream table.
    """
    if is_fp8:
        if base_programs > 2048:
            return (32, 2, 1) if use_prefill_config else (64, 1, 2)
        if base_programs <= 24:
            return 64, 64, 8
        if base_programs <= 32:
            return 128, 8, 4
        if base_programs <= 64:
            return 64, 8, 4
        if base_programs <= 128:
            return 32, 4, 4
        if base_programs <= 256:
            return 128, 4, 4
        if base_programs <= 512:
            return 64, 4, 4
        return 32, 2, 1
    # bf16 K/V cache.
    if base_programs > 2048:
        return 64, 2, 2
    if base_programs <= 24:
        return 64, 64, 8
    if base_programs <= 64:
        return 64, 8, 8
    if base_programs <= 128:
        return 32, 8, 8
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 32, 4, 1


def _select_sm90_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) tuned on sm_90 (H20).

    Copied verbatim from the upstream table.
    """
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if is_fp8:
        if base_programs <= 24:
            return 64, 64, 2
        if base_programs <= 32:
            return 32, 16, 1
        if base_programs <= 64:
            return 32, 8, 1
        if base_programs <= 128:
            return 32, 4, 1
        if base_programs <= 256:
            return 32, 8, 1
        return 32, 4, 1
    if base_programs <= 32:
        return 64, 64, 2
    if base_programs <= 64:
        return 32, 16, 1
    if base_programs <= 256:
        return 32, 8, 1
    return 32, 4, 1


def select_qsa_sparse_config(
    num_rows: int,
    num_kv_heads: int,
    use_prefill_config: bool,
    num_columns: int,
    *,
    is_fp8: bool = False,
    capability: int | None = None,
) -> tuple[int, int, int, int]:
    """Select (block_n, num_warps, num_tiles, num_splits) for the kernel.

    Tuned on GB300 for the Qwen3.8-Flash-Next TP1/TP2/TP4 shapes, keyed on
    base_programs = num_rows * num_kv_heads. The bp > 2048 region splits on
    use_prefill_config (capture-stable: at FULL-graph capture max_query_len is the
    uniform decode/verify length).

    ``capability`` (major * 10 + minor) selects upstream's arch tables: 120
    (sm_120) and 90 (sm_90) dispatch to their own tables, split by ``is_fp8``
    (any FP8 K/V cache). 860 (QSA_SM86_QWEN4_CAPABILITY, passed only for Qwen 4
    with MERLIN_QWEN4_SM86_QSA_DECODE on) takes the sm_86 table for FP8 decode
    launches up to QSA_SM86_QWEN4_MAX_PROGRAMS and the default table otherwise.
    Every other value, sm_8x included, and None take the default table, which
    ignores ``is_fp8``.
    """
    base_programs = num_rows * num_kv_heads
    if capability == 120:
        BLOCK_N, target_splits, num_warps = _select_sm120_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif capability == 90:
        BLOCK_N, target_splits, num_warps = _select_sm90_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif (
        capability == QSA_SM86_QWEN4_CAPABILITY
        and is_fp8
        and not use_prefill_config
        and base_programs <= QSA_SM86_QWEN4_MAX_PROGRAMS
    ):
        BLOCK_N, target_splits, num_warps = _select_sm86_qwen4_config(base_programs)
    elif base_programs > 2048:
        BLOCK_N, target_splits, num_warps = (
            (32, 1, 1) if use_prefill_config else (64, 1, 2)
        )
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4
    elif base_programs <= 32:
        BLOCK_N, target_splits, num_warps = 32, 16, 1
    elif base_programs <= 64:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 128:
        BLOCK_N, target_splits, num_warps = 32, 4, 1
    elif base_programs <= 256:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 512:
        BLOCK_N, target_splits, num_warps = 64, 4, 2
    else:
        BLOCK_N, target_splits, num_warps = 64, 1, 2
    num_tiles = (num_columns + BLOCK_N - 1) // BLOCK_N
    # Never more splits than tiles, never empty.
    num_splits = min(target_splits, num_tiles)
    return BLOCK_N, num_warps, num_tiles, num_splits


def qsa_sparse_warmup_profiles(
    num_kv_heads: int,
    selection_width: int,
    *,
    max_num_rows: int = 8192,
    max_num_decode_rows: int | None = None,
    is_fp8: bool = False,
    capability: int | None = None,
) -> tuple[tuple[int, int, int, int], ...]:
    """Enumerate distinct configs over bounded prefill and decode rows.

    ``is_fp8`` and ``capability`` are forwarded to the selector, so warmup
    enumerates exactly what dispatch can pick on this device.
    """
    if max_num_decode_rows is None:
        max_num_decode_rows = max_num_rows
    if min(num_kv_heads, selection_width, max_num_rows, max_num_decode_rows) < 1:
        raise ValueError("QSA warmup bounds must be positive")
    if max_num_decode_rows > max_num_rows:
        raise ValueError("QSA decode warmup bound exceeds the token bound")
    return tuple(
        sorted(
            {
                select_qsa_sparse_config(
                    num_rows,
                    num_kv_heads,
                    use_prefill_config,
                    selection_width,
                    is_fp8=is_fp8,
                    capability=capability,
                )
                for use_prefill_config, row_limit in (
                    (False, max_num_decode_rows),
                    (True, max_num_rows),
                )
                for num_rows in range(1, row_limit + 1)
            }
        )
    )
