# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""QSA indexer ring sizing (Qwen 4 / Flash-Next): the ring must divide the attention block."""

from vllm.utils.math_utils import round_up


def qsa_ring_capacity(span: int, compress_ratio: int, block_size: int) -> int:
    """Rows of the QSA indexer ring for one request.

    The smallest whole number of groups that holds ``span`` rows (the open
    group plus one speculative step) and divides ``block_size``. The ring's
    block size joins the LCM that sets the scheduler block size, so it must
    divide the attention block; a few spare ring rows cost far less than a
    different attention block. MTP K=3 at ratio 4 keeps 8; K=7 (span 11)
    takes 16 at block 4096 where whole groups alone would give 12.
    """
    if compress_ratio <= 0 or block_size <= 0 or block_size % compress_ratio:
        raise ValueError(
            f"QSA ring: attention block size {block_size} is not a whole "
            f"number of compression groups of {compress_ratio}"
        )
    capacity = round_up(max(span, compress_ratio), compress_ratio)
    while capacity < block_size and block_size % capacity:
        capacity += compress_ratio
    if capacity > block_size:
        raise ValueError(
            f"QSA ring needs {span} rows (the open group of {compress_ratio} "
            "plus one speculative step) but the attention block size "
            f"{block_size} holds fewer; lower num_speculative_tokens or "
            "raise --block-size"
        )
    return capacity
