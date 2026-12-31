# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""IndexPool reuses sparse MLA partials before attention overwrites them.
Both are scratch, fully written before reading, serial on the same stream.
At CHUNK=1024, 32 gathered heads, MLA already reserves the 64 MiB logits cap;
at CHUNK=2048, the same reservation formula grows to 128 MiB with no cap here.
"""

from __future__ import annotations

import logging
import os

import torch

from vllm.merlin import hy4_kernels as kernels

logger = logging.getLogger(__name__)

# Vectorized uint16 E4M3FN prefill decode, on with MERLIN_HY4_PREFILL_U16=1.
# Read here because it is needed at import; vllm/merlin/envs.py registers it with the same rule.
PREFILL_U16_ENV = "MERLIN_HY4_PREFILL_U16"
_PREFILL_U16_LOGGED = False


def prefill_u16_enabled() -> bool:
    """Strict 0/1 check for MERLIN_HY4_PREFILL_U16 (default off)."""
    raw = os.environ.get(PREFILL_U16_ENV)
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(f"{PREFILL_U16_ENV} must be '0' or '1', got {raw!r}")


def reset_prefill_u16_log() -> None:
    """Reset the one-shot ran-proof log flag (for unit tests)."""
    global _PREFILL_U16_LOGGED
    _PREFILL_U16_LOGGED = False


def prefill_u16_launch_kwargs(
    tensor: torch.Tensor,
    *,
    enabled: bool,
    site: str,
) -> dict[str, bool]:
    """Return Triton constexpr launch kwargs for vectorized uint16 prefill decode.

    Gates inline PTX ``prmt.b32`` via ``moe_rotation_fp32._use_cuda_ptx`` so
    ``TRITON_INTERPRET=1`` and non-CUDA targets run the pure-Triton path.
    Emits a single ran-proof INFO line on the first enabled launch.
    """
    global _PREFILL_U16_LOGGED
    if not enabled:
        return {}
    from vllm.merlin.moe_rotation_fp32 import _use_cuda_ptx

    use_asm = _use_cuda_ptx(tensor)
    if not _PREFILL_U16_LOGGED:
        _PREFILL_U16_LOGGED = True
        logger.info(
            "HY4 prefill uint16 E4M3FN decode active (%s=1, first=%s, use_asm=%s)",
            PREFILL_U16_ENV,
            site,
            use_asm,
        )
    return {"E4M3_U16": True, "USE_ASM": use_asm}


def prefill_chunk_vram_audit(
    chunk: int,
    *,
    gathered_heads: int = 32,
    local_heads: int = 16,
    latent_dim: int = 512,
    head_dim: int = 576,
    swa_window: int = 512,
    max_model_len: int = 262_144,
    kv_blocks: int = 6_351,
    block_bytes: int = 251_904,
    pp_batches: int = 3,
    swa_groups: int = 3,
    host_tier: bool = False,
    logits_cap_mb: int = 64,
    radix_pad_k: int = 512,
    radix_cap_eq: int = 1_024,
    radix_persistent_rows: int = 64,
    cold_stage_mb: int = 48,
) -> dict[str, int | float]:
    """Exact per-rank Hy4 workspace, transient, and KV-pool budget for ``chunk``.

    Matches ``hy4_backend.py`` (``_SPARSE_WORKSPACE`` / ``_SPARSE_OUTPUT``),
    ``hy4_prefill_attn.py`` (SWA span unpack + bounded DSA union budgets),
    ``hy4_indexer_a2.py`` (radix prefill scratch), ``cold_stage.py``, and
    ``tools/merlin/registry.py`` (``hy4_blocks_per_request`` / ``hy4_pool``).
    """
    cdiv = lambda a, b: (a + b - 1) // b
    mib = 1024 * 1024
    sparse_partials_bytes = chunk * gathered_heads * latent_dim * 4
    sparse_logs_bytes = chunk * gathered_heads * 4
    sparse_workspace_bytes = sparse_partials_bytes + sparse_logs_bytes
    logits_cap_bytes = logits_cap_mb * mib
    sparse_output_bytes = (
        chunk * gathered_heads * (latent_dim * 2 + 4) if host_tier else 0
    )
    dcp_query_gather_bytes = chunk * gathered_heads * head_dim * 2
    swa_k_buf_bytes = (swa_window - 1 + chunk + 8) * head_dim * 2
    swa_block_scores_bytes = 128 * local_heads * (swa_window - 1 + 128) * 6
    radix_per_row_bytes = 2048 * 4 + 16 + 8 + radix_pad_k * 8 + radix_cap_eq * 8
    radix_transient_bytes = (
        chunk * radix_per_row_bytes if chunk > radix_persistent_rows else 0
    )
    cold_stage_bytes = cold_stage_mb * mib
    # Engine KV-pool demand per request (registry.py:hy4_blocks_per_request).
    swa_blk = cdiv(min(swa_window - 1 + pp_batches * chunk, max_model_len), 64) + 1
    blocks_per_req = (
        cdiv(max_model_len, 128)
        + cdiv(max_model_len, 512)
        + 1
        + swa_groups * swa_blk
    )
    pool_tokens = int(kv_blocks / blocks_per_req * max_model_len)
    base_bpr = (
        cdiv(max_model_len, 128)
        + cdiv(max_model_len, 512)
        + 1
        + swa_groups
        * (cdiv(min(swa_window - 1 + pp_batches * 1024, max_model_len), 64) + 1)
    )
    blocks_for_base_pool = cdiv(kv_blocks * blocks_per_req, base_bpr)
    extra_kv_blocks = max(0, blocks_for_base_pool - kv_blocks)
    return {
        "chunk": chunk,
        "sparse_workspace_mib": sparse_workspace_bytes / mib,
        "logits_cap_mib": logits_cap_bytes / mib,
        "logits_extra_mib": max(0, logits_cap_bytes - sparse_partials_bytes) / mib,
        "sparse_output_mib": sparse_output_bytes / mib,
        "dcp_query_gather_mib": dcp_query_gather_bytes / mib,
        "swa_k_buf_mib": swa_k_buf_bytes / mib,
        "swa_block_scores_mib": swa_block_scores_bytes / mib,
        "dsa_mask_budget_mib": 16.0,
        "dsa_score_budget_mib": 16.0,
        "radix_transient_mib": radix_transient_bytes / mib,
        "cold_stage_mib": cold_stage_bytes / mib,
        "hy4_persistent_mib": (sparse_workspace_bytes + sparse_output_bytes) / mib,
        "hy4_transient_mib": (
            dcp_query_gather_bytes + radix_transient_bytes + swa_k_buf_bytes
        )
        / mib,
        "blocks_per_req_262k": blocks_per_req,
        "pool_tokens": pool_tokens,
        "fit_262k": (kv_blocks - 1) // blocks_per_req,
        "extra_kv_blocks_for_1024_pool": extra_kv_blocks,
        "extra_kv_mib_for_1024_pool": (extra_kv_blocks * block_bytes) / mib,
    }


class PrefillWorkspace:
    def __init__(self, owner, elements):
        if elements <= 0:
            raise ValueError("IndexPool workspace must be positive")
        self.device, self.elements = owner.device, elements
        # Model construction only. Later layers may enlarge this reservation.
        kernels.reserve_sparse_workspace(self.device, (elements + 511) // 512, 1)
        # Last stream that borrowed the IndexPool view.
        self.stream = torch.cuda.current_stream(owner.device) if owner.is_cuda else None

    @property
    def buffer(self):
        # Resolve after model load, so no view pins an earlier, smaller buffer.
        key = (self.device.type, self.device.index)
        return kernels._SPARSE_WORKSPACE[key][0][:self.elements]

    def view(self, rows, width, *, full_graph=False):
        # Keep the IndexPool alias out of CUDA graphs. Eager warm-up can borrow
        # it on the capture stream. graph_capture joins that stream on exit
        # before serving can touch the partials through any path.
        if full_graph:
            return None
        if self.device.type == "cuda":
            if torch.cuda.is_current_stream_capturing():
                return None
            current = torch.cuda.current_stream(self.device)
            if current.cuda_stream != self.stream.cuda_stream:
                current.wait_stream(self.stream)
                self.stream = current
        if rows < 0 or width < 0 or rows * width > self.elements:
            raise ValueError("Hy4 IndexPool scratch exceeds its boot reservation")
        return self.buffer[:rows * width].view(rows, width)


def reserve(owner, elements):
    workspace = getattr(owner, "_hy4_prefill_workspace", None)
    if workspace is None:
        workspace = PrefillWorkspace(owner, elements)
        owner._hy4_prefill_workspace = workspace
    elif workspace.elements != elements:
        raise ValueError("Hy4 indexers disagree on their workspace budget")
    return workspace
