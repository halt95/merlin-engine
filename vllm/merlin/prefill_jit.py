# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Scratch-only prefill warmups, registered after cache geometry is known.

Design credit: vllm-project/vllm#68149 (kernel-owned JIT warmup), and
sgl-project/sglang#51628 (cold Mamba prefill compile stalls). This is an
independent implementation for Merlin's existing mixer interfaces.
"""

from functools import partial
from itertools import product

from vllm.model_executor.warmup.jit_warmup import VllmJitKernel


def capacity_bucket(value: int) -> int:
    """Preserve zero; otherwise return the smallest power-of-two capacity."""
    if value < 0:
        raise ValueError("capacity must be non-negative")
    return 0 if value == 0 else 1 << (value - 1).bit_length()


def prefill_cases(chunk: int, max_tokens: int, max_seqs: int):
    """Small probes for scalar, chunk-count and metadata-alignment classes.

    These are registry inputs, not a claim of complete engine coverage.
    The fresh-process serving JIT gate remains mandatory.
    """
    if min(chunk, max_tokens, max_seqs) < 1:
        raise ValueError("warmup dimensions must be positive")
    lengths = sorted(
        min(t, max_tokens)
        for t in {1, 2, 16, chunk, chunk + 1, 2 * chunk, 16 * chunk}
    )
    lengths = sorted(set(lengths))
    return tuple(
        (tokens, seqs, offset)
        for tokens in lengths
        for seqs in sorted(
            {1, min(2, tokens, max_seqs), min(16, tokens, max_seqs)}
        )
        for offset in (0, 1)
    )


def chunk_metadata(tokens: int, sequences: int, chunk: int):
    """One long tail plus single-token sequences; no device reads."""
    if chunk < 1 or not 1 <= sequences <= tokens:
        raise ValueError("invalid ragged prefill")
    cu = list(range(sequences)) + [tokens]
    ends, owners, last = [0], [], []
    for seq, (start, end) in enumerate(zip(cu, cu[1:])):
        for pos in range(start, end, chunk):
            ends.append(min(pos + chunk, end))
            owners.append(seq)
        last.append(len(owners) - 1)
    return cu, ends, owners, last


class PrefillKernel(VllmJitKernel):
    """A serial registry operation: autotuning must finish before READY."""

    def __init__(self, run, cases):
        self.run = run
        self.cases = tuple(cases)

    def get_warmup_keys(self):
        return list(self.cases)

    def compile(self, key):
        # Deliberately propagate failures. No "warmed" marker on exception.
        self.run(key)


def _ints(values, device, offset=0, stride=1):
    import torch

    storage = torch.zeros(
        offset + len(values) * stride, dtype=torch.int32, device=device
    )
    view = storage[offset::stride]
    view.copy_(torch.tensor(values, dtype=torch.int32, device=device))
    return view


def _ssd(layer, dtype, case):
    import torch

    from vllm.model_executor.layers.mamba.ops.ssd_combined import (
        mamba_chunk_scan_combined_varlen,
    )

    tokens, batch, offset = case
    cache = layer.kv_cache[1]
    device = cache.device
    chunk = layer.model_config.get_mamba_chunk_size()
    heads = layer.num_heads // layer.tp_size
    groups = layer.n_groups // layer.tp_size
    dim, state_dim = layer.head_dim, layer.ssm_state_size
    cu, ends, owners, last = chunk_metadata(tokens, batch, chunk)
    cu, ends, owners, last = (
        _ints(values, device, offset) for values in (cu, ends, owners, last)
    )

    # Convolution returns packed X/B/C; dt stays a projection-buffer view.
    conv = torch.zeros(
        (tokens, layer.tped_conv_size), dtype=dtype, device=device
    )
    x, b, c = layer.split_hidden_states_B_C_fn(conv)
    width = (
        layer.tped_intermediate_size + layer.tped_conv_size + layer.tped_dt_size
    )
    projection = torch.zeros((tokens + offset, width), dtype=dtype, device=device)
    dt = projection[offset:, -layer.tped_dt_size:]
    out = torch.empty((tokens, heads, dim), dtype=dtype, device=device)
    initial = torch.zeros(
        (batch, heads, dim, state_dim), dtype=cache.dtype, device=device
    )
    # Preserve the real padded cache stride without touching a serving slot.
    final = torch.empty_strided(
        (batch + 1, *cache.shape[1:]), cache.stride(),
        dtype=cache.dtype, device=device,
    ).zero_()
    for use_initial, write_final in product((False, True), repeat=2):
        # State-index columns can have a stride different from one. Triton's
        # scalar classes are 1, divisible by 16, and the other integers.
        for stride in ((1, 2, 16) if write_final else (1,)):
            indices = _ints(range(1, batch + 1), device, offset, stride)
            mamba_chunk_scan_combined_varlen(
                x=x.view(tokens, heads, dim), dt=dt, A=layer.A,
                B=b.view(tokens, groups, state_dim),
                C=c.view(tokens, groups, state_dim),
                chunk_size=chunk, cu_seqlens=cu, cu_chunk_seqlens=ends,
                last_chunk_indices=last, seq_idx=owners, out=out,
                D=layer.D, z=None, dt_bias=layer.dt_bias,
                initial_states=initial if use_initial else None,
                dt_softplus=True, dt_limit=(0.0, float("inf")),
                return_intermediate_states=not write_final,
                state_dtype=cache.dtype,
                final_states_out=final if write_final else None,
                final_state_indices=indices if write_final else None,
            )
    torch.cuda.synchronize(device)


def _gdn(layer, dtype, case):
    import torch

    from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (
        fused_post_conv_prep,
    )
    from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

    tokens, batch, offset = case
    cache = layer.kv_cache[1]
    device = cache.device
    h, hv = layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
    k, v = layer.head_k_dim, layer.head_v_dim
    packed = torch.zeros((tokens, 2 * h * k + hv * v), dtype=dtype, device=device)
    # Exercise both independent and packed BA projection layouts.
    for packed_ba in (False, True):
        ba = torch.zeros(
            (tokens + offset, (2 if packed_ba else 1) * hv),
            dtype=dtype, device=device,
        )
        a = ba[offset:, :hv]
        b = ba[offset:, hv:] if packed_ba else torch.zeros_like(a)
        q, key, value, g, beta = fused_post_conv_prep(
            packed, a, b, layer.A_log, layer.dt_bias, h, k, v,
            apply_l2norm=True, output_g_exp=False,
        )
        cu, _, _, _ = chunk_metadata(tokens, batch, FLA_CHUNK_SIZE)
        layer.chunk_gated_delta_rule(
            q=q.unsqueeze(0), k=key.unsqueeze(0), v=value.unsqueeze(0),
            g=g.unsqueeze(0), beta=beta.unsqueeze(0),
            initial_state=torch.zeros(
                (batch, hv, v, k), dtype=cache.dtype, device=device
            ),
            output_final_state=True, cu_seqlens=_ints(cu, device, offset),
            use_qk_l2norm_in_kernel=False,
        )
    torch.cuda.synchronize(device)


def register_prefill_warmups(worker):
    """Called inside the runner registry's activate() context."""
    import sys

    import torch

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
    from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

    config = worker.vllm_config
    if worker.model_runner.device.type != "cuda":
        raise ValueError("MERLIN_PREFILL_JIT_WARMUP requires CUDA")
    limits = config.scheduler_config
    if "vllm.merlin.inkling2_marlin_experts" in sys.modules:
        from vllm.merlin.inkling_jit import register_inkling_warmups

        register_inkling_warmups(worker)

    from vllm.merlin.serving_jit import iter_layers, prepare

    seen = set()
    for layer in iter_layers(worker.model_runner):
        if id(layer) in seen:
            continue
        seen.add(id(layer))
        if isinstance(layer, MambaMixer2):
            run = _ssd
            chunk = layer.model_config.get_mamba_chunk_size()
        elif (
            isinstance(layer, QwenGatedDeltaNetAttention)
            and layer.gdn_prefill_backend == "triton"
        ):
            run = _gdn
            chunk = FLA_CHUNK_SIZE
        else:
            continue
        cache = layer.kv_cache[1]
        if not isinstance(cache, torch.Tensor) or cache.numel() == 0:
            raise RuntimeError("Prefill JIT warmup requires the bound state cache")
        # Keep distinct layers: dtype/stride/backend differences must never
        # collapse accidentally. Triton's own compile/autotune caches dedupe.
        PrefillKernel(
            partial(_run_inference, run, layer, config.model_config.dtype),
            prefill_cases(
                chunk, limits.max_num_batched_tokens, limits.max_num_seqs
            ),
        ).register_warmup()


    PrefillKernel(
        lambda _: prepare(worker.model_runner), (None,),
    ).register_warmup()


def _run_inference(run, layer, dtype, case):
    import torch

    with torch.inference_mode():
        run(layer, dtype, case)
