# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Scratch checkpoint export, Nemotron and Inkling vision warmup.

Inkling target sconv/attention and DSpark run in warm_runner."""

import sys
from itertools import product

from vllm.merlin.prefill_jit import _ints
from vllm.merlin.serving_jit import iter_layers


def _scratch(cache):
    import torch

    # Cache rows may be padded and the conv cache may be SD or DS.
    return torch.empty_strided(
        (3, *cache.shape[1:]), cache.stride(),
        dtype=cache.dtype, device=cache.device,
    ).zero_()


def warm_checkpoint(layer, dtype):
    import torch

    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointExporter, MambaPrefillCheckpointMetadata,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first,
    )

    conv, state = (_scratch(cache) for cache in layer.kv_cache[:2])
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    width = conv.shape[1]
    state_len = layer.conv_kernel_size - 1
    tokens = max(16, state_len)
    device = conv.device
    is_ssd = hasattr(layer, "tped_conv_size")
    if is_ssd:
        storage_widths = [layer.tped_intermediate_size + width + layer.tped_dt_size]
        start = layer.tped_intermediate_size
        checkpoints = torch.zeros(
            (2, *state.shape[1:]), dtype=state.dtype, device=device,
        )
    else:
        storage_widths = [width, width + layer.num_v_heads // layer.tp_size
                          * layer.head_v_dim]
        start = 0
        shape, checkpoint_dtype = layer._checkpoint_buffer_spec
        checkpoints = torch.zeros(
            (2, *shape[1:]), dtype=checkpoint_dtype, device=device,
        )
    for offset, storage_width in product((0, 1), storage_widths):
        storage = torch.zeros(
            (2 * tokens + offset, storage_width), dtype=dtype, device=device,
        )
        raw = storage[offset:, start:start + width]
        cu = _ints([0, tokens, 2 * tokens], device, offset)
        rows = _ints([0, 1], device, offset)
        cp = MambaPrefillCheckpointMetadata(
            _ints([tokens, tokens], device, offset),
            _ints([1, 2], device, offset),
        )
        if is_ssd:
            # 0.35 (vllm 6dc6d2c0f3) dropped ssd_checkpoint: Mamba2 prefill
            # checkpoints go through the shared exporter, as in mamba_mixer2.
            MambaPrefillCheckpointExporter(state_len).export(
                cp, raw_qkv=raw, conv_state=conv, cu_seqlens=cu,
                recurrent_checkpoint=checkpoints, recurrent_state=state,
                recurrent_rows=rows,
            )
        else:
            exporter = MambaPrefillCheckpointExporter(state_len)
            for index_dtype in (torch.int32, torch.int64):
                for recurrent, remap, token_map in product((False, True), repeat=3):
                    exporter.export(
                        cp, raw_qkv=raw, conv_state=conv, cu_seqlens=cu,
                        recurrent_checkpoint=checkpoints if recurrent else None,
                        recurrent_state=state if recurrent else None,
                        recurrent_rows=rows.to(index_dtype) if remap else None,
                        token_indices=torch.arange(
                            2 * tokens, device=device, dtype=index_dtype,
                        ) if token_map else None,
                    )


def warm_ple_checkpoint(layer, dtype):
    """Warm the Qwen 4 PLE short-conv prefill-checkpoint export on scratch state.

    The layer exports a conv window only (no recurrent state): the store kernel
    runs with HAS_RECURRENT off and the conv cache's own strides, and takes
    the token map as an int64 tensor in mixed spec / non-spec batches or none
    otherwise. Pointer alignment is warmed as in ``warm_checkpoint``. Every
    store goes to a three-row scratch copy of the cache layout."""
    import torch

    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first,
    )

    conv = _scratch(layer.kv_cache[0])
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    # The serving dispatch narrows the window the same way before it exports.
    capacity = int(layer.conv_state_len) + int(
        getattr(layer, "num_spec_tokens", 0) or 0
    )
    if capacity > 0:
        conv = conv[..., -capacity:]
    channels = conv.shape[1]
    tokens = max(16, int(layer.conv_state_len))
    device = conv.device
    for offset in (0, 1):
        raw = torch.zeros(
            (2 * tokens + offset, channels), dtype=dtype, device=device,
        )[offset:]
        cu = _ints([0, tokens, 2 * tokens], device, offset)
        cp = MambaPrefillCheckpointMetadata(
            _ints([tokens, tokens], device, offset),
            _ints([1, 2], device, offset),
        )
        for token_map in (None, torch.arange(
                2 * tokens, device=device, dtype=torch.int64)):
            layer._checkpoint_exporter.export(
                cp, raw_qkv=raw, conv_state=conv, cu_seqlens=cu,
                token_indices=token_map,
            )


def warm_vision(model):
    import torch

    from vllm.transformers_utils.processors.nano_nemotron_vl import (
        DynamicResolutionImageTiler,
    )

    if not model.mm_tower_on_this_stage:
        return
    parameter = next(model.vision_model.parameters(), None)
    if parameter is None or parameter.is_meta:
        return
    device, dtype = parameter.device, parameter.dtype
    if model.dynamic_resolution:
        side = model.patch_size * round(1 / model.downsample_ratio)
        for grids in (((1, 1),), ((1, 2),), ((2, 2), (1, 2)),
                      ((4, 8),), ((8, 8),), ((8, 9),)):
            sizes = [(h * side, w * side) for h, w in grids]
            images = [torch.zeros((3, h, w), dtype=dtype, device=device)
                      for h, w in sizes]
            model.extract_feature_dynamic(
                DynamicResolutionImageTiler.stack(images, model.patch_size), sizes,
            )
    else:
        side = model.config.force_image_size
        for count in (1, 2, 16):
            pixels = torch.zeros((count, 3, side, side), dtype=dtype, device=device)
            model.extract_feature(pixels)
    temporal = model.video_temporal_patch_size
    if temporal > 1:
        side = model.config.force_image_size
        for groups in (1, 2):
            count = groups * temporal
            pixels = torch.zeros((count, 3, side, side), dtype=dtype, device=device)
            model.extract_feature(pixels, num_frames=count)


def warm_inkling_vision(layer, device):
    import torch

    side = layer.patch_size * layer.merge_size
    # Include packed metadata pointer residues and GEMM dispatch sides.
    for images in (1, 2, 16):
        for h, w in ((1, 1), (1, 2), (4, 8), (8, 8), (8, 9)):
            grid = [[1, h, w] for _ in range(images)]
            pixels = torch.zeros(
                (images * h * w, side, side, 3),
                dtype=torch.bfloat16, device=device,
            )
            layer.encode(pixels, layer.metadata(grid, device))


def warm_target_sampling(runner):
    import torch

    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    if not runner.is_last_pp_rank or runner.is_pooling_model:
        return
    # The runner sweep executes forward/propose, not target sample_tokens.
    # Normal sampler warmup processes logits in FP32; serving may retain BF16.
    device = runner.device
    index = torch.zeros(1, dtype=torch.int64, device=device)
    seed = torch.zeros(1, dtype=torch.int64, device=device)
    temperature = torch.ones(1, dtype=torch.float32, device=device)
    for dtype in dict.fromkeys((runner.model_config.dtype, torch.float32)):
        logits = torch.zeros((1, runner.vocab_size), dtype=dtype, device=device)
        gumbel_sample(
            logits, index, temperature, seed, index,
            apply_temperature=False, is_drafting=False,
            use_fp64=runner.model_config.use_fp64_gumbel,
        )


def warm_ple_short_conv(layer, dtype, warmed_shapes):
    """Warm the Qwen 4 PLE dilated short-conv decode / prefill / spec Triton
    variants on scratch state.

    (GitHub PR #35 by brandon-nuttall, PLE-conv
    hunk only); runs inside warm_profiles (MERLIN_PREFILL_JIT_WARMUP=1) with
    MERLIN_QWEN4_PLE_CONV_NOSPEC=1, and by default from the boot call
    ``triton_preload.warm_serving_conv_kernels`` (the Qwen4 quad soak compiled
    both PLE kernels while serving). The layer's live conv state is never
    written: every call goes to a three-row scratch copy of its layout."""
    import torch

    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first,
    )
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv

    conv_state = _scratch(layer.kv_cache[0])
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    conv_weights = layer.conv1d.weight.squeeze(1).to(dtype=dtype)
    num_spec = int(getattr(layer, "num_spec_tokens", 0) or 0)
    state_capacity = int(layer.conv_state_len) + num_spec
    if state_capacity > 0:
        conv_state = conv_state[..., -state_capacity:]

    channels = conv_weights.shape[0]
    dilation = int(layer.short_conv_dilation)
    spec_query_len = num_spec + 1
    shape_key = (channels, conv_weights.shape[1], dilation, conv_state.stride(),
                 spec_query_len, dtype)
    if shape_key in warmed_shapes:
        return
    warmed_shapes.add(shape_key)

    device = conv_state.device
    max_tokens = max(5, spec_query_len * 2)
    inputs = torch.zeros((max_tokens, channels), dtype=dtype, device=device)
    residual = torch.zeros((max_tokens, channels), dtype=dtype, device=device)
    outer = torch.zeros((max_tokens, channels), dtype=dtype, device=device)
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
    has_init = torch.ones((2,), dtype=torch.bool, device=device)
    qsl_p = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    tok = torch.arange(max_tokens, dtype=torch.int64, device=device)

    for tok_map, init_arg, outer_arg in product(
            (None, tok[:2]), (None, has_init), (None, outer[:2])):
        ple_conv(inputs=inputs[:2], residual=residual[:2], conv_state=conv_state,
                 conv_weights=conv_weights, state_indices=state_indices,
                 outer_residual=outer_arg, mode="decode", dilation=dilation,
                 has_initial_states=init_arg, token_indices=tok_map)
    # tok[1:5] is the token map of a prefill chunk that follows one decode row
    # in a mixed batch: an int64 pointer that is not 16-byte aligned, which
    # Triton keys apart from the aligned one (the Qwen4 quad soak compiled it
    # while serving).
    for tok_map, outer_arg in product((None, tok[:4], tok[1:5]), (None, outer[:4])):
        ple_conv(inputs=inputs[:4], residual=residual[:4], conv_state=conv_state,
                 conv_weights=conv_weights, state_indices=state_indices,
                 outer_residual=outer_arg, mode="prefill", dilation=dilation,
                 query_start_loc=qsl_p, has_initial_states=has_init,
                 token_indices=tok_map)
    if spec_query_len > 1:
        n = 2 * spec_query_len
        qsl_s = torch.tensor([0, spec_query_len, n], dtype=torch.int32, device=device)
        num_acc = torch.ones((2,), dtype=torch.int32, device=device)
        for tok_map, outer_arg in product((None, tok[:n]), (None, outer[:n])):
            ple_conv(inputs=inputs[:n], residual=residual[:n], conv_state=conv_state,
                     conv_weights=conv_weights, state_indices=state_indices,
                     outer_residual=outer_arg, mode="spec", dilation=dilation,
                     query_start_loc=qsl_s, num_accepted_tokens=num_acc,
                     spec_query_len=spec_query_len, token_indices=tok_map)


def warm_gdn_spec_conv(layer, dtype):
    """Warm ``_causal_conv1d_update_kernel`` as the GDN spec-decode path
    launches it (varlen, ``num_accepted_tokens``, no bias), on scratch state.

    The Qwen4 quad soak (MTP) compiled it while serving, four specializations:
    two cache layouts (the conv-state slot stride is a constexpr) times the
    request count ``batch`` being 1 or not (Triton specializes an int on == 1
    and on % 16). A request count that is a multiple of 16 is warmed as well.
    Every row's state index is the null block, so the kernel returns before it
    reads or writes any state; the layer's live conv state is never touched
    (the scratch has the layer's strides and three rows)."""
    import torch

    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first,
    )
    from vllm.model_executor.layers.mamba.ops import causal_conv1d
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    conv_state = _scratch(layer.kv_cache[0])
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    weights = layer.conv1d.weight.view(
        layer.conv1d.weight.size(0), layer.conv1d.weight.size(2)
    )
    query_len = int(layer.num_spec) + 1
    device = conv_state.device
    dim = conv_state.shape[1]
    for batch in (1, 3, 16):
        x = torch.zeros((batch * query_len, dim), dtype=dtype, device=device)
        indices = torch.full((batch,), NULL_BLOCK_ID, dtype=torch.int32,
                             device=device)
        accepted = torch.ones((batch,), dtype=torch.int32, device=device)
        qsl = torch.arange(0, (batch + 1) * query_len, query_len,
                           dtype=torch.int32, device=device)
        causal_conv1d.causal_conv1d_update(
            x, conv_state, weights, layer.conv1d.bias, layer.activation,
            conv_state_indices=indices, num_accepted_tokens=accepted,
            query_start_loc=qsl, max_query_len=query_len, validate_data=False,
        )


def warm_gdn_recoverssm_verify(layer, dtype):
    """Warm ``_gdn_recoverssm_verify_kernel`` as the GDN spec-decode verify
    launches it, on scratch checkpoint and replay caches.

    The Qwen4 quad soak compiled it while serving (one specialization). The
    scratch copies keep the layer's cache strides (they are in the key), q/k/v
    are views of one [tokens, conv_dim] buffer as in the layer, and every state
    index is the null block, so the kernel only writes zeros into its own
    scratch output."""
    import torch

    from vllm.model_executor.layers.mamba.gdn.recoverssm_gdn import (
        gdn_recoverssm_verify,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    state = _scratch(layer.kv_cache[1])
    replay = _scratch(layer.kv_cache[2])
    heads_v, dim_v, dim_k = state.shape[1:]
    heads_k = layer.num_k_heads // layer.tp_size
    query_len = int(layer.num_spec) + 1
    device = state.device
    num_reqs = 2
    tokens = num_reqs * query_len
    qk = heads_k * dim_k
    mixed = torch.zeros((tokens, 2 * qk + heads_v * dim_v), dtype=dtype,
                        device=device)
    gdn_recoverssm_verify(
        layer.A_log,
        torch.zeros((tokens, heads_v), dtype=dtype, device=device),
        torch.zeros((tokens, heads_v), dtype=dtype, device=device),
        layer.dt_bias,
        mixed[:, :qk].view(1, tokens, heads_k, dim_k),
        mixed[:, qk:2 * qk].view(1, tokens, heads_k, dim_k),
        mixed[:, 2 * qk:].view(1, tokens, heads_v, dim_v),
        checkpoint_state=state,
        replay_cache=replay,
        query_start_loc=torch.zeros(num_reqs + 1, dtype=torch.int32,
                                    device=device),
        state_indices=torch.full((num_reqs,), NULL_BLOCK_ID, dtype=torch.int32,
                                 device=device),
        spec_query_len=query_len,
        use_qk_l2norm_in_kernel=True,
    )


def _is_ple_conv_layer(layer):
    cache = getattr(layer, "kv_cache", None)
    return (hasattr(layer, "short_conv_dilation") and hasattr(layer, "conv1d")
            and isinstance(cache, tuple) and bool(cache) and cache[0].numel() > 0)


def warm_profiles(runner):
    import torch

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    # Only the Inkling lane imports its vision encoder; other lanes skip it.
    inkling_vision = sys.modules.get("vllm.models.inkling2.nvidia.vision")
    inkling_encoder = getattr(inkling_vision, "Inkling2VisionEncoder", None)
    from vllm import envs

    ple_warmed = set() if envs.MERLIN_QWEN4_PLE_CONV_NOSPEC else None
    with torch.inference_mode():
        warm_target_sampling(runner)
        for layer in iter_layers(runner):
            # (GitHub PR #35, PLE-conv hunk)
            if ple_warmed is not None and _is_ple_conv_layer(layer):
                warm_ple_short_conv(
                    layer, runner.vllm_config.model_config.dtype, ple_warmed
                )
            if isinstance(layer, MambaMixer2) or (
                isinstance(layer, QwenGatedDeltaNetAttention)
                and layer._exports_checkpoints
            ):
                warm_checkpoint(layer, runner.vllm_config.model_config.dtype)
            if isinstance(layer, NemotronH_Nano_VL_V2):
                warm_vision(layer)
            if inkling_encoder is not None and isinstance(layer, inkling_encoder):
                parameter = next(layer.parameters())
                if not parameter.is_meta:
                    warm_inkling_vision(layer, parameter.device)
        torch.cuda.synchronize(runner.device)


def contiguous_commit_step(step):
    """The RecoverSSM step with each commit's state indices as a contiguous
    [n, 1] copy, or None when no commit carries a strided column.

    The commit chain (prepare_commit_plan_kernel, compact_conv_state_kernel,
    _commit_gdn_state_kernel) takes the state-index stride as a specialised
    integer. Boot warms it on the capture's staged [n, K + 1] buffer column
    (stride K + 1); serving also commits [n, 1]-contiguous indices (stride 1,
    specialised as the constant 1), which a serving run compiled
    after READY on the last rank: 27B AHXO5OQK / UIUNZSNG / S5WO3YWW, FN PP1
    loading PP0's VP3ASCRD / SXJRNIE3 / REDOWSRB. Values are unchanged; the
    warm-up's zero sampled counts make every commit a no-op either way.
    """
    import copy
    from dataclasses import replace

    out, changed = [], False
    for metadata in step:
        commit = getattr(metadata, "recoverssm_commit", None)
        indices = getattr(commit, "state_indices", None)
        if indices is not None and indices.ndim == 2 and indices.stride(0) != 1:
            metadata = copy.copy(metadata)
            object.__setattr__(
                metadata, "recoverssm_commit",
                replace(commit, state_indices=indices[:, :1].contiguous()),
            )
            changed = True
        out.append(metadata)
    return tuple(out) if changed else None
