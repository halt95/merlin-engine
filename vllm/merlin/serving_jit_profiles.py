# SPDX-License-Identifier: Apache-2.0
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
    from vllm.model_executor.layers.mamba.ops.ssd_checkpoint import (
        store_prefill_checkpoint,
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
            store_prefill_checkpoint(
                cp, rows, raw.t(), conv, checkpoints, state, cu,
                state_len=state_len,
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
    """Warm PLE dilated short-conv decode/prefill/spec Triton specializations."""
    import torch

    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first,
    )
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv

    conv_state = _scratch(layer.kv_cache[0])
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    conv_weights = layer.conv1d.weight.squeeze(1)
    state_capacity = int(layer.conv_state_len) + int(getattr(layer, "num_spec_tokens", 0))
    if state_capacity > 0:
        conv_state = conv_state[..., -state_capacity:]

    channels = conv_weights.shape[0]
    dilation = int(layer.short_conv_dilation)
    spec_query_len = int(getattr(layer, "num_spec_tokens", 0)) + 1
    shape_key = (
        channels,
        conv_weights.shape[1],
        dilation,
        conv_state.stride(),
        spec_query_len,
        dtype,
    )
    if shape_key in warmed_shapes:
        return
    warmed_shapes.add(shape_key)

    device = conv_state.device
    max_tokens = max(4, spec_query_len * 2)
    inputs = torch.zeros((max_tokens, channels), dtype=dtype, device=device)
    residual = torch.zeros((max_tokens, channels), dtype=dtype, device=device)
    outer = torch.zeros((max_tokens, channels), dtype=dtype, device=device)
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
    has_init = torch.ones((2,), dtype=torch.bool, device=device)
    qsl_p = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    tok_p_i64 = torch.arange(max_tokens, dtype=torch.int64, device=device)

    for tok_map in (None, tok_p_i64[:2]):
        for init_arg in (None, has_init):
            for outer_arg in (None, outer[:2]):
                ple_conv(
                    inputs=inputs[:2],
                    residual=residual[:2],
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices=state_indices,
                    outer_residual=outer_arg,
                    mode="decode",
                    dilation=dilation,
                    has_initial_states=init_arg,
                    token_indices=tok_map,
                )

    for tok_map in (None, tok_p_i64[:4]):
        for outer_arg in (None, outer[:4]):
            ple_conv(
                inputs=inputs[:4],
                residual=residual[:4],
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=state_indices,
                outer_residual=outer_arg,
                mode="prefill",
                dilation=dilation,
                query_start_loc=qsl_p,
                has_initial_states=has_init,
                token_indices=tok_map,
            )

    if spec_query_len > 1:
        qsl_s = torch.tensor(
            [0, spec_query_len, 2 * spec_query_len], dtype=torch.int32, device=device
        )
        num_acc = torch.ones((2,), dtype=torch.int32, device=device)
        tok_s = tok_p_i64[: 2 * spec_query_len]
        for tok_map in (None, tok_s):
            for outer_arg in (None, outer[: 2 * spec_query_len]):
                ple_conv(
                    inputs=inputs[: 2 * spec_query_len],
                    residual=residual[: 2 * spec_query_len],
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices=state_indices,
                    outer_residual=outer_arg,
                    mode="spec",
                    dilation=dilation,
                    query_start_loc=qsl_s,
                    num_accepted_tokens=num_acc,
                    spec_query_len=spec_query_len,
                    token_indices=tok_map,
                )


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
    ple_warmed = set()
    with torch.inference_mode():
        warm_target_sampling(runner)
        for layer in iter_layers(runner):
            if (
                hasattr(layer, "short_conv_dilation")
                and hasattr(layer, "conv1d")
                and isinstance(getattr(layer, "kv_cache", None), tuple)
                and layer.kv_cache
                and layer.kv_cache[0].numel() > 0
            ):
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
