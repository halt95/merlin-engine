# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Official Inkling2 experts: Marlin weight-only and BF16 reference.

CPU imports do not import Triton, CUDA kernels, or the model package.
The runtime hook uses inkling2_sm86.is_sm86_path().
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

import vllm.envs as envs

# Expert-workspace and graph-accounting compatibility marker.
INKLING2_OOMFIX_ROUND = 4


def byte_codes(value):
    if value.element_size() != 1:
        raise ValueError("Expected a one-byte checkpoint tensor")
    return value.contiguous().view(torch.uint8)


def decode_e4m3(value):
    """Decode all E4M3FN codes, including signed zero and both NaNs."""
    bits = byte_codes(value).to(torch.int32)
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    magnitude = torch.where(
        exponent == 0,
        mantissa.double() * 2.0**-9,
        torch.ldexp(1.0 + mantissa.double() / 8.0, exponent - 7),
    )
    magnitude = torch.where(
        (exponent == 15) & (mantissa == 7), float("nan"), magnitude
    )
    return torch.where((bits & 128) != 0, -magnitude, magnitude)


def decode_e8m0(value):
    """E8M0 code 0 is 2**-127; code 255 is NaN."""
    bits = byte_codes(value).to(torch.int32)
    result = torch.ldexp(torch.ones_like(bits, dtype=torch.float64), bits - 127)
    return torch.where(bits == 255, float("nan"), result)


def dequantize(weight, scale, global_scale=None, *, nvfp4):
    """Exact decoding followed by one BF16 rounding.

    global_scale is the represented FP32 amax/outer_scale_denominator.
    The input may be one expert [N,K/pack] or several [E,N,K/pack].
    """
    if weight.ndim not in (2, 3):
        raise ValueError("Expected [N,K/pack] or [E,N,K/pack]")
    group, pack = (16, 2) if nvfp4 else (32, 1)
    k = weight.shape[-1] * pack
    if k % group or scale.shape != weight.shape[:-1] + (k // group,):
        raise ValueError("Checkpoint weight/block-scale shape mismatch")
    if nvfp4:
        if weight.dtype != torch.uint8 or global_scale is None:
            raise ValueError("NVFP4 needs packed bytes and a global scale")
        lut = weight.new_tensor(
            [0, .5, 1, 1.5, 2, 3, 4, 6,
             -0., -.5, -1, -1.5, -2, -3, -4, -6],
            dtype=torch.float64,
        )
        values = torch.stack(
            (lut[(weight & 15).long()], lut[(weight >> 4).long()]), -1
        ).flatten(-2)
        scales = decode_e4m3(scale)
        if not bool(torch.isfinite(scales).all() and (scales >= 0).all()):
            raise ValueError("NVFP4 block scales must be finite and nonnegative")
        global_scale = torch.as_tensor(
            global_scale, device=weight.device, dtype=torch.float32
        )
        if global_scale.numel() not in (1, weight.shape[0] if weight.ndim == 3 else 1):
            raise ValueError("Expected one global scale per expert")
        if not bool(
            torch.isfinite(global_scale).all() and (global_scale >= 0).all()
        ):
            raise ValueError("Invalid NVFP4 global scale")
        shape = (-1, 1, 1) if weight.ndim == 3 else (1, 1)
        values = values * scales.repeat_interleave(group, -1)
        values = values * global_scale.double().reshape(shape)
    else:
        if global_scale is not None:
            raise ValueError("MXFP8 has no global scale")
        values = decode_e4m3(weight) * decode_e8m0(scale).repeat_interleave(group, -1)
    result = values.to(torch.bfloat16)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Nonfinite or BF16-overflowing checkpoint weight")
    return result


def outer_scale(amax, denominator):
    if denominator.numel() != 1:
        raise ValueError("Expected one projection-wide denominator")
    if not bool(
        torch.isfinite(denominator).all()
        and (denominator > 0).all()
        and torch.isfinite(amax).all()
        and (amax >= 0).all()
    ):
        raise ValueError("Invalid amax/denominator")
    return (amax.float() / denominator.float()).contiguous()


@dataclass(frozen=True)
class ExpertLayout:
    local_experts: int
    hidden: int
    intermediate: int
    nvfp4_groups: tuple[int, int]
    mxfp8_groups: tuple[int, int]


def layout(config, tp):
    e, h, n = (
        config.n_routed_experts, config.hidden_size, config.intermediate_size
    )
    if tp < 1 or e % tp:
        raise ValueError("EP=TP requires an integral local expert count")
    if h <= 0 or n <= 0 or h % 128 or n % 128:
        raise ValueError(
            "This backend requires whole experts with H and I divisible by 128; "
            "intermediate splitting/padding is not enabled"
        )
    return ExpertLayout(e // tp, h, n, (h // 16, n // 16), (h // 32, n // 32))


def expert_weight_bytes(config, tp, mxfp8_layers):
    """Per-rank expert storage only; excludes dense weights, draft, KV/workspaces."""
    shape = layout(config, tp)
    layers = config.num_hidden_layers
    mx = frozenset(mxfp8_layers)
    if any(i < 0 or i >= layers for i in mx):
        raise ValueError("MXFP8 layer index outside the physical layer set")
    nv = layers - len(mx)
    e = shape.local_experts
    elements = 3 * shape.hidden * shape.intermediate
    payload = e * (
        nv * (elements // 2 + elements // 16)
        + len(mx) * (elements + elements // 32)
    )
    return {
        "checkpoint": payload + nv * (8 * e + 8),
        "marlin": payload + nv * 8 * e,
        "bf16": layers * e * elements * 2,
    }


def expert_workspace_shape(
    *, max_num_batched_tokens, max_num_seqs, num_speculative_tokens,
    max_cudagraph_capture_size, topk, hidden, intermediate,
):
    """One reusable BF16 GEMM output, bounded before profiling/capture.

    Verification expands sequences by K+1; prefills and graph padding can
    be larger still. Gate/up is dead after SiTU, so down can reuse its storage.
    """
    tokens = max(
        max_num_batched_tokens,
        max_num_seqs * (num_speculative_tokens + 1),
        max_cudagraph_capture_size or 0,
    )
    return tokens * topk, max(2 * intermediate, hidden)


def situ_reference(gate_up, gammas, gate_cap, up_cap):
    gate, up = gate_up.double()[..., 0::2], gate_up.double()[..., 1::2]
    sigmoid = torch.sigmoid(gate)
    if gate_cap > 0:
        gate = gate_cap * torch.tanh(gate / gate_cap)
    if up_cap > 0:
        up = up_cap * torch.tanh(up / up_cap)
    return (((gate * sigmoid) * up) * gammas.double()[..., None]).bfloat16()


def expert_rows_reference(x, w13, w2, ids, gammas, gate_cap, up_cap):
    """Independent, slow CPU/CUDA oracle with explicit BF16 boundaries."""
    if x.dtype != torch.bfloat16:
        raise ValueError("BF16 activations required")
    result = x.new_zeros((ids.numel(), x.shape[1]))
    flat = ids.reshape(-1)
    gamma = gammas.reshape(-1)
    for row in range(flat.numel()):
        expert = int(flat[row])
        if expert < 0:
            continue
        if expert >= w13.shape[0]:
            raise ValueError("Invalid local expert id")
        a = x[row // ids.shape[1]:row // ids.shape[1] + 1]
        gu = (a.double() @ w13[expert].double().T).bfloat16()
        act = situ_reference(gu, gamma[row:row + 1], gate_cap, up_cap)
        result[row] = (act.double() @ w2[expert].double().T).bfloat16()[0]
    return result


def gemm_output(x, rows, n, output=None, *, clear=True):
    """Prepare owning output or a contiguous view of reusable GEMM scratch."""
    if not clear:
        # Only private verify scratch may leave invalid rows unset.
        return (x.new_empty((rows, n)) if output is None
                else output[:rows * n].view(rows, n))
    if output is None:
        return x.new_zeros((rows, n))
    # Both projections must clear invalid/nonlocal expert rows on every call,
    # including graph replay. Slice flat when their column counts differ.
    return output[:rows * n].view(rows, n).zero_()


def _loader_method():
    # 0.33 processes QuantizeMethodBase objects, not arbitrary submodules.
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    class Method(QuantizeMethodBase):
        def create_weights(self, layer, *args, **kwargs):
            layer.create_checkpoint_parameters()

        def process_weights_after_loading(self, layer):
            layer.process_weights_after_loading()

        def apply(self, layer, *args, **kwargs):
            return layer.forward(*args, **kwargs)

    return Method()


class Inkling2MarlinExperts(nn.Module):
    """The expert interface consumed by upstream Inkling2MoE.

    reference=True loads the converter's BF16 checkpoint. Production derives
    this only from text_config.merlin_bf16_experts. Explicit EP coordinates
    support real rank-local layer tests without mocking distributed state.
    """

    supports_lora = False
    sm100 = False
    sm120 = False
    params_dtype = torch.bfloat16

    def __init__(
        self, config, quant_format, *, ep_rank=None, ep_size=None, reference=None
    ):
        super().__init__()
        if quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"Unsupported expert format: {quant_format}")
        if (ep_rank is None) != (ep_size is None):
            raise ValueError("Supply both EP coordinates or neither")
        if ep_size is None:
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )
            ep_rank = get_tensor_model_parallel_rank()
            ep_size = get_tensor_model_parallel_world_size()
        shape = layout(config, ep_size)
        if not 0 <= ep_rank < ep_size:
            raise ValueError("Invalid EP rank")
        self.ep_rank, self.ep_size = ep_rank, ep_size
        self.num_experts = shape.local_experts
        self.hidden_size = shape.hidden
        self.intermediate_size = shape.intermediate
        self.intermediate_size_per_partition = shape.intermediate
        self.topk = config.num_experts_per_tok
        self.gate_cap, self.up_cap = config.mlp_gate_softcap, config.mlp_up_softcap
        self.nvfp4 = quant_format == "nvfp4"
        self.reference = (
            bool(getattr(config, "merlin_bf16_experts", False))
            if reference is None else reference
        )
        self.shapes = ((2 * shape.intermediate, shape.hidden),
                       (shape.hidden, shape.intermediate))
        self._workspace_shape = None
        if not self.reference:
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
            if vllm_config is not None:
                scheduler = vllm_config.scheduler_config
                spec = vllm_config.speculative_config
                self._workspace_shape = expert_workspace_shape(
                    max_num_batched_tokens=scheduler.max_num_batched_tokens,
                    max_num_seqs=scheduler.max_num_seqs,
                    num_speculative_tokens=(
                        spec.num_speculative_tokens if spec is not None else 0
                    ),
                    max_cudagraph_capture_size=(
                        vllm_config.compilation_config.max_cudagraph_capture_size
                    ),
                    topk=self.topk, hidden=shape.hidden,
                    intermediate=shape.intermediate,
                )
        # Freeze verify eligibility before compilation/capture.
        from vllm.merlin.envs import read_registered
        self._verify = (
            read_registered("MERLIN_INKLING2_VERIFY")
            and self.nvfp4 and not self.reference
        )
        if read_registered("MERLIN_INKLING2_VERIFY"):
            self._report_verify(self.num_experts * ep_size)
        self._loaded = set()
        self._ready = False
        self.configure_marlin(envs.MERLIN_INKLING2_MARLIN_CFG)
        start = ep_rank * self.num_experts
        self.register_buffer(
            "expert_bounds",
            torch.tensor([start, start + self.num_experts], dtype=torch.int32),
            persistent=False,
        )
        self.quant_method = _loader_method()
        self.quant_method.create_weights(self)

    def create_checkpoint_parameters(self):
        if tuple(self.parameters()):
            raise RuntimeError("Expert parameters already created")
        for name, (n, k) in zip(("w13", "w2"), self.shapes):
            if self.reference:
                self._parameter(f"{name}_weight", (n, k), torch.bfloat16)
                continue
            pack, group = (2, 16) if self.nvfp4 else (1, 32)
            self._parameter(
                f"{name}_weight", (n, k // pack),
                torch.uint8 if self.nvfp4 else torch.float8_e4m3fn,
            )
            self._parameter(
                f"{name}_weight_scale", (n, k // group),
                torch.float8_e4m3fn if self.nvfp4 else torch.uint8,
            )
            if self.nvfp4:
                self._parameter(f"{name}_weight_amax", (), torch.float32)
                self._parameter(
                    f"{name}_weight_outer_scale_denominator",
                    (1,), torch.float32, per_expert=False,
                )

    def _parameter(self, name, shape, dtype, per_expert=True):
        if per_expert:
            shape = (self.num_experts, *shape)
        param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)

        def load(destination, source):
            if self._ready:
                raise RuntimeError("Reload requires constructing fresh Inkling2 experts")
            if per_expert:
                expected = self.num_experts * self.ep_size
                if source.shape[0] != expected:
                    raise ValueError(f"{name}: expected {expected} global experts")
                start = self.ep_rank * self.num_experts
                source = source[start:start + self.num_experts]
            if source.shape != destination.shape or source.dtype != destination.dtype:
                raise ValueError(f"{name}: checkpoint shape/dtype mismatch")
            destination.data.copy_(source)
            self._loaded.add(name)

        param.weight_loader = load
        self.register_parameter(name, param)

    @torch.no_grad()
    def initialize_dummy_weights(self):
        """Initialize local checkpoint tensors for load_format='dummy'."""
        if self._ready or self._loaded:
            raise RuntimeError("Dummy initialization requires fresh Inkling2 experts")
        from vllm.model_executor.model_loader.weight_utils import (
            initialize_single_dummy_weight,
        )

        for name, param in self.named_parameters():
            if self.nvfp4 and name.endswith(("_weight_scale", "_weight_amax")):
                param.fill_(1.0)
            elif self.nvfp4 and name.endswith("_weight_outer_scale_denominator"):
                param.fill_(1024.0)
            else:
                initialize_single_dummy_weight(param, name=name)
            self._loaded.add(name)

    @torch.no_grad()
    def process_weights_after_loading(self):
        if self._ready:
            return
        expected = set(dict(self.named_parameters()))
        if self._loaded != expected:
            raise ValueError(f"Unloaded expert tensors: {sorted(expected - self._loaded)}")
        if self.reference:
            for param in self.parameters():
                if not bool(torch.isfinite(param).all()):
                    raise ValueError("Nonfinite BF16 reference weights")
            self._ready = True
            return
        if not self.w13_weight.is_cuda:
            raise ValueError("Marlin preparation requires CUDA")
        # 0.35 removed Marlin 8-bit activations (VLLM_MARLIN_INPUT_DTYPE is a
        # removed variable that errors at startup), so activations are BF16 here.
        if torch.get_default_dtype() == torch.float16:
            raise ValueError("MX scale preparation must not use an FP16 default dtype")

        w13, w2 = self.w13_weight.data, self.w2_weight.data
        s13, s2 = self.w13_weight_scale.data, self.w2_weight_scale.data
        if self.nvfp4:
            from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
                _nvfp4_compute_scale_factor,
                prepare_nvfp4_moe_layer_for_marlin,
            )
            for scale in (s13, s2):
                decoded = scale.float()
                if not bool(torch.isfinite(decoded).all() and (decoded >= 0).all()):
                    raise ValueError("Invalid NVFP4 scales")
                factor = _nvfp4_compute_scale_factor(decoded, torch.bfloat16)
                if bool(((decoded > 0) & (decoded * factor * 128 < 2)).any()):
                    raise ValueError(
                        "Marlin S0E5M3 would discard nonzero block scales; "
                        "refusing a lossy preparation"
                    )
            g13 = outer_scale(
                self.w13_weight_amax, self.w13_weight_outer_scale_denominator
            )
            g2 = outer_scale(
                self.w2_weight_amax, self.w2_weight_outer_scale_denominator
            )
            w13, s13, g13, w2, s2, g2 = prepare_nvfp4_moe_layer_for_marlin(
                self, w13, s13, g13, w2, s2, g2, is_act_and_mul=True
            )
        else:
            from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
                prepare_mxfp8_moe_layer_for_marlin,
            )
            for weight, scale in ((w13, s13), (w2, s2)):
                if bool(((byte_codes(weight) & 127) == 127).any()):
                    raise ValueError("NaN MXFP8 weight code")
                if bool((byte_codes(scale) == 255).any()):
                    raise ValueError("NaN E8M0 scale code")
            w13, w2, s13, s2 = prepare_mxfp8_moe_layer_for_marlin(
                self, w13, w2, s13, s2
            )
            g13 = g2 = None
        for name, tensor in (
            ("packed13", w13), ("packed2", w2),
            ("scale13", s13), ("scale2", s2),
            ("global13", g13), ("global2", g2),
        ):
            if tensor is not None and tensor.is_floating_point():
                # E8M0/FP8 storage is interpreted by the kernel; validate its
                # ordinary floating global tensors here.
                if tensor.dtype == torch.float32 and not bool(torch.isfinite(tensor).all()):
                    raise ValueError("Overflowing transformed global scale")
            self.register_buffer(name, tensor, persistent=False)
        for param in self.parameters():
            param.data = param.data.new_empty((0,))
        self._ready = True

    def _gemm_output_workspace(self, x, rows):
        if self._workspace_shape is None:
            # Standalone layers without a serving configuration retain owning
            # outputs. Production layers have a fixed bound from construction.
            return None
        from vllm.v1.worker.workspace import current_workspace_manager

        capacity, width = self._workspace_shape
        if rows > capacity:
            raise RuntimeError("Inkling2 expert batch exceeds its workspace bound")
        # One allocation across layers and loop visits, made by the initial
        # profile before KV sizing. The runner orders capture/replay and eager
        # use; WorkspaceManager isolates concurrent ubatches and draft lanes.
        # Keep this separate from generic scratch, which Marlin may also use.
        return current_workspace_manager().get_persistent(
            ("inkling2_gemm_output", self._workspace_shape),
            (capacity * width,), x.dtype,
        )

    def configure_marlin(self, raw):
        """Set a validated launch table before compilation/capture."""
        from vllm.merlin.inkling2_marlin_cfg import parse_table

        self.marlin_launch_table = parse_table(raw)

    def select_routing(self, x, weight, bias, topk, route_scale, bounds, padding=None):
        from vllm.merlin.inkling2_route import select_routing

        return select_routing(
            x, weight, bias, topk, route_scale, bounds, padding, self.num_experts,
            verify=self._verify,
        )

    def _report_verify(self, experts):
        """Say at build when the verify routing can serve no step here
        (``inkling2_route.can_verify`` and ``use_verify``)."""
        from vllm.logger import init_logger
        from vllm.merlin.inkling2_route import can_verify
        from vllm.merlin.stand_down import stand_down
        from vllm.platforms import current_platform

        capability = current_platform.get_device_capability()
        reason = None
        if not self._verify:
            reason = "it needs the NVFP4 experts on Marlin kernels"
        elif capability is None or capability.to_int() != 86:
            reason = "the card is not an sm_86 one (RTX 3090)"
        elif not can_verify(1, experts, self.topk, self.num_experts):
            reason = "it needs all 128 experts on one card and top-8 routing"
        if reason is not None:
            stand_down(
                init_logger(__name__), "MERLIN_INKLING2_VERIFY", reason,
                "the stock routing",
            )

    def _verify_internal(self, x, alignment, reduce):
        from vllm.merlin.inkling2_route import use_verify
        return reduce and alignment is not None and use_verify(
            x, self.num_experts * self.ep_size, self.topk, self.num_experts,
            enabled=self._verify,
        )

    def _gemm(self, x, projection, alignment, gammas, topk, rows, output=None,
              *, clear=True):
        from vllm import _custom_ops as ops
        from vllm.merlin.inkling2_marlin_cfg import launch_kwargs
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            get_marlin_workspace,
        )
        from vllm.scalar_type import scalar_types

        n, k = self.shapes[projection]
        weight = self.packed13 if projection == 0 else self.packed2
        scale = self.scale13 if projection == 0 else self.scale2
        global_scale = self.global13 if projection == 0 else self.global2
        output = gemm_output(x, rows, n, output, clear=clear)
        # Down's input has M * topk rows. Both projections use the original M.
        launch = launch_kwargs(
            self.marlin_launch_table, self.nvfp4, projection,
            rows // self.topk, n, k,
        )
        sorted_ids, expert_ids, padded = alignment
        # vLLM 0.35 dropped a_scales from this op (0.33 slot 6, always None
        # here); keywords bind each argument by name so a schema reshuffle is
        # a TypeError at the call, not a silent positional shift.
        return ops.moe_wna16_marlin_gemm(
            input=x, output=output, b_qweight=weight, b_bias=None,
            b_scales=scale, global_scale=global_scale, b_qzeros=None,
            workspace=get_marlin_workspace(x.device),
            sorted_token_ids=sorted_ids, expert_ids=expert_ids,
            num_tokens_past_padded=padded,
            topk_weights=gammas.reshape(-1, self.topk),
            moe_block_size=16, top_k=topk, mul_topk_weights=False,
            b_q_type=(
                scalar_types.float4_e2m1f
                if self.nvfp4 else scalar_types.float8_e4m3fn
            ),
            size_m=x.shape[0], size_n=n, size_k=k,
            use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False,
            **launch,
        )

    @torch.no_grad()
    def forward(self, x, routing, quantized=None, plan=None, reduce=True, push=None):
        if not self._ready:
            raise RuntimeError("Expert post-load processing has not run")
        if x.dtype != torch.bfloat16 or x.shape[1] != self.hidden_size:
            raise ValueError("Expected BF16 [T,H] activations")
        if quantized is not None or plan is not None or push is not None:
            raise ValueError("sm86 experts require unquantized, non-sequence-parallel rows")
        ids, gammas, src2dst = routing[:3]
        alignment = routing[3] if len(routing) == 4 else None
        internal = self._verify_internal(x, alignment, reduce)
        if ids.shape != (x.shape[0], self.topk):
            raise ValueError("Routing shape mismatch")
        if ids.dtype != torch.int32 or gammas.dtype != torch.float32:
            raise ValueError("Expected int32 ids and FP32 routing weights")
        rows = ids.numel()
        if rows == 0:
            down = x.new_empty((0, self.hidden_size))
        elif x.device.type == "cpu":
            if not self.reference:
                raise ValueError("Marlin execution requires CUDA")
            down = expert_rows_reference(
                x, self.w13_weight, self.w2_weight, ids, gammas,
                self.gate_cap, self.up_cap,
            )
        else:
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                moe_align_block_size,
            )
            from vllm.models.inkling2.nvidia.ops.moe_sm90 import swiglu

            if alignment is None:
                alignment = moe_align_block_size(
                    ids, 16, self.num_experts, ignore_invalid_experts=True
                )
            # reduce=False exposes down to the caller: preserve its ownership.
            workspace = (
                self._gemm_output_workspace(x, rows)
                if reduce and not self.reference else None
            )
            if self.reference:
                from vllm.models.inkling2.nvidia.ops.experts_sm86 import bf16_gemm
                gate_up = bf16_gemm(
                    x, self.w13_weight, alignment, self.topk, rows
                )
            else:
                gate_up = self._gemm(
                    x, 0, alignment, gammas, self.topk, rows, workspace,
                    clear=not internal,
                )
            activated = swiglu(
                gate_up, gammas, src2dst, self.gate_cap, self.up_cap
            )
            if self.reference:
                down = bf16_gemm(activated, self.w2_weight, alignment, 1, rows)
            else:
                # SiTU has consumed gate_up on this stream; its storage can
                # now hold down without changing any arithmetic or reduction.
                down = self._gemm(
                    activated, 1, alignment, gammas, 1, rows, workspace,
                    clear=not internal,
                )
        if not reduce:
            return down, src2dst
        if x.device.type == "cpu":
            out = x.new_zeros(x.shape, dtype=torch.float32)
            for slot in range(self.topk):
                index = src2dst.reshape(-1, self.topk)[:, slot].long()
                if rows:
                    out += torch.where(
                        index[:, None] >= 0, down[index.clamp_min(0)].float(), 0
                    )
            out = out.bfloat16()
        elif rows:
            from vllm.models.inkling2.nvidia.ops.moe import combine
            out = combine(down, src2dst, self.topk, torch.bfloat16)
        else:
            out = x.new_empty(x.shape)
        if self.ep_size == 1:
            return out
        from vllm.distributed import tensor_model_parallel_all_reduce
        return tensor_model_parallel_all_reduce(out)


def has_inkling2_marlin_experts(model: object) -> bool:
    """Whether capture needs the Inkling2 Marlin memory policy."""
    return isinstance(model, nn.Module) and any(
        isinstance(layer, Inkling2MarlinExperts) for layer in model.modules()
    )
