# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image contracts from vLLM #68296, with Merlin's served pixel default."""

import copy
import math
from dataclasses import dataclass, fields

import torch

from vllm.exceptions import VLLMValidationError

# The served upper limit, the one place that sets it. The pack's own is 4,194,304;
# plain digits read right up to this size on 4 x RTX 3090.
IMAGE_PIXELS = 8_388_608
IMAGE_MIN_PIXELS = 4096  # the pack's own lower limit: small pictures keep their size
IMAGE_START, IMAGE_END, IMAGE_PAD = 120118, 120119, 120120
VIDEO_PAD = 120124
IMAGE_PLACEHOLDER = (
    "<｜hy_image▁start:opensource｜>"
    "<｜hy_image▁pad:opensource｜>"
    "<｜hy_image▁end:opensource｜>"
)


def resize_shape(height, width, min_pixels=IMAGE_MIN_PIXELS, max_pixels=IMAGE_PIXELS):
    if min(height, width, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError("Invalid image dimensions or pixel budget")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Image aspect ratio exceeds 200")
    h, w = max(32, round(height / 32) * 32), max(32, round(width / 32) * 32)
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(32, math.floor(height / scale / 32) * 32)
        w = max(32, math.floor(width / scale / 32) * 32)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * scale / 32) * 32, math.ceil(width * scale / 32) * 32
    if h * w > max_pixels:
        raise ValueError("Patch rounding exceeds the requested pixel budget")
    return h, w


def image_tokens(grid):
    t, h, w = map(int, grid)
    if t != 1 or min(h, w) <= 0 or h % 2 or w % 2:
        raise ValueError("Expected one positive, even image patch grid")
    return h // 2 * (w // 2 + 1)


def image_positions(num_tokens, pictures):
    """Upstream image-only T/H/W layout, including the learned newline column.

    ``pictures`` are (first picture token, patch grid) pairs, from the request's
    own features (``picture_place``). Every other token is text, the picture
    markers a user wrote as text among them: nothing is searched for.
    """
    positions = torch.empty((3, num_tokens), dtype=torch.long)
    cursor = base = 0
    for begin, grid in sorted(pictures, key=lambda picture: picture[0]):
        end = begin + image_tokens(grid)
        if begin < cursor or end > num_tokens:
            raise ValueError("Pictures overlap or leave the prompt")
        positions[:, cursor:begin] = torch.arange(begin - cursor) + base
        base += begin - cursor
        rows, cols = int(grid[1]) // 2, int(grid[2]) // 2 + 1
        positions[0, begin:end] = base
        positions[1, begin:end] = torch.arange(rows).repeat_interleave(cols) + base
        positions[2, begin:end] = torch.arange(cols).repeat(rows) + base
        base += max(rows, cols)
        cursor = end
    positions[:, cursor:] = torch.arange(num_tokens - cursor) + base
    delta = int(positions.max()) + 1 - num_tokens if num_tokens else 0
    return positions, delta


def picture_place(feature):
    """(first picture token, patch grid) of one request feature.

    Raises ValueError, and nothing else, for a feature whose grid does not fit
    its place. Our own processor never makes one; a client that sends finished
    features can, with anything in them.
    """
    try:
        return _picture_place(feature)
    except (TypeError, IndexError, KeyError, AttributeError, RuntimeError,
            OverflowError) as error:
        raise ValueError(f"unreadable: {type(error).__name__}: {error}") from error


def _picture_place(feature):
    if feature.modality != "image":
        raise ValueError(f"{feature.modality!r} is not a picture")
    if feature.data is None or "image_grid_thw" not in feature.data:
        raise ValueError("no patch grid")
    grid = feature.data["image_grid_thw"].data
    if (
        not isinstance(grid, torch.Tensor) or grid.numel() != 3
        or grid.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("the patch grid is not three whole numbers")
    grid = grid.reshape(3).tolist()
    place = feature.mm_position
    begin, mask = place.offset, place.is_embed
    if mask is not None and (mask.dtype != torch.bool or mask.shape != (place.length,)):
        raise ValueError("the placeholder mask does not fit its place")
    if place.get_num_embeds() != image_tokens(grid):
        raise ValueError(f"{place.get_num_embeds()} places for patch grid {grid}")
    if mask is not None:
        first = int(mask.int().argmax())
        if not bool(mask[first:first + image_tokens(grid)].all()):
            raise ValueError("the places are not in one run")
        begin += first
    return begin, grid


def check_request_pictures(request):
    """Second line: the frontend takes this model's own features only
    (``refuse_foreign_input``). EngineCore calls this once per request, before
    scheduling; whatever does not fit is refused here for its own client, and
    nothing of it reaches the worker or a cache shared by content hash.
    """
    places = []
    for number, feature in enumerate(request.mm_features):
        try:
            places.append(picture_place(feature))
            if set(feature.data) != {"pixel_values", "image_grid_thw"}:
                raise ValueError(f"unknown parts {sorted(map(str, feature.data))}")
            pixels = getattr(feature.data["pixel_values"], "data", None)
            shape = (places[-1][1][1] * places[-1][1][2], 768)
            if not isinstance(pixels, torch.Tensor) or tuple(pixels.shape) != shape:
                raise ValueError(f"the pixels are not {shape}")
            if not pixels.is_floating_point():
                raise ValueError(f"the pixels are {pixels.dtype}")
        except (ValueError, TypeError, AttributeError) as error:
            raise VLLMValidationError(
                f"Picture {number} cannot be used: {error}", parameter="features",
            ) from error
    cursor = 0
    for begin, grid in sorted(places, key=lambda picture: picture[0]):
        if begin < cursor:
            raise VLLMValidationError("Pictures overlap", parameter="features")
        cursor = begin + image_tokens(grid)
    ids = request.prompt_token_ids  # a list or an array
    if ids is None or cursor > len(ids):
        raise VLLMValidationError("A picture leaves the prompt", parameter="features")


# Interleaved M-RoPE section of the Hy4 Flash checkpoint (T, H, W pairs).
DEFAULT_MROPE_SECTION = (12, 10, 10)


@dataclass
class HY4VisionConfig:
    """The checkpoint's vision_config fields the tower reads."""

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    patch_size: int = 16
    spatial_merge_size: int = 2
    out_hidden_size: int = 3072
    rms_norm_eps: float = 1e-5
    max_image_size: int = 2048
    interpolate_mode: str = "bilinear"
    projector_type: str = "rmsnorm_mlp_adapter"
    perceive_intermediate_size: int | None = None
    use_image_newline_token: bool = True
    use_2d_rope: bool = False
    cat_extra_token: int = 0
    hidden_act: str = "gelu"

    @classmethod
    def from_dict(cls, values):
        keys = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in keys})


def mrope_section(rope_parameters):
    """The interleaved M-RoPE section for ``rotate_axes``; refuses other layouts.

    A per-layer-type RoPE dict (nested) is searched for its section too.
    """
    rope = rope_parameters or {}
    candidates = [rope, *(v for v in rope.values() if isinstance(v, dict))]
    for params in candidates:
        if "mrope_section" in params:
            if params.get("mrope_interleaved", True) is not True:
                raise ValueError("Hy4 requires interleaved M-RoPE")
            section = tuple(int(x) for x in params["mrope_section"])
            if len(section) != 3:
                raise ValueError("Hy4 M-RoPE needs a three-axis section")
            return section
    return DEFAULT_MROPE_SECTION


def restore_picture_config(config):
    """The combined checkpoint loads as the text class. Put back what that class
    leaves out: the M-RoPE section and the picture token ids."""
    section = list(mrope_section(config.rope_parameters))
    rope = copy.deepcopy(config.rope_parameters)
    for params in [v for v in rope.values() if isinstance(v, dict)] or [rope]:
        params.update(mrope_section=section, mrope_interleaved=True)
    config.rope_parameters = rope
    config.image_start_token_id, config.image_end_token_id = IMAGE_START, IMAGE_END
    config.image_token_id, config.video_token_id = IMAGE_PAD, VIDEO_PAD


def pair_axes(section):
    """The M-RoPE axis (0 = t, 1 = h, 2 = w) of each rotary pair.

    Interleaved layout, as upstream ``apply_interleaved_rope``: pair ``i``
    takes h when ``i % 3 == 1`` and ``i < 3 * section[1]``, w when
    ``i % 3 == 2`` and ``i < 3 * section[2]``, t otherwise.
    """
    pair = torch.arange(sum(section))
    axis = torch.zeros_like(pair)
    axis = torch.where((pair % 3 == 1) & (pair < 3 * section[1]), 1, axis)
    return torch.where((pair % 3 == 2) & (pair < 3 * section[2]), 2, axis)


def _check_layout(positions, query, section):
    if positions.shape != (3, query.shape[0]) or sum(section) * 2 != query.shape[-1]:
        raise ValueError("Invalid interleaved M-RoPE layout")


def rotate_axes(rotary, positions, query, key, section=(12, 10, 10), axis=None):
    """Select pairs from the SAME stock rotary operation on each axis.

    Equal axes therefore retain stock's trig table, accumulation and rounding.
    The one-dimensional legacy target/draft path calls stock directly. This is
    the three-call form, kept for a stock (cached-table) rotary; the
    on-the-fly rotary takes one call with merged rows (``AxisRotary``).
    ``axis`` is the per-element axis map (``pair_axes`` repeated per pair);
    it is rebuilt when not given.
    """
    if positions.ndim == 1:
        return rotary(positions, query, key)
    _check_layout(positions, query, section)
    if axis is None:
        axis = pair_axes(section).repeat_interleave(2).reshape(1, 1, -1)
    axis = axis.to(query.device)
    q_out, k_out = torch.empty_like(query), torch.empty_like(key)
    for index in range(3):
        q_axis, k_axis = rotary(positions[index], query.clone(), key.clone())
        q_out = torch.where(axis == index, q_axis, q_out)
        k_out = torch.where(axis == index, k_axis, k_out)
    return q_out, k_out


class AxisRotary(torch.nn.Module):
    """M-RoPE over a stock 1-D rotary (the sm_86 Hy4 path).

    1-D positions call the stock rotary unchanged. Three-axis positions on
    the on-the-fly rotary (MERLIN_HY4_ROPE_ON_THE_FLY=1) take ONE rotary call
    per layer: each axis' cos/sin rows come from the rotary's own
    ``compute_cos_sin`` (the values the per-axis calls used), are merged per
    pair by the interleaved section, and are cached once per forward on the
    RoPE scope (keyed on the 3-axis positions tensor). The rotation is the
    rotary's own kernel at the step-local indices, as on the text class, so
    each pair gets the bytes of its axis' 1-D rotation; equal axes give the
    1-D path's bytes. A stock cached-table rotary keeps ``rotate_axes``.
    The query and key may come flattened to ``[tokens, heads * rope_dim]``
    (the M-RoPE call shape) or per head.
    """

    def __init__(self, rotary, section):
        super().__init__()
        self.rotary = rotary
        self.section = tuple(section)
        self.head_size = 2 * sum(self.section)
        self.is_neox_style = getattr(rotary, "is_neox_style", False)
        from vllm.merlin.hy4_rope import OnTheFlyRotaryEmbedding

        self.merged = isinstance(rotary, OnTheFlyRotaryEmbedding)
        axes = pair_axes(self.section)
        # cos/sin row columns: [cos per pair | sin per pair].
        columns = axes.repeat(2)
        self.register_buffer("axis_h", columns == 1, persistent=False)
        self.register_buffer("axis_w", columns == 2, persistent=False)
        self.register_buffer(
            "axis_elements",
            axes.repeat_interleave(2).reshape(1, 1, -1),
            persistent=False,
        )

    def _masks(self, device):
        if self.axis_h.device != device:
            self.axis_h = self.axis_h.to(device)
            self.axis_w = self.axis_w.to(device)
            self.axis_elements = self.axis_elements.to(device)
        return self.axis_h, self.axis_w

    def merged_cos_sin(self, positions, dtype, shared=False):
        """``[tokens, rotary_dim]`` rows: each pair's cos/sin from its axis.

        ``shared``: the caller vouches that every layer of the current RoPE
        scope passes these coordinates, so the rows are computed once."""
        from vllm.merlin.hy4_rope import _ACTIVE_ROPE_SCOPE, _is_cuda_capturing

        rotary = self.rotary
        scope = None if torch.compiler.is_compiling() else _ACTIVE_ROPE_SCOPE.get()
        key = None
        if scope is not None and (shared or positions is scope.positions):
            inv_freq = rotary._match_inv_freq_device(positions.device)
            key = (
                "hy4-mrope",
                self.section,
                inv_freq.data_ptr(),
                tuple(inv_freq.shape),
                tuple(inv_freq.stride()),
                inv_freq.dtype,
                inv_freq.device,
                dtype,
                _is_cuda_capturing(positions),
            )
            cached = scope.cos_sin.get(key)
            if cached is not None:
                scope.cos_sin_hits += 1
                return cached
        axis_h, axis_w = self._masks(positions.device)
        rows = [rotary.compute_cos_sin(positions[i], dtype) for i in range(3)]
        merged = torch.where(axis_w, rows[2], torch.where(axis_h, rows[1], rows[0]))
        if key is not None:
            scope.inv_freqs.append(inv_freq)
            scope.cos_sin[key] = merged
            scope.cos_sin_misses += 1
        return merged

    def _turn(self, positions, query, key, cos_sin):
        """The stock rotary's own kernel on given rows, at step-local indices."""
        rotary = self.rotary
        steps = rotary._step_positions(positions)
        kernel = getattr(rotary._forward_method, "__name__", "")
        if kernel in ("forward_cuda", "forward_hip", "forward_cpu"):
            from vllm import _custom_ops as ops

            ops.rotary_embedding(
                steps, query, key, rotary.head_size, cos_sin, rotary.is_neox_style,
            )
            return query, key
        return rotary.forward_static(
            steps, query, key, rotary.head_size, rotary.rotary_dim, cos_sin,
            rotary.is_neox_style,
        )

    def forward(self, positions, query, key, shared=False):
        if positions.ndim == 1:
            return self.rotary(positions, query, key)
        tokens = positions.shape[-1]
        q = query.reshape(tokens, -1, self.head_size)
        k = key.reshape(tokens, -1, self.head_size)
        if self.merged:
            _check_layout(positions, q, self.section)
            cos_sin = self.merged_cos_sin(positions, q.dtype, shared)
            q, k = self._turn(positions[0], q, k, cos_sin)
        else:
            self._masks(q.device)
            q, k = rotate_axes(
                self.rotary, positions, q, k, self.section, self.axis_elements
            )
        return q.reshape(query.shape), k.reshape(key.shape)


class PictureCoordinates:
    """Where the step's three-axis coordinates are: the model state's persistent
    buffer, filled before each forward and read by the captured graphs.

    The text model gets sequence offsets, as without pictures. Whoever needs
    the coordinates takes them here for the same rows.
    """

    def __init__(self):
        self.buffer = None

    def of(self, offsets):
        if self.buffer is None:
            raise RuntimeError("Hy4 pictures: the model state has no coordinates")
        return self.buffer[:, :offsets.shape[0]]


def picture_rotary(axis, coordinates):
    """A copy of the 1-D rotary ``axis`` wraps, of the same class, that turns by
    the step's coordinates instead of the offsets it is called with."""
    from vllm.merlin.hy4_rope import _ACTIVE_ROPE_SCOPE

    rotary = copy.copy(axis.rotary)

    def forward(offsets, query, key):
        scope = None if torch.compiler.is_compiling() else _ACTIVE_ROPE_SCOPE.get()
        shared = scope is not None and offsets is scope.positions
        return axis(coordinates.of(offsets), query, key, shared)

    rotary.forward = forward
    return rotary


def merge_image_embeddings(inputs, embeddings, mask):
    """Copy scheduled image slices without a second CUDA embedding tensor.

    The PP relay caches complete images on the host. Gather supplies only the
    current token chunk; contiguous destination runs accept CPU-to-CUDA copy_
    directly, without moving the complete image or concatenating CUDA slices.
    """
    if mask is None:
        raise ValueError("Missing image embedding mask")
    indices = mask.nonzero(as_tuple=True)[0].tolist()
    if len(indices) != sum(value.shape[0] for value in embeddings):
        raise ValueError("Image embeddings do not match the embedding mask")
    offset = 0
    for value in embeddings:
        begin = 0
        while begin < value.shape[0]:
            end = begin + 1
            while (
                end < value.shape[0]
                and indices[offset + end] == indices[offset + end - 1] + 1
            ):
                end += 1
            dest = indices[offset + begin]
            # Blocking H2D is intentional: the cache may be evicted next step.
            inputs[dest:dest + end - begin].copy_(value[begin:end])
            begin = end
        offset += value.shape[0]
    return inputs


def _rotary_table(rotary):
    """The 1-D rotary's frequency data: ``inv_freq`` (on-the-fly) or its table."""
    table = getattr(rotary, "inv_freq", None)
    return table if table is not None else getattr(rotary, "cos_sin_cache", None)


def same_1d_rotary(a, b):
    """True when two 1-D rotaries give the same rotation at the same position:
    same class, layout and frequencies (``inv_freq``, or the cached cos/sin
    rows both tables hold)."""
    if type(a) is not type(b):
        return False
    for name in ("head_size", "rotary_dim", "is_neox_style", "base"):
        if getattr(a, name, None) != getattr(b, name, None):
            return False
    ta, tb = _rotary_table(a), _rotary_table(b)
    if ta is None or tb is None:
        return False
    if getattr(a, "inv_freq", None) is None:
        rows = min(ta.shape[0], tb.shape[0])
        ta, tb = ta[:rows], tb[:rows]
    return (
        ta.dtype == tb.dtype
        and ta.shape == tb.shape
        and torch.equal(ta, tb.to(ta.device))
    )


def draft_rope_positions(out, logical, delta, request_indices, active, width):
    """Post-prompt queries are text: all three axes equal logical + delta."""
    batch = request_indices.numel()
    offsets = delta[request_indices.clamp_min(0).long()].to(logical.dtype)
    offsets = torch.where(active[:batch], offsets, 0)
    out[:batch * width].copy_(
        (logical[:batch * width].reshape(batch, width) + offsets[:, None]).flatten()
    )
