// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Muse Glimmer (1.0 and 1.5) multimodal model spec: image and video lanes.
//!
//! Mirrors vLLM `vllm/model_executor/models/muse_glimmer.py` (including PR #75696
//! `video_compression_ratio` for Muse Glimmer 1.5) and Hugging Face
//! `MuseGlimmerImageProcessor` / `MuseGlimmerVideoProcessor` /
//! `MuseGlimmerProcessor`:
//!
//! - Placeholders: `<|patch|>` (image) and `<|video|>` (video). Structural token
//!   ids are resolved from the tokenizer vocabulary (`<|image_start|>`,
//!   `<|image_end|>`, `<|vid_start|>`, `<|vid_end|>`, `<|vid_frame_separator|>`)
//!   and config (`image_token_id`, `video_token_id`).
//! - Image expansion: `[<|image_start|>] + [image_token_id] * n + [<|image_end|>]`,
//!   with `n = (grid_h * grid_w) / merge_size^2`.
//! - Video expansion: `[<|vid_start|>]`, then per temporal group
//!   `"Time: {ts:.1}s"` (encoded with the model tokenizer) followed by
//!   `[video_token_id] * tokens_per_group`, followed by `<|vid_frame_separator|>`
//!   (or `<|vid_end|>` after the last group).
//!   `tokens_per_group = (grid_h * grid_w) / (merge_size^2 * video_compression_ratio)`.
//! - Patch layout: flattened rows of shape `[total_patches, temporal_patch_size * 3 * patch_size^2]`
//!   laid out `(temporal, channel, patch_h, patch_w)` — NOT `(channel, temporal)`.
//! - Engine tensor keys: `pixel_values` + `image_grid_thw` (+ `image_patch_counts`
//!   for flat slicing, kept on CPU) and `pixel_values_videos` + `video_grid_thw`
//!   (+ `video_patch_counts`, kept on CPU).

use std::collections::HashMap;

use image::{DynamicImage, GenericImageView, RgbImage};
use ndarray::ArrayD;
use serde_json::Value;

use llm_multimodal::registry::{
    ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult,
};
use llm_multimodal::{
    EncoderFieldLayouts, FieldLayout, FrameSampling, MediaItemInfo, Modality,
    ModelSpecificValue, PreProcessorConfig, PreprocessedEncoderInputs, PromptReplacement,
    RgbFrameRef, TokenId, TransformError, VideoClipOptions, VideoSamplingInfo, VisionPreProcessor,
};

use super::muse_spark::processor::{find_resize_target, to_rgb_composited};
use super::muse_spark::transform::resize_lanczos_pil_rgb;

const PATCH_TOKEN: &str = "<|patch|>";
const VIDEO_TOKEN: &str = "<|video|>";
const IMAGE_START_TOKEN: &str = "<|image_start|>";
const IMAGE_END_TOKEN: &str = "<|image_end|>";
const VID_START_TOKEN: &str = "<|vid_start|>";
const VID_END_TOKEN: &str = "<|vid_end|>";
const VID_FRAME_SEPARATOR_TOKEN: &str = "<|vid_frame_separator|>";

const DEFAULT_PATCH_SIZE: usize = 14;
const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;
const DEFAULT_MAX_VIDEO_FRAME_TOKENS: usize = 256;
const DEFAULT_NUM_FRAMES: usize = 600;
const DEFAULT_FPS: f64 = 2.0;
const DEFAULT_RESCALE_FACTOR: f64 = 1.0 / 255.0;
const DEFAULT_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
const DEFAULT_STD: [f64; 3] = [0.5, 0.5, 0.5];
const DEFAULT_IMAGE_TOKEN_ID: TokenId = 200092;
const DEFAULT_VIDEO_TOKEN_ID: TokenId = 200091;

/// Integer square root validation matching `configuration_muse_glimmer.py`.
fn validate_video_compression_ratio(ratio: usize) -> Result<(usize, usize), String> {
    let pool = (ratio as f64).sqrt().round() as usize;
    if ratio < 1 || pool * pool != ratio {
        return Err(format!(
            "MuseGlimmer video_compression_ratio must be a positive perfect square (e.g. 1, 4, 16), got {ratio}"
        ));
    }
    Ok((ratio, pool))
}

fn three(values: Option<&[f64]>) -> Option<[f64; 3]> {
    match values {
        Some(&[r, g, b]) => Some([r, g, b]),
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct MuseGlimmerVisionParams {
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    video_compression_ratio: usize,
    pool_factor: usize,
    max_image_tokens: usize,
    max_video_frame_tokens: usize,
    num_frames: usize,
    fps: f64,
    do_resize: bool,
    do_rescale: bool,
    do_normalize: bool,
    rescale_factor: f64,
    image_mean: [f64; 3],
    image_std: [f64; 3],
}

impl Default for MuseGlimmerVisionParams {
    fn default() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            video_compression_ratio: 1,
            pool_factor: 1,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            max_video_frame_tokens: DEFAULT_MAX_VIDEO_FRAME_TOKENS,
            num_frames: DEFAULT_NUM_FRAMES,
            fps: DEFAULT_FPS,
            do_resize: true,
            do_rescale: true,
            do_normalize: true,
            rescale_factor: DEFAULT_RESCALE_FACTOR,
            image_mean: DEFAULT_MEAN,
            image_std: DEFAULT_STD,
        }
    }
}

impl MuseGlimmerVisionParams {
    fn from_configs(
        model_config: &Value,
        config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Self> {
        let mut params = Self::default();
        if config.patch_size.is_some() {
            params.patch_size = config.get_patch_size(params.patch_size).max(1);
        }
        if let Some(temporal) = config.temporal_patch_size {
            params.temporal_patch_size = temporal.max(1);
        }
        if let Some(merge) = config.merge_size {
            params.merge_size = merge.max(1);
        }
        if let Some(mean) = three(config.image_mean.as_deref()) {
            params.image_mean = mean;
        }
        if let Some(std) = three(config.image_std.as_deref()) {
            params.image_std = std;
        }
        if let Some(v) = config.do_resize {
            params.do_resize = v;
        }
        if let Some(v) = config.do_rescale {
            params.do_rescale = v;
        }
        if let Some(v) = config.do_normalize {
            params.do_normalize = v;
        }
        if let Some(v) = config.rescale_factor {
            params.rescale_factor = v;
        }
        if let Some(v) = config.get_extra::<usize>("max_image_tokens") {
            params.max_image_tokens = v.max(1);
        }
        if let Some(v) = config.get_extra::<usize>("max_video_frame_tokens") {
            params.max_video_frame_tokens = v.max(1);
        }
        if let Some(v) = config.get_extra::<usize>("num_frames") {
            params.num_frames = v.max(1);
        }
        if let Some(v) = config.get_extra::<f64>("fps")
            && v.is_finite()
            && v > 0.0
        {
            params.fps = v;
        }
        if modality == Modality::Video {
            let ratio = model_config
                .get("vision_config")
                .and_then(|v| v.get("video_compression_ratio"))
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .or_else(|| config.get_extra::<usize>("video_compression_ratio"))
                .unwrap_or(1);
            let (ratio, pool) = validate_video_compression_ratio(ratio).map_err(|_| {
                ModelRegistryError::InvalidPreprocessedField {
                    field: "video_compression_ratio".to_string(),
                }
            })?;
            params.video_compression_ratio = ratio;
            params.pool_factor = pool;
        }
        Ok(params)
    }

    fn resize_factor(&self, is_video: bool) -> usize {
        if is_video {
            self.patch_size * self.merge_size * self.pool_factor
        } else {
            self.patch_size * self.merge_size
        }
    }

    fn max_tokens(&self, is_video: bool) -> usize {
        if is_video {
            self.max_video_frame_tokens
        } else {
            self.max_image_tokens
        }
    }

    fn patch_dim(&self) -> usize {
        self.temporal_patch_size * 3 * self.patch_size * self.patch_size
    }

    fn normalize_channel(&self, byte: u8, channel: usize) -> f32 {
        let mut value = byte as f32;
        if self.do_rescale {
            value *= self.rescale_factor as f32;
        }
        if self.do_normalize {
            value = (value - self.image_mean[channel] as f32) / self.image_std[channel] as f32;
        }
        value
    }
}

/// Convert an `RgbImage` into normalized CHW `f32` planes `[3, H, W]`.
fn rgb_to_normalized_chw(image: &RgbImage, params: &MuseGlimmerVisionParams) -> Vec<f32> {
    let w = image.width() as usize;
    let h = image.height() as usize;
    let hw = h * w;
    let mut chw = vec![0.0_f32; 3 * hw];
    let raw = image.as_raw();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = (row + x) * 3;
            let pos = row + x;
            chw[pos] = params.normalize_channel(raw[idx], 0);
            chw[hw + pos] = params.normalize_channel(raw[idx + 1], 1);
            chw[2 * hw + pos] = params.normalize_channel(raw[idx + 2], 2);
        }
    }
    chw
}

/// Patchify a temporal group of `frames` (length == `temporal_patch_size`),
/// each `[3, H, W]`, into `[grid_h * grid_w, temporal_patch_size * 3 * patch_size * patch_size]`
/// in `(gh, gw, t, c, ph, pw)` order (matching `MuseGlimmerImageProcessor.patchify`
/// and `MuseGlimmerVideoProcessor.patchify`).
fn append_temporal_group_patches(
    frames_chw: &[&[f32]],
    grid_h: usize,
    grid_w: usize,
    params: &MuseGlimmerVisionParams,
    out: &mut Vec<f32>,
) {
    let ps = params.patch_size;
    let w = grid_w * ps;
    let h = grid_h * ps;
    let hw = h * w;
    debug_assert_eq!(frames_chw.len(), params.temporal_patch_size);

    out.reserve(grid_h * grid_w * params.patch_dim());
    for gh in 0..grid_h {
        for gw in 0..grid_w {
            for frame in frames_chw {
                for c in 0..3 {
                    let plane = c * hw;
                    for ph in 0..ps {
                        let y = gh * ps + ph;
                        let start = plane + y * w + gw * ps;
                        out.extend_from_slice(&frame[start..start + ps]);
                    }
                }
            }
        }
    }
}

struct MuseGlimmerImageProcessor {
    params: MuseGlimmerVisionParams,
}

impl MuseGlimmerImageProcessor {
    fn new(params: MuseGlimmerVisionParams) -> Self {
        Self { params }
    }

    fn preprocess_one(
        &self,
        image: &DynamicImage,
    ) -> Result<(Vec<f32>, usize, usize), TransformError> {
        let params = &self.params;
        let rgb = to_rgb_composited(image);
        let (in_w, in_h) = (rgb.width() as usize, rgb.height() as usize);
        let (target_h, target_w) = if params.do_resize {
            let factor = params.resize_factor(false);
            find_resize_target(in_h, in_w, factor, factor, 1, params.max_tokens(false), false)?.0
        } else {
            (in_h, in_w)
        };
        if target_h % params.patch_size != 0 || target_w % params.patch_size != 0 {
            return Err(TransformError::ShapeError(format!(
                "MuseGlimmer image size ({target_h}, {target_w}) must be divisible by patch_size={}",
                params.patch_size
            )));
        }
        let resized = if target_w != in_w || target_h != in_h {
            resize_lanczos_pil_rgb(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                target_w as u32,
                target_h as u32,
            )?
        } else {
            rgb
        };
        let grid_h = target_h / params.patch_size;
        let grid_w = target_w / params.patch_size;
        let chw = rgb_to_normalized_chw(&resized, params);
        let frame_refs: Vec<&[f32]> = vec![chw.as_slice(); params.temporal_patch_size];
        let mut patches = Vec::new();
        append_temporal_group_patches(&frame_refs, grid_h, grid_w, params, &mut patches);
        Ok((patches, grid_h, grid_w))
    }
}

impl VisionPreProcessor for MuseGlimmerImageProcessor {
    fn default_mean(&self) -> [f64; 3] {
        DEFAULT_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        DEFAULT_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let params = &self.params;
        let merge_sq = params.merge_size * params.merge_size;
        let patch_dim = params.patch_dim();

        let mut all_patches = Vec::new();
        let mut grids = Vec::with_capacity(images.len() * 3);
        let mut patch_counts = Vec::with_capacity(images.len());
        let mut token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());

        for image in images {
            let (patches, gh, gw) = self.preprocess_one(image)?;
            let n_patches = gh * gw;
            if n_patches % merge_sq != 0 {
                return Err(TransformError::ShapeError(format!(
                    "MuseGlimmer image grid ({gh}, {gw}) is not divisible by merge_size^2={merge_sq}"
                )));
            }
            all_patches.extend_from_slice(&patches);
            grids.extend_from_slice(&[1_i64, gh as i64, gw as i64]);
            patch_counts.push(n_patches as i64);
            token_counts.push(n_patches / merge_sq);
            item_sizes.push(image.dimensions());
        }

        let total_patches: usize = patch_counts.iter().map(|&c| c as usize).sum();
        let encoder_input = ArrayD::from_shape_vec(vec![total_patches, patch_dim], all_patches)
            .map_err(|e| {
                TransformError::ShapeError(format!(
                    "failed to build MuseGlimmer pixel_values [{total_patches}, {patch_dim}]: {e}"
                ))
            })?;
        let batch = images.len();

        Ok(
            PreprocessedEncoderInputs::new(encoder_input, token_counts, item_sizes)
                .with_extra("image_grid_thw", ModelSpecificValue::int_2d(grids, batch, 3))
                .with_extra("image_patch_counts", ModelSpecificValue::int_1d(patch_counts)),
        )
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let params = &self.params;
        let factor = params.resize_factor(false);
        let ((target_h, target_w), _) = find_resize_target(
            height as usize,
            width as usize,
            factor,
            factor,
            1,
            params.max_tokens(false),
            false,
        )?;
        let gh = target_h / params.patch_size;
        let gw = target_w / params.patch_size;
        Ok((gh * gw) / (params.merge_size * params.merge_size))
    }

    fn model_name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

struct MuseGlimmerVideoProcessor {
    params: MuseGlimmerVisionParams,
}

impl MuseGlimmerVideoProcessor {
    fn new(params: MuseGlimmerVisionParams) -> Self {
        Self { params }
    }

    fn preprocess_frames(
        &self,
        frames: &[RgbImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let params = &self.params;
        if frames.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let in_w = frames[0].width() as usize;
        let in_h = frames[0].height() as usize;
        let (target_h, target_w) = if params.do_resize {
            let factor = params.resize_factor(true);
            find_resize_target(in_h, in_w, factor, factor, 1, params.max_tokens(true), false)?.0
        } else {
            (in_h, in_w)
        };
        if target_h % params.patch_size != 0 || target_w % params.patch_size != 0 {
            return Err(TransformError::ShapeError(format!(
                "MuseGlimmer video size ({target_h}, {target_w}) must be divisible by patch_size={}",
                params.patch_size
            )));
        }

        let grid_h = target_h / params.patch_size;
        let grid_w = target_w / params.patch_size;
        let min_div = params.merge_size * params.pool_factor;
        if grid_h % min_div != 0 || grid_w % min_div != 0 {
            return Err(TransformError::ShapeError(format!(
                "MuseGlimmer video grid ({grid_h}, {grid_w}) must be divisible by merge_size * pool_factor ({min_div})"
            )));
        }

        // Convert/resize each frame once, then pad to a multiple of temporal_patch_size
        // by repeating the last frame.
        let mut norm_frames: Vec<Vec<f32>> = Vec::with_capacity(frames.len());
        for frame in frames {
            let resized = if frame.width() as usize != target_w || frame.height() as usize != target_h {
                resize_lanczos_pil_rgb(
                    frame.as_raw(),
                    frame.width(),
                    frame.height(),
                    target_w as u32,
                    target_h as u32,
                )?
            } else {
                frame.clone()
            };
            norm_frames.push(rgb_to_normalized_chw(&resized, params));
        }

        let t_patch = params.temporal_patch_size;
        let rem = norm_frames.len() % t_patch;
        if rem != 0 {
            let pad = t_patch - rem;
            let last = norm_frames.last().ok_or(TransformError::EmptyBatch)?.clone();
            for _ in 0..pad {
                norm_frames.push(last.clone());
            }
        }

        let grid_t = norm_frames.len() / t_patch;
        let patch_dim = params.patch_dim();
        let total_patches = grid_t * grid_h * grid_w;
        let mut all_patches = Vec::with_capacity(total_patches * patch_dim);
        for g in 0..grid_t {
            let refs: Vec<&[f32]> = norm_frames[g * t_patch..(g + 1) * t_patch]
                .iter()
                .map(Vec::as_slice)
                .collect();
            append_temporal_group_patches(&refs, grid_h, grid_w, params, &mut all_patches);
        }

        let video_merge_len =
            params.merge_size * params.merge_size * params.video_compression_ratio;
        let tokens_per_group = (grid_h * grid_w) / video_merge_len;
        let total_tokens = grid_t * tokens_per_group;

        let encoder_input = ArrayD::from_shape_vec(vec![total_patches, patch_dim], all_patches)
            .map_err(|e| {
                TransformError::ShapeError(format!(
                    "failed to build MuseGlimmer pixel_values_videos [{total_patches}, {patch_dim}]: {e}"
                ))
            })?;

        Ok(PreprocessedEncoderInputs::new(
            encoder_input,
            vec![total_tokens],
            vec![(in_w as u32, in_h as u32)],
        )
        .with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(vec![grid_t as i64, grid_h as i64, grid_w as i64], 1, 3),
        )
        .with_extra(
            "video_patch_counts",
            ModelSpecificValue::int_1d(vec![total_patches as i64]),
        ))
    }
}

impl VisionPreProcessor for MuseGlimmerVideoProcessor {
    fn default_mean(&self) -> [f64; 3] {
        DEFAULT_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        DEFAULT_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let frames: Vec<RgbImage> = images.iter().map(|img| to_rgb_composited(img)).collect();
        self.preprocess_frames(&frames)
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let rgb_frames: Vec<RgbImage> = frames.iter().map(to_rgb_composited).collect();
        self.preprocess_frames(&rgb_frames)
    }

    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let mut rgb_frames = Vec::with_capacity(frames.len());
        for frame in frames {
            let rgb = RgbImage::from_raw(frame.width, frame.height, frame.data.to_vec())
                .ok_or_else(|| {
                    TransformError::ShapeError(format!(
                        "invalid RGB frame buffer: {} bytes for {}x{}",
                        frame.data.len(),
                        frame.width,
                        frame.height
                    ))
                })?;
            rgb_frames.push(rgb);
        }
        self.preprocess_frames(&rgb_frames)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let params = &self.params;
        let factor = params.resize_factor(true);
        let ((target_h, target_w), _) = find_resize_target(
            height as usize,
            width as usize,
            factor,
            factor,
            1,
            params.max_tokens(true),
            false,
        )?;
        let gh = target_h / params.patch_size;
        let gw = target_w / params.patch_size;
        let video_merge_len =
            params.merge_size * params.merge_size * params.video_compression_ratio;
        Ok((gh * gw) / video_merge_len)
    }

    fn model_name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

pub(super) struct MuseGlimmerSpec;

impl MuseGlimmerSpec {
    fn unsupported(&self, modality: Modality) -> ModelRegistryError {
        ModelRegistryError::UnsupportedModality {
            spec: self.name(),
            modality,
        }
    }

    fn config_token_id(
        metadata: &ModelMetadata,
        key: &str,
        default: TokenId,
    ) -> TokenId {
        metadata
            .config
            .get(key)
            .and_then(Value::as_u64)
            .map(|id| id as TokenId)
            .unwrap_or(default)
    }

    fn encode_text(metadata: &ModelMetadata, text: &str) -> Vec<TokenId> {
        metadata
            .tokenizer
            .encode_text(text)
            .unwrap_or_default()
            .into_iter()
            .map(|token| token as TokenId)
            .collect()
    }

    fn grid_rows(
        preprocessed: &PreprocessedEncoderInputs,
        key: &str,
    ) -> RegistryResult<Vec<[i64; 3]>> {
        match preprocessed.model_specific.get(key) {
            Some(ModelSpecificValue::IntTensor { data, shape })
                if shape.len() == 2 && shape[1] == 3 && data.len() == shape[0] * 3 =>
            {
                Ok(data.chunks_exact(3).map(|r| [r[0], r[1], r[2]]).collect())
            }
            _ => Err(ModelRegistryError::InvalidPreprocessedField {
                field: key.to_string(),
            }),
        }
    }

    fn sampled_group_timestamps(
        sampling: &VideoSamplingInfo,
        temporal_patch_size: usize,
        num_groups: usize,
    ) -> Option<Vec<f64>> {
        if !(sampling.source_fps.is_finite() && sampling.source_fps > 0.0) {
            return None;
        }
        let &last = sampling.frame_indices.last()?;
        let t = temporal_patch_size.max(1);
        Some(
            (0..num_groups)
                .map(|g| {
                    let pos = g * t;
                    let idx = sampling.frame_indices.get(pos).copied().unwrap_or(last);
                    idx as f64 / sampling.source_fps
                })
                .collect(),
        )
    }

    fn image_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let image_start = metadata.token_id(IMAGE_START_TOKEN)?;
        let image_end = metadata.token_id(IMAGE_END_TOKEN)?;
        let image_token_id =
            Self::config_token_id(metadata, "image_token_id", DEFAULT_IMAGE_TOKEN_ID);

        Ok(preprocessed
            .feature_token_counts
            .iter()
            .map(|&count| {
                let mut tokens = Vec::with_capacity(count + 2);
                tokens.push(image_start);
                tokens.extend(std::iter::repeat_n(image_token_id, count));
                tokens.push(image_end);
                PromptReplacement::sequence(Modality::Image, PATCH_TOKEN, tokens)
            })
            .collect())
    }

    fn video_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        media: &[MediaItemInfo],
        preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let vid_start = metadata.token_id(VID_START_TOKEN)?;
        let vid_end = metadata.token_id(VID_END_TOKEN)?;
        let vid_sep = metadata.token_id(VID_FRAME_SEPARATOR_TOKEN)?;
        let video_token_id =
            Self::config_token_id(metadata, "video_token_id", DEFAULT_VIDEO_TOKEN_ID);
        let grids = Self::grid_rows(preprocessed, "video_grid_thw")?;
        if grids.len() != preprocessed.feature_token_counts.len() {
            return Err(ModelRegistryError::InvalidPreprocessedField {
                field: "video_grid_thw".to_string(),
            });
        }
        let temporal_patch_size = preprocessor_config
            .temporal_patch_size
            .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE)
            .max(1);
        let sampling_fps = preprocessor_config
            .get_extra::<f64>("fps")
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .unwrap_or(DEFAULT_FPS);

        grids
            .iter()
            .zip(&preprocessed.feature_token_counts)
            .enumerate()
            .map(|(item_idx, ([t, _, _], &total_tokens))| {
                let num_groups = (*t).max(0) as usize;
                if num_groups == 0 || total_tokens % num_groups != 0 {
                    return Err(ModelRegistryError::InvalidPreprocessedField {
                        field: "video_grid_thw".to_string(),
                    });
                }
                let tokens_per_group = total_tokens / num_groups;
                let group_ts = media
                    .get(item_idx)
                    .and_then(|m| m.video_sampling.as_ref())
                    .and_then(|s| Self::sampled_group_timestamps(s, temporal_patch_size, num_groups));

                let mut tokens = vec![vid_start];
                for g in 0..num_groups {
                    let ts = group_ts
                        .as_ref()
                        .and_then(|v| v.get(g).copied())
                        .unwrap_or_else(|| (g * temporal_patch_size) as f64 / sampling_fps);
                    tokens.extend(Self::encode_text(metadata, &format!("Time: {ts:.1}s")));
                    tokens.extend(std::iter::repeat_n(video_token_id, tokens_per_group));
                    tokens.push(if g + 1 < num_groups { vid_sep } else { vid_end });
                }
                Ok(PromptReplacement::sequence(Modality::Video, VIDEO_TOKEN, tokens))
            })
            .collect()
    }
}

impl ModelProcessorSpec for MuseGlimmerSpec {
    fn name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        if metadata
            .config_model_type()
            .is_some_and(|mt| mt == "muse_glimmer")
        {
            return true;
        }
        let id = metadata.model_id.to_ascii_lowercase();
        id.contains("muse-glimmer") || id.contains("muse_glimmer")
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        self.placeholder_token_for(metadata, Modality::Image)
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        self.placeholder_token_id_for(metadata, Modality::Image)
    }

    fn placeholder_token_for(
        &self,
        _metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<String> {
        match modality {
            Modality::Image => Ok(PATCH_TOKEN.to_string()),
            Modality::Video => Ok(VIDEO_TOKEN.to_string()),
            _ => Err(self.unsupported(modality)),
        }
    }

    fn placeholder_token_id_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<TokenId> {
        match modality {
            Modality::Image => Ok(Self::config_token_id(
                metadata,
                "image_token_id",
                DEFAULT_IMAGE_TOKEN_ID,
            )),
            Modality::Video => Ok(Self::config_token_id(
                metadata,
                "video_token_id",
                DEFAULT_VIDEO_TOKEN_ID,
            )),
            _ => Err(self.unsupported(modality)),
        }
    }

    fn modality_limits(
        &self,
        metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        let has_vision = metadata
            .config
            .get("vision_config")
            .is_some_and(|v| !v.is_null());
        if !has_vision {
            return Ok(HashMap::new());
        }
        Ok(HashMap::from([
            (Modality::Image, usize::MAX),
            (Modality::Video, usize::MAX),
        ]))
    }

    fn vision_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        let params = MuseGlimmerVisionParams::from_configs(model_config, preprocessor_config, modality)?;
        match modality {
            Modality::Image => Ok(Box::new(MuseGlimmerImageProcessor::new(params))),
            Modality::Video => Ok(Box::new(MuseGlimmerVideoProcessor::new(params))),
            _ => Err(self.unsupported(modality)),
        }
    }

    fn default_video_sample_fps(&self) -> Option<f64> {
        Some(DEFAULT_FPS)
    }

    fn default_video_sample_fps_with(&self, config: &PreProcessorConfig) -> Option<f64> {
        Some(
            config
                .get_extra::<f64>("fps")
                .filter(|fps| fps.is_finite() && *fps > 0.0)
                .unwrap_or(DEFAULT_FPS),
        )
    }

    fn video_frame_sampling(&self) -> FrameSampling {
        FrameSampling::TemporalGroups {
            frame_factor: DEFAULT_TEMPORAL_PATCH_SIZE,
            max_frames: DEFAULT_NUM_FRAMES,
        }
    }

    fn video_frame_sampling_with(&self, config: &PreProcessorConfig) -> FrameSampling {
        FrameSampling::TemporalGroups {
            frame_factor: config
                .temporal_patch_size
                .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE)
                .max(1),
            max_frames: config
                .get_extra::<usize>("num_frames")
                .filter(|n| *n > 0)
                .unwrap_or(DEFAULT_NUM_FRAMES),
        }
    }

    fn encoder_input_key_for(&self, modality: Modality) -> Option<String> {
        match modality {
            Modality::Image => Some("pixel_values".to_owned()),
            Modality::Video => Some("pixel_values_videos".to_owned()),
            _ => None,
        }
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        self.image_replacements(metadata, preprocessed)
    }

    fn prompt_replacements_for(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        match modality {
            Modality::Image => self.image_replacements(metadata, preprocessed),
            Modality::Video => {
                self.video_replacements(metadata, preprocessed, &[], &PreProcessorConfig::default())
            }
            _ => Err(self.unsupported(modality)),
        }
    }

    fn prompt_replacements_with_media(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
        media: &[MediaItemInfo],
        preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        match modality {
            Modality::Image => self.image_replacements(metadata, preprocessed),
            Modality::Video => {
                self.video_replacements(metadata, preprocessed, media, preprocessor_config)
            }
            _ => Err(self.unsupported(modality)),
        }
    }

    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        match modality {
            Modality::Image => EncoderFieldLayouts::new(
                FieldLayout::flat("image_patch_counts"),
                HashMap::from([
                    ("image_grid_thw".to_string(), FieldLayout::Batched),
                    ("image_patch_counts".to_string(), FieldLayout::Batched),
                ]),
            ),
            Modality::Video => EncoderFieldLayouts::new(
                FieldLayout::flat("video_patch_counts"),
                HashMap::from([
                    ("video_grid_thw".to_string(), FieldLayout::Batched),
                    ("video_patch_counts".to_string(), FieldLayout::Batched),
                ]),
            ),
            _ => EncoderFieldLayouts::default(),
        }
    }

    fn keep_on_cpu_keys_for(&self, modality: Modality) -> Vec<String> {
        let keys: &[&str] = match modality {
            Modality::Image => &["image_grid_thw", "image_patch_counts"],
            Modality::Video => &["video_grid_thw", "video_patch_counts"],
            _ => &[],
        };
        keys.iter().map(|k| k.to_string()).collect()
    }
}

#[cfg(test)]
mod tests {
    use image::Rgb;
    use serde_json::json;

    use super::*;
    use crate::multimodal::models::test_helpers::TestTokenizer;

    fn test_tokenizer() -> TestTokenizer {
        TestTokenizer::new(&[
            (PATCH_TOKEN, 200092),
            (VIDEO_TOKEN, 200091),
            (IMAGE_START_TOKEN, 200093),
            (IMAGE_END_TOKEN, 200094),
            (VID_START_TOKEN, 200095),
            (VID_END_TOKEN, 200096),
            (VID_FRAME_SEPARATOR_TOKEN, 200097),
        ])
    }

    fn test_config(vcr: usize) -> Value {
        json!({
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "image_token_id": 200092,
            "video_token_id": 200091,
            "vision_config": {
                "patch_size": 14,
                "patch_temporal": 2,
                "merge_size": 2,
                "use_ij_pos_encoding": true,
                "video_compression_ratio": vcr,
            }
        })
    }

    #[test]
    fn matches_muse_glimmer_config_and_rejects_audio() {
        let tok = test_tokenizer();
        let cfg = test_config(4);
        let meta = ModelMetadata {
            model_id: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            tokenizer: &tok,
            config: &cfg,
        };
        assert!(MuseGlimmerSpec.matches(&meta));
        let limits = MuseGlimmerSpec.modality_limits(&meta).unwrap();
        assert_eq!(limits.get(&Modality::Image), Some(&usize::MAX));
        assert_eq!(limits.get(&Modality::Video), Some(&usize::MAX));
        assert!(!limits.contains_key(&Modality::Audio));
        assert_eq!(
            MuseGlimmerSpec.encoder_input_key_for(Modality::Image).as_deref(),
            Some("pixel_values")
        );
        assert_eq!(
            MuseGlimmerSpec.encoder_input_key_for(Modality::Video).as_deref(),
            Some("pixel_values_videos")
        );
        assert!(MuseGlimmerSpec
            .vision_processor(&cfg, &PreProcessorConfig::default(), Modality::Audio)
            .is_err());
    }

    #[test]
    fn image_patchify_order_and_expansion() {
        // 56x28 image: exact factor=28 -> grid_h=1, grid_w=2 -> 2 patches, 2/4?
        // Use 56x56 -> grid_h=4, grid_w=4 -> 16 patches, 4 visual tokens.
        let mut rgb = RgbImage::new(56, 56);
        for y in 0..56u32 {
            for x in 0..56u32 {
                let r = if x < 28 { 255 } else { 0 };
                let g = if y < 28 { 255 } else { 0 };
                let b = 128;
                rgb.put_pixel(x, y, Rgb([r, g, b]));
            }
        }
        let img = DynamicImage::from(rgb);
        let params = MuseGlimmerVisionParams::from_configs(
            &test_config(4),
            &PreProcessorConfig::default(),
            Modality::Image,
        )
        .unwrap();
        let proc = MuseGlimmerImageProcessor::new(params);
        let out = proc.preprocess(&[&img]).unwrap();

        // 4x4 patches x (2 * 3 * 14 * 14 = 1176)
        assert_eq!(out.encoder_input.shape(), &[16, 1176]);
        assert_eq!(out.feature_token_counts, vec![4]);
        match out.model_specific.get("image_grid_thw") {
            Some(ModelSpecificValue::IntTensor { data, shape }) => {
                assert_eq!(shape, &[1, 3]);
                assert_eq!(data, &[1, 4, 4]);
            }
            other => panic!("unexpected image_grid_thw: {other:?}"),
        }
        match out.model_specific.get("image_patch_counts") {
            Some(ModelSpecificValue::IntTensor { data, shape }) => {
                assert_eq!(shape, &[1]);
                assert_eq!(data, &[16]);
            }
            other => panic!("unexpected image_patch_counts: {other:?}"),
        }

        // Patch (gh=0, gw=0) is top-left (r=255, g=255, b=128) -> (t=0, c=0)=+1.0, (t=0, c=1)=+1.0, (t=1, c=0)=+1.0
        let llm_multimodal::EncoderInput::F32(arr) = &out.encoder_input else {
            panic!("expected F32 encoder input");
        };
        let p0 = arr.index_axis(ndarray::Axis(0), 0);
        let ps2 = 14 * 14;
        assert!((p0[0] - 1.0).abs() < 1e-4, "t=0,r={}", p0[0]);
        assert!((p0[ps2] - 1.0).abs() < 1e-4, "t=0,g={}", p0[ps2]);
        assert!((p0[2 * ps2] - (128.0 / 255.0 - 0.5) / 0.5).abs() < 1e-4);
        // Temporal copy t=1 starts at 3 * ps2 = 588
        assert!((p0[3 * ps2] - 1.0).abs() < 1e-4, "t=1,r={}", p0[3 * ps2]);
        assert!((p0[4 * ps2] - 1.0).abs() < 1e-4, "t=1,g={}", p0[4 * ps2]);

        let tok = test_tokenizer();
        let cfg = test_config(4);
        let meta = ModelMetadata {
            model_id: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            tokenizer: &tok,
            config: &cfg,
        };
        let repls = MuseGlimmerSpec.prompt_replacements_for(&meta, &out, Modality::Image).unwrap();
        assert_eq!(repls.len(), 1);
        assert_eq!(repls[0].tokens, vec![200093, 200092, 200092, 200092, 200092, 200094]);
    }

    #[test]
    fn video_compression_ratio_4_padding_and_timestamps() {
        // 3 frames (odd -> padded to 4 -> grid_t=2), size 112x56 -> resize factor=56 -> grid_h=4, grid_w=8.
        // patches per group = 32; merge_size^2 * vcr = 4 * 4 = 16 -> tokens_per_group = 2; total_tokens = 4.
        let frames = vec![
            RgbImage::from_pixel(112, 56, Rgb([255, 0, 0])),
            RgbImage::from_pixel(112, 56, Rgb([0, 255, 0])),
            RgbImage::from_pixel(112, 56, Rgb([0, 0, 255])),
        ];
        let cfg = test_config(4);
        let pre: PreProcessorConfig = serde_json::from_value(json!({
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "max_video_frame_tokens": 256,
            "fps": 2.0,
            "video_compression_ratio": 4,
        }))
        .unwrap();
        let params =
            MuseGlimmerVisionParams::from_configs(&cfg, &pre, Modality::Video).unwrap();
        let proc = MuseGlimmerVideoProcessor::new(params);
        let out = proc.preprocess_frames(&frames).unwrap();

        assert_eq!(out.encoder_input.shape(), &[64, 1176]);
        assert_eq!(out.feature_token_counts, vec![4]);
        match out.model_specific.get("video_grid_thw") {
            Some(ModelSpecificValue::IntTensor { data, shape }) => {
                assert_eq!(shape, &[1, 3]);
                assert_eq!(data, &[2, 4, 8]);
            }
            other => panic!("unexpected video_grid_thw: {other:?}"),
        }
        let llm_multimodal::EncoderInput::F32(arr) = &out.encoder_input else {
            panic!("expected F32 encoder input");
        };
        // Group 0: t=0 is red (+1,-1,-1), t=1 is green (-1,+1,-1)
        let g0p0 = arr.index_axis(ndarray::Axis(0), 0);
        let ps2 = 14 * 14;
        assert!((g0p0[0] - 1.0).abs() < 1e-4, "g0 t=0 r");
        assert!((g0p0[ps2] - (-1.0)).abs() < 1e-4, "g0 t=0 g");
        assert!((g0p0[3 * ps2] - (-1.0)).abs() < 1e-4, "g0 t=1 r");
        assert!((g0p0[4 * ps2] - 1.0).abs() < 1e-4, "g0 t=1 g");
        // Group 1 (starts at row 32): t=0 is blue, t=1 is padded copy of blue
        let g1p0 = arr.index_axis(ndarray::Axis(0), 32);
        assert!((g1p0[2 * ps2] - 1.0).abs() < 1e-4, "g1 t=0 b");
        assert!((g1p0[5 * ps2] - 1.0).abs() < 1e-4, "g1 t=1 b (padded)");

        let tok = test_tokenizer();
        let meta = ModelMetadata {
            model_id: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            tokenizer: &tok,
            config: &cfg,
        };
        let media = [MediaItemInfo {
            video_sampling: Some(VideoSamplingInfo {
                frame_indices: vec![0, 12, 24],
                source_fps: 24.0,
            }),
            ..Default::default()
        }];
        let repls = MuseGlimmerSpec
            .prompt_replacements_with_media(&meta, &out, Modality::Video, &media, &pre)
            .unwrap();
        assert_eq!(repls.len(), 1);
        let seq = &repls[0].tokens;
        assert_eq!(seq[0], 200095); // <|vid_start|>
        assert_eq!(*seq.last().unwrap(), 200096); // <|vid_end|>
        assert!(seq.contains(&200097)); // <|vid_frame_separator|>
        assert_eq!(seq.iter().filter(|&&t| t == 200091).count(), 4);
    }

    #[test]
    fn non_square_video_smart_resize_aligns_to_56() {
        let cfg = test_config(4);
        let pre: PreProcessorConfig = serde_json::from_value(json!({
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "max_video_frame_tokens": 256,
            "video_compression_ratio": 4,
        }))
        .unwrap();
        let params =
            MuseGlimmerVisionParams::from_configs(&cfg, &pre, Modality::Video).unwrap();
        let proc = MuseGlimmerVideoProcessor::new(params);
        let tokens = proc.calculate_num_tokens(640, 360).unwrap();
        assert!(tokens > 0 && tokens <= 256);
    }
}
