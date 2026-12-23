// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Tekken-only Mistral/NemoChonk Pixtral config derivation, OpenCV `INTER_CUBIC`
// resize on `f32` (matching `mistral_common 1.13.1` and `tekken-0.2.0`),
// round-half-to-even sizing, and 3-step `f32` normalization adapted from
// `smg-project/smg` PR #12996 (`crates/multimodal/src/registry/mistral3.rs`,
// `crates/multimodal/src/vision/processors/pixtral.rs`, Apache-2.0) and
// `tekken-0.2.0/src/image.rs` (`resize_bicubic_with`, Apache-2.0).

use std::collections::HashMap;
use std::path::Path;

use image::{DynamicImage, RgbImage};
use llm_multimodal::registry::{
    ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult,
};
use llm_multimodal::vision::transforms::rgb_bytes;
use llm_multimodal::{
    EncoderFieldLayouts, EncoderInput, FieldLayout, Modality, ModelSpecificValue,
    PreProcessorConfig, PreprocessedEncoderInputs, PromptReplacement, TokenId, TransformError,
    VisionPreProcessor,
};
use ndarray::Array4;
use serde::Deserialize;
use serde_json::{Value, json};

const PIXTRAL_IMAGE_TOKEN: &str = "[IMG]";
const PIXTRAL_IMAGE_BREAK_TOKEN: &str = "[IMG_BREAK]";
const PIXTRAL_IMAGE_END_TOKEN: &str = "[IMG_END]";

const DEFAULT_PATCH_SIZE: u32 = 14;
const DEFAULT_MAX_IMAGE_SIZE: u32 = 1540;
const DEFAULT_TEKKEN_SPATIAL_MERGE: u32 = 1;

const DEFAULT_IMAGE_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
const DEFAULT_IMAGE_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

const MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE: &str = "MistralCommonImageProcessor";

pub(super) struct MistralPixtralSpec;

#[derive(Debug, Deserialize)]
struct TekkenImageConfig {
    image_patch_size: u32,
    max_image_size: u32,
    #[serde(default = "default_tekken_spatial_merge")]
    spatial_merge_size: u32,
}

fn default_tekken_spatial_merge() -> u32 {
    DEFAULT_TEKKEN_SPATIAL_MERGE
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialToken {
    rank: u32,
    token_str: String,
}

#[derive(Debug, Deserialize, Default)]
struct TekkenConfigSection {
    #[serde(default)]
    version: Option<String>,
}

/// Narrow projection of `tekken.json` skipping the 260k-entry `vocab`.
#[derive(Debug, Deserialize)]
struct TekkenMediaFile {
    #[serde(default)]
    config: TekkenConfigSection,
    #[serde(default)]
    image: Option<TekkenImageConfig>,
    #[serde(default)]
    multimodal: Option<TekkenImageConfig>,
    #[serde(default)]
    special_tokens: Option<Vec<TekkenSpecialToken>>,
}

fn tekken_version_number(version: &str) -> Option<u32> {
    let rest = version.strip_prefix('v')?;
    let digits = rest.split(|ch: char| !ch.is_ascii_digit()).next()?;
    digits.parse().ok()
}

fn allows_legacy_multimodal_key(version: Option<&str>) -> bool {
    match version {
        None => true,
        Some(version) => tekken_version_number(version).is_some_and(|n| n <= 11),
    }
}

fn checked_ceil_multiple(dim: u32, patch: u32) -> Option<u32> {
    let tokens = (dim.max(1) - 1) / patch + 1;
    tokens.checked_mul(patch)
}

/// Derive synthesized Pixtral `(model_config, preprocessor_config_map)` from a
/// tekken-only Mistral checkpoint (`tekken.json`, with optional `params.json`
/// fallback). Returns `Ok(None)` for text-only files with no image config.
pub(in crate::multimodal) fn mistral_pixtral_config_from_tekken_and_params(
    tekken_path: Option<&Path>,
    params_path: Option<&Path>,
) -> anyhow::Result<Option<(Value, serde_json::Map<String, Value>)>> {
    let mut patch_size = None;
    let mut max_image_size = None;
    let mut spatial_merge_size = None;
    let mut image_token_id = None;
    let mut image_break_token_id = None;
    let mut image_end_token_id = None;

    if let Some(path) = tekken_path {
        let bytes = std::fs::read(path)?;
        let parsed: TekkenMediaFile = serde_json::from_slice(&bytes)?;
        let image = if allows_legacy_multimodal_key(parsed.config.version.as_deref()) {
            parsed.multimodal.or(parsed.image)
        } else {
            if parsed.multimodal.is_some() {
                anyhow::bail!(
                    "tekken.json version {:?} does not accept deprecated 'multimodal' key; use 'image'",
                    parsed.config.version
                );
            }
            parsed.image
        };
        if let Some(img) = image {
            patch_size = Some(img.image_patch_size);
            max_image_size = Some(img.max_image_size);
            spatial_merge_size = Some(img.spatial_merge_size);
        }
        if let Some(specials) = parsed.special_tokens {
            for tok in specials {
                match tok.token_str.as_str() {
                    PIXTRAL_IMAGE_TOKEN => image_token_id = Some(tok.rank),
                    PIXTRAL_IMAGE_BREAK_TOKEN => image_break_token_id = Some(tok.rank),
                    PIXTRAL_IMAGE_END_TOKEN => image_end_token_id = Some(tok.rank),
                    _ => {}
                }
            }
        }
    }

    if let Some(path) = params_path
        && (patch_size.is_none() || max_image_size.is_none())
    {
        let raw: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        if let Some(ve) = raw.get("vision_encoder").and_then(Value::as_object) {
            patch_size = patch_size.or_else(|| {
                ve.get("patch_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
            });
            max_image_size = max_image_size.or_else(|| {
                ve.get("max_image_size")
                    .or_else(|| ve.get("image_size"))
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
            });
            spatial_merge_size = spatial_merge_size.or_else(|| {
                ve.get("spatial_merge_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
            });
            image_token_id = image_token_id.or_else(|| {
                ve.get("image_token_id")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
            });
            image_break_token_id = image_break_token_id.or_else(|| {
                ve.get("image_break_token_id")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
            });
            image_end_token_id = image_end_token_id.or_else(|| {
                ve.get("image_end_token_id")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
            });
        }
    }

    let (Some(patch_size), Some(max_image_size)) = (patch_size, max_image_size) else {
        return Ok(None);
    };
    let spatial_merge_size = spatial_merge_size.unwrap_or(DEFAULT_TEKKEN_SPATIAL_MERGE);
    if patch_size == 0 || max_image_size == 0 || spatial_merge_size == 0 {
        anyhow::bail!(
            "Pixtral image config fields must be positive (patch={patch_size}, max={max_image_size}, merge={spatial_merge_size})"
        );
    }
    let merged = patch_size
        .checked_mul(spatial_merge_size)
        .filter(|&m| m <= max_image_size)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Pixtral merged patch size ({patch_size} * {spatial_merge_size}) exceeds max_image_size ({max_image_size})"
            )
        })?;
    if checked_ceil_multiple(max_image_size, merged).is_none() {
        anyhow::bail!("Pixtral rounded max_image_size {max_image_size} overflows u32");
    }

    let mut vision_config = serde_json::Map::new();
    vision_config.insert("model_type".into(), json!("pixtral"));
    vision_config.insert("patch_size".into(), json!(patch_size));
    vision_config.insert("image_size".into(), json!(max_image_size));
    vision_config.insert("max_image_size".into(), json!(max_image_size));
    vision_config.insert("spatial_merge_size".into(), json!(spatial_merge_size));
    if let Some(id) = image_token_id {
        vision_config.insert("image_token_id".into(), json!(id));
    }
    if let Some(id) = image_break_token_id {
        vision_config.insert("image_break_token_id".into(), json!(id));
    }
    if let Some(id) = image_end_token_id {
        vision_config.insert("image_end_token_id".into(), json!(id));
    }

    let mut model_config = serde_json::Map::new();
    model_config.insert("model_type".into(), json!("pixtral"));
    if let Some(id) = image_token_id {
        model_config.insert("image_token_index".into(), json!(id));
    }
    model_config.insert("spatial_merge_size".into(), json!(spatial_merge_size));
    model_config.insert("vision_config".into(), Value::Object(vision_config));

    let mut pp_map = serde_json::Map::new();
    pp_map.insert(
        "image_processor_type".into(),
        json!(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE),
    );
    pp_map.insert("patch_size".into(), json!(patch_size));
    pp_map.insert("size".into(), json!({"longest_edge": max_image_size}));
    pp_map.insert("spatial_merge_size".into(), json!(spatial_merge_size));
    pp_map.insert("do_rescale".into(), json!(true));
    pp_map.insert("rescale_factor".into(), json!(1.0 / 255.0));
    pp_map.insert("do_normalize".into(), json!(true));
    pp_map.insert("image_mean".into(), json!(DEFAULT_IMAGE_MEAN));
    pp_map.insert("image_std".into(), json!(DEFAULT_IMAGE_STD));

    Ok(Some((Value::Object(model_config), pp_map)))
}

impl ModelProcessorSpec for MistralPixtralSpec {
    fn name(&self) -> &'static str {
        "mistral_pixtral"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        // Matches the synthesized `model_type: "pixtral"` from `params.json` /
        // `tekken.json` checkpoints (NemoChonk). Does not steal HF `mistral3`
        // or `llava` checkpoints handled by `llm-multimodal`.
        metadata.config_model_type() == Some("pixtral")
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(PIXTRAL_IMAGE_TOKEN.to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        if let Some(id) = metadata.config_u32(&["image_token_index"]) {
            return Ok(id as TokenId);
        }
        metadata.token_id(PIXTRAL_IMAGE_TOKEN)
    }

    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Image, 4)]))
    }

    /// NemoChonk (`MistralLarge5ForConditionalGeneration`) inherits
    /// `PixtralForConditionalGeneration`, which consumes wire key `"images"`.
    fn encoder_input_key_for(&self, modality: Modality) -> Option<String> {
        match modality {
            Modality::Image => Some("images".to_owned()),
            _ => None,
        }
    }

    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        match modality {
            Modality::Image => EncoderFieldLayouts {
                encoder_input: FieldLayout::Batched,
                model_specific: HashMap::new(),
            },
            _ => EncoderFieldLayouts::default(),
        }
    }

    fn vision_processor(
        &self,
        model_config: &Value,
        config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        if modality != Modality::Image {
            return Err(ModelRegistryError::UnsupportedModality {
                spec: self.name(),
                modality,
            });
        }
        let processor = MistralCommonPixtralProcessor::from_configs(model_config, config);
        processor
            .validate()
            .map_err(|error| ModelRegistryError::InvalidPreprocessorConfig {
                spec: self.name(),
                modality,
                reason: error.to_string(),
            })?;
        Ok(Box::new(processor))
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let img_id = self.placeholder_token_id(metadata)?;
        let break_id = metadata
            .config_u32(&["vision_config", "image_break_token_id"])
            .map(|id| id as TokenId)
            .ok_or(())
            .or_else(|()| metadata.token_id(PIXTRAL_IMAGE_BREAK_TOKEN))?;
        let end_id = metadata
            .config_u32(&["vision_config", "image_end_token_id"])
            .map(|id| id as TokenId)
            .ok_or(())
            .or_else(|()| metadata.token_id(PIXTRAL_IMAGE_END_TOKEN))?;
        let patch_size = metadata
            .config_u32(&["vision_config", "patch_size"])
            .unwrap_or(DEFAULT_PATCH_SIZE)
            .max(1) as usize;
        let merge_size = metadata
            .config_u32(&["spatial_merge_size"])
            .or_else(|| metadata.config_u32(&["vision_config", "spatial_merge_size"]))
            .unwrap_or(DEFAULT_TEKKEN_SPATIAL_MERGE)
            .max(1) as usize;
        let merged = patch_size * merge_size;

        let shape = preprocessed.encoder_input.shape();
        let fallback_hw = if shape.len() == 4 {
            Some((shape[2], shape[3]))
        } else {
            None
        };
        let sizes = match preprocessed.model_specific.get("image_sizes") {
            Some(ModelSpecificValue::IntTensor { data, shape })
                if shape.len() == 2 && shape[1] == 2 =>
            {
                Some(data.as_slice())
            }
            _ => None,
        };

        let counts = &preprocessed.feature_token_counts;
        let mut replacements = Vec::with_capacity(counts.len());
        for (idx, &count) in counts.iter().enumerate() {
            let (height, width) = if let Some(s) = sizes {
                (s[idx * 2] as usize, s[idx * 2 + 1] as usize)
            } else if let Some(hw) = fallback_hw {
                hw
            } else {
                return Err(ModelRegistryError::InvalidPreprocessedField {
                    field: "image_sizes".to_string(),
                });
            };
            let (rows, cols) = (height / merged, width / merged);
            if rows * cols != count {
                return Err(ModelRegistryError::InvalidConfigField {
                    field: "vision_config.patch_size".to_string(),
                    reason: format!(
                        "a {height}x{width} image in {merged}-pixel merged patches has {rows}x{cols} = {} tokens, but the processor counted {count}",
                        rows * cols
                    ),
                });
            }
            let mut tokens = Vec::with_capacity(rows * (cols + 1));
            for row in 0..rows {
                tokens.extend(std::iter::repeat_n(img_id, cols));
                tokens.push(if row + 1 == rows { end_id } else { break_id });
            }
            replacements.push(PromptReplacement::sequence(
                Modality::Image,
                PIXTRAL_IMAGE_TOKEN,
                tokens,
            ));
        }
        Ok(replacements)
    }
}

/// Exact `mistral_common` `ImageEncoder` implementation:
/// `round_ties_even` aspect-preserving sizing snapped to `patch * merge`,
/// Pillow RGBA white compositing (defensive fallback when called directly),
/// OpenCV `INTER_CUBIC` on `f32`, and 3-step `((px / 255.0) - mean) / std`.
#[derive(Debug, Clone)]
pub(super) struct MistralCommonPixtralProcessor {
    patch_size: u32,
    spatial_merge_size: u32,
    max_size: (u32, u32),
    norm: PixtralPixelNorm,
    mean_f64: [f64; 3],
    std_f64: [f64; 3],
}

impl MistralCommonPixtralProcessor {
    pub(super) fn from_configs(model_config: &Value, pp: &PreProcessorConfig) -> Self {
        let patch_size = model_config
            .pointer("/vision_config/patch_size")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .or_else(|| {
                pp.patch_size
                    .as_ref()
                    .and_then(|p| p.height.or(p.width))
            })
            .unwrap_or(DEFAULT_PATCH_SIZE);
        let spatial_merge_size = model_config
            .get("spatial_merge_size")
            .or_else(|| model_config.pointer("/vision_config/spatial_merge_size"))
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(DEFAULT_TEKKEN_SPATIAL_MERGE);
        let max_side = model_config
            .pointer("/vision_config/max_image_size")
            .or_else(|| model_config.pointer("/vision_config/image_size"))
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .or_else(|| {
                pp.size
                    .as_ref()
                    .and_then(|s| s.get("longest_edge").copied())
            })
            .unwrap_or(DEFAULT_MAX_IMAGE_SIZE);

        let mean_f64 = pp
            .image_mean
            .as_deref()
            .and_then(|m| (m.len() == 3).then(|| [m[0], m[1], m[2]]))
            .unwrap_or(DEFAULT_IMAGE_MEAN);
        let std_f64 = pp
            .image_std
            .as_deref()
            .and_then(|s| (s.len() == 3).then(|| [s[0], s[1], s[2]]))
            .unwrap_or(DEFAULT_IMAGE_STD);

        let do_rescale = pp.do_rescale.unwrap_or(true);
        let rescale_factor = pp.get_rescale_factor();
        let rescale = if !do_rescale {
            PixtralRescale::None
        } else if rescale_factor == 1.0 / 255.0 {
            PixtralRescale::Div255
        } else {
            PixtralRescale::Mul(rescale_factor as f32)
        };
        let normalize = pp.do_normalize.unwrap_or(true).then(|| {
            (
                [mean_f64[0] as f32, mean_f64[1] as f32, mean_f64[2] as f32],
                [std_f64[0] as f32, std_f64[1] as f32, std_f64[2] as f32],
            )
        });

        Self {
            patch_size,
            spatial_merge_size,
            max_size: (max_side, max_side),
            norm: PixtralPixelNorm { rescale, normalize },
            mean_f64,
            std_f64,
        }
    }

    pub(super) fn validate(&self) -> Result<(), TransformError> {
        let merged = self
            .patch_size
            .checked_mul(self.spatial_merge_size)
            .filter(|&m| m > 0)
            .ok_or_else(|| {
                TransformError::ShapeError("Pixtral patch_size * spatial_merge_size must be > 0".into())
            })?;
        if checked_ceil_multiple(self.max_size.0, merged).is_none()
            || checked_ceil_multiple(self.max_size.1, merged).is_none()
        {
            return Err(TransformError::ShapeError(format!(
                "Pixtral rounded max_size {:?} for merged patch {merged} overflows u32",
                self.max_size
            )));
        }
        if !self.norm.is_finite_over_byte_range() {
            return Err(TransformError::ShapeError(
                "Pixtral rescale/normalize parameters produce non-finite f32 values".into(),
            ));
        }
        Ok(())
    }

    /// Exact `mistral_common` `ImageEncoder._get_resize_output_size` math:
    /// `ratio = max(h / max_h, w / max_w)`, `round_ties_even` when downscaling,
    /// rounded up to multiples of `patch_size * spatial_merge_size`.
    pub(super) fn get_resize_output_size(
        &self,
        height: u32,
        width: u32,
    ) -> Result<(u32, u32), TransformError> {
        if height == 0 || width == 0 {
            return Err(TransformError::ShapeError(format!(
                "image dimensions {width}x{height} must be non-empty"
            )));
        }
        let merged = self.patch_size * self.spatial_merge_size;
        let (max_h, max_w) = self.max_size;
        let ratio = (height as f64 / max_h as f64).max(width as f64 / max_w as f64);
        let (new_h, new_w) = if ratio > 1.0 {
            (
                ((height as f64 / ratio).round_ties_even() as u32).max(1),
                ((width as f64 / ratio).round_ties_even() as u32).max(1),
            )
        } else {
            (height, width)
        };
        let out_h = checked_ceil_multiple(new_h, merged).ok_or_else(|| {
            TransformError::ShapeError(format!("rounded height overflows u32 for {new_h}"))
        })?;
        let out_w = checked_ceil_multiple(new_w, merged).ok_or_else(|| {
            TransformError::ShapeError(format!("rounded width overflows u32 for {new_w}"))
        })?;
        Ok((out_h, out_w))
    }

    fn merged_patch(&self) -> u32 {
        self.patch_size * self.spatial_merge_size
    }
}

impl VisionPreProcessor for MistralCommonPixtralProcessor {
    fn supports_per_image_preprocessing(&self) -> bool {
        true
    }

    fn default_mean(&self) -> [f64; 3] {
        self.mean_f64
    }

    fn default_std(&self) -> [f64; 3] {
        self.std_f64
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let merged = self.merged_patch() as usize;

        let mut sizes = Vec::with_capacity(images.len());
        let mut original_sizes = Vec::with_capacity(images.len());
        let mut feature_token_counts = Vec::with_capacity(images.len());
        for image in images {
            let (h, w) = (image.height(), image.width());
            let (th, tw) = self.get_resize_output_size(h, w)?;
            sizes.push((th as usize, tw as usize));
            original_sizes.push((h, w));
            let rows = th as usize / merged;
            let cols = tw as usize / merged;
            feature_token_counts.push(rows * cols);
        }

        let max_h = sizes.iter().map(|&(h, _)| h).max().unwrap_or(0);
        let max_w = sizes.iter().map(|&(_, w)| w).max().unwrap_or(0);
        let batch_size = images.len();
        let plane = max_h
            .checked_mul(max_w)
            .ok_or_else(|| TransformError::ShapeError("pixtral plane overflow".into()))?;
        let image_len = plane
            .checked_mul(3)
            .ok_or_else(|| TransformError::ShapeError("pixtral image size overflow".into()))?;
        let total = batch_size
            .checked_mul(image_len)
            .ok_or_else(|| TransformError::ShapeError("pixtral batch overflow".into()))?;

        let mut batch = vec![0.0_f32; total];
        for ((image, &(th, tw)), dst_slot) in images
            .iter()
            .zip(&sizes)
            .zip(batch.chunks_exact_mut(image_len))
        {
            if image.color().has_alpha() {
                let rgb = composite_over_white_rgb(image);
                let (sw, sh) = rgb.dimensions();
                resize_inter_cubic_f32_rgb_into_chw(
                    &rgb.as_raw()[..3 * sw as usize * sh as usize],
                    sw,
                    sh,
                    tw as u32,
                    th as u32,
                    self.norm,
                    dst_slot,
                    plane,
                    max_w,
                )?;
            } else {
                let (sw, sh, rgb) = rgb_bytes(image);
                resize_inter_cubic_f32_rgb_into_chw(
                    &rgb,
                    sw as u32,
                    sh as u32,
                    tw as u32,
                    th as u32,
                    self.norm,
                    dst_slot,
                    plane,
                    max_w,
                )?;
            }
        }

        let array = Array4::from_shape_vec((batch_size, 3, max_h, max_w), batch)
            .map_err(|e| TransformError::ShapeError(e.to_string()))?;
        let inputs =
            PreprocessedEncoderInputs::new(EncoderInput::from(array), feature_token_counts, original_sizes);
        Ok(inputs)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (th, tw) = self.get_resize_output_size(height, width)?;
        let merged = self.merged_patch() as usize;
        Ok((th as usize / merged) * (tw as usize / merged))
    }

    fn model_name(&self) -> &'static str {
        "mistral_common_pixtral"
    }
}

/// Composite straight-alpha RGBA over opaque white using Pillow's exact integer
/// blend (`(c * a + 255 * (255 - a) + 127) / 255`), matching `smg-project/smg`.
fn composite_over_white_rgb(image: &DynamicImage) -> RgbImage {
    let rgba = image.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = vec![0u8; 3 * w as usize * h as usize];
    for (dst, px) in out
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(rgba.as_raw().as_chunks::<4>().0)
    {
        let a = u16::from(px[3]);
        if a == 255 {
            dst.copy_from_slice(&px[..3]);
        } else {
            let white = 255 * (255 - a) + 127;
            for c in 0..3 {
                let sum = u16::from(px[c]) * a + white;
                dst[c] = ((sum + 1 + (sum >> 8)) >> 8) as u8;
            }
        }
    }
    RgbImage::from_raw(w, h, out).expect("buffer matches image dimensions")
}

// --- OpenCV `INTER_CUBIC` on `f32` (matching `mistral_common 1.13.1` & `tekken-0.2.0`) ---

#[derive(Debug, Clone, Copy, PartialEq)]
enum PixtralRescale {
    None,
    Div255,
    Mul(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct PixtralPixelNorm {
    rescale: PixtralRescale,
    normalize: Option<([f32; 3], [f32; 3])>,
}

impl PixtralPixelNorm {
    #[inline]
    fn apply(self, px: f32, channel: usize) -> f32 {
        let scaled = match self.rescale {
            PixtralRescale::None => px,
            PixtralRescale::Div255 => px / 255.0_f32,
            PixtralRescale::Mul(factor) => px * factor,
        };
        match self.normalize {
            Some((mean, std)) => (scaled - mean[channel]) / std[channel],
            None => scaled,
        }
    }

    fn is_finite_over_byte_range(self) -> bool {
        if let PixtralRescale::Mul(factor) = self.rescale
            && (!factor.is_finite() || !(256.0_f32 * factor).is_finite())
        {
            return false;
        }
        (0..3)
            .all(|ch| self.apply(0.0_f32, ch).is_finite() && self.apply(256.0_f32, ch).is_finite())
    }
}

const CUBIC_TAPS: [isize; 4] = [-1, 0, 1, 2];

struct CubicTaps {
    positions: [usize; 4],
    weights: [f32; 4],
}

#[inline]
const fn clamp_index(index: isize, len: usize) -> usize {
    if index < 0 {
        0
    } else if index as usize >= len {
        len - 1
    } else {
        index as usize
    }
}

#[inline]
fn cubic_weights(fraction: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let x = fraction;
    let w0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let w2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

fn cubic_taps(src_len: usize, dst_len: usize) -> Vec<CubicTaps> {
    let scale = src_len as f64 / dst_len as f64;
    (0..dst_len)
        .map(|index| {
            let mapped = ((index as f64 + 0.5) * scale - 0.5) as f32;
            let base = mapped.floor();
            CubicTaps {
                positions: CUBIC_TAPS.map(|tap| clamp_index(base as isize + tap, src_len)),
                weights: cubic_weights(mapped - base),
            }
        })
        .collect()
}

fn resize_inter_cubic_f32_rgb_into_chw(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    pixel_norm: PixtralPixelNorm,
    dst_planes: &mut [f32],
    plane_len: usize,
    dst_stride: usize,
) -> Result<(), TransformError> {
    let (sw, sh) = (src_w as usize, src_h as usize);
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    let (r_plane, rest) = dst_planes.split_at_mut(plane_len);
    let (g_plane, rest) = rest.split_at_mut(plane_len);
    let b_plane = &mut rest[..plane_len];

    if sw == dw && sh == dh {
        for y in 0..dh {
            let src_row = &rgb[y * sw * 3..(y + 1) * sw * 3];
            let dst_off = y * dst_stride;
            for x in 0..dw {
                let s = x * 3;
                r_plane[dst_off + x] = pixel_norm.apply(f32::from(src_row[s]), 0);
                g_plane[dst_off + x] = pixel_norm.apply(f32::from(src_row[s + 1]), 1);
                b_plane[dst_off + x] = pixel_norm.apply(f32::from(src_row[s + 2]), 2);
            }
        }
        return Ok(());
    }

    let columns = cubic_taps(sw, dw);
    let rows = cubic_taps(sh, dh);
    let row_len = dw * 3;
    let mut window: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0_f32; row_len]);
    let mut window_rows = [usize::MAX; 4];

    for (dy, row_taps) in rows.iter().enumerate() {
        let mut slots = [usize::MAX; 4];
        let mut taken = [false; 4];

        // Reuse slots already holding a row needed by this output row.
        for (tap, &row) in row_taps.positions.iter().enumerate() {
            if let Some(slot) = window_rows.iter().position(|&cached| cached == row) {
                slots[tap] = slot;
                taken[slot] = true;
            }
        }
        for (tap, &row) in row_taps.positions.iter().enumerate() {
            if slots[tap] != usize::MAX {
                continue;
            }
            if let Some(slot) = window_rows.iter().position(|&cached| cached == row) {
                slots[tap] = slot;
                continue;
            }
            let slot = taken
                .iter()
                .position(|&used| !used)
                .expect("four taps never need more than four rows");
            taken[slot] = true;
            window_rows[slot] = row;
            let src_row = &rgb[row * sw * 3..(row + 1) * sw * 3];
            let resampled = &mut window[slot];
            for (x, taps) in columns.iter().enumerate() {
                let (mut vr, mut vg, mut vb) = (0.0_f32, 0.0_f32, 0.0_f32);
                for (&col, &weight) in taps.positions.iter().zip(&taps.weights) {
                    let s = col * 3;
                    vr += f32::from(src_row[s]) * weight;
                    vg += f32::from(src_row[s + 1]) * weight;
                    vb += f32::from(src_row[s + 2]) * weight;
                }
                let d = x * 3;
                resampled[d] = vr;
                resampled[d + 1] = vg;
                resampled[d + 2] = vb;
            }
            slots[tap] = slot;
        }

        let dst_off = dy * dst_stride;
        let (r0, r1, r2, r3) = (
            &window[slots[0]],
            &window[slots[1]],
            &window[slots[2]],
            &window[slots[3]],
        );
        let [wy0, wy1, wy2, wy3] = row_taps.weights;
        for dx in 0..dw {
            let d = dx * 3;
            let vr = r0[d] * wy0 + r1[d] * wy1 + r2[d] * wy2 + r3[d] * wy3;
            let vg = r0[d + 1] * wy0 + r1[d + 1] * wy1 + r2[d + 1] * wy2 + r3[d + 1] * wy3;
            let vb = r0[d + 2] * wy0 + r1[d + 2] * wy1 + r2[d + 2] * wy2 + r3[d + 2] * wy3;
            r_plane[dst_off + dx] = pixel_norm.apply(vr, 0);
            g_plane[dst_off + dx] = pixel_norm.apply(vg, 1);
            b_plane[dst_off + dx] = pixel_norm.apply(vb, 2);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use image::RgbaImage;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::*;
    use crate::multimodal::TokenizerResolver;

    fn nemochonk_tekken_json() -> &'static str {
        r#"{
            "config": {"version": "v15"},
            "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
            "special_tokens": [
                {"rank": 10, "token_str": "[IMG]", "is_control": true},
                {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
                {"rank": 13, "token_str": "[IMG_END]", "is_control": true}
            ]
        }"#
    }

    #[test]
    fn derives_nemochonk_pixtral_config_and_matches_token_grid_sizing() {
        let dir = tempfile::tempdir().unwrap();
        let tp = dir.path().join("tekken.json");
        std::fs::write(&tp, nemochonk_tekken_json()).unwrap();

        let (cfg, pp_map) = mistral_pixtral_config_from_tekken_and_params(Some(&tp), None)
            .unwrap()
            .expect("image config");
        assert_eq!(cfg["model_type"], "pixtral");
        assert_eq!(cfg["image_token_index"], 10);
        assert_eq!(cfg["spatial_merge_size"], 2);

        let pp = PreProcessorConfig::from_value(Value::Object(pp_map)).unwrap();
        let proc = MistralCommonPixtralProcessor::from_configs(&cfg, &pp);
        proc.validate().unwrap();

        // Key sizing cases (incl. round-half-to-even vs floor from SMG #12996 and 1540x1540 = 3,080 tokens).
        assert_eq!(proc.get_resize_output_size(1540, 1540).unwrap(), (1540, 1540));
        assert_eq!(proc.get_resize_output_size(1541, 29).unwrap(), (1540, 56));
        assert_eq!(proc.get_resize_output_size(29, 1541).unwrap(), (56, 1540));
        assert_eq!(proc.get_resize_output_size(4620, 84).unwrap(), (1540, 28));
        assert_eq!(proc.get_resize_output_size(3000, 1).unwrap(), (1540, 28));
        // 8 MP (3264 x 2448) -> 4:3 -> 1540 x 1155 -> 1540 x 1176 (55 x 42 merged patches).
        assert_eq!(proc.get_resize_output_size(2448, 3264).unwrap(), (1176, 1540));

        let img = DynamicImage::ImageRgb8(RgbImage::new(1540, 1540));
        let pre = proc.preprocess(&[&img]).unwrap();
        assert_eq!(pre.feature_token_counts, vec![55 * 55]);

        let tok = TestTokenizer::new()
            .with_special_token("[IMG]", 266)
            .with_special_token("[IMG_BREAK]", 268)
            .with_special_token("[IMG_END]", 269);
        let resolver = TokenizerResolver(Arc::new(tok));
        let meta = ModelMetadata {
            model_id: "nemochonk",
            tokenizer: &resolver,
            config: &cfg,
        };
        assert!(MistralPixtralSpec.matches(&meta));
        assert_eq!(
            MistralPixtralSpec.encoder_input_key_for(Modality::Image).as_deref(),
            Some("images")
        );
        let reps = MistralPixtralSpec.prompt_replacements(&meta, &pre).unwrap();
        let tokens = &reps[0].tokens;
        assert_eq!(tokens.len(), 55 * 56); // 3,080 tokens total (3,025 [IMG] + 54 [IMG_BREAK] + 1 [IMG_END])
        assert_eq!(tokens.iter().filter(|&&t| t == 10).count(), 3025);
        assert_eq!(tokens.iter().filter(|&&t| t == 12).count(), 54);
        assert_eq!(tokens.last(), Some(&13));
    }

    #[test]
    fn rgba_transparency_composites_over_white() {
        let dir = tempfile::tempdir().unwrap();
        let tp = dir.path().join("tekken.json");
        std::fs::write(&tp, nemochonk_tekken_json()).unwrap();
        let (cfg, pp_map) = mistral_pixtral_config_from_tekken_and_params(Some(&tp), None)
            .unwrap()
            .unwrap();
        let pp = PreProcessorConfig::from_value(Value::Object(pp_map)).unwrap();
        let proc = MistralCommonPixtralProcessor::from_configs(&cfg, &pp);

        // Fully transparent black pixel must composite to opaque white (255).
        let img = DynamicImage::ImageRgba8(RgbaImage::from_pixel(28, 28, image::Rgba([0, 0, 0, 0])));
        let pre = proc.preprocess(&[&img]).unwrap();
        let arr = pre.encoder_input.as_f32();
        let expected_r = (1.0_f32 - DEFAULT_IMAGE_MEAN[0] as f32) / DEFAULT_IMAGE_STD[0] as f32;
        assert!((arr[[0, 0, 0, 0]] - expected_r).abs() < 1e-6);
    }
}
