// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::Path;

use base64::Engine as _;
use serde::Deserialize;
use tekken::config::{TekkenConfig, TokenInfo, TokenizerVersion};
use tekken::{AudioConfig, ImageConfig, SpecialTokenInfo, Tekkenizer};
use tracing::info;

use crate::{Result, Tokenizer};

/// Minimal view of `tekken.json` used to construct [`TekkenTokenizer`] without
/// rejecting v15+ `model_settings_builder` extensions (`low`/`max` reasoning
/// effort, `json_schema`) that `tekken 0.2.0`'s strict enum schema refuses.
///
/// Mirrors the repeated-key tolerance of `tekken::config::ModelData`.
#[derive(Debug)]
struct TekkenFileData {
    vocab: Vec<TokenInfo>,
    special_tokens: Option<Vec<SpecialTokenInfo>>,
    config: TekkenConfig,
    image: Option<ImageConfig>,
    multimodal: Option<ImageConfig>,
    audio: Option<AudioConfig>,
}

impl<'de> Deserialize<'de> for TekkenFileData {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = TekkenFileData;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a tekken tokenizer document")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<TekkenFileData, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                use serde::de::Error as _;

                let mut vocab = None;
                let mut special_tokens = None;
                let mut config = None;
                let mut image = None;
                let mut multimodal = None;
                let mut audio = None;

                // Keep the last value for repeated keys and ignore unknown keys
                // (including v15+ `model_settings_builder`, validated by the
                // Mistral chat renderer).
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "vocab" => vocab = Some(map.next_value()?),
                        "special_tokens" => special_tokens = map.next_value()?,
                        "config" => config = Some(map.next_value()?),
                        "image" => image = map.next_value()?,
                        "multimodal" => multimodal = map.next_value()?,
                        "audio" => audio = Some(map.next_value()?),
                        _ => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }

                Ok(TekkenFileData {
                    vocab: vocab.ok_or_else(|| A::Error::missing_field("vocab"))?,
                    special_tokens,
                    config: config.ok_or_else(|| A::Error::missing_field("config"))?,
                    image,
                    multimodal,
                    audio,
                })
            }
        }

        deserializer.deserialize_map(Visitor)
    }
}

/// Mistral Tekken tokenizer from a `tekken.json` file.
pub struct TekkenTokenizer {
    inner: Tekkenizer,
    num_special_tokens: usize,
    special_token_strs: Vec<String>,
    /// Raw token bytes indexed by `token_id - num_special_tokens`, enabling
    /// lossy UTF-8 decoding for incremental streaming (`DecodeStream`) without
    /// hitting `tiktoken_rs::CoreBPE::decode`'s strict UTF-8 error.
    vocab_bytes: Vec<Vec<u8>>,
    added_vocab: Vec<(String, u32)>,
}

impl TekkenTokenizer {
    fn from_parts(inner: Tekkenizer, vocab_bytes: Vec<Vec<u8>>) -> Self {
        let num_special_tokens = inner.num_special_tokens();
        let mut special_token_strs = Vec::with_capacity(num_special_tokens);
        let mut added_vocab = Vec::with_capacity(num_special_tokens);
        for id in 0..num_special_tokens {
            let id_u32 = id as u32;
            let piece = inner.id_to_piece(id_u32).unwrap_or_default();
            added_vocab.push((piece.clone(), id_u32));
            special_token_strs.push(piece);
        }
        Self {
            inner,
            num_special_tokens,
            special_token_strs,
            vocab_bytes,
            added_vocab,
        }
    }

    /// Load a Mistral Tekken tokenizer from a `tekken.json` file.
    ///
    /// Parses `tekken.json` directly so v15+ `model_settings_builder`
    /// extensions (`low`/`max` reasoning effort, `json_schema`) rejected by
    /// `tekken 0.2.0`'s strict enum schema load cleanly while also capturing
    /// raw per-token bytes for lossy UTF-8 streaming decode.
    pub fn new(path: &Path) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with Mistral Tekken");
        let (inner, vocab_bytes) = Self::load_from_tekken_json(path)?;
        Ok(Self::from_parts(inner, vocab_bytes))
    }

    fn load_from_tekken_json(path: &Path) -> Result<(Tekkenizer, Vec<Vec<u8>>)> {
        let bytes = std::fs::read(path)
            .map_err(|error| backend!("failed to read {}: {error}", path.display()))?;
        let data: TekkenFileData = serde_json::from_slice(&bytes)
            .map_err(|error| backend!("failed to parse {}: {error}", path.display()))?;
        let version = TokenizerVersion::from_string(&data.config.version)
            .ok_or_else(|| backend!("unknown tekken version: {}", data.config.version))?;
        let special_tokens = data.special_tokens.ok_or_else(|| {
            backend!(
                "special_tokens missing in tekken file version {}",
                version.as_str()
            )
        })?;
        let image_config = match data.multimodal {
            Some(config) => {
                if !version.allows_deprecated_multimodal_key() {
                    return Err(backend!(
                        "tekken version {} must use 'image' instead of 'multimodal'",
                        version.as_str()
                    ));
                }
                Some(config)
            }
            None => data.image,
        };

        let vocab_size = data.config.default_vocab_size;
        let num_special = data.config.default_num_special_tokens;
        let inner_vocab_size = vocab_size
            .checked_sub(num_special)
            .ok_or_else(|| backend!("default_vocab_size ({vocab_size}) < default_num_special_tokens ({num_special})"))?;
        let mut vocab_bytes = vec![Vec::new(); inner_vocab_size];
        for info in &data.vocab {
            if info.rank < inner_vocab_size {
                let raw = base64::engine::general_purpose::STANDARD
                    .decode(&info.token_bytes)
                    .map_err(|error| {
                        backend!(
                            "invalid base64 token_bytes for rank {} in {}: {error}",
                            info.rank,
                            path.display()
                        )
                    })?;
                vocab_bytes[info.rank] = raw;
            }
        }

        let inner = Tekkenizer::new(
            data.vocab,
            &special_tokens,
            &data.config.pattern,
            vocab_size,
            num_special,
            version,
            data.audio,
        )
        .map_err(|error| backend!("failed to construct tekkenizer: {error}"))?
        .with_image_config(image_config)
        .map_err(|error| backend!("failed to configure tekken image config: {error}"))?;
        Ok((inner, vocab_bytes))
    }
}

impl Tokenizer for TekkenTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.inner
            .encode(text, add_special_tokens, false)
            .map_err(|error| backend!("encoding failed: {error}"))
    }

    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        self.inner
            .encode(text, false, false)
            .map_err(|error| backend!("encoding failed: {error}"))
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let vocab_size = self.inner.vocab_size();
        let mut out = String::new();
        let mut pending_bytes: Vec<u8> = Vec::new();
        for &id in token_ids {
            let idx = id as usize;
            if idx >= vocab_size {
                return Err(backend!(
                    "token ID {id} is out of vocabulary range (0-{})",
                    vocab_size.saturating_sub(1)
                ));
            }
            if idx < self.num_special_tokens {
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                if !skip_special_tokens {
                    out.push_str(&self.special_token_strs[idx]);
                }
            } else {
                pending_bytes.extend_from_slice(&self.vocab_bytes[idx - self.num_special_tokens]);
            }
        }
        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        Ok(out)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        // tekken-rs exposes `get_control_token` for special tokens. Try that first,
        // then fall back to encoding.
        self.inner.get_control_token(token).ok().or_else(|| {
            let ids = self.inner.encode(token, false, false).ok()?;
            if ids.len() == 1 { Some(ids[0]) } else { None }
        })
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        let idx = id as usize;
        if idx >= self.inner.vocab_size() {
            return None;
        }
        if idx < self.num_special_tokens {
            Some(self.special_token_strs[idx].clone())
        } else {
            Some(String::from_utf8_lossy(&self.vocab_bytes[idx - self.num_special_tokens]).into_owned())
        }
    }

    fn added_vocab(&self) -> &[(String, u32)] {
        &self.added_vocab
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        self.inner.is_special_token(token_id)
    }
}

#[cfg(test)]
mod tests {
    use tekken::config::TokenizerVersion;
    use tekken::{SpecialTokenInfo, TokenInfo};

    use super::*;

    fn test_tokenizer() -> TekkenTokenizer {
        let vocab_bytes: Vec<Vec<u8>> = (0_u8..=255).map(|b| vec![b]).collect();
        let vocab = (0_u8..=255)
            .map(|byte| TokenInfo {
                rank: byte as usize,
                token_bytes: base64::engine::general_purpose::STANDARD.encode([byte]),
                token_str: None,
            })
            .collect();
        let special_tokens = vec![SpecialTokenInfo {
            rank: 0,
            token_str: "<control>".to_string(),
            is_control: true,
        }];
        let inner = Tekkenizer::new(
            vocab,
            &special_tokens,
            r"(?s).",
            257,
            1,
            TokenizerVersion::V3,
            None,
        )
        .expect("build Tekken tokenizer");
        TekkenTokenizer::from_parts(inner, vocab_bytes)
    }

    #[test]
    fn ordinary_matches_tekkens_empty_special_encoding() {
        let tokenizer = test_tokenizer();
        let text = "user <control> text";
        let control_id = tokenizer.token_to_id("<control>").unwrap();
        let ordinary_ids = tokenizer.encode_ordinary(text).unwrap();

        assert_eq!(control_id, 0);
        assert_eq!(ordinary_ids, tokenizer.encode(text, false).unwrap());
        assert!(!ordinary_ids.contains(&control_id));
        assert_eq!(tokenizer.decode(&ordinary_ids, false).unwrap(), text);
        assert!(
            tokenizer
                .added_vocab()
                .iter()
                .any(|(tok, id)| tok == "<control>" && *id == 0)
        );
    }

    #[test]
    fn loads_v15_tekken_with_extended_model_settings_and_added_vocab() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tekken.json");
        let vocab: Vec<serde_json::Value> = (0_u8..=255)
            .map(|b| {
                serde_json::json!({
                    "rank": b,
                    "token_bytes": base64::engine::general_purpose::STANDARD.encode([b]),
                })
            })
            .collect();
        let specials = [
            (0, "<unk>"),
            (1, "<s>"),
            (2, "</s>"),
            (3, "[INST]"),
            (4, "[/INST]"),
            (9, "[TOOL_CALLS]"),
            (10, "[IMG]"),
            (12, "[IMG_BREAK]"),
            (13, "[IMG_END]"),
            (32, "[ARGS]"),
            (34, "[THINK]"),
            (35, "[/THINK]"),
            (36, "[MODEL_SETTINGS]"),
            (37, "[/MODEL_SETTINGS]"),
        ];
        let mut special_tokens: Vec<serde_json::Value> = Vec::new();
        for i in 0..40 {
            let token_str = specials
                .iter()
                .find(|(r, _)| *r == i)
                .map(|(_, s)| (*s).to_string())
                .unwrap_or_else(|| format!("<SPECIAL_{i}>"));
            special_tokens.push(serde_json::json!({
                "rank": i,
                "token_str": token_str,
                "is_control": i != 34 && i != 35,
            }));
        }
        let doc = serde_json::json!({
            "config": {
                "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                "num_vocab_tokens": 296,
                "default_vocab_size": 296,
                "default_num_special_tokens": 40,
                "version": "v15"
            },
            "vocab": vocab,
            "special_tokens": special_tokens,
            "image": {
                "image_patch_size": 14,
                "max_image_size": 1540,
                "spatial_merge_size": 2
            },
            "model_settings_builder": {
                "reasoning_effort": {
                    "type": "enum",
                    "accepts_none": true,
                    "default": "high",
                    "values": ["low", "high", "max"]
                },
                "json_schema": {
                    "type": "json_schema",
                    "accepts_none": false,
                    "default": null
                }
            }
        });
        std::fs::write(&path, serde_json::to_string(&doc).unwrap()).unwrap();

        let tok = TekkenTokenizer::new(&path).expect("v15 tekken.json should load");
        assert_eq!(tok.vocab_size(), 296);
        assert_eq!(tok.added_vocab().len(), 40);
        assert_eq!(tok.token_to_id("<s>"), Some(1));
        assert_eq!(tok.token_to_id("</s>"), Some(2));
        assert_eq!(tok.token_to_id("[MODEL_SETTINGS]"), Some(36));
        assert_eq!(tok.token_to_id("[THINK]"), Some(34));
        assert!(
            tok.added_vocab()
                .iter()
                .any(|(t, id)| t == "[MODEL_SETTINGS]" && *id == 36)
        );
        assert_eq!(tok.decode(&[1, 3, 4, 2], true).unwrap(), "");
        assert_eq!(tok.decode(&[1, 3, 4, 2], false).unwrap(), "<s>[INST][/INST]</s>");
    }

    #[test]
    fn decode_incomplete_utf8_produces_replacement_char() {
        let tokenizer = test_tokenizer();
        // Rocket emoji U+1F680 = [0xF0, 0x9F, 0x9A, 0x80], shifted by 1 special token.
        let ids: Vec<u32> = "🚀".as_bytes().iter().map(|&b| u32::from(b) + 1).collect();
        assert_eq!(ids.len(), 4);
        assert_eq!(tokenizer.decode(&ids[..1], false).unwrap(), "\u{FFFD}");
        assert_eq!(tokenizer.decode(&ids[..2], false).unwrap(), "\u{FFFD}");
        assert_eq!(tokenizer.decode(&ids[..3], false).unwrap(), "\u{FFFD}");
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), "🚀");
    }

    #[test]
    fn streaming_decode_handles_split_multibyte_utf8() {
        let tokenizer = test_tokenizer();
        let expected = "Hello 🚀 café 世界";
        let ids = tokenizer.encode_ordinary(expected).unwrap();
        let mut stream = tokenizer.create_decode_stream(&[], true, 0);
        let mut out = String::new();
        for id in ids {
            stream.push_token(id).unwrap();
            if let Some(chunk) = stream.next_chunk() {
                out.push_str(&chunk.text);
            }
        }
        let (tail_opt, full) = stream.flush(None).unwrap();
        if let Some(t) = tail_opt {
            out.push_str(&t.text);
        }
        assert_eq!(out, expected);
        assert_eq!(full.text, expected);
    }
}
