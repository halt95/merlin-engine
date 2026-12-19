// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::Path;
use std::sync::{Arc, OnceLock};

use fastokens::Tokenizer as FastokensTokenizer;
use fastokens::decoders::Decoder as FastokensDecoder;
use thiserror_ext::AsReport as _;
use tokenizers::pipeline::PieceNormalizer;
use tokenizers::{
    DecodeOptions, EncodeOptions, Override, Tokenizer as HfTokenizer,
};
use tracing::{info, warn};

use crate::byte_level_decode::decode_byte_level;
use crate::hf::added_tokens::load_tokenizer_json_with_extra_tokens;
use crate::{Result, Tokenizer};

mod added_tokens;

struct HfState {
    tokenizer: HfTokenizer,
    /// Original tokenizer JSON with `added_tokens` cleared, used to lazily
    /// build an added-token-free `HfTokenizer` for `encode_ordinary`.
    ordinary_json: Option<String>,
    ordinary: OnceLock<HfTokenizer>,
}

enum Backend {
    Hf(Box<HfState>),
    Fastokens(Box<FastokensTokenizer>),
    /// Fastokens tokenizer whose decoder is pure GPT-2 byte-level, so we can
    /// bypass `Decoder::decode`'s `Vec<String>`/`join("")` assembly.
    FastokensByteLevel(Box<FastokensTokenizer>),
}

/// True if `dec` is effectively a single `ByteLevel` stage — one `ByteLevel`
/// leaf in a tree of `Sequence`s, where `Fuse` is a no-op for our purposes.
fn is_byte_level_only(dec: &FastokensDecoder) -> bool {
    fn count_byte_level(dec: &FastokensDecoder) -> Option<usize> {
        match dec {
            FastokensDecoder::ByteLevel(_) => Some(1),
            FastokensDecoder::Fuse => Some(0),
            FastokensDecoder::Sequence(steps) => steps.iter().map(count_byte_level).sum(),
            FastokensDecoder::ByteFallback(_)
            | FastokensDecoder::Replace(_)
            | FastokensDecoder::Strip { .. } => None,
        }
    }
    count_byte_level(dec) == Some(1)
}

fn decode_fastokens_byte_level(
    t: &FastokensTokenizer,
    token_ids: &[u32],
    skip_special_tokens: bool,
) -> Result<String> {
    let tokens: Vec<&str> = token_ids
        .iter()
        .filter(|&&id| !(skip_special_tokens && t.is_special_token(id)))
        // Match HF and fastokens: model vocabularies may contain undefined
        // tokenizer IDs, which contribute no decoded text.
        .filter_map(|&id| t.id_to_token(id))
        .collect();
    Ok(decode_byte_level(tokens))
}

fn encode_hf_ordinary(state: &HfState, text: &str) -> tokenizers::Result<Vec<u32>> {
    let tok = if let Some(raw) = &state.ordinary_json {
        if let Some(cached) = state.ordinary.get() {
            cached
        } else {
            let built = tokenizers::from_str(raw)?;
            state.ordinary.get_or_init(|| built)
        }
    } else {
        &state.tokenizer
    };
    let options = EncodeOptions::no_specials()
        .with_encode_special_tokens(true)
        .without_padding()
        .without_truncation();
    let encodings = tok.encode(text, &options).wait()?;
    Ok(encodings[0].ids().to_vec())
}

/// Find the replacement character (SentencePiece's `▁`) of a Metaspace
/// piece normalizer, like Python's `get_leading_space_marker`. Decoding an
/// isolated token strips its leading occurrence.
fn leading_space_marker(tokenizer: &HfTokenizer) -> Option<char> {
    match tokenizer.get_piece_normalizer()? {
        PieceNormalizer::Metaspace(metaspace) => Some(metaspace.delimiter()),
        _ => None,
    }
}

fn restore_leading_spaces(raw_token: &str, decoded: String, marker: char) -> String {
    let marker_count = raw_token.chars().take_while(|&ch| ch == marker).count();
    let existing_spaces = decoded.chars().take_while(|&ch| ch == ' ').count();
    let missing_spaces = marker_count.saturating_sub(existing_spaces);
    if missing_spaces == 0 {
        return decoded;
    }

    let mut restored = String::with_capacity(decoded.len() + missing_spaces);
    restored.push_str(&" ".repeat(missing_spaces));
    restored.push_str(&decoded);
    restored
}

/// Tokenizer from `tokenizer.json` in HuggingFace format.
///
/// This tries to load with `fastokens` first for better performance, then falls
/// back to HuggingFace's `tokenizers` if the former fails (e.g. due to
/// unsupported tokenizer features or file formats).
pub struct HuggingFaceTokenizer {
    backend: Backend,
    special_token_ids: Arc<[u32]>,
    added_vocab: Box<[(String, u32)]>,
    vocab_size: usize,
    leading_space_marker: Option<char>,
}

impl HuggingFaceTokenizer {
    fn from_hf_backend(tokenizer: HfTokenizer, ordinary_json: Option<String>) -> Self {
        let added_vocab = {
            let mut vocab: Vec<_> = tokenizer
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .map(|(id, token)| (token.content.clone(), id))
                .collect();
            vocab.sort_unstable_by_key(|(_, id)| *id);
            vocab.into_boxed_slice()
        };
        let special_token_ids = {
            let mut ids: Vec<u32> = tokenizer
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .filter(|(_id, token)| token.special)
                .map(|(id, _token)| id)
                .collect();
            ids.sort_unstable();
            ids.dedup();
            Arc::from(ids)
        };
        // HF materializes the merged vocabulary to count it, so cache the result.
        let vocab_size = tokenizer.get_vocab_size(true);
        let leading_space_marker = leading_space_marker(&tokenizer);
        Self {
            backend: Backend::Hf(Box::new(HfState {
                tokenizer,
                ordinary_json,
                ordinary: OnceLock::new(),
            })),
            special_token_ids,
            added_vocab,
            vocab_size,
            leading_space_marker,
        }
    }

    fn from_fastokens_backend(tokenizer: FastokensTokenizer) -> Self {
        let added_vocab = {
            let mut vocab: Vec<_> = tokenizer
                .added_tokens()
                .into_iter()
                .flat_map(|added_tokens| added_tokens.iter())
                .map(|token| (token.content.to_string(), token.id))
                .collect();
            vocab.sort_unstable_by_key(|(_, id)| *id);
            vocab.into_boxed_slice()
        };
        let special_token_ids = {
            let mut ids: Vec<u32> = tokenizer
                .added_tokens()
                .into_iter()
                .flat_map(|added_tokens| added_tokens.iter())
                .filter(|token| token.special)
                .map(|token| token.id)
                .collect();
            ids.sort_unstable();
            ids.dedup();
            Arc::from(ids)
        };
        let byte_level = tokenizer.decoder().is_some_and(is_byte_level_only);
        // Added tokens can also be present in the base vocabulary (e.g. Step-5).
        // Count the merged vocabulary, matching Hugging Face tokenizers.
        let vocab_size = tokenizer.model().vocab_size()
            + added_vocab
                .iter()
                .filter(|(token, _)| tokenizer.model().token_to_id(token).is_none())
                .count();
        let backend = if byte_level {
            Backend::FastokensByteLevel(Box::new(tokenizer))
        } else {
            Backend::Fastokens(Box::new(tokenizer))
        };
        Self {
            backend,
            special_token_ids,
            added_vocab,
            vocab_size,
            // fastokens rejects Metaspace pre-tokenizers, so those tokenizers load
            // through the HF backend.
            leading_space_marker: None,
        }
    }

    /// Load from `tokenizer.json` with `fastokens`.
    pub fn new_fastokens(path: &Path) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with fastokens");
        let tokenizer_json = load_tokenizer_json_with_extra_tokens(path)?;
        let mut t = FastokensTokenizer::from_json(tokenizer_json)
            .map_err(|error| backend!("failed to load tokenizer: {}", error.as_report()))?;
        // fastokens applies `tokenizer.json`'s truncation and padding on encode, but
        // transformers resets both on every call, so the Python frontend never sees them.
        t.set_truncation(None);
        t.set_padding(None);
        Ok(Self::from_fastokens_backend(t))
    }

    /// Load from `tokenizer.json` with Hugging Face `tokenizers`.
    pub fn new_hf(path: &Path) -> Result<Self> {
        static PIN_THREADS: std::sync::Once = std::sync::Once::new();
        PIN_THREADS.call_once(|| {
            // Avoid rayon oversubscription when Tokio worker threads tokenize
            // concurrently on models that fall back from `fastokens`.
            tokenizers::parallelism::set_max_threads(1);
        });
        info!(path = %path.display(), "loading tokenizer with huggingface tokenizers");
        let mut tokenizer_json = load_tokenizer_json_with_extra_tokens(path)?;
        // Like `new_fastokens`: the Python frontend never applies `tokenizer.json`'s
        // truncation and padding.
        if let Some(obj) = tokenizer_json.as_object_mut() {
            obj.insert("truncation".to_string(), serde_json::Value::Null);
            obj.insert("padding".to_string(), serde_json::Value::Null);
        }
        let json_bytes = serde_json::to_vec(&tokenizer_json)
            .map_err(|error| backend!("failed to serialize tokenizer: {}", error))?;
        let t = tokenizers::from_bytes(&json_bytes)
            .map_err(|error| backend!("failed to load tokenizer: {}", error))?;
        let has_added = tokenizer_json
            .get("added_tokens")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty());
        let ordinary_json = if has_added {
            if let Some(obj) = tokenizer_json.as_object_mut() {
                obj.insert("added_tokens".to_string(), serde_json::Value::Array(Vec::new()));
            }
            serde_json::to_string(&tokenizer_json).ok()
        } else {
            None
        };
        Ok(Self::from_hf_backend(t, ordinary_json))
    }

    /// Load from `tokenizer.json` via fastokens or HuggingFace tokenizers.
    pub fn new(path: &Path) -> Result<Self> {
        match Self::new_fastokens(path) {
            Ok(tokenizer) => Ok(tokenizer),
            Err(error) => {
                warn!(
                    path = %path.display(),
                    error = %error.as_report(),
                    "failed to load tokenizer with fastokens; falling back to HuggingFace tokenizers"
                );
                Self::new_hf(path)
            }
        }
    }
}

impl Tokenizer for HuggingFaceTokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match &self.backend {
            Backend::Hf(state) => {
                let options = EncodeOptions::default()
                    .with_add_special_tokens(add_special_tokens)
                    .with_padding(Override::Off)
                    .with_truncation(Override::Off);
                let encodings = state
                    .tokenizer
                    .encode(text, &options)
                    .wait()
                    .map_err(|error| backend!("encoding failed: {}", error))?;
                Ok(encodings[0].ids().to_vec())
            }
            Backend::Fastokens(t) | Backend::FastokensByteLevel(t) => t
                .encode_with_special_tokens(text, add_special_tokens)
                .map_err(|error| backend!("encoding failed: {}", error.as_report())),
        }
    }

    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        match &self.backend {
            Backend::Hf(state) => encode_hf_ordinary(state, text)
                .map_err(|error| backend!("encoding failed: {}", error)),
            Backend::Fastokens(tokenizer) | Backend::FastokensByteLevel(tokenizer) => tokenizer
                .encode_ordinary(text)
                .map_err(|error| backend!("encoding failed: {}", error.as_report())),
        }
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        match &self.backend {
            Backend::Hf(state) => state
                .tokenizer
                .decode(
                    token_ids,
                    &DecodeOptions::default().with_skip_special_tokens(skip_special_tokens),
                )
                .map_err(|error| backend!("decoding failed: {}", error)),
            Backend::Fastokens(t) => t
                .decode(token_ids, skip_special_tokens)
                .map_err(|error| backend!("decoding failed: {}", error.as_report())),
            Backend::FastokensByteLevel(t) => {
                decode_fastokens_byte_level(t, token_ids, skip_special_tokens)
            }
        }
    }

    fn decode_token(&self, token_id: u32) -> Result<String> {
        let decoded = self.decode(&[token_id], false)?;
        let Some(marker) = self.leading_space_marker else {
            return Ok(decoded);
        };
        let Some(raw_token) = self.id_to_token(token_id) else {
            return Ok(decoded);
        };
        Ok(restore_leading_spaces(&raw_token, decoded, marker))
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.backend {
            Backend::Hf(state) => state.tokenizer.token_to_id(token),
            Backend::Fastokens(t) | Backend::FastokensByteLevel(t) => t.token_to_id(token),
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        match &self.backend {
            Backend::Hf(state) => state.tokenizer.id_to_token(id),
            Backend::Fastokens(t) | Backend::FastokensByteLevel(t) => {
                t.id_to_token(id).map(ToOwned::to_owned)
            }
        }
    }

    fn added_vocab(&self) -> &[(String, u32)] {
        &self.added_vocab
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        self.special_token_ids.binary_search(&token_id).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};
    use tempfile::tempdir;

    use super::{HuggingFaceTokenizer, Tokenizer};
    use crate::{TokenAnchor, TokenAttribution};

    const REGULAR_TOKEN: &str = "<|regular|>";
    const SPECIAL_TOKEN: &str = "<|special|>";

    fn gpt2_byte_level_alphabet() -> Vec<char> {
        let is_nice = |b: u8| (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
        let mut next: u32 = 256;
        let mut chars: Vec<char> = (0u8..=255u8)
            .map(|b| {
                let cp = if is_nice(b) {
                    b as u32
                } else {
                    let c = next;
                    next += 1;
                    c
                };
                char::from_u32(cp).unwrap()
            })
            .collect();
        chars.sort_unstable();
        chars
    }

    fn tiny_bpe_tokenizer_json(added_tokens: Value) -> Value {
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": "<unk>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": {
                    "<unk>": 0, "h": 1, "e": 2, "l": 3, "o": 4,
                    "he": 5, "ll": 6, "hell": 7, "hello": 8
                },
                "merges": [["h", "e"], ["l", "l"], ["he", "ll"], ["hell", "o"]]
            }
        })
    }

    fn ordinary_test_tokenizer_json(fused: bool, with_added_tokens: bool) -> Value {
        let alphabet = gpt2_byte_level_alphabet();
        let vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), json!(id)))
            .collect::<serde_json::Map<_, _>>();

        let pre_tokenizer = if fused {
            json!({
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": "\\S+|\\s+"},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false
                    }
                ]
            })
        } else {
            json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            })
        };
        let added_tokens = with_added_tokens.then(|| {
            json!([
                {
                    "id": 256,
                    "content": REGULAR_TOKEN,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": true,
                    "special": false
                },
                {
                    "id": 257,
                    "content": SPECIAL_TOKEN,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }
            ])
        });

        json!({
            "version": "1.0",
            "truncation": {
                "direction": "Right",
                "max_length": 24,
                "strategy": "LongestFirst",
                "stride": 0
            },
            "padding": null,
            "added_tokens": added_tokens.unwrap_or_else(|| json!([])),
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": pre_tokenizer,
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        })
    }

    fn write_tokenizer_json(dir: &Path, name: &str, value: &Value) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(
            &path,
            serde_json::to_vec(value).expect("serialize tokenizer"),
        )
        .expect("write tokenizer");
        path
    }

    fn assert_ordinary_matches_added_empty(
        constructor: fn(&Path) -> crate::Result<HuggingFaceTokenizer>,
        fused: bool,
    ) {
        let dir = tempdir().expect("create temp dir");
        let added_path = write_tokenizer_json(
            dir.path(),
            "with-added.json",
            &ordinary_test_tokenizer_json(fused, true),
        );
        let empty_path = write_tokenizer_json(
            dir.path(),
            "added-empty.json",
            &ordinary_test_tokenizer_json(fused, false),
        );
        let tokenizer = constructor(&added_path).expect("load tokenizer with added tokens");
        let added_empty = constructor(&empty_path).expect("load tokenizer with empty added tokens");

        assert_eq!(
            tokenizer.encode(REGULAR_TOKEN, false).unwrap(),
            vec![tokenizer.token_to_id(REGULAR_TOKEN).unwrap()]
        );
        assert_eq!(
            tokenizer.encode(SPECIAL_TOKEN, false).unwrap(),
            vec![tokenizer.token_to_id(SPECIAL_TOKEN).unwrap()]
        );
        assert_eq!(
            tokenizer.added_vocab(),
            vec![
                (REGULAR_TOKEN.to_string(), 256),
                (SPECIAL_TOKEN.to_string(), 257),
            ]
        );

        for text in [
            "",
            "hello",
            "Cafe\u{301}",
            REGULAR_TOKEN,
            SPECIAL_TOKEN,
            "hello <|regular|> Cafe\u{301} <|special|> tail",
        ] {
            assert_eq!(
                tokenizer.encode_ordinary(text).unwrap(),
                added_empty.encode(text, false).unwrap(),
                "fused={fused}, text={text:?}",
            );
        }
        assert!(
            tokenizer
                .encode_ordinary("hello <|regular|> Cafe\u{301} <|special|> tail")
                .unwrap()
                .len()
                > 24,
            "configured truncation must be ignored, like the Python frontend",
        );
    }

    #[test]
    fn hf_ordinary_matches_original_encode_with_added_empty() {
        for fused in [false, true] {
            assert_ordinary_matches_added_empty(HuggingFaceTokenizer::new_hf, fused);
        }
    }

    #[test]
    fn fastokens_ordinary_matches_original_encode_with_added_empty() {
        for fused in [false, true] {
            assert_ordinary_matches_added_empty(HuggingFaceTokenizer::new_fastokens, fused);
        }
    }

    /// Added tokens store raw text, including whitespace that the GPT-2 byte
    /// table never emits, so a byte-level decode must pass it through verbatim,
    /// along with characters the table does emit in the same token (`é`).
    #[test]
    fn added_tokens_with_raw_whitespace_decode_verbatim() {
        const OPEN: &str = "<parameter name=\"";
        const CLOSE: &str = "\n</parameter>";
        const MIXED: &str = "\ncafé";

        let mut value = ordinary_test_tokenizer_json(false, false);
        value["added_tokens"] = json!(
            [OPEN, CLOSE, MIXED]
                .iter()
                .enumerate()
                .map(|(i, content)| {
                    json!({
                        "id": 256 + i,
                        "content": content,
                        "single_word": false,
                        "lstrip": false,
                        "rstrip": false,
                        "normalized": false,
                        "special": false
                    })
                })
                .collect::<Vec<_>>()
        );
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
        let text = format!("{OPEN}city\">\nParis{CLOSE}{MIXED}");

        let fastokens = HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
        assert!(matches!(
            fastokens.backend,
            super::Backend::FastokensByteLevel(_)
        ));
        let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        for wrapper in [fastokens, hf] {
            let ids = wrapper.encode(&text, false).expect("encode");
            assert!((256..=258).all(|id| ids.contains(&id)), "ids={ids:?}");
            assert_eq!(wrapper.decode(&ids, true).expect("decode"), text);
        }
    }

    /// fastokens reuses regex matches from the previous input on the same thread
    /// when the two share a long prefix. A whitespace match ending in the shared
    /// prefix can still depend on the next byte (`\s+(?!\S)` before `x`, or
    /// `\s*[\r\n]+` absorbing the spaces before `\n`), so it must not be reused.
    #[test]
    fn fastokens_encode_does_not_depend_on_previous_input() {
        let mut value = ordinary_test_tokenizer_json(true, false);
        value["truncation"] = Value::Null;
        value["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
            json!(r"\s*[\r\n]+|\s+(?!\S)|\s+|\S+");
        value["model"]["vocab"]["ĠĠ"] = json!(256);
        value["model"]["merges"] = json!(["Ġ Ġ"]);
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
        let fastokens = HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
        let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");

        let spaces = " ".repeat(5000);
        let previous = format!("{spaces}x");
        let text = format!("{spaces}\n");
        let expected = hf.encode(&text, false).unwrap();

        fastokens.encode(&previous, false).unwrap();
        assert_eq!(fastokens.encode(&text, false).unwrap(), expected);
        fastokens.encode_ordinary(&previous).unwrap();
        assert_eq!(fastokens.encode_ordinary(&text).unwrap(), expected);
    }

    /// tencent/Hy3's byte-level vocab has no token for `\r` (ByteLevel's `č`). Hugging Face drops
    /// it, and the bytes on either side may then merge.
    #[test]
    fn fastokens_matches_hf_when_a_byte_has_no_token() {
        for fused in [false, true] {
            let mut value = ordinary_test_tokenizer_json(fused, false);
            let vocab = value["model"]["vocab"].as_object_mut().unwrap();
            vocab.remove("\u{10d}").expect("ByteLevel maps `\\r` to `č`");
            for (id, token_id) in vocab.values_mut().enumerate() {
                *token_id = json!(id);
            }
            let pair = vocab.len() as u32;
            vocab.insert("ĠĠ".to_string(), json!(pair));
            vocab.insert("ĠĠĊ".to_string(), json!(pair + 1));
            value["model"]["merges"] = json!(["Ġ Ġ", "ĠĠ Ċ"]);
            let dir = tempdir().expect("create temp dir");
            let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
            let fastokens =
                HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
            let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");

            if fused {
                // `\S+|\s+` keeps "  \r\n" in one piece: HF merges across the dropped byte.
                assert_eq!(hf.encode("  \r\n", false).unwrap(), vec![pair + 1]);
            }
            for text in [
                "\r",
                "a\rb",
                "  \r\n",
                "line one.\r\nline two",
                "x  \r\n  y",
                "é\r中",
            ] {
                let expected = hf.encode(text, false).unwrap();
                assert_eq!(fastokens.encode(text, false).unwrap(), expected, "{text:?}");
                assert_eq!(
                    fastokens.encode_ordinary(text).unwrap(),
                    expected,
                    "{text:?}"
                );
            }
        }
    }

    #[test]
    fn hf_vocab_size_counts_added_tokens() {
        let value = tiny_bpe_tokenizer_json(json!([
            {"id": 9, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ]));
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);

        let wrapper = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        assert_eq!(wrapper.vocab_size(), 10);
    }

    #[test]
    fn fastokens_vocab_size_counts_overlapping_added_tokens_once() {
        let value = tiny_bpe_tokenizer_json(json!([
            {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 9, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 8, "content": "hello", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
        ]));
        let dir = tempdir().unwrap();
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);

        let hf = HuggingFaceTokenizer::new_hf(&path).unwrap();
        let fast = HuggingFaceTokenizer::new_fastokens(&path).unwrap();
        assert_eq!(fast.vocab_size(), hf.vocab_size());
        assert_eq!(fast.vocab_size(), 10);
        assert_eq!(
            fast.encode("hello<|im_end|>", false).unwrap(),
            hf.encode("hello<|im_end|>", false).unwrap()
        );
    }

    #[test]
    fn hf_constructor_resolves_added_token_ids() {
        let value = tiny_bpe_tokenizer_json(json!([
            {"id": 9, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ]));
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);

        let wrapper = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        let special_id = wrapper.token_to_id("<|im_end|>").expect("resolve added special token id");
        assert!(wrapper.is_special_id(special_id));
    }

    #[test]
    fn new_fastokens_preserves_special_ids_from_fastokens_metadata() {
        let value = tiny_bpe_tokenizer_json(json!([
            {"id": 9, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ]));
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);

        let wrapper = HuggingFaceTokenizer::new_fastokens(&path)
            .expect("load wrapper with fastokens backend");
        assert!(matches!(
            wrapper.backend,
            super::Backend::Fastokens(_) | super::Backend::FastokensByteLevel(_),
        ));
        let special_id = wrapper.token_to_id("<|im_end|>").expect("resolve added special token id");
        assert!(wrapper.is_special_id(special_id));
    }

    #[test]
    fn constructors_merge_extra_added_tokens_from_tokenizer_config() {
        let value = tiny_bpe_tokenizer_json(json!([]));
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "9": {
                        "content": "<|image_pad|>",
                        "special": true,
                        "normalized": false
                    }
                }
            }"#,
        )
        .expect("write tokenizer config");

        for wrapper in [
            HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper"),
            HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper"),
        ] {
            assert_eq!(wrapper.token_to_id("<|image_pad|>"), Some(9));
            assert_eq!(wrapper.id_to_token(9).as_deref(), Some("<|image_pad|>"));
            assert!(wrapper.is_special_id(9));
        }
    }

    /// BPE tokenizer that round-trips through fastokens with a genuine
    /// `ByteLevel` decoder; vocab covers both GPT-2 (Ġ U+0120) and non-GPT-2
    /// (｜ U+FF5C) codepoints.
    fn tiny_byte_level_bpe() -> fastokens::Tokenizer {
        let raw = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                              "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": {
                    "<|endoftext|>": 0,
                    "H": 1, "e": 2, "l": 3, "o": 4, "w": 5, "r": 6, "d": 7,
                    "Ġ": 8, "!": 9,
                    "｜": 10
                },
                "merges": []
            }
        }"#;
        let value: serde_json::Value = serde_json::from_str(raw).expect("parse tokenizer json");
        fastokens::Tokenizer::from_json(value).expect("build fastokens tokenizer")
    }

    #[test]
    fn byte_level_detected_direct() {
        let t = tiny_byte_level_bpe();
        assert!(super::is_byte_level_only(t.decoder().expect("decoder")));
    }

    #[test]
    fn byte_level_detected_inside_sequence() {
        let raw = r#"{
            "type": "Sequence",
            "decoders": [
                {"type": "ByteLevel", "add_prefix_space": false,
                 "trim_offsets": true, "use_regex": true},
                {"type": "Fuse"}
            ]
        }"#;
        let config: fastokens::DecoderConfig =
            serde_json::from_str(raw).expect("parse decoder config");
        let dec =
            fastokens::decoders::Decoder::from_config(config).expect("build decoder from config");
        assert!(super::is_byte_level_only(&dec));
    }

    /// Fast path must produce byte-identical output to fastokens' own decode.
    #[test]
    fn fast_byte_level_matches_fastokens_decode() {
        let t = tiny_byte_level_bpe();
        let cases: &[&[u32]] = &[
            &[],
            &[1, 2, 3, 3, 4],                   // "Hello"
            &[1, 2, 3, 3, 4, 8, 5, 4, 6, 3, 7], // "Hello world"
            &[0, 1, 2, 3, 3, 4, 0, 9, 0],       // specials interleaved
            &[10, 1, 2, 3, 3, 4, 10],           // ｜Hello｜ (non-GPT2 chars)
        ];
        for ids in cases {
            for &skip in &[false, true] {
                let expected = t.decode(ids, skip).expect("fastokens decode");
                let got =
                    super::decode_fastokens_byte_level(&t, ids, skip).expect("fast-path decode");
                assert_eq!(got, expected, "ids={ids:?} skip={skip}");
            }
        }
    }

    #[test]
    fn fast_byte_level_skips_undefined_ids() {
        let t = tiny_byte_level_bpe();
        assert_eq!(
            super::decode_fastokens_byte_level(&t, &[1, 2, 999, 3, 3, 4], false)
                .expect("with the id"),
            super::decode_fastokens_byte_level(&t, &[1, 2, 3, 3, 4], false)
                .expect("without the id")
        );
    }

    #[test]
    fn decode_stream_anchors_undefined_ids_zero_width() {
        let wrapper = HuggingFaceTokenizer::from_fastokens_backend(tiny_byte_level_bpe());
        assert!(matches!(
            wrapper.backend,
            super::Backend::FastokensByteLevel(_)
        ));

        let mut stream = wrapper.create_decode_stream(&[], false, 0);
        for id in [999, 1, 999, 2] {
            stream.push_token(id).expect("push token");
        }
        let (_, full) = stream.flush(None).expect("flush");
        assert_eq!(full.text, "He");
        assert_eq!(
            full.attributions.as_slice(),
            [
                TokenAttribution {
                    token_id: 999,
                    anchor: TokenAnchor::ZeroWidth { byte_offset: 0 }
                },
                TokenAttribution {
                    token_id: 1,
                    anchor: TokenAnchor::Visible { byte_offset: 0 }
                },
                TokenAttribution {
                    token_id: 999,
                    anchor: TokenAnchor::ZeroWidth { byte_offset: 1 }
                },
                TokenAttribution {
                    token_id: 2,
                    anchor: TokenAnchor::Visible { byte_offset: 1 }
                },
            ]
        );
    }
}
