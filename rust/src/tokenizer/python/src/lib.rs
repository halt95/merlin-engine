// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! PyO3 bridge exposing a hybrid Rust tokenizer:
//! - `fastokens` (PCRE2 JIT) for fast BPE encoding when `encode_special_tokens == false`.
//! - `tokenizers` v1.0.0 for decoding, bound streaming `DecodeStream`,
//!   `encode_special_tokens == true`, and fallback for configs rejected by `fastokens`.

use std::sync::Arc;

use fastokens::Tokenizer as FastokensTokenizer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tokenizers::{DecodeOptions, DecodeStream, EncodeOptions, Override, Tokenizer};

#[pyfunction]
fn set_max_threads(n: usize) {
    tokenizers::parallelism::set_max_threads(n);
}

#[pyfunction]
fn max_threads() -> usize {
    tokenizers::parallelism::max_threads()
}

fn try_build_fastokens(json_str: &str) -> Option<Arc<FastokensTokenizer>> {
    let value: serde_json::Value = serde_json::from_str(json_str).ok()?;
    let mut tok = FastokensTokenizer::from_json(value).ok()?;
    tok.set_truncation(None);
    tok.set_padding(None);
    Some(Arc::new(tok))
}

#[pyclass(module = "_rust_merlin_tokenizer")]
struct DecodeStreamV1 {
    inner: DecodeStream,
}

#[pymethods]
impl DecodeStreamV1 {
    fn step(&mut self, py: Python<'_>, token_id: u32) -> PyResult<Option<String>> {
        let ids = [token_id];
        py.allow_threads(|| self.inner.step(&ids))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyclass(module = "_rust_merlin_tokenizer")]
struct CompiledTokenizerV1 {
    tok_v1: Arc<Tokenizer>,
    fast: Option<Arc<FastokensTokenizer>>,
}

#[pymethods]
impl CompiledTokenizerV1 {
    #[staticmethod]
    fn from_str(json_str: &str) -> PyResult<Self> {
        let tok_v1 = tokenizers::from_str(json_str)
            .map_err(|e| PyValueError::new_err(format!("failed to load tokenizer v1: {e}")))?;
        let fast = try_build_fastokens(json_str);
        Ok(Self {
            tok_v1: Arc::new(tok_v1),
            fast,
        })
    }

    #[staticmethod]
    fn from_file(path: &str) -> PyResult<Self> {
        let json_str = std::fs::read_to_string(path)
            .map_err(|e| PyValueError::new_err(format!("failed to read {path}: {e}")))?;
        Self::from_str(&json_str)
    }

    fn has_fastokens(&self) -> bool {
        self.fast.is_some()
    }

    fn backend_name(&self) -> &'static str {
        if self.fast.is_some() {
            "hybrid(fastokens+tok_v1)"
        } else {
            "tok_v1"
        }
    }

    #[pyo3(signature = (text, add_special_tokens=true, encode_special_tokens=false))]
    fn encode_ids(
        &self,
        py: Python<'_>,
        text: &str,
        add_special_tokens: bool,
        encode_special_tokens: bool,
    ) -> PyResult<Vec<u32>> {
        if !encode_special_tokens {
            if let Some(fast) = &self.fast {
                let fast = Arc::clone(fast);
                return py
                    .allow_threads(move || fast.encode_with_special_tokens(text, add_special_tokens))
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()));
            }
        }
        let tok = Arc::clone(&self.tok_v1);
        let opts = EncodeOptions::default()
            .with_add_special_tokens(add_special_tokens)
            .with_encode_special_tokens(encode_special_tokens)
            .with_padding(Override::Off)
            .with_truncation(Override::Off);
        py.allow_threads(move || {
            let encs = tok.encode(text, &opts).wait()?;
            Ok(encs[0].ids().to_vec())
        })
        .map_err(|e: tokenizers::Error| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (texts, add_special_tokens=true, encode_special_tokens=false))]
    fn encode_batch_ids(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        add_special_tokens: bool,
        encode_special_tokens: bool,
    ) -> PyResult<Vec<Vec<u32>>> {
        if !encode_special_tokens {
            if let Some(fast) = &self.fast {
                let fast = Arc::clone(fast);
                return py
                    .allow_threads(move || {
                        texts
                            .iter()
                            .map(|t| fast.encode_with_special_tokens(t, add_special_tokens))
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()));
            }
        }
        let tok = Arc::clone(&self.tok_v1);
        let opts = EncodeOptions::default()
            .with_add_special_tokens(add_special_tokens)
            .with_encode_special_tokens(encode_special_tokens)
            .with_padding(Override::Off)
            .with_truncation(Override::Off);
        py.allow_threads(move || {
            let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
            let encs = tok.encode(refs, &opts).wait()?;
            Ok(encs.into_iter().map(|e| e.ids().to_vec()).collect())
        })
        .map_err(|e: tokenizers::Error| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(
        &self,
        py: Python<'_>,
        ids: Vec<u32>,
        skip_special_tokens: bool,
    ) -> PyResult<String> {
        let tok = Arc::clone(&self.tok_v1);
        let opts = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        py.allow_threads(move || tok.decode(&ids, &opts))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (sequences, skip_special_tokens=true))]
    fn decode_batch(
        &self,
        py: Python<'_>,
        sequences: Vec<Vec<u32>>,
        skip_special_tokens: bool,
    ) -> PyResult<Vec<String>> {
        let tok = Arc::clone(&self.tok_v1);
        let opts = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        py.allow_threads(move || {
            let refs: Vec<&[u32]> = sequences.iter().map(|s| s.as_slice()).collect();
            tok.decode_batch(&refs, &opts)
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.tok_v1.id_to_token(id)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tok_v1.token_to_id(token)
    }

    fn vocab_size(&self, with_added_tokens: bool) -> usize {
        self.tok_v1.get_vocab_size(with_added_tokens)
    }

    #[pyo3(signature = (prompt_ids=None, skip_special_tokens=true))]
    fn decode_stream(
        &self,
        prompt_ids: Option<Vec<u32>>,
        skip_special_tokens: bool,
    ) -> DecodeStreamV1 {
        let opts = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);
        DecodeStreamV1 {
            inner: self
                .tok_v1
                .decode_stream(prompt_ids.unwrap_or_default(), opts),
        }
    }
}

#[pymodule]
fn _rust_merlin_tokenizer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_max_threads, m)?)?;
    m.add_function(wrap_pyfunction!(max_threads, m)?)?;
    m.add_class::<CompiledTokenizerV1>()?;
    m.add_class::<DecodeStreamV1>()?;
    Ok(())
}
