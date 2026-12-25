// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Native Mistral v15 (Tekken) chat renderer.
//!
//! Adapted from `smg-project/smg` PR #12973 (`crates/tokenizer/src/encoders/mistral_v15.rs`,
//! Apache-2.0). Emits token IDs directly via [`PromptWriter`] so literal control
//! spellings inside client messages or tool arguments always encode as plain text.

pub(super) mod encoding;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use vllm_text::tokenizer::DynTokenizer;

use self::encoding::ModelSettingsBuilder;
use super::prompt_writer::{PromptWriter, SpecialTokenizer};
use super::{ChatRenderer, RenderedPrompt};
use crate::error::Result;
use crate::request::ChatRequest;

/// Native chat renderer for Mistral v15 Tekken checkpoints (e.g. NemoChonk).
#[derive(Clone)]
pub struct MistralChatRenderer {
    default_template_kwargs: HashMap<String, Value>,
    tokenizer: Option<Arc<SpecialTokenizer>>,
    settings_builder: Option<ModelSettingsBuilder>,
}

impl MistralChatRenderer {
    /// Load a Mistral v15 renderer using `tekken.json` for `model_settings_builder`
    /// validation and `tokenizer` for added-vocabulary control token IDs.
    pub fn from_tekken_file(
        tekken_path: &Path,
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        let settings_builder = ModelSettingsBuilder::from_tekken_file(tekken_path)?;
        let special = Arc::new(SpecialTokenizer::new(
            tokenizer,
            &encoding::CONTROL_TOKENS,
            &[],
        )?);
        Ok(Self {
            default_template_kwargs,
            tokenizer: Some(special),
            settings_builder,
        })
    }

    /// Construct a text-only renderer for unit tests without a `tekken.json` file.
    #[cfg(test)]
    pub(in crate::renderer::mistral) fn with_builder_for_test(
        tokenizer: Option<DynTokenizer>,
        settings_builder: Option<ModelSettingsBuilder>,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        let tokenizer = tokenizer
            .map(|tok| SpecialTokenizer::new(tok, &encoding::CONTROL_TOKENS, &[]).map(Arc::new))
            .transpose()?;
        Ok(Self {
            default_template_kwargs,
            tokenizer,
            settings_builder,
        })
    }
}

impl ChatRenderer for MistralChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        let mut kwargs = self.default_template_kwargs.clone();
        kwargs.extend(request.chat_options.template_kwargs.clone());

        let reasoning_effort_value = request
            .chat_options
            .reasoning_effort
            .as_ref()
            .and_then(|effort| serde_json::to_value(effort).ok())
            .or_else(|| kwargs.get("reasoning_effort").cloned());
        if let Some(ref effort) = reasoning_effort_value {
            kwargs.insert("reasoning_effort".to_string(), effort.clone());
        }

        let response_format_value = request
            .chat_options
            .response_format
            .clone()
            .or_else(|| kwargs.get("response_format").cloned());

        let mut out = PromptWriter::new(self.tokenizer.as_deref());
        let media_order = encoding::render_into(
            &mut out,
            &request.messages,
            request.tools(),
            request.chat_options.generation_prompt_mode,
            reasoning_effort_value.as_ref(),
            response_format_value.as_ref(),
            self.settings_builder.as_ref(),
        )?;
        Ok(RenderedPrompt {
            prompt: out.finish()?,
            media_order: Some(media_order),
            effective_template_kwargs: kwargs,
        })
    }
}

#[cfg(test)]
mod tests;
