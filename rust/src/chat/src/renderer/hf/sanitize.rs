// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Control-token sanitization for Hugging Face Jinja chat templates.
//!
//! Mirrors Transformers 5.20's `apply_chat_template(..., sanitize_control_tokens=True)`
//! (`_get_control_tokens`, `mark_control_tokens`, `encode_marked_chat`, and
//! `_encode_chat_piece`) together with Merlin's `VLLM_MERLIN_EXTRA_CONTROL_TOKENS`.
//!
//! When client-supplied content contains no control token (and no forged marker
//! codepoint), rendering stays on the zero-overhead `Prompt::Text` fast path.
//! Otherwise, control tokens inside user-supplied strings are wrapped with
//! private-use sentinels before Jinja runs, then encoded with `encode_ordinary`
//! so injected control tokens stay plain text while the template's own control
//! tokens continue to encode as real token IDs.

use std::collections::HashSet;

use aho_corasick::{AhoCorasick, MatchKind};
use serde_json::Value as JsonValue;
use vllm_text::tokenizer::DynTokenizer;

use super::{TemplateContent, TemplateContentPart, TemplateMessage, TemplateTool};
use crate::error::{Error, Result};
use crate::request::ChatDocument;

/// Private-use sentinel inserted before each sanitized control token.
pub(super) const CONTROL_TOKEN_START: char = '\u{F0000}';
/// Private-use sentinel inserted after each sanitized control token.
pub(super) const CONTROL_TOKEN_END: char = '\u{F0001}';

/// Precompiled control-token sanitizer for one tokenizer + chat template pair.
#[derive(Clone)]
pub(super) struct ControlTokenSanitizer {
    tokenizer: DynTokenizer,
    control_tokens: HashSet<String>,
    ac: AhoCorasick,
    newline_ids: Vec<u32>,
}

impl ControlTokenSanitizer {
    /// Build a sanitizer from the tokenizer vocabulary, the chat template
    /// source, optional `chat_control_tokens` from `tokenizer_config.json`, and
    /// optional Merlin `extra_control_tokens`.
    ///
    /// Returns `None` if the resulting control-token set is empty.
    pub(super) fn new(
        tokenizer: DynTokenizer,
        template_source: &str,
        chat_control_tokens: Option<&[String]>,
        extra_control_tokens: &[String],
    ) -> Option<Self> {
        let mut seen = HashSet::new();
        let mut ordered = Vec::new();
        let mut push = |tok: &str| {
            if !tok.is_empty() && seen.insert(tok.to_owned()) {
                ordered.push(tok.to_owned());
            }
        };

        // 1. Every special token from the tokenizer's added vocabulary.
        let added_vocab = tokenizer.added_vocab();
        for (tok, id) in added_vocab {
            if tokenizer.is_special_id(*id) {
                push(tok);
            }
        }

        // 2. Added tokens listed in `chat_control_tokens`, or else non-whitespace
        //    added tokens that appear literally in the template source.
        let added_set: HashSet<&str> = added_vocab.iter().map(|(s, _)| s.as_str()).collect();
        if let Some(explicit) = chat_control_tokens {
            let explicit_set: HashSet<&str> = explicit.iter().map(String::as_str).collect();
            for (tok, _) in added_vocab {
                if explicit_set.contains(tok.as_str()) {
                    push(tok);
                }
            }
        } else {
            for (tok, _) in added_vocab {
                if !tok.is_empty()
                    && !tok.chars().all(char::is_whitespace)
                    && template_source.contains(tok.as_str())
                {
                    push(tok);
                }
            }
        }

        // 3. Merlin extra control tokens, only when present as added tokens.
        for tok in extra_control_tokens {
            if added_set.contains(tok.as_str()) {
                push(tok);
            }
        }

        if ordered.is_empty() {
            return None;
        }

        // Sort longest-first for deterministic priority matching.
        ordered.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let ac = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(&ordered)
            .ok()?;

        let newline_ids = tokenizer.encode("\n", false).unwrap_or_default();
        Some(Self {
            tokenizer,
            control_tokens: seen,
            ac,
            newline_ids,
        })
    }

    /// Return `true` if any user-supplied string contains a control token or a
    /// sentinel codepoint that must be stripped/marked.
    pub(super) fn needs_sanitization(
        &self,
        messages: &[TemplateMessage<'_>],
        tools: Option<&[TemplateTool]>,
        documents: Option<&[ChatDocument]>,
    ) -> bool {
        if messages.iter().any(|m| self.message_needs_sanitization(m)) {
            return true;
        }
        if let Some(tools) = tools
            && tools.iter().any(|t| self.tool_needs_sanitization(t))
        {
            return true;
        }
        if let Some(documents) = documents
            && documents.iter().any(|doc| doc.values().any(|v| self.str_needs_sanitization(v)))
        {
            return true;
        }
        false
    }

    fn str_needs_sanitization(&self, s: &str) -> bool {
        s.contains(CONTROL_TOKEN_START) || s.contains(CONTROL_TOKEN_END) || self.ac.is_match(s)
    }

    fn json_needs_sanitization(&self, value: &JsonValue) -> bool {
        match value {
            JsonValue::String(s) => self.str_needs_sanitization(s),
            JsonValue::Array(items) => items.iter().any(|v| self.json_needs_sanitization(v)),
            JsonValue::Object(map) => map.values().any(|v| self.json_needs_sanitization(v)),
            _ => false,
        }
    }

    fn content_needs_sanitization(&self, content: &TemplateContent) -> bool {
        match content {
            TemplateContent::String(s) => self.str_needs_sanitization(s),
            TemplateContent::OpenAi(parts) => parts.iter().any(|part| match part {
                TemplateContentPart::Text { text } => self.str_needs_sanitization(text),
                TemplateContentPart::ToolReference { name } => self.str_needs_sanitization(name),
                TemplateContentPart::Image
                | TemplateContentPart::Video
                | TemplateContentPart::Audio => false,
            }),
        }
    }

    fn tool_needs_sanitization(&self, tool: &TemplateTool) -> bool {
        self.str_needs_sanitization(&tool.function.name)
            || tool
                .function
                .description
                .as_deref()
                .is_some_and(|d| self.str_needs_sanitization(d))
            || self.json_needs_sanitization(&tool.function.parameters)
    }

    fn message_needs_sanitization(&self, msg: &TemplateMessage<'_>) -> bool {
        self.content_needs_sanitization(&msg.content)
            || msg
                .tools
                .as_deref()
                .is_some_and(|ts| ts.iter().any(|t| self.tool_needs_sanitization(t)))
            || msg.reasoning.as_deref().is_some_and(|r| self.str_needs_sanitization(r))
            || msg
                .reasoning_content
                .as_deref()
                .is_some_and(|r| self.str_needs_sanitization(r))
            || msg.tool_calls.as_deref().is_some_and(|tcs| {
                tcs.iter().any(|tc| {
                    self.str_needs_sanitization(&tc.id)
                        || self.str_needs_sanitization(&tc.function.name)
                        || self.json_needs_sanitization(&tc.function.arguments)
                })
            })
            || msg.tool_call_id.as_deref().is_some_and(|id| self.str_needs_sanitization(id))
    }

    /// Strip any pre-existing sentinel codepoints and wrap every control token
    /// match in `CONTROL_TOKEN_START` / `CONTROL_TOKEN_END`.
    pub(super) fn mark_str(&self, s: &str) -> String {
        let has_markers = s.contains(CONTROL_TOKEN_START) || s.contains(CONTROL_TOKEN_END);
        if !has_markers && !self.ac.is_match(s) {
            return s.to_owned();
        }
        let cleaned_owned;
        let cleaned = if has_markers {
            cleaned_owned = s
                .chars()
                .filter(|&c| c != CONTROL_TOKEN_START && c != CONTROL_TOKEN_END)
                .collect::<String>();
            cleaned_owned.as_str()
        } else {
            s
        };
        let mut out = String::with_capacity(cleaned.len() + 16);
        let mut last = 0;
        for mat in self.ac.find_iter(cleaned) {
            out.push_str(&cleaned[last..mat.start()]);
            out.push(CONTROL_TOKEN_START);
            out.push_str(&cleaned[mat.start()..mat.end()]);
            out.push(CONTROL_TOKEN_END);
            last = mat.end();
        }
        out.push_str(&cleaned[last..]);
        out
    }

    fn mark_json(&self, value: &mut JsonValue) {
        match value {
            JsonValue::String(s) => {
                if self.str_needs_sanitization(s) {
                    *s = self.mark_str(s);
                }
            }
            JsonValue::Array(items) => {
                for item in items {
                    self.mark_json(item);
                }
            }
            JsonValue::Object(map) => {
                // Dict keys are intentionally left unmarked, matching Transformers.
                for val in map.values_mut() {
                    self.mark_json(val);
                }
            }
            _ => {}
        }
    }

    fn mark_content(&self, content: &mut TemplateContent) {
        match content {
            TemplateContent::String(s) => {
                if self.str_needs_sanitization(s) {
                    *s = self.mark_str(s);
                }
            }
            TemplateContent::OpenAi(parts) => {
                for part in parts {
                    match part {
                        TemplateContentPart::Text { text } => {
                            if self.str_needs_sanitization(text) {
                                *text = self.mark_str(text);
                            }
                        }
                        TemplateContentPart::ToolReference { name } => {
                            if self.str_needs_sanitization(name) {
                                *name = self.mark_str(name);
                            }
                        }
                        TemplateContentPart::Image
                        | TemplateContentPart::Video
                        | TemplateContentPart::Audio => {}
                    }
                }
            }
        }
    }

    fn mark_tool(&self, tool: &mut TemplateTool) {
        if self.str_needs_sanitization(&tool.function.name) {
            tool.function.name = self.mark_str(&tool.function.name);
        }
        if let Some(desc) = tool.function.description.as_mut()
            && self.str_needs_sanitization(desc)
        {
            *desc = self.mark_str(desc);
        }
        self.mark_json(&mut tool.function.parameters);
    }

    /// Recursively mark all user-supplied strings in messages, tools, and documents.
    pub(super) fn mark_inputs(
        &self,
        messages: &mut [TemplateMessage<'_>],
        tools: Option<&mut [TemplateTool]>,
        documents: Option<&mut [ChatDocument]>,
    ) {
        for msg in messages {
            self.mark_content(&mut msg.content);
            if let Some(ts) = msg.tools.as_deref_mut() {
                for t in ts {
                    self.mark_tool(t);
                }
            }
            if let Some(r) = msg.reasoning.as_mut()
                && self.str_needs_sanitization(r)
            {
                *r = self.mark_str(r);
            }
            if let Some(r) = msg.reasoning_content.as_mut()
                && self.str_needs_sanitization(r)
            {
                *r = self.mark_str(r);
            }
            if let Some(tcs) = msg.tool_calls.as_deref_mut() {
                for tc in tcs {
                    if self.str_needs_sanitization(&tc.id) {
                        tc.id = self.mark_str(&tc.id);
                    }
                    if self.str_needs_sanitization(&tc.function.name) {
                        tc.function.name = self.mark_str(&tc.function.name);
                    }
                    self.mark_json(&mut tc.function.arguments);
                }
            }
            if let Some(id) = msg.tool_call_id.as_mut()
                && self.str_needs_sanitization(id)
            {
                *id = self.mark_str(id);
            }
        }
        if let Some(tools) = tools {
            for t in tools {
                self.mark_tool(t);
            }
        }
        if let Some(documents) = documents {
            for doc in documents {
                for val in doc.values_mut() {
                    if self.str_needs_sanitization(val) {
                        *val = self.mark_str(val);
                    }
                }
            }
        }
    }

    fn encode_chat_piece(&self, piece: &str, as_text: bool) -> Result<Vec<u32>> {
        let prefixed = format!("\n{piece}");
        let encode_fn = |s: &str| -> Result<Vec<u32>> {
            let res = if as_text {
                self.tokenizer.encode_ordinary(s)
            } else {
                self.tokenizer.encode(s, false)
            };
            res.map_err(|error| Error::ChatTemplateRender {
                message: format!("failed to tokenize sanitized chat piece: {error}"),
            })
        };
        let piece_ids = encode_fn(&prefixed)?;
        if !self.newline_ids.is_empty() && piece_ids.starts_with(&self.newline_ids) {
            return Ok(piece_ids[self.newline_ids.len()..].to_vec());
        }
        encode_fn(piece)
    }

    /// Encode a rendered chat string containing sentinel-wrapped control tokens.
    ///
    /// Matches Transformers' `encode_marked_chat`:
    /// - Segment 0 is encoded with `tokenizer.encode(piece, add_special_tokens)`.
    /// - Marked tokens (`\u{F0000}<tok>\u{F0001}`) are encoded via
    ///   `encode_ordinary`, and fail if the tokenizer still emits `<tok>`'s ID.
    /// - Lone sentinel codepoints are dropped while still breaking adjacency.
    pub(super) fn encode_marked_chat(
        &self,
        rendered: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut first_segment = true;
        let mut pos = 0;

        let push_unmarked = |piece: &str, first: &mut bool, out: &mut Vec<u32>| -> Result<()> {
            if *first {
                *first = false;
                if !piece.is_empty() || add_special_tokens {
                    let encoded = self.tokenizer.encode(piece, add_special_tokens).map_err(
                        |error| Error::ChatTemplateRender {
                            message: format!("failed to tokenize chat prompt: {error}"),
                        },
                    )?;
                    out.extend(encoded);
                }
            } else if !piece.is_empty() {
                out.extend(self.encode_chat_piece(piece, false)?);
            }
            Ok(())
        };

        let start_len = CONTROL_TOKEN_START.len_utf8();
        let end_len = CONTROL_TOKEN_END.len_utf8();

        while pos < rendered.len() {
            let Some(rel_idx) = rendered[pos..]
                .find(|c| c == CONTROL_TOKEN_START || c == CONTROL_TOKEN_END)
            else {
                push_unmarked(&rendered[pos..], &mut first_segment, &mut ids)?;
                break;
            };
            let marker_pos = pos + rel_idx;
            push_unmarked(&rendered[pos..marker_pos], &mut first_segment, &mut ids)?;

            let ch = rendered[marker_pos..].chars().next().unwrap();
            if ch == CONTROL_TOKEN_START {
                let tok_start = marker_pos + start_len;
                if let Some(end_rel) = rendered[tok_start..].find(CONTROL_TOKEN_END) {
                    let candidate = &rendered[tok_start..tok_start + end_rel];
                    if self.control_tokens.contains(candidate) {
                        let piece_ids = self.encode_chat_piece(candidate, true)?;
                        if let Some(control_id) = self.tokenizer.token_to_id(candidate)
                            && piece_ids.contains(&control_id)
                        {
                            return Err(Error::ChatTemplateRender {
                                message: format!(
                                    "Can't sanitize {candidate:?}: the tokenizer produces it from plain text"
                                ),
                            });
                        }
                        ids.extend(piece_ids);
                        pos = tok_start + end_rel + end_len;
                        continue;
                    }
                }
                // Lone start sentinel: drop it while preserving the boundary split.
                pos = tok_start;
            } else {
                // Lone end sentinel: drop it while preserving the boundary split.
                pos = marker_pos + end_len;
            }
        }

        Ok(ids)
    }
}

/// Parse comma-separated `VLLM_MERLIN_EXTRA_CONTROL_TOKENS`, preserving order
/// and removing blanks and duplicates.
pub fn parse_extra_control_tokens(raw: Option<&str>) -> Vec<String> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if seen.insert(item) {
            out.push(item.to_owned());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use serde_json::json;
    use vllm_tokenizer::{Result as TokResult, Tokenizer};

    use super::*;
    use crate::renderer::hf::{
        TemplateContent, TemplateMessage, TemplateTool, TemplateToolCall, TemplateToolDefinition,
        TemplateToolFunction,
    };

    /// Byte-level mock tokenizer with explicit special and added tokens.
    struct MockTok {
        special: HashMap<String, u32>,
        added: Vec<(String, u32)>,
        special_ids: Vec<u32>,
    }

    impl MockTok {
        fn new() -> Self {
            let special_list = vec![
                ("<|im_start|>".to_owned(), 300u32),
                ("<|im_end|>".to_owned(), 301u32),
            ];
            let added = vec![
                ("<|im_start|>".to_owned(), 300u32),
                ("<|im_end|>".to_owned(), 301u32),
                ("<think>".to_owned(), 302u32),
                ("<|fim_prefix|>".to_owned(), 303u32),
                ("   ".to_owned(), 304u32),
            ];
            let special: HashMap<String, u32> = added.iter().cloned().collect();
            let special_ids = special_list.into_iter().map(|(_, id)| id).collect();
            Self {
                special,
                added,
                special_ids,
            }
        }
    }

    impl Tokenizer for MockTok {
        fn encode(&self, text: &str, add_special_tokens: bool) -> TokResult<Vec<u32>> {
            let mut ids = Vec::new();
            if add_special_tokens {
                ids.push(999);
            }
            let mut rest = text;
            while !rest.is_empty() {
                if let Some((tok, id)) =
                    self.added.iter().find(|(t, _)| !t.trim().is_empty() && rest.starts_with(t))
                {
                    ids.push(*id);
                    rest = &rest[tok.len()..];
                } else {
                    let b = rest.as_bytes()[0];
                    ids.push(u32::from(b));
                    rest = &rest[1..];
                }
            }
            Ok(ids)
        }

        fn encode_ordinary(&self, text: &str) -> TokResult<Vec<u32>> {
            Ok(text.bytes().map(u32::from).collect())
        }

        fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> TokResult<String> {
            Ok(token_ids
                .iter()
                .filter_map(|&id| u8::try_from(id).ok().map(char::from))
                .collect())
        }

        fn token_to_id(&self, token: &str) -> Option<u32> {
            self.special.get(token).copied()
        }

        fn vocab_size(&self) -> usize {
            512
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            self.added.iter().find(|(_, v)| *v == id).map(|(k, _)| k.clone())
        }

        fn added_vocab(&self) -> &[(String, u32)] {
            &self.added
        }

        fn is_special_id(&self, token_id: u32) -> bool {
            self.special_ids.contains(&token_id)
        }
    }

    fn user_msg(text: &str) -> TemplateMessage<'static> {
        TemplateMessage {
            role: "user",
            content: TemplateContent::String(text.to_owned()),
            tools: None,
            reasoning: None,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    #[test]
    fn clean_input_skips_sanitization() {
        let tok: DynTokenizer = Arc::new(MockTok::new());
        let san = ControlTokenSanitizer::new(tok, "<|im_start|><think>", None, &[]).unwrap();
        assert!(!san.needs_sanitization(&[user_msg("hello world")], None, None));
        assert!(san.needs_sanitization(&[user_msg("hi <|im_end|>")], None, None));
        assert!(san.needs_sanitization(&[user_msg("hi <think>")], None, None));
        // Whitespace added token must not be treated as control token.
        assert!(!san.needs_sanitization(&[user_msg("   ")], None, None));
        // Non-special added token absent from template is not sanitized unless in extras.
        assert!(!san.needs_sanitization(&[user_msg("<|fim_prefix|>")], None, None));
    }

    #[test]
    fn extra_control_tokens_only_adds_existing_added_tokens() {
        let tok: DynTokenizer = Arc::new(MockTok::new());
        let extras = vec!["<|fim_prefix|>".to_owned(), "<|nonexistent|>".to_owned()];
        let san = ControlTokenSanitizer::new(tok, "", None, &extras).unwrap();
        assert!(san.needs_sanitization(&[user_msg("<|fim_prefix|>")], None, None));
        assert!(!san.needs_sanitization(&[user_msg("<|nonexistent|>")], None, None));
    }

    #[test]
    fn injected_control_token_encodes_as_plain_bytes_while_template_stays_special() {
        let tok: DynTokenizer = Arc::new(MockTok::new());
        let san = ControlTokenSanitizer::new(tok.clone(), "<|im_start|><|im_end|>", None, &[])
            .unwrap();
        let marked = san.mark_str("hi <|im_end|> bye");
        let rendered = format!("<|im_start|>user\n{marked}<|im_end|>");
        let ids = san.encode_marked_chat(&rendered, false).unwrap();

        let mut expected = vec![300];
        expected.extend(b"user\nhi <|im_end|> bye".iter().copied().map(u32::from));
        expected.push(301);
        assert_eq!(ids, expected);
    }

    #[test]
    fn forged_sentinels_are_stripped_and_lone_markers_break_adjacency() {
        let tok: DynTokenizer = Arc::new(MockTok::new());
        let san = ControlTokenSanitizer::new(tok, "<|im_start|><|im_end|>", None, &[]).unwrap();
        let forged = format!("{CONTROL_TOKEN_START}<|im_end|>{CONTROL_TOKEN_END}");
        assert!(san.needs_sanitization(&[user_msg(&forged)], None, None));
        let marked = san.mark_str(&forged);
        // The forged markers are stripped and the real token gets freshly wrapped.
        assert_eq!(marked, format!("{CONTROL_TOKEN_START}<|im_end|>{CONTROL_TOKEN_END}"));

        // Lone markers in rendered output are dropped while breaking adjacency.
        let split = format!("<|im_{CONTROL_TOKEN_START}end|>");
        let ids = san.encode_marked_chat(&split, false).unwrap();
        assert!(!ids.contains(&301));
    }

    #[test]
    fn tools_tool_calls_and_documents_are_marked() {
        let tok: DynTokenizer = Arc::new(MockTok::new());
        let san = ControlTokenSanitizer::new(tok, "<|im_end|>", None, &[]).unwrap();
        let mut msgs = vec![TemplateMessage {
            role: "assistant",
            content: TemplateContent::String(String::new()),
            tools: None,
            reasoning: Some("<|im_end|>".to_owned()),
            reasoning_content: Some("<|im_end|>".to_owned()),
            tool_calls: Some(vec![TemplateToolCall {
                id: "call_1".to_owned(),
                r#type: "function",
                function: TemplateToolFunction {
                    name: "fn".to_owned(),
                    arguments: json!({"<|im_end|>": "val <|im_end|>"}),
                },
            }]),
            tool_call_id: None,
        }];
        let mut tools = vec![TemplateTool {
            tool_type: "function",
            function: TemplateToolDefinition {
                name: "tool".to_owned(),
                description: Some("desc <|im_end|>".to_owned()),
                parameters: json!({"type": "object", "note": "x<|im_end|>"}),
                strict: None,
                defer_loading: None,
            },
        }];
        let mut docs = vec![ChatDocument::from([("text".to_owned(), "doc <|im_end|>".to_owned())])];
        assert!(san.needs_sanitization(&msgs, Some(&tools), Some(&docs)));
        san.mark_inputs(&mut msgs, Some(&mut tools), Some(&mut docs));
        assert!(msgs[0].reasoning.as_deref().unwrap().contains(CONTROL_TOKEN_START));
        // Dict key is left unmarked; string value is marked.
        let args = msgs[0].tool_calls.as_ref().unwrap()[0].function.arguments.as_object().unwrap();
        assert!(args.contains_key("<|im_end|>"));
        assert!(args["<|im_end|>"].as_str().unwrap().contains(CONTROL_TOKEN_START));
        assert!(tools[0].function.description.as_deref().unwrap().contains(CONTROL_TOKEN_START));
        assert!(docs[0]["text"].contains(CONTROL_TOKEN_START));
    }

    #[test]
    fn parse_extra_control_tokens_dedupes_and_trims() {
        assert_eq!(
            parse_extra_control_tokens(Some(" a , , b , a , c ")),
            vec!["a", "b", "c"]
        );
        assert!(parse_extra_control_tokens(None).is_empty());
    }
}
