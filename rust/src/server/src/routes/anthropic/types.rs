// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Wire types for the Anthropic Messages API (`/v1/messages` and
//! `/v1/messages/count_tokens`), mirroring `vllm/entrypoints/anthropic/protocol.py`.

use std::collections::HashMap;

use axum::http::StatusCode;
use itertools::Either;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use crate::routes::openai::utils::types::{deserialize_request_top_k, deserialize_text_or_list};

// ============================================================================
// Errors
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicError {
    #[serde(rename = "type")]
    pub error_type: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicErrorResponse {
    #[serde(rename = "type")]
    pub response_type: &'static str,
    pub error: AnthropicError,
}

impl AnthropicErrorResponse {
    pub fn new(status: StatusCode, message: String) -> Self {
        Self {
            response_type: "error",
            error: AnthropicError {
                error_type: translate_error_type(status).to_string(),
                message,
            },
        }
    }
}

/// Translate an HTTP status code to Anthropic's `error.type` vocabulary.
///
/// Mirrors `translate_error_type` in `vllm/entrypoints/anthropic/protocol.py`.
pub(crate) fn translate_error_type(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        _ if status.is_server_error() => "api_error",
        _ => "invalid_request_error",
    }
}

// ============================================================================
// Request Types
// ============================================================================

pub(crate) const ALLOWED_CONTENT_BLOCK_TYPES: &[&str] = &[
    "text",
    "image",
    "tool_use",
    "tool_result",
    "tool_reference",
    "thinking",
    "redacted_thinking",
    "tool_addition",
    "tool_removal",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AnthropicRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<Value>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicToolChange {
    ToolReference { name: String },
    ToolDefinition { definition: AnthropicTool },
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicContentBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    pub text: Option<String>,
    pub source: Option<Map<String, Value>>,
    pub id: Option<String>,
    pub tool_use_id: Option<String>,
    pub name: Option<String>,
    pub input: Option<Value>,
    pub content: Option<AnthropicToolResultContent>,
    #[allow(dead_code)]
    pub is_error: Option<bool>,
    #[allow(dead_code)]
    pub tool_name: Option<String>,
    pub thinking: Option<String>,
    #[allow(dead_code)]
    pub signature: Option<String>,
    #[allow(dead_code)]
    pub data: Option<String>,
    pub tool: Option<AnthropicToolChange>,
}

#[derive(Debug, Clone)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

impl<'de> Deserialize<'de> for AnthropicSystem {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match deserialize_text_or_list(deserializer)? {
            Either::Left(text) => Self::Text(text),
            Either::Right(blocks) => Self::Blocks(blocks),
        })
    }
}

#[derive(Debug, Clone)]
pub enum AnthropicMessageContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

impl<'de> Deserialize<'de> for AnthropicMessageContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match deserialize_text_or_list(deserializer)? {
            Either::Left(text) => Self::Text(text),
            Either::Right(blocks) => Self::Blocks(blocks),
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: AnthropicRole,
    pub content: AnthropicMessageContent,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTool {
    #[serde(rename = "type")]
    pub tool_type: Option<String>,
    pub name: String,
    pub description: Option<String>,
    /// Kept optional so validation can reject Anthropic-defined tool types
    /// (which omit `input_schema`) with the exact Python error message first.
    pub input_schema: Option<Value>,
    pub strict: Option<bool>,
    pub defer_loading: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AnthropicToolChoiceType {
    Auto,
    Any,
    Tool,
    None,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicToolChoice {
    #[serde(rename = "type")]
    pub choice_type: AnthropicToolChoiceType,
    pub name: Option<String>,
    pub disable_parallel_tool_use: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AnthropicEffort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl AnthropicEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

fn default_json_schema() -> String {
    "json_schema".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicJsonOutputFormat {
    #[serde(rename = "type", default = "default_json_schema")]
    pub format_type: String,
    #[serde(rename = "schema", alias = "json_schema")]
    pub json_schema: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicOutputConfig {
    pub effort: Option<AnthropicEffort>,
    pub format: Option<AnthropicJsonOutputFormat>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicThinkingConfig {
    Enabled {
        budget_tokens: Option<u32>,
        #[allow(dead_code)]
        display: Option<String>,
    },
    Disabled,
    Adaptive {
        #[allow(dead_code)]
        display: Option<String>,
    },
    BetweenTools,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    pub max_tokens: i64,
    #[allow(dead_code)]
    pub metadata: Option<Value>,
    pub output_config: Option<AnthropicOutputConfig>,
    pub thinking: Option<AnthropicThinkingConfig>,
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: bool,
    pub system: Option<AnthropicSystem>,
    pub temperature: Option<f32>,
    pub tool_choice: Option<AnthropicToolChoice>,
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default, deserialize_with = "deserialize_request_top_k")]
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    // vLLM extensions
    pub cache_salt: Option<String>,
    pub watermarking: Option<bool>,
    #[serde(default)]
    pub min_tokens: u32,
    pub kv_transfer_params: Option<HashMap<String, Value>>,
    pub ec_transfer_params: Option<HashMap<String, Value>>,
    pub vllm_xargs: Option<HashMap<String, Value>>,
    pub chat_template_kwargs: Option<HashMap<String, Value>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicCountTokensRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    pub output_config: Option<AnthropicOutputConfig>,
    pub system: Option<AnthropicSystem>,
    pub thinking: Option<AnthropicThinkingConfig>,
    pub tool_choice: Option<AnthropicToolChoice>,
    pub tools: Option<Vec<AnthropicTool>>,
    pub chat_template_kwargs: Option<HashMap<String, Value>>,
}

// ============================================================================
// Response & Streaming Wire Types
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AnthropicUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<usize>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AnthropicStopReason {
    EndTurn,
    MaxTokens,
    StopSequence,
    ToolUse,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicOutputBlock {
    Thinking {
        thinking: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicMessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub response_type: &'static str,
    pub role: &'static str,
    pub content: Vec<AnthropicOutputBlock>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<AnthropicStopReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_transfer_params: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ec_transfer_params: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicContextManagement {
    pub original_input_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicCountTokensResponse {
    pub input_tokens: usize,
    pub context_management: AnthropicContextManagement,
}

/// Payload for SSE `message_start`: keeps `stop_reason: null` and
/// `stop_sequence: null` explicitly on the wire for strict Anthropic SDKs.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct AnthropicMessageStartPayload {
    pub id: String,
    #[serde(rename = "type")]
    pub response_type: &'static str,
    pub role: &'static str,
    pub content: Vec<AnthropicOutputBlock>,
    pub model: String,
    pub stop_reason: Option<AnthropicStopReason>,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum AnthropicContentDelta {
    ThinkingDelta { thinking: String },
    SignatureDelta { signature: String },
    TextDelta { text: String },
    InputJsonDelta { partial_json: String },
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct AnthropicMessageDeltaPayload {
    pub stop_reason: Option<AnthropicStopReason>,
    pub stop_sequence: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum AnthropicStreamEvent {
    MessageStart {
        message: AnthropicMessageStartPayload,
    },
    ContentBlockStart {
        index: usize,
        content_block: AnthropicOutputBlock,
    },
    ContentBlockDelta {
        index: usize,
        delta: AnthropicContentDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: AnthropicMessageDeltaPayload,
        usage: AnthropicUsage,
    },
    MessageStop,
    Error {
        error: AnthropicError,
    },
}

impl AnthropicStreamEvent {
    pub(crate) fn event_type(&self) -> &'static str {
        match self {
            Self::MessageStart { .. } => "message_start",
            Self::ContentBlockStart { .. } => "content_block_start",
            Self::ContentBlockDelta { .. } => "content_block_delta",
            Self::ContentBlockStop { .. } => "content_block_stop",
            Self::MessageDelta { .. } => "message_delta",
            Self::MessageStop => "message_stop",
            Self::Error { .. } => "error",
        }
    }
}
