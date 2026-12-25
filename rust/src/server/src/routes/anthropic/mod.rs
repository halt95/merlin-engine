// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Anthropic Messages API routes: `POST /v1/messages` and
//! `POST /v1/messages/count_tokens`.

mod convert;
mod stream;
mod types;

use std::num::NonZeroU32;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use tracing::info;
use tracing_futures::Instrument as _;
use uuid::Uuid;
use vllm_chat::{
    AssistantMessageExt as _, ChatEventStream, ChatMessage as VllmChatMessage, ChatOptions,
    ChatRequest, ChatTool, EffortValue, GenerationPromptMode, ResolvedToolContext, SamplingParams,
};
use vllm_text::Prompt;
use vllm_text::output::TextDecodeOptions;

use self::convert::{to_chat_request, to_count_tokens_chat_request};
use self::stream::{anthropic_sse_stream, build_anthropic_usage, to_anthropic_stop_reason};
use self::types::{
    AnthropicContextManagement, AnthropicCountTokensRequest, AnthropicCountTokensResponse,
    AnthropicErrorResponse, AnthropicMessagesRequest, AnthropicMessagesResponse,
    AnthropicOutputBlock,
};
#[cfg(test)]
pub(crate) use self::types::AnthropicThinkingConfig;
#[cfg(not(test))]
use self::types::AnthropicThinkingConfig;
use crate::error::{ApiError, chat_request_error, text_request_error};
use crate::routes::openai::utils::validate_max_output_tokens;
use crate::state::AppState;
use crate::utils::{resolve_request_context, sse_response};

/// Wrapper that formats [`ApiError`] in Anthropic's JSON error envelope.
pub struct AnthropicApiError(pub ApiError);

impl From<ApiError> for AnthropicApiError {
    fn from(error: ApiError) -> Self {
        Self(error)
    }
}

impl From<JsonRejection> for AnthropicApiError {
    fn from(error: JsonRejection) -> Self {
        Self(ApiError::from(error))
    }
}

impl IntoResponse for AnthropicApiError {
    fn into_response(self) -> Response {
        let status = self.0.status_code();
        let internal = self.0.to_error_response();
        let body = AnthropicErrorResponse::new(status, internal.error.message.clone());
        let mut response = (status, Json(body)).into_response();
        // Keep the internal ErrorResponse extension for `--log-error-stack`.
        response.extensions_mut().insert(internal);
        response
    }
}

fn probe_request(
    messages: Vec<VllmChatMessage>,
    tools: Vec<ChatTool>,
    reasoning_effort: Option<EffortValue>,
) -> ChatRequest {
    let tool_context =
        ResolvedToolContext::new(&messages, tools, None, true).unwrap_or_default();
    ChatRequest {
        request_id: "anthropic-probe".to_string(),
        messages,
        sampling_params: SamplingParams::default(),
        chat_options: ChatOptions {
            generation_prompt_mode: GenerationPromptMode::NoGenerationPrompt,
            chat_template: None,
            reasoning_effort,
            response_format: None,
            template_kwargs: Default::default(),
        },
        tool_context,
        decode_options: TextDecodeOptions::default(),
        intermediate: false,
        prompt_truncation: None,
        priority: 0,
        documents: None,
        cache_salt: None,
        add_special_tokens: false,
        data_parallel_rank: None,
        session_id: None,
        lora_request: None,
        return_prompt_text: false,
    }
}

fn render_probe_prompt(state: &AppState, request: &ChatRequest) -> Option<String> {
    let rendered = state.chat.request_processor().render(request).ok()?;
    match rendered.prompt {
        Prompt::Text(text) => Some(text),
        Prompt::TokenIds(ids) => state.chat.text().tokenizer().decode(&ids, false).ok(),
    }
}

/// Probe (once per server) whether the chat template supports non-leading
/// `system` messages in order. Returns `true` when inline system messages must
/// be merged into the leading system prompt.
async fn resolve_merge_inline_system(state: &Arc<AppState>) -> bool {
    if let Some(&cached) = state.anthropic_merge_inline_system_cell().get() {
        return cached;
    }
    let state_clone = Arc::clone(state);
    let merge = tokio::task::spawn_blocking(move || {
        let markers = ["SYSA", "USRA", "SYSB", "USRB"];
        let messages = vec![
            VllmChatMessage::system(markers[0]),
            VllmChatMessage::user(markers[1]),
            VllmChatMessage::system(markers[2]),
            VllmChatMessage::user(markers[3]),
        ];
        let dummy_tool = ChatTool {
            name: "probe_tool".to_string(),
            description: None,
            parameters: json!({"type": "object"}),
            strict: None,
            defer_loading: None,
        };
        for tools in [Vec::new(), vec![dummy_tool]] {
            let req = probe_request(messages.clone(), tools, None);
            let Some(rendered) = render_probe_prompt(&state_clone, &req) else {
                return true;
            };
            let mut prev = 0usize;
            for marker in markers {
                let Some(pos) = rendered[prev..].find(marker) else {
                    return true;
                };
                prev += pos + marker.len();
            }
        }
        false
    })
    .await
    .unwrap_or(true);
    let _ = state.anthropic_merge_inline_system_cell().set(merge);
    merge
}

/// Probe (once per server) whether `reasoning_effort="none"` actually disables
/// thinking; falls back to `"low"` when rejected or ignored.
pub(crate) async fn resolve_disabled_thinking_effort(
    state: &Arc<AppState>,
    thinking: Option<&AnthropicThinkingConfig>,
) -> &'static str {
    if !matches!(
        thinking,
        Some(AnthropicThinkingConfig::Disabled | AnthropicThinkingConfig::BetweenTools)
    ) {
        return "none";
    }
    if let Some(explicit) = state
        .api_server_options
        .anthropic_disabled_thinking_effort
        .explicit_effort()
    {
        return explicit;
    }
    if let Some(&cached) = state.anthropic_disabled_thinking_effort_cell().get() {
        return cached;
    }
    let state_clone = Arc::clone(state);
    let effort = tokio::task::spawn_blocking(move || {
        let render = |effort: &str| {
            let req = probe_request(
                vec![VllmChatMessage::user("Hi")],
                Vec::new(),
                Some(EffortValue::from(effort)),
            );
            render_probe_prompt(&state_clone, &req)
        };
        let Some(none_prompt) = render("none") else {
            return "low";
        };
        for candidate in ["low", "medium", "high", "xhigh", "max"] {
            if render(candidate).as_deref() == Some(none_prompt.as_str()) {
                return "low";
            }
        }
        "none"
    })
    .await
    .unwrap_or("none");
    let _ = state.anthropic_disabled_thinking_effort_cell().set(effort);
    effort
}

/// `POST /v1/messages` (non-streaming and SSE streaming).
pub async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<AnthropicMessagesRequest>, JsonRejection>,
) -> Result<Response, AnthropicApiError> {
    let Json(body) = body?;
    let stream = body.stream;
    let request_context = resolve_request_context(&headers, "msg_", None)?;
    let lora_resolution = state
        .resolve_model_with_default_mm_loras(Some(body.model.as_str()), body.media_modalities())
        .await;
    let response_model = lora_resolution.response_model();
    let merge_inline_system = resolve_merge_inline_system(&state).await;
    let disabled_thinking_effort =
        resolve_disabled_thinking_effort(&state, body.thinking.as_ref()).await;

    let chat_request = to_chat_request(
        &body,
        &lora_resolution,
        &request_context,
        merge_inline_system,
        disabled_thinking_effort,
    )?;
    validate_max_output_tokens(
        "max_tokens",
        chat_request.sampling_params.max_tokens,
        state.llm().info().max_model_len,
    )?;

    let request_id = request_context.request_id;
    let request_span = tracing::info_span!(
        "anthropic_messages",
        request_id = %request_id,
        engine_request_id = tracing::field::Empty,
    );
    let api_server_options = state.api_server_options;
    let mut chat_streams = state
        .chat
        .chat_n(chat_request, NonZeroU32::MIN)
        .instrument(request_span.clone())
        .await
        .map_err(|error| chat_request_error("failed to submit messages request", error))?;
    let chat_stream = chat_streams.pop().expect("chat_n(1) returns one stream");

    if stream {
        let sse_stream = anthropic_sse_stream(
            chat_stream,
            request_id,
            response_model,
            api_server_options.enable_prompt_tokens_details,
            api_server_options.enable_log_requests,
        )
        .instrument(request_span);
        Ok(sse_response(
            sse_stream,
            api_server_options.sse_keep_alive_interval,
        ))
    } else {
        let response = collect_messages_response(
            chat_stream,
            request_id,
            response_model,
            api_server_options.enable_prompt_tokens_details,
            api_server_options.enable_log_requests,
        )
        .instrument(request_span)
        .await?;
        Ok(Json(response).into_response())
    }
}

async fn collect_messages_response(
    stream: ChatEventStream,
    request_id: String,
    response_model: String,
    enable_prompt_tokens_details: bool,
    enable_log_requests: bool,
) -> Result<AnthropicMessagesResponse, ApiError> {
    let collected = stream
        .collect_message()
        .await
        .map_err(|error| chat_request_error("failed to collect messages response", error))?;

    let mut content = Vec::new();
    if let Some(reasoning) = collected.message.reasoning() {
        content.push(AnthropicOutputBlock::Thinking {
            thinking: reasoning,
            signature: Some(Uuid::new_v4().simple().to_string()),
        });
    }
    let text = collected.message.text();
    if !text.is_empty() {
        content.push(AnthropicOutputBlock::Text { text });
    }
    let mut tool_used = false;
    for call in collected.message.tool_calls() {
        tool_used = true;
        let input = match serde_json::from_str::<Value>(&call.arguments) {
            Ok(val @ Value::Object(_)) => val,
            _ => json!({}),
        };
        content.push(AnthropicOutputBlock::ToolUse {
            id: call.id.clone(),
            name: call.name.clone(),
            input,
        });
    }
    // Anthropic's canonical shape for an empty completion is a single empty text
    // block, not `[]`.
    if content.is_empty() {
        content.push(AnthropicOutputBlock::Text {
            text: String::new(),
        });
    }

    let (stop_reason, stop_sequence) =
        to_anthropic_stop_reason(&collected.finish_reason, tool_used, tool_used)?;
    let usage = build_anthropic_usage(collected.usage.engine, enable_prompt_tokens_details);

    if enable_log_requests {
        info!(
            model = %response_model,
            prompt_tokens = collected.usage.prompt_token_count,
            output_tokens = collected.usage.output_token_count,
            finish_reason = collected.finish_reason.as_str(),
            "anthropic messages finished"
        );
    }

    Ok(AnthropicMessagesResponse {
        id: request_id,
        response_type: "message",
        role: "assistant",
        content,
        model: response_model,
        stop_reason,
        stop_sequence,
        usage,
        kv_transfer_params: collected.kv_transfer_params,
        ec_transfer_params: collected.ec_transfer_params,
    })
}

/// `POST /v1/messages/count_tokens`.
pub async fn count_tokens(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<AnthropicCountTokensRequest>, JsonRejection>,
) -> Result<Json<AnthropicCountTokensResponse>, AnthropicApiError> {
    let Json(body) = body?;
    let request_context = resolve_request_context(&headers, "count_tokens-", None)?;
    let lora_resolution = state.resolve_model_with_loras(Some(body.model.as_str())).await;
    let merge_inline_system = resolve_merge_inline_system(&state).await;
    let disabled_thinking_effort =
        resolve_disabled_thinking_effort(&state, body.thinking.as_ref()).await;

    let chat_request = to_count_tokens_chat_request(
        &body,
        &lora_resolution,
        &request_context,
        merge_inline_system,
        disabled_thinking_effort,
    )?;
    let text_request = state
        .chat
        .request_processor()
        .prepare_for_tokenization(chat_request)
        .await
        .map_err(|error| chat_request_error("count_tokens failed", error))?;
    let tokens = state
        .chat
        .text()
        .request_processor()
        .tokenize(text_request)
        .map_err(|error| text_request_error("count_tokens failed", error))?;
    let input_tokens = tokens.len();
    Ok(Json(AnthropicCountTokensResponse {
        input_tokens,
        context_management: AnthropicContextManagement {
            original_input_tokens: input_tokens,
        },
    }))
}
