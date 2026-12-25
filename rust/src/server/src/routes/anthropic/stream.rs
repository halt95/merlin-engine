// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Usage, stop-reason, and SSE streaming conversion for `/v1/messages`,
//! mirroring `vllm/entrypoints/anthropic/serving.py`.

use std::convert::Infallible;

use asynk_strim_attr::{TryYielder, try_stream};
use axum::response::sse::Event;
use futures::StreamExt as _;
use serde_json::{Value, json};
use tracing::info;
use uuid::Uuid;
use vllm_chat::{AssistantBlockKind, ChatEvent, ChatEventStreamTrait, FinishReason};
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_llm::{PromptCacheUsage, TokenUsage};

use super::types::{
    AnthropicContentDelta, AnthropicError, AnthropicMessageDeltaPayload,
    AnthropicMessageStartPayload, AnthropicOutputBlock, AnthropicStopReason, AnthropicStreamEvent,
    AnthropicUsage, translate_error_type,
};
use crate::error::{ApiError, chat_request_error, engine_error};
use crate::utils::EventExt as _;

/// Build [`AnthropicUsage`] from engine [`TokenUsage`].
///
/// Anthropic defines `total_input == input_tokens + cache_read + cache_creation`,
/// whereas vLLM's `prompt_token_count` is the total.
pub(super) fn build_anthropic_usage(
    usage: TokenUsage,
    enable_prompt_tokens_details: bool,
) -> AnthropicUsage {
    let TokenUsage {
        prompt_token_count,
        output_token_count,
        prompt_cache_usage:
            PromptCacheUsage {
                cached_token_count,
                cache_creation_token_count,
            },
    } = usage;
    if enable_prompt_tokens_details {
        let input_tokens = prompt_token_count
            .saturating_sub(cached_token_count)
            .saturating_sub(cache_creation_token_count);
        AnthropicUsage {
            input_tokens,
            output_tokens: output_token_count,
            cache_creation_input_tokens: Some(cache_creation_token_count),
            cache_read_input_tokens: Some(cached_token_count),
        }
    } else {
        AnthropicUsage {
            input_tokens: prompt_token_count,
            output_tokens: output_token_count,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
        }
    }
}

/// Map `FinishReason` to Anthropic `(stop_reason, stop_sequence)`.
pub(super) fn to_anthropic_stop_reason(
    finish_reason: &FinishReason,
    tool_used: bool,
    tool_complete: bool,
) -> Result<(Option<AnthropicStopReason>, Option<String>), ApiError> {
    match finish_reason {
        FinishReason::Length => Ok((Some(AnthropicStopReason::MaxTokens), None)),
        FinishReason::Stop(stop) => {
            if tool_complete {
                Ok((Some(AnthropicStopReason::ToolUse), None))
            } else if let Some(StopReason::Text(text)) = stop {
                Ok((Some(AnthropicStopReason::StopSequence), Some(text.clone())))
            } else if tool_used {
                Ok((Some(AnthropicStopReason::ToolUse), None))
            } else {
                Ok((Some(AnthropicStopReason::EndTurn), None))
            }
        }
        FinishReason::Abort | FinishReason::Repetition(_) => Ok((None, None)),
        FinishReason::Error(error) => Err(engine_error(error.as_deref())),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlockKind {
    Thinking,
    Text,
    ToolUse,
}

#[derive(Debug, Default)]
struct ActiveBlockState {
    next_index: usize,
    kind: Option<ActiveBlockKind>,
    index: Option<usize>,
    signature: Option<String>,
    signature_emitted: bool,
    pending_text: String,
}

impl ActiveBlockState {
    fn reset(&mut self) {
        self.kind = None;
        self.index = None;
        self.signature = None;
        self.signature_emitted = false;
    }

    fn start_thinking(&mut self) -> (usize, AnthropicOutputBlock) {
        let index = self.next_index;
        self.kind = Some(ActiveBlockKind::Thinking);
        self.index = Some(index);
        self.signature = Some(Uuid::new_v4().simple().to_string());
        self.signature_emitted = false;
        (
            index,
            AnthropicOutputBlock::Thinking {
                thinking: String::new(),
                signature: None,
            },
        )
    }

    fn start_text(&mut self) -> (usize, AnthropicOutputBlock) {
        let index = self.next_index;
        self.kind = Some(ActiveBlockKind::Text);
        self.index = Some(index);
        self.signature = None;
        self.signature_emitted = true;
        (
            index,
            AnthropicOutputBlock::Text {
                text: String::new(),
            },
        )
    }

    fn start_tool_use(&mut self, id: String, name: String) -> (usize, AnthropicOutputBlock) {
        let index = self.next_index;
        self.kind = Some(ActiveBlockKind::ToolUse);
        self.index = Some(index);
        self.signature = None;
        self.signature_emitted = true;
        (
            index,
            AnthropicOutputBlock::ToolUse {
                id,
                name,
                input: json!({}),
            },
        )
    }

    fn stop_active(&mut self) -> Vec<AnthropicStreamEvent> {
        let mut events = Vec::new();
        let Some(kind) = self.kind else {
            return events;
        };
        let index = self.index.unwrap_or(self.next_index);
        if kind == ActiveBlockKind::Thinking
            && !self.signature_emitted
            && let Some(signature) = self.signature.take()
        {
            events.push(AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicContentDelta::SignatureDelta { signature },
            });
            self.signature_emitted = true;
        }
        events.push(AnthropicStreamEvent::ContentBlockStop { index });
        self.reset();
        self.next_index += 1;
        events
    }

    fn stop_and_flush(&mut self) -> Vec<AnthropicStreamEvent> {
        let mut events = self.stop_active();
        if !self.pending_text.is_empty() {
            let text = std::mem::take(&mut self.pending_text);
            let (index, content_block) = self.start_text();
            events.push(AnthropicStreamEvent::ContentBlockStart {
                index,
                content_block,
            });
            events.push(AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicContentDelta::TextDelta { text },
            });
            events.extend(self.stop_active());
        }
        events
    }
}

fn sse_event(ev: &AnthropicStreamEvent) -> Event {
    Event::default().event(ev.event_type()).json(ev)
}

fn api_error_event(error: &ApiError) -> AnthropicStreamEvent {
    let detail = error.to_error_response().error;
    AnthropicStreamEvent::Error {
        error: AnthropicError {
            error_type: translate_error_type(error.status_code()).to_string(),
            message: detail.message,
        },
    }
}

#[try_stream]
pub(super) async fn anthropic_sse_stream(
    mut stream: impl ChatEventStreamTrait + Unpin,
    request_id: String,
    response_model: String,
    enable_prompt_tokens_details: bool,
    enable_log_requests: bool,
    mut y: TryYielder<Event, Infallible>,
) -> Result<(), Infallible> {
    let mut state = ActiveBlockState::default();
    let mut message_started = false;
    let mut tool_used = false;
    let mut last_tool_args = String::new();

    while let Some(next) = stream.next().await {
        match next {
            Ok(ChatEvent::Start {
                prompt_token_ids, ..
            }) => {
                message_started = true;
                let ev = AnthropicStreamEvent::MessageStart {
                    message: AnthropicMessageStartPayload {
                        id: request_id.clone(),
                        response_type: "message",
                        role: "assistant",
                        content: Vec::new(),
                        model: response_model.clone(),
                        stop_reason: None,
                        stop_sequence: None,
                        usage: AnthropicUsage {
                            input_tokens: prompt_token_ids.len(),
                            output_tokens: 0,
                            cache_creation_input_tokens: None,
                            cache_read_input_tokens: None,
                        },
                    },
                };
                y.yield_ok(sse_event(&ev)).await;
            }
            Ok(ChatEvent::BlockDelta { kind, delta, .. }) => {
                if delta.is_empty() {
                    continue;
                }
                match kind {
                    AssistantBlockKind::Reasoning => {
                        if state.kind != Some(ActiveBlockKind::Thinking) {
                            for ev in state.stop_and_flush() {
                                y.yield_ok(sse_event(&ev)).await;
                            }
                            let (index, content_block) = state.start_thinking();
                            y.yield_ok(sse_event(&AnthropicStreamEvent::ContentBlockStart {
                                index,
                                content_block,
                            }))
                            .await;
                        }
                        let index = state.index.unwrap_or(state.next_index);
                        y.yield_ok(sse_event(&AnthropicStreamEvent::ContentBlockDelta {
                            index,
                            delta: AnthropicContentDelta::ThinkingDelta { thinking: delta },
                        }))
                        .await;
                    }
                    AssistantBlockKind::Text => {
                        if state.kind == Some(ActiveBlockKind::ToolUse) {
                            state.pending_text.push_str(&delta);
                        } else {
                            if state.kind != Some(ActiveBlockKind::Text) {
                                for ev in state.stop_and_flush() {
                                    y.yield_ok(sse_event(&ev)).await;
                                }
                                let (index, content_block) = state.start_text();
                                y.yield_ok(sse_event(&AnthropicStreamEvent::ContentBlockStart {
                                    index,
                                    content_block,
                                }))
                                .await;
                            }
                            let index = state.index.unwrap_or(state.next_index);
                            y.yield_ok(sse_event(&AnthropicStreamEvent::ContentBlockDelta {
                                index,
                                delta: AnthropicContentDelta::TextDelta { text: delta },
                            }))
                            .await;
                        }
                    }
                    AssistantBlockKind::ToolCall => {}
                }
            }
            Ok(ChatEvent::ToolCallStart { id, name, .. }) => {
                for ev in state.stop_and_flush() {
                    y.yield_ok(sse_event(&ev)).await;
                }
                tool_used = true;
                last_tool_args.clear();
                let (index, content_block) = state.start_tool_use(id, name);
                y.yield_ok(sse_event(&AnthropicStreamEvent::ContentBlockStart {
                    index,
                    content_block,
                }))
                .await;
            }
            Ok(ChatEvent::ToolCallArgumentsDelta { delta, .. }) => {
                if delta.is_empty() {
                    continue;
                }
                last_tool_args.push_str(&delta);
                let index = state.index.unwrap_or(state.next_index);
                y.yield_ok(sse_event(&AnthropicStreamEvent::ContentBlockDelta {
                    index,
                    delta: AnthropicContentDelta::InputJsonDelta {
                        partial_json: delta,
                    },
                }))
                .await;
            }
            Ok(ChatEvent::Done {
                usage,
                finish_reason,
                ..
            }) => {
                if let FinishReason::Error(err) = &finish_reason {
                    for ev in state.stop_active() {
                        y.yield_ok(sse_event(&ev)).await;
                    }
                    let api_err = engine_error(err.as_deref());
                    y.yield_ok(sse_event(&api_error_event(&api_err))).await;
                    return Ok(());
                }

                if enable_log_requests {
                    info!(
                        stream = true,
                        model = %response_model,
                        prompt_tokens = usage.prompt_token_count,
                        output_tokens = usage.output_token_count,
                        finish_reason = finish_reason.as_str(),
                        "anthropic messages finished"
                    );
                }

                if !message_started {
                    let ev = AnthropicStreamEvent::MessageStart {
                        message: AnthropicMessageStartPayload {
                            id: request_id.clone(),
                            response_type: "message",
                            role: "assistant",
                            content: Vec::new(),
                            model: response_model.clone(),
                            stop_reason: None,
                            stop_sequence: None,
                            usage: AnthropicUsage {
                                input_tokens: usage.prompt_token_count,
                                output_tokens: 0,
                                cache_creation_input_tokens: None,
                                cache_read_input_tokens: None,
                            },
                        },
                    };
                    y.yield_ok(sse_event(&ev)).await;
                }

                for ev in state.stop_and_flush() {
                    y.yield_ok(sse_event(&ev)).await;
                }

                let tool_complete =
                    tool_used && serde_json::from_str::<Value>(&last_tool_args).is_ok();
                let (stop_reason, stop_sequence) =
                    to_anthropic_stop_reason(&finish_reason, tool_used, tool_complete)
                        .unwrap_or((None, None));
                let delta_ev = AnthropicStreamEvent::MessageDelta {
                    delta: AnthropicMessageDeltaPayload {
                        stop_reason,
                        stop_sequence,
                    },
                    usage: build_anthropic_usage(usage.engine, enable_prompt_tokens_details),
                };
                y.yield_ok(sse_event(&delta_ev)).await;
                y.yield_ok(sse_event(&AnthropicStreamEvent::MessageStop)).await;
                return Ok(());
            }
            Ok(
                ChatEvent::BlockStart { .. }
                | ChatEvent::BlockEnd { .. }
                | ChatEvent::ToolCallEnd { .. }
                | ChatEvent::LogprobsDelta { .. },
            ) => {}
            Err(error) => {
                for ev in state.stop_active() {
                    y.yield_ok(sse_event(&ev)).await;
                }
                let api_err = chat_request_error("anthropic messages stream failed", error);
                y.yield_ok(sse_event(&api_error_event(&api_err))).await;
                return Ok(());
            }
        }
    }

    for ev in state.stop_and_flush() {
        y.yield_ok(sse_event(&ev)).await;
    }
    y.yield_ok(sse_event(&AnthropicStreamEvent::MessageStop)).await;
    Ok(())
}
