// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HTTP-level coverage for the Rust Anthropic Messages API (`/v1/messages` and
//! `/v1/messages/count_tokens`).

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use serial_test::serial;
use tower::Service as _;
use vllm_chat::{ChatRenderer, ChatRequest, ChatRole, ParserSelection};
use vllm_engine_core_client::protocol::output::{EngineCoreFinishReason, StopReason};

use super::*;

async fn messages_call(app: &axum::Router, body: Value) -> axum::response::Response {
    app.clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app")
}

async fn count_tokens_call(app: &axum::Router, body: Value) -> axum::response::Response {
    app.clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app")
}

fn parse_named_sse(text: &str) -> Vec<(String, Value)> {
    let mut events = Vec::new();
    let mut current_event = String::new();
    let mut current_data = String::new();
    for line in text.lines() {
        if let Some(ev) = line.strip_prefix("event: ") {
            current_event = ev.trim().to_string();
        } else if let Some(data) = line.strip_prefix("data: ") {
            current_data = data.trim().to_string();
        } else if line.is_empty() && !current_event.is_empty() {
            let payload: Value = serde_json::from_str(&current_data)
                .unwrap_or_else(|e| panic!("invalid JSON for {current_event}: {current_data}: {e}"));
            events.push((std::mem::take(&mut current_event), payload));
            current_data.clear();
        }
    }
    if !current_event.is_empty() {
        let payload: Value = serde_json::from_str(&current_data)
            .unwrap_or_else(|e| panic!("invalid JSON for {current_event}: {current_data}: {e}"));
        events.push((current_event, payload));
    }
    events
}

fn qwen4_fake_backend() -> FakeChatBackend {
    FakeChatBackend::new().with_parser_selections(
        ParserSelection::Explicit("qwen4".to_string()),
        ParserSelection::Explicit("qwen4".to_string()),
    )
}

#[derive(Clone)]
struct RejectInlineSystemRenderer;

impl ChatRenderer for RejectInlineSystemRenderer {
    fn render(&self, request: &ChatRequest) -> vllm_chat::Result<vllm_chat::RenderedPrompt> {
        for (idx, msg) in request.messages.iter().enumerate() {
            if idx > 0 && msg.role() == ChatRole::System {
                return Err(vllm_chat::Error::ChatTemplateRender {
                    message: "System message must be at the beginning.".to_string(),
                });
            }
        }
        FakeChatBackend::new().render(request)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_non_streaming_text_response() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::new()),
        vec![
            (bytes_to_token_ids(b"hello world"), None),
            (vec![b'!' as u32], Some(EngineCoreFinishReason::Stop)),
        ],
    )
    .await;

    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
    let json: Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(json["type"], "message");
    assert_eq!(json["role"], "assistant");
    assert_eq!(json["model"], "Qwen/Qwen1.5-0.5B-Chat");
    assert_eq!(json["stop_reason"], "end_turn");
    assert!(json["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(json["content"], json!([{"type": "text", "text": "hello world"}]));
    assert!(json["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert!(json["usage"]["output_tokens"].as_u64().unwrap() > 0);
    assert!(json["usage"].get("cache_read_input_tokens").is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_non_streaming_thinking_text_and_tool_use() {
    let raw = "<think>Need weather.</think>Checking.\n<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>";
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(qwen4_fake_backend()),
        vec![
            (token_ids(raw), None),
            (vec![b'!' as u32], Some(EngineCoreFinishReason::Stop)),
        ],
    )
    .await;

    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 128,
            "tools": [{
                "name": "get_weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}}
                }
            }],
            "messages": [{"role": "user", "content": "Weather in Paris?"}]
        }),
    )
    .await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
    let json: Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(json["stop_reason"], "tool_use");
    let content = json["content"].as_array().unwrap();
    assert_eq!(content.len(), 3);
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "Need weather.");
    assert!(!content[0]["signature"].as_str().unwrap().is_empty());
    assert_eq!(content[1], json!({"type": "text", "text": "Checking.\n"}));
    assert_eq!(content[2]["type"], "tool_use");
    assert_eq!(content[2]["name"], "get_weather");
    assert_eq!(content[2]["input"], json!({"city": "Paris"}));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_non_streaming_empty_completion_emits_empty_text_block() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::new()),
        vec![(vec![b'!' as u32], Some(EngineCoreFinishReason::Stop))],
    )
    .await;

    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
    let json: Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(json["content"], json!([{"type": "text", "text": ""}]));
    assert_eq!(json["stop_reason"], "end_turn");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_stop_reasons_max_tokens_and_stop_sequence() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::new()),
        vec![(bytes_to_token_ids(b"cut"), Some(EngineCoreFinishReason::Length))],
    )
    .await;
    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 3,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    engine_task.await.expect("mock engine task");
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["stop_reason"], "max_tokens");

    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-openai",
        move |request_id| {
            RequestBatchOutputs {
                outputs: vec![request_output_with_stop_reason(
                    request_id,
                    bytes_to_token_ids(b"done"),
                    Some(EngineCoreFinishReason::Stop),
                    Some(StopReason::Text("END".to_string())),
                )],
                ..Default::default()
            }
            .into()
        },
        |_| {},
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));
    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 16,
            "stop_sequences": ["END"],
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    engine_task.await.expect("mock engine task");
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["stop_reason"], "stop_sequence");
    assert_eq!(json["stop_sequence"], "END");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_usage_subtracts_cached_tokens_when_enabled() {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-openai",
        move |request_id| {
            let mut out = request_output(
                request_id,
                bytes_to_token_ids(b"ok"),
                Some(EngineCoreFinishReason::Stop),
            );
            out.prefill_stats = Some(Box::new(PrefillStats {
                num_cached_tokens: 4,
                ..Default::default()
            }));
            RequestBatchOutputs {
                outputs: vec![out],
                ..Default::default()
            }
            .into()
        },
        |_| {},
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let state = AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
        .with_api_server_options(ApiServerOptions {
            enable_prompt_tokens_details: true,
            ..ApiServerOptions::default()
        });
    let app = build_router(Arc::new(state));

    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello world"}]
        }),
    )
    .await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
    let json: Value = serde_json::from_slice(&body).unwrap();

    let expected_total = "user: hello world\nassistant:".len();
    assert_eq!(json["usage"]["cache_read_input_tokens"], 4);
    assert_eq!(json["usage"]["cache_creation_input_tokens"], 0);
    assert_eq!(
        json["usage"]["input_tokens"].as_u64().unwrap() as usize,
        expected_total - 4
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_streaming_sse_full_sequence() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(qwen4_fake_backend()),
        vec![
            (token_ids("<think>plan</think>"), None),
            (bytes_to_token_ids(b"Hi "), None),
            (
                token_ids("<tool_call>\n<function=get_weather>\n<parameter=city>SF</parameter>\n</function>\n</tool_call>"),
                None,
            ),
            (vec![b'!' as u32], Some(EngineCoreFinishReason::Stop)),
        ],
    )
    .await;

    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 128,
            "stream": true,
            "tools": [{
                "name": "get_weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "messages": [{"role": "user", "content": "weather"}]
        }),
    )
    .await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
    let events = parse_named_sse(std::str::from_utf8(&body).unwrap());
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();

    assert_eq!(names.first().copied(), Some("message_start"));
    assert_eq!(names.last().copied(), Some("message_stop"));
    assert_eq!(events[0].1["message"]["type"], "message");
    assert_eq!(events[0].1["message"]["role"], "assistant");
    assert!(events[0].1["message"].get("stop_reason").is_some());
    assert!(events[0].1["message"]["stop_reason"].is_null());
    assert!(events[0].1["message"].get("stop_sequence").is_some());
    assert!(events[0].1["message"]["stop_sequence"].is_null());

    assert!(events.iter().any(|(n, v)| n == "content_block_delta" && v["delta"]["type"] == "thinking_delta"));
    assert!(events.iter().any(|(n, v)| n == "content_block_delta" && v["delta"]["type"] == "signature_delta"));
    assert!(events.iter().any(|(n, v)| n == "content_block_delta" && v["delta"]["type"] == "text_delta" && v["delta"]["text"] == "Hi "));
    assert!(events.iter().any(|(n, v)| n == "content_block_start" && v["content_block"]["type"] == "tool_use" && v["content_block"]["name"] == "get_weather"));
    assert!(events.iter().any(|(n, v)| n == "content_block_delta" && v["delta"]["type"] == "input_json_delta"));

    let msg_delta = events.iter().find(|(n, _)| n == "message_delta").unwrap();
    assert_eq!(msg_delta.1["delta"]["stop_reason"], "tool_use");
    assert!(msg_delta.1["delta"].get("stop_sequence").is_some());
    assert!(msg_delta.1["usage"]["output_tokens"].as_u64().unwrap() > 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_streaming_error_emits_error_event() {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-openai",
        move |request_id| {
            let mut out = request_output(request_id, Vec::new(), Some(EngineCoreFinishReason::Error));
            out.error = Some(Box::new(RequestError {
                code: "INTERNAL".to_string(),
                message: "engine boom".to_string(),
                retryable: false,
            }));
            RequestBatchOutputs {
                outputs: vec![out],
                ..Default::default()
            }
            .into()
        },
        |_| {},
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));
    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
    let events = parse_named_sse(std::str::from_utf8(&body).unwrap());
    let err = events.iter().find(|(n, _)| n == "error").expect("error event");
    assert_eq!(err.1["type"], "error");
    assert_eq!(err.1["error"]["type"], "api_error");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_count_tokens_matches_rendered_prompt() {
    let (app, _engine_task) = test_app().await;
    let response = count_tokens_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "system": "Be brief.",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let json: Value = serde_json::from_slice(&body).unwrap();
    let expected = "system: Be brief.\nuser: hello\nassistant:".len();
    assert_eq!(json["input_tokens"], expected);
    assert_eq!(json["context_management"]["original_input_tokens"], expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_error_responses_use_anthropic_envelope() {
    let (app, _engine_task) = test_app().await;

    let cases = [
        (
            json!({"model": "missing", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
            StatusCode::NOT_FOUND,
            "not_found_error",
        ),
        (
            json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]}),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
        ),
        (
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "max_tokens": 1024,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
        ),
        (
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "max_tokens": 16,
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
                "messages": [{"role": "user", "content": "hi"}]
            }),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
        ),
        (
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "max_tokens": 16,
                "tool_choice": {"type": "tool"},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
        ),
    ];

    for (payload, expected_status, expected_type) in cases {
        let response = messages_call(&app, payload.clone()).await;
        assert_eq!(response.status(), expected_status, "{payload}");
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["type"], "error", "{payload}: {json}");
        assert_eq!(json["error"]["type"], expected_type, "{payload}: {json}");
        assert!(!json["error"]["message"].as_str().unwrap().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_strips_billing_header_and_handles_inline_system() {
    // Template that supports inline system messages keeps them in place.
    let (app, _engine_task) = test_app().await;
    let payload = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; hash=abc"},
            {"type": "text", "text": "Lead sys."}
        ],
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "system", "content": "x-anthropic-billing-header: skip"},
            {"role": "system", "content": "Inline note."},
            {"role": "user", "content": "second"}
        ]
    });
    let response = count_tokens_call(&app, payload.clone()).await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let json: Value = serde_json::from_slice(&body).unwrap();
    let expected_inline = "system: Lead sys.\nuser: first\nsystem: Inline note.\nuser: second\nassistant:".len();
    assert_eq!(json["input_tokens"], expected_inline);

    // Template that rejects non-leading system messages merges inline notes into leading system.
    let backend = Arc::new(FakeChatBackend::with_chat_renderer(Arc::new(
        RejectInlineSystemRenderer,
    )));
    let (app, _engine_task) = test_app_with_backend_and_stream_output_specs(backend, vec![]).await;
    let response = count_tokens_call(&app, payload).await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let json: Value = serde_json::from_slice(&body).unwrap();
    let expected_merged = "system: Lead sys.Inline note.\nuser: first\nuser: second\nassistant:".len();
    assert_eq!(json["input_tokens"], expected_merged);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_multi_turn_tool_result_refs_images_and_tool_changes() {
    let backend = Arc::new(
        FakeChatBackend::with_multimodal_model_info(qwen_multimodal_model_info())
            .with_parser_selections(
                ParserSelection::Explicit("qwen4".to_string()),
                ParserSelection::Explicit("qwen4".to_string()),
            ),
    );
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        backend,
        vec![
            (bytes_to_token_ids(b"done"), None),
            (vec![b'!' as u32], Some(EngineCoreFinishReason::Stop)),
        ],
    )
    .await;

    let response = messages_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_tokens": 64,
            "tools": [
                {"name": "tool_a", "input_schema": {"type": "object"}, "defer_loading": true},
                {"name": "tool_b", "input_schema": {"type": "object"}}
            ],
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "system", "content": [
                    {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "tool_a"}},
                    {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "tool_b"}},
                    {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"name": "tool_c", "input_schema": {"type": "object"}}}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                    {"type": "text", "text": "calling"},
                    {"type": "tool_use", "id": "tu_1", "name": "tool_a", "input": {"k": "v"}}
                ]},
                {"role": "user", "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": [
                            {"type": "text", "text": "result text"},
                            {"type": "tool_reference", "tool_name": "tool_a"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}}
                        ]
                    }
                ]}
            ]
        }),
    )
    .await;
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["content"], json!([{"type": "text", "text": "done"}]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_disabled_thinking_effort_explicit_overrides_probe() {
    use crate::AnthropicDisabledThinkingEffort;
    use crate::routes::anthropic::{AnthropicThinkingConfig, resolve_disabled_thinking_effort};

    for (mode, expected) in [
        (AnthropicDisabledThinkingEffort::None, "none"),
        (AnthropicDisabledThinkingEffort::Minimal, "minimal"),
        (AnthropicDisabledThinkingEffort::Low, "low"),
    ] {
        let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
            b"engine-anthropic-effort",
            default_stream_output_specs(),
            Arc::new(FakeChatBackend::new()),
        )
        .await;
        let state = Arc::new(
            AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                .with_api_server_options(ApiServerOptions {
                    anthropic_disabled_thinking_effort: mode,
                    ..ApiServerOptions::default()
                }),
        );
        let got =
            resolve_disabled_thinking_effort(&state, Some(&AnthropicThinkingConfig::Disabled)).await;
        assert_eq!(got, expected, "{mode:?}");
        // Probe cell must stay untouched when an explicit effort is configured.
        assert!(state.anthropic_disabled_thinking_effort_cell().get().is_none());
    }
}
