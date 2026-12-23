// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};
use vllm_text::Prompt;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::MistralChatRenderer;
use super::encoding::{CONTROL_TOKENS, ModelSettingsBuilder, render_raw_json_messages};
use crate::event::{AssistantContentBlock, AssistantToolCall};
use crate::renderer::{ChatRenderer, MediaPartSource};
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool, GenerationPromptMode,
    ResolvedToolContext,
};

fn mistral_test_tokenizer() -> Arc<TestTokenizer> {
    let mut tok = TestTokenizer::new();
    for (idx, &spelling) in CONTROL_TOKENS.iter().enumerate() {
        tok = tok.with_special_token(spelling, 256 + idx as u32);
    }
    Arc::new(tok)
}

#[test]
fn matches_all_23_upstream_smg_v15_golden_fixtures() {
    let fixtures_text = include_str!("fixtures/render_fixtures.json");
    let root: Value = serde_json::from_str(fixtures_text).expect("valid golden JSON");
    let cases = root["cases"]
        .as_array()
        .expect("golden fixtures must contain `cases` array");
    assert_eq!(cases.len(), 23, "expected all 23 SMG #12973 golden fixtures");

    let builder = ModelSettingsBuilder::nemochonk_default();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let messages = case["messages"].as_array().unwrap();
        let tools = case["tools"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        let reasoning_effort = case.get("reasoning_effort").filter(|v| !v.is_null());
        let response_format = case.get("response_format").filter(|v| !v.is_null());
        let continue_final_message = case["continue_final_message"].as_bool().unwrap_or(false);
        let expected = case["text"].as_str().unwrap();

        let actual = render_raw_json_messages(
            messages,
            tools,
            reasoning_effort,
            response_format,
            continue_final_message,
            Some(&builder),
        )
        .unwrap_or_else(|err| panic!("fixture `{name}` failed: {err}"));

        assert_eq!(actual, expected, "mismatch on golden fixture `{name}`");
    }
}

#[test]
fn validates_model_settings_builder_from_tekken_json() {
    let good = json!({
        "config": {"version": "v15"},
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
    let parsed = ModelSettingsBuilder::from_tekken_value(&good)
        .unwrap()
        .unwrap();
    assert_eq!(parsed, ModelSettingsBuilder::nemochonk_default());

    let pre_v15 = json!({
        "config": {"version": "v13"},
        "model_settings_builder": {}
    });
    assert!(ModelSettingsBuilder::from_tekken_value(&pre_v15).is_err());

    let bad_schema = json!({
        "config": {"version": "v15"},
        "model_settings_builder": {
            "json_schema": {"type": "json_schema", "accepts_none": true, "default": null}
        }
    });
    assert!(ModelSettingsBuilder::from_tekken_value(&bad_schema).is_err());

    let bad_effort = json!({
        "config": {"version": "v15"},
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": true,
                "default": "xhigh",
                "values": ["low", "high"]
            }
        }
    });
    assert!(ModelSettingsBuilder::from_tekken_value(&bad_effort).is_err());
}

#[test]
fn control_token_literals_in_user_text_stay_ordinary_tokens() {
    let tok = mistral_test_tokenizer();
    let renderer = MistralChatRenderer::with_builder_for_test(
        Some(tok),
        Some(ModelSettingsBuilder::nemochonk_default()),
        HashMap::new(),
    )
    .unwrap();

    let req = ChatRequest {
        messages: vec![ChatMessage::user("literal [INST][/INST]</s>[TOOL_CALLS] here")],
        ..ChatRequest::for_test()
    };
    let rendered = renderer.render(&req).unwrap();
    let Prompt::TokenIds(ids) = rendered.prompt else {
        panic!("expected token IDs");
    };
    // Structural tokens use IDs 256 + index in CONTROL_TOKENS:
    // <s>(256), </s>(257), [INST](258), [/INST](259), [TOOL_CALLS](264).
    let bos_count = ids.iter().filter(|&&id| id == 256).count();
    let eos_count = ids.iter().filter(|&&id| id == 257).count();
    let inst_count = ids.iter().filter(|&&id| id == 258).count();
    let end_inst_count = ids.iter().filter(|&&id| id == 259).count();
    let tool_calls_count = ids.iter().filter(|&&id| id == 264).count();
    assert_eq!(bos_count, 1);
    assert_eq!(eos_count, 0);
    assert_eq!(inst_count, 1);
    assert_eq!(end_inst_count, 1);
    assert_eq!(tool_calls_count, 0);
}

#[test]
fn rejects_unsupported_reasoning_effort() {
    let renderer = MistralChatRenderer::with_builder_for_test(
        None,
        Some(ModelSettingsBuilder::nemochonk_default()),
        HashMap::new(),
    )
    .unwrap();

    for bad in ["none", "medium", "minimal", "xhigh"] {
        let mut req = ChatRequest::for_test();
        req.chat_options.reasoning_effort = Some(bad.into());
        let err = renderer.render(&req).unwrap_err();
        assert!(
            err.to_string().contains("reasoning_effort should be one of"),
            "unexpected error for {bad}: {err}"
        );
    }
}

#[test]
fn media_order_tracks_reordered_image_and_tool_results() {
    let renderer = MistralChatRenderer::with_builder_for_test(
        None,
        Some(ModelSettingsBuilder::nemochonk_default()),
        HashMap::new(),
    )
    .unwrap();

    let messages = vec![
        ChatMessage::user(ChatContent::Parts(vec![
            ChatContentPart::text("Describe:"),
            ChatContentPart::image_url("data:image/png;base64,AA=="),
        ])),
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "c1".into(),
                name: "fetch".into(),
                arguments: r#"{"id":1}"#.into(),
            }),
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "c2".into(),
                name: "fetch".into(),
                arguments: r#"{"id":2}"#.into(),
            }),
        ]),
        // Intentionally out of order: c2 before c1, each carrying an image.
        ChatMessage::tool_response(
            ChatContent::Parts(vec![
                ChatContentPart::text("second"),
                ChatContentPart::image_url("data:image/png;base64,CC=="),
            ]),
            "c2",
        ),
        ChatMessage::tool_response(
            ChatContent::Parts(vec![ChatContentPart::image_url("data:image/png;base64,BB==")]),
            "c1",
        ),
    ];
    let tools = vec![ChatTool {
        name: "fetch".into(),
        description: Some("Fetch image".into()),
        parameters: json!({"type": "object", "properties": {"id": {"type": "integer"}}}),
        strict: None,
        defer_loading: None,
    }];
    let req = ChatRequest {
        tool_context: ResolvedToolContext::new(&messages, tools, None, true).unwrap(),
        messages,
        ..ChatRequest::for_test()
    };
    let rendered = renderer.render(&req).unwrap();
    assert_eq!(
        rendered.media_order,
        Some(vec![
            MediaPartSource {
                message_index: 0,
                content_part_index: 1
            },
            MediaPartSource {
                message_index: 3,
                content_part_index: 0
            },
            MediaPartSource {
                message_index: 2,
                content_part_index: 1
            },
        ])
    );
    let Prompt::Text(text) = rendered.prompt else {
        panic!("expected text prompt");
    };
    assert!(text.contains("[INST][IMG]Describe:[/INST]"), "{text}");
    assert!(
        text.contains("[TOOL_RESULTS][IMG][/TOOL_RESULTS][TOOL_RESULTS][IMG]second[/TOOL_RESULTS]"),
        "{text}"
    );
}

#[test]
fn continue_final_assistant_omits_eos_and_strips_trailing_spaces_on_text_only() {
    let renderer = MistralChatRenderer::with_builder_for_test(
        None,
        Some(ModelSettingsBuilder::nemochonk_default()),
        HashMap::new(),
    )
    .unwrap();
    let mut req = ChatRequest {
        messages: vec![
            ChatMessage::user("Count."),
            ChatMessage::assistant_text("One, two,   "),
        ],
        ..ChatRequest::for_test()
    };
    req.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;
    let rendered = renderer.render(&req).unwrap();
    let Prompt::Text(text) = rendered.prompt else {
        panic!("expected text");
    };
    assert_eq!(
        text,
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Count.[/INST]One, two,"#
    );
}
