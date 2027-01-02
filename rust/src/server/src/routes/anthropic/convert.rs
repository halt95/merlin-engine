// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Request conversion from Anthropic Messages API payloads into `vllm-chat`'s
//! [`ChatRequest`], mirroring `vllm/entrypoints/anthropic/serving.py`.

use std::collections::HashMap;

use indexmap::IndexMap;
use serde_json::{Map, Value, json};
use uuid::Uuid;
use vllm_chat::{
    AssistantContentBlock, AssistantToolCall, ChatContent, ChatContentPart,
    ChatMessage as VllmChatMessage, ChatOptions, ChatRequest, ChatTool, ChatToolChoice,
    EffortValue, GenerationPromptMode, ResolvedToolContext, SamplingParams,
};
use vllm_engine_core_client::protocol::multimodal::MmModality;
use vllm_text::output::TextDecodeOptions;

use super::types::{
    ALLOWED_CONTENT_BLOCK_TYPES, AnthropicContentBlock, AnthropicCountTokensRequest,
    AnthropicMessage, AnthropicMessageContent, AnthropicMessagesRequest, AnthropicOutputConfig,
    AnthropicRole, AnthropicSystem, AnthropicThinkingConfig, AnthropicTool, AnthropicToolChange,
    AnthropicToolChoice, AnthropicToolChoiceType, AnthropicToolResultContent,
};
use crate::error::{ApiError, bail_invalid_request, chat_request_error};
use crate::lora::LoraModelResolution;
use crate::routes::openai::utils::structured_outputs::{
    JsonSchemaFormat, ResponseFormat, convert_from_response_format,
};
use crate::utils::{
    ResolvedRequestContext, merge_ec_transfer_params, merge_kv_transfer_params, resolve_session_id,
};

const BILLING_HEADER_PREFIX: &str = "x-anthropic-billing-header";
const MIN_THINKING_BUDGET_TOKENS: u32 = 1024;

pub(super) struct AnthropicCommon<'a> {
    pub model: &'a str,
    pub messages: &'a [AnthropicMessage],
    pub system: Option<&'a AnthropicSystem>,
    pub output_config: Option<&'a AnthropicOutputConfig>,
    pub thinking: Option<&'a AnthropicThinkingConfig>,
    pub tool_choice: Option<&'a AnthropicToolChoice>,
    pub tools: Option<&'a [AnthropicTool]>,
    pub chat_template_kwargs: Option<&'a HashMap<String, Value>>,
}

impl AnthropicMessagesRequest {
    pub(super) fn common(&self) -> AnthropicCommon<'_> {
        AnthropicCommon {
            model: &self.model,
            messages: &self.messages,
            system: self.system.as_ref(),
            output_config: self.output_config.as_ref(),
            thinking: self.thinking.as_ref(),
            tool_choice: self.tool_choice.as_ref(),
            tools: self.tools.as_deref(),
            chat_template_kwargs: self.chat_template_kwargs.as_ref(),
        }
    }

    pub(super) fn media_modalities(&self) -> Vec<MmModality> {
        collect_media_modalities(&self.messages)
    }
}

impl AnthropicCountTokensRequest {
    pub(super) fn common(&self) -> AnthropicCommon<'_> {
        AnthropicCommon {
            model: &self.model,
            messages: &self.messages,
            system: self.system.as_ref(),
            output_config: self.output_config.as_ref(),
            thinking: self.thinking.as_ref(),
            tool_choice: self.tool_choice.as_ref(),
            tools: self.tools.as_deref(),
            chat_template_kwargs: self.chat_template_kwargs.as_ref(),
        }
    }
}

fn collect_media_modalities(messages: &[AnthropicMessage]) -> Vec<MmModality> {
    let has_image = messages.iter().any(|msg| match &msg.content {
        AnthropicMessageContent::Text(_) => false,
        AnthropicMessageContent::Blocks(blocks) => blocks.iter().any(|block| {
            block.block_type == "image"
                || (block.block_type == "tool_result"
                    && matches!(
                        &block.content,
                        Some(AnthropicToolResultContent::Blocks(items))
                            if items.iter().any(|item| item.get("type").and_then(Value::as_str) == Some("image"))
                    ))
        }),
    });
    if has_image {
        vec![MmModality::Image]
    } else {
        Vec::new()
    }
}

pub(super) fn validate_common(common: &AnthropicCommon<'_>) -> Result<(), ApiError> {
    if common.model.is_empty() {
        bail_invalid_request!(param = "model", "Model is required");
    }
    if let Some(AnthropicSystem::Blocks(blocks)) = common.system {
        for block in blocks {
            validate_block(block, true)?;
        }
    }
    for msg in common.messages {
        if let AnthropicMessageContent::Blocks(blocks) = &msg.content {
            for block in blocks {
                validate_block(block, msg.role != AnthropicRole::System)?;
            }
        }
    }
    if let Some(tools) = common.tools {
        for tool in tools {
            validate_tool(tool)?;
        }
    }
    if let Some(tc) = common.tool_choice
        && tc.choice_type == AnthropicToolChoiceType::Tool
        && tc.name.as_deref().is_none_or(str::is_empty)
    {
        bail_invalid_request!(
            param = "tool_choice.name",
            "tool_choice.name is required when type is 'tool'"
        );
    }
    if let Some(AnthropicThinkingConfig::Enabled {
        budget_tokens: Some(budget),
        ..
    }) = common.thinking
        && *budget < MIN_THINKING_BUDGET_TOKENS
    {
        bail_invalid_request!(
            param = "thinking.budget_tokens",
            "thinking.budget_tokens must be >= {MIN_THINKING_BUDGET_TOKENS}"
        );
    }
    Ok(())
}

fn validate_block(block: &AnthropicContentBlock, reject_tool_changes: bool) -> Result<(), ApiError> {
    if !ALLOWED_CONTENT_BLOCK_TYPES.contains(&block.block_type.as_str()) {
        bail_invalid_request!(
            param = "messages",
            "Unsupported content block type {:?}",
            block.block_type
        );
    }
    if block.block_type == "tool_addition" || block.block_type == "tool_removal" {
        if reject_tool_changes {
            bail_invalid_request!(
                param = "messages",
                "{} blocks are only allowed in messages with role \"system\"",
                block.block_type
            );
        }
        let Some(tool_change) = &block.tool else {
            bail_invalid_request!(
                param = "messages",
                "tool is required for {} blocks",
                block.block_type
            );
        };
        if block.block_type == "tool_removal"
            && !matches!(tool_change, AnthropicToolChange::ToolReference { .. })
        {
            bail_invalid_request!(
                param = "messages",
                "tool_removal only accepts a tool_reference"
            );
        }
        if let AnthropicToolChange::ToolDefinition { definition } = tool_change {
            validate_tool(definition)?;
        }
    }
    Ok(())
}

fn validate_tool(tool: &AnthropicTool) -> Result<(), ApiError> {
    if let Some(tool_type) = tool.tool_type.as_deref()
        && tool_type != "custom"
    {
        bail_invalid_request!(
            param = "tools",
            "tool type {tool_type:?} is not supported; only custom tools with an input_schema are supported"
        );
    }
    match &tool.input_schema {
        Some(Value::Object(_)) => Ok(()),
        _ => bail_invalid_request!(param = "tools", "input_schema must be a dictionary"),
    }
}

pub(super) fn validate_messages_request(req: &AnthropicMessagesRequest) -> Result<(), ApiError> {
    validate_common(&req.common())?;
    if req.max_tokens == 0 {
        bail_invalid_request!(
            param = "max_tokens",
            "max_tokens=0 (prompt-cache pre-warming) is not supported: \
             vLLM samples at least one token per request, so use \
             max_tokens=1 to warm the cache"
        );
    }
    if req.max_tokens < 0 {
        bail_invalid_request!(param = "max_tokens", "max_tokens must be positive");
    }
    let is_remote_decode = req
        .kv_transfer_params
        .as_ref()
        .and_then(|p| p.get("do_remote_decode"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !is_remote_decode
        && let Some(AnthropicThinkingConfig::Enabled {
            budget_tokens: Some(budget),
            ..
        }) = &req.thinking
        && i64::from(*budget) >= req.max_tokens
    {
        bail_invalid_request!(
            param = "thinking.budget_tokens",
            "thinking.budget_tokens must be less than max_tokens"
        );
    }
    Ok(())
}

fn convert_image_source_to_url(source: &Map<String, Value>) -> String {
    if source.get("type").and_then(Value::as_str) == Some("url") {
        return source.get("url").and_then(Value::as_str).unwrap_or_default().to_string();
    }
    let media_type = source.get("media_type").and_then(Value::as_str).unwrap_or("image/jpeg");
    let data = source.get("data").and_then(Value::as_str).unwrap_or_default();
    format!("data:{media_type};base64,{data}")
}

fn extract_system_text(content: &AnthropicMessageContent) -> Option<String> {
    match content {
        AnthropicMessageContent::Text(text) => {
            (!text.starts_with(BILLING_HEADER_PREFIX)).then(|| text.clone())
        }
        AnthropicMessageContent::Blocks(blocks) => {
            let mut out = String::new();
            for block in blocks {
                if block.block_type == "text"
                    && let Some(text) = block.text.as_deref()
                    && !text.is_empty()
                    && !text.starts_with(BILLING_HEADER_PREFIX)
                {
                    out.push_str(text);
                }
            }
            (!out.is_empty()).then_some(out)
        }
    }
}

fn convert_system_message(
    common: &AnthropicCommon<'_>,
    out: &mut Vec<VllmChatMessage>,
    merge_inline_system: bool,
) {
    let mut system_text = String::new();

    if let Some(system) = common.system {
        match system {
            AnthropicSystem::Text(text) => {
                system_text.push_str(text);
            }
            AnthropicSystem::Blocks(blocks) => {
                for block in blocks {
                    if block.block_type == "text"
                        && let Some(text) = block.text.as_deref()
                        && !text.is_empty()
                        && !text.starts_with(BILLING_HEADER_PREFIX)
                    {
                        system_text.push_str(text);
                    }
                }
            }
        }
    }

    if merge_inline_system {
        for msg in common.messages {
            if msg.role != AnthropicRole::System {
                continue;
            }
            if let Some(text) = extract_system_text(&msg.content) {
                system_text.push_str(&text);
            }
        }
    }

    if !system_text.is_empty() {
        out.push(VllmChatMessage::system(system_text));
    }
}

fn coalesce_same_role_turns(messages: &[AnthropicMessage]) -> Vec<AnthropicMessage> {
    let mut merged: Vec<AnthropicMessage> = Vec::with_capacity(messages.len());
    for msg in messages {
        if let Some(prev) = merged.last_mut()
            && prev.role == msg.role
            && msg.role != AnthropicRole::System
        {
            let mut blocks = content_into_blocks(std::mem::replace(
                &mut prev.content,
                AnthropicMessageContent::Blocks(Vec::new()),
            ));
            blocks.extend(content_into_blocks(msg.content.clone()));
            prev.content = AnthropicMessageContent::Blocks(blocks);
        } else {
            merged.push(msg.clone());
        }
    }
    merged
}

fn content_into_blocks(content: AnthropicMessageContent) -> Vec<AnthropicContentBlock> {
    match content {
        AnthropicMessageContent::Text(text) => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![AnthropicContentBlock {
                    block_type: "text".to_string(),
                    text: Some(text),
                    source: None,
                    id: None,
                    tool_use_id: None,
                    name: None,
                    input: None,
                    content: None,
                    is_error: None,
                    tool_name: None,
                    thinking: None,
                    signature: None,
                    data: None,
                    tool: None,
                }]
            }
        }
        AnthropicMessageContent::Blocks(blocks) => blocks,
    }
}

fn convert_messages(
    messages: &[AnthropicMessage],
    out: &mut Vec<VllmChatMessage>,
    merge_inline_system: bool,
) {
    for msg in coalesce_same_role_turns(messages) {
        if msg.role == AnthropicRole::System {
            if !merge_inline_system && let Some(text) = extract_system_text(&msg.content) {
                out.push(VllmChatMessage::system(text));
            }
            continue;
        }

        match msg.content {
            AnthropicMessageContent::Text(text) => match msg.role {
                AnthropicRole::User => out.push(VllmChatMessage::user(text)),
                AnthropicRole::Assistant => out.push(VllmChatMessage::assistant_text(text)),
                AnthropicRole::System => unreachable!(),
            },
            AnthropicMessageContent::Blocks(blocks) => {
                convert_block_message(msg.role, blocks, out);
            }
        }
    }
}

fn convert_block_message(
    role: AnthropicRole,
    blocks: Vec<AnthropicContentBlock>,
    out: &mut Vec<VllmChatMessage>,
) {
    let mut content_parts: Vec<ChatContentPart> = Vec::new();
    let mut tool_calls: Vec<AssistantContentBlock> = Vec::new();
    let mut reasoning = String::new();
    let mut saw_reasoning = false;

    for block in blocks {
        match block.block_type.as_str() {
            "text" => {
                if let Some(text) = block.text
                    && !text.is_empty()
                {
                    content_parts.push(ChatContentPart::text(text));
                }
            }
            "image" => {
                if let Some(source) = &block.source {
                    content_parts.push(ChatContentPart::image_url(convert_image_source_to_url(
                        source,
                    )));
                }
            }
            "thinking" => {
                if let Some(text) = block.thinking {
                    saw_reasoning = true;
                    reasoning.push_str(&text);
                }
            }
            "redacted_thinking" | "tool_reference" => {}
            "tool_use" => {
                let id = block.id.filter(|s| !s.is_empty()).unwrap_or_else(|| {
                    let mut raw = Uuid::new_v4().simple().to_string();
                    raw.truncate(8);
                    format!("call_{raw}")
                });
                let arguments = serde_json::to_string(
                    block.input.as_ref().unwrap_or(&Value::Object(Map::new())),
                )
                .unwrap_or_else(|_| "{}".to_string());
                tool_calls.push(AssistantContentBlock::ToolCall(AssistantToolCall {
                    id,
                    name: block.name.unwrap_or_default(),
                    arguments,
                }));
            }
            "tool_result" => {
                if role == AnthropicRole::User {
                    convert_user_tool_result(&block, out);
                } else {
                    let text = match &block.content {
                        Some(AnthropicToolResultContent::Text(s)) => s.clone(),
                        Some(AnthropicToolResultContent::Blocks(items)) => {
                            serde_json::to_string(items).unwrap_or_default()
                        }
                        None => String::new(),
                    };
                    content_parts.push(ChatContentPart::text(format!("Tool result: {text}")));
                }
            }
            _ => {}
        }
    }

    match role {
        AnthropicRole::User => {
            if !content_parts.is_empty() {
                if content_parts.len() == 1
                    && let ChatContentPart::Text { text } = &content_parts[0]
                {
                    out.push(VllmChatMessage::user(text.clone()));
                } else {
                    out.push(VllmChatMessage::user(ChatContent::Parts(content_parts)));
                }
            }
        }
        AnthropicRole::Assistant => {
            let mut assistant_blocks = Vec::new();
            if saw_reasoning {
                assistant_blocks.push(AssistantContentBlock::Reasoning { text: reasoning });
            }
            for part in content_parts {
                if let ChatContentPart::Text { text } = part {
                    assistant_blocks.push(AssistantContentBlock::Text { text });
                }
            }
            assistant_blocks.extend(tool_calls);
            out.push(VllmChatMessage::assistant_blocks(assistant_blocks));
        }
        AnthropicRole::System => unreachable!(),
    }
}

fn convert_user_tool_result(block: &AnthropicContentBlock, out: &mut Vec<VllmChatMessage>) {
    let mut text_parts: Vec<String> = Vec::new();
    let mut tool_ref_lines: Vec<String> = Vec::new();
    let mut image_urls: Vec<String> = Vec::new();

    match &block.content {
        Some(AnthropicToolResultContent::Text(text)) => {
            text_parts.push(text.clone());
        }
        Some(AnthropicToolResultContent::Blocks(items)) => {
            for item in items {
                match item.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        text_parts.push(
                            item.get("text").and_then(Value::as_str).unwrap_or_default().to_string(),
                        );
                    }
                    Some("image") => {
                        if let Some(source) = item.get("source").and_then(Value::as_object) {
                            let url = convert_image_source_to_url(source);
                            if !url.is_empty() {
                                image_urls.push(url);
                            }
                        }
                    }
                    Some("tool_reference") => {
                        let ref_name = item
                            .get("tool_name")
                            .or_else(|| item.get("name"))
                            .and_then(Value::as_str);
                        if let Some(name) = ref_name
                            && !name.is_empty()
                        {
                            tool_ref_lines.push(format!("Tool reference: {name}"));
                        }
                    }
                    _ => {}
                }
            }
        }
        None => {}
    }

    text_parts.extend(tool_ref_lines);
    let tool_text = text_parts.join("\n");
    out.push(VllmChatMessage::tool_response(
        tool_text,
        block.tool_use_id.clone().unwrap_or_default(),
    ));

    if !image_urls.is_empty() {
        out.push(VllmChatMessage::user(ChatContent::Parts(
            image_urls.into_iter().map(ChatContentPart::image_url).collect(),
        )));
    }
}

fn resolve_tools(common: &AnthropicCommon<'_>) -> Result<Vec<ChatTool>, ApiError> {
    let mut changes: Vec<(&str, &AnthropicToolChange)> = Vec::new();
    for msg in common.messages {
        if let AnthropicMessageContent::Blocks(blocks) = &msg.content {
            for block in blocks {
                if (block.block_type == "tool_addition" || block.block_type == "tool_removal")
                    && let Some(change) = &block.tool
                {
                    changes.push((block.block_type.as_str(), change));
                }
            }
        }
    }

    let resolved: Vec<AnthropicTool> = if changes.is_empty() {
        common.tools.unwrap_or_default().to_vec()
    } else {
        let mut map: IndexMap<String, AnthropicTool> = common
            .tools
            .unwrap_or_default()
            .iter()
            .map(|t| (t.name.clone(), t.clone()))
            .collect();
        let mut removed = std::collections::HashSet::new();
        for (kind, change) in changes {
            let name = match change {
                AnthropicToolChange::ToolDefinition { definition } => {
                    let name = definition.name.clone();
                    map.insert(name.clone(), definition.clone());
                    name
                }
                AnthropicToolChange::ToolReference { name } => {
                    if !map.contains_key(name) {
                        bail_invalid_request!(
                            param = "messages",
                            "{kind} references tool {name:?}, which is not declared in tools"
                        );
                    }
                    if kind == "tool_addition"
                        && let Some(tool) = map.get_mut(name)
                    {
                        tool.defer_loading = None;
                    }
                    name.clone()
                }
            };
            if kind == "tool_removal" {
                removed.insert(name);
            } else {
                removed.remove(&name);
            }
        }
        map.into_iter()
            .filter_map(|(name, tool)| (!removed.contains(&name)).then_some(tool))
            .collect()
    };

    Ok(resolved
        .into_iter()
        .map(|tool| {
            let mut params = tool.input_schema.unwrap_or_else(|| json!({"type": "object"}));
            if let Value::Object(map) = &mut params
                && !map.contains_key("type")
            {
                map.insert("type".to_string(), Value::String("object".to_string()));
            }
            ChatTool {
                name: tool.name,
                description: tool.description,
                parameters: params,
                strict: tool.strict,
                defer_loading: tool.defer_loading,
            }
        })
        .collect())
}

fn convert_tool_choice(
    tool_choice: Option<&AnthropicToolChoice>,
) -> (Option<ChatToolChoice>, bool) {
    let Some(tc) = tool_choice else {
        return (None, true);
    };
    let parallel = !tc.disable_parallel_tool_use.unwrap_or(false);
    let choice = match tc.choice_type {
        AnthropicToolChoiceType::Auto => ChatToolChoice::Auto,
        AnthropicToolChoiceType::Any => ChatToolChoice::Required,
        AnthropicToolChoiceType::None => ChatToolChoice::None,
        AnthropicToolChoiceType::Tool => ChatToolChoice::Function {
            name: tc.name.clone().unwrap_or_default(),
        },
    };
    (Some(choice), parallel)
}

fn build_chat_request_common(
    common: &AnthropicCommon<'_>,
    request_id: String,
    merge_inline_system: bool,
    disabled_thinking_effort: &'static str,
    lora_resolution: &LoraModelResolution,
    ctx: &ResolvedRequestContext,
) -> Result<ChatRequest, ApiError> {
    let mut messages = Vec::new();
    convert_system_message(common, &mut messages, merge_inline_system);
    convert_messages(common.messages, &mut messages, merge_inline_system);

    let tools = resolve_tools(common)?;
    let (requested_tool_choice, parallel_tool_calls) = convert_tool_choice(common.tool_choice);
    let tool_context = ResolvedToolContext::new(
        &messages,
        tools,
        requested_tool_choice,
        parallel_tool_calls,
    )
    .map_err(|error| chat_request_error("failed to resolve request tools", error))?;

    let mut reasoning_effort: Option<EffortValue> = None;
    let mut response_format_value: Option<Value> = None;
    let mut structured_outputs = None;

    if let Some(output_config) = common.output_config {
        if let Some(fmt) = &output_config.format
            && let Some(schema) = &fmt.json_schema
        {
            let rf = ResponseFormat::JsonSchema {
                json_schema: JsonSchemaFormat {
                    name: fmt.format_type.clone(),
                    description: None,
                    schema: schema.clone(),
                    strict: None,
                },
            };
            structured_outputs = convert_from_response_format(Some(&rf), &None)?;
            response_format_value = Some(serde_json::to_value(&rf).map_err(|e| {
                ApiError::invalid_request(
                    format!("failed to serialize output_config.format: {e}"),
                    Some("output_config.format"),
                )
            })?);
        }
        if let Some(effort) = output_config.effort {
            reasoning_effort = Some(EffortValue::from(effort.as_str()));
        }
    }

    let mut thinking_token_budget = None;
    if let Some(thinking) = common.thinking {
        match thinking {
            AnthropicThinkingConfig::Disabled | AnthropicThinkingConfig::BetweenTools => {
                reasoning_effort = Some(EffortValue::from(disabled_thinking_effort));
            }
            AnthropicThinkingConfig::Enabled { budget_tokens, .. } => {
                thinking_token_budget = budget_tokens.map(i64::from);
            }
            AnthropicThinkingConfig::Adaptive { .. } => {}
        }
    }

    Ok(ChatRequest {
        request_id,
        messages,
        sampling_params: SamplingParams {
            thinking_token_budget,
            structured_outputs,
            ..Default::default()
        },
        chat_options: ChatOptions {
            generation_prompt_mode: GenerationPromptMode::StartNewAssistant,
            chat_template: None,
            reasoning_effort,
            response_format: response_format_value,
            template_kwargs: common.chat_template_kwargs.cloned().unwrap_or_default(),
        },
        tool_context,
        decode_options: TextDecodeOptions {
            detokenize: true,
            ..Default::default()
        },
        intermediate: false,
        prompt_truncation: None,
        priority: ctx.priority.unwrap_or(0),
        documents: None,
        cache_salt: None,
        add_special_tokens: false,
        data_parallel_rank: ctx.data_parallel_rank,
        session_id: ctx.session_id.clone(),
        lora_request: lora_resolution.lora_request.clone(),
        return_prompt_text: false,
    })
}

pub(super) fn to_chat_request(
    req: &AnthropicMessagesRequest,
    lora_resolution: &LoraModelResolution,
    ctx: &ResolvedRequestContext,
    merge_inline_system: bool,
    disabled_thinking_effort: &'static str,
) -> Result<ChatRequest, ApiError> {
    lora_resolution.model_names.check(Some(req.model.as_str()))?;
    validate_messages_request(req)?;

    let mut chat_req = build_chat_request_common(
        &req.common(),
        ctx.request_id.clone(),
        merge_inline_system,
        disabled_thinking_effort,
        lora_resolution,
        ctx,
    )?;

    chat_req.sampling_params.max_tokens = Some(req.max_tokens as u32);
    chat_req.sampling_params.min_tokens = Some(req.min_tokens);
    chat_req.sampling_params.temperature = req.temperature;
    chat_req.sampling_params.top_p = req.top_p;
    chat_req.sampling_params.top_k = req.top_k;
    chat_req.sampling_params.watermarking = req.watermarking;
    chat_req.sampling_params.vllm_xargs = merge_kv_transfer_params(
        merge_ec_transfer_params(req.vllm_xargs.clone(), req.ec_transfer_params.as_ref()),
        req.kv_transfer_params.as_ref(),
    );
    chat_req.decode_options.stop_strings = req.stop_sequences.clone();
    chat_req.decode_options.min_tokens = req.min_tokens;
    chat_req.intermediate = req.stream;
    chat_req.cache_salt = req.cache_salt.clone();
    chat_req.session_id = resolve_session_id(ctx, None, req.vllm_xargs.as_ref());

    Ok(chat_req)
}

pub(super) fn to_count_tokens_chat_request(
    req: &AnthropicCountTokensRequest,
    lora_resolution: &LoraModelResolution,
    ctx: &ResolvedRequestContext,
    merge_inline_system: bool,
    disabled_thinking_effort: &'static str,
) -> Result<ChatRequest, ApiError> {
    lora_resolution.model_names.check(Some(req.model.as_str()))?;
    validate_common(&req.common())?;

    build_chat_request_common(
        &req.common(),
        ctx.request_id.clone(),
        merge_inline_system,
        disabled_thinking_effort,
        lora_resolution,
        ctx,
    )
}
