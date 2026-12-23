// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Mistral v15 prompt normalization and serialization adapted from
// `smg-project/smg` PR #12973 (`crates/tokenizer/src/encoders/mistral_v15.rs`,
// Apache-2.0), matching `mistral_common`'s `InstructTokenizerV15`.

use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;

use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};
use serde_json::{Map, Value, json};

use crate::error::{
    Error, Result, bail_invalid_chat_template_kwargs, bail_invalid_continue_final_message,
    bail_invalid_messages,
};
use crate::event::AssistantContentBlock;
use crate::renderer::MediaPartSource;
use crate::renderer::prompt_writer::PromptWriter;
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatTool, GenerationPromptMode,
};

/// Control tokens emitted by the Mistral v15 Tekken renderer.
///
/// Matches `CONTROLS` in `smg-project/smg` `encoders/mistral_v15.rs`.
pub(super) const CONTROL_TOKENS: [&str; 17] = [
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[THINK]",
    "[/THINK]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[IMG]",
];

const MSG_JOIN: &str = "\n\n";

/// Validated `reasoning_effort` section from `tekken.json`'s `model_settings_builder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReasoningEffortBuilder {
    pub(super) accepts_none: bool,
    pub(super) default: Option<String>,
    pub(super) values: Vec<String>,
}

/// Validated `json_schema` section from `tekken.json`'s `model_settings_builder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct JsonSchemaBuilder {
    pub(super) accepts_none: bool,
    pub(super) default: Option<Value>,
}

/// Validated `model_settings_builder` block from a v15+ `tekken.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct ModelSettingsBuilder {
    pub(super) reasoning_effort: Option<ReasoningEffortBuilder>,
    pub(super) json_schema: Option<JsonSchemaBuilder>,
}

impl ModelSettingsBuilder {
    /// Parse and validate `model_settings_builder` from a `tekken.json` JSON file,
    /// enforcing the same checks as `smg-project/smg` PR #12973 and `mistral_common`.
    pub(super) fn from_tekken_file(path: &Path) -> Result<Option<Self>> {
        let bytes = std::fs::read(path).map_err(|error| {
            Error::ChatTemplate(format!("failed to read {}: {error}", path.display()))
        })?;
        let raw: Value = serde_json::from_slice(&bytes).map_err(|error| {
            Error::ChatTemplate(format!("failed to parse {}: {error}", path.display()))
        })?;
        Self::from_tekken_value(&raw)
    }

    pub(super) fn from_tekken_value(raw: &Value) -> Result<Option<Self>> {
        let version = raw
            .get("config")
            .and_then(|c| c.get("version"))
            .and_then(Value::as_str);
        let version_num = version.and_then(parse_tekken_version_num);
        let Some(builder_val) = raw.get("model_settings_builder").filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        if let Some(num) = version_num
            && num < 15
        {
            return Err(Error::ChatTemplate(format!(
                "model_settings_builder is only valid for tekken v15+, got {}",
                version.unwrap_or_default()
            )));
        }
        let obj = builder_val.as_object().ok_or_else(|| {
            Error::ChatTemplate("model_settings_builder must be a JSON object".to_string())
        })?;

        let mut builder = Self::default();
        for (key, value) in obj {
            match key.as_str() {
                "reasoning_effort" if !value.is_null() => {
                    builder.reasoning_effort = Some(parse_reasoning_effort_builder(value)?);
                }
                "json_schema" if !value.is_null() => {
                    builder.json_schema = Some(parse_json_schema_builder(value)?);
                }
                "reasoning_effort" | "json_schema" => {}
                other => {
                    return Err(Error::ChatTemplate(format!(
                        "unknown model_settings_builder field `{other}`"
                    )));
                }
            }
        }
        Ok(Some(builder))
    }

    /// Default builder matching NemoChonk's v15 `tekken.json` when no file is
    /// passed (unit tests / synthetic tokenizers).
    #[cfg(test)]
    pub(super) fn nemochonk_default() -> Self {
        Self {
            reasoning_effort: Some(ReasoningEffortBuilder {
                accepts_none: true,
                default: Some("high".to_string()),
                values: vec!["low".to_string(), "high".to_string(), "max".to_string()],
            }),
            json_schema: Some(JsonSchemaBuilder {
                accepts_none: false,
                default: None,
            }),
        }
    }
}

fn parse_tekken_version_num(version: &str) -> Option<u32> {
    let rest = version.strip_prefix('v')?;
    let digits = rest.split(|ch: char| !ch.is_ascii_digit()).next()?;
    digits.parse().ok()
}

fn parse_reasoning_effort_builder(value: &Value) -> Result<ReasoningEffortBuilder> {
    let obj = value.as_object().ok_or_else(|| {
        Error::ChatTemplate("model_settings_builder.reasoning_effort must be an object".into())
    })?;
    for key in obj.keys() {
        if !matches!(key.as_str(), "type" | "accepts_none" | "default" | "values") {
            return Err(Error::ChatTemplate(format!(
                "unknown field `{key}` in model_settings_builder.reasoning_effort"
            )));
        }
    }
    if let Some(kind) = obj.get("type")
        && kind.as_str() != Some("enum")
    {
        return Err(Error::ChatTemplate(format!(
            "unsupported reasoning_effort builder type {kind}"
        )));
    }
    let accepts_none = obj.get("accepts_none").and_then(Value::as_bool).ok_or_else(|| {
        Error::ChatTemplate("reasoning_effort.accepts_none must be a boolean".into())
    })?;
    let default = match obj.get("default") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err(Error::ChatTemplate(format!(
                "reasoning_effort.default must be string or null, got {other}"
            )));
        }
    };
    let raw_values = obj.get("values").and_then(Value::as_array).ok_or_else(|| {
        Error::ChatTemplate("reasoning_effort.values must be an array".into())
    })?;
    let mut values = Vec::with_capacity(raw_values.len());
    let mut seen = HashSet::new();
    for item in raw_values {
        let s = item.as_str().ok_or_else(|| {
            Error::ChatTemplate(format!(
                "reasoning_effort.values entries must be strings, got {item}"
            ))
        })?;
        if !matches!(s, "none" | "low" | "medium" | "high" | "max") {
            return Err(Error::ChatTemplate(format!(
                "unknown reasoning_effort value `{s}` in model_settings_builder"
            )));
        }
        if !seen.insert(s.to_string()) {
            return Err(Error::ChatTemplate(format!(
                "duplicate reasoning_effort value `{s}` in model_settings_builder"
            )));
        }
        values.push(s.to_string());
    }
    if !accepts_none && default.is_some() {
        return Err(Error::ChatTemplate(
            "reasoning_effort.default cannot be set when accepts_none is false".into(),
        ));
    }
    if values.is_empty() && !accepts_none {
        return Err(Error::ChatTemplate(
            "reasoning_effort.values cannot be empty when accepts_none is false".into(),
        ));
    }
    if let Some(d) = &default
        && !values.contains(d)
    {
        return Err(Error::ChatTemplate(format!(
            "reasoning_effort.default `{d}` is not in values {values:?}"
        )));
    }
    Ok(ReasoningEffortBuilder {
        accepts_none,
        default,
        values,
    })
}

fn parse_json_schema_builder(value: &Value) -> Result<JsonSchemaBuilder> {
    let obj = value.as_object().ok_or_else(|| {
        Error::ChatTemplate("model_settings_builder.json_schema must be an object".into())
    })?;
    for key in obj.keys() {
        if !matches!(key.as_str(), "type" | "accepts_none" | "default") {
            return Err(Error::ChatTemplate(format!(
                "unknown field `{key}` in model_settings_builder.json_schema"
            )));
        }
    }
    if let Some(kind) = obj.get("type")
        && kind.as_str() != Some("json_schema")
    {
        return Err(Error::ChatTemplate(format!(
            "unsupported json_schema builder type {kind}"
        )));
    }
    let accepts_none = obj.get("accepts_none").and_then(Value::as_bool).ok_or_else(|| {
        Error::ChatTemplate("json_schema.accepts_none must be a boolean".into())
    })?;
    if accepts_none {
        return Err(Error::ChatTemplate(
            "model_settings_builder.json_schema.accepts_none must be false".into(),
        ));
    }
    let default = match obj.get("default") {
        None | Some(Value::Null) => None,
        Some(other) => {
            return Err(Error::ChatTemplate(format!(
                "model_settings_builder.json_schema.default must be null, got {other}"
            )));
        }
    };
    Ok(JsonSchemaBuilder {
        accepts_none,
        default,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone)]
enum Chunk {
    Text(String),
    Think { thinking: String, closed: bool },
    Image(MediaPartSource),
}

#[derive(Debug, Clone)]
enum Content {
    Text(String),
    Chunks(Vec<Chunk>),
}

#[derive(Debug, Clone)]
struct NormalizedToolCall {
    id: Option<String>,
    name: String,
    arguments: Value,
}

#[derive(Debug, Clone)]
enum NormalizedMessage {
    System(Content),
    User(Content),
    Assistant {
        content: Content,
        tool_calls: Vec<NormalizedToolCall>,
        prefix: bool,
    },
    Tool(Content),
}

enum RawContent {
    None,
    Str(String),
    Chunks(Vec<Chunk>),
}

/// Render a Mistral v15 chat prompt into `out` and return image sources in
/// exact emitted `[IMG]` order.
pub(super) fn render_into(
    out: &mut PromptWriter<'_>,
    messages: &[ChatMessage],
    tools: &[ChatTool],
    generation_prompt_mode: GenerationPromptMode,
    reasoning_effort: Option<&Value>,
    response_format: Option<&Value>,
    settings_builder: Option<&ModelSettingsBuilder>,
) -> Result<Vec<MediaPartSource>> {
    let continue_final_message = matches!(
        generation_prompt_mode,
        GenerationPromptMode::ContinueFinalAssistant
    );
    let settings_json = build_model_settings_json(
        settings_builder,
        reasoning_effort,
        response_format,
    )?;
    let normalized = normalize_messages(messages, continue_final_message)?;

    let mut media_order = Vec::new();
    out.control("<s>");

    let first_user_idx = normalized
        .iter()
        .position(|msg| matches!(msg, NormalizedMessage::User(_)));

    for (idx, message) in normalized.iter().enumerate() {
        match message {
            NormalizedMessage::System(content) => {
                out.control("[SYSTEM_PROMPT]");
                write_content(out, content, false, false, &mut media_order);
                out.control("[/SYSTEM_PROMPT]");
            }
            NormalizedMessage::User(content) => {
                if first_user_idx == Some(idx) {
                    if !tools.is_empty() {
                        let serialized = serialize_tools(tools)?;
                        out.control("[AVAILABLE_TOOLS]");
                        out.ordinary(&serialized);
                        out.control("[/AVAILABLE_TOOLS]");
                    }
                    if let Some(settings) = &settings_json {
                        out.control("[MODEL_SETTINGS]");
                        out.ordinary(settings);
                        out.control("[/MODEL_SETTINGS]");
                    }
                }
                out.control("[INST]");
                write_content(out, content, true, false, &mut media_order);
                out.control("[/INST]");
            }
            NormalizedMessage::Assistant {
                content,
                tool_calls,
                prefix,
            } => {
                let has_content = match content {
                    Content::Text(s) => !s.is_empty(),
                    Content::Chunks(chunks) => !chunks.is_empty(),
                };
                if !has_content && tool_calls.is_empty() && !*prefix {
                    bail_invalid_messages!(
                        "Invalid assistant message: must have non-empty content or tool_calls."
                    );
                }
                if has_content {
                    write_content(out, content, true, *prefix, &mut media_order);
                }
                for call in tool_calls {
                    out.control("[TOOL_CALLS]");
                    out.ordinary(&call.name);
                    out.control("[ARGS]");
                    out.ordinary(&json_dumps(&call.arguments)?);
                }
                if !*prefix {
                    out.control("</s>");
                }
            }
            NormalizedMessage::Tool(content) => {
                out.control("[TOOL_RESULTS]");
                write_content(out, content, true, false, &mut media_order);
                out.control("[/TOOL_RESULTS]");
            }
        }
    }

    Ok(media_order)
}

/// Build the `[MODEL_SETTINGS]` JSON payload with sorted top-level keys
/// (`json_schema` < `reasoning_effort`), preserving nested key order in the
/// user's JSON schema.
fn build_model_settings_json(
    settings_builder: Option<&ModelSettingsBuilder>,
    raw_effort: Option<&Value>,
    raw_rf: Option<&Value>,
) -> Result<Option<String>> {
    let Some(builder) = settings_builder else {
        // Without a model_settings_builder (e.g. pre-v15 tekken.json), omit
        // [MODEL_SETTINGS] unless the caller explicitly asked for settings.
        if raw_effort.is_some_and(|v| !v.is_null()) || raw_rf.is_some_and(|v| !v.is_null()) {
            return Err(Error::ChatTemplate(
                "Mistral v15 tokenizer requires model_settings_builder in tekken.json".to_string(),
            ));
        }
        return Ok(None);
    };

    let reasoning_effort: Option<String> = match (&builder.reasoning_effort, raw_effort) {
        (Some(re), None | Some(Value::Null)) => {
            if !re.accepts_none {
                return Err(Error::InvalidReasoningEffort(
                    "reasoning_effort should be set for this model.".to_string(),
                ));
            }
            re.default.clone()
        }
        (Some(re), Some(Value::String(s))) => {
            if re.values.is_empty() {
                return Err(Error::InvalidReasoningEffort(
                    "reasoning_effort not supported for this model.".to_string(),
                ));
            }
            if !re.values.iter().any(|allowed| allowed == s) {
                return Err(Error::InvalidReasoningEffort(format!(
                    "reasoning_effort should be one of {:?}, got {s:?}.",
                    re.values
                )));
            }
            Some(s.clone())
        }
        (Some(_), Some(other)) => {
            return Err(Error::InvalidReasoningEffort(format!(
                "reasoning_effort must be a string, got {other}."
            )));
        }
        (None, None | Some(Value::Null)) => None,
        (None, Some(_)) => {
            return Err(Error::InvalidReasoningEffort(
                "reasoning_effort not supported for this model.".to_string(),
            ));
        }
    };

    let json_schema: Option<Value> = match (&builder.json_schema, raw_rf) {
        (Some(_), None | Some(Value::Null)) => None,
        (Some(_), Some(Value::Object(rf))) => extract_response_format_schema(rf)?,
        (Some(_), Some(other)) => {
            bail_invalid_chat_template_kwargs!("response_format must be an object, got {other}.");
        }
        (None, None | Some(Value::Null)) => None,
        (None, Some(Value::Object(rf))) => {
            if extract_response_format_schema(rf)?.is_some() {
                bail_invalid_chat_template_kwargs!("json_schema not supported for this model.");
            }
            None
        }
        (None, Some(other)) => {
            bail_invalid_chat_template_kwargs!("response_format must be an object, got {other}.");
        }
    };

    // Top-level keys sorted (`json_schema` < `reasoning_effort`); nested schema
    // keys keep their insertion order (`serde_json` uses `preserve_order`).
    let mut ordered = Map::new();
    if let Some(schema) = json_schema {
        ordered.insert("json_schema".to_string(), schema);
    }
    if let Some(effort) = reasoning_effort {
        ordered.insert("reasoning_effort".to_string(), Value::String(effort));
    }

    if ordered.is_empty() {
        Ok(None)
    } else {
        Ok(Some(json_dumps(&Value::Object(ordered))?))
    }
}

fn extract_response_format_schema(rf: &Map<String, Value>) -> Result<Option<Value>> {
    match rf.get("type").and_then(Value::as_str) {
        None | Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({
            "anyOf": [{"type": "object"}, {"type": "array"}]
        }))),
        Some("json_schema") => {
            let js = rf
                .get("json_schema")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    Error::InvalidChatTemplateKwargs {
                        message: "Response format `json_schema` must define the schema".to_string(),
                    }
                })?;
            let schema = js
                .get("schema")
                .or_else(|| js.get("custom_schema"))
                .ok_or_else(|| Error::InvalidChatTemplateKwargs {
                    message: "Response format `json_schema` must define the schema".to_string(),
                })?;
            if !schema.is_object() {
                bail_invalid_chat_template_kwargs!(
                    "Response format `json_schema` schema must be a JSON object"
                );
            }
            Ok(Some(schema.clone()))
        }
        Some("structural_tag") => Ok(None),
        Some(other) => {
            bail_invalid_chat_template_kwargs!("Unsupported response_format type: {other:?}")
        }
    }
}

/// Normalize OpenAI tool definitions matching `mistral_common` `Tool.from_openai`
/// and `model_dump(exclude={"function": {"strict": True}})`.
fn serialize_tools(tools: &[ChatTool]) -> Result<String> {
    let mut normalized = Vec::with_capacity(tools.len());
    for tool in tools {
        let parameters = match &tool.parameters {
            Value::Object(map) => Value::Object(map.clone()),
            Value::Null => Value::Object(Map::new()),
            other => {
                bail_invalid_messages!(
                    "Tool function `parameters` must be an object, got {other}"
                );
            }
        };
        let mut func_map = Map::with_capacity(3);
        func_map.insert("name".to_string(), Value::String(tool.name.clone()));
        func_map.insert(
            "description".to_string(),
            Value::String(tool.description.clone().unwrap_or_default()),
        );
        func_map.insert("parameters".to_string(), parameters);

        let mut tool_map = Map::with_capacity(2);
        tool_map.insert("type".to_string(), Value::String("function".to_string()));
        tool_map.insert("function".to_string(), Value::Object(func_map));
        normalized.push(Value::Object(tool_map));
    }
    json_dumps(&Value::Array(normalized))
}

fn normalize_messages(
    messages: &[ChatMessage],
    continue_final_message: bool,
) -> Result<Vec<NormalizedMessage>> {
    if continue_final_message && !matches!(messages.last(), Some(ChatMessage::Assistant { .. })) {
        bail_invalid_continue_final_message!(
            "continue_final_message=True requires final message to be an assistant."
        );
    }

    let mut aggregated = Vec::with_capacity(messages.len());
    let mut run: Vec<(usize, &ChatMessage)> = Vec::new();
    let mut current_role: Option<Role> = None;
    let mut latest_call_ids: Vec<String> = Vec::new();
    let last_idx = messages.len().saturating_sub(1);

    for (idx, msg) in messages.iter().enumerate() {
        let role = match msg {
            ChatMessage::System { .. } | ChatMessage::Developer { .. } => Role::System,
            ChatMessage::User { .. } => Role::User,
            ChatMessage::Assistant { .. } => Role::Assistant,
            ChatMessage::ToolResponse { .. } => Role::Tool,
            ChatMessage::Custom { role, .. } => {
                return Err(Error::UnsupportedChatRole { role: role.clone() });
            }
        };
        if current_role != Some(role) {
            if let Some(prev_role) = current_role {
                flush_run(
                    prev_role,
                    &run,
                    last_idx,
                    continue_final_message,
                    &mut latest_call_ids,
                    &mut aggregated,
                )?;
                run.clear();
            }
            current_role = Some(role);
        }
        run.push((idx, msg));
    }
    if let Some(prev_role) = current_role {
        flush_run(
            prev_role,
            &run,
            last_idx,
            continue_final_message,
            &mut latest_call_ids,
            &mut aggregated,
        )?;
    }
    Ok(aggregated)
}

fn flush_run(
    role: Role,
    run: &[(usize, &ChatMessage)],
    last_idx: usize,
    continue_final_message: bool,
    latest_call_ids: &mut Vec<String>,
    out: &mut Vec<NormalizedMessage>,
) -> Result<()> {
    match role {
        Role::System => {
            for &(msg_idx, msg) in run {
                let content = match msg {
                    ChatMessage::System { content } | ChatMessage::Developer { content, .. } => {
                        content
                    }
                    _ => unreachable!(),
                };
                let parsed = parse_content(msg_idx, content, Role::System)?;
                out.push(NormalizedMessage::System(coalesce_contents(&[parsed])));
            }
        }
        Role::User => {
            let mut contents = Vec::with_capacity(run.len());
            for &(msg_idx, msg) in run {
                let ChatMessage::User { content } = msg else {
                    unreachable!();
                };
                contents.push(parse_content(msg_idx, content, Role::User)?);
            }
            out.push(NormalizedMessage::User(coalesce_contents(&contents)));
        }
        Role::Assistant => {
            let mut contents = Vec::with_capacity(run.len());
            let mut tool_calls = Vec::new();
            let mut prefix = false;
            for &(msg_idx, msg) in run {
                let ChatMessage::Assistant { content } = msg else {
                    unreachable!();
                };
                let (raw_content, msg_calls) = parse_assistant_blocks(content);
                contents.push(raw_content);
                tool_calls.extend(msg_calls);
                if continue_final_message && msg_idx == last_idx {
                    prefix = true;
                }
            }
            for call in &tool_calls {
                if let Some(id) = &call.id {
                    latest_call_ids.push(id.clone());
                }
            }
            out.push(NormalizedMessage::Assistant {
                content: coalesce_contents(&contents),
                tool_calls,
                prefix,
            });
        }
        Role::Tool => {
            let mut items: Vec<(String, usize, Content)> = Vec::with_capacity(run.len());
            for (pos, &(msg_idx, msg)) in run.iter().enumerate() {
                let ChatMessage::ToolResponse {
                    content,
                    tool_call_id,
                } = msg
                else {
                    unreachable!();
                };
                let parsed = parse_content(msg_idx, content, Role::Tool)?;
                items.push((
                    tool_call_id.clone(),
                    pos,
                    coalesce_contents(&[parsed]),
                ));
            }
            if !latest_call_ids.is_empty() && items.len() > 1 {
                let id_to_idx: HashMap<&str, usize> = latest_call_ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| (id.as_str(), i))
                    .collect();
                items.sort_by_key(|(call_id, pos, _)| {
                    let rank = id_to_idx.get(call_id.as_str()).copied().unwrap_or(usize::MAX);
                    (rank, *pos)
                });
            }
            latest_call_ids.clear();
            for (_, _, content) in items {
                out.push(NormalizedMessage::Tool(content));
            }
        }
    }
    Ok(())
}

fn parse_content(message_index: usize, content: &ChatContent, role: Role) -> Result<RawContent> {
    match content {
        ChatContent::Text(s) => Ok(RawContent::Str(s.clone())),
        ChatContent::Parts(parts) => {
            let mut chunks = Vec::with_capacity(parts.len());
            for (content_part_index, part) in parts.iter().enumerate() {
                match part {
                    ChatContentPart::Text { text } => chunks.push(Chunk::Text(text.clone())),
                    ChatContentPart::ImageUrl { .. } => {
                        if role == Role::System {
                            return Err(Error::UnsupportedMultimodalContent("image_url"));
                        }
                        chunks.push(Chunk::Image(MediaPartSource {
                            message_index,
                            content_part_index,
                        }));
                    }
                    ChatContentPart::VideoUrl { .. } => {
                        return Err(Error::UnsupportedMultimodalContent("video_url"));
                    }
                    ChatContentPart::InputAudio { .. } => {
                        return Err(Error::UnsupportedMultimodalContent("input_audio"));
                    }
                    ChatContentPart::AudioUrl { .. } => {
                        return Err(Error::UnsupportedMultimodalContent("audio_url"));
                    }
                    ChatContentPart::ToolReference { .. } => {
                        return Err(Error::UnsupportedContentPart("tool_reference"));
                    }
                }
            }
            Ok(RawContent::Chunks(chunks))
        }
    }
}

fn parse_assistant_blocks(blocks: &[AssistantContentBlock]) -> (RawContent, Vec<NormalizedToolCall>) {
    let mut has_reasoning = false;
    let mut chunks = Vec::new();
    let mut text_only = String::new();
    let mut tool_calls = Vec::new();

    for block in blocks {
        match block {
            AssistantContentBlock::Reasoning { text } => {
                if !text.is_empty() {
                    if !has_reasoning && !text_only.is_empty() {
                        chunks.push(Chunk::Text(std::mem::take(&mut text_only)));
                    }
                    has_reasoning = true;
                    chunks.push(Chunk::Think {
                        thinking: text.clone(),
                        closed: true,
                    });
                }
            }
            AssistantContentBlock::Text { text } => {
                if !text.is_empty() {
                    if has_reasoning {
                        chunks.push(Chunk::Text(text.clone()));
                    } else {
                        text_only.push_str(text);
                    }
                }
            }
            AssistantContentBlock::ToolCall(call) => {
                let arguments = normalize_tool_arguments(&call.arguments);
                tool_calls.push(NormalizedToolCall {
                    id: (!call.id.is_empty()).then(|| call.id.clone()),
                    name: call.name.clone(),
                    arguments,
                });
            }
        }
    }

    let raw = if has_reasoning {
        RawContent::Chunks(chunks)
    } else if text_only.is_empty() {
        RawContent::None
    } else {
        RawContent::Str(text_only)
    };
    (raw, tool_calls)
}

fn normalize_tool_arguments(raw: &str) -> Value {
    if raw.is_empty() {
        return Value::Object(Map::new());
    }
    serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn coalesce_contents(contents: &[RawContent]) -> Content {
    let mut all_chunks: Vec<Chunk> = Vec::new();
    let mut cur_text = String::new();

    for content in contents {
        let mut needs_msg_sep = !cur_text.is_empty();
        match content {
            RawContent::None => continue,
            RawContent::Str(s) => {
                if s.is_empty() {
                    continue;
                }
                if needs_msg_sep {
                    cur_text.push_str(MSG_JOIN);
                }
                cur_text.push_str(s);
            }
            RawContent::Chunks(chunks) => {
                if chunks.is_empty() {
                    continue;
                }
                for chunk in chunks {
                    match chunk {
                        Chunk::Text(t) => {
                            if t.is_empty() {
                                continue;
                            }
                            if needs_msg_sep {
                                cur_text.push_str(MSG_JOIN);
                                needs_msg_sep = false;
                            }
                            cur_text.push_str(t);
                        }
                        other => {
                            if !cur_text.is_empty() {
                                all_chunks.push(Chunk::Text(std::mem::take(&mut cur_text)));
                            }
                            all_chunks.push(other.clone());
                            needs_msg_sep = false;
                        }
                    }
                }
            }
        }
    }

    if all_chunks.is_empty() {
        Content::Text(cur_text)
    } else {
        if !cur_text.is_empty() {
            all_chunks.push(Chunk::Text(cur_text));
        }
        Content::Chunks(all_chunks)
    }
}

fn write_content(
    out: &mut PromptWriter<'_>,
    content: &Content,
    force_img_first: bool,
    strip_trailing_spaces_if_str: bool,
    media_order: &mut Vec<MediaPartSource>,
) {
    match content {
        Content::Text(s) => {
            let text = if strip_trailing_spaces_if_str {
                s.trim_end_matches(' ')
            } else {
                s.as_str()
            };
            out.ordinary(text);
        }
        Content::Chunks(chunks) => {
            // Mirror `InstructTokenizerV3._maybe_put_image_first`: when a single
            // trailing image follows one or more text chunks, move it first.
            let reorder = force_img_first
                && chunks.len() >= 2
                && matches!(chunks.last(), Some(Chunk::Image(_)))
                && chunks[..chunks.len() - 1]
                    .iter()
                    .all(|c| matches!(c, Chunk::Text(_)));
            if reorder {
                write_chunk(out, &chunks[chunks.len() - 1], media_order);
                for chunk in &chunks[..chunks.len() - 1] {
                    write_chunk(out, chunk, media_order);
                }
            } else {
                for chunk in chunks {
                    write_chunk(out, chunk, media_order);
                }
            }
        }
    }
}

fn write_chunk(out: &mut PromptWriter<'_>, chunk: &Chunk, media_order: &mut Vec<MediaPartSource>) {
    match chunk {
        Chunk::Text(t) => out.ordinary(t),
        Chunk::Think { thinking, closed } => {
            out.control("[THINK]");
            out.ordinary(thinking);
            if *closed {
                out.control("[/THINK]");
            }
        }
        Chunk::Image(source) => {
            out.control("[IMG]");
            media_order.push(*source);
        }
    }
}

/// Serialize JSON matching Python's `json.dumps(value, ensure_ascii=False)`:
/// `", "` / `": "` separators, raw UTF-8, and Python float `repr` formatting.
struct PythonJsonFormatter;

impl Formatter for PythonJsonFormatter {
    #[inline]
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    #[inline]
    fn begin_object_key<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    #[inline]
    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        let abs = value.abs();
        if value != 0.0 && !(1e-4..1e16).contains(&abs) {
            let formatted = format!("{value:e}");
            let (mantissa, exp) = formatted.split_once('e').expect("scientific notation");
            let exponent: i32 = exp.parse().expect("numeric exponent");
            write!(writer, "{mantissa}e{exponent:+03}")
        } else {
            let decimal = value.to_string();
            writer.write_all(decimal.as_bytes())?;
            if !decimal.contains('.') {
                writer.write_all(b".0")?;
            }
            Ok(())
        }
    }
}

pub(super) fn json_dumps(value: &Value) -> Result<String> {
    let mut bytes = Vec::new();
    value
        .serialize(&mut Serializer::with_formatter(
            &mut bytes,
            PythonJsonFormatter,
        ))
        .map_err(|error| Error::ChatTemplate(format!("Mistral JSON serialization failed: {error}")))?;
    Ok(String::from_utf8(bytes).expect("JSON serializer writes UTF-8"))
}

/// Expose raw `render_into` helper for golden-fixture tests covering raw
/// unclosed `ThinkChunk` inputs that `ChatMessage::Assistant` does not model.
#[cfg(test)]
pub(super) fn render_raw_json_messages(
    messages: &[Value],
    tools: &[Value],
    reasoning_effort: Option<&Value>,
    response_format: Option<&Value>,
    continue_final_message: bool,
    settings_builder: Option<&ModelSettingsBuilder>,
) -> Result<String> {
    let settings_json = build_model_settings_json(
        settings_builder,
        reasoning_effort,
        response_format,
    )?;
    let normalized = normalize_raw_messages(messages, continue_final_message)?;
    let mut out = PromptWriter::new(None);
    let mut media_order = Vec::new();
    out.control("<s>");
    let first_user_idx = normalized
        .iter()
        .position(|msg| matches!(msg, NormalizedMessage::User(_)));
    for (idx, message) in normalized.iter().enumerate() {
        match message {
            NormalizedMessage::System(content) => {
                out.control("[SYSTEM_PROMPT]");
                write_content(&mut out, content, false, false, &mut media_order);
                out.control("[/SYSTEM_PROMPT]");
            }
            NormalizedMessage::User(content) => {
                if first_user_idx == Some(idx) {
                    if !tools.is_empty() {
                        let chat_tools: Vec<ChatTool> = tools
                            .iter()
                            .map(|t| {
                                let func = t["function"].as_object().expect("tool.function");
                                ChatTool {
                                    name: func["name"].as_str().unwrap().to_string(),
                                    description: func
                                        .get("description")
                                        .and_then(Value::as_str)
                                        .map(str::to_string),
                                    parameters: func
                                        .get("parameters")
                                        .cloned()
                                        .unwrap_or_else(|| Value::Object(Map::new())),
                                    strict: func.get("strict").and_then(Value::as_bool),
                                    defer_loading: None,
                                }
                            })
                            .collect();
                        out.control("[AVAILABLE_TOOLS]");
                        out.ordinary(&serialize_tools(&chat_tools)?);
                        out.control("[/AVAILABLE_TOOLS]");
                    }
                    if let Some(settings) = &settings_json {
                        out.control("[MODEL_SETTINGS]");
                        out.ordinary(settings);
                        out.control("[/MODEL_SETTINGS]");
                    }
                }
                out.control("[INST]");
                write_content(&mut out, content, true, false, &mut media_order);
                out.control("[/INST]");
            }
            NormalizedMessage::Assistant {
                content,
                tool_calls,
                prefix,
            } => {
                let has_content = match content {
                    Content::Text(s) => !s.is_empty(),
                    Content::Chunks(chunks) => !chunks.is_empty(),
                };
                if has_content {
                    write_content(&mut out, content, true, *prefix, &mut media_order);
                }
                for call in tool_calls {
                    out.control("[TOOL_CALLS]");
                    out.ordinary(&call.name);
                    out.control("[ARGS]");
                    out.ordinary(&json_dumps(&call.arguments)?);
                }
                if !*prefix {
                    out.control("</s>");
                }
            }
            NormalizedMessage::Tool(content) => {
                out.control("[TOOL_RESULTS]");
                write_content(&mut out, content, true, false, &mut media_order);
                out.control("[/TOOL_RESULTS]");
            }
        }
    }
    match out.finish()? {
        vllm_text::Prompt::Text(t) => Ok(t),
        vllm_text::Prompt::TokenIds(_) => unreachable!(),
    }
}

#[cfg(test)]
fn normalize_raw_messages(
    messages: &[Value],
    continue_final_message: bool,
) -> Result<Vec<NormalizedMessage>> {
    let mut aggregated = Vec::new();
    let mut run: Vec<(usize, &Value)> = Vec::new();
    let mut current_role: Option<Role> = None;
    let mut latest_call_ids: Vec<String> = Vec::new();
    let last_idx = messages.len().saturating_sub(1);

    let parse_raw = |msg_idx: usize, value: &Value| -> RawContent {
        match value {
            Value::Null => RawContent::None,
            Value::String(s) => RawContent::Str(s.clone()),
            Value::Array(items) => RawContent::Chunks(
                items
                    .iter()
                    .enumerate()
                    .map(|(part_idx, item)| match item["type"].as_str().unwrap() {
                        "text" => Chunk::Text(item["text"].as_str().unwrap().to_string()),
                        "thinking" => Chunk::Think {
                            thinking: item["thinking"].as_str().unwrap().to_string(),
                            closed: item.get("closed").and_then(Value::as_bool).unwrap_or(true),
                        },
                        "image_url" | "image" => Chunk::Image(MediaPartSource {
                            message_index: msg_idx,
                            content_part_index: part_idx,
                        }),
                        other => panic!("unexpected chunk type {other}"),
                    })
                    .collect(),
            ),
            other => panic!("unexpected content {other}"),
        }
    };

    let flush = |role: Role,
                 run: &[(usize, &Value)],
                 latest_call_ids: &mut Vec<String>,
                 out: &mut Vec<NormalizedMessage>| {
        match role {
            Role::System => {
                for &(idx, msg) in run {
                    out.push(NormalizedMessage::System(coalesce_contents(&[parse_raw(
                        idx,
                        &msg["content"],
                    )])));
                }
            }
            Role::User => {
                let cs: Vec<_> = run
                    .iter()
                    .map(|&(idx, msg)| parse_raw(idx, &msg["content"]))
                    .collect();
                out.push(NormalizedMessage::User(coalesce_contents(&cs)));
            }
            Role::Assistant => {
                let mut cs = Vec::new();
                let mut tool_calls = Vec::new();
                let mut prefix = false;
                for &(idx, msg) in run {
                    let base = msg.get("content").map(|v| parse_raw(idx, v)).unwrap_or(RawContent::None);
                    let thinking = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    if let Some(t) = thinking {
                        let tc = Chunk::Think {
                            thinking: t.to_string(),
                            closed: true,
                        };
                        let merged = match base {
                            RawContent::None => RawContent::Chunks(vec![tc]),
                            RawContent::Str(s) if s.is_empty() => RawContent::Chunks(vec![tc]),
                            RawContent::Str(s) => RawContent::Chunks(vec![tc, Chunk::Text(s)]),
                            RawContent::Chunks(mut v) => {
                                v.insert(0, tc);
                                RawContent::Chunks(v)
                            }
                        };
                        cs.push(merged);
                    } else {
                        cs.push(base);
                    }
                    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                        for call in calls {
                            let id = call.get("id").and_then(Value::as_str).map(String::from);
                            let func = call["function"].as_object().unwrap();
                            let name = func["name"].as_str().unwrap().to_string();
                            let arguments = match func.get("arguments") {
                                None | Some(Value::Null) => Value::Object(Map::new()),
                                Some(Value::String(s)) => normalize_tool_arguments(s),
                                Some(other) => other.clone(),
                            };
                            tool_calls.push(NormalizedToolCall { id, name, arguments });
                        }
                    }
                    if continue_final_message && idx == last_idx {
                        prefix = true;
                    }
                }
                for call in &tool_calls {
                    if let Some(id) = &call.id {
                        latest_call_ids.push(id.clone());
                    }
                }
                out.push(NormalizedMessage::Assistant {
                    content: coalesce_contents(&cs),
                    tool_calls,
                    prefix,
                });
            }
            Role::Tool => {
                let mut items: Vec<_> = run
                    .iter()
                    .enumerate()
                    .map(|(pos, &(idx, msg))| {
                        (
                            msg.get("tool_call_id").and_then(Value::as_str).map(String::from),
                            pos,
                            coalesce_contents(&[parse_raw(idx, &msg["content"])]),
                        )
                    })
                    .collect();
                if !latest_call_ids.is_empty() && items.len() > 1 {
                    let map: HashMap<&str, usize> = latest_call_ids
                        .iter()
                        .enumerate()
                        .map(|(i, id)| (id.as_str(), i))
                        .collect();
                    items.sort_by_key(|(id, pos, _)| {
                        let rank = id
                            .as_deref()
                            .and_then(|s| map.get(s).copied())
                            .unwrap_or(usize::MAX);
                        (rank, *pos)
                    });
                }
                latest_call_ids.clear();
                for (_, _, c) in items {
                    out.push(NormalizedMessage::Tool(c));
                }
            }
        }
    };

    for (idx, msg) in messages.iter().enumerate() {
        let role = match msg["role"].as_str().unwrap() {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            other => panic!("unexpected role {other}"),
        };
        if current_role != Some(role) {
            if let Some(prev) = current_role {
                flush(prev, &run, &mut latest_call_ids, &mut aggregated);
                run.clear();
            }
            current_role = Some(role);
        }
        run.push((idx, msg));
    }
    if let Some(prev) = current_role {
        flush(prev, &run, &mut latest_call_ids, &mut aggregated);
    }
    Ok(aggregated)
}
