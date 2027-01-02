// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, delimited, eof, repeat, seq, terminated};
use winnow::prelude::*;
use winnow::stream::Partial;
use winnow::token::{literal, take_until};

use super::parameters::ToolSchemas;
use super::utils::{MarkerScanState, parse_buffered_event, safe_text_len_mul, take_until_marker};
use super::{JsonStyle, Result, ToolCallDelta, ToolParser, ToolParserError, ToolParserOutput};
use crate::tool::{StructuralTagBuilder, Tool};

const TOOL_CALL_START: &str = "<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const FUNCTION_START: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER_START: &str = "<parameter=";
const PARAMETER_END: &str = "</parameter>";

/// Model-specific configuration for the shared Qwen Coder grammar.
///
/// Models may vary the tool-call wrapper and parameter newline framing;
/// the inner `<function=...>` / `<parameter=...>` tags are byte-identical.
/// Seed-OSS, for example, wraps the same body in
/// `<seed:tool_call>` / `</seed:tool_call>`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct QwenCoderConfig {
    /// Human-readable parser name used in error messages.
    pub(crate) parser_name: &'static str,
    /// Marker that opens a tool-call block.
    pub(crate) tool_call_start: &'static str,
    pub(crate) first_tool_call_start: &'static str,
    pub(crate) next_tool_call_start: &'static str,
    /// Marker that closes a tool-call block.
    pub(crate) tool_call_end: &'static str,
    /// Consume one template-inserted newline at each parameter value boundary.
    pub(crate) trim_parameter_newlines: bool,
    /// Treat `<function=...>` and `</function>` inside parameter values as
    /// literal text (Qwen4 control-token semantics).
    pub(crate) lenient_inner_tags: bool,
    /// Enable Merlin literal-span rules (`MERLIN_QWEN3_LITERAL_SPANS`).
    pub(crate) literal_spans: bool,
}

const QWEN_CODER_CONFIG: QwenCoderConfig = QwenCoderConfig {
    parser_name: "Qwen Coder",
    tool_call_start: TOOL_CALL_START,
    first_tool_call_start: "\n\n<tool_call>",
    next_tool_call_start: "\n<tool_call>",
    tool_call_end: TOOL_CALL_END,
    trim_parameter_newlines: true,
    lenient_inner_tags: false,
    literal_spans: false,
};

const QWEN4_CONFIG: QwenCoderConfig = QwenCoderConfig {
    parser_name: "Qwen4",
    tool_call_start: TOOL_CALL_START,
    first_tool_call_start: "\n\n<tool_call>",
    next_tool_call_start: "\n<tool_call>",
    tool_call_end: TOOL_CALL_END,
    trim_parameter_newlines: true,
    lenient_inner_tags: true,
    literal_spans: false,
};

type QwenCoderInput<'i> = Partial<&'i str>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum QwenCoderMode {
    Text,
    ToolCall { end_marker_scan: MarkerScanState },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum QwenCoderEvent {
    Text {
        len: usize,
    },
    ToolCallStart,
    ToolCall {
        name: String,
        raw_params: Vec<(String, String)>,
    },
}

/// Tool parser for Qwen Coder XML-style tool calls.
///
/// Example tool call content:
///
/// ```text
/// <tool_call>
/// <function=get_weather>
/// <parameter=location>杭州</parameter>
/// </function>
/// </tool_call>
/// ```
///
/// Arguments are emitted only after a full `tool_call` block is parsed.
///
/// Note: parallel calls are represented as repeated
/// `<tool_call>...</tool_call>` blocks, not as multiple calls inside one tag.
const HEADER_GATE_MAX: usize = 256;

/// Tracks CommonMark code fences, inline backtick spans, mid-line opener
/// suppression, unknown-tool header gating, and unclosed EOF openers
/// (`MERLIN_QWEN3_LITERAL_SPANS`, mirroring `vllm/parser/qwen3.py`).
#[derive(Debug, Clone)]
struct LiteralSpanTracker {
    line_start: bool,
    indent: u8,
    run_char: Option<char>,
    run_len: usize,
    run_at_start: bool,
    fence_char: Option<char>,
    fence_len: usize,
    close_pending: bool,
    tick_len: usize,
    code_open: usize,
    line_has_text: bool,
    state: LiteralSpanState,
}

#[derive(Debug, Clone)]
enum LiteralSpanState {
    Text,
    InlineCodeHold {
        opener_tick: usize,
        cur_tick: usize,
        held: String,
    },
    HeaderGate {
        buf: String,
    },
}

impl Default for LiteralSpanTracker {
    fn default() -> Self {
        Self {
            line_start: true,
            indent: 0,
            run_char: None,
            run_len: 0,
            run_at_start: false,
            fence_char: None,
            fence_len: 0,
            close_pending: false,
            tick_len: 0,
            code_open: 0,
            line_has_text: false,
            state: LiteralSpanState::Text,
        }
    }
}

impl LiteralSpanTracker {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn reset_line_after_tool_call(&mut self) {
        self.line_start = true;
        self.indent = 0;
        self.run_char = None;
        self.run_len = 0;
        self.run_at_start = false;
        self.close_pending = false;
        self.tick_len = 0;
        self.code_open = 0;
        self.line_has_text = false;
        self.state = LiteralSpanState::Text;
    }

    fn end_run(&mut self) {
        let Some(ch) = self.run_char.take() else {
            return;
        };
        let len = std::mem::take(&mut self.run_len);
        let at_start = std::mem::take(&mut self.run_at_start);
        self.line_start = false;
        if len < 3 && ch == '`' {
            self.inline_run(len);
        }
        if len < 3 || !at_start {
            return;
        }
        if self.fence_char.is_none() {
            self.fence_char = Some(ch);
            self.fence_len = len;
        } else if self.fence_char == Some(ch) && len >= self.fence_len {
            self.close_pending = true;
        }
    }

    fn end_tick(&mut self) {
        let len = std::mem::take(&mut self.tick_len);
        if len > 0 {
            self.inline_run(len);
        }
    }

    fn inline_run(&mut self, len: usize) {
        if self.fence_char.is_some() {
            return;
        }
        if self.code_open == 0 {
            self.code_open = len;
        } else if len == self.code_open {
            self.code_open = 0;
        }
    }

    fn track_str(&mut self, text: &str) {
        for ch in text.chars() {
            self.track_char(ch);
        }
    }

    fn track_char(&mut self, ch: char) {
        if let Some(run_ch) = self.run_char {
            if ch == run_ch {
                self.run_len += 1;
                return;
            }
            self.end_run();
        }
        if self.tick_len > 0 {
            if ch == '`' {
                self.tick_len += 1;
                return;
            }
            self.end_tick();
        }
        if ch == '\n' {
            if self.close_pending {
                self.fence_char = None;
                self.fence_len = 0;
            }
            self.close_pending = false;
            self.line_start = true;
            self.indent = 0;
            self.code_open = 0;
            self.line_has_text = false;
            return;
        }
        if self.close_pending && !matches!(ch, ' ' | '\t' | '\r') {
            self.close_pending = false;
        }
        if !ch.is_whitespace() {
            self.line_has_text = true;
        }
        if self.line_start && matches!(ch, '`' | '~') {
            self.run_char = Some(ch);
            self.run_len = 1;
            self.run_at_start = true;
            return;
        }
        if self.line_start && ch == ' ' && self.indent < 3 {
            self.indent += 1;
            return;
        }
        if ch == '`' {
            self.tick_len = 1;
        }
        self.line_start = false;
    }

    fn fence_open(&mut self) -> bool {
        if self.run_char.is_some() {
            self.end_run();
        }
        self.fence_char.is_some()
    }

    fn code_span_open(&mut self) -> bool {
        if self.run_char.is_some() {
            self.end_run();
        }
        if self.tick_len > 0 {
            self.end_tick();
        }
        self.fence_char.is_none() && self.code_open > 0
    }
}

/// Inspect a candidate `<tool_call>` header buffer against offered tool names.
enum HeaderGateDecision<'a> {
    /// Need more characters before deciding.
    Wait,
    /// Complete header naming a tool not in `offered_tools`.
    UnknownTool,
    /// Valid offered header (or non-header body); enter tool-call mode with body.
    EnterToolCall(&'a str),
}

fn check_header_gate<'a>(
    buf: &'a str,
    opener: &str,
    offered_tools: &[String],
) -> HeaderGateDecision<'a> {
    let Some(after_opener) = buf.strip_prefix(opener) else {
        return HeaderGateDecision::EnterToolCall(buf);
    };
    let trimmed = after_opener.trim_start();
    if trimmed.is_empty() {
        return if buf.len() <= HEADER_GATE_MAX {
            HeaderGateDecision::Wait
        } else {
            HeaderGateDecision::EnterToolCall(after_opener)
        };
    }
    if FUNCTION_START.starts_with(trimmed) && trimmed.len() < FUNCTION_START.len() {
        return HeaderGateDecision::Wait;
    }
    let Some(rest) = trimmed.strip_prefix(FUNCTION_START) else {
        // Doesn't begin with `<function=`; let the tool parser handle/fail it.
        return HeaderGateDecision::EnterToolCall(after_opener);
    };
    if let Some(gt) = rest.find('>') {
        let name = rest[..gt].trim();
        if name.contains('<') || name.contains('\n') {
            return HeaderGateDecision::EnterToolCall(after_opener);
        }
        if offered_tools.iter().any(|t| t == name) {
            return HeaderGateDecision::EnterToolCall(after_opener);
        }
        return HeaderGateDecision::UnknownTool;
    }
    if rest.contains('<') || rest.contains('\n') || buf.len() > HEADER_GATE_MAX {
        return HeaderGateDecision::EnterToolCall(after_opener);
    }
    HeaderGateDecision::Wait
}

/// Length of the longest suffix of `text` that is a proper prefix of `marker`.
fn trailing_partial_prefix_len(text: &str, marker: &str) -> usize {
    let max_len = text.len().min(marker.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && marker.starts_with(&text[start..]) {
            return len;
        }
    }
    0
}

pub struct Qwen3CoderToolParser {
    buffer: String,
    mode: QwenCoderMode,
    emitted_tool_count: usize,
    tool_parameters: ToolSchemas,
    offered_tools: Vec<String>,
    literal: LiteralSpanTracker,
    config: QwenCoderConfig,
}

impl Qwen3CoderToolParser {
    /// Create a Qwen Coder tool parser (with literal spans off for upstream compatibility).
    fn new(tools: &[Tool]) -> Self {
        Self::with_config(tools, QWEN_CODER_CONFIG)
    }

    /// Create a Qwen Coder tool parser with explicit `MERLIN_QWEN3_LITERAL_SPANS` mode.
    pub fn with_literal_spans(tools: &[Tool], literal_spans: bool) -> Self {
        Self::with_config(
            tools,
            QwenCoderConfig {
                literal_spans,
                ..QWEN_CODER_CONFIG
            },
        )
    }

    /// Create a parser for a model that reuses the Qwen Coder grammar with a
    /// different tool-call wrapper (e.g. Seed-OSS).
    pub(crate) fn with_config(tools: &[Tool], config: QwenCoderConfig) -> Self {
        Self {
            buffer: String::new(),
            mode: QwenCoderMode::Text,
            emitted_tool_count: 0,
            tool_parameters: ToolSchemas::from_tools(tools),
            offered_tools: tools.iter().map(|t| t.name.clone()).collect(),
            literal: LiteralSpanTracker::default(),
            config,
        }
    }

    /// Apply one parsed Qwen Coder event to parser state and output.
    fn apply_event(&mut self, event: QwenCoderEvent, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            QwenCoderEvent::Text { len: consumed_len } => {
                output.push_text(&self.buffer[..consumed_len]);
            }
            QwenCoderEvent::ToolCallStart => {
                self.mode = QwenCoderMode::ToolCall {
                    end_marker_scan: MarkerScanState::default(),
                };
            }
            QwenCoderEvent::ToolCall { name, raw_params } => {
                self.mode = QwenCoderMode::Text;
                let arguments = self.tool_parameters.convert_params_with_schema(&name, raw_params);
                // The template renders JSON values with Python separators.
                let arguments = JsonStyle::Spaced
                    .to_string(&arguments)
                    .map_err(|error| parsing_failed!("failed to serialize arguments: {}", error))?;

                output.push_call(ToolCallDelta {
                    tool_index: self.emitted_tool_count,
                    name: Some(name),
                    arguments,
                });
                self.emitted_tool_count += 1;
            }
        }
        Ok(())
    }

    fn parse_literal_stream(&mut self, eof: bool, output: &mut ToolParserOutput) -> Result<()> {
        let opener = self.config.tool_call_start;
        let config = self.config;

        loop {
            match &mut self.mode {
                QwenCoderMode::ToolCall { .. } => {
                    match parse_buffered_event(&self.buffer, |input| {
                        parse_next_qwen_coder_event(
                            input,
                            &mut self.mode,
                            config,
                            self.emitted_tool_count > 0,
                        )
                    })? {
                        Some((event, consumed_len)) => {
                            let completed_call = matches!(event, QwenCoderEvent::ToolCall { .. });
                            self.apply_event(event, output)?;
                            self.buffer.drain(..consumed_len);
                            if completed_call {
                                self.literal.reset_line_after_tool_call();
                            }
                        }
                        None => break,
                    }
                }
                QwenCoderMode::Text => {
                    let state = std::mem::replace(&mut self.literal.state, LiteralSpanState::Text);
                    match state {
                        LiteralSpanState::InlineCodeHold {
                            opener_tick,
                            mut cur_tick,
                            mut held,
                        } => {
                            let mut closed_as_literal = false;
                            let mut broke_at_newline = false;
                            let mut consumed = 0;
                            let mut chars = self.buffer.char_indices().peekable();
                            while let Some((idx, ch)) = chars.next() {
                                if ch == '`' {
                                    cur_tick += 1;
                                    held.push(ch);
                                    consumed = idx + ch.len_utf8();
                                    continue;
                                }
                                if cur_tick > 0 && cur_tick == opener_tick {
                                    // Matching closing run ended before `ch`.
                                    output.push_text(&held);
                                    self.literal.track_str(&held);
                                    closed_as_literal = true;
                                    break;
                                }
                                cur_tick = 0;
                                if ch == '\n' {
                                    broke_at_newline = true;
                                    break;
                                }
                                held.push(ch);
                                consumed = idx + ch.len_utf8();
                            }
                            self.buffer.drain(..consumed);
                            if closed_as_literal {
                                self.literal.state = LiteralSpanState::Text;
                                continue;
                            }
                            if broke_at_newline || (eof && cur_tick != opener_tick) {
                                // Not a closed inline span: replay held text
                                // through the non-inline-code path.
                                let after = std::mem::take(&mut self.buffer);
                                let rest = held
                                    .strip_prefix(opener)
                                    .map(str::to_owned)
                                    .unwrap_or(held);
                                if !self.offered_tools.is_empty() {
                                    self.literal.state = LiteralSpanState::HeaderGate {
                                        buf: format!("{opener}{rest}"),
                                    };
                                    self.buffer = after;
                                } else {
                                    self.mode = QwenCoderMode::ToolCall {
                                        end_marker_scan: MarkerScanState::default(),
                                    };
                                    self.buffer = format!("{rest}{after}");
                                }
                                continue;
                            }
                            if eof && cur_tick == opener_tick {
                                output.push_text(&held);
                                self.literal.track_str(&held);
                                self.literal.state = LiteralSpanState::Text;
                                break;
                            }
                            self.literal.state = LiteralSpanState::InlineCodeHold {
                                opener_tick,
                                cur_tick,
                                held,
                            };
                            break;
                        }
                        LiteralSpanState::HeaderGate { mut buf } => {
                            let take_len = if self.buffer.len() + buf.len() <= HEADER_GATE_MAX + 64
                            {
                                self.buffer.len()
                            } else {
                                let max = (HEADER_GATE_MAX + 64).saturating_sub(buf.len());
                                let mut n = max.min(self.buffer.len());
                                while !self.buffer.is_char_boundary(n) {
                                    n -= 1;
                                }
                                n
                            };
                            let slice: String = self.buffer.drain(..take_len).collect();
                            buf.push_str(&slice);

                            match check_header_gate(&buf, opener, &self.offered_tools) {
                                HeaderGateDecision::Wait if !eof => {
                                    self.literal.state = LiteralSpanState::HeaderGate { buf };
                                    break;
                                }
                                HeaderGateDecision::UnknownTool | HeaderGateDecision::Wait => {
                                    // Unknown tool or unclosed header at EOF -> literal text.
                                    output.push_text(&buf);
                                    self.literal.track_str(&buf);
                                    self.literal.state = LiteralSpanState::Text;
                                    continue;
                                }
                                HeaderGateDecision::EnterToolCall(body) => {
                                    let rest = std::mem::take(&mut self.buffer);
                                    let new_buf = format!("{body}{rest}");
                                    self.buffer = new_buf;
                                    self.mode = QwenCoderMode::ToolCall {
                                        end_marker_scan: MarkerScanState::default(),
                                    };
                                    self.literal.state = LiteralSpanState::Text;
                                    continue;
                                }
                            }
                        }
                        LiteralSpanState::Text => {
                            if self.buffer.is_empty() {
                                break;
                            }
                            if let Some(pos) = self.buffer.find(opener) {
                                if pos > 0 {
                                    let prefix: String = self.buffer.drain(..pos).collect();
                                    output.push_text(&prefix);
                                    self.literal.track_str(&prefix);
                                }
                                // `self.buffer` now starts with `opener`.
                                let in_fence = self.literal.fence_open();
                                let in_code = self.literal.code_span_open();
                                let mid_line = self.literal.line_has_text;
                                if in_fence {
                                    let lit: String = self.buffer.drain(..opener.len()).collect();
                                    output.push_text(&lit);
                                    self.literal.track_str(&lit);
                                    continue;
                                }
                                if in_code {
                                    let lit: String = self.buffer.drain(..opener.len()).collect();
                                    let opener_tick = self.literal.code_open;
                                    self.literal.state = LiteralSpanState::InlineCodeHold {
                                        opener_tick,
                                        cur_tick: 0,
                                        held: lit,
                                    };
                                    continue;
                                }
                                if mid_line {
                                    let lit: String = self.buffer.drain(..opener.len()).collect();
                                    output.push_text(&lit);
                                    self.literal.track_str(&lit);
                                    continue;
                                }
                                if !self.offered_tools.is_empty() {
                                    let lit: String = self.buffer.drain(..opener.len()).collect();
                                    self.literal.state = LiteralSpanState::HeaderGate { buf: lit };
                                    continue;
                                }
                                self.buffer.drain(..opener.len());
                                self.mode = QwenCoderMode::ToolCall {
                                    end_marker_scan: MarkerScanState::default(),
                                };
                                continue;
                            }

                            let hold = if eof {
                                0
                            } else {
                                trailing_partial_prefix_len(&self.buffer, opener)
                            };
                            let emit_len = self.buffer.len() - hold;
                            if emit_len == 0 {
                                break;
                            }
                            let emit: String = self.buffer.drain(..emit_len).collect();
                            output.push_text(&emit);
                            self.literal.track_str(&emit);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn reset(&mut self) -> String {
        self.mode = QwenCoderMode::Text;
        self.emitted_tool_count = 0;
        self.literal.reset();
        std::mem::take(&mut self.buffer)
    }
}

impl ToolParser for Qwen3CoderToolParser {
    fn create(tools: &[Tool], _tokenizer: DynTokenizer) -> Result<Box<dyn ToolParser>>
    where
        Self: Sized + 'static,
    {
        Ok(Box::new(Self::new(tools)))
    }

    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        Some(xgrammar_structural_tag::Model::Qwen3Coder.builder())
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.push_str(&chunk.text);
        if self.config.literal_spans {
            return self.parse_literal_stream(false, output);
        }
        let config = self.config;

        while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer, |input| {
            parse_next_qwen_coder_event(input, &mut self.mode, config, self.emitted_tool_count > 0)
        })? {
            self.apply_event(event, output)?;
            self.buffer.drain(..consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        if self.config.literal_spans {
            self.parse_literal_stream(true, &mut output)?;
            if matches!(self.mode, QwenCoderMode::ToolCall { .. }) {
                // Unclosed opener at EOF stays literal text under MERLIN_QWEN3_LITERAL_SPANS.
                output.push_text(self.config.tool_call_start);
                output.push_text(&self.buffer);
                self.buffer.clear();
            } else if !self.buffer.is_empty() {
                output.push_text(&self.buffer);
                self.buffer.clear();
            }
            let _ = self.reset();
            return Ok(output);
        }
        if !self.buffer.is_empty() {
            if matches!(self.mode, QwenCoderMode::ToolCall { .. })
                || self.buffer.starts_with(self.config.tool_call_start)
            {
                return Err(ToolParserError::IncompleteToolCall {
                    parser: self.config.parser_name,
                });
            }
            output.push_text(&self.buffer);
        }
        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> String {
        Qwen3CoderToolParser::reset(self)
    }
}

/// Tool parser for Qwen4 XML-style tool calls.
///
/// Shares the Qwen3 Coder `<tool_call>` / `<function=...>` / `<parameter=...>`
/// framing, except that `<function=...>` and `</function>` inside parameter
/// values (e.g. heredocs or docs quoting a tool call) stay literal text and
/// only `</tool_call>` closes the call (matching `vllm/parser/qwen4.py`).
pub struct Qwen4ToolParser {
    inner: Qwen3CoderToolParser,
}

impl Qwen4ToolParser {
    /// Create a Qwen4 tool parser (with literal spans off for upstream compatibility).
    fn new(tools: &[Tool]) -> Self {
        Self {
            inner: Qwen3CoderToolParser::with_config(tools, QWEN4_CONFIG),
        }
    }

    /// Create a Qwen4 tool parser with explicit `MERLIN_QWEN3_LITERAL_SPANS` mode.
    pub fn with_literal_spans(tools: &[Tool], literal_spans: bool) -> Self {
        Self {
            inner: Qwen3CoderToolParser::with_config(
                tools,
                QwenCoderConfig {
                    literal_spans,
                    ..QWEN4_CONFIG
                },
            ),
        }
    }
}

impl ToolParser for Qwen4ToolParser {
    fn create(tools: &[Tool], _tokenizer: DynTokenizer) -> Result<Box<dyn ToolParser>>
    where
        Self: Sized + 'static,
    {
        Ok(Box::new(Self::new(tools)))
    }

    /// Qwen4 checkpoints mark `<tool_call>` and `</tool_call>` as tokenizer
    /// special tokens (`special = true`), which `skip_special_tokens = true`
    /// would drop before the parser sees them.
    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        Some(xgrammar_structural_tag::Model::Qwen3Coder.builder())
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.inner.parse_into(chunk, output)
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        self.inner.finish()
    }

    fn reset(&mut self) -> String {
        self.inner.reset()
    }
}

/// Parse a Qwen Coder event for the current parser mode.
fn parse_next_qwen_coder_event(
    input: &mut QwenCoderInput<'_>,
    mode: &mut QwenCoderMode,
    config: QwenCoderConfig,
    after_tool_call: bool,
) -> ModalResult<QwenCoderEvent> {
    match mode {
        QwenCoderMode::Text => parse_text_event(input, config, after_tool_call),
        QwenCoderMode::ToolCall { end_marker_scan } => {
            tool_call_event(input, end_marker_scan, config)
        }
    }
}

/// Parse a text-mode Qwen Coder event.
fn parse_text_event(
    input: &mut QwenCoderInput<'_>,
    config: QwenCoderConfig,
    after_tool_call: bool,
) -> ModalResult<QwenCoderEvent> {
    let framed_start = if after_tool_call {
        config.next_tool_call_start
    } else {
        config.first_tool_call_start
    };
    alt((
        alt((literal(framed_start), literal(config.tool_call_start)))
            .value(QwenCoderEvent::ToolCallStart),
        |input: &mut QwenCoderInput<'_>| {
            safe_text_len_mul(input, &[framed_start, config.tool_call_start])
                .map(|len| QwenCoderEvent::Text { len })
        },
    ))
    .parse_next(input)
}

/// Parse a complete Qwen Coder tool call.
fn tool_call_event(
    input: &mut QwenCoderInput<'_>,
    end_marker_scan: &mut MarkerScanState,
    config: QwenCoderConfig,
) -> ModalResult<QwenCoderEvent> {
    let (body,) = seq!(
        _: ws0,
        take_until_marker(config.tool_call_end, end_marker_scan),
        _: literal(config.tool_call_end),
    )
    .parse_next(input)?;

    parse_tool_call_body(
        body,
        config.trim_parameter_newlines,
        config.lenient_inner_tags,
    )
}

/// Parse a Qwen Coder function block.
fn function_event(input: &mut &str, trim_parameter_newlines: bool) -> ModalResult<QwenCoderEvent> {
    let (name, raw_params) = seq!(
        _: literal(FUNCTION_START),
        take_until(1.., ">"),
        _: ">",
        _: ws0,
        repeat(0.., terminated(|input: &mut &str| parameter(input, trim_parameter_newlines), ws0)),
        _: literal(FUNCTION_END),
    )
    .parse_next(input)?;

    Ok(QwenCoderEvent::ToolCall {
        name: name.to_string(),
        raw_params,
    })
}

/// Parse a Qwen Coder parameter block.
fn parameter(input: &mut &str, trim_newlines: bool) -> ModalResult<(String, String)> {
    let (name, value) = seq!(
        _: literal(PARAMETER_START),
        take_until(1.., ">"),
        _: ">",
        take_until(0.., PARAMETER_END),
        _: literal(PARAMETER_END),
    )
    .parse_next(input)?;

    let value = if trim_newlines {
        trim_one_wrapping_newline(value)
    } else {
        value
    };
    Ok((name.to_string(), value.to_string()))
}

/// Parse a Qwen Coder tool-call body.
fn parse_tool_call_body(
    body: &str,
    trim_parameter_newlines: bool,
    lenient_inner_tags: bool,
) -> ModalResult<QwenCoderEvent> {
    if lenient_inner_tags {
        return parse_lenient_tool_call_body(body, trim_parameter_newlines);
    }
    let mut input = body;
    delimited(
        ws0,
        |input: &mut &str| function_event(input, trim_parameter_newlines),
        (ws0, eof),
    )
    .parse_next(&mut input)
}

/// Parse a Qwen4 tool-call body where `<function=...>` and `</function>` inside
/// parameter values are literal text (matching `vllm/parser/qwen4.py`).
///
/// The call's own closer `</function>` is stripped from the end of the body
/// before scanning parameters, and a `</parameter>` closes a parameter only
/// when followed by whitespace and either another `<parameter=` or the end of
/// the body.
fn parse_lenient_tool_call_body(
    body: &str,
    trim_parameter_newlines: bool,
) -> ModalResult<QwenCoderEvent> {
    let fail = || winnow::error::ErrMode::Backtrack(winnow::error::ContextError::new());

    let trimmed = body.trim();
    let after_fn_start = trimmed.strip_prefix(FUNCTION_START).ok_or_else(fail)?;
    let (name, rest) = after_fn_start.split_once('>').ok_or_else(fail)?;
    if name.is_empty() {
        return Err(fail());
    }

    let rest = rest.trim_end();
    let rest = rest.strip_suffix(FUNCTION_END).unwrap_or(rest);
    let mut rest = rest.trim_start();
    let mut raw_params = Vec::new();

    while !rest.is_empty() {
        let after_param_start = rest.strip_prefix(PARAMETER_START).ok_or_else(fail)?;
        let (param_name, after_open) = after_param_start.split_once('>').ok_or_else(fail)?;
        if param_name.is_empty() {
            return Err(fail());
        }

        let Some((close_pos, _)) = after_open.match_indices(PARAMETER_END).find(|(pos, _)| {
            let tail = after_open[pos + PARAMETER_END.len()..].trim_start();
            tail.is_empty() || tail.starts_with(PARAMETER_START)
        }) else {
            return Err(fail());
        };

        let raw_value = &after_open[..close_pos];
        let value = if trim_parameter_newlines {
            trim_one_wrapping_newline(raw_value)
        } else {
            raw_value
        };
        raw_params.push((param_name.to_string(), value.to_string()));
        rest = after_open[close_pos + PARAMETER_END.len()..].trim_start();
    }

    Ok(QwenCoderEvent::ToolCall {
        name: name.to_string(),
        raw_params,
    })
}

/// Trim a single leading and trailing newline from a parameter value.
fn trim_one_wrapping_newline(value: &str) -> &str {
    let value = value.strip_prefix('\n').unwrap_or(value);
    value.strip_suffix('\n').unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};
    use thiserror_ext::AsReport;

    use super::{Qwen3CoderToolParser, Tool, ToolParser};
    use crate::tool::test_utils::{collect_stream, split_by_chars, test_tools};
    use crate::tool::tests::assert_tool_framing_preserves_body_whitespace;
    use crate::tool::{ToolParserOutput, ToolParserTestExt as _};

    fn build_tool_call(function_name: &str, params: &[(&str, &str)]) -> String {
        let params = params
            .iter()
            .map(|(name, value)| format!("<parameter={name}>{value}</parameter>"))
            .collect::<Vec<_>>()
            .join("\n");
        format!("<tool_call>\n<function={function_name}>\n{params}\n</function>\n</tool_call>")
    }

    #[test]
    fn qwen_coder_exposes_structural_tag_builder() {
        let parser = Qwen3CoderToolParser::new(&test_tools());

        assert!(parser.structural_tag_builder().is_some());
    }

    #[test]
    fn qwen_coder_parse_complete_without_tool_call_keeps_text() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser.parse_complete("Hello, world!").unwrap();

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_parse_complete_extracts_single_tool_call() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_complete(&build_tool_call(
                "get_weather",
                &[("location", "SF"), ("date", "2026-04-29")],
            ))
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "location": "SF",
                "date": "2026-04-29"
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_prefix_text() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = format!(
            "Thinking... {}",
            build_tool_call("get_weather", &[("location", "NYC")])
        );
        let output = parser.parse_complete(&output).unwrap();

        assert_eq!(output.normal_text(), "Thinking... ");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn qwen_coder_parse_complete_converts_schema_types() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_complete(&build_tool_call(
                "convert",
                &[
                    ("whole", "5.0"),
                    ("flag", "true"),
                    ("payload", r#"{"nested":true}"#),
                    ("items", "[1,2]"),
                    ("empty", "42"),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "whole": 5.0,
                "flag": true,
                "payload": { "nested": true },
                "items": [1, 2],
                "empty": "42",
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_extracts_empty_arguments() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser.parse_complete(&build_tool_call("get_weather", &[])).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({})
        );
    }

    #[test]
    fn qwen_coder_parse_complete_handles_upstream_multiline_typed_params() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_complete(
                "<tool_call>\n\
                 <function=calculate_area>\n\
                 <parameter=shape>\n\
                 rectangle\n\
                 </parameter>\n\
                 <parameter=dimensions>\n\
                 {\"width\": 10,\n\
                  \"height\": 20}\n\
                 </parameter>\n\
                 <parameter=precision>\n\
                 2\n\
                 </parameter>\n\
                 </function>\n\
                 </tool_call>",
            )
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("calculate_area"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "shape": "rectangle",
                "dimensions": { "width": 10, "height": 20 },
                "precision": 2,
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_handles_nested_json_parameter() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_complete(&build_tool_call(
                "convert",
                &[(
                    "payload",
                    r#"{"nested":{"value":[1,2,3],"child":{"enabled":true}}}"#,
                )],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "payload": {
                    "nested": {
                        "value": [1, 2, 3],
                        "child": { "enabled": true },
                    },
                },
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_xml_like_parameter_values() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_complete(&build_tool_call(
                "process",
                &[
                    (
                        "html_content",
                        r#"<div class="test"><span>Hello</span></div>"#,
                    ),
                    ("xml_snippet", r#"<root><child attr="value"/></root>"#),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "html_content": r#"<div class="test"><span>Hello</span></div>"#,
                "xml_snippet": r#"<root><child attr="value"/></root>"#,
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_raw_closing_tag_text_in_parameter_value() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_complete(&build_tool_call(
                "get_weather",
                &[
                    (
                        "location",
                        "杭州 &lt;/parameter&gt;&lt;/function&gt;&lt;/tool_call&gt;",
                    ),
                    ("date", "2026-05-08"),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "location": "杭州 &lt;/parameter&gt;&lt;/function&gt;&lt;/tool_call&gt;",
                "date": "2026-05-08",
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_does_not_double_encode_anyof_object() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_complete(&build_tool_call(
                "update_record",
                &[("data", r#"{"key":"value","count":42}"#)],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "data": { "key": "value", "count": 42 },
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_resolves_schema_references() {
        let tools = [Tool {
            name: "plan_trip".to_string(),
            description: None,
            parameters: json!({
                "$defs": {
                    "Place": { "type": "object", "properties": { "city": { "type": "string" } } },
                    "Days": { "type": "integer" }
                },
                "type": "object",
                "properties": {
                    "place": { "$ref": "#/$defs/Place" },
                    "days": { "$ref": "#/$defs/Days" }
                }
            }),
            strict: None,
            defer_loading: None,
        }];
        let mut parser = Qwen3CoderToolParser::new(&tools);
        let output = parser
            .parse_complete(&build_tool_call(
                "plan_trip",
                &[("place", "\n{\"city\": \"Paris\"}\n"), ("days", "\n3\n")],
            ))
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "place": { "city": "Paris" }, "days": 3 })
        );
    }

    #[test]
    fn qwen_coder_streaming_extracts_single_tool_call() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = collect_stream(
            &mut parser,
            &[
                "<tool_call>\n",
                "<function=get_weather>\n",
                "<parameter=location>SF</parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
        );

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_preserves_prefix_text() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = collect_stream(
            &mut parser,
            &[
                "Thinking... ",
                "<tool_call>\n",
                "<function=get_weather>\n",
                "<parameter=location>SF</parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
        );

        assert_eq!(output.normal_text(), "Thinking... ");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn qwen_coder_streaming_without_tool_call_emits_text_incrementally() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = collect_stream(&mut parser, &["Hello, ", "world!"]);

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_streaming_extracts_multiple_tool_calls_in_order() {
        let text = format!(
            "{}\n{}",
            build_tool_call("get_weather", &[("location", "SF")]),
            build_tool_call("get_weather", &[("location", "NYC")])
        );
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = collect_stream(&mut parser, &[&text]);

        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[1].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(output.calls()[1].tool_index, 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({ "location": "NYC" })
        );
    }

    #[test]
    fn qwen_coder_streaming_preserves_text_between_tool_calls() {
        let text = format!(
            "I'll check two cities.{}Between calls.{}Done.",
            build_tool_call("get_weather", &[("city", "Dallas"), ("state", "TX")]),
            build_tool_call("get_weather", &[("city", "Orlando"), ("state", "FL")])
        );
        let chunks = split_by_chars(&text, 5);
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(
            output.normal_text(),
            "I'll check two cities.Between calls.Done."
        );
        assert_eq!(output.calls().len(), 2);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Dallas", "state": "TX" })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({ "city": "Orlando", "state": "FL" })
        );
    }

    #[test]
    fn qwen_coder_streaming_handles_start_token_split_across_chunks() {
        let text = build_tool_call("get_weather", &[("location", "SF")]);
        let chunks = split_by_chars(&text, 3);
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_handles_end_token_split_across_chunks() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_chunk(
                "<tool_call>\n\
                 <function=get_weather>\n\
                 <parameter=location>SF</parameter>\n\
                 </function>\n\
                 </tool",
            )
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert!(output.calls().is_empty());

        let mut output = output;
        output.append(parser.parse_chunk("_call>").unwrap());
        output.append(parser.finish().unwrap());
        let output = output.coalesce();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_buffers_long_body_until_end_marker() {
        let long_location = format!("SF-{}", "x".repeat(8192));
        let text = build_tool_call("get_weather", &[("location", &long_location)]);
        let split_at = text.len() - "_call>".len();
        let (body_with_partial_end, end_suffix) = text.split_at(split_at);
        let chunks = split_by_chars(body_with_partial_end, 31);
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let mut output = ToolParserOutput::default();

        assert_eq!(end_suffix, "_call>");

        for chunk in chunks {
            let chunk_output = parser.parse_chunk(chunk).unwrap();
            assert!(chunk_output.normal_text().is_empty());
            assert!(chunk_output.calls().is_empty());
            output.append(chunk_output);
        }

        output.append(parser.parse_chunk(end_suffix).unwrap());
        output.append(parser.finish().unwrap());
        let output = output.coalesce();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": long_location })
        );
    }

    #[test]
    fn qwen_coder_streaming_does_not_emit_incomplete_tool_call() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_finish_fails_incomplete_tool_call() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();

        assert!(parser.finish().is_err());
    }

    #[test]
    fn qwen_coder_malformed_tool_call_fails_fast() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let error = parser.parse_chunk("<tool_call>\n<bad>\n</tool_call>").unwrap_err();

        expect![[r#"tool parser parsing failed: near "\n<bad>\n</tool_call>": "#]]
            .assert_eq(&error.to_report_string());
    }

    #[test]
    fn qwen_coder_missing_parameter_end_fails_fast_after_function_end() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let error = parser
            .parse_chunk(
                "<tool_call>\n<function=get_weather>\n<parameter=location>SF</function>\n</tool_call>",
            )
            .unwrap_err();

        expect![[r#"tool parser parsing failed: near "\n<function=get_weather>\n<parameter=location>SF</function>\n</tool_call>": "#]].assert_eq(&error.to_report_string());
    }

    #[test]
    fn qwen_coder_parse_function_body_trims_one_wrapping_newline() {
        let mut parser = Qwen3CoderToolParser::new(&test_tools());
        let output = parser
            .parse_complete(
                "<tool_call>\n<function=get_weather>\n<parameter=location>\nHangzhou\n</parameter>\n</function>\n</tool_call>",
            )
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "Hangzhou" })
        );
    }

    #[test]
    fn tool_framing_preserves_body_whitespace_across_chunk_boundaries() {
        assert_tool_framing_preserves_body_whitespace::<Qwen3CoderToolParser>(
            "\n\n",
            "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
        );
    }

    #[test]
    fn qwen4_preserves_literal_function_end_in_parameter_value() {
        let mut parser = super::Qwen4ToolParser::new(&test_tools());
        let heredoc = "cat <<'EOF'\n</function>\nEOF";
        let output = parser
            .parse_complete(&build_tool_call("run_bash", &[("cmd", heredoc)]))
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("run_bash"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "cmd": heredoc })
        );
    }

    #[test]
    fn qwen4_preserves_quoted_nested_tool_call_with_following_param() {
        let quoted = "<function=inner>\n<parameter=x>\n1\n</parameter>\n</function>";
        let text = build_tool_call("write_doc", &[("body", quoted), ("path", "doc.md")]);
        let mut parser = super::Qwen4ToolParser::new(&test_tools());
        let output = parser.parse_complete(&text).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("write_doc"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "body": quoted, "path": "doc.md" })
        );
    }

    #[test]
    fn qwen4_preserves_quoted_nested_tool_call_as_sole_param() {
        let quoted = "<function=inner>\n<parameter=x>\n1\n</parameter>\n</function>";
        let text = build_tool_call("write_doc", &[("body", quoted)]);
        let mut parser = super::Qwen4ToolParser::new(&test_tools());
        let output = parser.parse_complete(&text).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "body": quoted })
        );
    }

    #[test]
    fn qwen4_streaming_heredoc_split_across_chunks() {
        let heredoc = "cat <<'EOF'\n<function=fake>\n<parameter=a>1</parameter>\n</function>\nEOF";
        let text = build_tool_call("run_bash", &[("cmd", heredoc), ("timeout", "30")]);
        let chunks = split_by_chars(&text, 5);
        let mut parser = super::Qwen4ToolParser::new(&test_tools());
        let output = collect_stream(&mut parser, &chunks);

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "cmd": heredoc, "timeout": "30" })
        );
    }

    #[test]
    fn qwen4_malformed_and_incomplete_calls_fail() {
        let mut parser = super::Qwen4ToolParser::new(&test_tools());
        assert!(parser.parse_chunk("<tool_call>\n<bad>\n</tool_call>").is_err());

        let mut parser = super::Qwen4ToolParser::new(&test_tools());
        parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();
        assert!(parser.finish().is_err());
    }

    #[test]
    fn qwen4_preserves_special_tokens_unlike_qwen3_coder() {
        let qwen3_coder = super::Qwen3CoderToolParser::new(&test_tools());
        let qwen4 = super::Qwen4ToolParser::new(&test_tools());

        assert!(!qwen3_coder.preserve_special_tokens());
        assert!(qwen4.preserve_special_tokens());
    }

    #[test]
    fn literal_spans_keep_code_fences_literal_and_parse_after_close() {
        let call = build_tool_call("get_weather", &[("location", "SF")]);
        for fence in ["```", "````", "~~~"] {
            let text = format!("{fence}\n{call}\n{fence}\n{call}");
            for chunk_size in [text.len(), 3, 1] {
                let chunks = split_by_chars(&text, chunk_size);
                let mut q3 = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
                let out3 = collect_stream(&mut q3, &chunks);
                assert_eq!(out3.calls().len(), 1, "q3 fence={fence} chunk={chunk_size}");
                assert_eq!(out3.calls()[0].name.as_deref(), Some("get_weather"));
                assert!(out3.normal_text().contains(&call), "q3 text missing fenced call");

                let mut q4 = super::Qwen4ToolParser::with_literal_spans(&test_tools(), true);
                let out4 = collect_stream(&mut q4, &chunks);
                assert_eq!(out4.calls().len(), 1, "q4 fence={fence} chunk={chunk_size}");
                assert!(out4.normal_text().contains(&call));
            }
        }
    }

    #[test]
    fn literal_spans_keep_unclosed_code_fence_literal() {
        let call = build_tool_call("get_weather", &[("location", "NYC")]);
        let text = format!("Example:\n```xml\n{call}\n");
        let mut parser = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
        let out = collect_stream(&mut parser, &split_by_chars(&text, 2));
        assert!(out.calls().is_empty());
        assert_eq!(out.normal_text(), text);
    }

    #[test]
    fn literal_spans_handle_inline_backtick_spans_across_chunks() {
        let call = build_tool_call("get_weather", &[("location", "SF")]);
        for ticks in ["`", "``"] {
            let text = format!("{ticks}<tool_call>{ticks} is the tag.\n{call}");
            for chunk_size in [text.len(), 3, 1] {
                let mut parser = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
                let out = collect_stream(&mut parser, &split_by_chars(&text, chunk_size));
                assert_eq!(out.calls().len(), 1, "ticks={ticks} chunk={chunk_size}");
                assert_eq!(
                    out.normal_text(),
                    format!("{ticks}<tool_call>{ticks} is the tag.\n")
                );
            }
        }

        // Unclosed backtick before newline releases the opener as a real tool call.
        let unclosed = format!("`<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>\n</function>\n</tool_call>");
        let mut parser = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
        let out = collect_stream(&mut parser, &split_by_chars(&unclosed, 2));
        assert_eq!(out.calls().len(), 1);
        assert_eq!(out.normal_text(), "`");
    }

    #[test]
    fn literal_spans_suppress_mid_line_openers_and_allow_line_start_and_back_to_back() {
        let call = build_tool_call("get_weather", &[("location", "LA")]);
        let mid_line = format!("Use {call}");
        let mut parser = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
        let out = collect_stream(&mut parser, &split_by_chars(&mid_line, 3));
        assert!(out.calls().is_empty());
        assert_eq!(out.normal_text(), mid_line);

        let line_start = format!("Intro.\n{call}{call}");
        let mut parser = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
        let out = collect_stream(&mut parser, &split_by_chars(&line_start, 3));
        assert_eq!(out.calls().len(), 2);
        assert_eq!(out.normal_text(), "Intro.\n");
    }

    #[test]
    fn literal_spans_gate_unknown_tools_and_keep_unclosed_eof_literal() {
        let unknown = build_tool_call("not_offered", &[("x", "1")]);
        for chunk_size in [unknown.len(), 2, 1] {
            let mut parser = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
            let out = collect_stream(&mut parser, &split_by_chars(&unknown, chunk_size));
            assert!(out.calls().is_empty());
            assert_eq!(out.normal_text(), unknown);
        }

        // Unclosed opener at EOF stays literal text with literal_spans=true...
        let incomplete = "<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>";
        let mut q3_on = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
        let out = collect_stream(&mut q3_on, &[incomplete]);
        assert!(out.calls().is_empty());
        assert_eq!(out.normal_text(), incomplete);

        let mut q4_on = super::Qwen4ToolParser::with_literal_spans(&test_tools(), true);
        let out = collect_stream(&mut q4_on, &[incomplete]);
        assert!(out.calls().is_empty());
        assert_eq!(out.normal_text(), incomplete);

        // ...and still errors when literal_spans=false (MERLIN_QWEN3_LITERAL_SPANS=0).
        let mut q3_off = Qwen3CoderToolParser::with_literal_spans(&test_tools(), false);
        q3_off.parse_chunk(incomplete).unwrap();
        assert!(q3_off.finish().is_err());

        // With literal_spans=false, fenced and mid-line calls are parsed as before.
        let fenced = format!("```\n{}\n```", build_tool_call("get_weather", &[("location", "SF")]));
        let mut q3_off = Qwen3CoderToolParser::with_literal_spans(&test_tools(), false);
        let out = collect_stream(&mut q3_off, &[&fenced]);
        assert_eq!(out.calls().len(), 1);
    }

    #[test]
    fn literal_spans_reset_clears_fence_and_line_state() {
        let call = build_tool_call("get_weather", &[("location", "SF")]);
        let mut parser = Qwen3CoderToolParser::with_literal_spans(&test_tools(), true);
        let _ = parser.parse_chunk("```unclosed\nmid line ").unwrap();
        let _ = parser.reset();
        let out = collect_stream(&mut parser, &[&call]);
        assert_eq!(out.calls().len(), 1);
        assert!(out.normal_text().is_empty());
    }
}
