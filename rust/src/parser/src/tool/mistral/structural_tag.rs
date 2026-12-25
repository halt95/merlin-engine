// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Structural-tag grammar builder for Mistral v11+/v13+/v15 tool calls.

use serde_json::json;
use xgrammar_structural_tag::Result;
use xgrammar_structural_tag::builders::{StructuralTagBuilder, StructuralTagContext};
use xgrammar_structural_tag::format::{
    Format, StructuralTag, TokenDispatchFormat, TokenFormat, TokenValue,
};
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam};

/// Token-aware structural-tag builder for `[TOOL_CALLS]name[ARGS]{...}` calls.
///
/// Uses `Format::Token(TokenValue::Id(...))` and `Format::TokenDispatch` so
/// XGrammar enforces the actual control-token IDs for `[TOOL_CALLS]` and
/// `[ARGS]` rather than ordinary ASCII spellings.
#[derive(Debug, Clone, Copy)]
pub(super) struct MistralStructuralTagBuilder {
    tool_calls_id: u32,
    args_id: u32,
}

impl MistralStructuralTagBuilder {
    pub(super) fn new(tool_calls_id: u32, args_id: u32) -> Self {
        Self {
            tool_calls_id,
            args_id,
        }
    }

    fn token(id: u32) -> Format {
        Format::Token(TokenFormat {
            token: TokenValue::Id(id.into()),
        })
    }

    fn tool_arg_schema(tool: &FunctionToolParam) -> Format {
        if tool.function.strict == Some(true) {
            let schema = tool
                .function
                .parameters
                .clone()
                .unwrap_or_else(|| json!({"type": "object"}));
            Format::json_schema(schema)
        } else {
            Format::json_schema(json!({"type": "object"}))
        }
    }

    fn call_body(&self, tool: &FunctionToolParam) -> Format {
        Format::sequence(vec![
            Format::const_string(&tool.function.name),
            Self::token(self.args_id),
            Self::tool_arg_schema(tool),
        ])
    }

    fn any_call_body(&self, tools: &[FunctionToolParam]) -> Format {
        let mut bodies = tools.iter().map(|t| self.call_body(t)).collect::<Vec<_>>();
        if bodies.len() == 1 {
            bodies.pop().unwrap()
        } else {
            Format::or(bodies)
        }
    }

    fn full_call(&self, body: Format) -> Format {
        Format::sequence(vec![Self::token(self.tool_calls_id), body])
    }
}

impl StructuralTagBuilder for MistralStructuralTagBuilder {
    fn build(&self, ctx: StructuralTagContext<'_>) -> Result<StructuralTag> {
        let format = match ctx.tool_choice {
            BuilderToolChoice::Auto if ctx.function_tools.is_empty() => Format::any_text(),
            BuilderToolChoice::Auto => {
                let tail = if !ctx.options.parallel_tool_calls {
                    self.any_call_body(ctx.function_tools)
                } else {
                    Format::sequence(vec![
                        self.any_call_body(ctx.function_tools),
                        Format::star(self.full_call(self.any_call_body(ctx.function_tools))),
                    ])
                };
                Format::TokenDispatch(TokenDispatchFormat {
                    rules: vec![(TokenValue::Id(self.tool_calls_id.into()), tail)],
                    r#loop: false,
                    exclude_tokens: vec![],
                })
            }
            BuilderToolChoice::Forced => self.full_call(self.call_body(&ctx.function_tools[0])),
            BuilderToolChoice::Required => {
                let call = self.full_call(self.any_call_body(ctx.function_tools));
                if !ctx.options.parallel_tool_calls {
                    call
                } else {
                    Format::plus(call)
                }
            }
        };
        Ok(StructuralTag::new(format))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use xgrammar_structural_tag::builders::StructuralTagOptions;
    use xgrammar_structural_tag::format::{Format, TokenValue};
    use xgrammar_structural_tag::tool::{AllowedToolRef, AllowedToolsMode, NamedToolChoiceFunction};
    use xgrammar_structural_tag::{
        FunctionDefinition, FunctionToolParam, ToolChoice, ToolParam, build_structural_tag,
    };

    use super::MistralStructuralTagBuilder;
    use crate::output_grammar::apply_strict_ws_cap;

    const TOOL_CALLS_ID: u32 = 9;
    const ARGS_ID: u32 = 32;

    fn builder() -> MistralStructuralTagBuilder {
        MistralStructuralTagBuilder::new(TOOL_CALLS_ID, ARGS_ID)
    }

    fn tool(name: &str, parameters: Value, strict: bool) -> ToolParam {
        ToolParam::Function(FunctionToolParam::new(
            FunctionDefinition::new(name)
                .with_parameters(parameters)
                .with_strict(strict),
        ))
    }

    fn weather_schema() -> Value {
        json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"],
            "additionalProperties": false
        })
    }

    fn build(
        tools: &[ToolParam],
        choice: ToolChoice,
        parallel_tool_calls: bool,
    ) -> Format {
        build_structural_tag(
            builder(),
            tools,
            choice,
            StructuralTagOptions::default()
                .with_reasoning(false)
                .with_parallel_tool_calls(parallel_tool_calls),
        )
        .unwrap()
        .format
    }

    #[test]
    fn auto_uses_non_looping_token_dispatch_and_respects_parallel_flag() {
        let tools = [
            tool("get_weather", weather_schema(), true),
            tool("lookup", json!({"type": "object", "properties": {"q": {"type": "string"}}}), false),
        ];

        let parallel = build(&tools, ToolChoice::auto(), true);
        let Format::TokenDispatch(disp) = &parallel else {
            panic!("expected TokenDispatch, got {parallel:?}");
        };
        assert!(!disp.r#loop);
        assert_eq!(disp.rules.len(), 1);
        assert_eq!(disp.rules[0].0, TokenValue::Id(TOOL_CALLS_ID.into()));
        let Format::Sequence(seq) = &disp.rules[0].1 else {
            panic!("expected sequence tail for parallel=true");
        };
        assert_eq!(seq.elements.len(), 2);
        assert!(matches!(seq.elements[1], Format::Star(_)));

        // Strict tool keeps its schema; non-strict falls back to bare object schema.
        let serialized = serde_json::to_value(&seq.elements[0]).unwrap();
        let alts = serialized["elements"].as_array().unwrap();
        assert_eq!(alts[0]["elements"][2]["json_schema"], weather_schema());
        assert_eq!(alts[1]["elements"][2]["json_schema"], json!({"type": "object"}));

        let single = build(&tools, ToolChoice::auto(), false);
        let Format::TokenDispatch(single_disp) = &single else {
            panic!("expected TokenDispatch");
        };
        assert!(matches!(single_disp.rules[0].1, Format::Or(_)));
    }

    #[test]
    fn auto_with_empty_tools_allows_any_text() {
        let format = build(&[], ToolChoice::auto(), true);
        assert!(matches!(format, Format::AnyText(_)));
    }

    #[test]
    fn required_and_forced_emit_exact_control_token_sequences() {
        let tools = [
            tool("get_weather", weather_schema(), true),
            tool("add", json!({"type": "object"}), false),
        ];

        let req_parallel = build(&tools, ToolChoice::required(), true);
        assert!(matches!(req_parallel, Format::Plus(_)));

        let req_single = build(&tools, ToolChoice::required(), false);
        let Format::Sequence(seq) = &req_single else {
            panic!("expected Sequence for required parallel=false");
        };
        assert_eq!(seq.elements.len(), 2);
        assert_eq!(
            serde_json::to_value(&seq.elements[0]).unwrap(),
            json!({"type": "token", "token": TOOL_CALLS_ID})
        );

        let forced = build(&tools, ToolChoice::function("get_weather"), true);
        let json_val = serde_json::to_value(&forced).unwrap();
        assert_eq!(json_val["type"], "sequence");
        assert_eq!(json_val["elements"][0], json!({"type": "token", "token": TOOL_CALLS_ID}));
        let body = &json_val["elements"][1]["elements"];
        assert_eq!(body[0], json!({"type": "const_string", "value": "get_weather"}));
        assert_eq!(body[1], json!({"type": "token", "token": ARGS_ID}));
        assert_eq!(body[2]["json_schema"], weather_schema());
    }

    #[test]
    fn allowed_tools_filters_candidates_and_strict_ws_cap_applies() {
        let tools = [
            tool("get_weather", weather_schema(), true),
            tool("forbidden", json!({"type": "object"}), true),
        ];
        let allowed = ToolChoice::allowed_tools(
            AllowedToolsMode::Required,
            vec![AllowedToolRef {
                r#type: "function".to_string(),
                function: Some(NamedToolChoiceFunction {
                    name: "get_weather".to_string(),
                }),
                name: None,
            }],
        );
        let mut format = build(&tools, allowed, false);
        let text = serde_json::to_string(&format).unwrap();
        assert!(text.contains("get_weather"));
        assert!(!text.contains("forbidden"));

        apply_strict_ws_cap(&mut format, 4);
        let json_val = serde_json::to_value(&format).unwrap();
        assert_eq!(json_val["elements"][1]["elements"][2]["max_whitespace_cnt"], 4);
    }
}
