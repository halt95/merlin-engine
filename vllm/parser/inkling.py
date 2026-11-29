# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling parser: typed content blocks parsed by a single state machine.

Inkling output format (every marker is a dedicated special token)::

    <|message_model|><|content_thinking|>...reasoning...<|end_message|>
    <|message_model|><|content_text|>...visible text...<|end_message|>
    <|message_model|><|content_invoke_tool_json|>
        {"name":"get_weather","args":{"city":"SF"}}<|end_message|>

Blocks are self-describing and may repeat in any order; sampling may
also end a block with the standalone ``<|content_model_end_sampling|>``
token. The tool-call payload is a single JSON object whose ``name`` is
extracted by the engine's name-from-args path and whose ``args`` object
is carved out of the wrapper by :func:`_inkling_arg_converter`.

Note the terminal *labels*: ``THINK_START``/``THINK_END`` are what the
engine keys its reasoning plumbing on (``is_reasoning_end``,
``count_reasoning_tokens``, initial-state seeding), so ``<|end_message|>``
is labelled ``THINK_END`` here even though it ends every block kind —
the transition table, not the label, carries the semantics.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from xgrammar import StructuralTag
from xgrammar.structural_tag import AnyTextFormat, SequenceFormat, StarFormat, TokenFormat

from vllm.entrypoints.generate.base.protocol import ExtractedToolCallInformation
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.merlin.tool_none import set_mode
from vllm.parser.abstract_parser import structured_outputs_to_format
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.utils import extract_json_member_object
from vllm.sampling_params import StructuredOutputsParams

if TYPE_CHECKING:

    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

MESSAGE_MODEL = "<|message_model|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"
CONTENT_MODEL_END_SAMPLING = "<|content_model_end_sampling|>"
END_MESSAGE = "<|end_message|>"

INKLING_SPECIAL_TOKENS = (
    MESSAGE_MODEL,
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_TOOL_ERROR,
    CONTENT_MODEL_END_SAMPLING,
    END_MESSAGE,
)


def _inkling_arg_converter(raw_args: str, partial: bool) -> str:
    """Carve the ``args`` object out of the tool-call JSON wrapper.

    Why a converter at all: the engine's ``tool_args_json`` machinery
    treats the *entire* TOOL_ARGS text as the tool arguments, but Inkling's
    payload is the ``{"name":...,"args":{...}}`` wrapper — without a
    converter, ``_compute_arg_delta`` streams the wrapper verbatim into
    the OpenAI ``arguments`` field (``converter is None -> raw delta``,
    unconditionally; ``stream_arg_deltas=False`` does not stop it).
    :func:`extract_json_member_object` returns a prefix-stable verbatim
    substring, which the engine's argument-delta diffing requires.
    """
    span = extract_json_member_object(raw_args, "args")
    if span is None:
        # No args value yet (streaming) or none at all (treat as empty).
        return "" if partial else "{}"
    return span


@functools.cache
def inkling_config() -> ParserEngineConfig:
    terminals = {
        "MSG_MODEL": MESSAGE_MODEL,
        "TEXT_START": CONTENT_TEXT,
        "THINK_START": CONTENT_THINKING,
        "THINK_END": END_MESSAGE,
        "END_SAMPLING": CONTENT_MODEL_END_SAMPLING,
        "TOOL_START": CONTENT_INVOKE_TOOL_JSON,
        "TOOL_TEXT": CONTENT_INVOKE_TOOL_TEXT,
        "TOOL_ERROR": CONTENT_TOOL_ERROR,
    }
    transitions: dict[tuple[ParserState, str], Transition] = {
        # ── Between blocks / inside a text block ──────────────────────
        (ParserState.CONTENT, "MSG_MODEL"): Transition(
            ParserState.MESSAGE_HEADER,
            (),
        ),
        # Opening a block that renders as visible content proves no reasoning
        # is still open. Confirming that here is what lets DelegatingParser
        # hand the following blocks to the tool pass: the reasoning pass only
        # leaves its reasoning phase on an explicit reasoning-end event, and a
        # response with no thinking block never emits one otherwise.
        (ParserState.CONTENT, "TEXT_START"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        (ParserState.CONTENT, "THINK_START"): Transition(
            ParserState.REASONING,
            (EventType.REASONING_START,),
        ),
        # A tool block confirms the same boundary, and is the one opener that
        # can start a turn with no visible block ahead of it.
        (ParserState.CONTENT, "TOOL_START"): Transition(
            ParserState.TOOL_ARGS,
            (EventType.REASONING_END, EventType.TOOL_CALL_START),
        ),
        # Raw / error tool blocks render as visible text.
        (ParserState.CONTENT, "TOOL_TEXT"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        (ParserState.CONTENT, "TOOL_ERROR"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        # The optional function name between the model-role and content-kind
        # markers is metadata, not visible assistant content.
        (ParserState.MESSAGE_HEADER, "MSG_MODEL"): Transition(
            ParserState.MESSAGE_HEADER,
            (),
        ),
        (ParserState.MESSAGE_HEADER, "TEXT_START"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        (ParserState.MESSAGE_HEADER, "THINK_START"): Transition(
            ParserState.REASONING,
            (EventType.REASONING_START,),
        ),
        (ParserState.MESSAGE_HEADER, "TOOL_START"): Transition(
            ParserState.TOOL_ARGS,
            (EventType.REASONING_END, EventType.TOOL_CALL_START),
        ),
        (ParserState.MESSAGE_HEADER, "TOOL_TEXT"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        (ParserState.MESSAGE_HEADER, "TOOL_ERROR"): Transition(
            ParserState.CONTENT,
            (EventType.REASONING_END,),
        ),
        # ── Inside a thinking block ───────────────────────────────────
        (ParserState.REASONING, "THINK_START"): Transition(
            ParserState.REASONING,
            (),
        ),
        # Defensive: tool call opening while a thinking block is still
        # unclosed.
        (ParserState.REASONING, "TOOL_START"): Transition(
            ParserState.TOOL_ARGS,
            (EventType.REASONING_END, EventType.TOOL_CALL_START),
        ),
    }
    # A closed tool block returns to CONTENT (Inkling has no section wrapper;
    # blocks of any kind may follow), which also keeps the block-kind
    # and role tokens out of the engine's tool-terminal set so the
    # skip_tool_parsing reasoning pass still classifies reasoning.
    # In a reasoning block, THINK_END defers REASONING_END to the next block
    # opener so the function-name header is not emitted as content.
    for end in ("THINK_END", "END_SAMPLING"):
        transitions[(ParserState.CONTENT, end)] = Transition(
            ParserState.CONTENT,
            (),
        )
        transitions[(ParserState.REASONING, end)] = Transition(
            ParserState.CONTENT,
            () if end == "THINK_END" else (EventType.REASONING_END,),
        )
        transitions[(ParserState.TOOL_ARGS, end)] = Transition(
            ParserState.CONTENT,
            (EventType.TOOL_CALL_END,),
        )
        transitions[(ParserState.MESSAGE_HEADER, end)] = Transition(
            ParserState.CONTENT,
            (EventType.TEXT_CHUNK,),
        )

    return ParserEngineConfig(
        name="inkling",
        # Normal generation continues after a prompt-prefilled
        # `<|message_model|>`. Non-streaming parsing receives only the generated
        # suffix, so begin in the corresponding message-header state as well.
        initial_state=ParserState.MESSAGE_HEADER,
        wait_for_reasoning=True,
        terminals=terminals,
        # Inkling content-kind markers are the grammar. When the engine is
        # used through DelegatingParser, the reasoning pass can hand the tool
        # pass reconstructed text whose token-id slice no longer contains the
        # content-kind marker that starts the tool block, so keep Inkling on
        # the text grammar instead of token-id-only terminal matching.
        token_id_terminals={},
        transitions=transitions,
        arg_converter=_inkling_arg_converter,
        stream_arg_deltas=True,
        tool_args_json=True,
        strip_trailing_reasoning_whitespace=True,
        drop_whitespace_only_content_before_tools=True,
        strip_content_whitespace_with_tools=False,
        validate_tool_names=False,
    )


class InklingStreamingParserEngine(StreamingParserEngine):
    """Keep literal tool blocks without neutralizing shared block closers."""

    literal_tool_markup = False
    keep_think_tags = False
    offered_tools = None
    grammar_calls = False

    def reset(self, initial_state=None):
        self._literal_tool_open = False
        self._payload_quote = False
        self._payload_escape = False
        super().reset(initial_state)
        self._plain_block = False

    def _emit_for_state(self, text, token_count=0):
        if self.state in (ParserState.CONTENT, ParserState.REASONING):
            for char in text:
                if self._payload_escape:
                    self._payload_escape = False
                elif char == "\\" and self._payload_quote:
                    self._payload_escape = True
                elif char == '"':
                    self._payload_quote = not self._payload_quote
        return super()._emit_for_state(text, token_count)

    def _on_terminal(self, terminal, value, token_count=0):
        if self._literal_tool_open:
            events = self._emit_for_state(value, token_count)
            if terminal in ("THINK_END", "END_SAMPLING"):
                self._literal_tool_open = False
            return events
        if terminal == "TOOL_START" and (self._plain_block or self._payload_quote):
            # Text payload and quoted reasoning markers stay literal. Unquoted
            # TOOL_START in reasoning must reach the defensive handoff transition.
            return self._emit_for_state(value, token_count)
        if terminal == "TOOL_START" and self.literal_tool_markup:
            self._message_header_buffer = ""
            self._message_header_token_count = 0
            self.state = ParserState.CONTENT
            self._literal_tool_open = True
            return [
                SemanticEvent(EventType.REASONING_END),
                *self._emit_for_state(value, token_count),
            ]
        if terminal in ("TEXT_START", "THINK_START"):
            self._plain_block = terminal == "TEXT_START"
        elif terminal in ("THINK_END", "END_SAMPLING", "MSG_MODEL"):
            self._plain_block = False
            self._payload_quote = False
            self._payload_escape = False
        return super()._on_terminal(terminal, value, token_count)


class InklingParser(ParserEngine):
    CONFIG_NAME = "inkling"
    engine_cls = InklingStreamingParserEngine

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:

        vocab = tokenizer.get_vocab()
        self._is_inkling2 = (
            "<|content_xml|>" in vocab and "<|content_audio_input|>" not in vocab
        )
        config = inkling_config()
        if self._is_inkling2:
            config = replace(config, initial_state=ParserState.CONTENT)
        kwargs.setdefault("parser_engine_config", config)
        super().__init__(tokenizer, tools, **kwargs)


    def _check_skip_tool_parsing(self, request):
        set_mode(self._engine, request)
        self._suppress_tool_calls = self._engine.literal_tool_markup
        super()._check_skip_tool_parsing(request)

    def extract_reasoning(self, model_output, request):
        self._check_skip_tool_parsing(request)
        return super().extract_reasoning(model_output, request)


    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        """Constrain the JSON payload while framing thinking from token zero."""
        request = super().adjust_request(request)
        self._check_skip_tool_parsing(request)
        if not self._is_inkling2:
            return request
        params = request.extract_structured_outputs()
        if params is None or (params.json is None and not params.json_object):
            return request
        if request.tools and request.tool_choice not in ("auto", "none", None):
            raise ValueError("Inkling JSON response formats require auto or none tool choice")
        prefix = None
        if isinstance(request, ChatCompletionRequest) and request.continue_final_message:
            # The renderer owns continuation validation and spelling.
            from vllm.renderers.inkling_encoding import continuation_prefix

            if request.messages:
                prefix = continuation_prefix(request.messages[-1])
        if prefix:
            raise ValueError(
                "Inkling JSON response formats cannot continue a nonempty assistant message."
            )
        vocab = self.vocab
        model, text, thinking, end = (
            TokenFormat(token=vocab[marker])
            for marker in (MESSAGE_MODEL, CONTENT_TEXT, CONTENT_THINKING, END_MESSAGE)
        )
        answer = structured_outputs_to_format(params)
        if prefix is None:
            control = (
                *INKLING_SPECIAL_TOKENS,
                "<|endoftext|>", "<|message_user|>", "<|message_system|>",
                "<|message_tool|>", "<|content_image|>", "<|content_xml|>",
            )
            thought = SequenceFormat(elements=[
                model, thinking,
                AnyTextFormat(excludes=[marker for marker in control if marker in vocab]),
                end,
            ])
            output = SequenceFormat(elements=[
                StarFormat(content=thought), model, text, answer, end,
            ])
        else:
            output = SequenceFormat(elements=[answer, end])
        grammar = StructuredOutputsParams(
            structural_tag=json.dumps(StructuralTag(format=output).model_dump())
        )
        if isinstance(request, ChatCompletionRequest):
            request.structured_outputs = grammar
            request.response_format = None
        else:
            request._parser_structured_outputs = grammar
        request._grammar_from_parser = True
        return request

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        """Seed the initial parsing state from the prompt tail.

        Mirrors the Rust parser's ``initialize()``: scanning the prompt
        backwards, the last relevant special token decides whether generation
        continues inside a thinking block, a text block, a model message
        header, or between blocks.
        """
        vocab = self.vocab
        thinking_id = vocab.get(CONTENT_THINKING)
        text_id = vocab.get(CONTENT_TEXT)
        model_id = vocab.get(MESSAGE_MODEL)
        special_ids = {vocab[text] for text in INKLING_SPECIAL_TOKENS if text in vocab}
        for token_id in reversed(prompt_token_ids):
            if token_id == thinking_id:
                self._engine.reset(initial_state=ParserState.REASONING)
                self._streaming_initialized = True
                return
            if token_id == text_id:
                self._engine.reset(initial_state=ParserState.CONTENT)
                self._engine._plain_block = True
                self._streaming_initialized = True
                return
            if token_id == model_id:
                self._engine.reset(initial_state=ParserState.MESSAGE_HEADER)
                self._streaming_initialized = True
                return
            if token_id in special_ids:
                # A closed prompt is between blocks.
                if self._is_inkling2:
                    self._engine.reset(initial_state=ParserState.CONTENT)
                    self._streaming_initialized = True
                break

    def is_reasoning_end(self, input_ids: list[int]) -> bool:
        # A user's text block is not an answer.
        if self._is_inkling2:
            vocab = self.vocab
            text_id = vocab.get(CONTENT_TEXT)
            blocks = {
                text_id, vocab.get(CONTENT_THINKING),
                vocab.get(CONTENT_MODEL_END_SAMPLING),
            }
            roles = {
                vocab.get(marker) for marker in (
                    MESSAGE_MODEL, "<|message_user|>", "<|message_system|>",
                    "<|message_tool|>",
                ) if marker in vocab
            }
            latest = None
            for token_id in reversed(input_ids):
                if token_id in roles:
                    return latest == text_id and token_id == vocab.get(MESSAGE_MODEL)
                if latest is None and token_id in blocks:
                    latest = token_id
            return latest == text_id
        vocab = self.vocab
        thinking_id = vocab.get(CONTENT_THINKING)
        text_id = vocab.get(CONTENT_TEXT)
        model_id = vocab.get(MESSAGE_MODEL)
        end_sampling_id = vocab.get(CONTENT_MODEL_END_SAMPLING)
        for token_id in reversed(input_ids):
            if token_id in (thinking_id, model_id):
                return False
            if token_id in (text_id, end_sampling_id):
                return True
        return False

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        vocab = self.vocab
        thinking_id = vocab.get(CONTENT_THINKING)
        end_ids = {
            token_id
            for token_id in (
                vocab.get(END_MESSAGE),
                vocab.get(CONTENT_MODEL_END_SAMPLING),
            )
            if token_id is not None
        }
        in_reasoning = False
        count = 0
        for token_id in token_ids:
            if token_id == thinking_id:
                in_reasoning = True
                continue
            if token_id in end_ids:
                in_reasoning = False
                continue
            if in_reasoning:
                count += 1
        return count

    def _single_pass_parse(
        self,
        text: str,
        token_ids: Sequence[int],
        initial_state: ParserState | None = None,
    ) -> tuple[str | None, str | None, ExtractedToolCallInformation]:
        reasoning, content, tool_call_info = super()._single_pass_parse(
            text, token_ids, initial_state=initial_state
        )
        # The engine defers content that follows tool-call events within a
        # single pass; Inkling allows text blocks after tool-call blocks, so
        # flush the trailing text (matching the Rust unified parser).
        if self._deferred_content:
            trailing = self._deferred_content
            self._deferred_content = ""
            content = self._strip_content_whitespace(
                (content or "") + trailing,
                tool_call_info.tools_called,
            )
            tool_call_info = ExtractedToolCallInformation(
                tools_called=tool_call_info.tools_called,
                tool_calls=tool_call_info.tool_calls,
                content=content,
            )
        return reasoning, content, tool_call_info

    @staticmethod
    def _extract_args_value(parsed: dict) -> str | None:
        # Inkling wraps arguments under "args" rather than "arguments".
        for key in ("args", "arguments", "parameters"):
            if key in parsed:
                val = parsed[key]
                if isinstance(val, str):
                    return val
                return json.dumps(val, ensure_ascii=False)
        return None
