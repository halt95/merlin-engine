# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Qwen4 parser: the Qwen3 grammar with Qwen4's protocol rules.

Adapted from upstream vLLM PR 71659 ("[Model] Add Qwen4 MoE", draft) for the
Merlin parser engine.

- Qwen4's native encoder also disables thinking through `thinking=False` and
  `reasoning_effort="off"` (or "none"), which the Qwen3 parser (keyed on
  `enable_thinking`) would miss and then misread the whole answer as reasoning.
- Like the checkpoint's `parse_assistant_response_ids`, a tool call opens only
  on the `<tool_call>` control token, so ordinary text spelling a call (e.g.
  echoed user content) stays content.
- A call also ends only on a control token (`</tool_call>`, or the next
  `<tool_call>`): inside a call `<function=NAME>` and `</function>` are plain
  text, so a parameter value that quotes a call (a heredoc, a doc) cannot end
  the call early or forge a nested one (qwen4-toolparse;
  upstream vllm-project/vllm#73349 and #73109).
- With MERLIN_QWEN4_CALLS_AFTER_THINK=1 only `</think>` ends the reasoning, as in
  the checkpoint's own parser: a `<tool_call>` written while thinking is
  reasoning text, never a call. Off (the default), it ends the reasoning and
  opens a call ().
"""

import dataclasses
import functools
from typing import TYPE_CHECKING

import vllm.envs as envs
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.qwen3 import (
    FUNC_END,
    Qwen3Parser,
    _qwen3_arg_converter,
    _qwen3_arg_value_extender,
    qwen3_config,
)

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


def qwen4_thinking(chat_template_kwargs: dict | None) -> bool:
    """Thinking on unless `thinking` (which wins over `enable_thinking`) is
    falsy or `reasoning_effort` is "off"/"none", as Qwen4's encoder reads them.

    Settled by the same function the renderer runs (`qwen4_template_kwargs`), so
    the template and this parser read one switch: `thinking: 0` is off in both."""
    toggle = qwen4_template_kwargs(chat_template_kwargs).get("enable_thinking")
    return toggle is None or bool(toggle)


QWEN4_EFFORT_MAP = {"medium": "high", "minimal": "low"}


def qwen4_template_kwargs(chat_template_kwargs: dict | None) -> dict:
    """The template kwargs a Jinja Qwen 4 template reads, settled as Qwen4's
    native encoder reads them (vllm/parser/template_kwargs.py): ``thinking``
    becomes ``enable_thinking``, and ``reasoning_effort`` "off"/"none" turns
    thinking off and is dropped (a template's effort list has no "off")."""
    kwargs = dict(chat_template_kwargs or {})
    thinking = kwargs.pop("thinking", None)
    if thinking is not None:
        kwargs["enable_thinking"] = bool(thinking)
    elif kwargs.get("enable_thinking") is not None:
        kwargs["enable_thinking"] = bool(kwargs["enable_thinking"])
    if kwargs.get("reasoning_effort") in ("off", "none"):
        kwargs.pop("reasoning_effort")
        kwargs["enable_thinking"] = False
    # Thinking off wins over a server default effort
    # (the Qwen 4 template refuses both together), and the efforts its list
    # lacks map to the nearest it has (medium -> high, minimal -> low)
    if kwargs.get("enable_thinking") is False:
        kwargs.pop("reasoning_effort", None)
    elif kwargs.get("reasoning_effort") in QWEN4_EFFORT_MAP:
        kwargs["reasoning_effort"] = QWEN4_EFFORT_MAP[kwargs["reasoning_effort"]]
    return kwargs


# `</function>` is value text to the engine now,
# so the call's own closer reaches the argument text. The Qwen3 converter reads
# arguments that end at the last parameter; cut the call closer off first.
def _strip_call_closer(raw_args: str) -> str:
    body = raw_args.rstrip()
    return body[: -len(FUNC_END)] if body.endswith(FUNC_END) else raw_args


def _qwen4_arg_converter(raw_args: str, partial: bool) -> str:
    return _qwen3_arg_converter(_strip_call_closer(raw_args), partial)


def _closer_prefix(text: str) -> str:
    """The suffix of *text* that may still grow into a call closer."""
    cut = text.rfind("<")
    return text[cut:] if cut != -1 and FUNC_END.startswith(text[cut:]) else ""


def _qwen4_arg_value_extender(raw_args: str):
    # The converter cuts a trailing call closer off, so an extender made for
    # text that ends in one (or in the start of one) would drift from it.
    tail = _closer_prefix(raw_args)
    if tail or raw_args.rstrip().endswith(FUNC_END):
        return None
    inner = _qwen3_arg_value_extender(raw_args)
    if inner is None:
        return None

    def extend(delta: str) -> str | None:
        # A call closer (or the start of one) is not value text yet: stop, and
        # the engine reconverts the whole text, which cuts it off.
        text = delta
        if FUNC_END in text or _closer_prefix(text):
            return None
        return inner(delta)

    return extend


@functools.cache
def qwen4_config(
    thinking: bool, calls_after_think: bool = False
) -> ParserEngineConfig:
    config = qwen3_config(
        thinking,
        name=Qwen4Parser.CONFIG_NAME,
        turn_boundary_tokens=Qwen4Parser.TURN_BOUNDARIES,
    )
    # Drop Qwen3's bare `<function=` fallback outside a `<tool_call>` block.
    transitions = dict(config.transitions)
    del transitions[(ParserState.CONTENT, "FUNC_PREFIX")]
    # Inside a call `<function=` and `</function>`
    # are text; only the control tokens end it (upstream #73349, #73109).
    del transitions[(ParserState.TOOL_ARGS, "FUNC_PREFIX")]
    del transitions[(ParserState.TOOL_ARGS, "FUNC_END")]
    transitions[(ParserState.TOOL_ARGS, "TOOL_END")] = Transition(
        ParserState.CONTENT,
        (EventType.TOOL_CALL_END,),
    )
    transitions[(ParserState.TOOL_ARGS, "TOOL_START")] = Transition(
        ParserState.TOOL_PREAMBLE,
        (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
    )
    # Nothing in the reasoning is
    # a call. The reasoning-end tokens are derived from these transitions, so
    # the tool-call grammar waits for `</think>` too.
    if calls_after_think:
        del transitions[(ParserState.REASONING, "TOOL_START")]
    return dataclasses.replace(
        config,
        transitions=transitions,
        arg_converter=_qwen4_arg_converter,
        arg_value_extender=_qwen4_arg_value_extender,
    )


class Qwen4Parser(Qwen3Parser):
    CONFIG_NAME = "qwen4"
    normalize_chat_template_kwargs = staticmethod(qwen4_template_kwargs)
    # the top-level `reasoning_effort: "off"` is Qwen4's own spelling of thinking off
    accepts_effort_off = True

    def __init__(
        self,
        tokenizer: "TokenizerLike",
        tools: "list[Tool] | None" = None,
        **kwargs,
    ) -> None:
        chat_kwargs = dict(kwargs.get("chat_template_kwargs") or {})
        thinking = qwen4_thinking(chat_kwargs)
        chat_kwargs["enable_thinking"] = thinking
        kwargs["chat_template_kwargs"] = chat_kwargs
        kwargs.setdefault(
            "parser_engine_config",
            # both settings are part of the cache key
            qwen4_config(thinking, envs.MERLIN_QWEN4_CALLS_AFTER_THINK),
        )
        super().__init__(tokenizer, tools, **kwargs)

    def adjust_request(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> "ChatCompletionRequest | ResponsesRequest":
        request = super().adjust_request(request)
        # Qwen4's tokenizer may be a slow (tiktoken) one, whose detokenizer by
        # default joins special tokens to their neighbors with a space:
        # `</think>391` would surface as content " 391". Keep an explicit
        # caller choice.
        if hasattr(request, "spaces_between_special_tokens") and (
            "spaces_between_special_tokens" not in request.model_fields_set
        ):
            request.spaces_between_special_tokens = False
        return request
