# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Lossless ``tool_choice="none"``, Qwen-family parsers.

A caller who asked for no tools gets no tool call, and gets the tool markup the
model wrote back as text in the field it was written in. Markup that would open
a call (``<tool_call>``, ``<function=``) is plain text in this mode, in reasoning
as well as content: it neither ends reasoning nor enters the tool states, so
nothing after it can be consumed as arguments.

The mode lives on ``Qwen3StreamingParserEngine``: the families built on that
engine are the ones this has been proven on. Other engines have no such
attributes and keep upstream's behaviour, no calls with the markup removed. Their
grammars differ in ways the Qwen rule does not fit (Inkling shares its block
closer with text blocks and buffers a message header; Gemma 4 flushes deferred
markers at the end).

A request with no tools is ``tool_choice="none"`` at the API (vLLM 0.35 #65744
normalises an omitted choice there too). What plain chat does with tool markup is
decided per lane, keyed on the streaming engine: the Qwen engine
(Qwen and Flash-Next lanes) keeps the markup as text; the Inkling engine
(``PLAIN_CHAT_PARSES_CALLS``) parses it, so on Inkling only "none" with tools
offered is literal.
Think tags the grammar swallows
are kept only when the request offers tools: a repeated ``</think>`` is a known
model habit, and plain chat should not show it.
"""

from __future__ import annotations

from typing import Any

# Streaming engines whose lane parses tool markup in plain chat.
# Matched by class name along the MRO: the parser modules import this one.
PLAIN_CHAT_PARSES_CALLS = frozenset({"InklingStreamingParserEngine"})


def _plain_chat_parses_calls(engine: Any) -> bool:
    if engine is None:
        return False
    return any(c.__name__ in PLAIN_CHAT_PARSES_CALLS for c in type(engine).__mro__)


def literal_tool_markup(request: Any, engine: Any = None) -> bool:
    """Whether this request's output keeps tool markup as text.

    ``engine`` names the lane: on an engine in ``PLAIN_CHAT_PARSES_CALLS``
    (Inkling) it is literal only when the request also offers tools.
    """
    if getattr(request, "tool_choice", None) != "none":
        return False
    if _plain_chat_parses_calls(engine):
        return bool(getattr(request, "tools", None))
    return True


def keep_think_tags(request: Any) -> bool:
    """Whether this request also keeps a later ``<think>`` and a second ``</think>``."""
    return literal_tool_markup(request) and bool(getattr(request, "tools", None))


def offered_tools(request: Any) -> list | None:
    """The tools a call may name, or None when this request gets no calls.

    The Qwen engine holds an opener until its function name is complete and
    keeps a header naming anything else as text.
    """
    tools = getattr(request, "tools", None)
    if not tools or literal_tool_markup(request):
        return None
    return list(tools)


def grammar_calls(request: Any) -> bool:
    """Whether a structural tag constrains this request's calls (named,
    required or strict auto): the opener token then always starts a call, so
    the Qwen engine's position rules for an opener do not apply to it."""
    params = getattr(request, "structured_outputs", None)
    return getattr(params, "structural_tag", None) is not None


def set_mode(engine: Any, request: Any) -> None:
    """Set the mode from the request, on a ``StreamingParserEngine`` that has it."""
    if hasattr(engine, "literal_tool_markup"):
        engine.literal_tool_markup = literal_tool_markup(request, engine)
        engine.keep_think_tags = keep_think_tags(request)
        engine.offered_tools = offered_tools(request)
        engine.grammar_calls = grammar_calls(request)


def copy_mode(source: Any, target: Any) -> None:
    """Give a second engine the mode of the one that parsed the output."""
    if hasattr(source, "literal_tool_markup"):
        target.literal_tool_markup = source.literal_tool_markup
        target.keep_think_tags = source.keep_think_tags
        target.offered_tools = source.offered_tools
        target.grammar_calls = source.grammar_calls


def lane_request(parser: Any, request: Any) -> Any:
    """The request a ``DelegatingParser`` parses with, on this lane.

    vLLM 0.35 (#65744) sends a no-tools request as ``tool_choice="none"``. On a
    lane whose engine parses tool markup in plain chat (Inkling) the
    delegating parser sees that request with the choice omitted, as it did on
    0.34, so its own "none" short-circuit does not drop the calls. The copy is
    kept on the parser, so a stream copies once.
    """
    if (
        getattr(request, "tool_choice", None) != "none"
        or getattr(request, "tools", None)
        or not any(
            _plain_chat_parses_calls(
                getattr(getattr(delegate, "_parser_engine", None), "_engine", None)
            )
            for delegate in (parser.reasoning_parser, parser.tool_parser)
        )
    ):
        return request
    cached = getattr(parser, "_merlin_lane_request", None)
    if cached is not None and cached[0] is request:
        return cached[1]
    lane = request.model_copy(update={"tool_choice": None})
    parser._merlin_lane_request = (request, lane)
    return lane


def mark_delegates(parser: Any, request: Any) -> Any:
    """Set the mode on the engines behind a ``DelegatingParser``'s two passes,
    and return the request to parse with (``lane_request``).

    The reasoning adapter's streaming entry point is not given the request, so
    both passes are set here.
    """
    request = lane_request(parser, request)
    for delegate in (parser.reasoning_parser, parser.tool_parser):
        parser_engine = getattr(delegate, "_parser_engine", None)
        if parser_engine is not None:
            set_mode(parser_engine._engine, request)
    return request
