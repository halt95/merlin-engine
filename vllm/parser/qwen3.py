# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Qwen3 parser for tool calls and reasoning.

Qwen3 XML tool call format::

    <tool_call>
    <function=func_name>
    <parameter=key>value</parameter>
    </function>
    </tool_call>

The argument body consists of `<parameter=NAME>VALUE</parameter>` tags.
The `_qwen3_arg_converter` parses these into a JSON object.
"""

from __future__ import annotations

import functools
import json
import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import regex as re

import vllm.envs as envs
from vllm.merlin.tool_call_index import renumber_accepted_calls
from vllm.parser.engine.events import EventType, SemanticEvent
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ArgValueExtender,
    ParserEngineConfig,
    ParserState,
    Transition,
)  # the two imports below
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.engine.token_id_scanner import (
    DROP_TERMINAL,
    PreLexedTerminal,
)
from vllm.tool_parsers.utils import find_tool_name

if TYPE_CHECKING:

    from vllm.entrypoints.generate.base.protocol import DeltaMessage
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
CHATML_TURN_BOUNDARIES = frozenset(("<|im_start|>", "<|im_end|>"))
FUNC_PREFIX = "<function="
FUNC_END = "</function>"
PARAM_START = "<parameter="
PARAM_END = "</parameter>"

# These two are used only by mimo.py.
_PARAM_RE = re.compile(
    r"<\s*parameter\s*=\s*([^>]*)>"
    r"(.*?)"
    r"(?:<\s*/\s*parameter\s*>|(?=<\s*parameter\s*=))",
    re.DOTALL,
)
_PARTIAL_PARAM_RE = re.compile(r"<\s*parameter\s*=\s*([^>]+)>(.*)$", re.DOTALL)
# The tags as the argument converter
# reads them, spaces inside included. The one definition for the converter and for
# the check of a block held in reasoning: what the converter could read as a tag
# is never accepted there as value text.
_PARAM_OPEN_TAG = r"<\s*parameter\s*="
_PARAM_CLOSE_TAG = r"<\s*/\s*parameter\s*>"
_CALL_CLOSE_TAG = r"<\s*/\s*tool_call\s*>"
_FUNC_CLOSE_TAG = r"<\s*/\s*function\s*>"
_ANY_TOOL_TAG = "|".join(
    (
        _PARAM_OPEN_TAG,
        _PARAM_CLOSE_TAG,
        _CALL_CLOSE_TAG,
        _FUNC_CLOSE_TAG,
        r"<\s*tool_call\s*>",
        r"<\s*function\s*=",
    )
)
# Structural delimiters.
_PARAM_OPEN_RE = re.compile(_PARAM_OPEN_TAG + r"\s*([^>]*)>")
_PARAM_CLOSE_RE = re.compile(_PARAM_CLOSE_TAG)
# A closer is structural before the next parameter, a stray call closer or the end.
_PARAM_CLOSE_TAIL_RE = re.compile(rf"\s*(?:{_PARAM_OPEN_TAG}|{_CALL_CLOSE_TAG}|$)")
_PARAM_OPEN_START_RE = re.compile(_PARAM_OPEN_TAG)
_PARAM_OPENER_RE = re.compile(_PARAM_OPEN_TAG)


def _trim_wrapping_newlines(value: str) -> str:
    """Strip one leading and one trailing newline (the Qwen3 template markup)."""
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


class _ClosedParams:
    """Closed parameters of a raw argument text, reused by longer texts.

    Raw arguments only grow while a call streams, so a parse of a text that
    extends `text` resumes after its last closed parameter.
    """

    __slots__ = ("text", "end", "params", "outside")

    def __init__(self) -> None:
        self.text = ""  # raw text the closed parameters depend on
        self.end = 0  # end of the last closed parameter in ``text``
        self.params: dict[str, str] = {}
        self.outside = ""  # text before ``end`` outside the closed parameters


def _qwen3_parse_params(
    raw_args: str, partial: bool, closed: _ClosedParams | None = None
) -> tuple[dict[str, str], re.Match | None]:
    """Return the closed parameters, trimmed, and the open trailing one."""
    params: dict[str, str] = {}
    outside: list[str] = []
    pos = 0
    if closed is not None and raw_args.startswith(closed.text):
        params.update(closed.params)
        outside.append(closed.outside)
        pos = closed.end
    start = pos

    for match in _PARAM_RE.finditer(raw_args, pos):
        outside.append(raw_args[pos : match.start()])
        params[match.group(1)] = _trim_wrapping_newlines(match.group(2))
        pos = match.end()

    if closed is not None and pos > start:
        # A value closed by the next opener holds only while that opener follows.
        opener = _PARAM_OPENER_RE.match(raw_args, pos)
        closed.text = raw_args[: opener.end() if opener else pos]
        closed.end = pos
        closed.params = dict(params)
        closed.outside = "".join(outside)

    open_param = None
    if partial:
        open_param = _PARTIAL_PARAM_RE.search("".join(outside) + raw_args[pos:])
    return params, open_param


def _qwen3_arg_converter(raw_args: str, partial: bool) -> str:
    params: dict[str, object] = {}
    # A value ends at the
    # first ``</parameter>`` followed by the next opener or the body end, so
    # literal ``</parameter>`` text (and ``<parameter=`` text next to it, as in
    # quoted XML) inside a value is kept.
    # A value that never closes (max_tokens, or a missing closer before
    # ``</function>``) is kept in both modes instead of dropped, so the
    # non-stream result matches what streaming already emitted.
    opener = _PARAM_OPEN_RE.search(raw_args)
    while opener is not None:
        name = opener.group(1)
        start = opener.end()
        end = resume = None
        # While streaming, a closer at the end of the text so far may still
        # turn out to be literal.
        tentative = False
        for closer in _PARAM_CLOSE_RE.finditer(raw_args, start):
            tail = _PARAM_CLOSE_TAIL_RE.match(raw_args, closer.end())
            if tail is not None:
                end, resume = closer.start(), closer.end()
                tentative = partial and not tail.group(0).strip()
                break
        value = raw_args[start:end]
        if not _PARAM_CLOSE_RE.search(value):
            # No literal closer inside: the next opener starts the next
            # parameter after a missing closer.
            next_open = _PARAM_OPEN_START_RE.search(value)
            if next_open is not None:
                settled = end is not None and not tentative
                end = resume = start + next_open.start()
                value = raw_args[start:end]
                if partial and not settled:
                    # Not settled yet: do not stream a parameter that may be
                    # value text; the value is cut here, which stays a prefix
                    # of either reading.
                    resume = None
        if name:
            params[name] = _trim_wrapping_newlines(value)
        if resume is None:
            break
        opener = _PARAM_OPEN_RE.search(raw_args, resume)

    return json.dumps(params, ensure_ascii=False)


# What ends an open value in ``_PARAM_RE``: a closing tag or the next opener.
_PARAM_VALUE_END_RE = re.compile(f"{_PARAM_CLOSE_TAG}|{_PARAM_OPEN_TAG}")


def _param_value_end_window(text: str) -> str:
    """Return the suffix of *text* that may still grow into a value end."""
    start = text.rfind("<")
    if start == -1:
        return ""
    tail = text[start:]
    return tail if _PARAM_VALUE_END_RE.fullmatch(tail, partial=True) else ""


def _param_value_extender(
    raw_args: str, trim_newlines: bool, closed: _ClosedParams | None = None
) -> ArgValueExtender | None:
    """Extend the open trailing `<parameter=...>` value of *raw_args*.

    The extender streams exactly what the converter would for the same text.
    With *trim_newlines* it follows `_trim_wrapping_newlines`: it drops a
    leading newline of the value and holds back a trailing one.
    """
    closed_params, match = _qwen3_parse_params(raw_args, True, closed)
    if match is None:
        return None
    name, value = match.group(1), match.group(2)
    # A repeated key keeps its first position, so its value is not last.
    if name in closed_params:
        return None

    return _value_extender(value, trim_newlines)


# Shared by both readings' extenders.
def _value_extender(
    value: str, trim_newlines: bool, end_re: re.Pattern = _PARAM_VALUE_END_RE
) -> ArgValueExtender:
    """Stream deltas appended to the open *value* until *end_re* completes."""
    window = _end_window(value, end_re)
    emit = _value_emitter(value, trim_newlines)

    def extend(delta: str) -> str | None:
        nonlocal window
        text = window + delta
        if end_re.search(text):
            return None
        window = _end_window(text, end_re)
        return emit(delta)

    return extend


def _end_window(text: str, end_re: re.Pattern) -> str:
    """The suffix of *text* that may still grow into an *end_re* match."""
    start = text.rfind("<")
    if start == -1:
        return ""
    tail = text[start:]
    return tail if end_re.fullmatch(tail, partial=True) else ""


def _value_emitter(value: str, trim_newlines: bool) -> Callable[[str], str]:
    """JSON-escaped text for value text appended after *value*; with
    *trim_newlines* it follows ``_trim_wrapping_newlines`` (drops a leading
    newline of the value, holds back a trailing one)."""
    started = bool(value)
    held = "\n" if trim_newlines and value.endswith("\n") and value != "\n" else ""

    def emit(delta: str) -> str:
        nonlocal started, held
        if trim_newlines:
            text = held + delta
            if not started and text:
                started = True
                text = text.removeprefix("\n")
            held = "\n" if text.endswith("\n") else ""
            text = text[: len(text) - len(held)]
        else:
            text = delta
        return json.dumps(text, ensure_ascii=False)[1:-1]

    return emit


def _qwen3_arg_value_extender(raw_args: str) -> ArgValueExtender | None:
    # The extender follows upstream's
    # _PARAM_RE reading; use it only where the anchored converter agrees.
    anchored = _qwen3_arg_converter(raw_args, True)
    if _upstream_param_json(raw_args) != anchored:
        # Literal tags: extend the
        # anchored reading's open value instead of reconverting every delta.
        return _anchored_value_extender(raw_args, anchored)
    return _param_value_extender(raw_args, trim_newlines=True)


def _merge_arg_chunks(events: list[SemanticEvent]) -> list[SemanticEvent]:
    """Join each run of argument chunks of one call after its first chunk.

    A deferred ``</function>`` replays its whole value in one delta, a chunk per
    token; converting the arguments once per chunk made that replay quadratic.
    The first chunk of a run stays alone (it may send the call name first), and
    the joined rest gives the delta the same arguments the chunks would.
    """
    merged: list[SemanticEvent] = []
    parts: list[SemanticEvent] = []  # the run's chunks after its first

    def flush() -> None:
        if len(parts) == 1:
            merged.append(parts[0])
        elif parts:
            merged.append(
                SemanticEvent(
                    EventType.ARG_VALUE_CHUNK,
                    "".join(p.value for p in parts),
                    parts[0].tool_index,
                    sum(p.token_count for p in parts),
                )
            )
        parts.clear()

    run_index: int | None = None  # tool index of the current run
    for event in events:
        if event.type == EventType.ARG_VALUE_CHUNK and event.tool_index == run_index:
            parts.append(event)
            continue
        flush()
        merged.append(event)
        is_chunk = event.type == EventType.ARG_VALUE_CHUNK
        run_index = event.tool_index if is_chunk else None
    flush()
    return merged


# Text that can change the anchored
# reading: a parameter tag, or a call closer (it can make an earlier literal
# ``</parameter>`` structural). Other text only extends the open value.
_ANCHORED_VALUE_END_RE = re.compile(
    "|".join((_PARAM_CLOSE_TAG, _PARAM_OPEN_TAG, _CALL_CLOSE_TAG, _FUNC_CLOSE_TAG))
)


def _anchored_value_extender(raw_args: str, anchored: str) -> ArgValueExtender | None:
    """Extend the anchored converter's open value, the last one, which runs to
    the end of *raw_args*; None when the reading has no such value.

    Appended text with none of ``_ANCHORED_VALUE_END_RE`` adds no tag, so the
    reading keeps its structure and only that value grows; a probe confirms
    it for the current text (a closer at the end could still turn literal).
    """
    current = json.loads(anchored)
    if not current:
        return None
    name, value = next(reversed(current.items()))
    if not isinstance(value, str):
        return None
    for opener in reversed(list(_PARAM_OPEN_RE.finditer(raw_args))):
        if opener.group(1) == name:
            raw = raw_args[opener.end() :]
            if _trim_wrapping_newlines(raw) == value:
                break
    else:
        return None
    probe = json.loads(_qwen3_arg_converter(raw_args + "x", True))
    expected = {**current, name: _trim_wrapping_newlines(raw + "x")}
    if list(probe.items()) != list(expected.items()):
        return None
    return _anchored_extender(raw)


# A ``</parameter>`` and the whitespace after it.
_PARAM_CLOSE_WS_RE = re.compile(_PARAM_CLOSE_TAG + r"\s*")
_PARAM_CLOSE_END_RE = re.compile(_PARAM_CLOSE_TAG + r"\s*$")


def _anchored_extender(raw: str) -> ArgValueExtender:
    """Stream text appended to the anchored reading's open value *raw*.

    It follows ``_qwen3_arg_converter`` without reconverting:

    * ``</parameter>`` is held with the whitespace after it. Other text after it
      makes it literal value text (the converter's closer-tail rule) and both
      stream; a ``<`` there may open the next parameter or end the call, so the
      extender stops and the engine reconverts.
    * ``<parameter=`` is literal value text once the value holds a literal
      ``</parameter>`` (the converter splits a value at an opener only when the
      value has no closer); before that it stops the extender.
    * A call closer stops it (it can make an earlier closer structural).
    """
    emit = _value_emitter(raw, True)
    literal_closer = bool(_PARAM_CLOSE_RE.search(raw))
    buf = _end_window(raw, _ANCHORED_VALUE_END_RE)
    sent = len(buf)  # buf's first chars are value text already streamed
    pending = False  # buf starts with a held ``</parameter>``
    # buf follows a ``</parameter>`` (and whitespace): a tag completing there
    # may make that closer structural.
    after_closer = bool(_PARAM_CLOSE_END_RE.search(raw, 0, len(raw) - len(buf)))

    def take(k: int) -> str:
        # Stream buf[:k] (less what was already sent) and drop it from buf.
        nonlocal buf, sent, after_closer
        if buf[:k].strip():
            after_closer = False
        done = min(sent, k)
        text, buf, sent = buf[done:k], buf[k:], sent - done
        return emit(text) if text else ""

    def extend(delta: str) -> str | None:
        nonlocal buf, pending, literal_closer
        buf += delta
        out: list[str] = []
        while True:
            if pending:
                held = _PARAM_CLOSE_WS_RE.match(buf)
                assert held is not None
                if held.end() == len(buf):
                    break  # only whitespace after the closer so far
                if buf[held.end()] == "<":
                    return None
                pending, literal_closer = False, True
                out.append(take(held.end()))
                continue
            match = _ANCHORED_VALUE_END_RE.search(buf)
            if match is None:
                window = _end_window(buf, _ANCHORED_VALUE_END_RE)
                out.append(take(len(buf) - len(window)))
                break
            out.append(take(match.start()))
            if _PARAM_CLOSE_RE.match(buf):
                pending = True
            elif after_closer:
                return None
            elif literal_closer and _PARAM_OPEN_START_RE.match(buf):
                out.append(take(match.end() - match.start()))
            else:
                return None
        return "".join(out)

    return extend


# Upstream's partial conversion (the
# reading ``_param_value_extender`` streams), kept to fence the extender off
# values that hold literal tags: there the anchored converter reads a different
# open value, and a delta streamed into the wrong one breaks the JSON.
def _upstream_param_json(raw_args: str) -> str:
    params: dict[str, object] = {}
    for match in _PARAM_RE.finditer(raw_args):
        params[match.group(1)] = _trim_wrapping_newlines(match.group(2))
    match = _PARTIAL_PARAM_RE.search(_PARAM_RE.sub("", raw_args))
    if match and match.group(1):
        params[match.group(1)] = _trim_wrapping_newlines(match.group(2))
    return json.dumps(params, ensure_ascii=False)


@functools.cache
def qwen3_config(
    thinking: bool = True,
    *,
    name: str = "qwen3",
    think_start: str = THINK_START,
    think_end: str = THINK_END,
    tool_start: str = TOOL_CALL_START,
    tool_end: str = TOOL_CALL_END,
    turn_boundary_tokens: frozenset[str] = frozenset(),
) -> ParserEngineConfig:
    return ParserEngineConfig(
        name=name,
        initial_state=ParserState.REASONING if thinking else ParserState.CONTENT,
        wait_for_reasoning=thinking,
        turn_boundary_tokens=turn_boundary_tokens,
        terminals={
            # Reasoning terminals
            "THINK_START": think_start,
            "THINK_END": think_end,
            # Tool call terminals
            "TOOL_START": tool_start,
            "TOOL_END": tool_end,
            "FUNC_PREFIX": FUNC_PREFIX,
            "FUNC_END": FUNC_END,
            "PARAM_START": PARAM_START,
            "PARAM_END": PARAM_END,
            "CLOSE_ANGLE": ">",
        },
        token_id_terminals={
            "THINK_START": think_start,
            "THINK_END": think_end,
            "TOOL_START": tool_start,
            "TOOL_END": tool_end,
        },
        transitions={
            # -- Reasoning transitions --
            (ParserState.REASONING, "THINK_START"): Transition(
                ParserState.REASONING,
                (),
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            # Absorb duplicate </think> — model may emit it after
            # already transitioning to CONTENT; drop it silently.
            (ParserState.CONTENT, "THINK_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
            # Tool call directly from reasoning (implicit end)
            (ParserState.REASONING, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
            # -- Tool call transitions --
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.REASONING_END, EventType.TOOL_CALL_START),
            ),
            # Fallback: <function= without a preceding <tool_call>
            (ParserState.CONTENT, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_PREAMBLE, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
            (ParserState.TOOL_PREAMBLE, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (),
            ),
            (ParserState.TOOL_NAME, "CLOSE_ANGLE"): Transition(
                ParserState.TOOL_ARGS,
                (),
            ),
            # Malformed: </function> while still in TOOL_NAME (no closing >)
            (ParserState.TOOL_NAME, "FUNC_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            # regression issue 58227
            # <function=...</tool_call>
            # function name is not closed, go to content
            (ParserState.TOOL_NAME, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
            # regression issue 58227
            # <function=...<tool_call>
            # unclosed tool call followed by another tool call
            (ParserState.TOOL_NAME, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            # regression issue 58227
            # <function=...<function=
            # unclosed function name followed by another function name
            (ParserState.TOOL_NAME, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            (ParserState.TOOL_ARGS, "FUNC_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            # regression issue 58227
            # <function=abc>...<function=
            (ParserState.TOOL_ARGS, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
            ),
            (ParserState.TOOL_ARGS, "PARAM_START"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.ARG_VALUE_CHUNK,),
            ),
            (ParserState.TOOL_ARGS, "PARAM_END"): Transition(
                ParserState.TOOL_ARGS,
                (EventType.ARG_VALUE_CHUNK,),
            ),
            (ParserState.TOOL_BETWEEN, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
            # Consecutive tool call without closing </tool_call>
            (ParserState.TOOL_BETWEEN, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_BETWEEN, "FUNC_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
        },
        arg_converter=_qwen3_arg_converter,
        args_raw_text=True,
        arg_value_extender=_qwen3_arg_value_extender,
        stream_arg_deltas=True,
        strip_trailing_reasoning_whitespace=False,
        tool_args_json=False,
        # No calls outside request.tools.
        validate_tool_names=True,
    )


# The texts of the tokenizer's added tokens
# flagged special, but for the given ones (they keep their own handling): never
# text on a line, whether or not the decode keeps them. Built once per
# tokenizer, held no longer than the tokenizer is.
_SPECIAL_TEXTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _special_texts(tokenizer, named: frozenset[str]):
    try:
        built = _SPECIAL_TEXTS.setdefault(tokenizer, {})
    except TypeError:  # a tokenizer that cannot be a weak key
        return _special_text_pattern(tokenizer, named)
    if named not in built:
        built[named] = _special_text_pattern(tokenizer, named)
    return built[named]


def _special_text_pattern(tokenizer, named: frozenset[str]):
    # A tokenizer without added tokens gives no set: the line test as before.
    # Any other error is raised: a parser built without the set is not the
    # parser served.
    decoder = getattr(tokenizer, "added_tokens_decoder", None)
    if not isinstance(decoder, dict):
        return None
    texts = {
        token.content
        for token in decoder.values()
        if getattr(token, "special", False) and token.content not in named
    }
    texts.discard("")
    if not texts:
        return None
    # The lexer may hand a token's text over in pieces (``<|im_start|`` then
    # ``>``): a line ending in the start of one has not settled yet.
    starts = frozenset(t[:n] for t in texts for n in range(1, len(t)))
    longest_first = sorted(texts, key=lambda t: (-len(t), t))
    pattern = re.compile("|".join(map(re.escape, longest_first)))
    return pattern, starts


class Qwen3StreamingParserEngine(StreamingParserEngine):
    """Qwen3 engine that holds two ambiguous terminals until the next one.

    - ``<tool_call>`` while reasoning ends reasoning only when ``<function=``
      or ``</tool_call>`` follows after whitespace. Other text or terminals
      (``</think>``) mean the tag was a mention: it stays reasoning text and
      the rest of the turn is not swallowed. Content keeps the upstream rule
      (a tool block there is dropped when unparsable, #47137).
    - ``</function>`` inside a parameter value, or right after a ``</parameter>``
      (that closer stays tentative: it may be literal value text such as a
      quoted ``<function=x><parameter=y>z</parameter></function>``), is held
      together with everything after it until the question is settled:

      * a later ``</function>`` followed (after whitespace) by ``</tool_call>``,
        ``<tool_call>`` or ``<function=`` is the real call end, so everything
        before it, including the first ``</function>``, was literal value text;
      * ``</tool_call>``, ``<tool_call>`` or the end of output without such a
        later closer means the first ``</function>`` was the real call end: the
        call ends there and what followed is handled as after any call end
        (the way main handles it), never appended to an argument.

      The structural ``</parameter>``/``</function>`` tags therefore never end
      up inside an argument value unless a later closer confirmed them as
      literal.

    At the end of output a held terminal takes its structural meaning, so a
    truncated opener is still dropped. Well-formed calls take the same
    transitions, a few tokens later.
    """

    _HOLD_UNTIL: dict[str, frozenset[str]] = {
        "TOOL_START": frozenset({"FUNC_PREFIX", "TOOL_END"}),
    }
    # what may follow a real call-ending ``</function>`` (after whitespace)
    _CALL_FOLLOWERS = frozenset({"TOOL_END", "TOOL_START", "FUNC_PREFIX"})
    # Set per request (vllm/merlin/tool_none.py).
    literal_tool_markup = False
    keep_think_tags = False
    # The tool-name gate: the request's tools when it may
    # get calls (set per request, vllm/merlin/tool_none.py); None leaves the gate off.
    offered_tools: list | None = None
    # The request's grammar opens the calls
    # (a structural tag: named, required, strict auto); set per request
    grammar_calls = False
    # Calls start only at the answer's start,
    # a line start or right after a call: the Qwen3 parser itself (set there);
    # the families built on it keep their own call positions
    line_start_calls = False
    # A tool block opened in reasoning is held
    # until the output shows whether it was quoted: the Qwen3 parser itself (set
    # there); the families built on it stream such a call as it comes
    quote_reasoning_calls = False
    # Special token texts, never text on a line
    special_texts = None
    # Literal-span rules, default on
    # (MERLIN_QWEN3_LITERAL_SPANS=0 turns them off): an opener inside a code
    # fence, inside an inline code span closed on its line, or in content
    # anywhere but the start of the answer, of a line or right after a call,
    # stays text, and so do tool blocks quoted in closed reasoning. None until the first
    # engine is built: reset() then takes the registry value once per process
    # (a value other than 0 or 1 raises there), so a change needs a restart.
    literal_spans: bool | None = None
    _HEADER_MAX = 512  # a header longer than this is not a name to judge
    # An opener still waiting for its
    # ``<function=NAME>`` header when the output ends (nothing, whitespace or
    # part of the header after it) made no call: its text is returned as text, in
    # the field it was written in, instead of being dropped. A reasoning pass
    # whose tool pass is a legacy parser turns it off: that parser reads the
    # text the flush hands it (DelegatingParser._flush_engine_parsers).
    literal_open_block = True
    # A ``<function=NAME>`` header after a clean
    # ``</function>`` starts the next call only when ``<parameter=`` or
    # ``</function>`` follows the header; any other text there means the pair was
    # quoted inside a value. Set by the Qwen3 parser itself.
    probe_adjacent_calls = False

    def reset(self, initial_state: ParserState | None = None) -> None:

        if Qwen3StreamingParserEngine.literal_spans is None:
            Qwen3StreamingParserEngine.literal_spans = envs.MERLIN_QWEN3_LITERAL_SPANS
        super().reset(initial_state=initial_state)
        # Items of an opener held until the
        # function name is complete; ("term", terminal, value, tokens) or
        # ("text", text, None, tokens) like ``_defer``.
        self._gate: list[tuple[str, str, str | None, int]] = []
        self._quote: list[tuple[str, str, str | None, int]] = []
        self._quote_closed = False  # a ``</think>`` is the last held terminal
        # Where in a block the held
        # text is (``_QUOTE_STEPS``), and an opener of this reasoning stayed
        # text: nothing opened later in it is a call any more
        self._quote_at, self._quote_failed = "block", False
        # a held block was settled as quoted: an opener held after it is a new
        # hold (Qwen3Parser._feed keeps ids from the newest opener only)
        self.quote_settled = False
        # An opener inside an open inline
        # code span, and what follows it on its line
        self._code_items: list[tuple[str, str, str | None, int]] = []
        self._code_mark: tuple = ()  # the fence tracking when that hold began
        self._untracked = 0  # replaying items the code hold already tracked
        self.code_flushed = False  # the end of output replayed an unclosed span
        self._bypass = {"gate": 0, "quote": 0, "code": 0}
        # Visible content written on the
        # current line of the answer since its start or the last call
        self._line_has_text = False
        # an opener kept as text, with only whitespace after it so far: a bare
        # ``<function=`` header here is the rest of that quoted block
        self._quoted_opener = False
        # What the two above have not
        # settled yet (a special token's text so far)
        self._line_tail = self._quote_tail = ""
        self._reset_fence_tracking()
        self._held_terminal: str | None = None
        self._held: list[tuple[str, int]] = []
        # Deferred ``</function>``: items ("term", terminal, value, tokens) or
        # ("text", text, None, tokens); the first one is always the ``</function>``.
        self._defer: list[tuple[str, str, str | None, int]] = []
        self._value_open = False
        self._value_closed = False
        # The call was opened by ``<function=`` with no ``<tool_call>``.
        self._bare_call = False
        # Set when a held ``<tool_call>`` turns out to open a call.
        self.opened_held_call = False
        self._finishing = False
        self._wrote_text = False
        # The content so far ends in a
        # ``<tool_call>`` spelled in ordinary tokens (plus whitespace).
        self._after_spelled_start = False

    def _should_hold(self, terminal: str) -> bool:
        if (self.state, terminal) not in self.config.transitions:
            return False
        if terminal == "TOOL_START":
            return self.state == ParserState.REASONING
        if terminal == "FUNC_END":
            # A closed parameter is still tentative until the call closer is
            # confirmed, so a nested literal ``</function>`` after it is held too.
            # A bare call has no wrapper to confirm a later closer against, so its
            # first ``</function>`` ends it: what follows may be another call.
            return (
                self.state == ParserState.TOOL_ARGS
                and not self._bare_call
                and (self._value_open or self._value_closed)
            )
        return False

    def _track_value(self, terminal: str) -> None:
        if self.state != ParserState.TOOL_ARGS:
            self._value_open = self._value_closed = False
        elif terminal == "PARAM_START":
            self._value_open, self._value_closed = True, False
        elif terminal == "PARAM_END":
            self._value_open, self._value_closed = False, True

    def _release(self, structural: bool) -> list[SemanticEvent]:
        terminal = self._held_terminal
        assert terminal is not None
        (tag, tag_tokens), *rest = self._held
        self._held_terminal, self._held = None, []
        if structural:
            events = super()._on_terminal(terminal, tag, tag_tokens)
            self._track_value(terminal)
            self.opened_held_call = terminal == "TOOL_START"
        else:
            self._opener_stays_text()
            events = super()._emit_for_state(tag, tag_tokens)
        for text, token_count in rest:  # fence-tracked when they were held
            events.extend(self._emit_for_state(text, token_count, tracked=True))
        return events

    def _replay(self, items: list, literal: bool) -> list[SemanticEvent]:
        """Feed deferred items back in order; ``literal`` keeps a ``</function>`` as value text."""
        events: list[SemanticEvent] = []
        for kind, a, b, token_count in items:
            if kind == "text":
                events.extend(self._emit_for_state(a, token_count))
            elif literal and a == "FUNC_END":
                events.extend(super()._emit_for_state(b, token_count))
            else:
                events.extend(self._on_terminal(a, b, token_count))
        return events

    def _resolve(self, k: int) -> list[SemanticEvent]:
        """The deferred ``</function>`` at item ``k`` is the real call end; items before it were literal value text."""
        items, self._defer = self._defer, []
        events = self._replay(items[:k], literal=True)
        _, terminal, tag, tag_tokens = items[k]
        events.extend(super()._on_terminal(terminal, tag, tag_tokens))
        self._track_value(terminal)
        events.extend(self._replay(items[k + 1 :], literal=False))
        return events

    def _clean_closer(self) -> int | None:
        """Index of the last deferred ``</function>`` when only whitespace follows it, else None."""
        for k in range(len(self._defer) - 1, -1, -1):
            kind, a, _, _ = self._defer[k]
            if kind == "term" and a == "FUNC_END":
                return k
            if kind != "text" or a.strip():
                return None
        return None

    def _defer_terminal(
        self, terminal: str, value: str, token_count: int
    ) -> list[SemanticEvent]:
        if self._has_drops and terminal == DROP_TERMINAL:
            return []

        if self.probe_adjacent_calls and terminal in ("PARAM_START", "FUNC_END"):
            k = self._adjacent_header()
            if k is not None:
                events = self._resolve(k)
                events.extend(self._on_terminal(terminal, value, token_count))
                return events
        if terminal in self._CALL_FOLLOWERS:
            k = self._clean_closer()
            if k is not None:
                if terminal == "FUNC_PREFIX" and self.probe_adjacent_calls:
                    # Wait for what follows the header
                    self._defer.append(("term", terminal, value, token_count))
                    return []
                events = self._resolve(k)
            elif terminal == "FUNC_PREFIX":
                # ``<function=`` inside a value (a nested quote): literal text
                self._defer.append(("term", terminal, value, token_count))
                return []
            else:
                events = self._resolve(0)
            events.extend(self._on_terminal(terminal, value, token_count))
            return events
        self._defer.append(("term", terminal, value, token_count))
        return []


    def _adjacent_header(self) -> int | None:
        """Index of the deferred ``</function>`` that a complete ``<function=NAME>``
        header ends, when the output holds nothing but whitespace between them
        and after the header; else None."""
        items = self._defer
        i = len(items) - 1
        while i >= 0 and items[i][0] == "text" and not items[i][1].strip():
            i -= 1
        if i < 0 or items[i][:2] != ("term", "CLOSE_ANGLE"):
            return None
        i -= 1
        while (
            i >= 0
            and items[i][0] == "text"
            and "<" not in items[i][1]
            and "\n" not in items[i][1]
        ):
            i -= 1
        if i < 0 or items[i][:2] != ("term", "FUNC_PREFIX"):
            return None
        for k in range(i - 1, -1, -1):
            kind, a, _, _ = items[k]
            if kind == "term" and a == "FUNC_END":
                return k
            if kind != "text" or a.strip():
                return None
        return None

    # tool_choice=none.
    def _stays_text(self, terminal: str) -> bool:
        """A tool opener, or (keep_think_tags) a think tag the grammar would swallow."""
        transition = self.config.transitions.get((self.state, terminal))
        if transition is None:
            return False
        if transition.next_state in self._TOOL_STATES:
            return True
        return (
            self.keep_think_tags
            and transition.next_state == self.state
            and not transition.events
            # A ``<think>`` before any text only opens the reasoning block.
            and (terminal != "THINK_START" or self._wrote_text)
        )

    # A special token returned as text counts
    # as one token; the base loop passes none for it, which auto keeps.
    def _process_scanner_items(self, items) -> list[SemanticEvent]:
        if not self.literal_tool_markup:
            return super()._process_scanner_items(items)
        events: list[SemanticEvent] = []
        for item in items:
            if isinstance(item, PreLexedTerminal):
                events.extend(self._process_lex_tokens(self._lexer.flush()))
                events.extend(self._on_terminal(item.terminal, item.text, 1))
            else:
                events.extend(super()._process_scanner_items([item]))
        return events

    # With token ids, a ``<tool_call>``
    # spelled in ordinary tokens is text (the base engine's strict mode); the
    # ``<function=`` written after it is the same quoted markup, not the bare-call
    # fallback, so it stays text too. A real ``<tool_call>`` token, or
    # ``<function=`` anywhere else, is parsed normally.
    def _process_lex_tokens(self, tokens) -> list[SemanticEvent]:
        if not self._ever_had_token_ids:
            return super()._process_lex_tokens(tokens)
        events: list[SemanticEvent] = []
        for tok in tokens:
            if (
                tok.terminal == "FUNC_PREFIX"
                and self._after_spelled_start
                and self.state == ParserState.CONTENT
            ):
                events.extend(self._emit_for_state(tok.value, tok.token_count))
                self._after_spelled_start = False
                continue
            events.extend(super()._process_lex_tokens([tok]))
            if (
                tok.terminal == "TOOL_START"
                and tok.terminal in self._token_id_terminal_names
                and self.state == ParserState.CONTENT
            ):
                self._after_spelled_start = True
            if tok.terminal == "TOOL_START" and tok.terminal in self._token_id_terminal_names:
                self._opener_stays_text()
        return events


    @property
    def holding_opener(self) -> bool:
        """A ``<tool_call>`` seen in reasoning has not been settled yet."""
        return self._held_terminal == "TOOL_START" or bool(
            self._gate or self._quote or self._code_items
        )

    def _opens_call(self, terminal: str) -> bool:
        transition = self.config.transitions.get((self.state, terminal))
        return (
            transition is not None
            and self.state not in self._TOOL_STATES
            and transition.next_state in self._TOOL_STATES
        )

    @functools.cached_property
    def _header_re(self) -> re.Pattern:
        start = re.escape(self.config.terminals["TOOL_START"])
        prefix = re.escape(self.config.terminals["FUNC_PREFIX"])
        return re.compile(rf"(?:{start}\s*)?{prefix}(?P<name>[^<>\n]*)>")

    @functools.cached_property
    def _cut_header_re(self) -> re.Pattern:
        start = re.escape(self.config.terminals["TOOL_START"])
        prefix = re.escape(self.config.terminals["FUNC_PREFIX"])
        return re.compile(rf"(?:{start}\s*)?{prefix}(?P<name>[^<>\n]*)")

    # The end rule for an opener whose header
    # never completed
    def _text_at_end(self, items: list) -> bool:
        """Whether held gate items the output ended (or a turn marker came)
        in are text: an opener that made no call. A header cut right after a
        complete offered name is the call it names, with no arguments."""
        if not (self.literal_open_block and self.literal_spans):
            return False  # spans off (MERLIN_QWEN3_LITERAL_SPANS=0): as before
        raw = "".join(b if kind == "term" else a for kind, a, b, _ in items)
        cut = self._cut_header_re.fullmatch(raw)
        return cut is None or not find_tool_name(
            self.offered_tools, cut.group("name").strip()
        )

    def _replay_items(self, items: list, layer: str, literal: bool) -> list[SemanticEvent]:
        """Feed held items back in order, past ``layer``; with ``literal`` an
        opener (and so the call it would start) is text."""
        events: list[SemanticEvent] = []
        self._bypass[layer] += 1
        try:
            for kind, a, b, token_count in items:
                if kind == "text":
                    events.extend(self._emit_for_state(a, token_count))
                elif literal and self._opens_call(a):
                    self._opener_stays_text()
                    events.extend(self._emit_for_state(b, token_count))
                else:
                    replayed = self._on_terminal(a, b, token_count)
                    if a == "TOOL_START" and any(
                        e.type == EventType.REASONING_END for e in replayed
                    ):
                        # A held opener ended reasoning: the tool pass needs its
                        # ids from the opener on (Qwen3Parser._feed).
                        self.opened_held_call = True
                    events.extend(replayed)
        finally:
            self._bypass[layer] -= 1
        return events

    def _gate_add(self, item: tuple) -> list[SemanticEvent]:
        """Hold an opener until its ``<function=NAME>`` is complete. A complete
        header naming a tool the request did not offer stays text where it was
        written; anything else takes the path it took before."""
        # A dropped special token (the turn's
        # end) can never complete the header: what is held is settled as at the
        # end of output, then the token is dropped.
        if item[0] == "term" and item[1] == DROP_TERMINAL:
            items, self._gate = self._gate, []
            events = self._replay_items(items, "gate", self._text_at_end(items))
            return events + self._on_terminal(item[1], item[2], item[3])
        self._gate.append(item)
        raw = "".join(b if kind == "term" else a for kind, a, b, _ in self._gate)
        complete = self._header_re.match(raw)
        if complete is None and len(raw) <= self._HEADER_MAX:
            if self._header_re.fullmatch(raw, partial=True) is not None:
                return []
        items, self._gate = self._gate, []
        literal = complete is not None and not find_tool_name(
            self.offered_tools, complete.group("name").strip()
        )
        return self._replay_items(items, "gate", literal)

    def _opener_stays_text(self) -> None:
        """A ``<tool_call>`` of the reasoning was settled as text, whatever rule
        did it (prose, an unoffered name, a fence, a code span): what the model
        wrote there is a quote, so nothing opened later in it is a call."""
        if self.state == ParserState.REASONING:
            self._quote_failed = True

    @functools.cached_property
    def _call_run_re(self) -> re.Pattern:
        """All that a hold in reasoning may be if it is to run: one or more
        complete blocks with only whitespace between and after them. A value
        holds no tool-call tag at all, in no spelling the converter reads
        (``_ANY_TOOL_TAG``), so there is one reading of where each parameter,
        call and block ends, and it is the tool pass's."""
        t = {name: re.escape(text) for name, text in self.config.terminals.items()}
        value = rf"[^<]*+(?:(?!{_ANY_TOOL_TAG})<[^<]*+)*+"
        param = rf"{t['PARAM_START']}[^<>\n]+>{value}{t['PARAM_END']}\s*"
        block = (
            rf"\s*{t['TOOL_START']}\s*{t['FUNC_PREFIX']}(?P<name>[^<>\n]+)>\s*"
            rf"(?:{param})*{t['FUNC_END']}\s*{t['TOOL_END']}"
        )
        return re.compile(rf"(?:{block})+\s*")

    # The order of the tags in a run
    # of blocks: (where the held text is, tag) -> where it is after the tag
    _QUOTE_STEPS = {
        ("block", "TOOL_START"): "call",
        ("call", "FUNC_PREFIX"): "name",
        ("name", "CLOSE_ANGLE"): "body",
        ("body", "PARAM_START"): "key",
        ("key", "CLOSE_ANGLE"): "value",
        ("value", "CLOSE_ANGLE"): "value",
        ("value", "PARAM_END"): "body",
        ("body", "FUNC_END"): "end",
        ("end", "TOOL_END"): "block",
    }

    def _quote_step(self, kind: str, a: str) -> bool:
        """Whether the held text can still be a run of blocks with this item.
        Constant work per item: value text is not looked at here, the whole
        text is checked once at the end (``_quote_at_end``)."""
        if kind == "term":
            self._quote_at = self._QUOTE_STEPS.get((self._quote_at, a), "")
            return bool(self._quote_at)
        if self._quote_at in ("name", "key"):
            return "<" not in a and "\n" not in a
        return self._quote_at == "value" or not a.strip()

    def _quote_release(self, calls: bool) -> list[SemanticEvent]:
        """Settle the hold: all of it calls, or all of it reasoning text (then
        nothing opened later in this reasoning is a call either)."""
        items, self._quote = self._quote, []
        self._quote_closed, self._quote_at = False, "block"
        self.quote_settled = self.quote_settled or not calls
        return self._replay_items(items, "quote", literal=not calls)

    def _hold_quote(self, item: tuple) -> list[SemanticEvent]:
        """Text from a ``<tool_call>`` opened in reasoning on is held and runs
        nothing until the reasoning or the output ends. Then all of it is
        calls if all of it is complete blocks of offered tools
        (``_call_run_re``); in every other case all of it is reasoning text.
        Text whose tags are out of order is released as reasoning at once."""
        kind, a, b, token_count = item
        more = a.strip() if kind == "text" else a in self.config.terminals
        if self._quote_closed and more:
            # an explicit ``</think>`` followed by more output: quoted, as
            # before (a turn-end marker is not more output)
            events = self._quote_release(calls=False)
            events.extend(
                self._emit_for_state(a, token_count)
                if kind == "text"
                else self._on_terminal(a, b, token_count)
            )
            return events
        self._quote.append(item)
        if not more or self._quote_closed:
            return []
        if kind == "term" and a == "THINK_END":
            self._quote_closed = True
            return []
        return [] if self._quote_step(kind, a) else self._quote_release(calls=False)

    def _quote_at_end(self) -> bool:
        """End of output: whether what is held (up to a held ``</think>``) is
        calls, all of it."""
        held: list[str] = []
        for kind, a, b, _ in self._quote:
            if kind == "term" and a == "THINK_END":
                break
            if kind == "text":
                held.append(a)
            elif a in self.config.terminals:  # not a dropped marker
                held.append(b)
        match = self._call_run_re.fullmatch("".join(held))
        return match is not None and (
            self.offered_tools is None
            or all(find_tool_name(self.offered_tools, n.strip()) for n in match.captures("name"))
        )

    def _reset_fence_tracking(self) -> None:
        self._line_start, self._indent = True, 0
        self._run_char: str | None = None
        self._run_len, self._run_at_start = 0, False
        self._fence_char: str | None = None
        self._fence_len = 0
        self._close_pending = False
        # after a kept line start (see _on_terminal): a run there, and the fence
        # it opens, stand only if the marker's line ends before the next terminal
        self._kept = self._run_tentative = self._fence_tentative = False
        # Inline code outside a fence: a run
        # of backticks being read, the length of the run that opened the span
        # still open on this line (0: none), and whether a span closed
        self._tick, self._code_open, self._code_closed = 0, 0, False

    _TRACKING = ("_line_start", "_indent", "_run_char", "_run_len", "_run_at_start",
                 "_fence_char", "_fence_len", "_close_pending", "_kept",
                 "_run_tentative", "_fence_tentative", "_tick", "_code_open")

    def _track(self, text: str) -> bool:
        """Follow CommonMark code fences (a line-start run of 3+ backticks or
        tildes, closed by a run of the same character at least as long with
        only whitespace after it on its line), and, outside a fence, inline
        code spans closed on the line they open on (a run of backticks closed
        by the next run of exactly as many). True when a fence closed in
        ``text``, even if another one opened after it."""
        closed = False
        for ch in text:
            if self._run_char is not None:
                if ch == self._run_char:
                    self._run_len += 1
                    continue
                self._end_run()
            if self._tick:
                if ch == "`":
                    self._tick += 1
                    continue
                self._end_tick()
            if ch == "\n":
                if self._close_pending:
                    self._fence_char, self._fence_len = None, 0
                    closed = True
                self._close_pending = self._kept = self._fence_tentative = False
                self._line_start, self._indent = True, 0
                self._code_open = 0  # an inline span ends with its line
                continue
            if self._close_pending and ch not in " \t\r":
                self._close_pending = False
            if self._line_start and ch in "`~":
                self._run_char, self._run_len, self._run_at_start = ch, 1, True
                self._run_tentative, self._kept = self._kept, False
                continue
            if self._line_start and ch == " " and self._indent < 3:
                self._indent += 1
                continue
            if ch == "`":
                self._tick = 1
            self._line_start = self._kept = False
        return closed

    def _end_tick(self) -> None:
        length, self._tick = self._tick, 0
        self._inline_run(length)

    def _inline_run(self, length: int) -> None:
        if self._fence_char is not None:  # backticks in a fence are fence text
            return
        if not self._code_open:
            self._code_open = length
        elif length == self._code_open:
            self._code_open, self._code_closed = 0, True

    def _end_run(self) -> None:
        char, length, at_start = self._run_char, self._run_len, self._run_at_start
        self._run_char, self._run_len, self._line_start = None, 0, False
        tentative, self._run_tentative = self._run_tentative, False
        if length < 3 and char == "`":  # a line-start run too short for a fence
            self._inline_run(length)
        if length < 3 or not at_start:
            return
        if self._fence_char is None:
            self._fence_char, self._fence_len = char, length
            self._fence_tentative = tentative
        elif char == self._fence_char and length >= self._fence_len:
            self._close_pending = True

    def _fence_open(self) -> bool:
        if self._run_char is not None:
            self._end_run()
        return self._fence_char is not None

    # An opener the span rules keep as text
    def _opener_as_text(self, value: str, token_count: int) -> list[SemanticEvent]:
        self._opener_stays_text()
        self._untracked += 1  # the opener's text is already tracked
        try:
            return self._emit_for_state(value, token_count)
        finally:
            self._untracked -= 1
            # Nothing after it yet
            self._quoted_opener, self._quote_tail = True, ""

    # An opener written inside an inline code
    # span is held with what follows it until the span closes (all text) or
    # its line, the reasoning or the turn ends first (the path it took before).
    def _code_span_open(self) -> bool:
        if self._run_char is not None:
            self._end_run()
        if self._tick:
            self._end_tick()
        return self._fence_char is None and bool(self._code_open)

    def _code_span_closed(self) -> bool:
        if self._tick:
            self._end_tick()
        return self._code_closed

    def _release_code(self, literal: bool) -> list[SemanticEvent]:
        items, self._code_items = self._code_items, []
        self._code_closed = False
        if literal:  # every item is text, already tracked in order
            self._untracked += 1
            try:
                return self._replay_items(items, "code", literal=True)
            finally:
                self._untracked -= 1
        # not a span: the items take their own path, tracked from where the
        # hold began, as if never held
        if self._finishing:  # released by what the end of output flushed
            self.code_flushed = True
        for name, value in zip(self._TRACKING, self._code_mark):
            setattr(self, name, value)
        return self._replay_items(items, "code", literal=False)

    def _hold_in_code(self, item: tuple) -> list[SemanticEvent]:
        kind, a, b, token_count = item
        if kind == "term":
            if self._tick:
                self._end_tick()
            if self._code_closed:  # the span closed before this terminal
                events = self._release_code(literal=True)
                return events + self._on_terminal(a, b, token_count)
            if a == "THINK_END" or a == DROP_TERMINAL:
                events = self._release_code(literal=False)
                self._code_open = self._tick = 0
                return events + self._on_terminal(a, b, token_count)
            self._code_items.append(item)
            self._track(b)
            return []
        for i, ch in enumerate(a):
            if self._tick and ch != "`":
                self._end_tick()
            if self._code_closed or ch == "\n":
                head, rest = a[:i], a[i:]
                if head:
                    self._code_items.append(("text", head, None, token_count))
                    token_count = 0
                events = self._release_code(literal=self._code_closed)
                return events + self._emit_for_state(rest, token_count)
            self._track(ch)
        self._code_items.append(item)
        return []

    def _flush_spans(self) -> list[SemanticEvent]:
        """End of output: each hold layer applies its end rule once. A flushed
        layer stays bypassed for the rest of the flush, so text it released and
        another layer re-held cannot come back to it (no more output can change
        its decision); with three layers this takes at most three passes."""
        events: list[SemanticEvent] = []
        closed: list[str] = []
        bypass = dict(self._bypass)  # restored as a whole, however the flush exits
        try:
            while self._code_items or self._quote or self._gate:
                layer = "code" if self._code_items else "quote" if self._quote else "gate"
                if layer in closed:  # a bypassed layer took items: a bug, not a hang
                    raise RuntimeError(f"qwen3 flush: the {layer} hold re-held at end of output")
                if layer == "code":  # closed by the output's last characters, or not
                    literal = self._code_span_closed()
                    self.code_flushed = self.code_flushed or not literal
                    events.extend(self._release_code(literal=literal))
                elif layer == "quote":
                    events.extend(self._quote_release(calls=self._quote_at_end()))
                else:
                    items, self._gate = self._gate, []
                    # The header never completed
                    events.extend(self._replay_items(items, "gate", literal=self._text_at_end(items)))
                closed.append(layer)
                self._bypass[layer] += 1
        finally:
            self._bypass = bypass
        return events

    def _capture(self, item: tuple) -> list[SemanticEvent] | None:
        """Route an item into a pending hold; None when nothing is held."""
        if self._code_items and not self._bypass["code"]:
            return self._hold_in_code(item)
        if self._quote and not self._bypass["quote"]:
            return self._hold_quote(item)
        if self._gate and not self._bypass["gate"]:
            return self._gate_add(item)
        return None

    def _start_hold(self, terminal: str, value: str, token_count: int) -> list[SemanticEvent] | None:
        """Start a hold at a call opener; None when no hold applies."""
        if self._defer or self._held_terminal is not None or not self._opens_call(terminal):
            return None
        in_reasoning_pass = self.skip_tool_parsing and self.state != ParserState.REASONING
        if in_reasoning_pass and self.config.initial_state == ParserState.REASONING:
            # The reasoning pass after ``</think>``: the tool pass decides.
            return None
        item = ("term", terminal, value, token_count)
        # Under a call grammar the opener
        # token is the grammar's trigger: a call follows it wherever it is
        free = not (self.grammar_calls and self._ever_had_token_ids)
        if (
            self.literal_spans
            and free
            and self.state in self._PLAIN_STATES
            and self._fence_open()
        ):
            # Inside a code fence, even one
            # the output ends inside
            return self._opener_as_text(value, token_count)
        if (
            self.literal_spans
            and free
            and self.line_start_calls
            and self.state == ParserState.CONTENT
            and (self._line_has_text or self._quoted_opener)
        ):
            # In a Qwen3 answer a call starts
            # only at its start, at a line start or right after a call
            return self._opener_as_text(value, token_count)
        if (
            self.literal_spans
            and not self._bypass["code"]
            and self.state in self._PLAIN_STATES
            and self._code_span_open()
        ):
            # The opener is already tracked
            self._code_mark = tuple(getattr(self, name) for name in self._TRACKING)
            self._code_closed = False
            self._code_items = [item]
            return []
        if (
            self.offered_tools is not None
            and self.config.validate_tool_names
            and not self._bypass["gate"]
            and not in_reasoning_pass
        ):
            return self._gate_add(item)
        if (
            self.literal_spans
            and self.quote_reasoning_calls
            and not self._bypass["quote"]
            and terminal == "TOOL_START"
            and self.state == ParserState.REASONING
        ):
            if self._quote_failed:
                return self._opener_as_text(value, token_count)
            return self._hold_quote(item)
        return None

    def _on_terminal(
        self, terminal: str, value: str, token_count: int = 0
    ) -> list[SemanticEvent]:
        self._after_spelled_start = False
        if self.literal_tool_markup and self._stays_text(terminal):
            return self._emit_for_state(value, token_count)
        held = self._capture(("term", terminal, value, token_count))
        if held is not None:
            return held
        if (
            self.literal_spans
            and not self._untracked
            and self.state in self._PLAIN_STATES
        ):
            if terminal == "THINK_END":
                self._code_open = self._tick = 0  # no span runs on past reasoning
            if self._run_tentative or self._fence_tentative:
                # a terminal on the marker's line: no fence after a kept line start
                self._run_char, self._run_len, self._run_tentative = None, 0, False
                if self._fence_tentative:
                    self._fence_char, self._fence_len, self._fence_tentative = None, 0, False
            # In reasoning, with no fence
            # open, a ``<tool_call>`` at a line start keeps the line start: if it
            # stays text, a fence marker right after it opens a fence once its
            # line ends, as 3.0.2.1 read it (it tracked the releasing text twice).
            keep = (
                terminal == "TOOL_START"
                and self.state == ParserState.REASONING
                and self._fence_char is None
                and self._line_start
                and self._run_char is None
            )
            indent = self._indent
            self._track(value)
            if keep:
                self._line_start, self._indent, self._kept = True, indent, True
        held = self._start_hold(terminal, value, token_count)
        if held is not None:
            return held
        if self._defer:
            return self._defer_terminal(terminal, value, token_count)
        held = self._held_terminal
        if held is not None:
            if self._has_drops and terminal == DROP_TERMINAL:
                return []
            events = self._release(terminal in self._HOLD_UNTIL[held])
            events.extend(self._on_terminal(terminal, value, token_count))
            return events
        if self._should_hold(terminal):
            if terminal == "FUNC_END":
                self._defer = [("term", terminal, value, token_count)]
            else:
                self._held_terminal = terminal
                self._held = [(value, token_count)]
            return []
        if (
            terminal == "FUNC_PREFIX"
            and self.state == ParserState.TOOL_ARGS
            and (self._value_open or self._value_closed)
        ):
            # 0.33's (TOOL_ARGS, FUNC_PREFIX) recovery (#58227) is for a call
            # with no argument yet; inside a value ``<function=`` is quoted text.
            return self._emit_for_state(value, token_count)
        if terminal == "FUNC_PREFIX" and self.state != ParserState.TOOL_ARGS:
            self._bare_call = self.state != ParserState.TOOL_PREAMBLE
        events = super()._on_terminal(terminal, value, token_count)
        self._track_value(terminal)
        if terminal == "THINK_END" and self.state == ParserState.CONTENT:
            # A ``</think>`` kept in the
            # content (no reasoning parser) still starts the answer
            self._line_has_text = self._quoted_opener = False
            self._line_tail = self._quote_tail = ""
        return events

    def _emit_for_state(
        self, text: str, token_count: int = 0, tracked: bool = False
    ) -> list[SemanticEvent]:
        held = self._capture(("text", text, None, token_count))
        if held is not None:
            return held
        if (
            not tracked  # text is fence-tracked once, however it was delivered
            and self.literal_spans
            and not self._untracked
            and self.state in self._PLAIN_STATES
        ):
            self._track(text)
        self._wrote_text = self._wrote_text or bool(text.strip())
        if text.strip():
            self._after_spelled_start = False
        if self._defer:
            self._defer.append(("text", text, None, token_count))
            return []
        if self._held_terminal is not None:
            if self._finishing or not text.strip():
                self._held.append((text, token_count))
                return []
            events = self._release(structural=False)
            events.extend(self._emit_for_state(text, token_count, tracked=True))
            return events
        if self._value_closed and self.state == ParserState.TOOL_ARGS and text.strip():
            # Text after ``</parameter>``: that closer was literal value text.
            self._value_open, self._value_closed = True, False
        if self.state == ParserState.CONTENT:
            if self._quoted_opener:
                shown, self._quote_tail = self._settle(self._quote_tail + text)
                self._quoted_opener = not shown or bool(self._quote_tail)
            _, newline, rest = text.rpartition("\n")
            if newline:
                self._line_has_text, self._line_tail = False, ""
            if self._line_tail or not self._line_has_text:
                self._line_has_text, self._line_tail = self._settle(
                    self._line_tail + rest
                )
        return super()._emit_for_state(text, token_count)

    # Special tokens are never text on a line
    def _settle(self, tail: str) -> tuple[bool, str]:
        """Whether ``tail`` shows text, and the part of it to keep while it
        ends in the start of a special token's text with nothing shown before."""
        if self.special_texts is None:
            return bool(tail.strip()), ""
        pattern, starts = self.special_texts
        seen = pattern.sub("", tail)
        at = seen.rfind("<")
        if at >= 0 and seen[at:] in starts and not seen[:at].strip():
            return True, tail
        return bool(seen.strip()), ""

    # The answer starts, or a call ends: a
    # new call may start here
    def _apply_transition(self, transition, value: str, token_count: int = 0):
        before = self.state
        events = super()._apply_transition(transition, value, token_count)
        if self.state == ParserState.CONTENT and before != ParserState.CONTENT:
            self._line_has_text = self._quoted_opener = False
            self._line_tail = self._quote_tail = ""
        return events

    def finish(self) -> list[SemanticEvent]:
        self._finishing = True
        try:
            pending = self._scanner.flush_pending()
            # A marker still deferred here never
            # lined up with text. Its text, if any, is already in the pending text, so
            # returning it as text as well would write what the model did not.
            if self.literal_tool_markup:
                pending = [p for p in pending if not isinstance(p, PreLexedTerminal)]
            events = self._process_scanner_items(pending)
            events.extend(self._process_lex_tokens(self._lexer.flush()))
            self._finishing = False
            events.extend(self._flush_spans())
            if self._held_terminal is not None:
                events.extend(self._release(structural=True))
            while self._defer:
                # the output ended with no later closer: the first deferred </function> was real
                events.extend(self._resolve(0))
            self._record_reasoning_tokens(events)
            events.extend(super().finish())
        except BaseException:
            # Leave nothing half-flushed
            self._gate, self._quote, self._defer = [], [], []
            self._code_items, self._untracked = [], 0
            self._held_terminal, self._held = None, []
            self._quote_closed, self._quote_at = False, "block"
            raise
        finally:
            self._finishing = False
            self._bypass = {"gate": 0, "quote": 0, "code": 0}
            self._reset_fence_tracking()
        return events


class Qwen3Parser(ParserEngine):
    """Qwen3 parser: `<think>`/`</think>` reasoning +
    `<tool_call>` XML tool calls in a single engine.

    - `<tool_call>` as implicit reasoning end (a grammar transition, so it
      also feeds `is_reasoning_end` and the structured-output gate)

    Subclasses that share the grammar but differ only in the four wrapper
    token strings (reasoning + tool-call) override the class attributes
    below; everything else is inherited unchanged.
    """

    CONFIG_NAME = "qwen3"
    THINK_START = THINK_START
    THINK_END = THINK_END
    TOOL_START = TOOL_CALL_START
    TOOL_END = TOOL_CALL_END
    TURN_BOUNDARIES: frozenset[str] = CHATML_TURN_BOUNDARIES
    _streaming_engine_cls = Qwen3StreamingParserEngine

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        chat_kwargs = kwargs.get("chat_template_kwargs", {}) or {}
        self.thinking_enabled = chat_kwargs.get("enable_thinking", True)
        kwargs.setdefault(
            "parser_engine_config",
            qwen3_config(
                thinking=self.thinking_enabled,
                name=self.CONFIG_NAME,
                think_start=self.THINK_START,
                think_end=self.THINK_END,
                tool_start=self.TOOL_START,
                tool_end=self.TOOL_END,
                turn_boundary_tokens=self.TURN_BOUNDARIES,
            ),
        )
        self._held_call_ids: list[int] = []
        self._content_ids_prefix: list[int] = []
        super().__init__(
            tokenizer,
            tools,
            **kwargs,
        )
        # This parser's own call positions
        self._engine.line_start_calls = type(self) is Qwen3Parser
        self._engine.quote_reasoning_calls = type(self) is Qwen3Parser

        self._engine.probe_adjacent_calls = type(self) is Qwen3Parser
        # Special token texts, built once
        if self._engine.line_start_calls:
            named = frozenset(
                (self.THINK_START, self.THINK_END, self.TOOL_START, self.TOOL_END)
            )
            self._engine.special_texts = _special_texts(tokenizer, named)

    # A held ``<tool_call>`` can end
    # reasoning one or more deltas after its token. The DelegatingParser hands
    # the tool parser only the confirming delta's ids, so prepend the ids from
    # the ``<tool_call>`` token on; without them the tag reads as plain text.
    def _feed(
        self,
        delta_text: str,
        delta_token_ids: Sequence[int],
    ) -> list[SemanticEvent]:
        engine = self._engine
        # Any hold of an opener counts.
        held_ids = self._held_call_ids if engine.holding_opener else []
        engine.quote_settled = False
        events = super()._feed(delta_text, delta_token_ids)
        if engine.quote_settled:
            # The block held so far
            # was quoted: its ids are not part of a call held after it
            held_ids = []
        self._content_ids_prefix = held_ids if engine.opened_held_call else []
        engine.opened_held_call = False
        if not engine.holding_opener:
            self._held_call_ids = []
        elif held_ids:
            # In place: a long run of whitespace deltas stays linear.
            held_ids.extend(delta_token_ids)
        else:
            ids = list(delta_token_ids)
            start = self.vocab.get(self.TOOL_START)
            at = len(ids) - 1 - ids[::-1].index(start) if start in ids else len(ids)
            self._held_call_ids = ids[at:]
        return events

    # Strip as non-stream does: a padded
    # offered name is not out of set.
    def _handle_tool_name(self, event: SemanticEvent) -> None:
        super()._handle_tool_name(event)
        slot = self._tool_slots[event.tool_index]
        slot.name = slot.name.strip()

    # A rejected call leaves no index gap.
    def _events_to_delta(self, events, finished=False):
        events = _merge_arg_chunks(events)
        delta = super()._events_to_delta(events, finished=finished)
        return renumber_accepted_calls(delta, self._tool_slots)

    # The end of output replayed an inline
    # code span that never closed: a call it opens and the text after it come
    # in one batch of events, and that text is held, as text after a call in
    # one delta is, with no later delta to take it. Before the span hold the
    # same text left in a delta of its own, so it leaves now. Whitespace alone
    # is dropped, as before.
    def finish_streaming(self) -> DeltaMessage | None:
        delta = super().finish_streaming()
        flushed = getattr(self._engine, "code_flushed", False)
        if not (flushed and self._deferred_content.strip()):
            return delta
        rest = self._events_to_delta([], finished=True)
        if rest is None or not rest.content:
            return delta
        if delta is None:
            return rest
        delta.content = (delta.content or "") + rest.content
        return delta

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        prefix, self._content_ids_prefix = self._content_ids_prefix, []
        if prefix:
            return prefix + list(input_ids)
        content = super().extract_content_ids(input_ids)
        if len(content) == len(input_ids):
            return content
        # That cut is after the
        # LAST ``</think>``; one piece can also hold a call that quotes it.
        start = self._content_start_before_quoted_end(input_ids)
        return content if start is None else input_ids[start:]

    def _content_start_before_quoted_end(
        self, input_ids: list[int]
    ) -> int | None:
        """Where the content starts, if a ``</think>`` in ``input_ids`` sits
        inside a call written after the reasoning ended; None otherwise."""
        think_end = self._reasoning_end_token_id
        call_start = self.vocab.get(self.TOOL_START)
        call_end = self.vocab.get(self.TOOL_END)
        # whether a ``<tool_call>`` also ends reasoning here (a quoted one does
        # not where this parser holds quoted blocks back)
        opener_ends = (
            call_start in self._reasoning_end_token_ids
            and not self._engine.quote_reasoning_calls
        )
        start: int | None = None
        in_call = False
        for i, token_id in enumerate(input_ids):
            if token_id == think_end:
                if start is None:
                    start, in_call = i + 1, False
                elif in_call:
                    return start
            elif token_id == call_start:
                in_call = True
                if start is None and opener_ends:
                    start = i
            elif token_id == call_end:
                in_call = False
        return None

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        if not self.thinking_enabled:
            return None, model_output
        return super().extract_reasoning(model_output, request)
