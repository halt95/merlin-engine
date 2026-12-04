# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Let the served parser settle its model's chat-template switches before the
prompt is rendered.

A reasoning or tool parser class may define a static
``normalize_chat_template_kwargs(kwargs) -> kwargs``. The online renderer runs
it on the merged template kwargs (request over server defaults) before
rendering, so the template and the response parser read the same switches.
Qwen 4 uses it: its native encoder takes ``thinking`` and
``reasoning_effort="off"``/``"none"`` as thinking-off switches, which a Jinja
template keyed on ``enable_thinking`` (and an effort list without "off")
would otherwise refuse or ignore.
"""

import dataclasses
from typing import Any


def accepts_effort_off(parser: Any) -> bool:
    """True when the served parser takes the top-level ``reasoning_effort: "off"`` (Qwen 4's thinking-off spelling); every
    other model keeps refusing it, as the field's value list always did."""
    return any(
        getattr(getattr(parser, attr, None), "accepts_effort_off", False)
        for attr in ("reasoning_parser_cls", "tool_parser_cls")
    )


def normalize_chat_params(parser: Any, chat_params: Any) -> Any:
    if parser is None:
        return chat_params
    for cls in (
        getattr(parser, "reasoning_parser_cls", None),
        getattr(parser, "tool_parser_cls", None),
    ):
        normalize = getattr(cls, "normalize_chat_template_kwargs", None)
        if normalize is not None:
            kwargs = normalize(dict(chat_params.chat_template_kwargs or {}))
            return dataclasses.replace(chat_params, chat_template_kwargs=kwargs)
    return chat_params
