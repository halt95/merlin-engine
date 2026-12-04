# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Qwen4 tool parser (upstream vLLM PR 71659): Qwen3-Coder XML calls.

built on Qwen3EngineToolParser so the Merlin
forced-opener structural tag (special-token delimiters) applies unchanged; only
the parser engine differs (vllm/parser/qwen4.py)."""

from vllm.parser.qwen4 import Qwen4Parser
from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser


class Qwen4EngineToolParser(Qwen3EngineToolParser):
    _parser_engine_cls = Qwen4Parser
    normalize_chat_template_kwargs = staticmethod(Qwen4Parser.normalize_chat_template_kwargs)
    accepts_effort_off = True
    structural_tag_model = "qwen_3_coder"
