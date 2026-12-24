# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.

from vllm.parser.engine.registered_adapters import (
    InklingParserReasoningAdapter as _InklingParserReasoningAdapter,
)
from vllm.parser.inkling import CONTENT_MODEL_END_SAMPLING, CONTENT_TEXT


class InklingParserReasoningAdapter(_InklingParserReasoningAdapter):
    def is_reasoning_end_streaming(self, input_ids, delta_ids):
        if not self._parser_engine._is_inkling2:
            return super().is_reasoning_end_streaming(input_ids, delta_ids)
        # Ordinary decode steps cannot change the block kind. The rare boundary
        # check includes role context, so a user's TEXT token cannot open grammar.
        candidates = {
            self.vocab.get(CONTENT_TEXT),
            self.vocab.get(CONTENT_MODEL_END_SAMPLING),
        }
        if not any(token_id in candidates for token_id in delta_ids):
            return False
        return self.is_reasoning_end(input_ids)


__all__ = ["InklingParserReasoningAdapter"]
