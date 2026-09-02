# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with handler summarizing chat history for chat completions API.
"""

from typing import List, Optional, Tuple

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.base import (
    LongPromptHandler,
)
from llm_document_analysis.chat.llms.utils.prompts import SUMMARIZE


class ChatCompletionsHandler(LongPromptHandler):
    """
    Handler summarizing chat history when context is too long.
    """

    def __init__(
        self,
        model: ChatModel,
        summarize_prompt: str = SUMMARIZE,
    ):
        super().__init__(model)
        self.summarize_prompt = summarize_prompt

    def _tokenize(
        self,
        prompt: Optional[str] = None,
        history: Optional[List[str]] = None,
        historical_context: Optional[List[str]] = None,
        context: Optional[List[str]] = None,
        instructions: Optional[str] = None,
        return_tokens: Optional[bool] = False,
    ) -> Optional[str]:
        return None

    def _handle(
        self,
        prompt: str,
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        historical_context: Optional[List[str]] = None,
        history: Optional[List[str]] = None,
        return_tokens: Optional[bool] = False,
    ) -> Tuple[str, Optional[str]]:
        return None

    def _convert_history_to_messages(
        self, history: Optional[HistoryIter | list[dict]] = []
    ):
        messages = []
        for entry in history:
            messages.append({"role": "user", "content": entry.prompt})
            messages.append({"role": "assistant", "content": entry.response})
        return messages
