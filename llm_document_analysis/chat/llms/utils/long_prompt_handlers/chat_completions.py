# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with handler summarizing chat history for chat completions API.
"""

from typing import Any, List, Optional, Tuple

from llm_document_analysis.chat.history import HistoryEntry, HistoryIter
from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.base import (
    LongPromptHandler,
)
from llm_document_analysis.chat.llms.utils.prompts import SUMMARIZE_MESSAGES
from llm_document_analysis.utils.logger import Logger


class ChatCompletionsHandler(LongPromptHandler):
    """
    Handler summarizing chat history when context is too long.
    """

    def __init__(
        self,
        model: ChatModel,
        summarize_prompt: str = SUMMARIZE_MESSAGES,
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

    async def _handle(
        self,
        prompt: str,
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        historical_context: Optional[List[str]] = None,
        history: Optional[List[str]] = None,
        return_tokens: Optional[bool] = False,
    ) -> Tuple[str, List[HistoryEntry]]:
        summary = []
        if history:
            summarized_history = await self.model._generate(
                prompt=self.summarize_prompt, history=history
            )
            summary = [
                HistoryEntry(
                    prompt=self.summarize_prompt, response=summarized_history
                )
            ]

        request = self.model.prompt_formatter.format(
            prompt, summary, historical_context, context, instructions
        )
        return request, summary

    def _convert_history_to_messages(
        self, history: Optional[HistoryIter | list[dict]] = []
    ):
        messages = []
        for entry in history:
            if isinstance(entry, dict):
                messages.append(entry)
            else:
                messages.append({"role": "user", "content": entry.prompt})
                messages.append(
                    {"role": "assistant", "content": entry.response}
                )
        return messages

    async def summarize_and_retry(
        self,
        prompt: str,
        messages: list[dict],
        stream: bool = False,
        _retry: int = 0,
        max_retries: int = 3,
        **kwargs,
    ) -> Any:
        if _retry >= max_retries:
            Logger.error(
                f"Context still too long after {max_retries} "
                "summarization attempts"
            )
            return "ERROR: Context is too long to process"
        Logger.warning("Chat context is too long, summarizing...")
        _, kwargs["history"] = await self._handle(
            prompt=prompt, history=messages[:-1]
        )
        return await self.model._generate(
            prompt, stream, _retry=_retry + 1, **kwargs
        )
