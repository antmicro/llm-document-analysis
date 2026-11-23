# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with handler summarizing chat history.
"""

from typing import TYPE_CHECKING, List, Optional, Tuple

from llm_document_analysis.chat.llms.utils.long_prompt_handlers.base import (
    LongPromptHandler,
)
from llm_document_analysis.chat.llms.utils.prompts import SUMMARIZE
from llm_document_analysis.utils.logger import Logger

if TYPE_CHECKING:
    from llm_document_analysis.chat.llms.base import ChatModel


class SinglePromptHandler(LongPromptHandler):
    """
    Handler summarizing chat history and previous context information
    when prompt is too long.
    """

    def __init__(
        self,
        model: "ChatModel",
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
        """
        Formats given prompt, tokenizes it and checks whether it is too long.

        Parameters
        ----------
        prompt : Optional[str]
            Prompt
        history : Optional[List[str]]
            History of previous questions and answers
        historical_context : Optional[List[str]]
            Additional information from previous questions
        context : Optional[List[str]]
            Additional information which should be used to generate answer
        instructions : Optional[str]
            Additional instructions for the model
        return_tokens : Optional[bool]
            Whether response should be returned either in form of tokens or
            text

        Returns
        -------
        Optional[str]
            Formatted prompt or None if it is too long
        """
        to_summarize = self.prompt_formatter.format(
            prompt,
            history,
            historical_context,
            context,
            instructions,
        )
        if self.tokenizer:
            tokens = self.tokenizer.encode(to_summarize)
        else:
            tokens = self.model.model.tokenize(
                bytes(to_summarize, encoding="utf-8"),
                add_bos=False,
                special=True,
            )
        if len(tokens) < self.model.max_len - self.model.max_response_len:
            if return_tokens:
                return tokens
            return to_summarize
        return None

    async def _handle(
        self,
        prompt: str,
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        historical_context: Optional[List[str]] = None,
        history: Optional[List[str]] = None,
        return_tokens: Optional[bool] = False,
    ) -> Tuple[str, Optional[str]]:
        """
        Tokenizes request and shortens the prompt if its length exceeds
        the maximum value.

        Parameters
        ----------
        prompt : str
            Prompt
        instructions : Optional[str]
            Additional instructions for the model
        context : Optional[List[str]]
            Additional information which should be used to generate answer
        historical_context : Optional[List[str]]
            Additional information from previous questions
        history : Optional[List[str]]
            History of previous questions and answers
        return_tokens : Optional[bool]
            Whether response should be returned either in form of tokens or
            text

        Returns
        -------
        Tuple[str, Optional[str]]
            Formatted request and, if the conversation was shortened,
            summary
        """
        # Prepare history
        summary = None
        if history:
            # Make sure request is not too long
            while True:
                if to_sum := self._tokenize(
                    prompt=self.summarize_prompt,
                    history=history,
                    historical_context=historical_context,
                ):
                    break
                # Exclude the oldest context
                historical_context = historical_context[1:]

                # Exclude history entries if
                # the conversation is still big
                # after pruned historical context
                if not historical_context:
                    history = history[1:]
            Logger.info("History and context is too long, summarizing")
            Logger.debug(f"To summarize: {to_sum}")
            summary = await self.model._generate(to_sum)
            Logger.debug(f"Summary: {summary}")
        used_context = context[:] if context else []
        # Make sure request is not too long
        while True:
            if summarized_prompt := self._tokenize(
                prompt,
                history=[summary] if summary else None,
                context=used_context,
                instructions=instructions,
            ):
                break
            if not used_context:
                Logger.warning(
                    "Summarized request is still too long, clearing history"
                )
                summarized_prompt = self._tokenize(
                    prompt,
                    history=None,
                    context=used_context,
                    instructions=instructions,
                )
                break
            # Exclude the leaste meaningful context
            used_context = used_context[:-1]

        return summarized_prompt, summary
