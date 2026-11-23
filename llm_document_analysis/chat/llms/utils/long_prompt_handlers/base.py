# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with abstract class definition for shortening prompts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    List,
    Optional,
    Tuple,
    Union,
)

from llm_document_analysis.utils.logger import Logger

if TYPE_CHECKING:
    from llm_document_analysis.chat.llms.base import ChatModel


class LongPromptHandler(ABC):
    """
    Abstract definition of handler for too long prompts.
    """

    def __init__(
        self,
        model: "ChatModel",
    ):
        """
        Creates handler for long prompts.

        Parameters
        ----------
        model : ChatModel
            LLM based model
        """
        self.model = model
        self.prompt_formatter = self.model.prompt_formatter
        self.tokenizer = self.model.tokenizer

    @abstractmethod
    async def _handle(
        self,
        prompt: str,
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        historical_context: Optional[List[str]] = None,
        history: Optional[List[str]] = None,
        return_tokens: Optional[bool] = False,
    ) -> Tuple[Union[str, List[str]], Optional[str]]:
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
        Tuple[Union[str, List[str]], Optional[str]]
            Formatted request and, if the conversation was shortened,
            summary
        """
        ...

    async def handle(
        self,
        prompt: str,
        instructions: Optional[str] = None,
        context: Optional[List[str]] = None,
        historical_context: Optional[List[str]] = None,
        history: Optional[List[str]] = None,
        return_tokens: Optional[bool] = False,
    ) -> Tuple[Union[str, List[int]], Optional[str]]:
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
        Tuple[Union[str, List[int]], Optional[str]]
            Formatted request and, if the conversation was shortened,
            summary
        """
        structure = self.prompt_formatter.format(
            prompt, history, historical_context, context, instructions
        )
        if self.tokenizer:
            request_tokens = self.tokenizer.encode(structure)
        else:
            request_tokens = self.model.model.tokenize(
                bytes(structure, encoding="utf-8"),
                add_bos=False,
                special=True,
            )

        Logger.debug(f"Length of current request: {len(request_tokens)}")
        if (
            len(request_tokens)
            < self.model.max_len - self.model.max_response_len
        ):
            if return_tokens:
                return request_tokens, None
            return structure, None

        return await self._handle(
            prompt,
            instructions,
            context,
            historical_context,
            history,
            return_tokens,
        )


class LongPromptHandlerError(Exception):
    """
    Raised when error occurs in LongPromptHandler.
    """
