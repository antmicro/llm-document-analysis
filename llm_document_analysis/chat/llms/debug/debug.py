# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module providing `DebugModel` class with its mocking and debugging
capabilities.
"""

import logging
import math
from typing import Dict, Optional

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import register_model
from llm_document_analysis.chat.llms.utils.long_prompt_handlers.debug import (
    DebugHandler,
)
from llm_document_analysis.chat.llms.utils.prompt_formatter import (
    PromptFormatter,
)
from llm_document_analysis.chat.llms.utils.prompts import (
    CONTEXT,
    MISTRAL_CHAT_TEMPLATE,
)
from llm_document_analysis.utils.logger import Logger


@register_model("debug")
class DebugModel(ChatModel):
    """Mock of the LLM chat responding with received prompts."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        *args,
        chat_template: str = "",
        tokens: Dict[str, str] = {},
        **kwargs,
    ):
        """
        Initialise Chat with empty values and mocked objects.
        """
        from unittest.mock import MagicMock

        if not chat_template:
            chat_template = MISTRAL_CHAT_TEMPLATE
        if not tokens:
            tokens = {
                "bos_token": "",
                "eos_token": "",
                "bop_token": "[instruction] ",
                "eop_token": " [/instruction]",
                "context_prefix": CONTEXT[0],
                "context_suffix": CONTEXT[1],
            }
        large_value = 9999999
        super().__init__(
            model_path="",
            chat_template=chat_template,
            tokens=tokens,
            max_len=math.inf,
            max_response_len=large_value,
            long_prompt_handler_type=DebugHandler,
            tokenizer=MagicMock(),
        )

        self.prompt_formatter = PromptFormatter(chat_template, tokens=tokens)
        self.long_prompt_handler = DebugHandler(model=self)

    def prepare_model(self):
        self.model_prepared = True

        # `critical` ensures it get printed,
        # which is required to detect that server starts
        logging.critical("Graph capturing finished")

    def unload(self):
        pass

    def _generate(
        self,
        prompt: str,
        stream: bool = False,
        temperature: Optional[int] = None,
    ) -> str:
        if stream:
            Logger.warning("Streaming is not supported in debug mode")
        return prompt

    @classmethod
    def config_name(cls) -> str:
        return "debug"
